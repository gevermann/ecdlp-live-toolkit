// Multi-GPU CUDA precomputed (Bernstein-Lange) Pollard rho for ecdlp-80 (p = 2^80 - 65).
// Walk- and table-compatible with solvers/pre80/pre80.metal + pre80.m (pre80.bin).
// Blackwell (sm_120) optimized:
//   - 3x32-bit Crandall PTX (mad.lo.cc.u32 / madc.hi.cc.u32) fmul & fsqr (~2x faster ALU)
//   - Shared-memory lpre[128*W] eliminates register spills in k_serve80<8>
//   - 2-level Block-Cooperative Inversion (1 finv per 128*W = 1024 walkers)
//   - Binary-search on-GPU VRAM table lookup + multi-GPU serve + pre-ready warmup
//   - Built-in GPU `build` (multi-session; refuses to overwrite an existing shard) + `finalize` + `selftest`
//
// Build (from repo root): nvcc -O3 -std=c++17 -arch=sm_120 -I solvers/pre80 solvers/pre80/pre80.cu -o runner/bin/pre80 -lpthread
// Usage:
//   pre80 fieldtest [dev]
//   pre80 bench [dev]
//   pre80 build <raw> <start_sess> <num_sess> [dev]
//   pre80 finalize <raw_or_dir_files...> <out_table>
//   pre80 selftest <table> [--devs 0,1,...]
//   pre80 mkq <table>
//   pre80 serve <table> [--devs 0,1,...] [--T 87040] [--W 8]
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <csignal>
#include <ctime>
#include <cerrno>
#include <poll.h>
#include <unistd.h>
#include <atomic>
#include <thread>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include "field80_host.inc"

typedef uint32_t u32;
typedef unsigned long long u64c;

static u64 splitmix_r(u64 *st) {
  u64 z = (*st += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

#define DPB 16
#define MAXLEN (16u << DPB)
#define JMAX 1024u
#define BB 24
#define DEAD 0xFFFFFFFFu

#define CK(e) do { cudaError_t _e = (e); if (_e != cudaSuccess) { \
  fprintf(stderr, "pre80: CUDA %s @%d: %s\n", #e, __LINE__, cudaGetErrorString(_e)); exit(2); } } while (0)

static u128 Dpt_x, Dpt_y, DELTA, GAMMA, BETA;
static u128 alpha_s(u32 s) { u64 st = 0xA1FA80000ULL + s * 7919ULL; u64 h = splitmix_r(&st), l = splitmix_r(&st); return (((u128)h << 64) | l) % N; }
static u64 dpmask = (1u << DPB) - 1u;

static void setup_curve() {
  A = hex("ffffffffffffffffffbc"); N = hex("fffffffffe820ef79bab"); HALFP = (P - 1) / 2;
  G = (pt){7, hex("1112b53010172edf2664"), 0};
  sm_state = 0x80BEEF80ULL;
  for (int k = 0; k < R; k++) { Ma[k] = rndn_det(); Mb[k] = 0; pt M = mul(Ma[k], G); Mx[k] = M.x; My[k] = M.y; }
  DELTA = rndn_det(); GAMMA = rndn_det(); BETA = rndn_det();
  pt D = mul(DELTA, G); Dpt_x = D.x; Dpt_y = D.y;
}
static int fstep(u128 *x, u128 *y, u128 *a, u128 *b) {
  unsigned j = hidx(*x);
  for (int t = 0; t < R; t++, j = (j + 1) & (R - 1)) {
    if (Mx[j] == *x) return 0;
    pt W = add((pt){*x, *y, 0}, (pt){Mx[j], My[j], 0});
    if (W.inf) return 0;
    u128 na = addn(*a, Ma[j]), nb = addn(*b, Mb[j]), ny = W.y; canon(&ny, &na, &nb);
    if (hidx(W.x) != j) { *x = W.x; *y = ny; *a = na; *b = nb; return 1; }
  }
  return 0;
}
static int replay(u128 a, u128 b, u128 *xo, u128 *ao, u128 *bo) {
  pt S = b ? add(mul(a, G), Q) : mul(a, G); if (S.inf) return 0;
  u128 x = S.x, y = S.y; canon(&y, &a, &b);
  for (u64 s = 0; s <= MAXLEN; s++) {
    if (!fstep(&x, &y, &a, &b)) return 0;
    if (((u64)x & dpmask) == 0) { *xo = x; *ao = a; *bo = b; return 1; }
  }
  return 0;
}
static u128 table_scalar(u32 id) {
  u32 s = id >> 28, w = (id >> 10) & 0x3FFFFu, j = id & 0x3FFu;
  return addn(addn(alpha_s(s), mulnn(GAMMA, w)), mulnn(DELTA, j));
}
static u128 q_scalar(u32 w, u32 j) { return addn(addn(BETA, mulnn(GAMMA, w)), mulnn(DELTA, j)); }
// 3x32-bit limbs (c < 2^16)
static void tolimbs(u128 v, u32 *o) { o[0] = (u32)v; o[1] = (u32)(v >> 32); o[2] = (u32)(v >> 64); }
static u128 fromlimbs(u32 a, u32 b, u32 c) { return (u128)a | ((u128)b << 32) | ((u128)c << 64); }
static double now_s() { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

// ================= CUDA device field (3x32-bit Crandall p = 2^80 - 65, inline PTX) =================
struct fe { u32 a, b, c; }; // c < 65536
static constexpr u32 P0_C = 0xFFFFFFBFu, P1_C = 0xFFFFFFFFu, P2_C = 0x0000FFFFu;
static constexpr u32 H0_C = 0xFFFFFFDFu, H1_C = 0xFFFFFFFFu, H2_C = 0x00007FFFu;
static constexpr u32 N0_C = 0x0EF79BABu, N1_C = 0xFFFFFE82u, N2_C = 0x0000FFFFu;

__device__ __forceinline__ fe fadd_n(fe x, fe y) {
  u32 a, b, c;
  asm("add.cc.u32  %0, %3, %6;\n\t"
      "addc.cc.u32 %1, %4, %7;\n\t"
      "addc.u32    %2, %5, %8;"
      : "=&r"(a), "=&r"(b), "=&r"(c)
      : "r"(x.a), "r"(x.b), "r"(x.c), "r"(y.a), "r"(y.b), "r"(y.c));
  if (c > N2_C || (c == N2_C && (b > N1_C || (b == N1_C && a >= N0_C)))) {
    u32 ra, rb, rc;
    asm("sub.cc.u32  %0, %3, %6;\n\t"
        "subc.cc.u32 %1, %4, %7;\n\t"
        "subc.u32    %2, %5, %8;"
        : "=&r"(ra), "=&r"(rb), "=&r"(rc)
        : "r"(a), "r"(b), "r"(c), "r"(N0_C), "r"(N1_C), "r"(N2_C));
    return {ra, rb, rc};
  }
  return {a, b, c};
}

__device__ __forceinline__ fe fneg_n(fe x) {
  if ((x.a | x.b | x.c) == 0u) return {0u, 0u, 0u};
  u32 a, b, c;
  asm("sub.cc.u32  %0, %3, %6;\n\t"
      "subc.cc.u32 %1, %4, %7;\n\t"
      "subc.u32    %2, %5, %8;"
      : "=&r"(a), "=&r"(b), "=&r"(c)
      : "r"(N0_C), "r"(N1_C), "r"(N2_C), "r"(x.a), "r"(x.b), "r"(x.c));
  return {a, b, c};
}

__device__ __forceinline__ fe red1(u32 a, u32 b, u32 c) {
  // Conditional subtract P = (0xFFFFFFBF, 0xFFFFFFFF, 0x0000FFFF)
  if (c > P2_C || (c == P2_C && (b == P1_C && a >= P0_C))) {
    u32 ra, rb, rc;
    asm("sub.cc.u32  %0, %3, %6;\n\t"
        "subc.cc.u32 %1, %4, %7;\n\t"
        "subc.u32    %2, %5, %8;"
        : "=&r"(ra), "=&r"(rb), "=&r"(rc)
        : "r"(a), "r"(b), "r"(c), "r"(P0_C), "r"(P1_C), "r"(P2_C));
    return {ra, rb, rc};
  }
  return {a, b, c};
}

__device__ __forceinline__ fe fadd(fe x, fe y) {
  u32 a, b, c;
  asm("add.cc.u32  %0, %3, %6;\n\t"
      "addc.cc.u32 %1, %4, %7;\n\t"
      "addc.u32    %2, %5, %8;"
      : "=&r"(a), "=&r"(b), "=&r"(c)
      : "r"(x.a), "r"(x.b), "r"(x.c), "r"(y.a), "r"(y.b), "r"(y.c));
  if (c >= 0x10000u) {
    u32 ov = (c >> 16) * 65u;
    c &= 0xFFFFu;
    asm("add.cc.u32  %0, %0, %3;\n\t"
        "addc.cc.u32 %1, %1, 0;\n\t"
        "addc.u32    %2, %2, 0;"
        : "+r"(a), "+r"(b), "+r"(c) : "r"(ov));
  }
  return red1(a, b, c);
}

__device__ __forceinline__ fe fsub(fe x, fe y) {
  u32 a, b, c, borrow;
  asm("sub.cc.u32  %0, %4, %7;\n\t"
      "subc.cc.u32 %1, %5, %8;\n\t"
      "subc.cc.u32 %2, %6, %9;\n\t"
      "subc.u32    %3, 0, 0;"
      : "=&r"(a), "=&r"(b), "=&r"(c), "=&r"(borrow)
      : "r"(x.a), "r"(x.b), "r"(x.c), "r"(y.a), "r"(y.b), "r"(y.c));
  if (borrow) {
    asm("add.cc.u32  %0, %0, %3;\n\t"
        "addc.cc.u32 %1, %1, %4;\n\t"
        "addc.u32    %2, %2, %5;"
        : "+r"(a), "+r"(b), "+r"(c)
        : "r"(P0_C), "r"(P1_C), "r"(P2_C));
  }
  return {a, b, c};
}

__device__ __forceinline__ fe fmul(fe x, fe y) {
  u32 r0, r1, r2, r3, r4;
  // 3x3 schoolbook multiply in 32-bit IMAD PTX (x.c, y.c < 2^16 -> product < 2^160)
  asm("mul.lo.u32      %0, %5, %8;\n\t"
      "mul.hi.u32      %1, %5, %8;\n\t"
      "mad.lo.cc.u32   %1, %5, %9, %1;\n\t"
      "madc.hi.u32     %2, %5, %9, 0;\n\t"
      "mad.lo.cc.u32   %2, %5, %10, %2;\n\t"
      "madc.hi.u32     %3, %5, %10, 0;\n\t"
      "mad.lo.cc.u32   %1, %6, %8, %1;\n\t"
      "madc.hi.cc.u32  %2, %6, %8, %2;\n\t"
      "madc.hi.cc.u32  %3, %6, %9, %3;\n\t"
      "addc.u32        %4, 0, 0;\n\t"
      "mad.lo.cc.u32   %2, %6, %9, %2;\n\t"
      "madc.lo.cc.u32  %3, %6, %10, %3;\n\t"
      "madc.hi.u32     %4, %6, %10, %4;\n\t"
      "mad.lo.cc.u32   %2, %7, %8, %2;\n\t"
      "madc.hi.cc.u32  %3, %7, %8, %3;\n\t"
      "addc.u32        %4, %4, 0;\n\t"
      "mad.lo.cc.u32   %3, %7, %9, %3;\n\t"
      "madc.hi.u32     %4, %7, %9, %4;\n\t"
      "mad.lo.u32      %4, %7, %10, %4;"
      : "=&r"(r0), "=&r"(r1), "=&r"(r2), "=&r"(r3), "=&r"(r4)
      : "r"(x.a), "r"(x.b), "r"(x.c), "r"(y.a), "r"(y.b), "r"(y.c));
  // Split at bit 80: lo = (r0, r1, r2 & 0xFFFF), hi = (r2>>16 | r3<<16, r3>>16 | r4<<16, r4>>16)
  u32 hi0 = __funnelshift_r(r2, r3, 16);
  u32 hi1 = __funnelshift_r(r3, r4, 16);
  u32 hi2 = r4 >> 16;
  u32 lo2 = r2 & 0xFFFFu;
  u32 c65 = 65u;
  asm("mad.lo.cc.u32   %0, %3, %6, %0;\n\t"
      "madc.hi.cc.u32  %1, %3, %6, %1;\n\t"
      "madc.hi.u32     %2, %4, %6, %2;\n\t"
      "mad.lo.cc.u32   %1, %4, %6, %1;\n\t"
      "madc.lo.u32     %2, %5, %6, %2;"
      : "+r"(r0), "+r"(r1), "+r"(lo2)
      : "r"(hi0), "r"(hi1), "r"(hi2), "r"(c65));
  // Fold overflow above bit 80 (lo2 >> 16 <= 67)
  u32 ov = (lo2 >> 16) * 65u;
  lo2 &= 0xFFFFu;
  asm("add.cc.u32  %0, %0, %3;\n\t"
      "addc.cc.u32 %1, %1, 0;\n\t"
      "addc.u32    %2, %2, 0;"
      : "+r"(r0), "+r"(r1), "+r"(lo2) : "r"(ov));
  if (lo2 >= 0x10000u) {
    u32 ov2 = (lo2 >> 16) * 65u;
    lo2 &= 0xFFFFu;
    asm("add.cc.u32  %0, %0, %3;\n\t"
        "addc.cc.u32 %1, %1, 0;\n\t"
        "addc.u32    %2, %2, 0;"
        : "+r"(r0), "+r"(r1), "+r"(lo2) : "r"(ov2));
  }
  return red1(r0, r1, lo2);
}

__device__ __forceinline__ fe fsqr(fe x) {
  u32 c1, c2, c3, c4, r0, r1, r2, r3, r4;
  // Dedicated 6-product PTX squaring (x.c < 2^16 -> x^2 < 2^160)
  asm("mul.lo.u32      %0, %5, %6;\n\t"
      "mul.hi.u32      %1, %5, %6;\n\t"
      "mad.lo.cc.u32   %1, %5, %7, %1;\n\t"
      "madc.hi.u32     %2, %5, %7, 0;\n\t"
      "mad.lo.cc.u32   %2, %6, %7, %2;\n\t"
      "madc.hi.u32     %3, %6, %7, 0;\n\t"
      "add.cc.u32      %0, %0, %0;\n\t"
      "addc.cc.u32     %1, %1, %1;\n\t"
      "addc.cc.u32     %2, %2, %2;\n\t"
      "addc.u32        %3, %3, %3;\n\t"
      "mul.lo.u32      %4, %5, %5;"
      : "=&r"(c1), "=&r"(c2), "=&r"(c3), "=&r"(c4), "=&r"(r0)
      : "r"(x.a), "r"(x.b), "r"(x.c));
  asm("mad.hi.cc.u32   %0, %4, %4, %7;\n\t"
      "madc.lo.cc.u32  %1, %5, %5, %8;\n\t"
      "madc.hi.cc.u32  %2, %5, %5, %9;\n\t"
      "madc.lo.u32     %3, %6, %6, %10;"
      : "=&r"(r1), "=&r"(r2), "=&r"(r3), "=&r"(r4)
      : "r"(x.a), "r"(x.b), "r"(x.c), "r"(c1), "r"(c2), "r"(c3), "r"(c4));
  u32 hi0 = __funnelshift_r(r2, r3, 16);
  u32 hi1 = __funnelshift_r(r3, r4, 16);
  u32 hi2 = r4 >> 16;
  u32 lo2 = r2 & 0xFFFFu;
  u32 c65 = 65u;
  asm("mad.lo.cc.u32   %0, %3, %6, %0;\n\t"
      "madc.hi.cc.u32  %1, %3, %6, %1;\n\t"
      "madc.hi.u32     %2, %4, %6, %2;\n\t"
      "mad.lo.cc.u32   %1, %4, %6, %1;\n\t"
      "madc.lo.u32     %2, %5, %6, %2;"
      : "+r"(r0), "+r"(r1), "+r"(lo2)
      : "r"(hi0), "r"(hi1), "r"(hi2), "r"(c65));
  u32 ov = (lo2 >> 16) * 65u;
  lo2 &= 0xFFFFu;
  asm("add.cc.u32  %0, %0, %3;\n\t"
      "addc.cc.u32 %1, %1, 0;\n\t"
      "addc.u32    %2, %2, 0;"
      : "+r"(r0), "+r"(r1), "+r"(lo2) : "r"(ov));
  if (lo2 >= 0x10000u) {
    u32 ov2 = (lo2 >> 16) * 65u;
    lo2 &= 0xFFFFu;
    asm("add.cc.u32  %0, %0, %3;\n\t"
        "addc.cc.u32 %1, %1, 0;\n\t"
        "addc.u32    %2, %2, 0;"
        : "+r"(r0), "+r"(r1), "+r"(lo2) : "r"(ov2));
  }
  return red1(r0, r1, lo2);
}
__device__ __forceinline__ fe sqrn(fe x, int n) { for (int i = 0; i < n; i++) x = fsqr(x); return x; }
__device__ __noinline__ fe finv(fe x) { // x^(p-2), p-2 = 2^7*(2^73-1) + 61
  fe e2 = fmul(fsqr(x), x);
  fe e4 = fmul(sqrn(e2, 2), e2);
  fe e8 = fmul(sqrn(e4, 4), e4);
  fe e16 = fmul(sqrn(e8, 8), e8);
  fe e32 = fmul(sqrn(e16, 16), e16);
  fe e64 = fmul(sqrn(e32, 32), e32);
  fe e72 = fmul(sqrn(e64, 8), e8);
  fe e73 = fmul(fsqr(e72), x);
  return fmul(sqrn(e73, 7), fmul(sqrn(e4, 2), x));
}
__device__ __forceinline__ bool iszero(fe x) { return (x.a | x.b | x.c) == 0u; }
__device__ __forceinline__ bool gthalf(fe y) { return y.c > H2_C || (y.c == H2_C && (y.b > H1_C || (y.b == H1_C && y.a > H0_C))); }

// 32-group Parallel Block-Cooperative Inversion across 128 threads (4 warps x 32 lanes):
// All 32 lanes of warp 0 invert their 4-element column group in parallel (3 + 91 + 6 = 100 ops
// critical path vs 161 ops for 16x8 serial-lane-0, zero shuffle tree, 384B less SMEM!).
__device__ __forceinline__ fe block_inv80(fe acc) {
  __shared__ fe s_val[128];
  __shared__ fe s_pre[128];
  const u32 tid = threadIdx.x;
  s_val[tid] = acc;
  __syncthreads();
  if (tid < 32u) {
    fe p = {1u, 0u, 0u};
    #pragma unroll
    for (int j = 0; j < 4; j++) {
      u32 idx = tid + (u32)j * 32u;
      s_pre[idx] = p;
      p = fmul(p, s_val[idx]);
    }
    fe inv = finv(p);
    #pragma unroll
    for (int j = 3; j >= 0; j--) {
      u32 idx = tid + (u32)j * 32u;
      fe orig = s_val[idx];
      s_val[idx] = fmul(inv, s_pre[idx]);
      inv = fmul(inv, orig);
    }
  }
  __syncthreads();
  return s_val[tid];
}

struct Params { u32 T, W, iters, dpmask, maxlen, cap, jmax, woff; };
struct Hit80 { u32 xa, xb, xc, w, j, tab_id, a0, a1, a2, pos; };
struct WState { fe x, y; u32 off, len; };

template<int BUILD_MODE>
__device__ __noinline__ WState restart_reg(u32 *S, u32 NW, u32 w, const u32 *Mt, const u32 *dMa, u32 jmax) {
  u32 *NXA = S + 6 * NW, *NXB = S + 7 * NW, *NXC = S + 8 * NW,
      *NYA = S + 9 * NW, *NYB = S + 10 * NW, *NYC = S + 11 * NW, *J = S + 14 * NW;
  const fe Dx = {__ldg(&Mt[2048 * 6]), __ldg(&Mt[2048 * 6 + 1]), __ldg(&Mt[2048 * 6 + 2])};
  const fe Dy = {__ldg(&Mt[2048 * 6 + 3]), __ldg(&Mt[2048 * 6 + 4]), __ldg(&Mt[2048 * 6 + 5])};
  fe nx = {NXA[w], NXB[w], NXC[w]}, ny = {NYA[w], NYB[w], NYC[w]};
  bool neg_y = gthalf(ny);
  fe cy = neg_y ? fsub({0u, 0u, 0u}, ny) : ny;
  if constexpr (BUILD_MODE) {
    fe na = {S[18 * NW + w], S[19 * NW + w], S[20 * NW + w]};
    fe ca = neg_y ? fneg_n(na) : na;
    S[15 * NW + w] = ca.a; S[16 * NW + w] = ca.b; S[17 * NW + w] = ca.c;
    fe delta = {__ldg(&dMa[2048 * 3]), __ldg(&dMa[2048 * 3 + 1]), __ldg(&dMa[2048 * 3 + 2])};
    fe na2 = fadd_n(na, delta);
    S[18 * NW + w] = na2.a; S[19 * NW + w] = na2.b; S[20 * NW + w] = na2.c;
  }
  fe dd = fsub(Dx, nx);
  if (iszero(dd)) return {nx, cy, DEAD, 0u};
  fe l = fmul(fsub(Dy, ny), finv(dd));
  fe x3 = fsub(fsub(fsqr(l), nx), Dx);
  fe y3 = fsub(fmul(l, fsub(nx, x3)), ny);
  NXA[w] = x3.a; NXB[w] = x3.b; NXC[w] = x3.c; NYA[w] = y3.a; NYB[w] = y3.b; NYC[w] = y3.c;
  u32 j = J[w] + 1u; J[w] = j;
  return {nx, cy, (j >= jmax) ? DEAD : 0u, 0u};
}

__global__ void k_keepalive80(volatile u32 *sink) {
  if (threadIdx.x == 0 && blockIdx.x == 0) *sink = *sink + 1u;
}

// Fast GPU init: given Base[w] = (BETA + (w+woff)*GAMMA)*G (or alpha_s(s)+w*GAMMA for build),
// compute S = (use_q ? Q + Base[w] : Base[w]) and Nx = S + D!
__global__ void k_init_q80(const u32 *__restrict__ B, u32 *__restrict__ S, const u32 *__restrict__ Mt,
                           fe Qx, fe Qy, int use_q, u32 T, u32 W) {
  const u32 gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= T) return;
  const u32 NW = T * W;
  const fe Dx = {Mt[2048 * 6], Mt[2048 * 6 + 1], Mt[2048 * 6 + 2]};
  const fe Dy = {Mt[2048 * 6 + 3], Mt[2048 * 6 + 4], Mt[2048 * 6 + 5]};
  fe pre[16];
  if (use_q) {
    fe acc = {1u, 0u, 0u};
    for (u32 i = 0; i < W; i++) {
      u32 w = i * T + gid;
      pre[i] = acc;
      fe bx = {B[w], B[NW + w], B[2 * NW + w]};
      fe dd = fsub(bx, Qx);
      if (iszero(dd)) dd = {1u, 0u, 0u};
      acc = fmul(acc, dd);
    }
    fe inv = finv(acc);
    for (int i = (int)W - 1; i >= 0; i--) {
      u32 w = (u32)i * T + gid;
      fe bx = {B[w], B[NW + w], B[2 * NW + w]};
      fe by = {B[3 * NW + w], B[4 * NW + w], B[5 * NW + w]};
      fe dd = fsub(bx, Qx);
      if (iszero(dd)) {
        S[12 * NW + w] = DEAD;
      } else {
        fe di = fmul(inv, pre[i]); inv = fmul(inv, dd);
        fe l = fmul(fsub(by, Qy), di);
        fe sx = fsub(fsub(fsqr(l), Qx), bx);
        fe sy = fsub(fmul(l, fsub(Qx, sx)), Qy);
        fe cy = gthalf(sy) ? fsub({0u, 0u, 0u}, sy) : sy;
        S[w] = sx.a; S[NW + w] = sx.b; S[2 * NW + w] = sx.c;
        S[3 * NW + w] = cy.a; S[4 * NW + w] = cy.b; S[5 * NW + w] = cy.c;
        S[6 * NW + w] = sx.a; S[7 * NW + w] = sx.b; S[8 * NW + w] = sx.c;
        S[9 * NW + w] = sy.a; S[10 * NW + w] = sy.b; S[11 * NW + w] = sy.c;
        S[12 * NW + w] = 0u; S[13 * NW + w] = 0u; S[14 * NW + w] = 0u;
      }
    }
  } else {
    for (u32 i = 0; i < W; i++) {
      u32 w = i * T + gid;
      fe sx = {B[w], B[NW + w], B[2 * NW + w]};
      fe sy = {B[3 * NW + w], B[4 * NW + w], B[5 * NW + w]};
      fe cy = gthalf(sy) ? fsub({0u, 0u, 0u}, sy) : sy;
      S[w] = sx.a; S[NW + w] = sx.b; S[2 * NW + w] = sx.c;
      S[3 * NW + w] = cy.a; S[4 * NW + w] = cy.b; S[5 * NW + w] = cy.c;
      S[6 * NW + w] = sx.a; S[7 * NW + w] = sx.b; S[8 * NW + w] = sx.c;
      S[9 * NW + w] = sy.a; S[10 * NW + w] = sy.b; S[11 * NW + w] = sy.c;
      S[12 * NW + w] = 0u; S[13 * NW + w] = 0u; S[14 * NW + w] = 0u;
    }
  }
  // Pass 2: Nx = S + D (batched inversion)
  fe acc = {1u, 0u, 0u};
  for (u32 i = 0; i < W; i++) {
    u32 w = i * T + gid;
    pre[i] = acc;
    if (S[12 * NW + w] == DEAD) continue;
    fe sx = {S[6 * NW + w], S[7 * NW + w], S[8 * NW + w]};
    fe dd = fsub(Dx, sx);
    if (iszero(dd)) dd = {1u, 0u, 0u};
    acc = fmul(acc, dd);
  }
  fe inv = finv(acc);
  for (int i = (int)W - 1; i >= 0; i--) {
    u32 w = (u32)i * T + gid;
    if (S[12 * NW + w] == DEAD) continue;
    fe sx = {S[6 * NW + w], S[7 * NW + w], S[8 * NW + w]};
    fe sy = {S[9 * NW + w], S[10 * NW + w], S[11 * NW + w]};
    fe dd = fsub(Dx, sx);
    if (iszero(dd)) {
      S[12 * NW + w] = DEAD;
    } else {
      fe di = fmul(inv, pre[i]); inv = fmul(inv, dd);
      fe l = fmul(fsub(Dy, sy), di);
      fe nx = fsub(fsub(fsqr(l), sx), Dx);
      fe ny = fsub(fmul(l, fsub(sx, nx)), sy);
      S[6 * NW + w] = nx.a; S[7 * NW + w] = nx.b; S[8 * NW + w] = nx.c;
      S[9 * NW + w] = ny.a; S[10 * NW + w] = ny.b; S[11 * NW + w] = ny.c;
    }
  }
}

// Unified Serve / Build kernel:
// - SMEM s_lpre[128*W] + packed loff/llen + single S pointer + Dx/Dy in restart_reg -> 0 spills!
// - BUILD_MODE=0: uniform block-broadcast stop (zero deadlock!) + zero-copy cross-GPU hStop
// - BUILD_MODE=1: emits every DP record {x.a, x.b, x.c, w, j, 0} to `hits` buffer
static constexpr u32 PACK_DEAD = 0xFFFu;
static __device__ __forceinline__ u32 pack_st(u32 off, u32 len) {
  return (off == DEAD ? PACK_DEAD : (off & 0xFFFu)) | (len << 12);
}

template<int W, int BUILD_MODE>
__global__ void __launch_bounds__(128, 4)
k_serve80(u32 *__restrict__ S, const u32 *__restrict__ Mt, const u32 *__restrict__ dMa,
          const u32 *__restrict__ toff, const u64 *__restrict__ tent,
          volatile u32 *__restrict__ hit_cnt, const volatile u32 *__restrict__ stop_flag,
          Hit80 *__restrict__ hits, Params pr) {
  __shared__ fe s_lpre[128 * W];
  __shared__ u32 s_stop;
  const u32 tid = threadIdx.x;
  const u32 gid = blockIdx.x * blockDim.x + tid;
  const bool active = (gid < pr.T);
  const u32 NW = pr.T * (u32)W;

  fe lx[W], ly[W];
  u32 lst[W]; // bits 0..11 = off (0xFFF = DEAD), bits 12..31 = len
  if (active) {
    #pragma unroll
    for (int i = 0; i < W; i++) {
      u32 w = (u32)i * pr.T + gid;
      lx[i] = {S[w], S[NW + w], S[2 * NW + w]};
      ly[i] = {S[3 * NW + w], S[4 * NW + w], S[5 * NW + w]};
      lst[i] = pack_st(S[12 * NW + w], S[13 * NW + w]);
    }
  }

  for (u32 it = 0; it < pr.iters; it++) {
    if (!BUILD_MODE && (it & 15u) == 0u) {
      if (tid == 0u) s_stop = (*hit_cnt != 0u) || (stop_flag != nullptr && *stop_flag != 0u);
      __syncthreads();
      if (s_stop) break;
    }
    fe acc = {1u, 0u, 0u};
    u32 skip_mask = 0u;
    if (active) {
      #pragma unroll
      for (int i = 0; i < W; i++) {
        u32 off = lst[i] & 0xFFFu;
        if (off == PACK_DEAD) { skip_mask |= (1u << i); continue; }
        u32 k = ((lx[i].b >> 8) + off) & 2047u;
        fe mx = {__ldg(&Mt[k * 6]), __ldg(&Mt[k * 6 + 1]), __ldg(&Mt[k * 6 + 2])};
        fe dd = fsub(mx, lx[i]);
        if (iszero(dd)) {
          skip_mask |= (1u << i);
          WState ns = restart_reg<BUILD_MODE>(S, NW, (u32)i * pr.T + gid, Mt, dMa, pr.jmax);
          lx[i] = ns.x; ly[i] = ns.y; lst[i] = pack_st(ns.off, ns.len);
          continue;
        }
        s_lpre[i * 128 + tid] = acc;
        acc = fmul(acc, dd);
      }
    }
    fe inv = block_inv80(acc);
    if (!active) continue;
    #pragma unroll
    for (int i = W - 1; i >= 0; i--) {
      if (skip_mask & (1u << i)) continue;
      u32 w = (u32)i * pr.T + gid;
      u32 st = lst[i];
      u32 off = st & 0xFFFu;
      fe x = lx[i], y = ly[i];
      u32 k = ((x.b >> 8) + off) & 2047u;
      fe mx = {__ldg(&Mt[k * 6]), __ldg(&Mt[k * 6 + 1]), __ldg(&Mt[k * 6 + 2])};
      fe my = {__ldg(&Mt[k * 6 + 3]), __ldg(&Mt[k * 6 + 4]), __ldg(&Mt[k * 6 + 5])};
      fe dd = fsub(mx, x);
      fe di = fmul(inv, s_lpre[i * 128 + tid]); inv = fmul(inv, dd);
      fe lam = fmul(fsub(my, y), di);
      fe x3 = fsub(fsub(fsqr(lam), x), mx);
      if (((x3.b >> 8) & 2047u) == k) {
        off++;
        if (off >= 2048u) {
          WState ns = restart_reg<BUILD_MODE>(S, NW, w, Mt, dMa, pr.jmax);
          lx[i] = ns.x; ly[i] = ns.y; lst[i] = pack_st(ns.off, ns.len);
        } else lst[i] = (st & ~0xFFFu) | off;
        continue;
      }
      fe y3 = fsub(fmul(lam, fsub(x, x3)), y);
      bool neg_y = gthalf(y3);
      if (neg_y) y3 = fsub({0u, 0u, 0u}, y3);
      lx[i] = x3; ly[i] = y3;
      fe a_cur = {0u, 0u, 0u};
      if constexpr (BUILD_MODE) {
        a_cur = {S[15 * NW + w], S[16 * NW + w], S[17 * NW + w]};
        fe ma = {__ldg(&dMa[k * 3]), __ldg(&dMa[k * 3 + 1]), __ldg(&dMa[k * 3 + 2])};
        a_cur = fadd_n(a_cur, ma);
        if (neg_y) a_cur = fneg_n(a_cur);
      }
      if ((x3.a & pr.dpmask) == 0u) {
        if constexpr (BUILD_MODE) {
          u32 idx = atomicAdd((u32 *)hit_cnt, 1u);
          if (idx < pr.cap) hits[idx] = {x3.a, x3.b, x3.c, w, S[14 * NW + w], 0u, a_cur.a, a_cur.b, a_cur.c, 0u};
        } else if (toff && tent) {
          u64 key = ((u64)x3.a >> 16) | ((u64)x3.b << 16) | ((u64)x3.c << 48);
          u32 b = (u32)(key >> (64 - BB));
          u32 mid = (u32)(key >> (64 - BB - 32));
          u32 lo = __ldg(&toff[b]), hi = __ldg(&toff[b + 1u]);
          // Overflow-safe binary search within sorted bucket (safe for >16 GB tables!)
          while (lo < hi) {
            u32 m = lo + ((hi - lo) >> 1);
            if ((u32)(__ldg(&tent[m]) >> 32) < mid) lo = m + 1u;
            else hi = m;
          }
          u32 end = __ldg(&toff[b + 1u]);
          for (u32 pos = lo; pos < end; pos++) {
            u64 e = __ldg(&tent[pos]);
            if ((u32)(e >> 32) != mid) break;
            u32 idx = atomicAdd((u32 *)hit_cnt, 1u);
            if (idx < pr.cap) hits[idx] = {x3.a, x3.b, x3.c, w + pr.woff, S[14 * NW + w], (u32)e, 0u, 0u, 0u, pos};
          }
        }
        WState ns = restart_reg<BUILD_MODE>(S, NW, w, Mt, dMa, pr.jmax);
        lx[i] = ns.x; ly[i] = ns.y; lst[i] = pack_st(ns.off, ns.len);
      } else {
        if constexpr (BUILD_MODE) {
          S[15 * NW + w] = a_cur.a; S[16 * NW + w] = a_cur.b; S[17 * NW + w] = a_cur.c;
        }
        u32 len = (st >> 12) + 1u;
        if (len >= pr.maxlen) {
          WState ns = restart_reg<BUILD_MODE>(S, NW, w, Mt, dMa, pr.jmax);
          lx[i] = ns.x; ly[i] = ns.y; lst[i] = pack_st(ns.off, ns.len);
        } else lst[i] = len << 12; // off = 0
      }
    }
  }
  if (active) {
    #pragma unroll
    for (int i = 0; i < W; i++) {
      u32 w = (u32)i * pr.T + gid;
      S[w] = lx[i].a; S[NW + w] = lx[i].b; S[2 * NW + w] = lx[i].c;
      S[3 * NW + w] = ly[i].a; S[4 * NW + w] = ly[i].b; S[5 * NW + w] = ly[i].c;
      u32 off = lst[i] & 0xFFFu;
      S[12 * NW + w] = (off == PACK_DEAD) ? DEAD : off;
      S[13 * NW + w] = lst[i] >> 12;
    }
  }
}

static void launch_serve80(u32 grid, u32 blk, u32 *dS, const u32 *dM,
                           const u32 *dToff, const u64 *dTent, volatile u32 *dHitCnt,
                           const volatile u32 *dStop, Hit80 *dHits, Params pr) {
  if (pr.W == 1u) k_serve80<1, 0><<<grid, blk>>>(dS, dM, NULL, dToff, dTent, dHitCnt, dStop, dHits, pr);
  else if (pr.W == 2u) k_serve80<2, 0><<<grid, blk>>>(dS, dM, NULL, dToff, dTent, dHitCnt, dStop, dHits, pr);
  else if (pr.W == 4u) k_serve80<4, 0><<<grid, blk>>>(dS, dM, NULL, dToff, dTent, dHitCnt, dStop, dHits, pr);
  else k_serve80<8, 0><<<grid, blk>>>(dS, dM, NULL, dToff, dTent, dHitCnt, dStop, dHits, pr);
}

__global__ void k_ftest80(const u32 *in, u32 *out, int n) {
  int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= n) return;
  fe a = {in[i * 6], in[i * 6 + 1], in[i * 6 + 2]}, b = {in[i * 6 + 3], in[i * 6 + 4], in[i * 6 + 5]};
  fe r[5] = {fmul(a, b), fsub(a, b), fadd(a, b), finv(a), fsqr(a)};
  for (int j = 0; j < 5; j++) { out[i * 15 + j * 3] = r[j].a; out[i * 15 + j * 3 + 1] = r[j].b; out[i * 15 + j * 3 + 2] = r[j].c; }
}

// ---- table + optional sidecar (12 bytes/entry: full 80-bit scalar a + x byte 2 -> <1ms replay!) ----
struct thdr { u64 magic, n, bbits, dpbits; };
struct rawrec { u64 key; u32 id; u32 a2; u64 a01; }; // 24 bytes
struct SideRec { u32 a0, a1, a2_x8; }; // 12 bytes: a_lo, a_mid, (a_hi & 0xFFFF) | ((x>>16 & 0xFF) << 16)
static u32 *h_toff; static u64 *h_tent; static SideRec *h_side; static u64 h_tn;
static int load_table(const char *path) {
  FILE *f = fopen(path, "rb"); if (!f) return 0;
  thdr h;
  if (fread(&h, sizeof h, 1, f) != 1 || h.magic != 0x5437384F504C4345ULL || h.bbits != BB || h.dpbits != DPB || h.n == 0 || h.n >= (1ULL << 32)) { fclose(f); return 0; }
  h_tn = h.n;
  const size_t nb = (size_t)1 << BB;
  h_toff = (u32 *)malloc((nb + 1) * 4);
  h_tent = (u64 *)malloc(h_tn * 8);
  if (!h_toff || !h_tent || fread(h_toff, 4, nb + 1, f) != nb + 1 || fread(h_tent, 8, h_tn, f) != h_tn) {
    free(h_toff); free(h_tent); h_toff = nullptr; h_tent = nullptr; fclose(f); return 0;
  }
  fclose(f);
  if (h_toff[0] != 0u || h_toff[nb] != (u32)h_tn) {
    fprintf(stderr, "pre80: corrupt table offsets in %s\n", path);
    free(h_toff); free(h_tent); h_toff = nullptr; h_tent = nullptr; return 0;
  }
  for (size_t b = 0; b < nb; b++) {
    if (h_toff[b] > h_toff[b + 1]) {
      fprintf(stderr, "pre80: non-monotonic table offsets in %s\n", path);
      free(h_toff); free(h_tent); h_toff = nullptr; h_tent = nullptr; return 0;
    }
  }
  // Load optional <path>.sidecar into host RAM if present and exact size
  char spath[4096]; snprintf(spath, sizeof spath, "%s.sidecar", path);
  FILE *sf = fopen(spath, "rb");
  if (sf) {
    fseeko(sf, 0, SEEK_END);
    u64 sbytes = (u64)ftello(sf);
    fseeko(sf, 0, SEEK_SET);
    if (sbytes == h_tn * sizeof(SideRec)) {
      h_side = (SideRec *)malloc(sbytes);
      if (h_side && fread(h_side, sizeof(SideRec), h_tn, sf) == h_tn) {
        fprintf(stderr, "pre80: loaded sidecar %s (%.2f GB) -> instant table lookup!\n", spath, (double)sbytes / 1e9);
      } else { free(h_side); h_side = nullptr; }
    }
    fclose(sf);
  }
  return 1;
}

struct DevCtx {
  int dev; u32 T, W, NW, woff;
  u32 *dB, *dS, *dM, *dToff, *dHitCnt, *dSink;
  u64 *dTent;
  Hit80 *dHits, *hHits;
};

static void init_dev(DevCtx &c, int dev, u32 T, u32 W, u32 woff, const u32 *hM) {
  c.dev = dev; c.T = T; c.W = W; c.NW = T * W; c.woff = woff;
  CK(cudaSetDevice(dev));
  CK(cudaMalloc(&c.dM, (R + 1) * 6 * 4));
  CK(cudaMemcpy(c.dM, hM, (R + 1) * 6 * 4, cudaMemcpyHostToDevice));
  CK(cudaMalloc(&c.dToff, (((size_t)1 << BB) + 1) * 4));
  CK(cudaMemcpy(c.dToff, h_toff, (((size_t)1 << BB) + 1) * 4, cudaMemcpyHostToDevice));
  CK(cudaMalloc(&c.dTent, h_tn * 8));
  CK(cudaMemcpy(c.dTent, h_tent, h_tn * 8, cudaMemcpyHostToDevice));
  CK(cudaMalloc(&c.dB, (size_t)c.NW * 6 * 4));
  CK(cudaMalloc(&c.dS, (size_t)c.NW * 15 * 4));
  CK(cudaMalloc(&c.dHitCnt, sizeof(u32)));
  CK(cudaMalloc(&c.dSink, sizeof(u32))); CK(cudaMemset(c.dSink, 0, sizeof(u32)));
  CK(cudaMalloc(&c.dHits, 1024 * sizeof(Hit80)));
  CK(cudaMallocHost(&c.hHits, 1024 * sizeof(Hit80)));

  u32 *hB = (u32 *)malloc((size_t)c.NW * 6 * 4);
  u128 base = addn(BETA, mulnn(GAMMA, woff));
  pt cur = mul(base, G), step = mul(GAMMA, G);
  for (u32 w = 0; w < c.NW; w++) {
    u32 lx[3], ly[3]; tolimbs(cur.x, lx); tolimbs(cur.y, ly);
    hB[w] = lx[0]; hB[c.NW + w] = lx[1]; hB[2 * c.NW + w] = lx[2];
    hB[3 * c.NW + w] = ly[0]; hB[4 * c.NW + w] = ly[1]; hB[5 * c.NW + w] = ly[2];
    cur = add(cur, step);
  }
  CK(cudaMemcpy(c.dB, hB, (size_t)c.NW * 6 * 4, cudaMemcpyHostToDevice));
  free(hB);
  // Warm up CUDA context + clocks
  pt Qw = mul(0x123456789ULL, G);
  u32 qlx[3], qly[3]; tolimbs(Qw.x, qlx); tolimbs(Qw.y, qly);
  u32 blk = 128u, grid = (c.T + blk - 1u) / blk;
  k_init_q80<<<grid, blk>>>(c.dB, c.dS, c.dM, {qlx[0], qlx[1], qlx[2]}, {qly[0], qly[1], qly[2]}, 1, c.T, c.W);
  CK(cudaMemset(c.dHitCnt, 0, sizeof(u32)));
  Params pr = {c.T, c.W, 16u, (u32)dpmask, MAXLEN, 1024u, 0xFFFFFFFFu, c.woff};
  launch_serve80(grid, blk, c.dS, c.dM, c.dToff, c.dTent, c.dHitCnt, NULL, c.dHits, pr);
  CK(cudaDeviceSynchronize());
}

static u128 solve_multi(std::vector<DevCtx> &ctxs, pt Q_in, volatile u32 *hStop, double *ms_out) {
  Q = Q_in;
  if (Q.inf || !mul(N, Q).inf) return 0; // reject off-curve / wrong-subgroup Q
  u32 qlx[3], qly[3]; tolimbs(Q.x, qlx); tolimbs(Q.y, qly);
  fe dQx = {qlx[0], qlx[1], qlx[2]}, dQy = {qly[0], qly[1], qly[2]};
  double ts = now_s();
  std::atomic<int> found{0};
  if (hStop) *hStop = 0u;
  u128 ans_d = 0;
  std::vector<std::thread> wth;
  for (size_t i = 0; i < ctxs.size(); i++) {
    wth.emplace_back([&, i]() {
      DevCtx &c = ctxs[i];
      CK(cudaSetDevice(c.dev));
      u32 *dStop = nullptr;
      if (hStop) CK(cudaHostGetDevicePointer(&dStop, (void *)hStop, 0));
      u32 blk = 128u, grid = (c.T + blk - 1u) / blk;
      double t_init0 = now_s();
      k_init_q80<<<grid, blk>>>(c.dB, c.dS, c.dM, dQx, dQy, 1, c.T, c.W);
      CK(cudaDeviceSynchronize());
      double init_ms = (now_s() - t_init0) * 1e3;
      double t_gpu0 = now_s();
      Params pr = {c.T, c.W, 64u, (u32)dpmask, MAXLEN, 1024u, 0xFFFFFFFFu, c.woff};
      while (!found.load(std::memory_order_relaxed)) {
        CK(cudaMemset(c.dHitCnt, 0, sizeof(u32)));
        launch_serve80(grid, blk, c.dS, c.dM, c.dToff, c.dTent, c.dHitCnt, dStop, c.dHits, pr);
        u32 n = 0;
        CK(cudaMemcpy(&n, c.dHitCnt, sizeof(u32), cudaMemcpyDeviceToHost));
        if (n > 1024u) n = 1024u;
        if (n) {
          CK(cudaMemcpy(c.hHits, c.dHits, n * sizeof(Hit80), cudaMemcpyDeviceToHost));
          for (u32 h = 0; h < n && !found.load(std::memory_order_relaxed); h++) {
            double t_rep0 = now_s();
            u128 x = fromlimbs(c.hHits[h].xa, c.hHits[h].xb, c.hHits[h].xc);
            u128 xt = 0, L = 0, bt = 0, xq = 0, aq = 0, bq = 0;
            int ok_t = 0, ok_q = 0;
            if (h_side) {
              SideRec sr = h_side[c.hHits[h].pos];
              if (((sr.a2_x8 >> 16) & 0xFFu) != (u32)((x >> 16) & 0xFFu)) continue; // 50ns false-hit reject!
              L = fromlimbs(sr.a0, sr.a1, sr.a2_x8 & 0xFFFFu);
              xt = x; ok_t = 1;
              ok_q = replay(q_scalar(c.hHits[h].w, c.hHits[h].j), 1, &xq, &aq, &bq);
            } else {
              u128 t_sc = table_scalar(c.hHits[h].tab_id);
              u128 q_sc = q_scalar(c.hHits[h].w, c.hHits[h].j);
              std::thread rt([&]() { ok_t = replay(t_sc, 0, &xt, &L, &bt); });
              ok_q = replay(q_sc, 1, &xq, &aq, &bq);
              rt.join();
            }
            double rep_ms = (now_s() - t_rep0) * 1e3;
            if (!ok_t || xt != x || !ok_q || xq != x) continue;
            for (int sg = 0; sg < 2; sg++) {
              u128 cand = mulnn(subn(sg ? negn(L) : L, aq), bq == 1 ? 1 : N - 1);
              pt T2 = mul(cand, G);
              if (!T2.inf && T2.x == Q.x && T2.y == Q.y) {
                if (found.exchange(1) == 0) {
                  ans_d = cand;
                  if (hStop) *hStop = 1u;
                  fprintf(stderr, "pre80[dev %d]: init=%.1fms gpu=%.1fms replay=%.1fms total=%.1fms\n",
                          c.dev, init_ms, (t_rep0 - t_gpu0) * 1e3, rep_ms, (now_s() - ts) * 1e3);
                }
                return;
              }
            }
          }
        }
      }
    });
  }
  for (auto &th : wth) th.join();
  if (ms_out) *ms_out = (now_s() - ts) * 1e3;
  return found.load() ? ans_d : 0;
}

int main(int argc, char **argv) {
  setvbuf(stderr, NULL, _IOLBF, 0);
  if (argc < 2) {
    fprintf(stderr, "usage: pre80 fieldtest|bench [dev]\n"
                    "       pre80 build <out.raw> <start_sess> <num_sess> [dev]\n"
                    "       pre80 finalize <in1.raw> [in2.raw ...] <out.bin>\n"
                    "       pre80 selftest|serve <table> [--devs 0,1,...] [--T 87040] [--W 8]\n");
    return 1;
  }
  setup_curve();
  if (!mul(N, G).inf) { fprintf(stderr, "bad curve\n"); return 1; }

  if (!strcmp(argv[1], "fieldtest")) {
    int dev = argc > 2 ? atoi(argv[2]) : 0;
    CK(cudaSetDevice(dev));
    const int n = 1 << 16;
    u32 *in, *out; CK(cudaMallocManaged(&in, n * 6 * 4)); CK(cudaMallocManaged(&out, n * 15 * 4));
    u128 *va = (u128 *)malloc(n * 16), *vb = (u128 *)malloc(n * 16); u64 st = 12345;
    for (int i = 0; i < n; i++) {
      va[i] = ((((u128)splitmix_r(&st)) << 64) | splitmix_r(&st)) % P;
      vb[i] = ((((u128)splitmix_r(&st)) << 64) | splitmix_r(&st)) % P;
      if (i < 4) { va[i] = i < 2 ? P - 1 - i : i; vb[i] = i & 1 ? P - 1 : 0; }
      if (!va[i]) va[i] = 1;
      tolimbs(va[i], in + i * 6); tolimbs(vb[i], in + i * 6 + 3);
    }
    k_ftest80<<<(n + 255) / 256, 256>>>(in, out, n); CK(cudaDeviceSynchronize());
    int bad = 0;
    for (int i = 0; i < n; i++) {
      u128 ex[5] = {mulm(va[i], vb[i]), subm(va[i], vb[i]), addm(va[i], vb[i]), invm(va[i]), mulm(va[i], va[i])};
      for (int j = 0; j < 5; j++) if (fromlimbs(out[i * 15 + j * 3], out[i * 15 + j * 3 + 1], out[i * 15 + j * 3 + 2]) != ex[j]) bad++;
    }
    printf("pre80 fieldtest: %d mismatches -> %s\n", bad, bad ? "BROKEN" : "ok");
    return bad != 0;
  }

  if (!strcmp(argv[1], "bench")) {
    int dev = argc > 2 ? atoi(argv[2]) : 0;
    u32 T = getenv("PRE80_T") ? (u32)atoi(getenv("PRE80_T")) : 87040u;
    u32 W = getenv("PRE80_W") ? (u32)atoi(getenv("PRE80_W")) : 8u;
    if (W != 1u && W != 2u && W != 4u && W != 8u) W = 8u;
    CK(cudaSetDevice(dev));
    u32 *hM = (u32 *)malloc((R + 1) * 6 * 4);
    for (int k = 0; k < R; k++) { tolimbs(Mx[k], hM + k * 6); tolimbs(My[k], hM + k * 6 + 3); }
    tolimbs(Dpt_x, hM + R * 6); tolimbs(Dpt_y, hM + R * 6 + 3);
    u32 NW = T * W;
    u32 *dM, *dB, *dS, *dHitCnt; Hit80 *dHits;
    CK(cudaMalloc(&dM, (R + 1) * 6 * 4)); CK(cudaMemcpy(dM, hM, (R + 1) * 6 * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dB, (size_t)NW * 6 * 4)); CK(cudaMalloc(&dS, (size_t)NW * 15 * 4));
    CK(cudaMalloc(&dHitCnt, sizeof(u32))); CK(cudaMemset(dHitCnt, 0, sizeof(u32)));
    CK(cudaMalloc(&dHits, 1024 * sizeof(Hit80)));
    u32 *hB = (u32 *)malloc((size_t)NW * 6 * 4);
    pt cur = mul(BETA, G), step = mul(GAMMA, G);
    for (u32 w = 0; w < NW; w++) {
      u32 lx[3], ly[3]; tolimbs(cur.x, lx); tolimbs(cur.y, ly);
      hB[w] = lx[0]; hB[NW + w] = lx[1]; hB[2 * NW + w] = lx[2];
      hB[3 * NW + w] = ly[0]; hB[4 * NW + w] = ly[1]; hB[5 * NW + w] = ly[2];
      cur = add(cur, step);
    }
    CK(cudaMemcpy(dB, hB, (size_t)NW * 6 * 4, cudaMemcpyHostToDevice)); free(hB);
    pt Qb = mul(0x123456789abcdefULL, G);
    u32 qlx[3], qly[3]; tolimbs(Qb.x, qlx); tolimbs(Qb.y, qly);
    u32 blk = 128u, grid = (T + blk - 1u) / blk;
    k_init_q80<<<grid, blk>>>(dB, dS, dM, {qlx[0], qlx[1], qlx[2]}, {qly[0], qly[1], qly[2]}, 1, T, W);
    CK(cudaDeviceSynchronize());
    Params pr = {T, W, 512u, (u32)dpmask, MAXLEN, 1024u, 0xFFFFFFFFu, 0u};
    launch_serve80(grid, blk, dS, dM, NULL, NULL, dHitCnt, NULL, dHits, pr);
    CK(cudaDeviceSynchronize());
    double t0 = now_s();
    int launches = 20;
    for (int i = 0; i < launches; i++)
      launch_serve80(grid, blk, dS, dM, NULL, NULL, dHitCnt, NULL, dHits, pr);
    CK(cudaDeviceSynchronize());
    double el = now_s() - t0;
    double steps = (double)launches * (double)pr.iters * (double)NW;
    printf("pre80 bench (dev=%d T=%u W=%u): %.2f Gsteps/s (%.2f ms/launch)\n",
           dev, T, W, steps / el / 1e9, el * 1e3 / launches);
    return 0;
  }

  if (!strcmp(argv[1], "build")) {
    if (argc < 5) { fprintf(stderr, "usage: pre80 build <out.raw> <start_sess> <num_sess> [dev]\n"); return 1; }
    const char *raw_path = argv[2];
    u32 start_s = (u32)atoi(argv[3]), num_s = (u32)atoi(argv[4]);
    int dev = argc > 5 ? atoi(argv[5]) : 0;
    if (start_s + num_s > 16u) { fprintf(stderr, "session range exceeds 16\n"); return 1; }
    CK(cudaSetDevice(dev));
    const u32 T = 32768u, W = 8u, NW = T * W; // NW = 262,144 = exact 18-bit w space!
    const u32 cap = 1u << 21; // 2M DP buffer per launch
    u32 *hM = (u32 *)malloc((R + 1) * 6 * 4);
    for (int k = 0; k < R; k++) { tolimbs(Mx[k], hM + k * 6); tolimbs(My[k], hM + k * 6 + 3); }
    tolimbs(Dpt_x, hM + R * 6); tolimbs(Dpt_y, hM + R * 6 + 3);
    u32 *hMa = (u32 *)malloc((R + 1) * 3 * 4);
    for (int k = 0; k < R; k++) tolimbs(Ma[k], hMa + k * 3);
    tolimbs(DELTA, hMa + R * 3);
    u32 *dM, *dMa, *dB, *dS, *dHitCnt; Hit80 *dHits, *hHits;
    CK(cudaMalloc(&dM, (R + 1) * 6 * 4)); CK(cudaMemcpy(dM, hM, (R + 1) * 6 * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dMa, (R + 1) * 3 * 4)); CK(cudaMemcpy(dMa, hMa, (R + 1) * 3 * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dB, (size_t)NW * 6 * 4)); CK(cudaMalloc(&dS, (size_t)NW * 21 * 4));
    CK(cudaMalloc(&dHitCnt, sizeof(u32)));
    CK(cudaMalloc(&dHits, (size_t)cap * sizeof(Hit80)));
    CK(cudaMallocHost(&hHits, (size_t)cap * sizeof(Hit80)));
    u32 *hB = (u32 *)malloc((size_t)NW * 6 * 4);
    u32 *hA = (u32 *)malloc((size_t)NW * 6 * 4);
    u32 *hOff = (u32 *)malloc((size_t)NW * 4);
    rawrec *rbuf = (rawrec *)malloc((size_t)cap * sizeof(rawrec));
    if (FILE *chk = fopen(raw_path, "rb")) {
      fclose(chk);
      fprintf(stderr, "pre80 build: %s already exists; refusing to overwrite (remove or pick a new shard path)\n", raw_path);
      return 1;
    }
    FILE *rf = fopen(raw_path, "wb");
    if (!rf) { perror(raw_path); return 1; }
    setvbuf(rf, NULL, _IOFBF, 16u << 20);
    double t0 = now_s(), last = t0;
    u64 total_dps = 0, total_steps = 0;
    int checked = 0;
    u32 blk = 128u, grid = (T + blk - 1u) / blk;
    Params pr = {T, W, 2048u, (u32)dpmask, MAXLEN, cap, JMAX, 0u};
    for (u32 s = start_s; s < start_s + num_s; s++) {
      u128 cur_a = alpha_s(s);
      pt cur = mul(cur_a, G), step = mul(GAMMA, G);
      for (u32 w = 0; w < NW; w++) {
        u32 lx[3], ly[3], la[3], lna[3];
        tolimbs(cur.x, lx); tolimbs(cur.y, ly);
        u128 ca = (cur.y > HALFP) ? negn(cur_a) : cur_a;
        u128 na = addn(cur_a, DELTA);
        tolimbs(ca, la); tolimbs(na, lna);
        hB[w] = lx[0]; hB[NW + w] = lx[1]; hB[2 * NW + w] = lx[2];
        hB[3 * NW + w] = ly[0]; hB[4 * NW + w] = ly[1]; hB[5 * NW + w] = ly[2];
        hA[w] = la[0]; hA[NW + w] = la[1]; hA[2 * NW + w] = la[2];
        hA[3 * NW + w] = lna[0]; hA[4 * NW + w] = lna[1]; hA[5 * NW + w] = lna[2];
        cur = add(cur, step); cur_a = addn(cur_a, GAMMA);
      }
      CK(cudaMemcpy(dB, hB, (size_t)NW * 6 * 4, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(dS + 15 * NW, hA, (size_t)NW * 6 * 4, cudaMemcpyHostToDevice));
      k_init_q80<<<grid, blk>>>(dB, dS, dM, {0u, 0u, 0u}, {0u, 0u, 0u}, 0, T, W);
      CK(cudaDeviceSynchronize());
      fprintf(stderr, "[dev %d] session %u started (%u walkers x %u trails, sidecar scalars ON)\n", dev, s, NW, JMAX);
      for (int iter = 0; ; iter++) {
        CK(cudaMemset(dHitCnt, 0, sizeof(u32)));
        k_serve80<8, 1><<<grid, blk>>>(dS, dM, dMa, NULL, NULL, dHitCnt, NULL, dHits, pr);
        u32 n = 0;
        CK(cudaMemcpy(&n, dHitCnt, sizeof(u32), cudaMemcpyDeviceToHost));
        if (n > cap) { fprintf(stderr, "[dev %d] WARNING DP buffer overflow %u > %u\n", dev, n, cap); n = cap; }
        total_steps += (u64)NW * pr.iters;
        if (n) {
          CK(cudaMemcpy(hHits, dHits, (size_t)n * sizeof(Hit80), cudaMemcpyDeviceToHost));
          for (u32 i = 0; i < n; i++) {
            u128 x = fromlimbs(hHits[i].xa, hHits[i].xb, hHits[i].xc);
            u128 a_gpu = fromlimbs(hHits[i].a0, hHits[i].a1, hHits[i].a2);
            u32 id = (s << 28) | (hHits[i].w << 10) | hHits[i].j;
            rbuf[i] = { (u64)(x >> DPB), id, hHits[i].a2, (u64)hHits[i].a0 | ((u64)hHits[i].a1 << 32) };
            if (checked < 16 || ((total_dps + i) & 0xFFFFFFULL) == 0ULL) {
              u128 xo, ao, bo;
              if (!replay(table_scalar(id), 0, &xo, &ao, &bo) || xo != x || ao != a_gpu) {
                fprintf(stderr, "[dev %d] FATAL REPLAY/SCALAR MISMATCH s=%u w=%u j=%u id=%08x x_ok=%d a_ok=%d\n",
                        dev, s, hHits[i].w, hHits[i].j, id, (int)(xo == x), (int)(ao == a_gpu));
                return 2;
              }
              checked++;
            }
          }
          if (fwrite(rbuf, sizeof(rawrec), n, rf) != n) { perror("fwrite"); return 1; }
          total_dps += n;
        }
        if ((iter & 63) == 63) {
          CK(cudaMemcpy(hOff, dS + 12 * NW, (size_t)NW * 4, cudaMemcpyDeviceToHost));
          u32 live = 0;
          for (u32 w = 0; w < NW; w++) if (hOff[w] != DEAD) live++;
          double now = now_s();
          if (now - last > 15.0) {
            last = now; fflush(rf);
            fprintf(stderr, "[dev %d] s=%u t=%.0fs dps=%llu (%.2fM/s) rate=%.2f Gs/s live=%u/%u\n",
                    dev, s, now - t0, (unsigned long long)total_dps,
                    (double)total_dps / (now - t0) / 1e6,
                    (double)total_steps / (now - t0) / 1e9, live, NW);
          }
          if (live < NW / 20u) break;
        }
      }
      if (fflush(rf) != 0) { perror("fflush"); fclose(rf); return 1; }
    }
    if (fclose(rf) != 0) { perror("fclose"); return 1; }
    fprintf(stderr, "[dev %d] build done: %llu DPs in %.1fs (%.2f Gs/s, %d spot-checks OK)\n",
            dev, (unsigned long long)total_dps, now_s() - t0, (double)total_steps / (now_s() - t0) / 1e9, checked);
    return 0;
  }

  if (!strcmp(argv[1], "finalize")) {
    if (argc < 4) { fprintf(stderr, "usage: pre80 finalize <in1.raw> [in2.raw ...] <out.bin>\n"); return 1; }
    int n_in = argc - 3;
    const char *out_path = argv[argc - 1];
    u64 n = 0;
    std::vector<u64> file_recs(n_in, 0);
    for (int f_i = 0; f_i < n_in; f_i++) {
      FILE *rf = fopen(argv[2 + f_i], "rb");
      if (!rf) { perror(argv[2 + f_i]); return 1; }
      if (fseeko(rf, 0, SEEK_END) != 0) { perror(argv[2 + f_i]); fclose(rf); return 1; }
      off_t sz = ftello(rf);
      fclose(rf);
      if (sz < 0) { perror(argv[2 + f_i]); return 1; }
      file_recs[f_i] = (u64)sz / sizeof(rawrec);
      n += file_recs[f_i];
    }
    fprintf(stderr, "finalize: %d raw file(s), %llu total DPs (%.2f GB table + %.2f GB sidecar)...\n",
            n_in, (unsigned long long)n, (double)n * 8.0 / 1e9, (double)n * 12.0 / 1e9);
    if (n == 0 || n >= (1ULL << 32)) { fprintf(stderr, "finalize: FATAL n=%llu out of valid range (1..2^32-1)\n", (unsigned long long)n); return 1; }
    u32 *cnt = (u32 *)calloc(((size_t)1 << BB) + 1, 4);
    rawrec *buf = (rawrec *)malloc((size_t)(1u << 20) * sizeof(rawrec));
    if (!cnt || !buf) { fprintf(stderr, "finalize: OOM allocating buffers\n"); return 1; }
    for (int f_i = 0; f_i < n_in; f_i++) {
      FILE *rf = fopen(argv[2 + f_i], "rb");
      if (!rf) { perror(argv[2 + f_i]); return 1; }
      u64 rem = file_recs[f_i];
      while (rem > 0) {
        size_t want = rem > (1u << 20) ? (1u << 20) : (size_t)rem;
        size_t m = fread(buf, sizeof(rawrec), want, rf);
        if (m != want) { fprintf(stderr, "finalize: short read in pass 1 on %s\n", argv[2 + f_i]); fclose(rf); return 1; }
        for (size_t i = 0; i < m; i++) cnt[(buf[i].key >> (64 - BB)) + 1]++;
        rem -= m;
      }
      fclose(rf);
    }
    for (size_t b = 0; b < ((size_t)1 << BB); b++) cnt[b + 1] += cnt[b];
    if (cnt[(size_t)1 << BB] != (u32)n) { fprintf(stderr, "finalize: bucket count mismatch (%u != %llu)\n", cnt[(size_t)1 << BB], (unsigned long long)n); return 1; }
    u64 *ent = (u64 *)malloc(n * 8ULL);
    SideRec *side = (SideRec *)malloc(n * sizeof(SideRec));
    u32 *pos = (u32 *)malloc(((size_t)1 << BB) * 4);
    if (!ent || !side || !pos) { fprintf(stderr, "finalize: OOM allocating %.2f GB\n", (double)n * 20.0 / 1e9); return 1; }
    memcpy(pos, cnt, ((size_t)1 << BB) * 4);
    for (int f_i = 0; f_i < n_in; f_i++) {
      FILE *rf = fopen(argv[2 + f_i], "rb");
      if (!rf) { perror(argv[2 + f_i]); return 1; }
      u64 rem = file_recs[f_i];
      while (rem > 0) {
        size_t want = rem > (1u << 20) ? (1u << 20) : (size_t)rem;
        size_t m = fread(buf, sizeof(rawrec), want, rf);
        if (m != want) { fprintf(stderr, "finalize: short read in pass 2 on %s\n", argv[2 + f_i]); fclose(rf); return 1; }
        for (size_t i = 0; i < m; i++) {
          u64 k = buf[i].key;
          u32 b = (u32)(k >> (64 - BB));
          u32 p = pos[b]++;
          if (p >= cnt[b + 1]) { fprintf(stderr, "finalize: input %s mutated between passes; aborting\n", argv[2 + f_i]); fclose(rf); return 1; }
          ent[p] = ((u64)(u32)(k >> (64 - BB - 32)) << 32) | buf[i].id;
          side[p] = { (u32)buf[i].a01, (u32)(buf[i].a01 >> 32), (buf[i].a2 & 0xFFFFu) | ((u32)(k & 0xFFu) << 16) };
        }
        rem -= m;
      }
      fclose(rf);
    }
    free(buf); free(pos);
    // Parallel bucket sort across CPU threads (keeps ent[] and side[] in lockstep!)
    unsigned nthr = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> sth;
    size_t nbuck = (size_t)1 << BB;
    struct PairES { u64 e; SideRec s; };
    for (unsigned ti = 0; ti < nthr; ti++) {
      sth.emplace_back([&, ti]() {
        std::vector<PairES> tmpv;
        size_t b0 = nbuck * ti / nthr, b1 = nbuck * (ti + 1) / nthr;
        for (size_t b = b0; b < b1; b++) {
          u32 lo = cnt[b], hi = cnt[b + 1];
          u32 len = hi - lo;
          if (len > 1u) {
            tmpv.resize(len);
            for (u32 j = 0; j < len; j++) tmpv[j] = {ent[lo + j], side[lo + j]};
            std::sort(tmpv.begin(), tmpv.end(), [](const PairES &x, const PairES &y) { return x.e < y.e; });
            for (u32 j = 0; j < len; j++) { ent[lo + j] = tmpv[j].e; side[lo + j] = tmpv[j].s; }
          }
        }
      });
    }
    for (auto &th : sth) th.join();
    char tmp[4096], stmp[4096], spath[4096];
    snprintf(tmp, sizeof tmp, "%s.tmp", out_path);
    snprintf(spath, sizeof spath, "%s.sidecar", out_path);
    snprintf(stmp, sizeof stmp, "%s.sidecar.tmp", out_path);
    FILE *tf = fopen(tmp, "wb");
    if (!tf) { perror(tmp); return 1; }
    thdr h = {0x5437384F504C4345ULL, n, BB, DPB};
    if (fwrite(&h, sizeof h, 1, tf) != 1 ||
        fwrite(cnt, 4, ((size_t)1 << BB) + 1, tf) != ((size_t)1 << BB) + 1 ||
        fwrite(ent, 8, n, tf) != n || fclose(tf) != 0 || rename(tmp, out_path) != 0) {
      perror("write table"); return 1;
    }
    FILE *sf = fopen(stmp, "wb");
    if (!sf) { perror(stmp); return 1; }
    if (fwrite(side, sizeof(SideRec), n, sf) != n || fclose(sf) != 0 || rename(stmp, spath) != 0) {
      perror("write sidecar"); return 1;
    }
    fprintf(stderr, "finalize: wrote %s (%.2f GB) + %s (%.2f GB) OK\n",
            out_path, (double)n * 8.0 / 1e9, spath, (double)n * 12.0 / 1e9);
    return 0;
  }

  if (!strcmp(argv[1], "mkq")) {
    if (!load_table(argv[2])) { fprintf(stderr, "bad table\n"); return 1; }
    u64 e = h_tent[h_tn / 2]; u128 s = table_scalar((u32)e), d = subn(s, BETA); pt Qp = mul(d, G);
    printf("%llx%016llx %llx%016llx ", (unsigned long long)(u64)(Qp.x >> 64), (unsigned long long)(u64)Qp.x,
           (unsigned long long)(u64)(Qp.y >> 64), (unsigned long long)(u64)Qp.y);
    phex(stdout, d); printf("\n"); return 0;
  }

  if (!strcmp(argv[1], "serve") || !strcmp(argv[1], "selftest")) {
    bool is_test = !strcmp(argv[1], "selftest");
    const char *tbl = argv[2];
    std::vector<int> devs;
    u32 T = 87040u, W = 8u;
    for (int i = 3; i < argc; i++) {
      if (!strcmp(argv[i], "--devs") && i + 1 < argc) {
        char *s = strdup(argv[++i]);
        for (char *p = strtok(s, ","); p; p = strtok(NULL, ",")) devs.push_back(atoi(p));
        free(s);
      } else if (!strcmp(argv[i], "--T") && i + 1 < argc) T = (u32)atoi(argv[++i]);
      else if (!strcmp(argv[i], "--W") && i + 1 < argc) W = (u32)atoi(argv[++i]);
    }
    if (W != 1u && W != 2u && W != 4u && W != 8u) W = 8u;
    if (devs.empty()) devs.push_back(0);
    double t0 = now_s();
    if (!load_table(tbl)) { fprintf(stderr, "cannot load %s\n", tbl); return 1; }
    fprintf(stderr, "pre80: loaded %llu entries from %s in %.2fs\n", (unsigned long long)h_tn, tbl, now_s() - t0);
    u32 *hM = (u32 *)malloc((R + 1) * 6 * 4);
    for (int k = 0; k < R; k++) { tolimbs(Mx[k], hM + k * 6); tolimbs(My[k], hM + k * 6 + 3); }
    tolimbs(Dpt_x, hM + R * 6); tolimbs(Dpt_y, hM + R * 6 + 3);

    std::vector<DevCtx> ctxs(devs.size());
    std::vector<std::thread> ith;
    for (size_t i = 0; i < devs.size(); i++)
      ith.emplace_back([&, i]() { init_dev(ctxs[i], devs[i], T, W, (u32)(i * T * W), hM); });
    for (auto &th : ith) th.join();
    free(h_toff); h_toff = nullptr;
    free(h_tent); h_tent = nullptr;
    fprintf(stderr, "pre80: %zu GPUs pre-warmed (NW=%u/GPU) in %.2fs\n", devs.size(), T * W, now_s() - t0);

    CK(cudaSetDevice(ctxs[0].dev));
    u32 *hStop = nullptr;
    CK(cudaHostAlloc(&hStop, sizeof(u32), cudaHostAllocMapped));
    *hStop = 0u;

    if (is_test) {
      u64 st = 0x805E1F7E57ULL;
      double sum = 0;
      int ntrials = 10;
      for (int i = 0; i < ntrials; i++) {
        u128 d_true = ((((u128)splitmix_r(&st)) << 64) | splitmix_r(&st)) % N;
        if (!d_true) d_true = 1;
        pt Qt = mul(d_true, G);
        double ms = 0;
        u128 d_got = solve_multi(ctxs, Qt, hStop, &ms);
        if (d_got != d_true) { fprintf(stderr, "FAIL trial %d\n", i); return 1; }
        printf("selftest[%d]: %.1f ms OK\n", i, ms);
        sum += ms;
      }
      printf("selftest PASS (%zu GPUs): mean %.1f ms over %d random solves\n", devs.size(), sum / ntrials, ntrials);
      return 0;
    }

    printf("ready\n"); fflush(stdout);
    // Keep all GPU clocks warm at P0 while waiting on stdin (poll every 50ms)
    struct pollfd pfd = {STDIN_FILENO, POLLIN, 0};
    char qx[64], qy[64];
    for (;;) {
      int pr = poll(&pfd, 1, 50);
      if (pr == 0) {
        for (auto &c : ctxs) { CK(cudaSetDevice(c.dev)); k_keepalive80<<<1, 32>>>(c.dSink); }
        continue;
      }
      if (pr < 0) { if (errno == EINTR) continue; break; }
      if (scanf("%63s %63s", qx, qy) != 2) break;
      double ms = 0;
      u128 ans_d = solve_multi(ctxs, (pt){hex(qx), hex(qy), 0}, hStop, &ms);
      fprintf(stderr, "pre80: solved in %.1f ms\n", ms);
      if (ans_d) { phex(stdout, ans_d); printf("\n"); } else printf("error\n");
      fflush(stdout);
    }
    return 0;
  }
  return 1;
}
