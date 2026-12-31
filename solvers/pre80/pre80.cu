// Multi-GPU CUDA precomputed (Bernstein-Lange) Pollard rho for ecdlp-80 (p = 2^80 - 65).
// 100% walk- and table-compatible with solvers/pre80/pre80.metal + pre80.m (pre80.bin).
// Blackwell (sm_120) optimized:
//   - 3x32-bit Crandall PTX (mad.lo.cc.u32 / madc.hi.cc.u32) fmul & fsqr (~2x faster ALU)
//   - Shared-memory lpre[128*W] eliminates register spills in k_serve80<4> (W=4 is the default)
//   - Product-tree block_inv80: 1 Kaliski kinv_t per warp-0 lane, 4 walkers each (128*W per block)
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
//   pre80 serve <table> [--devs 0,1,...] [--T 87040] [--W 4]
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
#include <mutex>
#include <thread>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include "field80_host.inc"


typedef uint32_t u32;
typedef unsigned long long u64c;

// Tunables come from the environment. atoi() reports no error: it maps "12abc" to 12 and, cast to
// u32, "-5" to ~4 billion -- which for PRE80_ITERS is indistinguishable from a hang, and for
// PRE80_T yields T=0. Parse strictly and refuse anything out of range.
static u32 env_u32(const char *name, u32 def, u32 lo, u32 hi) {
  const char *v = getenv(name);
  if (!v || !*v) return def;
  char *end = NULL;
  errno = 0;
  const unsigned long x = strtoul(v, &end, 10);
  if (errno != 0 || end == v || *end != '\0' || v[0] == '-' || x < lo || x > hi) {
    fprintf(stderr, "%s must be an integer in [%u, %u]; got \"%s\"\n", name, lo, hi, v);
    exit(1);
  }
  return (u32)x;
}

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
  fprintf(stderr, "pre80_cuda: CUDA %s @%d: %s\n", #e, __LINE__, cudaGetErrorString(_e)); exit(2); } } while (0)

static u128 Dpt_x, Dpt_y, DELTA, GAMMA, BETA;
static u128 KT80[161];   /* 2^-k mod p for the Kaliski fix-up, 80 <= k <= 160 */
static u128 alpha_s(u32 s) { u64 st = 0xA1FA80000ULL + s * 7919ULL; u64 h = splitmix_r(&st), l = splitmix_r(&st); return (((u128)h << 64) | l) % N; }
static u64 dpmask = (1u << DPB) - 1u;

static void setup_curve() {
  A = hex("ffffffffffffffffffbc"); N = hex("fffffffffe820ef79bab"); HALFP = (P - 1) / 2;
  G = (pt){7, hex("1112b53010172edf2664"), 0};
  sm_state = 0x80BEEF80ULL;
  for (int k = 0; k < R; k++) { Ma[k] = rndn_det(); Mb[k] = 0; pt M = mul(Ma[k], G); Mx[k] = M.x; My[k] = M.y; }
  DELTA = rndn_det(); GAMMA = rndn_det(); BETA = rndn_det();
  pt D = mul(DELTA, G); Dpt_x = D.x; Dpt_y = D.y;
  for (int k = 80; k <= 160; k++) { u128 t = 1; for (int i = 0; i < k; i++) t = addm(t, t); KT80[k] = invm(t); }
}
/* Host replay inversion: Kaliski almost-inverse (multi-bit shifts, 64-bit tail) and one fix-up product by
 * KT80[k] = 2^-k mod p.  Same result as the Fermat invm(); EPYC 7642: Fermat 780, this 351 ns; M6: 140 ns.
 * The table-side replay after a hit is ~131k serial steps, each one point add with one inversion, so this is
 * most of the replay time. */
static inline int ctz128h(u128 v) { u64 lo = (u64)v; return lo ? __builtin_ctzll(lo) : 64 + __builtin_ctzll((u64)(v >> 64)); }
static u128 invm_kal(u128 x) {           /* x in [1, p) */
  /* Branchy multi-bit Kaliski while u or v needs more than 64 bits, then a branch-free tail on 64-bit u, v in the
   * swapped frame (u' = |u-v| >> tz, v' = min(u,v), r' = r+s, s' = (u<v ? r : s) << tz, flip on u<v) with mask
   * selects (gcc turns ternaries on 128-bit values into branches).  EPYC 7642: 510 -> 351 ns, M6: 311 -> 140 ns. */
  u128 u = P, v = x, r = 0, s = 1;
  int k = ctz128h(v); v >>= k;
  while ((u >> 64) | (v >> 64)) {
    if (u > v) { const u128 d = u - v; const int tz = ctz128h(d); u = d >> tz; r += s; s <<= tz; k += tz; }
    else { const u128 d = v - u; const int tz = ctz128h(d); v = d >> tz; s += r; r <<= tz; k += tz; }
  }
  u64 uu = (u64)u, vv = (u64)v, flip = 0;
  u64 rl = (u64)r, rh = (u64)(r >> 64), sl = (u64)s, sh = (u64)(s >> 64);
  while (uu != vv) {
    const u64 m = -(u64)(uu < vv);
    const u64 d = ((uu - vv) ^ m) - m;           /* |u - v| */
    const int tz = __builtin_ctzll(d);
    const u64 hl = (rl & m) | (sl & ~m), hh = (rh & m) | (sh & ~m);
    vv ^= (uu ^ vv) & m;                         /* min(u, v) */
    uu = d >> tz;
    const u128 msum = (((u128)rh << 64) | rl) + (((u128)sh << 64) | sl);
    const u128 hs = (((u128)hh << 64) | hl) << tz;
    rl = (u64)msum; rh = (u64)(msum >> 64); sl = (u64)hs; sh = (u64)(hs >> 64);
    flip ^= m; k += tz;
  }
  u128 rr = flip ? (((u128)sh << 64) | sl) : (((u128)rh << 64) | rl);
  rr <<= 1; k += 1;
  if (rr >= P) rr -= P;
  return mulm(P - rr, KT80[k]);
}
static int fstep(u128 *x, u128 *y, u128 *a, u128 *b) {
  unsigned j = hidx(*x);
  for (int t = 0; t < R; t++, j = (j + 1) & (R - 1)) {
    if (Mx[j] == *x) return 0;
    /* affine add of distinct-x points (the equal-x case returned above) with the fast inversion */
    const u128 l = mulm(subm(My[j], *y), invm_kal(subm(Mx[j], *x)));
    const u128 x3 = subm(subm(mulm(l, l), *x), Mx[j]);
    pt W = {x3, subm(mulm(l, subm(*x, x3)), *y), 0};
    u128 na = addn(*a, Ma[j]), nb = addn(*b, Mb[j]), ny = W.y; canon(&ny, &na, &nb);
    if (hidx(W.x) != j) { *x = W.x; *y = ny; *a = na; *b = nb; return 1; }
  }
  return 0;
}
static int replay(u128 a, u128 b, u128 *xo, u128 *ao, u128 *bo) {
  pt S = b ? add(mul(a, G), Q) : mul(a, G); if (S.inf) return 0;
  u128 x = S.x, y = S.y; canon(&y, &a, &b);
  for (u64 s = 0; s < MAXLEN; s++) {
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
  // Conditional subtract P = (0xFFFFFFBF, 0xFFFFFFFF, 0x0000FFFF): taken w.p. 65/2^80, so uniform branch beats selp!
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
  // 3x3 schoolbook product with 64-bit wide multiplies: even-word products land in aligned pairs, the
  // odd-word and small (x.c / y.c) ones are added with three carry chains (x.c, y.c < 2^16 -> < 2^160)
  asm("{\n\t.reg .u64 e0, e1, o1, o1b, m, o3;\n\t.reg .u32 l, h;\n\t"
      "mul.wide.u32 e0, %5, %8;\n\t"
      "mul.wide.u32 e1, %6, %9;\n\t"
      "mul.lo.u32 %4, %7, %10;\n\t"
      "mul.wide.u32 o1, %5, %9;\n\t"
      "mul.wide.u32 o1b, %6, %8;\n\t"
      "mul.wide.u32 m, %5, %10;\n\t"
      "mad.wide.u32 m, %7, %8, m;\n\t"
      "mul.wide.u32 o3, %6, %10;\n\t"
      "mad.wide.u32 o3, %7, %9, o3;\n\t"
      "mov.b64 {%0, %1}, e0;\n\t"
      "mov.b64 {%2, %3}, e1;\n\t"
      "mov.b64 {l, h}, o1;\n\t"
      "add.cc.u32 %1, %1, l;\n\taddc.cc.u32 %2, %2, h;\n\t"
      "mov.b64 {l, h}, o3;\n\t"
      "addc.cc.u32 %3, %3, l;\n\taddc.u32 %4, %4, h;\n\t"
      "mov.b64 {l, h}, o1b;\n\t"
      "add.cc.u32 %1, %1, l;\n\taddc.cc.u32 %2, %2, h;\n\taddc.cc.u32 %3, %3, 0;\n\taddc.u32 %4, %4, 0;\n\t"
      "mov.b64 {l, h}, m;\n\t"
      "add.cc.u32 %2, %2, l;\n\taddc.cc.u32 %3, %3, h;\n\taddc.u32 %4, %4, 0;\n\t}"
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
__device__ __forceinline__ fe fmul_lz(fe x, fe y) {
  u32 r0, r1, r2, r3, r4;
  // 3x3 schoolbook product with 64-bit wide multiplies: even-word products land in aligned pairs, the
  // odd-word and small (x.c / y.c) ones are added with three carry chains (x.c, y.c < 2^16 -> < 2^160)
  asm("{\n\t.reg .u64 e0, e1, o1, o1b, m, o3;\n\t.reg .u32 l, h;\n\t"
      "mul.wide.u32 e0, %5, %8;\n\t"
      "mul.wide.u32 e1, %6, %9;\n\t"
      "mul.lo.u32 %4, %7, %10;\n\t"
      "mul.wide.u32 o1, %5, %9;\n\t"
      "mul.wide.u32 o1b, %6, %8;\n\t"
      "mul.wide.u32 m, %5, %10;\n\t"
      "mad.wide.u32 m, %7, %8, m;\n\t"
      "mul.wide.u32 o3, %6, %10;\n\t"
      "mad.wide.u32 o3, %7, %9, o3;\n\t"
      "mov.b64 {%0, %1}, e0;\n\t"
      "mov.b64 {%2, %3}, e1;\n\t"
      "mov.b64 {l, h}, o1;\n\t"
      "add.cc.u32 %1, %1, l;\n\taddc.cc.u32 %2, %2, h;\n\t"
      "mov.b64 {l, h}, o3;\n\t"
      "addc.cc.u32 %3, %3, l;\n\taddc.u32 %4, %4, h;\n\t"
      "mov.b64 {l, h}, o1b;\n\t"
      "add.cc.u32 %1, %1, l;\n\taddc.cc.u32 %2, %2, h;\n\taddc.cc.u32 %3, %3, 0;\n\taddc.u32 %4, %4, 0;\n\t"
      "mov.b64 {l, h}, m;\n\t"
      "add.cc.u32 %2, %2, l;\n\taddc.cc.u32 %3, %3, h;\n\taddc.u32 %4, %4, 0;\n\t}"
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
  return {r0, r1, lo2};   // < 2^80, not necessarily < p: only for values that feed further products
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
// Kaliski almost-inverse for p = 2^80 - 65 on 3x32-bit limbs.  Measured on 2^20 random inputs: 57 loop
// iterations mean, 64 for the slowest lane of a 32-lane warp, r and s never wider than 81 bits, k in [91, 140].
// Each iteration is ~30 simple integer ops with a short dependency chain, so a whole inversion has far less
// latency than the Fermat chain (~89 dependent squarings/products of ~35 dependent IMADs each).
__device__ const u32 d_kt80[81 * 3] = {   // 2^-k mod p, k = 80..160
  0xc0fc0f90u, 0x0fc0fc0fu, 0x0000c0fcu,
  0xe07e07c8u, 0x07e07e07u, 0x0000607eu,
  0xf03f03e4u, 0x03f03f03u, 0x0000303fu,
  0xf81f81f2u, 0x81f81f81u, 0x0000181fu,
  0xfc0fc0f9u, 0xc0fc0fc0u, 0x00000c0fu,
  0x7e07e05cu, 0xe07e07e0u, 0x00008607u,
  0x3f03f02eu, 0xf03f03f0u, 0x00004303u,
  0x1f81f817u, 0xf81f81f8u, 0x00002181u,
  0x0fc0fbebu, 0xfc0fc0fcu, 0x000090c0u,
  0x07e07dd5u, 0x7e07e07eu, 0x0000c860u,
  0x03f03ecau, 0x3f03f03fu, 0x0000e430u,
  0x81f81f65u, 0x1f81f81fu, 0x00007218u,
  0xc0fc0f92u, 0x0fc0fc0fu, 0x0000b90cu,
  0xe07e07c9u, 0x07e07e07u, 0x00005c86u,
  0xf03f03c4u, 0x03f03f03u, 0x0000ae43u,
  0xf81f81e2u, 0x81f81f81u, 0x00005721u,
  0xfc0fc0f1u, 0xc0fc0fc0u, 0x00002b90u,
  0x7e07e058u, 0x607e07e0u, 0x000095c8u,
  0x3f03f02cu, 0x303f03f0u, 0x00004ae4u,
  0x1f81f816u, 0x181f81f8u, 0x00002572u,
  0x0fc0fc0bu, 0x0c0fc0fcu, 0x000012b9u,
  0x07e07de5u, 0x8607e07eu, 0x0000895cu,
  0x03f03ed2u, 0x4303f03fu, 0x0000c4aeu,
  0x81f81f69u, 0x2181f81fu, 0x00006257u,
  0xc0fc0f94u, 0x90c0fc0fu, 0x0000b12bu,
  0xe07e07cau, 0xc8607e07u, 0x00005895u,
  0xf03f03e5u, 0xe4303f03u, 0x00002c4au,
  0xf81f81d2u, 0x72181f81u, 0x00009625u,
  0xfc0fc0e9u, 0xb90c0fc0u, 0x00004b12u,
  0x7e07e054u, 0x5c8607e0u, 0x0000a589u,
  0x3f03f02au, 0xae4303f0u, 0x000052c4u,
  0x1f81f815u, 0x572181f8u, 0x00002962u,
  0x0fc0fbeau, 0x2b90c0fcu, 0x000094b1u,
  0x07e07df5u, 0x95c8607eu, 0x00004a58u,
  0x03f03edau, 0x4ae4303fu, 0x0000a52cu,
  0x81f81f6du, 0x2572181fu, 0x00005296u,
  0xc0fc0f96u, 0x12b90c0fu, 0x0000a94bu,
  0xe07e07cbu, 0x895c8607u, 0x000054a5u,
  0xf03f03c5u, 0xc4ae4303u, 0x0000aa52u,
  0xf81f81c2u, 0x62572181u, 0x0000d529u,
  0xfc0fc0e1u, 0xb12b90c0u, 0x00006a94u,
  0x7e07e050u, 0x5895c860u, 0x0000b54au,
  0x3f03f028u, 0x2c4ae430u, 0x00005aa5u,
  0x1f81f814u, 0x96257218u, 0x00002d52u,
  0x0fc0fc0au, 0x4b12b90cu, 0x000016a9u,
  0x07e07e05u, 0xa5895c86u, 0x00000b54u,
  0x03f03ee2u, 0x52c4ae43u, 0x000085aau,
  0x81f81f71u, 0x29625721u, 0x000042d5u,
  0xc0fc0f98u, 0x94b12b90u, 0x0000a16au,
  0x607e07ccu, 0x4a5895c8u, 0x000050b5u,
  0x303f03e6u, 0xa52c4ae4u, 0x0000285au,
  0x181f81f3u, 0x52962572u, 0x0000142du,
  0x0c0fc0d9u, 0xa94b12b9u, 0x00008a16u,
  0x8607e04cu, 0x54a5895cu, 0x0000c50bu,
  0x4303f026u, 0xaa52c4aeu, 0x00006285u,
  0x2181f813u, 0xd5296257u, 0x00003142u,
  0x90c0fbe9u, 0x6a94b12bu, 0x000098a1u,
  0xc8607dd4u, 0xb54a5895u, 0x0000cc50u,
  0xe4303eeau, 0x5aa52c4au, 0x00006628u,
  0x72181f75u, 0x2d529625u, 0x00003314u,
  0xb90c0f9au, 0x16a94b12u, 0x0000998au,
  0x5c8607cdu, 0x0b54a589u, 0x00004cc5u,
  0xae4303c6u, 0x85aa52c4u, 0x0000a662u,
  0x572181e3u, 0x42d52962u, 0x00005331u,
  0x2b90c0d1u, 0xa16a94b1u, 0x0000a998u,
  0x95c86048u, 0x50b54a58u, 0x0000d4ccu,
  0x4ae43024u, 0x285aa52cu, 0x00006a66u,
  0x25721812u, 0x142d5296u, 0x00003533u,
  0x12b90c09u, 0x8a16a94bu, 0x00001a99u,
  0x895c85e4u, 0xc50b54a5u, 0x00008d4cu,
  0xc4ae42f2u, 0x6285aa52u, 0x000046a6u,
  0x62572179u, 0x3142d529u, 0x00002353u,
  0xb12b909cu, 0x98a16a94u, 0x000091a9u,
  0x5895c84eu, 0xcc50b54au, 0x000048d4u,
  0x2c4ae427u, 0x66285aa5u, 0x0000246au,
  0x962571f3u, 0x33142d52u, 0x00009235u,
  0x4b12b8d9u, 0x998a16a9u, 0x0000c91au,
  0xa5895c4cu, 0x4cc50b54u, 0x0000e48du,
  0x52c4ae26u, 0xa66285aau, 0x00007246u,
  0x29625713u, 0x533142d5u, 0x00003923u,
  0x94b12b69u, 0xa998a16au, 0x00009c91u,
};
__device__ __forceinline__ void shr3v(u32 &a, u32 &b, u32 &c, int &tz) {   // (a,b,c) != 0 -> shift right to odd
  int base = 0;
  if (a == 0u) { a = b; b = c; c = 0u; base = 32; if (a == 0u) { a = b; b = 0u; base = 64; } }
  const int t = __ffs(a) - 1;
  a = __funnelshift_r(a, b, t); b = __funnelshift_r(b, c, t); c >>= t;
  tz = base + t;
}
__device__ __forceinline__ void shl3(u32 &a, u32 &b, u32 &c, int tz) {     // result known to fit in 96 bits
  if (tz >= 32) { c = b; b = a; a = 0u; tz -= 32; if (tz >= 32) { c = b; b = 0u; tz -= 32; } }
  c = __funnelshift_l(b, c, tz); b = __funnelshift_l(a, b, tz); a <<= tz;
}
// kinv: Kaliski in a swapped frame.  The invariant p = u*s + v*r is symmetric under (u,v,r,s) -> (v,u,s,r), so
// instead of updating u or v (and r or s) depending on which is larger, every iteration produces
//   u' = |u - v| >> tz,  v' = (u < v ? u : v),  r' = r + s,  s' = (u < v ? r : s) << tz
// and a parity bit records the frame (the original r at the end is flip ? s : r): 9 selects instead of 18.
// tz is taken from the low word of u - v (same trailing zeros as |u - v|) through I2F (float exponent of the lowest
// set bit; ~20 cycles vs ~30 for FLO), computed before any branch so in-order issue overlaps it with the borrow
// chain.  The inner loop is a single basic block whose only exit is "low word of u - v == 0", which covers both
// termination (u == v) and the rare tz >= 32 (probability ~2^-32 per iteration); both are handled outside it.
// Single-warp latency on an RTX 5090: 4.9k cycles per inversion, vs 9.9k for the straightforward Kaliski loop and
// 15.8k for the Fermat chain.
__device__ __noinline__ fe kinv_t(fe x, const u32 *ktab);
__device__ __noinline__ fe kinv(fe x) { return kinv_t(x, d_kt80); }
__device__ __noinline__ fe kinv_t(fe x, const u32 *ktab) {
  u32 u0 = P0_C, u1 = P1_C, u2 = P2_C, v0 = x.a, v1 = x.b, v2 = x.c;
  u32 r0 = 0u, r1 = 0u, r2 = 0u, s0 = 1u, s1 = 0u, s2 = 0u, flip = 0u;
  int k; shr3v(v0, v1, v2, k);
  for (;;) {
    u32 lw = u0 - v0;
    while (lw != 0u) {   // unrolled 2x: lets the compiler rename r <- r + s instead of 3 MOVs per step (+2.3%)
      {
        const int tz = __clz(__brev(lw));   // BREV + FLO.SH: 2 instructions (the I2F form needs 4)
        u32 a1, a2, bw, b0, b1, b2;
        u32 a0;
        asm("sub.cc.u32 %0, %4, %7;\n\tsubc.cc.u32 %1, %5, %8;\n\tsubc.cc.u32 %2, %6, %9;\n\tsubc.u32 %3, 0, 0;"
            : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(bw) : "r"(u0), "r"(u1), "r"(u2), "r"(v0), "r"(v1), "r"(v2));
        asm("sub.cc.u32 %0, %3, %6;\n\tsubc.cc.u32 %1, %4, %7;\n\tsubc.u32 %2, %5, %8;"
            : "=r"(b0), "=r"(b1), "=r"(b2) : "r"(v0), "r"(v1), "r"(v2), "r"(u0), "r"(u1), "r"(u2));
        const bool lt = bw != 0u;
        const u32 d0 = lt ? b0 : a0, d1 = lt ? b1 : a1, d2 = lt ? b2 : a2;
        u32 m0, m1, m2;
        asm("add.cc.u32 %0, %3, %6;\n\taddc.cc.u32 %1, %4, %7;\n\taddc.u32 %2, %5, %8;"
            : "=r"(m0), "=r"(m1), "=r"(m2) : "r"(r0), "r"(r1), "r"(r2), "r"(s0), "r"(s1), "r"(s2));
        const u32 h0 = lt ? r0 : s0, h1 = lt ? r1 : s1, h2 = lt ? r2 : s2;
        v0 = lt ? u0 : v0; v1 = lt ? u1 : v1; v2 = lt ? u2 : v2;
        flip ^= bw;
        u0 = __funnelshift_r(d0, d1, tz); u1 = __funnelshift_r(d1, d2, tz); u2 = d2 >> tz;
        s2 = __funnelshift_l(h1, h2, tz); s1 = __funnelshift_l(h0, h1, tz); s0 = h0 << tz;
        r0 = m0; r1 = m1; r2 = m2;
        k += tz;
        lw = u0 - v0;
      }
      if (lw == 0u) break;
      {
        const int tz = __clz(__brev(lw));   // BREV + FLO.SH: 2 instructions (the I2F form needs 4)
        u32 a1, a2, bw, b0, b1, b2;
        u32 a0;
        asm("sub.cc.u32 %0, %4, %7;\n\tsubc.cc.u32 %1, %5, %8;\n\tsubc.cc.u32 %2, %6, %9;\n\tsubc.u32 %3, 0, 0;"
            : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(bw) : "r"(u0), "r"(u1), "r"(u2), "r"(v0), "r"(v1), "r"(v2));
        asm("sub.cc.u32 %0, %3, %6;\n\tsubc.cc.u32 %1, %4, %7;\n\tsubc.u32 %2, %5, %8;"
            : "=r"(b0), "=r"(b1), "=r"(b2) : "r"(v0), "r"(v1), "r"(v2), "r"(u0), "r"(u1), "r"(u2));
        const bool lt = bw != 0u;
        const u32 d0 = lt ? b0 : a0, d1 = lt ? b1 : a1, d2 = lt ? b2 : a2;
        u32 m0, m1, m2;
        asm("add.cc.u32 %0, %3, %6;\n\taddc.cc.u32 %1, %4, %7;\n\taddc.u32 %2, %5, %8;"
            : "=r"(m0), "=r"(m1), "=r"(m2) : "r"(r0), "r"(r1), "r"(r2), "r"(s0), "r"(s1), "r"(s2));
        const u32 h0 = lt ? r0 : s0, h1 = lt ? r1 : s1, h2 = lt ? r2 : s2;
        v0 = lt ? u0 : v0; v1 = lt ? u1 : v1; v2 = lt ? u2 : v2;
        flip ^= bw;
        u0 = __funnelshift_r(d0, d1, tz); u1 = __funnelshift_r(d1, d2, tz); u2 = d2 >> tz;
        s2 = __funnelshift_l(h1, h2, tz); s1 = __funnelshift_l(h0, h1, tz); s0 = h0 << tz;
        r0 = m0; r1 = m1; r2 = m2;
        k += tz;
        lw = u0 - v0;
      }
    }
    // low words equal: either u == v (done) or a shift count >= 32 (rare)
    if (u1 == v1 && u2 == v2) break;
    {
      u32 a0, a1, a2, bw, b0, b1, b2;
      asm("sub.cc.u32 %0, %4, %7;\n\tsubc.cc.u32 %1, %5, %8;\n\tsubc.cc.u32 %2, %6, %9;\n\tsubc.u32 %3, 0, 0;"
          : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(bw) : "r"(u0), "r"(u1), "r"(u2), "r"(v0), "r"(v1), "r"(v2));
      asm("sub.cc.u32 %0, %3, %6;\n\tsubc.cc.u32 %1, %4, %7;\n\tsubc.u32 %2, %5, %8;"
          : "=r"(b0), "=r"(b1), "=r"(b2) : "r"(v0), "r"(v1), "r"(v2), "r"(u0), "r"(u1), "r"(u2));
      const bool lt = bw != 0u;
      u32 d0 = lt ? b0 : a0, d1 = lt ? b1 : a1, d2 = lt ? b2 : a2;
      u32 m0, m1, m2;
      asm("add.cc.u32 %0, %3, %6;\n\taddc.cc.u32 %1, %4, %7;\n\taddc.u32 %2, %5, %8;"
          : "=r"(m0), "=r"(m1), "=r"(m2) : "r"(r0), "r"(r1), "r"(r2), "r"(s0), "r"(s1), "r"(s2));
      u32 h0 = lt ? r0 : s0, h1 = lt ? r1 : s1, h2 = lt ? r2 : s2;
      v0 = lt ? u0 : v0; v1 = lt ? u1 : v1; v2 = lt ? u2 : v2;
      flip ^= bw;
      int tz; shr3v(d0, d1, d2, tz); shl3(h0, h1, h2, tz);
      u0 = d0; u1 = d1; u2 = d2; s0 = h0; s1 = h1; s2 = h2; r0 = m0; r1 = m1; r2 = m2;
      k += tz;
    }
  }
  // u == v: the original algorithm's last step doubles r (the original r is s in a flipped frame)
  if (flip) { r0 = s0; r1 = s1; r2 = s2; }
  r2 = __funnelshift_l(r1, r2, 1); r1 = __funnelshift_l(r0, r1, 1); r0 <<= 1; k += 1;
  const u32 hi = r2 >> 16; r2 &= 0xFFFFu;
  asm("add.cc.u32 %0, %0, %3;\n\taddc.cc.u32 %1, %1, 0;\n\taddc.u32 %2, %2, 0;" : "+r"(r0), "+r"(r1), "+r"(r2) : "r"(hi * 65u));
  fe r = red1(r0, r1, r2);
  fe pr = fsub({0u, 0u, 0u}, r);
  const u32 *kt = ktab + (k - 80) * 3;
  return fmul(pr, {kt[0], kt[1], kt[2]});
}

__device__ __forceinline__ bool iszero(fe x) { return (x.a | x.b | x.c) == 0u; }
__device__ __forceinline__ bool gthalf(fe y) { return y.c > H2_C || (y.c == H2_C && (y.b > H1_C || (y.b == H1_C && y.a > H0_C))); }

// Block-cooperative batch inversion across 128 threads (4 warps x 32 lanes), one inversion per lane of warp 0.
__device__ __forceinline__ fe block_inv80(fe acc, const u32 *s_kt) {
  // Lane L of warp 0 inverts the 4 values of threads L, L+32, L+64, L+96 with a product tree: 2 dependent products up,
  // one inversion, 2 down (4 dependent fmuls instead of the 8 of a serial prefix chain; ~200 cycles each).
  __shared__ fe s_val[128];
  const u32 tid = threadIdx.x;
  s_val[tid] = acc;
  __syncthreads();
  if (tid < 32u) {
    const fe v0 = s_val[tid], v1 = s_val[tid + 32u], v2 = s_val[tid + 64u], v3 = s_val[tid + 96u];
    const fe p01 = fmul_lz(v0, v1), p23 = fmul_lz(v2, v3);
    const fe inv = kinv_t(fmul(p01, p23), s_kt);
    const fe i01 = fmul_lz(inv, p23), i23 = fmul_lz(inv, p01);
    s_val[tid] = fmul_lz(i01, v1); s_val[tid + 32u] = fmul_lz(i01, v0);
    s_val[tid + 64u] = fmul_lz(i23, v3); s_val[tid + 96u] = fmul_lz(i23, v2);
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
  fe l = fmul(fsub(Dy, ny), kinv(dd));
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
    fe inv = kinv(acc);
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
  fe inv = kinv(acc);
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
  __shared__ fe s_lpre[128 * (W > 1 ? W - 1 : 1)];
  __shared__ u32 s_stop;
  // kinv's 2^-k fix-up table: a shared copy in serve mode, the global one is a far load at the end of kinv (+0.7%).
  // Build mode keeps the global table: the extra address register made k_serve80<4,1> spill.
  __shared__ u32 s_kt[BUILD_MODE ? 1 : 81 * 3];
  if (!BUILD_MODE) {
    for (u32 q = threadIdx.x; q < 81u * 3u; q += blockDim.x) s_kt[q] = d_kt80[q];
    __syncthreads();
  }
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
    int first_i = -1;   // lowest walker with a product: its prefix is 1, so neither pass multiplies by it
    if (active) {
      #pragma unroll
      for (int i = 0; i < W; i++) {
        u32 off = lst[i] & 0xFFFu;
        if (off == PACK_DEAD) { skip_mask |= (1u << i); continue; }
        u32 k = ((lx[i].b >> 8) + off) & 2047u;
        const uint2 m01 = __ldg(reinterpret_cast<const uint2 *>(Mt + k * 6));   // rows are 24 B, 8-byte aligned
        fe mx = {m01.x, m01.y, __ldg(&Mt[k * 6 + 2])};
        fe dd = fsub(mx, lx[i]);
        if (iszero(dd)) {
          skip_mask |= (1u << i);
          WState ns = restart_reg<BUILD_MODE>(S, NW, (u32)i * pr.T + gid, Mt, dMa, pr.jmax);
          lx[i] = ns.x; ly[i] = ns.y; lst[i] = pack_st(ns.off, ns.len);
          continue;
        }
        if (first_i < 0) { first_i = i; acc = dd; }
        else { s_lpre[(i - 1) * 128 + tid] = acc; acc = fmul_lz(acc, dd); }
      }
    }
    fe inv = block_inv80(acc, BUILD_MODE ? d_kt80 : s_kt);
    if (!active) continue;
    #pragma unroll
    for (int i = W - 1; i >= 0; i--) {
      if (skip_mask & (1u << i)) continue;
      u32 w = (u32)i * pr.T + gid;
      u32 st = lst[i];
      u32 off = st & 0xFFFu;
      fe x = lx[i], y = ly[i];
      u32 k = ((x.b >> 8) + off) & 2047u;
      const uint2 m01 = __ldg(reinterpret_cast<const uint2 *>(Mt + k * 6));
      const uint2 m23 = __ldg(reinterpret_cast<const uint2 *>(Mt + k * 6 + 2));
      const uint2 m45 = __ldg(reinterpret_cast<const uint2 *>(Mt + k * 6 + 4));
      fe mx = {m01.x, m01.y, m23.x};
      fe my = {m23.y, m45.x, m45.y};
      fe dd = fsub(mx, x);
      fe di = inv;
      if (i != first_i) { di = fmul_lz(inv, s_lpre[(i - 1) * 128 + tid]); inv = fmul_lz(inv, dd); }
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
      if (neg_y) {
        u32 na, nb, nc;
        asm("sub.cc.u32  %0, %3, %6;\n\t"
            "subc.cc.u32 %1, %4, %7;\n\t"
            "subc.u32    %2, %5, %8;"
            : "=&r"(na), "=&r"(nb), "=&r"(nc)
            : "r"(P0_C), "r"(P1_C), "r"(P2_C), "r"(y3.a), "r"(y3.b), "r"(y3.c));
        y3 = {na, nb, nc};
      }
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

__device__ __forceinline__ void d_bar80(u32 id, u32 nthr) {
  asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(nthr) : "memory");
}

// 15+1 Warp-Specialized serve kernel for ecdlp-80 (15 worker warps = 480 threads in 5 groups of 3,
// 1 dedicated inverter warp = wid 15, double-buffered B_BANK walkers/bank = 2*B_BANK walkers/thread).
// Keeps lx, ly, lst 100% register-resident; optional SoA s_Mt (48 KiB) eliminates L1 Mt misses.
static constexpr u32 WS80_W_WALK  = 15u;
static constexpr u32 WS80_N_GRP   = 5u;
static constexpr u32 WS80_THREADS = 512u;
static constexpr u32 WS80_WALK_T  = WS80_W_WALK * 32u;

template<int B_BANK, int USE_SMEM_MT>
__host__ __device__ static constexpr size_t ws80_smem_bytes() {
  constexpr size_t SH_PREF = (size_t)(B_BANK - 1);
  constexpr size_t words =
      3u * (2u * SH_PREF * WS80_W_WALK * 32u) +  // s_p0, s_p1, s_p2
      3u * (2u * WS80_N_GRP * 32u) +              // s_g0, s_g1, s_g2
      3u * (2u * WS80_N_GRP * 32u) +              // s_c0, s_c1, s_c2
      81u * 3u +                                  // s_kt
      (USE_SMEM_MT ? 6u * 2049u : 0u);            // optional SoA s_Mt
  return words * sizeof(u32);
}

template<u32 C> struct Ws80Tag { static constexpr u32 value = C; };

template<int B_BANK, int USE_SMEM_MT, int GLOBAL_Y = 0>
__global__ void __launch_bounds__(WS80_THREADS, 1)
k_serve80_ws(u32 *__restrict__ S, const u32 *__restrict__ Mt,
             const u32 *__restrict__ toff, const u64 *__restrict__ tent,
             volatile u32 *__restrict__ hit_cnt, Hit80 *__restrict__ hits, Params pr) {
  static_assert(B_BANK >= 2 && B_BANK <= 6, "B_BANK must be 2..6");
  static_assert(ws80_smem_bytes<B_BANK, USE_SMEM_MT>() <= 99u * 1024u, "ws80 SMEM exceeds 99 KiB opt-in limit");
  constexpr u32 SH_PREF = (u32)(B_BANK - 1);
  constexpr u32 PREF_ELEMS = 2u * SH_PREF * WS80_W_WALK * 32u;
  constexpr u32 GRP_ELEMS  = 2u * WS80_N_GRP * 32u;
  constexpr u32 COMM_ELEMS = 2u * WS80_N_GRP * 32u;
  extern __shared__ u32 smem[];
  __shared__ u32 s_stop;
  u32 *const s_p0 = smem;
  u32 *const s_p1 = s_p0 + PREF_ELEMS;
  u32 *const s_p2 = s_p1 + PREF_ELEMS;
  u32 *const s_g0 = s_p2 + PREF_ELEMS;
  u32 *const s_g1 = s_g0 + GRP_ELEMS;
  u32 *const s_g2 = s_g1 + GRP_ELEMS;
  u32 *const s_c0 = s_g2 + GRP_ELEMS;
  u32 *const s_c1 = s_c0 + COMM_ELEMS;
  u32 *const s_c2 = s_c1 + COMM_ELEMS;
  u32 *const s_kt = s_c2 + COMM_ELEMS;
  u32 *const s_mx0 = USE_SMEM_MT ? (s_kt + 81u * 3u) : nullptr;
  u32 *const s_mx1 = USE_SMEM_MT ? (s_mx0 + 2049u) : nullptr;
  u32 *const s_mx2 = USE_SMEM_MT ? (s_mx1 + 2049u) : nullptr;
  u32 *const s_my0 = USE_SMEM_MT ? (s_mx2 + 2049u) : nullptr;
  u32 *const s_my1 = USE_SMEM_MT ? (s_my0 + 2049u) : nullptr;
  u32 *const s_my2 = USE_SMEM_MT ? (s_my1 + 2049u) : nullptr;

  const u32 tid  = threadIdx.x;
  for (u32 q = tid; q < 81u * 3u; q += WS80_THREADS) s_kt[q] = d_kt80[q];
  if constexpr (USE_SMEM_MT) {
    for (u32 k = tid; k < 2049u; k += WS80_THREADS) {
      s_mx0[k] = __ldg(&Mt[k * 6 + 0]); s_mx1[k] = __ldg(&Mt[k * 6 + 1]); s_mx2[k] = __ldg(&Mt[k * 6 + 2]);
      s_my0[k] = __ldg(&Mt[k * 6 + 3]); s_my1[k] = __ldg(&Mt[k * 6 + 4]); s_my2[k] = __ldg(&Mt[k * 6 + 5]);
    }
  }
  const u32 wid  = tid >> 5;
  const u32 lane = tid & 31u;
  const u32 grp  = wid / 3u;
  const u32 gr   = wid % 3u;
  const u32 gid  = blockIdx.x * WS80_WALK_T + tid;
  const u32 NW   = pr.T * (u32)(2 * B_BANK);
  const u32 steps = pr.iters;
  if (steps == 0u) return;
  __syncthreads();

  auto ld_mx = [&](u32 k) -> fe {
    if constexpr (USE_SMEM_MT) return {s_mx0[k], s_mx1[k], s_mx2[k]};
    const uint2 m01 = __ldg(reinterpret_cast<const uint2 *>(Mt + k * 6));
    return {m01.x, m01.y, __ldg(&Mt[k * 6 + 2])};
  };
  auto ld_mxy = [&](u32 k, fe &mx, fe &my) {
    if constexpr (USE_SMEM_MT) {
      mx = {s_mx0[k], s_mx1[k], s_mx2[k]};
      my = {s_my0[k], s_my1[k], s_my2[k]};
    } else {
      const uint2 m01 = __ldg(reinterpret_cast<const uint2 *>(Mt + k * 6));
      const uint2 m23 = __ldg(reinterpret_cast<const uint2 *>(Mt + k * 6 + 2));
      const uint2 m45 = __ldg(reinterpret_cast<const uint2 *>(Mt + k * 6 + 4));
      mx = {m01.x, m01.y, m23.x};
      my = {m23.y, m45.x, m45.y};
    }
  };
  auto ld_pref = [&](u32 bank, u32 slot) -> fe {
    const u32 o = ((bank * SH_PREF + slot) * WS80_W_WALK + wid) * 32u + lane;
    return {s_p0[o], s_p1[o], s_p2[o]};
  };
  auto st_pref = [&](u32 bank, u32 slot, fe v) {
    const u32 o = ((bank * SH_PREF + slot) * WS80_W_WALK + wid) * 32u + lane;
    s_p0[o] = v.a; s_p1[o] = v.b; s_p2[o] = v.c;
  };
  auto ld_grp = [&](u32 bank, u32 g) -> fe {
    const u32 o = (bank * WS80_N_GRP + g) * 32u + lane;
    return {s_g0[o], s_g1[o], s_g2[o]};
  };
  auto st_grp = [&](u32 bank, u32 g, fe v) {
    const u32 o = (bank * WS80_N_GRP + g) * 32u + lane;
    s_g0[o] = v.a; s_g1[o] = v.b; s_g2[o] = v.c;
  };
  auto ld_comm = [&](u32 slot) -> fe {
    const u32 o = slot * 32u + lane;
    return {s_c0[o], s_c1[o], s_c2[o]};
  };
  auto st_comm = [&](u32 slot, fe v) {
    const u32 o = slot * 32u + lane;
    s_c0[o] = v.a; s_c1[o] = v.b; s_c2[o] = v.c;
  };

  fe pp0 = {1u, 0u, 0u}, pp1 = {1u, 0u, 0u};
  auto publish_acc = [&](u32 bank, fe acc) {
    const u32 c0 = grp * 2u;
    if (gr == 0u)      st_grp(bank, grp, acc);
    else if (gr == 1u) st_comm(c0, acc);
    else               st_comm(c0 + 1u, acc);
    d_bar80(grp + 1u, 96u);
    const fe o1 = (gr == 0u) ? ld_comm(c0) : ld_grp(bank, grp);
    const fe o2 = (gr == 2u) ? ld_comm(c0) : ld_comm(c0 + 1u);
    const fe pp = fmul_lz(o1, o2);
    d_bar80(grp + 1u, 96u);
    if (gr == 0u) st_grp(bank, grp, fmul_lz(acc, pp));
    if (bank) pp1 = pp; else pp0 = pp;
  };
  auto acquire_inv = [&](u32 bank) -> fe {
    const fe ginv = ld_grp(bank, grp);
    d_bar80(grp + 1u, 96u);
    return fmul_lz(ginv, bank ? pp1 : pp0);
  };
  auto invert_bank = [&](u32 bank) {
    const fe a0 = ld_grp(bank, 0u), a1 = ld_grp(bank, 1u), a2 = ld_grp(bank, 2u),
             a3 = ld_grp(bank, 3u), a4 = ld_grp(bank, 4u);
    const fe p1 = fmul_lz(a0, a1);
    const fe p2 = fmul_lz(p1, a2);
    const fe p3 = fmul_lz(p2, a3);
    fe rinv = kinv_t(fmul(p3, a4), s_kt);
    st_grp(bank, 4u, fmul_lz(rinv, p3)); rinv = fmul_lz(rinv, a4);
    st_grp(bank, 3u, fmul_lz(rinv, p2)); rinv = fmul_lz(rinv, a3);
    st_grp(bank, 2u, fmul_lz(rinv, p1)); rinv = fmul_lz(rinv, a2);
    st_grp(bank, 1u, fmul_lz(rinv, a0)); rinv = fmul_lz(rinv, a1);
    st_grp(bank, 0u, rinv);
  };

  fe lx[2 * B_BANK];
  fe ly[GLOBAL_Y ? 1 : (2 * B_BANK)];
  u32 lst[2 * B_BANK];
  u32 skip_pair = 0u; // bit (bank*16 + i)
  auto ld_y = [&](u32 slot, u32 w) -> fe {
    if constexpr (GLOBAL_Y) return {S[3 * NW + w], S[4 * NW + w], S[5 * NW + w]};
    return ly[slot];
  };
  auto st_y = [&](u32 slot, u32 w, fe y) {
    if constexpr (GLOBAL_Y) { S[3 * NW + w] = y.a; S[4 * NW + w] = y.b; S[5 * NW + w] = y.c; }
    else { ly[slot] = y; }
  };

  if (wid < WS80_W_WALK) {
    #pragma unroll
    for (u32 bank = 0u; bank < 2u; ++bank) {
      fe acc = {1u, 0u, 0u};
      #pragma unroll
      for (int i = 0; i < B_BANK; ++i) {
        const u32 slot = bank * (u32)B_BANK + (u32)i;
        const u32 w = slot * pr.T + gid;
        const fe x = {S[w], S[NW + w], S[2 * NW + w]};
        const fe y = {S[3 * NW + w], S[4 * NW + w], S[5 * NW + w]};
        const u32 st = pack_st(S[12 * NW + w], S[13 * NW + w]);
        lx[slot] = x; if constexpr (!GLOBAL_Y) ly[slot] = y; lst[slot] = st;
        const u32 off = st & 0xFFFu;
        fe dd = {1u, 0u, 0u};
        if (off == PACK_DEAD) {
          skip_pair |= (1u << (bank * 16u + (u32)i));
        } else {
          const u32 k = ((x.b >> 8) + off) & 2047u;
          dd = fsub(ld_mx(k), x);
          if (iszero(dd)) {
            WState ns = restart_reg<0>(S, NW, w, Mt, nullptr, pr.jmax);
            lx[slot] = ns.x; st_y(slot, w, ns.y); lst[slot] = pack_st(ns.off, ns.len);
            skip_pair |= (1u << (bank * 16u + (u32)i));
            dd = {1u, 0u, 0u};
          }
        }
        if (i > 0) st_pref(bank, (u32)(i - 1), acc);
        acc = (i == 0) ? dd : fmul_lz(acc, dd);
      }
      publish_acc(bank, acc);
    }
  }
  __syncthreads();
  if (wid == WS80_W_WALK) invert_bank(0u);
  if (tid == 0u) s_stop = 0u;
  __syncthreads();

  auto run_bank_step = [&](auto cur_c, bool need_fwd) {
    constexpr u32 cur = decltype(cur_c)::value;
    if (wid < WS80_W_WALK) {
      fe inv = acquire_inv(cur);
      fe next_acc = {1u, 0u, 0u};
      #pragma unroll
      for (int i = B_BANK - 1; i >= 0; --i) {
        const u32 slot = cur * (u32)B_BANK + (u32)i;
        const u32 sbit = 1u << (cur * 16u + (u32)i);
        const bool was_skip = (skip_pair & sbit) != 0u;
        const fe di = (i > 0) ? fmul_lz(inv, ld_pref(cur, (u32)(i - 1))) : inv;
        fe ndx = {1u, 0u, 0u};
        bool now_skip = false;
        if (was_skip) {
          const u32 st = lst[slot];
          if ((st & 0xFFFu) == PACK_DEAD) {
            now_skip = true;
          } else if (need_fwd) {
            const u32 w = slot * pr.T + gid;
            const fe x = lx[slot];
            const u32 k = ((x.b >> 8) + (st & 0xFFFu)) & 2047u;
            ndx = fsub(ld_mx(k), x);
            if (iszero(ndx)) {
              WState ns = restart_reg<0>(S, NW, w, Mt, nullptr, pr.jmax);
              lx[slot] = ns.x; st_y(slot, w, ns.y); lst[slot] = pack_st(ns.off, ns.len);
              now_skip = true; ndx = {1u, 0u, 0u};
            }
          }
        } else {
          const u32 w = slot * pr.T + gid;
          const u32 st = lst[slot];
          const u32 off = st & 0xFFFu;
          const fe x = lx[slot], y = ld_y(slot, w);
          const u32 k = ((x.b >> 8) + off) & 2047u;
          fe mx, my;
          ld_mxy(k, mx, my);
          const fe dd = fsub(mx, x);
          if (i > 0) inv = fmul_lz(inv, dd);
          const fe lam = fmul(fsub(my, y), di);
          fe x3 = fsub(fsub(fsqr(lam), x), mx);
          fe y3 = y;
          u32 nst = st;
          if (((x3.b >> 8) & 2047u) == k) {
            const u32 noff = off + 1u;
            if (noff >= 2048u) {
              WState ns = restart_reg<0>(S, NW, w, Mt, nullptr, pr.jmax);
              x3 = ns.x; y3 = ns.y; nst = pack_st(ns.off, ns.len);
            } else {
              x3 = x; nst = (st & ~0xFFFu) | noff;
            }
          } else {
            y3 = fsub(fmul(lam, fsub(x, x3)), y);
            if (gthalf(y3)) {
              u32 na, nb, nc;
              asm("sub.cc.u32  %0, %3, %6;\n\t"
                  "subc.cc.u32 %1, %4, %7;\n\t"
                  "subc.u32    %2, %5, %8;"
                  : "=&r"(na), "=&r"(nb), "=&r"(nc)
                  : "r"(P0_C), "r"(P1_C), "r"(P2_C), "r"(y3.a), "r"(y3.b), "r"(y3.c));
              y3 = {na, nb, nc};
            }
            if ((x3.a & pr.dpmask) == 0u) {
              if (toff && tent) {
                const u64 key = ((u64)x3.a >> 16) | ((u64)x3.b << 16) | ((u64)x3.c << 48);
                const u32 b = (u32)(key >> (64 - BB));
                const u32 mid = (u32)(key >> (64 - BB - 32));
                u32 lo = __ldg(&toff[b]), hi = __ldg(&toff[b + 1u]);
                while (lo < hi) {
                  const u32 m = lo + ((hi - lo) >> 1);
                  if ((u32)(__ldg(&tent[m]) >> 32) < mid) lo = m + 1u;
                  else hi = m;
                }
                const u32 end = __ldg(&toff[b + 1u]);
                for (u32 pos = lo; pos < end; pos++) {
                  const u64 e = __ldg(&tent[pos]);
                  if ((u32)(e >> 32) != mid) break;
                  const u32 idx = atomicAdd((u32 *)hit_cnt, 1u);
                  if (idx < pr.cap) hits[idx] = {x3.a, x3.b, x3.c, w + pr.woff, S[14 * NW + w], (u32)e, 0u, 0u, 0u, pos};
                }
              }
              WState ns = restart_reg<0>(S, NW, w, Mt, nullptr, pr.jmax);
              x3 = ns.x; y3 = ns.y; nst = pack_st(ns.off, ns.len);
            } else {
              const u32 len = (st >> 12) + 1u;
              if (len >= pr.maxlen) {
                WState ns = restart_reg<0>(S, NW, w, Mt, nullptr, pr.jmax);
                x3 = ns.x; y3 = ns.y; nst = pack_st(ns.off, ns.len);
              } else {
                nst = len << 12;
              }
            }
          }
          lx[slot] = x3; st_y(slot, w, y3); lst[slot] = nst;
          if ((nst & 0xFFFu) == PACK_DEAD) {
            now_skip = true;
          } else if (need_fwd) {
            const u32 nk = ((x3.b >> 8) + (nst & 0xFFFu)) & 2047u;
            ndx = fsub(ld_mx(nk), x3);
            if (iszero(ndx)) {
              WState ns = restart_reg<0>(S, NW, w, Mt, nullptr, pr.jmax);
              lx[slot] = ns.x; st_y(slot, w, ns.y); lst[slot] = pack_st(ns.off, ns.len);
              now_skip = true; ndx = {1u, 0u, 0u};
            }
          }
        }
        if (now_skip) skip_pair |= sbit; else skip_pair &= ~sbit;
        if (need_fwd) {
          if (i > 0) st_pref(cur, (u32)(i - 1), ndx);
          else next_acc = ndx;
        }
      }
      if (need_fwd) {
        fe acc = next_acc;
        #pragma unroll
        for (int i = 1; i < B_BANK; ++i) {
          const fe ndx = ld_pref(cur, (u32)(i - 1));
          st_pref(cur, (u32)(i - 1), acc);
          acc = fmul_lz(acc, ndx);
        }
        publish_acc(cur, acc);
      }
    } else {
      if (need_fwd || cur == 0u) invert_bank(cur ^ 1u);
    }
  };

  for (u32 it = 0u; it < steps; ++it) {
    if ((it & 15u) == 0u && s_stop) break;
    const bool need_fwd = (it + 1u < steps);
    run_bank_step(Ws80Tag<0u>{}, need_fwd);
    __syncthreads();
    run_bank_step(Ws80Tag<1u>{}, need_fwd);
    if ((it & 15u) == 15u && tid == 0u) s_stop = (*hit_cnt != 0u);
    __syncthreads();
  }

  if (wid < WS80_W_WALK) {
    #pragma unroll
    for (u32 slot = 0u; slot < (u32)(2 * B_BANK); ++slot) {
      const u32 w = slot * pr.T + gid;
      S[w] = lx[slot].a; S[NW + w] = lx[slot].b; S[2 * NW + w] = lx[slot].c;
      if constexpr (!GLOBAL_Y) {
        S[3 * NW + w] = ly[slot].a; S[4 * NW + w] = ly[slot].b; S[5 * NW + w] = ly[slot].c;
      }
      const u32 off = lst[slot] & 0xFFFu;
      S[12 * NW + w] = (off == PACK_DEAD) ? DEAD : off;
      S[13 * NW + w] = lst[slot] >> 12;
    }
  }
}

static void launch_serve80(u32 grid, u32 blk, u32 *dS, const u32 *dM,
                           const u32 *dToff, const u64 *dTent, volatile u32 *dHitCnt,
                           const volatile u32 *dStop, Hit80 *dHits, Params pr) {
  static const int use_ws = (int)env_u32("PRE80_WS", 1u, 0u, 1u);
  static const int ws_smem_mt = (int)env_u32("PRE80_WS_SMEM_MT", 1u, 0u, 1u);
  const bool can_ws = use_ws && (pr.T % WS80_WALK_T) == 0u && (pr.W == 4u || pr.W == 6u || pr.W == 8u);
  if (can_ws) {
    static std::mutex ws_mu;
    static bool ws_done[64] = {};
    int cdev = 0; CK(cudaGetDevice(&cdev));
    const u32 ws_grid = pr.T / WS80_WALK_T;
    {
      std::lock_guard<std::mutex> lk(ws_mu);
      if (cdev < 0 || cdev >= 64 || !ws_done[cdev]) {
        CK(cudaFuncSetAttribute(k_serve80_ws<2, 0, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)ws80_smem_bytes<2, 0>()));
        CK(cudaFuncSetAttribute(k_serve80_ws<2, 1, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)ws80_smem_bytes<2, 1>()));
        CK(cudaFuncSetAttribute(k_serve80_ws<3, 0, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)ws80_smem_bytes<3, 0>()));
        CK(cudaFuncSetAttribute(k_serve80_ws<3, 1, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)ws80_smem_bytes<3, 1>()));
        CK(cudaFuncSetAttribute(k_serve80_ws<4, 0, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)ws80_smem_bytes<4, 0>()));
        CK(cudaFuncSetAttribute(k_serve80_ws<4, 1, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)ws80_smem_bytes<4, 1>()));
        if (cdev >= 0 && cdev < 64) ws_done[cdev] = true;
      }
    }
    if (pr.W == 4u) {
      if (ws_smem_mt) k_serve80_ws<2, 1, 0><<<ws_grid, WS80_THREADS, ws80_smem_bytes<2, 1>()>>>(dS, dM, dToff, dTent, dHitCnt, dHits, pr);
      else            k_serve80_ws<2, 0, 0><<<ws_grid, WS80_THREADS, ws80_smem_bytes<2, 0>()>>>(dS, dM, dToff, dTent, dHitCnt, dHits, pr);
    } else if (pr.W == 6u) {
      if (ws_smem_mt) k_serve80_ws<3, 1, 0><<<ws_grid, WS80_THREADS, ws80_smem_bytes<3, 1>()>>>(dS, dM, dToff, dTent, dHitCnt, dHits, pr);
      else            k_serve80_ws<3, 0, 0><<<ws_grid, WS80_THREADS, ws80_smem_bytes<3, 0>()>>>(dS, dM, dToff, dTent, dHitCnt, dHits, pr);
    } else {
      if (ws_smem_mt) k_serve80_ws<4, 1, 0><<<ws_grid, WS80_THREADS, ws80_smem_bytes<4, 1>()>>>(dS, dM, dToff, dTent, dHitCnt, dHits, pr);
      else            k_serve80_ws<4, 0, 0><<<ws_grid, WS80_THREADS, ws80_smem_bytes<4, 0>()>>>(dS, dM, dToff, dTent, dHitCnt, dHits, pr);
    }
    return;
  }
  if (pr.W == 6u) {
    fprintf(stderr, "pre80_cuda: W=6 requires PRE80_WS=1 and T divisible by %u (got T=%u, PRE80_WS=%d)\n",
            WS80_WALK_T, pr.T, use_ws);
    exit(2);
  }
  // Shared-memory carveout: by default the driver gives this kernel the maximum shared memory, which leaves
  // L1 too small for the 48 KB step table Mt (read twice per step, random rows).  Asking for 50% keeps 4
  // blocks/SM resident at W<=4 and gives the rest to L1: W=4 kernel 29.4 -> 38.9 Gsteps/s on an RTX 5090.
  // W=8 needs the larger shared setting (4 x 17 KB) and keeps the default.  PRE80_CARVE overrides (percent).
  // Function attributes are per device: set once per device (idempotent, so racing threads are harmless).
  static std::atomic<unsigned long long> carve_mask{0};
  int cdev = 0; cudaGetDevice(&cdev);
  if (!(carve_mask.load() & (1ull << (cdev & 63)))) {
    carve_mask.fetch_or(1ull << (cdev & 63));
    const int cv = (int)env_u32("PRE80_CARVE", 50u, 0u, 100u);
    cudaFuncSetAttribute(k_serve80<1, 0>, cudaFuncAttributePreferredSharedMemoryCarveout, cv);
    cudaFuncSetAttribute(k_serve80<2, 0>, cudaFuncAttributePreferredSharedMemoryCarveout, cv);
    cudaFuncSetAttribute(k_serve80<4, 0>, cudaFuncAttributePreferredSharedMemoryCarveout, cv);
  }
  if (pr.W == 1u) k_serve80<1, 0><<<grid, blk>>>(dS, dM, NULL, dToff, dTent, dHitCnt, dStop, dHits, pr);
  else if (pr.W == 2u) k_serve80<2, 0><<<grid, blk>>>(dS, dM, NULL, dToff, dTent, dHitCnt, dStop, dHits, pr);
  else if (pr.W == 4u) k_serve80<4, 0><<<grid, blk>>>(dS, dM, NULL, dToff, dTent, dHitCnt, dStop, dHits, pr);
  else k_serve80<8, 0><<<grid, blk>>>(dS, dM, NULL, dToff, dTent, dHitCnt, dStop, dHits, pr);
}

__global__ void k_ftest80(const u32 *in, u32 *out, int n) {
  int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= n) return;
  fe a = {in[i * 6], in[i * 6 + 1], in[i * 6 + 2]}, b = {in[i * 6 + 3], in[i * 6 + 4], in[i * 6 + 5]};
  const fe q = fmul_lz(a, b);   // lazy product, then a lazy product of a lazy (possibly non-canonical) value
  fe r[8] = {fmul(a, b), fsub(a, b), fadd(a, b), finv(a), fsqr(a), kinv(a), q, fmul_lz(q, q)};
  for (int j = 0; j < 8; j++) { out[i * 24 + j * 3] = r[j].a; out[i * 24 + j * 3 + 1] = r[j].b; out[i * 24 + j * 3 + 2] = r[j].c; }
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
        fprintf(stderr, "pre80_cuda: loaded sidecar %s (%.2f GB) -> instant table lookup!\n", spath, (double)sbytes / 1e9);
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
  // second hit buffer + pinned counters: the solve loop keeps one launch queued ahead (no idle gap per launch)
  u32 *dHitCnt2, *hCnt;
  Hit80 *dHits2;
  cudaStream_t cs;     // non-blocking stream for hit copies while the next launch runs
  cudaEvent_t ev[2];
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
  CK(cudaMalloc(&c.dHitCnt2, sizeof(u32)));
  CK(cudaMalloc(&c.dHits2, 1024 * sizeof(Hit80)));
  CK(cudaHostAlloc(&c.hCnt, 2 * sizeof(u32), cudaHostAllocDefault));
  CK(cudaStreamCreateWithFlags(&c.cs, cudaStreamNonBlocking));
  CK(cudaEventCreateWithFlags(&c.ev[0], cudaEventDisableTiming));
  CK(cudaEventCreateWithFlags(&c.ev[1], cudaEventDisableTiming));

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
      // 256 iterations per launch (PRE80_ITERS overrides): the kernel still exits within 16 iterations of a
      // table hit (it polls the device hit counter), so a larger launch only amortises the host round trip.
      // Measured on one 600 W RTX 5090, 25.7 GB table, T=87040 W=4: 64 -> 256 iters = 581 -> 542 ms mean solve.
      static const u32 serve_iters = env_u32("PRE80_ITERS", 256u, 1u, 1u << 24);
      Params pr = {c.T, c.W, serve_iters, (u32)dpmask, MAXLEN, 1024u, 0xFFFFFFFFu, c.woff};
      // No host-mapped stop flag in the kernel: thread 0 of every block polling it over PCIe every 16
      // iterations cost ~1.3 ms per 64-iteration launch (2.09 vs 0.86 ms; mean solve 1290 -> 581 ms on one
      // 5090).  Other GPUs stop at their next launch boundary once `found` is set (<= one launch, ~2 ms).
      (void)dStop;
      // Double-buffered launches: launch b+1 is queued before the hit counter of launch b is read, so the GPU
      // never waits on the host round trip (memset + launch + counter copy cost ~58 us per 1.7 ms launch, 3.3%
      // of GPU time).  Each launch has its own counter and hit buffer.  A launch still in flight when the
      // answer is found just finishes in the background; the next solve's work queues behind it.
      u32 *cnt[2] = {c.dHitCnt, c.dHitCnt2};
      Hit80 *hbuf[2] = {c.dHits, c.dHits2};
      auto enqueue = [&](int b) {
        CK(cudaMemsetAsync(cnt[b], 0, sizeof(u32), 0));
        launch_serve80(grid, blk, c.dS, c.dM, c.dToff, c.dTent, cnt[b], nullptr, hbuf[b], pr);
        CK(cudaMemcpyAsync(&c.hCnt[b], cnt[b], sizeof(u32), cudaMemcpyDeviceToHost, 0));
        CK(cudaEventRecord(c.ev[b], 0));
      };
      // PRE80_SINGLEBUF=1 restores the old one-launch-at-a-time loop. The double-buffered path has since been
      // validated across 8 GPUs (15/15 correct scalars, each checked with d*G == Q).
      static const bool single = env_u32("PRE80_SINGLEBUF", 0u, 0u, 1u) != 0u;
      int cur = 0;
      bool first = true;
      enqueue(0);
      while (!found.load(std::memory_order_relaxed)) {
        if (!single) enqueue(cur ^ 1);
        else if (!first) enqueue(cur);
        first = false;
        CK(cudaEventSynchronize(c.ev[cur]));
        const int b = cur;
        if (!single) cur ^= 1;
        u32 n = c.hCnt[b];
        if (n > 1024u) n = 1024u;
        if (n) {
          CK(cudaMemcpyAsync(c.hHits, hbuf[b], n * sizeof(Hit80), cudaMemcpyDeviceToHost, c.cs));
          CK(cudaStreamSynchronize(c.cs));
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
                  fprintf(stderr, "pre80_cuda[dev %d]: init=%.1fms gpu=%.1fms replay=%.1fms total=%.1fms\n",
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
    fprintf(stderr, "usage: pre80_cuda fieldtest|bench [dev]\n"
                    "       pre80_cuda build <out.raw> <start_sess> <num_sess> [dev]\n"
                    "       pre80_cuda finalize <in1.raw> [in2.raw ...] <out.bin>\n"
                    "       pre80_cuda selftest|serve <table> [--devs 0,1,...] [--T 87040] [--W 4]\n");
    return 1;
  }
  setup_curve();
  if (!mul(N, G).inf) { fprintf(stderr, "bad curve\n"); return 1; }

  if (!strcmp(argv[1], "fieldtest")) {
    int dev = argc > 2 ? atoi(argv[2]) : 0;
    CK(cudaSetDevice(dev));
    const int n = 1 << 16;
    u32 *in, *out; CK(cudaMallocManaged(&in, n * 6 * 4)); CK(cudaMallocManaged(&out, n * 24 * 4));
    u128 *va = (u128 *)malloc(n * 16), *vb = (u128 *)malloc(n * 16); u64 st = 12345;
    for (int i = 0; i < n; i++) {
      va[i] = ((((u128)splitmix_r(&st)) << 64) | splitmix_r(&st)) % P;
      vb[i] = ((((u128)splitmix_r(&st)) << 64) | splitmix_r(&st)) % P;
      if (i < 4) { va[i] = i < 2 ? P - 1 - i : i; vb[i] = i & 1 ? P - 1 : 0; }
      // inputs whose Kaliski run has a shift count >= 32 inside the loop (found by search; ~1 in 1e8 inputs),
      // and powers of two that need a >= 32-bit initial shift: they exercise kinv's out-of-line path
      static const u32 rare[15 * 3] = {
        0xae665b55u, 0x72b1624au, 0x0000296eu, 0xb81882d8u, 0x71c9effdu, 0x00001371u, 0x06bde07du, 0x8f424720u, 0x0000dd58u,
        0xa846142au, 0x0a0c730cu, 0x00006445u, 0x66fbf64du, 0xcd9996a0u, 0x000002c9u, 0x85f0ac5fu, 0x20bf7f74u, 0x0000b9d5u,
        0xfe39e76cu, 0xde1c98e7u, 0x0000f49cu, 0xd019d2f2u, 0xa0927151u, 0x0000dafeu, 0xc184464fu, 0xde0f24a3u, 0x0000d833u,
        0xaaaaaa95u, 0x519bba14u, 0x00002e49u, 0xf83b5e31u, 0x5d85f1fbu, 0x00000cc4u, 0x55471eafu, 0x39c77e00u, 0x00007f3eu,
        0u, 1u, 0u, 0u, 0u, 1u, 0u, 0u, 0x8000u};
      if (i >= 4 && i < 19) va[i] = fromlimbs(rare[(i - 4) * 3], rare[(i - 4) * 3 + 1], rare[(i - 4) * 3 + 2]);
      if (!va[i]) va[i] = 1;
      tolimbs(va[i], in + i * 6); tolimbs(vb[i], in + i * 6 + 3);
    }
    k_ftest80<<<(n + 255) / 256, 256>>>(in, out, n); CK(cudaDeviceSynchronize());
    int bad = 0;
    for (int i = 0; i < n; i++) {
      const u128 m = mulm(va[i], vb[i]);
      u128 ex[6] = {m, subm(va[i], vb[i]), addm(va[i], vb[i]), invm(va[i]), mulm(va[i], va[i]), invm(va[i])};
      for (int j = 0; j < 6; j++) if (fromlimbs(out[i * 24 + j * 3], out[i * 24 + j * 3 + 1], out[i * 24 + j * 3 + 2]) != ex[j]) bad++;
      // fmul_lz: below 2^80 and congruent mod p (not necessarily < p)
      const u128 lq = fromlimbs(out[i * 24 + 18], out[i * 24 + 19], out[i * 24 + 20]);
      const u128 lq2 = fromlimbs(out[i * 24 + 21], out[i * 24 + 22], out[i * 24 + 23]);
      if ((lq >> 80) || (lq2 >> 80) || lq % P != m || lq2 % P != mulm(m, m)) bad++;
    }
    int badk = 0;   /* host replay inversion vs the Fermat reference */
    for (int i = 0; i < n; i++) if (invm_kal(va[i]) != invm(va[i])) badk++;
    for (u128 e = 1; e < 70; e++) { if (invm_kal(e) != invm(e)) badk++; if (invm_kal(P - e) != invm(P - e)) badk++; }
    if (badk) fprintf(stderr, "pre80_cuda fieldtest: host invm_kal %d mismatches\n", badk);
    bad += badk;
    printf("pre80_cuda fieldtest: %d mismatches -> %s\n", bad, bad ? "BROKEN" : "ok");
    return bad != 0;
  }

  if (!strcmp(argv[1], "bench")) {
    int dev = argc > 2 ? atoi(argv[2]) : 0;
    u32 T = env_u32("PRE80_T", 87040u, 1u, 1u << 24);
    u32 W = env_u32("PRE80_W", 4u, 1u, 12u);
    if (W != 1u && W != 2u && W != 4u && W != 6u && W != 8u) W = 4u;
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
    printf("pre80_cuda bench (dev=%d T=%u W=%u): %.2f Gsteps/s (%.2f ms/launch)\n",
           dev, T, W, steps / el / 1e9, el * 1e3 / launches);
    return 0;
  }

  if (!strcmp(argv[1], "build")) {
    if (argc < 5) { fprintf(stderr, "usage: pre80_cuda build <out.raw> <start_sess> <num_sess> [dev]\n"); return 1; }
    const char *raw_path = argv[2];
    char *end1 = nullptr, *end2 = nullptr;
    long start_l = strtol(argv[3], &end1, 10);
    long num_l   = strtol(argv[4], &end2, 10);
    if (!argv[3][0] || *end1 != '\0' || !argv[4][0] || *end2 != '\0' ||
        start_l < 0 || num_l < 0 || start_l > 16 || num_l > 16 - start_l) {
      fprintf(stderr, "invalid session range (must satisfy 0 <= start, num; start + num <= 16)\n");
      return 1;
    }
    u32 start_s = (u32)start_l, num_s = (u32)num_l;
    int dev = argc > 5 ? atoi(argv[5]) : 0;
    CK(cudaSetDevice(dev));
    // NW = 262,144 = exact 18-bit w space.  Walks depend only on (session, w, j), so any T x W = 2^18 builds the same
    // table.  Default W=4 (T=65536): 27.9 vs 17.8 Gsteps/s for W=8 (T=32768, 256 blocks, spills) on an RTX 5090.
    const u32 W = env_u32("PRE80_BUILD_W", 4u, 4u, 8u);
    if (W != 4u && W != 8u) { fprintf(stderr, "PRE80_BUILD_W must be 4 or 8\n"); return 1; }
    const u32 NW = 1u << 18, T = NW / W;
    {
      const int cv = (int)env_u32("PRE80_CARVE", 50u, 0u, 100u);
      if (W == 4u) cudaFuncSetAttribute(k_serve80<4, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, cv);
    }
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
        if (W == 4u) k_serve80<4, 1><<<grid, blk>>>(dS, dM, dMa, NULL, NULL, dHitCnt, NULL, dHits, pr);
        else k_serve80<8, 1><<<grid, blk>>>(dS, dM, dMa, NULL, NULL, dHitCnt, NULL, dHits, pr);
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
    if (argc < 4) { fprintf(stderr, "usage: pre80_cuda finalize <in1.raw> [in2.raw ...] <out.bin>\n"); return 1; }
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
    if (argc < 3) { fprintf(stderr, "usage: pre80_cuda mkq <table.bin>\n"); return 1; }
    if (!load_table(argv[2])) { fprintf(stderr, "bad table\n"); return 1; }
    u64 e = h_tent[h_tn / 2]; u128 s = table_scalar((u32)e), d = subn(s, BETA); pt Qp = mul(d, G);
    printf("%llx%016llx %llx%016llx ", (unsigned long long)(u64)(Qp.x >> 64), (unsigned long long)(u64)Qp.x,
           (unsigned long long)(u64)(Qp.y >> 64), (unsigned long long)(u64)Qp.y);
    phex(stdout, d); printf("\n"); return 0;
  }

  if (!strcmp(argv[1], "serve") || !strcmp(argv[1], "selftest")) {
    bool is_test = !strcmp(argv[1], "selftest");
    if (argc < 3) { fprintf(stderr, "usage: pre80_cuda %s <table.bin> [--devs D,...] [--T T] [--W W]\n", argv[1]); return 1; }
    const char *tbl = argv[2];
    // Parse the per-solve tunables now so a bad value fails here, not after loading ~25 GB.
    (void)env_u32("PRE80_ITERS", 256u, 1u, 1u << 24);
    (void)env_u32("PRE80_SINGLEBUF", 0u, 0u, 1u);
    std::vector<int> devs;
    // Default W=4: with the current kernel, selftest on one RTX 5090 averages 322 ms at W=4 vs 616 ms at W=8
    // (W=8 spills registers and needs the max-shared carveout).  gpu_sweep_runner.py passes no --W.
    u32 T = 87040u, W = 4u;
    for (int i = 3; i < argc; i++) {
      if (!strcmp(argv[i], "--devs") && i + 1 < argc) {
        char *s = strdup(argv[++i]);
        for (char *p = strtok(s, ","); p; p = strtok(NULL, ",")) devs.push_back(atoi(p));
        free(s);
      } else if (!strcmp(argv[i], "--T") && i + 1 < argc) T = (u32)atoi(argv[++i]);
      else if (!strcmp(argv[i], "--W") && i + 1 < argc) W = (u32)atoi(argv[++i]);
    }
    if (W != 1u && W != 2u && W != 4u && W != 6u && W != 8u) W = 4u;
    if (devs.empty()) devs.push_back(0);
    double t0 = now_s();
    if (!load_table(tbl)) { fprintf(stderr, "cannot load %s\n", tbl); return 1; }
    fprintf(stderr, "pre80_cuda: loaded %llu entries from %s in %.2fs\n", (unsigned long long)h_tn, tbl, now_s() - t0);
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
    fprintf(stderr, "pre80_cuda: %zu GPUs pre-warmed (NW=%u/GPU) in %.2fs\n", devs.size(), T * W, now_s() - t0);

    CK(cudaSetDevice(ctxs[0].dev));
    u32 *hStop = nullptr;
    CK(cudaHostAlloc(&hStop, sizeof(u32), cudaHostAllocMapped));
    *hStop = 0u;

    if (is_test) {
      u64 st = 0x805E1F7E57ULL;
      double sum = 0;
      int ntrials = (int)env_u32("PRE80_NTRIALS", 10u, 1u, 1000000u);   // 10 Qs: se ~20%; use 400 to rank changes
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
      fprintf(stderr, "pre80_cuda: solved in %.1f ms\n", ms);
      if (ans_d) { phex(stdout, ans_d); printf("\n"); } else printf("error\n");
      fflush(stdout);
    }
    return 0;
  }
  return 1;
}
