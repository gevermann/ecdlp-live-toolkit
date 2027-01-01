/*
 * rho109.cu -- CUDA walker for the table-compatible van Oorschot-Wiener rho
 * of walk109.h (ECCp-109 and the small test curves).  DP records are meant to
 * be BIT-IDENTICAL to walk109.h's walk for the same (params, Q, run_seed,
 * node, epoch, w, j).
 *
 * Validate any new GPU architecture with `rho109 fieldtest` and `rho109 selftest`.
 *
 *   rho109 fieldtest <params> [--n N] [--dev K]
 *   rho109 selftest  <params> [--dpb B] [--seconds S] [--table-mode] [--seed S] [--epoch E] [--dev K]
 *   rho109 walk      <params> <Qx> <Qy> --node N --seed S --dpb B --epoch E --out FILE|DIR
 *                    [--table-mode] [--dev K] [--max-seconds T] [--stats SEC]
 *   rho109 bench     <params> [--dpb B] [--seconds S] [--dev K]
 *   geometry: env PRE_T (65536), PRE_W (32), PRE_IT (64), PRE_BLK (64); T*W <= 2^21.
 *   host threads (start points, selftest verification): env RHO_THREADS (default: online cores).
 *   build-time: -DW109_STEP_BITS=13 (default r = 8192; >13 requires omitting -DW109_R116; ALL binaries must agree),
 *               -DW109_NO_SQR (inversion uses the generic product instead of the squaring).
 *
 * walk mode: --node, --seed, --dpb and --epoch are REQUIRED (no silent
 * defaults).  --epoch is the incarnation counter of the node (< 2^18): a node
 * that is restarted MUST get a new epoch (e.g. minutes since run start) or it
 * re-walks exactly the trails it already delivered.  If --out is a directory
 * the file is DIR/node%03u.e%05u.dp.
 *
 * DESIGN
 *  Field: 4x32-bit limbs, Montgomery R = 2^128 (same representation as
 *  walk109.h, so X^ is identical).  CIOS with 64-bit accumulators
 *  ((u64)a*b + t + c never overflows 64 bits); no inline PTX.
 *
 *  Lazy reduction (the ONLY lazy values are Montgomery products):
 *    d_mm_lazy(a,b) returns t == a*b/R (mod p) without the final subtraction.
 *    Claim: a,b < 2p  =>  t < 2p.   Proof: t = (a*b + M*p)/R with M < R, so
 *    t < a*b/R + p < p*(4p/R) + p < 2p because p < 2^110 gives 4p < R.
 *    Row invariant: after row i, t_i < a + p < 3p < 2^112, so t fits 4 limbs
 *    and the 5th limb is zero after every shift; inside a row the value is
 *    < 3p + 3p*2^32 < 2^144, so 5 limbs suffice.
 *    Lazy values (< 2p < 2^111) only ever feed another Montgomery product:
 *    the prefix products, the running inverse, 1/dd, lambda, and the powers
 *    inside d_finv.  Everything that feeds an add/sub/compare/branchk/DP
 *    test/store (x3, y3, dd, inverse output, a) is fully reduced to [0,p)
 *    resp. [0,n) first (d_mm = d_mred(d_mm_lazy)).  Montgomery products are
 *    unique mod p, so the reduced results equal walk109.h's bit for bit.
 *
 *  Squaring (d_msqr_lazy): 8-limb product with the 6 cross products computed
 *  once and doubled, then 4 Montgomery reduction rows.  a < 2p < 2^111 gives
 *  a^2 + M*p < 2^222 + 2^238 < 2^256 (8 limbs, no lost carry) and the result
 *  (a^2 + M*p)/R < 2p exactly as for the product.  30 instead of 36 32x32
 *  multiplies.  Used ONLY inside d_finv (110 of its ~153 products are
 *  squarings).  fieldtest compares it with the generic product and the host.
 *
 *  Inversion: Fermat x^(p-2), 2-bit fixed window, runtime exponent (uniform
 *  across the warp: no divergence).  About 150 products for a 109-bit p.
 *
 *  Walk kernel: pre96 structure.  Thread gid owns walkers w = i*T + gid
 *  (i < W); one batched inversion per iteration; PRE holds the prefix product
 *  and the branch index.  `w` is the id slot, so geometry only decides which
 *  ids exist, never a trail's content.
 *
 *  Step table: r = W109_NSTEPS = 2^W109_STEP_BITS entries in GLOBAL memory:
 *  r*32 B of points (MXY) + r*16 B of scalars (MC); 256 KB + 128 KB at the
 *  default r = 8192.
 *
 *  Per-walker state (SoA columns of NW words): X[4] Y[4] A[4] SX[4] SY[4]
 *  SA[4] OFF LENLO LENHI JF CYC.  A's bit 127 holds the sign flag
 *  (n < 2^111).  JF = j | sinf<<16.  OFF = 0..r-1, OFF_PEND or OFF_DEAD.
 *  CYC = short-cycle tag (walk109.h: recorded at len == 0 mod CYC_PERIOD,
 *  compared at len == CYC_LAG mod CYC_PERIOD; a match abandons the trail).
 *
 *  Output overflow: a DP that finds the buffer full is NOT dropped; the
 *  walker parks (OFF_PEND, state = the DP) and re-emits at the first
 *  iteration of a later launch, then restarts.  Only timing changes.
 *
 *  Start points: host pthreads calling walk109.h's w109_walker_init verbatim
 *  (the golden derivation, including the S == O skip rule and the epoch).
 */
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <ctime>
#include <vector>
#include <algorithm>
#include <atomic>
#include <mutex>
#include <pthread.h>
#include <unistd.h>
#include <sys/stat.h>
#include <cuda_runtime.h>
#include "walk109.h"
#include "dpfilter109.h"

typedef uint32_t u32;

/* ===================================================================== */
/*                              device side                              */
/* ===================================================================== */
struct fe { u32 l0, l1, l2, l3; };            /* field: 4x29b (W109_R116) or 4x32b; scalar: always 4x32b */

struct DevConst {
  fe p, p_half, n, one, pm2; /* field modulus, p>>1, group order (32b), R mod p, p-2 (32b) */
  fe Dx, Dy, D2x, D2y;       /* D = DELTA*G and 2D (Montgomery affine) */
  fe delta;                  /* DELTA (plain scalar mod n, 32b) */
  u32 n0;                    /* -p^-1 mod 2^29 (W109_R116) or mod 2^32 */
  u32 ntriples;              /* number of 3-bit digits of p-2 */
  u32 d2inf;                 /* 2D is the point at infinity */
  u32 T, W, iters, cap;
  u32 dpm_lo, dpm_hi;        /* DP mask (low 64 bits of X^) */
  u32 lim_lo, lim_hi;        /* MAXLEN + 1 */
  u32 jmax;
};
__constant__ DevConst dC;
/* acc: accepted steps; rst: restarts after a DP / degenerate step / off
 * overflow; cyc: trails abandoned by the short-cycle rule; mxl: trails
 * abandoned at MAXLEN; rej: rejected step attempts; def: DPs parked. */
struct Ctl { unsigned long long acc, rst, rej, def, cyc, mxl; unsigned int cnt, pad; };

enum { C_X = 0, C_Y = 4, C_A = 8, C_SX = 12, C_SY = 16, C_SA = 20,
       C_OFF = 24, C_LLO = 25, C_LHI = 26, C_JF = 27, C_CYC = 28, NCOL = 29 };
enum { P_ACC = 0, P_KF = 4, NPRE = 5 };
#define OFF_DEAD 0xFFFFFFFFu
#define OFF_PEND 0xFFFFFFFEu
#define OFF_PARK 0xFFFFFFFDu
#define KF_SKIP  0xFFFFFFFFu
#define KF_OFFNZ 0x00010000u
#define REC_WORDS 10u        /* x[4], a[4] (bit 127 = neg), w, j */
W109_STATIC_ASSERT(W109_STEP_BITS <= 16, "KF packs the branch index below KF_OFFNZ (bit 16)");

__host__ __device__ __forceinline__ fe fe_make(u32 a, u32 b, u32 c, u32 d) {
  fe r; r.l0 = a; r.l1 = b; r.l2 = c; r.l3 = d; return r;
}
__device__ __forceinline__ fe d_ld(const u32 *S, u32 NW, u32 w, u32 col) {
  const uint4 v = ((const uint4 *)(S + (size_t)col * NW))[w];
  return fe_make(v.x, v.y, v.z, v.w);
}
__device__ __forceinline__ void d_st(u32 *S, u32 NW, u32 w, u32 col, fe v) {
  ((uint4 *)(S + (size_t)col * NW))[w] = make_uint4(v.l0, v.l1, v.l2, v.l3);
}
__device__ __forceinline__ fe d_ldm(const u32 *M, u32 idx) {
  return fe_make(M[idx], M[idx + 1u], M[idx + 2u], M[idx + 3u]);
}
__device__ __forceinline__ fe d_ldm_ro(const u32 *__restrict__ M, u32 idx) {
  const uint4 v = __ldg((const uint4 *)(M + idx));
  return fe_make(v.x, v.y, v.z, v.w);
}
__device__ __forceinline__ void d_stm(u32 *M, u32 idx, fe v) {
  M[idx] = v.l0; M[idx + 1u] = v.l1; M[idx + 2u] = v.l2; M[idx + 3u] = v.l3;
}
__device__ __forceinline__ bool d_iszero(fe a) { return (a.l0 | a.l1 | a.l2 | a.l3) == 0u; }
__device__ __forceinline__ bool d_eq(fe a, fe b) {
  return ((a.l0 ^ b.l0) | (a.l1 ^ b.l1) | (a.l2 ^ b.l2) | (a.l3 ^ b.l3)) == 0u;
}

/* -------------------- 4x32-bit scalar arithmetic (mod n) ---------------- */
__device__ __forceinline__ u32 d_s_sub4(fe a, fe b, fe &r) {
  u32 br;
  asm("sub.cc.u32 %0, %5, %9;\n\t"
      "subc.cc.u32 %1, %6, %10;\n\t"
      "subc.cc.u32 %2, %7, %11;\n\t"
      "subc.cc.u32 %3, %8, %12;\n\t"
      "subc.u32 %4, 0, 0;"
      : "=r"(r.l0), "=r"(r.l1), "=r"(r.l2), "=r"(r.l3), "=r"(br)
      : "r"(a.l0), "r"(a.l1), "r"(a.l2), "r"(a.l3),
        "r"(b.l0), "r"(b.l1), "r"(b.l2), "r"(b.l3));
  return br & 1u;
}
__device__ __forceinline__ fe d_s_add4(fe a, fe b) {
  fe r;
  asm("add.cc.u32 %0, %4, %8;\n\t"
      "addc.cc.u32 %1, %5, %9;\n\t"
      "addc.cc.u32 %2, %6, %10;\n\t"
      "addc.u32 %3, %7, %11;"
      : "=r"(r.l0), "=r"(r.l1), "=r"(r.l2), "=r"(r.l3)
      : "r"(a.l0), "r"(a.l1), "r"(a.l2), "r"(a.l3),
        "r"(b.l0), "r"(b.l1), "r"(b.l2), "r"(b.l3));
  return r;
}
__device__ __forceinline__ fe d_s_mred(fe t, fe m) {
  fe r; const u32 br = d_s_sub4(t, m, r);
  return br ? t : r;
}
__device__ __forceinline__ fe d_s_madd(fe a, fe b, fe m) { return d_s_mred(d_s_add4(a, b), m); }
__device__ __forceinline__ fe d_s_mneg(fe a, fe m) {
  fe r; d_s_sub4(m, a, r);
  return d_iszero(a) ? a : r;
}

/* -------------------- field arithmetic (mod p) -------------------------- */
#ifdef W109_R116
/* Radix-2^29 field representation: value = l0 + l1*2^29 + l2*2^58 + l3*2^87
 * with l_i in [0, 2^29-1] (and l3 < 2^25 for lazy < 2p < 2^112).
 * Deferred-carry CIOS eliminates all carry-flag (CC) chains inside the inner
 * multiply-accumulate loops, exposing 4-way IMAD.WIDE ILP on Blackwell. */
#define W109_M29 0x1FFFFFFFu

__device__ __forceinline__ u32 d_f_sub4(fe a, fe b, fe &r) {
#if defined(__CUDA_ARCH__)
  u32 d0, d1, d2, d3, br;
  asm("sub.cc.u32  %0, %5, %9;\n\t"
      "subc.cc.u32 %1, %6, %10;\n\t"
      "subc.cc.u32 %2, %7, %11;\n\t"
      "subc.cc.u32 %3, %8, %12;\n\t"
      "subc.u32    %4, 0, 0;"
      : "=&r"(d0), "=&r"(d1), "=&r"(d2), "=&r"(d3), "=r"(br)
      : "r"(a.l0), "r"(a.l1), "r"(a.l2), "r"(a.l3),
        "r"(b.l0), "r"(b.l1), "r"(b.l2), "r"(b.l3));
  r.l0 = d0 & W109_M29;
  r.l1 = d1 & W109_M29;
  r.l2 = d2 & W109_M29;
  r.l3 = d3 & W109_M29;
  return br & 1u;
#else
  int32_t d = (int32_t)a.l0 - (int32_t)b.l0;          r.l0 = (u32)d & W109_M29;
  d = (int32_t)a.l1 - (int32_t)b.l1 + (d >> 31);      r.l1 = (u32)d & W109_M29;
  d = (int32_t)a.l2 - (int32_t)b.l2 + (d >> 31);      r.l2 = (u32)d & W109_M29;
  d = (int32_t)a.l3 - (int32_t)b.l3 + (d >> 31);      r.l3 = (u32)d & W109_M29;
  return (u32)d >> 31;
#endif
}
__device__ __forceinline__ fe d_f_add4(fe a, fe b) {
  fe r;
  u32 s = a.l0 + b.l0;                   r.l0 = s & W109_M29;
  s = a.l1 + b.l1 + (s >> 29);           r.l1 = s & W109_M29;
  s = a.l2 + b.l2 + (s >> 29);           r.l2 = s & W109_M29;
  r.l3 = a.l3 + b.l3 + (s >> 29);
  return r;
}
__device__ __forceinline__ fe d_f_mred(fe t, fe m) {
  fe r; const u32 br = d_f_sub4(t, m, r);
  return br ? t : r;
}
__device__ __forceinline__ fe d_f_madd(fe a, fe b, fe m) { return d_f_mred(d_f_add4(a, b), m); }
__device__ __forceinline__ fe d_f_msub(fe a, fe b, fe m) {
  fe r; const u32 br = d_f_sub4(a, b, r); const u32 k = 0u - br;
  u32 s = r.l0 + (m.l0 & k);             r.l0 = s & W109_M29;
  s = r.l1 + (m.l1 & k) + (s >> 29);     r.l1 = s & W109_M29;
  s = r.l2 + (m.l2 & k) + (s >> 29);     r.l2 = s & W109_M29;
  r.l3 = (r.l3 + (m.l3 & k) + (s >> 29)) & W109_M29;
  return r;
}
__device__ __forceinline__ fe d_f_mneg(fe a, fe m) {
  fe r; d_f_sub4(m, a, r);
  return d_iszero(a) ? a : r;
}

/* Lazy subtraction p + a - b in [1, 2p-1] (or [1, 3p-1] if a < 2p): zero branch/mask */
__device__ __forceinline__ fe d_f_sub_lazy(fe a, fe b, fe p) {
  int32_t d = (int32_t)p.l0 + (int32_t)a.l0 - (int32_t)b.l0;
  const u32 r0 = (u32)d & W109_M29;
  d = (int32_t)p.l1 + (int32_t)a.l1 - (int32_t)b.l1 + (d >> 29);
  const u32 r1 = (u32)d & W109_M29;
  d = (int32_t)p.l2 + (int32_t)a.l2 - (int32_t)b.l2 + (d >> 29);
  const u32 r2 = (u32)d & W109_M29;
  const u32 r3 = (u32)((int32_t)p.l3 + (int32_t)a.l3 - (int32_t)b.l3 + (d >> 29));
  return fe_make(r0, r1, r2, r3);
}
/* a - b - c mod p, where a in [0, 2p-1], b,c in [0, p-1] */
__device__ __forceinline__ fe d_f_sub2_red(fe a, fe b, fe c, fe p) {
  const fe p2 = d_f_add4(p, p);
  int32_t d = (int32_t)p2.l0 + (int32_t)a.l0 - (int32_t)b.l0 - (int32_t)c.l0;
  const u32 r0 = (u32)d & W109_M29;
  d = (int32_t)p2.l1 + (int32_t)a.l1 - (int32_t)b.l1 - (int32_t)c.l1 + (d >> 29);
  const u32 r1 = (u32)d & W109_M29;
  d = (int32_t)p2.l2 + (int32_t)a.l2 - (int32_t)b.l2 - (int32_t)c.l2 + (d >> 29);
  const u32 r2 = (u32)d & W109_M29;
  const u32 r3 = (u32)((int32_t)p2.l3 + (int32_t)a.l3 - (int32_t)b.l3 - (int32_t)c.l3 + (d >> 29));
  fe t = fe_make(r0, r1, r2, r3);
  t = d_f_mred(t, p2);
  return d_f_mred(t, p);
}
__device__ __forceinline__ u64 d_mulw(u32 a, u32 b) {
  u64 r; asm("mul.wide.u32 %0, %1, %2;" : "=l"(r) : "r"(a), "r"(b)); return r;
}
__device__ __forceinline__ u64 d_madw(u32 a, u32 b, u64 c) {
  u64 r; asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(r) : "r"(a), "r"(b), "l"(c)); return r;
}
__device__ __forceinline__ u64 d_addu(u64 a, u32 b) {
  u32 lo = (u32)a, hi = (u32)(a >> 32);
  asm("add.cc.u32 %0, %0, %2; addc.u32 %1, %1, 0;" : "+r"(lo), "+r"(hi) : "r"(b));
  return (u64)lo | ((u64)hi << 32);
}
__device__ __forceinline__ u32 d_shr29(u64 x) {
  return __funnelshift_r((u32)x, (u32)(x >> 32), 29u);
}

/* Montgomery product a*b/2^116 mod p, inputs < 2p, output < 2p (NOT reduced) */
__device__ __forceinline__ fe d_mm_lazy(fe a, fe b, fe p, u32 n0) {
  u64 t0, t1, t2, t3;
  {
    const u32 bi = b.l0;
    t0 = d_mulw(a.l0, bi); t1 = d_mulw(a.l1, bi);
    t2 = d_mulw(a.l2, bi); t3 = d_mulw(a.l3, bi);
    const u32 m = ((u32)t0 * n0) & W109_M29;
    t0 = d_madw(m, p.l0, t0);
    t1 = d_madw(m, p.l1, t1);
    t2 = d_madw(m, p.l2, t2);
    t3 = d_madw(m, p.l3, t3);
    t0 = d_addu(t1, d_shr29(t0)); t1 = t2; t2 = t3;
  }
  #define D_MM29_ROW_PTX(bi) do { \
    const u32 _b = (bi); \
    t0 = d_madw(a.l0, _b, t0); t1 = d_madw(a.l1, _b, t1); \
    t2 = d_madw(a.l2, _b, t2); t3 = d_mulw(a.l3, _b); \
    const u32 m = ((u32)t0 * n0) & W109_M29; \
    t0 = d_madw(m, p.l0, t0); \
    t1 = d_madw(m, p.l1, t1); \
    t2 = d_madw(m, p.l2, t2); \
    t3 = d_madw(m, p.l3, t3); \
    t0 = d_addu(t1, d_shr29(t0)); t1 = t2; t2 = t3; \
  } while (0)
  D_MM29_ROW_PTX(b.l1);
  D_MM29_ROW_PTX(b.l2);
  D_MM29_ROW_PTX(b.l3);
  #undef D_MM29_ROW_PTX
  const u32 r0 = (u32)t0 & W109_M29; t1 = d_addu(t1, d_shr29(t0));
  const u32 r1 = (u32)t1 & W109_M29; t2 = d_addu(t2, d_shr29(t1));
  const u32 r2 = (u32)t2 & W109_M29;
  const u32 r3 = d_shr29(t2);
  return fe_make(r0, r1, r2, r3);
}
__device__ __forceinline__ fe d_mm(fe a, fe b, fe p, u32 n0) { return d_f_mred(d_mm_lazy(a, b, p, n0), p); }

/* Fused Montgomery product + (p - y): computes a*b/2^116 + p - y in [0, 3p)
 * for a,b < 2p, y < p, and p.l1,p.l2 >= 1 (true for eccp109 and secp112r1). */
__device__ __forceinline__ fe d_mm_sub_p_29(fe a, fe b, fe y, fe p, u32 n0) {
  const u32 ex0 = p.l0 + (1u << 29);
  const u32 ex1 = p.l1 - 1u + (1u << 29);
  const u32 ex2 = p.l2 - 1u + (1u << 29);
  const u32 ex3 = p.l3 - 1u;
  u64 t0, t1, t2, t3;
  {
    const u32 bi = b.l0;
    t0 = d_mulw(a.l0, bi); t1 = d_mulw(a.l1, bi);
    t2 = d_mulw(a.l2, bi); t3 = d_mulw(a.l3, bi);
    const u32 m = ((u32)t0 * n0) & W109_M29;
    t0 = d_madw(m, p.l0, t0);
    t1 = d_madw(m, p.l1, t1);
    t2 = d_madw(m, p.l2, t2);
    t3 = d_madw(m, p.l3, t3);
    t0 = d_addu(t1, d_shr29(t0)); t1 = t2; t2 = t3;
  }
  #define D_MM29_SUB_ROW(bi, subterm) do { \
    const u32 _b = (bi); \
    t0 = d_madw(a.l0, _b, t0); t1 = d_madw(a.l1, _b, t1); \
    t2 = d_madw(a.l2, _b, t2); t3 = d_madw(a.l3, _b, (subterm)); \
    const u32 m = ((u32)t0 * n0) & W109_M29; \
    t0 = d_madw(m, p.l0, t0); \
    t1 = d_madw(m, p.l1, t1); \
    t2 = d_madw(m, p.l2, t2); \
    t3 = d_madw(m, p.l3, t3); \
    t0 = d_addu(t1, d_shr29(t0)); t1 = t2; t2 = t3; \
  } while (0)
  D_MM29_SUB_ROW(b.l1, (u64)(ex0 - y.l0));
  D_MM29_SUB_ROW(b.l2, (u64)(ex1 - y.l1));
  D_MM29_SUB_ROW(b.l3, (u64)(ex2 - y.l2));
  #undef D_MM29_SUB_ROW
  const u32 r0 = (u32)t0 & W109_M29; t1 = d_addu(t1, d_shr29(t0));
  const u32 r1 = (u32)t1 & W109_M29; t2 = d_addu(t2, d_shr29(t1));
  const u32 r2 = (u32)t2 & W109_M29;
  const u32 r3 = (u32)((u64)(int64_t)(int32_t)(ex3 - y.l3) + (u64)d_shr29(t2));
  return fe_make(r0, r1, r2, r3);
}

/* Dedicated radix-2^29 Montgomery squaring a*a/2^116 mod p (26 IMAD.WIDE vs 32) */
__device__ __forceinline__ fe d_msqr_lazy_fast(fe a, fe p, u32 n0) {
  const u32 a0 = a.l0, a1 = a.l1, a2 = a.l2, a3 = a.l3;
  const u32 a0_2 = a0 << 1, a1_2 = a1 << 1, a2_2 = a2 << 1;
  u64 s0 = d_mulw(a0, a0);
  u64 s1 = d_mulw(a0_2, a1);
  u64 s2 = d_madw(a1, a1, d_mulw(a0_2, a2));
  u64 s3 = d_madw(a1_2, a2, d_mulw(a0_2, a3));
  u64 s4 = d_madw(a2, a2, d_mulw(a1_2, a3));
  u64 s5 = d_mulw(a2_2, a3);
  u64 s6 = d_mulw(a3, a3);
  u32 m;
  m = ((u32)s0 * n0) & W109_M29;
  s0 = d_madw(m, p.l0, s0); s1 = d_madw(m, p.l1, s1); s2 = d_madw(m, p.l2, s2); s3 = d_madw(m, p.l3, s3); s1 = d_addu(s1, d_shr29(s0));
  m = ((u32)s1 * n0) & W109_M29;
  s1 = d_madw(m, p.l0, s1); s2 = d_madw(m, p.l1, s2); s3 = d_madw(m, p.l2, s3); s4 = d_madw(m, p.l3, s4); s2 = d_addu(s2, d_shr29(s1));
  m = ((u32)s2 * n0) & W109_M29;
  s2 = d_madw(m, p.l0, s2); s3 = d_madw(m, p.l1, s3); s4 = d_madw(m, p.l2, s4); s5 = d_madw(m, p.l3, s5); s3 = d_addu(s3, d_shr29(s2));
  m = ((u32)s3 * n0) & W109_M29;
  s3 = d_madw(m, p.l0, s3); s4 = d_madw(m, p.l1, s4); s5 = d_madw(m, p.l2, s5); s6 = d_madw(m, p.l3, s6); s4 = d_addu(s4, d_shr29(s3));
  const u32 r0 = (u32)s4 & W109_M29; s5 = d_addu(s5, d_shr29(s4));
  const u32 r1 = (u32)s5 & W109_M29; s6 = d_addu(s6, d_shr29(s5));
  const u32 r2 = (u32)s6 & W109_M29;
  const u32 r3 = d_shr29(s6);
  return fe_make(r0, r1, r2, r3);
}

/* Fused Montgomery squaring + (2p - x - mx): computes a^2/2^116 + 2p - x - mx in [0, 4p)
 * for a < 2p, x,mx < p, and p2.l1,p2.l2 >= 2 (true for eccp109 and secp112r1). */
__device__ __forceinline__ fe d_msqr_sub2_p2_29(fe a, fe x, fe mx, fe p, fe p2, u32 n0) {
  const u32 a0 = a.l0, a1 = a.l1, a2 = a.l2, a3 = a.l3;
  const u32 a0_2 = a0 << 1, a1_2 = a1 << 1, a2_2 = a2 << 1;
  const u64 b0 = (u64)((p2.l0 + (2u << 29)) - x.l0 - mx.l0);
  const u64 b1 = (u64)((p2.l1 - 2u + (2u << 29)) - x.l1 - mx.l1);
  const u64 b2 = (u64)((p2.l2 - 2u + (2u << 29)) - x.l2 - mx.l2);
  const u64 b3 = (u64)(int64_t)(int32_t)((p2.l3 - 2u) - x.l3 - mx.l3);
  u64 s0 = d_mulw(a0, a0);
  u64 s1 = d_mulw(a0_2, a1);
  u64 s2 = d_madw(a1, a1, d_mulw(a0_2, a2));
  u64 s3 = d_madw(a1_2, a2, d_mulw(a0_2, a3));
  u64 s4 = d_madw(a2, a2, d_madw(a1_2, a3, b0));
  u64 s5 = d_madw(a2_2, a3, b1);
  u64 s6 = d_madw(a3, a3, b2);
  u32 m;
  m = ((u32)s0 * n0) & W109_M29;
  s0 = d_madw(m, p.l0, s0); s1 = d_madw(m, p.l1, s1); s2 = d_madw(m, p.l2, s2); s3 = d_madw(m, p.l3, s3); s1 = d_addu(s1, d_shr29(s0));
  m = ((u32)s1 * n0) & W109_M29;
  s1 = d_madw(m, p.l0, s1); s2 = d_madw(m, p.l1, s2); s3 = d_madw(m, p.l2, s3); s4 = d_madw(m, p.l3, s4); s2 = d_addu(s2, d_shr29(s1));
  m = ((u32)s2 * n0) & W109_M29;
  s2 = d_madw(m, p.l0, s2); s3 = d_madw(m, p.l1, s3); s4 = d_madw(m, p.l2, s4); s5 = d_madw(m, p.l3, s5); s3 = d_addu(s3, d_shr29(s2));
  m = ((u32)s3 * n0) & W109_M29;
  s3 = d_madw(m, p.l0, s3); s4 = d_madw(m, p.l1, s4); s5 = d_madw(m, p.l2, s5); s6 = d_madw(m, p.l3, s6); s4 = d_addu(s4, d_shr29(s3));
  const u32 r0 = (u32)s4 & W109_M29; s5 = d_addu(s5, d_shr29(s4));
  const u32 r1 = (u32)s5 & W109_M29; s6 = d_addu(s6, d_shr29(s5));
  const u32 r2 = (u32)s6 & W109_M29;
  const u32 r3 = (u32)(b3 + (u64)d_shr29(s6));
  return fe_make(r0, r1, r2, r3);
}
__device__ __forceinline__ u64 d_pack_lo64(fe x) {
  return (u64)x.l0 | ((u64)x.l1 << 29) | ((u64)x.l2 << 58);
}
__device__ __forceinline__ u64 d_pack_hi64(fe x) {
  return ((u64)x.l2 >> 6) | ((u64)x.l3 << 23);
}
__device__ __forceinline__ fe d_pack_to_32(fe x) {
  const u64 lo = d_pack_lo64(x), hi = d_pack_hi64(x);
  return fe_make((u32)lo, (u32)(lo >> 32), (u32)hi, (u32)(hi >> 32));
}

#else /* default R = 2^128 (4x32-bit limbs) */

__device__ __forceinline__ u32 d_f_sub4(fe a, fe b, fe &r) { return d_s_sub4(a, b, r); }
__device__ __forceinline__ fe d_f_add4(fe a, fe b) { return d_s_add4(a, b); }
__device__ __forceinline__ fe d_f_mred(fe t, fe m) { return d_s_mred(t, m); }
__device__ __forceinline__ fe d_f_madd(fe a, fe b, fe m) { return d_s_madd(a, b, m); }
__device__ __forceinline__ fe d_f_msub(fe a, fe b, fe m) {
  fe r; const u32 br = d_s_sub4(a, b, r); const u32 k = 0u - br;
  return d_s_add4(r, fe_make(m.l0 & k, m.l1 & k, m.l2 & k, m.l3 & k));
}
__device__ __forceinline__ fe d_f_mneg(fe a, fe m) { return d_s_mneg(a, m); }

/* One CIOS row.  Bounds: see the file header. */
#define D_MM_ROW(bi) do { \
    const u32 _b = (bi); u64 _c; u32 _m, _t4; \
    _c  = (u64)a.l0 * _b + t0;      t0 = (u32)_c; _c >>= 32; \
    _c += (u64)a.l1 * _b + t1;      t1 = (u32)_c; _c >>= 32; \
    _c += (u64)a.l2 * _b + t2;      t2 = (u32)_c; _c >>= 32; \
    _c += (u64)a.l3 * _b + t3;      t3 = (u32)_c; _t4 = (u32)(_c >> 32); \
    _m  = t0 * n0; \
    _c  = (u64)_m * p.l0 + t0;      _c >>= 32; \
    _c += (u64)_m * p.l1 + t1;      t0 = (u32)_c; _c >>= 32; \
    _c += (u64)_m * p.l2 + t2;      t1 = (u32)_c; _c >>= 32; \
    _c += (u64)_m * p.l3 + t3;      t2 = (u32)_c; _c >>= 32; \
    t3 = (u32)_c + _t4; \
  } while (0)

/* Montgomery product a*b/2^128 mod p, inputs < 2p, output < 2p (NOT reduced) */
__device__ __forceinline__ fe d_mm_lazy(fe a, fe b, fe p, u32 n0) {
  u32 t0 = 0u, t1 = 0u, t2 = 0u, t3 = 0u;
  D_MM_ROW(b.l0);
  D_MM_ROW(b.l1);
  D_MM_ROW(b.l2);
  D_MM_ROW(b.l3);
  return fe_make(t0, t1, t2, t3);
}
/* fully reduced Montgomery product */
__device__ __forceinline__ fe d_mm(fe a, fe b, fe p, u32 n0) { return d_f_mred(d_mm_lazy(a, b, p, n0), p); }

#define D_RED_ROW(ra, rb, rc, rd, re) do { \
    const u32 _m = (ra) * n0; \
    u64 _c = (u64)_m * p.l0 + (ra);     _c >>= 32; \
    _c += (u64)_m * p.l1 + (rb);        (rb) = (u32)_c; _c >>= 32; \
    _c += (u64)_m * p.l2 + (rc);        (rc) = (u32)_c; _c >>= 32; \
    _c += (u64)_m * p.l3 + (rd);        (rd) = (u32)_c; _c >>= 32; \
    _c += (u64)(re) + top;              (re) = (u32)_c; top = _c >> 32; \
  } while (0)

__device__ __forceinline__ fe d_msqr_lazy_fast(fe a, fe p, u32 n0) {
  u32 w1, w2, w3, w4, w5, w6, w7;
  u32 r0, r1, r2, r3, r4, r5, r6, r7;
  u64 c, top = 0ULL;
  c  = (u64)a.l0 * a.l1;               w1 = (u32)c; c >>= 32;
  c += (u64)a.l0 * a.l2;               w2 = (u32)c; c >>= 32;
  c += (u64)a.l0 * a.l3;               w3 = (u32)c; w4 = (u32)(c >> 32);
  c  = (u64)a.l1 * a.l2 + w3;          w3 = (u32)c; c >>= 32;
  c += (u64)a.l1 * a.l3 + w4;          w4 = (u32)c; w5 = (u32)(c >> 32);
  c  = (u64)a.l2 * a.l3 + w5;          w5 = (u32)c; w6 = (u32)(c >> 32);
  w7 = w6 >> 31;
  w6 = (w6 << 1) | (w5 >> 31);
  w5 = (w5 << 1) | (w4 >> 31);
  w4 = (w4 << 1) | (w3 >> 31);
  w3 = (w3 << 1) | (w2 >> 31);
  w2 = (w2 << 1) | (w1 >> 31);
  w1 <<= 1;
  c  = (u64)a.l0 * a.l0;               r0 = (u32)c; c >>= 32;
  c += w1;                             r1 = (u32)c; c >>= 32;
  c += (u64)a.l1 * a.l1 + w2;          r2 = (u32)c; c >>= 32;
  c += w3;                             r3 = (u32)c; c >>= 32;
  c += (u64)a.l2 * a.l2 + w4;          r4 = (u32)c; c >>= 32;
  c += w5;                             r5 = (u32)c; c >>= 32;
  c += (u64)a.l3 * a.l3 + w6;          r6 = (u32)c; c >>= 32;
  r7 = (u32)c + w7;
  D_RED_ROW(r0, r1, r2, r3, r4);
  D_RED_ROW(r1, r2, r3, r4, r5);
  D_RED_ROW(r2, r3, r4, r5, r6);
  D_RED_ROW(r3, r4, r5, r6, r7);
  return fe_make(r4, r5, r6, r7);
}
__device__ __forceinline__ u64 d_pack_lo64(fe x) { return ((u64)x.l1 << 32) | (u64)x.l0; }
__device__ __forceinline__ u64 d_pack_hi64(fe x) { return ((u64)x.l3 << 32) | (u64)x.l2; }
__device__ __forceinline__ fe d_pack_to_32(fe x) { return x; }
#endif /* W109_R116 */

/* squaring used by the inversion; -DW109_NO_SQR selects the generic product */
__device__ __forceinline__ fe d_msqr_lazy(fe a, fe p, u32 n0) {
#ifdef W109_NO_SQR
  return d_mm_lazy(a, a, p, n0);
#else
  return d_msqr_lazy_fast(a, p, n0);
#endif
}

__device__ __forceinline__ u32 d_exp_digit3(fe e, u32 i) {
  const u32 bit = i * 3u;
  const u32 w = bit >> 5;
  const u32 s = bit & 31u;
  const u32 lo = (w == 0u) ? e.l0 : (w == 1u) ? e.l1 : (w == 2u) ? e.l2 : e.l3;
  u32 v = lo >> s;
  if (s > 29u) {
    const u32 hi = (w == 0u) ? e.l1 : (w == 1u) ? e.l2 : (w == 2u) ? e.l3 : 0u;
    v |= hi << (32u - s);
  }
  return v & 7u;
}
#ifdef W109_R116
/* ECCp-109's Montgomery constant n0 = -p^-1 mod 2^29, from the constant bank.  With n0 as a compile-time
 * immediate, nvcc 12.8 (sm_120) follows every m*p_i IMAD.WIDE.U32 with a no-op "IADD3 hi, hi, UR(=0)":
 * 16 per Montgomery product, ~175 in the walk loop.  A non-immediate n0 removes them
 * (d_mm_lazy microbenchmark 330 -> 350 G/s; walk-kernel static code 1848 -> 1680 instructions).
 * The ECCp-109-specialised kernels and d_finv_eccp109 use this; generic kernels read dC.n0. */
__constant__ u32 d_cN0 = 0x110f3157u;
#endif
#ifdef W109_R116
/* Previous inversion (kept as d_finv_eccp109_bgcd; -DW109_FINV_OLD): branchless 4x32-bit PTX CTZ-BGCD for ECCp-109 (36 regs, 0 spills,
 * ~4.50 G-invs/s on RTX 5090). Input: x_hat = x*2^116 mod p in [0, 2p).
 * Output: x^-1*2^116 mod p in [0, p); 0 -> 0. */
__device__ __forceinline__ fe d_bgcd_msub(fe a, fe b, fe p) {
  fe r;
  const u32 br = 0u - d_s_sub4(a, b, r); /* 0xFFFFFFFF iff borrow else 0 */
  return d_s_add4(r, fe_make(p.l0 & br, p.l1 & br, p.l2 & br, p.l3 & br));
}
__device__ __forceinline__ fe d_bgcd_sel(fe a, fe b, u32 m) {
  return fe_make((a.l0 & m) | (b.l0 & ~m), (a.l1 & m) | (b.l1 & ~m),
                 (a.l2 & m) | (b.l2 & ~m), (a.l3 & m) | (b.l3 & ~m));
}
__device__ __forceinline__ fe d_bgcd_shr(fe v, u32 tz) {
  return fe_make(__funnelshift_r(v.l0, v.l1, tz),
                 __funnelshift_r(v.l1, v.l2, tz),
                 __funnelshift_r(v.l2, v.l3, tz),
                 v.l3 >> tz);
}
__device__ __forceinline__ fe d_bgcd_div2k(fe s, u32 tz) {
  const u32 m = (s.l0 * 0x710f3157u) & ((1u << tz) - 1u);
  u32 t0, t1, t2, t3, t4;
  asm("mad.lo.cc.u32  %0, %5, 0x6d9fb599, %6;\n\t"
      "madc.hi.cc.u32 %1, %5, 0x6d9fb599, %7;\n\t"
      "madc.hi.cc.u32 %2, %5, 0x0b5b521e, %8;\n\t"
      "madc.hi.cc.u32 %3, %5, 0x79792b38, %9;\n\t"
      "madc.hi.u32    %4, %5, 0x00001bd5, 0;\n\t"
      "mad.lo.cc.u32  %1, %5, 0x0b5b521e, %1;\n\t"
      "madc.lo.cc.u32 %2, %5, 0x79792b38, %2;\n\t"
      "madc.lo.cc.u32 %3, %5, 0x00001bd5, %3;\n\t"
      "addc.u32       %4, %4, 0;"
      : "=r"(t0), "=r"(t1), "=r"(t2), "=r"(t3), "=r"(t4)
      : "r"(m), "r"(s.l0), "r"(s.l1), "r"(s.l2), "r"(s.l3));
  return fe_make(__funnelshift_r(t0, t1, tz),
                 __funnelshift_r(t1, t2, tz),
                 __funnelshift_r(t2, t3, tz),
                 __funnelshift_r(t3, t4, tz));
}
__device__ __forceinline__ fe d_bgcd_div2_32(fe s) {
  const u32 m = s.l0 * 0x710f3157u;
  u32 t0, t1, t2, t3, dummy;
  asm("mad.lo.cc.u32  %4, %5, 0x6d9fb599, %6;\n\t"
      "madc.hi.cc.u32 %0, %5, 0x6d9fb599, %7;\n\t"
      "madc.hi.cc.u32 %1, %5, 0x0b5b521e, %8;\n\t"
      "madc.hi.cc.u32 %2, %5, 0x79792b38, %9;\n\t"
      "madc.hi.u32    %3, %5, 0x00001bd5, 0;\n\t"
      "mad.lo.cc.u32  %0, %5, 0x0b5b521e, %0;\n\t"
      "madc.lo.cc.u32 %1, %5, 0x79792b38, %1;\n\t"
      "madc.lo.cc.u32 %2, %5, 0x00001bd5, %2;\n\t"
      "addc.u32       %3, %3, 0;"
      : "=r"(t0), "=r"(t1), "=r"(t2), "=r"(t3), "=r"(dummy)
      : "r"(m), "r"(s.l0), "r"(s.l1), "r"(s.l2), "r"(s.l3));
  return fe_make(t0, t1, t2, t3);
}
__device__ __noinline__ fe d_finv_eccp109_bgcd(fe x) {   /* previous routine; -DW109_FINV_OLD selects it */
  const fe P29 = fe_make(0x0d9fb599u, 0x1ada90f3u, 0x1e4ace02u, 0x0037aaf2u);
  const fe P32 = fe_make(0x6d9fb599u, 0x0b5b521eu, 0x79792b38u, 0x00001bd5u);
  x = d_f_mred(x, P29);
  if ((x.l0 | x.l1 | x.l2 | x.l3) == 0u) return x;
  const u64 lo = d_pack_lo64(x), hi = d_pack_hi64(x);
  fe u = P32;
  fe v = fe_make((u32)lo, (u32)(lo >> 32), (u32)hi, (u32)(hi >> 32));
  fe r = fe_make(0u, 0u, 0u, 0u);
  fe s = fe_make(0x3559900du, 0x7fd10c0au, 0x27be5ab4u, 0x000000ceu); /* R^2 mod p */
  while ((v.l0 & 1u) == 0u) {
    if (v.l0 == 0u) { v = fe_make(v.l1, v.l2, v.l3, 0u); s = d_bgcd_div2_32(s); }
    else { const u32 tz = (u32)(__ffs((int)v.l0) - 1); v = d_bgcd_shr(v, tz); s = d_bgcd_div2k(s, tz); }
  }
  while ((v.l0 | v.l1 | v.l2 | v.l3) != 0u) {
    fe d_vu;
    const u32 br = 0u - d_s_sub4(v, u, d_vu); /* 0xFFFFFFFF iff v < u */
    const fe big   = d_bgcd_sel(u, v, br);
    const fe small = d_bgcd_sel(v, u, br);
    const fe s_big = d_bgcd_sel(r, s, br);
    const fe s_sm  = d_bgcd_sel(s, r, br);
    u = small;
    r = s_sm;
    fe diff;
    d_s_sub4(big, small, diff);
    v = diff;
    s = d_bgcd_msub(s_big, s_sm, P32);
    if ((v.l0 | v.l1 | v.l2 | v.l3) == 0u) break;
    if (__builtin_expect(v.l0 != 0u, 1)) {
      const u32 tz = (u32)(__ffs((int)v.l0) - 1);
      v = d_bgcd_shr(v, tz);
      s = d_bgcd_div2k(s, tz);
    } else {
      do {
        if (v.l0 == 0u) { v = fe_make(v.l1, v.l2, v.l3, 0u); s = d_bgcd_div2_32(s); }
        else { const u32 tz = (u32)(__ffs((int)v.l0) - 1); v = d_bgcd_shr(v, tz); s = d_bgcd_div2k(s, tz); }
      } while ((v.l0 & 1u) == 0u);
    }
  }
  const u64 rlo = (u64)r.l0 | ((u64)r.l1 << 32);
  const u64 rhi = (u64)r.l2 | ((u64)r.l3 << 32);
  return fe_make((u32)rlo & W109_M29, (u32)(rlo >> 29) & W109_M29,
                 ((u32)(rlo >> 58) | ((u32)rhi << 6)) & W109_M29,
                 (u32)(rhi >> 23));
}

#ifdef W109_FINV_OLD
__device__ __noinline__ fe d_finv_eccp109(fe x) { return d_finv_eccp109_bgcd(x); }
#else
/* T_k = R^3 * 2^-k mod p (radix-2^29 limbs), k = 109..218: Kaliski almost-inverse fix-up (see d_finv_eccp109). */
__device__ const u32 d_kal_T[110][4] = {
  {0x03e8e5b5u, 0x13a075fbu, 0x107625f1u, 0x002726e5u},
  {0x08c44da7u, 0x073d8377u, 0x076079fau, 0x002f68ecu},
  {0x0b3201a0u, 0x110c0a35u, 0x12d5a3feu, 0x003389efu},
  {0x159900d0u, 0x0886051au, 0x196ad1ffu, 0x0019c4f7u},
  {0x0acc8068u, 0x1443028du, 0x1cb568ffu, 0x000ce27bu},
  {0x15664034u, 0x1a218146u, 0x1e5ab47fu, 0x0006713du},
  {0x0ab3201au, 0x1d10c0a3u, 0x1f2d5a3fu, 0x0003389eu},
  {0x1559900du, 0x1e886051u, 0x0f96ad1fu, 0x00019c4fu},
  {0x117ca2d3u, 0x0cb178a2u, 0x06f0bd91u, 0x001ca3a1u},
  {0x1f8e2c36u, 0x03c604cau, 0x029dc5cau, 0x002a274au},
  {0x0fc7161bu, 0x01e30265u, 0x014ee2e5u, 0x001513a5u},
  {0x0eb365dau, 0x1e5ec9acu, 0x1fccd873u, 0x00265f4bu},
  {0x0759b2edu, 0x1f2f64d6u, 0x1fe66c39u, 0x00132fa5u},
  {0x1a7cb443u, 0x0d04fae4u, 0x0f189d1eu, 0x00256d4cu},
  {0x040e34eeu, 0x13efc5ecu, 0x16b1b590u, 0x002e8c1fu},
  {0x02071a77u, 0x09f7e2f6u, 0x1b58dac8u, 0x0017460fu},
  {0x17d36808u, 0x126939f4u, 0x0cd1d465u, 0x00277881u},
  {0x0be9b404u, 0x19349cfau, 0x1668ea32u, 0x0013bc40u},
  {0x05f4da02u, 0x0c9a4e7du, 0x0b347519u, 0x0009de20u},
  {0x12fa6d01u, 0x164d273eu, 0x059a3a8cu, 0x0004ef10u},
  {0x004d114du, 0x1893dc19u, 0x11f28447u, 0x001e4d01u},
  {0x06f66373u, 0x09b73686u, 0x081ea925u, 0x002afbfau},
  {0x1a4b0c86u, 0x0248e3bcu, 0x1334bb94u, 0x00315376u},
  {0x0d258643u, 0x012471deu, 0x099a5dcau, 0x0018a9bbu},
  {0x1d629deeu, 0x0dff8168u, 0x03f295e6u, 0x00282a57u},
  {0x0eb14ef7u, 0x06ffc0b4u, 0x11f94af3u, 0x0014152bu},
  {0x1e288248u, 0x00ed28d3u, 0x08220c7bu, 0x0025e00fu},
  {0x1f144124u, 0x10769469u, 0x1411063du, 0x0012f007u},
  {0x1f8a2092u, 0x183b4a34u, 0x1a08831eu, 0x00097803u},
  {0x0fc51049u, 0x0c1da51au, 0x1d04418fu, 0x0004bc01u},
  {0x1eb262f1u, 0x037c1b06u, 0x0da787c9u, 0x001e337au},
  {0x06290c45u, 0x1f2b55fdu, 0x15f92ae5u, 0x002aef36u},
  {0x09e460efu, 0x0d02f378u, 0x1a21fc74u, 0x00314d14u},
  {0x1bc20b44u, 0x13eec235u, 0x1c36653bu, 0x00347c03u},
  {0x1de105a2u, 0x19f7611au, 0x1e1b329du, 0x001a3e01u},
  {0x0ef082d1u, 0x1cfbb08du, 0x1f0d994eu, 0x000d1f00u},
  {0x0e481c35u, 0x1beb20c0u, 0x1eac33a8u, 0x002264f9u},
  {0x1df3e8e7u, 0x1b62d8d9u, 0x0e7b80d5u, 0x002d07f6u},
  {0x15c9cf40u, 0x0b1eb4e6u, 0x1663276cu, 0x00325974u},
  {0x0ae4e7a0u, 0x058f5a73u, 0x0b3193b6u, 0x00192cbau},
  {0x157273d0u, 0x02c7ad39u, 0x0598c9dbu, 0x000c965du},
  {0x1ab939e8u, 0x1163d69cu, 0x12cc64edu, 0x00064b2eu},
  {0x0d5c9cf4u, 0x18b1eb4eu, 0x09663276u, 0x00032597u},
  {0x06ae4e7au, 0x0c58f5a7u, 0x14b3193bu, 0x000192cbu},
  {0x1357273du, 0x162c7ad3u, 0x1a598c9du, 0x0000c965u},
  {0x107b6e6bu, 0x088385e3u, 0x0c522d50u, 0x001c3a2cu},
  {0x0f0d9202u, 0x11af0b6bu, 0x154e7da9u, 0x0029f28fu},
  {0x1786c901u, 0x18d785b5u, 0x1aa73ed4u, 0x0014f947u},
  {0x12933f4du, 0x19d90b54u, 0x0c79066bu, 0x0026521du},
  {0x00197a73u, 0x0a59ce24u, 0x0561ea37u, 0x002efe88u},
  {0x16dc9806u, 0x029a2f8bu, 0x11d65c1du, 0x003354bdu},
  {0x1b6e4c03u, 0x114d17c5u, 0x18eb2e0eu, 0x0019aa5eu},
  {0x148700ceu, 0x1613d45cu, 0x1b9afe08u, 0x0028aaa8u},
  {0x0a438067u, 0x0b09ea2eu, 0x0dcd7f04u, 0x00145554u},
  {0x1bf19b00u, 0x12f23d90u, 0x160c2683u, 0x00260023u},
  {0x0df8cd80u, 0x19791ec8u, 0x1b061341u, 0x00130011u},
  {0x06fc66c0u, 0x1cbc8f64u, 0x1d8309a0u, 0x00098008u},
  {0x037e3360u, 0x0e5e47b2u, 0x0ec184d0u, 0x0004c004u},
  {0x01bf19b0u, 0x072f23d9u, 0x0760c268u, 0x00026002u},
  {0x10df8cd8u, 0x039791ecu, 0x03b06134u, 0x00013001u},
  {0x086fc66cu, 0x01cbc8f6u, 0x11d8309au, 0x00009800u},
  {0x0437e336u, 0x00e5e47bu, 0x08ec184du, 0x00004c00u},
  {0x121bf19bu, 0x1072f23du, 0x04760c26u, 0x00002600u},
  {0x0fddd39au, 0x15a6c198u, 0x11606d14u, 0x001be879u},
  {0x07eee9cdu, 0x0ad360ccu, 0x18b0368au, 0x000df43cu},
  {0x1ac74fb3u, 0x12d6f8dfu, 0x1b7d8246u, 0x0022cf97u},
  {0x143382a6u, 0x16d8c4e9u, 0x0ce42824u, 0x002d3d45u},
  {0x1a19c153u, 0x0b6c6274u, 0x16721412u, 0x00169ea2u},
  {0x03dcbb76u, 0x132379b4u, 0x1a5e710au, 0x002724cau},
  {0x01ee5dbbu, 0x0991bcdau, 0x0d2f3885u, 0x00139265u},
  {0x17c709aau, 0x023626e6u, 0x05bd0344u, 0x00259eacu},
  {0x0be384d5u, 0x011b1373u, 0x02de81a2u, 0x0012cf56u},
  {0x0cc19d37u, 0x0dfad233u, 0x1094a7d2u, 0x00253d24u},
  {0x0d30a968u, 0x146ab193u, 0x176fbaeau, 0x002e740bu},
  {0x169854b4u, 0x0a3558c9u, 0x1bb7dd75u, 0x00173a05u},
  {0x1b4c2a5au, 0x151aac64u, 0x1ddbeebau, 0x000b9d02u},
  {0x0da6152du, 0x0a8d5632u, 0x0eedf75du, 0x0005ce81u},
  {0x1da2e563u, 0x02b3f392u, 0x069c62b0u, 0x001ebcbau},
  {0x05a14d7eu, 0x0ec74243u, 0x12739859u, 0x002b33d6u},
  {0x12d0a6bfu, 0x1763a121u, 0x0939cc2cu, 0x001599ebu},
  {0x10382e2cu, 0x191f190au, 0x03c24d17u, 0x0026a26fu},
  {0x081c1716u, 0x1c8f8c85u, 0x11e1268bu, 0x00135137u},
  {0x140e0b8bu, 0x1e47c642u, 0x18f09345u, 0x0009a89bu},
  {0x00d6e092u, 0x0c912b9bu, 0x0b9db0a4u, 0x0020a9c7u},
  {0x106b7049u, 0x064895cdu, 0x15ced852u, 0x001054e3u},
  {0x0f0592f1u, 0x10919360u, 0x0a0cd32au, 0x0023ffebu},
  {0x1e52a445u, 0x15b61229u, 0x042bd096u, 0x002dd56fu},
  {0x15f92cefu, 0x1848518eu, 0x013b4f4cu, 0x0032c031u},
  {0x01cc7144u, 0x19917141u, 0x1fc30ea7u, 0x00353591u},
  {0x10e638a2u, 0x1cc8b8a0u, 0x1fe18753u, 0x001a9ac8u},
  {0x08731c51u, 0x1e645c50u, 0x0ff0c3a9u, 0x000d4d64u},
  {0x1b0968f5u, 0x0c9f76a1u, 0x171dc8d6u, 0x00227c2bu},
  {0x14548f47u, 0x13bd03cau, 0x0ab44b6cu, 0x002d138fu},
  {0x00fa2270u, 0x174bca5fu, 0x047f8cb7u, 0x00325f41u},
  {0x107d1138u, 0x1ba5e52fu, 0x123fc65bu, 0x00192fa0u},
  {0x183e889cu, 0x1dd2f297u, 0x091fe32du, 0x000c97d0u},
  {0x1c1f444eu, 0x1ee9794bu, 0x048ff196u, 0x00064be8u},
  {0x1e0fa227u, 0x0f74bca5u, 0x0247f8cbu, 0x000325f4u},
  {0x15d7abe0u, 0x0527a6ccu, 0x10496367u, 0x001d6873u},
  {0x0aebd5f0u, 0x1293d366u, 0x1824b1b3u, 0x000eb439u},
  {0x0575eaf8u, 0x1949e9b3u, 0x1c1258d9u, 0x00075a1cu},
  {0x12baf57cu, 0x1ca4f4d9u, 0x0e092c6cu, 0x0003ad0eu},
  {0x195d7abeu, 0x0e527a6cu, 0x07049636u, 0x0001d687u},
  {0x0caebd5fu, 0x07293d36u, 0x13824b1bu, 0x0000eb43u},
  {0x1d27397cu, 0x0101e714u, 0x08e68c8fu, 0x001c4b1bu},
  {0x0e939cbeu, 0x1080f38au, 0x14734647u, 0x000e258du},
  {0x0749ce5fu, 0x184079c5u, 0x1a39a323u, 0x000712c6u},
  {0x0a74c1fcu, 0x098d855cu, 0x1c423893u, 0x001f5edcu},
  {0x053a60feu, 0x14c6c2aeu, 0x0e211c49u, 0x000faf6eu},
  {0x029d307fu, 0x1a636157u, 0x07108e24u, 0x0007d7b7u}
};

/* Kaliski almost-Montgomery-inverse for ECCp-109 (binary GCD with multi-bit shifts).
 * Same subtract/shift loop as the plain BGCD, but the cofactors r, s are only added and
 * shifted left: they stay <= p (< 2^109), so the per-iteration mod-p halving of the old
 * routine (d_bgcd_msub + d_bgcd_div2k) disappears. The loop returns p - r = x^-1 * 2^k
 * (109 <= k <= 218); one Montgomery product with T_k = R^3 2^-k fixes the power of two
 * and lands in Montgomery form. Input: x_hat = x*2^116 mod p in [0, 2p).
 * Output: x^-1*2^116 mod p in [0, p); 0 -> 0. Branchless per iteration (select-based). */
__device__ __forceinline__ fe d_kal_pick(bool p, fe a, fe b) {   /* p ? a : b, one SEL per limb */
  return fe_make(p ? a.l0 : b.l0, p ? a.l1 : b.l1, p ? a.l2 : b.l2, p ? a.l3 : b.l3);
}
__device__ __forceinline__ fe d_kal_shl(fe c, u32 tz) {   /* tz in [0,31]; funnelshift_l(lo,hi,0) == hi */
  return fe_make(c.l0 << tz,
                 __funnelshift_l(c.l0, c.l1, tz),
                 __funnelshift_l(c.l1, c.l2, tz),
                 __funnelshift_l(c.l2, c.l3, tz));
}
__device__ __noinline__ fe d_finv_eccp109(fe x) {
  const fe P29 = fe_make(0x0d9fb599u, 0x1ada90f3u, 0x1e4ace02u, 0x0037aaf2u);
  const fe P32 = fe_make(0x6d9fb599u, 0x0b5b521eu, 0x79792b38u, 0x00001bd5u);
  x = d_f_mred(x, P29);
  if ((x.l0 | x.l1 | x.l2 | x.l3) == 0u) return x;
  const u64 lo = d_pack_lo64(x), hi = d_pack_hi64(x);
  fe u = P32;
  fe v = fe_make((u32)lo, (u32)(lo >> 32), (u32)hi, (u32)(hi >> 32));
  fe r = fe_make(0u, 0u, 0u, 0u);
  fe s = fe_make(1u, 0u, 0u, 0u);
  u32 k = 0u;
  while (v.l0 == 0u) { v = fe_make(v.l1, v.l2, v.l3, 0u); k += 32u; }       /* r == 0: shifting it is a no-op */
  { const u32 tz = (u32)(__ffs((int)v.l0) - 1); v = d_bgcd_shr(v, tz); k += tz; }
  for (;;) {                                                     /* u, v odd */
    fe d;
    const u32 bw = d_s_sub4(u, v, d);                            /* bw = 1 iff u < v */
    const u32 m = 0u - bw;
    d = d_s_add4(fe_make(d.l0 ^ m, d.l1 ^ m, d.l2 ^ m, d.l3 ^ m), fe_make(bw, 0u, 0u, 0u));   /* |u - v| */
    const fe sum = d_s_add4(r, s);
    if ((d.l0 | d.l1 | d.l2 | d.l3) == 0u) {                     /* u == v == 1: last step */
      r = d_kal_shl(r, 1u); k += 1u; break;
    }
    const bool lt = (bw != 0u);
    fe c = d_kal_pick(lt, r, s);                                 /* cofactor that gets shifted */
    if (__builtin_expect(d.l0 == 0u, 0)) {                       /* >= 32 trailing zeros: ~2^-31 per step */
      do { d = fe_make(d.l1, d.l2, d.l3, 0u); c = fe_make(0u, c.l0, c.l1, c.l2); k += 32u; } while (d.l0 == 0u);
    }
    const u32 tz = (u32)(__ffs((int)d.l0) - 1);                  /* 0..31 (0 only after the rare word shift) */
    const fe D = d_bgcd_shr(d, tz);
    const fe sh = d_kal_shl(c, tz);
    k += tz;
    u = d_kal_pick(lt, u, D);                                    /* u > v: u = |d|>>tz, r = r+s, s <<= tz */
    v = d_kal_pick(lt, D, v);                                    /* u < v: v = |d|>>tz, s = s+r, r <<= tz */
    r = d_kal_pick(lt, sh, sum);
    s = d_kal_pick(lt, sum, sh);
  }
  fe pr;                                                         /* almost inverse = p - (r mod p) */
  if (!d_s_sub4(r, P32, pr)) r = pr;
  d_s_sub4(P32, r, pr);
  const u64 rlo = (u64)pr.l0 | ((u64)pr.l1 << 32);
  const u64 rhi = (u64)pr.l2 | ((u64)pr.l3 << 32);
  const fe a29 = fe_make((u32)rlo & W109_M29, (u32)(rlo >> 29) & W109_M29,
                         ((u32)(rlo >> 58) | ((u32)rhi << 6)) & W109_M29, (u32)(rhi >> 23));
  const u32 *t = d_kal_T[k - 109u];
  const fe T = fe_make(__ldg(t), __ldg(t + 1), __ldg(t + 2), __ldg(t + 3));
  return d_f_mred(d_mm_lazy(a29, T, P29, d_cN0), P29);
}

#include "kal_secp112r1.inc"
__device__ __noinline__ fe d_finv_secp112r1(fe x) {
  const fe P29 = fe_make(0x1ead208bu, 0x133403b5u, 0x0fd8b8d7u, 0x01b6f855u);
  const fe P32 = fe_make(0xbead208bu, 0x5e668076u, 0x2abf62e3u, 0x0000db7cu);
  x = d_f_mred(x, P29);
  if ((x.l0 | x.l1 | x.l2 | x.l3) == 0u) return x;
  const u64 lo = d_pack_lo64(x), hi = d_pack_hi64(x);
  fe u = P32;
  fe v = fe_make((u32)lo, (u32)(lo >> 32), (u32)hi, (u32)(hi >> 32));
  fe r = fe_make(0u, 0u, 0u, 0u);
  fe s = fe_make(1u, 0u, 0u, 0u);
  u32 k = 0u;
  while (v.l0 == 0u) { v = fe_make(v.l1, v.l2, v.l3, 0u); k += 32u; }
  { const u32 tz = (u32)(__ffs((int)v.l0) - 1); v = d_bgcd_shr(v, tz); k += tz; }
  for (;;) {
    fe d;
    const u32 bw = d_s_sub4(u, v, d);
    const u32 m = 0u - bw;
    d = d_s_add4(fe_make(d.l0 ^ m, d.l1 ^ m, d.l2 ^ m, d.l3 ^ m), fe_make(bw, 0u, 0u, 0u));
    const fe sum = d_s_add4(r, s);
    if ((d.l0 | d.l1 | d.l2 | d.l3) == 0u) {
      r = d_kal_shl(r, 1u); k += 1u; break;
    }
    const bool lt = (bw != 0u);
    fe c = d_kal_pick(lt, r, s);
    if (__builtin_expect(d.l0 == 0u, 0)) {
      do { d = fe_make(d.l1, d.l2, d.l3, 0u); c = fe_make(0u, c.l0, c.l1, c.l2); k += 32u; } while (d.l0 == 0u);
    }
    const u32 tz = (u32)(__ffs((int)d.l0) - 1);
    const fe D = d_bgcd_shr(d, tz);
    const fe sh = d_kal_shl(c, tz);
    k += tz;
    u = d_kal_pick(lt, u, D);
    v = d_kal_pick(lt, D, v);
    r = d_kal_pick(lt, sh, sum);
    s = d_kal_pick(lt, sum, sh);
  }
  fe pr;
  if (!d_s_sub4(r, P32, pr)) r = pr;
  d_s_sub4(P32, r, pr);
  const u64 rlo = (u64)pr.l0 | ((u64)pr.l1 << 32);
  const u64 rhi = (u64)pr.l2 | ((u64)pr.l3 << 32);
  const fe a29 = fe_make((u32)rlo & W109_M29, (u32)(rlo >> 29) & W109_M29,
                         ((u32)(rlo >> 58) | ((u32)rhi << 6)) & W109_M29, (u32)(rhi >> 23));
  const u32 *t = d_kal_T_112[k - 112u];
  const fe T = fe_make(__ldg(t), __ldg(t + 1), __ldg(t + 2), __ldg(t + 3));
  return d_f_mred(d_mm_lazy(a29, T, P29, d_cN0_112), P29);
}
#endif
#endif

__device__ __noinline__ fe d_finv_generic(fe x, fe p, u32 n0, fe e, u32 ntriples) {
  const fe x1 = x;
  const fe x2 = d_msqr_lazy(x1, p, n0);
  const fe x3 = d_mm_lazy(x2, x1, p, n0);
  const fe x4 = d_msqr_lazy(x2, p, n0);
  const fe x5 = d_mm_lazy(x4, x1, p, n0);
  const fe x6 = d_msqr_lazy(x3, p, n0);
  const fe x7 = d_mm_lazy(x6, x1, p, n0);
  u32 d = d_exp_digit3(e, ntriples - 1u);
  fe r = (d == 1u) ? x1 : (d == 2u) ? x2 : (d == 3u) ? x3 :
         (d == 4u) ? x4 : (d == 5u) ? x5 : (d == 6u) ? x6 : x7;
  for (int i = (int)ntriples - 2; i >= 0; i--) {
    r = d_msqr_lazy(r, p, n0);
    r = d_msqr_lazy(r, p, n0);
    r = d_msqr_lazy(r, p, n0);
    d = d_exp_digit3(e, (u32)i);
    if (d) {
      const fe m = (d == 1u) ? x1 : (d == 2u) ? x2 : (d == 3u) ? x3 :
                   (d == 4u) ? x4 : (d == 5u) ? x5 : (d == 6u) ? x6 : x7;
      r = d_mm_lazy(r, m, p, n0);
    }
  }
  return d_f_mred(r, p);
}

/* x^(p-2) in the Montgomery domain; x < 2p; result fully reduced; 0 -> 0. */
__device__ __forceinline__ fe d_finv(fe x, fe p, u32 n0, fe e, u32 ntriples) {
#ifdef W109_R116
  if (p.l0 == 0x0d9fb599u && p.l1 == 0x1ada90f3u && p.l2 == 0x1e4ace02u && p.l3 == 0x0037aaf2u)
    return d_finv_eccp109(x);
#ifndef W109_FINV_OLD
  if (p.l0 == 0x1ead208bu && p.l1 == 0x133403b5u && p.l2 == 0x0fd8b8d7u && p.l3 == 0x01b6f855u)
    return d_finv_secp112r1(x);
#endif
#endif
  return d_finv_generic(x, p, n0, e, ntriples);
}

__device__ __forceinline__ u32 d_branchk_lohi(u64 lo, u64 hi) {
  return (u32)(((lo ^ hi) * 0x9E3779B97F4A7C15ULL) >> W109_BRANCH_SHIFT);
}
__device__ __forceinline__ u32 d_branchk(fe x) {
  return d_branchk_lohi(d_pack_lo64(x), d_pack_hi64(x));
}
/* short-cycle tag: identical to w109_cyc_tag */
__device__ __forceinline__ u32 d_cyc_tag_lo(u64 lo) { return (u32)lo ^ (u32)(lo >> 32); }
__device__ __forceinline__ u32 d_cyc_tag(fe x) { return d_cyc_tag_lo(d_pack_lo64(x)); }
/* if y > p - y (equiv y > p>>1 for odd p): y <- p - y, a <- -a mod n, neg ^= 1 */
__device__ __forceinline__ void d_canon(fe &y, fe &a, u32 &neg, fe p, fe p_half, fe n) {
  fe ny, t;
  d_f_sub4(p, y, ny);                       /* y < p: no borrow */
  const u32 gt = d_f_sub4(p_half, y, t);    /* borrow <=> p_half < y <=> y > p - y */
  const fe na = d_s_mneg(a, n);
  if (gt) { y = ny; a = na; neg ^= 1u; }
}
/* lambda (lazy) and fully reduced x3 for X + M, with di = 1/(M.x - X.x) */
__device__ __forceinline__ void d_step_x3(fe x, fe y, fe mx, fe my, fe di, fe p, u32 n0, fe &lam, fe &x3) {
#ifdef W109_R116
  lam = d_mm_lazy(d_f_sub_lazy(my, y, p), di, p, n0);
  x3 = d_f_sub2_red(d_msqr_lazy(lam, p, n0), x, mx, p);
#else
  lam = d_mm_lazy(d_f_msub(my, y, p), di, p, n0);
  x3 = d_f_msub(d_f_msub(d_f_mred(d_msqr_lazy(lam, p, n0), p), x, p), mx, p);
#endif
}
/* accepted step: y <- canonical y3, a <- a + ck with the canon flip.
 * a carries the sign flag in bit 127. */
__device__ __forceinline__ void d_step_fin(fe lam, fe x, fe x3, fe &y, fe &a, fe ck, fe p, fe p_half, fe n, u32 n0) {
#ifdef W109_R116
  const fe p1 = d_mm_lazy(lam, d_f_sub_lazy(x, x3, p), p, n0);
  const fe p2 = d_f_add4(p, p);
  fe y3 = d_f_mred(d_f_mred(d_f_sub_lazy(p1, y, p), p2), p);
#else
  fe y3 = d_f_msub(d_mm(lam, d_f_msub(x, x3, p), p, n0), y, p);
#endif
  u32 neg = a.l3 >> 31;
  fe av = a; av.l3 &= 0x7FFFFFFFu;
  fe na = d_s_madd(av, ck, n);
  d_canon(y3, na, neg, p, p_half, n);
  na.l3 |= neg << 31;
  y = y3; a = na;
}
/* generic affine addition, x1 != x2 */
__device__ __forceinline__ void d_ec_add(fe x1, fe y1, fe x2, fe y2, fe p, u32 n0, fe e, u32 ntriples, fe &x3, fe &y3) {
  const fe lam = d_mm_lazy(d_f_msub(y2, y1, p), d_finv(d_f_msub(x2, x1, p), p, n0, e, ntriples), p, n0);
  x3 = d_f_msub(d_f_msub(d_f_mred(d_msqr_lazy(lam, p, n0), p), x1, p), x2, p);
  y3 = d_f_msub(d_mm(lam, d_f_msub(x1, x3, p), p, n0), y1, p);
}
__device__ __forceinline__ bool d_emit(Ctl *ctl, u32 *out, u32 cap, fe x, fe a, u32 w, u32 j) {
  const u32 i = atomicAdd(&ctl->cnt, 1u);
  if (i >= cap) return false;
  const fe xp = d_pack_to_32(x);
  u32 *o = out + (size_t)i * REC_WORDS;
  o[0] = xp.l0; o[1] = xp.l1; o[2] = xp.l2; o[3] = xp.l3;
  o[4] = a.l0; o[5] = a.l1; o[6] = a.l2; o[7] = a.l3;
  o[8] = w; o[9] = j;
  return true;
}

__device__ __forceinline__ bool d_emit_noa(Ctl *ctl, u32 *out, u32 cap, fe x, u32 w, u32 j) {
  const u32 i = atomicAdd(&ctl->cnt, 1u);
  if (i >= cap) return false;
  const fe xp = d_pack_to_32(x);
  u32 *o = out + (size_t)i * REC_WORDS;
  o[0] = xp.l0; o[1] = xp.l1; o[2] = xp.l2; o[3] = xp.l3;
  o[4] = 0u; o[5] = 0u; o[6] = 0u; o[7] = 0u;
  o[8] = w; o[9] = j;
  return true;
}

/* Mirror of w109_walker_restart: advance to the next valid j (S <- S + D,
 * complete addition; 2D is supplied by the host), then begin the trail
 * (w109_walker_begin: canon, off = len = 0, cyc = tag of the start point). */
__device__ __noinline__ void d_restart(u32 *S, u32 NW, u32 w) {
  const fe P = dC.p, PH = dC.p_half, N = dC.n, Dx = dC.Dx, Dy = dC.Dy;
  const u32 N0 = dC.n0;
  const u32 jf = S[C_JF * NW + w];
  u32 j = jf & 0xFFFFu, sinf = (jf >> 16) & 1u;
  fe sx = d_ld(S, NW, w, C_SX), sy = d_ld(S, NW, w, C_SY), sa = d_ld(S, NW, w, C_SA);
  bool alive = true;
  for (;;) {
    fe nx, ny;
    u32 ninf, valid;
    if (j + 1u >= dC.jmax) { alive = false; break; }
    if (sinf) {                                   /* O + D = D */
      nx = Dx; ny = Dy; ninf = 0u; valid = 0u;
    } else if (d_eq(sx, Dx)) {                    /* S = +-D */
      valid = 0u;
      if (d_eq(sy, Dy)) { nx = dC.D2x; ny = dC.D2y; ninf = dC.d2inf; }
      else { nx = fe_make(0u, 0u, 0u, 0u); ny = nx; ninf = 1u; }
    } else {
      d_ec_add(sx, sy, Dx, Dy, P, N0, dC.pm2, dC.ntriples, nx, ny);
      ninf = 0u; valid = 1u;
    }
    j++;
    sa = d_s_madd(sa, dC.delta, N);
    sx = nx; sy = ny; sinf = ninf;
    if (valid) break;
  }
  d_st(S, NW, w, C_SX, sx); d_st(S, NW, w, C_SY, sy); d_st(S, NW, w, C_SA, sa);
  S[C_JF * NW + w] = j | (sinf << 16);
  if (!alive) { S[C_OFF * NW + w] = OFF_DEAD; return; }
  fe y = sy, a = sa;
  u32 neg = 0u;
  d_canon(y, a, neg, P, PH, N);
  a.l3 |= neg << 31;
  d_st(S, NW, w, C_X, sx); d_st(S, NW, w, C_Y, y); d_st(S, NW, w, C_A, a);
  S[C_OFF * NW + w] = 0u; S[C_LLO * NW + w] = 0u; S[C_LHI * NW + w] = 0u;
  S[C_CYC * NW + w] = d_cyc_tag(sx);
}

__global__ void k_pwalk(u32 *__restrict__ S, u32 *__restrict__ PRE,
                        const u32 *__restrict__ MXY, const u32 *__restrict__ MC,
                        Ctl *__restrict__ ctl, u32 *__restrict__ out) {
  const u32 gid = blockIdx.x * blockDim.x + threadIdx.x;
  const u32 T = dC.T;
  if (gid >= T) return;
  const u32 W = dC.W, NW = T * W, iters = dC.iters, cap = dC.cap;
  const fe P = dC.p, PH = dC.p_half, N = dC.n, ONE = dC.one, E = dC.pm2;
  const u32 N0 = dC.n0, NTRIP = dC.ntriples;
  const u64 dpm = ((u64)dC.dpm_hi << 32) | (u64)dC.dpm_lo;
  const u32 llo = dC.lim_lo, lhi = dC.lim_hi;
  u32 *const OFF = S + C_OFF * NW;
#ifdef W109_SMEM_PRE
  extern __shared__ u32 smem[];
  const u32 tid = threadIdx.x, bdim = blockDim.x;
  u32 *const sACC = smem;                                 /* 4 * W * bdim u32 (bank-free) */
  uint16_t *const sKF = (uint16_t *)(smem + (size_t)4u * W * bdim);
#else
  u32 *const KF = PRE + P_KF * NW;
#endif
  u32 n_acc = 0u, n_rst = 0u, n_rej = 0u, n_def = 0u, n_cyc = 0u, n_mxl = 0u;

  for (u32 it = 0u; it < iters; it++) {
    fe acc = ONE;
    /* forward: denominators and prefix products (software-pipelined prefetch i+1) */
    u32 off_cur = OFF[gid];
    fe  x_cur   = d_ld(S, NW, gid, C_X);
    for (u32 i = 0u; i < W; i++) {
      const u32 w = i * T + gid;
      u32 off_nxt = 0u;
      fe  x_nxt   = fe_make(0u, 0u, 0u, 0u);
      if (i + 1u < W) {
        const u32 wn = w + T;
        off_nxt = OFF[wn];
        x_nxt   = d_ld(S, NW, wn, C_X);
      }
      const u32 off = off_cur;
      const fe x = x_cur;
      off_cur = off_nxt;
      x_cur = x_nxt;
      if (off >= OFF_PEND) {
        if (off == OFF_PEND && it == 0u) {        /* parked DP: retry the emission */
          const fe pa = d_ld(S, NW, w, C_A);
          if (d_emit(ctl, out, cap, x, pa, w, S[C_JF * NW + w] & 0xFFFFu)) {
            d_restart(S, NW, w); n_rst++;
          }
        }
#ifdef W109_SMEM_PRE
        sKF[i * bdim + tid] = 0xFFFFu;
#else
        KF[w] = KF_SKIP;
#endif
        continue;
      }
      const u32 k = (d_branchk(x) + off) & W109_STEPMASK;
      const fe mx = d_ldm_ro(MXY, k * 8u);
      if (d_eq(mx, x)) {                          /* degenerate: X.x == M_k.x */
#ifdef W109_SMEM_PRE
        sKF[i * bdim + tid] = 0xFFFFu;
#else
        KF[w] = KF_SKIP;
#endif
        d_restart(S, NW, w); n_rst++;
        continue;
      }
#ifdef W109_R116
      const fe dd = d_f_sub_lazy(mx, x, P);
#else
      const fe dd = d_f_msub(mx, x, P);
#endif
#ifdef W109_SMEM_PRE
      sACC[(i * 4u + 0u) * bdim + tid] = acc.l0;
      sACC[(i * 4u + 1u) * bdim + tid] = acc.l1;
      sACC[(i * 4u + 2u) * bdim + tid] = acc.l2;
      sACC[(i * 4u + 3u) * bdim + tid] = acc.l3;
      sKF[i * bdim + tid] = (uint16_t)(k | (off ? 0x8000u : 0u));
#else
      d_st(PRE, NW, w, P_ACC, acc);
      KF[w] = k | (off ? KF_OFFNZ : 0u);
#endif
      acc = d_mm_lazy(acc, dd, P, N0);
    }
    fe inv = d_finv(acc, P, N0, E, NTRIP);
    /* backward: individual inverses and the steps (early loads for a, mc) */
    for (u32 ii = W; ii-- > 0u;) {
      const u32 w = ii * T + gid;
#ifdef W109_SMEM_PRE
      const u32 kf16 = sKF[ii * bdim + tid];
      if (kf16 == 0xFFFFu) continue;
      const u32 kf = (kf16 & 0x7FFFu) | ((kf16 & 0x8000u) ? KF_OFFNZ : 0u);
#else
      const u32 kf = KF[w];
      if (kf == KF_SKIP) continue;
#endif
      const u32 k = kf & W109_STEPMASK;
      const fe x = d_ld(S, NW, w, C_X);
      fe y = d_ld(S, NW, w, C_Y);
      fe a = d_ld(S, NW, w, C_A);
      const fe mx = d_ldm_ro(MXY, k * 8u), my = d_ldm_ro(MXY, k * 8u + 4u);
      const fe mc = d_ldm_ro(MC, k * 4u);
#ifdef W109_R116
      const fe dd = d_f_sub_lazy(mx, x, P);
#else
      const fe dd = d_f_msub(mx, x, P);
#endif
#ifdef W109_SMEM_PRE
      const fe pre = fe_make(sACC[(ii * 4u + 0u) * bdim + tid],
                             sACC[(ii * 4u + 1u) * bdim + tid],
                             sACC[(ii * 4u + 2u) * bdim + tid],
                             sACC[(ii * 4u + 3u) * bdim + tid]);
#else
      const fe pre = d_ld(PRE, NW, w, P_ACC);
#endif
      const fe di = d_mm_lazy(inv, pre, P, N0);
      inv = d_mm_lazy(inv, dd, P, N0);
      fe lam, x3;
      d_step_x3(x, y, mx, my, di, P, N0, lam, x3);
      const u64 x3lo = d_pack_lo64(x3), x3hi = d_pack_hi64(x3);
      if (d_branchk_lohi(x3lo, x3hi) == k) {      /* REJECT */
        n_rej++;
        const u32 noff = OFF[w] + 1u;
        if (noff >= W109_NSTEPS) { d_restart(S, NW, w); n_rst++; }
        else OFF[w] = noff;
        continue;
      }
      d_step_fin(lam, x, x3, y, a, mc, P, PH, N, N0);
      d_st(S, NW, w, C_X, x3); d_st(S, NW, w, C_Y, y); d_st(S, NW, w, C_A, a);
      if (kf & KF_OFFNZ) OFF[w] = 0u;
      n_acc++;
      if ((x3lo & dpm) == 0ULL) {                 /* distinguished point */
        if (d_emit(ctl, out, cap, x3, a, w, S[C_JF * NW + w] & 0xFFFFu)) {
          d_restart(S, NW, w); n_rst++;
        } else {
          OFF[w] = OFF_PEND; n_def++;
        }
      } else {
        const u32 len = S[C_LLO * NW + w] + 1u;
        S[C_LLO * NW + w] = len;
        if (len == 0u) S[C_LHI * NW + w] += 1u;
        const u32 tag = d_cyc_tag_lo(x3lo), ph = len & (W109_CYC_PERIOD - 1u);
        if (len == llo && S[C_LHI * NW + w] == lhi) { d_restart(S, NW, w); n_mxl++; }
        else if (ph == 0u) S[C_CYC * NW + w] = tag;
        else if (ph == W109_CYC_LAG && S[C_CYC * NW + w] == tag) { d_restart(S, NW, w); n_cyc++; }
      }
    }
  }
  atomicAdd(&ctl->acc, (unsigned long long)n_acc);
  if (n_rst) atomicAdd(&ctl->rst, (unsigned long long)n_rst);
  if (n_rej) atomicAdd(&ctl->rej, (unsigned long long)n_rej);
  if (n_def) atomicAdd(&ctl->def, (unsigned long long)n_def);
  if (n_cyc) atomicAdd(&ctl->cyc, (unsigned long long)n_cyc);
  if (n_mxl) atomicAdd(&ctl->mxl, (unsigned long long)n_mxl);
}

#ifdef W109_R116
W109_STATIC_ASSERT(W109_STEP_BITS <= 13,
                   "W109_R116 fast kernels pack branch index k in 13 bits (LA_KMASK=0x1FFF); use W109_STEP_BITS<=13 or build without -DW109_R116");
/* Bit packing inside unused upper bits of local lA[i].l3 (bits 16..30) and lX[i].l3 (bits 22..31):
 *   lA[i].l3: bits 0..12 = a.l3 (< 0x1bd6), bits 16..28 = cached k (0..8191),
 *             bit 29 = LA_OFFNZ, bit 30 = LA_SPEC (skip/park/pend/dead), bit 31 = neg sign.
 *   lX[i].l3: bits 0..21 = x.l3 (< 0x37aaf3), bits 22..31 = len & 1023 (10-bit low counter).
 * Keeps local stack frame at exactly 48*WF bytes (768 B for WF=16) with ZERO auxiliary arrays. */
#define LA_KMASK  0x1FFFu
#define LA_KSHIFT 16u
#define LA_OFFNZ  (1u << 29)
#define LA_SPEC   (1u << 30)
#define LX_MASK   0x003FFFFFu

__global__ void k_restart_parked(u32 *S, u32 NW) {
  const u32 w = blockIdx.x * blockDim.x + threadIdx.x;
  if (w >= NW) return;
  if (S[C_OFF * NW + w] == OFF_PARK) d_restart(S, NW, w);
}

template <int WF>
__global__ void k_pwalk_fast_109(u32 *__restrict__ S,
                                 const u32 *__restrict__ MXY, const u32 *__restrict__ MC,
                                 Ctl *__restrict__ ctl, u32 *__restrict__ out) {
  extern __shared__ u32 smem[];
  const u32 tid = threadIdx.x, bdim = blockDim.x;
  const u32 gid = blockIdx.x * bdim + tid;
  const u32 T = dC.T;
  if (gid >= T) return;
  const u32 NW = T * (u32)WF, iters = dC.iters, cap = dC.cap;
  const fe P   = fe_make(0x0d9fb599u, 0x1ada90f3u, 0x1e4ace02u, 0x0037aaf2u);
  const fe P2  = fe_make(0x1b3f6b32u, 0x15b521e6u, 0x1c959c05u, 0x006f55e5u);
  const fe PH  = fe_make(0x16cfdaccu, 0x0d6d4879u, 0x0f256701u, 0x001bd579u);
  const fe N   = fe_make(0x13a75ae5u, 0x0b049c4du, 0x79792b38u, 0x00001bd5u);
  const fe ONE = fe_make(0x0d4ab925u, 0x147ec438u, 0x1b0bb45eu, 0x0008d67eu);
  const u32 N0 = d_cN0;   /* not an immediate: see d_cN0 */
  const u64 dpm = ((u64)dC.dpm_hi << 32) | (u64)dC.dpm_lo;
  const u32 llo = dC.lim_lo, lhi = dC.lim_hi, llo10 = llo & 1023u;
  u32 *const sACC = smem;

  fe lX[WF], lY[WF], lA[WF];
  #pragma unroll 1
  for (int i = 0; i < WF; i++) {
    const u32 w = (u32)i * T + gid;
    fe x = d_ld(S, NW, w, C_X);
    fe y = d_ld(S, NW, w, C_Y);
    fe a = d_ld(S, NW, w, C_A);
    const u32 len0 = S[C_LLO * NW + w];
    S[C_LLO * NW + w] = len0 & ~1023u;
    const u32 off = S[C_OFF * NW + w];
    u32 meta;
    if (off >= OFF_PARK) meta = LA_SPEC;
    else if (off != 0u)  meta = LA_OFFNZ;
    else                 meta = (d_branchk(x) & LA_KMASK) << LA_KSHIFT;
    x.l3 |= (len0 & 1023u) << 22;
    a.l3 = (a.l3 & 0x8000FFFFu) | meta;
    lX[i] = x; lY[i] = y; lA[i] = a;
  }

  u32 n_acc = 0u, n_rst = 0u, n_rej = 0u, n_def = 0u, n_cyc = 0u, n_mxl = 0u;
  for (u32 it = 0u; it < iters; it++) {
    fe acc = ONE;
    #pragma unroll 1
    for (int i = 0; i < WF; i++) {
      fe x = lX[i];
      const u32 a3 = lA[i].l3;
      x.l3 &= LX_MASK;
      u32 k;
      if (__builtin_expect((a3 & (LA_OFFNZ | LA_SPEC)) == 0u, 1)) {
        k = (a3 >> LA_KSHIFT) & LA_KMASK;
      } else {
        const u32 w = (u32)i * T + gid;
        const u32 off = S[C_OFF * NW + w];
        if (off >= OFF_PARK) {
          if (off == OFF_PEND && it == 0u) {
            fe ap = lA[i]; ap.l3 &= 0x8000FFFFu;
            if (d_emit(ctl, out, cap, x, ap, w, S[C_JF * NW + w] & 0xFFFFu)) {
              S[C_OFF * NW + w] = OFF_PARK; n_rst++;
            }
          }
          continue;
        }
        k = (d_branchk(x) + off) & W109_STEPMASK;
        lA[i].l3 = (a3 & ~(LA_KMASK << LA_KSHIFT)) | (k << LA_KSHIFT);
      }
      const fe mx = d_ldm_ro(MXY, k * 8u);
      if (__builtin_expect(d_eq(mx, x), 0)) {
        lA[i].l3 = (a3 & 0x8000FFFFu) | LA_SPEC;
        S[C_OFF * NW + (u32)i * T + gid] = OFF_PARK; n_rst++;
        continue;
      }
      const fe dd = d_f_sub_lazy(mx, x, P);
      sACC[(i * 4u + 0u) * bdim + tid] = acc.l0;
      sACC[(i * 4u + 1u) * bdim + tid] = acc.l1;
      sACC[(i * 4u + 2u) * bdim + tid] = acc.l2;
      sACC[(i * 4u + 3u) * bdim + tid] = acc.l3;
      acc = d_mm_lazy(acc, dd, P, N0);
    }
    fe inv = d_finv_eccp109(acc);
    #pragma unroll 1
    for (int ii = WF - 1; ii >= 0; ii--) {
      fe a = lA[ii];
      const u32 a3 = a.l3;
      if (__builtin_expect((a3 & LA_SPEC) != 0u, 0)) continue;
      const u32 k = (a3 >> LA_KSHIFT) & LA_KMASK;
      fe x = lX[ii];
      const u32 lo10_prev = x.l3 >> 22;
      x.l3 &= LX_MASK;
      fe y = lY[ii];
      const fe mx = d_ldm_ro(MXY, k * 8u), my = d_ldm_ro(MXY, k * 8u + 4u);
      const fe mc = d_ldm_ro(MC, k * 4u);
      const fe dd = d_f_sub_lazy(mx, x, P);
      const fe pre = fe_make(sACC[(ii * 4u + 0u) * bdim + tid],
                             sACC[(ii * 4u + 1u) * bdim + tid],
                             sACC[(ii * 4u + 2u) * bdim + tid],
                             sACC[(ii * 4u + 3u) * bdim + tid]);
      const fe di = d_mm_lazy(inv, pre, P, N0);
      inv = d_mm_lazy(inv, dd, P, N0);
      const fe lam = d_mm_lazy(d_f_sub_lazy(my, y, P), di, P, N0);
      const fe lam2 = d_msqr_lazy(lam, P, N0);
      int32_t d0 = (int32_t)P2.l0 + (int32_t)lam2.l0 - (int32_t)x.l0 - (int32_t)mx.l0;
      const u32 x3_0 = (u32)d0 & W109_M29;
      d0 = (int32_t)P2.l1 + (int32_t)lam2.l1 - (int32_t)x.l1 - (int32_t)mx.l1 + (d0 >> 29);
      const u32 x3_1 = (u32)d0 & W109_M29;
      d0 = (int32_t)P2.l2 + (int32_t)lam2.l2 - (int32_t)x.l2 - (int32_t)mx.l2 + (d0 >> 29);
      const u32 x3_2 = (u32)d0 & W109_M29;
      const u32 x3_3 = (u32)((int32_t)P2.l3 + (int32_t)lam2.l3 - (int32_t)x.l3 - (int32_t)mx.l3 + (d0 >> 29));
      fe x3 = d_f_mred(d_f_mred(fe_make(x3_0, x3_1, x3_2, x3_3), P2), P);
      const u64 x3lo = d_pack_lo64(x3), x3hi = d_pack_hi64(x3);
      const u32 knext = d_branchk_lohi(x3lo, x3hi);
      if (__builtin_expect(knext == k, 0)) {
        n_rej++;
        const u32 w = (u32)ii * T + gid;
        const u32 noff = S[C_OFF * NW + w] + 1u;
        if (noff >= W109_NSTEPS) { S[C_OFF * NW + w] = OFF_PARK; lA[ii].l3 = (a3 & 0x8000FFFFu) | LA_SPEC; n_rst++; }
        else { S[C_OFF * NW + w] = noff; lA[ii].l3 = (a3 & 0x8000FFFFu) | LA_OFFNZ; }
        continue;
      }
      const fe p1 = d_mm_lazy(lam, d_f_sub_lazy(x, x3, P), P, N0);
      fe y3 = d_f_mred(d_f_mred(d_f_sub_lazy(p1, y, P), P2), P);
      u32 neg = a3 >> 31;
      a.l3 = a3 & 0x0000FFFFu;
      fe na = d_s_madd(a, mc, N);
      d_canon(y3, na, neg, P, PH, N);
      if (__builtin_expect((a3 & LA_OFFNZ) != 0u, 0)) S[C_OFF * NW + (u32)ii * T + gid] = 0u;
      n_acc++;
      if (__builtin_expect((x3lo & dpm) == 0ULL, 0)) {
        const u32 w = (u32)ii * T + gid;
        fe na_emit = na; na_emit.l3 |= neg << 31;
        lX[ii] = x3; lY[ii] = y3;
        if (d_emit(ctl, out, cap, x3, na_emit, w, S[C_JF * NW + w] & 0xFFFFu)) {
          S[C_OFF * NW + w] = OFF_PARK; lA[ii] = na_emit; lA[ii].l3 |= LA_SPEC; n_rst++;
        } else {
          S[C_OFF * NW + w] = OFF_PEND; lA[ii] = na_emit; lA[ii].l3 |= LA_SPEC; n_def++;
        }
      } else {
        u32 lo10 = lo10_prev + 1u;
        u32 meta = (knext << LA_KSHIFT);
        if (__builtin_expect(lo10 == 1024u || lo10 == W109_CYC_LAG || lo10 == llo10, 0)) {
          const u32 w = (u32)ii * T + gid;
          u32 base = S[C_LLO * NW + w];
          if (lo10 == 1024u) {
            lo10 = 0u;
            base += 1024u;
            S[C_LLO * NW + w] = base;
            if (base == 0u) S[C_LHI * NW + w] += 1u;
          }
          const u32 len = base | lo10;
          const u32 ph = len & (W109_CYC_PERIOD - 1u);
          const u32 tag = d_cyc_tag_lo(x3lo);
          if (len == llo && S[C_LHI * NW + w] == lhi) { S[C_OFF * NW + w] = OFF_PARK; meta = LA_SPEC; n_mxl++; }
          else if (ph == 0u) S[C_CYC * NW + w] = tag;
          else if (ph == W109_CYC_LAG && S[C_CYC * NW + w] == tag) { S[C_OFF * NW + w] = OFF_PARK; meta = LA_SPEC; n_cyc++; }
        }
        x3.l3 |= (lo10 << 22);
        na.l3 |= (neg << 31) | meta;
        lX[ii] = x3; lY[ii] = y3; lA[ii] = na;
      }
    }
  }
  #pragma unroll 1
  for (int i = 0; i < WF; i++) {
    const u32 w = (u32)i * T + gid;
    fe x = lX[i];
    const u32 lo10 = x.l3 >> 22;
    x.l3 &= LX_MASK;
    fe a = lA[i];
    a.l3 &= 0x8000FFFFu;
    d_st(S, NW, w, C_X, x);
    d_st(S, NW, w, C_Y, lY[i]);
    d_st(S, NW, w, C_A, a);
    S[C_LLO * NW + w] |= lo10;
  }
  atomicAdd(&ctl->acc, (unsigned long long)n_acc);
  if (n_rst) atomicAdd(&ctl->rst, (unsigned long long)n_rst);
  if (n_rej) atomicAdd(&ctl->rej, (unsigned long long)n_rej);
  if (n_def) atomicAdd(&ctl->def, (unsigned long long)n_def);
  if (n_cyc) atomicAdd(&ctl->cyc, (unsigned long long)n_cyc);
  if (n_mxl) atomicAdd(&ctl->mxl, (unsigned long long)n_mxl);
}

/* 2-Level Block-Cooperative Register-Resident Walk Kernel for ECCp-109 (B=128, K=4/5/6):
 *   - K walkers per thread kept 100% in registers (0 bytes local stack, 0 spills).
 *   - Level 1 (all 128 threads): reduce K denominators -> 1 product into 4 KB SMEM.
 *   - Level 2 (Warp 0): batch-invert 128 products (4 slots/lane + 1 PTX CTZ-BGCD).
 *   - Level 3 (all 128 threads): unpack K inverses + affine EC add in registers.
 *   - Bit-exact with walk109.h; rare restarts deferred via OFF_PARK -> k_restart_parked. */
template <int B, int K, int MIN_BLK, int UNR = 1>
__global__ __launch_bounds__(B, MIN_BLK) void k_pwalk_coop_109(u32 *__restrict__ S,
                                 const u32 *__restrict__ MXY, const u32 *__restrict__ MC,
                                 Ctl *__restrict__ ctl, u32 *__restrict__ out) {
  constexpr int SLOTS = B / 32;
  __shared__ u32 sDD[4 * B];
  __shared__ u32 sPRE[4 * (SLOTS - 1) * 32];
  __shared__ u32 sLPRE[4 * (K - 1) * B];
  const u32 tid = threadIdx.x;
  const u32 gid = blockIdx.x * (u32)B + tid;
  const u32 T = dC.T;
  const u32 NW = T * (u32)K, iters = dC.iters, cap = dC.cap;
  const fe P   = fe_make(0x0d9fb599u, 0x1ada90f3u, 0x1e4ace02u, 0x0037aaf2u);
  const fe P2  = fe_make(0x1b3f6b32u, 0x15b521e6u, 0x1c959c05u, 0x006f55e5u);
  const fe PH  = fe_make(0x16cfdaccu, 0x0d6d4879u, 0x0f256701u, 0x001bd579u);
  const fe N   = fe_make(0x13a75ae5u, 0x0b049c4du, 0x79792b38u, 0x00001bd5u);
  const fe ONE = fe_make(0x0d4ab925u, 0x147ec438u, 0x1b0bb45eu, 0x0008d67eu);
  const u32 N0 = d_cN0;   /* not an immediate: see d_cN0 */

  fe X[K], Y[K], A[K];
  #pragma unroll UNR
  for (int j = 0; j < K; j++) {
    const u32 w = (u32)j * T + gid;
    fe x = d_ld(S, NW, w, C_X);
    fe y = d_ld(S, NW, w, C_Y);
    fe a = d_ld(S, NW, w, C_A);
    const u32 len0 = S[C_LLO * NW + w];
    S[C_LLO * NW + w] = len0 & ~1023u;
    const u32 off = S[C_OFF * NW + w];
    u32 meta;
    if (off >= OFF_PARK) meta = LA_SPEC;
    else if (off != 0u)  meta = LA_OFFNZ;
    else                 meta = (d_branchk(x) & LA_KMASK) << LA_KSHIFT;
    x.l3 |= (len0 & 1023u) << 22;
    a.l3 = (a.l3 & 0x8000FFFFu) | meta;
    X[j] = x; Y[j] = y; A[j] = a;
  }

  u32 n_acc = 0u;
  for (u32 it = 0u; it < iters; it++) {
    /* Level 1: all B threads reduce K denominators -> 1 product into sDD; prefix in sLPRE */
    fe prod = ONE;
    #pragma unroll UNR
    for (int j = 0; j < K; j++) {
      fe x = X[j];
      const u32 a3 = A[j].l3;
      x.l3 &= LX_MASK;
      fe dd = ONE;
      if (__builtin_expect((a3 & (LA_OFFNZ | LA_SPEC)) == 0u, 1)) {
        const u32 k = (a3 >> LA_KSHIFT) & LA_KMASK;
        const fe mx = d_ldm_ro(MXY, k * 8u);
        if (__builtin_expect(d_eq(mx, x), 0)) {
          A[j].l3 = (a3 & 0x8000FFFFu) | LA_SPEC;
          S[C_OFF * NW + (u32)j * T + gid] = OFF_PARK;
          atomicAdd(&ctl->rst, 1ULL);
        } else {
          dd = d_f_sub_lazy(mx, x, P);
        }
      } else {
        const u32 w = (u32)j * T + gid;
        const u32 off = S[C_OFF * NW + w];
        if (off >= OFF_PARK) {
          if (off == OFF_PEND && it == 0u) {
            fe ap = A[j]; ap.l3 &= 0x8000FFFFu;
            if (d_emit(ctl, out, cap, x, ap, w, S[C_JF * NW + w] & 0xFFFFu)) {
              S[C_OFF * NW + w] = OFF_PARK; atomicAdd(&ctl->rst, 1ULL);
            }
          }
        } else {
          const u32 k = (d_branchk(x) + off) & W109_STEPMASK;
          const fe mx = d_ldm_ro(MXY, k * 8u);
          if (__builtin_expect(d_eq(mx, x), 0)) {
            A[j].l3 = (a3 & 0x8000FFFFu) | LA_SPEC;
            S[C_OFF * NW + w] = OFF_PARK; atomicAdd(&ctl->rst, 1ULL);
          } else {
            A[j].l3 = (a3 & ~(LA_KMASK << LA_KSHIFT)) | (k << LA_KSHIFT);
            dd = d_f_sub_lazy(mx, x, P);
          }
        }
      }
      if (j > 0) {
        const u32 ab = (u32)(j - 1) * 4u * (u32)B + tid;
        sLPRE[ab + 0u * B] = prod.l0; sLPRE[ab + 1u * B] = prod.l1;
        sLPRE[ab + 2u * B] = prod.l2; sLPRE[ab + 3u * B] = prod.l3;
      }
      prod = (j == 0) ? dd : d_mm_lazy(prod, dd, P, N0);
    }
    sDD[0 * B + tid] = prod.l0; sDD[1 * B + tid] = prod.l1;
    sDD[2 * B + tid] = prod.l2; sDD[3 * B + tid] = prod.l3;
    __syncthreads();

    /* Level 2: Warp 0 batch-inverts B products (SLOTS = B/32 per lane) */
    if (tid < 32u) {
      fe acc = fe_make(sDD[0*B+tid], sDD[1*B+tid], sDD[2*B+tid], sDD[3*B+tid]);
      #pragma unroll 1
      for (int s = 1; s < SLOTS; s++) {
        const u32 idx = (u32)s * 32u + tid;
        const u32 pbase = (u32)(s - 1) * 128u + tid;
        sPRE[pbase + 0u] = acc.l0; sPRE[pbase + 32u] = acc.l1;
        sPRE[pbase + 64u] = acc.l2; sPRE[pbase + 96u] = acc.l3;
        const fe d = fe_make(sDD[0*B+idx], sDD[1*B+idx], sDD[2*B+idx], sDD[3*B+idx]);
        acc = d_mm_lazy(acc, d, P, N0);
      }
      fe inv = d_finv_eccp109(acc);
      #pragma unroll 1
      for (int s = SLOTS - 1; s > 0; s--) {
        const u32 idx = (u32)s * 32u + tid;
        const u32 pbase = (u32)(s - 1) * 128u + tid;
        const fe d = fe_make(sDD[0*B+idx], sDD[1*B+idx], sDD[2*B+idx], sDD[3*B+idx]);
        const fe pre = fe_make(sPRE[pbase + 0u], sPRE[pbase + 32u], sPRE[pbase + 64u], sPRE[pbase + 96u]);
        const fe di = d_mm_lazy(inv, pre, P, N0);
        inv = d_mm_lazy(inv, d, P, N0);
        sDD[0*B+idx] = di.l0; sDD[1*B+idx] = di.l1; sDD[2*B+idx] = di.l2; sDD[3*B+idx] = di.l3;
      }
      sDD[0*B+tid] = inv.l0; sDD[1*B+tid] = inv.l1; sDD[2*B+tid] = inv.l2; sDD[3*B+tid] = inv.l3;
    }
    __syncthreads();

    /* Level 3: all B threads unpack K inverses & complete affine EC add in registers */
    fe inv = fe_make(sDD[0*B+tid], sDD[1*B+tid], sDD[2*B+tid], sDD[3*B+tid]);
    #pragma unroll UNR
    for (int j = K - 1; j >= 0; j--) {
      fe a = A[j];
      const u32 a3 = a.l3;
      if (__builtin_expect((a3 & LA_SPEC) != 0u, 0)) continue;
      const u32 k = (a3 >> LA_KSHIFT) & LA_KMASK;
      fe x = X[j];
      const u32 lo10_prev = x.l3 >> 22;
      x.l3 &= LX_MASK;
      fe y = Y[j];
      const fe mx = d_ldm_ro(MXY, k * 8u), my = d_ldm_ro(MXY, k * 8u + 4u);
      const fe mc = d_ldm_ro(MC, k * 4u);
      fe di;
      if (j > 0) {
        const u32 ab = (u32)(j - 1) * 4u * (u32)B + tid;
        const fe lpre = fe_make(sLPRE[ab + 0u * B], sLPRE[ab + 1u * B],
                                sLPRE[ab + 2u * B], sLPRE[ab + 3u * B]);
        di = d_mm_lazy(inv, lpre, P, N0);
        inv = d_mm_lazy(inv, d_f_sub_lazy(mx, x, P), P, N0);
      } else {
        di = inv;
      }
      const fe lam = d_mm_lazy(d_f_sub_lazy(my, y, P), di, P, N0);
      const fe lam2 = d_msqr_lazy(lam, P, N0);
      int32_t d0 = (int32_t)P2.l0 + (int32_t)lam2.l0 - (int32_t)x.l0 - (int32_t)mx.l0;
      const u32 x3_0 = (u32)d0 & W109_M29;
      d0 = (int32_t)P2.l1 + (int32_t)lam2.l1 - (int32_t)x.l1 - (int32_t)mx.l1 + (d0 >> 29);
      const u32 x3_1 = (u32)d0 & W109_M29;
      d0 = (int32_t)P2.l2 + (int32_t)lam2.l2 - (int32_t)x.l2 - (int32_t)mx.l2 + (d0 >> 29);
      const u32 x3_2 = (u32)d0 & W109_M29;
      const u32 x3_3 = (u32)((int32_t)P2.l3 + (int32_t)lam2.l3 - (int32_t)x.l3 - (int32_t)mx.l3 + (d0 >> 29));
      fe x3 = d_f_mred(d_f_mred(fe_make(x3_0, x3_1, x3_2, x3_3), P2), P);
      const u64 x3lo = d_pack_lo64(x3), x3hi = d_pack_hi64(x3);
      const u32 knext = d_branchk_lohi(x3lo, x3hi);
      if (__builtin_expect(knext == k, 0)) {
        atomicAdd(&ctl->rej, 1ULL);
        const u32 w = (u32)j * T + gid;
        const u32 noff = S[C_OFF * NW + w] + 1u;
        if (noff >= W109_NSTEPS) { S[C_OFF * NW + w] = OFF_PARK; A[j].l3 = (a3 & 0x8000FFFFu) | LA_SPEC; atomicAdd(&ctl->rst, 1ULL); }
        else { S[C_OFF * NW + w] = noff; A[j].l3 = (a3 & 0x8000FFFFu) | LA_OFFNZ; }
        continue;
      }
      const fe p1 = d_mm_lazy(lam, d_f_sub_lazy(x, x3, P), P, N0);
      fe y3 = d_f_mred(d_f_mred(d_f_sub_lazy(p1, y, P), P2), P);
      u32 neg = a3 >> 31;
      a.l3 = a3 & 0x0000FFFFu;
      fe na = d_s_madd(a, mc, N);
      d_canon(y3, na, neg, P, PH, N);
      if (__builtin_expect((a3 & LA_OFFNZ) != 0u, 0)) S[C_OFF * NW + (u32)j * T + gid] = 0u;
      n_acc++;
      if (__builtin_expect((((u32)x3lo & dC.dpm_lo) == 0u) && (((u32)(x3lo >> 32) & dC.dpm_hi) == 0u), 0)) {
        const u32 w = (u32)j * T + gid;
        fe na_emit = na; na_emit.l3 |= neg << 31;
        X[j] = x3; Y[j] = y3;
        if (d_emit(ctl, out, cap, x3, na_emit, w, S[C_JF * NW + w] & 0xFFFFu)) {
          S[C_OFF * NW + w] = OFF_PARK; A[j] = na_emit; A[j].l3 |= LA_SPEC; atomicAdd(&ctl->rst, 1ULL);
        } else {
          S[C_OFF * NW + w] = OFF_PEND; A[j] = na_emit; A[j].l3 |= LA_SPEC; atomicAdd(&ctl->def, 1ULL);
        }
      } else {
        u32 lo10 = lo10_prev + 1u;
        u32 meta = (knext << LA_KSHIFT);
        if (__builtin_expect(lo10 == 1024u || lo10 == W109_CYC_LAG || lo10 == (dC.lim_lo & 1023u), 0)) {
          const u32 w = (u32)j * T + gid;
          u32 base = S[C_LLO * NW + w];
          if (lo10 == 1024u) {
            lo10 = 0u;
            base += 1024u;
            S[C_LLO * NW + w] = base;
            if (base == 0u) S[C_LHI * NW + w] += 1u;
          }
          const u32 len = base | lo10;
          const u32 ph = len & (W109_CYC_PERIOD - 1u);
          const u32 tag = d_cyc_tag_lo(x3lo);
          if (len == dC.lim_lo && S[C_LHI * NW + w] == dC.lim_hi) { S[C_OFF * NW + w] = OFF_PARK; meta = LA_SPEC; atomicAdd(&ctl->mxl, 1ULL); }
          else if (ph == 0u) S[C_CYC * NW + w] = tag;
          else if (ph == W109_CYC_LAG && S[C_CYC * NW + w] == tag) { S[C_OFF * NW + w] = OFF_PARK; meta = LA_SPEC; atomicAdd(&ctl->cyc, 1ULL); }
        }
        x3.l3 |= (lo10 << 22);
        na.l3 |= (neg << 31) | meta;
        X[j] = x3; Y[j] = y3; A[j] = na;
      }
    }
  }
  #pragma unroll UNR
  for (int j = 0; j < K; j++) {
    const u32 w = (u32)j * T + gid;
    fe x = X[j];
    const u32 lo10 = x.l3 >> 22;
    x.l3 &= LX_MASK;
    fe a = A[j];
    a.l3 &= 0x8000FFFFu;
    d_st(S, NW, w, C_X, x);
    d_st(S, NW, w, C_Y, Y[j]);
    d_st(S, NW, w, C_A, a);
    S[C_LLO * NW + w] |= lo10;
  }
  atomicAdd(&ctl->acc, (unsigned long long)n_acc);
}

/* Seed-Only (--no-a) 2-Level Block-Cooperative Walk Kernel for ECCp-109:
 *   - Drops A[K], MC[8192] loads, d_s_madd, and d_s_mneg completely.
 *   - Emits 16-byte (key, id) records; CPU replays only the 2 colliding trails (~0.8s).
 *   - At B=128, K=6, UNR=6: X[6]+Y[6]+M[6] fit 100% in registers (0 B stack, 0 spills!). */
/* 2-Level Block-Cooperative Register-Resident Walk Kernel for ECCp-109 / secp112r1 (W109_R116):
 *   - Parameterized on P, P2, PH, ONE, LX_MASK_BITS so secp112r1 (112b, p.l3=25b) reuses the exact
 *     same zero-spill register-resident kernel as eccp-109 (109b, p.l3=22b) with its own Kaliski inv. */
template <int B, int K, int MIN_BLK, int UNR = 1, bool IS_112 = false>
__global__ __launch_bounds__(B, MIN_BLK) void k_pwalk_coop_noa_109(u32 *__restrict__ S,
                                 const u32 *__restrict__ MXY,
                                 Ctl *__restrict__ ctl, u32 *__restrict__ out) {
  constexpr int SLOTS = B / 32;
  constexpr u32 LX_M = IS_112 ? 0x01FFFFFFu : LX_MASK;
  constexpr u32 LEN_SH = IS_112 ? 25u : 22u;
  constexpr u32 LEN_MASK = IS_112 ? 127u : 1023u;
  __shared__ u32 sDD[4 * B];
  __shared__ u32 sPRE[4 * (SLOTS - 1) * 32];
  __shared__ u32 sLPRE[4 * (K - 1) * B];
  const u32 tid = threadIdx.x;
  const u32 gid = blockIdx.x * (u32)B + tid;
  const u32 T = dC.T;
  const u32 NW = T * (u32)K, iters = dC.iters, cap = dC.cap;
  const fe P   = IS_112 ? fe_make(0x1ead208bu, 0x133403b5u, 0x0fd8b8d7u, 0x01b6f855u)
                        : fe_make(0x0d9fb599u, 0x1ada90f3u, 0x1e4ace02u, 0x0037aaf2u);
  const fe P2  = IS_112 ? fe_make(0x1d5a4116u, 0x0668076bu, 0x1fb171afu, 0x036df0aau)
                        : fe_make(0x1b3f6b32u, 0x15b521e6u, 0x1c959c05u, 0x006f55e5u);
  const fe PH  = IS_112 ? fe_make(0x1f569045u, 0x199a01dau, 0x17ec5c6bu, 0x00db7c2au)
                        : fe_make(0x16cfdaccu, 0x0d6d4879u, 0x0f256701u, 0x001bd579u);
  const fe ONE = IS_112 ? fe_make(0x17d3b63au, 0x0657bd34u, 0x02c300d7u, 0x012289fdu)
                        : fe_make(0x0d4ab925u, 0x147ec438u, 0x1b0bb45eu, 0x0008d67eu);
#ifdef W109_FINV_OLD
  const u32 N0 = d_cN0;
#else
  const u32 N0 = IS_112 ? d_cN0_112 : d_cN0;
#endif   /* not an immediate: see d_cN0 */

  fe X[K], Y[K];
  u32 M[K]; /* bits [12:0]=k, [13]=OFFNZ, [14]=SPEC */
  #pragma unroll UNR
  for (int j = 0; j < K; j++) {
    const u32 w = (u32)j * T + gid;
    fe x = d_ld(S, NW, w, C_X);
    fe y = d_ld(S, NW, w, C_Y);
    const u32 len0 = S[C_LLO * NW + w];
    S[C_LLO * NW + w] = len0 & ~LEN_MASK;
    const u32 off = S[C_OFF * NW + w];
    u32 meta;
    if (off >= OFF_PARK) meta = 0x4000u;
    else if (off != 0u)  meta = 0x2000u;
    else                 meta = d_branchk(x) & LA_KMASK;
    x.l3 |= (len0 & LEN_MASK) << LEN_SH;
    X[j] = x; Y[j] = y; M[j] = meta;
  }

  u32 n_acc = 0u;
  for (u32 it = 0u; it < iters; it++) {
    fe prod = ONE;
    #pragma unroll UNR
    for (int j = 0; j < K; j++) {
      fe x = X[j];
      const u32 m = M[j];
      x.l3 &= LX_M;
      fe dd = ONE;
      if (__builtin_expect((m & 0x6000u) == 0u, 1)) {
        const u32 k = m & LA_KMASK;
        const fe mx = d_ldm_ro(MXY, k * 8u);
        if (__builtin_expect(d_eq(mx, x), 0)) {
          M[j] = 0x4000u;
          S[C_OFF * NW + (u32)j * T + gid] = OFF_PARK;
          atomicAdd(&ctl->rst, 1ULL);
        } else {
          dd = d_f_sub_lazy(mx, x, P);
        }
      } else {
        const u32 w = (u32)j * T + gid;
        const u32 off = S[C_OFF * NW + w];
        if (off >= OFF_PARK) {
          if (off == OFF_PEND && it == 0u) {
            if (d_emit_noa(ctl, out, cap, x, w, S[C_JF * NW + w] & 0xFFFFu)) {
              S[C_OFF * NW + w] = OFF_PARK; atomicAdd(&ctl->rst, 1ULL);
            }
          }
        } else {
          const u32 k = (d_branchk(x) + off) & W109_STEPMASK;
          const fe mx = d_ldm_ro(MXY, k * 8u);
          if (__builtin_expect(d_eq(mx, x), 0)) {
            M[j] = 0x4000u;
            S[C_OFF * NW + w] = OFF_PARK; atomicAdd(&ctl->rst, 1ULL);
          } else {
            M[j] = 0x2000u | k;
            dd = d_f_sub_lazy(mx, x, P);
          }
        }
      }
      if (j > 0) {
        const u32 ab = (u32)(j - 1) * 4u * (u32)B + tid;
        sLPRE[ab + 0u * B] = prod.l0; sLPRE[ab + 1u * B] = prod.l1;
        sLPRE[ab + 2u * B] = prod.l2; sLPRE[ab + 3u * B] = prod.l3;
      }
      prod = (j == 0) ? dd : d_mm_lazy(prod, dd, P, N0);
    }
    sDD[0 * B + tid] = prod.l0; sDD[1 * B + tid] = prod.l1;
    sDD[2 * B + tid] = prod.l2; sDD[3 * B + tid] = prod.l3;
    __syncthreads();

    if (tid < 32u) {
      fe acc = fe_make(sDD[0*B+tid], sDD[1*B+tid], sDD[2*B+tid], sDD[3*B+tid]);
      #pragma unroll 1
      for (int s = 1; s < SLOTS; s++) {
        const u32 idx = (u32)s * 32u + tid;
        const u32 pbase = (u32)(s - 1) * 128u + tid;
        sPRE[pbase + 0u] = acc.l0; sPRE[pbase + 32u] = acc.l1;
        sPRE[pbase + 64u] = acc.l2; sPRE[pbase + 96u] = acc.l3;
        const fe d = fe_make(sDD[0*B+idx], sDD[1*B+idx], sDD[2*B+idx], sDD[3*B+idx]);
        acc = d_mm_lazy(acc, d, P, N0);
      }
#ifdef W109_FINV_OLD
      fe inv = d_finv_eccp109(acc);
#else
      fe inv = IS_112 ? d_finv_secp112r1(acc) : d_finv_eccp109(acc);
#endif
      #pragma unroll 1
      for (int s = SLOTS - 1; s > 0; s--) {
        const u32 idx = (u32)s * 32u + tid;
        const u32 pbase = (u32)(s - 1) * 128u + tid;
        const fe d = fe_make(sDD[0*B+idx], sDD[1*B+idx], sDD[2*B+idx], sDD[3*B+idx]);
        const fe pre = fe_make(sPRE[pbase + 0u], sPRE[pbase + 32u], sPRE[pbase + 64u], sPRE[pbase + 96u]);
        const fe di = d_mm_lazy(inv, pre, P, N0);
        inv = d_mm_lazy(inv, d, P, N0);
        sDD[0*B+idx] = di.l0; sDD[1*B+idx] = di.l1; sDD[2*B+idx] = di.l2; sDD[3*B+idx] = di.l3;
      }
      sDD[0*B+tid] = inv.l0; sDD[1*B+tid] = inv.l1; sDD[2*B+tid] = inv.l2; sDD[3*B+tid] = inv.l3;
    }
    __syncthreads();

    fe inv = fe_make(sDD[0*B+tid], sDD[1*B+tid], sDD[2*B+tid], sDD[3*B+tid]);
    #pragma unroll UNR
    for (int j = K - 1; j >= 0; j--) {
      const u32 m = M[j];
      if (__builtin_expect((m & 0x4000u) != 0u, 0)) continue;
      const u32 k = m & LA_KMASK;
      fe x = X[j];
      const u32 lo10_prev = x.l3 >> LEN_SH;
      x.l3 &= LX_M;
      fe y = Y[j];
      const fe mx = d_ldm_ro(MXY, k * 8u), my = d_ldm_ro(MXY, k * 8u + 4u);
      fe di;
      if (j > 0) {
        const u32 ab = (u32)(j - 1) * 4u * (u32)B + tid;
        const fe lpre = fe_make(sLPRE[ab + 0u * B], sLPRE[ab + 1u * B],
                                sLPRE[ab + 2u * B], sLPRE[ab + 3u * B]);
        di = d_mm_lazy(inv, lpre, P, N0);
        inv = d_mm_lazy(inv, d_f_sub_lazy(mx, x, P), P, N0);
      } else {
        di = inv;
      }
      const fe lam = d_mm_lazy(d_f_sub_lazy(my, y, P), di, P, N0);
      const fe lam2 = d_msqr_lazy(lam, P, N0);
      int32_t d0 = (int32_t)P2.l0 + (int32_t)lam2.l0 - (int32_t)x.l0 - (int32_t)mx.l0;
      const u32 x3_0 = (u32)d0 & W109_M29;
      d0 = (int32_t)P2.l1 + (int32_t)lam2.l1 - (int32_t)x.l1 - (int32_t)mx.l1 + (d0 >> 29);
      const u32 x3_1 = (u32)d0 & W109_M29;
      d0 = (int32_t)P2.l2 + (int32_t)lam2.l2 - (int32_t)x.l2 - (int32_t)mx.l2 + (d0 >> 29);
      const u32 x3_2 = (u32)d0 & W109_M29;
      const u32 x3_3 = (u32)((int32_t)P2.l3 + (int32_t)lam2.l3 - (int32_t)x.l3 - (int32_t)mx.l3 + (d0 >> 29));
      fe x3 = d_f_mred(d_f_mred(fe_make(x3_0, x3_1, x3_2, x3_3), P2), P);
      const u64 x3lo = d_pack_lo64(x3), x3hi = d_pack_hi64(x3);
      const u32 knext = d_branchk_lohi(x3lo, x3hi);
      if (__builtin_expect(knext == k, 0)) {
        atomicAdd(&ctl->rej, 1ULL);
        const u32 w = (u32)j * T + gid;
        const u32 noff = S[C_OFF * NW + w] + 1u;
        if (noff >= W109_NSTEPS) { S[C_OFF * NW + w] = OFF_PARK; M[j] = 0x4000u; atomicAdd(&ctl->rst, 1ULL); }
        else { S[C_OFF * NW + w] = noff; M[j] = 0x2000u; }
        continue;
      }
      const fe p1 = d_mm_lazy(lam, d_f_sub_lazy(x, x3, P), P, N0);
      fe y3 = d_f_mred(d_f_mred(d_f_sub_lazy(p1, y, P), P2), P);
      { fe ny, t; d_f_sub4(P, y3, ny); if (d_f_sub4(PH, y3, t)) y3 = ny; }
      if (__builtin_expect((m & 0x2000u) != 0u, 0)) S[C_OFF * NW + (u32)j * T + gid] = 0u;
      n_acc++;
      if (__builtin_expect((((u32)x3lo & dC.dpm_lo) == 0u) && (((u32)(x3lo >> 32) & dC.dpm_hi) == 0u), 0)) {
        const u32 w = (u32)j * T + gid;
        X[j] = x3; Y[j] = y3; M[j] = 0x4000u;
        if (d_emit_noa(ctl, out, cap, x3, w, S[C_JF * NW + w] & 0xFFFFu)) {
          S[C_OFF * NW + w] = OFF_PARK; atomicAdd(&ctl->rst, 1ULL);
        } else {
          S[C_OFF * NW + w] = OFF_PEND; atomicAdd(&ctl->def, 1ULL);
        }
      } else {
        u32 lo10 = lo10_prev + 1u;
        u32 meta = knext;
        constexpr u32 LEN_WRAP = LEN_MASK + 1u;
        if (__builtin_expect(lo10 == LEN_WRAP || lo10 == W109_CYC_LAG || lo10 == (dC.lim_lo & LEN_MASK), 0)) {
          const u32 w = (u32)j * T + gid;
          u32 base = S[C_LLO * NW + w];
          if (lo10 == LEN_WRAP) {
            lo10 = 0u;
            base += LEN_WRAP;
            S[C_LLO * NW + w] = base;
            if (base == 0u) S[C_LHI * NW + w] += 1u;
          }
          const u32 len = base | lo10;
          const u32 ph = len & (W109_CYC_PERIOD - 1u);
          const u32 tag = d_cyc_tag_lo(x3lo);
          if (len == dC.lim_lo && S[C_LHI * NW + w] == dC.lim_hi) { S[C_OFF * NW + w] = OFF_PARK; meta = 0x4000u; atomicAdd(&ctl->mxl, 1ULL); }
          else if (ph == 0u) S[C_CYC * NW + w] = tag;
          else if (ph == W109_CYC_LAG && S[C_CYC * NW + w] == tag) { S[C_OFF * NW + w] = OFF_PARK; meta = 0x4000u; atomicAdd(&ctl->cyc, 1ULL); }
        }
        x3.l3 |= (lo10 << LEN_SH);
        X[j] = x3; Y[j] = y3; M[j] = meta;
      }
    }
  }
  #pragma unroll UNR
  for (int j = 0; j < K; j++) {
    const u32 w = (u32)j * T + gid;
    fe x = X[j];
    const u32 lo10 = x.l3 >> LEN_SH;
    x.l3 &= LX_M;
    d_st(S, NW, w, C_X, x);
    d_st(S, NW, w, C_Y, Y[j]);
    S[C_LLO * NW + w] |= lo10;
  }
  atomicAdd(&ctl->acc, (unsigned long long)n_acc);
}

/* 15+1 Double-Buffered WarpSpec (--no-a --ws) Walk Kernel for ECCp-109 / secp112r1 (W109_R116):
 *   - 512 threads/CTA = 15 walker warps (5 symmetric 3-warp groups) + 1 async inverter warp.
 *   - W = 14 walks/walker-thread split into 2 banks of B_BANK = 7; while walkers step bank (s&1),
 *     warp 15 executes ONE merged d_finv_eccp109/d_finv_secp112r1 over all 5 group products of
 *     bank (s^1).
 *   - Preserves BIT-EXACT -DW109_R116 walk rules with walk109.h and pre_eccp109_21p.bf
 *     (step_digest = d5fededd6918362f, r = 8192 in global/L1 __ldg, cyc_period = 2048, lag = 12).
 *   - Uses 55.0 KiB dynamic SMEM (<= 64 KiB carveout on sm_89 and sm_120, leaving ~73 KiB L1
 *     for interleaved MXY) by keeping WS109_K_REG=3 thread-private prefix slots per bank in
 *     registers and using 2-barrier sh_comm[10]:
 *       sh_pref[2][3][15][32] = 45.0 KiB
 *       sh_grp[2][5][32]      =  5.0 KiB
 *       sh_comm[10][32]       =  5.0 KiB
 *   - S[C_X]/S[C_Y] stream via epoch-stamped L1::no_allocate + L2::evict_last (sm_80+) and
 *     interleaved MXY uses L1::evict_last + L2::evict_last; META (u16, 2 B/walk) reuses g->dP.
 *   - Fused excess-borrow 4x29b d_msqr_sub2_p2_29 / d_mm_sub_p_29 + PTX mul/mad.wide + sub.cc.
 *   - Exact parity with k_pwalk_coop_noa_109 across OFF_PEND/OFF_PARK/OFF_DEAD, dx==0,
 *     knext==k rejects, DP emissions, MAXLEN, and short-cycle abandons. */
static constexpr u32 WS109_W_WALK  = 15u;
static constexpr u32 WS109_N_GRP   = 5u;
static constexpr u32 WS109_THREADS = 512u;
#ifndef WS109_B_BANK
#define WS109_B_BANK 7u
#endif
#ifndef WS109_K_REG
#if WS109_B_BANK == 7u
#define WS109_K_REG 3u
#else
#define WS109_K_REG 0u
#endif
#endif
#ifndef WS109_REG_META
#define WS109_REG_META 1
#endif
static_assert(WS109_B_BANK >= 2u && WS109_K_REG <= WS109_B_BANK - 1u && WS109_K_REG <= 6u,
              "WS109_K_REG out of valid range");
static constexpr u32 WS109_SH_PREF = WS109_B_BANK - 1u - WS109_K_REG;
static constexpr u32 WS109_COMM_SLOTS = (WS109_SH_PREF <= 5u) ? (2u * WS109_N_GRP) : WS109_N_GRP;
static constexpr u32 WS109_WALK_T  = WS109_W_WALK * 32u; /* 480 walker threads/CTA */
static constexpr size_t WS109_SMEM_BYTES =
    (size_t)(2u * WS109_SH_PREF * WS109_W_WALK * 32u + 2u * WS109_N_GRP * 32u + WS109_COMM_SLOTS * 32u) * sizeof(uint4);
static_assert(WS109_B_BANK >= 2u && WS109_SMEM_BYTES <= 99u * 1024u, "WS109_B_BANK out of valid 99 KiB SMEM range");

__device__ __forceinline__ uint4 d_fe_to_u4(fe x) { return make_uint4(x.l0, x.l1, x.l2, x.l3); }
__device__ __forceinline__ fe d_u4_to_fe(uint4 v) { return fe_make(v.x, v.y, v.z, v.w); }

__device__ __forceinline__ fe d_ld_ws(const u32 *S, u32 NW, u32 w, u32 col) {
  const uint4 *ptr = ((const uint4 *)(S + (size_t)col * NW)) + w;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint4 r;
  uint64_t policy;
  const uint64_t gaddr = __cvta_generic_to_global(ptr);
  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
  asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(gaddr), "l"(policy)
               : "memory");
  return fe_make(r.x, r.y, r.z, r.w);
#else
  const uint4 r = *ptr;
  return fe_make(r.x, r.y, r.z, r.w);
#endif
}

__device__ __forceinline__ void d_st_ws(u32 *S, u32 NW, u32 w, u32 col, fe v) {
  uint4 *ptr = ((uint4 *)(S + (size_t)col * NW)) + w;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint64_t policy;
  const uint64_t gaddr = __cvta_generic_to_global(ptr);
  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
  asm volatile("st.global.L1::no_allocate.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
               :: "l"(gaddr), "r"(v.l0), "r"(v.l1), "r"(v.l2), "r"(v.l3), "l"(policy)
               : "memory");
#else
  *ptr = make_uint4(v.l0, v.l1, v.l2, v.l3);
#endif
}

__device__ __forceinline__ u64 d_ws_pol(void) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  u64 pol; asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol)); return pol;
#else
  return 0ULL;
#endif
}
__device__ __forceinline__ fe d_ldm_evlast(const u32 *__restrict__ M, u32 idx, u64 pol) {
  const uint4 *ptr = (const uint4 *)(M + idx);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint4 r;
  const uint64_t gaddr = __cvta_generic_to_global(ptr);
  asm("ld.global.nc.L1::evict_last.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
      : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
      : "l"(gaddr), "l"(pol));
  return fe_make(r.x, r.y, r.z, r.w);
#else
  (void)pol; const uint4 r = __ldg(ptr); return fe_make(r.x, r.y, r.z, r.w);
#endif
}
__device__ __forceinline__ fe d_ld_ws_pol(const u32 *S, u32 NW, u32 w, u32 col, u64 pol) {
  const uint4 *ptr = ((const uint4 *)(S + (size_t)col * NW)) + w;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint4 r;
  const uint64_t gaddr = __cvta_generic_to_global(ptr);
  asm("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
      : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
      : "l"(gaddr), "l"(pol));
  return fe_make(r.x, r.y, r.z, r.w);
#else
  (void)pol; const uint4 r = *ptr; return fe_make(r.x, r.y, r.z, r.w);
#endif
}
__device__ __forceinline__ void d_st_ws_pol(u32 *S, u32 NW, u32 w, u32 col, fe v, u64 pol) {
  uint4 *ptr = ((uint4 *)(S + (size_t)col * NW)) + w;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint64_t gaddr = __cvta_generic_to_global(ptr);
  asm volatile("st.global.L1::no_allocate.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
               :: "l"(gaddr), "r"(v.l0), "r"(v.l1), "r"(v.l2), "r"(v.l3), "l"(pol));
#else
  (void)pol; *ptr = make_uint4(v.l0, v.l1, v.l2, v.l3);
#endif
}

__device__ __forceinline__ void d_bar_sync_named(u32 bar_id, u32 nthreads) {
  asm volatile("barrier.sync %0, %1;" :: "r"(bar_id), "r"(nthreads) : "memory");
}

template <bool IS_112 = false>
__global__ __launch_bounds__(WS109_THREADS, 1) void k_pwalk_ws_noa_109(
    u32 *__restrict__ S,
    uint16_t *__restrict__ META,
    const u32 *__restrict__ MXY,
    Ctl *__restrict__ ctl,
    u32 *__restrict__ out) {
  constexpr u32 LX_M = IS_112 ? 0x01FFFFFFu : LX_MASK;
  constexpr u32 LEN_SH = IS_112 ? 25u : 22u;
  constexpr u32 LEN_MASK = IS_112 ? 127u : 1023u;
  constexpr u32 LEN_WRAP = LEN_MASK + 1u;

  extern __shared__ uint4 smem_ws[];
  uint4 *sh_pref = smem_ws;                                            /* 2 * WS109_SH_PREF * 15 * 32 */
  uint4 *sh_grp  = sh_pref + (2u * WS109_SH_PREF * WS109_W_WALK * 32u);/* 2 * 5 * 32 = 320 */
  uint4 *sh_comm = sh_grp  + (2u * WS109_N_GRP * 32u);                 /* WS109_COMM_SLOTS * 32 */

  const u32 tid  = threadIdx.x;
  const u32 wid  = tid >> 5;
  const u32 lane = tid & 31u;
  const u32 grp  = wid / 3u;
  const u32 gr   = wid % 3u;
  const u32 T    = dC.T;
  const u32 NW   = T * (2u * WS109_B_BANK);
  const u32 wtid = blockIdx.x * WS109_WALK_T + tid;
  const u32 steps = dC.iters * 2u;
  const u32 cap   = dC.cap;
  if (steps == 0u) return;

  const fe P   = IS_112 ? fe_make(0x1ead208bu, 0x133403b5u, 0x0fd8b8d7u, 0x01b6f855u)
                        : fe_make(0x0d9fb599u, 0x1ada90f3u, 0x1e4ace02u, 0x0037aaf2u);
  const fe P2  = IS_112 ? fe_make(0x1d5a4116u, 0x0668076bu, 0x1fb171afu, 0x036df0aau)
                        : fe_make(0x1b3f6b32u, 0x15b521e6u, 0x1c959c05u, 0x006f55e5u);
  const fe PH  = IS_112 ? fe_make(0x1f569045u, 0x199a01dau, 0x17ec5c6bu, 0x00db7c2au)
                        : fe_make(0x16cfdaccu, 0x0d6d4879u, 0x0f256701u, 0x001bd579u);
  const fe ONE = IS_112 ? fe_make(0x17d3b63au, 0x0657bd34u, 0x02c300d7u, 0x012289fdu)
                        : fe_make(0x0d4ab925u, 0x147ec438u, 0x1b0bb45eu, 0x0008d67eu);
#ifdef W109_FINV_OLD
  const u32 N0 = d_cN0;
#else
  const u32 N0 = IS_112 ? d_cN0_112 : d_cN0;
#endif

  fe pp0 = ONE, pp1 = ONE;

#if WS109_K_REG > 0
  uint4 rp0_0 = make_uint4(0u, 0u, 0u, 0u), rp1_0 = make_uint4(0u, 0u, 0u, 0u);
#endif
#if WS109_K_REG > 1
  uint4 rp0_1 = make_uint4(0u, 0u, 0u, 0u), rp1_1 = make_uint4(0u, 0u, 0u, 0u);
#endif
#if WS109_K_REG > 2
  uint4 rp0_2 = make_uint4(0u, 0u, 0u, 0u), rp1_2 = make_uint4(0u, 0u, 0u, 0u);
#endif
#if WS109_K_REG > 3
  uint4 rp0_3 = make_uint4(0u, 0u, 0u, 0u), rp1_3 = make_uint4(0u, 0u, 0u, 0u);
#endif
#if WS109_K_REG > 4
  uint4 rp0_4 = make_uint4(0u, 0u, 0u, 0u), rp1_4 = make_uint4(0u, 0u, 0u, 0u);
#endif
#if WS109_K_REG > 5
  uint4 rp0_5 = make_uint4(0u, 0u, 0u, 0u), rp1_5 = make_uint4(0u, 0u, 0u, 0u);
#endif
  auto pref_get = [&](u32 bank, u32 slot) -> uint4 {
#if WS109_K_REG > 0
    if (slot == 0u) return bank ? rp1_0 : rp0_0;
#endif
#if WS109_K_REG > 1
    if (slot == 1u) return bank ? rp1_1 : rp0_1;
#endif
#if WS109_K_REG > 2
    if (slot == 2u) return bank ? rp1_2 : rp0_2;
#endif
#if WS109_K_REG > 3
    if (slot == 3u) return bank ? rp1_3 : rp0_3;
#endif
#if WS109_K_REG > 4
    if (slot == 4u) return bank ? rp1_4 : rp0_4;
#endif
#if WS109_K_REG > 5
    if (slot == 5u) return bank ? rp1_5 : rp0_5;
#endif
    return sh_pref[((bank * WS109_SH_PREF + (slot - WS109_K_REG)) * WS109_W_WALK + wid) * 32u + lane];
  };
  auto pref_set = [&](u32 bank, u32 slot, uint4 v) {
#if WS109_K_REG > 0
    if (slot == 0u) { if (bank) rp1_0 = v; else rp0_0 = v; return; }
#endif
#if WS109_K_REG > 1
    if (slot == 1u) { if (bank) rp1_1 = v; else rp0_1 = v; return; }
#endif
#if WS109_K_REG > 2
    if (slot == 2u) { if (bank) rp1_2 = v; else rp0_2 = v; return; }
#endif
#if WS109_K_REG > 3
    if (slot == 3u) { if (bank) rp1_3 = v; else rp0_3 = v; return; }
#endif
#if WS109_K_REG > 4
    if (slot == 4u) { if (bank) rp1_4 = v; else rp0_4 = v; return; }
#endif
#if WS109_K_REG > 5
    if (slot == 5u) { if (bank) rp1_5 = v; else rp0_5 = v; return; }
#endif
    sh_pref[((bank * WS109_SH_PREF + (slot - WS109_K_REG)) * WS109_W_WALK + wid) * 32u + lane] = v;
  };
  auto grp_at = [&](u32 bank, u32 g) -> uint4& {
    return sh_grp[(bank * WS109_N_GRP + g) * 32u + lane];
  };
  auto comm_at = [&](u32 slot) -> uint4& {
    return sh_comm[slot * 32u + lane];
  };

  auto publish_acc = [&](u32 bank, fe acc) {
    if constexpr (WS109_COMM_SLOTS == 2u * WS109_N_GRP) {
      const u32 c0 = grp * 2u;
      if (gr == 0u)      grp_at(bank, grp) = d_fe_to_u4(acc);
      else if (gr == 1u) comm_at(c0)       = d_fe_to_u4(acc);
      else               comm_at(c0 + 1u)  = d_fe_to_u4(acc);
      d_bar_sync_named(grp + 1u, 96u);
      const fe o1 = d_u4_to_fe((gr == 0u) ? comm_at(c0) : grp_at(bank, grp));
      const fe o2 = d_u4_to_fe((gr == 2u) ? comm_at(c0) : comm_at(c0 + 1u));
      const fe pp = d_mm_lazy(o1, o2, P, N0);
      d_bar_sync_named(grp + 1u, 96u);
      if (gr == 0u) grp_at(bank, grp) = d_fe_to_u4(d_mm_lazy(acc, pp, P, N0));
      if (bank) pp1 = pp; else pp0 = pp;
    } else {
      if (gr == 0u)      grp_at(bank, grp) = d_fe_to_u4(acc);
      else if (gr == 1u) comm_at(grp)      = d_fe_to_u4(acc);
      d_bar_sync_named(grp + 1u, 96u);
      const fe a0_r = (gr != 0u) ? d_u4_to_fe(grp_at(bank, grp)) : acc;
      const fe a1_r = (gr != 1u) ? d_u4_to_fe(comm_at(grp))      : acc;
      d_bar_sync_named(grp + 1u, 96u);
      if (gr == 2u) comm_at(grp) = d_fe_to_u4(acc);
      d_bar_sync_named(grp + 1u, 96u);
      const fe a2_r = (gr != 2u) ? d_u4_to_fe(comm_at(grp))      : acc;
      const fe o1 = (gr == 0u) ? a1_r : a0_r;
      const fe o2 = (gr == 2u) ? a1_r : a2_r;
      const fe pp = d_mm_lazy(o1, o2, P, N0);
      if (gr == 0u) grp_at(bank, grp) = d_fe_to_u4(d_mm_lazy(acc, pp, P, N0));
      if (bank) pp1 = pp; else pp0 = pp;
    }
  };

  auto acquire_inv = [&](u32 bank) -> fe {
    const fe ginv = d_u4_to_fe(grp_at(bank, grp));
    d_bar_sync_named(grp + 1u, 96u);
    return d_mm_lazy(ginv, bank ? pp1 : pp0, P, N0);
  };

  auto invert_bank = [&](u32 bank) {
    const fe a0 = d_u4_to_fe(grp_at(bank, 0u));
    const fe a1 = d_u4_to_fe(grp_at(bank, 1u));
    const fe a2 = d_u4_to_fe(grp_at(bank, 2u));
    const fe a3 = d_u4_to_fe(grp_at(bank, 3u));
    const fe a4 = d_u4_to_fe(grp_at(bank, 4u));
    const fe p1 = d_mm_lazy(a0, a1, P, N0);
    const fe p2 = d_mm_lazy(p1, a2, P, N0);
    const fe p3 = d_mm_lazy(p2, a3, P, N0);
#ifdef W109_FINV_OLD
    fe rinv = d_finv_eccp109(d_mm_lazy(p3, a4, P, N0));
#else
    fe rinv = IS_112 ? d_finv_secp112r1(d_mm_lazy(p3, a4, P, N0))
                     : d_finv_eccp109(d_mm_lazy(p3, a4, P, N0));
#endif
    grp_at(bank, 4u) = d_fe_to_u4(d_mm_lazy(rinv, p3, P, N0)); rinv = d_mm_lazy(rinv, a4, P, N0);
    grp_at(bank, 3u) = d_fe_to_u4(d_mm_lazy(rinv, p2, P, N0)); rinv = d_mm_lazy(rinv, a3, P, N0);
    grp_at(bank, 2u) = d_fe_to_u4(d_mm_lazy(rinv, p1, P, N0)); rinv = d_mm_lazy(rinv, a2, P, N0);
    grp_at(bank, 1u) = d_fe_to_u4(d_mm_lazy(rinv, a0, P, N0)); rinv = d_mm_lazy(rinv, a1, P, N0);
    grp_at(bank, 0u) = d_fe_to_u4(rinv);
  };

  u32 meta_pair[WS109_B_BANK];
  #pragma unroll
  for (u32 i = 0u; i < WS109_B_BANK; ++i) meta_pair[i] = 0u;
  auto meta_get = [&](u32 bank, u32 slot, u32 w) -> u32 {
#if WS109_REG_META
    (void)w;
    return bank ? (meta_pair[slot] >> 16) : (meta_pair[slot] & 0xFFFFu);
#else
    (void)bank; (void)slot;
    return (u32)META[w];
#endif
  };
  auto meta_set = [&](u32 bank, u32 slot, u32 w, u32 val) {
#if WS109_REG_META
    (void)w;
    if (bank) meta_pair[slot] = (meta_pair[slot] & 0xFFFFu) | ((val & 0xFFFFu) << 16);
    else      meta_pair[slot] = (meta_pair[slot] & 0xFFFF0000u) | (val & 0xFFFFu);
#else
    (void)bank; (void)slot;
    META[w] = (uint16_t)val;
#endif
  };

  /* Prologue: unpack low len bits, retry any OFF_PEND from a prior overflow, build forward
   * prefixes for both banks (0 and 1), and publish their group products. */
  if (wid < WS109_W_WALK) {
    for (u32 bank = 0u; bank < 2u; ++bank) {
      fe acc = ONE;
      for (u32 i = 0u; i < WS109_B_BANK; ++i) {
        const u32 w = (bank * WS109_B_BANK + i) * T + wtid;
        fe x = d_ld_ws(S, NW, w, C_X);
        const u32 len0 = S[C_LLO * NW + w];
        S[C_LLO * NW + w] = len0 & ~LEN_MASK;
        const u32 off = S[C_OFF * NW + w];
        u32 meta;
        fe dd = ONE;
        if (__builtin_expect(off >= OFF_PARK, 0)) {
          meta = 0x4000u;
          if (off == OFF_PEND) {
            if (d_emit_noa(ctl, out, cap, x, w, S[C_JF * NW + w] & 0xFFFFu)) {
              S[C_OFF * NW + w] = OFF_PARK;
              atomicAdd(&ctl->rst, 1ULL);
            }
          }
        } else if (__builtin_expect(off != 0u, 0)) {
          const u32 k = (d_branchk(x) + off) & W109_STEPMASK;
          const fe mx = d_ldm_ro(MXY, k * 8u);
          if (__builtin_expect(d_eq(mx, x), 0)) {
            meta = 0x4000u;
            S[C_OFF * NW + w] = OFF_PARK;
            atomicAdd(&ctl->rst, 1ULL);
          } else {
            meta = 0x2000u | k;
            dd = d_f_sub_lazy(mx, x, P);
          }
        } else {
          const u32 k = d_branchk(x) & LA_KMASK;
          const fe mx = d_ldm_ro(MXY, k * 8u);
          if (__builtin_expect(d_eq(mx, x), 0)) {
            meta = 0x4000u;
            S[C_OFF * NW + w] = OFF_PARK;
            atomicAdd(&ctl->rst, 1ULL);
          } else {
            meta = k;
            dd = d_f_sub_lazy(mx, x, P);
          }
        }
        x.l3 |= (len0 & LEN_MASK) << LEN_SH;
        d_st_ws(S, NW, w, C_X, x);
        meta_set(bank, i, w, meta);
        if (i > 0u) pref_set(bank, i - 1u, d_fe_to_u4(acc));
        acc = (i == 0u) ? dd : d_mm_lazy(acc, dd, P, N0);
      }
      publish_acc(bank, acc);
      if (bank == 0u) d_bar_sync_named(grp + 1u, 96u);
    }
  }
  __syncthreads();
  if (wid == WS109_W_WALK) invert_bank(0u);
  __syncthreads();

  u32 n_acc = 0u;
  u64 ws_pol = d_ws_pol();
  for (u32 s = 0u; s < steps; ++s) {
    asm volatile("" : "+l"(ws_pol) :: "memory");
    const u32 cur = s & 1u;
    const u32 nxt = cur ^ 1u;

    if (wid < WS109_W_WALK) {
      fe inv = acquire_inv(cur);
      fe next_acc = ONE;
      const bool need_fwd = (s + 2u < steps);

      #pragma unroll
      for (int i = (int)WS109_B_BANK - 1; i >= 0; --i) {
        const u32 w = (cur * WS109_B_BANK + (u32)i) * T + wtid;
        const u32 m = meta_get(cur, (u32)i, w);
        const fe pref_i = (i == 0) ? ONE : d_u4_to_fe(pref_get(cur, (u32)(i - 1)));
        fe ndx = ONE;

        if (__builtin_expect((m & 0x4000u) == 0u, 1)) {
          const u32 k = m & LA_KMASK;
          fe x = d_ld_ws_pol(S, NW, w, C_X, ws_pol);
          const u32 lo10_prev = x.l3 >> LEN_SH;
          x.l3 &= LX_M;
          fe y = d_ld_ws_pol(S, NW, w, C_Y, ws_pol);
          const fe mx = d_ldm_evlast(MXY, k * 8u, ws_pol), my = d_ldm_evlast(MXY, k * 8u + 4u, ws_pol);
          fe di;
          if (i > 0) {
            di = d_mm_lazy(inv, pref_i, P, N0);
            inv = d_mm_lazy(inv, d_f_sub_lazy(mx, x, P), P, N0);
          } else {
            di = inv;
          }
          const fe lam = d_mm_lazy(d_f_sub_lazy(my, y, P), di, P, N0);
          fe x3 = d_f_mred(d_f_mred(d_msqr_sub2_p2_29(lam, x, mx, P, P2, N0), P2), P);
          const u64 x3lo = d_pack_lo64(x3), x3hi = d_pack_hi64(x3);
          const u32 knext = d_branchk_lohi(x3lo, x3hi);
          if (__builtin_expect(knext == k, 0)) {
            atomicAdd(&ctl->rej, 1ULL);
            const u32 noff = S[C_OFF * NW + w] + 1u;
            if (noff >= W109_NSTEPS) {
              S[C_OFF * NW + w] = OFF_PARK;
              meta_set(cur, (u32)i, w, 0x4000u);
              atomicAdd(&ctl->rst, 1ULL);
            } else {
              S[C_OFF * NW + w] = noff;
              if (need_fwd) {
                const u32 ko = (d_branchk(x) + noff) & W109_STEPMASK;
                const fe mxo = d_ldm_evlast(MXY, ko * 8u, ws_pol);
                if (__builtin_expect(d_eq(mxo, x), 0)) {
                  meta_set(cur, (u32)i, w, 0x4000u);
                  S[C_OFF * NW + w] = OFF_PARK;
                  atomicAdd(&ctl->rst, 1ULL);
                } else {
                  meta_set(cur, (u32)i, w, 0x2000u | ko);
                  ndx = d_f_sub_lazy(mxo, x, P);
                }
              }
            }
          } else {
            fe y3 = d_f_mred(d_f_mred(d_mm_sub_p_29(lam, d_f_sub_lazy(x, x3, P), y, P, N0), P2), P);
            { fe ny, t; d_f_sub4(P, y3, ny); if (d_f_sub4(PH, y3, t)) y3 = ny; }
            if (__builtin_expect((m & 0x2000u) != 0u, 0)) S[C_OFF * NW + w] = 0u;
            n_acc++;
            if (__builtin_expect((((u32)x3lo & dC.dpm_lo) == 0u) && (((u32)(x3lo >> 32) & dC.dpm_hi) == 0u), 0)) {
              d_st_ws_pol(S, NW, w, C_X, x3, ws_pol);
              d_st_ws_pol(S, NW, w, C_Y, y3, ws_pol);
              meta_set(cur, (u32)i, w, 0x4000u);
              if (d_emit_noa(ctl, out, cap, x3, w, S[C_JF * NW + w] & 0xFFFFu)) {
                S[C_OFF * NW + w] = OFF_PARK; atomicAdd(&ctl->rst, 1ULL);
              } else {
                S[C_OFF * NW + w] = OFF_PEND; atomicAdd(&ctl->def, 1ULL);
              }
            } else {
              u32 lo10 = lo10_prev + 1u;
              u32 meta = knext;
              if (__builtin_expect(lo10 == LEN_WRAP || lo10 == W109_CYC_LAG || lo10 == (dC.lim_lo & LEN_MASK), 0)) {
                u32 base = S[C_LLO * NW + w];
                if (lo10 == LEN_WRAP) {
                  lo10 = 0u;
                  base += LEN_WRAP;
                  S[C_LLO * NW + w] = base;
                  if (base == 0u) S[C_LHI * NW + w] += 1u;
                }
                const u32 len = base | lo10;
                const u32 ph = len & (W109_CYC_PERIOD - 1u);
                const u32 tag = d_cyc_tag_lo(x3lo);
                if (len == dC.lim_lo && S[C_LHI * NW + w] == dC.lim_hi) {
                  S[C_OFF * NW + w] = OFF_PARK; meta = 0x4000u; atomicAdd(&ctl->mxl, 1ULL);
                } else if (ph == 0u) {
                  S[C_CYC * NW + w] = tag;
                } else if (ph == W109_CYC_LAG && S[C_CYC * NW + w] == tag) {
                  S[C_OFF * NW + w] = OFF_PARK; meta = 0x4000u; atomicAdd(&ctl->cyc, 1ULL);
                }
              }
              if (need_fwd && __builtin_expect(meta != 0x4000u, 1)) {
                const fe nmx = d_ldm_evlast(MXY, meta * 8u, ws_pol);
                if (__builtin_expect(d_eq(nmx, x3), 0)) {
                  meta = 0x4000u;
                  S[C_OFF * NW + w] = OFF_PARK;
                  atomicAdd(&ctl->rst, 1ULL);
                } else {
                  ndx = d_f_sub_lazy(nmx, x3, P);
                }
              }
              x3.l3 |= (lo10 << LEN_SH);
              d_st_ws_pol(S, NW, w, C_X, x3, ws_pol);
              d_st_ws_pol(S, NW, w, C_Y, y3, ws_pol);
              meta_set(cur, (u32)i, w, meta);
            }
          }
        }

        if (need_fwd) {
          if (i > 0) pref_set(cur, (u32)(i - 1), d_fe_to_u4(ndx));
          else next_acc = ndx;
        }
      }

      if (need_fwd) {
        fe acc = next_acc;
        #pragma unroll
        for (u32 i = 1u; i < WS109_B_BANK; ++i) {
          const fe ndx = d_u4_to_fe(pref_get(cur, i - 1u));
          pref_set(cur, i - 1u, d_fe_to_u4(acc));
          acc = d_mm_lazy(acc, ndx, P, N0);
        }
        publish_acc(cur, acc);
      }
    } else {
      if (s + 1u < steps) invert_bank(nxt);
    }
    __syncthreads();
  }

  /* Epilogue: restore clean X.l3 and low len bits in S[C_LLO]. */
  asm volatile("" ::: "memory");
  if (wid < WS109_W_WALK) {
    for (u32 bank = 0u; bank < 2u; ++bank) {
      for (u32 i = 0u; i < WS109_B_BANK; ++i) {
        const u32 w = (bank * WS109_B_BANK + i) * T + wtid;
        fe x = d_ld_ws(S, NW, w, C_X);
        const u32 lo10 = x.l3 >> LEN_SH;
        x.l3 &= LX_M;
        d_st_ws(S, NW, w, C_X, x);
        S[C_LLO * NW + w] |= lo10;
      }
    }
    atomicAdd(&ctl->acc, (unsigned long long)n_acc);
  }
}
#endif

/* ------------------------- test kernels ------------------------------ */
#define FT_IN 16
#define FT_NFE 14            /* number of 4-word results */
#define FT_OUT (FT_NFE * 4 + 4)
__global__ void k_ftest(const u32 *in, u32 *out, int n) {
  const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= n) return;
  const u32 *q = in + (size_t)i * FT_IN;
  u32 *o = out + (size_t)i * FT_OUT;
  const fe a = d_ldm(q, 0u), b = d_ldm(q, 4u), sa = d_ldm(q, 8u), sb = d_ldm(q, 12u);
  const fe P = dC.p, PH = dC.p_half, N = dC.n;
  const u32 N0 = dC.n0;
  const fe ap = d_f_add4(a, P), bp = d_f_add4(b, P);  /* lazy representatives in [p, 2p) */
  d_stm(o, 0u, d_pack_to_32(d_mm(a, b, P, N0)));
  d_stm(o, 4u, d_pack_to_32(d_f_madd(a, b, P)));
  d_stm(o, 8u, d_pack_to_32(d_f_msub(a, b, P)));
  d_stm(o, 12u, d_pack_to_32(d_finv(a, P, N0, dC.pm2, dC.ntriples)));
  d_stm(o, 16u, d_pack_to_32(d_f_mred(d_mm_lazy(d_mm_lazy(a, b, P, N0), d_mm_lazy(b, b, P, N0), P, N0), P)));
  d_stm(o, 20u, d_s_madd(sa, sb, N));
  d_stm(o, 24u, d_s_mneg(sa, N));
  d_stm(o, 28u, d_pack_to_32(d_f_mneg(a, P)));
  fe y = b, s = sa;
  u32 neg = 0u;
  d_canon(y, s, neg, P, PH, N);
  d_stm(o, 32u, d_pack_to_32(y));
  d_stm(o, 36u, s);
  d_stm(o, 40u, d_pack_to_32(d_f_mred(d_msqr_lazy_fast(a, P, N0), P)));     /* dedicated squaring */
  d_stm(o, 44u, d_pack_to_32(d_f_mred(d_msqr_lazy_fast(ap, P, N0), P)));    /* ... on a lazy input */
  d_stm(o, 48u, d_pack_to_32(d_f_mred(d_mm_lazy(ap, bp, P, N0), P)));       /* generic product on lazy inputs */
  d_stm(o, 52u, d_pack_to_32(d_mm(a, a, P, N0)));                           /* generic product as a squaring */
  const u64 alo = d_pack_lo64(a), ahi = d_pack_hi64(a);
  const u64 dpm = ((u64)dC.dpm_hi << 32) | (u64)dC.dpm_lo;
  o[56] = d_branchk_lohi(alo, ahi);
  o[57] = neg;
  o[58] = ((alo & dpm) == 0ULL) ? 1u : 0u;
  o[59] = d_eq(a, b) ? 1u : 0u;
}
__global__ void k_ectest(const u32 *in, u32 *out, int n) {
  const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= n) return;
  const u32 *q = in + (size_t)i * 16;
  fe x3, y3;
  d_ec_add(d_ldm(q, 0u), d_ldm(q, 4u), d_ldm(q, 8u), d_ldm(q, 12u), dC.p, dC.n0, dC.pm2, dC.ntriples, x3, y3);
  d_stm(out + (size_t)i * 8, 0u, d_pack_to_32(x3));
  d_stm(out + (size_t)i * 8, 4u, d_pack_to_32(y3));
}
/* in: x[4] y[4] a[4] off pad[3]; out: code k pad pad x[4] y[4] a[4]
 * code: 3 degenerate, 0 reject, 1 accept (+4 if the new point is a DP) */
__global__ void k_steptest(const u32 *in, u32 *out, const u32 *MXY, const u32 *MC, int n) {
  const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= n) return;
  const u32 *q = in + (size_t)i * 16;
  u32 *o = out + (size_t)i * 16;
  fe x = d_ldm(q, 0u), y = d_ldm(q, 4u), a = d_ldm(q, 8u);
  const u32 off = q[12];
  const fe P = dC.p, PH = dC.p_half, N = dC.n;
  const u32 N0 = dC.n0;
  const u32 k = (d_branchk(x) + off) & W109_STEPMASK;
  const fe mx = d_ldm_ro(MXY, k * 8u), my = d_ldm_ro(MXY, k * 8u + 4u);
  const fe dd = d_f_msub(mx, x, P);
  u32 code;
  if (d_iszero(dd)) code = 3u;
  else {
    const fe di = d_finv(dd, P, N0, dC.pm2, dC.ntriples);
    fe lam, x3;
    d_step_x3(x, y, mx, my, di, P, N0, lam, x3);
    const u64 x3lo = d_pack_lo64(x3), x3hi = d_pack_hi64(x3);
    if (d_branchk_lohi(x3lo, x3hi) == k) code = 0u;
    else {
      d_step_fin(lam, x, x3, y, a, d_ldm_ro(MC, k * 4u), P, PH, N, N0);
      x = x3;
      const u64 dpm = ((u64)dC.dpm_hi << 32) | (u64)dC.dpm_lo;
      code = 1u | (((x3lo & dpm) == 0ULL) ? 4u : 0u);
    }
  }
  o[0] = code; o[1] = k; o[2] = 0u; o[3] = 0u;
  d_stm(o, 4u, d_pack_to_32(x)); d_stm(o, 8u, d_pack_to_32(y)); d_stm(o, 12u, a);
}
__global__ void k_rtest(u32 *S, u32 NW) {
  const u32 w = blockIdx.x * blockDim.x + threadIdx.x;
  if (w >= NW) return;
  d_restart(S, NW, w);
}

/* ===================================================================== */
/*                               host side                               */
/* ===================================================================== */
#define CK(e) do { cudaError_t _e = (e); if (_e != cudaSuccess) { \
    fprintf(stderr, "rho109: CUDA error: %s  (line %d): %s\n", #e, __LINE__, cudaGetErrorString(_e)); \
    exit(3); } } while (0)

static volatile sig_atomic_t g_sig = 0;
static void on_signal(int sig) { (void)sig; g_sig = 1; }
static int g_sms = 0;

static double now_s(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}
static inline void to4(u128 v, u32 *o) {
  o[0] = (u32)v; o[1] = (u32)(v >> 32); o[2] = (u32)(v >> 64); o[3] = (u32)(v >> 96);
}
static inline u128 from4(const u32 *o) {
  return (u128)o[0] | ((u128)o[1] << 32) | ((u128)o[2] << 64) | ((u128)o[3] << 96);
}
static inline fe fe_of(u128 v) { return fe_make((u32)v, (u32)(v >> 32), (u32)(v >> 64), (u32)(v >> 96)); }
static inline void put_col(u32 *hS, u32 NW, u32 w, u32 col, u128 v) {
  u32 *p = hS + (size_t)col * NW + (size_t)w * 4;
  p[0] = (u32)v; p[1] = (u32)(v >> 32); p[2] = (u32)(v >> 64); p[3] = (u32)(v >> 96);
}
static inline u128 get_col(const u32 *hS, u32 NW, u32 w, u32 col) {
  const u32 *p = hS + (size_t)col * NW + (size_t)w * 4;
  return (u128)p[0] | ((u128)p[1] << 32) | ((u128)p[2] << 64) | ((u128)p[3] << 96);
}
#ifdef W109_R116
static inline void to_fe(u128 v, u32 *o) {
  o[0] = (u32)v & W109_M29; o[1] = (u32)(v >> 29) & W109_M29;
  o[2] = (u32)(v >> 58) & W109_M29; o[3] = (u32)(v >> 87);
}
static inline fe fe_of_field(u128 v) {
  return fe_make((u32)v & W109_M29, (u32)(v >> 29) & W109_M29, (u32)(v >> 58) & W109_M29, (u32)(v >> 87));
}
static inline void put_fcol(u32 *hS, u32 NW, u32 w, u32 col, u128 v) {
  u32 *p = hS + (size_t)col * NW + (size_t)w * 4;
  p[0] = (u32)v & W109_M29;
  p[1] = (u32)(v >> 29) & W109_M29;
  p[2] = (u32)(v >> 58) & W109_M29;
  p[3] = (u32)(v >> 87);
}
static inline u128 get_fcol(const u32 *hS, u32 NW, u32 w, u32 col) {
  const u32 *p = hS + (size_t)col * NW + (size_t)w * 4;
  return (u128)p[0]
       | ((u128)p[1] << 29)
       | ((u128)p[2] << 58)
       | ((u128)p[3] << 87);
}
#else
static inline void to_fe(u128 v, u32 *o) { to4(v, o); }
static inline fe fe_of_field(u128 v) { return fe_of(v); }
static inline void put_fcol(u32 *hS, u32 NW, u32 w, u32 col, u128 v) { put_col(hS, NW, w, col, v); }
static inline u128 get_fcol(const u32 *hS, u32 NW, u32 w, u32 col) { return get_col(hS, NW, w, col); }
#endif
static void sync_dC(const DevConst &C) {
  static std::mutex mu;
  static DevConst last_C[64];
  static bool valid[64] = {};
  int dev = 0;
  CK(cudaGetDevice(&dev));
  std::lock_guard<std::mutex> lk(mu);
  if (dev < 0 || dev >= 64 || !valid[dev] || memcmp(&last_C[dev], &C, sizeof(DevConst)) != 0) {
    CK(cudaMemcpyToSymbol(dC, &C, sizeof(DevConst)));
    if (dev >= 0 && dev < 64) {
      last_C[dev] = C;
      valid[dev] = true;
    }
  }
}
static const u128 BIT127 = (u128)1 << 127;

static u128 rnd128(u64 *st) { return w109_draw128(st); }
static u128 rnd_scalar(const w109_ctx *c, u64 *st) {
  u128 v;
  do { v = rnd128(st) % c->n; } while (v == 0);
  return v;
}
static u32 env_u32(const char *name, u32 def) {
  const char *s = getenv(name);
  char *end = NULL;
  unsigned long long v;
  if (!s || !*s) return def;
  v = strtoull(s, &end, 0);
  if (!end || *end || v > 0xFFFFFFFFull) { fprintf(stderr, "rho109: bad %s='%s'\n", name, s); exit(2); }
  return (u32)v;
}
static void get_geometry(u32 *T, u32 *W, u32 *it, int ws = 0) {
#ifdef W109_R116
  if (ws) {
    *T = env_u32("PRE_T", 81600); *W = env_u32("PRE_W", 2u * WS109_B_BANK); *it = env_u32("PRE_IT", 1024);
  } else {
    *T = env_u32("PRE_T", 130560); *W = env_u32("PRE_W", 6); *it = env_u32("PRE_IT", 1024);
  }
#else
  (void)ws;
  *T = env_u32("PRE_T", 65536); *W = env_u32("PRE_W", 32); *it = env_u32("PRE_IT", 64);
#endif
  if (*T == 0 || *W == 0 || (u64)*T * (u64)*W > (u64)W109_WMAX) {
    fprintf(stderr, "rho109: need PRE_T*PRE_W in 1..%u (the id has a 21-bit w field)\n", W109_WMAX);
    exit(2);
  }
  if (*it == 0 || *it > 4096) { fprintf(stderr, "rho109: PRE_IT must be 1..4096\n"); exit(2); }
}
static u32 host_threads(void) {
  long nc = sysconf(_SC_NPROCESSORS_ONLN);
  u32 nt = env_u32("RHO_THREADS", nc > 0 ? (u32)nc : 1);
  if (nt < 1) nt = 1;
  if (nt > 256) nt = 256;
  return nt;
}

/* ------------------------- host parallel-for -------------------------- */
struct ParFor {
  void (*fn)(void *, size_t);
  void *ctx;
  size_t n, grain;
  std::atomic<size_t> next;
};
static void *par_worker(void *vp) {
  ParFor *pf = (ParFor *)vp;
  for (;;) {
    const size_t lo = pf->next.fetch_add(pf->grain);
    if (lo >= pf->n) break;
    const size_t hi = (pf->n - lo < pf->grain) ? pf->n : lo + pf->grain;
    for (size_t i = lo; i < hi; i++) pf->fn(pf->ctx, i);
  }
  return NULL;
}
/* fn(ctx, i) for i in [0,n) on RHO_THREADS threads (the caller participates) */
static void par_for(size_t n, size_t grain, void (*fn)(void *, size_t), void *ctx) {
  if (n == 0) return;
  ParFor pf;
  pf.fn = fn; pf.ctx = ctx; pf.n = n; pf.grain = grain ? grain : 1;
  pf.next.store(0);
  size_t nt = host_threads();
  const size_t chunks = (n + pf.grain - 1) / pf.grain;
  if (nt > chunks) nt = chunks;
  std::vector<pthread_t> th(nt);
  size_t started = 0;
  for (size_t i = 0; i + 1 < nt; i++) {
    if (pthread_create(&th[started], NULL, par_worker, &pf) != 0) break;
    started++;
  }
  par_worker(&pf);
  for (size_t i = 0; i < started; i++) pthread_join(th[i], NULL);
}

static DevConst make_const(const w109_ctx *c, unsigned dpb, u32 T, u32 W, u32 iters, u32 cap) {
  DevConst C;
  memset(&C, 0, sizeof C);
  const u128 e = c->p - 2;
  int bits = 0;
  while (bits < 128 && (e >> bits) != 0) bits++;
  const w109_pt D2 = w109_ec_dbl(c, w109_D(c));
  const u64 mask = w109_dpmask(dpb), lim = w109_maxlen(dpb) + 1;
  C.p = fe_of_field(c->p); C.p_half = fe_of_field(c->p >> 1);
  C.n = fe_of(c->n); C.one = fe_of_field(c->fp.one); C.pm2 = fe_of(e);
  C.Dx = fe_of_field(c->Dx); C.Dy = fe_of_field(c->Dy);
  C.D2x = fe_of_field(D2.inf ? (u128)0 : D2.x); C.D2y = fe_of_field(D2.inf ? (u128)0 : D2.y);
  C.d2inf = D2.inf ? 1u : 0u;
  C.delta = fe_of(c->delta);
#ifdef W109_R116
  C.n0 = (u32)c->fp.n0 & W109_M29;        /* -p^-1 mod 2^29 */
#else
  C.n0 = (u32)c->fp.n0;                   /* -p^-1 mod 2^32 */
#endif
  C.ntriples = (u32)((bits + 2) / 3);
  C.T = T; C.W = W; C.iters = iters; C.cap = cap;
  C.dpm_lo = (u32)mask; C.dpm_hi = (u32)(mask >> 32);
  C.lim_lo = (u32)lim; C.lim_hi = (u32)(lim >> 32);
  C.jmax = W109_JMAX;
  return C;
}

template <typename Tp> static Tp *dmalloc(size_t count) {
  void *p = NULL;
  CK(cudaMalloc(&p, (count ? count : 1) * sizeof(Tp)));
  return (Tp *)p;
}

struct Gpu {
  u32 T, W, NW, iters, capAlloc, blk;
  u32 *dS, *dP, *dMXY, *dMC, *dO;
  Ctl *dCtl;
  u32 *hS, *hO;
  DevConst C;
  u32 node, flags;
  unsigned dpb;
  int no_a;
  int ws;
  int ws_attr_done;
};

#ifdef W109_R116
static int ws_is_eccp109(const fe &p) {
  return p.l0 == 0x0d9fb599u && p.l1 == 0x1ada90f3u && p.l2 == 0x1e4ace02u && p.l3 == 0x0037aaf2u;
}
static int ws_is_secp112r1(const fe &p) {
  return p.l0 == 0x1ead208bu && p.l1 == 0x133403b5u && p.l2 == 0x0fd8b8d7u && p.l3 == 0x01b6f855u;
}
#endif
static void validate_ws_early(const w109_ctx *c, int ws, int no_a, unsigned dpb, u32 T, u32 W) {
  if (!ws) return;
#ifndef W109_R116
  (void)c; (void)no_a; (void)dpb; (void)T; (void)W;
  fprintf(stderr, "rho109: --ws / PRE_WS=1 requires a -DW109_R116 build\n");
  exit(2);
#else
  if (!no_a) { fprintf(stderr, "rho109: --ws / PRE_WS=1 requires --no-a\n"); exit(2); }
  if (dpb < 16u) { fprintf(stderr, "rho109: --ws / PRE_WS=1 requires dpb >= 16\n"); exit(2); }
  if (W != 2u * WS109_B_BANK || (T % WS109_WALK_T) != 0u) {
    fprintf(stderr, "rho109: --ws / PRE_WS=1 requires PRE_W=%u and PRE_T a multiple of %u (got T=%u W=%u)\n",
            2u * WS109_B_BANK, WS109_WALK_T, T, W);
    exit(2);
  }
  const fe fp = fe_of_field(c->p);
  const int ok109 = ws_is_eccp109(fp);
#ifdef W109_FINV_OLD
  const int ok112 = 0;
#else
  const int ok112 = ws_is_secp112r1(fp);
#endif
  if (!ok109 && !ok112) {
    fprintf(stderr, "rho109: --ws supports eccp109%s only (got %s)\n",
#ifdef W109_FINV_OLD
            "",
#else
            " and secp112r1",
#endif
            c->name);
    exit(2);
  }
#endif
}

static void gpu_open(int dev) {
  cudaError_t e = cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
  if (e != cudaSuccess) (void)cudaGetLastError();
  CK(cudaSetDevice(dev));
  cudaDeviceProp pr;
  CK(cudaGetDeviceProperties(&pr, dev));
  g_sms = pr.multiProcessorCount;
  fprintf(stderr, "rho109: device %d: %s, %d SMs, %.1f GB\n", dev, pr.name, pr.multiProcessorCount,
          (double)pr.totalGlobalMem / 1073741824.0);
}
static void gpu_alloc(Gpu *g, const w109_ctx *c, u32 T, u32 W, u32 iters, u32 cap, unsigned dpb,
                      u32 node, u32 flags) {
  memset(g, 0, sizeof *g);
  g->T = T; g->W = W; g->NW = T * W; g->iters = iters; g->capAlloc = cap ? cap : 1;
#ifdef W109_R116
  g->blk = env_u32("PRE_BLK", 256);
#else
  g->blk = env_u32("PRE_BLK", 64);
#endif
  if (g->blk == 0 || g->blk > 1024) { fprintf(stderr, "rho109: PRE_BLK must be 1..1024\n"); exit(2); }
  g->node = node; g->flags = flags; g->dpb = dpb;
  g->dS = dmalloc<u32>((size_t)g->NW * NCOL);
  g->dP = dmalloc<u32>((size_t)g->NW * NPRE);
  g->dMXY = dmalloc<u32>((size_t)W109_NSTEPS * 8);     /* global memory: r * 32 B */
  g->dMC = dmalloc<u32>((size_t)W109_NSTEPS * 4);      /* global memory: r * 16 B */
  g->dO = dmalloc<u32>((size_t)g->capAlloc * REC_WORDS);
  g->dCtl = dmalloc<Ctl>(1);
  g->hS = (u32 *)malloc((size_t)g->NW * NCOL * 4);
  g->hO = (u32 *)malloc((size_t)g->capAlloc * REC_WORDS * 4);
  if (!g->hS || !g->hO) { fprintf(stderr, "rho109: out of host memory\n"); exit(1); }
  std::vector<u32> mxy((size_t)W109_NSTEPS * 8), mc((size_t)W109_NSTEPS * 4);
  for (u32 k = 0; k < W109_NSTEPS; k++) {
    to_fe(c->Mx[k], &mxy[(size_t)k * 8]); to_fe(c->My[k], &mxy[(size_t)k * 8 + 4]);
    to4(c->Mc[k], &mc[(size_t)k * 4]);
  }
  CK(cudaMemcpy(g->dMXY, mxy.data(), mxy.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(g->dMC, mc.data(), mc.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemset(g->dP, 0, (size_t)g->NW * NPRE * 4));
  g->C = make_const(c, dpb, T, W, iters, g->capAlloc);
  sync_dC(g->C);
}
static void gpu_free(Gpu *g) {
  CK(cudaFree(g->dS)); CK(cudaFree(g->dP)); CK(cudaFree(g->dMXY)); CK(cudaFree(g->dMC));
  CK(cudaFree(g->dO)); CK(cudaFree(g->dCtl));
  free(g->hS); free(g->hO);
  memset(g, 0, sizeof *g);
}
static void gpu_upload_state(Gpu *g) {
  CK(cudaMemcpy(g->dS, g->hS, (size_t)g->NW * NCOL * 4, cudaMemcpyHostToDevice));
}
static void gpu_download_state(Gpu *g) {
  CK(cudaMemcpy(g->hS, g->dS, (size_t)g->NW * NCOL * 4, cudaMemcpyDeviceToHost));
}
/* one launch; returns the number of records now in g->hO */
static u32 gpu_run(Gpu *g, Ctl *h) {
  CK(cudaMemset(g->dCtl, 0, sizeof(Ctl)));
  sync_dC(g->C);
  const u32 grid = (g->T + g->blk - 1) / g->blk;
#ifdef W109_R116
  bool used_fast = false;
  const bool is_eccp109 = ws_is_eccp109(g->C.p) != 0;
  const bool is_secp112r1 = ws_is_secp112r1(g->C.p) != 0;
  if (g->ws) {
    if (!g->no_a) { fprintf(stderr, "rho109: --ws requires --no-a\n"); exit(2); }
    if (g->dpb < 16u) { fprintf(stderr, "rho109: --ws requires dpb >= 16\n"); exit(2); }
    if (g->W != 2u * WS109_B_BANK || (g->T % WS109_WALK_T) != 0u) {
      fprintf(stderr, "rho109: --ws requires PRE_W=%u and PRE_T a multiple of %u (got T=%u W=%u)\n",
              2u * WS109_B_BANK, WS109_WALK_T, g->T, g->W);
      exit(2);
    }
    const u32 ws_grid = g->T / WS109_WALK_T;
#ifndef W109_FINV_OLD
    if (is_secp112r1) {
      if (!g->ws_attr_done) {
        CK(cudaFuncSetAttribute(k_pwalk_ws_noa_109<true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                (int)WS109_SMEM_BYTES));
        g->ws_attr_done = 1;
      }
      k_pwalk_ws_noa_109<true><<<ws_grid, WS109_THREADS, WS109_SMEM_BYTES>>>(
          g->dS, (uint16_t *)g->dP, g->dMXY, g->dCtl, g->dO);
    } else
#endif
    if (is_eccp109) {
      if (!g->ws_attr_done) {
        CK(cudaFuncSetAttribute(k_pwalk_ws_noa_109<false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                (int)WS109_SMEM_BYTES));
        g->ws_attr_done = 1;
      }
      k_pwalk_ws_noa_109<false><<<ws_grid, WS109_THREADS, WS109_SMEM_BYTES>>>(
          g->dS, (uint16_t *)g->dP, g->dMXY, g->dCtl, g->dO);
    } else {
      fprintf(stderr, "rho109: --ws does not support this curve/build\n");
      exit(2);
    }
    used_fast = true;
#ifndef W109_FINV_OLD
  } else if (is_secp112r1 && g->no_a && g->dpb >= 16u && g->blk == 256u && g->W == 6u && (g->T % 256u) == 0u) {
    k_pwalk_coop_noa_109<256, 6, 3, 1, true><<<grid, 256>>>(g->dS, g->dMXY, g->dCtl, g->dO);
    used_fast = true;
  } else if (is_secp112r1 && g->no_a && g->dpb >= 16u && g->blk == 256u && g->W == 5u && (g->T % 256u) == 0u) {
    k_pwalk_coop_noa_109<256, 5, 4, 1, true><<<grid, 256>>>(g->dS, g->dMXY, g->dCtl, g->dO);
    used_fast = true;
  } else if (is_secp112r1 && g->no_a && g->dpb >= 16u && g->blk == 256u && g->W == 4u && (g->T % 256u) == 0u) {
    k_pwalk_coop_noa_109<256, 4, 4, 1, true><<<grid, 256>>>(g->dS, g->dMXY, g->dCtl, g->dO);
    used_fast = true;
  } else if (is_secp112r1 && g->no_a && g->dpb >= 16u && g->blk == 128u && g->W == 6u && (g->T % 128u) == 0u) {
    k_pwalk_coop_noa_109<128, 6, 4, 6, true><<<grid, 128>>>(g->dS, g->dMXY, g->dCtl, g->dO);
    used_fast = true;
#endif
  } else if (is_eccp109 && g->no_a && g->dpb >= 16u && g->blk == 256u && g->W == 6u && (g->T % 256u) == 0u) {
    k_pwalk_coop_noa_109<256, 6, 3, 1><<<grid, 256>>>(g->dS, g->dMXY, g->dCtl, g->dO);
    used_fast = true;
  } else if (is_eccp109 && g->no_a && g->dpb >= 16u && g->blk == 256u && g->W == 5u && (g->T % 256u) == 0u) {
    k_pwalk_coop_noa_109<256, 5, 4, 1><<<grid, 256>>>(g->dS, g->dMXY, g->dCtl, g->dO);
    used_fast = true;
  } else if (is_eccp109 && g->no_a && g->dpb >= 16u && g->blk == 256u && g->W == 4u && (g->T % 256u) == 0u) {
    k_pwalk_coop_noa_109<256, 4, 4, 1><<<grid, 256>>>(g->dS, g->dMXY, g->dCtl, g->dO);
    used_fast = true;
  } else if (is_eccp109 && g->no_a && g->dpb >= 16u && g->blk == 128u && g->W == 6u && (g->T % 128u) == 0u) {
    k_pwalk_coop_noa_109<128, 6, 4, 6><<<grid, 128>>>(g->dS, g->dMXY, g->dCtl, g->dO);
    used_fast = true;
  } else if (is_eccp109 && g->dpb >= 16u && g->blk == 256u && g->W == 6u && (g->T % 256u) == 0u) {
    k_pwalk_coop_109<256, 6, 3, 1><<<grid, 256>>>(g->dS, g->dMXY, g->dMC, g->dCtl, g->dO);
    used_fast = true;
  } else if (is_eccp109 && g->dpb >= 16u && g->blk == 256u && g->W == 5u && (g->T % 256u) == 0u) {
    k_pwalk_coop_109<256, 5, 4, 1><<<grid, 256>>>(g->dS, g->dMXY, g->dMC, g->dCtl, g->dO);
    used_fast = true;
  } else if (is_eccp109 && g->dpb >= 16u && g->blk == 256u && g->W == 4u && (g->T % 256u) == 0u) {
    k_pwalk_coop_109<256, 4, 4, 1><<<grid, 256>>>(g->dS, g->dMXY, g->dMC, g->dCtl, g->dO);
    used_fast = true;
  } else if (is_eccp109 && g->dpb >= 16u && g->blk == 128u && g->W == 6u && (g->T % 128u) == 0u) {
    k_pwalk_coop_109<128, 6, 4, 6><<<grid, 128>>>(g->dS, g->dMXY, g->dMC, g->dCtl, g->dO);
    used_fast = true;
  } else if (is_eccp109 && g->dpb >= 16u && g->W == 16u && (size_t)g->W * g->blk * 16u <= 98304u) {
    const size_t smem_bytes = (size_t)g->W * g->blk * 16u;
    CK(cudaFuncSetAttribute(k_pwalk_fast_109<16>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes));
    k_pwalk_fast_109<16><<<grid, g->blk, smem_bytes>>>(g->dS, g->dMXY, g->dMC, g->dCtl, g->dO);
    used_fast = true;
  } else if (is_eccp109 && g->dpb >= 16u && g->W == 20u && (size_t)g->W * g->blk * 16u <= 98304u) {
    const size_t smem_bytes = (size_t)g->W * g->blk * 16u;
    CK(cudaFuncSetAttribute(k_pwalk_fast_109<20>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes));
    k_pwalk_fast_109<20><<<grid, g->blk, smem_bytes>>>(g->dS, g->dMXY, g->dMC, g->dCtl, g->dO);
    used_fast = true;
  } else if (is_eccp109 && g->dpb >= 16u && g->W == 24u && (size_t)g->W * g->blk * 16u <= 98304u) {
    const size_t smem_bytes = (size_t)g->W * g->blk * 16u;
    CK(cudaFuncSetAttribute(k_pwalk_fast_109<24>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes));
    k_pwalk_fast_109<24><<<grid, g->blk, smem_bytes>>>(g->dS, g->dMXY, g->dMC, g->dCtl, g->dO);
    used_fast = true;
  } else
#endif
#ifdef W109_SMEM_PRE
  {
    const size_t smem_bytes = (size_t)g->W * g->blk * 18u;
    CK(cudaFuncSetAttribute(k_pwalk, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes));
    k_pwalk<<<grid, g->blk, smem_bytes>>>(g->dS, g->dP, g->dMXY, g->dMC, g->dCtl, g->dO);
  }
#else
  k_pwalk<<<grid, g->blk>>>(g->dS, g->dP, g->dMXY, g->dMC, g->dCtl, g->dO);
#endif
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  CK(cudaMemcpy(h, g->dCtl, sizeof(Ctl), cudaMemcpyDeviceToHost));
#ifdef W109_R116
  if (used_fast && (h->rst || h->cyc || h->mxl)) {
    k_restart_parked<<<(g->NW + 127u) / 128u, 128u>>>(g->dS, g->NW);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
  }
#endif
  const u32 n = h->cnt < g->C.cap ? h->cnt : g->C.cap;
  if (n) CK(cudaMemcpy(g->hO, g->dO, (size_t)n * REC_WORDS * 4, cudaMemcpyDeviceToHost));
  return n;
}
static u32 gpu_live(Gpu *g, u32 *pending) {
  u32 *col = g->hS + (size_t)C_OFF * g->NW;
  u32 live = 0, pend = 0;
  CK(cudaMemcpy(col, g->dS + (size_t)C_OFF * g->NW, (size_t)g->NW * 4, cudaMemcpyDeviceToHost));
  for (u32 w = 0; w < g->NW; w++) {
    if (col[w] != OFF_DEAD) live++;
    if (col[w] == OFF_PEND) pend++;
  }
  if (pending) *pending = pend;
  return live;
}
static struct dprec dev_rec(const Gpu *g, const u32 *o, u32 *w_out, u32 *j_out) {
  const u128 x = from4(o);
  u128 a = from4(o + 4);
  const int neg = (int)(a >> 127);
  a &= ~BIT127;
  if (w_out) *w_out = o[8];
  if (j_out) *j_out = o[9];
  return w109_dprec_make(x, g->dpb, W109_ID_ENC(g->node, o[8], o[9], g->flags), a, neg);
}
static u32 pick_cap(u32 NW, u32 iters, unsigned dpb) {
  const u64 total = (u64)NW * iters;
  u64 cap = 8 * (total >> dpb) + 65536;
  if (cap > ((u64)1 << 22)) cap = (u64)1 << 22;
  if (cap > total) cap = total;
  return (u32)cap;
}

/* ------------------------ walker <-> SoA ------------------------------ */
static void pack_walker(u32 *hS, u32 NW, u32 w, const w109_walker *wk) {
  put_fcol(hS, NW, w, C_X, wk->x);
  put_fcol(hS, NW, w, C_Y, wk->y);
  put_col(hS, NW, w, C_A, wk->a | (wk->neg ? BIT127 : (u128)0));
  put_fcol(hS, NW, w, C_SX, wk->sx);
  put_fcol(hS, NW, w, C_SY, wk->sy);
  put_col(hS, NW, w, C_SA, wk->sa);
  hS[(size_t)C_OFF * NW + w] = wk->alive ? wk->off : OFF_DEAD;
  hS[(size_t)C_LLO * NW + w] = (u32)wk->len;
  hS[(size_t)C_LHI * NW + w] = (u32)(wk->len >> 32);
  hS[(size_t)C_JF * NW + w] = (wk->j & 0xFFFFu) | (wk->sinf ? 0x10000u : 0u);
  hS[(size_t)C_CYC * NW + w] = wk->cyc;
}
/* 0 = device state equals the host walker */
static int cmp_walker(const u32 *hS, u32 NW, u32 w, const w109_walker *wk) {
  const u32 off = hS[(size_t)C_OFF * NW + w];
  const int alive = off != OFF_DEAD;
  if (alive != (wk->alive != 0)) return 1;
  if (!alive) return 0;
  if (off == OFF_PEND) return 2;
  u128 a = get_col(hS, NW, w, C_A);
  const int neg = (int)(a >> 127);
  a &= ~BIT127;
  const u64 len = (u64)hS[(size_t)C_LLO * NW + w] | ((u64)hS[(size_t)C_LHI * NW + w] << 32);
  const u32 jf = hS[(size_t)C_JF * NW + w];
  if (get_fcol(hS, NW, w, C_X) != wk->x) return 3;
  if (get_fcol(hS, NW, w, C_Y) != wk->y) return 4;
  if (a != wk->a) return 5;
  if (neg != (wk->neg & 1)) return 6;
  if (get_col(hS, NW, w, C_SA) != wk->sa) return 9;
  if (off != wk->off) return 10;
  if (len != wk->len) return 11;
  if ((jf & 0xFFFFu) != wk->j) return 12;
  if (((jf >> 16) & 1u) != (u32)(wk->sinf ? 1 : 0)) return 13;
  if (hS[(size_t)C_CYC * NW + w] != wk->cyc) return 14;
  if (!wk->sinf) {
    if (get_fcol(hS, NW, w, C_SX) != wk->sx) return 7;
    if (get_fcol(hS, NW, w, C_SY) != wk->sy) return 8;
  }
  return 0;
}

/* --------------------- start points (host pthreads) ------------------- */
struct InitShared {
  const w109_ctx *c; const w109_pt *Q; u64 seed; u32 node, flags, NW; u32 *hS;
  std::atomic<u32> next; std::atomic<u32> dead;
};
static void *init_worker(void *vp) {
  InitShared *sh = (InitShared *)vp;
  const u32 CH = 512;
  for (;;) {
    const u32 lo = sh->next.fetch_add(CH);
    if (lo >= sh->NW) break;
    const u32 hi = (sh->NW - lo < CH) ? sh->NW : lo + CH;
    for (u32 w = lo; w < hi; w++) {
      w109_walker wk;
      w109_walker_init(sh->c, sh->Q, sh->seed, sh->node, w, sh->flags, &wk);
      if (!wk.alive) sh->dead.fetch_add(1);
      pack_walker(sh->hS, sh->NW, w, &wk);
    }
  }
  return NULL;
}
static void init_walkers(Gpu *g, const w109_ctx *c, const w109_pt *Q, u64 seed) {
  InitShared sh;
  sh.c = c; sh.Q = Q; sh.seed = seed; sh.node = g->node; sh.flags = g->flags; sh.NW = g->NW; sh.hS = g->hS;
  sh.next.store(0); sh.dead.store(0);
  const u32 nt = host_threads();
  const double t0 = now_s();
  std::vector<pthread_t> th(nt);
  u32 started = 0;
  for (u32 i = 0; i < nt; i++) {
    if (pthread_create(&th[started], NULL, init_worker, &sh) != 0) break;
    started++;
  }
  if (started == 0) init_worker(&sh);
  for (u32 i = 0; i < started; i++) pthread_join(th[i], NULL);
  gpu_upload_state(g);
  fprintf(stderr, "rho109: %u start points in %.2fs on %u threads (%u dead at init)\n", g->NW,
          now_s() - t0, started ? started : 1, sh.dead.load());
}

static void setup_run(Gpu *g, const w109_ctx *c, const w109_pt *Q, u64 seed, u32 node, u32 flags,
                      unsigned dpb, int no_a = 0, int ws_req = 0) {
  const int ws = ws_req || env_u32("PRE_WS", 0) != 0;
  u32 T, W, it;
  get_geometry(&T, &W, &it, ws);
  validate_ws_early(c, ws, no_a, dpb, T, W);
  gpu_alloc(g, c, T, W, it, pick_cap(T * W, it, dpb), dpb, node, flags);
  g->no_a = no_a;
  g->ws = ws;
#ifdef W109_R116
  const u32 grid = ws ? (T / WS109_WALK_T) : ((T + g->blk - 1) / g->blk);
  const u32 blk_disp = ws ? WS109_THREADS : g->blk;
#else
  const u32 grid = (T + g->blk - 1) / g->blk;
  const u32 blk_disp = g->blk;
#endif
  fprintf(stderr,
          "rho109: curve=%s node=%u epoch=%u T=%u W=%u iters=%u (NW=%u, %u blocks x %u threads) dpb=%u cap=%u "
          "seed=0x%llx r=%u (step table %u KB)%s%s\n",
          c->name, node, W109_FLAGS_EPOCH(flags), T, W, it, g->NW, grid, blk_disp, dpb, g->capAlloc,
          (unsigned long long)seed, W109_NSTEPS, W109_NSTEPS * 48u / 1024u,
          (flags & W109_FLAG_TABLE) ? " TABLE-MODE" : "",
          ws ? " WS-15+1" : "");
  if (g_sms > 0 && grid * blk_disp < 256u * (u32)g_sms)
    fprintf(stderr, "rho109: WARNING: only %u blocks x %u threads for %d SMs -- the GPU is under-occupied\n",
            grid, blk_disp, g_sms);
  init_walkers(g, c, Q, seed);
}

/* ------------------------ production / bench loop --------------------- */
#define RATE_MIN_RECORDS 20000ull     /* 1/sqrt(N) = 0.7%: 3% is > 4 sigma */
#define RATE_TOLERANCE 0.03

static int run_loop(Gpu *g, FILE *f, double max_seconds, double stats_period, const char *tag, int check_rate,
                    const dpbf_t *bf = NULL) {
  std::vector<uint8_t> enc;
  u64 steps = 0, dps = 0, rst = 0, def = 0, rej = 0, cyc = 0, mxl = 0, launches = 0, fhits = 0;
  u64 steps_l = 0, dps_l = 0;
  const double t0 = now_s(), dpw = ldexp(1.0, (int)g->dpb);
  double tl = t0;
  int rc = 0;
  u32 live = g->NW, pend = 0;
  for (;;) {
    if (g_sig) break;
    if (max_seconds > 0 && now_s() - t0 >= max_seconds) break;
    Ctl h;
    const u32 n = gpu_run(g, &h);
    launches++;
    steps += h.acc; rst += h.rst; def += h.def; rej += h.rej; cyc += h.cyc; mxl += h.mxl;
    if (n && f) {
      if (g->no_a) {
        u32 batch_hits = 0;
        enc.resize((size_t)n * W109_DPREC16_SIZE);
        for (u32 i = 0; i < n; i++) {
          const struct dprec r = dev_rec(g, g->hO + (size_t)i * REC_WORDS, NULL, NULL);
          const struct dprec16 r16 = { r.key, r.id };
          w109_dprec16_encode(&r16, &enc[(size_t)i * W109_DPREC16_SIZE]);
          if (bf && dpbf_contains(bf, r.key)) {
            fhits++; batch_hits++;
            fprintf(stdout, "FILTER_HIT node=%u key=%016llx id=%016llx\n",
                    g->node, (unsigned long long)r.key, (unsigned long long)r.id);
          }
        }
        if (batch_hits) fflush(stdout);
        if (fwrite(enc.data(), W109_DPREC16_SIZE, n, f) != n) { perror("rho109: write"); rc = 1; break; }
      } else {
        u32 batch_hits = 0;
        enc.resize((size_t)n * W109_DPREC_SIZE);
        for (u32 i = 0; i < n; i++) {
          const struct dprec r = dev_rec(g, g->hO + (size_t)i * REC_WORDS, NULL, NULL);
          w109_dprec_encode(&r, &enc[(size_t)i * W109_DPREC_SIZE]);
          if (bf && dpbf_contains(bf, r.key)) {
            fhits++; batch_hits++;
            fprintf(stdout, "FILTER_HIT node=%u key=%016llx id=%016llx a_lo=%016llx a_hi_s=%016llx\n",
                    g->node, (unsigned long long)r.key, (unsigned long long)r.id,
                    (unsigned long long)r.a_lo, (unsigned long long)r.a_hi_s);
          }
        }
        if (batch_hits) fflush(stdout);
        if (fwrite(enc.data(), W109_DPREC_SIZE, n, f) != n) { perror("rho109: write"); rc = 1; break; }
      }
    }
    dps += n;
    if (f && fflush(f) != 0) { perror("rho109: flush"); rc = 1; break; }
    const double t = now_s();
    if (t - tl >= stats_period) {
      const double dt = t - tl, el = t - t0;
      live = gpu_live(g, &pend);
      fprintf(stderr,
              "[%s node=%u] t=%.0fs steps=%.4e (%.3f G/s now, %.3f G/s avg) dps=%llu (%.1f/s now, %.1f/s avg) "
              "dp-implied=%.3f G/s now, %.3f G/s avg (ratio %.4f)  live=%u/%u pending=%u restarts=%llu "
              "cycle-abandons=%llu maxlen-abandons=%llu deferred=%llu\n",
              tag, g->node, el, (double)steps, (double)(steps - steps_l) / dt / 1e9, (double)steps / el / 1e9,
              (unsigned long long)dps, (double)(dps - dps_l) / dt, (double)dps / el,
              (double)(dps - dps_l) / dt * dpw / 1e9, (double)dps / el * dpw / 1e9,
              steps ? (double)dps * dpw / (double)steps : 0.0, live, g->NW, pend,
              (unsigned long long)rst, (unsigned long long)cyc, (unsigned long long)mxl, (unsigned long long)def);
      steps_l = steps; dps_l = dps; tl = t;
      if (live == 0) { fprintf(stderr, "rho109: all walkers exhausted (j overflow)\n"); break; }
    }
  }
  {
    const double el = now_s() - t0;
    const double att = (double)launches * (double)g->NW * (double)g->iters;
    const double ratio = steps ? (double)dps * dpw / (double)steps : 0.0;
    fprintf(stderr,
            "%s: done t=%.2fs accepted=%.4e (%.3f G steps/s) attempts=%.3f G/s rejects=%llu dps=%llu (%.1f/s) "
            "dp-implied=%.3f G steps/s (ratio %.4f) restarts=%llu cycle-abandons=%llu maxlen-abandons=%llu "
            "deferred=%llu filter-hits=%llu\n",
            tag, el, (double)steps, el > 0 ? (double)steps / el / 1e9 : 0.0, el > 0 ? att / el / 1e9 : 0.0,
            (unsigned long long)rej, (unsigned long long)dps, el > 0 ? (double)dps / el : 0.0,
            el > 0 ? (double)dps / el * dpw / 1e9 : 0.0, ratio, (unsigned long long)rst,
            (unsigned long long)cyc, (unsigned long long)mxl, (unsigned long long)def,
            (unsigned long long)fhits);
    if (check_rate && rc == 0) {
      if (dps < RATE_MIN_RECORDS)
        fprintf(stderr, "%s: rate check INCONCLUSIVE (%llu records < %llu); run longer or lower --dpb\n", tag,
                (unsigned long long)dps, RATE_MIN_RECORDS);
      else if (fabs(ratio - 1.0) > RATE_TOLERANCE) {
        fprintf(stderr, "%s: RATE CHECK FAILED: dp-implied/step ratio %.4f is outside 1 +- %.2f\n", tag, ratio,
                RATE_TOLERANCE);
        rc = 3;
      } else
        fprintf(stderr, "%s: rate check ok (ratio %.4f)\n", tag, ratio);
    }
  }
  return rc;
}

/* ============================ fieldtest =============================== */
#define FT_DPB 4u

static int ft_ops(const w109_ctx *c, const DevConst &C, int n) {
  if (n < 256) n = 256;
  std::vector<u32> in((size_t)n * FT_IN), out((size_t)n * FT_OUT);
  std::vector<u128> va(n), vb(n), vsa(n), vsb(n);
  u64 st = 0x109F1E1D7E57ULL;
  const u128 p = c->p, nn = c->n;
  const u128 ep[8] = {0, 1, 2, p - 1, p - 2, (p - 1) / 2, (p + 1) / 2, c->fp.one};
  const u128 en[8] = {0, 1, 2, nn - 1, nn - 2, (nn - 1) / 2, (nn + 1) / 2, 3};
  for (int i = 0; i < n; i++) {
    if (i < 64) { va[i] = ep[i & 7]; vb[i] = ep[(i >> 3) & 7]; vsa[i] = en[i & 7]; vsb[i] = en[(i >> 3) & 7]; }
    else { va[i] = rnd128(&st) % p; vb[i] = rnd128(&st) % p; vsa[i] = rnd128(&st) % nn; vsb[i] = rnd128(&st) % nn; }
    if (i >= 64 && (i & 63) == 7) vb[i] = va[i];
  }
  /* Montgomery final-subtraction vectors (both operand orders) at items 64.. */
  u128 fa[32], fb[32];
  u64 fst = 0xF17A15B109ULL;
  const size_t nfs = w109_finalsub_vectors(&c->fp, &fst, fa, fb, 32, (u64)1 << 27);
  for (size_t q = 0; q < nfs; q++) {
    va[64 + 2 * q] = fa[q]; vb[64 + 2 * q] = fb[q];
    va[65 + 2 * q] = fb[q]; vb[65 + 2 * q] = fa[q];
  }
  for (int i = 0; i < n; i++) {
    to_fe(va[i], &in[(size_t)i * FT_IN]); to_fe(vb[i], &in[(size_t)i * FT_IN + 4]);
    to4(vsa[i], &in[(size_t)i * FT_IN + 8]); to4(vsb[i], &in[(size_t)i * FT_IN + 12]);
  }
  u32 *din = dmalloc<u32>(in.size()), *dout = dmalloc<u32>(out.size());
  CK(cudaMemcpy(din, in.data(), in.size() * 4, cudaMemcpyHostToDevice));
  sync_dC(C);
  k_ftest<<<(n + 255) / 256, 256>>>(din, dout, n);
  CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
  CK(cudaMemcpy(out.data(), dout, out.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaFree(din)); CK(cudaFree(dout));
  static const char *names[FT_NFE + 4] = {"mont-mul", "add", "sub", "inv", "lazy-mul-chain", "scalar-add",
                                          "scalar-neg", "neg", "canon-y", "canon-a", "sqr", "sqr-lazy-input",
                                          "mul-lazy-inputs", "mul-as-sqr", "branchk", "canon-flag", "dp-test",
                                          "equality"};
  long bad[FT_NFE + 4];
  memset(bad, 0, sizeof bad);
  for (int i = 0; i < n; i++) {
    const u32 *o = &out[(size_t)i * FT_OUT];
    const u128 a = va[i], b = vb[i], sa = vsa[i], sb = vsb[i];
    u128 y = b, s = sa;
    int neg = 0;
    w109_canon(c, &y, &s, &neg);
    const u128 aa = w109_fmul(c, a, a), ab = w109_fmul(c, a, b);
    const u128 ex[FT_NFE] = {ab, w109_fadd(c, a, b), w109_fsub(c, a, b), w109_finv(c, a),
                             w109_fmul(c, ab, w109_fmul(c, b, b)), w109_sc_add(c, sa, sb),
                             w109_sc_neg(c, sa), w109_fneg(c, a), y, s, aa, aa, ab, aa};
    for (int j = 0; j < FT_NFE; j++) if (from4(o + 4 * j) != ex[j]) bad[j]++;
    if (o[FT_NFE * 4] != w109_branchk(a)) bad[FT_NFE]++;
    if (o[FT_NFE * 4 + 1] != (u32)neg) bad[FT_NFE + 1]++;
    if (o[FT_NFE * 4 + 2] != (u32)w109_is_dp(a, FT_DPB)) bad[FT_NFE + 2]++;
    if (o[FT_NFE * 4 + 3] != (u32)(a == b)) bad[FT_NFE + 3]++;
  }
  long tot = 0;
  for (int j = 0; j < FT_NFE + 4; j++) {
    if (bad[j]) fprintf(stderr, "fieldtest:   %-16s %ld mismatches\n", names[j], bad[j]);
    tot += bad[j];
  }
  int fail = tot != 0;
  if ((c->p >> 100) != 0 && nfs == 0) {
    fprintf(stderr, "fieldtest:   no final-subtraction vectors found for a %s-size prime (generator broken?)\n",
            ">=101-bit");
    fail = 1;
  }
  printf("fieldtest[ops]: %d items x %d ops (incl. %zu x2 forced final-subtraction products; dedicated squaring "
         "vs generic product%s), %ld mismatches\n", n, FT_NFE + 4, nfs,
#ifdef W109_NO_SQR
         "; inversion built with W109_NO_SQR",
#else
         "",
#endif
         tot);
  return fail;
}

static int ft_ec(const w109_ctx *c, const DevConst &C, int m) {
  std::vector<u32> in((size_t)m * 16), out((size_t)m * 8);
  std::vector<w109_pt> ex(m);
  u64 st = 0xEC0109ADDULL;
  const w109_pt G = w109_G(c);
  for (int i = 0; i < m; i++) {
    w109_pt A, B;
    do {
      A = w109_ec_mul(c, rnd_scalar(c, &st), G);
      B = w109_ec_mul(c, rnd_scalar(c, &st), G);
    } while (A.inf || B.inf || A.x == B.x);
    ex[i] = w109_ec_add(c, A, B);
    to_fe(A.x, &in[(size_t)i * 16]); to_fe(A.y, &in[(size_t)i * 16 + 4]);
    to_fe(B.x, &in[(size_t)i * 16 + 8]); to_fe(B.y, &in[(size_t)i * 16 + 12]);
  }
  u32 *din = dmalloc<u32>(in.size()), *dout = dmalloc<u32>(out.size());
  CK(cudaMemcpy(din, in.data(), in.size() * 4, cudaMemcpyHostToDevice));
  sync_dC(C);
  k_ectest<<<(m + 255) / 256, 256>>>(din, dout, m);
  CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
  CK(cudaMemcpy(out.data(), dout, out.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaFree(din)); CK(cudaFree(dout));
  long bad = 0;
  for (int i = 0; i < m; i++)
    if (from4(&out[(size_t)i * 8]) != ex[i].x || from4(&out[(size_t)i * 8 + 4]) != ex[i].y) bad++;
  printf("fieldtest[ec-add]: %d additions, %ld mismatches\n", m, bad);
  return bad != 0;
}

static int ft_step(const w109_ctx *c, const DevConst &C, const u32 *dMXY, const u32 *dMC, int m) {
  std::vector<u32> in((size_t)m * 16, 0u), out((size_t)m * 16);
  std::vector<u128> vx(m), vy(m), va(m);
  std::vector<int> vneg(m);
  std::vector<u32> voff(m);
  u64 st = 0x57E9109ULL;
  const w109_pt G = w109_G(c);
  for (int i = 0; i < m; i++) {
    u128 x, y, a;
    int neg = 0;
    u32 off = 0;
    if ((i & 63) == 5) {                       /* crafted degenerate: X = +-M_k, k hit via off */
      const u32 k = (u32)(w109_sm64(&st) & W109_STEPMASK);
      x = c->Mx[k]; y = c->My[k]; a = c->Mc[k];
      w109_canon(c, &y, &a, &neg);
      off = (k - w109_branchk(x)) & W109_STEPMASK;
    } else {
      w109_pt Pt;
      do { a = rnd_scalar(c, &st); Pt = w109_ec_mul(c, a, G); } while (Pt.inf);
      x = Pt.x; y = Pt.y;
      w109_canon(c, &y, &a, &neg);
      if ((i & 3) == 1) off = (u32)(w109_sm64(&st) & W109_STEPMASK);
    }
    vx[i] = x; vy[i] = y; va[i] = a; vneg[i] = neg; voff[i] = off;
    to_fe(x, &in[(size_t)i * 16]); to_fe(y, &in[(size_t)i * 16 + 4]);
    to4(a | (neg ? BIT127 : (u128)0), &in[(size_t)i * 16 + 8]);
    in[(size_t)i * 16 + 12] = off;
  }
  u32 *din = dmalloc<u32>(in.size()), *dout = dmalloc<u32>(out.size());
  CK(cudaMemcpy(din, in.data(), in.size() * 4, cudaMemcpyHostToDevice));
  sync_dC(C);
  k_steptest<<<(m + 255) / 256, 256>>>(din, dout, dMXY, dMC, m);
  CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
  CK(cudaMemcpy(out.data(), dout, out.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaFree(din)); CK(cudaFree(dout));
  long bad = 0, nacc = 0, nrej = 0, ndeg = 0;
  for (int i = 0; i < m; i++) {
    const u32 *o = &out[(size_t)i * 16];
    u128 x = vx[i], y = vy[i], a = va[i];
    int neg = vneg[i];
    const unsigned k = (w109_branchk(x) + voff[i]) & W109_STEPMASK;
    const u128 dd = w109_fsub(c, c->Mx[k], x);
    u32 code;
    if (dd == 0) { code = 3; ndeg++; }
    else if (w109_step_core(c, &x, &y, &a, &neg, k, w109_finv(c, dd))) {
      code = 1u | (w109_is_dp(x, FT_DPB) ? 4u : 0u); nacc++;
    } else { code = 0; nrej++; }
    if (o[0] != code || o[1] != k || from4(o + 4) != x || from4(o + 8) != y ||
        from4(o + 12) != (a | (neg ? BIT127 : (u128)0)))
      bad++;
  }
  printf("fieldtest[step]: %d single steps (%ld accept, %ld reject, %ld degenerate), %ld mismatches\n", m,
         nacc, nrej, ndeg, bad);
  return bad != 0;
}

/* Make the walker's next accepted step hit the short-cycle compare with a
 * matching tag (a legal state: it is what a real 12-periodic walk looks like
 * to the detector).  Host and device must both abandon the trail. */
static void preset_cycle_hit(const w109_ctx *c, w109_walker *wk, unsigned dpb) {
  w109_walker t = *wk;
  struct dprec r;
  int rc, guard = 0;
  t.len = 1;                                   /* phase 2 after the step: no check fires */
  do { rc = w109_walker_step(c, &t, dpb, &r); } while (rc == 0 && t.j == wk->j && t.alive && ++guard < 256);
  if (rc != W109_STEP_ACCEPT || t.j != wk->j) return;
  wk->len = (u64)W109_CYC_PERIOD + W109_CYC_LAG - 1u;
  wk->cyc = w109_cyc_tag(t.x);
}

/* presets that drive rare paths; all are legal states of walk109.h's walker */
static void preset_walker(const w109_ctx *c, w109_walker *wk, u32 w, int mode, unsigned dpb) {
  const u64 maxlen = w109_maxlen(dpb);
  if (!wk->alive) return;
  if (mode == 0 || mode == 2) {
    const u32 m = w & 15u;
    switch (m) {
      case 1: wk->sinf = 1; break;
      case 2: wk->sx = c->Dx; wk->sy = c->Dy; wk->sinf = 0; break;
      case 3: wk->sx = c->Dx; wk->sy = w109_fneg(c, c->Dy); wk->sinf = 0; break;
      case 4: wk->j = W109_JMAX - 1; break;
      case 5: wk->j = W109_JMAX - 2; break;
      case 6: if (mode == 0) wk->len = maxlen - (u64)((w >> 4) % 3u); break;
      case 7: if (mode == 0) wk->off = W109_NSTEPS - 2u; break;
      default: if (mode == 0 && m >= 8u) wk->off = W109_NSTEPS - 1u; break;
    }
  } else {
    switch (w & 3u) {
      case 1: wk->len = maxlen - (u64)((w >> 2) % 3u); break;
      case 2: wk->len = 0xFFFFFFFFULL - (u64)((w >> 2) % 3u); break;
      case 3: wk->len = maxlen; break;
      default:                                  /* short-cycle rule */
        switch ((w >> 2) & 3u) {
          case 1: preset_cycle_hit(c, wk, dpb); break;                           /* compare, match -> abandon */
          case 2: wk->len = (u64)W109_CYC_PERIOD - 2u; break;                    /* record, later compare (no match) */
          case 3: wk->len = (u64)W109_CYC_PERIOD + W109_CYC_LAG - 1u; break;     /* compare, no match */
          default: break;
        }
        break;
    }
  }
}

static int ft_restart(const w109_ctx *c, const w109_pt *Q) {
  const u32 NW = 4096;
  Gpu g;
  gpu_alloc(&g, c, NW, 1, 1, 16, FT_DPB, 9, 0);
  std::vector<w109_walker> wk(NW);
  for (u32 w = 0; w < NW; w++) {
    w109_walker_init(c, Q, 0x5EEDBEEFULL, 9, w, 0, &wk[w]);
    preset_walker(c, &wk[w], w, 2, FT_DPB);
    pack_walker(g.hS, NW, w, &wk[w]);
  }
  gpu_upload_state(&g);
  sync_dC(g.C);
  k_rtest<<<(NW + 63) / 64, 64>>>(g.dS, NW);
  CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
  gpu_download_state(&g);
  long bad = 0, dead = 0;
  for (u32 w = 0; w < NW; w++) {
    w109_walker_restart(c, &wk[w]);
    if (!wk[w].alive) dead++;
    const int r = cmp_walker(g.hS, NW, w, &wk[w]);
    if (r) { if (bad < 5) fprintf(stderr, "fieldtest:   restart mismatch w=%u field=%d\n", w, r); bad++; }
  }
  gpu_free(&g);
  printf("fieldtest[restart]: %u restarts (%ld deaths, degenerate S=O / S=+-D included), %ld mismatches\n", NW,
         dead, bad);
  return bad != 0;
}

static bool rec_less(const struct dprec &a, const struct dprec &b) {
  if (a.id != b.id) return a.id < b.id;
  if (a.key != b.key) return a.key < b.key;
  if (a.a_lo != b.a_lo) return a.a_lo < b.a_lo;
  return a.a_hi_s < b.a_hi_s;
}
/* real kernel vs w109_walker_step: full state (incl. the cycle tag) and record
 * multiset after every launch; cycle-abandon counts must agree too */
static int ft_kwalk(const w109_ctx *c, const w109_pt *Q, u32 T, u32 W, u32 iters, int launches, unsigned dpb,
                    int preset, int want_cycles, const char *label) {
  const u32 NW = T * W, node = 7;
  const u32 flags = W109_FLAGS(0, 3);            /* non-zero epoch: exercises the id flags */
  Gpu g;
  gpu_alloc(&g, c, T, W, iters, NW * iters, dpb, node, flags);
  std::vector<w109_walker> wk(NW);
  for (u32 w = 0; w < NW; w++) {
    w109_walker_init(c, Q, 0xABCDEF12345ULL, node, w, flags, &wk[w]);
    preset_walker(c, &wk[w], w, preset, dpb);
    pack_walker(g.hS, NW, w, &wk[w]);
  }
  gpu_upload_state(&g);
  long bad = 0;
  u64 tot_rec = 0, tot_acc = 0, tot_rst = 0, tot_cyc = 0, tot_mxl = 0;
  for (int l = 0; l < launches; l++) {
    Ctl h;
    const u32 n = gpu_run(&g, &h);
    if (h.cnt > g.C.cap) { fprintf(stderr, "fieldtest:   %s: unexpected overflow\n", label); bad++; }
    std::vector<struct dprec> dv(n), hv;
    for (u32 i = 0; i < n; i++) dv[i] = dev_rec(&g, g.hO + (size_t)i * REC_WORDS, NULL, NULL);
    u64 hacc = 0, hcyc = 0;
    for (u32 w = 0; w < NW; w++)
      for (u32 it = 0; it < iters; it++) {
        struct dprec r;
        const int rc = w109_walker_step(c, &wk[w], dpb, &r);
        if (rc >= W109_STEP_ACCEPT) hacc++;
        if (rc == W109_STEP_DP) hv.push_back(r);
        if (rc == W109_STEP_CYCLE) hcyc++;
      }
    std::sort(dv.begin(), dv.end(), rec_less);
    std::sort(hv.begin(), hv.end(), rec_less);
    if (dv.size() != hv.size()) {
      fprintf(stderr, "fieldtest:   %s launch %d: %zu device records vs %zu host\n", label, l, dv.size(), hv.size());
      bad++;
    } else {
      for (size_t i = 0; i < dv.size(); i++)
        if (memcmp(&dv[i], &hv[i], sizeof(struct dprec)) != 0) {
          if (bad < 5) fprintf(stderr, "fieldtest:   %s launch %d: record mismatch id=%016llx\n", label, l,
                               (unsigned long long)hv[i].id);
          bad++;
        }
    }
    if (hacc != h.acc) {
      fprintf(stderr, "fieldtest:   %s launch %d: accepted %llu device vs %llu host\n", label, l,
              (unsigned long long)h.acc, (unsigned long long)hacc);
      bad++;
    }
    if (hcyc != h.cyc) {
      fprintf(stderr, "fieldtest:   %s launch %d: cycle-abandons %llu device vs %llu host\n", label, l,
              (unsigned long long)h.cyc, (unsigned long long)hcyc);
      bad++;
    }
    gpu_download_state(&g);
    for (u32 w = 0; w < NW; w++) {
      const int r = cmp_walker(g.hS, NW, w, &wk[w]);
      if (r) { if (bad < 5) fprintf(stderr, "fieldtest:   %s launch %d: state mismatch w=%u field=%d\n", label, l, w, r); bad++; }
    }
    tot_rec += n; tot_acc += h.acc; tot_rst += h.rst; tot_cyc += h.cyc; tot_mxl += h.mxl;
  }
  gpu_free(&g);
  if (want_cycles && tot_cyc == 0) {
    fprintf(stderr, "fieldtest:   %s: the forced short-cycle presets produced no cycle-abandon\n", label);
    bad++;
  }
  printf("fieldtest[%s]: %u walkers x %u iterations, %llu steps, %llu records, %llu restarts, %llu cycle-abandons, "
         "%llu maxlen-abandons, %ld mismatches\n",
         label, NW, iters * (u32)launches, (unsigned long long)tot_acc, (unsigned long long)tot_rec,
         (unsigned long long)tot_rst, (unsigned long long)tot_cyc, (unsigned long long)tot_mxl, bad);
  return bad != 0;
}

static int mode_fieldtest(const char *params, int n, int dev) {
  static w109_ctx c;
  if (w109_load_params(params, &c) != 0) return 1;
  gpu_open(dev);
  if (n < 256) n = 256;
  u64 st = 0xD0D0109ULL;
  const u128 d0 = rnd_scalar(&c, &st);
  const w109_pt Q = w109_ec_mul(&c, d0, w109_G(&c));
  int fail = 0;
  Gpu g;
  gpu_alloc(&g, &c, 64, 1, 1, 16, FT_DPB, 0, 0);
  const int m = n < 8192 ? n : 8192;
  fail |= ft_ops(&c, g.C, n);
  fail |= ft_ec(&c, g.C, m);
  fail |= ft_step(&c, g.C, g.dMXY, g.dMC, m);
  gpu_free(&g);
  fail |= ft_restart(&c, &Q);
  fail |= ft_kwalk(&c, &Q, 2048, 16, 8, 4, 4, 0, 0, "kernel dpb=4");
  /* 16 step attempts per walker: enough for "record tag, compare 12 steps later" */
  fail |= ft_kwalk(&c, &Q, 512, 8, 8, 2, 33, 1, 1, "kernel dpb=33 +cycle presets");
  printf("fieldtest(%s, r=%u): %s\n", c.name, W109_NSTEPS, fail ? "BROKEN" : "ok");
  return fail ? 1 : 0;
}

/* ============================== selftest ============================== */
struct VerCtx {
  const w109_ctx *c; const w109_pt *Q; u64 seed; unsigned dpb;
  const struct dprec *recs;
  int replay, no_a;
  std::atomic<u64> bad_rel, bad_replay;
};
/* relation check always (unless no_a); full host replay when vc->replay is set */
static void ver_one(void *vp, size_t i) {
  VerCtx *v = (VerCtx *)vp;
  const struct dprec *r = &v->recs[i];
  if (!v->no_a && !w109_check_relation(v->c, v->Q, v->seed, v->dpb, r)) {
    const u64 nb = v->bad_rel.fetch_add(1);
    if (nb < 8)
      fprintf(stderr, "selftest: RELATION CHECK FAILED id=%016llx node=%u w=%u j=%u key=%016llx\n",
              (unsigned long long)r->id, W109_ID_NODE(r->id), W109_ID_W(r->id), W109_ID_J(r->id),
              (unsigned long long)r->key);
    return;
  }
  if (v->replay) {
    struct dprec full;
    const int ok = v->no_a ? w109_replay_id(v->c, v->Q, v->seed, r->id, v->dpb, r->key, &full)
                           : w109_check_record(v->c, v->Q, v->seed, v->dpb, r);
    if (!ok) {
      const u64 nb = v->bad_replay.fetch_add(1);
      if (nb < 8)
        fprintf(stderr, "selftest: REPLAY MISMATCH id=%016llx node=%u w=%u j=%u key=%016llx\n",
                (unsigned long long)r->id, W109_ID_NODE(r->id), W109_ID_W(r->id), W109_ID_J(r->id),
                (unsigned long long)r->key);
    }
  }
}
static void ver_batch(VerCtx *vc, std::vector<struct dprec> &v, int replay, u64 *count) {
  if (v.empty()) return;
  vc->recs = v.data();
  vc->replay = replay;
  par_for(v.size(), replay ? 1 : 32, ver_one, vc);
  *count += v.size();
  v.clear();
}

/* Exit status: 0 ok; 2 record/structure failures; 3 DP-implied rate off by
 * more than 3% (or too few records to tell). */
static int mode_selftest(const char *params, unsigned dpb, double seconds, u32 flags, u64 rseed, int dev,
                         int no_a, int ws) {
  enum { EARLY = 8, RESV = 24 };
  static w109_ctx c;
  if (w109_load_params(params, &c) != 0) return 1;
  gpu_open(dev);
  u64 st = rseed;
  const u128 d0 = rnd_scalar(&c, &st);
  const w109_pt Q = w109_ec_mul(&c, d0, w109_G(&c));
  const u64 run_seed = w109_sm64(&st);
  const u32 node = 5;
  char hb[33];
  const int ws_eff = ws || env_u32("PRE_WS", 0) != 0;
  fprintf(stderr, "selftest: rng seed 0x%llx, planted d0=%s%s%s\n", (unsigned long long)rseed, w109_hex(d0, hb),
          no_a ? " (--no-a seed-only)" : "", ws_eff ? " (--ws 15+1)" : "");
  Gpu g;
  setup_run(&g, &c, &Q, run_seed, node, flags, dpb, no_a, ws_eff);
  std::vector<int32_t> lastj(g.NW, -1);
  std::vector<struct dprec> pend, early, resv;
  VerCtx vc;
  vc.c = &c; vc.Q = &Q; vc.seed = run_seed; vc.dpb = dpb; vc.recs = NULL; vc.replay = 0; vc.no_a = no_a;
  vc.bad_rel.store(0); vc.bad_replay.store(0);
  u64 total = 0, structbad = 0, steps = 0, def = 0, rst = 0, cyc = 0, mxl = 0;
  u64 n_rel = 0, n_replay = 0, seen = 0, early_n = 0;
  u64 steps_w = 0, recs_w = 0, steps_m = 0, recs_m = 0;
  bool warm = false;
  const double tstart = now_s();
#define ST_BAD() (vc.bad_rel.load() + vc.bad_replay.load())
  for (int phase = 0; phase < 2 && ST_BAD() < 10 && structbad < 10 && !g_sig; phase++) {
    /* phase 1 shrinks the output buffer to force the park/re-emit path */
    const double dur = phase == 0 ? seconds : (seconds / 8 > 3 ? seconds / 8 : 3);
    g.C.cap = phase == 0 ? g.capAlloc : (g.capAlloc < 1024 ? g.capAlloc : 1024);
    const double t_begin = now_s(), t_end = t_begin + dur, t_warm = t_begin + 0.1 * dur;
    while (now_s() < t_end && ST_BAD() < 10 && structbad < 10 && !g_sig) {
      if (phase == 0 && !warm && now_s() >= t_warm) { warm = true; steps_w = steps; recs_w = total; }
      Ctl h;
      const u32 n = gpu_run(&g, &h);
      steps += h.acc; def += h.def; rst += h.rst; cyc += h.cyc; mxl += h.mxl;
      for (u32 i = 0; i < n; i++) {
        u32 w, j;
        const struct dprec r = dev_rec(&g, g.hO + (size_t)i * REC_WORDS, &w, &j);
        if (w >= g.NW || j >= W109_JMAX || (int32_t)j <= lastj[w < g.NW ? w : 0]) {
          if (structbad < 5) fprintf(stderr, "selftest: STRUCTURAL ERROR w=%u j=%u (last j=%d)\n", w, j,
                                     w < g.NW ? lastj[w] : -2);
          structbad++;
          continue;
        }
        lastj[w] = (int32_t)j;
        pend.push_back(r);                               /* relation check: EVERY record */
        if (early_n < EARLY) { early.push_back(r); early_n++; }
        seen++;                                          /* reservoir sample for the replay */
        if (resv.size() < RESV) resv.push_back(r);
        else { const u64 q = w109_sm64(&st) % seen; if (q < RESV) resv[(size_t)q] = r; }
      }
      total += n;
      ver_batch(&vc, early, 1, &n_replay);               /* first records: replay at once */
      if (pend.size() >= 65536) ver_batch(&vc, pend, 0, &n_rel);
    }
    ver_batch(&vc, pend, 0, &n_rel);
    if (phase == 0 && warm) { steps_m = steps - steps_w; recs_m = total - recs_w; }
    fprintf(stderr, "selftest: phase %d (%s) done: %llu records so far, %llu relation-checked, %llu bad, "
            "deferred=%llu cycle-abandons=%llu\n",
            phase, phase == 0 ? "normal" : "output-overflow stress", (unsigned long long)total,
            (unsigned long long)n_rel, (unsigned long long)ST_BAD(), (unsigned long long)def,
            (unsigned long long)cyc);
  }
  fprintf(stderr, "selftest: replaying %zu sampled records on the host ...\n", resv.size());
  ver_batch(&vc, resv, 1, &n_replay);
  const double el = now_s() - tstart;
  const double dpw = ldexp(1.0, (int)dpb);
  const double ratio_all = steps ? (double)total * dpw / (double)steps : 0.0;
  const double ratio = steps_m ? (double)recs_m * dpw / (double)steps_m : 0.0;
  gpu_free(&g);
  printf("selftest(%s%s): dpb=%u r=%u %.1fs  steps=%.3e  records=%llu (overall dp-implied/step ratio %.4f)  "
         "restarts=%llu cycle-abandons=%llu maxlen-abandons=%llu deferred=%llu\n",
         c.name, (flags & W109_FLAG_TABLE) ? ", table-mode" : "", dpb, W109_NSTEPS, el, (double)steps,
         (unsigned long long)total, ratio_all, (unsigned long long)rst, (unsigned long long)cyc,
         (unsigned long long)mxl, (unsigned long long)def);
  const u64 bad_rel = vc.bad_rel.load(), bad_replay = vc.bad_replay.load();
  const int rec_fail = bad_rel != 0 || bad_replay != 0 || structbad != 0 || n_rel == 0 || n_replay == 0 ||
                       g_sig != 0;
  printf("selftest(%s): %llu records relation-checked (%llu bad), %llu replayed on the host (%llu bad), "
         "%llu structural errors -> %s\n", c.name, (unsigned long long)n_rel, (unsigned long long)bad_rel,
         (unsigned long long)n_replay, (unsigned long long)bad_replay, (unsigned long long)structbad,
         rec_fail ? "FAILED" : "ok");
  int rate_fail = 0;
  if (recs_m < RATE_MIN_RECORDS) {
    printf("selftest(%s): rate check INCONCLUSIVE: only %llu records after the warm-up (need %llu); "
           "increase --seconds or lower --dpb -> FAILED\n", c.name, (unsigned long long)recs_m, RATE_MIN_RECORDS);
    rate_fail = 1;
  } else if (fabs(ratio - 1.0) > RATE_TOLERANCE) {
    printf("selftest(%s): RATE CHECK FAILED: after the warm-up %llu records * 2^%u / %.4e steps = %.4f "
           "(must be within %.0f%% of 1; walkers are losing steps, e.g. in cycles) -> FAILED\n", c.name,
           (unsigned long long)recs_m, dpb, (double)steps_m, ratio, RATE_TOLERANCE * 100.0);
    rate_fail = 1;
  } else {
    printf("selftest(%s): rate check ok: after the warm-up %llu records * 2^%u / %.4e steps = %.4f\n", c.name,
           (unsigned long long)recs_m, dpb, (double)steps_m, ratio);
  }
#undef ST_BAD
  if (rec_fail) return 2;
  return rate_fail ? 3 : 0;
}

/* ============================ CLI plumbing ============================ */
struct Opts {
  const char *pos[4];
  int npos;
  u64 node, seed, dpb, n, dev, epoch;
  int has_node, has_dpb, has_seed, has_epoch, table, append, no_a, ws;
  double seconds, max_seconds, stats;
  const char *out;
  const char *filter;
};
static int parse_u64s(const char *s, u64 *out) {
  char *end = NULL;
  if (!s || !*s || *s == '-') return 0;
  errno = 0;
  const unsigned long long v = strtoull(s, &end, 0);
  if (errno != 0 || !end || *end != 0) return 0;
  *out = (u64)v;
  return 1;
}
static int parse_dbl(const char *s, double *out) {
  char *end = NULL;
  if (!s || !*s) return 0;
  const double v = strtod(s, &end);
  if (!end || *end != 0 || !(v >= 0)) return 0;
  *out = v;
  return 1;
}
static int parse_opts(int argc, char **argv, int first, Opts *o) {
  memset(o, 0, sizeof *o);
  o->seed = 1; o->n = 65536; o->seconds = -1; o->stats = 30;
  for (int i = first; i < argc; i++) {
    const char *a = argv[i];
    if (strncmp(a, "--", 2) != 0) {
      if (o->npos >= 4) return 0;
      o->pos[o->npos++] = a;
      continue;
    }
    if (!strcmp(a, "--table-mode")) { o->table = 1; continue; }
    if (!strcmp(a, "--append")) { o->append = 1; continue; }
    if (!strcmp(a, "--no-a")) { o->no_a = 1; continue; }
    if (!strcmp(a, "--ws")) { o->ws = 1; continue; }
    if (i + 1 >= argc) { fprintf(stderr, "rho109: option %s needs a value\n", a); return 0; }
    const char *v = argv[++i];
    int ok = 1;
    if (!strcmp(a, "--out")) o->out = v;
    else if (!strcmp(a, "--filter")) o->filter = v;
    else if (!strcmp(a, "--node")) { ok = parse_u64s(v, &o->node) && o->node < W109_NODEMAX; o->has_node = 1; }
    else if (!strcmp(a, "--seed")) { ok = parse_u64s(v, &o->seed); o->has_seed = 1; }
    else if (!strcmp(a, "--dpb")) { ok = parse_u64s(v, &o->dpb) && o->dpb <= W109_DPB_MAX; o->has_dpb = 1; }
    else if (!strcmp(a, "--epoch")) { ok = parse_u64s(v, &o->epoch) && o->epoch < W109_EPOCH_MAX; o->has_epoch = 1; }
    else if (!strcmp(a, "--n")) ok = parse_u64s(v, &o->n) && o->n >= 1 && o->n <= (1u << 22);
    else if (!strcmp(a, "--dev")) ok = parse_u64s(v, &o->dev) && o->dev < 1024;
    else if (!strcmp(a, "--seconds")) ok = parse_dbl(v, &o->seconds);
    else if (!strcmp(a, "--max-seconds")) ok = parse_dbl(v, &o->max_seconds);
    else if (!strcmp(a, "--stats")) ok = parse_dbl(v, &o->stats) && o->stats > 0;
    else { fprintf(stderr, "rho109: unknown option %s\n", a); return 0; }
    if (!ok) { fprintf(stderr, "rho109: bad value '%s' for %s\n", v, a); return 0; }
  }
  return 1;
}
static void usage(void) {
  fprintf(stderr,
          "usage:\n"
          "  rho109 fieldtest <params> [--n N] [--dev K]\n"
          "  rho109 selftest  <params> [--dpb B (16)] [--seconds S] [--table-mode] [--no-a] [--ws] [--seed S] [--epoch E] [--dev K]\n"
          "  rho109 walk      <params> <Qx> <Qy> --node N --seed S --dpb B --epoch E --out FILE|DIR [--table-mode]\n"
          "                   [--no-a] [--ws] [--filter FILE.bf] [--dev K] [--max-seconds T] [--stats SEC] [--append]\n"
          "                   (Qx Qy may be \"- -\" with --table-mode; --no-a writes 16-byte .dp16 records;\n"
          "                   --filter emits FILTER_HIT node=N key=K id=ID (plus a_lo=A a_hi_s=H without --no-a);\n"
          "                   --ws enables the 15+1 double-buffered WarpSpec kernel on W109_R116, requires --no-a and PRE_W=14;\n"
          "                   --append resumes an existing non-empty --out file, default refuses it to avoid dup trails)\n"
          "                   --node/--seed/--dpb/--epoch are REQUIRED; E < 2^18 must be NEW on every restart of a node;\n"
          "                   --out DIR writes DIR/node%%03u.e%%05u.dp (or .dp16 with --no-a)\n"
          "  rho109 bench     <params> [--dpb B] [--seconds S] [--no-a] [--ws] [--dev K]\n"
          "  geometry: env PRE_T, PRE_W, PRE_IT, PRE_BLK, PRE_WS (defaults: %u/%u/%u for R116, 81600/14/1024 for --ws, 65536/32/64 for R128); T*W <= 2^21.  built with r = %u step points\n",
          130560u, 6u, 1024u, W109_NSTEPS);
}

int main(int argc, char **argv) {
  setvbuf(stderr, NULL, _IOLBF, 0);
  if (argc < 3) { usage(); return 2; }
  const char *mode = argv[1];
  Opts o;
  if (!parse_opts(argc, argv, 2, &o)) { usage(); return 2; }

  struct sigaction sa;
  memset(&sa, 0, sizeof sa);
  sa.sa_handler = on_signal;
  sigemptyset(&sa.sa_mask);
  sigaction(SIGINT, &sa, NULL);
  sigaction(SIGTERM, &sa, NULL);
  signal(SIGPIPE, SIG_IGN);

  if (!strcmp(mode, "fieldtest")) {
    if (o.npos != 1) { usage(); return 2; }
    if (o.ws || env_u32("PRE_WS", 0) != 0) {
      fprintf(stderr, "rho109: --ws / PRE_WS=1 is not used by fieldtest; run `selftest --no-a --ws` instead\n");
      return 2;
    }
    return mode_fieldtest(o.pos[0], (int)o.n, (int)o.dev);
  }
  if (!strcmp(mode, "selftest")) {
    if (o.npos != 1) { usage(); return 2; }
    const u64 rs = o.has_seed ? o.seed : ((u64)time(NULL) * 0x9E3779B97F4A7C15ULL) ^ (u64)getpid();
    return mode_selftest(o.pos[0], o.has_dpb ? (unsigned)o.dpb : 16u, o.seconds > 0 ? o.seconds : 60.0,
                         W109_FLAGS(o.table, o.epoch), rs, (int)o.dev, o.no_a, o.ws);
  }
  if (!strcmp(mode, "bench")) {
    if (o.npos != 1) { usage(); return 2; }
    static w109_ctx c;
    if (w109_load_params(o.pos[0], &c) != 0) return 1;
    {
      const int ws_eff = o.ws || env_u32("PRE_WS", 0) != 0;
      u32 wT, wW, wIt;
      get_geometry(&wT, &wW, &wIt, ws_eff);
      validate_ws_early(&c, ws_eff, o.no_a, o.has_dpb ? (unsigned)o.dpb : W109_DPB_DEFAULT, wT, wW);
    }
    gpu_open((int)o.dev);
    u64 st = 0xBE9C4109ULL;
    const u128 d0 = rnd_scalar(&c, &st);
    const w109_pt Q = w109_ec_mul(&c, d0, w109_G(&c));
    Gpu g;
    setup_run(&g, &c, &Q, 0xBE9C4ULL, 0, 0, o.has_dpb ? (unsigned)o.dpb : W109_DPB_DEFAULT, o.no_a, o.ws);
    const int rc = run_loop(&g, NULL, o.seconds > 0 ? o.seconds : 30.0, 10.0, "bench", 1);
    gpu_free(&g);
    return rc;
  }
  if (!strcmp(mode, "walk")) {
    if (o.npos != 3 || !o.out) { usage(); return 2; }
    if (!o.has_node || !o.has_seed || !o.has_dpb || !o.has_epoch) {
      fprintf(stderr, "rho109: walk needs --node, --seed, --dpb and --epoch (there are no defaults: a node "
                      "launched with a default would duplicate another node's work)\n");
      usage();
      return 2;
    }
    static w109_ctx c;
    static char pathbuf[4096];
    w109_pt Q;
    int haveQ = 0;
    const u32 flags = W109_FLAGS(o.table, o.epoch);
    if (w109_load_params(o.pos[0], &c) != 0) return 1;
    {
      const int ws_eff = o.ws || env_u32("PRE_WS", 0) != 0;
      u32 wT, wW, wIt;
      get_geometry(&wT, &wW, &wIt, ws_eff);
      validate_ws_early(&c, ws_eff, o.no_a, (unsigned)o.dpb, wT, wW);
    }
    if (!strcmp(o.pos[1], "-") && !strcmp(o.pos[2], "-")) {
      if (!o.table) { fprintf(stderr, "rho109: Q is required unless --table-mode is given\n"); return 2; }
    } else {
      if (!w109_point_from_hex(&c, o.pos[1], o.pos[2], &Q)) {
        fprintf(stderr, "rho109: Q is not a valid point on %s\n", c.name);
        return 1;
      }
      haveQ = 1;
    }
    const char *outpath = w109_out_path(o.out, (unsigned)o.node, (unsigned)o.epoch, pathbuf, sizeof pathbuf);
    static char pathbuf16[4104];
    if (o.no_a) {
      const size_t pl = strlen(outpath);
      if (pl >= 3 && !strcmp(outpath + pl - 3, ".dp")) {
        snprintf(pathbuf16, sizeof pathbuf16, "%s16", outpath);
        outpath = pathbuf16;
      }
    }
    const size_t rec_sz = o.no_a ? W109_DPREC16_SIZE : W109_DPREC_SIZE;
    {
      /* A restart with the same --node/--epoch would re-walk and APPEND duplicate
       * trails; refuse a non-empty output unless --append deliberately resumes
       * it, and refuse a size that is not a whole number of records. */
      struct stat st;
      if (stat(outpath, &st) == 0 && st.st_size > 0) {
        if (!o.append) {
          fprintf(stderr, "rho109: %s already exists and is non-empty (%lld bytes); restarting with the SAME "
                          "--node/--epoch would append DUPLICATE trails.  Use a fresh --epoch for new work, or "
                          "--append to resume this exact file.\n",
                  outpath, (long long)st.st_size);
          return 1;
        }
        if (st.st_size % (off_t)rec_sz != 0) {
          fprintf(stderr, "rho109: --append: %s size %lld is not a multiple of %d bytes (a prior run crashed "
                          "mid-record); truncate it to a record boundary before resuming.\n",
                  outpath, (long long)st.st_size, (int)rec_sz);
          return 1;
        }
      }
    }
    w109_manifest mf;
    w109_manifest_fill(&mf, &c, haveQ ? &Q : NULL, o.table, o.seed, (unsigned)o.dpb, (unsigned)o.node,
                       (unsigned)o.epoch);
    dpbf_t bf;
    const dpbf_t *bfp = NULL;
    if (o.filter) {
      int frc = dpbf_open(&bf, o.filter);
      if (frc != 0) { fprintf(stderr, "rho109: cannot open --filter %s (rc=%d)\n", o.filter, frc); return 1; }
      u64 run_digest = strtoull(mf.val[W109_MF_DIGEST], NULL, 16);
      if (bf.hdr.dpb != o.dpb || bf.hdr.step_digest != run_digest) {
        fprintf(stderr, "rho109: --filter %s mismatch (filter seed=0x%llx dpb=%u digest=%016llx vs run seed=0x%llx dpb=%llu digest=%016llx)\n",
                o.filter, (unsigned long long)bf.hdr.seed, bf.hdr.dpb, (unsigned long long)bf.hdr.step_digest,
                (unsigned long long)o.seed, (unsigned long long)o.dpb, (unsigned long long)run_digest);
        dpbf_close(&bf);
        return 1;
      }
      bfp = &bf;
      fprintf(stderr, "rho109: loaded table Bloom filter %s (%llu keys, %.1f MB)\n",
              o.filter, (unsigned long long)bf.hdr.n_keys, (double)bf.map_len / (1024.0 * 1024.0));
    }
    if (w109_manifest_check(outpath, &mf, 1, NULL) < 0) {
      fprintf(stderr, "rho109: %s.manifest exists and belongs to a different run / node / epoch (see above); "
                      "refusing to append to %s\n", outpath, outpath);
      if (bfp) dpbf_close(&bf);
      return 1;
    }
    if (w109_manifest_write(outpath, &mf) != 0) {
      fprintf(stderr, "rho109: cannot write %s.manifest\n", outpath);
      if (bfp) dpbf_close(&bf);
      return 1;
    }
    FILE *f = fopen(outpath, "ab");
    if (!f) { perror(outpath); if (bfp) dpbf_close(&bf); return 1; }
    setvbuf(f, NULL, _IOFBF, 1u << 20);
    gpu_open((int)o.dev);
    Gpu g;
    setup_run(&g, &c, haveQ ? &Q : NULL, o.seed, (u32)o.node, flags, (unsigned)o.dpb, o.no_a, o.ws);
    fprintf(stderr, "rho109: walking, out=%s%s%s%s\n", outpath, o.no_a ? " (--no-a 16B)" : "",
            g.ws ? " (--ws 15+1)" : "", bfp ? " (+filter)" : "");
    int rc = run_loop(&g, f, o.max_seconds, o.stats, "rho109", 0, bfp);
    if (bfp) dpbf_close(&bf);
    if (fflush(f) != 0 || ferror(f)) rc = 1;
    if (fclose(f) != 0) rc = 1;
    if (rc) fprintf(stderr, "rho109: write error on %s\n", outpath);
    gpu_free(&g);
    return rc;
  }
  usage();
  return 2;
}
