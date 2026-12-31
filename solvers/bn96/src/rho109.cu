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
 *   build-time: -DW109_STEP_BITS=14 (r = 16384; ALL binaries of a run must agree),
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

typedef uint32_t u32;

/* ===================================================================== */
/*                              device side                              */
/* ===================================================================== */
struct fe { u32 l0, l1, l2, l3; };            /* value = sum l_i * 2^(32 i) */

struct DevConst {
  fe p, p_half, n, one, pm2;/* field modulus, (p-1)/2, group order, R mod p, p-2 */
  fe omega, omega2;         /* GLV6 cube roots of unity mod p (Montgomery) */
  fe lam1_m, lam2_m;        /* GLV6 cube roots of unity mod n (Montgomery mod n) */
  fe Dx, Dy, D2x, D2y;      /* D = DELTA*G and 2D (Montgomery affine) */
  fe delta;                 /* DELTA (plain scalar mod n) */
  u32 n0;                   /* -p^-1 mod 2^32 */
  u32 n0_n;                 /* -n^-1 mod 2^32 */
  u32 glv6;                 /* 1 iff 6-fold GLV+neg enabled */
  u32 npairs;               /* number of 2-bit digits of p-2 */
  u32 d2inf;                /* 2D is the point at infinity */
  u32 T, W, iters, cap;
  u32 dpm_lo, dpm_hi;       /* DP mask (low 64 bits of X^) */
  u32 lim_lo, lim_hi;       /* MAXLEN + 1 */
  u32 jmax;
};
/* acc: accepted steps; rst: restarts after a DP / degenerate step / off
 * overflow; cyc: trails abandoned by the short-cycle rule; mxl: trails
 * abandoned at MAXLEN; rej: rejected step attempts; def: DPs parked. */
struct Ctl { unsigned long long acc, rst, rej, def, cyc, mxl; unsigned int cnt, pad; };
__constant__ DevConst dC;

#ifdef W109_R96
/* 3-limb SoA compaction + Deferred GLV6 (A0, A1):
 * X, Y, A0, A1, SX, SY, SA, P_ACC are < 2^96 (3 coalesced words).
 * 3-bit sym = (rot<<1)|neg lives in C_JF bits 19..17.
 * Step tables MXY/MC stay 16B-aligned (uint4) for single-instruction __ldg LDG.E.128! */
enum { C_X = 0, C_Y = 3, C_A = 6, C_A1 = 9, C_SX = 12, C_SY = 15, C_SA = 18,
       C_OFF = 21, C_LLO = 22, C_LHI = 23, C_JF = 24, C_CYC = 25, NCOL = 26 };
enum { P_ACC = 0, P_KF = 3, NPRE = 4 };
#define MXY_STRIDE 8u
#define MXY_YOFF   4u
#define MC_STRIDE  4u
#else
enum { C_X = 0, C_Y = 4, C_A = 8, C_SX = 12, C_SY = 16, C_SA = 20,
       C_OFF = 24, C_LLO = 25, C_LHI = 26, C_JF = 27, C_CYC = 28, NCOL = 29 };
enum { P_ACC = 0, P_KF = 4, NPRE = 5 };
#define MXY_STRIDE 8u
#define MXY_YOFF   4u
#define MC_STRIDE  4u
#endif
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
  return fe_make(S[col * NW + w], S[(col + 1u) * NW + w], S[(col + 2u) * NW + w], S[(col + 3u) * NW + w]);
}
__device__ __forceinline__ void d_st(u32 *S, u32 NW, u32 w, u32 col, fe v) {
  S[col * NW + w] = v.l0; S[(col + 1u) * NW + w] = v.l1;
  S[(col + 2u) * NW + w] = v.l2; S[(col + 3u) * NW + w] = v.l3;
}
__device__ __forceinline__ fe d_ldm(const u32 *M, u32 idx) {
  return fe_make(M[idx], M[idx + 1u], M[idx + 2u], M[idx + 3u]);
}
__device__ __forceinline__ void d_stm(u32 *M, u32 idx, fe v) {
  M[idx] = v.l0; M[idx + 1u] = v.l1; M[idx + 2u] = v.l2; M[idx + 3u] = v.l3;
}
__device__ __forceinline__ fe d_ldm_ro(const u32 *__restrict__ M, u32 idx) {
  const uint4 v = __ldg((const uint4 *)(M + idx));
  return fe_make(v.x, v.y, v.z, v.w);
}
#ifdef W109_R96
__device__ __forceinline__ fe d_ld3(const u32 *S, u32 NW, u32 w, u32 col) {
  return fe_make(S[col * NW + w], S[(col + 1u) * NW + w], S[(col + 2u) * NW + w], 0u);
}
__device__ __forceinline__ void d_st3(u32 *S, u32 NW, u32 w, u32 col, fe v) {
  S[col * NW + w] = v.l0; S[(col + 1u) * NW + w] = v.l1; S[(col + 2u) * NW + w] = v.l2;
}
#define d_ldm3 d_ldm_ro
#else
#define d_ld3  d_ld
#define d_st3  d_st
#define d_ldm3 d_ldm_ro
#endif
#ifdef W109_R96
__device__ __forceinline__ bool d_iszero(fe a) { return (a.l0 | a.l1 | a.l2) == 0u; }
__device__ __forceinline__ bool d_eq(fe a, fe b) {
  return ((a.l0 ^ b.l0) | (a.l1 ^ b.l1) | (a.l2 ^ b.l2)) == 0u;
}
/* 3-limb PTX carry-chain arithmetic (inputs/outputs < 2^96, l3 == 0).
 * All early-written outputs use =&r / +&r to prevent register aliasing. */
__device__ __forceinline__ u32 d_sub4(fe a, fe b, fe &r) {
  u32 br;
  asm("sub.cc.u32  %0, %4, %7;\n\t"
      "subc.cc.u32 %1, %5, %8;\n\t"
      "subc.cc.u32 %2, %6, %9;\n\t"
      "subc.u32    %3, 0, 0;\n\t"
      : "=&r"(r.l0), "=&r"(r.l1), "=&r"(r.l2), "=r"(br)
      : "r"(a.l0), "r"(a.l1), "r"(a.l2), "r"(b.l0), "r"(b.l1), "r"(b.l2));
  r.l3 = 0u;
  return br & 1u;
}
__device__ __forceinline__ fe d_add4(fe a, fe b) {
  fe r;
  asm("add.cc.u32  %0, %4, %7;\n\t"
      "addc.cc.u32 %1, %5, %8;\n\t"
      "addc.cc.u32 %2, %6, %9;\n\t"
      "addc.u32    %3, 0, 0;\n\t"
      : "=&r"(r.l0), "=&r"(r.l1), "=&r"(r.l2), "=r"(r.l3)
      : "r"(a.l0), "r"(a.l1), "r"(a.l2), "r"(b.l0), "r"(b.l1), "r"(b.l2));
  return r;
}
/* Precondition: t = (t3,t2,t1,t0) < 2^96 + m (holds for t < 2m with m < 2^96). */
__device__ __forceinline__ fe d_mred3(u32 t0, u32 t1, u32 t2, u32 t3, fe m) {
  u32 r0, r1, r2, br;
  asm("sub.cc.u32  %0, %4, %8;\n\t"
      "subc.cc.u32 %1, %5, %9;\n\t"
      "subc.cc.u32 %2, %6, %10;\n\t"
      "subc.u32    %3, %7, 0;\n\t"
      : "=&r"(r0), "=&r"(r1), "=&r"(r2), "=r"(br)
      : "r"(t0), "r"(t1), "r"(t2), "r"(t3), "r"(m.l0), "r"(m.l1), "r"(m.l2));
  return br ? fe_make(t0, t1, t2, 0u) : fe_make(r0, r1, r2, 0u);
}
__device__ __forceinline__ fe d_mred(fe t, fe m) { return d_mred3(t.l0, t.l1, t.l2, t.l3, m); }
__device__ __forceinline__ fe d_madd(fe a, fe b, fe m) {
  u32 s0, s1, s2, c;
  asm("add.cc.u32  %0, %4, %7;\n\t"
      "addc.cc.u32 %1, %5, %8;\n\t"
      "addc.cc.u32 %2, %6, %9;\n\t"
      "addc.u32    %3, 0, 0;\n\t"
      : "=&r"(s0), "=&r"(s1), "=&r"(s2), "=r"(c)
      : "r"(a.l0), "r"(a.l1), "r"(a.l2), "r"(b.l0), "r"(b.l1), "r"(b.l2));
  return d_mred3(s0, s1, s2, c, m);
}
__device__ __forceinline__ fe d_msub(fe a, fe b, fe m) {
  fe r; u32 k;
  asm("sub.cc.u32  %0, %4, %7;\n\t"
      "subc.cc.u32 %1, %5, %8;\n\t"
      "subc.cc.u32 %2, %6, %9;\n\t"
      "subc.u32    %3, 0, 0;\n\t"
      : "=&r"(r.l0), "=&r"(r.l1), "=&r"(r.l2), "=r"(k)
      : "r"(a.l0), "r"(a.l1), "r"(a.l2), "r"(b.l0), "r"(b.l1), "r"(b.l2));
  asm("add.cc.u32  %0, %0, %3;\n\t"
      "addc.cc.u32 %1, %1, %4;\n\t"
      "addc.u32    %2, %2, %5;\n\t"
      : "+&r"(r.l0), "+&r"(r.l1), "+&r"(r.l2)
      : "r"(m.l0 & k), "r"(m.l1 & k), "r"(m.l2 & k));
  r.l3 = 0u;
  return r;
}
__device__ __forceinline__ fe d_mneg(fe a, fe m) {
  fe r; d_sub4(m, a, r);
  return d_iszero(a) ? a : r;
}
#else
__device__ __forceinline__ bool d_iszero(fe a) { return (a.l0 | a.l1 | a.l2 | a.l3) == 0u; }
__device__ __forceinline__ bool d_eq(fe a, fe b) {
  return ((a.l0 ^ b.l0) | (a.l1 ^ b.l1) | (a.l2 ^ b.l2) | (a.l3 ^ b.l3)) == 0u;
}
/* r = a - b (mod 2^128); returns the borrow (1 iff a < b) */
__device__ __forceinline__ u32 d_sub4(fe a, fe b, fe &r) {
  u64 d = (u64)a.l0 - (u64)b.l0;                        r.l0 = (u32)d;
  d = (u64)a.l1 - (u64)b.l1 - ((d >> 32) & 1ULL);       r.l1 = (u32)d;
  d = (u64)a.l2 - (u64)b.l2 - ((d >> 32) & 1ULL);       r.l2 = (u32)d;
  d = (u64)a.l3 - (u64)b.l3 - ((d >> 32) & 1ULL);       r.l3 = (u32)d;
  return (u32)(d >> 32) & 1u;
}
__device__ __forceinline__ fe d_add4(fe a, fe b) {
  fe r;
  u64 s = (u64)a.l0 + (u64)b.l0;                        r.l0 = (u32)s;
  s = (u64)a.l1 + (u64)b.l1 + (s >> 32);                r.l1 = (u32)s;
  s = (u64)a.l2 + (u64)b.l2 + (s >> 32);                r.l2 = (u32)s;
  s = (u64)a.l3 + (u64)b.l3 + (s >> 32);                r.l3 = (u32)s;
  return r;
}
/* t < 2m  ->  t mod m */
__device__ __forceinline__ fe d_mred(fe t, fe m) {
  fe r; const u32 br = d_sub4(t, m, r);
  return br ? t : r;
}
/* a,b in [0,m), m < 2^111: results in [0,m) */
__device__ __forceinline__ fe d_madd(fe a, fe b, fe m) { return d_mred(d_add4(a, b), m); }
__device__ __forceinline__ fe d_msub(fe a, fe b, fe m) {
  fe r; const u32 br = d_sub4(a, b, r); const u32 k = 0u - br;
  return d_add4(r, fe_make(m.l0 & k, m.l1 & k, m.l2 & k, m.l3 & k));
}
__device__ __forceinline__ fe d_mneg(fe a, fe m) {
  fe r; d_sub4(m, a, r);
  return d_iszero(a) ? a : r;
}
#endif

#ifdef W109_R96
/* 3x32-bit PTX carry-chain CIOS Montgomery product a*b/2^96 mod p;
 * inputs < p (l3 == 0), output < p (l3 == 0).  18 32x32 muls, zero 64-bit regs. */
#define D_MM96_ROW0(bi) do { \
    const u32 _b = (bi); u32 _m, _t4, _c0; \
    asm("mul.lo.u32      %0, %4, %7;\n\t" \
        "mul.lo.u32      %1, %5, %7;\n\t" \
        "mul.lo.u32      %2, %6, %7;\n\t" \
        "mad.hi.cc.u32   %1, %4, %7, %1;\n\t" \
        "madc.hi.cc.u32  %2, %5, %7, %2;\n\t" \
        "madc.hi.u32     %3, %6, %7, 0;\n\t" \
        : "=&r"(t0), "=&r"(t1), "=&r"(t2), "=&r"(t3) \
        : "r"(a.l0), "r"(a.l1), "r"(a.l2), "r"(_b)); \
    _m = t0 * n0; \
    asm("mad.lo.cc.u32   %5, %6, %9, %0;\n\t" \
        "madc.lo.cc.u32  %1, %7, %9, %1;\n\t" \
        "madc.lo.cc.u32  %2, %8, %9, %2;\n\t" \
        "addc.cc.u32     %3, %3, 0;\n\t" \
        "addc.u32        %4, 0, 0;\n\t" \
        "mad.hi.cc.u32   %0, %6, %9, %1;\n\t" \
        "madc.hi.cc.u32  %1, %7, %9, %2;\n\t" \
        "madc.hi.cc.u32  %2, %8, %9, %3;\n\t" \
        "addc.u32        %3, %4, 0;\n\t" \
        : "+&r"(t0), "+&r"(t1), "+&r"(t2), "+&r"(t3), "=&r"(_t4), "=&r"(_c0) \
        : "r"(p.l0), "r"(p.l1), "r"(p.l2), "r"(_m)); \
    (void)_t4; (void)_c0; \
  } while (0)

#define D_MM96_ROW(bi) do { \
    const u32 _b = (bi); u32 _m, _t4, _c0; \
    asm("mad.lo.cc.u32   %0, %5, %8, %0;\n\t" \
        "madc.lo.cc.u32  %1, %6, %8, %1;\n\t" \
        "madc.lo.cc.u32  %2, %7, %8, %2;\n\t" \
        "addc.cc.u32     %3, %3, 0;\n\t" \
        "addc.u32        %4, 0, 0;\n\t" \
        "mad.hi.cc.u32   %1, %5, %8, %1;\n\t" \
        "madc.hi.cc.u32  %2, %6, %8, %2;\n\t" \
        "madc.hi.cc.u32  %3, %7, %8, %3;\n\t" \
        "addc.u32        %4, %4, 0;\n\t" \
        : "+&r"(t0), "+&r"(t1), "+&r"(t2), "+&r"(t3), "=&r"(_t4) \
        : "r"(a.l0), "r"(a.l1), "r"(a.l2), "r"(_b)); \
    _m = t0 * n0; \
    asm("mad.lo.cc.u32   %5, %6, %9, %0;\n\t" \
        "madc.lo.cc.u32  %1, %7, %9, %1;\n\t" \
        "madc.lo.cc.u32  %2, %8, %9, %2;\n\t" \
        "addc.cc.u32     %3, %3, 0;\n\t" \
        "addc.u32        %4, %4, 0;\n\t" \
        "mad.hi.cc.u32   %0, %6, %9, %1;\n\t" \
        "madc.hi.cc.u32  %1, %7, %9, %2;\n\t" \
        "madc.hi.cc.u32  %2, %8, %9, %3;\n\t" \
        "addc.u32        %3, %4, 0;\n\t" \
        : "+&r"(t0), "+&r"(t1), "+&r"(t2), "+&r"(t3), "+&r"(_t4), "=&r"(_c0) \
        : "r"(p.l0), "r"(p.l1), "r"(p.l2), "r"(_m)); \
    (void)_t4; (void)_c0; \
  } while (0)

__device__ __forceinline__ fe d_mm_lazy(fe a, fe b, fe p, u32 n0) {
  u32 t0, t1, t2, t3;
  D_MM96_ROW0(b.l0);
  D_MM96_ROW(b.l1);
  D_MM96_ROW(b.l2);
  return d_mred3(t0, t1, t2, t3, p);
}
__device__ __forceinline__ fe d_mm(fe a, fe b, fe p, u32 n0) { return d_mm_lazy(a, b, p, n0); }

/* Dedicated 3-limb PTX carry-chain Montgomery squaring a*a/2^96 mod p;
 * input < p (l3 == 0), output < p (l3 == 0).  15 32x32 muls, zero 64-bit regs. */
#define D_RED96_ROW(ra, rb, rc, rd) do { \
    const u32 _m = (ra) * n0; u32 _c0, _t1; \
    asm("mad.lo.cc.u32   %4, %6, %9, %10;\n\t" \
        "madc.lo.cc.u32  %0, %7, %9, %0;\n\t" \
        "madc.lo.cc.u32  %1, %8, %9, %1;\n\t" \
        "addc.cc.u32     %2, %2, %3;\n\t" \
        "addc.u32        %5, 0, 0;\n\t" \
        "mad.hi.cc.u32   %0, %6, %9, %0;\n\t" \
        "madc.hi.cc.u32  %1, %7, %9, %1;\n\t" \
        "madc.hi.cc.u32  %2, %8, %9, %2;\n\t" \
        "addc.u32        %3, %5, 0;\n\t" \
        : "+&r"(rb), "+&r"(rc), "+&r"(rd), "+&r"(top), "=&r"(_c0), "=&r"(_t1) \
        : "r"(p.l0), "r"(p.l1), "r"(p.l2), "r"(_m), "r"(ra)); \
    (void)_c0; (void)_t1; \
  } while (0)

__device__ __forceinline__ fe d_msqr_lazy_fast(fe a, fe p, u32 n0) {
  u32 w1, w2, w3, w4, w5, c1;
  u32 r0, r1, r2, r3, r4, r5, top = 0u;
  asm("mul.lo.u32      %0, %6, %7;\n\t"
      "mul.hi.u32      %5, %6, %7;\n\t"
      "mad.lo.cc.u32   %1, %6, %8, %5;\n\t"
      "madc.hi.u32     %2, %6, %8, 0;\n\t"
      "mad.lo.cc.u32   %2, %7, %8, %2;\n\t"
      "madc.hi.u32     %3, %7, %8, 0;\n\t"
      "add.cc.u32      %0, %0, %0;\n\t"
      "addc.cc.u32     %1, %1, %1;\n\t"
      "addc.cc.u32     %2, %2, %2;\n\t"
      "addc.cc.u32     %3, %3, %3;\n\t"
      "addc.u32        %4, 0, 0;\n\t"
      : "=&r"(w1), "=&r"(w2), "=&r"(w3), "=&r"(w4), "=&r"(w5), "=&r"(c1)
      : "r"(a.l0), "r"(a.l1), "r"(a.l2));
  (void)c1;
  asm("mul.lo.u32      %0, %6, %6;\n\t"
      "mad.hi.cc.u32   %1, %6, %6, %9;\n\t"
      "madc.lo.cc.u32  %2, %7, %7, %10;\n\t"
      "madc.hi.cc.u32  %3, %7, %7, %11;\n\t"
      "madc.lo.cc.u32  %4, %8, %8, %12;\n\t"
      "madc.hi.u32     %5, %8, %8, %13;\n\t"
      : "=&r"(r0), "=&r"(r1), "=&r"(r2), "=&r"(r3), "=&r"(r4), "=&r"(r5)
      : "r"(a.l0), "r"(a.l1), "r"(a.l2), "r"(w1), "r"(w2), "r"(w3), "r"(w4), "r"(w5));
  D_RED96_ROW(r0, r1, r2, r3);
  D_RED96_ROW(r1, r2, r3, r4);
  D_RED96_ROW(r2, r3, r4, r5);
  return d_mred3(r3, r4, r5, top, p);
}
#else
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
__device__ __forceinline__ fe d_mm(fe a, fe b, fe p, u32 n0) { return d_mred(d_mm_lazy(a, b, p, n0), p); }

/* One Montgomery reduction row on an 8-limb value: adds m*p*2^(32i) so limb
 * ra becomes zero; the carry out of limb rd goes into re, the carry out of re
 * is kept in `top` and enters the next row's re.  Every accumulator is
 * <= (2^32-1)^2 + 2*(2^32-1) = 2^64-1. */
#define D_RED_ROW(ra, rb, rc, rd, re) do { \
    const u32 _m = (ra) * n0; \
    u64 _c = (u64)_m * p.l0 + (ra);     _c >>= 32; \
    _c += (u64)_m * p.l1 + (rb);        (rb) = (u32)_c; _c >>= 32; \
    _c += (u64)_m * p.l2 + (rc);        (rc) = (u32)_c; _c >>= 32; \
    _c += (u64)_m * p.l3 + (rd);        (rd) = (u32)_c; _c >>= 32; \
    _c += (u64)(re) + top;              (re) = (u32)_c; top = _c >> 32; \
  } while (0)

/* Dedicated Montgomery squaring a*a/2^128 mod p, input < 2p, output < 2p
 * (NOT reduced).  See the file header for the bounds. */
__device__ __forceinline__ fe d_msqr_lazy_fast(fe a, fe p, u32 n0) {
  u32 w1, w2, w3, w4, w5, w6, w7;
  u32 r0, r1, r2, r3, r4, r5, r6, r7;
  u64 c, top = 0ULL;
  /* cross products a_i*a_j (i < j) at limb i+j */
  c  = (u64)a.l0 * a.l1;               w1 = (u32)c; c >>= 32;
  c += (u64)a.l0 * a.l2;               w2 = (u32)c; c >>= 32;
  c += (u64)a.l0 * a.l3;               w3 = (u32)c; w4 = (u32)(c >> 32);
  c  = (u64)a.l1 * a.l2 + w3;          w3 = (u32)c; c >>= 32;
  c += (u64)a.l1 * a.l3 + w4;          w4 = (u32)c; w5 = (u32)(c >> 32);
  c  = (u64)a.l2 * a.l3 + w5;          w5 = (u32)c; w6 = (u32)(c >> 32);
  /* double (the cross sum is < 2^255) */
  w7 = w6 >> 31;
  w6 = (w6 << 1) | (w5 >> 31);
  w5 = (w5 << 1) | (w4 >> 31);
  w4 = (w4 << 1) | (w3 >> 31);
  w3 = (w3 << 1) | (w2 >> 31);
  w2 = (w2 << 1) | (w1 >> 31);
  w1 <<= 1;
  /* add the squares a_i^2 at limb 2i */
  c  = (u64)a.l0 * a.l0;               r0 = (u32)c; c >>= 32;
  c += w1;                             r1 = (u32)c; c >>= 32;
  c += (u64)a.l1 * a.l1 + w2;          r2 = (u32)c; c >>= 32;
  c += w3;                             r3 = (u32)c; c >>= 32;
  c += (u64)a.l2 * a.l2 + w4;          r4 = (u32)c; c >>= 32;
  c += w5;                             r5 = (u32)c; c >>= 32;
  c += (u64)a.l3 * a.l3 + w6;          r6 = (u32)c; c >>= 32;
  r7 = (u32)c + w7;                    /* a^2 < 2^256: no carry out */
  /* Montgomery reduction; the final `top` is 0 because a^2 + M*p < 2^256 */
  D_RED_ROW(r0, r1, r2, r3, r4);
  D_RED_ROW(r1, r2, r3, r4, r5);
  D_RED_ROW(r2, r3, r4, r5, r6);
  D_RED_ROW(r3, r4, r5, r6, r7);
  return fe_make(r4, r5, r6, r7);
}
#endif
/* squaring used by the inversion; -DW109_NO_SQR selects the generic product */
__device__ __forceinline__ fe d_msqr_lazy(fe a, fe p, u32 n0) {
#ifdef W109_NO_SQR
  return d_mm_lazy(a, a, p, n0);
#else
  return d_msqr_lazy_fast(a, p, n0);
#endif
}
__device__ __forceinline__ fe d_msqr(fe a, fe p, u32 n0) {
#ifdef W109_R96
  return d_msqr_lazy(a, p, n0);   /* W109_R96 already returns reduced < p */
#else
  return d_mred(d_msqr_lazy(a, p, n0), p);
#endif
}

__device__ __forceinline__ u32 d_exp_digit(fe e, u32 i) {
  const u32 w = (i < 16u) ? e.l0 : (i < 32u) ? e.l1 : (i < 48u) ? e.l2 : e.l3;
  return (w >> ((i & 15u) * 2u)) & 3u;
}
__device__ __forceinline__ fe d_msqr_n(fe r, int n, fe p, u32 n0) {
  for (int i = 0; i < n; i++) r = d_msqr_lazy(r, p, n0);
  return r;
}
/* Optimal w=3 sliding-window chain for bn-96 p-2 = 0x800edc33324abaad30caa079:
 * 95 squarings + 24 multiplies (vs 95 + 44 in generic 2-bit window), 4 temp fe. */
__device__ __forceinline__ fe d_finv_bn96(fe x, fe p, u32 n0) {
  const fe x1 = x;
  const fe x2 = d_msqr_lazy(x1, p, n0);
  const fe x3 = d_mm_lazy(x2, x1, p, n0);
  const fe x5 = d_mm_lazy(x3, x2, p, n0);
  const fe x7 = d_mm_lazy(x5, x2, p, n0);
  fe r = x1;
  r = d_mm_lazy(d_msqr_n(r, 14, p, n0), x7, p, n0);
  r = d_mm_lazy(d_msqr_n(r,  3, p, n0), x3, p, n0);
  r = d_mm_lazy(d_msqr_n(r,  4, p, n0), x7, p, n0);
  r = d_mm_lazy(d_msqr_n(r,  6, p, n0), x3, p, n0);
  r = d_mm_lazy(d_msqr_n(r,  4, p, n0), x3, p, n0);
  r = d_mm_lazy(d_msqr_n(r,  4, p, n0), x3, p, n0);
  r = d_mm_lazy(d_msqr_n(r,  3, p, n0), x1, p, n0);
  r = d_mm_lazy(d_msqr_n(r,  3, p, n0), x1, p, n0);
  r = d_mm_lazy(d_msqr_n(r,  5, p, n0), x5, p, n0);
  r = d_mm_lazy(d_msqr_n(r,  4, p, n0), x5, p, n0);
  r = d_mm_lazy(d_msqr_n(r,  2, p, n0), x3, p, n0);
  r = d_mm_lazy(d_msqr_n(r,  4, p, n0), x5, p, n0);
  r = d_mm_lazy(d_msqr_n(r,  4, p, n0), x5, p, n0);
  r = d_mm_lazy(d_msqr_n(r,  3, p, n0), x5, p, n0);
  r = d_mm_lazy(d_msqr_n(r,  4, p, n0), x3, p, n0);
  r = d_mm_lazy(d_msqr_n(r,  6, p, n0), x3, p, n0);
  r = d_mm_lazy(d_msqr_n(r,  5, p, n0), x5, p, n0);
  r = d_mm_lazy(d_msqr_n(r,  4, p, n0), x5, p, n0);
  r = d_mm_lazy(d_msqr_n(r,  9, p, n0), x7, p, n0);
  r = d_mm_lazy(d_msqr_n(r,  1, p, n0), x1, p, n0);
  r = d_mm_lazy(d_msqr_n(r,  3, p, n0), x1, p, n0);
#ifdef W109_R96
  return r;
#else
  return d_mred(r, p);
#endif
}
/* ---------------------- 3x32 Kaliski + 15+1 WarpSpec (bn-96) -------------------- */
#ifdef W109_R96
#ifndef WS96_B_BANK
#define WS96_B_BANK 4u
#endif
W109_STATIC_ASSERT(W109_STEP_BITS <= 13, "W109_R96 WS meta requires W109_STEP_BITS <= 13");
static constexpr u32 WS96_W_WALK  = 15u;
static constexpr u32 WS96_N_GRP   = 5u;
static constexpr u32 WS96_THREADS = 512u;
static_assert(WS96_B_BANK >= 2u, "WS96_B_BANK must be >= 2");
static constexpr u32 WS96_SH_PREF = WS96_B_BANK - 1u;
static constexpr u32 WS96_COMM_SLOTS = 2u * WS96_N_GRP;
static constexpr u32 WS96_WALK_T  = WS96_W_WALK * 32u;
/* SoA 3-word storage: 12 B/elem (zero wasted 4th word), 64.9 KiB @ B_BANK=6, 43.5 KiB @ B_BANK=4. */
static constexpr u32 WS96_PREF_ELEMS = 2u * WS96_SH_PREF * WS96_W_WALK * 32u;
static constexpr u32 WS96_GRP_ELEMS  = 2u * WS96_N_GRP * 32u;
static constexpr u32 WS96_COMM_ELEMS = WS96_COMM_SLOTS * 32u;
static constexpr size_t WS96_SMEM_BYTES =
    (size_t)(WS96_PREF_ELEMS + WS96_GRP_ELEMS + WS96_COMM_ELEMS) * 3u * sizeof(u32) + 101u * 3u * sizeof(u32);
static_assert(WS96_SMEM_BYTES <= 99u * 1024u, "WS96_SMEM_BYTES exceeds 99 KiB opt-in limit");

/* 2^(288 - k) mod p for p = 0x800edc33324abaad30caa07b, k = 96..196 (101 entries). */
static __device__ __constant__ u32 d_kal_T_bn96[101 * 3] = {
  0x38c166e7u, 0x2e8d9f29u, 0x6bd1dd1fu, 0x34c603b1u, 0x306c2cebu, 0x75f05ca9u,
  0x32c85216u, 0x315b73ccu, 0x7aff9c6eu, 0x1964290bu, 0x18adb9e6u, 0x3d7fce37u,
  0xa51764c3u, 0x257c3a49u, 0x5ec75535u, 0x6af1029fu, 0x2be37a7bu, 0x6f6b18b4u,
  0x4dddd18du, 0xaf171a94u, 0x77bcfa73u, 0xbf543904u, 0x70b0eaa0u, 0x7be5eb53u,
  0x5faa1c82u, 0xb8587550u, 0x3df2f5a9u, 0x2fd50e41u, 0xdc2c3aa8u, 0x1ef97ad4u,
  0xb04fd75eu, 0x073b7aaau, 0x4f842b84u, 0x5827ebafu, 0x039dbd55u, 0x27c215c2u,
  0x44794615u, 0x9af43c01u, 0x53e878fau, 0x3aa1f348u, 0xe69f7b57u, 0x69fbaa96u,
  0x9d50f9a4u, 0x734fbdabu, 0x34fdd54bu, 0xcea87cd2u, 0xb9a7ded5u, 0x1a7eeaa5u,
  0xe7543e69u, 0xdcd3ef6au, 0x0d3f7552u, 0x0c0f6f72u, 0x078f550cu, 0x46a728c3u,
  0x0607b7b9u, 0x83c7aa86u, 0x23539461u, 0x9b692c1au, 0x5b093299u, 0x51b1384au,
  0xcdb4960du, 0x2d84994cu, 0x28d89c25u, 0xff3f9b44u, 0x2fe7a9fcu, 0x5473bc2cu,
  0x7f9fcda2u, 0x17f3d4feu, 0x2a39de16u, 0x3fcfe6d1u, 0x0bf9ea7fu, 0x151cef0bu,
  0x384d43a6u, 0x1f225296u, 0x4a95e59fu, 0x1c26a1d3u, 0x8f91294bu, 0x254af2cfu,
  0x2678a127u, 0x60edf1fcu, 0x52ace781u, 0xaba1a0d1u, 0x499c5654u, 0x695de1dau,
  0xee3620a6u, 0xbdf38880u, 0x74b65f06u, 0x771b1053u, 0x5ef9c440u, 0x3a5b2f83u,
  0xd3f2d867u, 0x48a23f76u, 0x5d3505dbu, 0x025ebc71u, 0x3d767d12u, 0x6ea1f107u,
  0x9994ae76u, 0x37e09bdfu, 0x7758669du, 0xccca573bu, 0x9bf04defu, 0x3bac334eu,
  0x7eca7bdbu, 0xe71d844eu, 0x5ddd87c0u, 0xd7ca8e2bu, 0x0cb41f7du, 0x6ef631fau,
  0x844a9753u, 0x9f7f6d15u, 0x77828716u, 0x5a8a9be7u, 0xe8e513e1u, 0x7bc8b1a4u,
  0x45aa9e31u, 0x0d97e747u, 0x7debc6ecu, 0x3b3a9f56u, 0x9ff150fau, 0x7efd518fu,
  0x1d9d4fabu, 0xcff8a87du, 0x3f7ea8c7u, 0x2733f813u, 0x8121b195u, 0x5fc6c27du,
  0x2bff4c47u, 0x59b63621u, 0x6feacf58u, 0x2e64f661u, 0xc6007867u, 0x77fcd5c5u,
  0x2f97cb6eu, 0x7c25998au, 0x7c05d8fcu, 0x17cbe5b7u, 0x3e12ccc5u, 0x3e02ec7eu,
  0x244b4319u, 0xb82ec3b9u, 0x5f08e458u, 0x2a8af1cau, 0xf53cbf33u, 0x6f8be045u,
  0x954578e5u, 0xfa9e5f99u, 0x37c5f022u, 0x63080cb0u, 0x16748d23u, 0x5bea662bu,
  0xb1840658u, 0x8b3a4691u, 0x2df53315u, 0xd8c2032cu, 0xc59d2348u, 0x16fa998au,
  0x6c610196u, 0x62ce91a4u, 0x0b7d4cc5u, 0x363080cbu, 0xb16748d2u, 0x05bea662u,
  0xb37d90a3u, 0xf1d901bfu, 0x42e6c14au, 0x7224188fu, 0x1211de36u, 0x617acebfu,
  0xd1775c85u, 0x222e4c71u, 0x70c4d579u, 0x8120fe80u, 0x2a3c838fu, 0x7869d8d6u,
  0xc0907f40u, 0x151e41c7u, 0x3c34ec6bu, 0xe0483fa0u, 0x8a8f20e3u, 0x1e1a7635u,
  0xf0241fd0u, 0xc5479071u, 0x0f0d3b1au, 0xf8120fe8u, 0x62a3c838u, 0x07869d8du,
  0x7c0907f4u, 0xb151e41cu, 0x03c34ec6u, 0x3e0483fau, 0x58a8f20eu, 0x01e1a763u,
  0x1f0241fdu, 0xac547907u, 0x00f0d3b1u, 0x27e6713cu, 0x6f4f99dau, 0x407fd7f2u,
  0x13f3389eu, 0x37a7ccedu, 0x203febf9u, 0x89f99c4fu, 0x9bd3e676u, 0x101ff5fcu,
  0xdd621e65u, 0xe70f5091u, 0x48176917u, 0x87165f70u, 0x8cad059fu, 0x641322a5u,
  0xc38b2fb8u, 0xc65682cfu, 0x32099152u, 0xe1c597dcu, 0x632b4167u, 0x1904c8a9u,
  0xf0e2cbeeu, 0xb195a0b3u, 0x0c826454u, 0xf87165f7u, 0x58cad059u, 0x0641322au,
  0x949e0339u, 0xc58ac583u, 0x4328072eu, 0x62b451dau, 0xfbeac018u, 0x619b71b0u,
  0x315a28edu, 0x7df5600cu, 0x30cdb8d8u, 0xb11264b4u, 0xd8200d5cu, 0x586e4a85u,
  0x5889325au, 0xec1006aeu, 0x2c372542u, 0x2c44992du, 0x76080357u, 0x161b92a1u,
  0x2e879cd4u, 0x54295f02u, 0x4b15376au, 0x1743ce6au, 0x2a14af81u, 0x258a9bb5u,
  0x8ba1e735u, 0x950a57c0u, 0x12c54ddau, 0xde3643d8u, 0xe3aa8936u, 0x496a1506u,
  0x6f1b21ecu, 0x71d5449bu, 0x24b50a83u, 0xb78d90f6u, 0xb8eaa24du, 0x125a8541u,
  0xdbc6c87bu, 0xdc755126u, 0x092d42a0u, 0x0648b47bu, 0x076005eau, 0x449e0f6au,
  0x9b89aa7bu, 0x9cd5604bu, 0x625675ceu, 0x662a257bu, 0xe7900d7cu, 0x7132a900u,
  0xcb7a62fbu, 0x0ced6414u, 0x78a0c29au, 0xfe2281bbu, 0x9f9c0f60u, 0x7c57cf66u,
  0x1776911bu, 0xe8f36507u, 0x7e3355ccu, 0x242098cbu, 0x0d9f0fdau, 0x7f211900u,
  0xaa759ca3u, 0x9ff4e543u, 0x7f97fa99u, 0x6da01e8fu, 0x691fcff8u, 0x7fd36b66u,
  0xcf355f85u, 0xcdb54552u, 0x7ff123ccu, 0x00000000u, 0x00000000u, 0x80000000u,
  0x00000000u, 0x00000000u, 0x40000000u, 0x00000000u, 0x00000000u, 0x20000000u,
  0x00000000u, 0x00000000u, 0x10000000u,
};
static __device__ __constant__ u32 d_bn96_n0 = 0xd9e3c14du;
__host__ __device__ __forceinline__ int ws_is_bn96(fe p) {
  return p.l0 == 0x30caa07bu && p.l1 == 0x324abaadu && p.l2 == 0x800edc33u && p.l3 == 0u;
}
__device__ __forceinline__ void bn96_shr3v(u32 &a, u32 &b, u32 &c, int &k) {
  k = 0;
  while (a == 0u && (b | c) != 0u) { a = b; b = c; c = 0u; k += 32; }
  if (a != 0u) {
    int tz = __ffs(a) - 1;
    if (tz > 0) { a = __funnelshift_r(a, b, tz); b = __funnelshift_r(b, c, tz); c >>= tz; k += tz; }
  }
}
__device__ __forceinline__ void bn96_shl3(u32 &a, u32 &b, u32 &c, int tz) {
  if (tz >= 64) { c = a << (tz - 64); b = 0u; a = 0u; }
  else if (tz >= 32) { int s = tz - 32; c = __funnelshift_l(a, b, s); b = a << s; a = 0u; }
  else if (tz > 0) { c = __funnelshift_l(b, c, tz); b = __funnelshift_l(a, b, tz); a <<= tz; }
}
__device__ __noinline__ fe d_kal96_bn96_t(fe x, const u32 *ktab) {
  if (d_iszero(x)) return fe_make(0u, 0u, 0u, 0u);
  const fe P = fe_make(0x30caa07bu, 0x324abaadu, 0x800edc33u, 0u);
  u32 u0 = P.l0, u1 = P.l1, u2 = P.l2, v0 = x.l0, v1 = x.l1, v2 = x.l2;
  u32 r0 = 0u, r1 = 0u, r2 = 0u, s0 = 1u, s1 = 0u, s2 = 0u, flip = 0u;
  int k;
  bn96_shr3v(v0, v1, v2, k);
  for (;;) {
    u32 lw = u0 - v0;
    while (lw != 0u) {
      {
        const int tz = __clz(__brev(lw));
        u32 a0, a1, a2, bw, b0, b1, b2;
        asm("sub.cc.u32 %0, %4, %7;\n\tsubc.cc.u32 %1, %5, %8;\n\tsubc.cc.u32 %2, %6, %9;\n\tsubc.u32 %3, 0, 0;"
            : "=&r"(a0), "=&r"(a1), "=&r"(a2), "=r"(bw) : "r"(u0), "r"(u1), "r"(u2), "r"(v0), "r"(v1), "r"(v2));
        asm("sub.cc.u32 %0, %3, %6;\n\tsubc.cc.u32 %1, %4, %7;\n\tsubc.u32 %2, %5, %8;"
            : "=&r"(b0), "=&r"(b1), "=&r"(b2) : "r"(v0), "r"(v1), "r"(v2), "r"(u0), "r"(u1), "r"(u2));
        const bool lt = bw != 0u;
        const u32 d0 = lt ? b0 : a0, d1 = lt ? b1 : a1, d2 = lt ? b2 : a2;
        u32 m0, m1, m2;
        asm("add.cc.u32 %0, %3, %6;\n\taddc.cc.u32 %1, %4, %7;\n\taddc.u32 %2, %5, %8;"
            : "=&r"(m0), "=&r"(m1), "=&r"(m2) : "r"(r0), "r"(r1), "r"(r2), "r"(s0), "r"(s1), "r"(s2));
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
        const int tz = __clz(__brev(lw));
        u32 a0, a1, a2, bw, b0, b1, b2;
        asm("sub.cc.u32 %0, %4, %7;\n\tsubc.cc.u32 %1, %5, %8;\n\tsubc.cc.u32 %2, %6, %9;\n\tsubc.u32 %3, 0, 0;"
            : "=&r"(a0), "=&r"(a1), "=&r"(a2), "=r"(bw) : "r"(u0), "r"(u1), "r"(u2), "r"(v0), "r"(v1), "r"(v2));
        asm("sub.cc.u32 %0, %3, %6;\n\tsubc.cc.u32 %1, %4, %7;\n\tsubc.u32 %2, %5, %8;"
            : "=&r"(b0), "=&r"(b1), "=&r"(b2) : "r"(v0), "r"(v1), "r"(v2), "r"(u0), "r"(u1), "r"(u2));
        const bool lt = bw != 0u;
        const u32 d0 = lt ? b0 : a0, d1 = lt ? b1 : a1, d2 = lt ? b2 : a2;
        u32 m0, m1, m2;
        asm("add.cc.u32 %0, %3, %6;\n\taddc.cc.u32 %1, %4, %7;\n\taddc.u32 %2, %5, %8;"
            : "=&r"(m0), "=&r"(m1), "=&r"(m2) : "r"(r0), "r"(r1), "r"(r2), "r"(s0), "r"(s1), "r"(s2));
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
    if (u1 == v1 && u2 == v2) break;
    u32 a0, a1, a2, bw, b0, b1, b2;
    asm("sub.cc.u32 %0, %4, %7;\n\tsubc.cc.u32 %1, %5, %8;\n\tsubc.cc.u32 %2, %6, %9;\n\tsubc.u32 %3, 0, 0;"
        : "=&r"(a0), "=&r"(a1), "=&r"(a2), "=r"(bw) : "r"(u0), "r"(u1), "r"(u2), "r"(v0), "r"(v1), "r"(v2));
    asm("sub.cc.u32 %0, %3, %6;\n\tsubc.cc.u32 %1, %4, %7;\n\tsubc.u32 %2, %5, %8;"
        : "=&r"(b0), "=&r"(b1), "=&r"(b2) : "r"(v0), "r"(v1), "r"(v2), "r"(u0), "r"(u1), "r"(u2));
    const bool lt = bw != 0u;
    u32 d0 = lt ? b0 : a0, d1 = lt ? b1 : a1, d2 = lt ? b2 : a2;
    u32 m0, m1, m2;
    asm("add.cc.u32 %0, %3, %6;\n\taddc.cc.u32 %1, %4, %7;\n\taddc.u32 %2, %5, %8;"
        : "=&r"(m0), "=&r"(m1), "=&r"(m2) : "r"(r0), "r"(r1), "r"(r2), "r"(s0), "r"(s1), "r"(s2));
    u32 h0 = lt ? r0 : s0, h1 = lt ? r1 : s1, h2 = lt ? r2 : s2;
    v0 = lt ? u0 : v0; v1 = lt ? u1 : v1; v2 = lt ? u2 : v2;
    flip ^= bw;
    int tz;
    bn96_shr3v(d0, d1, d2, tz);
    bn96_shl3(h0, h1, h2, tz);
    u0 = d0; u1 = d1; u2 = d2; s0 = h0; s1 = h1; s2 = h2; r0 = m0; r1 = m1; r2 = m2;
    k += tz;
  }
  if (flip) { r0 = s0; r1 = s1; r2 = s2; }
  const u32 rc = r2 >> 31;
  r2 = __funnelshift_l(r1, r2, 1); r1 = __funnelshift_l(r0, r1, 1); r0 <<= 1; k += 1;
  const fe r = d_mred3(r0, r1, r2, rc, P);
  const fe pr = d_mneg(r, P);
  const u32 *kt = ktab + (k - 96) * 3;
  return d_mm(pr, fe_make(kt[0], kt[1], kt[2], 0u), P, d_bn96_n0);
}
#endif

/* x^(p-2) in the Montgomery domain; x < 2p; result fully reduced; 0 -> 0. */
__device__ __forceinline__ fe d_finv(fe x, fe p, u32 n0, fe e, u32 npairs) {
#ifdef W109_R96
  if (ws_is_bn96(p)) return d_kal96_bn96_t(x, d_kal_T_bn96);
#else
  if (p.l0 == 0x30caa07bu && p.l1 == 0x324abaadu && p.l2 == 0x800edc33u && p.l3 == 0u)
    return d_finv_bn96(x, p, n0);
#endif
  const fe x1 = x;
  const fe x2 = d_msqr_lazy(x1, p, n0);
  const fe x3 = d_mm_lazy(x2, x1, p, n0);
  u32 d = d_exp_digit(e, npairs - 1u);            /* top digit is 1..3 */
  fe r = (d == 1u) ? x1 : (d == 2u) ? x2 : x3;
  for (int i = (int)npairs - 2; i >= 0; i--) {
    r = d_msqr_lazy(r, p, n0);
    r = d_msqr_lazy(r, p, n0);
    d = d_exp_digit(e, (u32)i);
    if (d) {
      const fe m = (d == 1u) ? x1 : (d == 2u) ? x2 : x3;
      r = d_mm_lazy(r, m, p, n0);
    }
  }
  return d_mred(r, p);
}

__device__ __forceinline__ u32 d_branchk(fe x) {
  const u64 lo = ((u64)x.l1 << 32) | (u64)x.l0;
  const u64 hi = ((u64)x.l3 << 32) | (u64)x.l2;
  return (u32)(((lo ^ hi) * 0x9E3779B97F4A7C15ULL) >> W109_BRANCH_SHIFT);
}
/* short-cycle tag: identical to w109_cyc_tag */
__device__ __forceinline__ u32 d_cyc_tag(fe x) { return x.l0 ^ x.l1; }
/* 1 iff a < b (unsigned 128-bit compare) */
__device__ __forceinline__ bool d_lt4(fe a, fe b) {
  fe t;
  return d_sub4(a, b, t) != 0u;
}
/* Canonicalize x under {1, omega, omega^2}; returns r_add in {0, 1, 2}.
 * Uses omega^2 + omega + 1 == 0 (mod p) => x2 = -(x + x1) mod p (1 mul instead of 2). */
__device__ __forceinline__ u32 d_canon_x(fe x, fe &xout, const DevConst &C) {
  if (!C.glv6) { xout = x; return 0u; }
  const fe x1 = d_mm(x, C.omega, C.p, C.n0);
  const fe x2 = d_mneg(d_madd(x, x1, C.p), C.p);
  fe xm = x;
  u32 r = 0u;
  if (d_lt4(x1, xm)) { xm = x1; r = 1u; }
  if (d_lt4(x2, xm)) { xm = x2; r = 2u; }
  xout = xm;
  return r;
}
/* if y > (p-1)/2: y <- p - y, a <- -a mod n, neg ^= 1 */
__device__ __forceinline__ void d_canon_y(fe &y, fe &a, u32 &neg, const DevConst &C) {
  if (d_lt4(C.p_half, y)) {
    fe ny;
    d_sub4(C.p, y, ny);
    y = ny;
    a = d_mneg(a, C.n);
    neg ^= 1u;
  }
}
/* Apply x-rotation r_add (0..2) and y-negation; sym = (rot<<1) | neg.
 * Single unified d_mm avoids serializing lam1_m and lam2_m across a warp! */
__device__ __forceinline__ void d_apply_sym(u32 r_add, fe &y, fe &a, u32 &sym, const DevConst &C) {
  u32 neg = sym & 1u, rot = (sym >> 1) & 3u;
  if (r_add != 0u) {
    const fe lm = (r_add == 1u) ? C.lam1_m : C.lam2_m;
    a = d_mm(a, lm, C.n, C.n0_n);
    rot = (r_add == 1u) ? ((rot == 2u) ? 0u : (rot + 1u))
                        : ((rot == 0u) ? 2u : (rot - 1u));
  }
  d_canon_y(y, a, neg, C);
  sym = (rot << 1) | neg;
}
__device__ __forceinline__ void d_canon(fe &x, fe &y, fe &a, u32 &sym, const DevConst &C) {
  fe xm;
  const u32 r_add = d_canon_x(x, xm, C);
  x = xm;
  d_apply_sym(r_add, y, a, sym, C);
}
__device__ __forceinline__ u32 d_unpack_sym(fe a) {
  return (((a.l3 >> 29) & 3u) << 1) | (a.l3 >> 31);
}
__device__ __forceinline__ fe d_pack_sym(fe a, u32 sym) {
  a.l3 = (a.l3 & 0x1FFFFFFFu) | (((sym >> 1) & 3u) << 29) | ((sym & 1u) << 31);
  return a;
}
/* lambda (lazy) and fully reduced x3 for X + M, with di = 1/(M.x - X.x) */
__device__ __forceinline__ void d_step_x3(fe x, fe y, fe mx, fe my, fe di, fe p, u32 n0, fe &lam, fe &x3) {
  lam = d_mm_lazy(d_msub(my, y, p), di, p, n0);
  x3 = d_msub(d_msub(d_msqr(lam, p, n0), x, p), mx, p);
}
/* accepted step: y <- canonical y3, a <- a + ck with GLV6 + y-canon flip.
 * a carries sym = (rot<<1)|neg in bits 30..29 (rot) and bit 31 (neg) of a.l3. */
__device__ __forceinline__ void d_step_fin(fe lam, fe x, fe x3, u32 r_add, fe &y, fe &a, fe ck, const DevConst &C) {
  fe y3 = d_msub(d_mm(lam, d_msub(x, x3, C.p), C.p, C.n0), y, C.p);
  u32 sym = d_unpack_sym(a);
  fe av = a; av.l3 &= 0x1FFFFFFFu;
  fe na = d_madd(av, ck, C.n);
  d_apply_sym(r_add, y3, na, sym, C);
  y = y3; a = d_pack_sym(na, sym);
}
/* generic affine addition, x1 != x2 */
__device__ __forceinline__ void d_ec_add(fe x1, fe y1, fe x2, fe y2, fe p, u32 n0, fe e, u32 npairs, fe &x3, fe &y3) {
  const fe lam = d_mm_lazy(d_msub(y2, y1, p), d_finv(d_msub(x2, x1, p), p, n0, e, npairs), p, n0);
  x3 = d_msub(d_msub(d_mm(lam, lam, p, n0), x1, p), x2, p);
  y3 = d_msub(d_mm(lam, d_msub(x1, x3, p), p, n0), y1, p);
}
__device__ __forceinline__ bool d_emit(Ctl *ctl, u32 *out, u32 cap, fe x, fe a, u32 w, u32 j) {
  const u32 i = atomicAdd(&ctl->cnt, 1u);
  if (i >= cap) return false;
  u32 *o = out + (size_t)i * REC_WORDS;
  o[0] = x.l0; o[1] = x.l1; o[2] = x.l2; o[3] = x.l3;
  o[4] = a.l0; o[5] = a.l1; o[6] = a.l2; o[7] = a.l3;
  o[8] = w; o[9] = j;
  return true;
}

#ifdef W109_R96
/* Canonicalize point (x, y) only (deferred GLV6: scalar stays A0=sa, A1=0). */
__device__ __forceinline__ u32 d_canon_pt(fe &x, fe &y, const DevConst &C) {
  fe xm;
  const u32 rot = d_canon_x(x, xm, C);
  x = xm;
  u32 neg = 0u;
  if (d_lt4(C.p_half, y)) { fe ny; d_sub4(C.p, y, ny); y = ny; neg = 1u; }
  return (rot << 1) | neg;
}
/* Materialize exact packed (a, sym) from deferred (A0, A1, sym) on DP emit (1 in 2^20 steps). */
__device__ __noinline__ fe d_materialize_a(const u32 *S, u32 NW, u32 w) {
  const fe N = dC.n;
  const u32 sym = (S[C_JF * NW + w] >> 17) & 7u;
  fe a = d_ld3(S, NW, w, C_A);
  if (dC.glv6) {
    const fe a1 = d_ld3(S, NW, w, C_A1);
    if (!d_iszero(a1)) a = d_madd(a, d_mm(a1, dC.lam1_m, N, dC.n0_n), N);
    const u32 rot = (sym >> 1) & 3u;
    if (rot != 0u) a = d_mm(a, (rot == 1u) ? dC.lam1_m : dC.lam2_m, N, dC.n0_n);
  }
  if (sym & 1u) a = d_mneg(a, N);
  return d_pack_sym(a, sym);
}
#endif

/* Mirror of w109_walker_restart: advance to the next valid j (S <- S + D,
 * complete addition; 2D is supplied by the host), then begin the trail
 * (w109_walker_begin: canon, off = len = 0, cyc = tag of the start point). */
__device__ __noinline__ void d_restart(u32 *S, u32 NW, u32 w) {
  const fe P = dC.p, N = dC.n, Dx = dC.Dx, Dy = dC.Dy;
  const u32 N0 = dC.n0;
  const u32 jf = S[C_JF * NW + w];
  u32 j = jf & 0xFFFFu, sinf = (jf >> 16) & 1u;
  fe sx = d_ld3(S, NW, w, C_SX), sy = d_ld3(S, NW, w, C_SY), sa = d_ld3(S, NW, w, C_SA);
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
      d_ec_add(sx, sy, Dx, Dy, P, N0, dC.pm2, dC.npairs, nx, ny);
      ninf = 0u; valid = 1u;
    }
    j++;
    sa = d_madd(sa, dC.delta, N);
    sx = nx; sy = ny; sinf = ninf;
    if (valid) break;
  }
  d_st3(S, NW, w, C_SX, sx); d_st3(S, NW, w, C_SY, sy); d_st3(S, NW, w, C_SA, sa);
  if (!alive) {
    S[C_JF * NW + w] = j | (sinf << 16);
    S[C_OFF * NW + w] = OFF_DEAD;
    return;
  }
  fe x = sx, y = sy;
#ifdef W109_R96
  const u32 sym = d_canon_pt(x, y, dC);
  S[C_JF * NW + w] = j | (sinf << 16) | (sym << 17);
  d_st3(S, NW, w, C_X, x); d_st3(S, NW, w, C_Y, y);
  d_st3(S, NW, w, C_A, sa); d_st3(S, NW, w, C_A1, fe_make(0u, 0u, 0u, 0u));
#else
  S[C_JF * NW + w] = j | (sinf << 16);
  fe a = sa;
  u32 sym = 0u;
  d_canon(x, y, a, sym, dC);
  a = d_pack_sym(a, sym);
  d_st3(S, NW, w, C_X, x); d_st3(S, NW, w, C_Y, y); d_st(S, NW, w, C_A, a);
#endif
  S[C_OFF * NW + w] = 0u; S[C_LLO * NW + w] = 0u; S[C_LHI * NW + w] = 0u;
  S[C_CYC * NW + w] = d_cyc_tag(x);
}

__global__ void k_pwalk(u32 *__restrict__ S, u32 *__restrict__ PRE,
                        const u32 *__restrict__ MXY, const u32 *__restrict__ MC,
                        Ctl *__restrict__ ctl, u32 *__restrict__ out) {
  const u32 gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= dC.T) return;
  const u32 T = dC.T, W = dC.W, NW = dC.T * dC.W, iters = dC.iters, cap = dC.cap;
  const fe P = dC.p, ONE = dC.one, E = dC.pm2;
  const u32 N0 = dC.n0, NPAIR = dC.npairs;
  const u32 mlo = dC.dpm_lo, mhi = dC.dpm_hi, llo = dC.lim_lo, lhi = dC.lim_hi;
  u32 *const OFF = S + C_OFF * NW;
  u32 *const KF = PRE + P_KF * NW;
  u32 n_acc = 0u, n_rst = 0u, n_rej = 0u, n_def = 0u, n_cyc = 0u, n_mxl = 0u;

  for (u32 it = 0u; it < iters; it++) {
    fe acc = ONE;
    /* forward: denominators and prefix products */
    for (u32 i = 0u; i < W; i++) {
      const u32 w = i * T + gid;
      const u32 off = OFF[w];
      if (off >= OFF_PEND) {
        if (off == OFF_PEND && it == 0u) {        /* parked DP: retry the emission */
          const fe px = d_ld3(S, NW, w, C_X);
#ifdef W109_R96
          const fe pa = d_materialize_a(S, NW, w);
#else
          const fe pa = d_ld(S, NW, w, C_A);
#endif
          if (d_emit(ctl, out, cap, px, pa, w, S[C_JF * NW + w] & 0xFFFFu)) {
            d_restart(S, NW, w); n_rst++;
          }
        }
        KF[w] = KF_SKIP;
        continue;
      }
      const fe x = d_ld3(S, NW, w, C_X);
      const u32 k = (d_branchk(x) + off) & W109_STEPMASK;
      const fe mx = d_ldm3(MXY, k * MXY_STRIDE);
      const fe dd = d_msub(mx, x, P);
      if (d_iszero(dd)) {                         /* degenerate: X.x == M_k.x */
        KF[w] = KF_SKIP;
        d_restart(S, NW, w); n_rst++;
        continue;
      }
      d_st3(PRE, NW, w, P_ACC, acc);
      KF[w] = k | (off ? KF_OFFNZ : 0u);
      acc = d_mm_lazy(acc, dd, P, N0);
    }
    fe inv = d_finv(acc, P, N0, E, NPAIR);
    /* backward: individual inverses and the steps */
    for (u32 ii = W; ii-- > 0u;) {
      const u32 w = ii * T + gid;
      const u32 kf = KF[w];
      if (kf == KF_SKIP) continue;
      const u32 k = kf & W109_STEPMASK;
      const fe x = d_ld3(S, NW, w, C_X);
      fe y = d_ld3(S, NW, w, C_Y);
      const fe mx = d_ldm3(MXY, k * MXY_STRIDE), my = d_ldm3(MXY, k * MXY_STRIDE + MXY_YOFF);
      const fe dd = d_msub(mx, x, P);
      const fe pre = d_ld3(PRE, NW, w, P_ACC);
      const fe di = d_mm_lazy(inv, pre, P, N0);
      inv = d_mm_lazy(inv, dd, P, N0);
      fe lam, x3, x3c;
      d_step_x3(x, y, mx, my, di, P, N0, lam, x3);
      const u32 r_add = d_canon_x(x3, x3c, dC);
      if (d_branchk(x3c) == k) {                   /* REJECT */
        n_rej++;
        const u32 noff = OFF[w] + 1u;
        if (noff >= W109_NSTEPS) { d_restart(S, NW, w); n_rst++; }
        else OFF[w] = noff;
        continue;
      }
#ifdef W109_R96
      /* Deferred GLV6 scalar accumulation: zero d_mm / d_mneg in hot loop! */
      fe y3 = d_msub(d_mm(lam, d_msub(x, x3, P), P, N0), y, P);
      u32 y_neg = 0u;
      if (d_lt4(dC.p_half, y3)) { fe ny; d_sub4(P, y3, ny); y3 = ny; y_neg = 1u; }
      const fe ck = d_ldm3(MC, k * MC_STRIDE);
      const fe N = dC.n;
      const u32 jf = S[C_JF * NW + w];
      const u32 sym = (jf >> 17) & 7u;
      const u32 rot = (sym >> 1) & 3u, neg = sym & 1u;
      if (rot == 0u) {
        fe a0 = d_ld3(S, NW, w, C_A);
        a0 = neg ? d_msub(a0, ck, N) : d_madd(a0, ck, N);
        d_st3(S, NW, w, C_A, a0);
      } else if (rot == 1u) {
        fe a0 = d_ld3(S, NW, w, C_A), a1 = d_ld3(S, NW, w, C_A1);
        a0 = neg ? d_madd(a0, ck, N) : d_msub(a0, ck, N);
        a1 = neg ? d_madd(a1, ck, N) : d_msub(a1, ck, N);
        d_st3(S, NW, w, C_A, a0); d_st3(S, NW, w, C_A1, a1);
      } else {
        fe a1 = d_ld3(S, NW, w, C_A1);
        a1 = neg ? d_msub(a1, ck, N) : d_madd(a1, ck, N);
        d_st3(S, NW, w, C_A1, a1);
      }
      u32 nrot = rot + r_add;
      if (nrot >= 3u) nrot -= 3u;
      const u32 nsym = (nrot << 1) | (neg ^ y_neg);
      S[C_JF * NW + w] = (jf & 0x1FFFFu) | (nsym << 17);
      d_st3(S, NW, w, C_X, x3c); d_st3(S, NW, w, C_Y, y3);
#else
      fe a = d_ld(S, NW, w, C_A);
      d_step_fin(lam, x, x3, r_add, y, a, d_ldm3(MC, k * MC_STRIDE), dC);
      d_st3(S, NW, w, C_X, x3c); d_st3(S, NW, w, C_Y, y); d_st(S, NW, w, C_A, a);
#endif
      if (kf & KF_OFFNZ) OFF[w] = 0u;
      n_acc++;
      if (((x3c.l0 & mlo) | (x3c.l1 & mhi)) == 0u) {          /* distinguished point */
#ifdef W109_R96
        const fe a = d_materialize_a(S, NW, w);
#endif
        if (d_emit(ctl, out, cap, x3c, a, w, S[C_JF * NW + w] & 0xFFFFu)) {
          d_restart(S, NW, w); n_rst++;
        } else {
          OFF[w] = OFF_PEND; n_def++;
        }
      } else {
        const u32 len = S[C_LLO * NW + w] + 1u;
        S[C_LLO * NW + w] = len;
        if (len == 0u) S[C_LHI * NW + w] += 1u;
        const u32 tag = d_cyc_tag(x3c), ph = len & (W109_CYC_PERIOD - 1u);
        /* same order as w109_walker_apply: MAXLEN, record tag, compare tag.
         * len counts up by one from 0, so "len > MAXLEN" first holds at len == MAXLEN+1 */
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

#ifdef W109_R96
__device__ __forceinline__ void d_bar96(u32 bar_id, u32 nthreads) {
  asm volatile("barrier.sync %0, %1;" :: "r"(bar_id), "r"(nthreads) : "memory");
}
__global__ void k_restart_parked(u32 *__restrict__ S, u32 NW) {
  const u32 w = blockIdx.x * blockDim.x + threadIdx.x;
  if (w < NW && S[C_OFF * NW + w] == OFF_PARK) d_restart(S, NW, w);
}
/* 15+1 Double-Buffered WarpSpec kernel for bn-96 (W109_R96, deferred GLV6, 3x32 Kaliski, 12B SoA SMEM). */
__global__ __launch_bounds__(WS96_THREADS, 1)
void k_pwalk_ws_bn96(u32 *__restrict__ S, const u32 *__restrict__ MXY, const u32 *__restrict__ MC,
                     Ctl *__restrict__ ctl, u32 *__restrict__ out) {
  extern __shared__ u32 sm96[];
  u32 *const s_p0 = sm96;
  u32 *const s_p1 = s_p0 + WS96_PREF_ELEMS;
  u32 *const s_p2 = s_p1 + WS96_PREF_ELEMS;
  u32 *const s_g0 = s_p2 + WS96_PREF_ELEMS;
  u32 *const s_g1 = s_g0 + WS96_GRP_ELEMS;
  u32 *const s_g2 = s_g1 + WS96_GRP_ELEMS;
  u32 *const s_c0 = s_g2 + WS96_GRP_ELEMS;
  u32 *const s_c1 = s_c0 + WS96_COMM_ELEMS;
  u32 *const s_c2 = s_c1 + WS96_COMM_ELEMS;
  u32 *const s_kt = s_c2 + WS96_COMM_ELEMS;

  const u32 tid  = threadIdx.x;
  for (u32 idx = tid; idx < 101u * 3u; idx += WS96_THREADS) s_kt[idx] = d_kal_T_bn96[idx];
  const u32 wid  = tid >> 5;
  const u32 lane = tid & 31u;
  const u32 grp  = wid / 3u;
  const u32 gr   = wid % 3u;
  const u32 T    = dC.T;
  const u32 NW   = T * (2u * WS96_B_BANK);
  const u32 wtid = blockIdx.x * WS96_WALK_T + tid;
  const u32 steps = dC.iters * 2u;
  const u32 cap  = dC.cap;
  const fe P     = fe_make(0x30caa07bu, 0x324abaadu, 0x800edc33u, 0u);
  const fe N     = dC.n;
  const fe ONE   = dC.one;
  const u32 N0   = d_bn96_n0;
  const u32 mlo  = dC.dpm_lo, mhi = dC.dpm_hi, llo = dC.lim_lo, lhi = dC.lim_hi;
  if (steps == 0u) return;
  __syncthreads();

  auto ld_pref = [&](u32 bank, u32 slot) -> fe {
    const u32 o = ((bank * WS96_SH_PREF + slot) * WS96_W_WALK + wid) * 32u + lane;
    return fe_make(s_p0[o], s_p1[o], s_p2[o], 0u);
  };
  auto st_pref = [&](u32 bank, u32 slot, fe v) {
    const u32 o = ((bank * WS96_SH_PREF + slot) * WS96_W_WALK + wid) * 32u + lane;
    s_p0[o] = v.l0; s_p1[o] = v.l1; s_p2[o] = v.l2;
  };
  auto ld_grp = [&](u32 bank, u32 g) -> fe {
    const u32 o = (bank * WS96_N_GRP + g) * 32u + lane;
    return fe_make(s_g0[o], s_g1[o], s_g2[o], 0u);
  };
  auto st_grp = [&](u32 bank, u32 g, fe v) {
    const u32 o = (bank * WS96_N_GRP + g) * 32u + lane;
    s_g0[o] = v.l0; s_g1[o] = v.l1; s_g2[o] = v.l2;
  };
  auto ld_comm = [&](u32 slot) -> fe {
    const u32 o = slot * 32u + lane;
    return fe_make(s_c0[o], s_c1[o], s_c2[o], 0u);
  };
  auto st_comm = [&](u32 slot, fe v) {
    const u32 o = slot * 32u + lane;
    s_c0[o] = v.l0; s_c1[o] = v.l1; s_c2[o] = v.l2;
  };

  fe pp0 = ONE, pp1 = ONE;
  auto publish_acc = [&](u32 bank, fe acc) {
    const u32 c0 = grp * 2u;
    if (gr == 0u)      st_grp(bank, grp, acc);
    else if (gr == 1u) st_comm(c0, acc);
    else               st_comm(c0 + 1u, acc);
    d_bar96(grp + 1u, 96u);
    const fe o1 = (gr == 0u) ? ld_comm(c0) : ld_grp(bank, grp);
    const fe o2 = (gr == 2u) ? ld_comm(c0) : ld_comm(c0 + 1u);
    const fe pp = d_mm_lazy(o1, o2, P, N0);
    d_bar96(grp + 1u, 96u);
    if (gr == 0u) st_grp(bank, grp, d_mm_lazy(acc, pp, P, N0));
    if (bank) pp1 = pp; else pp0 = pp;
  };
  auto acquire_inv = [&](u32 bank) -> fe {
    const fe ginv = ld_grp(bank, grp);
    d_bar96(grp + 1u, 96u);
    return d_mm_lazy(ginv, bank ? pp1 : pp0, P, N0);
  };
  auto invert_bank = [&](u32 bank) {
    const fe a0 = ld_grp(bank, 0u), a1 = ld_grp(bank, 1u), a2 = ld_grp(bank, 2u),
             a3 = ld_grp(bank, 3u), a4 = ld_grp(bank, 4u);
    const fe p1 = d_mm_lazy(a0, a1, P, N0);
    const fe p2 = d_mm_lazy(p1, a2, P, N0);
    const fe p3 = d_mm_lazy(p2, a3, P, N0);
    fe rinv = d_kal96_bn96_t(d_mm_lazy(p3, a4, P, N0), s_kt);
    st_grp(bank, 4u, d_mm_lazy(rinv, p3, P, N0)); rinv = d_mm_lazy(rinv, a4, P, N0);
    st_grp(bank, 3u, d_mm_lazy(rinv, p2, P, N0)); rinv = d_mm_lazy(rinv, a3, P, N0);
    st_grp(bank, 2u, d_mm_lazy(rinv, p1, P, N0)); rinv = d_mm_lazy(rinv, a2, P, N0);
    st_grp(bank, 1u, d_mm_lazy(rinv, a0, P, N0)); rinv = d_mm_lazy(rinv, a1, P, N0);
    st_grp(bank, 0u, rinv);
  };

  u32 meta_pair[WS96_B_BANK];
  #pragma unroll
  for (u32 i = 0u; i < WS96_B_BANK; ++i) meta_pair[i] = 0u;
  auto meta_get = [&](u32 bank, u32 slot) -> u32 {
    return bank ? (meta_pair[slot] >> 16) : (meta_pair[slot] & 0xFFFFu);
  };
  auto meta_set = [&](u32 bank, u32 slot, u32 val) {
    if (bank) meta_pair[slot] = (meta_pair[slot] & 0xFFFFu) | ((val & 0xFFFFu) << 16);
    else      meta_pair[slot] = (meta_pair[slot] & 0xFFFF0000u) | (val & 0xFFFFu);
  };

  u32 n_acc = 0u, n_rst = 0u, n_rej = 0u, n_def = 0u, n_cyc = 0u, n_mxl = 0u;
  if (wid < WS96_W_WALK) {
    for (u32 bank = 0u; bank < 2u; ++bank) {
      fe acc = ONE;
      for (u32 i = 0u; i < WS96_B_BANK; ++i) {
        const u32 w = (bank * WS96_B_BANK + i) * T + wtid;
        const u32 off = S[C_OFF * NW + w];
        u32 meta = 0x4000u;
        fe dd = ONE;
        if (__builtin_expect(off >= OFF_PARK, 0)) {
          if (off == OFF_PEND) {
            const fe px = d_ld3(S, NW, w, C_X);
            const fe pa = d_materialize_a(S, NW, w);
            if (d_emit(ctl, out, cap, px, pa, w, S[C_JF * NW + w] & 0xFFFFu)) {
              S[C_OFF * NW + w] = OFF_PARK; n_rst++;
            }
          }
        } else {
          const fe x = d_ld3(S, NW, w, C_X);
          const u32 k = (d_branchk(x) + off) & W109_STEPMASK;
          const fe mx = d_ldm3(MXY, k * MXY_STRIDE);
          dd = d_msub(mx, x, P);
          if (__builtin_expect(d_iszero(dd), 0)) {
            S[C_OFF * NW + w] = OFF_PARK; n_rst++; dd = ONE;
          } else {
            meta = k | (off ? 0x2000u : 0u);
          }
        }
        meta_set(bank, i, meta);
        if (i > 0u) st_pref(bank, i - 1u, acc);
        acc = (i == 0u) ? dd : d_mm_lazy(acc, dd, P, N0);
      }
      publish_acc(bank, acc);
      if (bank == 0u) d_bar96(grp + 1u, 96u);
    }
  }
  __syncthreads();
  if (wid == WS96_W_WALK) invert_bank(0u);
  __syncthreads();

  for (u32 s = 0u; s < steps; ++s) {
    const u32 cur = s & 1u;
    const u32 nxt = cur ^ 1u;
    if (wid < WS96_W_WALK) {
      fe inv = acquire_inv(cur);
      fe next_acc = ONE;
      const bool need_fwd = (s + 2u < steps);
      #pragma unroll
      for (int i = (int)WS96_B_BANK - 1; i >= 0; --i) {
        const u32 w = (cur * WS96_B_BANK + (u32)i) * T + wtid;
        const u32 m = meta_get(cur, (u32)i);
        const fe pref_i = (i == 0) ? ONE : ld_pref(cur, (u32)(i - 1));
        fe ndx = ONE;
        if (__builtin_expect((m & 0x4000u) == 0u, 1)) {
          const u32 k = m & W109_STEPMASK;
          const fe x = d_ld3(S, NW, w, C_X);
          const fe y = d_ld3(S, NW, w, C_Y);
          const fe mx = d_ldm3(MXY, k * MXY_STRIDE), my = d_ldm3(MXY, k * MXY_STRIDE + MXY_YOFF);
          const fe dd = d_msub(mx, x, P);
          fe di;
          if (i > 0) {
            di = d_mm_lazy(inv, pref_i, P, N0);
            inv = d_mm_lazy(inv, dd, P, N0);
          } else {
            di = inv;
          }
          fe lam, x3, x3c;
          d_step_x3(x, y, mx, my, di, P, N0, lam, x3);
          const u32 r_add = d_canon_x(x3, x3c, dC);
          if (__builtin_expect(d_branchk(x3c) == k, 0)) {
            n_rej++;
            const u32 noff = S[C_OFF * NW + w] + 1u;
            if (noff >= W109_NSTEPS) {
              S[C_OFF * NW + w] = OFF_PARK; meta_set(cur, (u32)i, 0x4000u); n_rst++;
            } else {
              S[C_OFF * NW + w] = noff;
              if (need_fwd) {
                const u32 ko = (d_branchk(x) + noff) & W109_STEPMASK;
                const fe mxo = d_ldm3(MXY, ko * MXY_STRIDE);
                ndx = d_msub(mxo, x, P);
                if (__builtin_expect(d_iszero(ndx), 0)) {
                  meta_set(cur, (u32)i, 0x4000u); S[C_OFF * NW + w] = OFF_PARK; n_rst++; ndx = ONE;
                } else {
                  meta_set(cur, (u32)i, 0x2000u | ko);
                }
              }
            }
          } else {
            fe y3 = d_msub(d_mm(lam, d_msub(x, x3, P), P, N0), y, P);
            u32 y_neg = 0u;
            if (d_lt4(dC.p_half, y3)) { fe ny; d_sub4(P, y3, ny); y3 = ny; y_neg = 1u; }
            const fe ck = d_ldm3(MC, k * MC_STRIDE);
            const u32 jf = S[C_JF * NW + w];
            const u32 sym = (jf >> 17) & 7u;
            const u32 rot = (sym >> 1) & 3u, neg = sym & 1u;
            if (rot == 0u) {
              fe a0 = d_ld3(S, NW, w, C_A);
              a0 = neg ? d_msub(a0, ck, N) : d_madd(a0, ck, N);
              d_st3(S, NW, w, C_A, a0);
            } else if (rot == 1u) {
              fe a0 = d_ld3(S, NW, w, C_A), a1 = d_ld3(S, NW, w, C_A1);
              a0 = neg ? d_madd(a0, ck, N) : d_msub(a0, ck, N);
              a1 = neg ? d_madd(a1, ck, N) : d_msub(a1, ck, N);
              d_st3(S, NW, w, C_A, a0); d_st3(S, NW, w, C_A1, a1);
            } else {
              fe a1 = d_ld3(S, NW, w, C_A1);
              a1 = neg ? d_msub(a1, ck, N) : d_madd(a1, ck, N);
              d_st3(S, NW, w, C_A1, a1);
            }
            u32 nrot = rot + r_add;
            if (nrot >= 3u) nrot -= 3u;
            const u32 nsym = (nrot << 1) | (neg ^ y_neg);
            S[C_JF * NW + w] = (jf & 0x1FFFFu) | (nsym << 17);
            d_st3(S, NW, w, C_X, x3c); d_st3(S, NW, w, C_Y, y3);
            if (__builtin_expect((m & 0x2000u) != 0u, 0)) S[C_OFF * NW + w] = 0u;
            n_acc++;
            if (__builtin_expect(((x3c.l0 & mlo) | (x3c.l1 & mhi)) == 0u, 0)) {
              const fe a = d_materialize_a(S, NW, w);
              meta_set(cur, (u32)i, 0x4000u);
              if (d_emit(ctl, out, cap, x3c, a, w, jf & 0xFFFFu)) {
                S[C_OFF * NW + w] = OFF_PARK; n_rst++;
              } else {
                S[C_OFF * NW + w] = OFF_PEND; n_def++;
              }
            } else {
              u32 meta = d_branchk(x3c);
              const u32 len = S[C_LLO * NW + w] + 1u;
              S[C_LLO * NW + w] = len;
              if (__builtin_expect(len == 0u, 0)) S[C_LHI * NW + w] += 1u;
              const u32 tag = d_cyc_tag(x3c), ph = len & (W109_CYC_PERIOD - 1u);
              if (__builtin_expect(len == llo && S[C_LHI * NW + w] == lhi, 0)) {
                S[C_OFF * NW + w] = OFF_PARK; meta = 0x4000u; n_mxl++;
              } else if (__builtin_expect(ph == 0u, 0)) {
                S[C_CYC * NW + w] = tag;
              } else if (__builtin_expect(ph == W109_CYC_LAG && S[C_CYC * NW + w] == tag, 0)) {
                S[C_OFF * NW + w] = OFF_PARK; meta = 0x4000u; n_cyc++;
              }
              if (need_fwd && __builtin_expect(meta != 0x4000u, 1)) {
                const fe nmx = d_ldm3(MXY, meta * MXY_STRIDE);
                ndx = d_msub(nmx, x3c, P);
                if (__builtin_expect(d_iszero(ndx), 0)) {
                  meta = 0x4000u; S[C_OFF * NW + w] = OFF_PARK; n_rst++; ndx = ONE;
                }
              }
              meta_set(cur, (u32)i, meta);
            }
          }
        }
        if (need_fwd) {
          if (i > 0) st_pref(cur, (u32)(i - 1), ndx);
          else next_acc = ndx;
        }
      }
      if (need_fwd) {
        fe acc = next_acc;
        #pragma unroll
        for (u32 i = 1u; i < WS96_B_BANK; ++i) {
          const fe ndx = ld_pref(cur, i - 1u);
          st_pref(cur, i - 1u, acc);
          acc = d_mm_lazy(acc, ndx, P, N0);
        }
        publish_acc(cur, acc);
      }
    } else {
      if (s + 1u < steps) invert_bank(nxt);
    }
    __syncthreads();
  }
  if (wid < WS96_W_WALK) {
    atomicAdd(&ctl->acc, (unsigned long long)n_acc);
    if (n_rst) atomicAdd(&ctl->rst, (unsigned long long)n_rst);
    if (n_rej) atomicAdd(&ctl->rej, (unsigned long long)n_rej);
    if (n_def) atomicAdd(&ctl->def, (unsigned long long)n_def);
    if (n_cyc) atomicAdd(&ctl->cyc, (unsigned long long)n_cyc);
    if (n_mxl) atomicAdd(&ctl->mxl, (unsigned long long)n_mxl);
  }
}
#endif

/* ------------------------- test kernels ------------------------------ */
#define FT_IN 16
#define FT_NFE 14            /* number of 4-word results */
#define FT_OUT (FT_NFE * 4 + 4)
__global__ void k_ftest(const u32 *in, u32 *out, int n, DevConst C) {
  const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= n) return;
  const u32 *q = in + (size_t)i * FT_IN;
  u32 *o = out + (size_t)i * FT_OUT;
  const fe a = d_ldm(q, 0u), b = d_ldm(q, 4u), sa = d_ldm(q, 8u), sb = d_ldm(q, 12u);
  const fe P = C.p, N = C.n;
  const u32 N0 = C.n0;
  const fe ap =
#ifdef W109_R96
      a, bp = b;                                        /* W109_R96 requires reduced inputs < p */
#else
      d_add4(a, P), bp = d_add4(b, P);                  /* lazy representatives in [p, 2p) */
#endif
  d_stm(o, 0u, d_mm(a, b, P, N0));
  d_stm(o, 4u, d_madd(a, b, P));
  d_stm(o, 8u, d_msub(a, b, P));
  d_stm(o, 12u, d_finv(a, P, N0, C.pm2, C.npairs));
  d_stm(o, 16u, d_mred(d_mm_lazy(d_mm_lazy(a, b, P, N0), d_mm_lazy(b, b, P, N0), P, N0), P));
  d_stm(o, 20u, d_madd(sa, sb, N));
  d_stm(o, 24u, d_mneg(sa, N));
  d_stm(o, 28u, d_mneg(a, P));
  fe cx = a, y = b, s = sa;
  u32 neg = 0u;
  d_canon(cx, y, s, neg, C);
  d_stm(o, 32u, y);
  d_stm(o, 36u, s);
  d_stm(o, 40u, d_mred(d_msqr_lazy_fast(a, P, N0), P));     /* dedicated squaring */
  d_stm(o, 44u, d_mred(d_msqr_lazy_fast(ap, P, N0), P));    /* ... on a lazy input */
  d_stm(o, 48u, d_mred(d_mm_lazy(ap, bp, P, N0), P));       /* generic product on lazy inputs */
  d_stm(o, 52u, d_mm(a, a, P, N0));                         /* generic product as a squaring */
  o[56] = d_branchk(a);
  o[57] = neg;
  o[58] = (((a.l0 & C.dpm_lo) | (a.l1 & C.dpm_hi)) == 0u) ? 1u : 0u;
  o[59] = d_eq(a, b) ? 1u : 0u;
}
__global__ void k_ectest(const u32 *in, u32 *out, int n, DevConst C) {
  const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= n) return;
  const u32 *q = in + (size_t)i * 16;
  fe x3, y3;
  d_ec_add(d_ldm(q, 0u), d_ldm(q, 4u), d_ldm(q, 8u), d_ldm(q, 12u), C.p, C.n0, C.pm2, C.npairs, x3, y3);
  d_stm(out + (size_t)i * 8, 0u, x3);
  d_stm(out + (size_t)i * 8, 4u, y3);
}
/* in: x[4] y[4] a[4] off pad[3]; out: code k pad pad x[4] y[4] a[4]
 * code: 3 degenerate, 0 reject, 1 accept (+4 if the new point is a DP) */
__global__ void k_steptest(const u32 *in, u32 *out, const u32 *MXY, const u32 *MC, int n, DevConst C) {
  const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= n) return;
  const u32 *q = in + (size_t)i * 16;
  u32 *o = out + (size_t)i * 16;
  fe x = d_ldm(q, 0u), y = d_ldm(q, 4u), a = d_ldm(q, 8u);
  const u32 off = q[12];
  const fe P = C.p;
  const u32 N0 = C.n0;
  const u32 k = (d_branchk(x) + off) & W109_STEPMASK;
  const fe mx = d_ldm3(MXY, k * MXY_STRIDE), my = d_ldm3(MXY, k * MXY_STRIDE + MXY_YOFF);
  const fe dd = d_msub(mx, x, P);
  u32 code;
  if (d_iszero(dd)) code = 3u;
  else {
    const fe di = d_finv(dd, P, N0, C.pm2, C.npairs);
    fe lam, x3, x3c;
    d_step_x3(x, y, mx, my, di, P, N0, lam, x3);
    const u32 r_add = d_canon_x(x3, x3c, C);
    if (d_branchk(x3c) == k) code = 0u;
    else {
      d_step_fin(lam, x, x3, r_add, y, a, d_ldm3(MC, k * MC_STRIDE), C);
      x = x3c;
      code = 1u | ((((x3c.l0 & C.dpm_lo) | (x3c.l1 & C.dpm_hi)) == 0u) ? 4u : 0u);
    }
  }
  o[0] = code; o[1] = k; o[2] = 0u; o[3] = 0u;
  d_stm(o, 4u, x); d_stm(o, 8u, y); d_stm(o, 12u, a);
}
__global__ void k_rtest(u32 *S, u32 NW) {
  const u32 w = blockIdx.x * blockDim.x + threadIdx.x;
  if (w >= NW) return;
  d_restart(S, NW, w);
}

/* Mixed Jacobian (X,Y,Z) + affine (qx,qy) addition (zero doublings, works for any curve a).
 * Sets deg=1 on P==Q (rare 2^-96 case handled by CPU fallback). */
__device__ __forceinline__ void d_jac_add_aff(fe &X, fe &Y, fe &Z, u32 &inf, u32 &deg,
                                              fe qx, fe qy, fe P, u32 N0, fe ONE) {
  if (deg) return;
  if (inf) { X = qx; Y = qy; Z = ONE; inf = 0u; return; }
  const fe Z2 = d_mred(d_msqr_lazy(Z, P, N0), P);
  const fe U2 = d_mm(qx, Z2, P, N0);
  const fe S2 = d_mm(qy, d_mm(Z, Z2, P, N0), P, N0);
  const fe H = d_msub(U2, X, P);
  const fe R = d_msub(S2, Y, P);
  if (d_iszero(H)) {
    if (d_iszero(R)) deg = 1u;
    else inf = 1u;
    return;
  }
  const fe H2 = d_mred(d_msqr_lazy(H, P, N0), P);
  const fe H3 = d_mm(H, H2, P, N0);
  const fe U1H2 = d_mm(X, H2, P, N0);
  const fe X3 = d_msub(d_msub(d_mred(d_msqr_lazy(R, P, N0), P), H3, P), d_madd(U1H2, U1H2, P), P);
  const fe Y3 = d_msub(d_mm(R, d_msub(U1H2, X3, P), P, N0), d_mm(Y, H3, P, N0), P);
  const fe Z3 = d_mm(Z, H, P, N0);
  X = X3; Y = Y3; Z = Z3;
}
__device__ __forceinline__ u32 d_fe_bit(fe v, u32 k) {
  const u32 w = (k < 32u) ? v.l0 : (k < 64u) ? v.l1 : (k < 96u) ? v.l2 : v.l3;
  return (w >> (k & 31u)) & 1u;
}
/* 1-shot GPU start-point init: computes S_w = a_w*G + b_w*Q directly into SoA dS
 * using precomputed 2^k*G and 2^k*Q tables. Bit-identical to w109_walker_init. */
__global__ void k_init_walkers(u32 *S, const u32 *A, const u32 *B, const u32 *PG, const u32 *PQ,
                               u32 *deg_list, u32 *deg_cnt, u32 NW, u32 nbits, u32 haveQ) {
  const u32 w = blockIdx.x * blockDim.x + threadIdx.x;
  if (w >= NW) return;
  const fe P = dC.p, ONE = dC.one, E = dC.pm2;
  const u32 N0 = dC.n0, NPAIR = dC.npairs;
  const fe sa = d_ldm(A, w * 4u);
  const fe sb = haveQ ? d_ldm(B, w * 4u) : fe_make(0u, 0u, 0u, 0u);
  fe X = fe_make(0u, 0u, 0u, 0u), Y = X, Z = ONE;
  u32 inf = 1u, deg = 0u;
  for (u32 k = 0u; k < nbits; k++) {
    if (d_fe_bit(sa, k))
      d_jac_add_aff(X, Y, Z, inf, deg, d_ldm(PG, k * 8u), d_ldm(PG, k * 8u + 4u), P, N0, ONE);
    if (haveQ && d_fe_bit(sb, k))
      d_jac_add_aff(X, Y, Z, inf, deg, d_ldm(PQ, k * 8u), d_ldm(PQ, k * 8u + 4u), P, N0, ONE);
  }
  if (deg || inf) {
    const u32 idx = atomicAdd(deg_cnt, 1u);
    if (idx < NW) deg_list[idx] = w;
    return;
  }
  const fe zi = d_finv(Z, P, N0, E, NPAIR);
  const fe zi2 = d_mred(d_msqr_lazy(zi, P, N0), P);
  const fe sx = d_mm(X, zi2, P, N0);
  const fe sy = d_mm(Y, d_mm(zi, zi2, P, N0), P, N0);
  d_st3(S, NW, w, C_SX, sx); d_st3(S, NW, w, C_SY, sy); d_st3(S, NW, w, C_SA, sa);
  fe x = sx, y = sy;
#ifdef W109_R96
  const u32 sym = d_canon_pt(x, y, dC);
  S[C_JF * NW + w] = sym << 17;
  d_st3(S, NW, w, C_X, x); d_st3(S, NW, w, C_Y, y);
  d_st3(S, NW, w, C_A, sa); d_st3(S, NW, w, C_A1, fe_make(0u, 0u, 0u, 0u));
#else
  S[C_JF * NW + w] = 0u;
  fe a = sa;
  u32 sym = 0u;
  d_canon(x, y, a, sym, dC);
  a = d_pack_sym(a, sym);
  d_st3(S, NW, w, C_X, x); d_st3(S, NW, w, C_Y, y); d_st(S, NW, w, C_A, a);
#endif
  S[C_OFF * NW + w] = 0u; S[C_LLO * NW + w] = 0u; S[C_LHI * NW + w] = 0u;
  S[C_CYC * NW + w] = d_cyc_tag(x);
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
  for (u32 i = 0; i < 4; i++) hS[(size_t)(col + i) * NW + w] = (u32)(v >> (32 * i));
}
static inline u128 get_col(const u32 *hS, u32 NW, u32 w, u32 col) {
  u128 v = 0;
  for (u32 i = 0; i < 4; i++) v |= (u128)hS[(size_t)(col + i) * NW + w] << (32 * i);
  return v;
}
#ifdef W109_R96
static inline void to3(u128 v, u32 *o) {
  o[0] = (u32)v; o[1] = (u32)(v >> 32); o[2] = (u32)(v >> 64);
}
static inline void put_col3(u32 *hS, u32 NW, u32 w, u32 col, u128 v) {
  for (u32 i = 0; i < 3; i++) hS[(size_t)(col + i) * NW + w] = (u32)(v >> (32 * i));
}
static inline u128 get_col3(const u32 *hS, u32 NW, u32 w, u32 col) {
  u128 v = 0;
  for (u32 i = 0; i < 3; i++) v |= (u128)hS[(size_t)(col + i) * NW + w] << (32 * i);
  return v;
}
#else
#define to3      to4
#define put_col3 put_col
#define get_col3 get_col
#endif
static const u128 BIT127 = (u128)1 << 127;
static const u128 SYM_MASK = ((u128)7 << 125);
static inline u128 host_pack_sym(u128 a, int sym) {
  return (a & ~SYM_MASK) | ((u128)((sym >> 1) & 3) << 125) | ((sym & 1) ? BIT127 : (u128)0);
}
static inline int host_unpack_sym(u128 a) {
  return (((int)((a >> 125) & 3)) << 1) | (int)(a >> 127);
}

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
static void get_geometry(u32 *T, u32 *W, u32 *it) {
  *T = env_u32("PRE_T", 65536); *W = env_u32("PRE_W", 32); *it = env_u32("PRE_IT", 64);
  if (*T == 0 || *W == 0 || (u64)*T * (u64)*W > (u64)W109_WMAX) {
    fprintf(stderr, "rho109: need PRE_T*PRE_W in 1..%u (the id has a 21-bit w field)\n", W109_WMAX);
    exit(2);
  }
  if (*it == 0 || *it > 1024) { fprintf(stderr, "rho109: PRE_IT must be 1..1024\n"); exit(2); }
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
  C.p = fe_of(c->p); C.p_half = fe_of((c->p - 1) >> 1); C.n = fe_of(c->n); C.one = fe_of(c->fp.one); C.pm2 = fe_of(e);
  C.omega = fe_of(c->omega); C.omega2 = fe_of(c->omega2);
  C.lam1_m = fe_of(c->glv6 ? w109_mm(&c->fn, c->lam, c->fn.r2) : (u128)0);
  C.lam2_m = fe_of(c->glv6 ? w109_mm(&c->fn, c->lam2, c->fn.r2) : (u128)0);
  C.n0_n = (u32)c->fn.n0;
  C.glv6 = c->glv6 ? 1u : 0u;
  C.Dx = fe_of(c->Dx); C.Dy = fe_of(c->Dy);
  C.D2x = fe_of(D2.inf ? (u128)0 : D2.x); C.D2y = fe_of(D2.inf ? (u128)0 : D2.y);
  C.d2inf = D2.inf ? 1u : 0u;
  C.delta = fe_of(c->delta);
  C.n0 = (u32)c->fp.n0;                  /* low half of -p^-1 mod 2^64 */
  C.npairs = (u32)((bits + 1) / 2);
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
};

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
  g->blk = env_u32("PRE_BLK", 64);
  if (g->blk == 0 || g->blk > 1024) { fprintf(stderr, "rho109: PRE_BLK must be 1..1024\n"); exit(2); }
  g->node = node; g->flags = flags; g->dpb = dpb;
  g->dS = dmalloc<u32>((size_t)g->NW * NCOL);
  g->dP = dmalloc<u32>((size_t)g->NW * NPRE);
  g->dMXY = dmalloc<u32>((size_t)W109_NSTEPS * MXY_STRIDE);
  g->dMC = dmalloc<u32>((size_t)W109_NSTEPS * MC_STRIDE);
  g->dO = dmalloc<u32>((size_t)g->capAlloc * REC_WORDS);
  g->dCtl = dmalloc<Ctl>(1);
  g->hS = (u32 *)malloc((size_t)g->NW * NCOL * 4);
  g->hO = (u32 *)malloc((size_t)g->capAlloc * REC_WORDS * 4);
  if (!g->hS || !g->hO) { fprintf(stderr, "rho109: out of host memory\n"); exit(1); }
  std::vector<u32> mxy((size_t)W109_NSTEPS * MXY_STRIDE), mc((size_t)W109_NSTEPS * MC_STRIDE);
  for (u32 k = 0; k < W109_NSTEPS; k++) {
    to4(c->Mx[k], &mxy[(size_t)k * MXY_STRIDE]); to4(c->My[k], &mxy[(size_t)k * MXY_STRIDE + MXY_YOFF]);
    to4(c->Mc[k], &mc[(size_t)k * MC_STRIDE]);
  }
  CK(cudaMemcpy(g->dMXY, mxy.data(), mxy.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(g->dMC, mc.data(), mc.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemset(g->dP, 0, (size_t)g->NW * NPRE * 4));
  g->C = make_const(c, dpb, T, W, iters, g->capAlloc);
  CK(cudaMemcpyToSymbol(dC, &g->C, sizeof(DevConst)));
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
#ifdef W109_R96
  static int use_ws_env = -1;
  if (use_ws_env < 0) use_ws_env = getenv("PRE_WS") ? atoi(getenv("PRE_WS")) : 1;
  const bool use_ws = (use_ws_env != 0) && ws_is_bn96(g->C.p) &&
                      (g->W == 2u * WS96_B_BANK) && ((g->T % WS96_WALK_T) == 0u);
  if (use_ws) {
    static std::mutex attr_mu;
    static bool attr_done[64] = {};
    int dev = 0; CK(cudaGetDevice(&dev));
    {
      std::lock_guard<std::mutex> lk(attr_mu);
      if (dev < 0 || dev >= 64 || !attr_done[dev]) {
        CK(cudaFuncSetAttribute(k_pwalk_ws_bn96, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)WS96_SMEM_BYTES));
        if (dev >= 0 && dev < 64) attr_done[dev] = true;
      }
    }
    k_pwalk_ws_bn96<<<g->T / WS96_WALK_T, WS96_THREADS, WS96_SMEM_BYTES>>>(g->dS, g->dMXY, g->dMC, g->dCtl, g->dO);
  } else
#endif
  {
    const u32 grid = (g->T + g->blk - 1) / g->blk;
    k_pwalk<<<grid, g->blk>>>(g->dS, g->dP, g->dMXY, g->dMC, g->dCtl, g->dO);
  }
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  CK(cudaMemcpy(h, g->dCtl, sizeof(Ctl), cudaMemcpyDeviceToHost));
#ifdef W109_R96
  if (use_ws && (h->rst || h->cyc || h->mxl)) {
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
  const int sym = host_unpack_sym(a);
  a &= ~SYM_MASK;
  if (w_out) *w_out = o[8];
  if (j_out) *j_out = o[9];
  return w109_dprec_make(x, g->dpb, W109_ID_ENC(g->node, o[8], o[9], g->flags), a, sym);
}
static u32 pick_cap(u32 NW, u32 iters, unsigned dpb) {
  const u64 total = (u64)NW * iters;
  u64 cap = 8 * (total >> dpb) + 65536;
  if (cap > ((u64)1 << 22)) cap = (u64)1 << 22;
  if (cap > total) cap = total;
  return (u32)cap;
}

/* ------------------------ walker <-> SoA ------------------------------ */
static void pack_walker(const w109_ctx *c, u32 *hS, u32 NW, u32 w, const w109_walker *wk) {
  put_col3(hS, NW, w, C_X, wk->x);
  put_col3(hS, NW, w, C_Y, wk->y);
#ifdef W109_R96
  {
    const int rot = (wk->neg >> 1) & 3, neg = wk->neg & 1;
    const int rot_inv = (rot == 0) ? 0 : (3 - rot);
    const u128 a0 = w109_sym_mul(c, (rot_inv << 1) | neg, wk->a);
    put_col3(hS, NW, w, C_A, a0);
    put_col3(hS, NW, w, C_A1, (u128)0);
  }
  hS[(size_t)C_JF * NW + w] = (wk->j & 0xFFFFu) | (wk->sinf ? 0x10000u : 0u) | (((u32)wk->neg & 7u) << 17);
#else
  (void)c;
  put_col(hS, NW, w, C_A, host_pack_sym(wk->a, wk->neg));
  hS[(size_t)C_JF * NW + w] = (wk->j & 0xFFFFu) | (wk->sinf ? 0x10000u : 0u);
#endif
  put_col3(hS, NW, w, C_SX, wk->sx);
  put_col3(hS, NW, w, C_SY, wk->sy);
  put_col3(hS, NW, w, C_SA, wk->sa);
  hS[(size_t)C_OFF * NW + w] = wk->alive ? wk->off : OFF_DEAD;
  hS[(size_t)C_LLO * NW + w] = (u32)wk->len;
  hS[(size_t)C_LHI * NW + w] = (u32)(wk->len >> 32);
  hS[(size_t)C_CYC * NW + w] = wk->cyc;
}
/* 0 = device state equals the host walker */
static int cmp_walker(const w109_ctx *c, const u32 *hS, u32 NW, u32 w, const w109_walker *wk) {
  const u32 off = hS[(size_t)C_OFF * NW + w];
  const int alive = off != OFF_DEAD;
  if (alive != (wk->alive != 0)) return 1;
  if (!alive) return 0;
  if (off == OFF_PEND) return 2;
  const u64 len = (u64)hS[(size_t)C_LLO * NW + w] | ((u64)hS[(size_t)C_LHI * NW + w] << 32);
  const u32 jf = hS[(size_t)C_JF * NW + w];
#ifdef W109_R96
  const int sym = (int)((jf >> 17) & 7u);
  const u128 a0 = get_col3(hS, NW, w, C_A);
  const u128 a1 = get_col3(hS, NW, w, C_A1);
  const u128 a = w109_sym_mul(c, sym, w109_sc_add(c, a0, c->glv6 ? w109_sc_mul(c, a1, c->lam) : (u128)0));
#else
  (void)c;
  u128 a = get_col(hS, NW, w, C_A);
  const int sym = host_unpack_sym(a);
  a &= ~SYM_MASK;
#endif
  if (get_col3(hS, NW, w, C_X) != wk->x) return 3;
  if (get_col3(hS, NW, w, C_Y) != wk->y) return 4;
  if (a != wk->a) return 5;
  if (sym != wk->neg) return 6;
  if (get_col3(hS, NW, w, C_SA) != wk->sa) return 9;
  if (off != wk->off) return 10;
  if (len != wk->len) return 11;
  if ((jf & 0xFFFFu) != wk->j) return 12;
  if (((jf >> 16) & 1u) != (u32)(wk->sinf ? 1 : 0)) return 13;
  if (hS[(size_t)C_CYC * NW + w] != wk->cyc) return 14;
  if (!wk->sinf) {
    if (get_col3(hS, NW, w, C_SX) != wk->sx) return 7;
    if (get_col3(hS, NW, w, C_SY) != wk->sy) return 8;
  }
  return 0;
}

/* --------------------- start points (GPU-accelerated) ----------------- */
struct ScalarInitCtx {
  const w109_ctx *c; u64 seed; u32 node, flags; u32 *hA, *hB; int haveQ;
};
static void scalar_init_one(void *vp, size_t w) {
  ScalarInitCtx *sc = (ScalarInitCtx *)vp;
  u128 aw, bw;
  w109_slot_scalars(sc->c, sc->seed, sc->node, (u32)w, sc->flags, &aw, &bw);
  to4(aw, sc->hA + w * 4);
  if (sc->haveQ) to4(bw, sc->hB + w * 4);
}
static void init_walkers(Gpu *g, const w109_ctx *c, const w109_pt *Q, u64 seed) {
  const double t0 = now_s();
  const u32 NW = g->NW;
  const int haveQ = (Q != NULL && !(g->flags & W109_FLAG_TABLE)) ? 1 : 0;
  u32 nbits = 0;
  while (nbits < 128u && (c->n >> nbits) != 0) nbits++;
  std::vector<u32> hA((size_t)NW * 4), hB(haveQ ? (size_t)NW * 4 : 4);
  ScalarInitCtx sc;
  sc.c = c; sc.seed = seed; sc.node = g->node; sc.flags = g->flags;
  sc.hA = hA.data(); sc.hB = hB.data(); sc.haveQ = haveQ;
  par_for(NW, 2048, scalar_init_one, &sc);

  std::vector<u32> hPG((size_t)nbits * 8, 0u), hPQ((size_t)nbits * 8, 0u);
  w109_pt curG = w109_G(c), curQ = haveQ ? *Q : w109_pt_inf();
  for (u32 k = 0; k < nbits; k++) {
    to4(curG.x, &hPG[(size_t)k * 8]); to4(curG.y, &hPG[(size_t)k * 8 + 4]);
    curG = w109_ec_dbl(c, curG);
    if (haveQ) {
      to4(curQ.x, &hPQ[(size_t)k * 8]); to4(curQ.y, &hPQ[(size_t)k * 8 + 4]);
      curQ = w109_ec_dbl(c, curQ);
    }
  }
  u32 *dA = dmalloc<u32>((size_t)NW * 4);
  u32 *dB = dmalloc<u32>(haveQ ? (size_t)NW * 4 : 1);
  u32 *dPG = dmalloc<u32>((size_t)nbits * 8);
  u32 *dPQ = dmalloc<u32>((size_t)nbits * 8);
  u32 *dDeg = dmalloc<u32>(NW);
  u32 *dDegCnt = dmalloc<u32>(1);
  CK(cudaMemcpy(dA, hA.data(), (size_t)NW * 16, cudaMemcpyHostToDevice));
  if (haveQ) CK(cudaMemcpy(dB, hB.data(), (size_t)NW * 16, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dPG, hPG.data(), (size_t)nbits * 32, cudaMemcpyHostToDevice));
  if (haveQ) CK(cudaMemcpy(dPQ, hPQ.data(), (size_t)nbits * 32, cudaMemcpyHostToDevice));
  CK(cudaMemset(dDegCnt, 0, sizeof(u32)));
  k_init_walkers<<<(NW + 255u) / 256u, 256u>>>(g->dS, dA, dB, dPG, dPQ, dDeg, dDegCnt, NW, nbits, (u32)haveQ);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  u32 nDeg = 0, dead = 0;
  CK(cudaMemcpy(&nDeg, dDegCnt, sizeof(u32), cudaMemcpyDeviceToHost));
  if (nDeg > 0) {
    if (nDeg > NW) nDeg = NW;
    std::vector<u32> hDeg(nDeg);
    CK(cudaMemcpy(hDeg.data(), dDeg, (size_t)nDeg * 4, cudaMemcpyDeviceToHost));
    gpu_download_state(g);
    for (u32 i = 0; i < nDeg; i++) {
      const u32 w = hDeg[i];
      w109_walker wk;
      w109_walker_init(c, Q, seed, g->node, w, g->flags, &wk);
      if (!wk.alive) dead++;
      pack_walker(c, g->hS, NW, w, &wk);
    }
    gpu_upload_state(g);
  }
  CK(cudaFree(dA)); CK(cudaFree(dB)); CK(cudaFree(dPG)); CK(cudaFree(dPQ));
  CK(cudaFree(dDeg)); CK(cudaFree(dDegCnt));
  fprintf(stderr, "rho109: %u start points in %.2fs on GPU (%u degenerate fallback, %u dead at init)\n",
          NW, now_s() - t0, nDeg, dead);
}

static void setup_run(Gpu *g, const w109_ctx *c, const w109_pt *Q, u64 seed, u32 node, u32 flags,
                      unsigned dpb) {
  u32 T, W, it;
  get_geometry(&T, &W, &it);
  gpu_alloc(g, c, T, W, it, pick_cap(T * W, it, dpb), dpb, node, flags);
  const u32 grid = (T + g->blk - 1) / g->blk;
  fprintf(stderr,
          "rho109: curve=%s node=%u epoch=%u T=%u W=%u iters=%u (NW=%u, %u blocks x %u threads) dpb=%u cap=%u "
          "seed=0x%llx r=%u (step table %u KB)%s\n",
          c->name, node, W109_FLAGS_EPOCH(flags), T, W, it, g->NW, grid, g->blk, dpb, g->capAlloc,
          (unsigned long long)seed, W109_NSTEPS, W109_NSTEPS * 48u / 1024u,
          (flags & W109_FLAG_TABLE) ? " TABLE-MODE" : "");
  if (g_sms > 0 && grid < 4u * (u32)g_sms)
    fprintf(stderr, "rho109: WARNING: only %u blocks for %d SMs -- the GPU is under-occupied; "
                    "use the production geometry (PRE_T=65536 PRE_W=32)\n", grid, g_sms);
  init_walkers(g, c, Q, seed);
}

/* ------------------------ production / bench loop --------------------- */
#define RATE_MIN_RECORDS 20000ull     /* 1/sqrt(N) = 0.7%: 3% is > 4 sigma */
#define RATE_TOLERANCE 0.03

static int run_loop(Gpu *g, FILE *f, double max_seconds, double stats_period, const char *tag, int check_rate) {
  std::vector<uint8_t> enc;
  u64 steps = 0, dps = 0, rst = 0, def = 0, rej = 0, cyc = 0, mxl = 0, launches = 0;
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
      enc.resize((size_t)n * W109_DPREC_SIZE);
      for (u32 i = 0; i < n; i++) {
        const struct dprec r = dev_rec(g, g->hO + (size_t)i * REC_WORDS, NULL, NULL);
        w109_dprec_encode(&r, &enc[(size_t)i * W109_DPREC_SIZE]);
      }
      if (fwrite(enc.data(), W109_DPREC_SIZE, n, f) != n) { perror("rho109: write"); rc = 1; break; }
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
            "deferred=%llu\n",
            tag, el, (double)steps, el > 0 ? (double)steps / el / 1e9 : 0.0, el > 0 ? att / el / 1e9 : 0.0,
            (unsigned long long)rej, (unsigned long long)dps, el > 0 ? (double)dps / el : 0.0,
            el > 0 ? (double)dps / el * dpw / 1e9 : 0.0, ratio, (unsigned long long)rst,
            (unsigned long long)cyc, (unsigned long long)mxl, (unsigned long long)def);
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
    to4(va[i], &in[(size_t)i * FT_IN]); to4(vb[i], &in[(size_t)i * FT_IN + 4]);
    to4(vsa[i], &in[(size_t)i * FT_IN + 8]); to4(vsb[i], &in[(size_t)i * FT_IN + 12]);
  }
  u32 *din = dmalloc<u32>(in.size()), *dout = dmalloc<u32>(out.size());
  CK(cudaMemcpy(din, in.data(), in.size() * 4, cudaMemcpyHostToDevice));
  k_ftest<<<(n + 255) / 256, 256>>>(din, dout, n, C);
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
    u128 cx = a, y = b, s = sa;
    int neg = 0;
    w109_canon(c, &cx, &y, &s, &neg);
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
    to4(A.x, &in[(size_t)i * 16]); to4(A.y, &in[(size_t)i * 16 + 4]);
    to4(B.x, &in[(size_t)i * 16 + 8]); to4(B.y, &in[(size_t)i * 16 + 12]);
  }
  u32 *din = dmalloc<u32>(in.size()), *dout = dmalloc<u32>(out.size());
  CK(cudaMemcpy(din, in.data(), in.size() * 4, cudaMemcpyHostToDevice));
  k_ectest<<<(m + 255) / 256, 256>>>(din, dout, m, C);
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
      w109_canon(c, &x, &y, &a, &neg);
      off = (k - w109_branchk(x)) & W109_STEPMASK;
    } else {
      w109_pt Pt;
      do { a = rnd_scalar(c, &st); Pt = w109_ec_mul(c, a, G); } while (Pt.inf);
      x = Pt.x; y = Pt.y;
      w109_canon(c, &x, &y, &a, &neg);
      if ((i & 3) == 1) off = (u32)(w109_sm64(&st) & W109_STEPMASK);
    }
    vx[i] = x; vy[i] = y; va[i] = a; vneg[i] = neg; voff[i] = off;
    to4(x, &in[(size_t)i * 16]); to4(y, &in[(size_t)i * 16 + 4]);
    to4(host_pack_sym(a, neg), &in[(size_t)i * 16 + 8]);
    in[(size_t)i * 16 + 12] = off;
  }
  u32 *din = dmalloc<u32>(in.size()), *dout = dmalloc<u32>(out.size());
  CK(cudaMemcpy(din, in.data(), in.size() * 4, cudaMemcpyHostToDevice));
  k_steptest<<<(m + 255) / 256, 256>>>(din, dout, dMXY, dMC, m, C);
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
        from4(o + 12) != host_pack_sym(a, neg))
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
    pack_walker(c, g.hS, NW, w, &wk[w]);
  }
  gpu_upload_state(&g);
  k_rtest<<<(NW + 63) / 64, 64>>>(g.dS, NW);
  CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
  gpu_download_state(&g);
  long bad = 0, dead = 0;
  for (u32 w = 0; w < NW; w++) {
    w109_walker_restart(c, &wk[w]);
    if (!wk[w].alive) dead++;
    const int r = cmp_walker(c, g.hS, NW, w, &wk[w]);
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
    pack_walker(c, g.hS, NW, w, &wk[w]);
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
      const int r = cmp_walker(c, g.hS, NW, w, &wk[w]);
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

static int ft_init(const w109_ctx *c, const w109_pt *Q) {
  const u32 NW = 4096;
  Gpu g;
  gpu_alloc(&g, c, NW, 1, 1, 16, FT_DPB, 3, W109_FLAGS(0, 2));
  init_walkers(&g, c, Q, 0x12345678ULL);
  gpu_download_state(&g);
  long bad = 0;
  for (u32 w = 0; w < NW; w++) {
    w109_walker wk;
    w109_walker_init(c, Q, 0x12345678ULL, 3, w, W109_FLAGS(0, 2), &wk);
    const int r = cmp_walker(c, g.hS, NW, w, &wk);
    if (r) { if (bad < 5) fprintf(stderr, "fieldtest:   gpu-init mismatch w=%u field=%d\n", w, r); bad++; }
  }
  gpu_free(&g);
  printf("fieldtest[gpu-init]: %u walkers, %ld mismatches\n", NW, bad);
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
  fail |= ft_init(&c, &Q);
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
  int replay;
  std::atomic<u64> bad_rel, bad_replay;
};
/* relation check always; full host replay when vc->replay is set */
static void ver_one(void *vp, size_t i) {
  VerCtx *v = (VerCtx *)vp;
  const struct dprec *r = &v->recs[i];
  if (!w109_check_relation(v->c, v->Q, v->seed, v->dpb, r)) {
    const u64 nb = v->bad_rel.fetch_add(1);
    if (nb < 8)
      fprintf(stderr, "selftest: RELATION CHECK FAILED id=%016llx node=%u w=%u j=%u key=%016llx\n",
              (unsigned long long)r->id, W109_ID_NODE(r->id), W109_ID_W(r->id), W109_ID_J(r->id),
              (unsigned long long)r->key);
    return;
  }
  if (v->replay && !w109_check_record(v->c, v->Q, v->seed, v->dpb, r)) {
    const u64 nb = v->bad_replay.fetch_add(1);
    if (nb < 8)
      fprintf(stderr, "selftest: REPLAY MISMATCH id=%016llx node=%u w=%u j=%u key=%016llx\n",
              (unsigned long long)r->id, W109_ID_NODE(r->id), W109_ID_W(r->id), W109_ID_J(r->id),
              (unsigned long long)r->key);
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
static int mode_selftest(const char *params, unsigned dpb, double seconds, u32 flags, u64 rseed, int dev) {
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
  fprintf(stderr, "selftest: rng seed 0x%llx, planted d0=%s\n", (unsigned long long)rseed, w109_hex(d0, hb));
  Gpu g;
  setup_run(&g, &c, &Q, run_seed, node, flags, dpb);
  std::vector<int32_t> lastj(g.NW, -1);
  std::vector<struct dprec> pend, early, resv;
  VerCtx vc;
  vc.c = &c; vc.Q = &Q; vc.seed = run_seed; vc.dpb = dpb; vc.recs = NULL; vc.replay = 0;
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
    CK(cudaMemcpyToSymbol(dC, &g.C, sizeof(DevConst)));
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
  int has_node, has_dpb, has_seed, has_epoch, table, append;
  double seconds, max_seconds, stats;
  const char *out;
  const char *wait_target;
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
    if (i + 1 >= argc) { fprintf(stderr, "rho109: option %s needs a value\n", a); return 0; }
    const char *v = argv[++i];
    int ok = 1;
    if (!strcmp(a, "--out")) o->out = v;
    else if (!strcmp(a, "--wait-target")) o->wait_target = v;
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
          "  rho109 selftest  <params> [--dpb B (16)] [--seconds S] [--table-mode] [--seed S] [--epoch E] [--dev K]\n"
          "  rho109 walk      <params> <Qx> <Qy> --node N --seed S --dpb B --epoch E --out FILE|DIR [--table-mode]\n"
          "                   [--dev K] [--max-seconds T] [--stats SEC] [--append]  (Qx Qy may be \"- -\" with --table-mode;\n"
          "                   --append resumes an existing non-empty --out file, default refuses it to avoid dup trails)\n"
          "                   --node/--seed/--dpb/--epoch are REQUIRED; E < 2^18 must be NEW on every restart of a node;\n"
          "                   --out DIR writes DIR/node%%03u.e%%05u.dp\n"
          "  rho109 bench     <params> [--dpb B] [--seconds S] [--dev K]\n"
          "  geometry: env PRE_T (65536) PRE_W (32) PRE_IT (64); T*W <= 2^21.  built with r = %u step points\n",
          W109_NSTEPS);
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
    return mode_fieldtest(o.pos[0], (int)o.n, (int)o.dev);
  }
  if (!strcmp(mode, "selftest")) {
    if (o.npos != 1) { usage(); return 2; }
    const u64 rs = o.has_seed ? o.seed : ((u64)time(NULL) * 0x9E3779B97F4A7C15ULL) ^ (u64)getpid();
    return mode_selftest(o.pos[0], o.has_dpb ? (unsigned)o.dpb : 16u, o.seconds > 0 ? o.seconds : 60.0,
                         W109_FLAGS(o.table, o.epoch), rs, (int)o.dev);
  }
  if (!strcmp(mode, "bench")) {
    if (o.npos != 1) { usage(); return 2; }
    static w109_ctx c;
    if (w109_load_params(o.pos[0], &c) != 0) return 1;
    gpu_open((int)o.dev);
    u64 st = 0xBE9C4109ULL;
    const u128 d0 = rnd_scalar(&c, &st);
    const w109_pt Q = w109_ec_mul(&c, d0, w109_G(&c));
    Gpu g;
    setup_run(&g, &c, &Q, 0xBE9C4ULL, 0, 0, o.has_dpb ? (unsigned)o.dpb : W109_DPB_DEFAULT);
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
    if (!strcmp(o.pos[1], "-") && !strcmp(o.pos[2], "-")) {
      if (!o.table && !o.wait_target) {
        fprintf(stderr, "rho109: Q is required unless --table-mode or --wait-target is given\n");
        return 2;
      }
    } else {
      if (!w109_point_from_hex(&c, o.pos[1], o.pos[2], &Q)) {
        fprintf(stderr, "rho109: Q is not a valid point on %s\n", c.name);
        return 1;
      }
      haveQ = 1;
    }
    const char *outpath = w109_out_path(o.out, (unsigned)o.node, (unsigned)o.epoch, pathbuf, sizeof pathbuf);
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
        if (st.st_size % (off_t)W109_DPREC_SIZE != 0) {
          fprintf(stderr, "rho109: --append: %s size %lld is not a multiple of %d bytes (a prior run crashed "
                          "mid-record); truncate it to a record boundary before resuming.\n",
                  outpath, (long long)st.st_size, (int)W109_DPREC_SIZE);
          return 1;
        }
      }
    }
    gpu_open((int)o.dev);
    Gpu g;
    if (o.wait_target && !haveQ && !o.table) {
      /* Pre-warm GPU, allocate buffers, upload step table & (a_w, b_w, PG) BEFORE target arrives */
      u32 T, W, it;
      get_geometry(&T, &W, &it);
      gpu_alloc(&g, &c, T, W, it, pick_cap(T * W, it, (unsigned)o.dpb), (unsigned)o.dpb, (u32)o.node, flags);
      const u32 NW = g.NW;
      u32 nbits = 0;
      while (nbits < 128u && (c.n >> nbits) != 0) nbits++;
      std::vector<u32> hA((size_t)NW * 4), hB((size_t)NW * 4), hPG((size_t)nbits * 8, 0u);
      ScalarInitCtx sc;
      sc.c = &c; sc.seed = o.seed; sc.node = (u32)o.node; sc.flags = flags;
      sc.hA = hA.data(); sc.hB = hB.data(); sc.haveQ = 1;
      par_for(NW, 2048, scalar_init_one, &sc);
      w109_pt curG = w109_G(&c);
      for (u32 k = 0; k < nbits; k++) {
        to4(curG.x, &hPG[(size_t)k * 8]); to4(curG.y, &hPG[(size_t)k * 8 + 4]);
        curG = w109_ec_dbl(&c, curG);
      }
      u32 *dA = dmalloc<u32>((size_t)NW * 4), *dB = dmalloc<u32>((size_t)NW * 4);
      u32 *dPG = dmalloc<u32>((size_t)nbits * 8), *dPQ = dmalloc<u32>((size_t)nbits * 8);
      u32 *dDeg = dmalloc<u32>(NW), *dDegCnt = dmalloc<u32>(1);
      CK(cudaMemcpy(dA, hA.data(), (size_t)NW * 16, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(dB, hB.data(), (size_t)NW * 16, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(dPG, hPG.data(), (size_t)nbits * 32, cudaMemcpyHostToDevice));
      CK(cudaMemset(dDegCnt, 0, sizeof(u32)));
      fprintf(stderr, "rho109: node=%u dev=%u pre-warmed (NW=%u), waiting for target in %s ...\n",
              (unsigned)o.node, (unsigned)o.dev, NW, o.wait_target);
      while (!g_sig) {
        FILE *tf = fopen(o.wait_target, "r");
        if (tf) {
          char qx[256] = {0}, qy[256] = {0};
          int nf = fscanf(tf, "%255s %255s", qx, qy);
          fclose(tf);
          if (nf == 2 && w109_point_from_hex(&c, qx, qy, &Q)) {
            haveQ = 1;
            break;
          }
        }
        usleep(2000);
      }
      if (!haveQ) {
        CK(cudaFree(dA)); CK(cudaFree(dB)); CK(cudaFree(dPG)); CK(cudaFree(dPQ));
        CK(cudaFree(dDeg)); CK(cudaFree(dDegCnt));
        gpu_free(&g);
        return 0;
      }
      const double t_go = now_s();
      std::vector<u32> hPQ((size_t)nbits * 8, 0u);
      w109_pt curQ = Q;
      for (u32 k = 0; k < nbits; k++) {
        to4(curQ.x, &hPQ[(size_t)k * 8]); to4(curQ.y, &hPQ[(size_t)k * 8 + 4]);
        curQ = w109_ec_dbl(&c, curQ);
      }
      CK(cudaMemcpy(dPQ, hPQ.data(), (size_t)nbits * 32, cudaMemcpyHostToDevice));
      k_init_walkers<<<(NW + 255u) / 256u, 256u>>>(g.dS, dA, dB, dPG, dPQ, dDeg, dDegCnt, NW, nbits, 1u);
      CK(cudaGetLastError());
      CK(cudaDeviceSynchronize());
      u32 nDeg = 0;
      CK(cudaMemcpy(&nDeg, dDegCnt, sizeof(u32), cudaMemcpyDeviceToHost));
      if (nDeg > 0) {
        if (nDeg > NW) nDeg = NW;
        std::vector<u32> hDeg(nDeg);
        CK(cudaMemcpy(hDeg.data(), dDeg, (size_t)nDeg * 4, cudaMemcpyDeviceToHost));
        gpu_download_state(&g);
        for (u32 i = 0; i < nDeg; i++) {
          w109_walker wk;
          w109_walker_init(&c, &Q, o.seed, (u32)o.node, hDeg[i], flags, &wk);
          pack_walker(&c, g.hS, NW, hDeg[i], &wk);
        }
        gpu_upload_state(&g);
      }
      CK(cudaFree(dA)); CK(cudaFree(dB)); CK(cudaFree(dPG)); CK(cudaFree(dPQ));
      CK(cudaFree(dDeg)); CK(cudaFree(dDegCnt));
      fprintf(stderr, "rho109: node=%u target loaded + %u start points initialized on GPU in %.3fs!\n",
              (unsigned)o.node, NW, now_s() - t_go);
    } else {
      setup_run(&g, &c, haveQ ? &Q : NULL, o.seed, (u32)o.node, flags, (unsigned)o.dpb);
    }
    {
      /* run manifest (sidecar): written BEFORE the DP file exists so that a
       * tailing dpserver109 always finds it */
      w109_manifest mf;
      w109_manifest_fill(&mf, &c, haveQ ? &Q : NULL, o.table, o.seed, (unsigned)o.dpb, (unsigned)o.node,
                         (unsigned)o.epoch);
      if (w109_manifest_check(outpath, &mf, 1, NULL) < 0) {
        fprintf(stderr, "rho109: %s.manifest exists and belongs to a different run / node / epoch (see above); "
                        "refusing to append to %s\n", outpath, outpath);
        gpu_free(&g);
        return 1;
      }
      if (w109_manifest_write(outpath, &mf) != 0) {
        fprintf(stderr, "rho109: cannot write %s.manifest\n", outpath);
        gpu_free(&g);
        return 1;
      }
    }
    FILE *f = fopen(outpath, "ab");
    if (!f) { perror(outpath); gpu_free(&g); return 1; }
    setvbuf(f, NULL, _IOFBF, 1u << 20);
    fprintf(stderr, "rho109: walking, out=%s\n", outpath);
    int rc = run_loop(&g, f, o.max_seconds, o.stats, "rho109", 0);
    if (fflush(f) != 0 || ferror(f)) rc = 1;
    if (fclose(f) != 0) rc = 1;
    if (rc) fprintf(stderr, "rho109: write error on %s\n", outpath);
    gpu_free(&g);
    return rc;
  }
  usage();
  return 2;
}
