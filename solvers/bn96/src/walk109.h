/*
 * walk109.h -- header-only HOST library for the table-compatible parallel
 * Pollard rho (van Oorschot-Wiener) on ECCp-109 and small test curves.
 *
 * This header is the GOLDEN REFERENCE of the walk.  The CUDA kernel must
 * reproduce it bit-for-bit.  It compiles as C11 and as C++17.
 *
 * ============================ WALK SPECIFICATION ==========================
 * (revision 2: r = 2^STEP_BITS, short-cycle abandon, epoch in the slot.
 *  Records of revision 1 (r = 2048) are NOT compatible.  Every binary of a
 *  run -- GPU walker, CPU walker, server, converter -- must be built with the
 *  same W109_STEP_BITS.)
 *
 * Field representation
 *   Montgomery form with R = 2^128:  X^ = x*R mod p, always fully reduced in
 *   [0,p).  Every walk rule below is expressed on these Montgomery integers.
 *
 * Canonicalization (negation map)
 *   if Y^ > p - Y^ (integer compare)  then  Y^ <- p - Y^, a <- -a, s <- -s.
 *   Applied to every start point and after every accepted step.
 *
 * Step table (r = W109_NSTEPS = 2^W109_STEP_BITS, default 2^13 = 8192)
 *   splitmix64 seeded with SEED_STEPS = 0x109C0FFEE1090001.
 *   draw128() = (hi = next(), lo = next(), (hi<<64)|lo)   -- hi is drawn FIRST.
 *   c_k = draw128() mod n, redrawn while 0, k = 0..r-1;  M_k = c_k*G.
 *   Then DELTA = draw128() mod n (redrawn while 0);  D = DELTA*G.
 *
 * Branch function
 *   branchk(X^) = (unsigned)((((u64)X^ ^ (u64)(X^>>64)) * 0x9E3779B97F4A7C15)
 *                            >> (64 - STEP_BITS))
 *
 * One step (state: canonical point X, offset off, length len, cycle tag cyc)
 *   k = (branchk(X^.x) + off) & (r-1)
 *   if X^.x == M_k.x                -> degenerate: restart walker
 *   W = X + M_k (affine add)
 *   if branchk(W^.x) == k           -> REJECT: state unchanged, off++;
 *                                      if off reaches r -> restart walker
 *   else ACCEPT: X <- canon(W), a <- a + c_k (before the canon flip),
 *                off <- 0, len++
 *   after an ACCEPT, in this order:
 *     if (low64(X^.x) & ((1<<DPB)-1)) == 0 -> distinguished point: emit, restart
 *     else if len > MAXLEN = 16<<DPB       -> restart (trail abandoned)
 *     else, with ph = len mod CYC_PERIOD (2048) and
 *                tag(X) = low32(X^.x) ^ low32(X^.x >> 32):
 *        ph == 0                      -> cyc <- tag(X)
 *        ph == CYC_LAG (12) and cyc == tag(X)
 *                                     -> restart (trail abandoned: it sits in
 *                                        a fruitless cycle of period 2,4,6,12)
 *   At the start of a trail (len = 0) cyc <- tag(start point).
 *   The start point itself is never tested for the DP property.
 *   A trail that is abandoned never emits, so emitted records are a pure
 *   function of (params, Q, seed, id); replay applies the same rules.
 *   CHOICE: no extra checks at lag 8 / lag 10.  Fruitless 2k-cycles occur at
 *   roughly r^-k per step: at r = 8192 that is ~2^-52 (8-cycles) and ~2^-65
 *   (10-cycles), i.e. a handful of trails in a whole 2^54-step run, each
 *   costing at most MAXLEN steps.  MAXLEN covers them; a second/third compare
 *   would only add spec surface that must match in three implementations.
 *
 * Relation
 *   point == a*G + s*b_w*Q,  s in {+1,-1}.  Q never appears in a step.
 *
 * Start points (the only place Q appears)
 *   flags (19 bits) = table | epoch<<1   (epoch < 2^18: incarnation counter of
 *   the node; a restarted node MUST use a new epoch or it re-walks its trails)
 *   slot scalars for (run_seed, node, w, flags):
 *       st0  = run_seed;                 h = splitmix64(&st0)
 *       slot = (epoch<<30) | (table<<29) | (node<<21) | w
 *       st1  = h ^ (slot * 0xD1B54A32D192ED03) ^ 0x109C0FFEE1090002
 *       st   = splitmix64(&st1)          (the OUTPUT value becomes the state)
 *       a_w  = draw128(&st) mod n
 *       b_w  = draw128(&st) mod n, 0 -> 1        (TABLE MODE: b_w := 0)
 *   (epoch 0 reproduces the revision-1 slot.)
 *   S_{w,j} = b_w*Q + (a_w + j*DELTA)*G  ( = S_{w,j-1} + D, non-canonical ).
 *   The trail (w,j) starts at canon(S_{w,j}) with a = a_w + j*DELTA, s = +1.
 *   Trail (w,j) is INVALID (never walked, never emitted) iff
 *       S_{w,j} == O,  or  j > 0 and S_{w,j-1} is O or has x == D.x
 *   (i.e. the affine addition S_{w,j-1} + D was degenerate: "skip to next j").
 *   A walker dies after j = 65535.
 *
 * IDs (u64)
 *   bits 63..56 node (8) | bits 55..35 w (21) | bits 34..19 j (16) |
 *   bits 18..0 flags (19; bit 0 = table mode, bits 18..1 = epoch)
 *
 * DP record (32 bytes, little-endian on disk)
 *   key    = (X^.x >> DPB) truncated to 64 bits
 *   id     = as above
 *   a_lo   = low 64 bits of a
 *   a_hi_s = (a >> 64) in bits 0..62, bit 63 = 1 iff s == -1
 *
 * Table entry (24 bytes, little-endian): key, log_lo, log_hi  (point = log*G,
 *   and log*G is the CANONICAL representative, y <= p - y)
 *
 * Solving
 *   two records with equal key:  d = (a1 - a2) * (s2*b2 - s1*b1)^-1 mod n,
 *   useless if s1*b1 == s2*b2.  A table entry is a record with b = 0, a = log.
 *   ALWAYS verify d*G == Q.
 * =========================================================================
 */
#ifndef WALK109_H
#define WALK109_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <unistd.h>

typedef uint64_t u64;
typedef unsigned __int128 u128;

#ifdef __cplusplus
#define W109_STATIC_ASSERT(c, m) static_assert(c, m)
#else
#define W109_STATIC_ASSERT(c, m) _Static_assert(c, m)
#endif

/* ----------------------------- constants -------------------------------- */
#ifndef W109_STEP_BITS
#define W109_STEP_BITS 13               /* r = 8192; override with -DW109_STEP_BITS=14 */
#endif
#if W109_STEP_BITS < 4 || W109_STEP_BITS > 16
#error "W109_STEP_BITS must be in 4..16"
#endif
#define W109_NSTEPS      (1u << W109_STEP_BITS)
#define W109_STEPMASK    (W109_NSTEPS - 1u)
#define W109_BRANCH_SHIFT (64 - W109_STEP_BITS)
#define W109_CYC_PERIOD  2048u          /* power of two */
#define W109_CYC_LAG     12u            /* lcm(2,4,6,12) */
#define W109_SEED_STEPS  0x109C0FFEE1090001ULL
#define W109_BRANCH_MUL  0x9E3779B97F4A7C15ULL
#define W109_SLOT_MUL    0xD1B54A32D192ED03ULL
#define W109_SLOT_XOR    0x109C0FFEE1090002ULL
#define W109_DPB_DEFAULT 22u
#define W109_DPB_MAX     40u
W109_STATIC_ASSERT((W109_CYC_PERIOD & (W109_CYC_PERIOD - 1u)) == 0u, "CYC_PERIOD must be a power of two");
W109_STATIC_ASSERT(W109_CYC_LAG > 0u && W109_CYC_LAG < W109_CYC_PERIOD, "CYC_LAG range");

/* ----------------------------- id layout -------------------------------- */
#define W109_FLAG_BITS 19
#define W109_J_BITS    16
#define W109_W_BITS    21
#define W109_NODE_BITS 8
#define W109_J_SHIFT    W109_FLAG_BITS                              /* 19 */
#define W109_W_SHIFT    (W109_FLAG_BITS + W109_J_BITS)              /* 35 */
#define W109_NODE_SHIFT (W109_FLAG_BITS + W109_J_BITS + W109_W_BITS)/* 56 */
#define W109_FLAG_MASK ((1ULL << W109_FLAG_BITS) - 1)
#define W109_J_MASK    ((1ULL << W109_J_BITS) - 1)
#define W109_W_MASK    ((1ULL << W109_W_BITS) - 1)
#define W109_NODE_MASK ((1ULL << W109_NODE_BITS) - 1)
#define W109_JMAX      (1u << W109_J_BITS)
#define W109_WMAX      (1u << W109_W_BITS)
#define W109_NODEMAX   (1u << W109_NODE_BITS)
#define W109_FLAG_TABLE 1u
#define W109_EPOCH_BITS 18
#define W109_EPOCH_MAX  (1u << W109_EPOCH_BITS)
#define W109_FLAGS(table, epoch) \
  (((table) ? W109_FLAG_TABLE : 0u) | (((uint32_t)(epoch) & (W109_EPOCH_MAX - 1u)) << 1))
#define W109_FLAGS_EPOCH(flags) (((uint32_t)(flags) >> 1) & (W109_EPOCH_MAX - 1u))
#define W109_ID_ENC(node, w, j, flags) \
  ((((u64)(node) & W109_NODE_MASK) << W109_NODE_SHIFT) | \
   (((u64)(w) & W109_W_MASK) << W109_W_SHIFT) | \
   (((u64)(j) & W109_J_MASK) << W109_J_SHIFT) | \
   ((u64)(flags) & W109_FLAG_MASK))
#define W109_ID_NODE(id)  ((uint32_t)(((u64)(id) >> W109_NODE_SHIFT) & W109_NODE_MASK))
#define W109_ID_W(id)     ((uint32_t)(((u64)(id) >> W109_W_SHIFT) & W109_W_MASK))
#define W109_ID_J(id)     ((uint32_t)(((u64)(id) >> W109_J_SHIFT) & W109_J_MASK))
#define W109_ID_FLAGS(id) ((uint32_t)((u64)(id) & W109_FLAG_MASK))
#define W109_ID_EPOCH(id) W109_FLAGS_EPOCH(W109_ID_FLAGS(id))
W109_STATIC_ASSERT(W109_NODE_SHIFT + W109_NODE_BITS == 64, "id layout must fill 64 bits");
W109_STATIC_ASSERT(W109_EPOCH_BITS + 1 == W109_FLAG_BITS, "flags = table bit + epoch");

/* ----------------------------- disk records ----------------------------- */
struct dprec { uint64_t key; uint64_t id; uint64_t a_lo; uint64_t a_hi_s; };
struct tblent { uint64_t key; uint64_t log_lo; uint64_t log_hi; };
W109_STATIC_ASSERT(sizeof(struct dprec) == 32, "dprec must be 32 bytes");
W109_STATIC_ASSERT(sizeof(struct tblent) == 24, "tblent must be 24 bytes");
#define W109_DPREC_SIZE 32
#define W109_TBLENT_SIZE 24

/* ----------------------------- splitmix64 ------------------------------- */
static inline u64 w109_sm64(u64 *st) {
  u64 z = (*st += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}
/* 128-bit draw: high word is drawn first (explicitly sequenced). */
static inline u128 w109_draw128(u64 *st) {
  u64 h = w109_sm64(st);
  u64 l = w109_sm64(st);
  return ((u128)h << 64) | (u128)l;
}

/* ------------------- generic Montgomery modulus (R = 2^128) ------------- */
typedef struct w109_mod {
  u128 m;        /* odd modulus < 2^111 */
  u64 m0, m1;    /* limbs of m */
  u64 n0;        /* -m^-1 mod 2^64 */
  u128 one;      /* R mod m */
  u128 r2;       /* R^2 mod m */
} w109_mod;

static inline u128 w109_madd(const w109_mod *M, u128 a, u128 b) {
  u128 s = a + b;            /* a,b < m < 2^111: no overflow */
  return s >= M->m ? s - M->m : s;
}
static inline u128 w109_msub(const w109_mod *M, u128 a, u128 b) {
  return a >= b ? a - b : a + M->m - b;
}
static inline u128 w109_mneg(const w109_mod *M, u128 a) {
  return a ? M->m - a : 0;
}

#ifdef W109_R96
/* 3x32-bit CIOS Montgomery product (a*b + q*m) / 2^96 without final sub;
 * a,b in [0,m), m < 2^96, result in [0, 2m) (fits 97 bits). */
static inline u128 w109_mm_unred(const w109_mod *M, u128 a, u128 b) {
  const uint32_t b0 = (uint32_t)b, b1 = (uint32_t)(b >> 32), b2 = (uint32_t)(b >> 64);
  const uint32_t m0 = (uint32_t)M->m0, m1 = (uint32_t)(M->m0 >> 32), m2 = (uint32_t)M->m1;
  const uint32_t n0 = (uint32_t)M->n0;
  const uint32_t al[3] = {(uint32_t)a, (uint32_t)(a >> 32), (uint32_t)(a >> 64)};
  uint32_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
  int i;
  for (i = 0; i < 3; i++) {
    u64 c = (u64)al[i] * b0 + t0; t0 = (uint32_t)c; c >>= 32;
    c += (u64)al[i] * b1 + t1;    t1 = (uint32_t)c; c >>= 32;
    c += (u64)al[i] * b2 + t2;    t2 = (uint32_t)c; c >>= 32;
    c += t3;                      t3 = (uint32_t)c;
    uint32_t t4 = (uint32_t)(c >> 32);
    uint32_t q = t0 * n0;
    c = (u64)q * m0 + t0;         c >>= 32;
    c += (u64)q * m1 + t1;        t0 = (uint32_t)c; c >>= 32;
    c += (u64)q * m2 + t2;        t1 = (uint32_t)c; c >>= 32;
    c += t3;                      t2 = (uint32_t)c; c >>= 32;
    t3 = t4 + (uint32_t)c;
  }
  return ((u128)t3 << 96) | ((u128)t2 << 64) | ((u128)t1 << 32) | (u128)t0;
}
#else
/* (a*b + q*m) / 2^128 WITHOUT the final conditional subtraction; a,b in
 * [0,m), result in [0,2m).  T = a*b < 2^222; T + q*m < 2^240 fits 4 limbs. */
static inline u128 w109_mm_unred(const w109_mod *M, u128 a, u128 b) {
  const u64 a0 = (u64)a, a1 = (u64)(a >> 64), b0 = (u64)b, b1 = (u64)(b >> 64);
  const u64 m0 = M->m0, m1 = M->m1;
  u64 t0, t1, t2, t3, q;
  u128 t;
  t = (u128)a0 * b0;                       t0 = (u64)t;
  t = (u128)a0 * b1 + (u64)(t >> 64);      t1 = (u64)t; t2 = (u64)(t >> 64);
  t = (u128)a1 * b0 + t1;                  t1 = (u64)t;
  t = (u128)a1 * b1 + t2 + (u64)(t >> 64); t2 = (u64)t; t3 = (u64)(t >> 64);
  /* reduction round 1 */
  q = t0 * M->n0;
  t = (u128)q * m0 + t0;
  t = (u128)q * m1 + t1 + (u64)(t >> 64);  t1 = (u64)t;
  t = (u128)t2 + (u64)(t >> 64);           t2 = (u64)t; t3 += (u64)(t >> 64);
  /* reduction round 2 */
  q = t1 * M->n0;
  t = (u128)q * m0 + t1;
  t = (u128)q * m1 + t2 + (u64)(t >> 64);  t2 = (u64)t; t3 += (u64)(t >> 64);
  return ((u128)t3 << 64) | (u128)t2;
}
#endif
/* Montgomery product a*b*R^-1 mod m; a,b in [0,m), result in [0,m). */
static inline u128 w109_mm(const w109_mod *M, u128 a, u128 b) {
  u128 t = w109_mm_unred(M, a, b);
  if (t >= M->m) t -= M->m;
  return t;
}
static inline u128 w109_mpow(const w109_mod *M, u128 base_mont, u128 e) {
  u128 r = M->one;
  while (e) {
    if (e & 1) r = w109_mm(M, r, base_mont);
    base_mont = w109_mm(M, base_mont, base_mont);
    e >>= 1;
  }
  return r;
}
/* returns 0 on success */
static inline int w109_mod_init(w109_mod *M, u128 m) {
  u64 inv;
  u128 x;
  int i;
#ifdef W109_R96
  if (!(m & 1) || m < 3 || (m >> 96) != 0) return -1;
#else
  if (!(m & 1) || m < 3 || (m >> 111) != 0) return -1;
#endif
  M->m = m; M->m0 = (u64)m; M->m1 = (u64)(m >> 64);
  inv = M->m0;                               /* correct to 3 bits */
  for (i = 0; i < 6; i++) inv *= 2 - M->m0 * inv;
  M->n0 = (u64)0 - inv;
#ifdef W109_R96
  M->one = (((u128)1 << 96) - m) % m;        /* 2^96 mod m */
  x = M->one;
  for (i = 0; i < 96; i++) x = w109_madd(M, x, x);
#else
  M->one = ((u128)0 - m) % m;                /* 2^128 - m == 2^128 (mod m) */
  x = M->one;
  for (i = 0; i < 128; i++) x = w109_madd(M, x, x);
#endif
  M->r2 = x;
  return 0;
}
/* Fermat probable-prime test, bases 2 and 3 (m > 3 odd). */
static inline int w109_mod_is_prp(const w109_mod *M) {
  u128 two = w109_madd(M, M->one, M->one);
  u128 three = w109_madd(M, two, M->one);
  if (M->m <= 3) return M->m == 3;
  return w109_mpow(M, two, M->m - 1) == M->one && w109_mpow(M, three, M->m - 1) == M->one;
}

/* a^-1 mod 2^128 for odd a (Newton; 3 -> 192 correct bits in 6 rounds) */
static inline u128 w109_inv_pow128(u128 a) {
  u128 x = a;
  int i;
  for (i = 0; i < 6; i++) x *= (u128)2 - a * x;
  return x;
}
/* Test vectors (a,b), both in [1,m), for which the Montgomery product's final
 * conditional subtraction FIRES (unreduced result >= m).  For random inputs
 * on a 109-bit modulus this happens about once per 2^19..2^21 products, so
 * random tests practically never see it.  Construction: with
 * b == e*m*a^-1 (mod 2^128) for a small e, the reduction quotient is 2^128-e
 * and the unreduced result is m + (a*b - e*m)/2^128 >= m.  b < m holds with
 * probability ~m/2^128, so many e are tried per a.  Each vector is confirmed
 * with w109_mm_unred.  Returns the number of vectors found (0 is the correct
 * answer whenever m < 2^64: then a*b < 2^128 and the subtraction is
 * unreachable). */
static inline size_t w109_finalsub_vectors(const w109_mod *M, u64 *st, u128 *va, u128 *vb,
                                           size_t want, u64 max_trials) {
  size_t got = 0;
  u64 trials = 0;
  if ((M->m >> 64) == 0) return 0;
  while (got < want && trials < max_trials) {
    u128 a = (w109_draw128(st) % M->m) | 1, cst, b = 0;
    u64 e;
    trials++;
    if (a >= M->m) continue;
    cst = M->m * w109_inv_pow128(a);          /* mod 2^128 */
    for (e = 1; e <= ((u64)1 << 20) && got < want && trials < max_trials; e++, trials++) {
      b += cst;                               /* b = e*m*a^-1 mod 2^128 */
      if (b != 0 && b < M->m && w109_mm_unred(M, a, b) >= M->m) { va[got] = a; vb[got] = b; got++; }
    }
  }
  return got;
}

/* ----------------------------- context ---------------------------------- */
typedef struct w109_pt { u128 x, y; int inf; } w109_pt;   /* Montgomery affine */

typedef struct w109_ctx {
  w109_mod fp, fn;
  u128 p, n;
  u128 a, b;                 /* curve coefficients, Montgomery form */
  u128 gx, gy;               /* generator, Montgomery form */
  int glv6;                  /* 1 iff a == 0, 3 | (p-1), 3 | (n-1) -> 6-fold GLV+neg */
  u128 omega, omega2;        /* cube roots of unity mod p, Montgomery form */
  u128 lam, lam2;            /* matching cube roots of unity mod n, plain */
  u128 Mx[W109_NSTEPS], My[W109_NSTEPS];   /* step points, Montgomery affine */
  u128 Mc[W109_NSTEPS];      /* step scalars c_k (plain integers mod n) */
  u128 delta;                /* DELTA (plain integer mod n) */
  u128 Dx, Dy;               /* D = DELTA*G, Montgomery affine */
  char name[32];
} w109_ctx;

/* ----------------------------- field ------------------------------------ */
static inline u128 w109_fmul(const w109_ctx *c, u128 a, u128 b) { return w109_mm(&c->fp, a, b); }
static inline u128 w109_fadd(const w109_ctx *c, u128 a, u128 b) { return w109_madd(&c->fp, a, b); }
static inline u128 w109_fsub(const w109_ctx *c, u128 a, u128 b) { return w109_msub(&c->fp, a, b); }
static inline u128 w109_fneg(const w109_ctx *c, u128 a) { return w109_mneg(&c->fp, a); }
static inline u128 w109_finv(const w109_ctx *c, u128 a) { return w109_mpow(&c->fp, a, c->p - 2); }
static inline u128 w109_to_mont(const w109_ctx *c, u128 x) { return w109_mm(&c->fp, x % c->p, c->fp.r2); }
static inline u128 w109_from_mont(const w109_ctx *c, u128 x) { return w109_mm(&c->fp, x, (u128)1); }
static inline int w109_feq(u128 a, u128 b) { return a == b; }

/* ----------------------------- scalars mod n ---------------------------- */
static inline u128 w109_sc_red(const w109_ctx *c, u128 x) { return x % c->n; }
static inline u128 w109_sc_add(const w109_ctx *c, u128 a, u128 b) { return w109_madd(&c->fn, a, b); }
static inline u128 w109_sc_sub(const w109_ctx *c, u128 a, u128 b) { return w109_msub(&c->fn, a, b); }
static inline u128 w109_sc_neg(const w109_ctx *c, u128 a) { return w109_mneg(&c->fn, a); }
/* plain a*b mod n (inputs < n): (a*b/R) * R^2 / R */
static inline u128 w109_sc_mul(const w109_ctx *c, u128 a, u128 b) {
  return w109_mm(&c->fn, w109_mm(&c->fn, a, b), c->fn.r2);
}
static inline u128 w109_sc_inv(const w109_ctx *c, u128 a) {
  u128 am = w109_mm(&c->fn, a, c->fn.r2);
  return w109_mm(&c->fn, w109_mpow(&c->fn, am, c->n - 2), (u128)1);
}

/* ----------------------------- EC --------------------------------------- */
static inline w109_pt w109_pt_make(u128 x, u128 y) { w109_pt r; r.x = x; r.y = y; r.inf = 0; return r; }
static inline w109_pt w109_pt_inf(void) { w109_pt r; r.x = 0; r.y = 0; r.inf = 1; return r; }
static inline int w109_pt_eq(w109_pt a, w109_pt b) {
  if (a.inf || b.inf) return a.inf && b.inf;
  return a.x == b.x && a.y == b.y;
}
static inline w109_pt w109_ec_neg(const w109_ctx *c, w109_pt P) {
  if (!P.inf) P.y = w109_fneg(c, P.y);
  return P;
}
static inline int w109_ec_oncurve(const w109_ctx *c, w109_pt P) {
  u128 l, r;
  if (P.inf) return 1;
  if (P.x >= c->p || P.y >= c->p) return 0;
  l = w109_fmul(c, P.y, P.y);
  r = w109_fadd(c, w109_fmul(c, w109_fadd(c, w109_fmul(c, P.x, P.x), c->a), P.x), c->b);
  return l == r;
}
static inline w109_pt w109_ec_dbl(const w109_ctx *c, w109_pt P) {
  u128 xx, num, lam, x3, y3;
  if (P.inf || P.y == 0) return w109_pt_inf();
  xx = w109_fmul(c, P.x, P.x);
  num = w109_fadd(c, w109_fadd(c, xx, w109_fadd(c, xx, xx)), c->a);
  lam = w109_fmul(c, num, w109_finv(c, w109_fadd(c, P.y, P.y)));
  x3 = w109_fsub(c, w109_fsub(c, w109_fmul(c, lam, lam), P.x), P.x);
  y3 = w109_fsub(c, w109_fmul(c, lam, w109_fsub(c, P.x, x3)), P.y);
  return w109_pt_make(x3, y3);
}
/* complete affine addition */
static inline w109_pt w109_ec_add(const w109_ctx *c, w109_pt P, w109_pt Q) {
  u128 lam, x3, y3;
  if (P.inf) return Q;
  if (Q.inf) return P;
  if (P.x == Q.x) {
    if (P.y != Q.y) return w109_pt_inf();
    return w109_ec_dbl(c, P);
  }
  lam = w109_fmul(c, w109_fsub(c, Q.y, P.y), w109_finv(c, w109_fsub(c, Q.x, P.x)));
  x3 = w109_fsub(c, w109_fsub(c, w109_fmul(c, lam, lam), P.x), Q.x);
  y3 = w109_fsub(c, w109_fmul(c, lam, w109_fsub(c, P.x, x3)), P.y);
  return w109_pt_make(x3, y3);
}
/* reference scalar multiplication: affine double-and-add (slow, for tests) */
static inline w109_pt w109_ec_mul_affine(const w109_ctx *c, u128 k, w109_pt P) {
  w109_pt r = w109_pt_inf();
  while (k) {
    if (k & 1) r = w109_ec_add(c, r, P);
    P = w109_ec_dbl(c, P);
    k >>= 1;
  }
  return r;
}
/* Jacobian helpers (x = X/Z^2, y = Y/Z^3, infinity: Z == 0), general a */
static inline void w109_jdbl(const w109_ctx *c, u128 *X, u128 *Y, u128 *Z) {
  u128 YY, S, ZZ, XX, M, X3, Y3, Z3, e;
  if (*Z == 0) return;
  if (*Y == 0) { *Z = 0; return; }
  YY = w109_fmul(c, *Y, *Y);
  S = w109_fmul(c, *X, YY);
  S = w109_fadd(c, S, S); S = w109_fadd(c, S, S);
  ZZ = w109_fmul(c, *Z, *Z);
  XX = w109_fmul(c, *X, *X);
  M = w109_fadd(c, w109_fadd(c, XX, w109_fadd(c, XX, XX)), w109_fmul(c, c->a, w109_fmul(c, ZZ, ZZ)));
  X3 = w109_fsub(c, w109_fsub(c, w109_fmul(c, M, M), S), S);
  e = w109_fmul(c, YY, YY);
  e = w109_fadd(c, e, e); e = w109_fadd(c, e, e); e = w109_fadd(c, e, e);
  Y3 = w109_fsub(c, w109_fmul(c, M, w109_fsub(c, S, X3)), e);
  Z3 = w109_fmul(c, w109_fadd(c, *Y, *Y), *Z);
  *X = X3; *Y = Y3; *Z = Z3;
}
static inline void w109_jadd_affine(const w109_ctx *c, u128 *X, u128 *Y, u128 *Z, u128 x2, u128 y2) {
  u128 ZZ, U2, S2, H, r, HH, HHH, V, X3, Y3, Z3;
  if (*Z == 0) { *X = x2; *Y = y2; *Z = c->fp.one; return; }
  ZZ = w109_fmul(c, *Z, *Z);
  U2 = w109_fmul(c, x2, ZZ);
  S2 = w109_fmul(c, y2, w109_fmul(c, *Z, ZZ));
  H = w109_fsub(c, U2, *X);
  r = w109_fsub(c, S2, *Y);
  if (H == 0) {
    if (r == 0) w109_jdbl(c, X, Y, Z); else *Z = 0;
    return;
  }
  HH = w109_fmul(c, H, H);
  HHH = w109_fmul(c, H, HH);
  V = w109_fmul(c, *X, HH);
  X3 = w109_fsub(c, w109_fsub(c, w109_fsub(c, w109_fmul(c, r, r), HHH), V), V);
  Y3 = w109_fsub(c, w109_fmul(c, r, w109_fsub(c, V, X3)), w109_fmul(c, *Y, HHH));
  Z3 = w109_fmul(c, *Z, H);
  *X = X3; *Y = Y3; *Z = Z3;
}
/* k*P for any 128-bit k (double-and-add, Jacobian inside, affine result) */
static inline w109_pt w109_ec_mul(const w109_ctx *c, u128 k, w109_pt P) {
  u128 X = 0, Y = 0, Z = 0, zi, zi2;
  int i;
  if (P.inf || k == 0) return w109_pt_inf();
  i = 127;
  while (!((k >> i) & 1)) i--;
  for (; i >= 0; i--) {
    w109_jdbl(c, &X, &Y, &Z);
    if ((k >> i) & 1) w109_jadd_affine(c, &X, &Y, &Z, P.x, P.y);
  }
  if (Z == 0) return w109_pt_inf();
  zi = w109_finv(c, Z);
  zi2 = w109_fmul(c, zi, zi);
  return w109_pt_make(w109_fmul(c, X, zi2), w109_fmul(c, Y, w109_fmul(c, zi2, zi)));
}
static inline w109_pt w109_G(const w109_ctx *c) { return w109_pt_make(c->gx, c->gy); }
static inline w109_pt w109_D(const w109_ctx *c) { return w109_pt_make(c->Dx, c->Dy); }

/* ----------------------------- hex helpers ------------------------------ */
/* parse up to 32 hex digits (optional 0x, surrounding whitespace); 1 = ok */
static inline int w109_parse_hex(const char *s, u128 *out) {
  u128 r = 0;
  int nd = 0;
  while (*s == ' ' || *s == '\t') s++;
  if (s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) s += 2;
  for (; *s; s++) {
    int ch = (unsigned char)*s, v;
    if (ch >= '0' && ch <= '9') v = ch - '0';
    else if (ch >= 'a' && ch <= 'f') v = ch - 'a' + 10;
    else if (ch >= 'A' && ch <= 'F') v = ch - 'A' + 10;
    else break;
    if ((r >> 124) != 0) return 0;
    r = (r << 4) | (u128)(unsigned)v;
    nd++;
  }
  while (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n') s++;
  if (*s) return 0;
  *out = r;
  return nd > 0;
}
/* minimal lowercase hex, buf must hold >= 33 bytes */
static inline char *w109_hex(u128 v, char *buf) {
  static const char dig[] = "0123456789abcdef";
  char tmp[33];
  int n = 0, i;
  if (v == 0) { buf[0] = '0'; buf[1] = 0; return buf; }
  while (v) { tmp[n++] = dig[(unsigned)(v & 15)]; v >>= 4; }
  for (i = 0; i < n; i++) buf[i] = tmp[n - 1 - i];
  buf[n] = 0;
  return buf;
}
static inline void w109_fprint_hex(FILE *f, u128 v) {
  char buf[33];
  fputs(w109_hex(v, buf), f);
}

/* DP output path: if `out` is an existing directory the file is
 * <out>/node%03u.e%05u.dp (unique per node incarnation); otherwise `out`
 * itself is used.  Returns the path to open. */
static inline const char *w109_out_path(const char *out, unsigned node, unsigned epoch,
                                        char *buf, size_t buflen) {
  struct stat stt;
  if (out && stat(out, &stt) == 0 && S_ISDIR(stt.st_mode)) {
    snprintf(buf, buflen, "%s/node%03u.e%05u.dp", out, node, epoch);
    return buf;
  }
  return out;
}

/* ----------------------------- walk primitives -------------------------- */
static inline unsigned w109_branchk(u128 xm) {
  return (unsigned)((((u64)xm ^ (u64)(xm >> 64)) * W109_BRANCH_MUL) >> W109_BRANCH_SHIFT);
}
static inline uint32_t w109_cyc_tag(u128 xm) { return (uint32_t)xm ^ (uint32_t)(xm >> 32); }
static inline u64 w109_dpmask(unsigned dpb) { return ((u64)1 << dpb) - 1; }
static inline u64 w109_maxlen(unsigned dpb) { return (u64)16 << dpb; }
static inline int w109_is_dp(u128 xm, unsigned dpb) { return ((u64)xm & w109_dpmask(dpb)) == 0; }
static inline u64 w109_key(u128 xm, unsigned dpb) { return (u64)(xm >> dpb); }
/* Multiply scalar v mod n by symmetry element sym = (rot<<1) | neg:
 * (-1)^neg * lam^rot * v mod n. */
static inline u128 w109_sym_mul(const w109_ctx *c, int sym, u128 v) {
  int rot = (sym >> 1) & 3;
  if (rot == 1) v = w109_sc_mul(c, v, c->lam);
  else if (rot == 2) v = w109_sc_mul(c, v, c->lam2);
  if (sym & 1) v = w109_sc_neg(c, v);
  return v;
}
/* Canonicalize x under {1, omega, omega^2}; returns rotation r in {0,1,2}. */
static inline int w109_canon_x(const w109_ctx *c, u128 x, u128 *xout) {
  if (!c->glv6) { *xout = x; return 0; }
  u128 x1 = w109_fmul(c, x, c->omega);
  u128 x2 = w109_fmul(c, x, c->omega2);
  u128 xm = x;
  int r = 0;
  if (x1 < xm) { xm = x1; r = 1; }
  if (x2 < xm) { xm = x2; r = 2; }
  *xout = xm;
  return r;
}
static inline int w109_is_canon_x(const w109_ctx *c, u128 x) {
  u128 xm;
  return !c->glv6 || (w109_canon_x(c, x, &xm) == 0 && xm == x);
}
/* Apply x-rotation r_add (0..2) and y-negation canonicalization; updates (y, a, sym). */
static inline void w109_apply_sym(const w109_ctx *c, int r_add, u128 *y, u128 *a, int *sym) {
  int neg = *sym & 1, rot = (*sym >> 1) & 3;
  if (r_add == 1) {
    *a = w109_sc_mul(c, *a, c->lam);
    rot = (rot == 2) ? 0 : rot + 1;
  } else if (r_add == 2) {
    *a = w109_sc_mul(c, *a, c->lam2);
    rot = (rot == 0) ? 2 : rot - 1;
  }
  u128 ny = c->p - *y;
  if (*y > ny) { *y = ny; *a = w109_sc_neg(c, *a); neg ^= 1; }
  *sym = (rot << 1) | neg;
}
/* Full canonicalization of (x, y) under 6-fold GLV+neg (or 2-fold neg when !glv6). */
static inline void w109_canon(const w109_ctx *c, u128 *x, u128 *y, u128 *a, int *sym) {
  u128 xm;
  int r_add = w109_canon_x(c, *x, &xm);
  *x = xm;
  w109_apply_sym(c, r_add, y, a, sym);
}

/* Core of one step with the inverse supplied: di = 1/(M_k.x - x).
 * Returns 0 on REJECT (state untouched), 1 on ACCEPT (state updated, canonical). */
static inline int w109_step_core(const w109_ctx *c, u128 *x, u128 *y, u128 *a, int *neg,
                                 unsigned k, u128 di) {
  const w109_mod *F = &c->fp;
  const u128 mx = c->Mx[k], my = c->My[k];
  u128 lam = w109_mm(F, w109_msub(F, my, *y), di);
  u128 x3 = w109_msub(F, w109_msub(F, w109_mm(F, lam, lam), *x), mx);
  u128 x3c, y3, na;
  int r_add = w109_canon_x(c, x3, &x3c);
  if (w109_branchk(x3c) == k) return 0;
  y3 = w109_msub(F, w109_mm(F, lam, w109_msub(F, *x, x3)), *y);
  na = w109_sc_add(c, *a, c->Mc[k]);
  w109_apply_sym(c, r_add, &y3, &na, neg);
  *x = x3c; *y = y3; *a = na;
  return 1;
}

/* ----------------------------- context setup ---------------------------- */
static inline void w109_build_steps(w109_ctx *c) {
  u64 st = W109_SEED_STEPS;
  unsigned k;
  w109_pt G = w109_G(c), M;
  u128 v;
  for (k = 0; k < W109_NSTEPS; k++) {
    do { v = w109_draw128(&st) % c->n; } while (v == 0);
    c->Mc[k] = v;
    M = w109_ec_mul(c, v, G);
    c->Mx[k] = M.x; c->My[k] = M.y;
  }
  do { v = w109_draw128(&st) % c->n; } while (v == 0);
  c->delta = v;
  M = w109_ec_mul(c, v, G);
  c->Dx = M.x; c->Dy = M.y;
}

/* All values in standard (non-Montgomery) form. Returns 0 on success, <0 on
 * error (message on stderr). Builds the step table. */
static inline int w109_ctx_init(w109_ctx *c, const char *name, u128 p, u128 a, u128 b,
                                u128 n, u128 gx, u128 gy) {
  w109_pt G;
  memset(c, 0, sizeof(*c));
  if (name) { strncpy(c->name, name, sizeof(c->name) - 1); c->name[sizeof(c->name) - 1] = 0; }
  if ((p >> 110) != 0 || p < 5 || !(p & 1)) { fprintf(stderr, "w109: p must be an odd prime < 2^110\n"); return -1; }
  if ((n >> 111) != 0 || n < 5 || !(n & 1)) { fprintf(stderr, "w109: n must be an odd prime < 2^111\n"); return -2; }
  if (w109_mod_init(&c->fp, p) != 0 || w109_mod_init(&c->fn, n) != 0) { fprintf(stderr, "w109: bad modulus\n"); return -3; }
  if (!w109_mod_is_prp(&c->fp)) { fprintf(stderr, "w109: p is not prime\n"); return -4; }
  if (!w109_mod_is_prp(&c->fn)) { fprintf(stderr, "w109: n is not prime\n"); return -5; }
  if (a >= p || b >= p || gx >= p || gy >= p) { fprintf(stderr, "w109: a,b,gx,gy must be < p\n"); return -6; }
  c->p = p; c->n = n;
  c->a = w109_to_mont(c, a); c->b = w109_to_mont(c, b);
  c->gx = w109_to_mont(c, gx); c->gy = w109_to_mont(c, gy);
  G = w109_G(c);
  if (!w109_ec_oncurve(c, G)) { fprintf(stderr, "w109: G is not on the curve\n"); return -7; }
  if (!w109_ec_mul(c, n, G).inf) { fprintf(stderr, "w109: n*G != O\n"); return -8; }
  /* Auto-detect 6-fold GLV endomorphism for j=0 curves: a == 0, 3|(p-1), 3|(n-1) */
  if (a == 0 && (p - 1) % 3 == 0 && (n - 1) % 3 == 0) {
    u128 g, w = 0, w2, lm = 0, l1, l2;
    w109_pt lG;
    for (g = 2; g < 1000; g++) {
      w = w109_mpow(&c->fp, w109_to_mont(c, g), (p - 1) / 3);
      if (w != c->fp.one) break;
    }
    w2 = w109_fmul(c, w, w);
    if (w2 < w) { u128 t = w; w = w2; w2 = t; }   /* deterministic choice */
    for (g = 2; g < 1000; g++) {
      lm = w109_mpow(&c->fn, w109_mm(&c->fn, g, c->fn.r2), (n - 1) / 3);
      if (lm != c->fn.one) break;
    }
    l1 = w109_mm(&c->fn, lm, (u128)1);
    l2 = w109_sc_mul(c, l1, l1);
    lG = w109_ec_mul(c, l1, G);
    if (!lG.inf && lG.x == w109_fmul(c, w, G.x) && lG.y == G.y) {
      c->omega = w; c->omega2 = w2; c->lam = l1; c->lam2 = l2; c->glv6 = 1;
    } else {
      lG = w109_ec_mul(c, l2, G);
      if (!lG.inf && lG.x == w109_fmul(c, w, G.x) && lG.y == G.y) {
        c->omega = w; c->omega2 = w2; c->lam = l2; c->lam2 = l1; c->glv6 = 1;
      }
    }
  }
  w109_build_steps(c);
  return 0;
}

/* Params file: lines key=value (hex without 0x); keys name,p,a,b,n,gx,gy. */
static inline int w109_load_params(const char *path, w109_ctx *c) {
  FILE *f = fopen(path, "r");
  char line[512], name[32];
  u128 p = 0, a = 0, b = 0, n = 0, gx = 0, gy = 0;
  unsigned seen = 0;
  if (!f) { perror(path); return -100; }
  name[0] = 0;
  while (fgets(line, (int)sizeof(line), f)) {
    char *s = line, *eq, *val, *e;
    u128 v;
    unsigned bit;
    u128 *dst;
    while (*s == ' ' || *s == '\t') s++;
    if (*s == '#' || *s == '\n' || *s == '\r' || *s == 0) continue;
    eq = strchr(s, '=');
    if (!eq) { fprintf(stderr, "%s: bad line: %s", path, line); fclose(f); return -101; }
    e = eq;
    while (e > s && (e[-1] == ' ' || e[-1] == '\t')) e--;
    *e = 0;
    val = eq + 1;
    while (*val == ' ' || *val == '\t') val++;
    e = val + strlen(val);
    while (e > val && (e[-1] == '\n' || e[-1] == '\r' || e[-1] == ' ' || e[-1] == '\t')) e--;
    *e = 0;
    if (!strcmp(s, "name")) {
      strncpy(name, val, sizeof(name) - 1); name[sizeof(name) - 1] = 0;
      seen |= 1u;
      continue;
    }
    if (!strcmp(s, "p")) { bit = 2u; dst = &p; }
    else if (!strcmp(s, "a")) { bit = 4u; dst = &a; }
    else if (!strcmp(s, "b")) { bit = 8u; dst = &b; }
    else if (!strcmp(s, "n")) { bit = 16u; dst = &n; }
    else if (!strcmp(s, "gx")) { bit = 32u; dst = &gx; }
    else if (!strcmp(s, "gy")) { bit = 64u; dst = &gy; }
    else { fprintf(stderr, "%s: unknown key '%s'\n", path, s); fclose(f); return -102; }
    if (!w109_parse_hex(val, &v)) { fprintf(stderr, "%s: bad hex for '%s'\n", path, s); fclose(f); return -103; }
    *dst = v;
    seen |= bit;
  }
  fclose(f);
  if ((seen & 0x7Eu) != 0x7Eu) { fprintf(stderr, "%s: missing keys (need p,a,b,n,gx,gy)\n", path); return -104; }
  return w109_ctx_init(c, name[0] ? name : "curve", p, a, b, n, gx, gy);
}

/* standard-form hex coordinates -> Montgomery affine point; 1 = ok (on curve) */
static inline int w109_point_from_hex(const w109_ctx *c, const char *xs, const char *ys, w109_pt *P) {
  u128 x, y;
  if (!w109_parse_hex(xs, &x) || !w109_parse_hex(ys, &y)) return 0;
  if (x >= c->p || y >= c->p) return 0;
  *P = w109_pt_make(w109_to_mont(c, x), w109_to_mont(c, y));
  return w109_ec_oncurve(c, *P);
}
static inline void w109_point_std(const w109_ctx *c, w109_pt P, u128 *x, u128 *y) {
  *x = w109_from_mont(c, P.x);
  *y = w109_from_mont(c, P.y);
}

/* ----------------------------- start derivation ------------------------- */
/* Fixed mixing (see header comment). b_w = 0 in table mode.  The epoch
 * (flags bits 18..1) occupies slot bits 47..30; epoch 0 gives the same slot
 * as the revision-1 derivation. */
static inline void w109_slot_scalars(const w109_ctx *c, u64 run_seed, uint32_t node, uint32_t w,
                                     uint32_t flags, u128 *a_w, u128 *b_w) {
  const uint32_t fl = flags & (uint32_t)W109_FLAG_MASK;
  u64 st0 = run_seed;
  u64 h = w109_sm64(&st0);
  u64 slot = ((u64)(fl >> 1) << 30) | ((u64)(fl & W109_FLAG_TABLE) << 29) |
             (((u64)node & W109_NODE_MASK) << 21) | ((u64)w & W109_W_MASK);
  u64 st1 = h ^ (slot * W109_SLOT_MUL) ^ W109_SLOT_XOR;
  u64 st = w109_sm64(&st1);
  u128 a = w109_draw128(&st) % c->n;
  u128 b = w109_draw128(&st) % c->n;
  if (fl & W109_FLAG_TABLE) b = 0;
  else if (b == 0) b = 1;
  *a_w = a; *b_w = b;
}
/* b_w of the walker that produced `id` (0 for table mode) */
static inline u128 w109_id_b(const w109_ctx *c, u64 run_seed, u64 id) {
  u128 a, b;
  w109_slot_scalars(c, run_seed, W109_ID_NODE(id), W109_ID_W(id), W109_ID_FLAGS(id), &a, &b);
  return b;
}
/* Non-canonical start S_{w,j}, its scalar a = a_w + j*DELTA and b_w.
 * Q may be NULL only in table mode. Returns 1 if the trail is valid. */
static inline int w109_start(const w109_ctx *c, const w109_pt *Q, u64 run_seed, u64 id,
                             w109_pt *S, u128 *a_start, u128 *b_w) {
  u128 aw, bw, a;
  uint32_t j = W109_ID_J(id);
  w109_pt P;
  w109_slot_scalars(c, run_seed, W109_ID_NODE(id), W109_ID_W(id), W109_ID_FLAGS(id), &aw, &bw);
  a = w109_sc_add(c, aw, w109_sc_mul(c, c->delta, (u128)j));
  P = w109_ec_mul(c, a, w109_G(c));
  if (bw != 0) {
    if (!Q) return 0;
    P = w109_ec_add(c, P, w109_ec_mul(c, bw, *Q));
  }
  *S = P; *a_start = a; *b_w = bw;
  if (P.inf) return 0;
  if (j > 0) {
    w109_pt prev = w109_ec_add(c, P, w109_ec_neg(c, w109_D(c)));
    if (prev.inf || prev.x == c->Dx) return 0;
  }
  return 1;
}

/* ----------------------------- records ---------------------------------- */
static inline struct dprec w109_dprec_make(u128 xm, unsigned dpb, u64 id, u128 a, int sym) {
  struct dprec r;
  u64 neg_bit = (sym & 1) ? 0x8000000000000000ULL : 0ULL;
  u64 rot_bits = ((u64)((sym >> 1) & 3)) << 61;
  r.key = w109_key(xm, dpb);
  r.id = id;
  r.a_lo = (u64)a;
  r.a_hi_s = ((u64)(a >> 64) & 0x1FFFFFFFFFFFFFFFULL) | rot_bits | neg_bit;
  return r;
}
static inline u128 w109_dprec_a(const struct dprec *r) {
  return ((u128)(r->a_hi_s & 0x1FFFFFFFFFFFFFFFULL) << 64) | (u128)r->a_lo;
}
static inline int w109_dprec_neg(const struct dprec *r) {
  return (((int)((r->a_hi_s >> 61) & 3)) << 1) | (int)(r->a_hi_s >> 63);
}
static inline void w109_put64(uint8_t *p, u64 v) {
  int i;
  for (i = 0; i < 8; i++) p[i] = (uint8_t)(v >> (8 * i));
}
static inline u64 w109_get64(const uint8_t *p) {
  u64 v = 0;
  int i;
  for (i = 0; i < 8; i++) v |= (u64)p[i] << (8 * i);
  return v;
}
static inline void w109_dprec_encode(const struct dprec *r, uint8_t *out32) {
  w109_put64(out32, r->key); w109_put64(out32 + 8, r->id);
  w109_put64(out32 + 16, r->a_lo); w109_put64(out32 + 24, r->a_hi_s);
}
static inline void w109_dprec_decode(const uint8_t *in32, struct dprec *r) {
  r->key = w109_get64(in32); r->id = w109_get64(in32 + 8);
  r->a_lo = w109_get64(in32 + 16); r->a_hi_s = w109_get64(in32 + 24);
}
static inline struct tblent w109_tblent_make(u64 key, u128 log) {
  struct tblent t;
  t.key = key; t.log_lo = (u64)log; t.log_hi = (u64)(log >> 64);
  return t;
}
static inline u128 w109_tblent_log(const struct tblent *t) {
  return ((u128)t->log_hi << 64) | (u128)t->log_lo;
}
static inline void w109_tblent_encode(const struct tblent *t, uint8_t *out24) {
  w109_put64(out24, t->key); w109_put64(out24 + 8, t->log_lo); w109_put64(out24 + 16, t->log_hi);
}
static inline void w109_tblent_decode(const uint8_t *in24, struct tblent *t) {
  t->key = w109_get64(in24); t->log_lo = w109_get64(in24 + 8); t->log_hi = w109_get64(in24 + 16);
}

/* ----------------------------- single trail ----------------------------- */
/* Walk one trail from the (non-canonical) point S whose relation scalar is
 * a_start, until its distinguished point. Pure function of the POINT.
 * Returns 1 and (x,y canonical Montgomery, a, neg, len) on a DP; 0 if the
 * trail is abandoned (degenerate, off overflow, MAXLEN, short cycle) or S is
 * infinity.  The abandon rules are IDENTICAL to w109_walker_apply. */
static inline int w109_trail(const w109_ctx *c, w109_pt S, u128 a_start, unsigned dpb,
                             u128 *xo, u128 *yo, u128 *ao, int *nego, u64 *leno) {
  u128 x, y, a = a_start;
  int neg = 0;
  unsigned off = 0;
  u64 len = 0;
  uint32_t cyc;
  const u64 maxlen = w109_maxlen(dpb);
  if (S.inf || dpb > W109_DPB_MAX) return 0;
  x = S.x; y = S.y;
  w109_canon(c, &x, &y, &a, &neg);
  cyc = w109_cyc_tag(x);
  for (;;) {
    unsigned k = (w109_branchk(x) + off) & W109_STEPMASK;
    u128 dd = w109_fsub(c, c->Mx[k], x);
    if (dd == 0) return 0;
    if (!w109_step_core(c, &x, &y, &a, &neg, k, w109_finv(c, dd))) {
      if (++off >= W109_NSTEPS) return 0;
      continue;
    }
    off = 0; len++;
    if (w109_is_dp(x, dpb)) {
      if (xo) *xo = x;
      if (yo) *yo = y;
      if (ao) *ao = a;
      if (nego) *nego = neg;
      if (leno) *leno = len;
      return 1;
    }
    if (len > maxlen) return 0;
    {
      const uint32_t ph = (uint32_t)len & (W109_CYC_PERIOD - 1u), tag = w109_cyc_tag(x);
      if (ph == 0u) cyc = tag;
      else if (ph == W109_CYC_LAG && cyc == tag) return 0;
    }
  }
}

/* replay(id): recompute the trail from its id. 1 = reached its DP. */
static inline int w109_replay(const w109_ctx *c, const w109_pt *Q, u64 run_seed, u64 id,
                              unsigned dpb, u128 *xo, u128 *yo, u128 *ao, int *nego, u64 *leno) {
  w109_pt S;
  u128 a0, bw;
  if (!w109_start(c, Q, run_seed, id, &S, &a0, &bw)) return 0;
  return w109_trail(c, S, a0, dpb, xo, yo, ao, nego, leno);
}
/* replay a record and compare key, a, s. 1 = record is exactly reproducible. */
static inline int w109_check_record(const w109_ctx *c, const w109_pt *Q, u64 run_seed,
                                    unsigned dpb, const struct dprec *r) {
  u128 x, y, a;
  int neg;
  u64 len;
  if (!w109_replay(c, Q, run_seed, r->id, dpb, &x, &y, &a, &neg, &len)) return 0;
  return w109_key(x, dpb) == r->key && a == w109_dprec_a(r) && neg == w109_dprec_neg(r);
}
/* 1 iff a*G + s*b*Q is the CANONICAL distinguished point with this key.
 * No replay: two scalar multiplications.  Catches every arithmetic/hardware
 * error and a wrong Q / seed / dpb; it does not catch walk-rule divergence
 * (which cannot poison a table: any DP with a correct log is a valid entry).
 * Q may be NULL only for table-mode records. */
static inline int w109_check_relation(const w109_ctx *c, const w109_pt *Q, u64 run_seed,
                                      unsigned dpb, const struct dprec *r) {
  u128 a = w109_dprec_a(r), b = w109_id_b(c, run_seed, r->id);
  w109_pt P;
  if (a >= c->n || dpb > W109_DPB_MAX) return 0;
  b = w109_sym_mul(c, w109_dprec_neg(r), b);
  P = w109_ec_mul(c, a, w109_G(c));
  if (b != 0) {
    if (!Q) return 0;
    P = w109_ec_add(c, P, w109_ec_mul(c, b, *Q));
  }
  return !P.inf && P.y <= c->p - P.y && w109_is_canon_x(c, P.x) && w109_is_dp(P.x, dpb) && w109_key(P.x, dpb) == r->key;
}

/* ----------------------------- walkers ---------------------------------- */
typedef struct w109_walker {
  u128 x, y;       /* current canonical point (Montgomery) */
  u128 a;          /* relation scalar */
  u128 sx, sy;     /* non-canonical start S_{w,j} */
  u128 sa;         /* a_w + j*DELTA */
  u128 b;          /* b_w (0 in table mode) */
  u64 len;
  uint32_t node, w, j, flags, off;
  uint32_t cyc;    /* tag of the point at the last len == 0 (mod CYC_PERIOD) */
  int neg;         /* 1 iff s == -1 */
  int sinf;        /* S_{w,j} is infinity */
  int alive;
} w109_walker;

/* return codes of w109_walker_apply / w109_walker_step */
#define W109_STEP_REJECT 0
#define W109_STEP_ACCEPT 1
#define W109_STEP_DP     2   /* accepted, DP written, walker restarted */
#define W109_STEP_CYCLE  3   /* accepted, short cycle detected, trail abandoned */

static inline u64 w109_walker_id(const w109_walker *wk) {
  return W109_ID_ENC(wk->node, wk->w, wk->j, wk->flags);
}
static inline void w109_walker_begin(const w109_ctx *c, w109_walker *wk) {
  wk->x = wk->sx; wk->y = wk->sy; wk->a = wk->sa; wk->neg = 0;
  w109_canon(c, &wk->x, &wk->y, &wk->a, &wk->neg);
  wk->off = 0; wk->len = 0;
  wk->cyc = w109_cyc_tag(wk->x);
}
/* advance to the next valid j (S <- S + D); walker dies after j = 65535 */
static inline void w109_walker_restart(const w109_ctx *c, w109_walker *wk) {
  for (;;) {
    w109_pt prev, nxt;
    int valid;
    if (wk->j + 1 >= W109_JMAX) { wk->alive = 0; return; }
    prev = w109_pt_make(wk->sx, wk->sy); prev.inf = wk->sinf;
    nxt = w109_ec_add(c, prev, w109_D(c));
    valid = !prev.inf && prev.x != c->Dx && !nxt.inf;
    wk->j++;
    wk->sa = w109_sc_add(c, wk->sa, c->delta);
    wk->sx = nxt.x; wk->sy = nxt.y; wk->sinf = nxt.inf;
    if (valid) break;
  }
  w109_walker_begin(c, wk);
}
/* Q may be NULL only with W109_FLAG_TABLE. Returns 1 if the walker is alive. */
static inline int w109_walker_init(const w109_ctx *c, const w109_pt *Q, u64 run_seed,
                                   uint32_t node, uint32_t w, uint32_t flags, w109_walker *wk) {
  u128 aw, bw;
  w109_pt S;
  memset(wk, 0, sizeof(*wk));
  wk->node = node & (uint32_t)W109_NODE_MASK;
  wk->w = w & (uint32_t)W109_W_MASK;
  wk->flags = flags & (uint32_t)W109_FLAG_MASK;
  w109_slot_scalars(c, run_seed, wk->node, wk->w, wk->flags, &aw, &bw);
  if (bw != 0 && !Q) { wk->alive = 0; return 0; }
  S = w109_ec_mul(c, aw, w109_G(c));
  if (bw != 0) S = w109_ec_add(c, S, w109_ec_mul(c, bw, *Q));
  wk->sx = S.x; wk->sy = S.y; wk->sinf = S.inf;
  wk->sa = aw; wk->b = bw; wk->j = 0; wk->alive = 1;
  if (S.inf) w109_walker_restart(c, wk);
  else w109_walker_begin(c, wk);
  return wk->alive;
}
/* Finish one step for a walker given k and di = 1/(M_k.x - x).
 * Returns W109_STEP_REJECT, _ACCEPT, _DP (record in *out, walker restarted)
 * or _CYCLE (accepted, then abandoned by the short-cycle rule). */
static inline int w109_walker_apply(const w109_ctx *c, w109_walker *wk, unsigned k, u128 di,
                                    unsigned dpb, struct dprec *out) {
  if (!w109_step_core(c, &wk->x, &wk->y, &wk->a, &wk->neg, k, di)) {
    if (++wk->off >= W109_NSTEPS) w109_walker_restart(c, wk);
    return W109_STEP_REJECT;
  }
  wk->off = 0; wk->len++;
  if (w109_is_dp(wk->x, dpb)) {
    *out = w109_dprec_make(wk->x, dpb, w109_walker_id(wk), wk->a, wk->neg);
    w109_walker_restart(c, wk);
    return W109_STEP_DP;
  }
  {
    const uint32_t ph = (uint32_t)wk->len & (W109_CYC_PERIOD - 1u), tag = w109_cyc_tag(wk->x);
    if (wk->len > w109_maxlen(dpb)) w109_walker_restart(c, wk);
    else if (ph == 0u) wk->cyc = tag;
    else if (ph == W109_CYC_LAG && wk->cyc == tag) { w109_walker_restart(c, wk); return W109_STEP_CYCLE; }
  }
  return W109_STEP_ACCEPT;
}
/* One step attempt with its own inversion.
 * Returns -1 dead, 0 no accepted step, 1 accepted, 2 accepted + DP in *out,
 * 3 accepted + trail abandoned (short cycle). */
static inline int w109_walker_step(const w109_ctx *c, w109_walker *wk, unsigned dpb,
                                   struct dprec *out) {
  unsigned k;
  u128 dd;
  if (!wk->alive) return -1;
  k = (w109_branchk(wk->x) + wk->off) & W109_STEPMASK;
  dd = w109_fsub(c, c->Mx[k], wk->x);
  if (dd == 0) { w109_walker_restart(c, wk); return 0; }
  return w109_walker_apply(c, wk, k, w109_finv(c, dd), dpb, out);
}

/* ------------------- batched stepping (Montgomery trick) ---------------- */
typedef struct w109_batch {
  u128 *pre;       /* prefix products */
  u128 *dd;        /* denominators */
  uint32_t *k;     /* branch index or W109_BATCH_SKIP */
  size_t cap;
} w109_batch;
#define W109_BATCH_SKIP 0xFFFFFFFFu

static inline int w109_batch_init(w109_batch *bt, size_t n) {
  bt->cap = n;
  bt->pre = (u128 *)malloc((n ? n : 1) * sizeof(u128));
  bt->dd = (u128 *)malloc((n ? n : 1) * sizeof(u128));
  bt->k = (uint32_t *)malloc((n ? n : 1) * sizeof(uint32_t));
  if (!bt->pre || !bt->dd || !bt->k) { free(bt->pre); free(bt->dd); free(bt->k); bt->pre = NULL; bt->dd = NULL; bt->k = NULL; bt->cap = 0; return -1; }
  return 0;
}
static inline void w109_batch_free(w109_batch *bt) {
  free(bt->pre); free(bt->dd); free(bt->k);
  bt->pre = NULL; bt->dd = NULL; bt->k = NULL; bt->cap = 0;
}
/* One step attempt for each of the n walkers (n <= bt->cap) sharing a single
 * field inversion. DP records are written to out[] (capacity >= n). Returns
 * the number of records; *naccepted (optional) is incremented by the number
 * of accepted steps, *ncycles (optional) by the number of trails abandoned
 * by the short-cycle rule. Dead walkers are skipped. */
static inline size_t w109_batch_step(const w109_ctx *c, w109_walker *wk, size_t n, unsigned dpb,
                                     w109_batch *bt, struct dprec *out, u64 *naccepted,
                                     u64 *ncycles) {
  const w109_mod *F = &c->fp;
  u128 acc = F->one, inv;
  size_t i, nout = 0;
  u64 acc_steps = 0, cyc = 0;
  for (i = 0; i < n; i++) {
    unsigned k;
    u128 dd;
    if (!wk[i].alive) { bt->k[i] = W109_BATCH_SKIP; continue; }
    k = (w109_branchk(wk[i].x) + wk[i].off) & W109_STEPMASK;
    dd = w109_msub(F, c->Mx[k], wk[i].x);
    if (dd == 0) { bt->k[i] = W109_BATCH_SKIP; w109_walker_restart(c, &wk[i]); continue; }
    bt->k[i] = k; bt->dd[i] = dd; bt->pre[i] = acc;
    acc = w109_mm(F, acc, dd);
  }
  inv = w109_mpow(F, acc, c->p - 2);
  for (i = n; i-- > 0;) {
    u128 di;
    int r;
    if (bt->k[i] == W109_BATCH_SKIP) continue;
    di = w109_mm(F, inv, bt->pre[i]);
    inv = w109_mm(F, inv, bt->dd[i]);
    r = w109_walker_apply(c, &wk[i], bt->k[i], di, dpb, &out[nout]);
    if (r >= W109_STEP_ACCEPT) acc_steps++;
    if (r == W109_STEP_DP) nout++;
    else if (r == W109_STEP_CYCLE) cyc++;
  }
  if (naccepted) *naccepted += acc_steps;
  if (ncycles) *ncycles += cyc;
  return nout;
}

/* ----------------------------- solving ---------------------------------- */
#define W109_SOLVE_OK 1
#define W109_SOLVE_USELESS 0
#define W109_SOLVE_BADVERIFY (-1)

/* a1 + s1*b1*d == a2 + s2*b2*d  ->  d. Returns 1, or 0 if s1*b1 == s2*b2. */
static inline int w109_solve_pair(const w109_ctx *c, u128 a1, int neg1, u128 b1,
                                  u128 a2, int neg2, u128 b2, u128 *d) {
  u128 sb1 = w109_sym_mul(c, neg1, b1);
  u128 sb2 = w109_sym_mul(c, neg2, b2);
  u128 den = w109_sc_sub(c, sb2, sb1);
  if (den == 0) return 0;
  *d = w109_sc_mul(c, w109_sc_sub(c, a1, a2), w109_sc_inv(c, den));
  return 1;
}
static inline int w109_verify_d(const w109_ctx *c, u128 d, w109_pt Q) {
  if (d >= c->n) return 0;
  return w109_pt_eq(w109_ec_mul(c, d, w109_G(c)), Q);
}
/* two DP records with equal key */
static inline int w109_solve_records(const w109_ctx *c, const w109_pt *Q, u64 run_seed,
                                     const struct dprec *r1, const struct dprec *r2, u128 *d) {
  u128 b1 = w109_id_b(c, run_seed, r1->id), b2 = w109_id_b(c, run_seed, r2->id), cand;
  if (!w109_solve_pair(c, w109_dprec_a(r1), w109_dprec_neg(r1), b1,
                       w109_dprec_a(r2), w109_dprec_neg(r2), b2, &cand))
    return W109_SOLVE_USELESS;
  if (!w109_verify_d(c, cand, *Q)) return W109_SOLVE_BADVERIFY;
  *d = cand;
  return W109_SOLVE_OK;
}
/* DP record against a table entry (point = log*G): d = (L - a) * (s*b)^-1 */
static inline int w109_solve_record_table(const w109_ctx *c, const w109_pt *Q, u64 run_seed,
                                          const struct dprec *r, const struct tblent *t, u128 *d) {
  u128 b = w109_id_b(c, run_seed, r->id), cand;
  u128 L = w109_tblent_log(t);
  if (L >= c->n) return W109_SOLVE_BADVERIFY;
  if (!w109_solve_pair(c, L, 0, (u128)0, w109_dprec_a(r), w109_dprec_neg(r), b, &cand))
    return W109_SOLVE_USELESS;
  if (!w109_verify_d(c, cand, *Q)) return W109_SOLVE_BADVERIFY;
  *d = cand;
  return W109_SOLVE_OK;
}
/* log of a record's DP once d is known: a + s*b_w*d mod n (a for table mode) */
static inline u128 w109_record_log(const w109_ctx *c, u64 run_seed, const struct dprec *r, u128 d) {
  u128 b = w109_id_b(c, run_seed, r->id);
  u128 bd = w109_sym_mul(c, w109_dprec_neg(r), w109_sc_mul(c, b, d % c->n));
  return w109_sc_add(c, w109_dprec_a(r), bd);
}
/* key of the point log*G; returns 1 iff that point is a distinguished point
 * AND the canonical representative (y <= p - y, and x minimal under GLV6). */
static inline int w109_key_of_log(const w109_ctx *c, u128 log, unsigned dpb, u64 *key) {
  w109_pt P = w109_ec_mul(c, log, w109_G(c));
  if (P.inf) return 0;
  *key = w109_key(P.x, dpb);
  return w109_is_dp(P.x, dpb) && P.y <= c->p - P.y && w109_is_canon_x(c, P.x);
}

/* ----------------------------- run manifest ------------------------------ */
/* Sidecar file F.manifest written next to every DP file F (the 32-byte record
 * format is unchanged).  One key=value per line.  Host code only. */

/* FNV-1a over the 16 little-endian bytes of v */
static inline u64 w109_digest_mix(u64 h, u128 v) {
  int i;
  for (i = 0; i < 16; i++) {
    h ^= (u64)((uint8_t)(v >> (8 * i)));
    h *= 0x100000001B3ULL;
  }
  return h;
}
/* 64-bit digest of the step table: r, then for every k the STANDARD-form
 * affine coordinates of M_k and the scalar c_k, then DELTA and D.  Identical
 * in every binary built from this header with the same params and STEP_BITS. */
static inline u64 w109_step_digest(const w109_ctx *c) {
  u64 h = 0xCBF29CE484222325ULL;
  unsigned k;
  h = w109_digest_mix(h, (u128)W109_NSTEPS);
  if (c->glv6) h = w109_digest_mix(h, (u128)0x61F6ULL);
#ifdef W109_R96
  h = w109_digest_mix(h, (u128)0x9696ULL);
#endif
  for (k = 0; k < W109_NSTEPS; k++) {
    h = w109_digest_mix(h, w109_from_mont(c, c->Mx[k]));
    h = w109_digest_mix(h, w109_from_mont(c, c->My[k]));
    h = w109_digest_mix(h, c->Mc[k]);
  }
  h = w109_digest_mix(h, c->delta);
  h = w109_digest_mix(h, w109_from_mont(c, c->Dx));
  h = w109_digest_mix(h, w109_from_mont(c, c->Dy));
  return h;
}

#define W109_MANIFEST_VERSION 1
#define W109_MF_NKEYS 17
#define W109_MF_VALLEN 40
enum {
  W109_MF_VERSION = 0, W109_MF_CURVE, W109_MF_P, W109_MF_N, W109_MF_GX, W109_MF_GY, W109_MF_QX, W109_MF_QY,
  W109_MF_TABLE, W109_MF_SEED, W109_MF_DPB, W109_MF_STEP_BITS, W109_MF_CYC_PERIOD, W109_MF_CYC_LAG,
  W109_MF_NODE, W109_MF_EPOCH, W109_MF_DIGEST
};
typedef struct w109_manifest { char val[W109_MF_NKEYS][W109_MF_VALLEN]; } w109_manifest;

static inline const char *w109_manifest_key(int i) {
  static const char *const keys[W109_MF_NKEYS] = {
    "version", "curve", "p", "n", "gx", "gy", "qx", "qy", "table_mode", "seed", "dpb", "step_bits",
    "cyc_period", "cyc_lag", "node", "epoch", "step_digest"};
  return keys[i];
}
/* Q == NULL or table_mode: qx = qy = "-". */
static inline void w109_manifest_fill(w109_manifest *m, const w109_ctx *c, const w109_pt *Q, int table_mode,
                                      u64 seed, unsigned dpb, unsigned node, unsigned epoch) {
  u128 x, y;
  memset(m, 0, sizeof(*m));
  snprintf(m->val[W109_MF_VERSION], W109_MF_VALLEN, "%d", W109_MANIFEST_VERSION);
  snprintf(m->val[W109_MF_CURVE], W109_MF_VALLEN, "%s", c->name);
  w109_hex(c->p, m->val[W109_MF_P]);
  w109_hex(c->n, m->val[W109_MF_N]);
  w109_point_std(c, w109_G(c), &x, &y);
  w109_hex(x, m->val[W109_MF_GX]);
  w109_hex(y, m->val[W109_MF_GY]);
  if (Q && !table_mode && !Q->inf) {
    w109_point_std(c, *Q, &x, &y);
    w109_hex(x, m->val[W109_MF_QX]);
    w109_hex(y, m->val[W109_MF_QY]);
  } else {
    m->val[W109_MF_QX][0] = '-'; m->val[W109_MF_QX][1] = 0;
    m->val[W109_MF_QY][0] = '-'; m->val[W109_MF_QY][1] = 0;
  }
  snprintf(m->val[W109_MF_TABLE], W109_MF_VALLEN, "%d", table_mode ? 1 : 0);
  snprintf(m->val[W109_MF_SEED], W109_MF_VALLEN, "0x%llx", (unsigned long long)seed);
  snprintf(m->val[W109_MF_DPB], W109_MF_VALLEN, "%u", dpb);
  snprintf(m->val[W109_MF_STEP_BITS], W109_MF_VALLEN, "%d", (int)W109_STEP_BITS);
  snprintf(m->val[W109_MF_CYC_PERIOD], W109_MF_VALLEN, "%u", (unsigned)W109_CYC_PERIOD);
  snprintf(m->val[W109_MF_CYC_LAG], W109_MF_VALLEN, "%u", (unsigned)W109_CYC_LAG);
  snprintf(m->val[W109_MF_NODE], W109_MF_VALLEN, "%u", node);
  snprintf(m->val[W109_MF_EPOCH], W109_MF_VALLEN, "%u", epoch);
  snprintf(m->val[W109_MF_DIGEST], W109_MF_VALLEN, "%016llx", (unsigned long long)w109_step_digest(c));
}
/* Atomically write <dpfile>.manifest (tmp + rename).  Returns 0 on success. */
static inline int w109_manifest_write(const char *dpfile, const w109_manifest *m) {
  char path[4200], tmp[4300];
  FILE *f;
  int i, ok = 1;
  snprintf(path, sizeof(path), "%s.manifest", dpfile);
  snprintf(tmp, sizeof(tmp), "%s.tmp.%ld", path, (long)getpid());
  f = fopen(tmp, "w");
  if (!f) { perror(tmp); return -1; }
  for (i = 0; i < W109_MF_NKEYS; i++)
    if (fprintf(f, "%s=%s\n", w109_manifest_key(i), m->val[i]) < 0) ok = 0;
  if (fflush(f) != 0) ok = 0;
  if (fclose(f) != 0) ok = 0;
  if (ok && rename(tmp, path) != 0) ok = 0;
  if (!ok) { perror(path); remove(tmp); return -1; }
  return 0;
}
/* Compare <dpfile>.manifest with `want` (the caller's own parameters).
 * Returns:
 *     1  present and matching
 *     0  no manifest (ENOENT)
 *    -1  TRANSIENT: unreadable, incomplete, or a half-written manifest (a key
 *        is missing or a value is malformed).  The caller should retry on a
 *        later scan -- a file arriving over rsync/scp is briefly in this state.
 *    -2  PERMANENT mismatch: every key is present and well formed but a value
 *        (params, build, or Q) genuinely disagrees.  The file was produced for
 *        a different run / build and will never become valid; skip it for good.
 * (details on stderr).  Splitting -1 from -2 matters for the server: a
 * transient read must NOT permanently blacklist a healthy node's DP file.
 * Always compared: version, curve, p, n, gx, gy, seed, dpb, step_bits,
 * cyc_period, cyc_lag, step_digest.  Q: a table-mode file must carry "-";
 * any other file must carry exactly want's Q.  node, epoch and table_mode
 * are compared only with check_slot (a walker re-opening its own file).
 * If got_table != NULL it is set, on return 1, to the file's table_mode (0/1). */
static inline int w109_manifest_check(const char *dpfile, const w109_manifest *want, int check_slot,
                                      int *got_table) {
  char path[4200], line[256];
  char got[W109_MF_NKEYS][W109_MF_VALLEN];
  unsigned seen = 0;
  int i, incomplete = 0, mismatch = 0;
  FILE *f;
  snprintf(path, sizeof(path), "%s.manifest", dpfile);
  f = fopen(path, "r");
  if (!f) {
    if (errno == ENOENT) return 0;
    perror(path);
    return -1;                                        /* transient: e.g. EACCES while being copied */
  }
  int file_table;
  memset(got, 0, sizeof(got));
  while (fgets(line, (int)sizeof(line), f)) {
    char *eq = strchr(line, '='), *val, *e;
    if (!eq) continue;
    *eq = 0;
    val = eq + 1;
    e = val + strlen(val);
    while (e > val && (e[-1] == '\n' || e[-1] == '\r' || e[-1] == ' ' || e[-1] == '\t')) e--;
    *e = 0;
    for (i = 0; i < W109_MF_NKEYS; i++) if (!strcmp(line, w109_manifest_key(i))) break;
    if (i == W109_MF_NKEYS) continue;                 /* unknown key: ignored */
    if (strlen(val) >= (size_t)W109_MF_VALLEN) {
      fprintf(stderr, "w109: MANIFEST %s: value of '%s' is too long (incomplete/garbled?)\n", path, line);
      incomplete = 1;                                 /* a truncated read, not a genuine mismatch */
      continue;
    }
    memcpy(got[i], val, strlen(val) + 1);
    seen |= 1u << i;
  }
  fclose(f);
  /* A table (table_mode=1) is seed-INDEPENDENT: --seed only sets per-walker
   * start points, while a table entry is just (key, log) and a table-mode DP
   * record has b_w = 0, so neither uses run_seed.  When another process reads
   * such a file (!check_slot) its own seed is irrelevant -- do not compare it
   * (else day 2's new seed would reject day 1's perfectly good table). */
  file_table = (seen & (1u << W109_MF_TABLE)) && !strcmp(got[W109_MF_TABLE], "1");
  for (i = 0; i < W109_MF_NKEYS; i++) {
    int cmp = 1;
    if (!(seen & (1u << i))) {
      fprintf(stderr, "w109: MANIFEST %s: key '%s' is missing (half-written manifest?)\n", path,
              w109_manifest_key(i));
      incomplete = 1;                                 /* a manifest still in transit; retry later */
      continue;
    }
    if (i == W109_MF_QX || i == W109_MF_QY) cmp = 0;  /* handled below */
    if ((i == W109_MF_NODE || i == W109_MF_EPOCH || i == W109_MF_TABLE) && !check_slot) cmp = 0;
    if (i == W109_MF_SEED && file_table && !check_slot) cmp = 0;  /* table: seed-independent */
    if (cmp && strcmp(got[i], want->val[i]) != 0) {
      fprintf(stderr, "w109: MANIFEST MISMATCH %s: %s is '%s' in the manifest, this process has '%s'\n", path,
              w109_manifest_key(i), got[i], want->val[i]);
      mismatch = 1;
    }
  }
  /* Q / table_mode consistency is a genuine content check only once every key
   * parsed; on an incomplete manifest the values below may not have arrived. */
  if (!incomplete) {
    if (!strcmp(got[W109_MF_TABLE], "1")) {
      if (strcmp(got[W109_MF_QX], "-") != 0 || strcmp(got[W109_MF_QY], "-") != 0) {
        fprintf(stderr, "w109: MANIFEST %s: table_mode=1 but Q is not '-'\n", path);
        mismatch = 1;
      }
    } else if (!strcmp(got[W109_MF_TABLE], "0")) {
      if (strcmp(got[W109_MF_QX], want->val[W109_MF_QX]) != 0 ||
          strcmp(got[W109_MF_QY], want->val[W109_MF_QY]) != 0) {
        fprintf(stderr, "w109: MANIFEST MISMATCH %s: Q is (%s, %s) in the manifest, this process has (%s, %s)\n",
                path, got[W109_MF_QX], got[W109_MF_QY], want->val[W109_MF_QX], want->val[W109_MF_QY]);
        mismatch = 1;
      }
    } else {
      fprintf(stderr, "w109: MANIFEST %s: bad table_mode '%s'\n", path, got[W109_MF_TABLE]);
      mismatch = 1;
    }
  }
  if (incomplete) return -1;                           /* retry: a later read may complete */
  if (mismatch) return -2;                             /* permanent: wrong run / build */
  if (got_table) *got_table = (strcmp(got[W109_MF_TABLE], "1") == 0) ? 1 : 0;
  return 1;
}

#endif /* WALK109_H */
