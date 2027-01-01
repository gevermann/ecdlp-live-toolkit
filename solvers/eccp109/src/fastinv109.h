/*
 * fastinv109.h -- Fast multi-bit CTZ Kaliski almost-Montgomery-inverse and
 * trail replay for ECCp-109 (and all odd primes p < 2^113).
 *
 * Replaces w109_mpow(p - 2) (~155 Montgomery multiplies/step) in CPU trail
 * replay with Kaliski's shift-only binary GCD using multi-bit ctz jumps and
 * a small table T_k = R^3 * 2^-k mod p (228 x u128 = 3.6 KB, fits in L1).
 *
 * Loop invariant (for u, v > 0):
 *   u*s + v*r == p,   0 <= r, s <= p < 2^113,   k <= 2 * bitlen(p) <= 226.
 * Because u >= 2^tz before (u >>= tz, s <<= tz), s << tz <= p < 2^113 << 2^128,
 * so neither r nor s can overflow u128. Also reproduces walk109.h bit-for-bit.
 *
 * C11 and C++17 compatible.
 */
#ifndef FASTINV109_H
#define FASTINV109_H

#include "walk109.h"

#define W109_KAL_TMAX 228 /* 2 * 113 + 2: covers every odd prime p < 2^113 */

typedef struct {
  u128 p;
  u128 T[W109_KAL_TMAX]; /* T[k] = R^3 * 2^-k mod p */
} w109_invctx;

static inline void w109_invctx_init(w109_invctx *ic, const w109_ctx *c) {
  u128 r3 = w109_mm(&c->fp, c->fp.r2, c->fp.r2);
  u128 inv2m = w109_to_mont(c, (c->p + 1) >> 1);
  u128 cur = r3;
  ic->p = c->p;
  for (int k = 0; k < W109_KAL_TMAX; k++) {
    ic->T[k] = cur;
    cur = w109_mm(&c->fp, cur, inv2m);
  }
}

/* Strip trailing zero bits from nonzero x, shifting cofactor y left by the same
 * count and incrementing *k. Caller ensures x > 0 and x*y <= p < 2^113. */
static inline u128 w109_kal_strip_u128(u128 x, u128 *y, int *k) {
  if ((uint64_t)x == 0) {
    x >>= 64;
    *y <<= 64;
    *k += 64;
  }
  int tz = __builtin_ctzll((uint64_t)x);
  if (tz) {
    x >>= tz;
    *y <<= tz;
    *k += tz;
  }
  return x;
}

/* Montgomery inverse matching w109_finv(c, x_mont) bit-for-bit.
 * Reduces x_mont >= p safely to [0, p) so unreduced inputs never read OOB in T[]. */
static inline u128 w109_finv_fast(const w109_ctx *c, const w109_invctx *ic, u128 x_mont) {
  const u128 p = ic->p;
  if (x_mont >= p) x_mont %= p;
  if (x_mont == 0) return 0;
  u128 u = p, v = x_mont, r = 0, s = 1;
  int k = 0;
  /* r == 0 initially, so shifting it while stripping v is a no-op. */
  if ((uint64_t)v == 0) { v >>= 64; k += 64; }
  {
    int tz = __builtin_ctzll((uint64_t)v);
    if (tz) { v >>= tz; k += tz; }
  }
  for (;;) {
    /* u and v are both odd and > 0. */
    if ((u | v) >> 64 == 0) {
      /* Fast 64-bit inner loop once both u and v fit in uint64_t. */
      uint64_t ul = (uint64_t)u, vl = (uint64_t)v;
      for (;;) {
        if (ul >= vl) {
          ul -= vl;
          r += s;
          if (ul == 0) return w109_mm(&c->fp, s, ic->T[k]);
          int tz = __builtin_ctzll(ul);
          ul >>= tz; s <<= tz; k += tz;
        } else {
          vl -= ul; /* vl > ul >= 1 => vl >= 1 */
          s += r;
          int tz = __builtin_ctzll(vl);
          vl >>= tz; r <<= tz; k += tz;
        }
      }
    }
    if (u >= v) {
      u -= v;
      r += s;
      if (u == 0) return w109_mm(&c->fp, s, ic->T[k]);
      u = w109_kal_strip_u128(u, &s, &k);
    } else {
      v -= u; /* v > u >= 1 => v >= 1 */
      s += r;
      v = w109_kal_strip_u128(v, &r, &k);
    }
  }
}

/* Fast single-trail walk matching w109_trail() bit-for-bit. */
static inline int w109_trail_fast(const w109_ctx *c, const w109_invctx *ic, w109_pt S,
                                  u128 a_start, unsigned dpb, u128 *xo, u128 *yo,
                                  u128 *ao, int *nego, u64 *leno) {
  u128 x, y, a = a_start;
  int neg = 0;
  unsigned off = 0;
  u64 len = 0;
  uint32_t cyc;
  const u64 maxlen = w109_maxlen(dpb);
  if (S.inf || dpb > W109_DPB_MAX) return 0;
  x = S.x; y = S.y;
  w109_canon(c, &y, &a, &neg);
  cyc = w109_cyc_tag(x);
  for (;;) {
    unsigned k = (w109_branchk(x) + off) & W109_STEPMASK;
    u128 dd = w109_fsub(c, c->Mx[k], x);
    if (dd == 0) return 0;
    if (!w109_step_core(c, &x, &y, &a, &neg, k, w109_finv_fast(c, ic, dd))) {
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

/* Fast replay of a seed-only 16-byte record (key, id) matching w109_replay_id(). */
static inline int w109_replay_id_fast(const w109_ctx *c, const w109_invctx *ic,
                                      const w109_pt *Q, u64 run_seed, u64 id,
                                      unsigned dpb, u64 expected_key, struct dprec *out) {
  w109_pt S; u128 a0, bw, x, y, a; int neg; u64 len;
  if (!w109_start(c, Q, run_seed, id, &S, &a0, &bw)) return 0;
  if (!w109_trail_fast(c, ic, S, a0, dpb, &x, &y, &a, &neg, &len)) return 0;
  *out = w109_dprec_make(x, dpb, id, a, neg);
  return out->key == expected_key;
}

#endif /* FASTINV109_H */
