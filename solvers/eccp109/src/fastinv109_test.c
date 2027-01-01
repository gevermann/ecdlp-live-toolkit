/*
 * fastinv109_test.c -- Differential test for fastinv109.h vs walk109.h
 * reference inversion and trail replay (works under both W109_R116 and R=2^128).
 */
#include <stdio.h>
#include <stdlib.h>
#include "walk109.h"
#include "fastinv109.h"

static int test_curve_invs(const char *label, u128 p, u128 a, u128 b, u128 n, u128 gx, u128 gy, int walk_check) {
  static w109_ctx c;
  w109_invctx ic;
  if (w109_ctx_init(&c, label, p, a, b, n, gx, gy) != 0) return 1;
  w109_invctx_init(&ic, &c);

  u128 edges[] = {
    0, 1, 2, 3, 4,
    ((u128)1 << 32), ((u128)1 << 62) - 1, ((u128)1 << 62),
    ((u128)1 << 64) - 1, ((u128)1 << 64), ((u128)1 << 64) + 1,
    p - 1, p - 2, p - 3, p / 2,
    p, p + 1, 2 * p, 2 * p + 5, ((u128)1 << 127)
  };
  for (size_t i = 0; i < sizeof(edges) / sizeof(edges[0]); i++) {
    u128 xr = edges[i] % p;
    u128 ref = w109_finv(&c, xr);
    u128 got = w109_finv_fast(&c, &ic, edges[i]); /* intentionally pass unreduced >= p too */
    if (got != ref) {
      fprintf(stderr, "fastinv109_test: [%s] edge %zu failed\n", label, i);
      return 1;
    }
  }

  u64 st = 0x51a7c0de12345678ULL ^ (u64)p;
  for (int i = 0; i < 100000; i++) {
    u128 x = w109_draw128(&st) % p;
    u128 xm = x ? w109_to_mont(&c, x) : 0;
    u128 got = w109_finv_fast(&c, &ic, xm);
    if (x == 0) {
      if (got != 0) return 1;
      continue;
    }
    if (w109_fmul(&c, xm, got) != c.fp.one) {
      fprintf(stderr, "fastinv109_test: [%s] mul check failed i=%d\n", label, i);
      return 1;
    }
    if (i < 10000 && got != w109_finv(&c, xm)) {
      fprintf(stderr, "fastinv109_test: [%s] ref mismatch i=%d\n", label, i);
      return 1;
    }
  }

  if (walk_check) {
    u128 d = 0x123456789abcdefULL % c.n;
    if (d == 0) d = 1;
    w109_pt Q = w109_ec_mul(&c, d, w109_G(&c));
    u64 seed = 0x1097ab1eULL;
    for (unsigned node = 0; node < 4; node++) {
      u64 id = W109_ID_ENC(node, 0, 0, W109_FLAGS(0, 1));
      u128 x1, y1, a1, x2, y2, a2;
      int n1, n2;
      u64 l1, l2;
      int r1 = w109_replay(&c, &Q, seed, id, 8, &x1, &y1, &a1, &n1, &l1);
      w109_pt S; u128 a0, bw;
      int sv = w109_start(&c, &Q, seed, id, &S, &a0, &bw);
      int r2 = sv ? w109_trail_fast(&c, &ic, S, a0, 8, &x2, &y2, &a2, &n2, &l2) : 0;
      if (r1 != r2 || (r1 && (x1 != x2 || y1 != y2 || a1 != a2 || n1 != n2 || l1 != l2))) {
        fprintf(stderr, "fastinv109_test: [%s] trail mismatch node=%u\n", label, node);
        return 1;
      }
      if (r1) {
        struct dprec rec;
        u64 key = w109_key(x1, 8);
        if (!w109_replay_id_fast(&c, &ic, &Q, seed, id, 8, key, &rec) ||
            rec.key != key || w109_dprec_a(&rec) != a1 || w109_dprec_neg(&rec) != n1) {
          fprintf(stderr, "fastinv109_test: [%s] replay_id_fast mismatch node=%u\n", label, node);
          return 1;
        }
      }
    }
  }
  return 0;
}

int main(void) {
  static w109_ctx eccp;
  if (w109_load_params("params/eccp109.txt", &eccp) != 0) return 1;
  u128 gx, gy;
  w109_point_std(&eccp, w109_G(&eccp), &gx, &gy);
  if (test_curve_invs("eccp109", eccp.p, w109_from_mont(&eccp, eccp.a),
                      w109_from_mont(&eccp, eccp.b), eccp.n, gx, gy, 1) != 0)
    return 1;
  /* Test near 2^112..2^113 boundary using params/secp112r1.txt under both R=2^116 and R=2^128. */
  static w109_ctx s112;
  if (w109_load_params("params/secp112r1.txt", &s112) != 0) return 1;
  w109_point_std(&s112, w109_G(&s112), &gx, &gy);
  if (test_curve_invs("secp112r1", s112.p, w109_from_mont(&s112, s112.a),
                      w109_from_mont(&s112, s112.b), s112.n, gx, gy, 1) != 0)
    return 1;
  printf("fastinv109_test: ok\n");
  return 0;
}
