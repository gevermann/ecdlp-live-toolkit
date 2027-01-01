
/*
 * hosttest.c -- unit tests for walk109.h (exit status != 0 on failure).
 *
 *   hosttest [paramsdir=params] [dumpfile=hosttest_ops.txt] [nops=2000]
 *
 * Built with -DW109_R96 (R = 2^96, the bn-96 build) the 109-bit curve is
 * replaced by bn96 (eccp109 does not fit 96-bit limbs).  Both builds also
 * run the 6-fold GLV curve bn36 (a = 0) end to end.
 *
 * Tests:
 *   1. dump random field / scalar / EC ops (+ the whole step table, the step
 *      bits and forced Montgomery final-subtraction products) for
 *      tools/check_field.py to verify with Python big ints
 *   2. n*G == O, D on curve, all M_k on curve, Jacobian mul == affine mul
 *   3. walk determinism (single-step API == batched API == replay)
 *   4. TABLE COMPATIBILITY: Q-walk trail vs pure-G walk from the same point
 *   5. solve-formula unit test on constructed collisions
 *   6. record encode/decode, table-mode walkers, a full mini rho on ecdlp36
 *   7. epoch: slot derivation (epoch 0 == revision-1 slot), id flags, walkers
 *   8. relation check: accept real records, reject mutated ones (incl. the
 *      (-a,-s) sign flip that only the canonical-y test can catch)
 *   9. short-cycle rule: a constructed fruitless 2-cycle (step table with all
 *      M_k equal) must be abandoned by walker, batch, trail and replay; forced
 *      tag match / mismatch on the real table
 *
 * Written to compile both as C11 and as C++17.
 */
#include "walk109.h"

static int g_fails = 0;
#define CHECK(cond, msg) \
  do { if (!(cond)) { g_fails++; if (g_fails <= 50) fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg); } } while (0)

static const char *H(u128 v) {
  static char bufs[8][36];
  static int idx = 0;
  idx = (idx + 1) & 7;
  return w109_hex(v, bufs[idx]);
}
static u128 rnd_below(u64 *st, u128 m) { return w109_draw128(st) % m; }

static void dump_pt(FILE *f, const w109_ctx *c, w109_pt P) {
  if (P.inf) fprintf(f, " inf inf");
  else fprintf(f, " %s %s", H(w109_from_mont(c, P.x)), H(w109_from_mont(c, P.y)));
}

/* a*b mod m by shift-and-add: independent of the Montgomery code (a < m) */
static u128 mulmod_slow(const w109_mod *M, u128 a, u128 b) {
  u128 r = 0;
  int i;
  for (i = 127; i >= 0; i--) {
    r = w109_madd(M, r, r);
    if ((b >> i) & 1) r = w109_madd(M, r, a);
  }
  return r;
}

/* ---------------------------------------------------------------- test 1 */
/* Montgomery products whose final conditional subtraction fires ("mmulfs") */
static void dump_finalsub(FILE *f, const w109_mod *M, u64 seed, const char *label) {
  enum { WANT = 16 };
  u128 va[WANT], vb[WANT];
  u64 st = seed;
  size_t got, i;
#ifdef W109_R96
  if ((M->m >> 88) == 0) return;      /* b < m too rare (probability m / 2^96) to search for */
  got = w109_finalsub_vectors(M, &st, va, vb, WANT, (u64)1 << 28);
  CHECK(got == WANT, "final-subtraction vectors found (R = 2^96)");
#else
#ifdef W109_R116
  if ((M->m >> 58) == 0) {
    got = w109_finalsub_vectors(M, &st, va, vb, WANT, (u64)1 << 16);
    CHECK(got == 0, "final subtraction is unreachable for m < 2^58");
    return;
  }
#else
  if ((M->m >> 64) == 0) {
    got = w109_finalsub_vectors(M, &st, va, vb, WANT, (u64)1 << 16);
    CHECK(got == 0, "final subtraction is unreachable for m < 2^64");
    return;
  }
#endif
  if ((M->m >> 100) == 0) return;     /* vectors too rare to search for */
  got = w109_finalsub_vectors(M, &st, va, vb, WANT, (u64)1 << 28);
  CHECK(got == WANT, "final-subtraction vectors found");
#endif
  for (i = 0; i < got; i++) {
    const u128 a = va[i], b = vb[i];
    const u128 u = w109_mm_unred(M, a, b), r = w109_mm(M, a, b);
    CHECK(a != 0 && b != 0 && a < M->m && b < M->m, "final-sub vector range");
    CHECK(u >= M->m && u < 2 * M->m, "final-sub vector: unreduced result in [m, 2m)");
    CHECK(r == u - M->m && r < M->m, "final-sub vector: mm == unreduced - m");
    CHECK(w109_mm(M, b, a) == r, "final-sub vector: commutative");
    /* r * R == a * b (mod m), checked without any Montgomery arithmetic */
    CHECK(mulmod_slow(M, r, M->one) == mulmod_slow(M, a, b), "final-sub vector: r*R == a*b (mod m)");
    fprintf(f, "mmulfs %s %s %s\n", H(a), H(b), H(r));
  }
  printf("  [%s] %zu forced final-subtraction products dumped\n", label, got);
}

static void dump_mod(FILE *f, u128 m, int nops, u64 seed) {
  w109_mod M;
  u64 st = seed;
  int i;
  if (w109_mod_init(&M, m) != 0) { CHECK(0, "mod_init for synthetic modulus"); return; }
  fprintf(f, "mod %s\n", H(m));
  for (i = 0; i < nops; i++) {
    u128 x = rnd_below(&st, m), y = rnd_below(&st, m);
    if (i < 6) {
      u128 e[6];
      e[0] = 0; e[1] = 1; e[2] = m - 1; e[3] = m - 2; e[4] = (m - 1) / 2; e[5] = 2;
      x = e[i]; y = e[(i + 2) % 6];
    }
    if (i == 6) { x = m - 1; y = m - 1; }
    fprintf(f, "tomont %s %s\n", H(x), H(w109_mm(&M, x, M.r2)));
    fprintf(f, "mmul %s %s %s\n", H(x), H(y), H(w109_mm(&M, x, y)));
  }
  dump_finalsub(f, &M, seed ^ 0xF5F5F5ULL, "synthetic modulus");
  fprintf(f, "end\n");
}

static void dump_curve(FILE *f, const w109_ctx *c, int nops, u64 seed) {
  u64 st = seed;
  int i, nec = nops / 4 > 8 ? nops / 4 : 8;
  unsigned k;
  w109_pt G = w109_G(c);
  fprintf(f, "curve %s %s %s %s %s %s %s\n", c->name, H(c->p), H(w109_from_mont(c, c->a)),
          H(w109_from_mont(c, c->b)), H(c->n), H(w109_from_mont(c, c->gx)), H(w109_from_mont(c, c->gy)));
#if W109_GLV6
  if (c->glv6) fprintf(f, "glv %s %s\n", H(w109_from_mont(c, c->omega)), H(c->lam));
#endif
  for (i = 0; i < nops; i++) {
    u128 x = rnd_below(&st, c->p), y = rnd_below(&st, c->p);
    u128 u = rnd_below(&st, c->n), v = rnd_below(&st, c->n);
    u128 X, Y, yc, ad;
    int fl;
    if (i < 8) {
      u128 e[8], g[8];
      e[0] = 0; e[1] = 1; e[2] = 2; e[3] = c->p - 1; e[4] = c->p - 2; e[5] = (c->p - 1) / 2; e[6] = (c->p + 1) / 2; e[7] = 3;
      g[0] = 0; g[1] = 1; g[2] = 2; g[3] = c->n - 1; g[4] = c->n - 2; g[5] = (c->n - 1) / 2; g[6] = (c->n + 1) / 2; g[7] = 3;
      x = e[i]; y = e[(i + 3) % 8]; u = g[i]; v = g[(i + 3) % 8];
    }
    X = w109_to_mont(c, x); Y = w109_to_mont(c, y);
    CHECK(w109_from_mont(c, X) == x, "to_mont/from_mont roundtrip");
    fprintf(f, "tomont %s %s\n", H(x), H(X));
    fprintf(f, "mmul %s %s %s\n", H(X), H(Y), H(w109_fmul(c, X, Y)));
    fprintf(f, "fmul %s %s %s\n", H(x), H(y), H(w109_from_mont(c, w109_fmul(c, X, Y))));
    fprintf(f, "fadd %s %s %s\n", H(x), H(y), H(w109_from_mont(c, w109_fadd(c, X, Y))));
    fprintf(f, "fsub %s %s %s\n", H(x), H(y), H(w109_from_mont(c, w109_fsub(c, X, Y))));
    fprintf(f, "fneg %s %s\n", H(x), H(w109_from_mont(c, w109_fneg(c, X))));
    fprintf(f, "finv %s %s\n", H(x), H(w109_from_mont(c, w109_finv(c, X))));
    fprintf(f, "branchk %s %u\n", H(X), w109_branchk(X));
    CHECK(w109_branchk(X) < W109_NSTEPS, "branchk range");
#if W109_GLV6
    {
      u128 xc = X;
      yc = Y; ad = 0; fl = 0;
      w109_canon(c, &xc, &yc, &ad, &fl);
      fprintf(f, "canonx %s %s %d\n", H(X), H(xc), fl >> 1);
      fprintf(f, "canon %s %s %d\n", H(Y), H(yc), fl);
    }
#else
    yc = Y; ad = 0; fl = 0;
    w109_canon(c, &yc, &ad, &fl);
    fprintf(f, "canon %s %s %d\n", H(Y), H(yc), fl);
#endif
    fprintf(f, "sadd %s %s %s\n", H(u), H(v), H(w109_sc_add(c, u, v)));
    fprintf(f, "ssub %s %s %s\n", H(u), H(v), H(w109_sc_sub(c, u, v)));
    fprintf(f, "sneg %s %s\n", H(u), H(w109_sc_neg(c, u)));
    fprintf(f, "smul %s %s %s\n", H(u), H(v), H(w109_sc_mul(c, u, v)));
    if (u != 0) {
      u128 ui = w109_sc_inv(c, u);
      CHECK(w109_sc_mul(c, u, ui) == 1, "scalar inverse");
      fprintf(f, "sinv %s %s\n", H(u), H(ui));
    }
  }
  dump_finalsub(f, &c->fp, seed ^ 0xF1F1F1ULL, c->name);
  for (i = 0; i < nec; i++) {
    u128 k1 = rnd_below(&st, c->n), k2 = rnd_below(&st, c->n), kb = w109_draw128(&st);
    w109_pt P, Q2, R;
    if (k1 == 0) k1 = 1;
    if (k2 == 0) k2 = 2;
    if (i == 0) kb = c->n;
    if (i == 1) kb = c->n - 1;
    if (i == 2) kb = c->n + 1;
    P = w109_ec_mul(c, k1, G);
    Q2 = w109_ec_mul(c, k2, G);
    CHECK(w109_ec_oncurve(c, P) && !P.inf, "k*G on curve");
    if (i < 64) {
      CHECK(w109_pt_eq(P, w109_ec_mul_affine(c, k1, G)), "Jacobian mul == affine mul");
      CHECK(w109_pt_eq(w109_ec_mul(c, kb, Q2), w109_ec_mul_affine(c, kb, Q2)), "Jacobian mul == affine mul (big k)");
    }
    fprintf(f, "ecmul %s", H(k1)); dump_pt(f, c, G); dump_pt(f, c, P); fprintf(f, "\n");
    R = w109_ec_mul(c, kb, Q2);
    fprintf(f, "ecmul %s", H(kb)); dump_pt(f, c, Q2); dump_pt(f, c, R); fprintf(f, "\n");
    R = w109_ec_add(c, P, Q2);
    fprintf(f, "ecadd"); dump_pt(f, c, P); dump_pt(f, c, Q2); dump_pt(f, c, R); fprintf(f, "\n");
    R = w109_ec_dbl(c, P);
    fprintf(f, "ecdbl"); dump_pt(f, c, P); dump_pt(f, c, R); fprintf(f, "\n");
    if (i < 8) {
      R = w109_ec_add(c, P, P);
      fprintf(f, "ecadd"); dump_pt(f, c, P); dump_pt(f, c, P); dump_pt(f, c, R); fprintf(f, "\n");
      R = w109_ec_add(c, P, w109_ec_neg(c, P));
      CHECK(R.inf, "P + (-P) == O");
      fprintf(f, "ecadd"); dump_pt(f, c, P); dump_pt(f, c, w109_ec_neg(c, P)); dump_pt(f, c, R); fprintf(f, "\n");
      R = w109_ec_add(c, P, w109_pt_inf());
      fprintf(f, "ecadd"); dump_pt(f, c, P); dump_pt(f, c, w109_pt_inf()); dump_pt(f, c, R); fprintf(f, "\n");
      R = w109_ec_add(c, w109_pt_inf(), Q2);
      fprintf(f, "ecadd"); dump_pt(f, c, w109_pt_inf()); dump_pt(f, c, Q2); dump_pt(f, c, R); fprintf(f, "\n");
    }
  }
  for (k = 0; k < W109_NSTEPS; k++) {
    fprintf(f, "step %u %s", k, H(c->Mc[k]));
    dump_pt(f, c, w109_pt_make(c->Mx[k], c->My[k]));
    fprintf(f, "\n");
  }
  fprintf(f, "delta %s", H(c->delta)); dump_pt(f, c, w109_D(c)); fprintf(f, "\n");
  fprintf(f, "end\n");
}

/* ---------------------------------------------------------------- test 2 */
static void test_curve_basics(const w109_ctx *c) {
  unsigned k;
  w109_pt G = w109_G(c);
  CHECK(w109_ec_oncurve(c, G), "G on curve");
  CHECK(w109_ec_mul(c, c->n, G).inf, "n*G == O");
  CHECK(w109_ec_mul_affine(c, c->n, G).inf, "n*G == O (affine)");
  CHECK(!w109_ec_mul(c, c->n - 1, G).inf, "(n-1)*G != O");
  CHECK(w109_ec_oncurve(c, w109_D(c)), "D on curve");
  CHECK(w109_pt_eq(w109_D(c), w109_ec_mul_affine(c, c->delta, G)), "D == DELTA*G");
  CHECK(c->delta != 0 && c->delta < c->n, "DELTA range");
  for (k = 0; k < W109_NSTEPS; k++) {
    w109_pt M = w109_pt_make(c->Mx[k], c->My[k]);
    CHECK(w109_ec_oncurve(c, M), "M_k on curve");
    CHECK(c->Mc[k] != 0 && c->Mc[k] < c->n, "c_k range");
    if ((k & 63) == 0) CHECK(w109_pt_eq(M, w109_ec_mul_affine(c, c->Mc[k], G)), "M_k == c_k*G");
  }
  CHECK(c->fp.one == w109_to_mont(c, 1), "one == to_mont(1)");
  printf("  [%s] curve basics done\n", c->name);
}

/* ---------------------------------------------------------------- test 3 */
static void test_determinism(const w109_ctx *c, unsigned dpb, u64 seed) {
  u64 st = seed ^ 0x1234;
  u128 d0 = rnd_below(&st, c->n - 1) + 1;
  w109_pt Q = w109_ec_mul(c, d0, w109_G(c));
  uint32_t w;
  for (w = 0; w < 6; w++) {
    w109_walker A, B, C;
    w109_batch bt;
    struct dprec ra, rb, rc;
    u128 x1, y1, a1, x2, y2, a2;
    int n1, n2, got, i, r;
    u64 l1, l2;
    memset(&ra, 0, sizeof ra); memset(&rb, 0, sizeof rb); memset(&rc, 0, sizeof rc);
    CHECK(w109_walker_init(c, &Q, seed, 5, w, 0, &A), "walker init A");
    CHECK(w109_walker_init(c, &Q, seed, 5, w, 0, &B), "walker init B");
    CHECK(w109_walker_init(c, &Q, seed, 5, w, 0, &C), "walker init C");
    got = 0;
    for (i = 0; i < 100000000 && !got; i++) { r = w109_walker_step(c, &A, dpb, &ra); if (r == W109_STEP_DP) got = 1; if (r < 0) break; }
    CHECK(got, "walker A reaches a DP");
    got = 0;
    for (i = 0; i < 100000000 && !got; i++) { r = w109_walker_step(c, &B, dpb, &rb); if (r == W109_STEP_DP) got = 1; if (r < 0) break; }
    CHECK(got, "walker B reaches a DP");
    CHECK(memcmp(&ra, &rb, sizeof ra) == 0, "same walker -> same first DP record");
    CHECK(w109_batch_init(&bt, 1) == 0, "batch init");
    got = 0;
    for (i = 0; i < 100000000 && !got; i++) { if (w109_batch_step(c, &C, 1, dpb, &bt, &rc, NULL, NULL) == 1) got = 1; if (!C.alive) break; }
    w109_batch_free(&bt);
    CHECK(got && memcmp(&ra, &rc, sizeof ra) == 0, "batched stepping == single stepping");
    CHECK(w109_replay(c, &Q, seed, ra.id, dpb, &x1, &y1, &a1, &n1, &l1), "replay 1");
    CHECK(w109_replay(c, &Q, seed, ra.id, dpb, &x2, &y2, &a2, &n2, &l2), "replay 2");
    CHECK(x1 == x2 && y1 == y2 && a1 == a2 && n1 == n2 && l1 == l2, "replay deterministic");
    CHECK(w109_key(x1, dpb) == ra.key && a1 == w109_dprec_a(&ra) && n1 == w109_dprec_neg(&ra), "replay == record");
    CHECK(w109_check_record(c, &Q, seed, dpb, &ra), "check_record");
    CHECK(w109_check_relation(c, &Q, seed, dpb, &ra), "check_relation");
    {
      /* the DP really equals a*G + s*b*Q, s = the symmetry element (+-lambda^rot under GLV) */
#if W109_GLV6
      u128 b = w109_id_b(c, seed, ra.id);
      w109_pt P = w109_ec_add(c, w109_ec_mul(c, a1, w109_G(c)), w109_ec_mul(c, w109_sym_mul(c, n1, b), Q));
#else
      u128 b = w109_id_b(c, seed, ra.id);
      w109_pt P = w109_ec_add(c, w109_ec_mul(c, a1, w109_G(c)), w109_ec_mul(c, n1 ? w109_sc_neg(c, b) : b, Q));
#endif
      CHECK(!P.inf && P.x == x1 && P.y == y1, "DP == a*G + s*b*Q");
    }
  }
  printf("  [%s] determinism done\n", c->name);
}

/* ---------------------------------------------------------------- test 4 */
static void test_table_compat(const w109_ctx *c, unsigned dpb, size_t nw, size_t ntrails, u64 seed) {
  u64 st = seed * 77 + 5;
  u128 d0 = rnd_below(&st, c->n - 1) + 1;
  w109_pt G = w109_G(c), Q = w109_ec_mul(c, d0, G);
  w109_walker *wk = (w109_walker *)malloc(nw * sizeof(w109_walker));
  struct dprec *out = (struct dprec *)malloc(nw * sizeof(struct dprec));
  w109_batch bt;
  size_t i, done = 0, flips = 0;
  u64 iters = 0, cycles = 0;
  if (!wk || !out || w109_batch_init(&bt, nw) != 0) { CHECK(0, "alloc"); free(wk); free(out); return; }
  for (i = 0; i < nw; i++) CHECK(w109_walker_init(c, &Q, seed, 3, (uint32_t)i, 0, &wk[i]), "walker init");
  while (done < ntrails && iters < ((u64)1 << 26)) {
    size_t nd = w109_batch_step(c, wk, nw, dpb, &bt, out, NULL, &cycles);
    iters++;
    for (i = 0; i < nd && done < ntrails; i++, done++) {
      const struct dprec *r = &out[i];
      u128 x, y, a, x2, y2, L, aw, bw, a0, b2, g, expect, bd;
      int neg, neg2, yn = 0;
      u64 len, len2, key2;
      w109_pt S, P, T;
      /* Q-walk, replayed from its id */
      CHECK(w109_replay(c, &Q, seed, r->id, dpb, &x, &y, &a, &neg, &len), "replay of emitted record");
      CHECK(w109_key(x, dpb) == r->key && a == w109_dprec_a(r) && neg == w109_dprec_neg(r), "record == replay");
      /* the same start POINT expressed as a multiple of G */
      w109_slot_scalars(c, seed, W109_ID_NODE(r->id), W109_ID_W(r->id), W109_ID_FLAGS(r->id), &aw, &bw);
      CHECK(bw != 0, "Q-walk has b != 0");
      CHECK(w109_start(c, &Q, seed, r->id, &S, &a0, &b2), "start valid");
      CHECK(b2 == bw && a0 == w109_sc_add(c, aw, w109_sc_mul(c, c->delta, (u128)W109_ID_J(r->id))), "start scalars");
      g = w109_sc_add(c, a0, w109_sc_mul(c, bw, d0));
      P = w109_ec_mul(c, g, G);
      CHECK(w109_pt_eq(P, S), "start point == (a_start + b*d0)*G");
      /* independent pure-G walk */
      CHECK(w109_trail(c, P, g, dpb, &x2, &y2, &L, &neg2, &len2), "G-walk reaches a DP");
      CHECK(x2 == x && y2 == y, "TABLE COMPAT: identical DP");
      CHECK(len2 == len && neg2 == neg, "TABLE COMPAT: identical length/sign");
      bd = w109_sc_mul(c, bw, d0);
#if W109_GLV6
      expect = w109_sc_add(c, a, w109_sym_mul(c, neg, bd));
      CHECK(L == expect, "TABLE COMPAT: log == a + s*b*d0");
      CHECK(w109_record_log(c, seed, r, d0) == L, "record_log");
      T = w109_ec_mul(c, L, G);
      CHECK(!T.inf && T.x == x, "log*G has the DP x");
      if (!T.inf) { u128 tx = T.x, ty = T.y, ta = 0; w109_canon(c, &tx, &ty, &ta, &yn); CHECK(tx == x && ty == y && yn == 0, "log*G == canonical DP point"); }
#else
      expect = w109_sc_add(c, a, neg ? w109_sc_neg(c, bd) : bd);
      CHECK(L == expect, "TABLE COMPAT: log == a + s*b*d0");
      CHECK(w109_record_log(c, seed, r, d0) == L, "record_log");
      T = w109_ec_mul(c, L, G);
      CHECK(!T.inf && T.x == x, "log*G has the DP x");
      if (!T.inf) { u128 ty = T.y, ta = 0; w109_canon(c, &ty, &ta, &yn); CHECK(ty == y && yn == 0, "log*G == canonical DP point"); }
#endif
      CHECK(w109_key_of_log(c, L, dpb, &key2) && key2 == r->key, "key_of_log");
      if (neg) flips++;
    }
  }
  CHECK(done == ntrails, "enough trails produced");
  CHECK(ntrails < 16 || (flips > 0 && flips < done), "both signs occur");
  CHECK(cycles == 0, "no short-cycle abandon on ordinary short trails");
  printf("  [%s] table-compatibility: %zu trails OK-checked (dpb=%u, %zu with s=-1)\n", c->name, done, dpb, flips);
  w109_batch_free(&bt); free(wk); free(out);
}

/* table-mode walkers: b = 0, a is the log */
static void test_table_mode(const w109_ctx *c, unsigned dpb, size_t nw, size_t ntrails, u64 seed) {
  w109_walker *wk = (w109_walker *)malloc(nw * sizeof(w109_walker));
  struct dprec *out = (struct dprec *)malloc(nw * sizeof(struct dprec));
  w109_batch bt;
  size_t i, done = 0;
  u64 iters = 0;
  if (!wk || !out || w109_batch_init(&bt, nw) != 0) { CHECK(0, "alloc"); free(wk); free(out); return; }
  for (i = 0; i < nw; i++) CHECK(w109_walker_init(c, NULL, seed, 9, (uint32_t)i, W109_FLAG_TABLE, &wk[i]), "table walker init");
  while (done < ntrails && iters < ((u64)1 << 26)) {
    size_t nd = w109_batch_step(c, wk, nw, dpb, &bt, out, NULL, NULL);
    iters++;
    for (i = 0; i < nd && done < ntrails; i++, done++) {
      u64 key;
      CHECK(W109_ID_FLAGS(out[i].id) & W109_FLAG_TABLE, "table flag in id");
      CHECK(W109_ID_NODE(out[i].id) == 9, "node in id");
      CHECK(w109_id_b(c, seed, out[i].id) == 0, "table mode b == 0");
      CHECK(w109_key_of_log(c, w109_dprec_a(&out[i]), dpb, &key) && key == out[i].key, "table-mode a*G == DP");
      CHECK(w109_check_record(c, NULL, seed, dpb, &out[i]), "table-mode replay");
      CHECK(w109_check_relation(c, NULL, seed, dpb, &out[i]), "table-mode relation check without Q");
      CHECK(w109_record_log(c, seed, &out[i], (u128)12345) == w109_dprec_a(&out[i]), "table-mode log == a");
    }
  }
  CHECK(done == ntrails, "enough table-mode trails");
  printf("  [%s] table-mode walkers: %zu trails checked\n", c->name, done);
  w109_batch_free(&bt); free(wk); free(out);
}

/* ---------------------------------------------------------------- test 5 */
static void test_solve_formula(const w109_ctx *c, u64 seed) {
  u64 st = seed + 99;
  int i;
  for (i = 0; i < 200; i++) {
    u128 d = rnd_below(&st, c->n - 1) + 1, d2 = 0;
    u128 a1 = rnd_below(&st, c->n), b1 = rnd_below(&st, c->n - 1) + 1, b2 = rnd_below(&st, c->n - 1) + 1;
    int s1 = (int)(w109_sm64(&st) & 1), s2 = (int)(w109_sm64(&st) & 1);
    u128 t1 = w109_sc_mul(c, b1, d), t2 = w109_sc_mul(c, b2, d), a2, L;
    w109_pt Q = w109_ec_mul(c, d, w109_G(c));
    if (s1) t1 = w109_sc_neg(c, t1);
    if (s2) t2 = w109_sc_neg(c, t2);
    /* a1 + s1 b1 d == a2 + s2 b2 d */
    a2 = w109_sc_sub(c, w109_sc_add(c, a1, t1), t2);
    if ((s1 ? w109_sc_neg(c, b1) : b1) == (s2 ? w109_sc_neg(c, b2) : b2)) {
      CHECK(!w109_solve_pair(c, a1, s1, b1, a2, s2, b2, &d2), "useless collision detected");
      continue;
    }
    CHECK(w109_solve_pair(c, a1, s1, b1, a2, s2, b2, &d2) && d2 == d, "solve_pair");
    CHECK(w109_verify_d(c, d2, Q), "verify_d");
    CHECK(!w109_verify_d(c, w109_sc_add(c, d2, 1), Q), "verify_d rejects wrong d");
    /* same b, same sign: useless */
    CHECK(!w109_solve_pair(c, a1, s1, b1, a2, s1, b1, &d2), "same s*b is useless");
    /* same b, opposite sign: solvable */
    {
      u128 a3 = w109_sc_add(c, w109_sc_add(c, a1, t1), t1);   /* a1 + s1 b1 d == a3 - s1 b1 d */
      CHECK(w109_solve_pair(c, a1, s1, b1, a3, !s1, b1, &d2) && d2 == d, "opposite-sign same-b collision");
    }
    /* table entry: L = a1 + s1 b1 d */
    L = w109_sc_add(c, a1, t1);
    CHECK(w109_solve_pair(c, L, 0, (u128)0, a1, s1, b1, &d2) && d2 == d, "table solve formula");
  }
  CHECK(!w109_verify_d(c, 0, w109_ec_mul(c, 5, w109_G(c))), "d=0 never verifies");
  printf("  [%s] solve formula done\n", c->name);
}

/* ---------------------------------------------------------------- test 6 */
static void test_records(void) {
  struct dprec r, r2;
  struct tblent t, t2;
  uint8_t buf[32];
  u128 a = (((u128)0x00007123456789abULL) << 64) | 0xfedcba9876543210ULL;
  u64 id = W109_ID_ENC(0xAB, 0x1FFFFF, 0xFFFF, 0x7FFFF);
  CHECK(id == 0xFFFFFFFFFFFFFFFFULL - ((u64)0x54 << 56), "id packing fills all bits");
  id = W109_ID_ENC(200, 123456, 54321, W109_FLAG_TABLE);
  CHECK(W109_ID_NODE(id) == 200 && W109_ID_W(id) == 123456 && W109_ID_J(id) == 54321 && W109_ID_FLAGS(id) == 1, "id roundtrip");
  r = w109_dprec_make((((u128)0x1234) << 100) | 0x5600, 8, id, a, 1);
  CHECK(w109_dprec_a(&r) == a && w109_dprec_neg(&r) == 1, "dprec a/s");
  CHECK(r.key == (u64)(((((u128)0x1234) << 100) | 0x5600) >> 8), "dprec key");
  w109_dprec_encode(&r, buf);
  CHECK(buf[8] == (uint8_t)(id & 0xFF) && buf[15] == 200, "dprec little-endian");
  w109_dprec_decode(buf, &r2);
  CHECK(memcmp(&r, &r2, sizeof r) == 0, "dprec encode/decode");
  r = w109_dprec_make(0, 8, id, a, 0);
  CHECK(w109_dprec_neg(&r) == 0 && w109_dprec_a(&r) == a, "dprec s=+1");
  t = w109_tblent_make(0x1122334455667788ULL, a);
  w109_tblent_encode(&t, buf);
  w109_tblent_decode(buf, &t2);
  CHECK(t2.key == t.key && w109_tblent_log(&t2) == a, "tblent encode/decode");
  printf("  records/id layout done\n");
}

/* full rho on a small curve through the batched API and the record solver */
static void test_mini_rho(const w109_ctx *c, unsigned dpb, u64 seed) {
  enum { LOGCAP = 18 };
  const size_t cap = (size_t)1 << LOGCAP, nw = 128;
  u64 st = seed ^ 0xABCDEF;
  u128 d0 = rnd_below(&st, c->n - 1) + 1, d = 0;
  w109_pt Q = w109_ec_mul(c, d0, w109_G(c));
  struct dprec *tab = (struct dprec *)malloc(cap * sizeof(struct dprec));
  uint8_t *used = (uint8_t *)calloc(cap, 1);
  w109_walker *wk = (w109_walker *)malloc(nw * sizeof(w109_walker));
  struct dprec *out = (struct dprec *)malloc(nw * sizeof(struct dprec));
  w109_batch bt;
  size_t i, stored = 0, useless = 0;
  u64 steps = 0, iters = 0, cycles = 0;
  int solved = 0;
  if (!tab || !used || !wk || !out || w109_batch_init(&bt, nw) != 0) { CHECK(0, "alloc"); free(tab); free(used); free(wk); free(out); return; }
  for (i = 0; i < nw; i++) CHECK(w109_walker_init(c, &Q, seed, (uint32_t)(i & 1), (uint32_t)i, 0, &wk[i]), "walker init");
  while (!solved && stored < cap / 2 && iters < ((u64)1 << 24)) {
    size_t nd = w109_batch_step(c, wk, nw, dpb, &bt, out, &steps, &cycles);
    iters++;
    for (i = 0; i < nd && !solved; i++) {
      size_t h = (size_t)((out[i].key * 0x9E3779B97F4A7C15ULL) >> (64 - LOGCAP));
      int dup = 0;
      CHECK(w109_check_relation(c, &Q, seed, dpb, &out[i]), "mini rho: relation check of every record");
      while (used[h]) {
        if (tab[h].key == out[i].key) {
          int r = w109_solve_records(c, &Q, seed, &tab[h], &out[i], &d);
          dup = 1;
          if (r == W109_SOLVE_OK) { solved = 1; }
          else if (r == W109_SOLVE_USELESS) useless++;
          else CHECK(0, "equal-key collision failed verification");
          break;
        }
        h = (h + 1) & (cap - 1);
      }
      if (!dup) { tab[h] = out[i]; used[h] = 1; stored++; }
    }
  }
  CHECK(solved, "mini rho found a collision");
  CHECK(!solved || d == d0, "mini rho recovered the planted d");
  printf("  [%s] mini rho: %s after %llu steps, %zu DPs, %zu useless, %llu cycle-abandons (dpb=%u)\n", c->name,
         solved && d == d0 ? "solved" : "FAILED", (unsigned long long)steps, stored, useless,
         (unsigned long long)cycles, dpb);
  w109_batch_free(&bt); free(tab); free(used); free(wk); free(out);
}

/* ---------------------------------------------------------------- test 7 */
/* independent re-statement of the slot derivation from the specification */
static void ref_slot(const w109_ctx *c, u64 seed, u64 slot, int table, u128 *a, u128 *b) {
  u64 st0 = seed, h, st1, st;
  h = w109_sm64(&st0);
  st1 = h ^ (slot * 0xD1B54A32D192ED03ULL) ^ 0x109C0FFEE1090002ULL;
  st = w109_sm64(&st1);
  *a = w109_draw128(&st) % c->n;
  *b = w109_draw128(&st) % c->n;
  if (table) *b = 0;
  else if (*b == 0) *b = 1;
}
static int first_dp(const w109_ctx *c, w109_walker *wk, unsigned dpb, struct dprec *r) {
  int i, rc;
  for (i = 0; i < 100000000; i++) {
    rc = w109_walker_step(c, wk, dpb, r);
    if (rc == W109_STEP_DP) return 1;
    if (rc < 0) return 0;
  }
  return 0;
}
static void test_epoch(const w109_ctx *c, unsigned dpb, u64 seed) {
  u64 st = seed ^ 0xE90C;
  u128 d0 = rnd_below(&st, c->n - 1) + 1;
  w109_pt Q = w109_ec_mul(c, d0, w109_G(c));
  int i;
  CHECK(W109_FLAGS(0, 0) == 0u && W109_FLAGS(1, 0) == W109_FLAG_TABLE, "FLAGS without epoch == revision-1 flags");
  CHECK(W109_FLAGS(1, 5) == (1u | (5u << 1)) && W109_FLAGS_EPOCH(W109_FLAGS(1, 5)) == 5u, "FLAGS packing");
  CHECK(W109_FLAGS(1, W109_EPOCH_MAX - 1u) == (uint32_t)W109_FLAG_MASK, "max epoch fills the flag bits");
  CHECK(W109_ID_EPOCH(W109_ID_ENC(3, 77, 9, W109_FLAGS(0, 12345))) == 12345u, "ID_EPOCH");
  for (i = 0; i < 64; i++) {
    uint32_t node = (uint32_t)(w109_sm64(&st) & W109_NODE_MASK), w = (uint32_t)(w109_sm64(&st) & W109_W_MASK);
    uint32_t ep = (uint32_t)(w109_sm64(&st) & (W109_EPOCH_MAX - 1u));
    int table = i & 1;
    u128 a0, b0, a1, b1, ra, rb;
    if (ep == 0) ep = 1;
    if (i == 0) ep = W109_EPOCH_MAX - 1u;
    /* epoch 0: exactly the revision-1 slot (table<<29 | node<<21 | w) */
    w109_slot_scalars(c, seed, node, w, W109_FLAGS(table, 0), &a0, &b0);
    ref_slot(c, seed, ((u64)table << 29) | ((u64)node << 21) | (u64)w, table, &ra, &rb);
    CHECK(a0 == ra && b0 == rb, "epoch 0 reproduces the revision-1 slot derivation");
    /* epoch e: e << 30 mixed into the slot */
    w109_slot_scalars(c, seed, node, w, W109_FLAGS(table, ep), &a1, &b1);
    ref_slot(c, seed, ((u64)ep << 30) | ((u64)table << 29) | ((u64)node << 21) | (u64)w, table, &ra, &rb);
    CHECK(a1 == ra && b1 == rb, "epoch e: slot = e<<30 | table<<29 | node<<21 | w");
    CHECK(a1 != a0, "a new epoch gives a new start scalar");
    CHECK(table ? (b1 == 0 && b0 == 0) : (b1 != b0 && b1 != 0), "epoch and b_w");
    CHECK(w109_id_b(c, seed, W109_ID_ENC(node, w, 3, W109_FLAGS(table, ep))) == b1, "id_b reads the epoch from the id");
  }
  for (i = 0; i < 4; i++) {
    w109_walker A, B, C;
    struct dprec ra, rb, rc;
    memset(&ra, 0, sizeof ra); memset(&rb, 0, sizeof rb); memset(&rc, 0, sizeof rc);
    CHECK(w109_walker_init(c, &Q, seed, 4, (uint32_t)i, W109_FLAGS(0, 0), &A), "walker epoch 0");
    CHECK(w109_walker_init(c, &Q, seed, 4, (uint32_t)i, W109_FLAGS(0, 7), &B), "walker epoch 7");
    CHECK(w109_walker_init(c, &Q, seed, 4, (uint32_t)i, W109_FLAGS(0, 7), &C), "walker epoch 7 again");
    CHECK(A.sx != B.sx, "different epochs start at different points");
    CHECK(first_dp(c, &A, dpb, &ra) && first_dp(c, &B, dpb, &rb) && first_dp(c, &C, dpb, &rc), "epoch walkers reach DPs");
    CHECK(W109_ID_EPOCH(ra.id) == 0u && W109_ID_EPOCH(rb.id) == 7u, "epoch in the record id");
    CHECK(ra.id != rb.id && ra.key != rb.key, "different epochs give different records");
    CHECK(memcmp(&rb, &rc, sizeof rb) == 0, "same epoch reproduces the same record (why a restart needs a new one)");
    CHECK(w109_check_record(c, &Q, seed, dpb, &rb), "replay of an epoch-7 record");
    CHECK(w109_check_relation(c, &Q, seed, dpb, &rb), "relation check of an epoch-7 record");
  }
  printf("  [%s] epoch derivation done\n", c->name);
}

/* ---------------------------------------------------------------- test 8 */
static void test_relation(const w109_ctx *c, unsigned dpb, size_t nw, size_t ntrails, u64 seed) {
  u64 st = seed ^ 0x4E1A;
  u128 d0 = rnd_below(&st, c->n - 1) + 1;
  w109_pt Q = w109_ec_mul(c, d0, w109_G(c)), Q2 = w109_ec_mul(c, w109_sc_add(c, d0, 1), w109_G(c));
  w109_walker *wk = (w109_walker *)malloc(nw * sizeof(w109_walker));
  struct dprec *out = (struct dprec *)malloc(nw * sizeof(struct dprec));
  w109_batch bt;
  size_t i, done = 0;
  u64 iters = 0;
  if (!wk || !out || w109_batch_init(&bt, nw) != 0) { CHECK(0, "alloc"); free(wk); free(out); return; }
  for (i = 0; i < nw; i++) CHECK(w109_walker_init(c, &Q, seed, 6, (uint32_t)i, W109_FLAGS(0, 2), &wk[i]), "walker init");
  while (done < ntrails && iters < ((u64)1 << 26)) {
    size_t nd = w109_batch_step(c, wk, nw, dpb, &bt, out, NULL, NULL);
    iters++;
    for (i = 0; i < nd && done < ntrails; i++, done++) {
      const struct dprec r = out[i];
      struct dprec m;
      const u128 a = w109_dprec_a(&r), L = w109_record_log(c, seed, &r, d0);
      u64 k1 = 0, k2 = 0;
      CHECK(w109_check_relation(c, &Q, seed, dpb, &r), "relation check accepts a real record");
      /* s flipped alone: a*G - s*b*Q is another point */
      m = r; m.a_hi_s ^= 0x8000000000000000ULL;
      CHECK(!w109_check_relation(c, &Q, seed, dpb, &m), "relation check rejects a flipped sign bit");
      /* (-a, -s): the relation of -P.  Same x, same key, same DP property:
       * only the canonical-y test can reject it. */
      if (a != 0) {
        m = w109_dprec_make((u128)0, 0, r.id, c->n - a, !w109_dprec_neg(&r));
        m.key = r.key;
        CHECK(!w109_check_relation(c, &Q, seed, dpb, &m), "relation check rejects the sign-flipped (-a,-s) record");
      }
      m = r; m = w109_dprec_make((u128)0, 0, r.id, w109_sc_add(c, a, 1), w109_dprec_neg(&r)); m.key = r.key;
      CHECK(!w109_check_relation(c, &Q, seed, dpb, &m), "relation check rejects a + 1");
      m = r; m.key ^= 1;
      CHECK(!w109_check_relation(c, &Q, seed, dpb, &m), "relation check rejects a wrong key (low bit)");
      m = r; m.key ^= (u64)1 << 20;
      CHECK(!w109_check_relation(c, &Q, seed, dpb, &m), "relation check rejects a wrong key");
      m = r; m.a_hi_s |= 0x7FFF000000000000ULL;
      CHECK(!w109_check_relation(c, &Q, seed, dpb, &m), "relation check rejects a >= n");
      m = r; m.id = W109_ID_ENC(W109_ID_NODE(r.id), W109_ID_W(r.id) ^ 1u, W109_ID_J(r.id), W109_ID_FLAGS(r.id));
      CHECK(!w109_check_relation(c, &Q, seed, dpb, &m), "relation check rejects another walker's id");
      m = r; m.id = W109_ID_ENC(W109_ID_NODE(r.id), W109_ID_W(r.id), W109_ID_J(r.id), W109_FLAGS(0, 3));
      CHECK(!w109_check_relation(c, &Q, seed, dpb, &m), "relation check rejects another epoch");
      CHECK(!w109_check_relation(c, &Q, seed + 1, dpb, &r), "relation check rejects a wrong seed");
      CHECK(!w109_check_relation(c, &Q2, seed, dpb, &r), "relation check rejects a wrong Q");
      CHECK(!w109_check_relation(c, NULL, seed, dpb, &r), "relation check needs Q for a Q-walk");
      CHECK(!w109_check_relation(c, &Q, seed, dpb + 1, &r), "relation check rejects a wrong dpb");
      /* canonical sign in key_of_log */
      CHECK(w109_key_of_log(c, L, dpb, &k1) && k1 == r.key, "key_of_log accepts the log of the DP");
      CHECK(!w109_key_of_log(c, c->n - L, dpb, &k2) && k2 == r.key, "key_of_log rejects the log of -P (same key)");
    }
  }
  CHECK(done == ntrails, "enough trails for the relation test");
  printf("  [%s] relation check: %zu records, accept + 12 rejections each\n", c->name, done);
  w109_batch_free(&bt); free(wk); free(out);
}

/* ---------------------------------------------------------------- test 9 */
/* A real fruitless cycle: with ALL step points equal to M, a walker follows
 * X, X+M, X+2M, ... until the first canonical flip X' = -(X+M); the next step
 * gives X'+M = -X -> canon -> X.  That 2-cycle passes the reject rule (which
 * only compares branch indices) and never reaches a DP at dpb = 40 on a curve
 * with p < 2^40, so only the short-cycle rule ends the trail: at len = 12 if
 * the very first step flipped (the cycle contains the start), otherwise at
 * len = CYC_PERIOD + CYC_LAG. */
static void test_cycle(const w109_ctx *c, u64 seed) {
  const unsigned dpb = 40;
  const u64 lim = (u64)W109_CYC_PERIOD + W109_CYC_LAG;
  u64 st = seed ^ 0xC1C1E;
  u128 d0 = rnd_below(&st, c->n - 1) + 1;
  w109_pt Q = w109_ec_mul(c, d0, w109_G(c));
  w109_ctx *cc;
  unsigned k;
  uint32_t w;
  int early = 0, allok = 1;
  if ((c->p >> 40) != 0) { CHECK(0, "test_cycle needs a curve with p < 2^40"); return; }
  cc = (w109_ctx *)malloc(sizeof(w109_ctx));
  if (!cc) { CHECK(0, "alloc"); return; }
  memcpy(cc, c, sizeof(w109_ctx));
  for (k = 1; k < W109_NSTEPS; k++) { cc->Mx[k] = cc->Mx[0]; cc->My[k] = cc->My[0]; cc->Mc[k] = cc->Mc[0]; }

  for (w = 0; w < 32; w++) {
    w109_walker wk;
    struct dprec r;
    u64 acc = 0, id0;
    uint32_t j0;
    int rc = 0, i;
    CHECK(w109_walker_init(cc, &Q, seed, 2, w, 0, &wk), "cycle walker init");
    j0 = wk.j;
    id0 = w109_walker_id(&wk);
    for (i = 0; i < 100000; i++) {
      rc = w109_walker_step(cc, &wk, dpb, &r);
      if (rc >= W109_STEP_ACCEPT) acc++;
      if (rc == W109_STEP_CYCLE || rc == W109_STEP_DP || rc < 0 || wk.j != j0) break;
    }
    if (rc != W109_STEP_CYCLE) allok = 0;
    CHECK(rc == W109_STEP_CYCLE, "fruitless 2-cycle is detected (W109_STEP_CYCLE)");
    CHECK(acc == W109_CYC_LAG || acc == lim, "cycle abandoned at len 12 or CYC_PERIOD + 12");
    CHECK(wk.alive && wk.j > j0 && wk.len == 0 && wk.off == 0, "abandoned trail restarted at the next j");
    CHECK(wk.cyc == w109_cyc_tag(wk.x), "cycle tag reset at the start of the new trail");
    if (acc == W109_CYC_LAG) early++;
    if (allok) {
      /* trail / replay apply the same rule: the abandoned trail has no DP */
      CHECK(!w109_replay(cc, &Q, seed, id0, dpb, NULL, NULL, NULL, NULL, NULL), "replay of an abandoned trail yields no DP");
    }
  }
  CHECK(early > 0 && early < 32, "both detection points (len 12 and CYC_PERIOD + 12) occur");

  if (allok) {
    enum { NW = 8 };
    w109_walker wk[NW];
    struct dprec out[NW];
    w109_batch bt;
    u64 cyc = 0, acc = 0;
    size_t nd = 0;
    int i;
    w109_pt S = w109_ec_mul(cc, rnd_below(&st, c->n - 1) + 1, w109_G(cc));
    CHECK(w109_batch_init(&bt, NW) == 0, "batch init");
    for (i = 0; i < NW; i++) CHECK(w109_walker_init(cc, &Q, seed, 2, (uint32_t)(100 + i), 0, &wk[i]), "cycle walker init");
    for (i = 0; i < 2300; i++) nd += w109_batch_step(cc, wk, NW, dpb, &bt, out, &acc, &cyc);
    w109_batch_free(&bt);
    CHECK(nd == 0, "no DP out of fruitless cycles");
    CHECK(cyc >= NW, "batched stepping counts the cycle abandons");
    CHECK(!w109_trail(cc, S, (u128)1, dpb, NULL, NULL, NULL, NULL, NULL), "w109_trail abandons a fruitless cycle");
  }
  free(cc);

  /* real step table: forced tag match / mismatch at the compare phase */
  for (w = 0; w < 16; w++) {
    w109_walker wk, t, u;
    struct dprec r;
    int rc, g = 0;
    CHECK(w109_walker_init(c, &Q, seed, 2, 200 + w, 0, &wk), "walker init");
    t = wk; t.len = 1;                    /* phase 2 after the step: no check fires */
    do { rc = w109_walker_step(c, &t, dpb, &r); } while (rc == W109_STEP_REJECT && t.j == wk.j && ++g < 256);
    if (rc != W109_STEP_ACCEPT || t.j != wk.j) continue;
    u = wk; u.len = lim - 1; u.cyc = w109_cyc_tag(t.x);
    g = 0;
    do { rc = w109_walker_step(c, &u, dpb, &r); } while (rc == W109_STEP_REJECT && ++g < 256);
    CHECK(rc == W109_STEP_CYCLE && u.j == wk.j + 1 && u.len == 0, "matching tag at the compare phase abandons the trail");
    u = wk; u.len = lim - 1; u.cyc = ~w109_cyc_tag(t.x);
    g = 0;
    do { rc = w109_walker_step(c, &u, dpb, &r); } while (rc == W109_STEP_REJECT && ++g < 256);
    CHECK(rc == W109_STEP_ACCEPT && u.j == wk.j && u.len == lim && u.x == t.x, "non-matching tag: the walk continues");
    u = wk; u.len = (u64)W109_CYC_PERIOD - 1; u.cyc = 0x12345678u;
    g = 0;
    do { rc = w109_walker_step(c, &u, dpb, &r); } while (rc == W109_STEP_REJECT && ++g < 256);
    CHECK(rc == W109_STEP_ACCEPT && u.cyc == w109_cyc_tag(t.x), "tag recorded at len == 0 (mod CYC_PERIOD)");
    u = wk; u.len = lim; u.cyc = w109_cyc_tag(t.x);        /* phase 13: no compare */
    g = 0;
    do { rc = w109_walker_step(c, &u, dpb, &r); } while (rc == W109_STEP_REJECT && ++g < 256);
    CHECK(rc == W109_STEP_ACCEPT, "matching tag outside the compare phase is ignored");
  }
  printf("  [%s] short-cycle rule done (%d of 32 constructed cycles caught at len 12)\n", c->name, early);
}

/* ------------------------------------------------------------------ main */
static w109_ctx *load_curve(const char *dir, const char *name) {
  char path[1024];
  w109_ctx *c = (w109_ctx *)malloc(sizeof(w109_ctx));
  if (!c) return NULL;
  snprintf(path, sizeof path, "%s/%s.txt", dir, name);
  if (w109_load_params(path, c) != 0) { fprintf(stderr, "cannot load %s\n", path); free(c); return NULL; }
  return c;
}

int main(int argc, char **argv) {
  const char *dir = argc > 1 ? argv[1] : "params";
  const char *dump = argc > 2 ? argv[2] : "hosttest_ops.txt";
  int nops = argc > 3 ? atoi(argv[3]) : 2000;
  w109_ctx *c109, *c36, *c52;
#if W109_GLV6
  w109_ctx *cg;
#endif
  FILE *f;
  if (nops < 16) nops = 16;

  printf("hosttest: W109_STEP_BITS=%d (r=%u), CYC_PERIOD=%u, CYC_LAG=%u\n", W109_STEP_BITS, W109_NSTEPS,
         W109_CYC_PERIOD, W109_CYC_LAG);
#ifdef W109_R96
  printf("hosttest: W109_R96 (R = 2^96): big curve is bn96\n");
  c109 = load_curve(dir, "bn96");
#else
  c109 = load_curve(dir, "eccp109");
#endif
  c36 = load_curve(dir, "ecdlp36");
  c52 = load_curve(dir, "ecdlp52");
#if W109_GLV6
  cg = load_curve(dir, "bn36");
  if (!c109 || !c36 || !c52 || !cg) { fprintf(stderr, "hosttest: params failed to load/validate\n"); return 2; }
#else
  if (!c109 || !c36 || !c52) { fprintf(stderr, "hosttest: params failed to load/validate\n"); return 2; }
#endif
#ifdef W109_R96
  CHECK((c109->p >> 95) == 1 && c109->glv6, "bn96 p is 96 bits and 6-fold GLV is detected");
  CHECK(w109_step_digest(c109) == 0x1929d69ab0c3a1e2ULL, "W109_R96 bn96 step_digest preserved");
#else
  CHECK((c109->p >> 108) == 1, "eccp109 p is 109 bits");
#ifdef W109_R116
  CHECK(w109_step_digest(c109) == 0xd5fededd6918362fULL, "W109_R116 step_digest preserved");
#else
  CHECK(w109_step_digest(c109) != 0xd5fededd6918362fULL, "R=2^128 step_digest must differ from W109_R116");
#endif
#endif
#if W109_GLV6
  CHECK(cg->glv6 && !c36->glv6 && !c52->glv6, "6-fold GLV detected on bn36 only");
#endif

  printf("test 1: dumping ops to %s\n", dump);
  f = fopen(dump, "w");
  if (!f) { perror(dump); return 2; }
  fprintf(f, "stepbits %d\n", W109_STEP_BITS);
  dump_curve(f, c109, nops, 0x1090001);
  dump_curve(f, c36, nops, 0x360001);
  dump_curve(f, c52, nops / 4, 0x520001);
#if W109_GLV6
  dump_curve(f, cg, nops / 4, 0xB360001);
#endif
#ifdef W109_R96
  dump_mod(f, (((u128)1) << 96) - 1, nops, 0x96);
  dump_mod(f, (((u128)1) << 95) - 1, nops, 0x95);
#else
  dump_mod(f, (((u128)1) << 110) - 1, nops, 0x110);
  dump_mod(f, (((u128)1) << 111) - 1, nops, 0x111);
#endif
  dump_mod(f, (((u128)1) << 64) + 13, nops / 4, 0x64);
  dump_mod(f, (u128)0xFFFFFFFFFFFFFFC5ULL, nops / 4, 0x63);
  if (fclose(f) != 0) { perror(dump); return 2; }

  printf("test 2: curve basics\n");
  test_curve_basics(c109);
  test_curve_basics(c36);
  test_curve_basics(c52);
#if W109_GLV6
  test_curve_basics(cg);
#endif

  printf("test 3: determinism\n");
  test_determinism(c36, 6, 0x1111);
  test_determinism(c52, 7, 0x2222);
  test_determinism(c109, 8, 0x3333);
#if W109_GLV6
  test_determinism(cg, 6, 0x4444);
#endif

  printf("test 4: table compatibility\n");
  test_table_compat(c36, 6, 64, 1500, 0xA36);
  test_table_compat(c52, 7, 32, 200, 0xA52);
  test_table_compat(c109, 8, 16, 64, 0xA109);
  test_table_mode(c36, 6, 32, 300, 0xB36);
  test_table_mode(c109, 8, 8, 24, 0xB109);
#if W109_GLV6
  test_table_compat(cg, 6, 64, 1500, 0xAB36);
  test_table_mode(cg, 6, 32, 300, 0xBB36);
#endif

  printf("test 5: solve formula\n");
  test_solve_formula(c36, 1);
  test_solve_formula(c109, 2);
#if W109_GLV6
  test_solve_formula(cg, 3);
#endif

  printf("test 6: records, mini rho\n");
  test_records();
  test_mini_rho(c36, 6, 0xC0FFEE);
  test_mini_rho(c36, 5, 0xC0FFEF);
#if W109_GLV6
  test_mini_rho(cg, 6, 0xC0FFF0);
  test_mini_rho(cg, 5, 0xC0FFF1);
#endif

  printf("test 7: epoch\n");
  test_epoch(c36, 6, 0xE36);
  test_epoch(c109, 8, 0xE109);
#if W109_GLV6
  test_epoch(cg, 6, 0xEB36);
#endif

  printf("test 8: relation check\n");
  test_relation(c36, 6, 32, 400, 0xD36);
  test_relation(c109, 8, 16, 48, 0xD109);
#if W109_GLV6
  test_relation(cg, 6, 32, 400, 0xDB36);
#endif

  printf("test 9: short-cycle rule\n");
  test_cycle(c36, 0xF36);              /* needs p < 2^40: bn36 (42 bits) does not qualify */

  free(c109); free(c36); free(c52);
#if W109_GLV6
  free(cg);
#endif
  if (g_fails) { printf("hosttest: %d FAILURES\n", g_fails); return 1; }
  printf("hosttest: all C-side tests passed (now: W109_RBITS=<96|128> tools/check_field.py %s)\n", dump);
  return 0;
}
