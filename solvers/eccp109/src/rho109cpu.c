
/*
 * rho109cpu.c -- multi-threaded CPU walker (pthreads) producing DP files.
 *
 * Thin program on top of walk109.h: every walk rule, start derivation and
 * record layout comes from the header (the golden reference).  Must be built
 * with the same W109_STEP_BITS as every other binary of the run.
 *
 *   rho109cpu <params> <Qx> <Qy> --node N --seed S --dpb B --epoch E --out FILE|DIR [options]
 *       Qx Qy            public key, standard (non-Montgomery) hex.
 *                        With --table-mode they may both be "-" (no Q needed).
 *       --node N         node number 0..255                  (REQUIRED)
 *       --seed S         run seed, u64 (decimal or 0x-hex)   (REQUIRED)
 *       --dpb B          distinguished-point bits            (REQUIRED)
 *       --epoch E        incarnation counter, < 2^18         (REQUIRED)
 *                        A restarted node MUST get a new epoch, otherwise it
 *                        re-walks exactly the trails it already delivered.
 *       --out FILE|DIR   DP file, opened in append mode (REQUIRED); if it is
 *                        an existing directory: DIR/node%03u.e%05u.dp
 *       --walkers W      walker slots in this process  (default 1024)
 *       --threads T      worker threads                (default 1)
 *       --table-mode     pure G-walks (b_w = 0, id flag bit 0 set)
 *       --max-dps K      stop after K records have been written
 *       --stats SEC      stats period in seconds (default 5)
 *
 * Walker slot w (0..W-1) is the `w` field of the id; slots are split into
 * contiguous ranges, one per thread.  Each thread advances all its walkers
 * with one shared field inversion per round (w109_batch_step).
 *
 * Stats: "cycle-abandons" are trails given up by the short-cycle rule of
 * walk109.h; "other-restarts" (final line) are all remaining j advances that
 * were neither a DP nor a cycle abandon (MAXLEN, degenerate step, reject
 * overflow, skipped invalid starts).  "dp-ratio" = dps * 2^dpb / steps must
 * stay near 1; a falling ratio means walkers are burning steps.
 *
 * Records are appended as whole 32-byte little-endian dprec's; the stdio
 * buffer is flushed about every 100 ms so a tailing dpserver109 sees them.
 * SIGINT / SIGTERM stop the walkers cleanly (buffer flushed, exit 0).
 */
#include "walk109.h"

#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <sys/stat.h>
#include <time.h>

typedef struct targ {
  pthread_t th;
  int tid;
  uint32_t w_lo;   /* first walker slot of this thread */
  size_t n;        /* number of walker slots */
} targ;

static w109_ctx g_c;
static w109_pt g_Q;
static int g_haveQ = 0;
static u64 g_seed = 0;
static uint32_t g_node = 0;
static uint32_t g_epoch = 0;
static uint32_t g_flags = 0;
static unsigned g_dpb = 0;

static FILE *g_out = NULL;
static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static u64 g_written = 0;      /* records written (guarded by g_mu) */
static u64 g_maxdps = 0;       /* 0 = unlimited */

static atomic_int g_stop;
static atomic_int g_err;       /* worker start-up / write failure: main exits nonzero */
static atomic_int g_done;
static atomic_int g_ready;
static atomic_ullong g_steps;
static atomic_ullong g_dps;      /* records written */
static atomic_ullong g_found;    /* DPs found (before the --max-dps clamp) */
static atomic_ullong g_cycles;   /* trails abandoned by the short-cycle rule */
static atomic_ullong g_jadv;     /* total j advances (all restarts + skipped starts) */
static volatile sig_atomic_t g_sig = 0;

static void on_signal(int sig) { (void)sig; g_sig = 1; }

static double now_s(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}
static void sleep_ms(long ms) {
  struct timespec ts;
  ts.tv_sec = ms / 1000;
  ts.tv_nsec = (ms % 1000) * 1000000L;
  nanosleep(&ts, NULL);
}

static int parse_u64(const char *s, u64 *out) {
  char *end = NULL;
  unsigned long long v;
  if (!s || !*s || *s == '-') return 0;
  errno = 0;
  v = strtoull(s, &end, 0);
  if (errno != 0 || !end || *end != 0) return 0;
  *out = (u64)v;
  return 1;
}

/* append nout encoded records (32 bytes each), honouring --max-dps */
static void emit(const uint8_t *enc, size_t nout) {
  pthread_mutex_lock(&g_mu);
  if (g_maxdps) {
    if (g_written >= g_maxdps) nout = 0;
    else if (g_written + (u64)nout > g_maxdps) nout = (size_t)(g_maxdps - g_written);
  }
  if (nout) {
    size_t wr = fwrite(enc, W109_DPREC_SIZE, nout, g_out);
    if (wr != nout) {
      perror("rho109cpu: write");
      atomic_store(&g_err, 1);
      atomic_store(&g_stop, 1);
    }
    g_written += (u64)wr;          /* records actually written */
    atomic_store(&g_dps, (unsigned long long)g_written);
  }
  if (g_maxdps && g_written >= g_maxdps) atomic_store(&g_stop, 1);
  pthread_mutex_unlock(&g_mu);
}

static u64 sum_j(const w109_walker *wk, size_t n) {
  u64 s = 0;
  size_t i;
  for (i = 0; i < n; i++) s += wk[i].j;
  return s;
}

static void *worker(void *vp) {
  targ *ta = (targ *)vp;
  const w109_ctx *c = &g_c;
  size_t n = ta->n, i;
  w109_walker *wk = (w109_walker *)calloc(n ? n : 1, sizeof(w109_walker));
  struct dprec *out = (struct dprec *)malloc((n ? n : 1) * sizeof(struct dprec));
  uint8_t *enc = (uint8_t *)malloc((n ? n : 1) * W109_DPREC_SIZE);
  w109_batch bt;
  int have_bt = 0;
  u64 iter = 0, jlast = 0;

  if (!wk || !out || !enc || w109_batch_init(&bt, n) != 0) {
    fprintf(stderr, "rho109cpu: thread %d: out of memory\n", ta->tid);
    atomic_store(&g_err, 1);
    atomic_store(&g_stop, 1);
    atomic_fetch_add(&g_ready, 1);
    goto done;
  }
  have_bt = 1;

  for (i = 0; i < n; i++) {
    if (atomic_load(&g_stop)) break;   /* remaining walkers stay !alive */
    w109_walker_init(c, g_haveQ ? &g_Q : NULL, g_seed, g_node, ta->w_lo + (uint32_t)i,
                     g_flags, &wk[i]);
  }
  jlast = sum_j(wk, n);
  atomic_fetch_add(&g_ready, 1);

  while (!atomic_load(&g_stop)) {
    u64 acc = 0, cyc = 0;
    size_t nout = w109_batch_step(c, wk, n, g_dpb, &bt, out, &acc, &cyc);
    if (acc) atomic_fetch_add(&g_steps, (unsigned long long)acc);
    if (cyc) atomic_fetch_add(&g_cycles, (unsigned long long)cyc);
    if (nout) {
      atomic_fetch_add(&g_found, (unsigned long long)nout);
      for (i = 0; i < nout; i++) w109_dprec_encode(&out[i], enc + i * W109_DPREC_SIZE);
      emit(enc, nout);
    }
    if ((++iter & 0x3FF) == 0) {
      int any = 0;
      u64 js = sum_j(wk, n);
      atomic_fetch_add(&g_jadv, (unsigned long long)(js - jlast));
      jlast = js;
      for (i = 0; i < n; i++) if (wk[i].alive) { any = 1; break; }
      if (!any) {
        fprintf(stderr, "rho109cpu: thread %d: all walkers exhausted (j overflow)\n", ta->tid);
        break;
      }
    }
  }
  {
    u64 js = sum_j(wk, n);
    atomic_fetch_add(&g_jadv, (unsigned long long)(js - jlast));
  }

done:
  if (have_bt) w109_batch_free(&bt);
  free(wk); free(out); free(enc);
  atomic_fetch_add(&g_done, 1);
  return NULL;
}

static void usage(void) {
  fprintf(stderr,
          "usage: rho109cpu <params> <Qx> <Qy> --node N --seed S --dpb B --epoch E --out FILE|DIR\n"
          "                 [--walkers W] [--threads T] [--table-mode] [--max-dps K] [--stats SEC] [--append]\n"
          "       --append        resume an existing non-empty --out file (default: refuse, to avoid dup trails)\n"
          "       Qx Qy standard hex; may be \"- -\" with --table-mode\n"
          "       --node/--seed/--dpb/--epoch are REQUIRED (no defaults); --epoch E < 2^18 must be NEW on every\n"
          "       restart of a node; --out DIR writes DIR/node%%03u.e%%05u.dp.  built with r = %u step points\n",
          W109_NSTEPS);
}

int main(int argc, char **argv) {
  const char *pos[3];
  int npos = 0, i, T = 1, nthreads_started = 0;
  int has_node = 0, has_seed = 0, has_dpb = 0, has_epoch = 0, table = 0, append = 0;
  u64 W = 1024, v;
  const char *outarg = NULL, *outpath;
  static char pathbuf[4096];
  double stats_period = 5.0, dpw;
  targ *ta;
  double t0, tlast;
  u64 steps_last = 0, dps_last = 0;
  struct sigaction sa;

  for (i = 1; i < argc; i++) {
    const char *a = argv[i];
    if (strncmp(a, "--", 2) != 0) {
      if (npos >= 3) { usage(); return 2; }
      pos[npos++] = a;
      continue;
    }
    if (!strcmp(a, "--table-mode")) { table = 1; continue; }
    if (!strcmp(a, "--append")) { append = 1; continue; }
    if (i + 1 >= argc) { fprintf(stderr, "rho109cpu: option %s needs a value\n", a); return 2; }
    if (!strcmp(a, "--out")) { outarg = argv[++i]; continue; }
    if (!parse_u64(argv[i + 1], &v)) {
      fprintf(stderr, "rho109cpu: bad value '%s' for %s\n", argv[i + 1], a);
      return 2;
    }
    i++;
    if (!strcmp(a, "--node")) {
      if (v >= W109_NODEMAX) { fprintf(stderr, "rho109cpu: --node must be < %u\n", W109_NODEMAX); return 2; }
      g_node = (uint32_t)v; has_node = 1;
    } else if (!strcmp(a, "--epoch")) {
      if (v >= W109_EPOCH_MAX) { fprintf(stderr, "rho109cpu: --epoch must be < %u\n", W109_EPOCH_MAX); return 2; }
      g_epoch = (uint32_t)v; has_epoch = 1;
    } else if (!strcmp(a, "--walkers")) {
      if (v == 0 || v > W109_WMAX) { fprintf(stderr, "rho109cpu: --walkers must be 1..%u\n", W109_WMAX); return 2; }
      W = v;
    } else if (!strcmp(a, "--threads")) {
      if (v == 0 || v > 4096) { fprintf(stderr, "rho109cpu: --threads must be 1..4096\n"); return 2; }
      T = (int)v;
    } else if (!strcmp(a, "--dpb")) {
      if (v > W109_DPB_MAX) { fprintf(stderr, "rho109cpu: --dpb must be <= %u\n", W109_DPB_MAX); return 2; }
      g_dpb = (unsigned)v; has_dpb = 1;
    } else if (!strcmp(a, "--seed")) {
      g_seed = v; has_seed = 1;
    } else if (!strcmp(a, "--max-dps")) {
      g_maxdps = v;
    } else if (!strcmp(a, "--stats")) {
      stats_period = v ? (double)v : 1.0;
    } else {
      fprintf(stderr, "rho109cpu: unknown option %s\n", a);
      usage();
      return 2;
    }
  }
  if (npos != 3 || !outarg) { usage(); return 2; }
  if (!has_node || !has_seed || !has_dpb || !has_epoch) {
    fprintf(stderr, "rho109cpu: --node, --seed, --dpb and --epoch are required (there are no defaults: a node "
                    "launched with a default would duplicate another node's work)\n");
    usage();
    return 2;
  }
  g_flags = W109_FLAGS(table, g_epoch);
  if ((u64)T > W) T = (int)W;

  if (w109_load_params(pos[0], &g_c) != 0) return 1;
  if (!strcmp(pos[1], "-") && !strcmp(pos[2], "-")) {
    if (!table) {
      fprintf(stderr, "rho109cpu: Q is required unless --table-mode is given\n");
      return 2;
    }
    g_haveQ = 0;
  } else {
    if (!w109_point_from_hex(&g_c, pos[1], pos[2], &g_Q)) {
      fprintf(stderr, "rho109cpu: Q is not a valid point on %s\n", g_c.name);
      return 1;
    }
    g_haveQ = 1;
  }

  outpath = w109_out_path(outarg, g_node, g_epoch, pathbuf, sizeof(pathbuf));
  {
    /* A restart with the same --node/--epoch would re-walk and APPEND the exact
     * same trails (the server only catches it later as DUPLICATE ID).  Refuse a
     * non-empty output unless --append is given to deliberately resume it; and
     * refuse to resume a file whose size is not a whole number of records (a
     * prior run crashed mid-write -- appending would misalign every record). */
    struct stat st;
    if (stat(outpath, &st) == 0 && st.st_size > 0) {
      if (!append) {
        fprintf(stderr, "rho109cpu: %s already exists and is non-empty (%lld bytes); restarting with the SAME "
                        "--node/--epoch would append DUPLICATE trails.  Use a fresh --epoch for new work, or "
                        "--append to resume this exact file.\n",
                outpath, (long long)st.st_size);
        return 1;
      }
      if (st.st_size % (off_t)W109_DPREC_SIZE != 0) {
        fprintf(stderr, "rho109cpu: --append: %s size %lld is not a multiple of %d bytes (a prior run crashed "
                        "mid-record); truncate it to a record boundary before resuming.\n",
                outpath, (long long)st.st_size, (int)W109_DPREC_SIZE);
        return 1;
      }
    }
  }
  {
    /* run manifest (sidecar): written BEFORE the DP file exists so that a
     * tailing dpserver109 always finds it */
    w109_manifest mf;
    w109_manifest_fill(&mf, &g_c, g_haveQ ? &g_Q : NULL, table, g_seed, g_dpb, g_node, g_epoch);
    if (w109_manifest_check(outpath, &mf, 1, NULL) < 0) {
      fprintf(stderr, "rho109cpu: %s.manifest exists and belongs to a different run / node / epoch (see above); "
                      "refusing to append to %s\n", outpath, outpath);
      return 1;
    }
    if (w109_manifest_write(outpath, &mf) != 0) {
      fprintf(stderr, "rho109cpu: cannot write %s.manifest\n", outpath);
      return 1;
    }
  }
  g_out = fopen(outpath, "ab");
  if (!g_out) { perror(outpath); return 1; }
  setvbuf(g_out, NULL, _IOFBF, 1u << 20);

  memset(&sa, 0, sizeof(sa));
  sa.sa_handler = on_signal;
  sigemptyset(&sa.sa_mask);
  sigaction(SIGINT, &sa, NULL);
  sigaction(SIGTERM, &sa, NULL);

  atomic_store(&g_stop, 0);
  atomic_store(&g_done, 0);
  atomic_store(&g_ready, 0);
  atomic_store(&g_steps, 0);
  atomic_store(&g_dps, 0);
  atomic_store(&g_found, 0);
  atomic_store(&g_cycles, 0);
  atomic_store(&g_jadv, 0);
  dpw = ldexp(1.0, (int)g_dpb);

  fprintf(stderr,
          "rho109cpu: curve=%s node=%u epoch=%u walkers=%llu threads=%d dpb=%u seed=0x%llx r=%u%s out=%s\n",
          g_c.name, g_node, g_epoch, (unsigned long long)W, T, g_dpb, (unsigned long long)g_seed,
          W109_NSTEPS, table ? " TABLE-MODE" : "", outpath);

  ta = (targ *)calloc((size_t)T, sizeof(targ));
  if (!ta) { fprintf(stderr, "rho109cpu: out of memory\n"); return 1; }
  {
    u64 base = W / (u64)T, rem = W % (u64)T, lo = 0;
    for (i = 0; i < T; i++) {
      u64 cnt = base + ((u64)i < rem ? 1 : 0);
      ta[i].tid = i;
      ta[i].w_lo = (uint32_t)lo;
      ta[i].n = (size_t)cnt;
      lo += cnt;
      if (pthread_create(&ta[i].th, NULL, worker, &ta[i]) != 0) {
        fprintf(stderr, "rho109cpu: pthread_create failed\n");
        atomic_store(&g_err, 1);
        atomic_store(&g_stop, 1);
        break;
      }
      nthreads_started++;
    }
  }

  t0 = now_s();
  tlast = t0;
  while (atomic_load(&g_done) < nthreads_started) {
    double t;
    sleep_ms(100);
    if (g_sig) atomic_store(&g_stop, 1);
    pthread_mutex_lock(&g_mu);
    fflush(g_out);
    pthread_mutex_unlock(&g_mu);
    t = now_s();
    if (t - tlast >= stats_period) {
      u64 st = (u64)atomic_load(&g_steps), dp = (u64)atomic_load(&g_dps);
      u64 fd = (u64)atomic_load(&g_found), cy = (u64)atomic_load(&g_cycles);
      double dt = t - tlast, el = t - t0;
      fprintf(stderr,
              "[rho109cpu node=%u epoch=%u] t=%.0fs steps=%llu (%.3f M/s now, %.3f M/s avg) dps=%llu (%.1f/s now, "
              "%.1f/s avg) dp-ratio=%.4f cycle-abandons=%llu%s\n",
              g_node, g_epoch, el, (unsigned long long)st, (double)(st - steps_last) / dt / 1e6,
              el > 0 ? (double)st / el / 1e6 : 0.0, (unsigned long long)dp,
              (double)(dp - dps_last) / dt, el > 0 ? (double)dp / el : 0.0,
              st ? (double)fd * dpw / (double)st : 0.0, (unsigned long long)cy,
              atomic_load(&g_ready) < nthreads_started ? " (initialising)" : "");
      steps_last = st; dps_last = dp; tlast = t;
    }
  }
  for (i = 0; i < nthreads_started; i++) pthread_join(ta[i].th, NULL);
  free(ta);

  {
    int werr = 0;
    double el = now_s() - t0;
    u64 st = (u64)atomic_load(&g_steps), dp = (u64)atomic_load(&g_dps);
    u64 fd = (u64)atomic_load(&g_found), cy = (u64)atomic_load(&g_cycles), ja = (u64)atomic_load(&g_jadv);
    u64 other = ja > fd + cy ? ja - fd - cy : 0;
    if (fflush(g_out) != 0 || ferror(g_out)) werr = 1;
    if (fclose(g_out) != 0) werr = 1;
    fprintf(stderr,
            "[rho109cpu node=%u epoch=%u] done: t=%.2fs steps=%llu (%.3f M/s) dps=%llu written, %llu found "
            "(%.1f/s, %.0f steps/DP, dp-ratio=%.4f) cycle-abandons=%llu other-restarts=%llu\n",
            g_node, g_epoch, el, (unsigned long long)st, el > 0 ? (double)st / el / 1e6 : 0.0,
            (unsigned long long)dp, (unsigned long long)fd, el > 0 ? (double)fd / el : 0.0,
            fd ? (double)st / (double)fd : 0.0, st ? (double)fd * dpw / (double)st : 0.0,
            (unsigned long long)cy, (unsigned long long)other);
    if (werr) { fprintf(stderr, "rho109cpu: write error on %s\n", outpath); return 1; }
    if (atomic_load(&g_err)) {
      fprintf(stderr, "rho109cpu: FAILED (worker start-up or write error, see above)\n");
      return 1;
    }
  }
  return 0;
}
