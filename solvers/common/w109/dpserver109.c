
/*
 * dpserver109.c -- collision server + converter for the ECCp-109 parallel rho.
 *
 * Thin program on top of walk109.h (all arithmetic / walk / solve logic lives
 * in the header).  Must be built with the same W109_STEP_BITS as the walkers.
 *
 *   dpserver109 plant   <params> <dhex>
 *       print "Qx Qy" (standard hex) for Q = d*G   (test helper)
 *
 *   dpserver109 serve   <params> <Qx> <Qy> --seed S --dpb B --dir DPDIR --cap LOG2SLOTS
 *                       [--table F]...
 *       Poll DPDIR for *.dp files, ingest whole 32-byte records, detect key
 *       collisions, solve, verify d*G == Q, write DPDIR/solution.txt durably, exit 0 (exit 5 if publishing solution.txt failed; d is on stdout).
 *       --cap is REQUIRED: the hash table takes 16 B * 2^cap of RAM (all of it
 *       resident) and holds 0.9 * 2^cap entries (tables + DPs).  Size it for
 *       table entries + the DPs you expect: --cap 33 holds ~7.7e9 entries (128 GiB),
 *       --cap 34 ~15.5e9 (256 GiB).
 *       When the table is full new entries are counted and DROPPED (they are
 *       still probed for collisions against stored entries); the server
 *       keeps running.
 *       The first 16 records of every file and ~1/64 afterwards are
 *       relation-checked (w109_check_relation); failures are dropped and
 *       reported per node.
 *
 *   dpserver109 convert <params> <Qx> <Qy> --seed S --dpb B --d DHEX
 *                       --out TABLE.tbl [--threads T] <dpfiles...>
 *       Turn DP records of a solved day into table entries (key, log).
 *       EVERY record is checked (log*G must be the canonical DP with the
 *       record's key -- given d*G == Q this is exactly the relation check,
 *       with one scalar multiplication instead of two); bad records are
 *       dropped individually and counted per node.
 *
 *   dpserver109 verify  <params> <Qx> <Qy> --seed S --dpb B [--threads T] <dpfiles...>
 *       Relation-check EVERY record (no replay), per-node report, exit 1 if
 *       any record is bad.  Qx Qy may be "- -" for table-mode files.
 *
 *   dpserver109 check   <params> <Qx> <Qy> --seed S --dpb B <dpfile> [--n K]
 *       Replay K random records and verify key, a, s (validates GPU output).
 *       Qx Qy may be "- -" for files that only contain table-mode records.
 *
 * --seed accepts decimal or 0x-hex (same convention as rho109cpu).
 *
 * In-memory hash entry (16 bytes): { u64 key; u64 loc; }
 *   loc == ~0                : empty slot
 *   loc bit 63               : 1 = table entry, 0 = DP-file record
 *   loc bits 62..48          : file index (DP file or table file), < 32767
 *   loc bits 47..0           : record index inside that file
 * On a key match the stored record is read back from disk.
 *
 * Collision policy for a new record whose key is already present:
 *   solved + verified  -> report, exit
 *   useless (s1*b1 == s2*b2) -> counted; probing CONTINUES over the remaining
 *       same-key entries (a later one may solve); the record is not inserted.
 *       If the ids are identical a loud duplicate-id warning is printed (a
 *       node was restarted without a new --epoch).
 *   verification failed (false 64-bit key match) -> keep probing, insert
 *
 * DP files must be append-only.  If a tracked file shrinks below the offset
 * already read the server aborts (stored locations would point at different
 * records).  An all-zero record (sparse / preallocated region) stops the
 * ingestion of that file at that offset until real data appears there.
 */
#include "walk109.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

/* ------------------------------------------------------------------ misc */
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
/* pread exactly len bytes unless EOF; returns bytes read or -1 */
static volatile sig_atomic_t g_stop = 0;
static ssize_t pread_full(int fd, void *buf, size_t len, u64 off) {
  size_t got = 0;
  while (got < len) {
    ssize_t r = pread(fd, (char *)buf + got, len - got, (off_t)(off + got));
    if (r < 0) {
      if (errno == EINTR) {
        if (g_stop) return -1;
        continue;
      }
      return -1;
    }
    if (r == 0) break;
    got += (size_t)r;
  }
  return (ssize_t)got;
}
static int has_suffix(const char *s, const char *suf) {
  size_t a = strlen(s), b = strlen(suf);
  return a >= b && strcmp(s + a - b, suf) == 0;
}
static char *xstrdup(const char *s) {
  size_t n = strlen(s) + 1;
  char *r = (char *)malloc(n);
  if (!r) { fprintf(stderr, "dpserver109: out of memory\n"); exit(1); }
  memcpy(r, s, n);
  return r;
}
static int all_zero(const uint8_t *p, size_t n) {
  size_t i;
  for (i = 0; i < n; i++) if (p[i]) return 0;
  return 1;
}

/* --------------------------------------------------------------- options */
#define MAX_TABLES 64
#define MAX_SOLVED 64
#define MAX_THREADS 256
typedef struct solved_q {
  w109_pt Q;
  u128 qx, qy, d;
  char qxh[40], qyh[40];
} solved_q;

typedef struct opts {
  const char **pos;
  int npos;
  u64 seed; int have_seed;
  unsigned dpb; int have_dpb;
  const char *dir;
  const char *tables[MAX_TABLES]; int ntables;
  const char *solved_specs[MAX_SOLVED]; int nsolved;
  unsigned cap; int have_cap;
  const char *dhex;
  const char *out;
  const char *wait_target;
  u64 n;
  unsigned threads;
  int require_manifest;
  int allow_table_mode;
  int allow_multi_seed;
  int fast;
} opts;

static int parse_opts(int argc, char **argv, int start, opts *o) {
  int i;
  long nc = sysconf(_SC_NPROCESSORS_ONLN);
  memset(o, 0, sizeof(*o));
  o->n = 16;
  o->threads = nc > 0 ? (unsigned)nc : 1u;
  if (o->threads > MAX_THREADS) o->threads = MAX_THREADS;
  o->pos = (const char **)malloc((size_t)(argc > 0 ? argc : 1) * sizeof(const char *));
  if (!o->pos) return -1;
  for (i = start; i < argc; i++) {
    const char *a = argv[i], *val;
    u64 v = 0;
    if (strncmp(a, "--", 2) != 0) { o->pos[o->npos++] = a; continue; }
    if (!strcmp(a, "--require-manifest")) { o->require_manifest = 1; continue; }
    if (!strcmp(a, "--allow-table-mode")) { o->allow_table_mode = 1; continue; }
    if (!strcmp(a, "--allow-multi-seed")) { o->allow_multi_seed = 1; continue; }
    if (!strcmp(a, "--fast")) { o->fast = 1; continue; }
    if (i + 1 >= argc) { fprintf(stderr, "dpserver109: option %s needs a value\n", a); return -1; }
    val = argv[++i];
    if (!strcmp(a, "--dir")) { o->dir = val; continue; }
    if (!strcmp(a, "--d")) { o->dhex = val; continue; }
    if (!strcmp(a, "--out")) { o->out = val; continue; }
    if (!strcmp(a, "--wait-target")) { o->wait_target = val; continue; }
    if (!strcmp(a, "--table")) {
      if (o->ntables >= MAX_TABLES) { fprintf(stderr, "dpserver109: too many --table\n"); return -1; }
      o->tables[o->ntables++] = val;
      continue;
    }
    if (!strcmp(a, "--solved")) {
      if (o->nsolved >= MAX_SOLVED) { fprintf(stderr, "dpserver109: too many --solved\n"); return -1; }
      o->solved_specs[o->nsolved++] = val;
      continue;
    }
    if (!parse_u64(val, &v)) { fprintf(stderr, "dpserver109: bad value '%s' for %s\n", val, a); return -1; }
    if (!strcmp(a, "--seed")) { o->seed = v; o->have_seed = 1; }
    else if (!strcmp(a, "--dpb")) {
      if (v > W109_DPB_MAX) { fprintf(stderr, "dpserver109: --dpb must be <= %u\n", W109_DPB_MAX); return -1; }
      o->dpb = (unsigned)v; o->have_dpb = 1;
    } else if (!strcmp(a, "--cap")) {
      if (v < 4 || v > 40) { fprintf(stderr, "dpserver109: --cap must be 4..40\n"); return -1; }
      o->cap = (unsigned)v; o->have_cap = 1;
    } else if (!strcmp(a, "--n")) o->n = v;
    else if (!strcmp(a, "--threads")) {
      if (v < 1 || v > MAX_THREADS) { fprintf(stderr, "dpserver109: --threads must be 1..%d\n", MAX_THREADS); return -1; }
      o->threads = (unsigned)v;
    } else if (!strcmp(a, "--sample")) {
      fprintf(stderr, "dpserver109: note: --sample is obsolete (convert checks every record); ignored\n");
    } else { fprintf(stderr, "dpserver109: unknown option %s\n", a); return -1; }
  }
  return 0;
}

static w109_ctx g_c;

/* load params (pos[0]) and Q (pos[1], pos[2]); "- -" => no Q if allowed */
static int setup(const opts *o, int need_q, w109_pt *Q, int *haveQ) {
  if (o->npos < 3) return -1;
  if (w109_load_params(o->pos[0], &g_c) != 0) return -1;
  if (!strcmp(o->pos[1], "-") && !strcmp(o->pos[2], "-")) {
    if (need_q) { fprintf(stderr, "dpserver109: Q is required\n"); return -1; }
    *haveQ = 0;
    *Q = w109_pt_inf();
    return 0;
  }
  if (!w109_point_from_hex(&g_c, o->pos[1], o->pos[2], Q)) {
    fprintf(stderr, "dpserver109: Q is not a valid point on %s\n", g_c.name);
    return -1;
  }
  *haveQ = 1;
  return 0;
}

static void usage(void) {
  fprintf(stderr,
          "usage:\n"
          "  dpserver109 plant   <params> <dhex>\n"
          "  dpserver109 serve   <params> <Qx> <Qy> --seed S --dpb B --dir DPDIR --cap LOG2SLOTS\n"
          "                      [--table F]... [--solved QX:QY:D]... [--allow-multi-seed]\n"
          "                      (--cap is required: RAM = 16 B * 2^cap, capacity 0.9 * 2^cap entries;\n"
          "                       ECCp-109 day 1: --cap 34 = 256 GiB)\n"
          "  dpserver109 convert <params> <Qx> <Qy> --seed S --dpb B --d DHEX --out TABLE.tbl [--threads T] <dpfiles...>\n"
          "  dpserver109 verify  <params> <Qx> <Qy> --seed S --dpb B [--threads T] <dpfiles...>\n"
          "  dpserver109 check   <params> <Qx> <Qy> --seed S --dpb B <dpfile> [--n K]\n"
          "  convert/verify/check: --require-manifest makes a missing <dpfile>.manifest fatal (a mismatching\n"
          "                      manifest is always fatal; serve skips such a file and keeps running)\n"
          "  serve: --require-manifest ingests ONLY files with a present, matching manifest (waits for others);\n"
          "         --allow-table-mode also ingests table-mode (G-walk, b_w=0) DP files (default: drop them)\n"
          "  serve exit status: 0 solved and solution.txt published, 5 solved but publication FAILED (d is on stdout)\n"
          "  (--seed and --dpb are required everywhere; built with r = %u step points)\n",
          W109_NSTEPS);
}

/* ------------------------------------------------------------------ plant */
static int cmd_plant(const opts *o) {
  u128 d, x, y;
  w109_pt P;
  char bx[36], by[36];
  if (o->npos != 2) { usage(); return 2; }
  if (w109_load_params(o->pos[0], &g_c) != 0) return 1;
  if (!w109_parse_hex(o->pos[1], &d)) { fprintf(stderr, "dpserver109: bad d\n"); return 1; }
  d %= g_c.n;
  if (d == 0) { fprintf(stderr, "dpserver109: d == 0 mod n\n"); return 1; }
  P = w109_ec_mul(&g_c, d, w109_G(&g_c));
  if (P.inf) { fprintf(stderr, "dpserver109: d*G is infinity\n"); return 1; }
  w109_point_std(&g_c, P, &x, &y);
  printf("%s %s\n", w109_hex(x, bx), w109_hex(y, by));
  return 0;
}

/* ------------------------------------------------------------------ serve */
typedef struct hent { u64 key; u64 loc; } hent;
W109_STATIC_ASSERT(sizeof(hent) == 16, "hash entry must be 16 bytes");

#define LOC_EMPTY (~(u64)0)
#define LOC_TABLE ((u64)1 << 63)
#define LOC_FILE_SHIFT 48
#define LOC_FILE_MASK ((u64)0x7FFF)
#define LOC_IDX_MASK (((u64)1 << 48) - 1)
#define MAX_FILES 32767u   /* file index 32767 is reserved (LOC_EMPTY) */

#define REL_FIRST 16u      /* relation-check the first records of every file */
#define REL_SAMPLE_MASK 63u /* ... and ~1/64 afterwards */

typedef struct dpfile {
  char *path;
  u64 off;
  u64 nseen;
  int zero_warned, gone_warned;
  int mf_state;            /* run manifest: 1 = matches, -1 = REJECTED (file skipped), 0 = none seen yet */
  int mf_warned;
  int mf_transient_warned; /* throttles the "manifest unreadable/incomplete, retrying" warning */
  u64 rel_ok, rel_bad;     /* per-file relation-check tally (for quarantine) */
  int quarantined;         /* a faulty node: relation checks failed and none passed; file skipped */
  int is16;                /* 1 if 16-byte seed-only .dp16 file (recover a via replay on collision) */
  int solved_idx;          /* >= 0 if table_mode=0 file matching server.solved[solved_idx], else -1 */
  u64 file_seed;           /* seed from manifest if present, else server seed */
} dpfile;

typedef struct server {
  const w109_ctx *c;
  w109_pt Q;
  u64 seed;
  unsigned dpb;
  const char *dir;
  hent *tab;
  u64 mask, count, limit;
  unsigned cap;
  dpfile *files;
  size_t nfiles, files_cap;
  const char *tblpath[MAX_TABLES];
  int tblfd[MAX_TABLES];
  int ntbl;
  solved_q solved_q[MAX_SOLVED];
  int nsolved;
  u64 n_records, n_tblent, n_cand, n_useless, n_badverify, n_badrec;
  u64 n_dropped, n_tbl_dropped, n_relchk, n_relbad, n_dupid, n_tblmode, n_quarantined;
  u64 relchk_node[W109_NODEMAX], relbad_node[W109_NODEMAX], dup_node[W109_NODEMAX];
  u64 rs;                  /* sampling rng */
  int full_warned;
  int warned80;
  int tblmode_warned;
  int solved;
  int pub_failed;          /* solved, but solution.txt could not be published durably */
  int require_manifest;    /* ingest only files with a present, matching manifest */
  int allow_table_mode;    /* ingest table-mode (b_w = 0, Q = "-") DP files too */
  int allow_multi_seed;    /* accept table_mode=0 files with distinct manifest seed= values */
  w109_manifest mf;        /* what a DP file's manifest must say */
} server;

static int parse_and_verify_solved(const w109_ctx *c, const char *spec, solved_q *out) {
  const char *c1 = strchr(spec, ':');
  const char *c2 = c1 ? strchr(c1 + 1, ':') : NULL;
  size_t lx, ly;
  char sx[64], sy[64];
  u128 qx = 0, qy = 0, d = 0, sxv = 0, syv = 0;
  if (!c1 || !c2 || strchr(c2 + 1, ':') != NULL) return 0;
  lx = (size_t)(c1 - spec);
  ly = (size_t)(c2 - (c1 + 1));
  if (lx == 0 || lx >= sizeof(sx) || ly == 0 || ly >= sizeof(sy) || c2[1] == '\0') return 0;
  memcpy(sx, spec, lx); sx[lx] = '\0';
  memcpy(sy, c1 + 1, ly); sy[ly] = '\0';
  if (!w109_parse_hex(sx, &qx) || !w109_parse_hex(sy, &qy) || !w109_parse_hex(c2 + 1, &d)) return 0;
  if (!w109_point_from_hex(c, sx, sy, &out->Q)) {
    fprintf(stderr, "dpserver109: ERROR --solved Q is not on curve %s\n", c->name);
    return 0;
  }
  if (!w109_verify_d(c, d, out->Q)) {
    fprintf(stderr, "dpserver109: ERROR --solved failed d*G == Q check for qx=%s\n", sx);
    return 0;
  }
  out->qx = qx;
  out->qy = qy;
  out->d = d;
  w109_point_std(c, out->Q, &sxv, &syv);
  w109_hex(sxv, out->qxh);
  w109_hex(syv, out->qyh);
  return 1;
}

static inline u64 hslot(const server *s, u64 key) {
  return (key * W109_BRANCH_MUL) >> (64 - s->cap);
}

static void warn_full(server *s) {
  if (s->full_warned) return;
  s->full_warned = 1;
  fprintf(stderr,
          "dpserver109: *** WARNING: HASH TABLE FULL (%llu entries, --cap %u) ***  new entries are now DROPPED "
          "(still probed against stored entries).  Restart with a larger --cap when convenient: "
          "a restart rebuilds the table from the DP files.\n",
          (unsigned long long)s->count, s->cap);
}

/* called after every successful insertion */
static void warn_80(server *s) {
  if (s->warned80 || s->count < s->limit / 5 * 4) return;
  s->warned80 = 1;
  fprintf(stderr,
          "dpserver109: *** WARNING: hash table at 80%% of its insertion limit (%llu of %llu entries, --cap %u) ***  "
          "at the limit new entries are DROPPED and a collision between two dropped records is MISSED.  "
          "Plan a restart with a larger --cap now (a restart rebuilds the table from the DP files).\n",
          (unsigned long long)s->count, (unsigned long long)s->limit, s->cap);
}

static void load_file_seed(dpfile *f, u64 fallback) {
  char mpath[4200], line[256];
  FILE *mf;
  f->file_seed = fallback;
  snprintf(mpath, sizeof(mpath), "%s.manifest", f->path);
  if ((mf = fopen(mpath, "r")) != NULL) {
    while (fgets(line, (int)sizeof(line), mf)) {
      if (!strncmp(line, "seed=", 5)) {
        u64 sv = 0;
        char *nl = strpbrk(line + 5, "\r\n"); if (nl) *nl = 0;
        if (parse_u64(line + 5, &sv)) f->file_seed = sv;
      }
    }
    fclose(mf);
  }
}

/* Bounded 64-FD LRU cache for append-only DP files in single-threaded cmd_serve. */
#define DP_FD_CACHE_N 64
typedef struct dp_fd_ent { size_t fi; int fd; u64 stamp; } dp_fd_ent;
static dp_fd_ent g_dp_fd_cache[DP_FD_CACHE_N];
static int g_dp_fd_init = 0;
static u64 g_dp_fd_clock = 0;
static void dp_fd_cache_init(void) {
  int i;
  if (g_dp_fd_init) return;
  for (i = 0; i < DP_FD_CACHE_N; i++) { g_dp_fd_cache[i].fi = ~(size_t)0; g_dp_fd_cache[i].fd = -1; g_dp_fd_cache[i].stamp = 0; }
  g_dp_fd_init = 1;
}
static int dp_fd_get(const server *s, size_t fi) {
  int i, victim = 0;
  u64 best = ~(u64)0;
  dp_fd_cache_init();
  for (i = 0; i < DP_FD_CACHE_N; i++) {
    if (g_dp_fd_cache[i].fd >= 0 && g_dp_fd_cache[i].fi == fi) {
      g_dp_fd_cache[i].stamp = ++g_dp_fd_clock;
      return g_dp_fd_cache[i].fd;
    }
    if (g_dp_fd_cache[i].fd < 0) { victim = i; best = 0; }
    else if (g_dp_fd_cache[i].stamp < best) { victim = i; best = g_dp_fd_cache[i].stamp; }
  }
  if (g_dp_fd_cache[victim].fd >= 0) { close(g_dp_fd_cache[victim].fd); g_dp_fd_cache[victim].fd = -1; g_dp_fd_cache[victim].fi = ~(size_t)0; }
  {
    int fd = open(s->files[fi].path, O_RDONLY);
    if (fd < 0) return -1;
    g_dp_fd_cache[victim].fi = fi;
    g_dp_fd_cache[victim].fd = fd;
    g_dp_fd_cache[victim].stamp = ++g_dp_fd_clock;
    return fd;
  }
}
static void dp_fd_cache_close_all(void) {
  int i;
  if (!g_dp_fd_init) return;
  for (i = 0; i < DP_FD_CACHE_N; i++) {
    if (g_dp_fd_cache[i].fd >= 0) { close(g_dp_fd_cache[i].fd); g_dp_fd_cache[i].fd = -1; }
    g_dp_fd_cache[i].fi = ~(size_t)0;
    g_dp_fd_cache[i].stamp = 0;
  }
}

/* Fast 16-byte peek of (key, id) from disk without triggering replay */
static int peek_dprec_id(const server *s, u64 loc, u64 *key_out, u64 *id_out) {
  uint8_t buf[16];
  size_t fi = (size_t)((loc >> LOC_FILE_SHIFT) & LOC_FILE_MASK);
  u64 idx = loc & LOC_IDX_MASK;
  size_t rsz;
  int fd;
  ssize_t got;
  if (fi >= s->nfiles) return 0;
  rsz = s->files[fi].is16 ? W109_DPREC16_SIZE : W109_DPREC_SIZE;
  fd = dp_fd_get(s, fi);
  if (fd < 0) return 0;
  got = pread_full(fd, buf, 16, idx * rsz);
  if (got != 16) return 0;
  *key_out = w109_get64(buf);
  *id_out = w109_get64(buf + 8);
  return 1;
}

static int fetch_dprec(const server *s, u64 loc, struct dprec *r) {
  uint8_t buf[W109_DPREC_SIZE];
  size_t fi = (size_t)((loc >> LOC_FILE_SHIFT) & LOC_FILE_MASK);
  u64 idx = loc & LOC_IDX_MASK;
  int fd;
  ssize_t got;
  if (fi >= s->nfiles) return 0;
  fd = dp_fd_get(s, fi);
  if (fd < 0) { perror(s->files[fi].path); return 0; }
  if (s->files[fi].is16) {
    struct dprec16 r16;
    got = pread_full(fd, buf, W109_DPREC16_SIZE, idx * W109_DPREC16_SIZE);
    if (got != (ssize_t)W109_DPREC16_SIZE) return 0;
    w109_dprec16_decode(buf, &r16);
    const w109_pt *Qp = (W109_ID_FLAGS(r16.id) & W109_FLAG_TABLE) ? NULL
                        : (s->files[fi].solved_idx >= 0 ? &s->solved_q[s->files[fi].solved_idx].Q : &s->Q);
    return w109_replay_id(s->c, Qp, s->files[fi].file_seed, r16.id, s->dpb, r16.key, r);
  }
  got = pread_full(fd, buf, sizeof(buf), idx * W109_DPREC_SIZE);
  if (got != (ssize_t)sizeof(buf)) return 0;
  w109_dprec_decode(buf, r);
  return 1;
}
static int fetch_tblent(const server *s, u64 loc, struct tblent *t) {
  uint8_t buf[W109_TBLENT_SIZE];
  int ti = (int)((loc >> LOC_FILE_SHIFT) & LOC_FILE_MASK);
  u64 idx = loc & LOC_IDX_MASK;
  if (ti >= s->ntbl) return 0;
  if (pread_full(s->tblfd[ti], buf, sizeof(buf), idx * W109_TBLENT_SIZE) != (ssize_t)sizeof(buf)) return 0;
  w109_tblent_decode(buf, t);
  return 1;
}

/* print the solution block to f; returns 0 if any write failed.  The first
 * keys (d, id1, id2, table, [table_file, table_index,] key, records) are
 * parsed by scripts: do not change them.  qx/qy/seed/dpb/curve identify the
 * target so a consumer can check the solution is for the right key. */
static int emit_solution(FILE *f, const server *s, const char *dh, const struct dprec *r, int is_table,
                         u64 other_id, u64 other_loc) {
  char bx[36], by[36];
  u128 qx, qy;
  int ok = 1;
  w109_point_std(s->c, s->Q, &qx, &qy);
  if (fprintf(f, "d=%s\n", dh) < 0) ok = 0;
  if (fprintf(f, "id1=%016llx\n", (unsigned long long)r->id) < 0) ok = 0;
  if (is_table) {
    int ti = (int)((other_loc >> LOC_FILE_SHIFT) & LOC_FILE_MASK);
    if (fprintf(f, "id2=table\n") < 0) ok = 0;
    if (fprintf(f, "table=1\n") < 0) ok = 0;
    if (fprintf(f, "table_file=%s\n", s->tblpath[ti]) < 0) ok = 0;
    if (fprintf(f, "table_index=%llu\n", (unsigned long long)(other_loc & LOC_IDX_MASK)) < 0) ok = 0;
  } else {
    if (fprintf(f, "id2=%016llx\n", (unsigned long long)other_id) < 0) ok = 0;
    if (fprintf(f, "table=0\n") < 0) ok = 0;
  }
  if (fprintf(f, "key=%016llx\n", (unsigned long long)r->key) < 0) ok = 0;
  if (fprintf(f, "records=%llu\n", (unsigned long long)s->n_records) < 0) ok = 0;
  if (fprintf(f, "qx=%s\n", w109_hex(qx, bx)) < 0) ok = 0;
  if (fprintf(f, "qy=%s\n", w109_hex(qy, by)) < 0) ok = 0;
  if (fprintf(f, "seed=0x%llx\n", (unsigned long long)s->seed) < 0) ok = 0;
  if (fprintf(f, "dpb=%u\n", s->dpb) < 0) ok = 0;
  if (fprintf(f, "curve=%s\n", s->c->name) < 0) ok = 0;
  return ok;
}

/* The verified d goes to stdout FIRST, then durably to DIR/solution.txt
 * (tmp, fsync, rename, fsync of the directory).  Any failure is loud and
 * makes serve exit with status 5. */
static void write_solution(server *s, u128 d, const struct dprec *r, int is_table,
                           u64 other_id, u64 other_loc) {
  char dh[36], path[4096], tmp[4096];
  const char *step = NULL;
  int err = 0, renamed = 0;
  FILE *f;
  w109_hex(d, dh);
  s->solved = 1;
  emit_solution(stdout, s, dh, r, is_table, other_id, other_loc);
  fflush(stdout);
  snprintf(path, sizeof(path), "%s/solution.txt", s->dir);
  snprintf(tmp, sizeof(tmp), "%s/solution.txt.tmp", s->dir);
  f = fopen(tmp, "w");
  if (!f) { step = "open of the temporary file"; err = errno; }
  else {
    if (!emit_solution(f, s, dh, r, is_table, other_id, other_loc)) { step = "write"; err = errno; }
    if (fflush(f) != 0 && !step) { step = "flush"; err = errno; }
    if (fsync(fileno(f)) != 0 && !step) { step = "fsync"; err = errno; }
    if (fclose(f) != 0 && !step) { step = "close"; err = errno; }
    if (!step) {
      if (rename(tmp, path) != 0) { step = "rename"; err = errno; }
      else renamed = 1;
    }
  }
  if (!step) {
    int dfd = open(s->dir, O_RDONLY);
    if (dfd < 0) { step = "open of the directory (for fsync)"; err = errno; }
    else {
      /* EINVAL: this filesystem cannot fsync a directory; nothing more to do */
      if (fsync(dfd) != 0 && errno != EINVAL) { step = "fsync of the directory"; err = errno; }
      close(dfd);
    }
  }
  if (step) {
    s->pub_failed = 1;
    if (!renamed) remove(tmp);
    fprintf(stderr,
            "dpserver109: *** ERROR: SOLVED, BUT PUBLISHING %s FAILED (%s: %s) ***\n"
            "dpserver109: *** the verified solution is d=%s (also printed on stdout); %s; "
            "serve will exit with status 5 ***\n",
            path, step, strerror(err), dh,
            renamed ? "the file was renamed into place but may not be durable"
                    : "solution.txt was NOT written (an older file of that name, if any, is stale)");
  }
}

/* insert a table entry (no solving; duplicate keys are skipped) */
static void insert_table(server *s, u64 key, u64 loc) {
  u64 i = hslot(s, key);
  for (;; i = (i + 1) & s->mask) {
    if (s->tab[i].loc == LOC_EMPTY) break;
    if (s->tab[i].key == key && (s->tab[i].loc & LOC_TABLE)) return;
  }
  if (s->count >= s->limit) { s->n_tbl_dropped++; warn_full(s); return; }
  s->tab[i].key = key;
  s->tab[i].loc = loc;
  s->count++;
  s->n_tblent++;
  warn_80(s);
}

static void warn_dup_id(server *s, const struct dprec *r) {
  const uint32_t node = W109_ID_NODE(r->id);
  u64 nd;
  s->n_dupid++;
  nd = ++s->dup_node[node];
  if ((nd & (nd - 1)) != 0) return;           /* print at 1, 2, 4, 8, ... per node */
  fprintf(stderr,
          "dpserver109: *** DUPLICATE ID %016llx (node %u epoch %u w %u j %u) ***  node %u was restarted "
          "WITHOUT a new --epoch (or one of its DP files is present twice): it is re-walking trails it "
          "already delivered and contributes NOTHING until relaunched with a fresh --epoch "
          "(%llu duplicates from this node so far)\n",
          (unsigned long long)r->id, node, W109_ID_EPOCH(r->id), W109_ID_W(r->id), W109_ID_J(r->id), node,
          (unsigned long long)nd);
}

/* ingest one DP record located at loc; returns 1 when solved */
static int ingest(server *s, const struct dprec *r_in, u64 loc, int is16, u64 r_seed, int r_solved_idx) {
  const w109_ctx *c = s->c;
  const int r_is_tbl = (W109_ID_FLAGS(r_in->id) & W109_FLAG_TABLE) != 0;
  const int r_known = r_is_tbl || (r_solved_idx >= 0);
  const w109_pt *r_Qp = r_is_tbl ? NULL : (r_solved_idx >= 0 ? &s->solved_q[r_solved_idx].Q : &s->Q);
  struct dprec r_full = *r_in;
  int have_full = !is16;
  u64 i;
  int useless = 0;
  s->n_records++;
  if (have_full && w109_dprec_a(&r_full) >= c->n) { s->n_badrec++; return 0; }
  i = hslot(s, r_in->key);
  for (;; i = (i + 1) & s->mask) {
    hent e = s->tab[i];
    u128 d = 0;
    int res, same_id = 0;
    if (e.loc == LOC_EMPTY) break;
    if (e.key != r_in->key) continue;
    s->n_cand++;
    if (e.loc & LOC_TABLE) {
      struct tblent t;
      if (r_known) {
        s->n_useless++; useless = 1; continue;
      }
      if (!have_full) {
        if (!w109_replay_id(c, &s->Q, r_seed, r_in->id, s->dpb, r_in->key, &r_full)) {
          fprintf(stderr, "dpserver109: replay failed for incoming .dp16 record (id %016llx)\n",
                  (unsigned long long)r_in->id);
          s->n_badverify++;
          return 0;
        }
        have_full = 1;
      }
      const struct dprec *r = &r_full;
      if (!fetch_tblent(s, e.loc, &t) || t.key != r->key) {
        fprintf(stderr, "dpserver109: cannot read back table entry (loc %016llx)\n", (unsigned long long)e.loc);
        s->n_badverify++;
        continue;
      }
      {
        u128 b = w109_id_b(c, r_seed, r->id), L = w109_tblent_log(&t), cand = 0;
        if (L >= c->n) res = W109_SOLVE_BADVERIFY;
        else if (!w109_solve_pair(c, L, 0, (u128)0, w109_dprec_a(r), w109_dprec_neg(r), b, &cand))
          res = W109_SOLVE_USELESS;
        else if (!w109_verify_d(c, cand, s->Q)) res = W109_SOLVE_BADVERIFY;
        else { d = cand; res = W109_SOLVE_OK; }
      }
      if (res == W109_SOLVE_OK) { write_solution(s, d, r, 1, 0, e.loc); return 1; }
    } else {
      u64 k2 = 0, id2 = 0;
      size_t fi2 = (size_t)((e.loc >> LOC_FILE_SHIFT) & LOC_FILE_MASK);
      u64 seed2 = (fi2 < s->nfiles) ? s->files[fi2].file_seed : s->seed;
      int s2_idx = (fi2 < s->nfiles) ? s->files[fi2].solved_idx : -1;
      if (peek_dprec_id(s, e.loc, &k2, &id2) && k2 == r_in->key) {
        int id2_known = ((W109_ID_FLAGS(id2) & W109_FLAG_TABLE) != 0) || (s2_idx >= 0);
        if (id2 == r_in->id && seed2 == r_seed && s2_idx == r_solved_idx) {
          s->n_useless++; useless = 1; warn_dup_id(s, r_in); continue;
        }
        if (r_known && id2_known) {
          s->n_useless++; useless = 1; continue;
        }
      }
      if (!have_full) {
        if (!w109_replay_id(c, r_Qp, r_seed, r_in->id, s->dpb, r_in->key, &r_full)) {
          fprintf(stderr, "dpserver109: replay failed for incoming .dp16 record (id %016llx)\n",
                  (unsigned long long)r_in->id);
          s->n_badverify++;
          return 0;
        }
        have_full = 1;
      }
      const struct dprec *r = &r_full;
      struct dprec r2;
      if (!fetch_dprec(s, e.loc, &r2) || r2.key != r->key || w109_dprec_a(&r2) >= c->n) {
        fprintf(stderr, "dpserver109: cannot read back DP record (loc %016llx)\n", (unsigned long long)e.loc);
        s->n_badverify++;
        continue;
      }
      {
        int s1_k = (r_solved_idx >= 0), s2_k = (s2_idx >= 0);
        u128 a1 = s1_k ? w109_record_log(c, r_seed, r, s->solved_q[r_solved_idx].d) : w109_dprec_a(r);
        int n1 = s1_k ? 0 : w109_dprec_neg(r);
        u128 b1 = s1_k ? (u128)0 : w109_id_b(c, r_seed, r->id);
        u128 a2 = s2_k ? w109_record_log(c, seed2, &r2, s->solved_q[s2_idx].d) : w109_dprec_a(&r2);
        int n2 = s2_k ? 0 : w109_dprec_neg(&r2);
        u128 b2 = s2_k ? (u128)0 : w109_id_b(c, seed2, r2.id);
        u128 cand = 0;
        if (!w109_solve_pair(c, a1, n1, b1, a2, n2, b2, &cand)) res = W109_SOLVE_USELESS;
        else if (!w109_verify_d(c, cand, s->Q)) res = W109_SOLVE_BADVERIFY;
        else { d = cand; res = W109_SOLVE_OK; }
      }
      if (res == W109_SOLVE_OK) {
        if (r_known) write_solution(s, d, &r2, 0, r->id, e.loc);
        else write_solution(s, d, r, 0, r2.id, e.loc);
        return 1;
      }
      same_id = (r2.id == r->id && seed2 == r_seed && s2_idx == r_solved_idx);
    }
    if (res == W109_SOLVE_USELESS) {
      /* keep probing: a later same-key entry may still solve; never insert */
      s->n_useless++;
      useless = 1;
      if (same_id) warn_dup_id(s, &r_full);
      continue;
    }
    s->n_badverify++;   /* false key match: keep probing, then insert */
  }
  if (useless) return 0;
  if (s->count >= s->limit) { s->n_dropped++; warn_full(s); return 0; }
  s->tab[i].key = r_in->key;
  s->tab[i].loc = loc;
  s->count++;
  warn_80(s);
  return 0;
}

static void on_stop_sig(int sig) { g_stop = sig ? (sig_atomic_t)sig : 1; }

#define LOC_BUSY (~(u64)1)

typedef struct mset_thr { pthread_t th; uint8_t *p; size_t n; int started; } mset_thr;
static void *mset_worker(void *vp) {
  mset_thr *m = (mset_thr *)vp;
  memset(m->p, 0xFF, m->n);
  return NULL;
}
static void parallel_memset_ff(void *mem, size_t bytes, unsigned nthreads) {
  mset_thr th[MAX_THREADS];
  size_t nt = nthreads ? nthreads : 1, t;
  if (nt > MAX_THREADS) nt = MAX_THREADS;
  if (bytes < ((size_t)1 << 22) || nt <= 1) { memset(mem, 0xFF, bytes); return; }
  for (t = 0; t < nt; t++) {
    size_t lo = (bytes / nt) * t;
    size_t hi = (t + 1 == nt) ? bytes : (bytes / nt) * (t + 1);
    th[t].p = (uint8_t *)mem + lo;
    th[t].n = hi - lo;
    th[t].started = 0;
    if (t + 1 < nt && pthread_create(&th[t].th, NULL, mset_worker, &th[t]) == 0) th[t].started = 1;
    else mset_worker(&th[t]);
  }
  for (t = 0; t < nt; t++) if (th[t].started) pthread_join(th[t].th, NULL);
}

typedef struct tload_thr {
  pthread_t th;
  server *s;
  int fd, ti, err, started;
  u64 lo, hi, inserted;
} tload_thr;
#if !defined(__x86_64__) && !defined(_M_X64) && !defined(__aarch64__)
#include <sched.h>
#endif
static inline void cpu_pause(void) {
#if defined(__x86_64__) || defined(_M_X64)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  __asm__ volatile("yield");
#else
  sched_yield();
#endif
}
static void *tload_worker(void *vp) {
  enum { CHUNK = 1 << 15, PF = 24 };
  tload_thr *tl = (tload_thr *)vp;
  server *s = tl->s;
  hent *tab = s->tab;
  const u64 mask = s->mask;
  const u64 loc_base = LOC_TABLE | ((u64)tl->ti << LOC_FILE_SHIFT);
  uint8_t *buf = (uint8_t *)malloc((size_t)CHUNK * W109_TBLENT_SIZE);
  u64 idx = tl->lo, ins = 0;
  if (!buf) { tl->err = 1; return NULL; }
  while (idx < tl->hi && !g_stop) {
    u64 want = tl->hi - idx;
    ssize_t got;
    size_t k, nent;
    if (want > CHUNK) want = CHUNK;
    got = pread_full(tl->fd, buf, (size_t)want * W109_TBLENT_SIZE, idx * W109_TBLENT_SIZE);
    if (got < 0) { tl->err = 1; break; }
    nent = (size_t)got / W109_TBLENT_SIZE;
    if (nent == 0) break;
    for (k = 0; k < nent; k++) {
      if (k + PF < nent) {
        u64 pkey = w109_get64(buf + (k + PF) * W109_TBLENT_SIZE);
        __builtin_prefetch(&tab[hslot(s, pkey)], 1, 0);
      }
      {
        const u64 key = w109_get64(buf + k * W109_TBLENT_SIZE);
        const u64 loc = loc_base | (idx + k);
        u64 i = hslot(s, key);
        for (;;) {
          u64 cur = __atomic_load_n(&tab[i].loc, __ATOMIC_ACQUIRE);
          if (cur == LOC_EMPTY) {
            u64 exp = LOC_EMPTY;
            if (__atomic_compare_exchange_n(&tab[i].loc, &exp, LOC_BUSY, 0,
                                            __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
              tab[i].key = key;
              __atomic_store_n(&tab[i].loc, loc, __ATOMIC_RELEASE);
              ins++;
              break;
            }
            continue;
          }
          if (cur == LOC_BUSY) { cpu_pause(); continue; }
          if (tab[i].key == key && (cur & LOC_TABLE)) break;
          i = (i + 1) & mask;
        }
      }
    }
    idx += nent;
  }
  free(buf);
  tl->inserted = ins;
  return NULL;
}

static int load_table(server *s, const char *path, unsigned nthreads) {
  enum { CHUNK = 1 << 15 };
  uint8_t *buf;
  struct stat stt;
  u64 total, idx = 0;
  int ti = s->ntbl, fd;
  fd = open(path, O_RDONLY);
  if (fd < 0) { perror(path); return -1; }
  if (fstat(fd, &stt) != 0) { perror(path); close(fd); return -1; }
  total = (u64)stt.st_size / W109_TBLENT_SIZE;
  if ((u64)stt.st_size % W109_TBLENT_SIZE)
    fprintf(stderr, "dpserver109: warning: %s has a partial trailing entry\n", path);
  /* H1a: a --table file is loaded straight into RAM, so a wrong one (stale
   * step_bits/dpb, different curve, or a .dp file passed by mistake) would
   * silently fill the hash with useless keys and no table ever hits.  Gate it
   * on a table manifest if present, and always run a cheap sample integrity
   * check (log*G must be the entry's own canonical DP key -- catches wrong
   * --dpb / curve / build even without a manifest). */
  {
    int got_table = 0;
    int r = w109_manifest_check(path, &s->mf, 0, &got_table);
    if (r == -2) {
      fprintf(stderr, "dpserver109: *** ERROR: table %s: manifest says a different curve/params/build (details "
                      "above); refusing ***\n", path);
      close(fd); return -1;
    }
    if (r == -1) {
      fprintf(stderr, "dpserver109: *** ERROR: table %s: manifest unreadable or incomplete; refusing (fix it and "
                      "restart) ***\n", path);
      close(fd); return -1;
    }
    if (r == 1 && !got_table)
      fprintf(stderr, "dpserver109: WARNING: %s carries a DP-file manifest (table_mode=0), not a table manifest; "
                      "loading it as a table anyway (the integrity sample below is the real check)\n", path);
    if (r == 0)
      fprintf(stderr, "dpserver109: WARNING: table %s has no manifest; relying on the integrity sample\n", path);
  }
  if (total > 0) {
    u64 rs = s->rs ^ 0x7ab1e1a0ffeeULL, nsamp = total < 64 ? total : 64, si;
    for (si = 0; si < nsamp; si++) {
      uint8_t eb[W109_TBLENT_SIZE];
      struct tblent t;
      u128 L;
      u64 key = 0, ix = (nsamp == total) ? si : (w109_sm64(&rs) % total);
      if (pread_full(fd, eb, sizeof(eb), ix * W109_TBLENT_SIZE) != (ssize_t)sizeof(eb)) {
        fprintf(stderr, "dpserver109: table %s: cannot read entry %llu for the integrity check\n", path,
                (unsigned long long)ix);
        close(fd); return -1;
      }
      w109_tblent_decode(eb, &t);
      L = ((u128)t.log_hi << 64) | (u128)t.log_lo;
      if (L >= s->c->n || !w109_key_of_log(s->c, L, s->dpb, &key) || key != t.key) {
        fprintf(stderr,
                "dpserver109: *** ERROR: table %s FAILED the integrity check at entry %llu (log*G is not this key's "
                "canonical DP): wrong --dpb/curve/step-table build, or this is not an ECCp-109 table.  Refusing ***\n",
                path, (unsigned long long)ix);
        close(fd); return -1;
      }
    }
    fprintf(stderr, "dpserver109: table %s: integrity sample %llu/%llu entries OK\n", path,
            (unsigned long long)nsamp, (unsigned long long)total);
  }
  if (s->ntbl >= MAX_TABLES) {
    fprintf(stderr, "dpserver109: too many tables (max %d)\n", MAX_TABLES);
    close(fd); return -1;
  }
  s->tblpath[ti] = path;
  s->tblfd[ti] = fd;
  s->ntbl++;
  if (nthreads > 1 && total >= (1u << 16) && s->count + total <= s->limit) {
    tload_thr th[MAX_THREADS];
    size_t nt = nthreads, t;
    double lt0 = now_s();
    int err = 0;
    if (nt > MAX_THREADS) nt = MAX_THREADS;
    for (t = 0; t < nt; t++) {
      th[t].s = s; th[t].fd = fd; th[t].ti = ti; th[t].err = 0; th[t].started = 0; th[t].inserted = 0;
      th[t].lo = total * t / nt;
      th[t].hi = total * (t + 1) / nt;
      if (t + 1 < nt && pthread_create(&th[t].th, NULL, tload_worker, &th[t]) == 0) th[t].started = 1;
      else tload_worker(&th[t]);
    }
    u64 added = 0;
    for (t = 0; t < nt; t++) {
      if (th[t].started) pthread_join(th[t].th, NULL);
      if (th[t].err) err = 1;
      added += th[t].inserted;
    }
    if (err || g_stop) {
      fprintf(stderr, "dpserver109: table %s: %s\n", path, g_stop ? "interrupted" : "parallel read error");
      close(fd);
      s->ntbl--;
      s->tblfd[ti] = -1;
      return -1;
    }
    s->count += added;
    s->n_tblent += added;
    warn_80(s);
    fprintf(stderr, "dpserver109: table %s: %llu entries loaded in %.2fs on %zu threads (%llu distinct keys in hash)\n",
            path, (unsigned long long)total, now_s() - lt0, nt, (unsigned long long)s->n_tblent);
    return 0;
  }
  buf = (uint8_t *)malloc((size_t)CHUNK * W109_TBLENT_SIZE);
  if (!buf) {
    close(fd);
    s->ntbl--;
    s->tblfd[ti] = -1;
    return -1;
  }
  while (idx < total && !g_stop) {
    u64 want = total - idx;
    ssize_t got;
    size_t k, nent;
    if (want > CHUNK) want = CHUNK;
    got = pread_full(fd, buf, (size_t)want * W109_TBLENT_SIZE, idx * W109_TBLENT_SIZE);
    if (got < 0 || g_stop) {
      if (g_stop) fprintf(stderr, "dpserver109: table %s: interrupted\n", path);
      else perror(path);
      free(buf); close(fd); s->ntbl--; s->tblfd[ti] = -1; return -1;
    }
    nent = (size_t)got / W109_TBLENT_SIZE;
    if (nent == 0) break;
    for (k = 0; k < nent; k++) {
      struct tblent t;
      if (k + 24 < nent) {
        u64 pkey = w109_get64(buf + (k + 24) * W109_TBLENT_SIZE);
        __builtin_prefetch(&s->tab[hslot(s, pkey)], 1, 0);
      }
      w109_tblent_decode(buf + k * W109_TBLENT_SIZE, &t);
      insert_table(s, t.key, LOC_TABLE | ((u64)ti << LOC_FILE_SHIFT) | (idx + k));
    }
    idx += nent;
  }
  if (g_stop) {
    fprintf(stderr, "dpserver109: table %s: interrupted\n", path);
    free(buf);
    close(fd);
    s->ntbl--;
    s->tblfd[ti] = -1;
    return -1;
  }
  free(buf);
  fprintf(stderr, "dpserver109: table %s: %llu entries read (%llu distinct keys in hash so far, %llu dropped: full)\n",
          path, (unsigned long long)idx, (unsigned long long)s->n_tblent, (unsigned long long)s->n_tbl_dropped);
  return 0;
}

/* Run-manifest gate of a tracked DP file (<file>.manifest, written by the
 * walker).  The server re-checks a file whose mf_state is still 0 on every
 * directory scan, so a manifest that arrives (or finishes copying) later is
 * picked up.  Outcomes:
 *   +1 present & matching      -> mf_state = 1 (ingest).  A table-mode file is
 *                                 rejected unless --allow-table-mode (it can
 *                                 never solve for today's Q and would only ever
 *                                 give useless collisions).
 *   -2 permanent mismatch      -> mf_state = -1 (skip for good; wrong run/build)
 *   -1 transient/incomplete    -> mf_state stays 0 (retry next scan); NOT a
 *                                 permanent skip -- a manifest in transit must
 *                                 not blacklist a healthy node.
 *    0 no manifest             -> stays 0; ingested (back-compat) unless
 *                                 --require-manifest, which makes serve WAIT. */
static void peek_manifest_meta(const char *dp_path, int *out_tbl, int *out_has_seed, u64 *out_seed,
                               int *out_has_q, u128 *out_qx, u128 *out_qy) {
  char mpath[4200], line[256];
  FILE *mf;
  int tbl = -1, has_seed = 0, has_qx = 0, has_qy = 0;
  u64 seed = 0;
  u128 qx = 0, qy = 0;
  *out_tbl = -1; *out_has_seed = 0; *out_seed = 0; *out_has_q = 0; *out_qx = 0; *out_qy = 0;
  snprintf(mpath, sizeof(mpath), "%s.manifest", dp_path);
  mf = fopen(mpath, "r");
  if (!mf) return;
  while (fgets(line, (int)sizeof(line), mf)) {
    char *eq = strchr(line, '='), *nl;
    if (!eq) continue;
    *eq++ = 0;
    nl = strpbrk(eq, "\r\n");
    if (nl) *nl = 0;
    if (!strcmp(line, "table_mode")) tbl = atoi(eq);
    else if (!strcmp(line, "seed")) has_seed = parse_u64(eq, &seed);
    else if (!strcmp(line, "qx")) has_qx = w109_parse_hex(eq, &qx);
    else if (!strcmp(line, "qy")) has_qy = w109_parse_hex(eq, &qy);
  }
  fclose(mf);
  *out_tbl = tbl;
  *out_has_seed = has_seed;
  *out_seed = seed;
  *out_has_q = has_qx && has_qy;
  *out_qx = qx;
  *out_qy = qy;
}

static void file_manifest(server *s, dpfile *f) {
  int got_table = 0, m_tbl = -1, m_has_seed = 0, m_has_q = 0, matched_solved = -1, r;
  u64 m_seed = 0;
  u128 m_qx = 0, m_qy = 0;
  w109_manifest mf_use = s->mf;
  peek_manifest_meta(f->path, &m_tbl, &m_has_seed, &m_seed, &m_has_q, &m_qx, &m_qy);
  if (m_tbl == 0 && s->nsolved > 0 && m_has_q) {
    int si;
    for (si = 0; si < s->nsolved; si++) {
      if (s->solved_q[si].qx == m_qx && s->solved_q[si].qy == m_qy) {
        matched_solved = si;
        memcpy(mf_use.val[W109_MF_QX], s->solved_q[si].qxh, sizeof(mf_use.val[W109_MF_QX]));
        memcpy(mf_use.val[W109_MF_QY], s->solved_q[si].qyh, sizeof(mf_use.val[W109_MF_QY]));
        break;
      }
    }
  }
  if ((s->allow_multi_seed || matched_solved >= 0) && m_tbl == 0 && m_has_seed) {
    snprintf(mf_use.val[W109_MF_SEED], W109_MF_VALLEN, "0x%llx", (unsigned long long)m_seed);
  }
  r = w109_manifest_check(f->path, &mf_use, 0, &got_table);
  if (r == 1) {
    if (got_table && !s->allow_table_mode) {
      f->mf_state = -1;
      fprintf(stderr,
              "dpserver109: *** ERROR: %s is a TABLE-MODE DP file (b_w = 0, Q = '-'); this serve solves for a "
              "specific Q, where its records can only ever give USELESS collisions.  SKIPPED.  Pass "
              "--allow-table-mode only if you deliberately mean to ingest G-walk DPs here ***\n", f->path);
      if (f->off > 0)
        fprintf(stderr, "dpserver109: *** %llu records of %s were ingested before its manifest arrived; restart to "
                        "purge them ***\n", (unsigned long long)(f->off / (f->is16 ? W109_DPREC16_SIZE : W109_DPREC_SIZE)), f->path);
      return;
    }
    int old_solved_idx = f->solved_idx;
    u64 old_seed = f->file_seed;
    f->mf_state = 1;
    f->solved_idx = got_table ? -1 : matched_solved;
    load_file_seed(f, s->seed);
    if (f->off > 0 && (f->solved_idx != old_solved_idx || f->file_seed != old_seed))
      fprintf(stderr,
              "dpserver109: *** WARNING: manifest of %s arrived after %llu records were already ingested and changed "
              "solved_idx (%d -> %d) or seed (0x%llx -> 0x%llx); restart the server to re-ingest consistently ***\n",
              f->path, (unsigned long long)(f->off / (f->is16 ? W109_DPREC16_SIZE : W109_DPREC_SIZE)),
              old_solved_idx, f->solved_idx,
              (unsigned long long)old_seed, (unsigned long long)f->file_seed);
    if (f->mf_warned || f->mf_transient_warned || f->solved_idx >= 0)
      fprintf(stderr, "dpserver109: manifest of %s matches (seed=0x%llx%s)\n",
              f->path, (unsigned long long)f->file_seed, f->solved_idx >= 0 ? ", solved table_mode=0" : "");
    return;
  }
  if (r == -2) {
    f->mf_state = -1;
    fprintf(stderr,
            "dpserver109: *** ERROR: MANIFEST MISMATCH: %s was NOT produced for this run / build (details above); "
            "this file is SKIPPED, the server keeps running ***\n", f->path);
    if (f->off > 0)
      fprintf(stderr,
              "dpserver109: *** %llu records of %s were ingested before its manifest arrived and are still in the "
              "hash; restart the server to purge them ***\n",
              (unsigned long long)(f->off / (f->is16 ? W109_DPREC16_SIZE : W109_DPREC_SIZE)), f->path);
    return;
  }
  if (r == -1) {
    /* leave mf_state = 0 so the next scan retries; a file copied in with rsync
     * is briefly unreadable / half-written and must not be blacklisted. */
    if (!f->mf_transient_warned) {
      f->mf_transient_warned = 1;
      fprintf(stderr,
              "dpserver109: WARNING: manifest of %s is unreadable or incomplete (details above); will retry on the "
              "next scan (manifest still in transit?)%s\n",
              f->path, s->require_manifest ? " -- --require-manifest: not ingesting until it is readable" : "");
    }
    return;
  }
  /* r == 0: no manifest */
  if (!f->mf_warned) {
    f->mf_warned = 1;
    if (s->require_manifest)
      fprintf(stderr, "dpserver109: WARNING: %s has no manifest yet (%s.manifest); --require-manifest: WAITING "
                      "(not ingesting) until it appears\n", f->path, f->path);
    else
      fprintf(stderr,
              "dpserver109: WARNING: %s has no manifest (%s.manifest); its curve/Q/seed/dpb/step table cannot be "
              "checked up front -- ingesting it anyway (old walker build?; --require-manifest to refuse)\n",
              f->path, f->path);
  }
}

static void scan_dir(server *s) {
  DIR *d = opendir(s->dir);
  struct dirent *de;
  if (!d) return;
  while ((de = readdir(d)) != NULL) {
    char path[4096];
    size_t i;
    int known = 0;
    if (!has_suffix(de->d_name, ".dp") && !has_suffix(de->d_name, ".dp16")) continue;
    snprintf(path, sizeof(path), "%s/%s", s->dir, de->d_name);
    for (i = 0; i < s->nfiles; i++) if (!strcmp(s->files[i].path, path)) { known = 1; break; }
    if (known) {
      if (s->files[i].mf_state == 0) file_manifest(s, &s->files[i]);
      continue;
    }
    if (s->nfiles >= MAX_FILES) { fprintf(stderr, "dpserver109: too many DP files, ignoring %s\n", path); continue; }
    if (s->nfiles == s->files_cap) {
      size_t nc = s->files_cap ? s->files_cap * 2 : 16;
      dpfile *nf = (dpfile *)realloc(s->files, nc * sizeof(dpfile));
      if (!nf) { fprintf(stderr, "dpserver109: out of memory\n"); exit(1); }
      s->files = nf; s->files_cap = nc;
    }
    memset(&s->files[s->nfiles], 0, sizeof(dpfile));
    s->files[s->nfiles].path = xstrdup(path);
    s->files[s->nfiles].is16 = has_suffix(de->d_name, ".dp16");
    s->files[s->nfiles].solved_idx = -1;
    load_file_seed(&s->files[s->nfiles], s->seed);
    s->nfiles++;
    fprintf(stderr, "dpserver109: tracking %s%s\n", path, s->files[s->nfiles - 1].is16 ? " (16B seed-only)" : "");
    file_manifest(s, &s->files[s->nfiles - 1]);
  }
  closedir(d);
}

/* consume whole new records of file fi; returns number of records consumed */
static u64 poll_file(server *s, size_t fi, uint8_t *buf, size_t bufrecs) {
  dpfile *f = &s->files[fi];
  struct stat stt;
  u64 consumed = 0;
  int fd;
  if (f->mf_state < 0 || f->quarantined) return 0;   /* manifest mismatch or faulty node: skipped */
  if (s->require_manifest && f->mf_state != 1) return 0;  /* --require-manifest: wait for a matching manifest */
  fd = open(f->path, O_RDONLY);
  if (fd < 0) {
    if (f->off > 0 && !f->gone_warned) {
      f->gone_warned = 1;
      fprintf(stderr, "dpserver109: *** WARNING: tracked DP file %s cannot be opened any more (%s); %llu of its "
              "records are in the hash and can no longer be read back ***\n", f->path, strerror(errno),
              (unsigned long long)(f->off / (f->is16 ? W109_DPREC16_SIZE : W109_DPREC_SIZE)));
    }
    return 0;
  }
  if (fstat(fd, &stt) != 0) { perror(f->path); close(fd); return 0; }
  if ((u64)stt.st_size < f->off) {
    fprintf(stderr,
            "dpserver109: *** FATAL: DP file %s SHRANK: size %llu < offset %llu already ingested ***\n"
            "dpserver109: DP files must be append-only and unique per node incarnation (node%%03u.e%%05u.dp);\n"
            "dpserver109: stored record locations no longer match the file.  Fix the transport (e.g. rsync\n"
            "dpserver109: --append-verify), give the file a new name, and restart the server (it rebuilds from the files).\n",
            f->path, (unsigned long long)stt.st_size, (unsigned long long)f->off);
    close(fd);
    exit(4);
  }
  const size_t rsz = f->is16 ? W109_DPREC16_SIZE : W109_DPREC_SIZE;
  for (;;) {
    ssize_t got = pread_full(fd, buf, bufrecs * rsz, f->off);
    size_t nrec, k;
    if (got <= 0) break;
    nrec = (size_t)got / rsz;                  /* whole records only */
    for (k = 0; k < nrec; k++) {
      const uint8_t *rb = buf + k * rsz;
      struct dprec r;
      u64 loc;
      int chk;
      if (all_zero(rb, rsz)) {
        /* sparse / preallocated region: never a real record */
        if (!f->zero_warned) {
          f->zero_warned = 1;
          fprintf(stderr, "dpserver109: WARNING: all-zero record at index %llu of %s; ingestion of this file "
                  "stops here until real data appears at that offset\n",
                  (unsigned long long)(f->off / rsz), f->path);
        }
        close(fd);
        return consumed;
      }
      f->zero_warned = 0;
      loc = ((u64)fi << LOC_FILE_SHIFT) | ((f->off / rsz) & LOC_IDX_MASK);
      if (f->is16) {
        struct dprec16 r16;
        w109_dprec16_decode(rb, &r16);
        r.key = r16.key; r.id = r16.id; r.a_lo = 0; r.a_hi_s = 0;
      } else {
        w109_dprec_decode(rb, &r);
      }
      f->off += rsz;
      consumed++;
      /* H3 belt-and-suspenders: a table-mode record (id flag set, b_w = 0) can
       * never solve for today's Q.  Drop it unless --allow-table-mode, even for
       * a file that has no manifest to catch it. */
      if ((W109_ID_FLAGS(r.id) & W109_FLAG_TABLE) && !s->allow_table_mode) {
        s->n_tblmode++;
        if (!s->tblmode_warned) {
          s->tblmode_warned = 1;
          fprintf(stderr,
                  "dpserver109: *** WARNING: TABLE-MODE record in %s (id %016llx node %u): b_w = 0, so it cannot "
                  "solve for this Q.  Dropping all table-mode records (a node was launched with --table-mode by "
                  "mistake?).  Pass --allow-table-mode to ingest them deliberately ***\n",
                  f->path, (unsigned long long)r.id, W109_ID_NODE(r.id));
        }
        continue;
      }
      chk = !f->is16 && (f->nseen < REL_FIRST || f->rel_bad > 0 || (w109_sm64(&s->rs) & REL_SAMPLE_MASK) == 0);
      f->nseen++;
      if (chk) {
        const uint32_t node = W109_ID_NODE(r.id);
        s->n_relchk++;
        s->relchk_node[node]++;
        const w109_pt *relQ = (f->solved_idx >= 0) ? &s->solved_q[f->solved_idx].Q : &s->Q;
        if (!w109_check_relation(s->c, relQ, f->file_seed, s->dpb, &r)) {
          u64 nb = ++s->relbad_node[node];
          s->n_relbad++;
          f->rel_bad++;
          if ((nb & (nb - 1)) == 0)
            fprintf(stderr,
                    "dpserver109: *** RELATION CHECK FAILED: record %llu of %s (id %016llx node %u epoch %u w %u j %u) "
                    "is NOT a*G + s*b*Q ***  wrong Q/--seed/--dpb/step-table build on node %u, or a faulty GPU "
                    "(%llu failures of %llu checked for this node); record dropped\n",
                    (unsigned long long)(loc & LOC_IDX_MASK), f->path, (unsigned long long)r.id, node,
                    W109_ID_EPOCH(r.id), W109_ID_W(r.id), W109_ID_J(r.id), node, (unsigned long long)nb,
                    (unsigned long long)s->relchk_node[node]);
          /* H4: a file whose checks keep failing with none passing is a broken
           * GPU / wrong-params node pumping out garbage; quarantine it before
           * the 63/64 unsampled records flood the hash.  (A file with SOME good
           * records is not quarantined; it stays at 100% checking -- rel_bad > 0
           * above forces chk -- so its bad records are all caught and dropped.) */
          if (f->rel_bad >= 8 && f->rel_ok == 0 && !f->quarantined) {
            f->quarantined = 1;
            s->n_quarantined++;
            fprintf(stderr,
                    "dpserver109: *** QUARANTINED %s: %llu relation checks failed and NONE passed -- a faulty GPU or "
                    "wrong Q/seed/dpb/build on node %u.  This file is now SKIPPED entirely; fix the node and restart "
                    "the server to re-ingest it ***\n",
                    f->path, (unsigned long long)f->rel_bad, node);
            close(fd);
            return consumed;
          }
          continue;
        }
        f->rel_ok++;
      }
      if (ingest(s, &r, loc, f->is16, f->file_seed, f->solved_idx)) { close(fd); return consumed; }
    }
    if ((size_t)got < bufrecs * rsz) break;
  }
  close(fd);
  return consumed;
}

static void print_stats(const server *s, double t0, double dt, u64 delta) {
  unsigned node;
  fprintf(stderr,
          "[dpserver109] t=%.0fs records=%llu (%.1f/s) files=%zu hash=%llu/%llu (limit %llu) table_entries=%llu "
          "candidates=%llu useless=%llu duplicate_ids=%llu false_matches=%llu bad_records=%llu "
          "dropped_full=%llu relation_checked=%llu relation_bad=%llu table_mode_dropped=%llu quarantined=%llu\n",
          now_s() - t0, (unsigned long long)s->n_records, dt > 0 ? (double)delta / dt : 0.0,
          s->nfiles, (unsigned long long)s->count, (unsigned long long)(s->mask + 1),
          (unsigned long long)s->limit, (unsigned long long)s->n_tblent, (unsigned long long)s->n_cand,
          (unsigned long long)s->n_useless, (unsigned long long)s->n_dupid, (unsigned long long)s->n_badverify,
          (unsigned long long)s->n_badrec, (unsigned long long)(s->n_dropped + s->n_tbl_dropped),
          (unsigned long long)s->n_relchk, (unsigned long long)s->n_relbad, (unsigned long long)s->n_tblmode,
          (unsigned long long)s->n_quarantined);
  for (node = 0; node < W109_NODEMAX; node++)
    if (s->relbad_node[node] || s->dup_node[node])
      fprintf(stderr, "[dpserver109]   NODE %u: relation failures %llu of %llu checked, duplicate ids %llu\n", node,
              (unsigned long long)s->relbad_node[node], (unsigned long long)s->relchk_node[node],
              (unsigned long long)s->dup_node[node]);
}

static int cmd_serve(const opts *o) {
  enum { BUFRECS = 1 << 15 };
  static server s;
  int haveQ = 0, i;
  size_t bytes;
  void *mem = NULL;
  uint8_t *buf;
  double t0, tlast;
  u64 rec_last = 0;

  if (o->npos != 3 || !o->dir || !o->have_seed || !o->have_dpb) { usage(); return 2; }
  if (!o->have_cap) {
    fprintf(stderr, "dpserver109: serve: --cap LOG2SLOTS is required (RAM = 16 B * 2^cap; e.g. --cap 22 for tests, "
                    "--cap 34 = 256 GiB for ECCp-109 day 1)\n");
    usage();
    return 2;
  }
  g_stop = 0;
  {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_stop_sig;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
  }
  memset(&s, 0, sizeof(s));
  if (setup(o, o->wait_target ? 0 : 1, &s.Q, &haveQ) != 0) return 1;
  s.c = &g_c;
  s.seed = o->seed;
  s.dpb = o->dpb;
  s.dir = o->dir;
  s.cap = o->cap;
  s.require_manifest = o->require_manifest;
  s.allow_table_mode = o->allow_table_mode;
  s.allow_multi_seed = o->allow_multi_seed;
  for (i = 0; i < o->nsolved; i++) {
    if (!parse_and_verify_solved(s.c, o->solved_specs[i], &s.solved_q[s.nsolved])) return 1;
    s.nsolved++;
  }
  if (s.nsolved > 0)
    fprintf(stderr, "dpserver109: verified %d solved table_mode=0 target(s) via d*G == Q\n", s.nsolved);
  s.mask = ((u64)1 << s.cap) - 1;
  s.limit = (s.mask + 1) / 10 * 9;
  if (s.limit == 0) s.limit = s.mask;
  s.rs = (u64)time(NULL) ^ ((u64)getpid() << 32) ^ 0x109C0FFEE1090005ULL;
  w109_manifest_fill(&s.mf, &g_c, haveQ ? &s.Q : NULL, haveQ ? 0 : 1, s.seed, s.dpb, 0, 0);
  bytes = (size_t)(s.mask + 1) * sizeof(hent);

  fprintf(stderr,
          "dpserver109: serve curve=%s seed=0x%llx dpb=%u dir=%s r=%u\n"
          "dpserver109: hash table: 2^%u slots x 16 B = %.3f GiB of RAM (all resident), capacity %llu entries "
          "(90%%; tables + DPs)\n",
          g_c.name, (unsigned long long)s.seed, s.dpb, s.dir, W109_NSTEPS, s.cap,
          (double)bytes / 1073741824.0, (unsigned long long)s.limit);

  if (posix_memalign(&mem, (size_t)1 << 21, bytes) != 0) mem = NULL;
  buf = (uint8_t *)malloc((size_t)BUFRECS * W109_DPREC_SIZE);
  if (!mem || !buf) {
    fprintf(stderr, "dpserver109: cannot allocate the hash table (2^%u slots, %.3f GiB)\n", s.cap,
            (double)bytes / 1073741824.0);
    free(mem); free(buf);
    return 1;
  }
#ifdef MADV_HUGEPAGE
  if (bytes >= ((size_t)1 << 21) && madvise(mem, bytes, MADV_HUGEPAGE) != 0)
    fprintf(stderr, "dpserver109: note: madvise(MADV_HUGEPAGE) failed: %s (continuing)\n", strerror(errno));
#endif
  s.tab = (hent *)mem;
  parallel_memset_ff(s.tab, bytes, o->threads);    /* every loc = LOC_EMPTY */

#ifdef W109_R96
  fprintf(stderr, "dpserver109: serve build R=2^96 (W109_R96), r=%u\n", W109_NSTEPS);
#elif defined(W109_R116)
  fprintf(stderr, "dpserver109: serve build R=2^116 (W109_R116), r=%u\n", W109_NSTEPS);
#else
  fprintf(stderr, "dpserver109: serve build R=2^128, r=%u\n", W109_NSTEPS);
#endif
  for (i = 0; i < o->ntables; i++) {
    if (load_table(&s, o->tables[i], o->threads) != 0) {
      int k;
      for (k = 0; k < s.ntbl; k++) if (s.tblfd[k] >= 0) { close(s.tblfd[k]); s.tblfd[k] = -1; }
      free(mem);
      free(buf);
      return g_stop ? (128 + (int)g_stop) : 1;
    }
  }

  /* H1b: if the preloaded tables alone already overflowed the hash, serve would
   * start at 100% capacity and DROP every incoming DP (no walk-vs-walk collision
   * ever lands).  Refuse: the operator must raise --cap. */
  if (s.n_tbl_dropped > 0) {
    int k;
    fprintf(stderr,
            "dpserver109: *** ERROR: the preloaded --table files hold %llu entries and overflowed the hash at --cap "
            "%u (%llu dropped, limit %llu).  serve would drop every incoming DP.  Restart with a larger --cap ***\n",
            (unsigned long long)(s.n_tblent + s.n_tbl_dropped), s.cap, (unsigned long long)s.n_tbl_dropped,
            (unsigned long long)s.limit);
    for (k = 0; k < s.ntbl; k++) if (s.tblfd[k] >= 0) { close(s.tblfd[k]); s.tblfd[k] = -1; }
    free(mem);
    free(buf);
    return 1;
  }
  if (o->ntables > 0 && s.count > s.limit / 10 * 9)
    fprintf(stderr,
            "dpserver109: *** WARNING: the preloaded tables already use %llu of %llu hash slots (--cap %u); little "
            "headroom for today's DPs -- consider a larger --cap ***\n",
            (unsigned long long)s.count, (unsigned long long)s.limit, s.cap);

  if (o->wait_target && !haveQ) {
    fprintf(stderr, "dpserver109: tables loaded (%llu entries), waiting for target Qx Qy in %s ...\n",
            (unsigned long long)s.n_tblent, o->wait_target);
    fflush(stderr);
    while (!g_stop) {
      FILE *tf = fopen(o->wait_target, "r");
      if (tf) {
        char qx[256] = {0}, qy[256] = {0};
        int nf = fscanf(tf, "%255s %255s", qx, qy);
        fclose(tf);
        if (nf == 2 && w109_point_from_hex(&g_c, qx, qy, &s.Q)) {
          w109_manifest_fill(&s.mf, &g_c, &s.Q, 0, s.seed, s.dpb, 0, 0);
          fprintf(stderr, "dpserver109: target loaded from %s (Qx=%s Qy=%s) -- serving!\n",
                  o->wait_target, qx, qy);
          fflush(stderr);
          break;
        }
      }
      sleep_ms(5);
    }
    if (g_stop) {
      int k;
      fprintf(stderr, "dpserver109: interrupted while waiting for target\n");
      dp_fd_cache_close_all();
      for (k = 0; k < s.ntbl; k++) if (s.tblfd[k] >= 0) { close(s.tblfd[k]); s.tblfd[k] = -1; }
      free(mem);
      free(buf);
      return 128 + (int)g_stop;
    }
  }

  t0 = now_s();
  tlast = t0;
  while (!g_stop) {
    u64 got = 0;
    size_t fi;
    double t;
    scan_dir(&s);
    for (fi = 0; fi < s.nfiles && !s.solved; fi++) got += poll_file(&s, fi, buf, BUFRECS);
    if (s.solved) {
      print_stats(&s, t0, now_s() - tlast, s.n_records - rec_last);
      dp_fd_cache_close_all();
      return s.pub_failed ? 5 : 0;
    }
    t = now_s();
    if (t - tlast >= 10.0) {
      print_stats(&s, t0, t - tlast, s.n_records - rec_last);
      tlast = t;
      rec_last = s.n_records;
    }
    if (got == 0) sleep_ms(10);
  }
  print_stats(&s, t0, now_s() - tlast, s.n_records - rec_last);
  dp_fd_cache_close_all();
  return 128 + (int)g_stop;
}

/* ------------------------------------------- parallel per-record checking */
enum { VJ_REL = 0, VJ_LOG = 1, VJ_LOG_FAST = 2 };
typedef struct vjob {
  int mode;                 /* VJ_REL: w109_check_relation; VJ_LOG: log via d, key_of_log */
  int is16;                 /* 1 for 16-byte .dp16 records (recover a via replay) */
  const struct dprec *recs;
  size_t n;
  const w109_pt *Q;         /* VJ_REL (may be NULL for table-mode records) */
  u64 seed;
  unsigned dpb;
  u128 d;                   /* VJ_LOG */
  uint8_t *ok;
  u128 *lg;                 /* VJ_LOG output */
} vjob;
typedef struct vthr { pthread_t th; const vjob *job; size_t lo, hi; int started; } vthr;

static void *vworker(void *vp) {
  vthr *t = (vthr *)vp;
  const vjob *j = t->job;
  size_t i;
  for (i = t->lo; i < t->hi; i++) {
    struct dprec full;
    const struct dprec *r = &j->recs[i];
    int good = 0;
    if (j->is16) {
      if (!w109_replay_id(&g_c, j->Q, j->seed, r->id, j->dpb, r->key, &full)) {
        j->ok[i] = 0;
        if (j->mode == VJ_LOG || j->mode == VJ_LOG_FAST) j->lg[i] = 0;
        continue;
      }
      r = &full;
    }
    if (j->mode == VJ_LOG || j->mode == VJ_LOG_FAST) {
      j->lg[i] = 0;
      if (!j->Q && !j->is16 && (W109_ID_FLAGS(r->id) & W109_FLAG_TABLE) == 0) {
        j->ok[i] = 0;
        continue;
      }
      if ((r->key | r->id | r->a_lo | r->a_hi_s) != 0 && w109_dprec_a(r) < g_c.n) {
        u128 L = w109_record_log(&g_c, j->seed, r, j->d);
        j->lg[i] = L;
        if (j->mode == VJ_LOG_FAST) {
          good = 1;
        } else {
          /* log*G == a*G + s*b*Q because d*G == Q was verified: this IS the
           * relation check (canonical sign, DP property and key included) */
          u64 key = 0;
          good = w109_key_of_log(&g_c, L, j->dpb, &key) && key == r->key;
        }
      }
    } else {
      good = w109_check_relation(&g_c, j->Q, j->seed, j->dpb, r);
    }
    j->ok[i] = (uint8_t)good;
  }
  return NULL;
}
static void run_vjob(const vjob *job, unsigned nthreads) {
  vthr th[MAX_THREADS];
  size_t nt = nthreads ? nthreads : 1, t;
  if (nt > MAX_THREADS) nt = MAX_THREADS;
  if (nt > job->n) nt = job->n ? job->n : 1;
  for (t = 0; t < nt; t++) {
    th[t].job = job;
    th[t].lo = job->n * t / nt;
    th[t].hi = job->n * (t + 1) / nt;
    th[t].started = 0;
    if (t + 1 < nt && pthread_create(&th[t].th, NULL, vworker, &th[t]) == 0) th[t].started = 1;
    else vworker(&th[t]);
  }
  for (t = 0; t < nt; t++) if (th[t].started) pthread_join(th[t].th, NULL);
}

/* Check every record of pos[first..]; in VJ_LOG mode write a table entry for
 * every good record to `out`.  Returns 0, or -1 on an I/O error. */
static int process_files(const opts *o, int first, int mode, const w109_pt *Q, u128 d, FILE *out,
                         const char *what, u64 *tot_good, u64 *tot_bad) {
  enum { CHUNK = 1 << 16 };
  static u64 good[W109_NODEMAX], bad[W109_NODEMAX];
  uint8_t *buf = (uint8_t *)malloc((size_t)CHUNK * W109_DPREC_SIZE);
  uint8_t *obuf = out ? (uint8_t *)malloc((size_t)CHUNK * W109_TBLENT_SIZE) : NULL;
  struct dprec *recs = (struct dprec *)malloc((size_t)CHUNK * sizeof(struct dprec));
  uint8_t *ok = (uint8_t *)malloc((size_t)CHUNK);
  u128 *lg = (u128 *)malloc((size_t)CHUNK * sizeof(u128));
  u64 ngood = 0, nbad = 0;
  double tl = now_s();
  int fi, rc = 0;
  unsigned node;
  memset(good, 0, sizeof(good));
  memset(bad, 0, sizeof(bad));
  if (!buf || (out && !obuf) || !recs || !ok || !lg) {
    fprintf(stderr, "dpserver109: out of memory\n");
    free(buf); free(obuf); free(recs); free(ok); free(lg);
    return -1;
  }
  for (fi = first; fi < o->npos && rc == 0; fi++) {
    FILE *in = fopen(o->pos[fi], "rb");
    size_t nrec, k;
    u64 idx = 0;
    const int is16 = has_suffix(o->pos[fi], ".dp16");
    const size_t rsz = is16 ? W109_DPREC16_SIZE : W109_DPREC_SIZE;
    if (!in) { perror(o->pos[fi]); rc = -1; break; }
    while (rc == 0 && (nrec = fread(buf, rsz, CHUNK, in)) > 0) {
      vjob job;
      if (is16) {
        for (k = 0; k < nrec; k++) {
          struct dprec16 r16;
          w109_dprec16_decode(buf + k * W109_DPREC16_SIZE, &r16);
          memset(&recs[k], 0, sizeof(recs[k]));
          recs[k].key = r16.key;
          recs[k].id = r16.id;
        }
      } else {
        for (k = 0; k < nrec; k++) w109_dprec_decode(buf + k * W109_DPREC_SIZE, &recs[k]);
      }
      memset(&job, 0, sizeof(job));
      job.mode = mode; job.is16 = is16; job.recs = recs; job.n = nrec; job.Q = Q; job.seed = o->seed; job.dpb = o->dpb;
      job.d = d; job.ok = ok; job.lg = lg;
      run_vjob(&job, o->threads);
      size_t nout = 0;
      for (k = 0; k < nrec; k++) {
        node = W109_ID_NODE(recs[k].id);
        if (!ok[k]) {
          bad[node]++; nbad++;
          if (nbad <= 10)
            fprintf(stderr, "dpserver109: %s: BAD record %llu of %s (id %016llx node %u epoch %u w %u j %u): dropped\n",
                    what, (unsigned long long)(idx + k), o->pos[fi], (unsigned long long)recs[k].id, node,
                    W109_ID_EPOCH(recs[k].id), W109_ID_W(recs[k].id), W109_ID_J(recs[k].id));
          continue;                               /* drop this record, keep going */
        }
        good[node]++; ngood++;
        if (out) {
          struct tblent t = w109_tblent_make(recs[k].key, lg[k]);
          w109_tblent_encode(&t, obuf + nout * W109_TBLENT_SIZE);
          nout++;
        }
      }
      if (out && nout > 0) {
        if (fwrite(obuf, W109_TBLENT_SIZE, nout, out) != nout) { perror("dpserver109: write"); rc = -1; break; }
      }
      idx += nrec;
      if (now_s() - tl >= 10.0) {
        tl = now_s();
        fprintf(stderr, "dpserver109: %s: %llu ok, %llu bad so far (in %s)\n", what, (unsigned long long)ngood,
                (unsigned long long)nbad, o->pos[fi]);
      }
    }
    if (ferror(in)) { perror(o->pos[fi]); rc = -1; }
    fclose(in);
  }
  for (node = 0; node < W109_NODEMAX; node++)
    if (good[node] || bad[node])
      fprintf(stderr, "dpserver109: %s: node %3u: %llu ok, %llu BAD%s\n", what, node,
              (unsigned long long)good[node], (unsigned long long)bad[node],
              bad[node] ? "   <-- investigate this node (GPU fault / wrong Q, seed, dpb or build)" : "");
  free(buf); free(obuf); free(recs); free(ok); free(lg);
  *tot_good = ngood; *tot_bad = nbad;
  return rc;
}

/* ---------------------------------------------------------------- convert */
/* Manifest gate for convert / verify / check: every DP file pos[first..]
 * whose manifest exists must match our parameters; a missing manifest is
 * fatal only with --require-manifest.  Returns 0 if all files may be used. */
static int check_manifests(const opts *o, int first, const w109_pt *Q, const char *what) {
  w109_manifest mf;
  int fi, bad = 0;
  w109_manifest_fill(&mf, &g_c, Q, Q ? 0 : 1, o->seed, o->dpb, 0, 0);
  for (fi = first; fi < o->npos; fi++) {
    int r = w109_manifest_check(o->pos[fi], &mf, 0, NULL);
    if (r < 0) {
      fprintf(stderr, "dpserver109: %s: *** ERROR: MANIFEST MISMATCH: %s was not produced with these "
                      "parameters / this build (details above); refusing ***\n", what, o->pos[fi]);
      bad = 1;
    } else if (r == 0) {
      if (o->require_manifest) {
        fprintf(stderr, "dpserver109: %s: ERROR: %s has no manifest and --require-manifest was given\n", what,
                o->pos[fi]);
        bad = 1;
      } else {
        fprintf(stderr, "dpserver109: %s: note: %s has no manifest (accepted; use --require-manifest to refuse)\n",
                what, o->pos[fi]);
      }
    }
  }
  return bad ? -1 : 0;
}

static int cmd_convert(const opts *o) {
  w109_pt Q;
  int haveQ = 0, rc;
  u128 d;
  FILE *out;
  char tmpout[4200];
  u64 ngood = 0, nbad = 0;

  if (o->npos < 4 || !o->out || !o->have_seed || !o->have_dpb) { usage(); return 2; }
  if (setup(o, 0, &Q, &haveQ) != 0) return 1;
  if (haveQ) {
    if (!o->dhex || !w109_parse_hex(o->dhex, &d) || d >= g_c.n || !w109_verify_d(&g_c, d, Q)) {
      fprintf(stderr, "dpserver109: convert: d*G != Q (wrong --d or Q)\n");
      return 1;
    }
  } else {
    if (o->dhex) {
      fprintf(stderr, "dpserver109: convert: --d cannot be used in table mode (Q='-')\n");
      return 2;
    }
    d = 0;
  }
  if (check_manifests(o, 3, haveQ ? &Q : NULL, "convert") != 0) return 1;
  {
    /* never write over an input: compare device + inode with an existing OUT */
    struct stat so, si;
    int fi, have_out = stat(o->out, &so) == 0;
    for (fi = 3; fi < o->npos; fi++) {
      if (stat(o->pos[fi], &si) != 0) { perror(o->pos[fi]); return 1; }
      if (have_out && si.st_dev == so.st_dev && si.st_ino == so.st_ino) {
        fprintf(stderr, "dpserver109: convert: ERROR: --out %s is the same file as the input %s; refusing\n",
                o->out, o->pos[fi]);
        return 1;
      }
    }
  }
  /* write OUT.tmp.<pid>; an existing OUT is replaced only by the final rename */
  snprintf(tmpout, sizeof(tmpout), "%s.tmp.%ld", o->out, (long)getpid());
  out = fopen(tmpout, "wb");
  if (!out) { perror(tmpout); return 1; }
  rc = process_files(o, 3, o->fast ? VJ_LOG_FAST : VJ_LOG, haveQ ? &Q : NULL, d, out, "convert", &ngood, &nbad);
  if (rc == 0 && fflush(out) != 0) { perror(tmpout); rc = -1; }
  if (rc == 0 && fsync(fileno(out)) != 0) { perror(tmpout); rc = -1; }
  if (fclose(out) != 0) { perror(tmpout); rc = -1; }
  if (rc != 0) {
    fprintf(stderr, "dpserver109: convert: I/O error; removing %s (%s was not touched)\n", tmpout, o->out);
    remove(tmpout);
    return 1;
  }
  fprintf(stderr, "dpserver109: convert: written=%llu bad=%llu out=%s (%s on %u threads)\n",
          (unsigned long long)ngood, (unsigned long long)nbad, o->out,
          o->fast ? "--fast: EC check skipped" : "every record checked", o->threads);
  if (ngood == 0) {
    fprintf(stderr, "dpserver109: convert: no valid record at all (wrong --seed / --dpb / --d / step-table build?); "
                    "removing %s\n", tmpout);
    remove(tmpout);
    return 1;
  }
  if (rename(tmpout, o->out) != 0) {
    perror(o->out);
    fprintf(stderr, "dpserver109: convert: ERROR: cannot rename %s to %s; the complete table was left in %s\n",
            tmpout, o->out, tmpout);
    return 1;
  }
  /* H1: write a table manifest beside the .tbl so a later `serve --table` can
   * verify curve/params/build up front.  A table is G-walk logs (b_w = 0, no
   * Q), so table_mode = 1 / Q = "-"; seed and step_digest pin the walk it is
   * compatible with. */
  {
    w109_manifest tm;
    w109_manifest_fill(&tm, &g_c, NULL, 1, o->seed, o->dpb, 0, 0);
    if (w109_manifest_write(o->out, &tm) != 0)
      fprintf(stderr, "dpserver109: convert: WARNING: table written but its manifest (%s.manifest) could not be "
                      "saved; `serve --table` will fall back to the integrity sample\n", o->out);
  }
  if (nbad)
    fprintf(stderr, "dpserver109: convert: WARNING: %llu bad records were dropped individually (see the per-node "
                    "counts above); the table contains only verified entries\n", (unsigned long long)nbad);
  return 0;
}

/* ----------------------------------------------------------------- verify */
static int cmd_verify(const opts *o) {
  w109_pt Q;
  int haveQ = 0;
  u64 ngood = 0, nbad = 0;
  if (o->npos < 4 || !o->have_seed || !o->have_dpb) { usage(); return 2; }
  if (setup(o, 0, &Q, &haveQ) != 0) return 1;
  if (check_manifests(o, 3, haveQ ? &Q : NULL, "verify") != 0) return 1;
  if (process_files(o, 3, VJ_REL, haveQ ? &Q : NULL, 0, NULL, "verify", &ngood, &nbad) != 0) return 1;
  printf("verify: %llu/%llu records pass the relation check (bad=%llu)\n", (unsigned long long)ngood,
         (unsigned long long)(ngood + nbad), (unsigned long long)nbad);
  if (ngood + nbad == 0) { fprintf(stderr, "dpserver109: verify: no records\n"); return 1; }
  return nbad ? 1 : 0;
}

/* ------------------------------------------------------------------ check */
static int cmd_check(const opts *o) {
  w109_pt Q;
  int haveQ = 0, fd;
  struct stat stt;
  u64 total, K, i, ok = 0, fail = 0;
  u64 rs = (u64)time(NULL) ^ ((u64)getpid() << 32) ^ 0x109C0FFEE1090004ULL;

  if (o->npos != 4 || !o->have_seed || !o->have_dpb) { usage(); return 2; }
  if (setup(o, 0, &Q, &haveQ) != 0) return 1;
  if (check_manifests(o, 3, haveQ ? &Q : NULL, "check") != 0) return 1;
  fd = open(o->pos[3], O_RDONLY);
  if (fd < 0) { perror(o->pos[3]); return 1; }
  if (fstat(fd, &stt) != 0) { perror(o->pos[3]); close(fd); return 1; }
  const int is16 = has_suffix(o->pos[3], ".dp16");
  const size_t rsz = is16 ? W109_DPREC16_SIZE : W109_DPREC_SIZE;
  total = (u64)stt.st_size / rsz;
  if (total == 0) { fprintf(stderr, "dpserver109: check: %s has no records\n", o->pos[3]); close(fd); return 1; }
  K = o->n < total ? o->n : total;
  for (i = 0; i < K; i++) {
    uint8_t buf[W109_DPREC_SIZE];
    struct dprec r;
    u64 idx = (K == total) ? i : (w109_sm64(&rs) % total);
    if (pread_full(fd, buf, rsz, idx * rsz) != (ssize_t)rsz) {
      fprintf(stderr, "dpserver109: check: cannot read record %llu\n", (unsigned long long)idx);
      fail++;
      continue;
    }
    if (is16) {
      struct dprec16 r16;
      struct dprec full;
      w109_dprec16_decode(buf, &r16);
      if (w109_replay_id(&g_c, haveQ ? &Q : NULL, o->seed, r16.id, o->dpb, r16.key, &full)) {
        ok++;
      } else {
        fail++;
        fprintf(stderr, "dpserver109: check: MISMATCH .dp16 record %llu id=%016llx key=%016llx\n",
                (unsigned long long)idx, (unsigned long long)r16.id, (unsigned long long)r16.key);
      }
      continue;
    }
    w109_dprec_decode(buf, &r);
    if (w109_check_record(&g_c, haveQ ? &Q : NULL, o->seed, o->dpb, &r)) {
      ok++;
    } else {
      u128 x = 0, y = 0, a = 0;
      int neg = 0, reached;
      u64 len = 0;
      char ha[36], hb[36];
      fail++;
      reached = w109_replay(&g_c, haveQ ? &Q : NULL, o->seed, r.id, o->dpb, &x, &y, &a, &neg, &len);
      fprintf(stderr, "dpserver109: check: MISMATCH record %llu id=%016llx (node %u w %u j %u epoch %u table %u); "
              "relation check: %s\n",
              (unsigned long long)idx, (unsigned long long)r.id, W109_ID_NODE(r.id), W109_ID_W(r.id),
              W109_ID_J(r.id), W109_ID_EPOCH(r.id), W109_ID_FLAGS(r.id) & W109_FLAG_TABLE,
              w109_check_relation(&g_c, haveQ ? &Q : NULL, o->seed, o->dpb, &r) ? "passes (walk-rule divergence)"
                                                                               : "FAILS (arithmetic / parameters)");
      fprintf(stderr, "    file:   key=%016llx a=%s s=%s\n", (unsigned long long)r.key,
              w109_hex(w109_dprec_a(&r), ha), w109_dprec_neg(&r) ? "-1" : "+1");
      if (reached)
        fprintf(stderr, "    replay: key=%016llx a=%s s=%s len=%llu\n",
                (unsigned long long)w109_key(x, o->dpb), w109_hex(a, hb), neg ? "-1" : "+1",
                (unsigned long long)len);
      else
        fprintf(stderr, "    replay: trail invalid or abandoned (no DP)\n");
    }
  }
  close(fd);
  printf("check: %llu/%llu records OK (%llu in file)\n", (unsigned long long)ok,
         (unsigned long long)K, (unsigned long long)total);
  return fail ? 1 : 0;
}

/* ------------------------------------------------------------------- main */
int main(int argc, char **argv) {
  opts o;
  setvbuf(stderr, NULL, _IOLBF, 0);
  if (argc < 2) { usage(); return 2; }
  if (parse_opts(argc, argv, 2, &o) != 0) { usage(); return 2; }
  if (!strcmp(argv[1], "plant")) return cmd_plant(&o);
  if (!strcmp(argv[1], "serve")) return cmd_serve(&o);
  if (!strcmp(argv[1], "convert")) return cmd_convert(&o);
  if (!strcmp(argv[1], "verify")) return cmd_verify(&o);
  if (!strcmp(argv[1], "check")) return cmd_check(&o);
  usage();
  return 2;
}
