/*
 * hitwatch109.c -- Q-independent preloaded RAM shard index + non-blocking
 * parallel FILTER_HIT verifier/solver for ECCp-109.
 *
 * Supports mixing:
 *   - .tbl  (24-byte flat table entries: instant 0 ms table lookup via pread)
 *   - .dp   (32-byte full DP records: instant 0 ms table lookup via pread)
 *   - .dp16 (16-byte seed-only records: fast Kaliski-CTZ replay via fastinv109.h)
 *
 * Reads commands on stdin (flushed line-by-line):
 *   TARGET <Qx_hex> <Qy_hex>
 *   HIT <online_seed_hex> <node> <key_hex> <id_hex> [a_lo_hex a_hi_s_hex]
 *   LOOKUP <key_hex>
 *   STATS
 *   QUIT
 *
 * When a_lo and a_hi_s are supplied on HIT (emitted by non---no-a rho109),
 * online trail replay is skipped completely (0 ms). Otherwise table and
 * online trails replay in parallel on recyclable worker threads so stdin
 * ingestion never blocks while solving a collision.
 */
#define _GNU_SOURCE
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <libgen.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include "walk109.h"
#include "fastinv109.h"

#define MAX_FILES 4096
#define MAX_SOLVED 64
#define MAX_INFLIGHT 64
#define HW_PATH_MAX 4200
#define HW_LINE_MAX 1024

enum { SHARD_DP16 = 0, SHARD_DP32 = 1, SHARD_TBL24 = 2 };

typedef struct {
  char path[HW_PATH_MAX];
  uint64_t seed;
  int tmode;
  int kind;       /* SHARD_DP16, SHARD_DP32, SHARD_TBL24 */
  int solved_idx; /* -1 for table_mode=1 / .tbl, >=0 for solved table_mode=0 */
} ShardInfo;

typedef struct {
  w109_pt Q;
  u128 qx, qy, d;
} SolvedEntry;

typedef struct {
  uint64_t val;
  uint16_t fidx;
} ZeroRec;

typedef struct {
  const w109_ctx *c;
  const w109_invctx *ic;
  w109_pt Q;
  int haveQ;
  uint64_t online_seed, key, online_id, tbl_val;
  uint64_t a_lo, a_hi_s;
  int have_online_a;
  uint16_t fidx;
  int slot; /* >= 0 if launched in g_workers[slot], -1 if inline */
  const char *sol_path;
} MatchJob;

typedef struct {
  const w109_ctx *c;
  const w109_invctx *ic;
  const w109_pt *Q;
  u64 seed, id, key;
  unsigned dpb;
  struct dprec rec;
  int ok;
  double secs;
} ReplayArgs;

static ShardInfo g_files[MAX_FILES];
static int g_nfiles = 0;
static SolvedEntry g_solved[MAX_SOLVED];
static int g_nsolved = 0;

static w109_ctx g_ctx;
static w109_invctx g_ic;

static uint64_t g_cap = 0;
static uint64_t g_mask = 0;
static uint64_t *g_key = NULL;
static uint64_t *g_val = NULL;  /* id for SHARD_DP16, record index for SHARD_DP32/SHARD_TBL24 */
static uint16_t *g_fidx = NULL;

static pthread_mutex_t g_zero_mu = PTHREAD_MUTEX_INITIALIZER;
static ZeroRec *g_zeros = NULL;
static size_t g_nzeros = 0;
static size_t g_zeros_cap = 0;
static uint64_t g_zero_allzero = 0;

static int g_next_file = 0;
static pthread_mutex_t g_pick_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_out_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_sol_mu = PTHREAD_MUTEX_INITIALIZER;
static uint64_t g_total_inserted = 0;
static uint64_t g_total_bytes = 0;
static int g_load_errors = 0;
static unsigned g_dpb = 25;

static int g_nsolved_cnt = 0;
static uint64_t g_nmatch_cnt = 0;

static pthread_t g_workers[MAX_INFLIGHT];
static int g_worker_used[MAX_INFLIGHT];
static int g_worker_done[MAX_INFLIGHT];
static pthread_mutex_t g_wk_mu = PTHREAD_MUTEX_INITIALIZER;

static double now_s(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static inline uint64_t mix64(uint64_t x) {
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

/* Strict unsigned integer parser (base 0 = decimal or 0x-hex, or 16).
 * Rejects empty strings, leading whitespace, '+', and '-'. */
static int parse_u64_strict(const char *s, int base, uint64_t *out) {
  if (!s || !*s) return 0;
  unsigned char ch0 = (unsigned char)s[0];
  if (isspace(ch0) || ch0 == '-' || ch0 == '+') return 0;
  if (base == 0 && ch0 == '0' && s[1] != '\0' && s[1] != 'x' && s[1] != 'X') {
    /* Reject ambiguous leading-zero octal */
    return 0;
  }
  char *end = NULL;
  errno = 0;
  unsigned long long v = strtoull(s, &end, base);
  if (errno || !end || *end != '\0') return 0;
  *out = (uint64_t)v;
  return 1;
}

static int parse_u64(const char *s, uint64_t *out) { return parse_u64_strict(s, 0, out); }
static int parse_dec_u64(const char *s, uint64_t *out) {
  if (!s || !*s) return 0;
  for (const char *p = s; *p; p++) {
    if (!isdigit((unsigned char)*p)) return 0;
  }
  if (s[0] == '0' && s[1] != '\0') return 0;
  return parse_u64_strict(s, 10, out);
}
static int parse_hex_u64(const char *s, uint64_t *out) {
  if (!s || !*s) return 0;
  /* Accepts optional 0x/0X prefix followed by strict hex digits only. */
  if (s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) s += 2;
  if (!*s) return 0;
  for (const char *p = s; *p; p++) {
    if (!isxdigit((unsigned char)*p)) return 0;
  }
  return parse_u64_strict(s, 16, out);
}

static ssize_t pread_full(int fd, void *buf, size_t len, uint64_t off) {
  size_t got = 0;
  while (got < len) {
    ssize_t r = pread(fd, (char *)buf + got, len - got, (off_t)(off + got));
    if (r < 0) { if (errno == EINTR) continue; return -1; }
    if (r == 0) break;
    got += (size_t)r;
  }
  return (ssize_t)got;
}

static int write_all(int fd, const void *buf, size_t len) {
  const uint8_t *p = (const uint8_t *)buf;
  size_t off = 0;
  while (off < len) {
    ssize_t w = write(fd, p + off, len - off);
    if (w < 0) { if (errno == EINTR) continue; return -1; }
    off += (size_t)w;
  }
  return 0;
}

static int write_solution_atomic(const char *sol_path, const char *content) {
  if (!sol_path || !*sol_path) { errno = EINVAL; return -1; }
  char tmp[HW_PATH_MAX + 64];
  char dircpy[HW_PATH_MAX];
  int n = snprintf(tmp, sizeof(tmp), "%s.tmp.%ld", sol_path, (long)getpid());
  if (n < 0 || (size_t)n >= sizeof(tmp)) { errno = ENAMETOOLONG; return -1; }
  n = snprintf(dircpy, sizeof(dircpy), "%s", sol_path);
  if (n < 0 || (size_t)n >= sizeof(dircpy)) { errno = ENAMETOOLONG; return -1; }

  pthread_mutex_lock(&g_sol_mu);
  int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) {
    int e = errno;
    pthread_mutex_unlock(&g_sol_mu);
    errno = e;
    return -1;
  }
  int rc = 0, saved_errno = 0;
  if (write_all(fd, content, strlen(content)) != 0 || fsync(fd) != 0) {
    rc = -1;
    saved_errno = errno;
  }
  if (close(fd) != 0 && rc == 0) {
    rc = -1;
    saved_errno = errno;
  }
  if (rc == 0 && rename(tmp, sol_path) != 0) {
    rc = -1;
    saved_errno = errno;
  }
  if (rc == 0) {
    char *dir = dirname(dircpy);
    int dfd = open(dir, O_RDONLY);
    if (dfd >= 0) {
      if (fsync(dfd) != 0 && errno != EINVAL && errno != EROFS) {
        fprintf(stderr, "hitwatch109: WARN fsync dir %s failed: %s\n", dir, strerror(errno));
      }
      close(dfd);
    } else {
      fprintf(stderr, "hitwatch109: WARN open dir %s for fsync failed: %s\n", dir, strerror(errno));
    }
  } else {
    (void)unlink(tmp);
    errno = saved_errno;
  }
  pthread_mutex_unlock(&g_sol_mu);
  return rc;
}

static int read_manifest(const char *dp_path, int *tmode, uint64_t *seed,
                         int *has_q, int *q_is_dash, u128 *qx, u128 *qy,
                         unsigned *dpb, uint64_t *digest) {
  char mpath[HW_PATH_MAX + 16];
  int n = snprintf(mpath, sizeof(mpath), "%s.manifest", dp_path);
  if (n < 0 || (size_t)n >= sizeof(mpath)) return -1;
  FILE *f = fopen(mpath, "r");
  if (!f) return 0;

  int have_v = 0, have_t = 0, have_s = 0, have_qx = 0, have_qy = 0;
  int have_d = 0, have_sb = 0, have_cp = 0, have_cl = 0, have_dg = 0;
  int qx_dash = 0, qy_dash = 0;
  *tmode = -1; *seed = 0; *qx = 0; *qy = 0; *dpb = 0; *digest = 0;
  char line[512];
  while (fgets(line, sizeof(line), f)) {
    char *eq = strchr(line, '=');
    if (!eq) continue;
    *eq++ = '\0';
    char *nl = strpbrk(eq, "\r\n");
    if (nl) *nl = '\0';
    uint64_t v = 0;
    if (!strcmp(line, "version")) {
      if (have_v || !parse_u64(eq, &v) || v != W109_MANIFEST_VERSION) { fclose(f); return 0; }
      have_v = 1;
    } else if (!strcmp(line, "table_mode")) {
      if (have_t) { fclose(f); return 0; }
      if (!strcmp(eq, "0")) *tmode = 0;
      else if (!strcmp(eq, "1")) *tmode = 1;
      else { fclose(f); return 0; }
      have_t = 1;
    } else if (!strcmp(line, "seed")) {
      if (have_s) { fclose(f); return 0; }
      have_s = parse_u64(eq, seed);
    } else if (!strcmp(line, "qx")) {
      if (have_qx) { fclose(f); return 0; }
      if (!strcmp(eq, "-")) { qx_dash = 1; have_qx = 1; }
      else have_qx = w109_parse_hex(eq, qx);
    } else if (!strcmp(line, "qy")) {
      if (have_qy) { fclose(f); return 0; }
      if (!strcmp(eq, "-")) { qy_dash = 1; have_qy = 1; }
      else have_qy = w109_parse_hex(eq, qy);
    } else if (!strcmp(line, "dpb")) {
      if (have_d || !parse_u64(eq, &v) || v == 0 || v > W109_DPB_MAX) { fclose(f); return 0; }
      *dpb = (unsigned)v;
      have_d = 1;
    } else if (!strcmp(line, "step_bits")) {
      if (have_sb || !parse_u64(eq, &v) || v != W109_STEP_BITS) { fclose(f); return 0; }
      have_sb = 1;
    } else if (!strcmp(line, "cyc_period")) {
      if (have_cp || !parse_u64(eq, &v) || v != W109_CYC_PERIOD) { fclose(f); return 0; }
      have_cp = 1;
    } else if (!strcmp(line, "cyc_lag")) {
      if (have_cl || !parse_u64(eq, &v) || v != W109_CYC_LAG) { fclose(f); return 0; }
      have_cl = 1;
    } else if (!strcmp(line, "step_digest")) {
      if (have_dg) { fclose(f); return 0; }
      have_dg = parse_hex_u64(eq, digest);
    }
  }
  int io_err = ferror(f);
  fclose(f);
  if (io_err) return 0;
  if (!(have_v && have_t && have_s && have_qx && have_qy && have_d &&
        have_sb && have_cp && have_cl && have_dg)) return 0;
  *q_is_dash = (qx_dash && qy_dash);
  *has_q = (!qx_dash && !qy_dash);
  if (*tmode == 1 && !*q_is_dash) return 0;
  if (*tmode == 0 && !*has_q) return 0;
  return 1;
}

static int ht_insert(uint64_t key, uint64_t val, uint16_t fidx) {
  if (key == 0) {
    pthread_mutex_lock(&g_zero_mu);
    if (g_nzeros == g_zeros_cap) {
      size_t ncap = g_zeros_cap ? g_zeros_cap * 2 : 64;
      ZeroRec *nz = (ZeroRec *)realloc(g_zeros, ncap * sizeof(*nz));
      if (!nz) {
        pthread_mutex_unlock(&g_zero_mu);
        return -1;
      }
      g_zeros = nz;
      g_zeros_cap = ncap;
    }
    g_zeros[g_nzeros].val = val;
    g_zeros[g_nzeros].fidx = fidx;
    g_nzeros++;
    pthread_mutex_unlock(&g_zero_mu);
    return 0;
  }
  uint64_t slot = mix64(key) & g_mask;
  for (uint64_t step = 0; step < g_cap; step++) {
    uint64_t cur = __atomic_load_n(&g_key[slot], __ATOMIC_RELAXED);
    if (cur == 0) {
      uint64_t expect = 0;
      if (__atomic_compare_exchange_n(&g_key[slot], &expect, key, 0,
                                      __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
        g_val[slot] = val;
        g_fidx[slot] = fidx;
        return 0;
      }
    }
    slot = (slot + 1ULL) & g_mask;
  }
  return -2; /* hash table full */
}

static size_t shard_rec_size(int kind) {
  if (kind == SHARD_DP16) return W109_DPREC16_SIZE;
  if (kind == SHARD_DP32) return W109_DPREC_SIZE;
  return W109_TBLENT_SIZE;
}

static void *loader_thread(void *arg) {
  (void)arg;
  const size_t BUFSZ = 4 * 1024 * 1024;
  uint8_t *buf = (uint8_t *)malloc(BUFSZ);
  if (!buf) {
    fprintf(stderr, "hitwatch109: ERROR malloc failed in loader_thread\n");
    __atomic_fetch_add(&g_load_errors, 1, __ATOMIC_RELAXED);
    return NULL;
  }
  for (;;) {
    int fi;
    pthread_mutex_lock(&g_pick_mu);
    fi = g_next_file++;
    pthread_mutex_unlock(&g_pick_mu);
    if (fi >= g_nfiles) break;

    ShardInfo *si = &g_files[fi];
    int fd = open(si->path, O_RDONLY);
    if (fd < 0) {
      fprintf(stderr, "hitwatch109: ERROR cannot open %s: %s\n", si->path, strerror(errno));
      __atomic_fetch_add(&g_load_errors, 1, __ATOMIC_RELAXED);
      continue;
    }
#ifdef POSIX_FADV_SEQUENTIAL
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
    size_t rsz = shard_rec_size(si->kind);
    size_t max_bytes = (BUFSZ / rsz) * rsz;
    uint64_t nrec = 0, nbytes = 0;
    uint8_t carry[32];
    size_t clen = 0;
    int ferr = 0;
    for (;;) {
      ssize_t got = read(fd, buf + clen, max_bytes - clen);
      if (got < 0) {
        if (errno == EINTR) continue;
        fprintf(stderr, "hitwatch109: ERROR read %s: %s\n", si->path, strerror(errno));
        ferr = 1;
        break;
      }
      if (got == 0) break;
      size_t total = clen + (size_t)got;
      size_t full = (total / rsz) * rsz;
      for (size_t off = 0; off < full; off += rsz) {
        uint64_t key = w109_get64(buf + off);
        uint64_t val = (si->kind == SHARD_DP16) ? w109_get64(buf + off + 8) : nrec;
        if (key == 0) {
          uint8_t allz = 0;
          for (size_t b = 0; b < rsz; b++) allz |= buf[off + b];
          if (allz == 0) __atomic_fetch_add(&g_zero_allzero, 1, __ATOMIC_RELAXED);
        }
        int irc = ht_insert(key, val, (uint16_t)fi);
        if (irc != 0) {
          fprintf(stderr, "hitwatch109: ERROR ht_insert failed (%d) on %s\n", irc, si->path);
          ferr = 1;
          break;
        }
        nrec++;
      }
      if (ferr) break;
      nbytes += (uint64_t)got;
      clen = total - full;
      if (clen) {
        memcpy(carry, buf + full, clen);
        memcpy(buf, carry, clen);
      }
    }
    close(fd);
    if (!ferr && clen != 0) {
      fprintf(stderr, "hitwatch109: ERROR truncated trailing %zu byte(s) in %s\n", clen, si->path);
      ferr = 1;
    }
    if (ferr) {
      __atomic_fetch_add(&g_load_errors, 1, __ATOMIC_RELAXED);
      continue;
    }
    __atomic_fetch_add(&g_total_inserted, nrec, __ATOMIC_RELAXED);
    __atomic_fetch_add(&g_total_bytes, nbytes, __ATOMIC_RELAXED);
  }
  free(buf);
  return NULL;
}

static int parse_solved(const w109_ctx *c, const char *spec, SolvedEntry *se) {
  const char *c1 = strchr(spec, ':');
  const char *c2 = c1 ? strchr(c1 + 1, ':') : NULL;
  if (!c1 || !c2 || strchr(c2 + 1, ':')) return 0;
  char sx[64], sy[64];
  size_t lx = (size_t)(c1 - spec), ly = (size_t)(c2 - (c1 + 1));
  if (lx == 0 || lx >= sizeof(sx) || ly == 0 || ly >= sizeof(sy)) return 0;
  memcpy(sx, spec, lx); sx[lx] = '\0';
  memcpy(sy, c1 + 1, ly); sy[ly] = '\0';
  if (!w109_parse_hex(sx, &se->qx) || !w109_parse_hex(sy, &se->qy) ||
      !w109_parse_hex(c2 + 1, &se->d)) return 0;
  if (!w109_point_from_hex(c, sx, sy, &se->Q)) return 0;
  return w109_verify_d(c, se->d, se->Q);
}

static int has_suffix(const char *s, const char *suf) {
  size_t ls = strlen(s), lf = strlen(suf);
  return ls >= lf && strcmp(s + ls - lf, suf) == 0;
}

static int cmp_shard(const void *a, const void *b) {
  return strcmp(((const ShardInfo *)a)->path, ((const ShardInfo *)b)->path);
}

static void *huge_alloc(size_t bytes) {
  void *p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED) { perror("mmap"); exit(1); }
  return p;
}

static void *replay_thread_fn(void *arg) {
  ReplayArgs *ra = (ReplayArgs *)arg;
  double t0 = now_s();
  ra->ok = w109_replay_id_fast(ra->c, ra->ic, ra->Q, ra->seed, ra->id, ra->dpb, ra->key, &ra->rec);
  ra->secs = now_s() - t0;
  return NULL;
}

static void finish_worker_slot(int slot) {
  if (slot >= 0) {
    pthread_mutex_lock(&g_wk_mu);
    __atomic_store_n(&g_worker_done[slot], 1, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&g_wk_mu);
  }
}

static void *match_worker_fn(void *arg) {
  MatchJob *mj = (MatchJob *)arg;
  ShardInfo *si = &g_files[mj->fidx];
  char hex_d[40], hex_L[40];
  double t0 = now_s();
  int slot = mj->slot;

  pthread_mutex_lock(&g_out_mu);
  printf("REAL_MATCH key=%016llx online_seed=0x%llx online_id=%016llx shard=%s kind=%d tmode=%d tbl_seed=0x%llx tbl_val=%016llx fast_online=%d\n",
         (unsigned long long)mj->key, (unsigned long long)mj->online_seed, (unsigned long long)mj->online_id,
         si->path, si->kind, si->tmode, (unsigned long long)si->seed, (unsigned long long)mj->tbl_val,
         mj->have_online_a);
  fflush(stdout);
  pthread_mutex_unlock(&g_out_mu);

  int have_L = 0, have_or = 0;
  u128 L = 0;
  struct dprec or_rec;
  memset(&or_rec, 0, sizeof(or_rec));
  ReplayArgs rt, ro;
  memset(&rt, 0, sizeof(rt));
  memset(&ro, 0, sizeof(ro));
  int spawn_tbl = 0, spawn_onl = 0;
  uint64_t tbl_id_report = mj->tbl_val;

  /* Fast 0 ms paths for table side (.tbl24 and .dp32) using short-lived FD (EMFILE-safe). */
  if (si->kind == SHARD_TBL24) {
    uint8_t buf[W109_TBLENT_SIZE];
    int fd = open(si->path, O_RDONLY);
    if (fd >= 0) {
      ssize_t got = pread_full(fd, buf, sizeof(buf), mj->tbl_val * W109_TBLENT_SIZE);
      close(fd);
      if (got == (ssize_t)sizeof(buf)) {
        struct tblent te;
        w109_tblent_decode(buf, &te);
        u128 lcand = w109_tblent_log(&te);
        if (te.key == mj->key && lcand < mj->c->n) {
          L = lcand;
          have_L = 1;
        }
      }
    }
    if (!have_L) {
      pthread_mutex_lock(&g_out_mu);
      printf("WARN key=%016llx online_id=%016llx table pread/validation failed for %s rec=%llu\n",
             (unsigned long long)mj->key, (unsigned long long)mj->online_id,
             si->path, (unsigned long long)mj->tbl_val);
      fflush(stdout);
      pthread_mutex_unlock(&g_out_mu);
      free(mj);
      finish_worker_slot(slot);
      return NULL;
    }
  } else if (si->kind == SHARD_DP32) {
    uint8_t buf[W109_DPREC_SIZE];
    int fd = open(si->path, O_RDONLY);
    if (fd >= 0) {
      ssize_t got = pread_full(fd, buf, sizeof(buf), mj->tbl_val * W109_DPREC_SIZE);
      close(fd);
      if (got == (ssize_t)sizeof(buf)) {
        struct dprec tr;
        w109_dprec_decode(buf, &tr);
        if (tr.key == mj->key && w109_dprec_a(&tr) < mj->c->n) {
          u128 d_known = (si->tmode == 1) ? (u128)0 : g_solved[si->solved_idx].d;
          L = w109_record_log(mj->c, si->seed, &tr, d_known);
          tbl_id_report = tr.id;
          have_L = 1;
        }
      }
    }
    if (!have_L) {
      pthread_mutex_lock(&g_out_mu);
      printf("WARN key=%016llx online_id=%016llx table dp32 pread/validation failed for %s rec=%llu\n",
             (unsigned long long)mj->key, (unsigned long long)mj->online_id,
             si->path, (unsigned long long)mj->tbl_val);
      fflush(stdout);
      pthread_mutex_unlock(&g_out_mu);
      free(mj);
      finish_worker_slot(slot);
      return NULL;
    }
  } else {
    rt.c = mj->c;
    rt.ic = mj->ic;
    rt.Q = (si->tmode == 1) ? NULL : &g_solved[si->solved_idx].Q;
    rt.seed = si->seed;
    rt.id = mj->tbl_val;
    rt.key = mj->key;
    rt.dpb = g_dpb;
    spawn_tbl = 1;
  }

  /* Fast 0 ms path for online side when valid a_lo/a_hi_s came with FILTER_HIT. */
  if (mj->haveQ) {
    if (mj->have_online_a) {
      or_rec.key = mj->key;
      or_rec.id = mj->online_id;
      or_rec.a_lo = mj->a_lo;
      or_rec.a_hi_s = mj->a_hi_s;
      if (w109_dprec_a(&or_rec) < mj->c->n) {
        have_or = 1;
      } else {
        pthread_mutex_lock(&g_out_mu);
        printf("WARN key=%016llx online_id=%016llx invalid a>=n on HIT; falling back to replay\n",
               (unsigned long long)mj->key, (unsigned long long)mj->online_id);
        fflush(stdout);
        pthread_mutex_unlock(&g_out_mu);
      }
    }
    if (!have_or) {
      ro.c = mj->c;
      ro.ic = mj->ic;
      ro.Q = &mj->Q;
      ro.seed = mj->online_seed;
      ro.id = mj->online_id;
      ro.key = mj->key;
      ro.dpb = g_dpb;
      spawn_onl = 1;
    }
  }

  /* Run needed replays in parallel, safely falling back inline if pthread_create fails. */
  if (spawn_tbl && spawn_onl) {
    pthread_t th_tbl, th_onl;
    int tbl_th = (pthread_create(&th_tbl, NULL, replay_thread_fn, &rt) == 0);
    int onl_th = (pthread_create(&th_onl, NULL, replay_thread_fn, &ro) == 0);
    if (!tbl_th) replay_thread_fn(&rt);
    if (!onl_th) replay_thread_fn(&ro);
    if (tbl_th) pthread_join(th_tbl, NULL);
    if (onl_th) pthread_join(th_onl, NULL);
  } else if (spawn_tbl) {
    replay_thread_fn(&rt);
  } else if (spawn_onl) {
    replay_thread_fn(&ro);
  }

  if (spawn_tbl) {
    if (!rt.ok) {
      pthread_mutex_lock(&g_out_mu);
      printf("WARN key=%016llx online_id=%016llx table replay failed for %s id=%016llx (%.2fs)\n",
             (unsigned long long)mj->key, (unsigned long long)mj->online_id,
             si->path, (unsigned long long)mj->tbl_val, rt.secs);
      fflush(stdout);
      pthread_mutex_unlock(&g_out_mu);
      free(mj);
      finish_worker_slot(slot);
      return NULL;
    }
    u128 d_known = (si->tmode == 1) ? (u128)0 : g_solved[si->solved_idx].d;
    L = w109_record_log(mj->c, si->seed, &rt.rec, d_known);
    have_L = 1;
  }

  if (have_L) {
    pthread_mutex_lock(&g_out_mu);
    printf("TABLE_LOG key=%016llx online_id=%016llx L=0x%s (tbl_s=%.2fs)\n",
           (unsigned long long)mj->key, (unsigned long long)mj->online_id,
           w109_hex(L, hex_L), spawn_tbl ? rt.secs : 0.0);
    fflush(stdout);
    pthread_mutex_unlock(&g_out_mu);
  }

  if (!mj->haveQ) {
    pthread_mutex_lock(&g_out_mu);
    printf("NO_TARGET_SET key=%016llx online_id=%016llx\n",
           (unsigned long long)mj->key, (unsigned long long)mj->online_id);
    fflush(stdout);
    pthread_mutex_unlock(&g_out_mu);
    free(mj);
    finish_worker_slot(slot);
    return NULL;
  }

  if (spawn_onl) {
    if (!ro.ok) {
      pthread_mutex_lock(&g_out_mu);
      printf("WARN key=%016llx online_id=%016llx online replay failed for seed=0x%llx (%.2fs)\n",
             (unsigned long long)mj->key, (unsigned long long)mj->online_id,
             (unsigned long long)mj->online_seed, ro.secs);
      fflush(stdout);
      pthread_mutex_unlock(&g_out_mu);
      free(mj);
      finish_worker_slot(slot);
      return NULL;
    }
    or_rec = ro.rec;
    have_or = 1;
  }

  if (!have_or) {
    free(mj);
    finish_worker_slot(slot);
    return NULL;
  }

  u128 d_out = 0;
  struct tblent te;
  te.key = mj->key;
  te.log_lo = (uint64_t)L;
  te.log_hi = (uint64_t)(L >> 64);
  int rc = w109_solve_record_table(mj->c, &mj->Q, mj->online_seed, &or_rec, &te, &d_out);
  double tot_s = now_s() - t0;
  if (rc == W109_SOLVE_OK) {
    w109_hex(d_out, hex_d);
    /* Persist solution.txt atomically BEFORE writing stdout (safe even if pipe closes). */
    int sol_err = 0, sol_errno = 0;
    if (mj->sol_path) {
      char sbuf[HW_PATH_MAX + 512];
      const char *tlabel = (si->kind == SHARD_TBL24) ? "tbl_rec" : "tbl_id";
      int sn = snprintf(sbuf, sizeof(sbuf),
                        "d=0x%s\nkey=%016llx\nshard=%s\ntbl_seed=0x%llx\n%s=%016llx\nonline_seed=0x%llx\nonline_id=%016llx\nsolve_s=%.3f\n",
                        hex_d, (unsigned long long)mj->key, si->path,
                        (unsigned long long)si->seed, tlabel, (unsigned long long)tbl_id_report,
                        (unsigned long long)mj->online_seed, (unsigned long long)mj->online_id, tot_s);
      if (sn < 0 || (size_t)sn >= sizeof(sbuf)) {
        sol_err = 1;
        sol_errno = ENAMETOOLONG;
      } else if (write_solution_atomic(mj->sol_path, sbuf) != 0) {
        sol_err = 1;
        sol_errno = errno;
      }
    }
    pthread_mutex_lock(&g_out_mu);
    __atomic_fetch_add(&g_nsolved_cnt, 1, __ATOMIC_RELAXED);
    if (sol_err) {
      fprintf(stderr, "hitwatch109: ERROR failed to persist %s: %s\n", mj->sol_path, strerror(sol_errno));
    }
    printf("SOLVED d=0x%s verified=1 key=%016llx shard=%s online_seed=0x%llx online_id=%016llx solve_s=%.3f sol_saved=%d\n",
           hex_d, (unsigned long long)mj->key, si->path,
           (unsigned long long)mj->online_seed, (unsigned long long)mj->online_id, tot_s, !sol_err);
    fflush(stdout);
    pthread_mutex_unlock(&g_out_mu);
  } else {
    pthread_mutex_lock(&g_out_mu);
    printf("SOLVE_RC=%d (key=%016llx online_id=%016llx solve_s=%.3f)\n",
           rc, (unsigned long long)mj->key, (unsigned long long)mj->online_id, tot_s);
    fflush(stdout);
    pthread_mutex_unlock(&g_out_mu);
  }
  free(mj);
  finish_worker_slot(slot);
  return NULL;
}

static void reap_done_workers_locked(void) {
  for (int i = 0; i < MAX_INFLIGHT; i++) {
    if (g_worker_used[i] && __atomic_load_n(&g_worker_done[i], __ATOMIC_ACQUIRE)) {
      pthread_t th = g_workers[i];
      g_worker_used[i] = 0;
      g_worker_done[i] = 0;
      pthread_mutex_unlock(&g_wk_mu);
      pthread_join(th, NULL);
      pthread_mutex_lock(&g_wk_mu);
    }
  }
}

static void dispatch_match(const w109_pt *Q, int haveQ, uint64_t online_seed,
                           uint64_t key, uint64_t online_id, uint64_t a_lo,
                           uint64_t a_hi_s, int have_online_a, uint64_t tbl_val,
                           uint16_t fidx, const char *sol_path) {
  MatchJob *mj = (MatchJob *)calloc(1, sizeof(*mj));
  if (!mj) {
    fprintf(stderr, "hitwatch109: ERROR calloc failed dispatching match key=%016llx\n",
            (unsigned long long)key);
    return;
  }
  mj->c = &g_ctx;
  mj->ic = &g_ic;
  mj->Q = *Q;
  mj->haveQ = haveQ;
  mj->online_seed = online_seed;
  mj->key = key;
  mj->online_id = online_id;
  mj->a_lo = a_lo;
  mj->a_hi_s = a_hi_s;
  mj->have_online_a = have_online_a;
  mj->tbl_val = tbl_val;
  mj->fidx = fidx;
  mj->slot = -1;
  mj->sol_path = sol_path;

  pthread_mutex_lock(&g_wk_mu);
  reap_done_workers_locked();
  int slot = -1;
  for (int i = 0; i < MAX_INFLIGHT; i++) {
    if (!g_worker_used[i]) { slot = i; break; }
  }
  if (slot < 0) {
    pthread_mutex_unlock(&g_wk_mu);
    match_worker_fn(mj);
    return;
  }
  g_worker_used[slot] = 1;
  g_worker_done[slot] = 0;
  mj->slot = slot;
  if (pthread_create(&g_workers[slot], NULL, match_worker_fn, mj) != 0) {
    g_worker_used[slot] = 0;
    g_worker_done[slot] = 0;
    mj->slot = -1;
    pthread_mutex_unlock(&g_wk_mu);
    match_worker_fn(mj);
    return;
  }
  pthread_mutex_unlock(&g_wk_mu);
}

static void join_all_workers(void) {
  for (int i = 0; i < MAX_INFLIGHT; i++) {
    pthread_mutex_lock(&g_wk_mu);
    if (!g_worker_used[i]) {
      pthread_mutex_unlock(&g_wk_mu);
      continue;
    }
    pthread_t th = g_workers[i];
    g_worker_used[i] = 0;
    g_worker_done[i] = 0;
    pthread_mutex_unlock(&g_wk_mu);
    pthread_join(th, NULL);
  }
}

static void check_key(const w109_pt *Q, int haveQ, uint64_t online_seed,
                      uint64_t key, uint64_t online_id, uint64_t a_lo,
                      uint64_t a_hi_s, int have_online_a, int solve,
                      const char *sol_path) {
  if (key == 0) {
    for (size_t i = 0; i < g_nzeros; i++) {
      __atomic_fetch_add(&g_nmatch_cnt, 1, __ATOMIC_RELAXED);
      if (solve) {
        dispatch_match(Q, haveQ, online_seed, 0, online_id, a_lo, a_hi_s,
                       have_online_a, g_zeros[i].val, g_zeros[i].fidx, sol_path);
      } else {
        ShardInfo *si = &g_files[g_zeros[i].fidx];
        pthread_mutex_lock(&g_out_mu);
        printf("FOUND key=%016llx shard=%s kind=%d tmode=%d seed=0x%llx val=%016llx\n",
               0ULL, si->path, si->kind, si->tmode, (unsigned long long)si->seed,
               (unsigned long long)g_zeros[i].val);
        fflush(stdout);
        pthread_mutex_unlock(&g_out_mu);
      }
    }
    return;
  }
  uint64_t slot = mix64(key) & g_mask;
  for (uint64_t step = 0; step < g_cap; step++) {
    uint64_t k = g_key[slot];
    if (k == 0) break;
    if (k == key) {
      __atomic_fetch_add(&g_nmatch_cnt, 1, __ATOMIC_RELAXED);
      if (solve) {
        dispatch_match(Q, haveQ, online_seed, key, online_id, a_lo, a_hi_s,
                       have_online_a, g_val[slot], g_fidx[slot], sol_path);
      } else {
        ShardInfo *si = &g_files[g_fidx[slot]];
        pthread_mutex_lock(&g_out_mu);
        printf("FOUND key=%016llx shard=%s kind=%d tmode=%d seed=0x%llx val=%016llx\n",
               (unsigned long long)key, si->path, si->kind, si->tmode,
               (unsigned long long)si->seed, (unsigned long long)g_val[slot]);
        fflush(stdout);
        pthread_mutex_unlock(&g_out_mu);
      }
    }
    slot = (slot + 1ULL) & g_mask;
  }
}

int main(int argc, char **argv) {
  signal(SIGPIPE, SIG_IGN);
  if (argc < 3) {
    fprintf(stderr, "usage: hitwatch109 <params> <shards_dir> [--dpb 25] [--cap-log2 33] [--threads 32] [--solved QX:QY:D] [--out solution.txt]\n");
    return 2;
  }
  const char *params = argv[1];
  const char *dir = argv[2];
  unsigned cap_log2 = 33, threads = 32;
  const char *sol_path = "/root/online/solution.txt";
  const char *solved_specs[MAX_SOLVED];
  int n_ss = 0;
  for (int i = 3; i < argc; i++) {
    uint64_t v = 0;
    if (!strcmp(argv[i], "--dpb") && i + 1 < argc) {
      if (!parse_u64(argv[++i], &v) || v == 0 || v > W109_DPB_MAX) {
        fprintf(stderr, "hitwatch109: bad --dpb (expected 1..%u)\n", W109_DPB_MAX);
        return 2;
      }
      g_dpb = (unsigned)v;
    } else if (!strcmp(argv[i], "--cap-log2") && i + 1 < argc) {
      if (!parse_u64(argv[++i], &v) || v < 16 || v > 34) {
        fprintf(stderr, "hitwatch109: bad --cap-log2 (expected 16..34)\n");
        return 2;
      }
      cap_log2 = (unsigned)v;
    } else if (!strcmp(argv[i], "--threads") && i + 1 < argc) {
      if (!parse_u64(argv[++i], &v) || v < 1 || v > 128) {
        fprintf(stderr, "hitwatch109: bad --threads (expected 1..128)\n");
        return 2;
      }
      threads = (unsigned)v;
    } else if (!strcmp(argv[i], "--out") && i + 1 < argc) {
      sol_path = argv[++i];
      if (!*sol_path) {
        fprintf(stderr, "hitwatch109: bad --out (empty path)\n");
        return 2;
      }
    } else if (!strcmp(argv[i], "--solved") && i + 1 < argc) {
      if (n_ss >= MAX_SOLVED) {
        fprintf(stderr, "hitwatch109: too many --solved entries (max %d)\n", MAX_SOLVED);
        return 2;
      }
      solved_specs[n_ss++] = argv[++i];
    } else {
      fprintf(stderr, "hitwatch109: unknown or incomplete arg: %s\n", argv[i]);
      return 2;
    }
  }

  if (w109_load_params(params, &g_ctx) != 0) return 1;
  w109_invctx_init(&g_ic, &g_ctx);
  w109_manifest mf_ref;
  w109_manifest_fill(&mf_ref, &g_ctx, NULL, 1, 0x1097ab1eULL, g_dpb, 0, 0);
  uint64_t want_digest = 0;
  if (!parse_hex_u64(mf_ref.val[W109_MF_DIGEST], &want_digest)) return 1;

  for (int i = 0; i < n_ss; i++) {
    if (!parse_solved(&g_ctx, solved_specs[i], &g_solved[g_nsolved])) {
      fprintf(stderr, "hitwatch109: ERROR bad/unverified --solved %s\n", solved_specs[i]);
      return 1;
    }
    g_nsolved++;
  }
  fprintf(stderr, "hitwatch109: digest=%016llx dpb=%u cap=2^%u (%.1f GiB) verified_solved=%d (kaliski-ctz+parallel)\n",
          (unsigned long long)want_digest, g_dpb, cap_log2,
          (double)(1ULL << cap_log2) * 18.0 / (1024.0 * 1024.0 * 1024.0), g_nsolved);

  DIR *dp = opendir(dir);
  if (!dp) { perror(dir); return 1; }
  int nt1 = 0, nt0 = 0, ntbl = 0, nskip = 0;
  uint64_t est_recs = 0;
  struct dirent *de;
  while ((de = readdir(dp)) != NULL) {
    int kind = -1;
    if (has_suffix(de->d_name, ".dp16")) kind = SHARD_DP16;
    else if (has_suffix(de->d_name, ".dp")) kind = SHARD_DP32;
    else if (has_suffix(de->d_name, ".tbl")) kind = SHARD_TBL24;
    if (kind < 0) continue;
    char full[HW_PATH_MAX];
    int pn = snprintf(full, sizeof(full), "%s/%s", dir, de->d_name);
    if (pn < 0 || (size_t)pn >= sizeof(full)) {
      fprintf(stderr, "hitwatch109: ERROR path too long: %s/%s\n", dir, de->d_name);
      closedir(dp);
      return 1;
    }
    struct stat st;
    if (stat(full, &st) != 0) {
      fprintf(stderr, "hitwatch109: WARN cannot stat %s: %s\n", full, strerror(errno));
      nskip++;
      continue;
    }
    if (!S_ISREG(st.st_mode)) {
      nskip++;
      continue;
    }
    int tm = -1, has_q = 0, q_is_dash = 0;
    uint64_t sd = 0, dg = 0;
    unsigned fdpb = 0;
    u128 qx = 0, qy = 0;
    int mrc = read_manifest(full, &tm, &sd, &has_q, &q_is_dash, &qx, &qy, &fdpb, &dg);
    if (mrc < 0) {
      fprintf(stderr, "hitwatch109: ERROR manifest path too long for %s\n", full);
      closedir(dp);
      return 1;
    }
    if (mrc == 0 || fdpb != g_dpb || dg != want_digest) { nskip++; continue; }
    int sidx = -1;
    if (kind == SHARD_TBL24) {
      if (tm != 1) { nskip++; continue; }
      ntbl++;
    } else if (tm == 1) {
      nt1++;
    } else if (tm == 0 && has_q) {
      for (int k = 0; k < g_nsolved; k++) {
        if (g_solved[k].qx == qx && g_solved[k].qy == qy) { sidx = k; break; }
      }
      if (sidx < 0) { nskip++; continue; }
      nt0++;
    } else {
      nskip++;
      continue;
    }
    if (g_nfiles >= MAX_FILES) {
      fprintf(stderr, "hitwatch109: ERROR too many matching shards (max %d)\n", MAX_FILES);
      closedir(dp);
      return 1;
    }
    size_t rsz = shard_rec_size(kind);
    if ((uint64_t)st.st_size % rsz != 0) {
      fprintf(stderr, "hitwatch109: ERROR truncated shard %s (size=%lld not multiple of %zu)\n",
              full, (long long)st.st_size, rsz);
      closedir(dp);
      return 1;
    }
    est_recs += (uint64_t)st.st_size / rsz;
    ShardInfo *si = &g_files[g_nfiles++];
    memcpy(si->path, full, (size_t)pn + 1);
    si->seed = sd;
    si->tmode = tm;
    si->kind = kind;
    si->solved_idx = sidx;
  }
  closedir(dp);
  qsort(g_files, (size_t)g_nfiles, sizeof(ShardInfo), cmp_shard);

  g_cap = 1ULL << cap_log2;
  g_mask = g_cap - 1ULL;
  uint64_t max_safe = (g_cap / 10ULL) * 9ULL;
  if (est_recs > max_safe) {
    fprintf(stderr, "hitwatch109: ERROR %llu records exceed 90%% load limit (%llu) for --cap-log2 %u\n",
            (unsigned long long)est_recs, (unsigned long long)max_safe, cap_log2);
    return 1;
  }

  fprintf(stderr, "hitwatch109: loading %d shards (%llu recs, tbl=%d t1=%d t0_solved=%d skipped=%d) on %u threads...\n",
          g_nfiles, (unsigned long long)est_recs, ntbl, nt1, nt0, nskip, threads);

  double t0 = now_s();
  g_key = (uint64_t *)huge_alloc(g_cap * sizeof(uint64_t));
  g_val = (uint64_t *)huge_alloc(g_cap * sizeof(uint64_t));
  g_fidx = (uint16_t *)huge_alloc(g_cap * sizeof(uint16_t));

  pthread_t *th = (pthread_t *)malloc(threads * sizeof(pthread_t));
  if (!th) { perror("malloc"); return 1; }
  unsigned spawned = 0;
  for (unsigned i = 0; i < threads; i++) {
    if (pthread_create(&th[spawned], NULL, loader_thread, NULL) == 0) {
      spawned++;
    } else {
      fprintf(stderr, "hitwatch109: WARN pthread_create failed for loader %u\n", i);
      break;
    }
  }
  if (spawned == 0) loader_thread(NULL);
  for (unsigned i = 0; i < spawned; i++) pthread_join(th[i], NULL);
  free(th);
  double dt = now_s() - t0;

  if (__atomic_load_n(&g_load_errors, __ATOMIC_RELAXED) != 0) {
    fprintf(stderr, "hitwatch109: ERROR %d shard load error(s); aborting\n", g_load_errors);
    free(g_zeros);
    return 1;
  }
  if (g_zero_allzero > 0) {
    fprintf(stderr, "hitwatch109: WARN saw %llu all-zero record(s) (possible zero-padded tail)\n",
            (unsigned long long)g_zero_allzero);
  }

  printf("TABLE_READY n_keys=%llu n_files=%d bytes=%llu secs=%.2f load=%.2f%%\n",
         (unsigned long long)g_total_inserted, g_nfiles,
         (unsigned long long)g_total_bytes, dt,
         100.0 * (double)g_total_inserted / (double)g_cap);
  fflush(stdout);

  w109_pt Q;
  memset(&Q, 0, sizeof(Q));
  int haveQ = 0;
  uint64_t nhits = 0;
  char line[HW_LINE_MAX];
  while (fgets(line, sizeof(line), stdin)) {
    size_t len = strlen(line);
    if (len == sizeof(line) - 1 && line[len - 1] != '\n') {
      /* Discard remainder of overlong line instead of splitting into spurious commands. */
      int ch;
      while ((ch = fgetc(stdin)) != '\n' && ch != EOF) {}
      pthread_mutex_lock(&g_out_mu);
      printf("CMD_ERR overlong_line\n");
      fflush(stdout);
      pthread_mutex_unlock(&g_out_mu);
      continue;
    }
    char cmd[32];
    if (sscanf(line, "%31s", cmd) != 1) continue;
    if (!strcmp(cmd, "QUIT")) break;
    if (!strcmp(cmd, "STATS")) {
      pthread_mutex_lock(&g_out_mu);
      printf("STATS hits=%llu matches=%llu solved=%d haveQ=%d\n",
             (unsigned long long)nhits,
             (unsigned long long)__atomic_load_n(&g_nmatch_cnt, __ATOMIC_RELAXED),
             __atomic_load_n(&g_nsolved_cnt, __ATOMIC_RELAXED), haveQ);
      fflush(stdout);
      pthread_mutex_unlock(&g_out_mu);
    } else if (!strcmp(cmd, "TARGET")) {
      char sx[80], sy[80], extra[8];
      pthread_mutex_lock(&g_out_mu);
      if (sscanf(line, "%*s %79s %79s %7s", sx, sy, extra) == 2 &&
          w109_point_from_hex(&g_ctx, sx, sy, &Q)) {
        haveQ = 1;
        printf("TARGET_OK qx=%s qy=%s\n", sx, sy);
      } else {
        printf("TARGET_ERR\n");
      }
      fflush(stdout);
      pthread_mutex_unlock(&g_out_mu);
    } else if (!strcmp(cmd, "LOOKUP")) {
      char sk[40], extra[8];
      uint64_t key = 0;
      if (sscanf(line, "%*s %39s %7s", sk, extra) == 1 && parse_hex_u64(sk, &key)) {
        uint64_t m0 = __atomic_load_n(&g_nmatch_cnt, __ATOMIC_RELAXED);
        check_key(&Q, haveQ, 0, key, 0, 0, 0, 0, 0, sol_path);
        if (__atomic_load_n(&g_nmatch_cnt, __ATOMIC_RELAXED) == m0) {
          pthread_mutex_lock(&g_out_mu);
          printf("NOT_FOUND key=%016llx\n", (unsigned long long)key);
          fflush(stdout);
          pthread_mutex_unlock(&g_out_mu);
        }
      } else {
        pthread_mutex_lock(&g_out_mu);
        printf("CMD_ERR bad_lookup\n");
        fflush(stdout);
        pthread_mutex_unlock(&g_out_mu);
      }
    } else if (!strcmp(cmd, "HIT")) {
      char sseed[40], snode[24], sk[40], sid[40], salo[40], sahi[40], extra[8];
      uint64_t os = 0, node64 = 0, key = 0, oid = 0, a_lo = 0, a_hi_s = 0;
      int nf = sscanf(line, "%*s %39s %23s %39s %39s %39s %39s %7s",
                      sseed, snode, sk, sid, salo, sahi, extra);
      int ok = ((nf == 4 || nf == 6) &&
                parse_hex_u64(sseed, &os) &&
                parse_dec_u64(snode, &node64) && node64 < W109_NODEMAX &&
                parse_hex_u64(sk, &key) &&
                parse_hex_u64(sid, &oid));
      int have_a = 0;
      if (ok && nf == 6) {
        if (parse_hex_u64(salo, &a_lo) && parse_hex_u64(sahi, &a_hi_s)) {
          have_a = 1;
        } else {
          ok = 0;
        }
      }
      if (!ok) {
        pthread_mutex_lock(&g_out_mu);
        printf("CMD_ERR bad_hit\n");
        fflush(stdout);
        pthread_mutex_unlock(&g_out_mu);
        continue;
      }
      if (W109_ID_NODE(oid) != (uint32_t)node64) {
        pthread_mutex_lock(&g_out_mu);
        printf("WARN node_mismatch arg=%llu id_node=%u key=%016llx\n",
               (unsigned long long)node64, W109_ID_NODE(oid), (unsigned long long)key);
        fflush(stdout);
        pthread_mutex_unlock(&g_out_mu);
      }
      nhits++;
      check_key(&Q, haveQ, os, key, oid, a_lo, a_hi_s, have_a, 1, sol_path);
      if ((nhits % 1000ULL) == 0ULL) {
        pthread_mutex_lock(&g_out_mu);
        printf("STATS hits=%llu matches=%llu solved=%d\n",
               (unsigned long long)nhits,
               (unsigned long long)__atomic_load_n(&g_nmatch_cnt, __ATOMIC_RELAXED),
               __atomic_load_n(&g_nsolved_cnt, __ATOMIC_RELAXED));
        fflush(stdout);
        pthread_mutex_unlock(&g_out_mu);
      }
    } else {
      pthread_mutex_lock(&g_out_mu);
      printf("CMD_ERR unknown_cmd\n");
      fflush(stdout);
      pthread_mutex_unlock(&g_out_mu);
    }
  }
  join_all_workers();
  free(g_zeros);
  return 0;
}
