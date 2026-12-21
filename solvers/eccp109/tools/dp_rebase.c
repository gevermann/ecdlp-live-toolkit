/*
 * Lossless Distinguished-Point (DP) Rebaser for eccp-109 / ecdlp-96 shards.
 *
 * Because (x & ((1ULL << dpb_new) - 1ULL)) == 0 is a strict subset of
 * (x & ((1ULL << dpb_old) - 1ULL)) == 0 for dpb_new > dpb_old, rebasing
 * existing .dp (32B records) or .dp16 (16B records) shards preserves 100%
 * of surviving trails with zero wasted GPU hours.
 *
 * Build:
 *   cc -O3 -Wall -Wextra solvers/eccp109/tools/dp_rebase.c -o dp_rebase
 *
 * Usage:
 *   dp_rebase <in.dp|in.dp16> <out.dp|out.dp16> <dpb_old> <dpb_new>
 *   dp_rebase --selftest
 */
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int has_suffix(const char *s, const char *suf) {
  size_t ls = strlen(s), lf = strlen(suf);
  return ls >= lf && strcmp(s + ls - lf, suf) == 0;
}

static uint64_t dp_mask(uint32_t dpb) {
  return (dpb >= 64u) ? ~0ULL : ((1ULL << dpb) - 1ULL);
}

static int parse_u32_strict(const char *s, int allow_newline, uint32_t *out) {
  if (!s || *s == '\0' || *s == '-' || *s == '+') return 0;
  char *end = NULL;
  errno = 0;
  unsigned long v = strtoul(s, &end, 10);
  if (errno != 0 || end == s || v > 0xFFFFFFFFUL) return 0;
  if (allow_newline) {
    while (*end == '\r' || *end == '\n') end++;
  }
  if (*end != '\0') return 0;
  *out = (uint32_t)v;
  return 1;
}

static int stage_meta(const char *in_path, const char *out_path, uint32_t dpb_old, uint32_t dpb_new,
                      char *tmp_meta, size_t tmp_sz, char *out_meta, size_t out_sz, int *has_meta) {
  *has_meta = 0;
  char in_meta[4112];
  int n = snprintf(in_meta, sizeof(in_meta), "%s.manifest", in_path);
  if (n < 0 || (size_t)n >= sizeof(in_meta)) { fprintf(stderr, "dp_rebase: path too long\n"); return -1; }
  FILE *fi = fopen(in_meta, "r");
  if (!fi) {
    if (errno == ENOENT) return 0; /* no sidecar manifest present; not an error */
    perror(in_meta);
    return -1;
  }
  n = snprintf(out_meta, out_sz, "%s.manifest", out_path);
  if (n < 0 || (size_t)n >= out_sz) { fprintf(stderr, "dp_rebase: path too long\n"); fclose(fi); return -1; }
  n = snprintf(tmp_meta, tmp_sz, "%s.manifest.tmp.%ld", out_path, (long)getpid());
  if (n < 0 || (size_t)n >= tmp_sz) { fprintf(stderr, "dp_rebase: path too long\n"); fclose(fi); return -1; }
  FILE *fo = fopen(tmp_meta, "w");
  if (!fo) { perror(tmp_meta); fclose(fi); return -1; }
  char line[512];
  int saw_dpb = 0;
  while (fgets(line, sizeof(line), fi)) {
    if (strncmp(line, "dpb=", 4) == 0) {
      uint32_t parsed = 0;
      if (!parse_u32_strict(line + 4, 1, &parsed) || parsed != dpb_old) {
        fprintf(stderr, "dp_rebase: ERROR manifest %s has invalid/mismatched dpb (expected %u)\n",
                in_meta, dpb_old);
        fclose(fi); fclose(fo); unlink(tmp_meta);
        return -1;
      }
      if (fprintf(fo, "dpb=%u\n", dpb_new) < 0) {
        perror(tmp_meta); fclose(fi); fclose(fo); unlink(tmp_meta); return -1;
      }
      saw_dpb = 1;
    } else {
      if (fputs(line, fo) == EOF) {
        perror(tmp_meta); fclose(fi); fclose(fo); unlink(tmp_meta); return -1;
      }
    }
  }
  int rerr = ferror(fi);
  fclose(fi);
  if (!saw_dpb && fprintf(fo, "dpb=%u\n", dpb_new) < 0) {
    perror(tmp_meta); fclose(fo); unlink(tmp_meta); return -1;
  }
  if (rerr || ferror(fo) || fclose(fo) != 0) {
    fprintf(stderr, "dp_rebase: I/O error staging manifest %s\n", tmp_meta);
    unlink(tmp_meta);
    return -1;
  }
  *has_meta = 1;
  return 0;
}

static int rebase_file(const char *in_path, const char *out_path, uint32_t dpb_old, uint32_t dpb_new,
                       uint64_t *out_in, uint64_t *out_kept) {
  if (dpb_old == 0 || dpb_new <= dpb_old || dpb_new > 64) {
    fprintf(stderr, "dp_rebase: require 1 <= dpb_old < dpb_new <= 64 (got %u -> %u)\n", dpb_old, dpb_new);
    return -1;
  }
  int is16 = has_suffix(in_path, ".dp16");
  size_t rsz = is16 ? 16 : 32;
  FILE *fi = fopen(in_path, "rb");
  if (!fi) { perror(in_path); return -1; }
  struct stat st;
  if (fstat(fileno(fi), &st) != 0) { perror(in_path); fclose(fi); return -1; }
  if ((size_t)st.st_size % rsz != 0) {
    fprintf(stderr, "dp_rebase: WARNING partial trailing record in %s (size=%lld, rsz=%zu)\n",
            in_path, (long long)st.st_size, rsz);
  }

  char tmp_out[4128];
  int pn = snprintf(tmp_out, sizeof(tmp_out), "%s.tmp.%ld", out_path, (long)getpid());
  if (pn < 0 || (size_t)pn >= sizeof(tmp_out)) {
    fprintf(stderr, "dp_rebase: path too long\n");
    fclose(fi);
    return -1;
  }
  FILE *fo = fopen(tmp_out, "wb");
  if (!fo) { perror(tmp_out); fclose(fi); return -1; }

  uint8_t *rbuf = (uint8_t *)malloc(1 << 22);
  uint8_t *wbuf = (uint8_t *)malloc(1 << 22);
  if (!rbuf || !wbuf) {
    fprintf(stderr, "dp_rebase: OOM\n");
    free(rbuf); free(wbuf); fclose(fi); fclose(fo); unlink(tmp_out);
    return -1;
  }

  const uint32_t delta = dpb_new - dpb_old;
  const uint64_t mask_delta = dp_mask(delta);
  const size_t cap_recs = (1 << 22) / rsz;
  uint64_t n_in = 0, n_kept = 0;
  size_t wpos = 0;

  for (;;) {
    size_t got = fread(rbuf, rsz, cap_recs, fi);
    if (got == 0) break;
    n_in += got;
    for (size_t i = 0; i < got; i++) {
      uint64_t key = 0;
      memcpy(&key, rbuf + i * rsz, 8);
      if ((key & mask_delta) == 0ULL) {
        uint64_t key_new = key >> delta;
        memcpy(wbuf + wpos * rsz, rbuf + i * rsz, rsz);
        memcpy(wbuf + wpos * rsz, &key_new, 8);
        wpos++;
        n_kept++;
        if (wpos == cap_recs) {
          if (fwrite(wbuf, rsz, wpos, fo) != wpos) {
            perror("fwrite");
            free(rbuf); free(wbuf); fclose(fi); fclose(fo); unlink(tmp_out);
            return -1;
          }
          wpos = 0;
        }
      }
    }
  }
  if (wpos > 0 && fwrite(wbuf, rsz, wpos, fo) != wpos) {
    perror("fwrite");
    free(rbuf); free(wbuf); fclose(fi); fclose(fo); unlink(tmp_out);
    return -1;
  }
  int rerr = ferror(fi);
  free(rbuf); free(wbuf);
  fclose(fi);
  if (rerr || fclose(fo) != 0) {
    fprintf(stderr, "dp_rebase: I/O error rebasing %s\n", in_path);
    unlink(tmp_out);
    return -1;
  }
  char tmp_meta[4128], out_meta[4112];
  int has_meta = 0;
  if (stage_meta(in_path, out_path, dpb_old, dpb_new,
                 tmp_meta, sizeof(tmp_meta), out_meta, sizeof(out_meta), &has_meta) != 0) {
    unlink(tmp_out);
    return -1;
  }
  /* Commit data file BEFORE manifest so metadata never claims dpb_new for stale/missing data. */
  if (rename(tmp_out, out_path) != 0) {
    perror(out_path);
    unlink(tmp_out);
    if (has_meta) unlink(tmp_meta);
    return -1;
  }
  if (has_meta && rename(tmp_meta, out_meta) != 0) {
    perror(out_meta);
    unlink(tmp_meta);
    return -1;
  }
  if (out_in) *out_in = n_in;
  if (out_kept) *out_kept = n_kept;
  return 0;
}

static int selftest(void) {
  const char *fin = "/tmp/dp_rebase_test_in.dp";
  const char *fout = "/tmp/dp_rebase_test_out.dp";
  const char *fmeta = "/tmp/dp_rebase_test_in.dp.manifest";
  const char *fmeta_out = "/tmp/dp_rebase_test_out.dp.manifest";
  FILE *fp = fopen(fin, "wb");
  if (!fp) { perror(fin); return 1; }
  uint8_t rec[32];
  uint64_t expected_kept = 0;
  for (uint64_t i = 0; i < 64; i++) {
    memset(rec, (int)(i & 0xFF), sizeof(rec));
    /* w109_key stores (xm >> dpb_old), so low 2 bits decide dpb=22 -> 24 survivability. */
    uint64_t key = i;
    memcpy(rec, &key, 8);
    if ((key & dp_mask(2)) == 0) expected_kept++;
    if (fwrite(rec, 1, 32, fp) != 32) { fclose(fp); return 1; }
  }
  fclose(fp);
  FILE *fm = fopen(fmeta, "w");
  if (!fm) return 1;
  fprintf(fm, "table_mode=1\nseed=0x1234\ndpb=22\nstep_digest=deadbeef\n");
  fclose(fm);

  uint64_t n_in = 0, n_kept = 0;
  int rc = rebase_file(fin, fout, 22, 24, &n_in, &n_kept);
  int bad_key = 0;
  if (rc == 0) {
    FILE *fo = fopen(fout, "rb");
    if (!fo) bad_key = 1;
    else {
      for (uint64_t idx = 0; idx < n_kept; idx++) {
        uint64_t kout = 0;
        if (fread(rec, 1, 32, fo) != 32) { bad_key = 1; break; }
        memcpy(&kout, rec, 8);
        if (kout != idx) { bad_key = 1; break; }
      }
      fclose(fo);
    }
  }
  unlink(fin); unlink(fmeta); unlink(fout); unlink(fmeta_out);
  if (rc != 0 || bad_key || n_in != 64 || n_kept != expected_kept) {
    fprintf(stderr, "dp_rebase selftest FAIL: rc=%d bad_key=%d n_in=%llu n_kept=%llu expected=%llu\n",
            rc, bad_key, (unsigned long long)n_in, (unsigned long long)n_kept, (unsigned long long)expected_kept);
    return 1;
  }
  printf("[PASS] dp_rebase selftest: 64 -> %llu records (dpb 22 -> 24)\n", (unsigned long long)n_kept);
  return 0;
}

int main(int argc, char **argv) {
  if (argc == 2 && strcmp(argv[1], "--selftest") == 0) return selftest();
  if (argc != 5) {
    fprintf(stderr, "Usage: %s <in.dp|in.dp16> <out.dp|out.dp16> <dpb_old> <dpb_new>\n", argv[0]);
    fprintf(stderr, "       %s --selftest\n", argv[0]);
    return 2;
  }
  uint32_t dpb_old = 0, dpb_new = 0;
  if (!parse_u32_strict(argv[3], 0, &dpb_old) || !parse_u32_strict(argv[4], 0, &dpb_new)) {
    fprintf(stderr, "dp_rebase: invalid dpb arguments (%s, %s)\n", argv[3], argv[4]);
    return 2;
  }
  uint64_t n_in = 0, n_kept = 0;
  if (rebase_file(argv[1], argv[2], dpb_old, dpb_new, &n_in, &n_kept) != 0) return 1;
  double pct = n_in ? (100.0 * (double)n_kept / (double)n_in) : 0.0;
  fprintf(stderr, "dp_rebase: %s -> %s (dpb %u -> %u): kept %llu / %llu (%.2f%%)\n",
          argv[1], argv[2], dpb_old, dpb_new,
          (unsigned long long)n_kept, (unsigned long long)n_in, pct);
  return 0;
}
