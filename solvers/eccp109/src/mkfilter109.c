/* mkfilter109.c — Build and verify a compact 256-bit Blocked Bloom Filter (.bf)
 * from ECCp-109 table-mode DP files (.dp / .dp16 with table_mode=1 manifests),
 * and optionally solved table_mode=0 DP files whose (Qx, Qy, d) passes d*G == Q.
 *
 * Usage:
 *   mkfilter109 build --dir <dp_dir> --out <table.bf> [--log2-mb 10]
 *                     [--params <curve.txt> --solved <Qx>:<Qy>:<dhex> ...]
 *   mkfilter109 verify --filter <table.bf> --dir <dp_dir> [--fpr-probes 1000000]
 *                      [--params <curve.txt> --solved <Qx>:<Qy>:<dhex> ...]
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <dirent.h>
#include <errno.h>
#include <time.h>
#include <sys/stat.h>
#include "walk109.h"
#include "dpfilter109.h"

#define MAX_SOLVED 64
typedef struct {
  u128 qx;
  u128 qy;
} solved_q_t;

static int has_suffix(const char *s, const char *suf) {
  size_t ls = strlen(s), lf = strlen(suf);
  return ls >= lf && strcmp(s + ls - lf, suf) == 0;
}

static int parse_u64_strict(const char *s, int base, uint64_t *out) {
  if (!s || !*s) return 0;
  char *end = NULL;
  errno = 0;
  unsigned long long v = strtoull(s, &end, base);
  if (errno != 0 || !end || *end != '\0') return 0;
  *out = (uint64_t)v;
  return 1;
}

static int parse_and_verify_solved(const w109_ctx *c, const char *spec, solved_q_t *out) {
  const char *c1 = strchr(spec, ':');
  if (!c1) return 0;
  const char *c2 = strchr(c1 + 1, ':');
  if (!c2 || strchr(c2 + 1, ':') != NULL) return 0;
  size_t lx = (size_t)(c1 - spec), ly = (size_t)(c2 - (c1 + 1));
  if (lx == 0 || lx >= 64 || ly == 0 || ly >= 64 || c2[1] == '\0') return 0;
  char sx[64], sy[64];
  memcpy(sx, spec, lx); sx[lx] = '\0';
  memcpy(sy, c1 + 1, ly); sy[ly] = '\0';
  w109_pt Q;
  u128 qx = 0, qy = 0, d = 0;
  if (!w109_parse_hex(sx, &qx) || !w109_parse_hex(sy, &qy) || !w109_parse_hex(c2 + 1, &d))
    return 0;
  if (!w109_point_from_hex(c, sx, sy, &Q)) {
    fprintf(stderr, "mkfilter109: ERROR --solved Q is not on curve %s\n", c->name);
    return 0;
  }
  if (!w109_verify_d(c, d, Q)) {
    fprintf(stderr, "mkfilter109: ERROR --solved failed d*G == Q check for qx=%s\n", sx);
    return 0;
  }
  out->qx = qx;
  out->qy = qy;
  return 1;
}

static int is_eligible_manifest(const char *dp_path, const solved_q_t *solved, int n_solved,
                                uint64_t *out_seed, uint32_t *out_dpb, uint64_t *out_digest,
                                int *out_is_solved_t0) {
  char mf[4120];
  snprintf(mf, sizeof(mf), "%s.manifest", dp_path);
  FILE *f = fopen(mf, "r");
  if (!f) return 0;
  char line[256];
  int tbl = -1, has_seed = 0, has_dpb = 0, has_dig = 0, has_qx = 0, has_qy = 0;
  uint64_t seed = 0, dpb = 0, dig = 0;
  u128 qx = 0, qy = 0;
  while (fgets(line, sizeof(line), f)) {
    char *eq = strchr(line, '=');
    if (!eq) continue;
    *eq++ = '\0';
    char *nl = strpbrk(eq, "\r\n");
    if (nl) *nl = '\0';
    if (!strcmp(line, "table_mode")) tbl = atoi(eq);
    else if (!strcmp(line, "seed")) has_seed = parse_u64_strict(eq, 0, &seed);
    else if (!strcmp(line, "dpb")) has_dpb = parse_u64_strict(eq, 0, &dpb);
    else if (!strcmp(line, "step_digest")) has_dig = parse_u64_strict(eq, 16, &dig);
    else if (!strcmp(line, "qx")) has_qx = w109_parse_hex(eq, &qx);
    else if (!strcmp(line, "qy")) has_qy = w109_parse_hex(eq, &qy);
  }
  fclose(f);
  if (!has_seed || !has_dpb || !has_dig || dpb == 0 || dpb > 64 || dig == 0)
    return 0;
  int matched_t0 = 0;
  if (tbl == 1) {
    matched_t0 = 0;
  } else if (tbl == 0 && n_solved > 0 && has_qx && has_qy) {
    for (int i = 0; i < n_solved; i++) {
      if (solved[i].qx == qx && solved[i].qy == qy) { matched_t0 = 1; break; }
    }
    if (!matched_t0) return 0;
  } else {
    return 0;
  }
  if (out_seed) *out_seed = seed;
  if (out_dpb) *out_dpb = (uint32_t)dpb;
  if (out_digest) *out_digest = dig;
  if (out_is_solved_t0) *out_is_solved_t0 = matched_t0;
  return 1;
}

static int cmd_build(const char *dir, const char *out_path, int log2_mb,
                     const solved_q_t *solved, int n_solved) {
  if (log2_mb < 0 || log2_mb > 14) {
    fprintf(stderr, "mkfilter109: --log2-mb must be in [0..14] (1 MB .. 16 GB)\n");
    return 1;
  }
  /* 1 MB = 2^20 bytes = 2^15 blocks of 32 bytes */
  uint32_t log2_blocks = (uint32_t)(log2_mb + 15);
  size_t n_blocks = (size_t)1ULL << log2_blocks;
  size_t n_bytes = n_blocks * DPBF_BLOCK_BYTES;
  uint64_t block_mask = (uint64_t)n_blocks - 1ULL;

  fprintf(stderr, "mkfilter109: allocating %.1f MB (%llu x 256-bit blocks)...\n",
          (double)n_bytes / (1024.0 * 1024.0), (unsigned long long)n_blocks);
  uint64_t *blocks = (uint64_t *)calloc(n_blocks * 4, sizeof(uint64_t));
  if (!blocks) { fprintf(stderr, "mkfilter109: OOM allocating %zu bytes\n", n_bytes); return 1; }

  DIR *d = opendir(dir);
  if (!d) { perror(dir); free(blocks); return 1; }

  uint8_t *buf = (uint8_t *)malloc(1 << 22); /* 4 MB read buffer */
  if (!buf) { closedir(d); free(blocks); return 1; }

  uint64_t n_keys = 0, n_files = 0, n_solved_files = 0;
  uint64_t seed = 0, digest = 0;
  uint32_t dpb = 0;
  struct dirent *de;
  while ((de = readdir(d)) != NULL) {
    int is16 = has_suffix(de->d_name, ".dp16");
    int is32 = !is16 && has_suffix(de->d_name, ".dp");
    if (!is16 && !is32) continue;
    char path[4096];
    snprintf(path, sizeof(path), "%s/%s", dir, de->d_name);
    uint64_t fseed = 0, fdig = 0;
    uint32_t fdpb = 0;
    int is_t0 = 0;
    if (!is_eligible_manifest(path, solved, n_solved, &fseed, &fdpb, &fdig, &is_t0)) {
      fprintf(stderr, "mkfilter109: skipping non-table or missing-manifest file %s\n", path);
      continue;
    }
    if (is_t0) n_solved_files++;
    if (n_files == 0) { seed = fseed; dpb = fdpb; digest = fdig; }
    else if (fdpb != dpb || fdig != digest) {
      fprintf(stderr, "mkfilter109: ERROR mismatched dpb/digest in table file %s (got dpb=%u digest=%016llx, expected dpb=%u digest=%016llx)\n",
              path, fdpb, (unsigned long long)fdig, dpb, (unsigned long long)digest);
      closedir(d); free(buf); free(blocks); return 1;
    }
    struct stat st;
    if (stat(path, &st) != 0) { perror(path); continue; }
    size_t rsz = is16 ? 16 : 32;
    if ((size_t)st.st_size % rsz != 0) {
      fprintf(stderr, "mkfilter109: WARNING partial trailing record in %s (size=%lld)\n",
              path, (long long)st.st_size);
    }
    FILE *fp = fopen(path, "rb");
    if (!fp) { perror(path); continue; }
    size_t chunk_recs = (1 << 22) / rsz;
    for (;;) {
      size_t got = fread(buf, rsz, chunk_recs, fp);
      if (got == 0) break;
      for (size_t i = 0; i < got; i++) {
        uint64_t key;
        memcpy(&key, buf + i * rsz, 8);
        dpbf_insert_raw(blocks, block_mask, key);
      }
      n_keys += got;
    }
    if (ferror(fp)) {
      fprintf(stderr, "mkfilter109: read error on %s\n", path);
      fclose(fp); closedir(d); free(buf); free(blocks); return 1;
    }
    fclose(fp);
    n_files++;
  }
  closedir(d);
  free(buf);

  if (n_files == 0 || n_keys == 0) {
    fprintf(stderr, "mkfilter109: ERROR no valid table-mode DP files/keys found in %s\n", dir);
    free(blocks);
    return 1;
  }

  dpbf_hdr_t hdr;
  memset(&hdr, 0, sizeof(hdr));
  memcpy(hdr.magic, DPBF_MAGIC, 8);
  hdr.version = 1;
  hdr.log2_blocks = log2_blocks;
  hdr.k_hashes = 8;
  hdr.dpb = dpb;
  hdr.seed = seed;
  hdr.step_digest = digest;
  hdr.n_keys = n_keys;

  char tmp_path[4128];
  snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%ld", out_path, (long)getpid());
  FILE *out = fopen(tmp_path, "wb");
  if (!out) { perror(tmp_path); free(blocks); return 1; }
  if (fwrite(&hdr, 1, sizeof(hdr), out) != sizeof(hdr) ||
      fwrite(blocks, 1, n_bytes, out) != n_bytes ||
      fflush(out) != 0) {
    perror("fwrite"); fclose(out); unlink(tmp_path); free(blocks); return 1;
  }
  if (fclose(out) != 0) {
    perror("fclose"); unlink(tmp_path); free(blocks); return 1;
  }
  free(blocks);
  if (rename(tmp_path, out_path) != 0) {
    perror("rename"); unlink(tmp_path); return 1;
  }

  double bpk = n_keys ? ((double)n_bytes * 8.0 / (double)n_keys) : 0.0;
  fprintf(stderr, "mkfilter109: wrote %s (%.1f MB) from %llu files (%llu solved table_mode=0), %llu keys (%.2f bits/key, seed=0x%llx dpb=%u digest=%016llx)\n",
          out_path, (double)(n_bytes + DPBF_HDR_SIZE) / (1024.0 * 1024.0),
          (unsigned long long)n_files, (unsigned long long)n_solved_files, (unsigned long long)n_keys, bpk,
          (unsigned long long)seed, dpb, (unsigned long long)digest);
  return 0;
}

static int cmd_verify(const char *filter_path, const char *dir, uint64_t fpr_probes,
                      const solved_q_t *solved, int n_solved) {
  dpbf_t bf;
  int rc = dpbf_open(&bf, filter_path);
  if (rc != 0) { fprintf(stderr, "mkfilter109: dpbf_open(%s) failed: %d\n", filter_path, rc); return 1; }
  fprintf(stderr, "mkfilter109: loaded %s (n_keys=%llu log2_blocks=%u seed=0x%llx dpb=%u digest=%016llx)\n",
          filter_path, (unsigned long long)bf.hdr.n_keys, bf.hdr.log2_blocks,
          (unsigned long long)bf.hdr.seed, bf.hdr.dpb, (unsigned long long)bf.hdr.step_digest);

  /* 1. Verify 0% false negatives on sample of real table keys */
  DIR *d = opendir(dir);
  if (!d) { perror(dir); dpbf_close(&bf); return 1; }
  uint64_t checked = 0, missed = 0;
  struct dirent *de;
  uint8_t buf[32 * 256];
  while ((de = readdir(d)) != NULL) {
    int is16 = has_suffix(de->d_name, ".dp16");
    int is32 = !is16 && has_suffix(de->d_name, ".dp");
    if (!is16 && !is32) continue;
    char path[4096];
    snprintf(path, sizeof(path), "%s/%s", dir, de->d_name);
    uint64_t fseed = 0, fdig = 0;
    uint32_t fdpb = 0;
    int is_t0 = 0;
    if (!is_eligible_manifest(path, solved, n_solved, &fseed, &fdpb, &fdig, &is_t0)) continue;
    if (fdpb != bf.hdr.dpb || fdig != bf.hdr.step_digest) {
      fprintf(stderr, "mkfilter109: ERROR mismatched table file %s during verify\n", path);
      closedir(d); dpbf_close(&bf); return 1;
    }
    FILE *fp = fopen(path, "rb");
    if (!fp) continue;
    size_t rsz = is16 ? 16 : 32;
    size_t got = fread(buf, rsz, 256, fp);
    fclose(fp);
    for (size_t i = 0; i < got; i++) {
      uint64_t key;
      memcpy(&key, buf + i * rsz, 8);
      if (!dpbf_contains(&bf, key)) missed++;
      checked++;
    }
  }
  closedir(d);

  /* 2. Measure empirical false-positive rate on random keys */
  uint64_t fp_hits = 0, st = 0x123456789abcdef0ULL;
  for (uint64_t i = 0; i < fpr_probes; i++) {
    st += 0x9E3779B97F4A7C15ULL;
    if (dpbf_contains(&bf, dpbf_mix64(st))) fp_hits++;
  }
  dpbf_close(&bf);
  fprintf(stderr, "mkfilter109: table keys checked=%llu missed=%llu (FN=%.6f%%) | random probes=%llu hits=%llu (FPR=%.4f%%)\n",
          (unsigned long long)checked, (unsigned long long)missed,
          checked ? 100.0 * (double)missed / (double)checked : 0.0,
          (unsigned long long)fpr_probes, (unsigned long long)fp_hits,
          fpr_probes ? 100.0 * (double)fp_hits / (double)fpr_probes : 0.0);
  return (checked == 0 || missed > 0) ? 2 : 0;
}

int main(int argc, char **argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: mkfilter109 build --dir DIR --out FILE [--log2-mb 10] [--params FILE --solved QX:QY:D ...]\n"
                    "       mkfilter109 verify --filter FILE --dir DIR [--fpr-probes 1000000] [--params FILE --solved QX:QY:D ...]\n");
    return 1;
  }
  const char *cmd = argv[1], *dir = NULL, *out = NULL, *flt = NULL, *params = NULL;
  const char *solved_specs[MAX_SOLVED];
  int n_specs = 0;
  int log2_mb = 10; /* 1024 MB = 1 GB */
  uint64_t fpr_probes = 1000000;
  for (int i = 2; i < argc; i++) {
    if (!strcmp(argv[i], "--dir") && i + 1 < argc) dir = argv[++i];
    else if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
    else if (!strcmp(argv[i], "--filter") && i + 1 < argc) flt = argv[++i];
    else if (!strcmp(argv[i], "--params") && i + 1 < argc) params = argv[++i];
    else if (!strcmp(argv[i], "--solved") && i + 1 < argc) {
      if (n_specs >= MAX_SOLVED) {
        fprintf(stderr, "mkfilter109: too many --solved entries (max %d)\n", MAX_SOLVED);
        return 1;
      }
      solved_specs[n_specs++] = argv[++i];
    }
    else if (!strcmp(argv[i], "--log2-mb") && i + 1 < argc) log2_mb = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--fpr-probes") && i + 1 < argc) fpr_probes = strtoull(argv[++i], NULL, 0);
  }
  solved_q_t solved[MAX_SOLVED];
  int n_solved = 0;
  if (n_specs > 0) {
    if (!params) {
      fprintf(stderr, "mkfilter109: --params <curve.txt> is required with --solved\n");
      return 1;
    }
    static w109_ctx ctx;
    if (w109_load_params(params, &ctx) != 0) return 1;
    for (int i = 0; i < n_specs; i++) {
      if (!parse_and_verify_solved(&ctx, solved_specs[i], &solved[n_solved])) return 1;
      n_solved++;
    }
    fprintf(stderr, "mkfilter109: verified %d solved table_mode=0 target(s) via d*G == Q\n", n_solved);
  }
  if (!strcmp(cmd, "build") && dir && out) return cmd_build(dir, out, log2_mb, solved, n_solved);
  if (!strcmp(cmd, "verify") && flt && dir) return cmd_verify(flt, dir, fpr_probes, solved, n_solved);
  fprintf(stderr, "mkfilter109: missing required arguments\n");
  return 1;
}
