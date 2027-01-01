// Host unit tests for solvers/small/pre64_host.h (parse_fe_hex, bounded env strtoul,
// and table SELFCHECK replay) -- runs locally without nvcc.
#include "pre64_host.h"
#include <stdio.h>
#include <stdlib.h>

static int g_pass = 0, g_fail = 0;
#define CHK(cond, ...) do { \
  if (cond) { g_pass++; } else { g_fail++; \
    fprintf(stderr, "FAIL (%s:%d): ", __func__, __LINE__); \
    fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); \
  } \
} while (0)

static void test_parse_fe_hex(void) {
  pre64_u64 v = 0;
  char err[256];

  CHK(pre64_parse_fe_hex("0", &v, err, sizeof(err)) == 0 && v == 0ULL, "0");
  CHK(pre64_parse_fe_hex("0x4", &v, err, sizeof(err)) == 0 && v == 4ULL, "0x4");
  CHK(pre64_parse_fe_hex("0Xc8ff979844ad4580", &v, err, sizeof(err)) == 0 && v == PRE64_GY_HOST, "GY");
  CHK(pre64_parse_fe_hex("ffffffffffffff42", &v, err, sizeof(err)) == 0 && v == PRE64_P_HOST - 1ULL, "P-1");

  /* Reject >= P_HOST, > 16 hex chars, empty, non-hex */
  CHK(pre64_parse_fe_hex("ffffffffffffff43", &v, err, sizeof(err)) != 0, "reject P");
  CHK(pre64_parse_fe_hex("ffffffffffffffff", &v, err, sizeof(err)) != 0, "reject 2^64-1");
  CHK(pre64_parse_fe_hex("10000000000000000", &v, err, sizeof(err)) != 0, "reject 17 hex chars");
  CHK(pre64_parse_fe_hex("0x10000000000000000", &v, err, sizeof(err)) != 0, "reject 0x + 17 hex chars");
  CHK(pre64_parse_fe_hex("", &v, err, sizeof(err)) != 0, "reject empty");
  CHK(pre64_parse_fe_hex("0x", &v, err, sizeof(err)) != 0, "reject 0x only");
  CHK(pre64_parse_fe_hex("123g", &v, err, sizeof(err)) != 0, "reject non-hex");
  CHK(pre64_parse_fe_hex("-1", &v, err, sizeof(err)) != 0, "reject negative");
  CHK(pre64_parse_fe_hex(" 1234", &v, err, sizeof(err)) != 0, "reject leading space");
}

static void test_bounded_env_parse(void) {
  pre64_u32 out = 0;
  char err[256];

  unsetenv("PRE64_T");
  CHK(pre64_parse_u32_env("PRE64_T", 21760u, 1u, 1u << 24, &out, err, sizeof(err)) == 0 && out == 21760u,
      "unset env uses default");

  setenv("PRE64_T", "4096", 1);
  CHK(pre64_parse_u32_env("PRE64_T", 21760u, 1u, 1u << 24, &out, err, sizeof(err)) == 0 && out == 4096u,
      "valid PRE64_T=4096");

  setenv("PRE64_T", "0", 1);
  CHK(pre64_parse_u32_env("PRE64_T", 21760u, 1u, 1u << 24, &out, err, sizeof(err)) != 0,
      "reject PRE64_T=0");

  setenv("PRE64_T", "-5", 1);
  CHK(pre64_parse_u32_env("PRE64_T", 21760u, 1u, 1u << 24, &out, err, sizeof(err)) != 0,
      "reject PRE64_T=-5");

  setenv("PRE64_T", "123abc", 1);
  CHK(pre64_parse_u32_env("PRE64_T", 21760u, 1u, 1u << 24, &out, err, sizeof(err)) != 0,
      "reject trailing junk");

  setenv("PRE64_T", "99999999999999999999999999999", 1);
  CHK(pre64_parse_u32_env("PRE64_T", 21760u, 1u, 1u << 24, &out, err, sizeof(err)) != 0,
      "reject ERANGE overflow");

  setenv("PRE64_T", "", 1);
  CHK(pre64_parse_u32_env("PRE64_T", 21760u, 1u, 1u << 24, &out, err, sizeof(err)) != 0,
      "reject empty PRE64_T");
  unsetenv("PRE64_T");

  setenv("PRE64_W", "8", 1);
  CHK(pre64_parse_u32_env("PRE64_W", 4u, 2u, 8u, &out, err, sizeof(err)) == 0 && out == 8u,
      "valid PRE64_W=8");
  unsetenv("PRE64_W");
}

static int cmp_u64(const void *a, const void *b) {
  pre64_u64 va = *(const pre64_u64 *)a;
  pre64_u64 vb = *(const pre64_u64 *)b;
  return (va > vb) - (va < vb);
}

static void test_table_selfcheck(void) {
  char err[512];
  pre64_u64 tab[8];
  size_t got = 0;

  for (pre64_u64 j = 0; j < 64 && got < 8; j++) {
    pre64_u64 xd = 0, L = 0;
    pre64_u64 id = j; /* thread 0, trail j */
    if (pre64_h_replay(id, &xd, &L)) {
      tab[got++] = (pre64_key32(xd) << 32) | id;
    }
  }
  CHK(got == 8, "generated 8 valid ecdlp-64 DP entries (got %zu)", got);
  qsort(tab, got, sizeof(tab[0]), cmp_u64);

  CHK(pre64_table_selfcheck(tab, got, 8u, "synth64.bin", err, sizeof(err)) == 0,
      "valid synthetic table passes SELFCHECK: %s", err);

  /* Corrupt key32 in middle entry -> must fail and mention DPBITS */
  pre64_u64 bad_key[8];
  memcpy(bad_key, tab, sizeof(tab));
  bad_key[4] ^= (1ULL << 40);
  qsort(bad_key, got, sizeof(bad_key[0]), cmp_u64);
  CHK(pre64_table_selfcheck(bad_key, got, 8u, "bad_key.bin", err, sizeof(err)) != 0 &&
      strstr(err, "DPBITS") != NULL,
      "corrupted key32 rejected naming DPBITS");

  /* Unsorted table -> must fail */
  if (got >= 2 && tab[0] < tab[got - 1]) {
    pre64_u64 unsorted[8];
    memcpy(unsorted, tab, sizeof(tab));
    pre64_u64 tmp = unsorted[0];
    unsorted[0] = unsorted[got - 1];
    unsorted[got - 1] = tmp;
    CHK(pre64_table_selfcheck(unsorted, got, 8u, "unsorted.bin", err, sizeof(err)) != 0,
        "unsorted table rejected");
  }

  /* Empty table -> must fail */
  CHK(pre64_table_selfcheck(tab, 0, 8u, "empty.bin", err, sizeof(err)) != 0, "empty table rejected");
}

int main(void) {
  pre64_h_setup();
  pre64_hpt G = {PRE64_GX_HOST, PRE64_GY_HOST, 0};
  CHK(pre64_h_mul(PRE64_N_HOST, G).inf == 1, "N_HOST * G == O");
  test_parse_fe_hex();
  test_bounded_env_parse();
  test_table_selfcheck();
  printf("small_hosttest: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
