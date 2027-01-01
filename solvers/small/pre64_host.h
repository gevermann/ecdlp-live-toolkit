// Host-compilable validation, arithmetic, bounded env parsing, and table SELFCHECK
// helper for solvers/small/pre64.cu (ecdlp-64: p = 2^64 - 189).
// Valid C11 and C++17 so small_hosttest.c tests it without nvcc.
#pragma once

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint64_t pre64_u64;
typedef uint32_t pre64_u32;
#if defined(__GNUC__) || defined(__clang__)
typedef unsigned __int128 pre64_u128;
#else
#error "pre64_host.h requires compiler support for unsigned __int128"
#endif

#define PRE64_P_HOST  0xffffffffffffff43ULL
#define PRE64_C_HOST  189ULL
#define PRE64_N_HOST  0xfffffffff4110c1dULL
#define PRE64_A_HOST  (PRE64_P_HOST - 3ULL)
#define PRE64_GX_HOST 4ULL
#define PRE64_GY_HOST 0xc8ff979844ad4580ULL
#define PRE64_DPBITS  14
#define PRE64_HSHIFT  42
#define PRE64_R_STEPS 2048
#define PRE64_PBITS   24
#define PRE64_PSHIFT  (32 - PRE64_PBITS)
#define PRE64_MAXLEN  (20ULL << PRE64_DPBITS)

#ifndef PRE64_SELFCHECK
#define PRE64_SELFCHECK 8u
#endif

static pre64_u64 pre64_DELTA = 0;
static pre64_u64 pre64_h_Mx[PRE64_R_STEPS];
static pre64_u64 pre64_h_My[PRE64_R_STEPS];
static pre64_u64 pre64_h_Mc[PRE64_R_STEPS];

static inline pre64_u64 pre64_h_mulm(pre64_u64 a, pre64_u64 b) {
  pre64_u128 t = (pre64_u128)a * b;
  pre64_u64 lo = (pre64_u64)t, hi = (pre64_u64)(t >> 64);
  pre64_u128 t2 = (pre64_u128)lo + (pre64_u128)hi * PRE64_C_HOST;
  lo = (pre64_u64)t2;
  hi = (pre64_u64)(t2 >> 64);
  pre64_u64 r = lo + hi * PRE64_C_HOST;
  if (r < lo) r += PRE64_C_HOST;
  return r >= PRE64_P_HOST ? r - PRE64_P_HOST : r;
}

static inline pre64_u64 pre64_h_addm(pre64_u64 a, pre64_u64 b) {
  pre64_u64 s = a + b;
  if (s < a) s += PRE64_C_HOST;
  return s >= PRE64_P_HOST ? s - PRE64_P_HOST : s;
}

static inline pre64_u64 pre64_h_subm(pre64_u64 a, pre64_u64 b) {
  return a >= b ? a - b : a - b - PRE64_C_HOST;
}

static inline pre64_u64 pre64_h_invm(pre64_u64 a) {
  if (a >= PRE64_P_HOST) a %= PRE64_P_HOST;
  if (a <= 1) return a;
  pre64_u64 u = a, v = PRE64_P_HOST, x1 = 1, x2 = 0;
  const pre64_u64 hp = (PRE64_P_HOST >> 1) + 1;
  while (u != 1 && v != 1) {
    while (!(u & 1)) { u >>= 1; x1 = (x1 & 1) ? ((x1 >> 1) + hp) : (x1 >> 1); }
    while (!(v & 1)) { v >>= 1; x2 = (x2 & 1) ? ((x2 >> 1) + hp) : (x2 >> 1); }
    if (u >= v) { u -= v; x1 = (x1 >= x2) ? (x1 - x2) : (pre64_u64)((pre64_u128)x1 + PRE64_P_HOST - x2); }
    else        { v -= u; x2 = (x2 >= x1) ? (x2 - x1) : (pre64_u64)((pre64_u128)x2 + PRE64_P_HOST - x1); }
  }
  return u == 1 ? x1 : x2;
}

static inline pre64_u64 pre64_h_addn(pre64_u64 a, pre64_u64 b) {
  pre64_u128 s = (pre64_u128)a + b;
  return s >= PRE64_N_HOST ? (pre64_u64)(s - PRE64_N_HOST) : (pre64_u64)s;
}

static inline pre64_u64 pre64_h_subn(pre64_u64 a, pre64_u64 b) {
  return a >= b ? a - b : (pre64_u64)((pre64_u128)a + PRE64_N_HOST - b);
}

static inline pre64_u64 pre64_h_mulnn(pre64_u64 a, pre64_u64 b) {
  return (pre64_u64)((pre64_u128)a * b % PRE64_N_HOST);
}

typedef struct pre64_hpt {
  pre64_u64 x, y;
  int inf;
} pre64_hpt;

static inline pre64_hpt pre64_h_add(pre64_hpt p, pre64_hpt q) {
  pre64_u64 l, x;
  pre64_hpt res;
  if (p.inf) return q;
  if (q.inf) return p;
  if (p.x == q.x) {
    if (pre64_h_addm(p.y, q.y) == 0) {
      res.x = 0; res.y = 0; res.inf = 1;
      return res;
    }
    l = pre64_h_mulm(pre64_h_addm(pre64_h_mulm(3, pre64_h_mulm(p.x, p.x)), PRE64_A_HOST),
                     pre64_h_invm(pre64_h_addm(p.y, p.y)));
  } else {
    l = pre64_h_mulm(pre64_h_subm(q.y, p.y), pre64_h_invm(pre64_h_subm(q.x, p.x)));
  }
  x = pre64_h_subm(pre64_h_subm(pre64_h_mulm(l, l), p.x), q.x);
  res.x = x;
  res.y = pre64_h_subm(pre64_h_mulm(l, pre64_h_subm(p.x, x)), p.y);
  res.inf = 0;
  return res;
}

static inline pre64_hpt pre64_h_mul(pre64_u64 k, pre64_hpt p) {
  pre64_hpt r;
  r.x = 0; r.y = 0; r.inf = 1;
  while (k) {
    if (k & 1) r = pre64_h_add(r, p);
    p = pre64_h_add(p, p);
    k >>= 1;
  }
  return r;
}

static inline pre64_u64 pre64_h_mix(pre64_u64 z) {
  z += 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

static inline pre64_u64 pre64_h_base_of(unsigned t) {
  return pre64_h_mix(0xB45E0000ULL + (pre64_u64)t) % PRE64_N_HOST;
}

static inline void pre64_h_setup(void) {
  pre64_hpt G;
  G.x = PRE64_GX_HOST; G.y = PRE64_GY_HOST; G.inf = 0;
  for (int k = 0; k < PRE64_R_STEPS; k++) {
    pre64_h_Mc[k] = pre64_h_mix(0x5EED640000ULL + (pre64_u64)k) % PRE64_N_HOST;
    pre64_hpt M = pre64_h_mul(pre64_h_Mc[k], G);
    pre64_h_Mx[k] = M.x;
    pre64_h_My[k] = M.y;
  }
  pre64_DELTA = pre64_h_mix(0xDE17A64ULL) % PRE64_N_HOST;
}

static inline int pre64_h_step1(pre64_u64 *x, pre64_u64 *y, pre64_u64 *a) {
  unsigned k = (unsigned)((*x >> PRE64_HSHIFT) & (PRE64_R_STEPS - 1));
  pre64_u64 dd = pre64_h_subm(pre64_h_Mx[k], *x);
  if (!dd) return 0;
  pre64_u64 l = pre64_h_mulm(pre64_h_subm(pre64_h_My[k], *y), pre64_h_invm(dd));
  pre64_u64 x3 = pre64_h_subm(pre64_h_subm(pre64_h_mulm(l, l), *x), pre64_h_Mx[k]);
  *y = pre64_h_subm(pre64_h_mulm(l, pre64_h_subm(*x, x3)), *y);
  *x = x3;
  *a = pre64_h_addn(*a, pre64_h_Mc[k]);
  return 1;
}

static inline pre64_u64 pre64_key32(pre64_u64 x) {
  return (x >> PRE64_DPBITS) & 0xffffffffULL;
}

static inline int pre64_h_replay(pre64_u64 id, pre64_u64 *xdp, pre64_u64 *log_out) {
  unsigned t = (unsigned)(id >> 28);
  pre64_u64 j = id & 0x0FFFFFFFULL;
  pre64_u64 a = pre64_h_addn(pre64_h_base_of(t), pre64_h_mulnn(j, pre64_DELTA));
  pre64_hpt G;
  G.x = PRE64_GX_HOST; G.y = PRE64_GY_HOST; G.inf = 0;
  pre64_hpt S = pre64_h_mul(a, G);
  if (S.inf) return 0;
  pre64_u64 x = S.x, y = S.y;
  for (pre64_u64 s = 0; s < PRE64_MAXLEN; s++) {
    if (!pre64_h_step1(&x, &y, &a)) return 0;
    if ((x & ((1u << PRE64_DPBITS) - 1)) == 0) {
      *xdp = x;
      *log_out = a;
      return 1;
    }
  }
  return 0;
}

static inline int pre64_parse_fe_hex(const char *t, pre64_u64 *out, char *errbuf, size_t errsz) {
  if (!t || !out) {
    if (errbuf && errsz) snprintf(errbuf, errsz, "fe_hex: null pointer");
    return -1;
  }
  const char *orig = t;
  if (t[0] == '0' && (t[1] == 'x' || t[1] == 'X')) t += 2;
  size_t nd = strlen(t);
  if (nd == 0 || nd > 16) {
    if (errbuf && errsz) {
      snprintf(errbuf, errsz, "fe_hex: \"%s\" has %zu hex digits; need 1..16 for 64-bit field element",
               orig, nd);
    }
    return -1;
  }
  pre64_u64 r = 0;
  for (const char *c = t; *c; c++) {
    int d = (unsigned char)*c;
    pre64_u64 v;
    if (d >= '0' && d <= '9') v = (pre64_u64)(d - '0');
    else if ((d | 32) >= 'a' && (d | 32) <= 'f') v = (pre64_u64)((d | 32) - 'a' + 10);
    else {
      if (errbuf && errsz) {
        snprintf(errbuf, errsz, "fe_hex: \"%s\" has non-hex byte '%c' at offset %ld",
                 orig, d, (long)(c - orig));
      }
      return -1;
    }
    r = (r << 4) | v;
  }
  if (r >= PRE64_P_HOST) {
    if (errbuf && errsz) {
      snprintf(errbuf, errsz, "fe_hex: \"%s\" >= P (coordinate out of field range)", orig);
    }
    return -1;
  }
  *out = r;
  return 0;
}

static inline int pre64_parse_u32_str(const char *s, pre64_u32 min_val, pre64_u32 max_val,
                                      pre64_u32 *out, char *errbuf, size_t errsz) {
  if (!s || !*s || !out) {
    if (errbuf && errsz) snprintf(errbuf, errsz, "u32_parse: empty or null value");
    return -1;
  }
  if (s[0] < '0' || s[0] > '9') {
    if (errbuf && errsz) snprintf(errbuf, errsz, "u32_parse: \"%s\" must be unsigned decimal", s);
    return -1;
  }
  errno = 0;
  char *end = NULL;
  unsigned long v = strtoul(s, &end, 10);
  if (errno == ERANGE || !end || *end != '\0' || v < (unsigned long)min_val || v > (unsigned long)max_val) {
    if (errbuf && errsz) {
      snprintf(errbuf, errsz, "u32_parse: \"%s\" out of range [%u, %u]",
               s, (unsigned)min_val, (unsigned)max_val);
    }
    return -1;
  }
  *out = (pre64_u32)v;
  return 0;
}

static inline int pre64_parse_u32_env(const char *name, pre64_u32 def_val,
                                      pre64_u32 min_val, pre64_u32 max_val,
                                      pre64_u32 *out, char *errbuf, size_t errsz) {
  if (!out) return -1;
  const char *s = getenv(name);
  if (!s) {
    *out = def_val;
    return 0;
  }
  if (pre64_parse_u32_str(s, min_val, max_val, out, errbuf, errsz) != 0) {
    if (errbuf && errsz) {
      char tmp[192];
      snprintf(tmp, sizeof(tmp), "%s=%s", name, errbuf);
      snprintf(errbuf, errsz, "%s", tmp);
    }
    return -1;
  }
  return 0;
}

static inline int pre64_table_selfcheck(const pre64_u64 *tab, pre64_u64 ntab,
                                        unsigned selfcheck_n, const char *tbl_path,
                                        char *errbuf, size_t errsz) {
  if (!tab || ntab == 0) {
    if (errbuf && errsz) {
      snprintf(errbuf, errsz, "FATAL: %s is empty or null", tbl_path ? tbl_path : "<table>");
    }
    return -1;
  }
  for (pre64_u64 i = 1; i < ntab; i++) {
    if (tab[i] < tab[i - 1]) {
      if (errbuf && errsz) {
        snprintf(errbuf, errsz, "FATAL: %s is not sorted at index %llu",
                 tbl_path ? tbl_path : "<table>", (unsigned long long)i);
      }
      return -1;
    }
  }
  if (selfcheck_n == 0u) return 0;
  pre64_hpt G;
  G.x = PRE64_GX_HOST; G.y = PRE64_GY_HOST; G.inf = 0;
  pre64_u64 ns = ntab < (pre64_u64)selfcheck_n ? ntab : (pre64_u64)selfcheck_n;
  pre64_u64 stride = ntab / ns;
  for (pre64_u64 i = 0; i < ns; i++) {
    pre64_u64 e = tab[i * stride];
    pre64_u64 xd = 0, L = 0;
    if (pre64_h_replay(e & 0xFFFFFFFFULL, &xd, &L) &&
        pre64_key32(xd) == (e >> 32)) {
      pre64_hpt chk = pre64_h_mul(L, G);
      if (!chk.inf && chk.x == xd) {
        continue;
      }
    }
    if (errbuf && errsz) {
      snprintf(errbuf, errsz,
               "FATAL: %s was not built by this binary's walk.\n"
               "  entry %llu (of %llu) replayed to a different distinguished point.\n"
               "  This binary: DPBITS=%d. A binary and a table MUST agree on DPBITS.\n"
               "  Refusing to start: serving this pair would hang forever instead of failing.",
               tbl_path ? tbl_path : "<table>",
               (unsigned long long)(i * stride), (unsigned long long)ntab, PRE64_DPBITS);
    }
    return -1;
  }
  return 0;
}
