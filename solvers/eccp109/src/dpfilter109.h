#ifndef DPFILTER109_H
#define DPFILTER109_H

#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/mman.h>

#define DPBF_MAGIC "DPBF109\0"
#define DPBF_HDR_SIZE 64
#define DPBF_BLOCK_BYTES 32 /* 256 bits = 4 x uint64_t */

typedef struct {
  char     magic[8];
  uint32_t version;
  uint32_t log2_blocks;
  uint32_t k_hashes;
  uint32_t dpb;
  uint64_t seed;
  uint64_t step_digest;
  uint64_t n_keys;
  uint8_t  reserved[16];
} dpbf_hdr_t;

#ifdef __cplusplus
static_assert(sizeof(dpbf_hdr_t) == DPBF_HDR_SIZE, "dpbf_hdr_t must be 64 bytes");
#else
_Static_assert(sizeof(dpbf_hdr_t) == DPBF_HDR_SIZE, "dpbf_hdr_t must be 64 bytes");
#endif

typedef struct {
  dpbf_hdr_t hdr;
  uint64_t   block_mask;
  uint64_t  *blocks; /* 4 uint64_t per block */
  void      *map_base;
  size_t     map_len;
  int        fd;
} dpbf_t;

static inline uint64_t dpbf_mix64(uint64_t z) {
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

static inline void dpbf_insert_raw(uint64_t *blocks, uint64_t block_mask, uint64_t key) {
  uint64_t h1 = dpbf_mix64(key);
  uint64_t h2 = dpbf_mix64(h1 ^ 0x9E3779B97F4A7C15ULL);
  uint64_t *blk = blocks + ((h1 & block_mask) << 2);
  for (int i = 0; i < 8; i++) {
    unsigned bit = (unsigned)((h2 >> (i * 8)) & 255u);
    blk[bit >> 6] |= (1ULL << (bit & 63u));
  }
}

static inline int dpbf_contains(const dpbf_t *bf, uint64_t key) {
  uint64_t h1 = dpbf_mix64(key);
  uint64_t h2 = dpbf_mix64(h1 ^ 0x9E3779B97F4A7C15ULL);
  const uint64_t *blk = bf->blocks + ((h1 & bf->block_mask) << 2);
  uint64_t m0 = 0, m1 = 0, m2 = 0, m3 = 0;
  for (int i = 0; i < 8; i++) {
    unsigned bit = (unsigned)((h2 >> (i * 8)) & 255u);
    unsigned w = bit >> 6;
    uint64_t m = 1ULL << (bit & 63u);
    if (w == 0) m0 |= m;
    else if (w == 1) m1 |= m;
    else if (w == 2) m2 |= m;
    else m3 |= m;
  }
  return ((blk[0] & m0) == m0) & ((blk[1] & m1) == m1) &
         ((blk[2] & m2) == m2) & ((blk[3] & m3) == m3);
}

static inline int dpbf_open(dpbf_t *bf, const char *path) {
  memset(bf, 0, sizeof(*bf));
  bf->fd = open(path, O_RDONLY);
  if (bf->fd < 0) return -1;
  struct stat st;
  if (fstat(bf->fd, &st) != 0 || st.st_size < (off_t)DPBF_HDR_SIZE) {
    close(bf->fd); bf->fd = -1; return -1;
  }
  bf->map_len = (size_t)st.st_size;
  bf->map_base = mmap(NULL, bf->map_len, PROT_READ, MAP_SHARED, bf->fd, 0);
  if (bf->map_base == MAP_FAILED) {
    bf->map_base = NULL; close(bf->fd); bf->fd = -1; return -1;
  }
  memcpy(&bf->hdr, bf->map_base, sizeof(dpbf_hdr_t));
  if (memcmp(bf->hdr.magic, DPBF_MAGIC, 8) != 0 || bf->hdr.version != 1 ||
      bf->hdr.k_hashes != 8 || bf->hdr.log2_blocks < 10 || bf->hdr.log2_blocks > 32) {
    munmap(bf->map_base, bf->map_len); bf->map_base = NULL;
    close(bf->fd); bf->fd = -1; return -2;
  }
  size_t expect = DPBF_HDR_SIZE + ((size_t)1ULL << bf->hdr.log2_blocks) * DPBF_BLOCK_BYTES;
  if (bf->map_len < expect) {
    munmap(bf->map_base, bf->map_len); bf->map_base = NULL;
    close(bf->fd); bf->fd = -1; return -3;
  }
  (void)madvise(bf->map_base, bf->map_len, MADV_RANDOM);
  bf->block_mask = (1ULL << bf->hdr.log2_blocks) - 1ULL;
  bf->blocks = (uint64_t *)((uint8_t *)bf->map_base + DPBF_HDR_SIZE);
  return 0;
}

static inline void dpbf_close(dpbf_t *bf) {
  if (bf->map_base) { munmap(bf->map_base, bf->map_len); bf->map_base = NULL; }
  if (bf->fd >= 0) { close(bf->fd); bf->fd = -1; }
}

#endif /* DPFILTER109_H */
