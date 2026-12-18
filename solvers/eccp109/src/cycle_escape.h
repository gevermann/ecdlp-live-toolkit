#ifndef CYCLE_ESCAPE_H
#define CYCLE_ESCAPE_H

/*
 * Packed cycle anchor + relation-preserving doubling escape helpers for
 * quotient-walk Pollard rho (eccp-109, bn-96).
 *
 * Legacy V1 walk tables remain 100% unchanged; include this header in V2
 * walk modes to eliminate the separate C_CYC SoA global-memory array
 * (-4 bytes/walker read/write) and escape GLV6/negation cycles via
 * w' = 2 * w without discarding accumulated steps or storing SX, SY, SA
 * start-point columns (-48 bytes/walker VRAM).
 */

#include <stdint.h>

#if defined(__CUDACC__)
#define CE_HD __host__ __device__ __forceinline__
#else
#define CE_HD static inline
#endif

/* Pack (24-bit x_fingerprint << 8) | (5-bit age << 3) | (3-bit glv6_phase) into one uint32_t. */
CE_HD uint32_t ce_pack_anchor(uint32_t x_lo, uint32_t age5, uint32_t glv6_phase3) {
  return ((x_lo & 0xFFFFFFu) << 8) | ((age5 & 0x1Fu) << 3) | (glv6_phase3 & 0x07u);
}

CE_HD uint32_t ce_anchor_fp24(uint32_t packed)   { return packed >> 8; }
CE_HD uint32_t ce_anchor_age5(uint32_t packed)   { return (packed >> 3) & 0x1Fu; }
CE_HD uint32_t ce_anchor_phase3(uint32_t packed) { return packed & 0x07u; }

/* Returns 1 if `packed` matches `x_lo`'s 24-bit fingerprint and age window expired. */
CE_HD int ce_check_cycle(uint32_t packed, uint32_t x_lo, uint32_t cur_age5, uint32_t min_lag) {
  uint32_t fp_match = (ce_anchor_fp24(packed) == (x_lo & 0xFFFFFFu));
  uint32_t delta = (cur_age5 - ce_anchor_age5(packed)) & 0x1Fu;
  return fp_match && (delta >= min_lag);
}

/*
 * Relation-preserving doubling escape:
 *   Given w = a*G + b*Q, set w' = 2*w = (2a mod N)*G + (2b mod N)*Q.
 *
 * For a CPU/GPU quotient walk, the host replay detects the same cycle anchor
 * (identical deterministic rule on both host and device) and doubles the
 * affine point (x, y) -> 2*(x, y) and scalars (a, b) -> (2a, 2b) mod N.
 * Note: glv6_phase3 preserves the current GLV6 automorphism coset across the escape.
 */
CE_HD void ce_update_anchor(uint32_t *packed, uint32_t x_lo, uint32_t age5, uint32_t glv6_phase3) {
  *packed = ce_pack_anchor(x_lo, age5, glv6_phase3);
}

#endif /* CYCLE_ESCAPE_H */
