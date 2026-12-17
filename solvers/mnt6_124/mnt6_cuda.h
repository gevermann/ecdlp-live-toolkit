#pragma once
#include <cstdint>

struct ProjIdeal6D_CUDA {
    uint32_t ell;
    uint32_t s[5]; // (-A[1..5] * A[0]^{-1}) mod ell
    uint32_t lg;   // round(log2(ell))
};
static_assert(sizeof(ProjIdeal6D_CUDA) == 28, "ProjIdeal6D_CUDA must be 28 bytes");

struct Slice4_CUDA {
    int16_t c2, c3, c4, c5;
};
static_assert(sizeof(Slice4_CUDA) == 8, "Slice4_CUDA must be 8 bytes");

#ifdef USE_CUDA
extern "C" {
// Stage-5A CUDA scoring & enumeration (stage5a_cuda.cu)
int mnt6_cuda_5a_available();
// bases_in: n_bases * 145 int64_t = [trial_id, row0[0..11], ..., row11[0..11]]
// out_vecs: max_out * 13  int64_t = [trial_id, v[0..11]]
int mnt6_cuda_5a_enum_score(
    const int64_t *bases_in, int n_bases,
    float max_nb, float max_rem,
    int max_out, int64_t *out_vecs
);

// Stage-5A / Stage-5B multi-limb CUDA cofactorization: Brent Pollard-rho + Stage-1 Montgomery ECM
// Supports max_limbs == 4 (odd n < 2^254) and max_limbs == 6 (odd n < 2^382).
int mnt6_cuda_cofac_available();
int mnt6_cuda_cofac_batch(
    const uint64_t *limbs_in, int count, int max_limbs,
    uint32_t rho_steps, uint32_t ecm_b1, int ecm_curves,
    uint64_t *fac_out, uint8_t *ok_out
);

// Shared 128-bit Montgomery Pollard-rho (../mnt4_126/rho_cuda.cu)
int mnt4_cuda_rho128_available();
int mnt4_cuda_rho128_batch(
    const uint64_t *n_lo, const uint64_t *n_hi, int count, uint32_t max_steps,
    uint64_t *f_lo, uint64_t *f_hi, uint8_t *ok
);

// Stage-5B 6D special-q CUDA sieve (sieve6d_sq.cu)
int mnt6_cuda_sieve6d_sq_available();
// V_flat: 36 int64_t row-major 6x6 reduced special-q lattice V[6][6]
// out_ab: max_out * 6 int64_t = [a0, a1, a2, b0, b1, b2]
int mnt6_cuda_sieve6d_sq(
    const int64_t V_flat[36],
    const ProjIdeal6D_CUDA *pg, int n_pg,
    const ProjIdeal6D_CUDA *pf, int n_pf,
    const Slice4_CUDA *slices, int n_slices,
    int H0, int H1,
    int thresh_g, int thresh_f,
    int max_out, int64_t *out_ab
);
}
#endif
