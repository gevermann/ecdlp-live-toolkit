#pragma once
#include <cstdint>

struct alignas(16) ProjIdealGPU {
    uint32_t ell;
    uint32_t magic;
    uint32_t logw;
    uint32_t st1;
    uint32_t st2;
    uint32_t st3;
    uint32_t st4;
    uint32_t st5;
};

struct alignas(8) Outer4GPU {
    int16_t c2, c3, c4, c5;
};

struct alignas(16) Surv6DGPU {
    int16_t c0, c1, c2, c3, c4, c5;
    uint16_t sg, sf;
};

#ifdef __cplusplus
extern "C" {
#endif

int mnt6_cuda_available();

// Returns number of survivors written to out_survs (<= max_out), or < 0 on CUDA error.
int mnt6_cuda_stage5b_sieve(
    const ProjIdealGPU* pg, int n_pg,
    const ProjIdealGPU* pf, int n_pf,
    const Outer4GPU* outers, int n_outers,
    int H0, int H1, int pad,
    uint32_t tg4, uint32_t tf4,
    Surv6DGPU* out_survs, int max_out,
    uint32_t* out_total_raw);


int mnt6_cuda_stage2_filter_device(
    const Surv6DGPU* d_survs, uint32_t n_survs,
    const int64_t basis[36],
    uint64_t q_lo, uint64_t q_hi, int q_side,
    int max_p_g_bits, int max_p_f_bits,
    Surv6DGPU* h_out, int max_out,
    uint32_t* out_n_nf_pass, uint32_t* out_n_ng_pass);

// Fused GPU Stage 1 (6D sieve) + GPU Stage 2 (exact N_f & N_g cofactorization filter).
// Returns number of doubly-smooth / CPU-verify survivors written to out_survs (<= max_out), or < 0 on CUDA error.
int mnt6_cuda_stage5b_sieve_and_filter(
    const ProjIdealGPU* pg, int n_pg,
    const ProjIdealGPU* pf, int n_pf,
    const Outer4GPU* outers, int n_outers,
    int H0, int H1, int pad,
    uint32_t tg4, uint32_t tf4,
    const int64_t basis[36],
    uint64_t q_lo, uint64_t q_hi, int q_side,
    int max_p_g_bits, int max_p_f_bits,
    Surv6DGPU* out_survs, int max_out,
    uint32_t* out_total_raw,
    uint32_t* out_n_nf_pass,
    uint32_t* out_n_ng_pass);

#ifdef __cplusplus
}
#endif

