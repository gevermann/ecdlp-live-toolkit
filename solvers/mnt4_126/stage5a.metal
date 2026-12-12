// Clean-room MIT Apple Metal compute shader for MNT4-126 Stage-5A degree-3 norm smoothness scoring.
// Pure lockstep integer arithmetic: each GPU thread evaluates N_f(v) mod p across the first
// N_PRIMES f-side split primes (stored in constant memory) and emits vectors whose remaining
// bit-length (log2(|N_f(v)|) - sum log2(p)) is below max_rem into shared Unified Memory.

#include <metal_stdlib>
using namespace metal;

struct SplitPrime {
    uint32_t p;
    float log2p;
};

struct ScoreParams {
    uint32_t n_vecs;
    uint32_t n_primes;
    uint32_t max_out;
    float max_rem;
};

static inline void k2m_f(float a0, float a1, float b0, float b1, thread float &r0, thread float &r1) {
    r0 = a0 * b0 + 7.0f * a1 * b1;
    r1 = a0 * b1 + a1 * b0 + a1 * b1;
}

// Homogeneous degree-8 norm log2(|N_f(v)|), scaled by 2^-32 per coord to stay inside fp32 range.
static inline float approx_nf_deg3_bits_f(const thread int64_t v[8]) {
    const float S = 2.3283064365386963e-10f; // 2^-32
    float a[8];
    for (int i = 0; i < 8; i++) a[i] = (float)v[i] * S;
    float c00, c01, t0, t1, u0, u1, c10, c11, c20, c21, c30, c31;
    k2m_f(a[0], a[1], a[0], a[1], c00, c01);
    k2m_f(a[0], a[1], a[4], a[5], t0, t1);
    k2m_f(a[2], a[3], a[2], a[3], u0, u1);
    c10 = 2.0f * t0 - u0; c11 = 2.0f * t1 - u1;
    k2m_f(a[4], a[5], a[4], a[5], t0, t1);
    k2m_f(a[2], a[3], a[6], a[7], u0, u1);
    c20 = t0 - 2.0f * u0; c21 = t1 - 2.0f * u1;
    k2m_f(a[6], a[7], a[6], a[7], c30, c31);
    c30 = -c30; c31 = -c31;
    float t2c20, t2c21, t3c30, t3c31, tc20, tc21;
    k2m_f(c20, c21, 464.0f, -145.0f, t2c20, t2c21);
    k2m_f(c30, c31, 12963.0f, -4060.0f, t3c30, t3c31);
    k2m_f(c20, c21, 17.0f, -5.0f, tc20, tc21);
    float p00 = c00 - t2c20 + t3c30, p01 = c01 - t2c21 + t3c31;
    float p10 = c10 - tc20, p11 = c11 - tc21;
    float pp00, pp01, p01m0, p01m1, tp010, tp011, pp10, pp11, t2p10, t2p11;
    k2m_f(p00, p01, p00, p01, pp00, pp01);
    k2m_f(p00, p01, p10, p11, p01m0, p01m1);
    k2m_f(p01m0, p01m1, 17.0f, -5.0f, tp010, tp011);
    k2m_f(p10, p11, p10, p11, pp10, pp11);
    k2m_f(pp10, pp11, 464.0f, -145.0f, t2p10, t2p11);
    float n0 = pp00 - tp010 + t2p10, n1 = pp01 - tp011 + t2p11;
    float nf = fabs(n0 * n0 + n0 * n1 - 7.0f * n1 * n1);
    if (nf < 1e-30f || !isfinite(nf)) return 999.0f;
    return log2(nf) + 256.0f;
}

static inline void km32(uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1,
                        uint32_t p, thread uint32_t &r0, thread uint32_t &r1) {
    uint64_t t0 = (uint64_t)a0 * b0 + 7ULL * (uint64_t)a1 * b1;
    uint64_t t1 = (uint64_t)a0 * b1 + (uint64_t)a1 * b0 + (uint64_t)a1 * b1;
    r0 = (uint32_t)(t0 % p);
    r1 = (uint32_t)(t1 % p);
}

static inline uint32_t nf_deg3_mod_p(const thread int64_t v[8], uint32_t p) {
    uint32_t a[8];
    int64_t sp = (int64_t)p;
    for (int i = 0; i < 8; i++) {
        int64_t r = v[i] % sp;
        a[i] = (uint32_t)(r < 0 ? r + sp : r);
    }
    uint32_t c00, c01, t0, t1, t2, t3, c10, c11, c20, c21, c30, c31;
    km32(a[0], a[1], a[0], a[1], p, c00, c01);
    km32(a[0], a[1], a[4], a[5], p, t0, t1);
    km32(a[2], a[3], a[2], a[3], p, t2, t3);
    c10 = (2u * t0 + p - t2) % p;
    c11 = (2u * t1 + p - t3) % p;
    km32(a[4], a[5], a[4], a[5], p, t0, t1);
    km32(a[2], a[3], a[6], a[7], p, t2, t3);
    c20 = (t0 + 2u * (p - t2)) % p;
    c21 = (t1 + 2u * (p - t3)) % p;
    km32(a[6], a[7], a[6], a[7], p, t0, t1);
    c30 = (p - t0) % p;
    c31 = (p - t1) % p;
    uint32_t tau0 = 17u % p, tau1 = (p - (5u % p)) % p;
    uint32_t tau20 = 464u % p, tau21 = (p - (145u % p)) % p;
    uint32_t tau30 = 12963u % p, tau31 = (p - (4060u % p)) % p;
    uint32_t u0, u1, w0, w1, z0, z1;
    km32(c20, c21, tau20, tau21, p, u0, u1);
    km32(c30, c31, tau30, tau31, p, w0, w1);
    km32(c20, c21, tau0, tau1, p, z0, z1);
    uint32_t p00 = (c00 + p - u0 + w0) % p;
    uint32_t p01 = (c01 + p - u1 + w1) % p;
    uint32_t p10 = (c10 + p - z0) % p;
    uint32_t p11 = (c11 + p - z1) % p;
    km32(p00, p01, p00, p01, p, t0, t1);
    km32(p00, p01, p10, p11, p, u0, u1);
    km32(u0, u1, tau0, tau1, p, w0, w1);
    km32(p10, p11, p10, p11, p, u0, u1);
    km32(u0, u1, tau20, tau21, p, z0, z1);
    uint32_t n0 = (t0 + p - w0 + z0) % p;
    uint32_t n1 = (t1 + p - w1 + z1) % p;
    uint64_t val = (uint64_t)n0 * n0 + (uint64_t)n0 * n1 + (uint64_t)(p - (7u % p)) * n1 * n1;
    return (uint32_t)(val % p);
}

kernel void stage5a_score_kernel(
    device const int64_t *in_vecs      [[buffer(0)]], // n_vecs * 9: (gid, v[0..7])
    constant SplitPrime *primes        [[buffer(1)]],
    constant ScoreParams &P            [[buffer(2)]],
    device int64_t *out_vecs           [[buffer(3)]], // max_out * 9: surviving (gid, v[0..7])
    device atomic_uint *out_count      [[buffer(4)]],
    uint gid                           [[thread_position_in_grid]]
) {
    if (gid >= P.n_vecs) return;
    device const int64_t *src = in_vecs + (size_t)gid * 9;
    int64_t v[8];
    for (int i = 0; i < 8; i++) v[i] = src[1 + i];

    float nb = approx_nf_deg3_bits_f(v);
    if (nb > 292.0f) return;

    float score = 0.0f;
    for (uint32_t i = 0; i < P.n_primes; i++) {
        uint32_t p = primes[i].p;
        if (nf_deg3_mod_p(v, p) == 0u) {
            score += primes[i].log2p;
        }
    }
    if (nb - score <= P.max_rem) {
        uint32_t slot = atomic_fetch_add_explicit(out_count, 1u, memory_order_relaxed);
        if (slot < P.max_out) {
            device int64_t *dst = out_vecs + (size_t)slot * 9;
            dst[0] = src[0];
            for (int i = 0; i < 8; i++) dst[1 + i] = v[i];
        }
    }
}
