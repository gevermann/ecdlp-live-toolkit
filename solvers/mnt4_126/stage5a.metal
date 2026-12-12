// Clean-room MIT Apple Metal compute shader for MNT4-126 Stage-5A degree-3 norm smoothness scoring.
// Pure lockstep integer arithmetic using Barrett reduction (zero hardware % divisions):
// each GPU thread evaluates N_f(v) mod p across N_PRIMES f-side split primes in constant memory
// and emits vectors whose remaining bit-length (log2(|N_f(v)|) - sum log2(p)) <= max_rem.

#include <metal_stdlib>
using namespace metal;

struct SplitPrime {
    uint32_t p;
    float log2p;
    uint64_t barrett; // floor(2^64 / p)
};

struct ScoreParams {
    uint32_t n_vecs;
    uint32_t n_primes;
    uint32_t max_out;
    float max_rem;
};

static inline uint32_t barrett_mod(uint64_t x, uint32_t p, uint64_t mu) {
    uint64_t q = mulhi(x, mu);
    uint64_t r = x - q * (uint64_t)p;
    if (r >= p) r -= p;
    if (r >= p) r -= p;
    return (uint32_t)r;
}

static inline void k2m_f(float a0, float a1, float b0, float b1, thread float &r0, thread float &r1) {
    r0 = a0 * b0 + 7.0f * a1 * b1;
    r1 = a0 * b1 + a1 * b0 + a1 * b1;
}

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

static inline void km32b(uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1,
                         uint32_t p, uint64_t mu, thread uint32_t &r0, thread uint32_t &r1) {
    uint64_t t0 = (uint64_t)a0 * b0 + 7ULL * (uint64_t)a1 * b1;
    uint64_t t1 = (uint64_t)a0 * b1 + (uint64_t)a1 * b0 + (uint64_t)a1 * b1;
    r0 = barrett_mod(t0, p, mu);
    r1 = barrett_mod(t1, p, mu);
}

static inline uint32_t nf_deg3_mod_p_b(const thread int64_t v[8], uint32_t p, uint64_t mu) {
    uint32_t a[8];
    for (int i = 0; i < 8; i++) {
        int64_t vi = v[i];
        if (vi >= 0) {
            a[i] = barrett_mod((uint64_t)vi, p, mu);
        } else {
            uint32_t r = barrett_mod((uint64_t)(-vi), p, mu);
            a[i] = r ? (p - r) : 0u;
        }
    }
    uint32_t c00, c01, t0, t1, t2, t3, c10, c11, c20, c21, c30, c31;
    km32b(a[0], a[1], a[0], a[1], p, mu, c00, c01);
    km32b(a[0], a[1], a[4], a[5], p, mu, t0, t1);
    km32b(a[2], a[3], a[2], a[3], p, mu, t2, t3);
    c10 = barrett_mod((uint64_t)(2u * t0 + p - t2), p, mu);
    c11 = barrett_mod((uint64_t)(2u * t1 + p - t3), p, mu);
    km32b(a[4], a[5], a[4], a[5], p, mu, t0, t1);
    km32b(a[2], a[3], a[6], a[7], p, mu, t2, t3);
    c20 = barrett_mod((uint64_t)(t0 + 2u * (p - t2)), p, mu);
    c21 = barrett_mod((uint64_t)(t1 + 2u * (p - t3)), p, mu);
    km32b(a[6], a[7], a[6], a[7], p, mu, t0, t1);
    c30 = t0 ? (p - t0) : 0u;
    c31 = t1 ? (p - t1) : 0u;
    uint32_t tau0 = barrett_mod(17ULL, p, mu);
    uint32_t tau1 = barrett_mod((uint64_t)(p - barrett_mod(5ULL, p, mu)), p, mu);
    uint32_t tau20 = barrett_mod(464ULL, p, mu);
    uint32_t tau21 = barrett_mod((uint64_t)(p - barrett_mod(145ULL, p, mu)), p, mu);
    uint32_t tau30 = barrett_mod(12963ULL, p, mu);
    uint32_t tau31 = barrett_mod((uint64_t)(p - barrett_mod(4060ULL, p, mu)), p, mu);
    uint32_t u0, u1, w0, w1, z0, z1;
    km32b(c20, c21, tau20, tau21, p, mu, u0, u1);
    km32b(c30, c31, tau30, tau31, p, mu, w0, w1);
    km32b(c20, c21, tau0, tau1, p, mu, z0, z1);
    uint32_t p00 = barrett_mod((uint64_t)(c00 + p - u0 + w0), p, mu);
    uint32_t p01 = barrett_mod((uint64_t)(c01 + p - u1 + w1), p, mu);
    uint32_t p10 = barrett_mod((uint64_t)(c10 + p - z0), p, mu);
    uint32_t p11 = barrett_mod((uint64_t)(c11 + p - z1), p, mu);
    km32b(p00, p01, p00, p01, p, mu, t0, t1);
    km32b(p00, p01, p10, p11, p, mu, u0, u1);
    km32b(u0, u1, tau0, tau1, p, mu, w0, w1);
    km32b(p10, p11, p10, p11, p, mu, u0, u1);
    km32b(u0, u1, tau20, tau21, p, mu, z0, z1);
    uint32_t n0 = barrett_mod((uint64_t)(t0 + p - w0 + z0), p, mu);
    uint32_t n1 = barrett_mod((uint64_t)(t1 + p - w1 + z1), p, mu);
    uint32_t m7 = barrett_mod((uint64_t)(p - barrett_mod(7ULL, p, mu)), p, mu);
    uint64_t val = (uint64_t)n0 * n0 + (uint64_t)n0 * n1 + (uint64_t)m7 * n1 * n1;
    return barrett_mod(val, p, mu);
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
        if (nf_deg3_mod_p_b(v, primes[i].p, primes[i].barrett) == 0u) {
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

struct EnumParams {
    uint32_t n_bases;
    uint32_t n_combos;
    uint32_t n_primes;
    uint32_t max_out;
    float max_nb;
    float max_rem;
};

kernel void stage5a_enum_score_kernel(
    device const int64_t *bases        [[buffer(0)]], // n_bases * 49: (gid, rows[0..5][0..7])
    constant int8_t *combos            [[buffer(1)]], // n_combos * 6
    constant SplitPrime *primes        [[buffer(2)]],
    constant EnumParams &P             [[buffer(3)]],
    device int64_t *out_vecs           [[buffer(4)]], // max_out * 9: (gid, v[0..7])
    device atomic_uint *out_count      [[buffer(5)]],
    uint tid                           [[thread_position_in_grid]]
) {
    uint32_t total = P.n_bases * P.n_combos;
    if (tid >= total) return;
    uint32_t bidx = tid / P.n_combos;
    uint32_t cidx = tid - bidx * P.n_combos;
    device const int64_t *bp = bases + (size_t)bidx * 49;
    constant int8_t *c = combos + (size_t)cidx * 6;

    int64_t v[8];
    for (int t = 0; t < 8; t++) {
        int64_t acc = 0;
        for (int r = 0; r < 6; r++) {
            int8_t cr = c[r];
            if (cr != 0) acc += (int64_t)cr * bp[1 + r * 8 + t];
        }
        v[t] = acc;
    }
    if ((v[2] | v[3] | v[6] | v[7]) == 0LL) return;

    float nb = approx_nf_deg3_bits_f(v);
    if (nb > P.max_nb) return;

    float score = 0.0f;
    for (uint32_t i = 0; i < P.n_primes; i++) {
        if (nf_deg3_mod_p_b(v, primes[i].p, primes[i].barrett) == 0u) {
            score += primes[i].log2p;
        }
    }
    if (nb - score <= P.max_rem) {
        uint32_t slot = atomic_fetch_add_explicit(out_count, 1u, memory_order_relaxed);
        if (slot < P.max_out) {
            device int64_t *dst = out_vecs + (size_t)slot * 9;
            dst[0] = bp[0];
            for (int i = 0; i < 8; i++) dst[1 + i] = v[i];
        }
    }
}
