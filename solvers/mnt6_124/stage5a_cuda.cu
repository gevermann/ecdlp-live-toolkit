// Clean-room MIT CUDA Stage-5A degree-3 norm enumeration, Barrett smoothness pre-filter,
// and multi-limb (256/384-bit) CIOS Montgomery Pollard-rho + Stage-1 Suyama ECM cofactorizer
// for MNT6-124 (K_{3,7} + Phi_8, tau=1).
//
// Build (via Makefile):
//   make -C solvers/mnt6_124 USE_CUDA=1 SM=120
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <vector>

#ifndef USE_CUDA
#define USE_CUDA 1
#endif
#include "mnt6_cuda.h"

using u8  = uint8_t;
using u32 = uint32_t;
using u64 = uint64_t;
using i64 = int64_t;

// ============================================================================
// Part 1: Stage-5A 12D Combo Enumeration, Dynamic-Scaled N_f, 2-Tier Barrett
// ============================================================================

struct SplitPrime6_C {
    u32 p;
    float log2p;
    u64 barrett; // floor(2^64 / p) for odd p >= 3
};

struct EnumParams6_C {
    u32 n_bases;
    u32 n_combos;
    u32 n_primes;
    u32 max_out;
    float max_nb;
    float max_rem;
};

__constant__ SplitPrime6_C c_primes[512];
__constant__ int8_t c_combos[512 * 12];

__device__ __forceinline__ u32 barrett_mod_c(u64 x, u32 p, u64 mu) {
    u64 q = __umul64hi(x, mu);
    u64 r = x - q * (u64)p;
    if (r >= p) r -= p;
    if (r >= p) r -= p;
    return (u32)r;
}

// K_3 = Q[w]/(w^3 + w^2 - 2w - 1) multiplication in float
__device__ __forceinline__ void k3_mul_f_c(
    const float a[3], const float b[3], float out[3]
) {
    float t0 = a[0] * b[0];
    float t1 = a[0] * b[1] + a[1] * b[0];
    float t2 = a[0] * b[2] + a[1] * b[1] + a[2] * b[0];
    float t3 = a[1] * b[2] + a[2] * b[1];
    float t4 = a[2] * b[2];
    out[0] = t0 + t3 - t4;
    out[1] = t1 + 2.0f * t3 - t4;
    out[2] = t2 - t3 + 3.0f * t4;
}

__device__ __forceinline__ float k3_norm_f_c(const float r[3]) {
    float m10 = r[2];
    float m11 = r[0] + 2.0f * r[2];
    float m12 = r[1] - r[2];
    float m20 = m12;
    float m21 = 2.0f * r[1] - r[2];
    float m22 = r[0] - r[1] + 3.0f * r[2];
    float d0 = m11 * m22 - m12 * m21;
    float d1 = m10 * m22 - m12 * m20;
    float d2 = m10 * m21 - m11 * m20;
    return fabsf(r[0] * d0 - r[1] * d1 + r[2] * d2);
}

// Dynamic-exponent-scaled degree-12 norm estimator log2(N_f(v))
__device__ __forceinline__ float approx_nf_deg3_bits_c(const i64 v[12]) {
    u64 m = 0ULL;
    #pragma unroll
    for (int i = 0; i < 12; i++) {
        u64 av = (v[i] < 0) ? (0ULL - (u64)v[i]) : (u64)v[i];
        if (av > m) m = av;
    }
    if (m == 0ULL) return 0.0f;
    int e_c = 63 - __clzll(m);
    float scale = ldexpf(1.0f, -e_c);

    float c0[3], c1[3], c2[3], c3[3];
    #pragma unroll
    for (int i = 0; i < 3; i++) {
        c0[i] = (float)v[i] * scale;
        c1[i] = (float)v[3 + i] * scale;
        c2[i] = (float)v[6 + i] * scale;
        c3[i] = (float)v[9 + i] * scale;
    }

    float c00[3], c22[3], c02[3], c11[3], c33[3], c13[3];
    k3_mul_f_c(c0, c0, c00);
    k3_mul_f_c(c2, c2, c22);
    k3_mul_f_c(c0, c2, c02);
    k3_mul_f_c(c1, c1, c11);
    k3_mul_f_c(c3, c3, c33);
    k3_mul_f_c(c1, c3, c13);

    float u0[3], u1[3];
    #pragma unroll
    for (int i = 0; i < 3; i++) {
        float a0 = c00[i] - 17.0f * c22[i];
        float a1 = 2.0f * c02[i] + 8.0f * c22[i];
        float b0 = c11[i] - 17.0f * c33[i];
        float b1 = 2.0f * c13[i] + 8.0f * c33[i];
        u0[i] = a0 + 17.0f * b1;
        u1[i] = a1 - b0 - 8.0f * b1;
    }

    float u00[3], u01[3], u11[3], res[3];
    k3_mul_f_c(u0, u0, u00);
    k3_mul_f_c(u0, u1, u01);
    k3_mul_f_c(u1, u1, u11);
    #pragma unroll
    for (int i = 0; i < 3; i++) {
        res[i] = u00[i] + 8.0f * u01[i] + 17.0f * u11[i];
    }
    float nf = k3_norm_f_c(res);
    if (!isfinite(nf)) return 999.0f;
    if (nf < 1e-36f) nf = 1e-36f;
    return log2f(nf) + 12.0f * (float)e_c;
}

// K_3 multiplication mod p (p odd, p < 2^16). Inputs < p, outputs < p.
__device__ __forceinline__ void k3_mul_mod_c(
    const u32 a[3], const u32 b[3], u32 p, u64 mu, u32 out[3]
) {
    u64 t0 = (u64)a[0] * b[0];
    u64 t1 = (u64)a[0] * b[1] + (u64)a[1] * b[0];
    u64 t2 = (u64)a[0] * b[2] + (u64)a[1] * b[1] + (u64)a[2] * b[0];
    u64 t3 = (u64)a[1] * b[2] + (u64)a[2] * b[1];
    u64 t4 = (u64)a[2] * b[2];
    u64 p2 = (u64)p * (u64)p; // < 2^32
    // All subtractions guarded: t4 < p^2 and t3 < 2*p^2
    u64 s0 = t0 + t3 + p2 - t4;
    u64 s1 = t1 + 2ULL * t3 + p2 - t4;
    u64 s2 = t2 + 2ULL * p2 - t3 + 3ULL * t4;
    out[0] = barrett_mod_c(s0, p, mu);
    out[1] = barrett_mod_c(s1, p, mu);
    out[2] = barrett_mod_c(s2, p, mu);
}

// K_3 norm mod p (p odd, p < 2^16). Inputs < p, output < p.
__device__ __forceinline__ u32 k3_norm_mod_c(const u32 r[3], u32 p, u64 mu) {
    u32 m10 = r[2];
    u32 m11 = barrett_mod_c((u64)r[0] + 2ULL * (u64)r[2], p, mu);
    u32 m12 = (r[1] >= r[2]) ? (r[1] - r[2]) : (r[1] + p - r[2]);
    u32 m20 = m12;
    u32 m21 = barrett_mod_c(2ULL * (u64)r[1] + (u64)(p - r[2]), p, mu);
    u32 m22 = barrett_mod_c((u64)r[0] + (u64)(p - r[1]) + 3ULL * (u64)r[2], p, mu);

    u32 d0 = barrett_mod_c((u64)m11 * m22 + (u64)m12 * (p - m21), p, mu);
    u32 d1 = barrett_mod_c((u64)m10 * m22 + (u64)m12 * (p - m20), p, mu);
    u32 d2 = barrett_mod_c((u64)m10 * m21 + (u64)m11 * (p - m20), p, mu);
    return barrett_mod_c((u64)r[0] * d0 + (u64)r[1] * (p - d1) + (u64)r[2] * d2, p, mu);
}

// Exact N_f(v) mod p for p == 2 (explicit bitmask path) or odd p < 2^16 (Barrett).
__device__ __forceinline__ u32 nf_deg3_mod_p_c(const i64 v[12], u32 p, u64 mu) {
    if (p == 2u) {
        // Over F_2: f(Z) = (Z+1)^4 and w^3+w^2+1 is irreducible over F_2.
        // Thus 2 | N_f(C) iff c0 + c1 + c2 + c3 == 0 mod 2 in K_3.
        u32 s0 = (u32)((v[0] ^ v[3] ^ v[6] ^ v[9]) & 1LL);
        u32 s1 = (u32)((v[1] ^ v[4] ^ v[7] ^ v[10]) & 1LL);
        u32 s2 = (u32)((v[2] ^ v[5] ^ v[8] ^ v[11]) & 1LL);
        return (s0 | s1 | s2);
    }

    u32 a[12];
    #pragma unroll
    for (int i = 0; i < 12; i++) {
        i64 vi = v[i];
        if (vi >= 0) {
            a[i] = barrett_mod_c((u64)vi, p, mu);
        } else {
            u32 r = barrett_mod_c(0ULL - (u64)vi, p, mu);
            a[i] = r ? (p - r) : 0u;
        }
    }

    const u32 *c0 = a;
    const u32 *c1 = a + 3;
    const u32 *c2 = a + 6;
    const u32 *c3 = a + 9;

    u32 c00[3], c22[3], c02[3], c11[3], c33[3], c13[3];
    k3_mul_mod_c(c0, c0, p, mu, c00);
    k3_mul_mod_c(c2, c2, p, mu, c22);
    k3_mul_mod_c(c0, c2, p, mu, c02);
    k3_mul_mod_c(c1, c1, p, mu, c11);
    k3_mul_mod_c(c3, c3, p, mu, c33);
    k3_mul_mod_c(c1, c3, p, mu, c13);

    u32 u0[3], u1[3];
    #pragma unroll
    for (int i = 0; i < 3; i++) {
        u32 a0 = barrett_mod_c((u64)c00[i] + 17ULL * (u64)(p - c22[i]), p, mu);
        u32 a1 = barrett_mod_c(2ULL * (u64)c02[i] + 8ULL * (u64)c22[i], p, mu);
        u32 b0 = barrett_mod_c((u64)c11[i] + 17ULL * (u64)(p - c33[i]), p, mu);
        u32 b1 = barrett_mod_c(2ULL * (u64)c13[i] + 8ULL * (u64)c33[i], p, mu);
        u0[i] = barrett_mod_c((u64)a0 + 17ULL * (u64)b1, p, mu);
        u1[i] = barrett_mod_c((u64)a1 + (u64)(p - b0) + 8ULL * (u64)(p - b1), p, mu);
    }

    u32 u00[3], u01[3], u11[3], res[3];
    k3_mul_mod_c(u0, u0, p, mu, u00);
    k3_mul_mod_c(u0, u1, p, mu, u01);
    k3_mul_mod_c(u1, u1, p, mu, u11);
    #pragma unroll
    for (int i = 0; i < 3; i++) {
        res[i] = barrett_mod_c((u64)u00[i] + 8ULL * (u64)u01[i] + 17ULL * (u64)u11[i], p, mu);
    }
    return k3_norm_mod_c(res, p, mu);
}

__global__ void stage5a_enum_score_cuda_kernel(
    const i64 *__restrict__ bases,
    EnumParams6_C P,
    i64 *__restrict__ out_vecs,
    u32 *__restrict__ out_count
) {
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    u32 total = P.n_bases * P.n_combos;
    if (tid >= total) return;
    u32 bidx = tid / P.n_combos;
    u32 cidx = tid - bidx * P.n_combos;
    const i64 *bp = bases + (size_t)bidx * 145;
    const int8_t *c = c_combos + (size_t)cidx * 12;

    i64 v[12];
    #pragma unroll
    for (int t = 0; t < 12; t++) {
        i64 acc = 0;
        #pragma unroll
        for (int r = 0; r < 12; r++) {
            int8_t cr = c[r];
            if (cr != 0) acc += (i64)cr * bp[1 + r * 12 + t];
        }
        v[t] = acc;
    }
    // Reject if odd-Z coordinates (c1 = v[3..5], c3 = v[9..11]) are all zero
    if ((v[3] | v[4] | v[5] | v[9] | v[10] | v[11]) == 0LL) return;

    float nb = approx_nf_deg3_bits_c(v);
    if (nb > P.max_nb) return;

    float score = 0.0f;
    u32 tier1 = (P.n_primes < 64u) ? P.n_primes : 64u;
    for (u32 i = 0; i < tier1; i++) {
        if (nf_deg3_mod_p_c(v, c_primes[i].p, c_primes[i].barrett) == 0u) {
            score += c_primes[i].log2p;
        }
    }
    if (nb - score > P.max_rem + 24.0f) return;

    for (u32 i = tier1; i < P.n_primes; i++) {
        if (nf_deg3_mod_p_c(v, c_primes[i].p, c_primes[i].barrett) == 0u) {
            score += c_primes[i].log2p;
        }
    }
    if (nb - score <= P.max_rem) {
        u32 slot = atomicAdd(out_count, 1u);
        if (slot < P.max_out) {
            i64 *dst = out_vecs + (size_t)slot * 13;
            dst[0] = bp[0];
            #pragma unroll
            for (int i = 0; i < 12; i++) dst[1 + i] = v[i];
        }
    }
}

namespace {
std::once_flag g_s5a_once;
int g_s5a_ok = 0;
u32 g_s5a_n_primes = 0;
u32 g_s5a_n_combos = 0;
std::mutex g_s5a_mtx;
i64 *g_d_bases = nullptr;
i64 *g_d_out5a = nullptr;
u32 *g_d_cnt5a = nullptr;
size_t g_bases_cap = 0, g_out5a_cap = 0;

static u64 powmod64_h(u64 a, u64 e, u64 m) {
    u64 r = 1ULL % m;
    a %= m;
    while (e) {
        if (e & 1ULL) r = (u64)((__uint128_t)r * a % m);
        a = (u64)((__uint128_t)a * a % m);
        e >>= 1;
    }
    return r;
}

static i64 sqrt_mod64_h(u64 a, u64 p) {
    a %= p;
    if (a == 0) return 0;
    if (p == 2) return (i64)a;
    if (powmod64_h(a, (p - 1ULL) >> 1, p) != 1ULL) return -1;
    if ((p & 3ULL) == 3ULL) return (i64)powmod64_h(a, (p + 1ULL) >> 2, p);
    u64 q = p - 1ULL;
    int s = 0;
    while ((q & 1ULL) == 0ULL) { q >>= 1; s++; }
    u64 z = 2ULL;
    while (powmod64_h(z, (p - 1ULL) >> 1, p) != p - 1ULL) z++;
    u64 m = (u64)s;
    u64 c = powmod64_h(z, q, p);
    u64 t = powmod64_h(a, q, p);
    u64 r = powmod64_h(a, (q + 1ULL) >> 1, p);
    while (t != 1ULL) {
        u64 i = 1ULL, tt = (u64)((__uint128_t)t * t % p);
        while (tt != 1ULL) { tt = (u64)((__uint128_t)tt * tt % p); i++; }
        u64 b = powmod64_h(c, 1ULL << (m - i - 1ULL), p);
        m = i;
        c = (u64)((__uint128_t)b * b % p);
        t = (u64)((__uint128_t)t * c % p);
        r = (u64)((__uint128_t)r * b % p);
    }
    return (i64)r;
}

// Primes dividing degree-1 f-side ideals: {2, 7, 17} and primes p < 2^16 with
// p == 1, 6 (mod 7), p == 1 (mod 4), and at least one of 4 +/- i a square mod p.
static bool is_f_split_6_h(u64 p) {
    if (p == 2ULL || p == 7ULL || p == 17ULL) return true;
    u64 r7 = p % 7ULL;
    if (r7 != 1ULL && r7 != 6ULL) return false;
    if ((p & 3ULL) != 1ULL) return false;
    if (powmod64_h(17ULL % p, (p - 1ULL) >> 1, p) != 1ULL) return true;
    i64 im = sqrt_mod64_h(p - 1ULL, p);
    if (im <= 0) return false;
    u64 c4p = (4ULL + (u64)im) % p;
    return powmod64_h(c4p, (p - 1ULL) >> 1, p) == 1ULL;
}

void init_cuda_5a() {
    std::call_once(g_s5a_once, []() {
        int ndev = 0;
        if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) return;

        // Build up to 512 f-split primes < 2^16: {2, 7, 17} followed by smallest f-split primes
        std::vector<SplitPrime6_C> ps;
        ps.reserve(512);
        auto push_prime = [&](u32 p) {
            u64 mu = (p == 2u) ? 0ULL : (u64)(((__uint128_t)1 << 64) / p);
            ps.push_back({p, std::log2f((float)p), mu});
        };
        push_prime(2u);
        push_prime(7u);
        push_prime(17u);

        const u32 LIM = 65535u;
        std::vector<u8> is_p(LIM + 1, 1);
        is_p[0] = is_p[1] = 0;
        for (u32 i = 2; i * i <= LIM; i++) {
            if (is_p[i]) {
                for (u32 j = i * i; j <= LIM; j += i) is_p[j] = 0;
            }
        }
        for (u32 p = 3; p <= LIM && ps.size() < 512; p++) {
            if (!is_p[p] || p == 7u || p == 17u) continue;
            if (is_f_split_6_h(p)) push_prime(p);
        }
        g_s5a_n_primes = (u32)ps.size();

        // Build 512 small linear combinations of the 12 LLL rows:
        //   12 singletons e_i
        //  132 pairs e_i +/- e_j
        //  112 weighted pairs 2*e_i +/- e_j (i, j < 8, i != j)
        //  224 triples e_i +/- e_j +/- e_k (i < j < k < 8)
        //   32 extra weighted pairs 2*e_i +/- e_j (i < 8, j in {8, 9}) -> 512 total
        std::vector<int8_t> combos;
        combos.reserve(512 * 12);
        auto push_c = [&](const int8_t r[12]) {
            if (combos.size() >= 512 * 12) return;
            for (int k = 0; k < 12; k++) combos.push_back(r[k]);
        };
        for (int i = 0; i < 12; i++) {
            int8_t r[12] = {};
            r[i] = 1;
            push_c(r);
        }
        for (int i = 0; i < 12; i++) {
            for (int j = i + 1; j < 12; j++) {
                int8_t r[12] = {};
                r[i] = 1; r[j] = 1;  push_c(r);
                r[i] = 1; r[j] = -1; push_c(r);
            }
        }
        for (int i = 0; i < 8; i++) {
            for (int j = 0; j < 8; j++) {
                if (i == j) continue;
                int8_t r[12] = {};
                r[i] = 2; r[j] = 1;  push_c(r);
                r[i] = 2; r[j] = -1; push_c(r);
            }
        }
        for (int i = 0; i < 8; i++) {
            for (int j = i + 1; j < 8; j++) {
                for (int k = j + 1; k < 8; k++) {
                    for (int s1 : {1, -1}) {
                        for (int s2 : {1, -1}) {
                            int8_t r[12] = {};
                            r[i] = 1; r[j] = (int8_t)s1; r[k] = (int8_t)s2;
                            push_c(r);
                        }
                    }
                }
            }
        }
        for (int i = 0; i < 8 && combos.size() < 512 * 12; i++) {
            for (int j = 8; j < 10 && combos.size() < 512 * 12; j++) {
                int8_t r[12] = {};
                r[i] = 2; r[j] = 1;  push_c(r);
                r[i] = 2; r[j] = -1; push_c(r);
            }
        }
        g_s5a_n_combos = (u32)(combos.size() / 12);

        if (cudaMemcpyToSymbol(c_primes, ps.data(), ps.size() * sizeof(SplitPrime6_C)) != cudaSuccess ||
            cudaMemcpyToSymbol(c_combos, combos.data(), combos.size() * sizeof(int8_t)) != cudaSuccess ||
            cudaMalloc(&g_d_cnt5a, sizeof(u32)) != cudaSuccess) {
            (void)cudaGetLastError();
            return;
        }
        g_s5a_ok = 1;
    });
}
} // namespace

extern "C" int mnt6_cuda_5a_available() {
    init_cuda_5a();
    return g_s5a_ok;
}

extern "C" int mnt6_cuda_5a_enum_score(
    const i64 *bases_in, int n_bases, float max_nb, float max_rem,
    int max_out, i64 *out_vecs
) {
    init_cuda_5a();
    if (!g_s5a_ok || !bases_in || !out_vecs || n_bases <= 0 || max_out <= 0) return -1;

    std::lock_guard<std::mutex> lk(g_s5a_mtx);
    size_t need_b = (size_t)n_bases * 145 * sizeof(i64);
    if (need_b > g_bases_cap) {
        if (g_d_bases) cudaFree(g_d_bases);
        g_bases_cap = std::max(need_b, (size_t)4096 * 145 * sizeof(i64));
        if (cudaMalloc(&g_d_bases, g_bases_cap) != cudaSuccess) {
            g_d_bases = nullptr; g_bases_cap = 0; (void)cudaGetLastError(); return -1;
        }
    }
    size_t need_o = (size_t)max_out * 13 * sizeof(i64);
    if (need_o > g_out5a_cap) {
        if (g_d_out5a) cudaFree(g_d_out5a);
        g_out5a_cap = std::max(need_o, (size_t)65536 * 13 * sizeof(i64));
        if (cudaMalloc(&g_d_out5a, g_out5a_cap) != cudaSuccess) {
            g_d_out5a = nullptr; g_out5a_cap = 0; (void)cudaGetLastError(); return -1;
        }
    }

    if (cudaMemcpy(g_d_bases, bases_in, need_b, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(g_d_cnt5a, 0, sizeof(u32)) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }

    EnumParams6_C P = {(u32)n_bases, g_s5a_n_combos, g_s5a_n_primes, (u32)max_out, max_nb, max_rem};
    u64 total = (u64)P.n_bases * (u64)P.n_combos;
    u32 block = 256u;
    u32 grid = (u32)((total + block - 1ULL) / block);
    stage5a_enum_score_cuda_kernel<<<grid, block>>>(g_d_bases, P, g_d_out5a, g_d_cnt5a);
    if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }

    u32 cnt = 0;
    if (cudaMemcpy(&cnt, g_d_cnt5a, sizeof(u32), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    int n = (int)std::min<u32>(cnt, (u32)max_out);
    if (n > 0) {
        if (cudaMemcpy(out_vecs, g_d_out5a, (size_t)n * 13 * sizeof(i64), cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void)cudaGetLastError();
            return -1;
        }
    }
    return n;
}

// ============================================================================
// Part 2: Templated 4-Limb (<=254-bit) & 6-Limb (<=382-bit) Cofactorization
//         CIOS Montgomery + Brent Pollard-rho + Stage-1 Suyama ECM
// ============================================================================

template <int L>
struct BigUint {
    u64 v[L];
};

template <int L>
__device__ __forceinline__ BigUint<L> bu_zero() {
    BigUint<L> r;
    #pragma unroll
    for (int i = 0; i < L; i++) r.v[i] = 0ULL;
    return r;
}

template <int L>
__device__ __forceinline__ BigUint<L> bu_one() {
    BigUint<L> r = bu_zero<L>();
    r.v[0] = 1ULL;
    return r;
}

template <int L>
__device__ __forceinline__ bool bu_is_zero(const BigUint<L> &a) {
    u64 acc = 0ULL;
    #pragma unroll
    for (int i = 0; i < L; i++) acc |= a.v[i];
    return acc == 0ULL;
}

template <int L>
__device__ __forceinline__ bool bu_is_one(const BigUint<L> &a) {
    if (a.v[0] != 1ULL) return false;
    u64 acc = 0ULL;
    #pragma unroll
    for (int i = 1; i < L; i++) acc |= a.v[i];
    return acc == 0ULL;
}

template <int L>
__device__ __forceinline__ bool bu_eq(const BigUint<L> &a, const BigUint<L> &b) {
    u64 diff = 0ULL;
    #pragma unroll
    for (int i = 0; i < L; i++) diff |= (a.v[i] ^ b.v[i]);
    return diff == 0ULL;
}

template <int L>
__device__ __forceinline__ bool bu_ge(const BigUint<L> &a, const BigUint<L> &b) {
    #pragma unroll
    for (int i = L - 1; i >= 0; i--) {
        if (a.v[i] != b.v[i]) return a.v[i] > b.v[i];
    }
    return true;
}

template <int L>
__device__ __forceinline__ BigUint<L> bu_add(const BigUint<L> &a, const BigUint<L> &b) {
    BigUint<L> r;
    u64 c = 0ULL;
    #pragma unroll
    for (int i = 0; i < L; i++) {
        u64 s1 = a.v[i] + b.v[i];
        u64 c1 = (s1 < a.v[i]) ? 1ULL : 0ULL;
        u64 s2 = s1 + c;
        u64 c2 = (s2 < s1) ? 1ULL : 0ULL;
        r.v[i] = s2;
        c = c1 + c2;
    }
    return r;
}

template <int L>
__device__ __forceinline__ BigUint<L> bu_sub(const BigUint<L> &a, const BigUint<L> &b) {
    BigUint<L> r;
    u64 br = 0ULL;
    #pragma unroll
    for (int i = 0; i < L; i++) {
        u64 d1 = a.v[i] - b.v[i];
        u64 b1 = (a.v[i] < b.v[i]) ? 1ULL : 0ULL;
        u64 d2 = d1 - br;
        u64 b2 = (d1 < br) ? 1ULL : 0ULL;
        r.v[i] = d2;
        br = b1 + b2;
    }
    return r;
}

template <int L>
__device__ __forceinline__ BigUint<L> bu_add_mod(
    const BigUint<L> &a, const BigUint<L> &b, const BigUint<L> &n
) {
    BigUint<L> s = bu_add(a, b);
    if (bu_ge(s, n)) s = bu_sub(s, n);
    return s;
}

template <int L>
__device__ __forceinline__ BigUint<L> bu_sub_mod(
    const BigUint<L> &a, const BigUint<L> &b, const BigUint<L> &n
) {
    return bu_ge(a, b) ? bu_sub(a, b) : bu_sub(bu_add(a, n), b);
}

template <int L>
__device__ __forceinline__ BigUint<L> bu_abs_diff(const BigUint<L> &a, const BigUint<L> &b) {
    return bu_ge(a, b) ? bu_sub(a, b) : bu_sub(b, a);
}

template <int L>
__device__ __forceinline__ BigUint<L> bu_shr1(const BigUint<L> &a) {
    BigUint<L> r;
    #pragma unroll
    for (int i = 0; i < L - 1; i++) {
        r.v[i] = (a.v[i] >> 1) | (a.v[i + 1] << 63);
    }
    r.v[L - 1] = a.v[L - 1] >> 1;
    return r;
}

template <int L>
__device__ __forceinline__ BigUint<L> bu_shr(const BigUint<L> &a, int k) {
    if (k <= 0) return a;
    BigUint<L> r = bu_zero<L>();
    if (k >= 64 * L) return r;
    int w = k >> 6;
    int b = k & 63;
    for (int i = 0; i < L - w; i++) {
        u64 lo = a.v[i + w] >> b;
        u64 hi = (b > 0 && i + w + 1 < L) ? (a.v[i + w + 1] << (64 - b)) : 0ULL;
        r.v[i] = lo | hi;
    }
    return r;
}

template <int L>
__device__ __forceinline__ BigUint<L> bu_shl(const BigUint<L> &a, int k) {
    if (k <= 0) return a;
    BigUint<L> r = bu_zero<L>();
    if (k >= 64 * L) return r;
    int w = k >> 6;
    int b = k & 63;
    for (int i = w; i < L; i++) {
        u64 hi = a.v[i - w] << b;
        u64 lo = (b > 0 && i - w - 1 >= 0) ? (a.v[i - w - 1] >> (64 - b)) : 0ULL;
        r.v[i] = hi | lo;
    }
    return r;
}

template <int L>
__device__ __forceinline__ int bu_ctz(const BigUint<L> &a) {
    #pragma unroll
    for (int i = 0; i < L; i++) {
        if (a.v[i] != 0ULL) return i * 64 + (__ffsll((long long)a.v[i]) - 1);
    }
    return 64 * L;
}

template <int L>
__device__ __forceinline__ BigUint<L> bu_gcd(BigUint<L> u, BigUint<L> v) {
    if (bu_is_zero(u)) return v;
    if (bu_is_zero(v)) return u;
    int su = bu_ctz(u);
    int sv = bu_ctz(v);
    int shift = (su < sv) ? su : sv;
    u = bu_shr(u, su);
    v = bu_shr(v, sv);
    while (!bu_eq(u, v)) {
        if (bu_ge(u, v)) {
            u = bu_sub(u, v);
            u = bu_shr(u, bu_ctz(u));
        } else {
            v = bu_sub(v, u);
            v = bu_shr(v, bu_ctz(v));
        }
    }
    return (shift > 0) ? bu_shl(u, shift) : u;
}

// Binary extended GCD mod odd n (< 2^(64*L - 2)).
// Returns true and sets inv_out = a^{-1} mod n if gcd(a, n) == 1.
// Returns false and sets gcd_out = gcd(a, n) > 1 otherwise.
template <int L>
__device__ __forceinline__ bool bu_modinv(
    const BigUint<L> &a, const BigUint<L> &n, BigUint<L> &inv_out, BigUint<L> &gcd_out
) {
    if (bu_is_zero(a)) {
        gcd_out = n;
        return false;
    }
    BigUint<L> u = a;
    BigUint<L> v = n;
    BigUint<L> x1 = bu_one<L>();
    BigUint<L> x2 = bu_zero<L>();

    while (!bu_is_zero(u)) {
        while ((u.v[0] & 1ULL) == 0ULL) {
            u = bu_shr1(u);
            if ((x1.v[0] & 1ULL) != 0ULL) x1 = bu_add(x1, n);
            x1 = bu_shr1(x1);
        }
        while ((v.v[0] & 1ULL) == 0ULL) {
            v = bu_shr1(v);
            if ((x2.v[0] & 1ULL) != 0ULL) x2 = bu_add(x2, n);
            x2 = bu_shr1(x2);
        }
        if (bu_ge(u, v)) {
            u = bu_sub(u, v);
            x1 = bu_sub_mod(x1, x2, n);
        } else {
            v = bu_sub(v, u);
            x2 = bu_sub_mod(x2, x1, n);
        }
    }
    if (bu_is_one(v)) {
        inv_out = x2;
        return true;
    }
    gcd_out = v;
    return false;
}

__device__ __forceinline__ void mac64(
    u64 x, u64 y, u64 z, u64 carry_in, u64 &sum_out, u64 &carry_out
) {
    u64 p_lo = y * z;
    u64 p_hi = __umul64hi(y, z);
    u64 s1 = x + p_lo;
    u64 c1 = (s1 < x) ? 1ULL : 0ULL;
    u64 s2 = s1 + carry_in;
    u64 c2 = (s2 < s1) ? 1ULL : 0ULL;
    sum_out = s2;
    carry_out = p_hi + c1 + c2;
}

// L-limb CIOS Montgomery multiplication: returns (a * b * 2^(-64*L)) mod n for odd n < 2^(64*L - 2).
template <int L>
__device__ __forceinline__ BigUint<L> mont_mul(
    const BigUint<L> &a, const BigUint<L> &b, const BigUint<L> &n, u64 n0inv
) {
    u64 t[L + 1];
    #pragma unroll
    for (int i = 0; i <= L; i++) t[i] = 0ULL;

    #pragma unroll
    for (int i = 0; i < L; i++) {
        u64 bi = b.v[i];
        u64 c = 0ULL;
        #pragma unroll
        for (int j = 0; j < L; j++) {
            mac64(t[j], a.v[j], bi, c, t[j], c);
        }
        t[L] += c;

        u64 m = t[0] * n0inv;
        u64 dummy = 0ULL;
        mac64(t[0], m, n.v[0], 0ULL, dummy, c);
        #pragma unroll
        for (int j = 1; j < L; j++) {
            mac64(t[j], m, n.v[j], c, t[j - 1], c);
        }
        t[L - 1] = t[L] + c;
        t[L] = 0ULL;
    }

    BigUint<L> res;
    #pragma unroll
    for (int i = 0; i < L; i++) res.v[i] = t[i];
    if (bu_ge(res, n)) res = bu_sub(res, n);
    return res;
}

template <int L>
__device__ __forceinline__ BigUint<L> bu_u64_mod(u64 val, const BigUint<L> &n) {
    bool small_n = (n.v[0] <= val);
    if (small_n) {
        #pragma unroll
        for (int i = 1; i < L; i++) {
            if (n.v[i] != 0ULL) { small_n = false; break; }
        }
    }
    if (small_n) val %= n.v[0];
    BigUint<L> r = bu_zero<L>();
    r.v[0] = val;
    return r;
}

template <int L>
__device__ __forceinline__ void ecm_xdbl(
    BigUint<L> &ox, BigUint<L> &oz,
    const BigUint<L> &px, const BigUint<L> &pz,
    const BigUint<L> &a24_m, const BigUint<L> &n, u64 n0inv
) {
    BigUint<L> s = bu_add_mod(px, pz, n);
    BigUint<L> d = bu_sub_mod(px, pz, n);
    BigUint<L> t1 = mont_mul(s, s, n, n0inv);
    BigUint<L> t2 = mont_mul(d, d, n, n0inv);
    BigUint<L> t3 = bu_sub_mod(t1, t2, n);
    ox = mont_mul(t1, t2, n, n0inv);
    BigUint<L> t4 = bu_add_mod(mont_mul(a24_m, t3, n, n0inv), t2, n);
    oz = mont_mul(t3, t4, n, n0inv);
}

template <int L>
__device__ __forceinline__ void ecm_xadd(
    BigUint<L> &ox, BigUint<L> &oz,
    const BigUint<L> &px, const BigUint<L> &pz,
    const BigUint<L> &qx, const BigUint<L> &qz,
    const BigUint<L> &dx, const BigUint<L> &dz,
    const BigUint<L> &n, u64 n0inv
) {
    BigUint<L> t1 = mont_mul(bu_add_mod(px, pz, n), bu_sub_mod(qx, qz, n), n, n0inv);
    BigUint<L> t2 = mont_mul(bu_sub_mod(px, pz, n), bu_add_mod(qx, qz, n), n, n0inv);
    BigUint<L> s1 = bu_add_mod(t1, t2, n);
    BigUint<L> s2 = bu_sub_mod(t1, t2, n);
    s1 = mont_mul(s1, s1, n, n0inv);
    s2 = mont_mul(s2, s2, n, n0inv);
    ox = mont_mul(dz, s1, n, n0inv);
    oz = mont_mul(dx, s2, n, n0inv);
}

template <int L>
__device__ __forceinline__ bool claim_and_write_factor(
    int cof_idx, const BigUint<L> &d,
    u32 *__restrict__ d_claimed,
    u64 *__restrict__ fac_out,
    u8 *__restrict__ ok_out
) {
    if (atomicCAS(&d_claimed[cof_idx], 0u, 1u) == 0u) {
        #pragma unroll
        for (int i = 0; i < L; i++) {
            fac_out[(size_t)cof_idx * L + i] = d.v[i];
        }
        ok_out[cof_idx] = 1u;
        return true;
    }
    return false;
}

template <int L>
__global__ void cofac_batch_kernel(
    const u64 *__restrict__ limbs_in,
    int count,
    u32 rho_steps,
    const u32 *__restrict__ ecm_powers,
    int n_powers,
    int ecm_curves,
    u32 *__restrict__ d_claimed,
    u64 *__restrict__ fac_out,
    u8 *__restrict__ ok_out
) {
    int curves = (ecm_curves > 0) ? ecm_curves : 1;
    u64 tid = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    if (tid >= (u64)count * (u64)curves) return;

    int cof_idx = (int)(tid / (u64)curves);
    int curve_idx = (int)(tid - (u64)cof_idx * (u64)curves);

    BigUint<L> n;
    #pragma unroll
    for (int i = 0; i < L; i++) {
        n.v[i] = limbs_in[(size_t)cof_idx * L + i];
    }

    // Trivial / small / even / out-of-range checks
    bool high_zero = true;
    #pragma unroll
    for (int i = 1; i < L; i++) {
        if (n.v[i] != 0ULL) { high_zero = false; break; }
    }
    if (high_zero && n.v[0] <= 3ULL) return;
    if ((n.v[0] & 1ULL) == 0ULL) {
        BigUint<L> two = bu_zero<L>();
        two.v[0] = 2ULL;
        claim_and_write_factor<L>(cof_idx, two, d_claimed, fac_out, ok_out);
        return;
    }
    if ((n.v[L - 1] >> 62) != 0ULL) return; // requires odd n < 2^(64*L - 2)
    if (atomicAdd(&d_claimed[cof_idx], 0u) != 0u) return;

    // n0inv = -n.v[0]^(-1) mod 2^64
    u64 inv = 1ULL;
    #pragma unroll
    for (int i = 0; i < 6; i++) inv *= 2ULL - n.v[0] * inv;
    u64 n0inv = 0ULL - inv;

    // R = 2^(64*L) mod n, R^2 = 2^(128*L) mod n
    BigUint<L> rmod = bu_one<L>();
    for (int i = 0; i < 64 * L; i++) rmod = bu_add_mod(rmod, rmod, n);
    BigUint<L> r2 = rmod;
    for (int i = 0; i < 64 * L; i++) r2 = bu_add_mod(r2, r2, n);

    BigUint<L> one_bu = bu_one<L>();

    // Phase A: Brent Pollard-rho across all active curves (distinct c = 1 + curve_idx)
    if (rho_steps > 0u) {
        BigUint<L> two_m = bu_add_mod(rmod, rmod, n);
        BigUint<L> c_bu = bu_u64_mod<L>(1ULL + (u64)curve_idx, n);
        if (bu_is_zero(c_bu)) c_bu = one_bu;
        BigUint<L> c_m = mont_mul(c_bu, r2, n, n0inv);

        BigUint<L> x = two_m, y = two_m, ys = two_m;
        BigUint<L> q = rmod;
        BigUint<L> d = one_bu;
        u32 r = 1u, steps = 0u;

        while (bu_is_one(d) && steps < rho_steps) {
            x = y;
            for (u32 i = 0u; i < r; i++) {
                y = bu_add_mod(mont_mul(y, y, n, n0inv), c_m, n);
            }
            u32 k = 0u;
            while (k < r && bu_is_one(d) && steps < rho_steps) {
                ys = y;
                u32 lm = (r - k < 128u) ? (r - k) : 128u;
                for (u32 i = 0u; i < lm; i++) {
                    y = bu_add_mod(mont_mul(y, y, n, n0inv), c_m, n);
                    BigUint<L> diff = bu_abs_diff(x, y);
                    q = mont_mul(q, diff, n, n0inv);
                }
                d = bu_gcd(q, n);
                k += lm;
                steps += lm;
                if (atomicAdd(&d_claimed[cof_idx], 0u) != 0u) return;
            }
            r <<= 1;
        }

        if (bu_eq(d, n)) {
            for (u32 bt = 0u; bt < 256u; bt++) {
                ys = bu_add_mod(mont_mul(ys, ys, n, n0inv), c_m, n);
                BigUint<L> diff = bu_abs_diff(x, ys);
                d = bu_gcd(diff, n);
                if (!bu_is_one(d)) break;
            }
        }

        if (!bu_is_one(d) && !bu_eq(d, n)) {
            claim_and_write_factor<L>(cof_idx, d, d_claimed, fac_out, ok_out);
            return;
        }
    }

    if (ecm_curves <= 0 || n_powers <= 0) return;
    if (atomicAdd(&d_claimed[cof_idx], 0u) != 0u) return;

    // Phase B: Stage-1 Montgomery ECM with Suyama parametrization
    u64 sigma = 6ULL + (u64)curve_idx * 7ULL + (n.v[0] & 31ULL);
    BigUint<L> sig_m = mont_mul(bu_u64_mod<L>(sigma, n), r2, n, n0inv);
    BigUint<L> five_m = mont_mul(bu_u64_mod<L>(5ULL, n), r2, n, n0inv);

    // u = sigma^2 - 5, v = 4 * sigma
    BigUint<L> u_m = bu_sub_mod(mont_mul(sig_m, sig_m, n, n0inv), five_m, n);
    BigUint<L> v_m = bu_add_mod(sig_m, sig_m, n);
    v_m = bu_add_mod(v_m, v_m, n);

    // x1 = u^3, z1 = v^3
    BigUint<L> x1_m = mont_mul(mont_mul(u_m, u_m, n, n0inv), u_m, n, n0inv);
    BigUint<L> z1_m = mont_mul(mont_mul(v_m, v_m, n, n0inv), v_m, n, n0inv);

    // denom = 16 * x1 * v
    BigUint<L> xv_m = mont_mul(x1_m, v_m, n, n0inv);
    BigUint<L> denom_m = bu_add_mod(xv_m, xv_m, n); // 2
    denom_m = bu_add_mod(denom_m, denom_m, n);      // 4
    denom_m = bu_add_mod(denom_m, denom_m, n);      // 8
    denom_m = bu_add_mod(denom_m, denom_m, n);      // 16
    BigUint<L> denom_norm = mont_mul(denom_m, one_bu, n, n0inv);

    BigUint<L> denom_inv_norm, g_den;
    if (!bu_modinv(denom_norm, n, denom_inv_norm, g_den)) {
        if (!bu_is_one(g_den) && !bu_eq(g_den, n)) {
            claim_and_write_factor<L>(cof_idx, g_den, d_claimed, fac_out, ok_out);
        }
        return;
    }
    BigUint<L> denom_inv_m = mont_mul(denom_inv_norm, r2, n, n0inv);

    // num = (v - u)^3 * (3*u + v), a24 = num * denom^{-1} mod n
    BigUint<L> dvu_m = bu_sub_mod(v_m, u_m, n);
    BigUint<L> dvu3_m = mont_mul(mont_mul(dvu_m, dvu_m, n, n0inv), dvu_m, n, n0inv);
    BigUint<L> u3pv_m = bu_add_mod(bu_add_mod(bu_add_mod(u_m, u_m, n), u_m, n), v_m, n);
    BigUint<L> a24_m = mont_mul(mont_mul(dvu3_m, u3pv_m, n, n0inv), denom_inv_m, n, n0inv);

    for (int p_idx = 0; p_idx < n_powers; p_idx++) {
        u32 pe = ecm_powers[p_idx];
        if (pe < 2u) continue;
        BigUint<L> rx = x1_m, rz = z1_m;
        BigUint<L> sx, sz;
        ecm_xdbl(sx, sz, x1_m, z1_m, a24_m, n, n0inv);
        int top = 31 - __clz(pe);
        for (int bit = top - 1; bit >= 0; bit--) {
            if ((pe >> bit) & 1u) {
                ecm_xadd(rx, rz, rx, rz, sx, sz, x1_m, z1_m, n, n0inv);
                ecm_xdbl(sx, sz, sx, sz, a24_m, n, n0inv);
            } else {
                ecm_xadd(sx, sz, rx, rz, sx, sz, x1_m, z1_m, n, n0inv);
                ecm_xdbl(rx, rz, rx, rz, a24_m, n, n0inv);
            }
        }
        x1_m = rx;
        z1_m = rz;

        if (((p_idx + 1) & 31) == 0) {
            if (atomicAdd(&d_claimed[cof_idx], 0u) != 0u) return;
            BigUint<L> d = bu_gcd(z1_m, n);
            if (!bu_is_one(d)) {
                if (!bu_eq(d, n)) {
                    claim_and_write_factor<L>(cof_idx, d, d_claimed, fac_out, ok_out);
                }
                return;
            }
        }
    }

    if (atomicAdd(&d_claimed[cof_idx], 0u) != 0u) return;
    BigUint<L> d = bu_gcd(z1_m, n);
    if (!bu_is_one(d) && !bu_eq(d, n)) {
        claim_and_write_factor<L>(cof_idx, d, d_claimed, fac_out, ok_out);
    }
}

namespace {
std::once_flag g_cofac_once;
int g_cofac_ok = 0;

constexpr int COFAC_SLOTS = 4;
struct CofacSlot {
    std::mutex mtx;
    cudaStream_t stream = nullptr;
    u64 *d_limbs = nullptr;
    u64 *d_fac = nullptr;
    u8  *d_ok = nullptr;
    u32 *d_claimed = nullptr;
    size_t cap = 0;

    u32 *d_ecm_pows = nullptr;
    size_t ecm_pows_cap = 0;
    u32 cached_b1 = 0;
    int cached_n_powers = 0;
};
CofacSlot g_cofac_slots[COFAC_SLOTS];
std::atomic<u32> g_cofac_rr{0};

void init_cuda_cofac() {
    std::call_once(g_cofac_once, []() {
        int ndev = 0;
        if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) return;
        for (int i = 0; i < COFAC_SLOTS; i++) {
            if (cudaStreamCreateWithFlags(&g_cofac_slots[i].stream, cudaStreamNonBlocking) != cudaSuccess) {
                (void)cudaGetLastError();
                return;
            }
        }
        g_cofac_ok = 1;
    });
}

static std::vector<u32> build_ecm_powers_h(u32 b1) {
    std::vector<u32> pows;
    if (b1 < 2u) return pows;
    std::vector<u8> comp(b1 + 1u, 0);
    for (u32 p = 2u; p <= b1; p++) {
        if (comp[p]) continue;
        if ((u64)p * p <= b1) {
            for (u32 j = p * p; j <= b1; j += p) comp[j] = 1;
        }
        u64 pe = p;
        while (pe * p <= (u64)b1) pe *= p;
        pows.push_back((u32)pe);
    }
    return pows;
}
} // namespace

extern "C" int mnt6_cuda_cofac_available() {
    init_cuda_cofac();
    return g_cofac_ok;
}

extern "C" int mnt6_cuda_cofac_batch(
    const u64 *limbs_in, int count, int max_limbs,
    u32 rho_steps, u32 ecm_b1, int ecm_curves,
    u64 *fac_out, u8 *ok_out
) {
    init_cuda_cofac();
    if (!g_cofac_ok || !limbs_in || !fac_out || !ok_out || count <= 0) return -1;
    if (max_limbs != 4 && max_limbs != 6) return -1;
    if (ecm_curves < 0) return -1;

    u32 start = g_cofac_rr.fetch_add(1u, std::memory_order_relaxed);
    CofacSlot *slot = &g_cofac_slots[start % COFAC_SLOTS];
    std::unique_lock<std::mutex> lk(slot->mtx, std::try_to_lock);
    if (!lk.owns_lock()) {
        for (int k = 1; k < COFAC_SLOTS; k++) {
            CofacSlot *alt = &g_cofac_slots[(start + k) % COFAC_SLOTS];
            std::unique_lock<std::mutex> alt_lk(alt->mtx, std::try_to_lock);
            if (alt_lk.owns_lock()) {
                slot = alt;
                lk = std::move(alt_lk);
                break;
            }
        }
        if (!lk.owns_lock()) lk.lock();
    }

    if ((size_t)count > slot->cap) {
        if (slot->d_limbs) cudaFree(slot->d_limbs);
        if (slot->d_fac) cudaFree(slot->d_fac);
        if (slot->d_ok) cudaFree(slot->d_ok);
        if (slot->d_claimed) cudaFree(slot->d_claimed);
        slot->d_limbs = slot->d_fac = nullptr;
        slot->d_ok = nullptr;
        slot->d_claimed = nullptr;
        slot->cap = std::max<size_t>((size_t)count, 4096);
        if (cudaMalloc(&slot->d_limbs, slot->cap * 6 * sizeof(u64)) != cudaSuccess ||
            cudaMalloc(&slot->d_fac, slot->cap * 6 * sizeof(u64)) != cudaSuccess ||
            cudaMalloc(&slot->d_ok, slot->cap * sizeof(u8)) != cudaSuccess ||
            cudaMalloc(&slot->d_claimed, slot->cap * sizeof(u32)) != cudaSuccess) {
            if (slot->d_limbs) cudaFree(slot->d_limbs);
            if (slot->d_fac) cudaFree(slot->d_fac);
            if (slot->d_ok) cudaFree(slot->d_ok);
            if (slot->d_claimed) cudaFree(slot->d_claimed);
            slot->d_limbs = slot->d_fac = nullptr;
            slot->d_ok = nullptr;
            slot->d_claimed = nullptr;
            slot->cap = 0;
            (void)cudaGetLastError();
            return -1;
        }
    }

    int n_powers = 0;
    if (ecm_curves > 0 && ecm_b1 >= 2u) {
        if (ecm_b1 != slot->cached_b1) {
            std::vector<u32> pows = build_ecm_powers_h(ecm_b1);
            if (pows.size() > slot->ecm_pows_cap) {
                if (slot->d_ecm_pows) cudaFree(slot->d_ecm_pows);
                slot->d_ecm_pows = nullptr;
                slot->ecm_pows_cap = std::max<size_t>(pows.size(), 2048);
                if (cudaMalloc(&slot->d_ecm_pows, slot->ecm_pows_cap * sizeof(u32)) != cudaSuccess) {
                    slot->d_ecm_pows = nullptr;
                    slot->ecm_pows_cap = 0;
                    slot->cached_b1 = 0;
                    slot->cached_n_powers = 0;
                    (void)cudaGetLastError();
                    return -1;
                }
            }
            if (!pows.empty()) {
                if (cudaMemcpyAsync(slot->d_ecm_pows, pows.data(), pows.size() * sizeof(u32),
                                    cudaMemcpyHostToDevice, slot->stream) != cudaSuccess) {
                    slot->cached_b1 = 0;
                    slot->cached_n_powers = 0;
                    (void)cudaGetLastError();
                    return -1;
                }
            }
            slot->cached_b1 = ecm_b1;
            slot->cached_n_powers = (int)pows.size();
        }
        n_powers = slot->cached_n_powers;
    }

    size_t limb_bytes = (size_t)count * (size_t)max_limbs * sizeof(u64);
    if (cudaMemsetAsync(slot->d_claimed, 0, (size_t)count * sizeof(u32), slot->stream) != cudaSuccess ||
        cudaMemsetAsync(slot->d_ok, 0, (size_t)count * sizeof(u8), slot->stream) != cudaSuccess ||
        cudaMemsetAsync(slot->d_fac, 0, limb_bytes, slot->stream) != cudaSuccess ||
        cudaMemcpyAsync(slot->d_limbs, limbs_in, limb_bytes, cudaMemcpyHostToDevice, slot->stream) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }

    int curves = (ecm_curves > 0) ? ecm_curves : 1;
    u64 total = (u64)count * (u64)curves;
    u32 block = 128u;
    u32 grid = (u32)((total + block - 1ULL) / block);

    if (max_limbs == 4) {
        cofac_batch_kernel<4><<<grid, block, 0, slot->stream>>>(
            slot->d_limbs, count, rho_steps, slot->d_ecm_pows, n_powers,
            ecm_curves, slot->d_claimed, slot->d_fac, slot->d_ok
        );
    } else {
        cofac_batch_kernel<6><<<grid, block, 0, slot->stream>>>(
            slot->d_limbs, count, rho_steps, slot->d_ecm_pows, n_powers,
            ecm_curves, slot->d_claimed, slot->d_fac, slot->d_ok
        );
    }

    if (cudaGetLastError() != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }

    if (cudaMemcpyAsync(fac_out, slot->d_fac, limb_bytes, cudaMemcpyDeviceToHost, slot->stream) != cudaSuccess ||
        cudaMemcpyAsync(ok_out, slot->d_ok, (size_t)count * sizeof(u8), cudaMemcpyDeviceToHost, slot->stream) != cudaSuccess ||
        cudaStreamSynchronize(slot->stream) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }

    return count;
}
