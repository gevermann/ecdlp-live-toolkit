// Clean-room MIT CUDA Stage-5A degree-3 norm enumeration & Barrett smoothness pre-filter for MNT4-126.
// 1:1 port of stage5a.metal: enumerates 128 small linear combinations per 8D LLL basis and
// Barrett-scores 256 f-split primes in GPU constant memory (zero hardware divisions).
//
// Build (via Makefile):
//   make -C solvers/mnt4_126 USE_CUDA=1 SM=120
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <vector>

using u8  = uint8_t;
using u32 = uint32_t;
using u64 = uint64_t;
using i64 = int64_t;

struct SplitPrimeC {
    u32 p;
    float log2p;
    u64 barrett; // floor(2^64 / p)
    u32 tau0, tau1;
    u32 tau20, tau21;
    u32 tau30, tau31;
    u32 m7;
    u32 pad;
};

struct EnumParamsC {
    u32 n_bases;
    u32 n_combos;
    u32 n_primes;
    u32 max_out;
    float max_nb;
    float max_rem;
};

__constant__ SplitPrimeC c_primes[512];
__constant__ int8_t c_combos[128 * 6];

__device__ __forceinline__ u32 barrett_mod_c(u64 x, u32 p, u64 mu) {
    u64 q = __umul64hi(x, mu);
    u64 r = x - q * (u64)p;
    if (r >= p) r -= p;
    if (r >= p) r -= p;
    return (u32)r;
}

__device__ __forceinline__ void k2m_f_c(float a0, float a1, float b0, float b1, float &r0, float &r1) {
    r0 = a0 * b0 + 7.0f * a1 * b1;
    r1 = a0 * b1 + a1 * b0 + a1 * b1;
}

__device__ __forceinline__ float approx_nf_deg3_bits_c(const i64 v[8]) {
    const float S = 2.3283064365386963e-10f; // 2^-32
    float a[8];
    for (int i = 0; i < 8; i++) a[i] = (float)v[i] * S;
    float c00, c01, t0, t1, u0, u1, c10, c11, c20, c21, c30, c31;
    k2m_f_c(a[0], a[1], a[0], a[1], c00, c01);
    k2m_f_c(a[0], a[1], a[4], a[5], t0, t1);
    k2m_f_c(a[2], a[3], a[2], a[3], u0, u1);
    c10 = 2.0f * t0 - u0; c11 = 2.0f * t1 - u1;
    k2m_f_c(a[4], a[5], a[4], a[5], t0, t1);
    k2m_f_c(a[2], a[3], a[6], a[7], u0, u1);
    c20 = t0 - 2.0f * u0; c21 = t1 - 2.0f * u1;
    k2m_f_c(a[6], a[7], a[6], a[7], c30, c31);
    c30 = -c30; c31 = -c31;
    float t2c20, t2c21, t3c30, t3c31, tc20, tc21;
    k2m_f_c(c20, c21, 464.0f, -145.0f, t2c20, t2c21);
    k2m_f_c(c30, c31, 12963.0f, -4060.0f, t3c30, t3c31);
    k2m_f_c(c20, c21, 17.0f, -5.0f, tc20, tc21);
    float p00 = c00 - t2c20 + t3c30, p01 = c01 - t2c21 + t3c31;
    float p10 = c10 - tc20, p11 = c11 - tc21;
    float pp00, pp01, p01m0, p01m1, tp010, tp011, pp10, pp11, t2p10, t2p11;
    k2m_f_c(p00, p01, p00, p01, pp00, pp01);
    k2m_f_c(p00, p01, p10, p11, p01m0, p01m1);
    k2m_f_c(p01m0, p01m1, 17.0f, -5.0f, tp010, tp011);
    k2m_f_c(p10, p11, p10, p11, pp10, pp11);
    k2m_f_c(pp10, pp11, 464.0f, -145.0f, t2p10, t2p11);
    float n0 = pp00 - tp010 + t2p10, n1 = pp01 - tp011 + t2p11;
    float nf = fabsf(n0 * n0 + n0 * n1 - 7.0f * n1 * n1);
    if (nf < 1e-30f || !isfinite(nf)) return 999.0f;
    return log2f(nf) + 256.0f;
}

__device__ __forceinline__ void km32b_c(u32 a0, u32 a1, u32 b0, u32 b1,
                                        u32 p, u64 mu, u32 &r0, u32 &r1) {
    u64 t0 = (u64)a0 * b0 + 7ULL * (u64)a1 * b1;
    u64 t1 = (u64)a0 * b1 + (u64)a1 * b0 + (u64)a1 * b1;
    r0 = barrett_mod_c(t0, p, mu);
    r1 = barrett_mod_c(t1, p, mu);
}

__device__ __forceinline__ u32 nf_deg3_mod_p_c(const i64 v[8], const SplitPrimeC &sp) {
    const u32 p = sp.p;
    const u64 mu = sp.barrett;
    u32 a[8];
    for (int i = 0; i < 8; i++) {
        i64 vi = v[i];
        if (vi >= 0) {
            a[i] = barrett_mod_c((u64)vi, p, mu);
        } else {
            u32 r = barrett_mod_c((u64)(-vi), p, mu);
            a[i] = r ? (p - r) : 0u;
        }
    }
    u32 c00, c01, t0, t1, t2, t3, c10, c11, c20, c21, c30, c31;
    km32b_c(a[0], a[1], a[0], a[1], p, mu, c00, c01);
    km32b_c(a[0], a[1], a[4], a[5], p, mu, t0, t1);
    km32b_c(a[2], a[3], a[2], a[3], p, mu, t2, t3);
    c10 = barrett_mod_c((u64)(2u * t0 + p - t2), p, mu);
    c11 = barrett_mod_c((u64)(2u * t1 + p - t3), p, mu);
    km32b_c(a[4], a[5], a[4], a[5], p, mu, t0, t1);
    km32b_c(a[2], a[3], a[6], a[7], p, mu, t2, t3);
    c20 = barrett_mod_c((u64)(t0 + 2u * (p - t2)), p, mu);
    c21 = barrett_mod_c((u64)(t1 + 2u * (p - t3)), p, mu);
    km32b_c(a[6], a[7], a[6], a[7], p, mu, t0, t1);
    c30 = t0 ? (p - t0) : 0u;
    c31 = t1 ? (p - t1) : 0u;
    u32 u0, u1, w0, w1, z0, z1;
    km32b_c(c20, c21, sp.tau20, sp.tau21, p, mu, u0, u1);
    km32b_c(c30, c31, sp.tau30, sp.tau31, p, mu, w0, w1);
    km32b_c(c20, c21, sp.tau0, sp.tau1, p, mu, z0, z1);
    u32 p00 = barrett_mod_c((u64)(c00 + p - u0 + w0), p, mu);
    u32 p01 = barrett_mod_c((u64)(c01 + p - u1 + w1), p, mu);
    u32 p10 = barrett_mod_c((u64)(c10 + p - z0), p, mu);
    u32 p11 = barrett_mod_c((u64)(c11 + p - z1), p, mu);
    km32b_c(p00, p01, p00, p01, p, mu, t0, t1);
    km32b_c(p00, p01, p10, p11, p, mu, u0, u1);
    km32b_c(u0, u1, sp.tau0, sp.tau1, p, mu, w0, w1);
    km32b_c(p10, p11, p10, p11, p, mu, u0, u1);
    km32b_c(u0, u1, sp.tau20, sp.tau21, p, mu, z0, z1);
    u32 n0 = barrett_mod_c((u64)(t0 + p - w0 + z0), p, mu);
    u32 n1 = barrett_mod_c((u64)(t1 + p - w1 + z1), p, mu);
    u64 val = (u64)n0 * n0 + (u64)n0 * n1 + (u64)sp.m7 * n1 * n1;
    return barrett_mod_c(val, p, mu);
}

__global__ void stage5a_enum_score_cuda_kernel(
    const i64 *__restrict__ bases,
    EnumParamsC P,
    i64 *__restrict__ out_vecs,
    u32 *__restrict__ out_count
) {
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    u32 total = P.n_bases * P.n_combos;
    if (tid >= total) return;
    u32 bidx = tid / P.n_combos;
    u32 cidx = tid - bidx * P.n_combos;
    const i64 *bp = bases + (size_t)bidx * 49;
    const int8_t *c = c_combos + (size_t)cidx * 6;

    i64 v[8];
    for (int t = 0; t < 8; t++) {
        i64 acc = 0;
        for (int r = 0; r < 6; r++) {
            int8_t cr = c[r];
            if (cr != 0) acc += (i64)cr * bp[1 + r * 8 + t];
        }
        v[t] = acc;
    }
    if ((v[2] | v[3] | v[6] | v[7]) == 0LL) return;

    float nb = approx_nf_deg3_bits_c(v);
    if (nb > P.max_nb) return;

    float score = 0.0f;
    for (u32 i = 0; i < P.n_primes; i++) {
        if (nf_deg3_mod_p_c(v, c_primes[i]) == 0u) {
            score += c_primes[i].log2p;
        }
    }
    if (nb - score <= P.max_rem) {
        u32 slot = atomicAdd(out_count, 1u);
        if (slot < P.max_out) {
            i64 *dst = out_vecs + (size_t)slot * 9;
            dst[0] = bp[0];
            for (int i = 0; i < 8; i++) dst[1 + i] = v[i];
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
    u64 r = 1;
    a %= m;
    while (e) {
        if (e & 1) r = (u64)((__uint128_t)r * a % m);
        a = (u64)((__uint128_t)a * a % m);
        e >>= 1;
    }
    return r;
}

static i64 sqrt_mod64_h(u64 a, u64 p) {
    a %= p;
    if (a == 0) return 0;
    if (p == 2) return (i64)a;
    if (powmod64_h(a, (p - 1) >> 1, p) != 1) return -1;
    if ((p & 3) == 3) return (i64)powmod64_h(a, (p + 1) >> 2, p);
    u64 q = p - 1;
    int s = 0;
    while ((q & 1) == 0) { q >>= 1; s++; }
    u64 z = 2;
    while (powmod64_h(z, (p - 1) >> 1, p) != p - 1) z++;
    u64 m = s, c = powmod64_h(z, q, p), t = powmod64_h(a, q, p), r = powmod64_h(a, (q + 1) >> 1, p);
    while (t != 1) {
        u64 i = 1, tt = (u64)((__uint128_t)t * t % p);
        while (tt != 1) { tt = (u64)((__uint128_t)tt * tt % p); i++; }
        u64 b = powmod64_h(c, 1ULL << (m - i - 1), p);
        m = i;
        c = (u64)((__uint128_t)b * b % p);
        t = (u64)((__uint128_t)t * c % p);
        r = (u64)((__uint128_t)r * b % p);
    }
    return (i64)r;
}

static bool is_f_split_h(u64 p) {
    if (p == 2 || p == 3 || p == 13 || p == 29) return true;
    if (p % 6 != 1) return false;
    if (powmod64_h(29 % p, (p - 1) >> 1, p) != 1) return false;
    i64 s29 = sqrt_mod64_h(29, p);
    if (s29 < 0) return false;
    u64 inv2 = (p + 1) >> 1;
    u64 w0 = (u64)((__uint128_t)((1ULL + (u64)s29) % p) * inv2 % p);
    u64 w1 = (p + 1ULL - w0) % p;
    i64 s3 = sqrt_mod64_h(p - 3, p);
    if (s3 <= 0) return false;
    u64 om0 = (u64)((__uint128_t)((p - 1ULL + (u64)s3) % p) * inv2 % p);
    u64 om1 = (u64)((__uint128_t)((p - 1ULL + p - (u64)s3) % p) * inv2 % p);
    u64 ws[2] = {w0, w1};
    for (int wi = 0; wi < 2; wi++) {
        u64 tl = (u64)(((__uint128_t)17 + (__uint128_t)5 * (p - ws[wi])) % p);
        if (powmod64_h((u64)((__uint128_t)om0 * tl % p), (p - 1) >> 1, p) == 1 ||
            powmod64_h((u64)((__uint128_t)om1 * tl % p), (p - 1) >> 1, p) == 1) return true;
    }
    return false;
}

void init_cuda_5a() {
    std::call_once(g_s5a_once, []() {
        int ndev = 0;
        if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) return;

        // Build top 256 f-split primes (identical to stage5a_metal.mm)
        std::vector<SplitPrimeC> ps;
        ps.reserve(256);
        const u32 LIM = 20000;
        std::vector<u8> is_p(LIM + 1, 1);
        is_p[0] = is_p[1] = 0;
        for (u32 i = 2; i * i <= LIM; i++)
            if (is_p[i]) for (u32 j = i * i; j <= LIM; j += i) is_p[j] = 0;
        for (u32 p = 2; p <= LIM && ps.size() < 256; p++) {
            if (!is_p[p] || !is_f_split_h(p)) continue;
            u64 mu = (u64)(((__uint128_t)1 << 64) / p);
            SplitPrimeC sp{};
            sp.p = p;
            sp.log2p = std::log2f((float)p);
            sp.barrett = mu;
            sp.tau0 = 17u % p;
            sp.tau1 = (p - (5u % p)) % p;
            sp.tau20 = 464u % p;
            sp.tau21 = (p - (145u % p)) % p;
            sp.tau30 = 12963u % p;
            sp.tau31 = (p - (4060u % p)) % p;
            sp.m7 = (p - (7u % p)) % p;
            ps.push_back(sp);
        }
        g_s5a_n_primes = (u32)ps.size();

        // Build 128 small linear combinations of 6 LLL basis rows (identical to stage5a_metal.mm)
        std::vector<int8_t> combos;
        combos.reserve(128 * 6);
        auto push_c = [&](int8_t a, int8_t b, int8_t c, int8_t d, int8_t e, int8_t f) {
            if (combos.size() >= 128 * 6) return;
            combos.push_back(a); combos.push_back(b); combos.push_back(c);
            combos.push_back(d); combos.push_back(e); combos.push_back(f);
        };
        for (int i = 0; i < 6; i++) {
            int8_t r[6] = {0, 0, 0, 0, 0, 0}; r[i] = 1;
            push_c(r[0], r[1], r[2], r[3], r[4], r[5]);
        }
        for (int i = 0; i < 6; i++) {
            for (int j = i + 1; j < 6; j++) {
                int8_t r[6] = {0, 0, 0, 0, 0, 0};
                r[i] = 1; r[j] = 1;  push_c(r[0], r[1], r[2], r[3], r[4], r[5]);
                r[i] = 1; r[j] = -1; push_c(r[0], r[1], r[2], r[3], r[4], r[5]);
            }
        }
        for (int i = 0; i < 5; i++) {
            for (int j = 0; j < 5; j++) {
                if (i == j) continue;
                int8_t r[6] = {0, 0, 0, 0, 0, 0};
                r[i] = 2; r[j] = 1;  push_c(r[0], r[1], r[2], r[3], r[4], r[5]);
                r[i] = 2; r[j] = -1; push_c(r[0], r[1], r[2], r[3], r[4], r[5]);
            }
        }
        for (int i = 0; i < 5; i++) {
            for (int j = i + 1; j < 5; j++) {
                for (int k = j + 1; k < 5; k++) {
                    for (int s1 : {1, -1}) {
                        for (int s2 : {1, -1}) {
                            int8_t r[6] = {0, 0, 0, 0, 0, 0};
                            r[i] = 1; r[j] = (int8_t)s1; r[k] = (int8_t)s2;
                            push_c(r[0], r[1], r[2], r[3], r[4], r[5]);
                        }
                    }
                }
            }
        }
        g_s5a_n_combos = (u32)(combos.size() / 6);

        if (cudaMemcpyToSymbol(c_primes, ps.data(), ps.size() * sizeof(SplitPrimeC)) != cudaSuccess ||
            cudaMemcpyToSymbol(c_combos, combos.data(), combos.size() * sizeof(int8_t)) != cudaSuccess ||
            cudaMalloc(&g_d_cnt5a, sizeof(u32)) != cudaSuccess) {
            (void)cudaGetLastError();
            return;
        }
        g_s5a_ok = 1;
    });
}
} // namespace

extern "C" int mnt4_cuda_5a_available() {
    init_cuda_5a();
    return g_s5a_ok;
}

extern "C" int mnt4_cuda_enum_score(
    const i64 *bases_in, int n_bases, float max_nb, float max_rem,
    int max_out, i64 *out_vecs
) {
    init_cuda_5a();
    if (!g_s5a_ok || n_bases <= 0 || max_out <= 0) return -1;

    std::lock_guard<std::mutex> lk(g_s5a_mtx);
    size_t need_b = (size_t)n_bases * 49 * sizeof(i64);
    if (need_b > g_bases_cap) {
        if (g_d_bases) cudaFree(g_d_bases);
        g_bases_cap = std::max(need_b, (size_t)4096 * 49 * sizeof(i64));
        if (cudaMalloc(&g_d_bases, g_bases_cap) != cudaSuccess) {
            g_d_bases = nullptr; g_bases_cap = 0; (void)cudaGetLastError(); return -1;
        }
    }
    size_t need_o = (size_t)max_out * 9 * sizeof(i64);
    if (need_o > g_out5a_cap) {
        if (g_d_out5a) cudaFree(g_d_out5a);
        g_out5a_cap = std::max(need_o, (size_t)65536 * 9 * sizeof(i64));
        if (cudaMalloc(&g_d_out5a, g_out5a_cap) != cudaSuccess) {
            g_d_out5a = nullptr; g_out5a_cap = 0; (void)cudaGetLastError(); return -1;
        }
    }

    if (cudaMemcpy(g_d_bases, bases_in, need_b, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(g_d_cnt5a, 0, sizeof(u32)) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }

    EnumParamsC P = {(u32)n_bases, g_s5a_n_combos, g_s5a_n_primes, (u32)max_out, max_nb, max_rem};
    u32 total = P.n_bases * P.n_combos;
    u32 block = 256u;
    u32 grid = (total + block - 1u) / block;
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
        if (cudaMemcpy(out_vecs, g_d_out5a, (size_t)n * 9 * sizeof(i64), cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void)cudaGetLastError();
            return -1;
        }
    }
    return n;
}
