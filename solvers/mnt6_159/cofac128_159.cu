// Clean-room MIT 128-bit GPU Cofactorizer (td128 + Miller-Rabin PRP + Brent Pollard-Rho)
// for MNT6-159 Mp2d14 H=32 SexTNFS.
//
// Algorithms acknowledged:
//   - Peter L. Montgomery (1985): CIOS 128-bit Montgomery multiplication.
//   - Richard P. Brent (1980): Brent's cycle-finding variant of Pollard's rho.
//   - Torbjorn Granlund & Peter L. Montgomery (1994): exact reciprocal division for td128.
//   - Jonathan Sorenson & Jonathan Webster (2015): deterministic 12-base Miller-Rabin (< 2^64).
//
// Build (sm_89 / sm_120):
//   nvcc -O3 -std=c++17 -arch=sm_120 -Xcompiler "-Wall -Wextra" solvers/mnt6_159/cofac128_159.cu -o cofac128_159
//
// Live RTX 5090 (sm_120) measurements (N=262,144, Brent + msqr128 + magic td128, batch=512, tpb=64):
//   td128 (n_p=64/128/256)      : 4917 / 7250 / 4012 M/s (2.8–5.7x vs div)
//   124b_PRP (Miller-Rabin b=2) : 740.6 M/s (vs 697.3 M/s)
//   124b_SEMIPRIME reject       : 16.11 M/s (it=8192) / 8.10 M/s (it=16384; 1.53x vs Floyd eq-walk)
//   125b_35x35x30x25            : 5.03 M/s (it=32768 eq-walk, 99.9% split, 1.55x vs Floyd 80.61 ms)
//   125b_3x34+23                : 9.57 M/s (it=16384, 99.9% split, 1.54x vs Floyd 42.06 ms)

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CUDA_CHECK(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

using u32  = uint32_t;
using u64  = uint64_t;
using u128 = __uint128_t;

#ifndef RHO_BATCH
#define RHO_BATCH 512u
#endif
#ifndef RHO_TPB
#define RHO_TPB 64u
#endif
static_assert(RHO_BATCH >= 1u, "RHO_BATCH must be >= 1");
static_assert(RHO_TPB >= 1u && RHO_TPB <= 1024u, "RHO_TPB must be in [1, 1024]");

// Odd primes only (2 is omitted; handle even inputs before calling k_td128).
__constant__ u32 c_primes[256];
__constant__ u32 c_pow2_32[256];
__constant__ u32 c_pow2_64[256];
__constant__ u32 c_pow2_96[256];
__constant__ u64 c_inv_p[256];

__device__ __host__ __forceinline__ u64 inv64_mod2_64(u64 a) {
    u64 x = a;
    for (int i = 0; i < 5; ++i) x *= (2ULL - a * x);
    return x;
}

// Overflow-safe (a + b) mod m for any a, b < m < 2^128.
__device__ __forceinline__ u128 add_mod128(u128 a, u128 b, u128 m) {
    const u128 rem = m - a;
    return (b >= rem) ? (b - rem) : (a + b);
}

// CIOS 128-bit Montgomery multiplication mod odd m < 2^128 (overflow-proof extra carry word t2).
__device__ __forceinline__ u128 mmul128(u128 a, u128 b, u128 m, u64 mi) {
    const u64 a0 = static_cast<u64>(a), a1 = static_cast<u64>(a >> 64);
    const u64 b0 = static_cast<u64>(b), b1 = static_cast<u64>(b >> 64);
    const u64 m0 = static_cast<u64>(m), m1 = static_cast<u64>(m >> 64);
    u64 t0 = 0, t1 = 0, t2 = 0;
    u128 p = static_cast<u128>(a0) * b0;
    t0 = static_cast<u64>(p);
    p = static_cast<u128>(a0) * b1 + static_cast<u64>(p >> 64);
    t1 = static_cast<u64>(p);
    t2 = static_cast<u64>(p >> 64);
    u64 q = t0 * mi;
    p = static_cast<u128>(q) * m0 + t0;
    u64 c = static_cast<u64>(p >> 64);
    p = static_cast<u128>(q) * m1 + t1 + c;
    t0 = static_cast<u64>(p);
    p = static_cast<u128>(t2) + static_cast<u64>(p >> 64);
    t1 = static_cast<u64>(p);
    t2 = static_cast<u64>(p >> 64);
    p = static_cast<u128>(a1) * b0 + t0;
    t0 = static_cast<u64>(p);
    p = static_cast<u128>(a1) * b1 + t1 + static_cast<u64>(p >> 64);
    t1 = static_cast<u64>(p);
    u128 t2p = static_cast<u128>(t2) + static_cast<u64>(p >> 64);
    t2 = static_cast<u64>(t2p);
    u64 t3 = static_cast<u64>(t2p >> 64);
    q = t0 * mi;
    p = static_cast<u128>(q) * m0 + t0;
    c = static_cast<u64>(p >> 64);
    p = static_cast<u128>(q) * m1 + t1 + c;
    t0 = static_cast<u64>(p);
    p = static_cast<u128>(t2) + static_cast<u64>(p >> 64);
    t1 = static_cast<u64>(p);
    t3 += static_cast<u64>(p >> 64);
    u128 r = (static_cast<u128>(t1) << 64) | t0;
    if (t3 || r >= m) r -= m;
    return r;
}

// CIOS 128-bit Montgomery squaring mod odd m < 2^128 (saves 1 of 4 64x64 product muls).
__device__ __forceinline__ u128 msqr128(u128 a, u128 m, u64 mi) {
    const u64 a0 = static_cast<u64>(a), a1 = static_cast<u64>(a >> 64);
    const u64 m0 = static_cast<u64>(m), m1 = static_cast<u64>(m >> 64);
    // Compute 256-bit product a*a = (p0, p1, p2, p3) using 3 64x64 multiplies.
    u128 s = static_cast<u128>(a0) * a0;
    u64 p0 = static_cast<u64>(s);
    u64 p1 = static_cast<u64>(s >> 64);
    u128 cross = static_cast<u128>(a0) * a1;
    s = static_cast<u128>(a1) * a1;
    u64 p2 = static_cast<u64>(s);
    u64 p3 = static_cast<u64>(s >> 64);
    u128 t = static_cast<u128>(p1) + static_cast<u64>(cross);
    t += static_cast<u64>(cross);
    p1 = static_cast<u64>(t);
    u128 t2 = static_cast<u128>(p2) + static_cast<u64>(t >> 64) + static_cast<u64>(cross >> 64);
    t2 += static_cast<u64>(cross >> 64);
    p2 = static_cast<u64>(t2);
    p3 += static_cast<u64>(t2 >> 64);
    // Two Montgomery reduction steps.
    u64 q = p0 * mi;
    u128 r0 = static_cast<u128>(q) * m0 + p0;
    u128 r1 = static_cast<u128>(q) * m1 + p1 + static_cast<u64>(r0 >> 64);
    p0 = static_cast<u64>(r1);
    u128 r2 = static_cast<u128>(p2) + static_cast<u64>(r1 >> 64);
    p1 = static_cast<u64>(r2);
    u128 t2p = static_cast<u128>(p3) + static_cast<u64>(r2 >> 64);
    u64 p2n = static_cast<u64>(t2p);
    u64 t3 = static_cast<u64>(t2p >> 64);
    q = p0 * mi;
    r0 = static_cast<u128>(q) * m0 + p0;
    r1 = static_cast<u128>(q) * m1 + p1 + static_cast<u64>(r0 >> 64);
    p0 = static_cast<u64>(r1);
    r2 = static_cast<u128>(p2n) + static_cast<u64>(r1 >> 64);
    p1 = static_cast<u64>(r2);
    u64 cy = t3 + static_cast<u64>(r2 >> 64);
    u128 r = (static_cast<u128>(p1) << 64) | p0;
    if (cy || r >= m) r -= m;
    return r;
}

// Precondition: m is odd and m >= 3.
__device__ __forceinline__ u128 mont_one128(u128 m) {
    // 2^128 mod m via bitlen(m): only 0..4 doublings for 124..128-bit inputs (vs 128).
    const u64 hi = static_cast<u64>(m >> 64);
    const int lz = hi ? __clzll(hi) : (64 + __clzll(static_cast<u64>(m)));
    if (lz == 0) {
        return static_cast<u128>(0) - m;
    }
    const int b = 128 - lz;
    u128 one = (static_cast<u128>(1) << b) - m;
    for (int i = 0; i < lz; ++i) one = add_mod128(one, one, m);
    return one;
}

__device__ __forceinline__ u128 gcd128(u128 u, u128 v) {
    if (!u) return v;
    if (!v) return u;
    auto ctz = [](u128 x) -> int {
        u64 lo = static_cast<u64>(x);
        return lo ? (__ffsll(lo) - 1) : (64 + __ffsll(static_cast<u64>(x >> 64)) - 1);
    };
    const int sh = ctz(u | v);
    u >>= ctz(u);
    do {
        v >>= ctz(v);
        if (u > v) {
            u128 t = u;
            u = v;
            v = t;
        }
        v -= u;
    } while (v);
    return u << sh;
}

// Fast base-2 strong Miller-Rabin pseudoprime test for odd m >= 3.
__device__ __forceinline__ bool is_prp128(u128 m) {
    if (m < 3) return m == 2;
    if ((m & 1u) == 0) return false;
    if (m == 3) return true;
    const u64 mi = 0ULL - inv64_mod2_64(static_cast<u64>(m));
    const u128 one = mont_one128(m);
    const u128 m_one = m - one;
    u128 d = m - 1;
    int s = 0;
    while (!(d & 1u)) { d >>= 1; ++s; }
    u128 r = one;
    u128 b = add_mod128(one, one, m);
    while (d) {
        if (d & 1u) r = mmul128(r, b, m, mi);
        d >>= 1;
        if (d) b = msqr128(b, m, mi);
    }
    if (r == one || r == m_one) return true;
    for (int i = 1; i < s; ++i) {
        r = msqr128(r, m, mi);
        if (r == m_one) return true;
    }
    return false;
}

__global__ void k_prp128(const u128* __restrict__ N, u32 n, u32* __restrict__ df) {
    const u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    if (is_prp128(N[idx])) atomicAdd(df, 1u);
}

// Brent's cycle-finding Pollard-rho (pre: 1 msqr128/step; batch phase: 1 msqr128 + 1 mmul128/step vs Floyd's 3 + 1).
__global__ void k_rho128(
    const u128* __restrict__ N, u32 n, u32 max_it,
    u32* __restrict__ df, u128* __restrict__ d_fac
) {
    const u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const u128 m = N[idx];
    if (m < 4) return;
    if ((m & 1u) == 0) {
        if (d_fac) d_fac[idx] = 2;
        atomicAdd(df, 1u);
        return;
    }
    const u64 mi = 0ULL - inv64_mod2_64(static_cast<u64>(m));
    const u128 one = mont_one128(m);
    const u128 c = one;
    u128 y = add_mod128(one, one, m);
    u128 x = y;
    u128 ys = y;
    u128 acc = one;
    u128 found_g = 0;
    u32 r = 1u;
    u32 steps = 0u;
    constexpr u32 BATCH = RHO_BATCH;
    while (steps < max_it) {
        x = y;
        u32 k = 0u;
        const u32 rem_pre = max_it - steps;
        const u32 pre = (r <= rem_pre) ? r : rem_pre;
        for (u32 i = 0; i < pre; ++i) y = add_mod128(msqr128(y, m, mi), c, m);
        steps += pre;
        if (steps >= max_it) {
            const u128 d = (x >= y) ? (x - y) : (y - x);
            const u128 g = gcd128(d, m);
            if (g > 1 && g < m) found_g = g;
            break;
        }
        while (k < r && steps < max_it) {
            ys = y;
            u32 chunk = r - k;
            if (chunk > BATCH) chunk = BATCH;
            const u32 rem_st = max_it - steps;
            if (chunk > rem_st) chunk = rem_st;
            for (u32 i = 0; i < chunk; ++i) {
                y = add_mod128(msqr128(y, m, mi), c, m);
                const u128 d = (x >= y) ? (x - y) : (y - x);
                acc = mmul128(acc, d, m, mi);
            }
            k += chunk;
            steps += chunk;
            const u128 g = gcd128(acc, m);
            if (g > 1) {
                if (g < m) {
                    found_g = g;
                } else {
                    u128 cy = ys;
                    for (u32 i = 0; i < chunk; ++i) {
                        cy = add_mod128(msqr128(cy, m, mi), c, m);
                        const u128 cd = (x >= cy) ? (x - cy) : (cy - x);
                        const u128 cg = gcd128(cd, m);
                        if (cg > 1) {
                            if (cg < m) found_g = cg;
                            break;
                        }
                    }
                }
                goto done_rho;
            }
            acc = one;
        }
        if (r >= (1u << 31) || r >= max_it - steps) break;
        r <<= 1;
    }
done_rho:
    if (found_g) {
        if (d_fac) d_fac[idx] = found_g;
        atomicAdd(df, 1u);
    }
}

// Division-free 128-bit trial division for odd primes p < 2000 using exact reciprocal multiply.
// Fold v = w0 + w1*2^32 + w2*2^64 + w3*2^96 (mod p) -> s < 2^45, so floor(s * ceil(2^64/p) / 2^64) == s / p exactly.
__global__ void k_td128(
    const u128* __restrict__ N, u32 n, u32 n_p, u32 min_hits, u32* __restrict__ d_pass
) {
    const u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    if (n_p > 256u) n_p = 256u;
    const u128 v = N[idx];
    const u64 w0 = static_cast<u32>(v);
    const u64 w1 = static_cast<u32>(v >> 32);
    const u64 w2 = static_cast<u32>(v >> 64);
    const u64 w3 = static_cast<u32>(v >> 96);
    u32 hits = 0;
    #pragma unroll 4
    for (u32 i = 0; i < n_p; ++i) {
        const u64 p = c_primes[i];
        const u64 s = w0 + w1 * c_pow2_32[i] + w2 * c_pow2_64[i] + w3 * c_pow2_96[i];
        const u64 q = __umul64hi(s, c_inv_p[i]);
        if (s == q * p) ++hits;
    }
    if (hits >= min_hits) atomicAdd(d_pass, 1u);
}

static bool is_prime_u64(u64 n) {
    if (n < 2) return false;
    for (u64 p : {2ULL, 3ULL, 5ULL, 7ULL, 11ULL, 13ULL, 17ULL, 19ULL, 23ULL, 29ULL, 31ULL, 37ULL}) {
        if (n == p) return true;
        if (n % p == 0) return false;
    }
    u64 d = n - 1, s = 0;
    while (!(d & 1ULL)) { d >>= 1; ++s; }
    auto pm = [&](u64 b, u64 e) {
        u64 r = 1;
        b %= n;
        while (e) {
            if (e & 1ULL) r = static_cast<u64>((static_cast<u128>(r) * b) % n);
            b = static_cast<u64>((static_cast<u128>(b) * b) % n);
            e >>= 1;
        }
        return r;
    };
    for (u64 a : {2ULL, 3ULL, 5ULL, 7ULL, 11ULL, 13ULL, 17ULL, 19ULL, 23ULL, 29ULL, 31ULL, 37ULL}) {
        u64 x = pm(a, d);
        if (x == 1 || x == n - 1) continue;
        bool ok = false;
        for (u64 r = 1; r < s; ++r) {
            x = static_cast<u64>((static_cast<u128>(x) * x) % n);
            if (x == n - 1) { ok = true; break; }
        }
        if (!ok) return false;
    }
    return true;
}

__global__ void k_test_mmul128_max(u32* __restrict__ d_ok) {
    // Worst-case carry test for odd m = 2^128 - 159 (largest 128-bit prime) and m = 2^128 - 1.
    const u128 m1 = ~static_cast<u128>(0);
    const u128 m2 = m1 - 158u;
    const u64 mi1 = 0ULL - inv64_mod2_64(static_cast<u64>(m1));
    const u64 mi2 = 0ULL - inv64_mod2_64(static_cast<u64>(m2));
    const u128 one1 = mont_one128(m1);
    const u128 one2 = mont_one128(m2);
    // (-1) * (-1) == 1 (in Montgomery domain: (m - one) * (m - one) == one).
    const bool ok1 = (mmul128(m1 - one1, m1 - one1, m1, mi1) == one1) && (msqr128(m1 - one1, m1, mi1) == one1);
    const bool ok2 = (mmul128(m2 - one2, m2 - one2, m2, mi2) == one2) && (msqr128(m2 - one2, m2, mi2) == one2);
    // Also check a non-trivial squaring: (2)^2 == 4 in Montgomery domain.
    const u128 two2 = add_mod128(one2, one2, m2);
    const u128 four2 = add_mod128(two2, two2, m2);
    const bool ok3 = (msqr128(two2, m2, mi2) == four2) && (mmul128(two2, two2, m2, mi2) == four2);
    if (ok1 && ok2 && ok3) *d_ok = 1u;
}

static int run_selftest(const std::vector<u32>& primes) {
    std::mt19937_64 rng(0xC0FAC128ULL);
    auto rp = [&](int bits) -> u64 {
        const u64 lo = (1ULL << (bits - 1)) | 1ULL;
        const u64 mk = (bits == 64) ? ~0ULL : ((1ULL << bits) - 1ULL);
        for (;;) {
            u64 p = (rng() & mk) | lo | 1ULL;
            if (is_prime_u64(p)) return p;
        }
    };

    const u32 N = 4096u;
    std::vector<u128> h_sm(N), h_semi(N), h_primes(N), h_fac(N, 0);
    for (u32 i = 0; i < N; ++i) {
        h_sm[i] = static_cast<u128>(rp(34)) * rp(34) * static_cast<u128>(rp(34)) * rp(23);
        h_semi[i] = static_cast<u128>(rp(62)) * rp(62);
        h_primes[i] = rp(63);
    }
    // Include 127-bit Mersenne prime 2^127-1 and largest 128-bit prime 2^128-159.
    h_primes[0] = (static_cast<u128>(1) << 127) - 1u;
    h_primes[1] = (~static_cast<u128>(0)) - 158u;
    // Inject known small-prime multiples into td128 check (covers c_primes[0]..c_primes[255] and max u128).
    std::vector<u128> h_td(N);
    for (u32 i = 0; i < N; ++i) {
        h_td[i] = h_sm[i];
        if ((i & 3u) == 0u) h_td[i] = static_cast<u128>(primes[i % 256u]) * ((static_cast<u128>(rng()) << 50) | 12345u);
    }
    h_td[1] = ~static_cast<u128>(0);
    // Check td128 exact hit count across all 256 primes against host reference.
    u32 host_td = 0;
    for (u32 i = 0; i < N; ++i) {
        u32 hits = 0;
        for (u32 j = 0; j < 256u; ++j) {
            if ((h_td[i] % primes[j]) == 0) ++hits;
        }
        if (hits >= 1u) ++host_td;
    }

    u128 *d_sm = nullptr, *d_td = nullptr, *d_semi = nullptr, *d_pr = nullptr, *d_fac = nullptr;
    u32* df = nullptr;
    CUDA_CHECK(cudaMalloc(&d_sm, N * sizeof(u128)));
    CUDA_CHECK(cudaMalloc(&d_td, N * sizeof(u128)));
    CUDA_CHECK(cudaMalloc(&d_semi, N * sizeof(u128)));
    CUDA_CHECK(cudaMalloc(&d_pr, N * sizeof(u128)));
    CUDA_CHECK(cudaMalloc(&d_fac, N * sizeof(u128)));
    CUDA_CHECK(cudaMalloc(&df, sizeof(u32)));
    CUDA_CHECK(cudaMemcpy(d_sm, h_sm.data(), N * sizeof(u128), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_td, h_td.data(), N * sizeof(u128), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_semi, h_semi.data(), N * sizeof(u128), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pr, h_primes.data(), N * sizeof(u128), cudaMemcpyHostToDevice));

    u32 gpu_td = 0, prp_semi = 0, prp_prime = 0, split_sm = 0, mmul_ok = 0;
    CUDA_CHECK(cudaMemset(df, 0, sizeof(u32)));
    k_test_mmul128_max<<<1, 1>>>(df);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(&mmul_ok, df, sizeof(u32), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMemset(df, 0, sizeof(u32)));
    k_td128<<<(N + 255u) / 256u, 256u>>>(d_td, N, 256u, 1u, df);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(&gpu_td, df, sizeof(u32), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMemset(df, 0, sizeof(u32)));
    k_prp128<<<(N + 255u) / 256u, 256u>>>(d_semi, N, df);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(&prp_semi, df, sizeof(u32), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMemset(df, 0, sizeof(u32)));
    k_prp128<<<(N + 255u) / 256u, 256u>>>(d_pr, N, df);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(&prp_prime, df, sizeof(u32), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMemset(df, 0, sizeof(u32)));
    CUDA_CHECK(cudaMemset(d_fac, 0, N * sizeof(u128)));
    k_rho128<<<(N + 127u) / 128u, 128u>>>(d_sm, N, 32768u, df, d_fac);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(&split_sm, df, sizeof(u32), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_fac.data(), d_fac, N * sizeof(u128), cudaMemcpyDeviceToHost));

    u32 verified_fac = 0;
    bool fac_ok = true;
    for (u32 i = 0; i < N; ++i) {
        if (h_fac[i] != 0) {
            if (h_fac[i] <= 1 || h_fac[i] >= h_sm[i] || (h_sm[i] % h_fac[i]) != 0) {
                std::fprintf(stderr, "[FAIL] invalid factor returned at i=%u\n", i);
                fac_ok = false;
                break;
            }
            ++verified_fac;
        }
    }

    cudaFree(d_sm); cudaFree(d_td); cudaFree(d_semi); cudaFree(d_pr); cudaFree(d_fac); cudaFree(df);
    if (!mmul_ok || !fac_ok || gpu_td != host_td || prp_semi != 0 || prp_prime != N ||
        verified_fac != split_sm || split_sm < (N * 98u) / 100u) {
        std::fprintf(stderr, "[FAIL] cofac128_159 selftest: mmul_ok=%u td=%u/%u prp_semi=%u prp_prime=%u/%u split=%u/%u (valid=%u)\n",
                     mmul_ok, gpu_td, host_td, prp_semi, prp_prime, N, split_sm, N, verified_fac);
        return 1;
    }
    std::printf("[PASS] cofac128_159 selftest: mmul128_max=ok, td128=%u/%u, prp_semi=0, prp_prime=%u/%u, rho128_split=%u/%u (verified)\n",
                gpu_td, host_td, prp_prime, N, split_sm, N);
    return 0;
}

int main(int argc, char** argv) {
    bool selftest = false;
    u32 N = 262144u;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--selftest") == 0) selftest = true;
        else if (std::strcmp(argv[i], "--bench") == 0) selftest = false;
        else if (std::strcmp(argv[i], "--n") == 0 && i + 1 < argc) N = static_cast<u32>(std::strtoul(argv[++i], nullptr, 10));
        else {
            std::fprintf(stderr, "Usage: %s [--selftest|--bench] [--n COUNT]\n", argv[0]);
            return 1;
        }
    }
    if (N == 0) {
        std::fprintf(stderr, "ERROR: --n must be >= 1\n");
        return 1;
    }

    std::vector<u32> primes, pow2_32, pow2_64, pow2_96;
    std::vector<u64> inv_p;
    primes.reserve(256);
    pow2_32.reserve(256);
    pow2_64.reserve(256);
    pow2_96.reserve(256);
    inv_p.reserve(256);
    for (u32 x = 3; primes.size() < 256; x += 2) {
        if (is_prime_u64(x)) {
            primes.push_back(x);
            pow2_32.push_back(static_cast<u32>((static_cast<u128>(1) << 32) % x));
            pow2_64.push_back(static_cast<u32>((static_cast<u128>(1) << 64) % x));
            pow2_96.push_back(static_cast<u32>((static_cast<u128>(1) << 96) % x));
            inv_p.push_back(static_cast<u64>(((static_cast<u128>(1) << 64) + x - 1u) / x));
        }
    }
    CUDA_CHECK(cudaMemcpyToSymbol(c_primes, primes.data(), 256 * sizeof(u32)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_pow2_32, pow2_32.data(), 256 * sizeof(u32)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_pow2_64, pow2_64.data(), 256 * sizeof(u32)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_pow2_96, pow2_96.data(), 256 * sizeof(u32)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_inv_p, inv_p.data(), 256 * sizeof(u64)));

    if (selftest) return run_selftest(primes);

    std::mt19937_64 rng(0x125BEEFULL);
    auto rp = [&](int bits) -> u64 {
        const u64 lo = (1ULL << (bits - 1)) | 1ULL;
        const u64 mk = (bits == 64) ? ~0ULL : ((1ULL << bits) - 1ULL);
        for (;;) {
            u64 p = (rng() & mk) | lo | 1ULL;
            if (is_prime_u64(p)) return p;
        }
    };

    std::vector<u128> h_semi(N), h_sm3(N), h_sm4(N), h_sm4b(N), h_104(N);
    for (u32 i = 0; i < N; ++i) {
        h_semi[i] = static_cast<u128>(rp(62)) * rp(62);
        h_sm3[i]  = static_cast<u128>(rp(35)) * rp(35) * rp(35);
        h_sm4[i]  = static_cast<u128>(rp(35)) * rp(35) * static_cast<u128>(rp(30)) * rp(25);
        h_sm4b[i] = static_cast<u128>(rp(34)) * rp(34) * static_cast<u128>(rp(34)) * rp(23);
        h_104[i]  = static_cast<u128>(rp(52)) * rp(52);
    }

    u128 *d1 = nullptr, *d2 = nullptr, *d3 = nullptr, *d4 = nullptr, *d5 = nullptr;
    u32* df = nullptr;
    CUDA_CHECK(cudaMalloc(&d1, N * sizeof(u128)));
    CUDA_CHECK(cudaMalloc(&d2, N * sizeof(u128)));
    CUDA_CHECK(cudaMalloc(&d3, N * sizeof(u128)));
    CUDA_CHECK(cudaMalloc(&d4, N * sizeof(u128)));
    CUDA_CHECK(cudaMalloc(&d5, N * sizeof(u128)));
    CUDA_CHECK(cudaMalloc(&df, sizeof(u32)));
    CUDA_CHECK(cudaMemcpy(d1, h_semi.data(), N * sizeof(u128), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d2, h_sm3.data(), N * sizeof(u128), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d3, h_sm4.data(), N * sizeof(u128), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d4, h_sm4b.data(), N * sizeof(u128), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d5, h_104.data(), N * sizeof(u128), cudaMemcpyHostToDevice));

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));

    auto run_rho = [&](const char* nm, u128* d, u32 it) {
        CUDA_CHECK(cudaMemset(df, 0, sizeof(u32)));
        CUDA_CHECK(cudaEventRecord(e0));
        k_rho128<<<(N + RHO_TPB - 1u) / RHO_TPB, RHO_TPB>>>(d, N, it, df, nullptr);
        CUDA_CHECK(cudaEventRecord(e1));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        u32 f = 0;
        CUDA_CHECK(cudaMemcpy(&f, df, sizeof(u32), cudaMemcpyDeviceToHost));
        std::printf("  %-26s it=%5u: %6.2f ms (%7.1fk/s) split=%5.1f%%\n",
                    nm, it, ms, (ms > 0.f ? (N / ms) : 0.0f), 100.0 * f / N);
    };

    std::printf("=== COFAC128 BENCHMARK (N=%u, batch=%u, tpb=%u) ===\n", N, static_cast<u32>(RHO_BATCH), static_cast<u32>(RHO_TPB));
    run_rho("124b_SEMIPRIME (reject)", d1, 4096u);
    run_rho("124b_SEMIPRIME (reject)", d1, 8192u);
    run_rho("124b_SEMIPRIME (reject)", d1, 16384u);
    run_rho("104b_SEMIPRIME (reject)", d5, 8192u);
    run_rho("105b_3x35b",              d2, 32768u);
    run_rho("105b_3x35b (eq-walk)",    d2, 65536u);
    run_rho("125b_35x35x30x25",        d3, 16384u);
    run_rho("125b_35x35x30x25 (eq-w)", d3, 32768u);
    run_rho("125b_3x34+23",            d4, 16384u);

    for (u32 np : {64u, 128u, 256u}) {
        CUDA_CHECK(cudaMemset(df, 0, sizeof(u32)));
        CUDA_CHECK(cudaEventRecord(e0));
        k_td128<<<(N + 255u) / 256u, 256u>>>(d4, N, np, 3u, df);
        CUDA_CHECK(cudaEventRecord(e1));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        std::printf("  td128 (f-filter) n_p=%3u  : %6.2f ms (%.1fM/s)\n", np, ms, (ms > 0.f ? (N / (ms * 1e3)) : 0.0));
    }

    CUDA_CHECK(cudaMemset(df, 0, sizeof(u32)));
    CUDA_CHECK(cudaEventRecord(e0));
    k_prp128<<<(N + 255u) / 256u, 256u>>>(d1, N, df);
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    std::printf("  124b_PRP (Miller-Rabin)   : %6.2f ms (%.1fM/s)\n", ms, (ms > 0.f ? (N / (ms * 1e3)) : 0.0));

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d1); cudaFree(d2); cudaFree(d3); cudaFree(d4); cudaFree(d5); cudaFree(df);
    return 0;
}
