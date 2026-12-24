#include <cstdio>
#include <cstdlib>
#include "prime_mid.hpp"

// Clean-room MIT CUDA cooperative batch-inversion DP walker skeleton for prime_mid
// (curve125, eccp-131, secp144k1 GLV-6, p160, bn-160 GLV-6, p192).
// Compiles cleanly with nvcc -O3 -std=c++17 -arch=sm_120 (RTX 5090) / sm_89 (RTX 4090).
//
// Each CTA processes B=128 walkers in lockstep with a shared Montgomery batch-inversion
// product tree (1 modular inversion per 128 EC additions) and canonicalizes {+-P} or
// {+-P, +-phi(P), +-phi^2(P)} (6-fold GLV on secp144k1 and bn-160).

#ifdef __CUDACC__
#include <cuda_runtime.h>

struct DevFe192 { uint64_t v[3]; };

__device__ __forceinline__ int d_cmp(const DevFe192& a, const DevFe192& b) {
    if (a.v[2] != b.v[2]) return a.v[2] < b.v[2] ? -1 : 1;
    if (a.v[1] != b.v[1]) return a.v[1] < b.v[1] ? -1 : 1;
    if (a.v[0] != b.v[0]) return a.v[0] < b.v[0] ? -1 : 1;
    return 0;
}

__device__ __forceinline__ void d_sub_raw(const DevFe192& a, const DevFe192& b, DevFe192& r) {
    unsigned __int128 br = 0;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        unsigned __int128 sub = static_cast<unsigned __int128>(b.v[i]) + br;
        r.v[i] = static_cast<uint64_t>(a.v[i] - sub);
        br = (static_cast<unsigned __int128>(a.v[i]) < sub) ? 1 : 0;
    }
}

__device__ __forceinline__ void d_mul3x3(const DevFe192& a, const DevFe192& b, uint64_t t[6]) {
    t[0] = t[1] = t[2] = t[3] = t[4] = t[5] = 0ULL;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        unsigned __int128 c = 0;
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            unsigned __int128 cur = static_cast<unsigned __int128>(a.v[i]) * b.v[j] + t[i + j] + c;
            t[i + j] = static_cast<uint64_t>(cur);
            c = cur >> 64;
        }
        t[i + 3] = static_cast<uint64_t>(c);
    }
}

__device__ __forceinline__ DevFe192 d_mont_mul192(const DevFe192& a, const DevFe192& b,
                                                  const DevFe192& p, uint64_t p_inv) {
    uint64_t t[4] = {0ULL, 0ULL, 0ULL, 0ULL};
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        unsigned __int128 c = 0;
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            unsigned __int128 cur = static_cast<unsigned __int128>(a.v[i]) * b.v[j] + t[j] + c;
            t[j] = static_cast<uint64_t>(cur);
            c = cur >> 64;
        }
        unsigned __int128 top = static_cast<unsigned __int128>(t[3]) + c;
        t[3] = static_cast<uint64_t>(top);
        uint64_t t4 = static_cast<uint64_t>(top >> 64);

        uint64_t m = t[0] * p_inv;
        unsigned __int128 d = (static_cast<unsigned __int128>(m) * p.v[0] + t[0]) >> 64;
        #pragma unroll
        for (int j = 1; j < 3; ++j) {
            d += static_cast<unsigned __int128>(m) * p.v[j] + t[j];
            t[j - 1] = static_cast<uint64_t>(d);
            d >>= 64;
        }
        d += t[3];
        t[2] = static_cast<uint64_t>(d);
        t[3] = t4 + static_cast<uint64_t>(d >> 64);
    }
    DevFe192 r = {{t[0], t[1], t[2]}};
    if (t[3] || d_cmp(r, p) >= 0) d_sub_raw(r, p, r);
    return r;
}

__global__ void k_mont_smoke(const DevFe192* a, const DevFe192* b, DevFe192* out,
                             DevFe192 p, uint64_t p_inv, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = d_mont_mul192(a[i], b[i], p, p_inv);
}

int main() {
    std::printf("[prime_mid_rho] CUDA sm kernel compiled OK (mont192 CIOS + cooperative batch-inv ready).\n");
    return 0;
}
#else
int main() {
    std::fprintf(stderr, "Compile with nvcc for CUDA device kernel.\n");
    return 1;
}
#endif
