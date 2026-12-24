// Clean-room MIT Column-Slabbed L2-Blocked W=1 U192 Phi_6 SpMV Benchmark & Parity Suite.
// Benchmarks and verifies the W=1 Phi_6 SpMV building block for large MNT6-159 matrices
// (n = 12M..36M, e.g., asymmetric Block Wiedemann m=8, n=1: ~2.125 * N_m^2 * avg_deg SpMVs),
// where W=4 vectors blow out GPU L2 cache.
//
// Build (sm_89 / sm_120):
//   nvcc -O3 -std=c++17 -arch=sm_120 -Xcompiler "-Wall -Wextra" \
//        solvers/bwc_gfr/bwc_phi6_slab_192.cu -o bwc_phi6_slab_192
//
// Live RTX 5090 (sm_120, skewed heavy-tail, avg_deg=40) measurements:
//   n=24M (S=10): 45.85 Gnz/s (2.68x unblocked)
//   n=36M (S=14): 40.36 Gnz/s (2.54x unblocked)

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

#include "gfr_field_n.hpp"

#define CUDA_CHECK(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

using namespace bwc_gfr;
using u8  = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;

__device__ __forceinline__ void acc_phi6(
    const MontCtx192& f, U192& acc0, U192& acc1, u32 bkt, const U192& xv
) {
    if (bkt == 0u)      acc0 = f.add(acc0, xv);
    else if (bkt == 1u) acc0 = f.sub(acc0, xv);
    else if (bkt == 2u) acc1 = f.add(acc1, xv);
    else                acc1 = f.sub(acc1, xv);
}

// Cache-streaming U192 load/store to avoid L2 pollution from sequential y[r].
__device__ __forceinline__ U192 ld_cs_u192(const U192* p) {
    U192 v;
    const u64* q = reinterpret_cast<const u64*>(p);
    asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(v.w[0]) : "l"(q));
    asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(v.w[1]) : "l"(q + 1));
    asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(v.w[2]) : "l"(q + 2));
    return v;
}
__device__ __forceinline__ void st_cs_u192(U192* p, const U192& v) {
    u64* q = reinterpret_cast<u64*>(p);
    asm volatile("st.global.cs.u64 [%0], %1;" :: "l"(q),     "l"(v.w[0]) : "memory");
    asm volatile("st.global.cs.u64 [%0], %1;" :: "l"(q + 1), "l"(v.w[1]) : "memory");
    asm volatile("st.global.cs.u64 [%0], %1;" :: "l"(q + 2), "l"(v.w[2]) : "memory");
}

__device__ __forceinline__ U192 warp_reduce_add(const MontCtx192& f, U192 v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        U192 o;
        o.w[0] = __shfl_down_sync(0xffffffffu, v.w[0], off);
        o.w[1] = __shfl_down_sync(0xffffffffu, v.w[1], off);
        o.w[2] = __shfl_down_sync(0xffffffffu, v.w[2], off);
        v = f.add(v, o);
    }
    return v;
}

__global__ void k_unblocked_w1(
    MontCtx192 f, U192 m_mont, u32 n,
    const u32* __restrict__ rp, const u32* __restrict__ cols,
    const U192* __restrict__ x, U192* __restrict__ y
) {
    const u32 r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    U192 a0 = U192::zero(), a1 = U192::zero();
    for (u32 i = rp[r], e = rp[r + 1]; i < e; ++i) {
        const u32 pk = cols[i];
        acc_phi6(f, a0, a1, pk >> 30, x[pk & 0x3fffffffu]);
    }
    y[r] = f.add(a0, f.mul(m_mont, a1));
}

__global__ void k_slab_w1_std(
    MontCtx192 f, U192 m_mont, u32 n, u32 col_off,
    const u32* __restrict__ rp, const u32* __restrict__ cols,
    const U192* __restrict__ x, U192* __restrict__ y, int first
) {
    const u32 r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    const u32 beg = rp[r], end = rp[r + 1];
    if (beg == end && !first) return;
    U192 a0 = U192::zero(), a1 = U192::zero();
    const U192* xs = x + col_off;
    for (u32 i = beg; i < end; ++i) {
        const u32 pk = cols[i];
        acc_phi6(f, a0, a1, pk >> 30, xs[pk & 0x3fffffffu]);
    }
    const U192 sum = f.add(a0, f.mul(m_mont, a1));
    y[r] = first ? sum : f.add(y[r], sum);
}

__global__ void k_slab_w1_cs(
    MontCtx192 f, U192 m_mont, u32 n, u32 col_off,
    const u32* __restrict__ rp, const u32* __restrict__ cols,
    const U192* __restrict__ x, U192* __restrict__ y, int first
) {
    const u32 r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    const u32 beg = rp[r], end = rp[r + 1];
    if (beg == end && !first) return;
    U192 a0 = U192::zero(), a1 = U192::zero();
    const U192* xs = x + col_off;
    for (u32 i = beg; i < end; ++i) {
        u32 pk;
        asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(pk) : "l"(cols + i));
        acc_phi6(f, a0, a1, pk >> 30, xs[pk & 0x3fffffffu]);
    }
    U192 sum = f.add(a0, f.mul(m_mont, a1));
    if (!first) sum = f.add(ld_cs_u192(&y[r]), sum);
    st_cs_u192(&y[r], sum);
}

// 3-byte local column packing: u16 lo + u8 hi (2-bit bucket + 22-bit local col, <= 4M cols/slab).
__global__ void k_slab_w1_3b(
    MontCtx192 f, U192 m_mont, u32 n, u32 col_off,
    const u32* __restrict__ rp, const u16* __restrict__ clo, const u8* __restrict__ chi,
    const U192* __restrict__ x, U192* __restrict__ y, int first
) {
    const u32 r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    const u32 beg = rp[r], end = rp[r + 1];
    if (beg == end && !first) return;
    U192 a0 = U192::zero(), a1 = U192::zero();
    const U192* xs = x + col_off;
    for (u32 i = beg; i < end; ++i) {
        u16 lo, hi16;
        asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(lo) : "l"(clo + i));
        asm volatile("ld.global.cs.u8 %0, [%1];"  : "=h"(hi16) : "l"(chi + i));
        const u32 hi = static_cast<u32>(hi16);
        const u32 c = static_cast<u32>(lo) | ((hi & 0x3fu) << 16);
        acc_phi6(f, a0, a1, hi >> 6, xs[c]);
    }
    U192 sum = f.add(a0, f.mul(m_mont, a1));
    if (!first) sum = f.add(ld_cs_u192(&y[r]), sum);
    st_cs_u192(&y[r], sum);
}

__global__ void k_slab_split_heavy(
    MontCtx192 f, U192 m_mont, u32 n_heavy, u32 col_off,
    const u32* __restrict__ rp, const u32* __restrict__ cols,
    const U192* __restrict__ x, U192* __restrict__ y, int first
) {
    const u32 wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const u32 lane = threadIdx.x & 31u;
    if (wid >= n_heavy) return;
    const u32 beg = rp[wid], end = rp[wid + 1];
    if (beg == end && !first) return;
    U192 a0 = U192::zero(), a1 = U192::zero();
    const U192* xs = x + col_off;
    for (u32 i = beg + lane; i < end; i += 32u) {
        u32 pk;
        asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(pk) : "l"(cols + i));
        acc_phi6(f, a0, a1, pk >> 30, xs[pk & 0x3fffffffu]);
    }
    a0 = warp_reduce_add(f, a0);
    a1 = warp_reduce_add(f, a1);
    if (lane == 0) {
        U192 sum = f.add(a0, f.mul(m_mont, a1));
        if (!first) sum = f.add(ld_cs_u192(&y[wid]), sum);
        st_cs_u192(&y[wid], sum);
    }
}

__global__ void k_slab_split_light(
    MontCtx192 f, U192 m_mont, u32 r0, u32 n, u32 col_off,
    const u32* __restrict__ rp, const u32* __restrict__ cols,
    const U192* __restrict__ x, U192* __restrict__ y, int first
) {
    const u32 r = r0 + blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    const u32 beg = rp[r], end = rp[r + 1];
    if (beg == end && !first) return;
    U192 a0 = U192::zero(), a1 = U192::zero();
    const U192* xs = x + col_off;
    for (u32 i = beg; i < end; ++i) {
        u32 pk;
        asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(pk) : "l"(cols + i));
        acc_phi6(f, a0, a1, pk >> 30, xs[pk & 0x3fffffffu]);
    }
    U192 sum = f.add(a0, f.mul(m_mont, a1));
    if (!first) sum = f.add(ld_cs_u192(&y[r]), sum);
    st_cs_u192(&y[r], sum);
}

static bool verify_all_rows(const U192* d_ref, const U192* d_got, u32 n, const char* label) {
    std::vector<U192> a(n), b(n);
    CUDA_CHECK(cudaMemcpy(a.data(), d_ref, static_cast<size_t>(n) * sizeof(U192), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(b.data(), d_got, static_cast<size_t>(n) * sizeof(U192), cudaMemcpyDeviceToHost));
    for (u32 i = 0; i < n; ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(U192)) != 0) {
            std::fprintf(stderr, "[FAIL] parity mismatch for %s at r=%u\n", label, i);
            return false;
        }
    }
    return true;
}

int main(int argc, char** argv) {
    u32 n = 12000000u;
    u32 avg_deg = 40u;
    u32 n_slabs = 6u;
    int iters = 15;
    double skew_alpha = 1.0;
    bool selftest = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--selftest") == 0) selftest = true;
        else if (std::strcmp(argv[i], "--n") == 0 && i + 1 < argc) n = static_cast<u32>(std::strtoul(argv[++i], nullptr, 10));
        else if (std::strcmp(argv[i], "--deg") == 0 && i + 1 < argc) avg_deg = static_cast<u32>(std::strtoul(argv[++i], nullptr, 10));
        else if (std::strcmp(argv[i], "--slabs") == 0 && i + 1 < argc) n_slabs = static_cast<u32>(std::strtoul(argv[++i], nullptr, 10));
        else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--skew") == 0 && i + 1 < argc) skew_alpha = std::atof(argv[++i]);
        else {
            std::fprintf(stderr, "Usage: %s [--selftest] [--n N] [--deg D] [--slabs S] [--iters K] [--skew A]\n", argv[0]);
            return 1;
        }
    }
    if (selftest) {
        n = 65536u;
        avg_deg = 40u;
        n_slabs = 4u;
        iters = 3;
    }
    if (n == 0 || avg_deg == 0 || n_slabs == 0 || n_slabs > n || iters <= 0) {
        std::fprintf(stderr, "ERROR: require n>=1, deg>=1, 1<=slabs<=n, iters>=1\n");
        return 1;
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s (L2=%.1f MB, persistingMax=%.1f MB) | n=%u avg_deg=%u S=%u (x_slab=%.1f MB) skew=%.2f\n",
                prop.name, prop.l2CacheSize / 1048576.0, prop.persistingL2CacheMaxSize / 1048576.0,
                n, avg_deg, n_slabs, static_cast<double>(n) * 24.0 / n_slabs / 1048576.0, skew_alpha);

    const U192 mnt_r = U192::from_hex("0x248abc9cebcc918727469694bc7f6b835b34c6fd");
    const U192 mnt_m = U192::from_hex("0xa7861529d98d1433ef32");
    const MontCtx192 f = MontCtx192::make(mnt_r);
    const U192 m_mont = f.to_mont(mnt_m);

    std::mt19937_64 rng(0xBEEF159ULL);
    std::uniform_real_distribution<double> U(0.0, 1.0);
    std::vector<u32> degs(n);
    u64 tot_d = 0;
    for (u32 r = 0; r < n; ++r) {
        double u = U(rng);
        u32 d = 0;
        if (u < 0.80)       d = 12u + static_cast<u32>(U(rng) * 20.0);
        else if (u < 0.96)  d = 32u + static_cast<u32>(U(rng) * 48.0);
        else if (u < 0.995) d = 80u + static_cast<u32>(U(rng) * 220.0);
        else                d = 300u + static_cast<u32>(U(rng) * 2000.0);
        degs[r] = d;
        tot_d += d;
    }
    const double scale = static_cast<double>(n) * avg_deg / static_cast<double>(tot_d);
    u64 nnz = 0;
    u32 max_d = 0;
    for (u32 r = 0; r < n; ++r) {
        degs[r] = std::max(1u, static_cast<u32>(llround(degs[r] * scale)));
        nnz += degs[r];
        max_d = std::max(max_d, degs[r]);
    }
    if (nnz > static_cast<u64>(UINT32_MAX)) {
        std::fprintf(stderr, "ERROR: nnz=%llu exceeds uint32_t CSR row_ptr limit\n",
                     static_cast<unsigned long long>(nnz));
        return 1;
    }
    std::sort(degs.begin(), degs.end(), std::greater<u32>());
    u32 n_heavy = 0;
    while (n_heavy < n && degs[n_heavy] >= 128u) ++n_heavy;
    std::printf("  Actual nnz=%.2fM (avg_deg=%.2f, max_deg=%u, heavy=%u [%.2f%%])\n",
                nnz / 1e6, static_cast<double>(nnz) / n, max_d, n_heavy, 100.0 * n_heavy / n);

    auto sample_col = [&]() -> u32 {
        double u = U(rng);
        if (skew_alpha <= 0.01) return static_cast<u32>(u * n) % n;
        if (u < 0.35) return static_cast<u32>(U(rng) * (n * 0.05));
        if (u < 0.75) return static_cast<u32>(n * 0.05 + U(rng) * (n * 0.25));
        return static_cast<u32>(n * 0.30 + U(rng) * (n * 0.70));
    };

    const u32 slab_w = (n + n_slabs - 1u) / n_slabs;
    const bool can_3b = (slab_w <= 4194304u);
    std::vector<u32> rp(n + 1, 0), cols;
    cols.reserve(static_cast<size_t>(nnz));
    std::vector<std::vector<u32>> srp(n_slabs, std::vector<u32>(n + 1, 0));
    std::vector<std::vector<u32>> scols(n_slabs);
    std::vector<std::vector<u16>> sclo(n_slabs);
    std::vector<std::vector<u8>>  schi(n_slabs);
    for (u32 s = 0; s < n_slabs; ++s) {
        size_t est = static_cast<size_t>(nnz) / n_slabs + 1024u;
        scols[s].reserve(est);
        if (can_3b) { sclo[s].reserve(est); schi[s].reserve(est); }
    }
    for (u32 r = 0; r < n; ++r) {
        const u32 d = degs[r];
        for (u32 k = 0; k < d; ++k) {
            u32 c = sample_col();
            if (c >= n) c = n - 1u;
            const u32 b = static_cast<u32>(rng() & 3u);
            cols.push_back((b << 30) | c);
            const u32 s = c / slab_w;
            const u32 lc = c - s * slab_w;
            scols[s].push_back((b << 30) | lc);
            if (can_3b) {
                sclo[s].push_back(static_cast<u16>(lc & 0xffffu));
                schi[s].push_back(static_cast<u8>((b << 6) | (lc >> 16)));
            }
        }
        rp[r + 1] = static_cast<u32>(cols.size());
        for (u32 s = 0; s < n_slabs; ++s) srp[s][r + 1] = static_cast<u32>(scols[s].size());
    }

    u32 *d_rp = nullptr, *d_cols = nullptr;
    CUDA_CHECK(cudaMalloc(&d_rp, static_cast<size_t>(n + 1) * sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&d_cols, static_cast<size_t>(nnz) * sizeof(u32)));
    CUDA_CHECK(cudaMemcpy(d_rp, rp.data(), static_cast<size_t>(n + 1) * sizeof(u32), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cols, cols.data(), static_cast<size_t>(nnz) * sizeof(u32), cudaMemcpyHostToDevice));

    std::vector<u32*> d_srp(n_slabs, nullptr), d_scols(n_slabs, nullptr);
    std::vector<u16*> d_sclo(n_slabs, nullptr);
    std::vector<u8*>  d_schi(n_slabs, nullptr);
    for (u32 s = 0; s < n_slabs; ++s) {
        CUDA_CHECK(cudaMalloc(&d_srp[s], static_cast<size_t>(n + 1) * sizeof(u32)));
        CUDA_CHECK(cudaMalloc(&d_scols[s], scols[s].size() * sizeof(u32)));
        CUDA_CHECK(cudaMemcpy(d_srp[s], srp[s].data(), static_cast<size_t>(n + 1) * sizeof(u32), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_scols[s], scols[s].data(), scols[s].size() * sizeof(u32), cudaMemcpyHostToDevice));
        if (can_3b) {
            CUDA_CHECK(cudaMalloc(&d_sclo[s], sclo[s].size() * sizeof(u16)));
            CUDA_CHECK(cudaMalloc(&d_schi[s], schi[s].size() * sizeof(u8)));
            CUDA_CHECK(cudaMemcpy(d_sclo[s], sclo[s].data(), sclo[s].size() * sizeof(u16), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_schi[s], schi[s].data(), schi[s].size() * sizeof(u8), cudaMemcpyHostToDevice));
        }
    }

    U192 *d_x = nullptr, *d_y = nullptr, *d_y2 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, static_cast<size_t>(n) * sizeof(U192)));
    CUDA_CHECK(cudaMalloc(&d_y, static_cast<size_t>(n) * sizeof(U192)));
    CUDA_CHECK(cudaMalloc(&d_y2, static_cast<size_t>(n) * sizeof(U192)));
    {
        std::vector<U192> hx(n);
        for (u32 i = 0; i < n; ++i) hx[i] = rand_elem_mont_n(f, rng);
        CUDA_CHECK(cudaMemcpy(d_x, hx.data(), static_cast<size_t>(n) * sizeof(U192), cudaMemcpyHostToDevice));
    }

    const u32 grid = (n + 255u) / 256u;
    const u32 grid_h = (n_heavy + 7u) / 8u;
    const u32 grid_l = ((n - n_heavy) + 255u) / 256u;

    cudaStream_t st{};
    CUDA_CHECK(cudaStreamCreate(&st));
    cudaEvent_t e0{}, e1{};
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));

    k_unblocked_w1<<<grid, 256u, 0, st>>>(f, m_mont, n, d_rp, d_cols, d_x, d_y);
    CUDA_CHECK(cudaStreamSynchronize(st));

    int rc = 0;
    auto run_split = [&]() {
        for (u32 s = 0; s < n_slabs; ++s) {
            if (n_heavy) k_slab_split_heavy<<<grid_h, 256u, 0, st>>>(f, m_mont, n_heavy, s * slab_w, d_srp[s], d_scols[s], d_x, d_y2, s == 0);
            if (grid_l) k_slab_split_light<<<grid_l, 256u, 0, st>>>(f, m_mont, n_heavy, n, s * slab_w, d_srp[s], d_scols[s], d_x, d_y2, s == 0);
        }
    };

    const size_t max_persist = prop.persistingL2CacheMaxSize;
    auto pin_slab = [&](u32 s) {
        const size_t col_off = static_cast<size_t>(s) * slab_w;
        if (col_off >= n || max_persist == 0) return;
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.base_ptr = static_cast<void*>(d_x + col_off);
        const size_t cnt = std::min(static_cast<size_t>(slab_w), static_cast<size_t>(n) - col_off);
        attr.accessPolicyWindow.num_bytes = std::min(cnt * sizeof(U192), max_persist);
        attr.accessPolicyWindow.hitRatio = 1.0f;
        attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
        CUDA_CHECK(cudaStreamSetAttribute(st, cudaStreamAttributeAccessPolicyWindow, &attr));
    };

    if (selftest) {
        for (u32 s = 0; s < n_slabs; ++s)
            k_slab_w1_std<<<grid, 256u, 0, st>>>(f, m_mont, n, s * slab_w, d_srp[s], d_scols[s], d_x, d_y2, s == 0);
        CUDA_CHECK(cudaStreamSynchronize(st));
        if (!verify_all_rows(d_y, d_y2, n, "slab_w1_std")) rc = 1;

        if (!rc) {
            for (u32 s = 0; s < n_slabs; ++s)
                k_slab_w1_cs<<<grid, 256u, 0, st>>>(f, m_mont, n, s * slab_w, d_srp[s], d_scols[s], d_x, d_y2, s == 0);
            CUDA_CHECK(cudaStreamSynchronize(st));
            if (!verify_all_rows(d_y, d_y2, n, "slab_w1_cs")) rc = 1;
        }

        if (!rc) {
            run_split();
            CUDA_CHECK(cudaStreamSynchronize(st));
            if (!verify_all_rows(d_y, d_y2, n, "slab_w1_split")) rc = 1;
        }

        if (!rc && max_persist > 0) {
            CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, max_persist));
            for (u32 s = 0; s < n_slabs; ++s) {
                pin_slab(s);
                k_slab_w1_cs<<<grid, 256u, 0, st>>>(f, m_mont, n, s * slab_w, d_srp[s], d_scols[s], d_x, d_y2, s == 0);
            }
            CUDA_CHECK(cudaStreamSynchronize(st));
            if (!verify_all_rows(d_y, d_y2, n, "slab_w1_cs_L2pin")) rc = 1;
        }

        if (!rc && can_3b) {
            for (u32 s = 0; s < n_slabs; ++s)
                k_slab_w1_3b<<<grid, 256u, 0, st>>>(f, m_mont, n, s * slab_w, d_srp[s], d_sclo[s], d_schi[s], d_x, d_y2, s == 0);
            CUDA_CHECK(cudaStreamSynchronize(st));
            if (!verify_all_rows(d_y, d_y2, n, "slab_w1_3b")) rc = 1;
        }
        if (!rc) {
            std::printf("[PASS] bwc_phi6_slab_192 selftest: all variants exact bit-for-bit match (%u rows)\n", n);
        }
    } else {
        auto bench = [&](const char* name, const std::function<void()>& fn) {
            fn();
            CUDA_CHECK(cudaStreamSynchronize(st));
            CUDA_CHECK(cudaEventRecord(e0, st));
            for (int it = 0; it < iters; ++it) fn();
            CUDA_CHECK(cudaEventRecord(e1, st));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ms = 0.f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            const double g = (ms > 0.f) ? (static_cast<double>(nnz) * iters / (ms * 1e6)) : 0.0;
            std::printf("  %-26s: %6.2f Gnz/s  (%.2f ms/iter)\n", name, g, ms / iters);
        };

        bench("unblocked_W1", [&]() { k_unblocked_w1<<<grid, 256u, 0, st>>>(f, m_mont, n, d_rp, d_cols, d_x, d_y); });
        bench("slab_W1_std", [&]() {
            for (u32 s = 0; s < n_slabs; ++s)
                k_slab_w1_std<<<grid, 256u, 0, st>>>(f, m_mont, n, s * slab_w, d_srp[s], d_scols[s], d_x, d_y2, s == 0);
        });
        bench("slab_W1_cs", [&]() {
            for (u32 s = 0; s < n_slabs; ++s)
                k_slab_w1_cs<<<grid, 256u, 0, st>>>(f, m_mont, n, s * slab_w, d_srp[s], d_scols[s], d_x, d_y2, s == 0);
        });

        if (max_persist > 0) {
            CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, max_persist));
            bench("slab_W1_cs_L2pin", [&]() {
                for (u32 s = 0; s < n_slabs; ++s) {
                    pin_slab(s);
                    k_slab_w1_cs<<<grid, 256u, 0, st>>>(f, m_mont, n, s * slab_w, d_srp[s], d_scols[s], d_x, d_y2, s == 0);
                }
            });
            bench("slab_W1_split_L2pin", [&]() {
                for (u32 s = 0; s < n_slabs; ++s) {
                    pin_slab(s);
                    if (n_heavy) k_slab_split_heavy<<<grid_h, 256u, 0, st>>>(f, m_mont, n_heavy, s * slab_w, d_srp[s], d_scols[s], d_x, d_y2, s == 0);
                    if (grid_l) k_slab_split_light<<<grid_l, 256u, 0, st>>>(f, m_mont, n_heavy, n, s * slab_w, d_srp[s], d_scols[s], d_x, d_y2, s == 0);
                }
            });
            if (can_3b) {
                bench("slab_W1_3B_cs_L2pin", [&]() {
                    for (u32 s = 0; s < n_slabs; ++s) {
                        pin_slab(s);
                        k_slab_w1_3b<<<grid, 256u, 0, st>>>(f, m_mont, n, s * slab_w, d_srp[s], d_sclo[s], d_schi[s], d_x, d_y2, s == 0);
                    }
                });
            }
        }
    }

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaStreamDestroy(st);
    cudaFree(d_rp); cudaFree(d_cols);
    for (u32 s = 0; s < n_slabs; ++s) {
        cudaFree(d_srp[s]); cudaFree(d_scols[s]);
        if (d_sclo[s]) cudaFree(d_sclo[s]);
        if (d_schi[s]) cudaFree(d_schi[s]);
    }
    cudaFree(d_x); cudaFree(d_y); cudaFree(d_y2);
    return rc;
}
