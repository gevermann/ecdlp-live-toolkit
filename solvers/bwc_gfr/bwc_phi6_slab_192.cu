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
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

#include "gfr_field_n.hpp"
#include "bm_hgcd.hpp"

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

// Exact Z[omega_6] + dense SM GPU SpMV over U192 mod R (handles arbitrary int32 multiplicity val
// and omega_6^j = c0 + c1*M with omega_6 = -M mod R, matching merge_mnt6_159.py / collect_mnt6_159.py).
__global__ void k_phi6_spmv_sm(
    MontCtx192 f, U192 m_mont, u32 nrows, u32 ncols, u32 nsm,
    const u32* __restrict__ rp, const u32* __restrict__ cols,
    const u8* __restrict__ jexp, const int32_t* __restrict__ vals,
    const U192* __restrict__ sm_mont, const U192* __restrict__ x, U192* __restrict__ y
) {
    const u32 r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= nrows) return;
    constexpr int8_t C0[6] = {1, 0, -1, -1, 0, 1};
    constexpr int8_t C1[6] = {0, -1, -1, 0, 1, 1};
    U192 a0 = U192::zero(), a1 = U192::zero();
    for (u32 i = rp[r], e = rp[r + 1]; i < e; ++i) {
        const u32 c = cols[i];
        const u32 j = jexp[i];
        const int32_t v = vals[i];
        const U192 xv = x[c];
        const int8_t c0 = C0[j], c1 = C1[j];
        if (v == 1) {
            if (c0 == 1) a0 = f.add(a0, xv); else if (c0 == -1) a0 = f.sub(a0, xv);
            if (c1 == 1) a1 = f.add(a1, xv); else if (c1 == -1) a1 = f.sub(a1, xv);
        } else if (v == -1) {
            if (c0 == 1) a0 = f.sub(a0, xv); else if (c0 == -1) a0 = f.add(a0, xv);
            if (c1 == 1) a1 = f.sub(a1, xv); else if (c1 == -1) a1 = f.add(a1, xv);
        } else if (v != 0) {
            if (c0 != 0) a0 = f.add(a0, f.mul(f.from_i64_mont(static_cast<int64_t>(v) * c0), xv));
            if (c1 != 0) a1 = f.add(a1, f.mul(f.from_i64_mont(static_cast<int64_t>(v) * c1), xv));
        }
    }
    U192 sum = f.add(a0, f.mul(m_mont, a1));
    if (nsm > 0u && sm_mont != nullptr) {
        const size_t base = static_cast<size_t>(r) * nsm;
        for (u32 s = 0u; s < nsm; ++s) {
            sum = f.add(sum, f.mul(sm_mont[base + s], x[ncols + s]));
        }
    }
    y[r] = sum;
}

__global__ void k_dot_partial_192(
    MontCtx192 f, const U192* __restrict__ u, const U192* __restrict__ v,
    u32 n, U192* __restrict__ partials
) {
    U192 acc = U192::zero();
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        acc = f.add(acc, f.mul(u[i], v[i]));
    }
    __shared__ u64 sw[3][8];
    for (int off = 16; off > 0; off >>= 1) {
        U192 o;
        o.w[0] = __shfl_down_sync(0xffffffffu, acc.w[0], off);
        o.w[1] = __shfl_down_sync(0xffffffffu, acc.w[1], off);
        o.w[2] = __shfl_down_sync(0xffffffffu, acc.w[2], off);
        acc = f.add(acc, o);
    }
    if ((threadIdx.x & 31u) == 0u) {
        const u32 warp = threadIdx.x >> 5;
        sw[0][warp] = acc.w[0]; sw[1][warp] = acc.w[1]; sw[2][warp] = acc.w[2];
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        U192 sum = U192::zero();
        for (u32 w = 0u; w < 8u; ++w) {
            U192 t; t.w[0] = sw[0][w]; t.w[1] = sw[1][w]; t.w[2] = sw[2][w];
            sum = f.add(sum, t);
        }
        partials[blockIdx.x] = sum;
    }
}

__global__ void k_dot_finalize_192(
    MontCtx192 f, const U192* __restrict__ partials, u32 nblocks,
    U192* __restrict__ seq_out, size_t idx
) {
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    U192 sum = U192::zero();
    for (u32 i = 0u; i < nblocks; ++i) sum = f.add(sum, partials[i]);
    seq_out[idx] = sum;
}

__global__ void k_axpy_192(MontCtx192 f, U192 coef, const U192* __restrict__ x, u32 n, U192* __restrict__ y) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = f.add(y[i], f.mul(coef, x[i]));
}

static void cpu_phi6_spmv_sm(
    const MontCtx192& f, const U192& m_mont, const Phi6CsrMatrix& m,
    const DenseSmMatrix<3>* sm_mont, const U192* x, U192* y
) {
    static const int8_t C0[6] = {1, 0, -1, -1, 0, 1};
    static const int8_t C1[6] = {0, -1, -1, 0, 1, 1};
    for (u32 r = 0u; r < m.nrows; ++r) {
        U192 a0 = U192::zero(), a1 = U192::zero();
        for (u32 i = m.row_ptr[r], e = m.row_ptr[r + 1]; i < e; ++i) {
            const U192& xv = x[m.cols[i]];
            const u32 j = m.j_exp[i];
            const int64_t v = m.vals[i];
            if (v == 0) continue;
            const int64_t w0 = v * C0[j], w1 = v * C1[j];
            if (w0 == 1) a0 = f.add(a0, xv);
            else if (w0 == -1) a0 = f.sub(a0, xv);
            else if (w0 != 0) a0 = f.add(a0, f.mul(f.from_i64_mont(w0), xv));
            if (w1 == 1) a1 = f.add(a1, xv);
            else if (w1 == -1) a1 = f.sub(a1, xv);
            else if (w1 != 0) a1 = f.add(a1, f.mul(f.from_i64_mont(w1), xv));
        }
        U192 sum = f.add(a0, f.mul(m_mont, a1));
        if (sm_mont && sm_mont->nsm > 0u) {
            const size_t base = static_cast<size_t>(r) * sm_mont->nsm;
            for (u32 s = 0u; s < sm_mont->nsm; ++s) {
                sum = f.add(sum, f.mul(sm_mont->data[base + s], x[m.ncols + s]));
            }
        }
        y[r] = sum;
    }
}

static int cmd_solve_phi6(const std::string& phi6_path, const std::string& sm_path,
                          const std::string& out_path, u64 seed, bool use_hgcd) {
    const U192 mnt_r = U192::from_hex("0x248abc9cebcc918727469694bc7f6b835b34c6fd");
    const U192 mnt_m = U192::from_hex("0xa7861529d98d1433ef32");
    const MontCtx192 f = MontCtx192::make(mnt_r);
    const U192 m_mont = f.to_mont(mnt_m);

    const Phi6CsrMatrix m = Phi6CsrMatrix::load_phi6_text(phi6_path);
    const DenseSmMatrix<3> sm = sm_path.empty() ? DenseSmMatrix<3>{} : DenseSmMatrix<3>::load_sm_text(sm_path);
    if (!sm_path.empty()) {
        if (!sm.mod.eq(mnt_r)) {
            std::fprintf(stderr, "ERROR: SM modulus does not match MNT6-159 R\n");
            return 1;
        }
        if (sm.nrows != m.nrows) {
            std::fprintf(stderr, "ERROR: SM nrows (%u) != phi6 nrows (%u)\n", sm.nrows, m.nrows);
            return 1;
        }
    }
    const u32 nsm = sm_path.empty() ? 0u : sm.nsm;
    if (m.nrows == 0u || static_cast<u64>(m.ncols) + nsm != static_cast<u64>(m.nrows)) {
        std::fprintf(stderr, "ERROR: solve requires square augmented [Phi6 | SM] (nrows=%u ncols=%u nsm=%u)\n",
                     m.nrows, m.ncols, nsm);
        return 1;
    }
    const DenseSmMatrix<3> sm_mont = sm_path.empty() ? DenseSmMatrix<3>{} : sm.to_mont_copy(f);
    const u32 dim = m.nrows;
    const size_t seq_len = 2u * static_cast<size_t>(dim);
    const u32 grid = (dim + 255u) / 256u;
    const u32 dot_blocks = std::min<u32>(256u, grid);

    u32 *d_rp = nullptr, *d_cols = nullptr;
    u8* d_jexp = nullptr;
    int32_t* d_vals = nullptr;
    U192 *d_sm = nullptr, *d_u = nullptr, *d_v = nullptr, *d_cur = nullptr, *d_nxt = nullptr, *d_w = nullptr;
    U192 *d_part = nullptr, *d_seq = nullptr;
    CUDA_CHECK(cudaMalloc(&d_rp, m.row_ptr.size() * sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&d_cols, std::max<size_t>(1u, m.cols.size()) * sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&d_jexp, std::max<size_t>(1u, m.j_exp.size()) * sizeof(u8)));
    CUDA_CHECK(cudaMalloc(&d_vals, std::max<size_t>(1u, m.vals.size()) * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_rp, m.row_ptr.data(), m.row_ptr.size() * sizeof(u32), cudaMemcpyHostToDevice));
    if (!m.cols.empty()) {
        CUDA_CHECK(cudaMemcpy(d_cols, m.cols.data(), m.cols.size() * sizeof(u32), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_jexp, m.j_exp.data(), m.j_exp.size() * sizeof(u8), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vals, m.vals.data(), m.vals.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }
    if (nsm > 0u) {
        CUDA_CHECK(cudaMalloc(&d_sm, sm_mont.data.size() * sizeof(U192)));
        CUDA_CHECK(cudaMemcpy(d_sm, sm_mont.data.data(), sm_mont.data.size() * sizeof(U192), cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMalloc(&d_u, size_t(dim) * sizeof(U192)));
    CUDA_CHECK(cudaMalloc(&d_v, size_t(dim) * sizeof(U192)));
    CUDA_CHECK(cudaMalloc(&d_cur, size_t(dim) * sizeof(U192)));
    CUDA_CHECK(cudaMalloc(&d_nxt, size_t(dim) * sizeof(U192)));
    CUDA_CHECK(cudaMalloc(&d_w, size_t(dim) * sizeof(U192)));
    CUDA_CHECK(cudaMalloc(&d_part, size_t(dot_blocks) * sizeof(U192)));
    CUDA_CHECK(cudaMalloc(&d_seq, seq_len * sizeof(U192)));

    std::vector<U192> hu(dim), hv(dim), h_seq(seq_len), hw(dim), sol;
    std::mt19937_64 rng(seed);
    auto vec_nz = [&](const std::vector<U192>& vec) {
        for (const auto& e : vec) if (!e.is_zero()) return true;
        return false;
    };

    bool found = false;
    for (int trial = 0; trial < 8 && !found; ++trial) {
        for (u32 i = 0u; i < dim; ++i) {
            hu[i] = rand_elem_mont_n(f, rng);
            hv[i] = rand_elem_mont_n(f, rng);
        }
        CUDA_CHECK(cudaMemcpy(d_u, hu.data(), size_t(dim) * sizeof(U192), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v, hv.data(), size_t(dim) * sizeof(U192), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cur, d_v, size_t(dim) * sizeof(U192), cudaMemcpyDeviceToDevice));
        U192 *p_cur = d_cur, *p_nxt = d_nxt;
        for (size_t k = 0u; k < seq_len; ++k) {
            k_dot_partial_192<<<dot_blocks, 256u>>>(f, d_u, p_cur, dim, d_part);
            k_dot_finalize_192<<<1, 1>>>(f, d_part, dot_blocks, d_seq, k);
            if (k + 1u < seq_len) {
                k_phi6_spmv_sm<<<grid, 256u>>>(f, m_mont, dim, m.ncols, nsm, d_rp, d_cols, d_jexp, d_vals, d_sm, p_cur, p_nxt);
                std::swap(p_cur, p_nxt);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(h_seq.data(), d_seq, seq_len * sizeof(U192), cudaMemcpyDeviceToHost));
        const std::vector<U192> C = use_hgcd ? bm_hgcd_gfr_n(f, h_seq) : berlekamp_massey_gfr_n(f, h_seq);
        if (C.empty()) continue;
        const size_t L = C.size() - 1u;
        if (L == 0u) continue;
        size_t d = 0u;
        while (d <= L && C[L - d].is_zero()) ++d;
        if (d > L) continue;
        CUDA_CHECK(cudaMemset(d_w, 0, size_t(dim) * sizeof(U192)));
        CUDA_CHECK(cudaMemcpy(d_cur, d_v, size_t(dim) * sizeof(U192), cudaMemcpyDeviceToDevice));
        p_cur = d_cur; p_nxt = d_nxt;
        for (size_t j = d; j <= L; ++j) {
            const U192 coef = C[L - j];
            if (!coef.is_zero()) k_axpy_192<<<grid, 256u>>>(f, coef, p_cur, dim, d_w);
            if (j < L) {
                k_phi6_spmv_sm<<<grid, 256u>>>(f, m_mont, dim, m.ncols, nsm, d_rp, d_cols, d_jexp, d_vals, d_sm, p_cur, p_nxt);
                std::swap(p_cur, p_nxt);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(hw.data(), d_w, size_t(dim) * sizeof(U192), cudaMemcpyDeviceToHost));
        if (!vec_nz(hw)) continue;
        U192 *p_w = d_w, *p_tmp = d_nxt;
        for (size_t step = 0u; step <= d; ++step) {
            k_phi6_spmv_sm<<<grid, 256u>>>(f, m_mont, dim, m.ncols, nsm, d_rp, d_cols, d_jexp, d_vals, d_sm, p_w, p_tmp);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(hv.data(), p_tmp, size_t(dim) * sizeof(U192), cudaMemcpyDeviceToHost));
            if (!vec_nz(hv)) {
                sol.resize(dim);
                CUDA_CHECK(cudaMemcpy(sol.data(), p_w, size_t(dim) * sizeof(U192), cudaMemcpyDeviceToHost));
                found = true;
                break;
            }
            std::swap(p_w, p_tmp);
        }
    }

    cudaFree(d_rp); cudaFree(d_cols); cudaFree(d_jexp); cudaFree(d_vals);
    if (d_sm) cudaFree(d_sm);
    cudaFree(d_u); cudaFree(d_v); cudaFree(d_cur); cudaFree(d_nxt); cudaFree(d_w);
    cudaFree(d_part); cudaFree(d_seq);

    if (!found || !vec_nz(sol)) {
        std::fprintf(stderr, "ERROR: Wiedemann failed to find a nontrivial nullspace vector\n");
        return 1;
    }
    std::vector<U192> res(dim);
    cpu_phi6_spmv_sm(f, m_mont, m, nsm ? &sm_mont : nullptr, sol.data(), res.data());
    for (u32 r = 0u; r < dim; ++r) {
        if (!res[r].is_zero()) {
            std::fprintf(stderr, "ERROR: CPU verification residual nonzero at row %u\n", r);
            return 1;
        }
    }
    std::printf("[PASS] bwc_phi6_slab_192 solve (%s): dim=%u (%u+%uSM) nnz=%zu (M*x == 0 mod R verified!)\n",
                use_hgcd ? "hgcd-ntt" : "scalar", dim, m.ncols, nsm, m.nnz());
    if (!out_path.empty()) {
        const std::string tmp_out = out_path + "." + std::to_string(static_cast<unsigned long>(::getpid())) + ".tmp";
        std::ofstream out(tmp_out);
        if (!out) { std::fprintf(stderr, "ERROR: cannot write %s\n", tmp_out.c_str()); return 1; }
        out << "# mnt6-159 bwc_phi6_slab_192 nullspace vector (dim=" << dim << ")\n";
        for (const auto& v : sol) out << f.from_mont(v).to_hex() << "\n";
        out.flush();
        bool ok_w = out.good();
        out.close();
        if (!ok_w || out.fail()) { std::remove(tmp_out.c_str()); std::fprintf(stderr, "ERROR: I/O error writing %s\n", tmp_out.c_str()); return 1; }
        if (std::rename(tmp_out.c_str(), out_path.c_str()) != 0) {
            std::remove(tmp_out.c_str());
            std::fprintf(stderr, "ERROR: rename %s -> %s failed\n", tmp_out.c_str(), out_path.c_str());
            return 1;
        }
    }
    return 0;
}

static u64 parse_u64_seed_strict_phi6(const std::string& tok) {
    if (tok.empty()) throw std::invalid_argument("empty --seed");
    int base = 10;
    size_t start = 0u;
    if (tok.size() > 2u && tok[0] == '0' && (tok[1] == 'x' || tok[1] == 'X')) {
        base = 16; start = 2u;
    }
    if (start == tok.size()) throw std::invalid_argument("invalid --seed: " + tok);
    for (size_t i = start; i < tok.size(); ++i) {
        char c = tok[i];
        bool ok = (c >= '0' && c <= '9') || (base == 16 && ((c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')));
        if (!ok) throw std::invalid_argument("invalid --seed: " + tok);
    }
    errno = 0;
    char* end = nullptr;
    unsigned long long v = std::strtoull(tok.c_str(), &end, base);
    if (errno == ERANGE || !end || *end != '\0') throw std::invalid_argument("out-of-range --seed: " + tok);
    return static_cast<u64>(v);
}

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "solve") {
        try {
            std::string phi6_p, sm_p, out_p, bm_mode = "hgcd";
            u64 seed = 0x159ULL;
            for (int i = 2; i < argc; ++i) {
                std::string a = argv[i];
                if (a == "--phi6" && i + 1 < argc) phi6_p = argv[++i];
                else if (a == "--sm" && i + 1 < argc) sm_p = argv[++i];
                else if (a == "--out" && i + 1 < argc) out_p = argv[++i];
                else if (a == "--seed" && i + 1 < argc) seed = parse_u64_seed_strict_phi6(argv[++i]);
                else if (a == "--bm" && i + 1 < argc) bm_mode = argv[++i];
                else {
                    std::fprintf(stderr, "Usage: %s solve --phi6 <m.phi6> [--sm <m.sm>] [--out <x.txt>] [--seed S] [--bm hgcd|scalar]\n", argv[0]);
                    return 2;
                }
            }
            if (phi6_p.empty() || (bm_mode != "hgcd" && bm_mode != "scalar")) {
                std::fprintf(stderr, "Usage: %s solve --phi6 <m.phi6> [--sm <m.sm>] [--out <x.txt>] [--seed S] [--bm hgcd|scalar]\n", argv[0]);
                return 2;
            }
            return cmd_solve_phi6(phi6_p, sm_p, out_p, seed, bm_mode == "hgcd");
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "ERROR: %s\n", ex.what());
            return 1;
        }
    }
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
