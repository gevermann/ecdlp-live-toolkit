// Clean-room MIT CUDA branchless 4-bucket Phi_6 + fused dense SM SpMV kernel
// over U192 (targeting MNT6-159 158-bit R), with device-resident Krylov benchmark
// and host-driven Wiedemann selftest.
//
// Zero-multiply inner loop: each unit-weight nonzero in the C_6 folded matrix is
// pre-split into 4 unsigned bucket lists (+a0, -a0, +a1, -a1), leaving ONLY ONE
// multiply by m_mont (80-bit M = 2|x| mod R) per row plus nsm dense SM multiplies.
//
// Build: make -C solvers/bwc_gfr bwc_phi6_192 SM=120
#include "gfr_field_n.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace bwc_gfr;

#define CUDA_CHECK(call) do {                                                                 \
    cudaError_t _err = (call);                                                                \
    if (_err != cudaSuccess) {                                                                \
        fprintf(stderr, "CUDA error at %s:%d (%s): %s\n",                                     \
                __FILE__, __LINE__, #call, cudaGetErrorString(_err));                         \
        std::exit(1);                                                                         \
    }                                                                                         \
} while (0)

namespace {

static constexpr uint32_t BLOCK_SIZE = 256u;
static_assert(BLOCK_SIZE == 256u, "warp reductions assume 8 warps/CTA");
static constexpr uint32_t DOT_MAX_BLOCKS = 256u;

template <typename T>
struct CudaBuf {
    T* ptr = nullptr;
    CudaBuf() = default;
    explicit CudaBuf(size_t count) {
        if (count > 0) CUDA_CHECK(cudaMalloc(&ptr, count * sizeof(T)));
    }
    CudaBuf(const CudaBuf&) = delete;
    CudaBuf& operator=(const CudaBuf&) = delete;
    CudaBuf(CudaBuf&& o) noexcept : ptr(o.ptr) { o.ptr = nullptr; }
    CudaBuf& operator=(CudaBuf&& o) noexcept {
        if (this != &o) {
            if (ptr) cudaFree(ptr);
            ptr = o.ptr;
            o.ptr = nullptr;
        }
        return *this;
    }
    ~CudaBuf() {
        if (ptr) cudaFree(ptr);
    }
};

struct DevicePhi6Bucket {
    uint32_t nrows = 0;
    uint32_t ncols = 0;
    uint32_t nsm = 0;
    uint32_t* d_row_ptr[4] = {nullptr, nullptr, nullptr, nullptr};
    uint32_t* d_cols[4] = {nullptr, nullptr, nullptr, nullptr};
    uint32_t* d_ov_row_ptr = nullptr;
    uint32_t* d_ov_cols = nullptr;
    uint8_t*  d_ov_j_exp = nullptr;
    int32_t*  d_ov_vals = nullptr;
    U192*     d_sm_mont = nullptr;

    DevicePhi6Bucket() = default;
    DevicePhi6Bucket(const DevicePhi6Bucket&) = delete;
    DevicePhi6Bucket& operator=(const DevicePhi6Bucket&) = delete;
    DevicePhi6Bucket(DevicePhi6Bucket&& o) noexcept { *this = std::move(o); }
    DevicePhi6Bucket& operator=(DevicePhi6Bucket&& o) noexcept {
        if (this != &o) {
            release();
            nrows = o.nrows; ncols = o.ncols; nsm = o.nsm;
            for (int b = 0; b < 4; ++b) {
                d_row_ptr[b] = o.d_row_ptr[b]; o.d_row_ptr[b] = nullptr;
                d_cols[b] = o.d_cols[b]; o.d_cols[b] = nullptr;
            }
            d_ov_row_ptr = o.d_ov_row_ptr; o.d_ov_row_ptr = nullptr;
            d_ov_cols = o.d_ov_cols; o.d_ov_cols = nullptr;
            d_ov_j_exp = o.d_ov_j_exp; o.d_ov_j_exp = nullptr;
            d_ov_vals = o.d_ov_vals; o.d_ov_vals = nullptr;
            d_sm_mont = o.d_sm_mont; o.d_sm_mont = nullptr;
            o.nrows = o.ncols = o.nsm = 0u;
        }
        return *this;
    }

    void upload(const Phi6BucketCsr& m, const DenseSmMatrix<3>* sm_mont) {
        release();
        const size_t expected_rp = static_cast<size_t>(m.nrows) + 1u;
        for (int b = 0; b < 4; ++b) {
            if (m.row_ptr[b].size() != expected_rp) {
                throw std::invalid_argument("DevicePhi6Bucket::upload: bucket row_ptr size mismatch");
            }
        }
        if (m.ov_row_ptr.size() != expected_rp ||
            m.ov_j_exp.size() != m.ov_cols.size() ||
            m.ov_vals.size() != m.ov_cols.size()) {
            throw std::invalid_argument("DevicePhi6Bucket::upload: overflow array size mismatch");
        }
        if (sm_mont && sm_mont->nrows != m.nrows) {
            throw std::invalid_argument("DevicePhi6Bucket::upload: SM nrows mismatch");
        }
        if (sm_mont && sm_mont->nsm > 0u) {
            if (sm_mont->data.size() != static_cast<size_t>(sm_mont->nrows) * static_cast<size_t>(sm_mont->nsm)) {
                throw std::invalid_argument("DevicePhi6Bucket::upload: SM matrix size mismatch");
            }
        }
        nrows = m.nrows;
        ncols = m.ncols;
        nsm = sm_mont ? sm_mont->nsm : 0u;
        for (int b = 0; b < 4; ++b) {
            const size_t rp_bytes = m.row_ptr[b].size() * sizeof(uint32_t);
            CUDA_CHECK(cudaMalloc(&d_row_ptr[b], rp_bytes));
            CUDA_CHECK(cudaMemcpy(d_row_ptr[b], m.row_ptr[b].data(), rp_bytes, cudaMemcpyHostToDevice));
            if (!m.cols[b].empty()) {
                const size_t c_bytes = m.cols[b].size() * sizeof(uint32_t);
                CUDA_CHECK(cudaMalloc(&d_cols[b], c_bytes));
                CUDA_CHECK(cudaMemcpy(d_cols[b], m.cols[b].data(), c_bytes, cudaMemcpyHostToDevice));
            }
        }
        const size_t ovrp_bytes = m.ov_row_ptr.size() * sizeof(uint32_t);
        CUDA_CHECK(cudaMalloc(&d_ov_row_ptr, ovrp_bytes));
        CUDA_CHECK(cudaMemcpy(d_ov_row_ptr, m.ov_row_ptr.data(), ovrp_bytes, cudaMemcpyHostToDevice));
        if (!m.ov_cols.empty()) {
            const size_t n = m.ov_cols.size();
            CUDA_CHECK(cudaMalloc(&d_ov_cols, n * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&d_ov_j_exp, n * sizeof(uint8_t)));
            CUDA_CHECK(cudaMalloc(&d_ov_vals, n * sizeof(int32_t)));
            CUDA_CHECK(cudaMemcpy(d_ov_cols, m.ov_cols.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ov_j_exp, m.ov_j_exp.data(), n * sizeof(uint8_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ov_vals, m.ov_vals.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice));
        }
        if (sm_mont && nsm > 0u && !sm_mont->data.empty()) {
            const size_t sm_bytes = sm_mont->data.size() * sizeof(U192);
            CUDA_CHECK(cudaMalloc(&d_sm_mont, sm_bytes));
            CUDA_CHECK(cudaMemcpy(d_sm_mont, sm_mont->data.data(), sm_bytes, cudaMemcpyHostToDevice));
        }
    }

    void release() {
        for (int b = 0; b < 4; ++b) {
            if (d_row_ptr[b]) { cudaFree(d_row_ptr[b]); d_row_ptr[b] = nullptr; }
            if (d_cols[b])    { cudaFree(d_cols[b]);    d_cols[b] = nullptr; }
        }
        if (d_ov_row_ptr) { cudaFree(d_ov_row_ptr); d_ov_row_ptr = nullptr; }
        if (d_ov_cols)    { cudaFree(d_ov_cols);    d_ov_cols = nullptr; }
        if (d_ov_j_exp)   { cudaFree(d_ov_j_exp);   d_ov_j_exp = nullptr; }
        if (d_ov_vals)    { cudaFree(d_ov_vals);    d_ov_vals = nullptr; }
        if (d_sm_mont)    { cudaFree(d_sm_mont);    d_sm_mont = nullptr; }
        nrows = ncols = nsm = 0u;
    }

    ~DevicePhi6Bucket() { release(); }
};

// 1 thread per row: zero-multiply branchless 4-bucket accumulation (+a0,-a0,+a1,-a1),
// optional rare |v| > 1 overflow list, single multiply by m_mont, and fused nsm dense SMs.
__global__ void k_spmv_phi6_branchless_192(
    MontCtx192 f,
    U192 m_mont,
    uint32_t nrows,
    uint32_t ncols,
    uint32_t nsm,
    const uint32_t* __restrict__ rp0, const uint32_t* __restrict__ c0,
    const uint32_t* __restrict__ rp1, const uint32_t* __restrict__ c1,
    const uint32_t* __restrict__ rp2, const uint32_t* __restrict__ c2,
    const uint32_t* __restrict__ rp3, const uint32_t* __restrict__ c3,
    const uint32_t* __restrict__ ov_rp,
    const uint32_t* __restrict__ ov_cols,
    const uint8_t* __restrict__ ov_j,
    const int32_t* __restrict__ ov_vals,
    const U192* __restrict__ sm_mont,
    const U192* __restrict__ x,
    U192* __restrict__ y)
{
    const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= nrows) return;

    U192 a0p = U192::zero(), a0n = U192::zero();
    U192 a1p = U192::zero(), a1n = U192::zero();
    for (uint32_t q = rp0[r]; q < rp0[r + 1]; ++q) a0p = f.add(a0p, x[c0[q]]);
    for (uint32_t q = rp1[r]; q < rp1[r + 1]; ++q) a0n = f.add(a0n, x[c1[q]]);
    for (uint32_t q = rp2[r]; q < rp2[r + 1]; ++q) a1p = f.add(a1p, x[c2[q]]);
    for (uint32_t q = rp3[r]; q < rp3[r + 1]; ++q) a1n = f.add(a1n, x[c3[q]]);

    U192 a0 = f.sub(a0p, a0n);
    U192 a1 = f.sub(a1p, a1n);

    for (uint32_t q = ov_rp[r]; q < ov_rp[r + 1]; ++q) {
        int8_t k0 = 0, k1 = 0;
        phi6_c0c1(ov_j[q], k0, k1);
        const int32_t v = ov_vals[q];
        const U192 xj = x[ov_cols[q]];
        a0 = mac_signed_i32(f, a0, k0, v, xj);
        a1 = mac_signed_i32(f, a1, k1, v, xj);
    }

    U192 acc = a1.is_zero() ? a0 : f.add(a0, f.mul(m_mont, a1));
    if (nsm > 0u && sm_mont != nullptr) {
        const U192* x_sm = x + ncols;
        const size_t base = static_cast<size_t>(r) * nsm;
        for (uint32_t s = 0u; s < nsm; ++s) {
            const U192 sv = sm_mont[base + s];
            if (!sv.is_zero()) acc = f.add(acc, f.mul(sv, x_sm[s]));
        }
    }
    y[r] = acc;
}

__device__ __forceinline__ U192 warp_reduce_u192(const MontCtx192& f, U192 acc) {
    for (int off = 16; off > 0; off >>= 1) {
        U192 o;
        o.w[0] = __shfl_down_sync(0xffffffffu, acc.w[0], off);
        o.w[1] = __shfl_down_sync(0xffffffffu, acc.w[1], off);
        o.w[2] = __shfl_down_sync(0xffffffffu, acc.w[2], off);
        acc = f.add(acc, o);
    }
    return acc;
}

// 1 warp (32 lanes) per row: coalesces skewed/dense power-law rows without thread divergence.
__global__ void k_spmv_phi6_branchless_warp_192(
    MontCtx192 f,
    U192 m_mont,
    uint32_t nrows,
    uint32_t ncols,
    uint32_t nsm,
    const uint32_t* __restrict__ rp0, const uint32_t* __restrict__ c0,
    const uint32_t* __restrict__ rp1, const uint32_t* __restrict__ c1,
    const uint32_t* __restrict__ rp2, const uint32_t* __restrict__ c2,
    const uint32_t* __restrict__ rp3, const uint32_t* __restrict__ c3,
    const uint32_t* __restrict__ ov_rp,
    const uint32_t* __restrict__ ov_cols,
    const uint8_t* __restrict__ ov_j,
    const int32_t* __restrict__ ov_vals,
    const U192* __restrict__ sm_mont,
    const U192* __restrict__ x,
    U192* __restrict__ y)
{
    const uint32_t global_warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    if (global_warp >= nrows) return;
    const uint32_t r = global_warp;

    U192 a0p = U192::zero(), a0n = U192::zero();
    U192 a1p = U192::zero(), a1n = U192::zero();
    for (uint64_t q = static_cast<uint64_t>(rp0[r]) + lane; q < rp0[r + 1]; q += 32u) a0p = f.add(a0p, x[c0[q]]);
    for (uint64_t q = static_cast<uint64_t>(rp1[r]) + lane; q < rp1[r + 1]; q += 32u) a0n = f.add(a0n, x[c1[q]]);
    for (uint64_t q = static_cast<uint64_t>(rp2[r]) + lane; q < rp2[r + 1]; q += 32u) a1p = f.add(a1p, x[c2[q]]);
    for (uint64_t q = static_cast<uint64_t>(rp3[r]) + lane; q < rp3[r + 1]; q += 32u) a1n = f.add(a1n, x[c3[q]]);

    U192 a0 = f.sub(a0p, a0n);
    U192 a1 = f.sub(a1p, a1n);
    for (uint64_t q = static_cast<uint64_t>(ov_rp[r]) + lane; q < ov_rp[r + 1]; q += 32u) {
        int8_t k0 = 0, k1 = 0;
        phi6_c0c1(ov_j[q], k0, k1);
        const int32_t v = ov_vals[q];
        const U192 xj = x[ov_cols[q]];
        a0 = mac_signed_i32(f, a0, k0, v, xj);
        a1 = mac_signed_i32(f, a1, k1, v, xj);
    }

    a0 = warp_reduce_u192(f, a0);
    a1 = warp_reduce_u192(f, a1);
    if (lane == 0u) {
        U192 acc = a1.is_zero() ? a0 : f.add(a0, f.mul(m_mont, a1));
        if (nsm > 0u && sm_mont != nullptr) {
            const U192* x_sm = x + ncols;
            const size_t base = static_cast<size_t>(r) * nsm;
            for (uint32_t s = 0u; s < nsm; ++s) {
                const U192 sv = sm_mont[base + s];
                if (!sv.is_zero()) acc = f.add(acc, f.mul(sv, x_sm[s]));
            }
        }
        y[r] = acc;
    }
}

// Batched W=4 AoS kernel (1 thread per row): reuses each 4-byte col index across 4 Krylov lanes.
static constexpr uint32_t BATCH_W = 4u;
__global__ void k_spmv_phi6_branchless_batch4_192(
    MontCtx192 f,
    U192 m_mont,
    uint32_t nrows,
    uint32_t ncols,
    uint32_t nsm,
    const uint32_t* __restrict__ rp0, const uint32_t* __restrict__ c0,
    const uint32_t* __restrict__ rp1, const uint32_t* __restrict__ c1,
    const uint32_t* __restrict__ rp2, const uint32_t* __restrict__ c2,
    const uint32_t* __restrict__ rp3, const uint32_t* __restrict__ c3,
    const uint32_t* __restrict__ ov_rp,
    const uint32_t* __restrict__ ov_cols,
    const uint8_t* __restrict__ ov_j,
    const int32_t* __restrict__ ov_vals,
    const U192* __restrict__ sm_mont,
    const U192* __restrict__ x,
    U192* __restrict__ y)
{
    const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= nrows) return;

    // Accumulate directly into 2 arrays (48 regs instead of 96) and write yr[w] once.
    U192 a0[BATCH_W], a1[BATCH_W];
    #pragma unroll
    for (uint32_t w = 0u; w < BATCH_W; ++w) {
        a0[w] = U192::zero();
        a1[w] = U192::zero();
    }
    for (uint32_t q = rp0[r]; q < rp0[r + 1]; ++q) {
        const U192* xc = x + static_cast<size_t>(c0[q]) * BATCH_W;
        #pragma unroll
        for (uint32_t w = 0u; w < BATCH_W; ++w) a0[w] = f.add(a0[w], xc[w]);
    }
    for (uint32_t q = rp1[r]; q < rp1[r + 1]; ++q) {
        const U192* xc = x + static_cast<size_t>(c1[q]) * BATCH_W;
        #pragma unroll
        for (uint32_t w = 0u; w < BATCH_W; ++w) a0[w] = f.sub(a0[w], xc[w]);
    }
    for (uint32_t q = rp2[r]; q < rp2[r + 1]; ++q) {
        const U192* xc = x + static_cast<size_t>(c2[q]) * BATCH_W;
        #pragma unroll
        for (uint32_t w = 0u; w < BATCH_W; ++w) a1[w] = f.add(a1[w], xc[w]);
    }
    for (uint32_t q = rp3[r]; q < rp3[r + 1]; ++q) {
        const U192* xc = x + static_cast<size_t>(c3[q]) * BATCH_W;
        #pragma unroll
        for (uint32_t w = 0u; w < BATCH_W; ++w) a1[w] = f.sub(a1[w], xc[w]);
    }
    for (uint32_t q = ov_rp[r]; q < ov_rp[r + 1]; ++q) {
        int8_t k0 = 0, k1 = 0;
        phi6_c0c1(ov_j[q], k0, k1);
        const int32_t v = ov_vals[q];
        const U192* xc = x + static_cast<size_t>(ov_cols[q]) * BATCH_W;
        #pragma unroll
        for (uint32_t w = 0u; w < BATCH_W; ++w) {
            a0[w] = mac_signed_i32(f, a0[w], k0, v, xc[w]);
            a1[w] = mac_signed_i32(f, a1[w], k1, v, xc[w]);
        }
    }
    #pragma unroll
    for (uint32_t w = 0u; w < BATCH_W; ++w) {
        if (!a1[w].is_zero()) a0[w] = f.add(a0[w], f.mul(m_mont, a1[w]));
    }
    if (nsm > 0u && sm_mont != nullptr) {
        const U192* x_sm = x + static_cast<size_t>(ncols) * BATCH_W;
        const size_t base = static_cast<size_t>(r) * nsm;
        for (uint32_t s = 0u; s < nsm; ++s) {
            const U192 sv = sm_mont[base + s];
            if (sv.is_zero()) continue;
            const U192* xs = x_sm + static_cast<size_t>(s) * BATCH_W;
            #pragma unroll
            for (uint32_t w = 0u; w < BATCH_W; ++w) a0[w] = f.add(a0[w], f.mul(sv, xs[w]));
        }
    }
    U192* yr = y + static_cast<size_t>(r) * BATCH_W;
    #pragma unroll
    for (uint32_t w = 0u; w < BATCH_W; ++w) yr[w] = a0[w];
}

__global__ void k_dot_partial_192(
    MontCtx192 f, const U192* __restrict__ u, const U192* __restrict__ v,
    uint32_t n, U192* __restrict__ partials)
{
    U192 acc = U192::zero();
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < static_cast<size_t>(n); i += stride) {
        acc = f.add(acc, f.mul(u[i], v[i]));
    }
    __shared__ uint64_t sw0[BLOCK_SIZE / 32u];
    __shared__ uint64_t sw1[BLOCK_SIZE / 32u];
    __shared__ uint64_t sw2[BLOCK_SIZE / 32u];
    for (int off = 16; off > 0; off >>= 1) {
        U192 o;
        o.w[0] = __shfl_down_sync(0xffffffffu, acc.w[0], off);
        o.w[1] = __shfl_down_sync(0xffffffffu, acc.w[1], off);
        o.w[2] = __shfl_down_sync(0xffffffffu, acc.w[2], off);
        acc = f.add(acc, o);
    }
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    if (lane == 0u) {
        sw0[warp] = acc.w[0];
        sw1[warp] = acc.w[1];
        sw2[warp] = acc.w[2];
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        U192 sum = U192::zero();
        for (uint32_t w = 0u; w < BLOCK_SIZE / 32u; ++w) {
            U192 t;
            t.w[0] = sw0[w];
            t.w[1] = sw1[w];
            t.w[2] = sw2[w];
            sum = f.add(sum, t);
        }
        partials[blockIdx.x] = sum;
    }
}

__global__ void k_dot_finalize_192(
    MontCtx192 f, const U192* __restrict__ partials, uint32_t nblocks,
    U192* __restrict__ seq_out, uint32_t idx)
{
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    U192 sum = U192::zero();
    for (uint32_t i = 0u; i < nblocks; ++i) sum = f.add(sum, partials[i]);
    seq_out[idx] = sum;
}

static void launch_spmv(const MontCtx192& f, const U192& m_mont,
                        const DevicePhi6Bucket& dm, const U192* d_x, U192* d_y) {
    if (dm.nrows == 0u) return;
    const uint32_t grid = 1u + (dm.nrows - 1u) / BLOCK_SIZE;
    k_spmv_phi6_branchless_192<<<grid, BLOCK_SIZE>>>(
        f, m_mont, dm.nrows, dm.ncols, dm.nsm,
        dm.d_row_ptr[0], dm.d_cols[0],
        dm.d_row_ptr[1], dm.d_cols[1],
        dm.d_row_ptr[2], dm.d_cols[2],
        dm.d_row_ptr[3], dm.d_cols[3],
        dm.d_ov_row_ptr, dm.d_ov_cols, dm.d_ov_j_exp, dm.d_ov_vals,
        dm.d_sm_mont, d_x, d_y);
}

static void launch_spmv_warp(const MontCtx192& f, const U192& m_mont,
                             const DevicePhi6Bucket& dm, const U192* d_x, U192* d_y) {
    if (dm.nrows == 0u) return;
    static constexpr uint32_t WARPS_PER_BLOCK = BLOCK_SIZE / 32u; // 8
    const uint32_t grid = 1u + (dm.nrows - 1u) / WARPS_PER_BLOCK;
    k_spmv_phi6_branchless_warp_192<<<grid, BLOCK_SIZE>>>(
        f, m_mont, dm.nrows, dm.ncols, dm.nsm,
        dm.d_row_ptr[0], dm.d_cols[0],
        dm.d_row_ptr[1], dm.d_cols[1],
        dm.d_row_ptr[2], dm.d_cols[2],
        dm.d_row_ptr[3], dm.d_cols[3],
        dm.d_ov_row_ptr, dm.d_ov_cols, dm.d_ov_j_exp, dm.d_ov_vals,
        dm.d_sm_mont, d_x, d_y);
}

static void launch_spmv_batch4(const MontCtx192& f, const U192& m_mont,
                               const DevicePhi6Bucket& dm, const U192* d_x, U192* d_y) {
    if (dm.nrows == 0u) return;
    const uint32_t grid = 1u + (dm.nrows - 1u) / BLOCK_SIZE;
    k_spmv_phi6_branchless_batch4_192<<<grid, BLOCK_SIZE>>>(
        f, m_mont, dm.nrows, dm.ncols, dm.nsm,
        dm.d_row_ptr[0], dm.d_cols[0],
        dm.d_row_ptr[1], dm.d_cols[1],
        dm.d_row_ptr[2], dm.d_cols[2],
        dm.d_row_ptr[3], dm.d_cols[3],
        dm.d_ov_row_ptr, dm.d_ov_cols, dm.d_ov_j_exp, dm.d_ov_vals,
        dm.d_sm_mont, d_x, d_y);
}

static uint32_t parse_pos_u32(const char* s, const char* name) {
    std::string tok(s ? s : "");
    uint64_t v = Phi6CsrMatrix::parse_u64_strict_(tok, name, "bwc_phi6_192");
    if (v == 0ULL || v > UINT32_MAX) {
        throw std::runtime_error(std::string("bwc_phi6_192: ") + name + " out of range (1..2^32-1)");
    }
    return static_cast<uint32_t>(v);
}

static int cmd_selftest() {
    const U192 mnt_r = U192::from_hex("0x248abc9cebcc918727469694bc7f6b835b34c6fd");
    const U192 mnt_m = U192::from_hex("0xa7861529d98d1433ef32");
    const MontCtx192 f = MontCtx192::make(mnt_r);
    const U192 m_mont = f.to_mont(mnt_m);
    std::mt19937_64 rng(0x1596DULL);

    // Build singular square [Phi_6 (60 cols) | 3 dense SM cols] (63x63, non-multiple of 8 warps) over mnt6-159 R
    constexpr uint32_t N = 63u, NSM = 3u, NSPARSE = N - NSM;
    Phi6CsrMatrix phi;
    phi.nrows = N; phi.ncols = NSPARSE; phi.row_ptr.push_back(0u);
    DenseSmMatrix<3> sm;
    sm.nrows = N; sm.nsm = NSM; sm.mod = mnt_r;
    sm.data.resize(static_cast<size_t>(N) * NSM);
    for (uint32_t r = 0; r < N; ++r) {
        if (r + 1 == N) {
            for (uint32_t q = phi.row_ptr[0]; q < phi.row_ptr[1]; ++q) {
                phi.cols.push_back(phi.cols[q]);
                phi.j_exp.push_back(static_cast<uint8_t>((phi.j_exp[q] + 2u) % 6u));
                phi.vals.push_back(phi.vals[q]);
            }
            const U192 w2 = f.mul(f.neg(m_mont), f.neg(m_mont));
            for (uint32_t s = 0; s < NSM; ++s) {
                sm.data[static_cast<size_t>(r) * NSM + s] =
                    f.from_mont(f.mul(w2, f.to_mont(sm.data[s])));
            }
        } else {
            for (uint32_t k = 0; k < 8u; ++k) {
                phi.cols.push_back(static_cast<uint32_t>(rng()) % NSPARSE);
                phi.j_exp.push_back(static_cast<uint8_t>(rng() % 3u));
                phi.vals.push_back((k == 0 && (r & 7u) == 0u) ? 3 : ((rng() & 1u) ? 1 : -1));
            }
            for (uint32_t s = 0; s < NSM; ++s) {
                sm.data[static_cast<size_t>(r) * NSM + s] = f.from_mont(rand_elem_mont_n(f, rng));
            }
        }
        phi.row_ptr.push_back(static_cast<uint32_t>(phi.cols.size()));
    }
    const DenseSmMatrix<3> sm_mont = sm.to_mont_copy(f);
    const Phi6BucketCsr bkt = Phi6BucketCsr::from_phi6_csr(phi);

    DevicePhi6Bucket dm;
    dm.upload(bkt, &sm_mont);

    CudaBuf<U192> d_x(N), d_y(N);
    std::vector<U192> hx(N), hy_cpu(N), hy_gpu(N);
    for (uint32_t i = 0; i < N; ++i) hx[i] = rand_elem_mont_n(f, rng);
    spmv_phi6_branchless_sm(f, bkt, sm_mont, m_mont, hx.data(), hy_cpu.data());
    CUDA_CHECK(cudaMemcpy(d_x.ptr, hx.data(), N * sizeof(U192), cudaMemcpyHostToDevice));
    launch_spmv(f, m_mont, dm, d_x.ptr, d_y.ptr);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(hy_gpu.data(), d_y.ptr, N * sizeof(U192), cudaMemcpyDeviceToHost));
    for (uint32_t i = 0; i < N; ++i) {
        if (!hy_cpu[i].eq(hy_gpu[i])) {
            fprintf(stderr, "FAIL: GPU scalar != CPU Phi_6+SM mismatch at row %u\n", i);
            return 1;
        }
    }

    // Verify warp-per-row kernel parity against CPU reference
    CUDA_CHECK(cudaMemset(d_y.ptr, 0, N * sizeof(U192)));
    launch_spmv_warp(f, m_mont, dm, d_x.ptr, d_y.ptr);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(hy_gpu.data(), d_y.ptr, N * sizeof(U192), cudaMemcpyDeviceToHost));
    for (uint32_t i = 0; i < N; ++i) {
        if (!hy_cpu[i].eq(hy_gpu[i])) {
            fprintf(stderr, "FAIL: GPU warp != CPU Phi_6+SM mismatch at row %u\n", i);
            return 1;
        }
    }

    // Verify batched W=4 AoS kernel parity against CPU reference
    const size_t x4_len = static_cast<size_t>(N) * BATCH_W;
    CudaBuf<U192> d_x4(x4_len), d_y4(x4_len);
    std::vector<U192> hx4(x4_len), hy4_cpu(x4_len), hy4_gpu(x4_len);
    for (size_t i = 0; i < x4_len; ++i) hx4[i] = rand_elem_mont_n(f, rng);
    spmv_phi6_branchless_batch_sm<3, BATCH_W>(f, bkt, &sm_mont, m_mont, hx4.data(), hy4_cpu.data());
    CUDA_CHECK(cudaMemcpy(d_x4.ptr, hx4.data(), x4_len * sizeof(U192), cudaMemcpyHostToDevice));
    launch_spmv_batch4(f, m_mont, dm, d_x4.ptr, d_y4.ptr);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(hy4_gpu.data(), d_y4.ptr, x4_len * sizeof(U192), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < x4_len; ++i) {
        if (!hy4_cpu[i].eq(hy4_gpu[i])) {
            fprintf(stderr, "FAIL: GPU batch4 != CPU Phi_6+SM mismatch at idx %zu\n", i);
            return 1;
        }
    }

    // Host-driven Wiedemann nullspace recovery using GPU SpMV callback
    std::vector<U192> sol;
    bool ok = wiedemann_solve_gfr_n(
        f, N,
        [&](const U192* ix, U192* oy) {
            CUDA_CHECK(cudaMemcpy(d_x.ptr, ix, N * sizeof(U192), cudaMemcpyHostToDevice));
            launch_spmv(f, m_mont, dm, d_x.ptr, d_y.ptr);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(oy, d_y.ptr, N * sizeof(U192), cudaMemcpyDeviceToHost));
        },
        sol, 0x1596DULL);
    if (!ok || sol.size() != N) {
        fprintf(stderr, "FAIL: GPU Wiedemann failed on singular Phi_6+3SM matrix\n");
        return 1;
    }
    bool nz = false;
    for (const auto& v : sol) if (!v.is_zero()) nz = true;
    if (!nz) {
        fprintf(stderr, "FAIL: returned kernel vector is zero\n");
        return 1;
    }
    spmv_phi6_2bucket_sm(f, phi, sm_mont, m_mont, sol.data(), hy_cpu.data());
    for (uint32_t i = 0; i < N; ++i) {
        if (!hy_cpu[i].is_zero()) {
            fprintf(stderr, "FAIL: residual nonzero at row %u\n", i);
            return 1;
        }
    }
    printf("[PASS] bwc_phi6_192 GPU selftest: 63x(60+3SM) scalar/warp/batch4 exact parity + Wiedemann nullspace mod mnt6-159 R\n");
    return 0;
}

static int cmd_bench(uint32_t n, uint32_t deg, uint32_t iters) {
    if (n == 0u || deg == 0u || iters == 0u ||
        static_cast<uint64_t>(n) * static_cast<uint64_t>(deg) > UINT32_MAX ||
        static_cast<uint64_t>(n) > (1ULL << 26)) {
        fprintf(stderr, "bench requires valid positive n (<=2^26), deg, iters with n*deg <= 2^32-1\n");
        return 1;
    }
    const U192 mnt_r = U192::from_hex("0x248abc9cebcc918727469694bc7f6b835b34c6fd");
    const U192 mnt_m = U192::from_hex("0xa7861529d98d1433ef32");
    const MontCtx192 f = MontCtx192::make(mnt_r);
    const U192 m_mont = f.to_mont(mnt_m);
    std::mt19937_64 rng(0xB34C4ULL);

    Phi6CsrMatrix phi;
    phi.nrows = n; phi.ncols = n; phi.row_ptr.push_back(0u);
    for (uint32_t r = 0; r < n; ++r) {
        for (uint32_t k = 0; k < deg; ++k) {
            phi.cols.push_back(static_cast<uint32_t>(rng()) % n);
            phi.j_exp.push_back(static_cast<uint8_t>(rng() % 3u));
            phi.vals.push_back((rng() & 1u) ? 1 : -1);
        }
        phi.row_ptr.push_back(static_cast<uint32_t>(phi.cols.size()));
    }
    DenseSmMatrix<3> sm;
    sm.nrows = n; sm.nsm = 3u; sm.mod = mnt_r;
    sm.data.resize(static_cast<size_t>(n) * 3u);
    for (auto& v : sm.data) v = f.from_mont(rand_elem_mont_n(f, rng));
    const DenseSmMatrix<3> sm_mont = sm.to_mont_copy(f);
    const Phi6BucketCsr bkt = Phi6BucketCsr::from_phi6_csr(phi);

    DevicePhi6Bucket dm;
    dm.upload(bkt, &sm_mont);

    const size_t xlen = static_cast<size_t>(n) + 3u;
    const uint32_t dot_blocks = std::min(DOT_MAX_BLOCKS, 1u + (n - 1u) / BLOCK_SIZE);
    CudaBuf<U192> d_x(xlen), d_y(xlen), d_u(n), d_partials(dot_blocks), d_seq(iters);

    std::vector<U192> hx(xlen), hu(n);
    for (size_t i = 0; i < xlen; ++i) hx[i] = rand_elem_mont_n(f, rng);
    for (uint32_t i = 0; i < n; ++i) hu[i] = rand_elem_mont_n(f, rng);
    CUDA_CHECK(cudaMemcpy(d_x.ptr, hx.data(), xlen * sizeof(U192), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u.ptr, hu.data(), static_cast<size_t>(n) * sizeof(U192), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_y.ptr, 0, xlen * sizeof(U192)));

    // Warmup + timed device-resident Krylov loop
    U192* px = d_x.ptr;
    U192* py = d_y.ptr;
    launch_spmv(f, m_mont, dm, px, py);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t0 = std::chrono::steady_clock::now();
    for (uint32_t k = 0u; k < iters; ++k) {
        launch_spmv(f, m_mont, dm, px, py);
        k_dot_partial_192<<<dot_blocks, BLOCK_SIZE>>>(f, d_u.ptr, py, n, d_partials.ptr);
        k_dot_finalize_192<<<1, 1>>>(f, d_partials.ptr, dot_blocks, d_seq.ptr, k);
        std::swap(px, py);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double gnz = (static_cast<double>(phi.nnz()) * iters) / sec / 1e9;
    printf("[bench] bwc_phi6_192 GPU scalar krylov (n=%u, deg=%u, nnz=%zu, +3SM, iters=%u): %.4fs -> %.3f Gnz/s\n",
           n, deg, phi.nnz(), iters, sec, gnz);

    // Warp-per-row benchmark (full Krylov step)
    CUDA_CHECK(cudaMemcpy(d_x.ptr, hx.data(), xlen * sizeof(U192), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_y.ptr, 0, xlen * sizeof(U192)));
    px = d_x.ptr; py = d_y.ptr;
    launch_spmv_warp(f, m_mont, dm, px, py);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    auto tw0 = std::chrono::steady_clock::now();
    for (uint32_t k = 0u; k < iters; ++k) {
        launch_spmv_warp(f, m_mont, dm, px, py);
        k_dot_partial_192<<<dot_blocks, BLOCK_SIZE>>>(f, d_u.ptr, py, n, d_partials.ptr);
        k_dot_finalize_192<<<1, 1>>>(f, d_partials.ptr, dot_blocks, d_seq.ptr, k);
        std::swap(px, py);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    double sec_w = std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count();
    printf("[bench] bwc_phi6_192 GPU warp   krylov (n=%u, deg=%u, nnz=%zu, +3SM, iters=%u): %.4fs -> %.3f Gnz/s\n",
           n, deg, phi.nnz(), iters, sec_w, (static_cast<double>(phi.nnz()) * iters) / sec_w / 1e9);

    // SpMV-only apples-to-apples comparison: warp vs batch4
    CUDA_CHECK(cudaMemcpy(d_x.ptr, hx.data(), xlen * sizeof(U192), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_y.ptr, 0, xlen * sizeof(U192)));
    px = d_x.ptr; py = d_y.ptr;
    launch_spmv_warp(f, m_mont, dm, px, py);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    auto tws0 = std::chrono::steady_clock::now();
    for (uint32_t k = 0u; k < iters; ++k) {
        launch_spmv_warp(f, m_mont, dm, px, py);
        std::swap(px, py);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    double sec_ws = std::chrono::duration<double>(std::chrono::steady_clock::now() - tws0).count();
    printf("[bench] bwc_phi6_192 GPU warp   spmv   (n=%u, deg=%u, nnz=%zu, +3SM, iters=%u): %.4fs -> %.3f Gnz/s\n",
           n, deg, phi.nnz(), iters, sec_ws, (static_cast<double>(phi.nnz()) * iters) / sec_ws / 1e9);

    // Batched W=4 AoS SpMV-only benchmark (effective Gnz/s = W * nnz * iters / sec)
    const size_t x4_len = xlen * BATCH_W;
    CudaBuf<U192> d_x4(x4_len), d_y4(x4_len);
    std::vector<U192> hx4(x4_len);
    for (size_t i = 0; i < x4_len; ++i) hx4[i] = rand_elem_mont_n(f, rng);
    CUDA_CHECK(cudaMemcpy(d_x4.ptr, hx4.data(), x4_len * sizeof(U192), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_y4.ptr, 0, x4_len * sizeof(U192)));
    U192* p4x = d_x4.ptr;
    U192* p4y = d_y4.ptr;
    launch_spmv_batch4(f, m_mont, dm, p4x, p4y);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    auto tb0 = std::chrono::steady_clock::now();
    for (uint32_t k = 0u; k < iters; ++k) {
        launch_spmv_batch4(f, m_mont, dm, p4x, p4y);
        std::swap(p4x, p4y);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    double sec_b4 = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0).count();
    printf("[bench] bwc_phi6_192 GPU batch4 spmv   (n=%u, deg=%u, W=%u, eff_nnz=%zu, +3SM, iters=%u): %.4fs -> %.3f eff-Gnz/s\n",
           n, deg, BATCH_W, phi.nnz() * BATCH_W, iters, sec_b4,
           (static_cast<double>(phi.nnz()) * BATCH_W * iters) / sec_b4 / 1e9);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2 || std::string(argv[1]) == "selftest") {
            if (argc > 2) {
                fprintf(stderr, "Usage: %s [selftest | bench [n] [deg] [iters]]\n", argv[0]);
                return 2;
            }
            return cmd_selftest();
        }
        if (std::string(argv[1]) == "bench" && argc <= 5) {
            uint32_t n = (argc >= 3) ? parse_pos_u32(argv[2], "n") : 65536u;
            uint32_t deg = (argc >= 4) ? parse_pos_u32(argv[3], "deg") : 24u;
            uint32_t iters = (argc >= 5) ? parse_pos_u32(argv[4], "iters") : 200u;
            return cmd_bench(n, deg, iters);
        }
        fprintf(stderr, "Usage: %s [selftest | bench [n] [deg] [iters]]\n", argv[0]);
        return 2;
    } catch (const std::exception& e) {
        fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
