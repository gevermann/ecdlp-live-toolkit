// Clean-room MIT CUDA device-resident GF(r) Wiedemann solver & batched SpMV engine.
//
// Architectural acknowledgments (clean-room reimplementation; no LGPL code copied):
//   - Full VRAM vector residency (M, M^T, Krylov vectors, dot products) & coalesced
//     dense row kernel: cado-nfs-modern (LGPL-2.1-or-later).
//   - Merge-path nonzero partitioning for power-law row skew: msieve_nfsathome (Public Domain).
//   - Density-split SpMV/SpMM dispatch & zero-sync host-polled status flag:
//     CUDA-MPQS (arXiv:2610.07126, LGPL-3.0-only + GPLv3 §7 CUDA exception).
#include "bwc_gfr_cpu.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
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
static constexpr uint32_t MERGE_STEPS_PER_THREAD = 16u;
static constexpr uint32_t DOT_MAX_BLOCKS = 256u;

// Release-semantics store visible to host across PCIe (system scope).
__device__ __forceinline__ void sys_store_release(uint32_t* addr, uint32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(addr), "r"(val) : "memory");
#else
    __threadfence_system();
    *reinterpret_cast<volatile uint32_t*>(addr) = val;
#endif
}

// 1 CTA per ultra-dense row: warp-shuffle + shared-memory U128 tree reduction.
__global__ void k_spmv_dense_rows(
    MontCtx128 field,
    const uint32_t* __restrict__ dense_row_ids,
    const uint32_t* __restrict__ dense_row_ptr,
    const uint32_t* __restrict__ dense_cols,
    const int32_t* __restrict__ dense_vals,
    uint32_t num_dense,
    const U128* __restrict__ x,
    U128* __restrict__ y)
{
    const uint32_t dr = blockIdx.x;
    if (dr >= num_dense) return;

    const uint32_t beg = dense_row_ptr[dr];
    const uint32_t end = dense_row_ptr[dr + 1];
    U128 acc = U128::zero();
    for (uint32_t q = beg + threadIdx.x; q < end; q += blockDim.x) {
        acc = field.mac_i32(acc, dense_vals[q], x[dense_cols[q]]);
    }

    for (int off = 16; off > 0; off >>= 1) {
        U128 other;
        other.lo = __shfl_down_sync(0xffffffffu, acc.lo, off);
        other.hi = __shfl_down_sync(0xffffffffu, acc.hi, off);
        acc = field.add(acc, other);
    }

    __shared__ uint64_t s_lo[BLOCK_SIZE / 32u];
    __shared__ uint64_t s_hi[BLOCK_SIZE / 32u];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    if (lane == 0u) {
        s_lo[warp] = acc.lo;
        s_hi[warp] = acc.hi;
    }
    __syncthreads();

    if (warp == 0u) {
        U128 v = (lane < (BLOCK_SIZE / 32u)) ? U128{s_lo[lane], s_hi[lane]} : U128::zero();
        for (int off = 4; off > 0; off >>= 1) {
            U128 other;
            other.lo = __shfl_down_sync(0xffffffffu, v.lo, off);
            other.hi = __shfl_down_sync(0xffffffffu, v.hi, off);
            v = field.add(v, other);
        }
        if (lane == 0u) {
            y[dense_row_ids[dr]] = v;
        }
    }
}

// Merge-path balanced sparse SpMV using monotonic 2-slot head/tail carry arrays
// (no 128-bit atomics; sorted by sparse row index so parallel k_fixup_carries
// reduces runs across all SMs with zero races).
__global__ void k_spmv_sparse_mergepath(
    MontCtx128 field,
    const uint32_t* __restrict__ sparse_row_ids,
    const uint32_t* __restrict__ sparse_row_ptr,
    const uint32_t* __restrict__ sparse_cols,
    const int32_t* __restrict__ sparse_vals,
    uint32_t num_sparse,
    uint32_t sparse_nnz,
    const U128* __restrict__ x,
    U128* __restrict__ y,
    uint32_t* __restrict__ carry_srow,
    U128* __restrict__ carry_val,
    uint64_t num_threads_total)
{
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= num_threads_total) return;

    const uint64_t total_work = static_cast<uint64_t>(num_sparse) + static_cast<uint64_t>(sparse_nnz);
    const uint64_t d_start = tid * MERGE_STEPS_PER_THREAD;
    const uint64_t head_slot = 2ULL * tid;
    const uint64_t tail_slot = 2ULL * tid + 1ULL;
    if (d_start >= total_work) {
        carry_srow[head_slot] = num_sparse;
        carry_srow[tail_slot] = num_sparse;
        carry_val[head_slot] = U128::zero();
        carry_val[tail_slot] = U128::zero();
        return;
    }

    const uint64_t d_end = (d_start + MERGE_STEPS_PER_THREAD < total_work)
                               ? (d_start + MERGE_STEPS_PER_THREAD)
                               : total_work;
    const uint32_t* row_ends = sparse_row_ptr + 1;
    const MergeCoord beg = merge_path_search(d_start, row_ends, num_sparse, sparse_nnz);
    uint32_t r = beg.row;
    uint32_t q = beg.nz;
    const uint32_t start_row = r;

    // Default monotonic carry tags (zero contribution unless overwritten below)
    carry_srow[head_slot] = start_row;
    carry_val[head_slot] = U128::zero();
    carry_val[tail_slot] = U128::zero();

    U128 acc = U128::zero();
    bool have_partial = false;
    uint32_t partial_row = r;

    for (uint64_t s = d_start; s < d_end; ++s) {
        if (r < num_sparse && q == row_ends[r]) {
            if (have_partial) {
                if (partial_row == start_row && d_start > 0ULL) {
                    carry_srow[head_slot] = partial_row;
                    carry_val[head_slot] = acc;
                } else {
                    y[sparse_row_ids[partial_row]] = acc;
                }
                acc = U128::zero();
                have_partial = false;
            }
            ++r;
        } else if (q < sparse_nnz) {
            if (!have_partial) {
                partial_row = r;
                have_partial = true;
            }
            acc = field.mac_i32(acc, sparse_vals[q], x[sparse_cols[q]]);
            ++q;
        }
    }
    carry_srow[tail_slot] = r;
    if (have_partial && !acc.is_zero()) {
        carry_srow[tail_slot] = partial_row;
        carry_val[tail_slot] = acc;
    }
}

// Parallel, strictly deterministic segmented fixup over the monotonic carry_srow array.
// Only the first slot of each contiguous sparse-row run accumulates and writes y[row_id].
__global__ void k_fixup_carries(
    MontCtx128 field,
    const uint32_t* __restrict__ sparse_row_ids,
    const uint32_t* __restrict__ carry_srow,
    const U128* __restrict__ carry_val,
    uint32_t num_sparse,
    uint64_t num_slots,
    U128* __restrict__ y)
{
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= num_slots) return;
    const uint32_t sr = carry_srow[i];
    if (sr >= num_sparse) return;
    if (i > 0ULL && carry_srow[i - 1ULL] == sr) return;

    U128 sum = carry_val[i];
    for (uint64_t j = i + 1ULL; j < num_slots && carry_srow[j] == sr; ++j) {
        sum = field.add(sum, carry_val[j]);
    }
    if (!sum.is_zero()) {
        const uint32_t out_r = sparse_row_ids[sr];
        y[out_r] = field.add(y[out_r], sum);
    }
}

// Coalesced multi-column AoS SpMV (CADO splitwidth=1 batched sweeps).
__global__ void k_spmv_batch_sparse(
    MontCtx128 field,
    const uint32_t* __restrict__ row_ptr,
    const uint32_t* __restrict__ cols,
    const int32_t* __restrict__ vals,
    uint32_t nrows,
    uint32_t W,
    const U128* __restrict__ x,
    U128* __restrict__ y)
{
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(nrows) * static_cast<uint64_t>(W);
    if (idx >= total) return;
    const uint32_t r = static_cast<uint32_t>(idx / W);
    const uint32_t w = static_cast<uint32_t>(idx - static_cast<uint64_t>(r) * W);

    U128 acc = U128::zero();
    for (uint32_t q = row_ptr[r]; q < row_ptr[r + 1]; ++q) {
        acc = field.mac_i32(acc, vals[q], x[static_cast<uint64_t>(cols[q]) * W + w]);
    }
    y[idx] = acc;
}

// Two-stage parallel GF(r) dot product (uses up to DOT_MAX_BLOCKS CTAs, zero atomics).
__global__ void k_dot_partial(
    MontCtx128 field,
    const U128* __restrict__ a,
    const U128* __restrict__ b,
    uint32_t n,
    U128* __restrict__ partials)
{
    U128 acc = U128::zero();
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += stride) {
        acc = field.add(acc, field.mul(a[i], b[i]));
    }
    for (int off = 16; off > 0; off >>= 1) {
        U128 other;
        other.lo = __shfl_down_sync(0xffffffffu, acc.lo, off);
        other.hi = __shfl_down_sync(0xffffffffu, acc.hi, off);
        acc = field.add(acc, other);
    }
    __shared__ uint64_t s_lo[BLOCK_SIZE / 32u];
    __shared__ uint64_t s_hi[BLOCK_SIZE / 32u];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    if (lane == 0u) {
        s_lo[warp] = acc.lo;
        s_hi[warp] = acc.hi;
    }
    __syncthreads();
    if (warp == 0u) {
        U128 v = (lane < (BLOCK_SIZE / 32u)) ? U128{s_lo[lane], s_hi[lane]} : U128::zero();
        for (int off = 4; off > 0; off >>= 1) {
            U128 other;
            other.lo = __shfl_down_sync(0xffffffffu, v.lo, off);
            other.hi = __shfl_down_sync(0xffffffffu, v.hi, off);
            v = field.add(v, other);
        }
        if (lane == 0u) partials[blockIdx.x] = v;
    }
}

__global__ void k_dot_finalize(
    MontCtx128 field,
    const U128* __restrict__ partials,
    uint32_t num_partials,
    U128* __restrict__ d_seq,
    uint32_t seq_idx,
    uint32_t* __restrict__ done_flag,
    uint32_t done_val)
{
    U128 acc = (threadIdx.x < num_partials) ? partials[threadIdx.x] : U128::zero();
    for (int off = 16; off > 0; off >>= 1) {
        U128 other;
        other.lo = __shfl_down_sync(0xffffffffu, acc.lo, off);
        other.hi = __shfl_down_sync(0xffffffffu, acc.hi, off);
        acc = field.add(acc, other);
    }
    __shared__ uint64_t s_lo[BLOCK_SIZE / 32u];
    __shared__ uint64_t s_hi[BLOCK_SIZE / 32u];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    if (lane == 0u) {
        s_lo[warp] = acc.lo;
        s_hi[warp] = acc.hi;
    }
    __syncthreads();
    if (warp == 0u) {
        U128 v = (lane < (BLOCK_SIZE / 32u)) ? U128{s_lo[lane], s_hi[lane]} : U128::zero();
        for (int off = 4; off > 0; off >>= 1) {
            U128 other;
            other.lo = __shfl_down_sync(0xffffffffu, v.lo, off);
            other.hi = __shfl_down_sync(0xffffffffu, v.hi, off);
            v = field.add(v, other);
        }
        if (lane == 0u) {
            d_seq[seq_idx] = v;
            if (done_flag != nullptr) sys_store_release(done_flag, done_val);
        }
    }
}

struct DevicePartCsr {
    uint32_t nrows = 0, ncols = 0;
    uint32_t num_dense = 0, num_sparse = 0, sparse_nnz = 0;
    uint32_t *d_dense_row_ids = nullptr, *d_dense_row_ptr = nullptr, *d_dense_cols = nullptr;
    int32_t* d_dense_vals = nullptr;
    uint32_t *d_sparse_row_ids = nullptr, *d_sparse_row_ptr = nullptr, *d_sparse_cols = nullptr;
    int32_t* d_sparse_vals = nullptr;

    void upload(const PartitionedCsr& p) {
        nrows = p.nrows;
        ncols = p.ncols;
        num_dense = p.num_dense();
        num_sparse = p.num_sparse();
        sparse_nnz = static_cast<uint32_t>(p.sparse_nnz());

        auto alloc_copy = [](auto** dst, const auto& vec) {
            if (vec.empty()) { *dst = nullptr; return; }
            CUDA_CHECK(cudaMalloc(dst, vec.size() * sizeof(vec[0])));
            CUDA_CHECK(cudaMemcpy(*dst, vec.data(), vec.size() * sizeof(vec[0]),
                                  cudaMemcpyHostToDevice));
        };
        alloc_copy(&d_dense_row_ids, p.dense_row_ids);
        alloc_copy(&d_dense_row_ptr, p.dense_row_ptr);
        alloc_copy(&d_dense_cols, p.dense_cols);
        alloc_copy(&d_dense_vals, p.dense_vals);
        alloc_copy(&d_sparse_row_ids, p.sparse_row_ids);
        alloc_copy(&d_sparse_row_ptr, p.sparse_row_ptr);
        alloc_copy(&d_sparse_cols, p.sparse_cols);
        alloc_copy(&d_sparse_vals, p.sparse_vals);
    }

    void free_all() {
        auto cf = [](auto*& ptr) { if (ptr) { cudaFree(ptr); ptr = nullptr; } };
        cf(d_dense_row_ids); cf(d_dense_row_ptr); cf(d_dense_cols); cf(d_dense_vals);
        cf(d_sparse_row_ids); cf(d_sparse_row_ptr); cf(d_sparse_cols); cf(d_sparse_vals);
    }
};

struct GpuBwcContext {
    MontCtx128 field;
    DevicePartCsr mat;
    DevicePartCsr mat_t; // kept resident alongside mat for M^T * x sweeps
    size_t vec_cap = 0;  // max(nrows, ncols) so both M and M^T fit safely
    U128 *d_x = nullptr, *d_y = nullptr, *d_u = nullptr, *d_seq = nullptr, *d_dot_part = nullptr;
    uint32_t* d_carry_srow = nullptr;
    U128* d_carry_val = nullptr;
    uint64_t num_sparse_threads = 0;
    uint32_t* h_done_flag = nullptr;
    uint32_t* d_done_flag = nullptr;
    cudaStream_t stream = nullptr;

    void init(const MontCtx128& f, const CsrMatrix& m, uint32_t dense_thresh = 256) {
        field = f;
        PartitionedCsr pm = PartitionedCsr::build(m, dense_thresh);
        CsrMatrix mt = m.transpose();
        PartitionedCsr pmt = PartitionedCsr::build(mt, dense_thresh);
        mat.upload(pm);
        mat_t.upload(pmt);

        const uint64_t work_m =
            static_cast<uint64_t>(mat.num_sparse) + static_cast<uint64_t>(mat.sparse_nnz);
        const uint64_t work_mt =
            static_cast<uint64_t>(mat_t.num_sparse) + static_cast<uint64_t>(mat_t.sparse_nnz);
        const uint64_t max_work = std::max(work_m, work_mt);
        num_sparse_threads =
            std::max<uint64_t>(1ULL, (max_work + MERGE_STEPS_PER_THREAD - 1ULL) / MERGE_STEPS_PER_THREAD);

        vec_cap = static_cast<size_t>(std::max(m.nrows, m.ncols));
        CUDA_CHECK(cudaMalloc(&d_x, vec_cap * sizeof(U128)));
        CUDA_CHECK(cudaMalloc(&d_y, vec_cap * sizeof(U128)));
        CUDA_CHECK(cudaMalloc(&d_u, vec_cap * sizeof(U128)));
        CUDA_CHECK(cudaMalloc(&d_seq, 2ULL * static_cast<size_t>(m.nrows) * sizeof(U128)));
        CUDA_CHECK(cudaMalloc(&d_dot_part, DOT_MAX_BLOCKS * sizeof(U128)));
        CUDA_CHECK(cudaMalloc(&d_carry_srow, 2ULL * num_sparse_threads * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_carry_val, 2ULL * num_sparse_threads * sizeof(U128)));
        CUDA_CHECK(cudaHostAlloc(&h_done_flag, sizeof(uint32_t), cudaHostAllocMapped));
        CUDA_CHECK(cudaHostGetDevicePointer(&d_done_flag, h_done_flag, 0));
        *h_done_flag = 0u;
        CUDA_CHECK(cudaStreamCreate(&stream));
    }

    void launch_spmv(const DevicePartCsr& M, const U128* in_x, U128* out_y) {
        if (M.nrows > vec_cap || M.ncols > vec_cap) {
            fprintf(stderr, "FAIL: launch_spmv dimension exceeds vec_cap\n");
            std::exit(1);
        }
        CUDA_CHECK(cudaMemsetAsync(out_y, 0, static_cast<size_t>(M.nrows) * sizeof(U128), stream));
        if (M.num_dense > 0) {
            k_spmv_dense_rows<<<M.num_dense, BLOCK_SIZE, 0, stream>>>(
                field, M.d_dense_row_ids, M.d_dense_row_ptr, M.d_dense_cols, M.d_dense_vals,
                M.num_dense, in_x, out_y);
        }
        const uint64_t work = static_cast<uint64_t>(M.num_sparse) + static_cast<uint64_t>(M.sparse_nnz);
        if (M.num_sparse > 0 && work > 0ULL) {
            const uint64_t nthr = (work + MERGE_STEPS_PER_THREAD - 1ULL) / MERGE_STEPS_PER_THREAD;
            const uint32_t grid = static_cast<uint32_t>((nthr + BLOCK_SIZE - 1ULL) / BLOCK_SIZE);
            k_spmv_sparse_mergepath<<<grid, BLOCK_SIZE, 0, stream>>>(
                field, M.d_sparse_row_ids, M.d_sparse_row_ptr, M.d_sparse_cols, M.d_sparse_vals,
                M.num_sparse, M.sparse_nnz, in_x, out_y, d_carry_srow, d_carry_val, nthr);
            const uint64_t nslots = 2ULL * nthr;
            const uint32_t fix_grid = static_cast<uint32_t>((nslots + BLOCK_SIZE - 1ULL) / BLOCK_SIZE);
            k_fixup_carries<<<fix_grid, BLOCK_SIZE, 0, stream>>>(
                field, M.d_sparse_row_ids, d_carry_srow, d_carry_val, M.num_sparse, nslots, out_y);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    void launch_dot_to_seq(const U128* a, const U128* b, uint32_t n, uint32_t seq_idx,
                           uint32_t done_val) {
        const uint32_t blocks = std::min(DOT_MAX_BLOCKS, std::max(1u, (n + BLOCK_SIZE - 1u) / BLOCK_SIZE));
        k_dot_partial<<<blocks, BLOCK_SIZE, 0, stream>>>(field, a, b, n, d_dot_part);
        k_dot_finalize<<<1, BLOCK_SIZE, 0, stream>>>(
            field, d_dot_part, blocks, d_seq, seq_idx, d_done_flag, done_val);
        CUDA_CHECK(cudaGetLastError());
    }

    void destroy() {
        if (stream) cudaStreamDestroy(stream);
        if (h_done_flag) cudaFreeHost(h_done_flag);
        if (d_carry_val) cudaFree(d_carry_val);
        if (d_carry_srow) cudaFree(d_carry_srow);
        if (d_dot_part) cudaFree(d_dot_part);
        if (d_seq) cudaFree(d_seq);
        if (d_u) cudaFree(d_u);
        if (d_y) cudaFree(d_y);
        if (d_x) cudaFree(d_x);
        mat_t.free_all();
        mat.free_all();
    }
};

static int cmd_selftest() {
    const U128 r = U128::from_hex("0x2F785D58139BA7A7DA292704123D69"); // cp3-240 118-bit r
    const MontCtx128 field = MontCtx128::make(r);
    std::vector<U128> planted;
    // n=512, avg_nnz=16 ensures multi-block k_dot_partial (blocks>=2) and multi-block
    // k_spmv_sparse_mergepath (grid>=2) are both exercised against CPU reference.
    CsrMatrix m = make_nfs_like_singular_matrix(field, 512, 16, 4, 0x1337ULL, planted);

    GpuBwcContext ctx;
    ctx.init(field, m, 32);

    // 1. Verify SpMV parity on planted kernel (y == 0) AND random vector (nonzero y)
    std::vector<U128> y_ref(m.nrows), y_gpu(m.nrows);
    spmv_naive(field, m, planted.data(), y_ref.data());
    CUDA_CHECK(cudaMemcpyAsync(ctx.d_x, planted.data(), m.nrows * sizeof(U128),
                               cudaMemcpyHostToDevice, ctx.stream));
    ctx.launch_spmv(ctx.mat, ctx.d_x, ctx.d_y);
    CUDA_CHECK(cudaMemcpyAsync(y_gpu.data(), ctx.d_y, m.nrows * sizeof(U128),
                               cudaMemcpyDeviceToHost, ctx.stream));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
    for (uint32_t i = 0; i < m.nrows; ++i) {
        if (!y_gpu[i].eq(y_ref[i]) || !y_gpu[i].is_zero()) {
            fprintf(stderr, "FAIL: GPU planted SpMV mismatch at row %u\n", i);
            ctx.destroy();
            return 1;
        }
    }

    std::mt19937_64 rng(0x5A5A5A5AULL);
    std::vector<U128> rx(m.ncols), ru(m.nrows), mtu_ref(m.ncols), mtu_gpu(m.ncols);
    for (uint32_t i = 0; i < m.ncols; ++i) rx[i] = field.to_mont({rng(), rng() & ((1ULL << 50) - 1ULL)});
    for (uint32_t i = 0; i < m.nrows; ++i) ru[i] = field.to_mont({rng(), rng() & ((1ULL << 50) - 1ULL)});
    spmv_naive(field, m, rx.data(), y_ref.data());
    CUDA_CHECK(cudaMemcpyAsync(ctx.d_x, rx.data(), m.ncols * sizeof(U128),
                               cudaMemcpyHostToDevice, ctx.stream));
    CUDA_CHECK(cudaMemcpyAsync(ctx.d_u, ru.data(), m.nrows * sizeof(U128),
                               cudaMemcpyHostToDevice, ctx.stream));
    ctx.launch_spmv(ctx.mat, ctx.d_x, ctx.d_y);
    ctx.launch_dot_to_seq(ctx.d_u, ctx.d_y, m.nrows, 0u, 1u);
    CUDA_CHECK(cudaMemcpyAsync(y_gpu.data(), ctx.d_y, m.nrows * sizeof(U128),
                               cudaMemcpyDeviceToHost, ctx.stream));
    U128 seq0_gpu{};
    CUDA_CHECK(cudaMemcpyAsync(&seq0_gpu, ctx.d_seq, sizeof(U128),
                               cudaMemcpyDeviceToHost, ctx.stream));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
    for (uint32_t i = 0; i < m.nrows; ++i) {
        if (!y_gpu[i].eq(y_ref[i])) {
            fprintf(stderr, "FAIL: GPU random SpMV mismatch at row %u\n", i);
            ctx.destroy();
            return 1;
        }
    }
    const U128 seq0_ref = dot_gfr(field, ru.data(), y_ref.data(), m.nrows);
    if (!seq0_gpu.eq(seq0_ref) || __atomic_load_n(ctx.h_done_flag, __ATOMIC_ACQUIRE) != 1u) {
        fprintf(stderr, "FAIL: GPU dot/done_flag mismatch\n");
        ctx.destroy();
        return 1;
    }

    // 2. Verify M^T resident SpMV parity
    CsrMatrix mt = m.transpose();
    spmv_naive(field, mt, ru.data(), mtu_ref.data());
    ctx.launch_spmv(ctx.mat_t, ctx.d_u, ctx.d_y);
    CUDA_CHECK(cudaMemcpyAsync(mtu_gpu.data(), ctx.d_y, m.ncols * sizeof(U128),
                               cudaMemcpyDeviceToHost, ctx.stream));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
    for (uint32_t i = 0; i < m.ncols; ++i) {
        if (!mtu_gpu[i].eq(mtu_ref[i])) {
            fprintf(stderr, "FAIL: GPU M^T SpMV mismatch at row %u\n", i);
            ctx.destroy();
            return 1;
        }
    }

    // 3. Verify batched AoS kernel (W=4) parity against CPU reference
    {
        constexpr uint32_t W = 4u;
        std::vector<U128> hX(static_cast<size_t>(m.ncols) * W), hY_ref(static_cast<size_t>(m.nrows) * W),
            hY_gpu(static_cast<size_t>(m.nrows) * W);
        for (size_t i = 0; i < hX.size(); ++i) {
            hX[i] = field.to_mont({rng(), rng() & ((1ULL << 50) - 1ULL)});
        }
        spmv_batch_aos(field, m, hX.data(), hY_ref.data(), W);
        uint32_t *d_rp = nullptr, *d_cols = nullptr;
        int32_t* d_vals = nullptr;
        U128 *d_bx = nullptr, *d_by = nullptr;
        CUDA_CHECK(cudaMalloc(&d_rp, m.row_ptr.size() * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_cols, m.cols.size() * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_vals, m.vals.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_bx, hX.size() * sizeof(U128)));
        CUDA_CHECK(cudaMalloc(&d_by, hY_gpu.size() * sizeof(U128)));
        CUDA_CHECK(cudaMemcpy(d_rp, m.row_ptr.data(), m.row_ptr.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cols, m.cols.data(), m.cols.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vals, m.vals.data(), m.vals.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bx, hX.data(), hX.size() * sizeof(U128), cudaMemcpyHostToDevice));
        const uint64_t total = static_cast<uint64_t>(m.nrows) * W;
        const uint32_t grid = static_cast<uint32_t>((total + BLOCK_SIZE - 1ULL) / BLOCK_SIZE);
        k_spmv_batch_sparse<<<grid, BLOCK_SIZE, 0, ctx.stream>>>(
            field, d_rp, d_cols, d_vals, m.nrows, W, d_bx, d_by);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(hY_gpu.data(), d_by, hY_gpu.size() * sizeof(U128),
                                   cudaMemcpyDeviceToHost, ctx.stream));
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
        cudaFree(d_by); cudaFree(d_bx); cudaFree(d_vals); cudaFree(d_cols); cudaFree(d_rp);
        for (size_t i = 0; i < hY_gpu.size(); ++i) {
            if (!hY_gpu[i].eq(hY_ref[i])) {
                fprintf(stderr, "FAIL: GPU k_spmv_batch_sparse mismatch at %zu\n", i);
                ctx.destroy();
                return 1;
            }
        }
    }

    // 4. End-to-end Wiedemann nullspace solve via GPU SpMV callback (compact n=96 for speed)
    std::vector<U128> planted_s, x_sol;
    CsrMatrix ms = make_nfs_like_singular_matrix(field, 96, 8, 3, 0xCAFEULL, planted_s);
    GpuBwcContext ctx_s;
    ctx_s.init(field, ms, 24);
    auto gpu_apply = [&](const U128* in_x, U128* out_y) {
        CUDA_CHECK(cudaMemcpyAsync(ctx_s.d_x, in_x, ms.nrows * sizeof(U128),
                                   cudaMemcpyHostToDevice, ctx_s.stream));
        ctx_s.launch_spmv(ctx_s.mat, ctx_s.d_x, ctx_s.d_y);
        CUDA_CHECK(cudaMemcpyAsync(out_y, ctx_s.d_y, ms.nrows * sizeof(U128),
                                   cudaMemcpyDeviceToHost, ctx_s.stream));
        CUDA_CHECK(cudaStreamSynchronize(ctx_s.stream));
    };
    bool ok = wiedemann_solve_gfr(field, ms, gpu_apply, x_sol, 0xBEEFULL);
    ctx_s.destroy();
    ctx.destroy();
    if (!ok) {
        fprintf(stderr, "FAIL: GPU Wiedemann solve failed\n");
        return 1;
    }
    std::vector<U128> res_cpu(ms.nrows);
    spmv_naive(field, ms, x_sol.data(), res_cpu.data());
    for (uint32_t i = 0; i < ms.nrows; ++i) {
        if (!res_cpu[i].is_zero()) {
            fprintf(stderr, "FAIL: GPU Wiedemann residual nonzero at row %u\n", i);
            return 1;
        }
    }
    printf("PASS: bwc_gfr CUDA selftest (n=%u, nnz=%llu, batch W=4, Wiedemann n=%u, cp3-240 r)\n",
           m.nrows, static_cast<unsigned long long>(m.nnz()), ms.nrows);
    return 0;
}

static int cmd_bench(uint32_t n, uint32_t k, uint32_t iters) {
    if (n == 0u || n >= (1u << 31) || iters == 0u) {
        fprintf(stderr, "FAIL: bench requires 1 <= n < 2^31 and iters >= 1\n");
        return 1;
    }
    const U128 r = U128::from_hex("0x2F785D58139BA7A7DA292704123D69");
    const MontCtx128 field = MontCtx128::make(r);
    std::vector<U128> x;
    CsrMatrix m = make_nfs_like_singular_matrix(field, n, k, 16, 0x42ULL, x);

    GpuBwcContext ctx;
    ctx.init(field, m, 256);
    CUDA_CHECK(cudaMemcpy(ctx.d_x, x.data(), n * sizeof(U128), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ctx.d_u, x.data(), n * sizeof(U128), cudaMemcpyHostToDevice));
    *ctx.h_done_flag = 0u;

    const uint64_t seq_len = 2ULL * static_cast<uint64_t>(n);
    auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0; it < iters; ++it) {
        ctx.launch_spmv(ctx.mat, ctx.d_x, ctx.d_y);
        ctx.launch_dot_to_seq(ctx.d_u, ctx.d_y, n, static_cast<uint32_t>(it % seq_len), it + 1u);
        std::swap(ctx.d_x, ctx.d_y);
    }
    // Zero-sync poll on system-scope release flag, with periodic stream error check
    // so an async device fault cannot hang the host forever.
    uint32_t spins = 0u;
    while (__atomic_load_n(ctx.h_done_flag, __ATOMIC_ACQUIRE) < iters) {
        if ((++spins & 1023u) == 0u) {
            cudaError_t q = cudaStreamQuery(ctx.stream);
            if (q != cudaSuccess && q != cudaErrorNotReady) {
                fprintf(stderr, "CUDA async error while polling done_flag: %s\n",
                        cudaGetErrorString(q));
                ctx.destroy();
                return 1;
            }
        }
    }
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double gnz = (sec > 0.0) ? ((static_cast<double>(m.nnz()) * iters) / sec / 1e9) : 0.0;
    printf("BENCH: n=%u nnz=%llu dense=%u sparse=%u iters=%u time=%.4fs rate=%.3f Gnz/s\n",
           n, static_cast<unsigned long long>(m.nnz()), ctx.mat.num_dense, ctx.mat.num_sparse,
           iters, sec, gnz);
    ctx.destroy();
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2 || std::strcmp(argv[1], "selftest") == 0) {
        return cmd_selftest();
    }
    if (std::strcmp(argv[1], "bench") == 0) {
        try {
            uint32_t n = (argc > 2) ? CsrMatrix::parse_u32_strict(argv[2], "n") : 65536u;
            uint32_t k = (argc > 3) ? CsrMatrix::parse_u32_strict(argv[3], "k") : 32u;
            uint32_t iters = (argc > 4) ? CsrMatrix::parse_u32_strict(argv[4], "iters") : 200u;
            return cmd_bench(n, k, iters);
        } catch (const std::exception& e) {
            fprintf(stderr, "Invalid bench argument: %s\n", e.what());
            return 1;
        }
    }
    fprintf(stderr, "Usage: %s [selftest | bench [n] [k] [iters]]\n", argv[0]);
    return 1;
}
