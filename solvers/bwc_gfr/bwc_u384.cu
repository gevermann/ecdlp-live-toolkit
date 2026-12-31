// Clean-room MIT CUDA signed 2-bucket U384 + fused dense SM SpMV kernels
// targeting SS-384's 382-bit prime order N, with device-resident Krylov benchmark
// and device-resident Wiedemann selftest/solve driver.
//
// Zero-multiply inner loop for unit-weight (+-1) entries: pre-splits sparse
// entries into positive (+1) and negative (-1) column lists, keeping rare |v| > 1
// entries in an overflow list, then fuses nsm dense SM columns mod N.
//
// Build: make -C solvers/bwc_gfr bwc_u384 SM=120
#include "gfr_field_n.hpp"
#include "bm_hgcd.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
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
static constexpr uint32_t BATCH_W = 4u;
static constexpr const char* SS384_N_HEX =
    "0x2ebb04cb221d0d827fdac7be96f4de978b6c3459a3a78a7472b2a92c36e5518303797299551f811f569f1faedd0c48e3";

template <typename T>
struct CudaBuf {
    T* ptr = nullptr;
    CudaBuf() = default;
    explicit CudaBuf(size_t count) {
        if (count > std::numeric_limits<size_t>::max() / sizeof(T)) {
            throw std::overflow_error("CudaBuf: allocation size overflow");
        }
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

struct SignedBucketCsr {
    uint32_t nrows = 0;
    uint32_t ncols = 0;
    std::vector<uint32_t> pos_rp, pos_cols;
    std::vector<uint32_t> neg_rp, neg_cols;
    std::vector<uint32_t> ov_rp, ov_cols;
    std::vector<int32_t>  ov_vals;

    static SignedBucketCsr from_rows(
        uint32_t nr, uint32_t nc,
        const std::vector<std::vector<std::pair<uint32_t, int32_t>>>& rows)
    {
        if (rows.size() != nr) throw std::invalid_argument("SignedBucketCsr::from_rows: row count mismatch");
        SignedBucketCsr out;
        out.nrows = nr; out.ncols = nc;
        out.pos_rp.push_back(0u);
        out.neg_rp.push_back(0u);
        out.ov_rp.push_back(0u);
        for (uint32_t r = 0u; r < nr; ++r) {
            for (const auto& kv : rows[r]) {
                if (kv.first >= nc) throw std::out_of_range("SignedBucketCsr::from_rows: col out of range");
                if (kv.second == 1) out.pos_cols.push_back(kv.first);
                else if (kv.second == -1) out.neg_cols.push_back(kv.first);
                else if (kv.second != 0) {
                    out.ov_cols.push_back(kv.first);
                    out.ov_vals.push_back(kv.second);
                }
            }
            if (out.pos_cols.size() > UINT32_MAX || out.neg_cols.size() > UINT32_MAX ||
                out.ov_cols.size() > UINT32_MAX) {
                throw std::overflow_error("SignedBucketCsr::from_rows: bucket exceeds uint32");
            }
            out.pos_rp.push_back(static_cast<uint32_t>(out.pos_cols.size()));
            out.neg_rp.push_back(static_cast<uint32_t>(out.neg_cols.size()));
            out.ov_rp.push_back(static_cast<uint32_t>(out.ov_cols.size()));
        }
        return out;
    }

    size_t nnz() const { return pos_cols.size() + neg_cols.size() + ov_cols.size(); }
};

struct DeviceSignedBucket {
    uint32_t nrows = 0, ncols = 0, nsm = 0;
    uint32_t* d_pos_rp = nullptr;
    uint32_t* d_pos_cols = nullptr;
    uint32_t* d_neg_rp = nullptr;
    uint32_t* d_neg_cols = nullptr;
    uint32_t* d_ov_rp = nullptr;
    uint32_t* d_ov_cols = nullptr;
    int32_t*  d_ov_vals = nullptr;
    U384*     d_sm_mont = nullptr;

    DeviceSignedBucket() = default;
    DeviceSignedBucket(const DeviceSignedBucket&) = delete;
    DeviceSignedBucket& operator=(const DeviceSignedBucket&) = delete;
    DeviceSignedBucket(DeviceSignedBucket&& o) noexcept { *this = std::move(o); }
    DeviceSignedBucket& operator=(DeviceSignedBucket&& o) noexcept {
        if (this != &o) {
            release();
            nrows = o.nrows; ncols = o.ncols; nsm = o.nsm;
            d_pos_rp = o.d_pos_rp; d_pos_cols = o.d_pos_cols;
            d_neg_rp = o.d_neg_rp; d_neg_cols = o.d_neg_cols;
            d_ov_rp = o.d_ov_rp; d_ov_cols = o.d_ov_cols; d_ov_vals = o.d_ov_vals;
            d_sm_mont = o.d_sm_mont;
            o.d_pos_rp = o.d_pos_cols = o.d_neg_rp = o.d_neg_cols = nullptr;
            o.d_ov_rp = o.d_ov_cols = nullptr; o.d_ov_vals = nullptr; o.d_sm_mont = nullptr;
            o.nrows = o.ncols = o.nsm = 0u;
        }
        return *this;
    }

    void upload(const SignedBucketCsr& m, const DenseSmMatrix<6>* sm_mont) {
        release();
        const size_t expected_rp = static_cast<size_t>(m.nrows) + 1u;
        if (m.pos_rp.size() != expected_rp || m.neg_rp.size() != expected_rp ||
            m.ov_rp.size() != expected_rp || m.ov_vals.size() != m.ov_cols.size()) {
            throw std::invalid_argument("DeviceSignedBucket::upload: CSR array size mismatch");
        }
        auto check_csr = [&](const std::vector<uint32_t>& rp, const std::vector<uint32_t>& cols, const char* name) {
            if (rp[0] != 0u || rp.back() != cols.size()) {
                throw std::invalid_argument(std::string("DeviceSignedBucket::upload: bad row_ptr bounds for ") + name);
            }
            for (uint32_t r = 0u; r < m.nrows; ++r) {
                if (rp[r] > rp[r + 1]) {
                    throw std::invalid_argument(std::string("DeviceSignedBucket::upload: non-monotonic row_ptr for ") + name);
                }
            }
            for (uint32_t c : cols) {
                if (c >= m.ncols) {
                    throw std::invalid_argument(std::string("DeviceSignedBucket::upload: col out of range for ") + name);
                }
            }
        };
        check_csr(m.pos_rp, m.pos_cols, "pos");
        check_csr(m.neg_rp, m.neg_cols, "neg");
        check_csr(m.ov_rp, m.ov_cols, "ov");
        if (sm_mont && sm_mont->nrows != m.nrows) {
            throw std::invalid_argument("DeviceSignedBucket::upload: SM nrows mismatch");
        }
        if (sm_mont && sm_mont->nsm > 0u &&
            sm_mont->data.size() != static_cast<size_t>(sm_mont->nrows) * static_cast<size_t>(sm_mont->nsm)) {
            throw std::invalid_argument("DeviceSignedBucket::upload: SM data size mismatch");
        }
        nrows = m.nrows;
        ncols = m.ncols;
        nsm = sm_mont ? sm_mont->nsm : 0u;

        auto up_u32 = [](uint32_t*& dst, const std::vector<uint32_t>& v) {
            if (v.empty()) return;
            const size_t bytes = v.size() * sizeof(uint32_t);
            CUDA_CHECK(cudaMalloc(&dst, bytes));
            CUDA_CHECK(cudaMemcpy(dst, v.data(), bytes, cudaMemcpyHostToDevice));
        };
        up_u32(d_pos_rp, m.pos_rp);
        up_u32(d_pos_cols, m.pos_cols);
        up_u32(d_neg_rp, m.neg_rp);
        up_u32(d_neg_cols, m.neg_cols);
        up_u32(d_ov_rp, m.ov_rp);
        up_u32(d_ov_cols, m.ov_cols);
        if (!m.ov_vals.empty()) {
            const size_t bytes = m.ov_vals.size() * sizeof(int32_t);
            CUDA_CHECK(cudaMalloc(&d_ov_vals, bytes));
            CUDA_CHECK(cudaMemcpy(d_ov_vals, m.ov_vals.data(), bytes, cudaMemcpyHostToDevice));
        }
        if (sm_mont && nsm > 0u && !sm_mont->data.empty()) {
            const size_t bytes = sm_mont->data.size() * sizeof(U384);
            CUDA_CHECK(cudaMalloc(&d_sm_mont, bytes));
            CUDA_CHECK(cudaMemcpy(d_sm_mont, sm_mont->data.data(), bytes, cudaMemcpyHostToDevice));
        }
    }

    void release() {
        if (d_pos_rp)   { cudaFree(d_pos_rp);   d_pos_rp = nullptr; }
        if (d_pos_cols) { cudaFree(d_pos_cols); d_pos_cols = nullptr; }
        if (d_neg_rp)   { cudaFree(d_neg_rp);   d_neg_rp = nullptr; }
        if (d_neg_cols) { cudaFree(d_neg_cols); d_neg_cols = nullptr; }
        if (d_ov_rp)    { cudaFree(d_ov_rp);    d_ov_rp = nullptr; }
        if (d_ov_cols)  { cudaFree(d_ov_cols);  d_ov_cols = nullptr; }
        if (d_ov_vals)  { cudaFree(d_ov_vals);  d_ov_vals = nullptr; }
        if (d_sm_mont)  { cudaFree(d_sm_mont);  d_sm_mont = nullptr; }
        nrows = ncols = nsm = 0u;
    }

    ~DeviceSignedBucket() { release(); }
};

static void cpu_spmv_signed_sm(const MontCtx384& f, const SignedBucketCsr& m,
                               const DenseSmMatrix<6>* sm_mont,
                               const U384* x, U384* y) {
    for (uint32_t r = 0u; r < m.nrows; ++r) {
        U384 acc = U384::zero();
        for (uint32_t q = m.pos_rp[r]; q < m.pos_rp[r + 1]; ++q) acc = f.add(acc, x[m.pos_cols[q]]);
        for (uint32_t q = m.neg_rp[r]; q < m.neg_rp[r + 1]; ++q) acc = f.sub(acc, x[m.neg_cols[q]]);
        for (uint32_t q = m.ov_rp[r];  q < m.ov_rp[r + 1];  ++q) acc = f.mac_i32(acc, m.ov_vals[q], x[m.ov_cols[q]]);
        if (sm_mont && sm_mont->nsm > 0u) {
            const U384* xs = x + m.ncols;
            const size_t base = static_cast<size_t>(r) * sm_mont->nsm;
            for (uint32_t s = 0u; s < sm_mont->nsm; ++s) {
                const U384& sv = sm_mont->data[base + s];
                if (!sv.is_zero()) acc = f.add(acc, f.mul(sv, xs[s]));
            }
        }
        y[r] = acc;
    }
}

static void cpu_spmv_signed_batch4_sm(const MontCtx384& f, const SignedBucketCsr& m,
                                      const DenseSmMatrix<6>* sm_mont,
                                      const U384* x, U384* y) {
    for (uint32_t r = 0u; r < m.nrows; ++r) {
        U384 acc[BATCH_W];
        for (uint32_t w = 0u; w < BATCH_W; ++w) acc[w] = U384::zero();
        for (uint32_t q = m.pos_rp[r]; q < m.pos_rp[r + 1]; ++q) {
            const U384* xc = x + static_cast<size_t>(m.pos_cols[q]) * BATCH_W;
            for (uint32_t w = 0u; w < BATCH_W; ++w) acc[w] = f.add(acc[w], xc[w]);
        }
        for (uint32_t q = m.neg_rp[r]; q < m.neg_rp[r + 1]; ++q) {
            const U384* xc = x + static_cast<size_t>(m.neg_cols[q]) * BATCH_W;
            for (uint32_t w = 0u; w < BATCH_W; ++w) acc[w] = f.sub(acc[w], xc[w]);
        }
        for (uint32_t q = m.ov_rp[r]; q < m.ov_rp[r + 1]; ++q) {
            const int32_t v = m.ov_vals[q];
            const U384* xc = x + static_cast<size_t>(m.ov_cols[q]) * BATCH_W;
            for (uint32_t w = 0u; w < BATCH_W; ++w) acc[w] = f.mac_i32(acc[w], v, xc[w]);
        }
        if (sm_mont && sm_mont->nsm > 0u) {
            const U384* x_sm = x + static_cast<size_t>(m.ncols) * BATCH_W;
            const size_t base = static_cast<size_t>(r) * sm_mont->nsm;
            for (uint32_t s = 0u; s < sm_mont->nsm; ++s) {
                const U384& sv = sm_mont->data[base + s];
                if (sv.is_zero()) continue;
                const U384* xs = x_sm + static_cast<size_t>(s) * BATCH_W;
                for (uint32_t w = 0u; w < BATCH_W; ++w) acc[w] = f.add(acc[w], f.mul(sv, xs[w]));
            }
        }
        U384* yr = y + static_cast<size_t>(r) * BATCH_W;
        for (uint32_t w = 0u; w < BATCH_W; ++w) yr[w] = acc[w];
    }
}

__device__ __forceinline__ U384 ld_cs_u384(const U384* p) {
    U384 v;
    const uint64_t* q = reinterpret_cast<const uint64_t*>(p);
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        asm("ld.global.cs.u64 %0, [%1];" : "=l"(v.w[i]) : "l"(q + i));
    }
    return v;
}
__device__ __forceinline__ void st_cs_u384(U384* p, const U384& v) {
    uint64_t* q = reinterpret_cast<uint64_t*>(p);
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        asm volatile("st.global.cs.u64 [%0], %1;" :: "l"(q + i), "l"(v.w[i]) : "memory");
    }
}

__device__ __forceinline__ U384 ld_nc_u384(const U384* p) {
    U384 v;
    const uint64_t* q = reinterpret_cast<const uint64_t*>(p);
    #pragma unroll
    for (int i = 0; i < 6; ++i) v.w[i] = __ldg(q + i);
    return v;
}

__global__ void k_spmv_signed_384(
    MontCtx384 f, uint32_t nrows, uint32_t ncols, uint32_t nsm,
    const uint32_t* __restrict__ pos_rp, const uint32_t* __restrict__ pos_cols,
    const uint32_t* __restrict__ neg_rp, const uint32_t* __restrict__ neg_cols,
    const uint32_t* __restrict__ ov_rp,  const uint32_t* __restrict__ ov_cols,
    const int32_t*  __restrict__ ov_vals,
    const U384* __restrict__ sm_mont,
    const U384* __restrict__ x, U384* __restrict__ y)
{
    const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= nrows) return;

    U384 acc = U384::zero();
    for (uint32_t q = pos_rp[r], e = pos_rp[r + 1]; q < e; ++q) acc = f.add(acc, ld_nc_u384(&x[pos_cols[q]]));
    for (uint32_t q = neg_rp[r], e = neg_rp[r + 1]; q < e; ++q) acc = f.sub(acc, ld_nc_u384(&x[neg_cols[q]]));
    for (uint32_t q = ov_rp[r], e = ov_rp[r + 1]; q < e; ++q) acc = f.mac_i32(acc, ov_vals[q], x[ov_cols[q]]);
    if (nsm > 0u && sm_mont != nullptr) {
        const U384* xs = x + ncols;
        const size_t base = static_cast<size_t>(r) * nsm;
        for (uint32_t s = 0u; s < nsm; ++s) {
            const U384 sv = sm_mont[base + s];
            if (!sv.is_zero()) acc = f.add(acc, f.mul(sv, xs[s]));
        }
    }
    st_cs_u384(&y[r], acc);
}

// Default L2 column-slabbed W=1 signed SpMV (3-byte local col packing: u16 lo + u8 hi w/ sign bit 7,
// max 8,388,607 cols/slab; default 1,572,864 cols = 72 MiB fits RTX 5090's 96 MiB L2).
// Fuses ov + dense SM tail directly into the last slab and streams y via ld/st.global.cs.u64.
// Measured 29.3 Gnz/s on RTX 5090 (2.00x vs unblocked 14.6 Gnz/s, 1.50x vs batch4 19.5 eff-Gnz/s).
__global__ void k_spmv_slab3b_384(
    MontCtx384 f, uint32_t nrows, uint32_t ncols, uint32_t nsm, uint32_t col_off,
    const uint32_t* __restrict__ rp,
    const uint16_t* __restrict__ clo, const uint8_t* __restrict__ chi,
    const uint32_t* __restrict__ ov_rp, const uint32_t* __restrict__ ov_cols,
    const int32_t*  __restrict__ ov_vals,
    const U384* __restrict__ sm_mont,
    const U384* __restrict__ x, U384* __restrict__ y,
    int first, int last)
{
    const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= nrows) return;
    const uint32_t beg = rp[r], end = rp[r + 1];
    const bool has_tail = (last != 0) && (ov_rp[r] < ov_rp[r + 1] || (nsm > 0u && sm_mont != nullptr));
    if (beg == end && !first && !has_tail) return;

    const U384* xs = x + col_off;
    U384 sum = first ? U384::zero() : ld_cs_u384(&y[r]);
    for (uint32_t i = beg; i < end; ++i) {
        uint16_t lo, hi16;
        asm("ld.global.cs.u16 %0, [%1];" : "=h"(lo) : "l"(clo + i));
        asm("ld.global.cs.u8 %0, [%1];"  : "=h"(hi16) : "l"(chi + i));
        const uint32_t c = static_cast<uint32_t>(lo) | ((static_cast<uint32_t>(hi16) & 0x7fu) << 16);
        const uint32_t neg = static_cast<uint32_t>(hi16) >> 7;
        const U384 xv = xs[c];
        sum = neg ? f.sub(sum, xv) : f.add(sum, xv);
    }
    if (last) {
        for (uint32_t q = ov_rp[r], oe = ov_rp[r + 1]; q < oe; ++q) {
            sum = f.mac_i32(sum, ov_vals[q], x[ov_cols[q]]);
        }
        if (nsm > 0u && sm_mont != nullptr) {
            const U384* xsm = x + ncols;
            const size_t base = static_cast<size_t>(r) * nsm;
            for (uint32_t s = 0u; s < nsm; ++s) {
                const U384 sv = sm_mont[base + s];
                if (!sv.is_zero()) sum = f.add(sum, f.mul(sv, xsm[s]));
            }
        }
    }
    st_cs_u384(&y[r], sum);
}

static constexpr uint32_t DEFAULT_SLAB_COLS = 1572864u; // 72 MiB x-slab <= 96 MiB L2 (max 8,388,607)

struct DeviceSlab3B {
    uint32_t col_off = 0u;
    CudaBuf<uint32_t> rp;
    CudaBuf<uint16_t> clo;
    CudaBuf<uint8_t>  chi;
};

static std::vector<DeviceSlab3B> build_slabs_3b(const DeviceSignedBucket& dm, uint32_t slab_cols) {
    if (slab_cols == 0u || slab_cols > 8388607u) {
        throw std::invalid_argument("build_slabs_3b: slab_cols must be in [1, 8388607]");
    }
    const uint32_t n = dm.nrows;
    if (n == 0u) return {};
    const uint32_t nc = dm.ncols;
    const uint32_t nslabs = (nc == 0u) ? 1u : (1u + (nc - 1u) / slab_cols);
    std::vector<uint32_t> pos_rp(n + 1u), neg_rp(n + 1u);
    CUDA_CHECK(cudaMemcpy(pos_rp.data(), dm.d_pos_rp, (static_cast<size_t>(n) + 1u) * 4u, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(neg_rp.data(), dm.d_neg_rp, (static_cast<size_t>(n) + 1u) * 4u, cudaMemcpyDeviceToHost));
    std::vector<uint32_t> pos_cols(pos_rp[n]), neg_cols(neg_rp[n]);
    if (!pos_cols.empty()) CUDA_CHECK(cudaMemcpy(pos_cols.data(), dm.d_pos_cols, pos_cols.size() * 4u, cudaMemcpyDeviceToHost));
    if (!neg_cols.empty()) CUDA_CHECK(cudaMemcpy(neg_cols.data(), dm.d_neg_cols, neg_cols.size() * 4u, cudaMemcpyDeviceToHost));

    std::vector<std::vector<uint32_t>> srp(nslabs, std::vector<uint32_t>(static_cast<size_t>(n) + 1u, 0u));
    for (uint32_t r = 0u; r < n; ++r) {
        for (uint32_t q = pos_rp[r]; q < pos_rp[r + 1]; ++q) srp[pos_cols[q] / slab_cols][r + 1u]++;
        for (uint32_t q = neg_rp[r]; q < neg_rp[r + 1]; ++q) srp[neg_cols[q] / slab_cols][r + 1u]++;
    }
    std::vector<std::vector<uint16_t>> sclo(nslabs);
    std::vector<std::vector<uint8_t>>  schi(nslabs);
    std::vector<std::vector<uint32_t>> scur(nslabs);
    for (uint32_t s = 0u; s < nslabs; ++s) {
        for (uint32_t r = 0u; r < n; ++r) srp[s][r + 1u] += srp[s][r];
        sclo[s].resize(srp[s][n]);
        schi[s].resize(srp[s][n]);
        scur[s] = srp[s];
    }
    for (uint32_t r = 0u; r < n; ++r) {
        for (uint32_t q = pos_rp[r]; q < pos_rp[r + 1]; ++q) {
            const uint32_t c = pos_cols[q], s = c / slab_cols, lc = c - s * slab_cols, p = scur[s][r]++;
            sclo[s][p] = static_cast<uint16_t>(lc & 0xFFFFu);
            schi[s][p] = static_cast<uint8_t>((lc >> 16) & 0x7Fu);
        }
        for (uint32_t q = neg_rp[r]; q < neg_rp[r + 1]; ++q) {
            const uint32_t c = neg_cols[q], s = c / slab_cols, lc = c - s * slab_cols, p = scur[s][r]++;
            sclo[s][p] = static_cast<uint16_t>(lc & 0xFFFFu);
            schi[s][p] = static_cast<uint8_t>(((lc >> 16) & 0x7Fu) | 0x80u);
        }
    }
    std::vector<DeviceSlab3B> slabs(nslabs);
    for (uint32_t s = 0u; s < nslabs; ++s) {
        slabs[s].col_off = s * slab_cols;
        slabs[s].rp = CudaBuf<uint32_t>(srp[s].size());
        CUDA_CHECK(cudaMemcpy(slabs[s].rp.ptr, srp[s].data(), srp[s].size() * 4u, cudaMemcpyHostToDevice));
        if (!sclo[s].empty()) {
            slabs[s].clo = CudaBuf<uint16_t>(sclo[s].size());
            slabs[s].chi = CudaBuf<uint8_t>(schi[s].size());
            CUDA_CHECK(cudaMemcpy(slabs[s].clo.ptr, sclo[s].data(), sclo[s].size() * 2u, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(slabs[s].chi.ptr, schi[s].data(), schi[s].size(), cudaMemcpyHostToDevice));
        }
    }
    return slabs;
}

static void launch_spmv_slabs(const MontCtx384& f, const DeviceSignedBucket& dm,
                              const std::vector<DeviceSlab3B>& slabs,
                              const U384* d_x, U384* d_y) {
    if (dm.nrows == 0u) return;
    const uint32_t grid = 1u + (dm.nrows - 1u) / BLOCK_SIZE;
    const uint32_t ns = static_cast<uint32_t>(slabs.size());
    for (uint32_t s = 0u; s < ns; ++s) {
        k_spmv_slab3b_384<<<grid, BLOCK_SIZE>>>(
            f, dm.nrows, dm.ncols, dm.nsm, slabs[s].col_off,
            slabs[s].rp.ptr, slabs[s].clo.ptr, slabs[s].chi.ptr,
            dm.d_ov_rp, dm.d_ov_cols, dm.d_ov_vals, dm.d_sm_mont,
            d_x, d_y, s == 0u ? 1 : 0, (s + 1u == ns) ? 1 : 0);
    }
}

__global__ void k_spmv_signed_batch4_384(
    MontCtx384 f, uint32_t nrows, uint32_t ncols, uint32_t nsm,
    const uint32_t* __restrict__ pos_rp, const uint32_t* __restrict__ pos_cols,
    const uint32_t* __restrict__ neg_rp, const uint32_t* __restrict__ neg_cols,
    const uint32_t* __restrict__ ov_rp,  const uint32_t* __restrict__ ov_cols,
    const int32_t*  __restrict__ ov_vals,
    const U384* __restrict__ sm_mont,
    const U384* __restrict__ x, U384* __restrict__ y)
{
    const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= nrows) return;

    U384 acc[BATCH_W];
    #pragma unroll
    for (uint32_t w = 0u; w < BATCH_W; ++w) acc[w] = U384::zero();
    for (uint32_t q = pos_rp[r]; q < pos_rp[r + 1]; ++q) {
        const U384* xc = x + static_cast<size_t>(pos_cols[q]) * BATCH_W;
        #pragma unroll
        for (uint32_t w = 0u; w < BATCH_W; ++w) acc[w] = f.add(acc[w], xc[w]);
    }
    for (uint32_t q = neg_rp[r]; q < neg_rp[r + 1]; ++q) {
        const U384* xc = x + static_cast<size_t>(neg_cols[q]) * BATCH_W;
        #pragma unroll
        for (uint32_t w = 0u; w < BATCH_W; ++w) acc[w] = f.sub(acc[w], xc[w]);
    }
    for (uint32_t q = ov_rp[r]; q < ov_rp[r + 1]; ++q) {
        const int32_t v = ov_vals[q];
        const U384* xc = x + static_cast<size_t>(ov_cols[q]) * BATCH_W;
        #pragma unroll
        for (uint32_t w = 0u; w < BATCH_W; ++w) acc[w] = f.mac_i32(acc[w], v, xc[w]);
    }
    if (nsm > 0u && sm_mont != nullptr) {
        const U384* x_sm = x + static_cast<size_t>(ncols) * BATCH_W;
        const size_t base = static_cast<size_t>(r) * nsm;
        for (uint32_t s = 0u; s < nsm; ++s) {
            const U384 sv = sm_mont[base + s];
            if (sv.is_zero()) continue;
            const U384* xs = x_sm + static_cast<size_t>(s) * BATCH_W;
            #pragma unroll
            for (uint32_t w = 0u; w < BATCH_W; ++w) acc[w] = f.add(acc[w], f.mul(sv, xs[w]));
        }
    }
    U384* yr = y + static_cast<size_t>(r) * BATCH_W;
    #pragma unroll
    for (uint32_t w = 0u; w < BATCH_W; ++w) yr[w] = acc[w];
}

__global__ void k_dot_partial_384(
    MontCtx384 f, const U384* __restrict__ u, const U384* __restrict__ v,
    uint32_t n, U384* __restrict__ partials)
{
    U384 acc = U384::zero();
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < static_cast<size_t>(n); i += stride) {
        acc = f.add(acc, f.mul(u[i], v[i]));
    }
    __shared__ uint64_t sw[6][BLOCK_SIZE / 32u];
    for (int off = 16; off > 0; off >>= 1) {
        U384 o;
        #pragma unroll
        for (int limb = 0; limb < 6; ++limb) {
            o.w[limb] = __shfl_down_sync(0xffffffffu, acc.w[limb], off);
        }
        acc = f.add(acc, o);
    }
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    if (lane == 0u) {
        #pragma unroll
        for (int limb = 0; limb < 6; ++limb) sw[limb][warp] = acc.w[limb];
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        U384 sum = U384::zero();
        for (uint32_t w = 0u; w < BLOCK_SIZE / 32u; ++w) {
            U384 t;
            #pragma unroll
            for (int limb = 0; limb < 6; ++limb) t.w[limb] = sw[limb][w];
            sum = f.add(sum, t);
        }
        partials[blockIdx.x] = sum;
    }
}

// Launch invariant: must be launched with <<<1, 32>>> (single warp reduction).
__global__ void k_dot_finalize_384(
    MontCtx384 f, const U384* __restrict__ partials, uint32_t nblocks,
    U384* __restrict__ seq_out, size_t idx)
{
    U384 sum = U384::zero();
    for (uint32_t i = threadIdx.x; i < nblocks; i += 32u) sum = f.add(sum, partials[i]);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        U384 o;
        #pragma unroll
        for (int limb = 0; limb < 6; ++limb) {
            o.w[limb] = __shfl_down_sync(0xffffffffu, sum.w[limb], off);
        }
        sum = f.add(sum, o);
    }
    if (threadIdx.x == 0u && blockIdx.x == 0u) seq_out[idx] = sum;
}

__global__ void k_axpy_384(
    MontCtx384 f, U384 coef, const U384* __restrict__ x, uint32_t n, U384* __restrict__ y)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = f.add(y[i], f.mul(coef, x[i]));
}

static void launch_spmv(const MontCtx384& f, const DeviceSignedBucket& dm,
                        const U384* d_x, U384* d_y) {
    if (dm.nrows == 0u) return;
    const uint32_t grid = 1u + (dm.nrows - 1u) / BLOCK_SIZE;
    k_spmv_signed_384<<<grid, BLOCK_SIZE>>>(
        f, dm.nrows, dm.ncols, dm.nsm,
        dm.d_pos_rp, dm.d_pos_cols, dm.d_neg_rp, dm.d_neg_cols,
        dm.d_ov_rp, dm.d_ov_cols, dm.d_ov_vals, dm.d_sm_mont, d_x, d_y);
}

static void launch_spmv_batch4(const MontCtx384& f, const DeviceSignedBucket& dm,
                               const U384* d_x, U384* d_y) {
    if (dm.nrows == 0u) return;
    const uint32_t grid = 1u + (dm.nrows - 1u) / BLOCK_SIZE;
    k_spmv_signed_batch4_384<<<grid, BLOCK_SIZE>>>(
        f, dm.nrows, dm.ncols, dm.nsm,
        dm.d_pos_rp, dm.d_pos_cols, dm.d_neg_rp, dm.d_neg_cols,
        dm.d_ov_rp, dm.d_ov_cols, dm.d_ov_vals, dm.d_sm_mont, d_x, d_y);
}

// Fully device-resident Wiedemann right-nullspace solver (M * x == 0 mod N, x != 0):
//   1. Runs the entire 2*dim Krylov sequence in VRAM with zero per-step PCIe transfers.
//   2. Downloads d_seq once and runs exact Berlekamp-Massey on host.
//   3. Accumulates w = sum_{j=d}^L C[L-j] * M^{j-d} * v in VRAM via k_axpy_384.
static bool wiedemann_solve_device_384(
    const MontCtx384& f, const DeviceSignedBucket& dm,
    std::vector<U384>& out_x, uint64_t seed = 0x384ULL, int max_trials = 8, bool use_hgcd = true)
{
    const uint32_t dim = dm.nrows;
    if (dim == 0u || static_cast<uint64_t>(dm.ncols) + static_cast<uint64_t>(dm.nsm) != static_cast<uint64_t>(dim)) {
        throw std::invalid_argument("wiedemann_solve_device_384: requires non-empty square [M | SM]");
    }
    if (dim > UINT32_MAX / 2u) {
        throw std::overflow_error("wiedemann_solve_device_384: dim exceeds sequence limit");
    }
    const uint32_t dot_blocks = std::min(DOT_MAX_BLOCKS, 1u + (dim - 1u) / BLOCK_SIZE);
    const uint32_t axpy_blocks = 1u + (dim - 1u) / BLOCK_SIZE;
    const size_t seq_len = 2u * static_cast<size_t>(dim);

    // Enable L2 column-slabbed 3B SpMV automatically for large matrices (opt-out: BWC_NO_SLAB=1).
    auto parse_slab_cols_env = [](uint32_t def_val) -> uint32_t {
        const char* env_sc = std::getenv("BWC_SLAB_COLS");
        if (!env_sc || !*env_sc) return def_val;
        errno = 0;
        char* end = nullptr;
        unsigned long long v = std::strtoull(env_sc, &end, 10);
        if (errno == 0 && end && *end == '\0' && v >= 65536ULL && v <= 8388607ULL) {
            return static_cast<uint32_t>(v);
        }
        return def_val;
    };
    std::vector<DeviceSlab3B> slabs;
    const char* no_slab = std::getenv("BWC_NO_SLAB");
    const bool use_slabs = (dm.ncols >= (1u << 19)) && (!no_slab || std::strcmp(no_slab, "1") != 0);
    if (use_slabs) {
        slabs = build_slabs_3b(dm, parse_slab_cols_env(DEFAULT_SLAB_COLS));
    }
    auto do_spmv = [&](const U384* sx, U384* sy) {
        if (use_slabs) launch_spmv_slabs(f, dm, slabs, sx, sy);
        else launch_spmv(f, dm, sx, sy);
    };

    CudaBuf<U384> d_u(dim), d_v(dim), d_cur(dim), d_nxt(dim), d_w(dim);
    CudaBuf<U384> d_partials(dot_blocks), d_seq(seq_len);
    std::vector<U384> hu(dim), hv(dim), h_seq(seq_len), hw(dim);
    std::mt19937_64 rng(seed);

    auto vec_nz = [&](const std::vector<U384>& vec) {
        for (uint32_t i = 0u; i < dim; ++i) if (!vec[i].is_zero()) return true;
        return false;
    };

    for (int trial = 0; trial < max_trials; ++trial) {
        for (uint32_t i = 0u; i < dim; ++i) {
            hu[i] = rand_elem_mont_n(f, rng);
            hv[i] = rand_elem_mont_n(f, rng);
        }
        CUDA_CHECK(cudaMemcpy(d_u.ptr, hu.data(), static_cast<size_t>(dim) * sizeof(U384), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v.ptr, hv.data(), static_cast<size_t>(dim) * sizeof(U384), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cur.ptr, d_v.ptr, static_cast<size_t>(dim) * sizeof(U384), cudaMemcpyDeviceToDevice));

        U384* p_cur = d_cur.ptr;
        U384* p_nxt = d_nxt.ptr;
        for (size_t k = 0u; k < seq_len; ++k) {
            k_dot_partial_384<<<dot_blocks, BLOCK_SIZE>>>(f, d_u.ptr, p_cur, dim, d_partials.ptr);
            k_dot_finalize_384<<<1, 32>>>(f, d_partials.ptr, dot_blocks, d_seq.ptr, k);
            if (k + 1u < seq_len) {
                do_spmv(p_cur, p_nxt);
                std::swap(p_cur, p_nxt);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(h_seq.data(), d_seq.ptr, seq_len * sizeof(U384), cudaMemcpyDeviceToHost));

        const std::vector<U384> C = use_hgcd ? bm_hgcd_gfr_n(f, h_seq) : berlekamp_massey_gfr_n(f, h_seq);
        if (C.empty()) continue;
        const size_t L = C.size() - 1u;
        if (L == 0u) continue;
        size_t d = 0u;
        while (d <= L && C[L - d].is_zero()) ++d;
        if (d > L) continue;

        CUDA_CHECK(cudaMemset(d_w.ptr, 0, static_cast<size_t>(dim) * sizeof(U384)));
        CUDA_CHECK(cudaMemcpy(d_cur.ptr, d_v.ptr, static_cast<size_t>(dim) * sizeof(U384), cudaMemcpyDeviceToDevice));
        p_cur = d_cur.ptr;
        p_nxt = d_nxt.ptr;
        for (size_t j = d; j <= L; ++j) {
            const U384 coef = C[L - j];
            if (!coef.is_zero()) {
                k_axpy_384<<<axpy_blocks, BLOCK_SIZE>>>(f, coef, p_cur, dim, d_w.ptr);
            }
            if (j < L) {
                do_spmv(p_cur, p_nxt);
                std::swap(p_cur, p_nxt);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(hw.data(), d_w.ptr, static_cast<size_t>(dim) * sizeof(U384), cudaMemcpyDeviceToHost));
        if (!vec_nz(hw)) continue;

        U384* p_w = d_w.ptr;
        U384* p_tmp = d_nxt.ptr;
        for (size_t step = 0u; step <= d; ++step) {
            do_spmv(p_w, p_tmp);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(hv.data(), p_tmp, static_cast<size_t>(dim) * sizeof(U384), cudaMemcpyDeviceToHost));
            if (!vec_nz(hv)) {
                out_x.resize(dim);
                CUDA_CHECK(cudaMemcpy(out_x.data(), p_w, static_cast<size_t>(dim) * sizeof(U384), cudaMemcpyDeviceToHost));
                return true;
            }
            std::swap(p_w, p_tmp);
        }
    }
    return false;
}

static uint32_t parse_pos_u32(const char* s, const char* name) {
    std::string tok(s ? s : "");
    uint64_t v = Phi6CsrMatrix::parse_u64_strict_(tok, name, "bwc_u384");
    if (v == 0ULL || v > UINT32_MAX) {
        throw std::runtime_error(std::string("bwc_u384: ") + name + " out of range (1..2^32-1)");
    }
    return static_cast<uint32_t>(v);
}

static int cmd_selftest() {
    const U384 ss_n = U384::from_hex(SS384_N_HEX);
    const MontCtx384 f = MontCtx384::make(ss_n);
    std::mt19937_64 rng(0x384512ULL);

    // Singular 63x(61+2SM) over SS-384's 382-bit N (2 odd SMs, overflow entries, zero SM entry)
    constexpr uint32_t N = 63u, NSM = 2u, NSP = N - NSM;
    std::vector<std::vector<std::pair<uint32_t, int32_t>>> rows(N);
    DenseSmMatrix<6> sm;
    sm.nrows = N; sm.nsm = NSM; sm.mod = ss_n;
    sm.data.resize(static_cast<size_t>(N) * NSM);
    for (uint32_t r = 0u; r < N; ++r) {
        if (r + 1u == N) {
            rows[r] = rows[0];
            for (uint32_t s = 0u; s < NSM; ++s) {
                sm.data[static_cast<size_t>(r) * NSM + s] = sm.data[s];
            }
        } else {
            for (uint32_t k = 0u; k < 8u; ++k) {
                uint32_t col = static_cast<uint32_t>(rng()) % NSP;
                int32_t val = (k == 0u && (r & 7u) == 0u) ? 3 : ((rng() & 1u) ? 1 : -1);
                rows[r].push_back({col, val});
            }
            for (uint32_t s = 0u; s < NSM; ++s) {
                sm.data[static_cast<size_t>(r) * NSM + s] =
                    (r == 1u && s == 1u) ? U384::zero() : f.from_mont(rand_elem_mont_n(f, rng));
            }
        }
    }
    const SignedBucketCsr m = SignedBucketCsr::from_rows(N, NSP, rows);
    const DenseSmMatrix<6> sm_mont = sm.to_mont_copy(f);
    DeviceSignedBucket dm;
    dm.upload(m, &sm_mont);

    CudaBuf<U384> d_x(N), d_y(N);
    std::vector<U384> hx(N), hy_cpu(N), hy_gpu(N);
    for (uint32_t i = 0u; i < N; ++i) hx[i] = rand_elem_mont_n(f, rng);
    cpu_spmv_signed_sm(f, m, &sm_mont, hx.data(), hy_cpu.data());
    CUDA_CHECK(cudaMemcpy(d_x.ptr, hx.data(), N * sizeof(U384), cudaMemcpyHostToDevice));
    launch_spmv(f, dm, d_x.ptr, d_y.ptr);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(hy_gpu.data(), d_y.ptr, N * sizeof(U384), cudaMemcpyDeviceToHost));
    for (uint32_t i = 0u; i < N; ++i) {
        if (!hy_cpu[i].eq(hy_gpu[i])) {
            fprintf(stderr, "FAIL: GPU scalar != CPU U384+2SM mismatch at row %u\n", i);
            return 1;
        }
    }

    // Verify k_spmv_slab3b_384 exact parity across multiple slabs (slab_cols=23 -> 3 slabs)
    {
        auto test_slabs = build_slabs_3b(dm, 23u);
        CudaBuf<U384> d_ys(N);
        std::vector<U384> hys(N);
        launch_spmv_slabs(f, dm, test_slabs, d_x.ptr, d_ys.ptr);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(hys.data(), d_ys.ptr, N * sizeof(U384), cudaMemcpyDeviceToHost));
        for (uint32_t i = 0u; i < N; ++i) {
            if (!hy_cpu[i].eq(hys[i])) {
                fprintf(stderr, "FAIL: GPU slab3b != CPU U384+2SM mismatch at row %u\n", i);
                return 1;
            }
        }
    }

    const size_t x4_len = static_cast<size_t>(N) * BATCH_W;
    CudaBuf<U384> d_x4(x4_len), d_y4(x4_len);
    std::vector<U384> hx4(x4_len), hy4_cpu(x4_len), hy4_gpu(x4_len);
    for (size_t i = 0u; i < x4_len; ++i) hx4[i] = rand_elem_mont_n(f, rng);
    cpu_spmv_signed_batch4_sm(f, m, &sm_mont, hx4.data(), hy4_cpu.data());
    CUDA_CHECK(cudaMemcpy(d_x4.ptr, hx4.data(), x4_len * sizeof(U384), cudaMemcpyHostToDevice));
    launch_spmv_batch4(f, dm, d_x4.ptr, d_y4.ptr);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(hy4_gpu.data(), d_y4.ptr, x4_len * sizeof(U384), cudaMemcpyDeviceToHost));
    for (size_t i = 0u; i < x4_len; ++i) {
        if (!hy4_cpu[i].eq(hy4_gpu[i])) {
            fprintf(stderr, "FAIL: GPU batch4 != CPU U384+2SM mismatch at idx %zu\n", i);
            return 1;
        }
    }

    std::vector<U384> sol(N);
    bool ok = wiedemann_solve_device_384(f, dm, sol, 0x384ULL);
    if (!ok || sol.size() != N) {
        fprintf(stderr, "FAIL: GPU device-resident Wiedemann failed on singular U384+2SM matrix\n");
        return 1;
    }
    bool nz = false;
    for (const auto& v : sol) if (!v.is_zero()) nz = true;
    if (!nz) {
        fprintf(stderr, "FAIL: returned kernel vector is zero\n");
        return 1;
    }
    cpu_spmv_signed_sm(f, m, &sm_mont, sol.data(), hy_cpu.data());
    for (uint32_t i = 0u; i < N; ++i) {
        if (!hy_cpu[i].is_zero()) {
            fprintf(stderr, "FAIL: residual nonzero at row %u\n", i);
            return 1;
        }
    }
    // Verify k_dot_partial_384 + k_dot_finalize_384 across multiple blocks & non-multiple tail (n=513, blocks=3)
    {
        constexpr uint32_t DN = 513u;
        const uint32_t dblk = 1u + (DN - 1u) / BLOCK_SIZE; // 3 blocks
        std::vector<U384> du(DN), dv(DN);
        U384 dot_ref = U384::zero();
        for (uint32_t i = 0u; i < DN; ++i) {
            du[i] = rand_elem_mont_n(f, rng);
            dv[i] = rand_elem_mont_n(f, rng);
            dot_ref = f.add(dot_ref, f.mul(du[i], dv[i]));
        }
        CudaBuf<U384> g_u(DN), g_v(DN), g_part(dblk), g_seq(1u);
        CUDA_CHECK(cudaMemcpy(g_u.ptr, du.data(), DN * sizeof(U384), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(g_v.ptr, dv.data(), DN * sizeof(U384), cudaMemcpyHostToDevice));
        k_dot_partial_384<<<dblk, BLOCK_SIZE>>>(f, g_u.ptr, g_v.ptr, DN, g_part.ptr);
        k_dot_finalize_384<<<1, 32>>>(f, g_part.ptr, dblk, g_seq.ptr, 0u);
        CUDA_CHECK(cudaGetLastError());
        U384 dot_gpu = U384::zero();
        CUDA_CHECK(cudaMemcpy(&dot_gpu, g_seq.ptr, sizeof(U384), cudaMemcpyDeviceToHost));
        if (!dot_gpu.eq(dot_ref)) {
            fprintf(stderr, "FAIL: GPU dot_384 != CPU reference (n=%u, blocks=%u)\n", DN, dblk);
            return 1;
        }
    }

    printf("[PASS] bwc_u384 GPU selftest: 63x(61+2SM) scalar/slab3b/batch4 + dot(513) exact parity + Wiedemann nullspace mod ss-384 N\n");
    return 0;
}

static int cmd_bench(uint32_t n, uint32_t deg, uint32_t iters) {
    if (n == 0u || deg == 0u || iters == 0u ||
        static_cast<uint64_t>(n) * static_cast<uint64_t>(deg) > UINT32_MAX ||
        static_cast<uint64_t>(n) > (1ULL << 25)) {
        fprintf(stderr, "bench requires valid positive n (<=2^25), deg, iters with n*deg <= 2^32-1\n");
        return 1;
    }
    const U384 ss_n = U384::from_hex(SS384_N_HEX);
    const MontCtx384 f = MontCtx384::make(ss_n);
    std::mt19937_64 rng(0x384B3ULL);

    std::vector<std::vector<std::pair<uint32_t, int32_t>>> rows(n);
    for (uint32_t r = 0u; r < n; ++r) {
        rows[r].reserve(deg);
        for (uint32_t k = 0u; k < deg; ++k) {
            rows[r].push_back({static_cast<uint32_t>(rng()) % n, (rng() & 1u) ? 1 : -1});
        }
    }
    const SignedBucketCsr m = SignedBucketCsr::from_rows(n, n, rows);
    DenseSmMatrix<6> sm;
    sm.nrows = n; sm.nsm = 2u; sm.mod = ss_n;
    sm.data.resize(static_cast<size_t>(n) * 2u);
    for (auto& v : sm.data) v = f.from_mont(rand_elem_mont_n(f, rng));
    const DenseSmMatrix<6> sm_mont = sm.to_mont_copy(f);
    DeviceSignedBucket dm;
    dm.upload(m, &sm_mont);

    const size_t xlen = static_cast<size_t>(n) + 2u;
    const uint32_t dot_blocks = std::min(DOT_MAX_BLOCKS, 1u + (n - 1u) / BLOCK_SIZE);
    CudaBuf<U384> d_x(xlen), d_y(xlen), d_u(n), d_partials(dot_blocks), d_seq(iters);
    std::vector<U384> hx(xlen), hu(n);
    for (size_t i = 0u; i < xlen; ++i) hx[i] = rand_elem_mont_n(f, rng);
    for (uint32_t i = 0u; i < n; ++i) hu[i] = rand_elem_mont_n(f, rng);
    CUDA_CHECK(cudaMemcpy(d_x.ptr, hx.data(), xlen * sizeof(U384), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u.ptr, hu.data(), static_cast<size_t>(n) * sizeof(U384), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_y.ptr, 0, xlen * sizeof(U384)));

    // 1. Scalar full Krylov step (synthetic throughput timing: ping-pong leaves SM tail un-updated)
    U384* px = d_x.ptr; U384* py = d_y.ptr;
    launch_spmv(f, dm, px, py);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t0 = std::chrono::steady_clock::now();
    for (uint32_t k = 0u; k < iters; ++k) {
        launch_spmv(f, dm, px, py);
        k_dot_partial_384<<<dot_blocks, BLOCK_SIZE>>>(f, d_u.ptr, py, n, d_partials.ptr);
        k_dot_finalize_384<<<1, 32>>>(f, d_partials.ptr, dot_blocks, d_seq.ptr, k);
        std::swap(px, py);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    double sec_k = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("[bench] bwc_u384 GPU scalar krylov (n=%u, deg=%u, nnz=%zu, +2SM, iters=%u): %.4fs -> %.3f Gnz/s\n",
           n, deg, m.nnz(), iters, sec_k, (static_cast<double>(m.nnz()) * iters) / sec_k / 1e9);

    // 2. Scalar SpMV-only
    CUDA_CHECK(cudaMemcpy(d_x.ptr, hx.data(), xlen * sizeof(U384), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_y.ptr, 0, xlen * sizeof(U384)));
    px = d_x.ptr; py = d_y.ptr;
    launch_spmv(f, dm, px, py);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    auto ts0 = std::chrono::steady_clock::now();
    for (uint32_t k = 0u; k < iters; ++k) {
        launch_spmv(f, dm, px, py);
        std::swap(px, py);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    double sec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts0).count();
    printf("[bench] bwc_u384 GPU scalar spmv   (n=%u, deg=%u, nnz=%zu, +2SM, iters=%u): %.4fs -> %.3f Gnz/s\n",
           n, deg, m.nnz(), iters, sec_s, (static_cast<double>(m.nnz()) * iters) / sec_s / 1e9);

    // 3. Batched W=4 AoS SpMV-only
    const size_t x4_len = xlen * BATCH_W;
    CudaBuf<U384> d_x4(x4_len), d_y4(x4_len);
    std::vector<U384> hx4(x4_len);
    for (size_t i = 0u; i < x4_len; ++i) hx4[i] = rand_elem_mont_n(f, rng);
    CUDA_CHECK(cudaMemcpy(d_x4.ptr, hx4.data(), x4_len * sizeof(U384), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_y4.ptr, 0, x4_len * sizeof(U384)));
    U384* p4x = d_x4.ptr; U384* p4y = d_y4.ptr;
    launch_spmv_batch4(f, dm, p4x, p4y);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    auto tb0 = std::chrono::steady_clock::now();
    for (uint32_t k = 0u; k < iters; ++k) {
        launch_spmv_batch4(f, dm, p4x, p4y);
        std::swap(p4x, p4y);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    double sec_b4 = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0).count();
    printf("[bench] bwc_u384 GPU batch4 spmv   (n=%u, deg=%u, W=%u, eff_nnz=%zu, +2SM, iters=%u): %.4fs -> %.3f eff-Gnz/s\n",
           n, deg, BATCH_W, m.nnz() * BATCH_W, iters, sec_b4,
           (static_cast<double>(m.nnz()) * BATCH_W * iters) / sec_b4 / 1e9);

    // 4. Default L2 column-slabbed 3B W=1 SpMV (BWC_SLAB_COLS overrides default 1,572,864 = 72 MiB/slab)
    uint32_t slab_cols = std::min<uint32_t>(n, DEFAULT_SLAB_COLS);
    if (const char* env_sc = std::getenv("BWC_SLAB_COLS")) {
        errno = 0;
        char* end = nullptr;
        unsigned long long v = std::strtoull(env_sc, &end, 10);
        if (errno == 0 && end && *end == '\0' && v >= 65536ULL && v <= 8388607ULL) {
            slab_cols = std::min<uint32_t>(n, static_cast<uint32_t>(v));
        }
    }
    auto slabs = build_slabs_3b(dm, slab_cols);
    const uint32_t nslabs = static_cast<uint32_t>(slabs.size());
    CUDA_CHECK(cudaMemcpy(d_x.ptr, hx.data(), xlen * sizeof(U384), cudaMemcpyHostToDevice));
    CudaBuf<U384> d_yref(xlen);
    launch_spmv(f, dm, d_x.ptr, d_yref.ptr);
    launch_spmv_slabs(f, dm, slabs, d_x.ptr, d_y.ptr);
    CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
    {
        std::vector<U384> ref_y(n), got_y(n);
        CUDA_CHECK(cudaMemcpy(ref_y.data(), d_yref.ptr, static_cast<size_t>(n) * sizeof(U384), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_y.data(), d_y.ptr, static_cast<size_t>(n) * sizeof(U384), cudaMemcpyDeviceToHost));
        for (uint32_t r = 0u; r < n; ++r) {
            if (!ref_y[r].eq(got_y[r])) {
                fprintf(stderr, "FAIL: slab3b parity mismatch at row %u\n", r);
                return 1;
            }
        }
    }
    px = d_x.ptr; py = d_y.ptr;
    auto tsl0 = std::chrono::steady_clock::now();
    for (uint32_t k = 0u; k < iters; ++k) {
        launch_spmv_slabs(f, dm, slabs, px, py);
        std::swap(px, py);
    }
    CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
    double sec_sl = std::chrono::duration<double>(std::chrono::steady_clock::now() - tsl0).count();
    printf("[bench] bwc_u384 GPU slab-3b W=1   (n=%u, S=%u, sc=%u, deg=%u, nnz=%zu, +2SM, iters=%u): %.4fs -> %.3f Gnz/s [parity OK]\n",
           n, nslabs, slab_cols, deg, m.nnz(), iters, sec_sl, (static_cast<double>(m.nnz()) * iters) / sec_sl / 1e9);
    return 0;
}

static uint64_t parse_u64_seed_strict(const std::string& tok) {
    if (tok.empty()) throw std::invalid_argument("invalid --seed: empty");
    int base = 10;
    size_t start = 0u;
    if (tok.size() > 2u && tok[0] == '0' && (tok[1] == 'x' || tok[1] == 'X')) {
        base = 16;
        start = 2u;
    }
    for (size_t i = start; i < tok.size(); ++i) {
        char c = tok[i];
        bool ok = (c >= '0' && c <= '9') || (base == 16 && ((c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')));
        if (!ok) throw std::invalid_argument("invalid --seed: " + tok);
    }
    size_t pos = 0u;
    unsigned long long v = 0ULL;
    try {
        v = std::stoull(tok, &pos, base);
    } catch (const std::exception&) {
        throw std::invalid_argument("out-of-range --seed: " + tok);
    }
    if (pos != tok.size()) throw std::invalid_argument("invalid --seed: " + tok);
    return static_cast<uint64_t>(v);
}

static SignedBucketCsr load_signed_sparse_text(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("load_signed_sparse_text: cannot open " + path);
    auto parse_u32 = [](const std::string& tok, const char* what) -> uint32_t {
        const uint64_t v = Phi6CsrMatrix::parse_u64_strict_(tok, what, "load_signed_sparse_text");
        if (v > UINT32_MAX) {
            throw std::runtime_error(std::string("load_signed_sparse_text: out-of-range ") + what);
        }
        return static_cast<uint32_t>(v);
    };
    auto parse_i32 = [](const std::string& tok) -> int32_t {
        return Phi6CsrMatrix::parse_i32_strict_(tok);
    };
    std::string line;
    bool got_hdr = false;
    uint32_t nrows = 0u, ncols = 0u, rows_read = 0u;
    uint64_t total_nnz = 0ULL;
    std::vector<std::vector<std::pair<uint32_t, int32_t>>> rows;
    while (std::getline(in, line)) {
        size_t s = line.find_first_not_of(" \t\r\n");
        if (s == std::string::npos || line[s] == '#') continue;
        std::istringstream iss(line.substr(s));
        if (!got_hdr) {
            std::string tr, tc, ex;
            if (!(iss >> tr >> tc) || (iss >> ex)) throw std::runtime_error("load_signed_sparse_text: bad header");
            nrows = parse_u32(tr, "nrows");
            ncols = parse_u32(tc, "ncols");
            if (nrows > (1u << 26) || ncols > (1u << 26)) {
                throw std::runtime_error("load_signed_sparse_text: dimensions exceed safety cap");
            }
            rows.reserve(std::min<uint32_t>(nrows, 1u << 16));
            got_hdr = true;
        } else {
            if (rows_read >= nrows) throw std::runtime_error("load_signed_sparse_text: extra rows");
            std::string tk;
            if (!(iss >> tk)) throw std::runtime_error("load_signed_sparse_text: missing row count");
            uint32_t k = parse_u32(tk, "row_len");
            if (k > (1u << 24) || total_nnz + static_cast<uint64_t>(k) > UINT32_MAX) {
                throw std::runtime_error("load_signed_sparse_text: row_len or cumulative nnz exceeds safety cap");
            }
            total_nnz += static_cast<uint64_t>(k);
            std::vector<std::pair<uint32_t, int32_t>> row;
            row.reserve(std::min<uint32_t>(k, 1u << 16));
            for (uint32_t i = 0u; i < k; ++i) {
                std::string tok;
                if (!(iss >> tok)) throw std::runtime_error("load_signed_sparse_text: truncated row");
                size_t col_pos = tok.find(':');
                uint32_t col = 0u;
                int32_t val = 1;
                if (col_pos == std::string::npos) {
                    col = parse_u32(tok, "col");
                } else {
                    col = parse_u32(tok.substr(0, col_pos), "col");
                    val = parse_i32(tok.substr(col_pos + 1));
                }
                if (col >= ncols) throw std::runtime_error("load_signed_sparse_text: col out of range");
                row.push_back({col, val});
            }
            std::string ex;
            if (iss >> ex) throw std::runtime_error("load_signed_sparse_text: trailing token");
            rows.push_back(std::move(row));
            ++rows_read;
        }
    }
    if (in.bad()) throw std::runtime_error("load_signed_sparse_text: I/O error reading " + path);
    if (!got_hdr || rows_read != nrows) throw std::runtime_error("load_signed_sparse_text: row count mismatch");
    return SignedBucketCsr::from_rows(nrows, ncols, rows);
}

static int cmd_solve(const std::string& mat_path, const std::string& sm_path,
                     const std::string& out_path, uint64_t seed, bool use_hgcd) {
    const U384 ss_n = U384::from_hex(SS384_N_HEX);
    const MontCtx384 f = MontCtx384::make(ss_n);
    const SignedBucketCsr m = load_signed_sparse_text(mat_path);
    const DenseSmMatrix<6> sm = DenseSmMatrix<6>::load_sm_text(sm_path);
    if (!sm.mod.eq(ss_n)) {
        fprintf(stderr, "ERROR: SM modulus does not match SS-384 N\n");
        return 1;
    }
    if (sm.nrows != m.nrows) {
        fprintf(stderr, "ERROR: SM nrows (%u) != matrix nrows (%u)\n", sm.nrows, m.nrows);
        return 1;
    }
    if (static_cast<uint64_t>(m.ncols) + static_cast<uint64_t>(sm.nsm) != static_cast<uint64_t>(m.nrows)) {
        fprintf(stderr, "ERROR: solve requires square augmented system (nrows=%u != ncols=%u + nsm=%u)\n",
                m.nrows, m.ncols, sm.nsm);
        return 1;
    }
    if (m.nrows == 0u) {
        fprintf(stderr, "ERROR: empty matrix\n");
        return 1;
    }
    const DenseSmMatrix<6> sm_mont = sm.to_mont_copy(f);
    DeviceSignedBucket dm;
    dm.upload(m, &sm_mont);

    const uint32_t dim = m.nrows;
    std::vector<U384> sol(dim);
    auto t0 = std::chrono::steady_clock::now();
    bool ok = wiedemann_solve_device_384(f, dm, sol, seed, 8, use_hgcd);
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!ok || sol.size() != dim) {
        fprintf(stderr, "ERROR: Wiedemann failed to find a nontrivial nullspace vector\n");
        return 1;
    }
    bool nz = false;
    for (const auto& v : sol) if (!v.is_zero()) nz = true;
    if (!nz) {
        fprintf(stderr, "ERROR: returned nullspace vector is zero\n");
        return 1;
    }
    std::vector<U384> res(dim);
    cpu_spmv_signed_sm(f, m, &sm_mont, sol.data(), res.data());
    for (uint32_t r = 0u; r < dim; ++r) {
        if (!res[r].is_zero()) {
            fprintf(stderr, "ERROR: residual nonzero at row %u\n", r);
            return 1;
        }
    }
    printf("[PASS] bwc_u384 solve (%s): dim=%u (%u+%uSM) nnz=%zu in %.3fs (M*x == 0 mod N verified!)\n",
           use_hgcd ? "hgcd-ntt" : "scalar", dim, m.ncols, sm.nsm, m.nnz(), sec);
    if (!out_path.empty()) {
        std::ofstream out(out_path);
        if (!out) {
            fprintf(stderr, "ERROR: cannot write %s\n", out_path.c_str());
            return 1;
        }
        out << "# ss-384 bwc_u384 nullspace vector (dim=" << dim << ", mod=" << SS384_N_HEX << ")\n";
        for (const auto& v : sol) out << f.from_mont(v).to_hex() << "\n";
        out.flush();
        if (!out.good()) {
            fprintf(stderr, "ERROR: I/O error writing %s\n", out_path.c_str());
            return 1;
        }
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2 || std::string(argv[1]) == "selftest") {
            if (argc > 2) {
                fprintf(stderr, "Usage: %s [selftest | bench [n] [deg] [iters] | solve --mat <m> --sm <s> [--out <o>] [--seed <k>] [--bm hgcd|scalar]]\n", argv[0]);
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
        if (std::string(argv[1]) == "solve") {
            std::string mat_path, sm_path, out_path, bm_mode = "hgcd";
            uint64_t seed = 0x384ULL;
            for (int i = 2; i < argc; ++i) {
                std::string a = argv[i];
                auto need = [&](const char* f) -> const char* {
                    if (i + 1 >= argc) throw std::invalid_argument(std::string("missing value for ") + f);
                    return argv[++i];
                };
                if (a == "--mat") mat_path = need("--mat");
                else if (a == "--sm") sm_path = need("--sm");
                else if (a == "--out") out_path = need("--out");
                else if (a == "--seed") seed = parse_u64_seed_strict(need("--seed"));
                else if (a == "--bm") bm_mode = need("--bm");
                else {
                    fprintf(stderr, "Unknown solve arg: %s\n", a.c_str());
                    return 2;
                }
            }
            if (bm_mode != "hgcd" && bm_mode != "scalar") {
                fprintf(stderr, "ERROR: --bm must be 'hgcd' or 'scalar'\n");
                return 2;
            }
            if (mat_path.empty() || sm_path.empty()) {
                fprintf(stderr, "Usage: %s solve --mat <m> --sm <s> [--out <o>] [--seed <k>] [--bm hgcd|scalar]\n", argv[0]);
                return 2;
            }
            return cmd_solve(mat_path, sm_path, out_path, seed, bm_mode == "hgcd");
        }
        fprintf(stderr, "Usage: %s [selftest | bench [n] [deg] [iters] | solve --mat <m> --sm <s> [--out <o>] [--seed <k>] [--bm hgcd|scalar]]\n", argv[0]);
        return 2;
    } catch (const std::exception& e) {
        fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
