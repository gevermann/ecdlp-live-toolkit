#include "descent_sieve_cuda.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <mutex>

namespace {

__device__ __forceinline__ uint32_t barrett_mod(uint32_t num, uint32_t ell, uint32_t magic) {
    uint32_t q = __umulhi(num, magic);
    uint32_t r = num - q * ell;
    if (r >= ell) r -= ell;
    return r;
}

__global__ void stage5b_sieve_kernel(
    const ProjIdealGPU* __restrict__ d_pg, int n_pg,
    const ProjIdealGPU* __restrict__ d_pf, int n_pf,
    const Outer4GPU* __restrict__ d_outers, int n_outers,
    int H0, int H1, int L0, int L1, int pad,
    uint32_t tg4, uint32_t tf4,
    Surv6DGPU* __restrict__ d_out, uint32_t max_out,
    uint32_t* __restrict__ d_cnt)
{
    int b = (int)blockIdx.x;
    if (b >= n_outers) return;

    extern __shared__ uint32_t s[];
    const int slice = L0 * L1;
    for (int i = (int)threadIdx.x; i < slice; i += (int)blockDim.x) {
        s[i] = 0u;
    }
    __syncthreads();

    const Outer4GPU o = d_outers[b];
    const int32_t c2 = (int32_t)o.c2;
    const int32_t c3 = (int32_t)o.c3;
    const int32_t c4 = (int32_t)o.c4;
    const int32_t c5 = (int32_t)o.c5;
    const bool o4_zero = (c2 == 0 && c3 == 0 && c4 == 0 && c5 == 0);

    if (tg4 > 0u) {
        const uint4* pg4 = reinterpret_cast<const uint4*>(d_pg);
        for (size_t idx = (size_t)threadIdx.x; idx < (size_t)n_pg; idx += (size_t)blockDim.x) {
            uint4 v0 = pg4[(size_t)2 * idx];
            uint4 v1 = pg4[(size_t)2 * idx + 1];
            uint32_t ell = v0.x;
            if (ell < 2u) continue;
            uint32_t magic = v0.y;
            uint32_t lw = v0.z;
            uint32_t st1 = v0.w;
            if (st1 >= ell) st1 %= ell;
            int64_t num = (int64_t)H0 + (int64_t)c2 * (int64_t)v1.x + (int64_t)c3 * (int64_t)v1.y
                        + (int64_t)c4 * (int64_t)v1.z + (int64_t)c5 * (int64_t)v1.w
                        - (int64_t)H1 * (int64_t)st1 + (int64_t)pad * (int64_t)ell;
            uint32_t r0;
            if (num >= 0 && num < (1LL << 32)) {
                r0 = barrett_mod((uint32_t)num, ell, magic);
            } else {
                int64_t rem = num % (int64_t)ell;
                if (rem < 0) rem += (int64_t)ell;
                r0 = (uint32_t)rem;
            }
            if (ell >= (uint32_t)L0) {
                for (int i1 = 0, off = 0; i1 < L1; ++i1, off += L0) {
                    if (r0 < (uint32_t)L0) atomicAdd(&s[off + r0], lw);
                    r0 = (r0 >= ell - st1) ? (r0 - (ell - st1)) : (r0 + st1);
                }
            } else {
                for (int i1 = 0, off = 0; i1 < L1; ++i1, off += L0) {
                    for (uint32_t pos = r0; pos < (uint32_t)L0; pos += ell) {
                        atomicAdd(&s[off + pos], lw);
                    }
                    r0 = (r0 >= ell - st1) ? (r0 - (ell - st1)) : (r0 + st1);
                }
            }
        }
    }

    if (tf4 > 0u) {
        const uint4* pf4 = reinterpret_cast<const uint4*>(d_pf);
        for (size_t idx = (size_t)threadIdx.x; idx < (size_t)n_pf; idx += (size_t)blockDim.x) {
            uint4 v0 = pf4[(size_t)2 * idx];
            uint4 v1 = pf4[(size_t)2 * idx + 1];
            uint32_t ell = v0.x;
            if (ell < 2u) continue;
            uint32_t magic = v0.y;
            uint32_t lw = v0.z; // pre-shifted << 16
            uint32_t st1 = v0.w;
            if (st1 >= ell) st1 %= ell;
            int64_t num = (int64_t)H0 + (int64_t)c2 * (int64_t)v1.x + (int64_t)c3 * (int64_t)v1.y
                        + (int64_t)c4 * (int64_t)v1.z + (int64_t)c5 * (int64_t)v1.w
                        - (int64_t)H1 * (int64_t)st1 + (int64_t)pad * (int64_t)ell;
            uint32_t r0;
            if (num >= 0 && num < (1LL << 32)) {
                r0 = barrett_mod((uint32_t)num, ell, magic);
            } else {
                int64_t rem = num % (int64_t)ell;
                if (rem < 0) rem += (int64_t)ell;
                r0 = (uint32_t)rem;
            }
            if (ell >= (uint32_t)L0) {
                for (int i1 = 0, off = 0; i1 < L1; ++i1, off += L0) {
                    if (r0 < (uint32_t)L0) atomicAdd(&s[off + r0], lw);
                    r0 = (r0 >= ell - st1) ? (r0 - (ell - st1)) : (r0 + st1);
                }
            } else {
                for (int i1 = 0, off = 0; i1 < L1; ++i1, off += L0) {
                    for (uint32_t pos = r0; pos < (uint32_t)L0; pos += ell) {
                        atomicAdd(&s[off + pos], lw);
                    }
                    r0 = (r0 >= ell - st1) ? (r0 - (ell - st1)) : (r0 + st1);
                }
            }
        }
    }

    __syncthreads();

    for (int idx = (int)threadIdx.x; idx < slice; idx += (int)blockDim.x) {
        uint32_t val = s[idx];
        uint32_t sg = val & 0xFFFFu;
        uint32_t sf = val >> 16;
        if (sg >= tg4 && sf >= tf4) {
            int i1 = idx / L0;
            int pos = idx - i1 * L0;
            if (o4_zero && (i1 < H1 || (i1 == H1 && pos <= H0))) continue;
            uint32_t slot = atomicAdd(d_cnt, 1u);
            if (slot < max_out) {
                Surv6DGPU sv;
                sv.c0 = (int16_t)(pos - H0);
                sv.c1 = (int16_t)(i1 - H1);
                sv.c2 = o.c2;
                sv.c3 = o.c3;
                sv.c4 = o.c4;
                sv.c5 = o.c5;
                sv.sg = (uint16_t)sg;
                sv.sf = (uint16_t)sf;
                d_out[slot] = sv;
            }
        }
    }
}

struct CudaBufs {
    std::mutex mu;
    int dev = -1;
    ProjIdealGPU* d_pg = nullptr;
    size_t cap_pg = 0;
    ProjIdealGPU* d_pf = nullptr;
    size_t cap_pf = 0;
    Outer4GPU* d_outers = nullptr;
    size_t cap_outers = 0;
    Surv6DGPU* d_out = nullptr;
    size_t cap_out = 0;
    uint32_t* d_cnt = nullptr;

    // Intentionally omit cudaFree from static destructor: CUDA runtime teardown order
    // during process exit is unspecified and freeing there can crash or report errors.
    ~CudaBufs() = default;

    bool sync_device() {
        int cur_dev = 0;
        if (cudaGetDevice(&cur_dev) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        if (dev == cur_dev) return true;
        if (dev >= 0) {
            if (cudaSetDevice(dev) == cudaSuccess) {
                if (d_pg) cudaFree(d_pg);
                if (d_pf) cudaFree(d_pf);
                if (d_outers) cudaFree(d_outers);
                if (d_out) cudaFree(d_out);
                if (d_cnt) cudaFree(d_cnt);
                (void)cudaGetLastError();
            } else {
                (void)cudaGetLastError();
            }
            if (cudaSetDevice(cur_dev) != cudaSuccess) {
                (void)cudaGetLastError();
                d_pg = nullptr; cap_pg = 0;
                d_pf = nullptr; cap_pf = 0;
                d_outers = nullptr; cap_outers = 0;
                d_out = nullptr; cap_out = 0;
                d_cnt = nullptr;
                dev = -1;
                return false;
            }
        }
        d_pg = nullptr; cap_pg = 0;
        d_pf = nullptr; cap_pf = 0;
        d_outers = nullptr; cap_outers = 0;
        d_out = nullptr; cap_out = 0;
        d_cnt = nullptr;
        dev = cur_dev;
        return true;
    }
};

static CudaBufs g_bufs;

template <typename T>
static bool ensure_dev(T*& ptr, size_t& cap, size_t need) {
    if (need <= cap && ptr != nullptr) return true;
    const size_t max_elems = std::numeric_limits<size_t>::max() / sizeof(T);
    if (need > max_elems) return false;
    const size_t old_cap = cap;
    if (ptr) { cudaFree(ptr); (void)cudaGetLastError(); ptr = nullptr; cap = 0; }
    const size_t grown = (old_cap <= (max_elems - std::min<size_t>(1024, max_elems)) / 2) ? (old_cap * 2 + 1024) : need;
    const size_t alloc_n = std::max(need, grown);
    if (cudaMalloc(&ptr, alloc_n * sizeof(T)) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    cap = alloc_n;
    return true;
}

static bool validate_sieve_dims(int n_pg, int n_pf, int n_outers, int H0, int H1, int pad, int max_out, size_t& shmem_out) {
    if (n_pg < 0 || n_pf < 0 || n_outers < 0 || H0 < 0 || H1 < 0 || pad < 0 || max_out < 0) return false;
    if (H0 > 6144 || H1 > 6144 || pad > 65536) return false;
    const size_t L0 = (size_t)2 * (size_t)H0 + 1;
    const size_t L1 = (size_t)2 * (size_t)H1 + 1;
    if (L0 > (48 * 1024 / sizeof(uint32_t)) / L1) return false;
    shmem_out = L0 * L1 * sizeof(uint32_t);
    return shmem_out <= 48 * 1024;
}

} // namespace

extern "C" int mnt6_cuda_available() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    return n > 0 ? 1 : 0;
}

extern "C" int mnt6_cuda_stage5b_sieve(
    const ProjIdealGPU* pg, int n_pg,
    const ProjIdealGPU* pf, int n_pf,
    const Outer4GPU* outers, int n_outers,
    int H0, int H1, int pad,
    uint32_t tg4, uint32_t tf4,
    Surv6DGPU* out_survs, int max_out,
    uint32_t* out_total_raw)
{
    if (out_total_raw) *out_total_raw = 0;
    if (n_outers < 0 || max_out < 0) return -3;
    if (n_outers == 0 || max_out == 0) return 0;
    size_t shmem = 0;
    if (!validate_sieve_dims(n_pg, n_pf, n_outers, H0, H1, pad, max_out, shmem)) return -3;
    if (!outers || !out_survs || (n_pg > 0 && !pg) || (n_pf > 0 && !pf)) return -3;
    const int L0 = 2 * H0 + 1;
    const int L1 = 2 * H1 + 1;

    std::lock_guard<std::mutex> lk(g_bufs.mu);
    if (!g_bufs.sync_device()) return -1;

    if (!g_bufs.d_cnt) {
        if (cudaMalloc(&g_bufs.d_cnt, sizeof(uint32_t)) != cudaSuccess) {
            (void)cudaGetLastError();
            return -1;
        }
    }
    if (n_pg > 0 && !ensure_dev(g_bufs.d_pg, g_bufs.cap_pg, (size_t)n_pg)) return -1;
    if (n_pf > 0 && !ensure_dev(g_bufs.d_pf, g_bufs.cap_pf, (size_t)n_pf)) return -1;
    if (!ensure_dev(g_bufs.d_outers, g_bufs.cap_outers, (size_t)n_outers)) return -1;
    if (!ensure_dev(g_bufs.d_out, g_bufs.cap_out, (size_t)max_out)) return -1;

    if (n_pg > 0 && cudaMemcpy(g_bufs.d_pg, pg, (size_t)n_pg * sizeof(ProjIdealGPU), cudaMemcpyHostToDevice) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    if (n_pf > 0 && cudaMemcpy(g_bufs.d_pf, pf, (size_t)n_pf * sizeof(ProjIdealGPU), cudaMemcpyHostToDevice) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    if (cudaMemcpy(g_bufs.d_outers, outers, (size_t)n_outers * sizeof(Outer4GPU), cudaMemcpyHostToDevice) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    if (cudaMemset(g_bufs.d_cnt, 0, sizeof(uint32_t)) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }

    stage5b_sieve_kernel<<<(uint32_t)n_outers, 256, shmem>>>(
        g_bufs.d_pg, n_pg,
        g_bufs.d_pf, n_pf,
        g_bufs.d_outers, n_outers,
        H0, H1, L0, L1, pad,
        tg4, tf4,
        g_bufs.d_out, (uint32_t)max_out,
        g_bufs.d_cnt);

    if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }

    uint32_t raw_n = 0;
    if (cudaMemcpy(&raw_n, g_bufs.d_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    if (out_total_raw) *out_total_raw = raw_n;

    int copy_n = (int)std::min<uint32_t>(raw_n, (uint32_t)max_out);
    if (copy_n > 0) {
        if (cudaMemcpy(out_survs, g_bufs.d_out, (size_t)copy_n * sizeof(Surv6DGPU), cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void)cudaGetLastError();
            return -1;
        }
    }
    return copy_n;
}


extern "C" int mnt6_cuda_stage5b_sieve_and_filter(
    const ProjIdealGPU* pg, int n_pg,
    const ProjIdealGPU* pf, int n_pf,
    const Outer4GPU* outers, int n_outers,
    int H0, int H1, int pad,
    uint32_t tg4, uint32_t tf4,
    const int64_t basis[36],
    uint64_t q_lo, uint64_t q_hi, int q_side,
    int max_p_g_bits, int max_p_f_bits,
    Surv6DGPU* out_survs, int max_out,
    uint32_t* out_total_raw,
    uint32_t* out_n_nf_pass,
    uint32_t* out_n_ng_pass)
{
    if (out_total_raw) *out_total_raw = 0;
    if (out_n_nf_pass) *out_n_nf_pass = 0;
    if (out_n_ng_pass) *out_n_ng_pass = 0;
    if (n_outers < 0 || max_out < 0) return -3;
    if (n_outers == 0 || max_out == 0) return 0;
    size_t shmem = 0;
    if (!validate_sieve_dims(n_pg, n_pf, n_outers, H0, H1, pad, max_out, shmem)) return -3;
    if (q_side != 0 && q_side != 1) return -3;
    if (max_p_g_bits < 0 || max_p_f_bits < 0 || max_p_g_bits > 1000 || max_p_f_bits > 1000) return -3;
    if (!outers || !basis || !out_survs || (n_pg > 0 && !pg) || (n_pf > 0 && !pf)) return -3;
    const int L0 = 2 * H0 + 1;
    const int L1 = 2 * H1 + 1;

    std::lock_guard<std::mutex> lk(g_bufs.mu);
    if (!g_bufs.sync_device()) return -1;

    constexpr uint32_t MAX_RAW_GPU = 2000000U;
    if (!g_bufs.d_cnt) {
        if (cudaMalloc(&g_bufs.d_cnt, sizeof(uint32_t)) != cudaSuccess) {
            (void)cudaGetLastError();
            return -1;
        }
    }
    if (n_pg > 0 && !ensure_dev(g_bufs.d_pg, g_bufs.cap_pg, (size_t)n_pg)) return -1;
    if (n_pf > 0 && !ensure_dev(g_bufs.d_pf, g_bufs.cap_pf, (size_t)n_pf)) return -1;
    if (!ensure_dev(g_bufs.d_outers, g_bufs.cap_outers, (size_t)n_outers)) return -1;
    if (!ensure_dev(g_bufs.d_out, g_bufs.cap_out, (size_t)MAX_RAW_GPU)) return -1;

    if (n_pg > 0 && cudaMemcpy(g_bufs.d_pg, pg, (size_t)n_pg * sizeof(ProjIdealGPU), cudaMemcpyHostToDevice) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    if (n_pf > 0 && cudaMemcpy(g_bufs.d_pf, pf, (size_t)n_pf * sizeof(ProjIdealGPU), cudaMemcpyHostToDevice) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    if (cudaMemcpy(g_bufs.d_outers, outers, (size_t)n_outers * sizeof(Outer4GPU), cudaMemcpyHostToDevice) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    if (cudaMemset(g_bufs.d_cnt, 0, sizeof(uint32_t)) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }

    stage5b_sieve_kernel<<<(uint32_t)n_outers, 256, shmem>>>(
        g_bufs.d_pg, n_pg,
        g_bufs.d_pf, n_pf,
        g_bufs.d_outers, n_outers,
        H0, H1, L0, L1, pad,
        tg4, tf4,
        g_bufs.d_out, MAX_RAW_GPU,
        g_bufs.d_cnt);

    if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }

    uint32_t raw_n = 0;
    if (cudaMemcpy(&raw_n, g_bufs.d_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    if (out_total_raw) *out_total_raw = raw_n;
    if (raw_n > MAX_RAW_GPU && std::getenv("MNT6_DEBUG")) {
        std::fprintf(stderr, "[5b GPU-S1] raw_surv=%u exceeded MAX_RAW_GPU=%u (truncated)\n", raw_n, MAX_RAW_GPU);
    }
    uint32_t n_run = std::min<uint32_t>(raw_n, MAX_RAW_GPU);
    if (n_run == 0) return 0;

    return mnt6_cuda_stage2_filter_device(
        g_bufs.d_out, n_run,
        basis, q_lo, q_hi, q_side,
        max_p_g_bits, max_p_f_bits,
        out_survs, max_out,
        out_n_nf_pass, out_n_ng_pass);
}
