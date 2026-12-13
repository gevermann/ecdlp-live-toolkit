// Clean-room MIT CUDA 6D plain-box line-sieve for MNT6-124 SexTNFS (K_{3,7} + Phi_8, tau=1).
// Each threadblock owns one (a2, b0, b1, b2) slice and sweeps a1 in [-Ha, Ha) while line-sieving
// a0 in [-Ha, Ha) in on-chip shared memory.
//
// Build: make -C solvers/mnt6_124 USE_CUDA=1 SM=120
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <vector>

#include "sieve6d_common.h"

struct Cand6D {
    i32 a0, a1, a2, b0, b1, b2;
    u32 score;
};

struct Sieve6DParams {
    int Ha;
    int La;        // 2 * Ha
    u32 n_ig;
    u32 n_if;
    u32 thresh_g;
    u32 thresh_f;
    u32 max_out;
    u32 n_b;       // number of (b0, b1, b2) tuples
};

__device__ __forceinline__ u32 mod_i64_u32(i64 v, u32 m) {
    i64 r = v % (i64)m;
    return (u32)(r < 0 ? r + (i64)m : r);
}

__global__ void sieve6d_plain_kernel(
    const Ideal6D *__restrict__ ig,
    const Ideal6D *__restrict__ if_,
    const SliceB  *__restrict__ bs,
    Sieve6DParams P,
    Cand6D *__restrict__ out,
    u32 *__restrict__ out_cnt
) {
    u32 bid = blockIdx.x;
    u32 n_a2 = (u32)P.Ha; // a2 in [0, Ha) eliminates (-a, b) C2 duplicates (2x faster!)
    u32 b_idx = bid / n_a2;
    if (b_idx >= P.n_b) return;
    int a2 = (int)(bid % n_a2);
    int b0 = bs[b_idx].b0;
    int b1 = bs[b_idx].b1;
    int b2 = bs[b_idx].b2;

    int tid = (int)threadIdx.x;
    constexpr int MAX_G = SIEVE6D_MAX_G;
    constexpr int MAX_F = SIEVE6D_MAX_F;
    u16 g_ell[MAX_G], g_step[MAX_G], g_rem[MAX_G];
    u8  g_lw[MAX_G];
    int ng = 0;
    for (int k = tid; k < (int)P.n_ig && ng < MAX_G; k += 256) {
        u32 ell = ig[k].ell;
        u32 wl  = ig[k].wl;
        u32 w2  = ig[k].w2;
        u32 rl  = ig[k].rl;
        i64 bv  = (i64)b0 + (i64)b1 * wl + (i64)b2 * w2;
        u32 br  = (u32)(((u64)mod_i64_u32(bv, ell) * (u64)rl) % ell);
        i64 base_v = -(i64)P.Ha * wl + (i64)a2 * w2 + (i64)br;
        u32 base = mod_i64_u32(base_v, ell);
        u32 rem = mod_i64_u32((i64)P.Ha - (i64)base, ell);
        g_ell[ng]  = (u16)ell;
        g_step[ng] = (u16)(wl == 0u ? 0u : (ell - wl));
        g_rem[ng]  = (u16)rem;
        g_lw[ng]   = (u8)ig[k].logw;
        ng++;
    }

    u16 f_ell[MAX_F], f_step[MAX_F], f_rem[MAX_F];
    u8  f_lw[MAX_F];
    int nf = 0;
    if (P.thresh_f > 0u) {
        for (int k = tid; k < (int)P.n_if && nf < MAX_F; k += 256) {
            u32 ell = if_[k].ell;
            u32 wl  = if_[k].wl;
            u32 w2  = if_[k].w2;
            u32 rl  = if_[k].rl;
            i64 bv  = (i64)b0 + (i64)b1 * wl + (i64)b2 * w2;
            u32 br  = (u32)(((u64)mod_i64_u32(bv, ell) * (u64)rl) % ell);
            i64 base_v = -(i64)P.Ha * wl + (i64)a2 * w2 + (i64)br;
            u32 base = mod_i64_u32(base_v, ell);
            u32 rem = mod_i64_u32((i64)P.Ha - (i64)base, ell);
            f_ell[nf]  = (u16)ell;
            f_step[nf] = (u16)(wl == 0u ? 0u : (ell - wl));
            f_rem[nf]  = (u16)rem;
            f_lw[nf]   = (u8)if_[k].logw;
            nf++;
        }
    }

    __shared__ u32 sg[512];
    __shared__ u32 sf[512];

    int La = P.La;
    for (int a1 = -P.Ha; a1 < P.Ha; a1++) {
        for (int j = tid; j < La; j += 256) {
            sg[j] = 0u;
            if (P.thresh_f > 0u) sf[j] = 0u;
        }
        __syncthreads();

        for (int i = 0; i < ng; i++) {
            u32 r = g_rem[i], e = g_ell[i], lw = g_lw[i];
            for (u32 pos = r; pos < (u32)La; pos += e) {
                atomicAdd(&sg[pos], lw);
            }
            u32 nr = r + g_step[i];
            if (nr >= e) nr -= e;
            g_rem[i] = (u16)nr;
        }
        if (P.thresh_f > 0u) {
            for (int i = 0; i < nf; i++) {
                u32 r = f_rem[i], e = f_ell[i], lw = f_lw[i];
                for (u32 pos = r; pos < (u32)La; pos += e) {
                    atomicAdd(&sf[pos], lw);
                }
                u32 nr = r + f_step[i];
                if (nr >= e) nr -= e;
                f_rem[i] = (u16)nr;
            }
        }
        __syncthreads();

        for (int j = tid; j < La; j += 256) {
            u32 vg = sg[j];
            if (vg >= P.thresh_g && (P.thresh_f == 0u || sf[j] >= P.thresh_f)) {
                int a0 = j - P.Ha;
                // Canonical half-space for a: a2 > 0, or a2 == 0 and (a1 > 0 || (a1 == 0 && a0 > 0)).
                // Combined with canonical half-space b on the host, this removes {-1} x C_2 duplicates
                // ((-a,b), (a,-b), (-a,-b)). The remaining 3x C_3 (sigma) orbit redundancy is deduplicated
                // canonically in the relation serializer.
                if (a2 == 0 && (a1 < 0 || (a1 == 0 && a0 <= 0))) continue;
                // Skip collinear a = k*b (gives redundant cube norms N(b)^2*(k^2-2x)^3)
                if ((i64)a1 * b2 == (i64)a2 * b1 && (i64)a2 * b0 == (i64)a0 * b2 && (i64)a0 * b1 == (i64)a1 * b0) continue;
                u32 slot = atomicAdd(out_cnt, 1u);
                if (slot < P.max_out) {
                    out[slot] = {a0, a1, a2, b0, b1, b2, vg + (P.thresh_f ? sf[j] : 0u)};
                }
            }
        }
        __syncthreads();
    }
}

namespace {
std::once_flag g_s6_once;
int g_s6_ok = 0;
std::mutex g_s6_mtx;
constexpr u32 RAW6_CAP = 2097152u;
Ideal6D *g_d_ig = nullptr, *g_d_if = nullptr;
SliceB  *g_d_bs = nullptr;
Cand6D  *g_d_out = nullptr, *g_h_out = nullptr;
u32     *g_d_cnt = nullptr;
size_t g_ig_cap = 0, g_if_cap = 0, g_bs_cap = 0;

void init_s6() {
    std::call_once(g_s6_once, []() {
        int ndev = 0;
        if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) return;
        if (cudaMalloc(&g_d_out, RAW6_CAP * sizeof(Cand6D)) != cudaSuccess ||
            cudaMalloc(&g_d_cnt, sizeof(u32)) != cudaSuccess ||
            cudaMallocHost(&g_h_out, RAW6_CAP * sizeof(Cand6D)) != cudaSuccess) {
            (void)cudaGetLastError();
            return;
        }
        g_s6_ok = 1;
    });
}
} // namespace

extern "C" int mnt6_cuda_sieve6d_available() {
    init_s6();
    return g_s6_ok;
}

extern "C" int mnt6_cuda_sieve6d_plain(
    const Ideal6D *ig, int n_ig,
    const Ideal6D *if_, int n_if,
    const SliceB *bs, int n_b,
    int Ha, int thresh_g, int thresh_f,
    int max_out, i32 *out_coords,
    u32 *out_total_raw
) {
    init_s6();
    if (!g_s6_ok || n_ig <= 0 || n_b <= 0) return SIEVE6D_ERR_CUDA;
    if (Ha <= 0 || 2 * Ha > 512) {
        std::fprintf(stderr, "[sieve6d] invalid Ha=%d (must satisfy 1 <= Ha <= 256)\n", Ha);
        return SIEVE6D_ERR_LIMITS;
    }
    if (n_ig > 256 * SIEVE6D_MAX_G || (thresh_f > 0 && n_if > 256 * SIEVE6D_MAX_F)) {
        std::fprintf(stderr,
            "[sieve6d] ideal count exceeds kernel limit: n_ig=%d (max %d), n_if=%d (max %d)\n",
            n_ig, 256 * SIEVE6D_MAX_G, n_if, 256 * SIEVE6D_MAX_F);
        return SIEVE6D_ERR_LIMITS;
    }
    for (int i = 0; i < n_ig; i++) {
        if (ig[i].ell > SIEVE6D_MAX_ELL) {
            std::fprintf(stderr, "[sieve6d] g-ideal ell=%u exceeds u16 limit %u\n", ig[i].ell, SIEVE6D_MAX_ELL);
            return SIEVE6D_ERR_LIMITS;
        }
    }
    if (thresh_f > 0) {
        for (int i = 0; i < n_if; i++) {
            if (if_[i].ell > SIEVE6D_MAX_ELL) {
                std::fprintf(stderr, "[sieve6d] f-ideal ell=%u exceeds u16 limit %u\n", if_[i].ell, SIEVE6D_MAX_ELL);
                return SIEVE6D_ERR_LIMITS;
            }
        }
    }
    std::unique_lock<std::mutex> lk(g_s6_mtx);

    if ((size_t)n_ig > g_ig_cap) {
        if (g_d_ig) cudaFree(g_d_ig);
        g_ig_cap = std::max<size_t>((size_t)n_ig, 4096);
        if (cudaMalloc(&g_d_ig, g_ig_cap * sizeof(Ideal6D)) != cudaSuccess) { g_d_ig = nullptr; g_ig_cap = 0; return SIEVE6D_ERR_CUDA; }
    }
    if (n_if > 0 && (size_t)n_if > g_if_cap) {
        if (g_d_if) cudaFree(g_d_if);
        g_if_cap = std::max<size_t>((size_t)n_if, 2048);
        if (cudaMalloc(&g_d_if, g_if_cap * sizeof(Ideal6D)) != cudaSuccess) { g_d_if = nullptr; g_if_cap = 0; return SIEVE6D_ERR_CUDA; }
    }
    if ((size_t)n_b > g_bs_cap) {
        if (g_d_bs) cudaFree(g_d_bs);
        g_bs_cap = std::max<size_t>((size_t)n_b, 4096);
        if (cudaMalloc(&g_d_bs, g_bs_cap * sizeof(SliceB)) != cudaSuccess) { g_d_bs = nullptr; g_bs_cap = 0; return SIEVE6D_ERR_CUDA; }
    }

    if (cudaMemcpy(g_d_ig, ig, (size_t)n_ig * sizeof(Ideal6D), cudaMemcpyHostToDevice) != cudaSuccess ||
        (n_if > 0 && thresh_f > 0 && cudaMemcpy(g_d_if, if_, (size_t)n_if * sizeof(Ideal6D), cudaMemcpyHostToDevice) != cudaSuccess) ||
        cudaMemcpy(g_d_bs, bs, (size_t)n_b * sizeof(SliceB), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(g_d_cnt, 0, sizeof(u32)) != cudaSuccess) {
        (void)cudaGetLastError();
        return SIEVE6D_ERR_CUDA;
    }

    Sieve6DParams P{};
    P.Ha = Ha;
    P.La = 2 * Ha;
    P.n_ig = (u32)n_ig;
    P.n_if = (u32)n_if;
    P.thresh_g = (u32)std::max(0, thresh_g);
    P.thresh_f = (u32)std::max(0, thresh_f);
    P.max_out = RAW6_CAP;
    P.n_b = (u32)n_b;

    u32 n_blocks = (u32)n_b * (u32)P.Ha;
    sieve6d_plain_kernel<<<n_blocks, 256>>>(g_d_ig, g_d_if, g_d_bs, P, g_d_out, g_d_cnt);
    if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
        (void)cudaGetLastError();
        return SIEVE6D_ERR_CUDA;
    }

    u32 raw_n = 0;
    if (cudaMemcpy(&raw_n, g_d_cnt, sizeof(u32), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void)cudaGetLastError();
        return SIEVE6D_ERR_CUDA;
    }
    if (out_total_raw) *out_total_raw = raw_n;
    if (raw_n > RAW6_CAP) {
        std::fprintf(stderr,
            "[sieve6d] WARNING: raw buffer overflow (%u > %u); excess candidates dropped non-deterministically by atomic race before top-k ranking; raise thresholds\n",
            raw_n, RAW6_CAP);
        raw_n = RAW6_CAP;
    }
    if (raw_n == 0u) return 0;
    if (cudaMemcpy(g_h_out, g_d_out, (size_t)raw_n * sizeof(Cand6D), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void)cudaGetLastError();
        return SIEVE6D_ERR_CUDA;
    }

    std::vector<Cand6D> loc(g_h_out, g_h_out + raw_n);
    lk.unlock();

    int keep = std::min<int>((int)loc.size(), max_out);
    if (keep < (int)loc.size()) {
        std::fprintf(stderr, "[sieve6d] NOTE: truncated %zu raw candidates to top-%d by score\n",
                     loc.size(), keep);
        std::nth_element(loc.begin(), loc.begin() + keep, loc.end(),
                         [](const Cand6D &a, const Cand6D &b) { return a.score > b.score; });
    }
    for (int i = 0; i < keep; i++) {
        out_coords[i*6 + 0] = loc[i].a0;
        out_coords[i*6 + 1] = loc[i].a1;
        out_coords[i*6 + 2] = loc[i].a2;
        out_coords[i*6 + 3] = loc[i].b0;
        out_coords[i*6 + 4] = loc[i].b1;
        out_coords[i*6 + 5] = loc[i].b2;
    }
    return keep;
}
