// Clean-room MIT CUDA 6D special-q lattice line-sieve for MNT6-124 SexTNFS (K_{3,7} + Phi_8, tau=1).
// Base field: K_3 = Q[w]/(w^3 + w^2 - 2w - 1)
// g(Z) = Z^2 - M,  f(Z) = Z^4 - 8*Z^2 + 17,  M_PARAM = 4405882775696979190
//
// Each threadblock (256 threads) owns one canonical half-space Slice4_CUDA (c2, c3, c4, c5),
// sweeps c1 in [c1_start, H1 - 1], and line-sieves c0 in [-H0, H0 - 1] (L0 = 2*H0 <= 512)
// using on-chip shared memory, register-resident ideal strides, and two-stage lazy f-sieving.
//
// Build (via Makefile):
//   make -C solvers/mnt6_124 USE_CUDA=1 SM=120
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <vector>

#include "mnt6_cuda.h"

using u8  = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using i64 = int64_t;

namespace {

constexpr int S6_MAX_G     = 24;       // 256 * 24 = 6144 max g-ideals
constexpr int S6_MAX_F     = 16;       // 256 * 16 = 4096 max f-ideals
constexpr int S6_MAX_L0    = 512;      // max line length (H0 <= 256)
constexpr u32 RAW6_SQ_CAP  = 2097152u; // raw candidate buffer capacity per slot
constexpr int S6_SLOTS     = 4;        // concurrent GPU stream slots

struct Sieve6DSQParams {
    i64 V[36];      // row-major 6x6 reduced special-q lattice V[6][6]
    int H0;
    int H1;
    int L0;         // 2 * H0
    u32 n_pg;       // clamped to <= 256 * S6_MAX_G
    u32 eff_pf;     // clamped to <= 256 * S6_MAX_F (0 if thresh_f == 0)
    u32 thresh_g;
    u32 thresh_f;
    u32 max_out;
    u32 n_slices;
};

struct Cand6DSQ {
    int score;
    int pad;
    i64 ab[6];      // [a0, a1, a2, b0, b1, b2]
};

struct K3f {
    float c0, c1, c2;
};

__device__ __forceinline__ u32 gcd_u32(u32 a, u32 b) {
    while (b != 0u) {
        u32 t = a % b;
        a = b;
        b = t;
    }
    return a;
}

__device__ __forceinline__ K3f k3_mul_f(K3f x, K3f y) {
    // K_3 = Q[w]/(w^3 + w^2 - 2w - 1): w^3 = 1 + 2w - w^2, w^4 = -1 - w + 3w^2
    float t0 = x.c0 * y.c0;
    float t1 = x.c0 * y.c1 + x.c1 * y.c0;
    float t2 = x.c0 * y.c2 + x.c1 * y.c1 + x.c2 * y.c0;
    float t3 = x.c1 * y.c2 + x.c2 * y.c1;
    float t4 = x.c2 * y.c2;
    return {
        t0 + t3 - t4,
        t1 + 2.0f * t3 - t4,
        t2 - t3 + 3.0f * t4
    };
}

__device__ __forceinline__ float k3_norm_abs_f(K3f z) {
    float r10 = z.c2;
    float r11 = z.c0 + 2.0f * z.c2;
    float r12 = z.c1 - z.c2;
    float r20 = r12;
    float r21 = 2.0f * z.c1 - z.c2;
    float r22 = z.c0 - z.c1 + 3.0f * z.c2;
    float m0 = r11 * r22 - r12 * r21;
    float m1 = r10 * r22 - r12 * r20;
    float m2 = r10 * r21 - r11 * r20;
    return fabsf(z.c0 * m0 - z.c1 * m1 + z.c2 * m2);
}

__device__ __forceinline__ float norm_log2_penalty_k3(
    i64 a0, i64 a1, i64 a2,
    i64 b0, i64 b1, i64 b2
) {
    float fa0 = (float)a0, fa1 = (float)a1, fa2 = (float)a2;
    float ma = fmaxf(fabsf(fa0), fmaxf(fabsf(fa1), fabsf(fa2)));
    if (ma < 1.0f) ma = 1.0f;
    int ea = (int)floorf(log2f(ma));
    float sa = exp2f((float)(-ea));
    K3f ah = {fa0 * sa, fa1 * sa, fa2 * sa};
    K3f a2_k = k3_mul_f(ah, ah);

    float fb0 = (float)b0, fb1 = (float)b1, fb2 = (float)b2;
    float mb = fmaxf(fabsf(fb0), fmaxf(fabsf(fb1), fabsf(fb2)));
    if (mb < 1.0f) mb = 1.0f;
    int eb = (int)floorf(log2f(mb));
    float sb = exp2f((float)(-eb));
    K3f bh = {fb0 * sb, fb1 * sb, fb2 * sb};
    K3f b2_k = k3_mul_f(bh, bh);

    // M_PARAM = 4405882775696979190 = 0.955373535... * 2^62
    constexpr float M_MANT = 0.955373535f;
    int eg_a = 2 * ea;
    int eg_b = 2 * eb + 62;
    int eg = max(eg_a, eg_b);
    float sa_g = exp2f((float)(eg_a - eg));
    float sb_g = exp2f((float)(eg_b - eg)) * M_MANT;
    K3f g = {
        a2_k.c0 * sa_g - b2_k.c0 * sb_g,
        a2_k.c1 * sa_g - b2_k.c1 * sb_g,
        a2_k.c2 * sa_g - b2_k.c2 * sb_g
    };
    float ng_m = k3_norm_abs_f(g);
    float lg_ng = (ng_m > 1e-30f) ? fmaxf(0.0f, 3.0f * (float)eg + log2f(ng_m)) : 0.0f;

    // f = a^4 - 8*a^2*b^2 + 17*b^4
    int ef = max(2 * ea, 2 * eb);
    float sa_f = exp2f((float)(2 * ea - ef));
    float sb_f = exp2f((float)(2 * eb - ef));
    K3f u = {a2_k.c0 * sa_f, a2_k.c1 * sa_f, a2_k.c2 * sa_f};
    K3f v = {b2_k.c0 * sb_f, b2_k.c1 * sb_f, b2_k.c2 * sb_f};
    K3f u2 = k3_mul_f(u, u);
    K3f uv = k3_mul_f(u, v);
    K3f v2 = k3_mul_f(v, v);
    K3f f = {
        u2.c0 - 8.0f * uv.c0 + 17.0f * v2.c0,
        u2.c1 - 8.0f * uv.c1 + 17.0f * v2.c1,
        u2.c2 - 8.0f * uv.c2 + 17.0f * v2.c2
    };
    float nf_m = k3_norm_abs_f(f);
    float lg_nf = (nf_m > 1e-30f) ? fmaxf(0.0f, 6.0f * (float)ef + log2f(nf_m)) : 0.0f;

    return lg_ng + lg_nf;
}

__global__ void sieve6d_sq_kernel(
    const ProjIdeal6D_CUDA *__restrict__ pg,
    const ProjIdeal6D_CUDA *__restrict__ pf,
    const Slice4_CUDA *__restrict__ slices,
    Sieve6DSQParams P,
    Cand6DSQ *__restrict__ out_cands,
    u32 *__restrict__ out_cnt
) {
    const u32 bid = blockIdx.x;
    const u32 tid = threadIdx.x;
    if (bid >= P.n_slices) return;

    const Slice4_CUDA sl = slices[bid];
    const int c2 = (int)sl.c2;
    const int c3 = (int)sl.c3;
    const int c4 = (int)sl.c4;
    const int c5 = (int)sl.c5;
    const bool all2345_zero = (c2 == 0 && c3 == 0 && c4 == 0 && c5 == 0);
    const int c1_start = all2345_zero ? 0 : -P.H1;

    i64 base_s[6];
    #pragma unroll
    for (int j = 0; j < 6; j++) {
        base_s[j] = (i64)c2 * P.V[12 + j]
                  + (i64)c3 * P.V[18 + j]
                  + (i64)c4 * P.V[24 + j]
                  + (i64)c5 * P.V[30 + j];
    }

    const u32 g2345 = gcd_u32(
        gcd_u32((u32)(c2 < 0 ? -c2 : c2), (u32)(c3 < 0 ? -c3 : c3)),
        gcd_u32((u32)(c4 < 0 ? -c4 : c4), (u32)(c5 < 0 ? -c5 : c5))
    );

    __shared__ u32 sg[S6_MAX_L0];
    __shared__ u32 sf[S6_MAX_L0];
    __shared__ u32 any_hit;

    u16 ell_g[S6_MAX_G], s1_g[S6_MAX_G], idx_g[S6_MAX_G];
    u8  lg_g[S6_MAX_G];
    u32 ng = 0u;
    for (u32 k = tid; k < P.n_pg && ng < (u32)S6_MAX_G; k += 256u) {
        ProjIdeal6D_CUDA sp = pg[k];
        u32 ell = sp.ell;
        u32 s1 = (sp.s[0] >= ell) ? (sp.s[0] % ell) : sp.s[0];
        i64 r = (i64)s1 * (i64)c1_start
              + (i64)sp.s[1] * (i64)c2
              + (i64)sp.s[2] * (i64)c3
              + (i64)sp.s[3] * (i64)c4
              + (i64)sp.s[4] * (i64)c5
              + (i64)P.H0;
        i64 rem = r % (i64)ell;
        if (rem < 0) rem += (i64)ell;
        ell_g[ng] = (u16)ell;
        s1_g[ng]  = (u16)s1;
        idx_g[ng] = (u16)rem;
        lg_g[ng]  = (u8)sp.lg;
        ng++;
    }

    u16 ell_f[S6_MAX_F], s1_f[S6_MAX_F], idx_f[S6_MAX_F];
    u8  lg_f[S6_MAX_F];
    u32 nf = 0u;
    for (u32 k = tid; k < P.eff_pf && nf < (u32)S6_MAX_F; k += 256u) {
        ProjIdeal6D_CUDA sp = pf[k];
        u32 ell = sp.ell;
        u32 s1 = (sp.s[0] >= ell) ? (sp.s[0] % ell) : sp.s[0];
        i64 r = (i64)s1 * (i64)c1_start
              + (i64)sp.s[1] * (i64)c2
              + (i64)sp.s[2] * (i64)c3
              + (i64)sp.s[3] * (i64)c4
              + (i64)sp.s[4] * (i64)c5
              + (i64)P.H0;
        i64 rem = r % (i64)ell;
        if (rem < 0) rem += (i64)ell;
        ell_f[nf] = (u16)ell;
        s1_f[nf]  = (u16)s1;
        idx_f[nf] = (u16)rem;
        lg_f[nf]  = (u8)sp.lg;
        nf++;
    }

    const u32 L0 = (u32)P.L0;
    for (int c1 = c1_start; c1 < P.H1; c1++) {
        for (u32 pos = tid; pos < L0; pos += 256u) sg[pos] = 0u;
        if (tid == 0u) any_hit = 0u;
        __syncthreads();

        for (u32 m = 0u; m < ng; m++) {
            u32 ell = (u32)ell_g[m];
            u32 idx = (u32)idx_g[m];
            u32 lg  = (u32)lg_g[m];
            for (u32 pos = idx; pos < L0; pos += ell) {
                atomicAdd(&sg[pos], lg);
            }
            u32 nr = idx + (u32)s1_g[m];
            if (nr >= ell) nr -= ell;
            idx_g[m] = (u16)nr;
        }
        __syncthreads();

        for (u32 pos = tid; pos < L0; pos += 256u) {
            if (sg[pos] >= P.thresh_g) any_hit = 1u;
        }
        __syncthreads();

        const bool hit = (any_hit != 0u);
        if (P.eff_pf > 0u) {
            if (hit) {
                for (u32 pos = tid; pos < L0; pos += 256u) sf[pos] = 0u;
                __syncthreads();
                for (u32 m = 0u; m < nf; m++) {
                    u32 ell = (u32)ell_f[m];
                    u32 idx = (u32)idx_f[m];
                    u32 lg  = (u32)lg_f[m];
                    for (u32 pos = idx; pos < L0; pos += ell) {
                        atomicAdd(&sf[pos], lg);
                    }
                    u32 nr = idx + (u32)s1_f[m];
                    if (nr >= ell) nr -= ell;
                    idx_f[m] = (u16)nr;
                }
                __syncthreads();
            } else {
                for (u32 m = 0u; m < nf; m++) {
                    u32 ell = (u32)ell_f[m];
                    u32 nr = (u32)idx_f[m] + (u32)s1_f[m];
                    if (nr >= ell) nr -= ell;
                    idx_f[m] = (u16)nr;
                }
            }
        }

        if (hit) {
            i64 base1[6];
            #pragma unroll
            for (int j = 0; j < 6; j++) base1[j] = base_s[j] + (i64)c1 * P.V[6 + j];
            const u32 g12345 = gcd_u32((u32)(c1 < 0 ? -c1 : c1), g2345);

            for (u32 pos = tid; pos < L0; pos += 256u) {
                u32 gv = sg[pos];
                if (gv < P.thresh_g) continue;
                u32 fv = (P.eff_pf > 0u) ? sf[pos] : 0u;
                if (P.thresh_f > 0u && fv < P.thresh_f) continue;

                int c0 = (int)pos - P.H0;
                if (all2345_zero && c1 == 0 && c0 <= 0) continue;
                if (gcd_u32((u32)(c0 < 0 ? -c0 : c0), g12345) != 1u) continue;

                i64 a0 = base1[0] + (i64)c0 * P.V[0];
                i64 a1 = base1[1] + (i64)c0 * P.V[1];
                i64 a2 = base1[2] + (i64)c0 * P.V[2];
                if (a0 == 0 && a1 == 0 && a2 == 0) continue;

                i64 b0 = base1[3] + (i64)c0 * P.V[3];
                i64 b1 = base1[4] + (i64)c0 * P.V[4];
                i64 b2 = base1[5] + (i64)c0 * P.V[5];
                if (b0 == 0 && b1 == 0 && b2 == 0) continue;

                float pen = norm_log2_penalty_k3(a0, a1, a2, b0, b1, b2);
                int sc = (int)gv + (int)(P.thresh_f ? fv : 0u) - (int)pen;

                u32 slot = atomicAdd(out_cnt, 1u);
                if (slot < P.max_out) {
                    out_cands[slot].score = sc;
                    out_cands[slot].pad   = 0;
                    out_cands[slot].ab[0] = a0;
                    out_cands[slot].ab[1] = a1;
                    out_cands[slot].ab[2] = a2;
                    out_cands[slot].ab[3] = b0;
                    out_cands[slot].ab[4] = b1;
                    out_cands[slot].ab[5] = b2;
                }
            }
        }
        // Barrier ensures all threads finish reading sg/sf/any_hit before next c1 resets them.
        __syncthreads();
    }
}

std::once_flag g_s6sq_once;
int g_s6sq_ok = 0;

struct S6SQSlot {
    std::mutex mtx;
    cudaStream_t stream = nullptr;
    ProjIdeal6D_CUDA *d_pg = nullptr;
    ProjIdeal6D_CUDA *d_pf = nullptr;
    Slice4_CUDA *d_slices = nullptr;
    size_t pg_cap = 0;
    size_t pf_cap = 0;
    size_t slice_cap = 0;
    Cand6DSQ *d_out = nullptr;
    Cand6DSQ *h_out = nullptr;
    u32 *d_cnt = nullptr;
};

S6SQSlot g_s6sq_slots[S6_SLOTS];
std::atomic<u32> g_s6sq_rr{0};

void cleanup_s6sq_slots() {
    for (int i = 0; i < S6_SLOTS; i++) {
        auto &s = g_s6sq_slots[i];
        if (s.d_pg) { cudaFree(s.d_pg); s.d_pg = nullptr; }
        if (s.d_pf) { cudaFree(s.d_pf); s.d_pf = nullptr; }
        if (s.d_slices) { cudaFree(s.d_slices); s.d_slices = nullptr; }
        if (s.d_out) { cudaFree(s.d_out); s.d_out = nullptr; }
        if (s.d_cnt) { cudaFree(s.d_cnt); s.d_cnt = nullptr; }
        if (s.h_out) { cudaFreeHost(s.h_out); s.h_out = nullptr; }
        if (s.stream) { cudaStreamDestroy(s.stream); s.stream = nullptr; }
        s.pg_cap = s.pf_cap = s.slice_cap = 0;
    }
}

void init_cuda_s6sq() {
    std::call_once(g_s6sq_once, []() {
        int ndev = 0;
        if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
            (void)cudaGetLastError();
            g_s6sq_ok = 0;
            return;
        }
        for (int i = 0; i < S6_SLOTS; i++) {
            auto &s = g_s6sq_slots[i];
            if (cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking) != cudaSuccess ||
                cudaMalloc(&s.d_out, RAW6_SQ_CAP * sizeof(Cand6DSQ)) != cudaSuccess ||
                cudaMalloc(&s.d_cnt, sizeof(u32)) != cudaSuccess ||
                cudaMallocHost(&s.h_out, RAW6_SQ_CAP * sizeof(Cand6DSQ)) != cudaSuccess) {
                cleanup_s6sq_slots();
                (void)cudaGetLastError();
                g_s6sq_ok = 0;
                return;
            }
        }
        g_s6sq_ok = 1;
    });
}

} // namespace

extern "C" int mnt6_cuda_sieve6d_sq_available() {
    init_cuda_s6sq();
    return g_s6sq_ok;
}

extern "C" int mnt6_cuda_sieve6d_sq(
    const int64_t V_flat[36],
    const ProjIdeal6D_CUDA *pg, int n_pg,
    const ProjIdeal6D_CUDA *pf, int n_pf,
    const Slice4_CUDA *slices, int n_slices,
    int H0, int H1,
    int thresh_g, int thresh_f,
    int max_out, int64_t *out_ab
) {
    init_cuda_s6sq();
    if (!g_s6sq_ok) return -1;
    if (!V_flat || !pg || n_pg <= 0 || n_pf < 0 || n_slices < 0 || max_out < 0) return -1;
    if (H0 <= 0 || 2 * H0 > S6_MAX_L0 || H1 <= 0) return -1;
    if (n_slices == 0 || max_out == 0) return 0;
    if (!slices || !out_ab) return -1;
    if (thresh_f > 0 && (n_pf == 0 || !pf)) return 0;

    const int eff_pg = std::min(n_pg, 256 * S6_MAX_G);
    const int eff_pf = (thresh_f > 0 && n_pf > 0 && pf) ? std::min(n_pf, 256 * S6_MAX_F) : 0;

    for (int i = 0; i < eff_pg; i++) {
        if (pg[i].ell == 0u || pg[i].ell > 65535u) return -1;
    }
    for (int i = 0; i < eff_pf; i++) {
        if (pf[i].ell == 0u || pf[i].ell > 65535u) return -1;
    }

    u32 start = g_s6sq_rr.fetch_add(1u, std::memory_order_relaxed);
    S6SQSlot *slot = &g_s6sq_slots[start % S6_SLOTS];
    std::unique_lock<std::mutex> lk(slot->mtx, std::try_to_lock);
    if (!lk.owns_lock()) {
        for (int k = 1; k < S6_SLOTS; k++) {
            S6SQSlot *alt = &g_s6sq_slots[(start + (u32)k) % S6_SLOTS];
            std::unique_lock<std::mutex> alt_lk(alt->mtx, std::try_to_lock);
            if (alt_lk.owns_lock()) {
                slot = alt;
                lk = std::move(alt_lk);
                break;
            }
        }
        if (!lk.owns_lock()) lk.lock();
    }

    if ((size_t)eff_pg > slot->pg_cap) {
        if (slot->d_pg) cudaFree(slot->d_pg);
        slot->d_pg = nullptr;
        slot->pg_cap = std::max<size_t>((size_t)eff_pg, 6144);
        if (cudaMalloc(&slot->d_pg, slot->pg_cap * sizeof(ProjIdeal6D_CUDA)) != cudaSuccess) {
            slot->d_pg = nullptr;
            slot->pg_cap = 0;
            (void)cudaGetLastError();
            return -1;
        }
    }
    if (eff_pf > 0 && (size_t)eff_pf > slot->pf_cap) {
        if (slot->d_pf) cudaFree(slot->d_pf);
        slot->d_pf = nullptr;
        slot->pf_cap = std::max<size_t>((size_t)eff_pf, 4096);
        if (cudaMalloc(&slot->d_pf, slot->pf_cap * sizeof(ProjIdeal6D_CUDA)) != cudaSuccess) {
            slot->d_pf = nullptr;
            slot->pf_cap = 0;
            (void)cudaGetLastError();
            return -1;
        }
    }
    if ((size_t)n_slices > slot->slice_cap) {
        if (slot->d_slices) cudaFree(slot->d_slices);
        slot->d_slices = nullptr;
        slot->slice_cap = std::max<size_t>((size_t)n_slices, 4096);
        if (cudaMalloc(&slot->d_slices, slot->slice_cap * sizeof(Slice4_CUDA)) != cudaSuccess) {
            slot->d_slices = nullptr;
            slot->slice_cap = 0;
            (void)cudaGetLastError();
            return -1;
        }
    }

    if (cudaMemcpyAsync(slot->d_pg, pg, (size_t)eff_pg * sizeof(ProjIdeal6D_CUDA), cudaMemcpyHostToDevice, slot->stream) != cudaSuccess ||
        (eff_pf > 0 && cudaMemcpyAsync(slot->d_pf, pf, (size_t)eff_pf * sizeof(ProjIdeal6D_CUDA), cudaMemcpyHostToDevice, slot->stream) != cudaSuccess) ||
        cudaMemcpyAsync(slot->d_slices, slices, (size_t)n_slices * sizeof(Slice4_CUDA), cudaMemcpyHostToDevice, slot->stream) != cudaSuccess ||
        cudaMemsetAsync(slot->d_cnt, 0, sizeof(u32), slot->stream) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }

    Sieve6DSQParams P{};
    for (int i = 0; i < 36; i++) P.V[i] = V_flat[i];
    P.H0 = H0;
    P.H1 = H1;
    P.L0 = 2 * H0;
    P.n_pg = (u32)eff_pg;
    P.eff_pf = (u32)eff_pf;
    P.thresh_g = (u32)std::max(0, thresh_g);
    P.thresh_f = (u32)std::max(0, thresh_f);
    P.max_out = RAW6_SQ_CAP;
    P.n_slices = (u32)n_slices;

    sieve6d_sq_kernel<<<P.n_slices, 256, 0, slot->stream>>>(
        slot->d_pg, slot->d_pf, slot->d_slices, P, slot->d_out, slot->d_cnt
    );
    if (cudaGetLastError() != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }

    u32 raw_n = 0;
    if (cudaMemcpyAsync(&raw_n, slot->d_cnt, sizeof(u32), cudaMemcpyDeviceToHost, slot->stream) != cudaSuccess ||
        cudaStreamSynchronize(slot->stream) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }

    if (raw_n > RAW6_SQ_CAP) {
        std::fprintf(stderr,
            "[sieve6d-sq] WARNING: raw buffer overflow (%u > %u); excess candidates dropped non-deterministically by atomic race before top-k ranking; raise thresholds\n",
            raw_n, RAW6_SQ_CAP);
        raw_n = RAW6_SQ_CAP;
    }
    if (raw_n == 0u) return 0;

    if (cudaMemcpyAsync(slot->h_out, slot->d_out, (size_t)raw_n * sizeof(Cand6DSQ), cudaMemcpyDeviceToHost, slot->stream) != cudaSuccess ||
        cudaStreamSynchronize(slot->stream) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }

    // Copy raw hits out of pinned slot buffer and release the GPU slot immediately
    // so top-k selection runs lock-free across concurrent Stage-5B threads.
    std::vector<Cand6DSQ> loc(slot->h_out, slot->h_out + raw_n);
    lk.unlock();

    auto cmp_score = [](const Cand6DSQ &a, const Cand6DSQ &b) {
        return a.score > b.score;
    };
    int keep = std::min<int>((int)loc.size(), max_out);
    if (keep < (int)loc.size()) {
        std::nth_element(loc.begin(), loc.begin() + keep, loc.end(), cmp_score);
    }
    std::sort(loc.begin(), loc.begin() + keep, cmp_score);

    for (int i = 0; i < keep; i++) {
        for (int j = 0; j < 6; j++) {
            out_ab[i * 6 + j] = loc[i].ab[j];
        }
    }
    return keep;
}
