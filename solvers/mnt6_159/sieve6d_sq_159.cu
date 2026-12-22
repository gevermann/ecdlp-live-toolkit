// Clean-room MIT CUDA 6D special-q lattice line-sieve for MNT6-159 SexTNFS
// (K_{3,7} + PURE Phi_8: g = Z^2 - M, f = Z^4 + 1, M = 2|x| 80-bit).
//
// Ported from solvers/mnt6_124/sieve6d_sq.cu with:
//   - Pure Phi_8 norm penalty (f = a^4 + b^4, drops -8a^2b^2 + 16b^4) & 80-bit M_PARAM
//   - u32 ideal strides (removes mnt6-124's 65,535 ideal prime limit, up to 2^31 - 1)
//   - Shared header mnt6_159_sieve6d.h matching CPU emulation (GPU --fmad may differ by <=1 ULP in pen).
//
// Build: make -C solvers/mnt6_159 gpu SM=120
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <vector>

#include "mnt6_159_sieve6d.h"

namespace {

using namespace mnt6_159;

using u32 = uint32_t;
using i64 = int64_t;

constexpr u32 RAW6_SQ_CAP = 2097152u;
constexpr int S6_SLOTS    = 4;

__global__ void sieve6d_sq_159_kernel(
    const ProjIdeal6D_159* __restrict__ pg,
    const ProjIdeal6D_159* __restrict__ pf,
    const Slice4_159* __restrict__ slices,
    Sieve6D159Params P,
    Cand6D_159* __restrict__ out_cands,
    u32* __restrict__ out_cnt
) {
    const u32 bid = blockIdx.x;
    const u32 tid = threadIdx.x;
    if (bid >= P.n_slices) return;

    const Slice4_159 sl = slices[bid];
    const int c2 = sl.c2, c3 = sl.c3, c4 = sl.c4, c5 = sl.c5;
    const bool all2345_zero = (c2 == 0 && c3 == 0 && c4 == 0 && c5 == 0);
    const int c1_start = all2345_zero ? 0 : -P.H1;

    i64 base_s[6];
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        base_s[j] = static_cast<i64>(c2) * P.V[12 + j]
                  + static_cast<i64>(c3) * P.V[18 + j]
                  + static_cast<i64>(c4) * P.V[24 + j]
                  + static_cast<i64>(c5) * P.V[30 + j];
    }
    const u32 g2345 = gcd_u32(
        gcd_u32(static_cast<u32>(c2 < 0 ? -c2 : c2), static_cast<u32>(c3 < 0 ? -c3 : c3)),
        gcd_u32(static_cast<u32>(c4 < 0 ? -c4 : c4), static_cast<u32>(c5 < 0 ? -c5 : c5))
    );

    __shared__ u32 sg[M159_MAX_L0];
    __shared__ u32 sf[M159_MAX_L0];

    u32 ell_g[M159_MAX_G], s1_g[M159_MAX_G], idx_g[M159_MAX_G], lg_g[M159_MAX_G];
    u32 ng = 0u;
    for (u32 k = tid; k < P.n_pg && ng < static_cast<u32>(M159_MAX_G); k += 256u) {
        const ProjIdeal6D_159 sp = pg[k];
        ell_g[ng] = sp.ell;
        s1_g[ng]  = (sp.s[0] >= sp.ell) ? (sp.s[0] % sp.ell) : sp.s[0];
        idx_g[ng] = ideal_start_pos(sp, c1_start, c2, c3, c4, c5, P.H0);
        lg_g[ng]  = sp.lg;
        ++ng;
    }

    u32 ell_f[M159_MAX_F], s1_f[M159_MAX_F], idx_f[M159_MAX_F], lg_f[M159_MAX_F];
    u32 nf = 0u;
    for (u32 k = tid; k < P.eff_pf && nf < static_cast<u32>(M159_MAX_F); k += 256u) {
        const ProjIdeal6D_159 sp = pf[k];
        ell_f[nf] = sp.ell;
        s1_f[nf]  = (sp.s[0] >= sp.ell) ? (sp.s[0] % sp.ell) : sp.s[0];
        idx_f[nf] = ideal_start_pos(sp, c1_start, c2, c3, c4, c5, P.H0);
        lg_f[nf]  = sp.lg;
        ++nf;
    }

    const u32 L0 = static_cast<u32>(P.L0);
    int c1_last_f = c1_start;
    for (int c1 = c1_start; c1 < P.H1; ++c1) {
        for (u32 pos = tid; pos < L0; pos += 256u) sg[pos] = 0u;
        __syncthreads();

        for (u32 m = 0u; m < ng; ++m) {
            const u32 ell = ell_g[m], idx = idx_g[m], lg = lg_g[m];
            for (u32 pos = idx; pos < L0; pos += ell) atomicAdd(&sg[pos], lg);
            u32 nr = idx + s1_g[m];
            if (nr >= ell) nr -= ell;
            idx_g[m] = nr;
        }
        __syncthreads();

        // Warp/block ballot replaces per-element atomicExch + extra __syncthreads() barrier.
        int local_hit = 0;
        for (u32 pos = tid; pos < L0; pos += 256u) {
            if (sg[pos] >= P.thresh_g) {
                local_hit = 1;
                break;
            }
        }
        const bool hit = (__syncthreads_or(local_hit) != 0);

        // Lazy f-side stepping: skip touching idx_f entirely on non-hitting c1 lines.
        if (P.eff_pf > 0u && hit) {
            for (u32 pos = tid; pos < L0; pos += 256u) sf[pos] = 0u;
            __syncthreads();
            const u32 delta_f = static_cast<u32>(c1) - static_cast<u32>(c1_last_f);
            for (u32 m = 0u; m < nf; ++m) {
                const u32 ell = ell_f[m];
                u32 idx = idx_f[m];
                if (delta_f == 1u) {
                    idx += s1_f[m];
                    if (idx >= ell) idx -= ell;
                } else if (delta_f > 1u) {
                    idx = static_cast<u32>(
                        (static_cast<uint64_t>(idx) +
                         static_cast<uint64_t>(delta_f) * static_cast<uint64_t>(s1_f[m])) %
                        static_cast<uint64_t>(ell));
                }
                const u32 lg = lg_f[m];
                for (u32 pos = idx; pos < L0; pos += ell) atomicAdd(&sf[pos], lg);
                idx_f[m] = idx;
            }
            c1_last_f = c1;
            __syncthreads();
        }

        if (hit) {
            i64 base1[6];
            #pragma unroll
            for (int j = 0; j < 6; ++j) base1[j] = base_s[j] + static_cast<i64>(c1) * P.V[6 + j];
            const u32 g12345 = gcd_u32(static_cast<u32>(c1 < 0 ? -c1 : c1), g2345);

            for (u32 pos = tid; pos < L0; pos += 256u) {
                const u32 gv = sg[pos];
                if (gv < P.thresh_g) continue;
                const u32 fv = (P.eff_pf > 0u) ? sf[pos] : 0u;
                if (P.thresh_f > 0u && fv < P.thresh_f) continue;

                const int c0 = static_cast<int>(pos) - P.H0;
                if (all2345_zero && c1 == 0 && c0 <= 0) continue;
                if (gcd_u32(static_cast<u32>(c0 < 0 ? -c0 : c0), g12345) != 1u) continue;

                const i64 a0 = base1[0] + static_cast<i64>(c0) * P.V[0];
                const i64 a1 = base1[1] + static_cast<i64>(c0) * P.V[1];
                const i64 a2 = base1[2] + static_cast<i64>(c0) * P.V[2];
                if (a0 == 0 && a1 == 0 && a2 == 0) continue;
                const i64 b0 = base1[3] + static_cast<i64>(c0) * P.V[3];
                const i64 b1 = base1[4] + static_cast<i64>(c0) * P.V[4];
                const i64 b2 = base1[5] + static_cast<i64>(c0) * P.V[5];
                if (b0 == 0 && b1 == 0 && b2 == 0) continue;

                const float pen = norm_log2_penalty_k3_phi8(a0, a1, a2, b0, b1, b2);
                const int sc = static_cast<int>(gv) + static_cast<int>(P.thresh_f ? fv : 0u) - static_cast<int>(pen);

                const u32 slot = atomicAdd(out_cnt, 1u);
                if (slot < P.max_out) {
                    out_cands[slot].score = sc;
                    out_cands[slot].pad   = 0;
                    out_cands[slot].ab[0] = a0; out_cands[slot].ab[1] = a1; out_cands[slot].ab[2] = a2;
                    out_cands[slot].ab[3] = b0; out_cands[slot].ab[4] = b1; out_cands[slot].ab[5] = b2;
                }
            }
        }
        __syncthreads();
    }
}

std::once_flag g_once;
int g_ok = 0;

struct Slot159 {
    std::mutex mtx;
    cudaStream_t stream = nullptr;
    ProjIdeal6D_159* d_pg = nullptr;
    ProjIdeal6D_159* d_pf = nullptr;
    Slice4_159* d_slices = nullptr;
    size_t pg_cap = 0, pf_cap = 0, slice_cap = 0;
    Cand6D_159* d_out = nullptr;
    Cand6D_159* h_out = nullptr;
    u32* d_cnt = nullptr;
};

Slot159 g_slots[S6_SLOTS];
std::atomic<u32> g_rr{0};

void cleanup_slots() {
    for (int i = 0; i < S6_SLOTS; ++i) {
        auto& s = g_slots[i];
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

void init_cuda() {
    std::call_once(g_once, []() {
        int ndev = 0;
        if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
            (void)cudaGetLastError();
            g_ok = 0;
            return;
        }
        for (int i = 0; i < S6_SLOTS; ++i) {
            auto& s = g_slots[i];
            if (cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking) != cudaSuccess ||
                cudaMalloc(&s.d_out, RAW6_SQ_CAP * sizeof(Cand6D_159)) != cudaSuccess ||
                cudaMalloc(&s.d_cnt, sizeof(u32)) != cudaSuccess ||
                cudaMallocHost(&s.h_out, RAW6_SQ_CAP * sizeof(Cand6D_159)) != cudaSuccess) {
                cleanup_slots();
                (void)cudaGetLastError();
                g_ok = 0;
                return;
            }
        }
        g_ok = 1;
    });
}

} // namespace

extern "C" int mnt6_159_cuda_sieve6d_sq_available() {
    init_cuda();
    return g_ok;
}

extern "C" int mnt6_159_cuda_sieve6d_sq(
    const int64_t V_flat[36],
    const ProjIdeal6D_159* pg, int n_pg,
    const ProjIdeal6D_159* pf, int n_pf,
    const Slice4_159* slices, int n_slices,
    int H0, int H1,
    int thresh_g, int thresh_f,
    int max_out, int64_t* out_ab
) {
    init_cuda();
    if (!g_ok) return -1;
    if (!V_flat || !pg || n_pg <= 0 || n_pf < 0 || n_slices < 0 || max_out < 0) return -1;
    if (thresh_g < 0 || thresh_f < 0) return -1;
    if (H0 <= 0 || 2 * H0 > M159_MAX_L0 || H1 <= 0) return -1;
    if (n_slices == 0 || max_out == 0) return 0;
    if (!slices || !out_ab) return -1;
    if (thresh_f > 0 && (n_pf == 0 || !pf)) return 0;

    if (n_pg > 256 * M159_MAX_G) {
        std::fprintf(stderr, "[mnt6_159-sieve6d] WARNING: truncating n_pg %d -> %d\n", n_pg, 256 * M159_MAX_G);
    }
    if (thresh_f > 0 && n_pf > 256 * M159_MAX_F) {
        std::fprintf(stderr, "[mnt6_159-sieve6d] WARNING: truncating n_pf %d -> %d\n", n_pf, 256 * M159_MAX_F);
    }
    const int eff_pg = std::min(n_pg, 256 * M159_MAX_G);
    const int eff_pf = (thresh_f > 0 && n_pf > 0 && pf) ? std::min(n_pf, 256 * M159_MAX_F) : 0;
    for (int i = 0; i < eff_pg; ++i) if (pg[i].ell == 0u || pg[i].ell > 0x7fffffffu) return -1;
    for (int i = 0; i < eff_pf; ++i) if (pf[i].ell == 0u || pf[i].ell > 0x7fffffffu) return -1;

    const u32 start = g_rr.fetch_add(1u, std::memory_order_relaxed);
    Slot159* slot = &g_slots[start % S6_SLOTS];
    std::unique_lock<std::mutex> lk(slot->mtx, std::try_to_lock);
    if (!lk.owns_lock()) {
        for (int k = 1; k < S6_SLOTS; ++k) {
            Slot159* alt = &g_slots[(start + static_cast<u32>(k)) % S6_SLOTS];
            std::unique_lock<std::mutex> alt_lk(alt->mtx, std::try_to_lock);
            if (alt_lk.owns_lock()) { slot = alt; lk = std::move(alt_lk); break; }
        }
        if (!lk.owns_lock()) lk.lock();
    }

    auto ensure_cap = [](auto** ptr, size_t& cap, size_t need, size_t min_cap) -> bool {
        if (need <= cap) return true;
        if (*ptr) cudaFree(*ptr);
        *ptr = nullptr;
        cap = std::max(need, min_cap);
        if (cudaMalloc(ptr, cap * sizeof(**ptr)) != cudaSuccess) {
            *ptr = nullptr; cap = 0; (void)cudaGetLastError(); return false;
        }
        return true;
    };
    if (!ensure_cap(&slot->d_pg, slot->pg_cap, static_cast<size_t>(eff_pg), 4096) ||
        (eff_pf > 0 && !ensure_cap(&slot->d_pf, slot->pf_cap, static_cast<size_t>(eff_pf), 3072)) ||
        !ensure_cap(&slot->d_slices, slot->slice_cap, static_cast<size_t>(n_slices), 4096)) {
        return -1;
    }

    if (cudaMemcpyAsync(slot->d_pg, pg, static_cast<size_t>(eff_pg) * sizeof(ProjIdeal6D_159), cudaMemcpyHostToDevice, slot->stream) != cudaSuccess ||
        (eff_pf > 0 && cudaMemcpyAsync(slot->d_pf, pf, static_cast<size_t>(eff_pf) * sizeof(ProjIdeal6D_159), cudaMemcpyHostToDevice, slot->stream) != cudaSuccess) ||
        cudaMemcpyAsync(slot->d_slices, slices, static_cast<size_t>(n_slices) * sizeof(Slice4_159), cudaMemcpyHostToDevice, slot->stream) != cudaSuccess ||
        cudaMemsetAsync(slot->d_cnt, 0, sizeof(u32), slot->stream) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }

    Sieve6D159Params P{};
    for (int i = 0; i < 36; ++i) P.V[i] = V_flat[i];
    P.H0 = H0; P.H1 = H1; P.L0 = 2 * H0;
    P.n_pg = static_cast<u32>(eff_pg);
    P.eff_pf = static_cast<u32>(eff_pf);
    P.thresh_g = static_cast<u32>(std::max(0, thresh_g));
    P.thresh_f = static_cast<u32>(std::max(0, thresh_f));
    P.max_out = RAW6_SQ_CAP;
    P.n_slices = static_cast<u32>(n_slices);

    sieve6d_sq_159_kernel<<<P.n_slices, 256, 0, slot->stream>>>(
        slot->d_pg, slot->d_pf, slot->d_slices, P, slot->d_out, slot->d_cnt
    );
    if (cudaGetLastError() != cudaSuccess) { (void)cudaGetLastError(); return -1; }

    u32 raw_n = 0;
    if (cudaMemcpyAsync(&raw_n, slot->d_cnt, sizeof(u32), cudaMemcpyDeviceToHost, slot->stream) != cudaSuccess ||
        cudaStreamSynchronize(slot->stream) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    if (raw_n > RAW6_SQ_CAP) {
        std::fprintf(stderr, "[mnt6_159-sieve6d] WARNING: raw buffer overflow (%u > %u); raise thresholds\n",
                     raw_n, RAW6_SQ_CAP);
        raw_n = RAW6_SQ_CAP;
    }
    if (raw_n == 0u) return 0;

    if (cudaMemcpyAsync(slot->h_out, slot->d_out, static_cast<size_t>(raw_n) * sizeof(Cand6D_159), cudaMemcpyDeviceToHost, slot->stream) != cudaSuccess ||
        cudaStreamSynchronize(slot->stream) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    std::vector<Cand6D_159> loc(slot->h_out, slot->h_out + raw_n);
    lk.unlock();

    auto cmp_score = [](const Cand6D_159& a, const Cand6D_159& b) { return a.score > b.score; };
    const int keep = std::min<int>(static_cast<int>(loc.size()), max_out);
    if (keep < static_cast<int>(loc.size())) {
        std::nth_element(loc.begin(), loc.begin() + keep, loc.end(), cmp_score);
    }
    std::sort(loc.begin(), loc.begin() + keep, cmp_score);
    for (int i = 0; i < keep; ++i) {
        for (int j = 0; j < 6; ++j) out_ab[i * 6 + j] = loc[i].ab[j];
    }
    return keep;
}
