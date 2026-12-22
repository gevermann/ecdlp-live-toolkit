// Clean-room MIT CUDA unlimited-FB 6D special-Q lattice sieve for MNT6-159 SexTNFS.
// Supports Bg = 1M-16M+ (hundreds of thousands to millions of ideals, zero 4,096 cap!)
// using L2-resident packed-u16 slice slabs + exact 2D Franke-Kleinjung stepping:
//   - GPU FK basis build:  k_fk_reduce_159 (parallel, saves 33% H2D bandwidth)
//   - Small ideals (<=L0): k_fill_small_159 (1 CTA per slice, shared-mem fast path <=32 KB)
//   - Large ideals (>L0):  k_fill_fk_159 (1 thread per ideal, looping batch slices in registers)
//   - Active-slice gate:   k_mark_active_slices_159 skips f-side fill on empty slices
//   - Candidate scan:      k_scan_slab_159 (1 CTA per slice, coalesced u32 loads)
//
// Build: make -C solvers/mnt6_159 gpu SM=120
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>

#include "mnt6_159_bucket6d.h"

namespace {

using namespace mnt6_159;

using u32 = uint32_t;
using i64 = int64_t;

constexpr u32 B6_RAW_CAP   = 2097152u;
constexpr u32 B6_BATCH_MAX = 256u;  // fills all 170 RTX 5090 SMs on small/scan kernels
constexpr u32 B6_TARGET_U32 = 4u * 1024u * 1024u; // 16 MB max per side (32 MB total, <96 MB L2)
constexpr u32 B6_SMEM_U32  = 8192u; // 32 KB shared-mem fast path for k_fill_small_159

__global__ void k_fk_reduce_159(
    const ProjIdeal6D_159* __restrict__ ideals,
    u32 n_ideals,
    u32 L0,
    FKBasis2D* __restrict__ bases,
    u32* __restrict__ err_flag
) {
    const u32 k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_ideals) return;
    FKBasis2D b{};
    if (!fk_reduce_2d(ideals[k].ell, ideals[k].s[0], L0, b)) {
        atomicOr(err_flag, 1u);
        return;
    }
    bases[k] = b;
}

__global__ void k_fill_small_159(
    const ProjIdeal6D_159* __restrict__ ideals,
    u32 n_ideals,
    const Slice4_159* __restrict__ slices,
    const uint8_t* __restrict__ active_mask, // optional (nullptr => all active)
    u32 n_batch,
    int H0, int H1, u32 L0, u32 slice_u32,
    u32* __restrict__ slab_u32
) {
    const u32 b = blockIdx.x;
    if (b >= n_batch) return;
    if (active_mask && !active_mask[b]) return;

    const Slice4_159 sl = slices[b];
    bool all2345_zero = false;
    int c1_start = 0;
    u32 L1_eff = 0u;
    slice_c1_bounds(sl, H1, all2345_zero, c1_start, L1_eff);
    u32* gbuf = slab_u32 + static_cast<size_t>(b) * slice_u32;

    const bool use_smem = (slice_u32 <= B6_SMEM_U32);
    __shared__ u32 smem[B6_SMEM_U32];
    if (use_smem) {
        for (u32 i = threadIdx.x; i < slice_u32; i += blockDim.x) smem[i] = 0u;
        __syncthreads();
    }
    u32* buf = use_smem ? smem : gbuf;

    for (u32 k = threadIdx.x; k < n_ideals; k += blockDim.x) {
        const ProjIdeal6D_159 sp = ideals[k];
        const u32 ell = sp.ell;
        const u32 lg = sp.lg;
        const u32 s0 = (sp.s[0] >= ell) ? (sp.s[0] % ell) : sp.s[0];
        u32 idx = ideal_start_pos(sp, c1_start, sl.c2, sl.c3, sl.c4, sl.c5, H0);
        for (u32 y = 0u; y < L1_eff; ++y) {
            const u32 row = y * L0;
            for (u32 x = idx; x < L0; x += ell) add_packed_u16_hit(buf, row + x, lg);
            u32 nr = idx + s0;
            if (nr >= ell) nr -= ell;
            idx = nr;
        }
    }
    if (use_smem) {
        __syncthreads();
        for (u32 i = threadIdx.x; i < slice_u32; i += blockDim.x) {
            const u32 v = smem[i];
            if (v != 0u) atomicAdd(&gbuf[i], v);
        }
    }
}

__global__ void k_fill_fk_159(
    const ProjIdeal6D_159* __restrict__ ideals,
    const FKBasis2D* __restrict__ bases,
    u32 n_ideals,
    const Slice4_159* __restrict__ slices,
    const uint8_t* __restrict__ active_mask, // optional (nullptr => all active)
    u32 n_batch,
    int H0, int H1, u32 L0, u32 slice_u32,
    u32* __restrict__ slab_u32
) {
    __shared__ Slice4_159 s_sl[B6_BATCH_MAX];
    __shared__ int s_c1s[B6_BATCH_MAX];
    __shared__ u32 s_l1e[B6_BATCH_MAX];
    __shared__ uint8_t s_act[B6_BATCH_MAX];
    for (u32 i = threadIdx.x; i < n_batch; i += blockDim.x) {
        const Slice4_159 sl = slices[i];
        bool all0 = false;
        int c1s = 0;
        u32 l1e = 0u;
        slice_c1_bounds(sl, H1, all0, c1s, l1e);
        s_sl[i] = sl;
        s_c1s[i] = c1s;
        s_l1e[i] = l1e;
        s_act[i] = active_mask ? active_mask[i] : 1u;
    }
    __syncthreads();

    const u32 k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_ideals) return;

    const ProjIdeal6D_159 sp = ideals[k];
    const FKBasis2D basis = bases[k];
    const u32 ell = sp.ell;
    const u32 lg = sp.lg;
    const u32 s0 = (sp.s[0] >= ell) ? (sp.s[0] % ell) : sp.s[0];
    const i64 ell_i = static_cast<i64>(ell);

    for (u32 b = 0u; b < n_batch; ++b) {
        if (!s_act[b]) continue;
        const Slice4_159 sl = s_sl[b];
        const int c1_start = s_c1s[b];
        const u32 L1_eff = s_l1e[b];
        const u32 R = ideal_start_pos(sp, c1_start, sl.c2, sl.c3, sl.c4, sl.c5, H0);
        u32* buf = slab_u32 + static_cast<size_t>(b) * slice_u32;

        if (s0 == 0u) {
            if (R < L0) {
                for (u32 y = 0u; y < L1_eff; ++y) add_packed_u16_hit(buf, y * L0 + R, lg);
            }
            continue;
        }
        const uint64_t y0 = first_hit_mod_u32(ell, s0, R, L0);
        if (y0 >= static_cast<uint64_t>(L1_eff)) continue;

        i64 x = static_cast<i64>((static_cast<uint64_t>(R) + static_cast<uint64_t>(s0) * y0) % static_cast<uint64_t>(ell_i));
        uint64_t y = y0;
        while (y < static_cast<uint64_t>(L1_eff)) {
            add_packed_u16_hit(buf, static_cast<u32>(y) * L0 + static_cast<u32>(x), lg);
            if (x + basis.a0 >= 0) {
                x += basis.a0;
                y += basis.a1;
            } else if (x + basis.b0 < static_cast<i64>(L0)) {
                x += basis.b0;
                y += basis.b1;
            } else {
                x += static_cast<i64>(basis.a0) + static_cast<i64>(basis.b0);
                y += static_cast<uint64_t>(basis.a1) + static_cast<uint64_t>(basis.b1);
            }
        }
    }
}

__global__ void k_mark_active_slices_159(
    const u32* __restrict__ sg_slab,
    const Slice4_159* __restrict__ slices,
    u32 n_batch, int H1, u32 L0, u32 slice_u32, u32 thresh_g,
    uint8_t* __restrict__ active_mask
) {
    const u32 b = blockIdx.x;
    if (b >= n_batch) return;
    bool all0 = false;
    int c1s = 0;
    u32 L1_eff = 0u;
    slice_c1_bounds(slices[b], H1, all0, c1s, L1_eff);
    const u32 n_u32 = (L1_eff * L0 + 1u) >> 1;
    const u32* sg = sg_slab + static_cast<size_t>(b) * slice_u32;
    int hit = 0;
    for (u32 i = threadIdx.x; i < n_u32; i += blockDim.x) {
        const u32 w = sg[i];
        if ((w & 0xffffu) >= thresh_g || (w >> 16) >= thresh_g) { hit = 1; break; }
    }
    if (threadIdx.x == 0) active_mask[b] = 0u;
    __syncthreads();
    if (__syncthreads_or(hit) != 0 && threadIdx.x == 0) active_mask[b] = 1u;
}

struct ScanParams {
    i64 V[36];
    int H0;
    int H1;
    u32 L0;
    u32 slice_u32;
    u32 thresh_g;
    u32 thresh_f;
    u32 max_out;
    u32 n_batch;
    int use_f;
};

__global__ void k_scan_slab_159(
    const u32* __restrict__ sg_slab,
    const u32* __restrict__ sf_slab,
    const Slice4_159* __restrict__ slices,
    const uint8_t* __restrict__ active_mask,
    ScanParams P,
    Cand6D_159* __restrict__ out_cands,
    u32* __restrict__ out_cnt
) {
    const u32 b = blockIdx.x;
    if (b >= P.n_batch) return;
    if (active_mask && !active_mask[b]) return;

    const Slice4_159 sl = slices[b];
    bool all2345_zero = false;
    int c1_start = 0;
    u32 L1_eff = 0u;
    slice_c1_bounds(sl, P.H1, all2345_zero, c1_start, L1_eff);

    const u32* sg = sg_slab + static_cast<size_t>(b) * P.slice_u32;
    const u32* sf = P.use_f ? (sf_slab + static_cast<size_t>(b) * P.slice_u32) : nullptr;

    i64 base_s[6];
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        base_s[j] = static_cast<i64>(sl.c2) * P.V[12 + j]
                  + static_cast<i64>(sl.c3) * P.V[18 + j]
                  + static_cast<i64>(sl.c4) * P.V[24 + j]
                  + static_cast<i64>(sl.c5) * P.V[30 + j];
    }
    const u32 g2345 = gcd_u32(
        gcd_u32(static_cast<u32>(sl.c2 < 0 ? -sl.c2 : sl.c2),
                static_cast<u32>(sl.c3 < 0 ? -sl.c3 : sl.c3)),
        gcd_u32(static_cast<u32>(sl.c4 < 0 ? -sl.c4 : sl.c4),
                static_cast<u32>(sl.c5 < 0 ? -sl.c5 : sl.c5))
    );

    const u32 total_pts = L1_eff * P.L0;
    for (u32 pos = threadIdx.x; pos < total_pts; pos += blockDim.x) {
        const u32 gv = read_packed_u16(sg, pos);
        if (gv < P.thresh_g) continue;
        const u32 fv = P.use_f ? read_packed_u16(sf, pos) : 0u;
        if (P.use_f && fv < P.thresh_f) continue;

        const u32 y = pos / P.L0;
        const u32 x = pos - y * P.L0;
        const int c1 = c1_start + static_cast<int>(y);
        const int c0 = static_cast<int>(x) - P.H0;
        if (all2345_zero && c1 == 0 && c0 <= 0) continue;
        const u32 g12345 = gcd_u32(static_cast<u32>(c1 < 0 ? -c1 : c1), g2345);
        if (gcd_u32(static_cast<u32>(c0 < 0 ? -c0 : c0), g12345) != 1u) continue;

        const i64 a0 = base_s[0] + static_cast<i64>(c1) * P.V[6 + 0] + static_cast<i64>(c0) * P.V[0];
        const i64 a1 = base_s[1] + static_cast<i64>(c1) * P.V[6 + 1] + static_cast<i64>(c0) * P.V[1];
        const i64 a2 = base_s[2] + static_cast<i64>(c1) * P.V[6 + 2] + static_cast<i64>(c0) * P.V[2];
        if (a0 == 0 && a1 == 0 && a2 == 0) continue;
        const i64 b0 = base_s[3] + static_cast<i64>(c1) * P.V[6 + 3] + static_cast<i64>(c0) * P.V[3];
        const i64 b1 = base_s[4] + static_cast<i64>(c1) * P.V[6 + 4] + static_cast<i64>(c0) * P.V[4];
        const i64 b2 = base_s[5] + static_cast<i64>(c1) * P.V[6 + 5] + static_cast<i64>(c0) * P.V[5];
        if (b0 == 0 && b1 == 0 && b2 == 0) continue;

        const float pen = norm_log2_penalty_k3_phi8(a0, a1, a2, b0, b1, b2);
        const int sc = static_cast<int>(gv) + static_cast<int>(P.use_f ? fv : 0u) - static_cast<int>(pen);
        const u32 slot = atomicAdd(out_cnt, 1u);
        if (slot < P.max_out) {
            out_cands[slot].score = sc;
            out_cands[slot].pad = 0;
            out_cands[slot].ab[0] = a0; out_cands[slot].ab[1] = a1; out_cands[slot].ab[2] = a2;
            out_cands[slot].ab[3] = b0; out_cands[slot].ab[4] = b1; out_cands[slot].ab[5] = b2;
        }
    }
}

struct BucketCtx {
    std::mutex mtx;
    bool ok = false;
    bool atexit_registered = false;
    cudaStream_t stream = nullptr;
    ProjIdeal6D_159* d_pg_s = nullptr;
    ProjIdeal6D_159* d_pg_fk = nullptr;
    FKBasis2D* d_bg_fk = nullptr;
    ProjIdeal6D_159* d_pf_s = nullptr;
    ProjIdeal6D_159* d_pf_fk = nullptr;
    FKBasis2D* d_bf_fk = nullptr;
    Slice4_159* d_slices = nullptr;
    uint8_t* d_active = nullptr;
    u32* d_sg = nullptr;
    u32* d_sf = nullptr;
    u32* d_fk_err = nullptr;
    Cand6D_159* d_out = nullptr;
    Cand6D_159* h_out = nullptr;
    u32* d_cnt = nullptr;
    // Dedicated capacity field per device buffer!
    size_t cap_pg_s = 0, cap_pg_fk = 0, cap_bg_fk = 0;
    size_t cap_pf_s = 0, cap_pf_fk = 0, cap_bf_fk = 0;
    size_t cap_slices = 0, cap_active = 0;
    size_t cap_sg = 0, cap_sf = 0;
};

BucketCtx g_ctx;

void cleanup_bucket_ctx() {
    auto free_dev = [](auto*& p, size_t& c) { if (p) { cudaFree(p); p = nullptr; } c = 0; };
    free_dev(g_ctx.d_pg_s, g_ctx.cap_pg_s);
    free_dev(g_ctx.d_pg_fk, g_ctx.cap_pg_fk);
    free_dev(g_ctx.d_bg_fk, g_ctx.cap_bg_fk);
    free_dev(g_ctx.d_pf_s, g_ctx.cap_pf_s);
    free_dev(g_ctx.d_pf_fk, g_ctx.cap_pf_fk);
    free_dev(g_ctx.d_bf_fk, g_ctx.cap_bf_fk);
    free_dev(g_ctx.d_slices, g_ctx.cap_slices);
    free_dev(g_ctx.d_active, g_ctx.cap_active);
    free_dev(g_ctx.d_sg, g_ctx.cap_sg);
    free_dev(g_ctx.d_sf, g_ctx.cap_sf);
    if (g_ctx.d_fk_err) { cudaFree(g_ctx.d_fk_err); g_ctx.d_fk_err = nullptr; }
    if (g_ctx.d_out) { cudaFree(g_ctx.d_out); g_ctx.d_out = nullptr; }
    if (g_ctx.d_cnt) { cudaFree(g_ctx.d_cnt); g_ctx.d_cnt = nullptr; }
    if (g_ctx.h_out) { cudaFreeHost(g_ctx.h_out); g_ctx.h_out = nullptr; }
    if (g_ctx.stream) { cudaStreamDestroy(g_ctx.stream); g_ctx.stream = nullptr; }
    g_ctx.ok = false;
}

template <typename T>
bool ensure_dev(T** ptr, size_t& cap, size_t need) {
    if (need == 0) return true;
    if (need <= cap) return true;
    if (*ptr) cudaFree(*ptr);
    *ptr = nullptr;
    cap = need;
    if (cudaMalloc(ptr, cap * sizeof(T)) != cudaSuccess) {
        *ptr = nullptr;
        cap = 0;
        (void)cudaGetLastError();
        return false;
    }
    return true;
}

bool init_ctx_locked() {
    if (g_ctx.ok) return true;
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        (void)cudaGetLastError();
        return false;
    }
    if (cudaStreamCreateWithFlags(&g_ctx.stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaMalloc(&g_ctx.d_out, B6_RAW_CAP * sizeof(Cand6D_159)) != cudaSuccess ||
        cudaMalloc(&g_ctx.d_cnt, sizeof(u32)) != cudaSuccess ||
        cudaMalloc(&g_ctx.d_fk_err, sizeof(u32)) != cudaSuccess ||
        cudaMallocHost(&g_ctx.h_out, B6_RAW_CAP * sizeof(Cand6D_159)) != cudaSuccess) {
        cleanup_bucket_ctx();
        (void)cudaGetLastError();
        return false;
    }
    if (!g_ctx.atexit_registered) {
        std::atexit(cleanup_bucket_ctx);
        g_ctx.atexit_registered = true;
    }
    g_ctx.ok = true;
    return true;
}

} // namespace

extern "C" int mnt6_159_cuda_bucket6d_available() {
    std::lock_guard<std::mutex> lk(g_ctx.mtx);
    return init_ctx_locked() ? 1 : 0;
}

extern "C" int mnt6_159_cuda_bucket6d_sq(
    const int64_t V_flat[36],
    const ProjIdeal6D_159* pg, int n_pg,
    const ProjIdeal6D_159* pf, int n_pf,
    const Slice4_159* slices, int n_slices,
    int H0, int H1,
    int thresh_g, int thresh_f,
    int max_out, int64_t* out_ab
) {
    if (!V_flat || !pg || n_pg <= 0 || n_pf < 0 || n_slices < 0 || max_out < 0) return -1;
    if (thresh_g < 0 || thresh_f < 0) return -1;
    if (H0 <= 0 || H1 <= 0 || H0 > M159_B6_MAX_H0 || H1 > M159_B6_MAX_H1) return -1;
    if (n_slices == 0 || max_out == 0) return 0;
    if (!slices || !out_ab) return -1;
    const bool use_f = (thresh_f > 0);
    if (use_f && (n_pf == 0 || !pf)) return 0;

    const u32 L0 = static_cast<u32>(2 * H0);
    const u32 L1_max = static_cast<u32>(2 * H1);

    // Zero-copy split by ell <= L0; FK bases are built in parallel on GPU below!
    std::vector<ProjIdeal6D_159> pg_s, pg_fk, pf_s, pf_fk;
    std::vector<FKBasis2D> unused_bg, unused_bf;
    if (!prepare_bucket_ideals(pg, static_cast<size_t>(n_pg), L0, pg_s, pg_fk, unused_bg, false)) return -1;
    if (use_f && !prepare_bucket_ideals(pf, static_cast<size_t>(n_pf), L0, pf_s, pf_fk, unused_bf, false)) return -1;

    const u32 slice_pts = L0 * L1_max;
    const u32 slice_u32 = (slice_pts + 1u) >> 1;
    // Adapt batch size so each side's slab fits comfortably in L2 (<= 16 MB per side).
    const u32 batch_cap = std::max(1u, std::min(B6_BATCH_MAX, B6_TARGET_U32 / std::max(1u, slice_u32)));
    const size_t slab_u32 = static_cast<size_t>(batch_cap) * slice_u32;

    std::lock_guard<std::mutex> lk(g_ctx.mtx);
    if (!init_ctx_locked()) return -1;

    if (!ensure_dev(&g_ctx.d_pg_s, g_ctx.cap_pg_s, pg_s.size()) ||
        !ensure_dev(&g_ctx.d_pg_fk, g_ctx.cap_pg_fk, pg_fk.size()) ||
        !ensure_dev(&g_ctx.d_bg_fk, g_ctx.cap_bg_fk, pg_fk.size()) ||
        (use_f && (!ensure_dev(&g_ctx.d_pf_s, g_ctx.cap_pf_s, pf_s.size()) ||
                   !ensure_dev(&g_ctx.d_pf_fk, g_ctx.cap_pf_fk, pf_fk.size()) ||
                   !ensure_dev(&g_ctx.d_bf_fk, g_ctx.cap_bf_fk, pf_fk.size()))) ||
        !ensure_dev(&g_ctx.d_slices, g_ctx.cap_slices, static_cast<size_t>(batch_cap)) ||
        !ensure_dev(&g_ctx.d_active, g_ctx.cap_active, static_cast<size_t>(batch_cap)) ||
        !ensure_dev(&g_ctx.d_sg, g_ctx.cap_sg, slab_u32) ||
        (use_f && !ensure_dev(&g_ctx.d_sf, g_ctx.cap_sf, slab_u32))) {
        return -1;
    }

    auto s = g_ctx.stream;
    auto copy_vec = [&](auto* dst, const auto& vec) -> bool {
        if (vec.empty()) return true;
        return cudaMemcpyAsync(dst, vec.data(), vec.size() * sizeof(vec[0]), cudaMemcpyHostToDevice, s) == cudaSuccess;
    };
    if (!copy_vec(g_ctx.d_pg_s, pg_s) || !copy_vec(g_ctx.d_pg_fk, pg_fk) ||
        (use_f && (!copy_vec(g_ctx.d_pf_s, pf_s) || !copy_vec(g_ctx.d_pf_fk, pf_fk))) ||
        cudaMemsetAsync(g_ctx.d_cnt, 0, sizeof(u32), s) != cudaSuccess ||
        cudaMemsetAsync(g_ctx.d_fk_err, 0, sizeof(u32), s) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }

    // Build all 2D Franke-Kleinjung bases in parallel on GPU (zero CPU loop, 33% less H2D bytes).
    if (!pg_fk.empty()) {
        const u32 grid = (static_cast<u32>(pg_fk.size()) + 255u) / 256u;
        k_fk_reduce_159<<<grid, 256, 0, s>>>(
            g_ctx.d_pg_fk, static_cast<u32>(pg_fk.size()), L0, g_ctx.d_bg_fk, g_ctx.d_fk_err);
    }
    if (use_f && !pf_fk.empty()) {
        const u32 grid = (static_cast<u32>(pf_fk.size()) + 255u) / 256u;
        k_fk_reduce_159<<<grid, 256, 0, s>>>(
            g_ctx.d_pf_fk, static_cast<u32>(pf_fk.size()), L0, g_ctx.d_bf_fk, g_ctx.d_fk_err);
    }
    if (!pg_fk.empty() || (use_f && !pf_fk.empty())) {
        u32 fk_err = 0u;
        if (cudaMemcpyAsync(&fk_err, g_ctx.d_fk_err, sizeof(u32), cudaMemcpyDeviceToHost, s) != cudaSuccess ||
            cudaStreamSynchronize(s) != cudaSuccess || fk_err != 0u) {
            (void)cudaGetLastError();
            return -1;
        }
    }

    ScanParams P{};
    for (int i = 0; i < 36; ++i) P.V[i] = V_flat[i];
    P.H0 = H0; P.H1 = H1; P.L0 = L0;
    P.slice_u32 = slice_u32;
    P.thresh_g = static_cast<u32>(thresh_g);
    P.thresh_f = static_cast<u32>(thresh_f);
    P.max_out = B6_RAW_CAP;
    P.use_f = use_f ? 1 : 0;

    for (u32 off = 0u; off < static_cast<u32>(n_slices); off += batch_cap) {
        const u32 nb = std::min(batch_cap, static_cast<u32>(n_slices) - off);
        const size_t nbytes = static_cast<size_t>(nb) * slice_u32 * sizeof(u32);
        if (cudaMemcpyAsync(g_ctx.d_slices, slices + off, nb * sizeof(Slice4_159), cudaMemcpyHostToDevice, s) != cudaSuccess ||
            cudaMemsetAsync(g_ctx.d_sg, 0, nbytes, s) != cudaSuccess) {
            (void)cudaGetLastError();
            return -1;
        }
        if (!pg_s.empty()) {
            k_fill_small_159<<<nb, 128, 0, s>>>(
                g_ctx.d_pg_s, static_cast<u32>(pg_s.size()), g_ctx.d_slices, nullptr, nb,
                H0, H1, L0, slice_u32, g_ctx.d_sg);
        }
        if (!pg_fk.empty()) {
            const u32 grid = (static_cast<u32>(pg_fk.size()) + 255u) / 256u;
            k_fill_fk_159<<<grid, 256, 0, s>>>(
                g_ctx.d_pg_fk, g_ctx.d_bg_fk, static_cast<u32>(pg_fk.size()), g_ctx.d_slices, nullptr, nb,
                H0, H1, L0, slice_u32, g_ctx.d_sg);
        }
        k_mark_active_slices_159<<<nb, 256, 0, s>>>(
            g_ctx.d_sg, g_ctx.d_slices, nb, H1, L0, slice_u32, P.thresh_g, g_ctx.d_active);
        if (use_f) {
            if (cudaMemsetAsync(g_ctx.d_sf, 0, nbytes, s) != cudaSuccess) {
                (void)cudaGetLastError();
                return -1;
            }
            if (!pf_s.empty()) {
                k_fill_small_159<<<nb, 128, 0, s>>>(
                    g_ctx.d_pf_s, static_cast<u32>(pf_s.size()), g_ctx.d_slices, g_ctx.d_active, nb,
                    H0, H1, L0, slice_u32, g_ctx.d_sf);
            }
            if (!pf_fk.empty()) {
                const u32 grid = (static_cast<u32>(pf_fk.size()) + 255u) / 256u;
                k_fill_fk_159<<<grid, 256, 0, s>>>(
                    g_ctx.d_pf_fk, g_ctx.d_bf_fk, static_cast<u32>(pf_fk.size()), g_ctx.d_slices, g_ctx.d_active, nb,
                    H0, H1, L0, slice_u32, g_ctx.d_sf);
            }
        }
        P.n_batch = nb;
        k_scan_slab_159<<<nb, 256, 0, s>>>(
            g_ctx.d_sg, g_ctx.d_sf, g_ctx.d_slices, g_ctx.d_active, P, g_ctx.d_out, g_ctx.d_cnt);
        if (cudaGetLastError() != cudaSuccess) {
            (void)cudaGetLastError();
            return -1;
        }
    }

    u32 raw_n = 0u;
    if (cudaMemcpyAsync(&raw_n, g_ctx.d_cnt, sizeof(u32), cudaMemcpyDeviceToHost, s) != cudaSuccess ||
        cudaStreamSynchronize(s) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    if (raw_n > B6_RAW_CAP) {
        std::fprintf(stderr, "[mnt6_159-bucket6d] WARNING: raw buffer overflow (%u > %u); raise thresholds\n",
                     raw_n, B6_RAW_CAP);
        raw_n = B6_RAW_CAP;
    }
    if (raw_n == 0u) return 0;

    if (cudaMemcpyAsync(g_ctx.h_out, g_ctx.d_out, static_cast<size_t>(raw_n) * sizeof(Cand6D_159),
                        cudaMemcpyDeviceToHost, s) != cudaSuccess ||
        cudaStreamSynchronize(s) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    std::vector<Cand6D_159> loc(g_ctx.h_out, g_ctx.h_out + raw_n);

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
