// Clean-room MIT CUDA GPU 2D Conjugation NFS Special-q Lattice Siever (RTX 4090 / 5090 / H100).
// Architecture:
//   - Multi-stream async special-q scheduler (default 4 streams, ~1.3 GB VRAM/stream).
//   - 2-level hierarchical coarse->fine bucketing (64 L2-resident coarse bands -> 32 KB fine blocks)
//     eliminating global DRAM TLB thrashing even at I=15/16.
//   - 1 threadblock (256 threads) per 32 KB block using 68 KB 8-byte-aligned SM shared memory:
//     Tier-1 small primes + Tier-2 bucket slices + Rolle-valley segment scan + in-SM resieving.
//   - Fused GPU 64/128-bit Montgomery P-1 + Williams P+1 + Suyama Torsion-12 ECM + SQUFOF64 cofactorizer.
//   - Bit-for-bit CADO-NFS .poly input and .rels output compatibility (CP3-240, SS-384, general 2D NFS).
#include "las_gpu_kernels.h"

#include <cuda_runtime.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <thread>
#include <vector>

using namespace las;
using namespace las::gpu;

#define CUDA_CHECK(call) do {                                                                 \
    cudaError_t _err = (call);                                                                \
    if (_err != cudaSuccess) {                                                                \
        fprintf(stderr, "CUDA error at %s:%d (%s): %s\n",                                     \
                __FILE__, __LINE__, #call, cudaGetErrorString(_err));                         \
        std::exit(1);                                                                         \
    }                                                                                         \
} while (0)

namespace las_gpu_impl {

// ============================================================================
// Device Helpers (SM Shared-Memory Byte Updates & Coarse-Band Emission)
// ============================================================================
__device__ __forceinline__ void smem_add_u8_fast(u32 *sbuf32, u32 pos, u8 lp) {
    atomicAdd(&sbuf32[pos >> 2], (u32)lp << ((pos & 3u) << 3));
}

__device__ __forceinline__ void smem_sat_add_u8(u32 *sbuf32, u32 pos, u8 lp) {
    u32 *addr = &sbuf32[pos >> 2];
    u32 shift = (pos & 3u) << 3;
    u32 mask = 0xffu << shift;
    u32 old = atomicAdd(addr, 0u), assumed;
    do {
        assumed = old;
        u32 cur = (assumed >> shift) & 0xffu;
        u32 nxt = cur + (u32)lp;
        if (nxt > 255u) nxt = 255u;
        u32 val = (assumed & ~mask) | (nxt << shift);
        old = atomicCAS(addr, assumed, val);
    } while (assumed != old);
}

__device__ __forceinline__ void emit_coarse_hit(u64 *d_coarse, u32 *d_coarse_cnt, u32 coarse_cap,
                                                u32 *d_ov, u32 blk_in_stripe, u32 slice_id,
                                                u32 local_id, u32 local_pos) {
    u32 band = blk_in_stripe >> GPU_BAND_BITS;
    u32 slot = atomicAdd(&d_coarse_cnt[band], 1u);
    if (slot < coarse_cap) {
        d_coarse[(size_t)band * coarse_cap + slot] =
            pack_coarse_hit(blk_in_stripe, slice_id, local_id, local_pos);
    } else {
        atomicAdd(&d_ov[OV_COARSE], 1u);
    }
}

__device__ __forceinline__ void walk_state_into_coarse(DeviceBPState &st, int logI, u32 W, u32 halfW,
                                                       u32 j_lo, u32 j_end, u64 pos_lo,
                                                       u64 *d_coarse, u32 *d_coarse_cnt,
                                                       u32 coarse_cap, u32 *d_ov) {
    if (st.mode == 0 || st.j >= j_end) return;
    const int sh_row_to_blk = (int)GPU_BLK_BITS - logI;
    if (st.mode == 1) {
        u32 x = st.x, j = st.j;
        const u32 a = st.fk_a, b = st.fk_b, c = st.fk_c, d = st.fk_d;
        const u32 w_minus_a = W - a;
        const i32 a_minus_c = (i32)a - (i32)c;
        const u32 b_plus_d = b + d;
        if (sh_row_to_blk == 0) {
            while (j < j_end) {
                emit_coarse_hit(d_coarse, d_coarse_cnt, coarse_cap, d_ov,
                                j - j_lo, st.slice_id, st.local_id, x);
                if (x >= c) { x -= c; j += d; }
                else if (x < w_minus_a) { x += a; j += b; }
                else { x = (u32)((i32)x + a_minus_c); j += b_plus_d; }
            }
        } else if (sh_row_to_blk > 0) {
            const u32 row_mask = (1u << sh_row_to_blk) - 1u;
            while (j < j_end) {
                u32 dj = j - j_lo;
                u32 blk = dj >> sh_row_to_blk;
                u32 lpos = ((dj & row_mask) << logI) | x;
                emit_coarse_hit(d_coarse, d_coarse_cnt, coarse_cap, d_ov,
                                blk, st.slice_id, st.local_id, lpos);
                if (x >= c) { x -= c; j += d; }
                else if (x < w_minus_a) { x += a; j += b; }
                else { x = (u32)((i32)x + a_minus_c); j += b_plus_d; }
            }
        } else {
            const int sh_blk = logI - (int)GPU_BLK_BITS;
            while (j < j_end) {
                u32 blk = ((j - j_lo) << sh_blk) | (x >> GPU_BLK_BITS);
                emit_coarse_hit(d_coarse, d_coarse_cnt, coarse_cap, d_ov,
                                blk, st.slice_id, st.local_id, x & GPU_BLK_MASK);
                if (x >= c) { x -= c; j += d; }
                else if (x < w_minus_a) { x += a; j += b; }
                else { x = (u32)((i32)x + a_minus_c); j += b_plus_d; }
            }
        }
        st.x = x;
        st.j = j;
    } else if (st.mode == 2) {
        u32 p = st.p, step = st.fk_a, cur = st.x, j = st.j;
        while (j < j_end) {
            u64 row_base = (u64)j << logI;
            for (u32 x = cur; x < W; x += p) {
                u64 rel = (row_base | (u64)x) - pos_lo;
                emit_coarse_hit(d_coarse, d_coarse_cnt, coarse_cap, d_ov,
                                (u32)(rel >> GPU_BLK_BITS), st.slice_id, st.local_id,
                                (u32)(rel & GPU_BLK_MASK));
            }
            cur += step;
            if (cur >= p) cur -= p;
            j++;
        }
        st.x = cur;
        st.j = j;
    } else if (st.mode == 3) {
        u32 j = st.j;
        while (j < j_end) {
            u64 rel = (((u64)j << logI) | (u64)halfW) - pos_lo;
            emit_coarse_hit(d_coarse, d_coarse_cnt, coarse_cap, d_ov,
                            (u32)(rel >> GPU_BLK_BITS), st.slice_id, st.local_id,
                            (u32)(rel & GPU_BLK_MASK));
            j++;
        }
        st.j = j;
    }
}

// ============================================================================
// Kernel 1a: Single-stripe fused transform + coarse-band bucket fill
// ============================================================================
__global__ void k_transform_fill_coarse_single(
    const DeviceBucketFBEntry *__restrict__ d_bfb, u32 n_bfb,
    QBasis qb, u64 sq_q, int side, int sqside, int logI, u32 W, u32 halfW, u32 j_end,
    u64 *__restrict__ d_coarse, u32 *__restrict__ d_coarse_cnt, u32 coarse_cap,
    u32 *__restrict__ d_horiz_bkt, u32 *__restrict__ d_n_horiz,
    u32 *__restrict__ d_always_bkt, u32 *__restrict__ d_n_always,
    u32 *__restrict__ d_ov)
{
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_bfb) return;

    int deg_kind = 0;
    DeviceBPState st = gpu_transform_bucket_entry(d_bfb[idx], qb, sq_q, side, sqside, W, halfW, deg_kind);
    if (deg_kind == 1) {
        u32 s = atomicAdd(d_n_horiz, 1u);
        if (s < GPU_MAX_HORIZ_BKT) d_horiz_bkt[s] = st.p;
        else atomicAdd(&d_ov[OV_HORIZ_BKT], 1u);
        return;
    }
    if (deg_kind == 2) {
        u32 s = atomicAdd(d_n_always, 1u);
        if (s < GPU_MAX_ALWAYS_BKT) d_always_bkt[s] = st.p;
        else atomicAdd(&d_ov[OV_ALWAYS_BKT], 1u);
        return;
    }
    if (st.mode == 0) return;
    walk_state_into_coarse(st, logI, W, halfW, 0u, j_end, 0ULL, d_coarse, d_coarse_cnt, coarse_cap, d_ov);
}

// ============================================================================
// Kernel 1b: Multi-stripe transform (once per special-q) + per-stripe coarse fill
// ============================================================================
__global__ void k_transform_bps(
    const DeviceBucketFBEntry *__restrict__ d_bfb, u32 n_bfb,
    QBasis qb, u64 sq_q, int side, int sqside, u32 W, u32 halfW,
    DeviceBPState *__restrict__ d_bps,
    u32 *__restrict__ d_horiz_bkt, u32 *__restrict__ d_n_horiz,
    u32 *__restrict__ d_always_bkt, u32 *__restrict__ d_n_always,
    u32 *__restrict__ d_ov)
{
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_bfb) return;

    int deg_kind = 0;
    DeviceBPState st = gpu_transform_bucket_entry(d_bfb[idx], qb, sq_q, side, sqside, W, halfW, deg_kind);
    if (deg_kind == 1) {
        u32 s = atomicAdd(d_n_horiz, 1u);
        if (s < GPU_MAX_HORIZ_BKT) d_horiz_bkt[s] = st.p;
        else atomicAdd(&d_ov[OV_HORIZ_BKT], 1u);
    } else if (deg_kind == 2) {
        u32 s = atomicAdd(d_n_always, 1u);
        if (s < GPU_MAX_ALWAYS_BKT) d_always_bkt[s] = st.p;
        else atomicAdd(&d_ov[OV_ALWAYS_BKT], 1u);
    }
    d_bps[idx] = st;
}

__global__ void k_fill_coarse_multi(
    DeviceBPState *__restrict__ d_bps, u32 n_bfb,
    int logI, u32 W, u32 halfW, u32 j_lo, u32 j_end, u64 pos_lo,
    u64 *__restrict__ d_coarse, u32 *__restrict__ d_coarse_cnt, u32 coarse_cap,
    u32 *__restrict__ d_ov)
{
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_bfb) return;

    DeviceBPState st = d_bps[idx];
    if (st.mode == 0 || st.j >= j_end) return;
    walk_state_into_coarse(st, logI, W, halfW, j_lo, j_end, pos_lo, d_coarse, d_coarse_cnt, coarse_cap, d_ov);
    d_bps[idx] = st;
}

// ============================================================================
// Kernel 2: 2-pass L2-hot coarse-band -> fine 32 KB block scatter (1 block/band)
// Dynamic shared memory: GPU_BAND_BLOCKS * n_slices * sizeof(u32)
// ============================================================================
__global__ void k_scatter_fine(
    const u64 *__restrict__ d_coarse, const u32 *__restrict__ d_coarse_cnt, u32 coarse_cap,
    u32 n_blks, u32 n_slices, u32 fine_bkt_cap,
    u32 *__restrict__ d_fine_arena, u32 *__restrict__ d_slice_ends, u32 *__restrict__ d_ov)
{
    extern __shared__ u32 s_cnt[];
    const u32 band = blockIdx.x;
    const u32 tid = threadIdx.x;
    const u32 total_cells = GPU_BAND_BLOCKS * n_slices;

    for (u32 c = tid; c < total_cells; c += blockDim.x) s_cnt[c] = 0u;
    __syncthreads();

    u32 band_cnt = d_coarse_cnt[band];
    if (band_cnt > coarse_cap) band_cnt = coarse_cap;
    const u64 *band_ptr = d_coarse + (size_t)band * coarse_cap;

    for (u32 i = tid; i < band_cnt; i += blockDim.x) {
        u64 h = band_ptr[i];
        u32 sub_blk = unpack_coarse_blk(h) & GPU_BAND_MASK;
        u32 si = unpack_coarse_slice(h);
        if (si < n_slices) atomicAdd(&s_cnt[sub_blk * n_slices + si], 1u);
    }
    __syncthreads();

    if (tid < GPU_BAND_BLOCKS) {
        u32 blk = (band << GPU_BAND_BITS) + tid;
        if (blk < n_blks) {
            u32 run = 0;
            u32 base = tid * n_slices;
            u32 *g_ends = d_slice_ends + (size_t)blk * n_slices;
            for (u32 si = 0; si < n_slices; si++) {
                u32 c = s_cnt[base + si];
                s_cnt[base + si] = run;
                run += c;
                g_ends[si] = (run <= fine_bkt_cap) ? run : fine_bkt_cap;
            }
            if (run > fine_bkt_cap) atomicAdd(&d_ov[OV_FINE], 1u);
        }
    }
    __syncthreads();

    for (u32 i = tid; i < band_cnt; i += blockDim.x) {
        u64 h = band_ptr[i];
        u32 blk = unpack_coarse_blk(h);
        u32 sub_blk = blk & GPU_BAND_MASK;
        u32 si = unpack_coarse_slice(h);
        if (blk < n_blks && si < n_slices) {
            u32 pos = atomicAdd(&s_cnt[sub_blk * n_slices + si], 1u);
            if (pos < fine_bkt_cap) {
                d_fine_arena[(size_t)blk * fine_bkt_cap + pos] = unpack_fine_hit(h);
            }
        }
    }
}

// ============================================================================
// Kernel 3: 32 KB Block Sieve + Segment Scan + In-SM Resieve (1 block/32 KB)
// Dynamic shared memory: K3_SMEM_BYTES = 69,632 bytes (8-byte aligned via u64[])
// ============================================================================
__global__ void k_sieve_resieve_block(
    DevicePoly pp, DeviceSieveParams sp,
    u64 pos_lo, u64 pos_hi,
    const DeviceSmallLatPrime *__restrict__ d_sm0,
    const DeviceSmallLatPrime *__restrict__ d_sm1,
    const u32 *__restrict__ d_horiz0, const u32 *__restrict__ d_n_horiz0,
    const u32 *__restrict__ d_horiz1, const u32 *__restrict__ d_n_horiz1,
    const u32 *__restrict__ d_always0, const u32 *__restrict__ d_n_always0,
    const u32 *__restrict__ d_always1, const u32 *__restrict__ d_n_always1,
    const u32 *__restrict__ d_fine0, const u32 *__restrict__ d_sends0, u32 fine_cap0,
    const DeviceSliceMeta *__restrict__ d_slices0, u32 n_slices0,
    const DeviceBucketFBEntry *__restrict__ d_bfb0,
    const u32 *__restrict__ d_fine1, const u32 *__restrict__ d_sends1, u32 fine_cap1,
    const DeviceSliceMeta *__restrict__ d_slices1, u32 n_slices1,
    const DeviceBucketFBEntry *__restrict__ d_bfb1,
    DeviceSurvivor *__restrict__ d_surv_out, u32 *__restrict__ d_surv_cnt, u32 max_stripe_surv,
    u32 *__restrict__ d_ov)
{
    extern __shared__ u64 smem_raw[]; // guaranteed 8-byte aligned!
    __shared__ u32 s_n_surv;
    __shared__ u32 s_gbase;

    const u32 blk = blockIdx.x;
    const u32 tid = threadIdx.x;
    const u64 gpos_lo = pos_lo + ((u64)blk << GPU_BLK_BITS);
    if (gpos_lo >= pos_hi) return;
    const u64 rem_pts = pos_hi - gpos_lo;
    const u32 len = (rem_pts < (u64)GPU_BLK_SIZE) ? (u32)rem_pts : GPU_BLK_SIZE;
    if (len == 0) return;

    u8  *smem       = reinterpret_cast<u8 *>(smem_raw);
    u8  *sbuf0      = smem;
    u8  *sbuf1      = smem + GPU_BLK_SIZE;
    u8  *seg_thr0   = smem + 2u * GPU_BLK_SIZE;
    u8  *seg_thr1   = seg_thr0 + GPU_N_SEGS;
    u16 *s_surv_pos = reinterpret_cast<u16 *>(seg_thr1 + GPU_N_SEGS);

    u32 nh0 = *d_n_horiz0; if (nh0 > GPU_MAX_HORIZ_BKT) nh0 = GPU_MAX_HORIZ_BKT;
    u32 nh1 = *d_n_horiz1; if (nh1 > GPU_MAX_HORIZ_BKT) nh1 = GPU_MAX_HORIZ_BKT;
    u32 na0 = *d_n_always0; if (na0 > GPU_MAX_ALWAYS_BKT) na0 = GPU_MAX_ALWAYS_BKT;
    u32 na1 = *d_n_always1; if (na1 > GPU_MAX_ALWAYS_BKT) na1 = GPU_MAX_ALWAYS_BKT;

    // 1. Parallel zero sbuf0 & sbuf1 (64 KB via 8-byte aligned stores)
    for (u32 w = tid; w < (2u * GPU_BLK_SIZE) / 8u; w += blockDim.x) smem_raw[w] = 0ULL;
    if (tid == 0) { s_n_surv = 0u; s_gbase = 0u; }

    // 2. Parallel compute 1024 per-32-pt segment thresholds with exact Rolle-valley guards
    const u32 n_segs = (len + GPU_SEG_SIZE - 1u) >> GPU_SEG_BITS;
    for (u32 seg = tid; seg < n_segs; seg += blockDim.x) {
        u8 t0 = 255, t1 = 255;
        gpu_compute_one_segment_thr(pp, sp, gpos_lo, len, seg,
                                    d_horiz0, nh0, d_horiz1, nh1,
                                    d_always0, na0, d_always1, na1, t0, t1);
        seg_thr0[seg] = t0;
        seg_thr1[seg] = t1;
    }
    __syncthreads();

    const u32 W = sp.W;
    const u32 j0_blk = (u32)(gpos_lo >> sp.logI);
    const u32 x0_blk = (u32)(gpos_lo & (W - 1u));
    const u64 gpos_last = gpos_lo + (u64)(len - 1u);
    const u32 j1_blk = (u32)(gpos_last >> sp.logI);
    const u32 x1_blk = (u32)(gpos_last & (W - 1u));

    // 3. Sieve Side 0 & Side 1 (Tier 1 + Tier 2 in shared memory)
    for (int side = 0; side < 2; side++) {
        u32 *sbuf32 = reinterpret_cast<u32 *>(side == 0 ? sbuf0 : sbuf1);
        const bool fadd = (sp.fast_add_ok[side] != 0);

        const DeviceSmallLatPrime *d_sm = (side == 0) ? d_sm0 : d_sm1;
        const u32 n_sm = sp.n_sm[side];
        for (u32 idx = tid; idx < n_sm; idx += blockDim.x) {
            DeviceSmallLatPrime p_ent = d_sm[idx];
            const u32 m = p_ent.m;
            const u32 stp = p_ent.step;
            const u8 lp = p_ent.logp;
            u32 row_x = (u32)(((u64)p_ent.start0 + (u64)j0_blk * (u64)stp) % (u64)m);
            u32 off = 0;
            for (u32 j = j0_blk; j <= j1_blk; j++) {
                u32 x_start = (j == j0_blk) ? x0_blk : 0u;
                u32 x_end = (j == j1_blk) ? (x1_blk + 1u) : W;
                u32 x;
                if (row_x >= x_start) {
                    x = row_x;
                } else {
                    u32 diff = x_start - row_x;
                    u32 qd = (diff + m - 1u) / m;
                    x = row_x + qd * m;
                }
                u32 row_len = x_end - x_start;
                u32 lx = x - x_start;
                if (fadd) {
                    for (; lx < row_len; lx += m) smem_add_u8_fast(sbuf32, off + lx, lp);
                } else {
                    for (; lx < row_len; lx += m) smem_sat_add_u8(sbuf32, off + lx, lp);
                }
                off += row_len;
                row_x += stp;
                if (row_x >= m) row_x -= m;
            }
        }

        const u32 *bdata = (side == 0) ? (d_fine0 + (size_t)blk * fine_cap0)
                                       : (d_fine1 + (size_t)blk * fine_cap1);
        const u32 n_slices = (side == 0) ? n_slices0 : n_slices1;
        const u32 *sends = (side == 0) ? (d_sends0 + (size_t)blk * n_slices0)
                                       : (d_sends1 + (size_t)blk * n_slices1);
        const DeviceSliceMeta *slices = (side == 0) ? d_slices0 : d_slices1;
        u32 prev = 0;
        for (u32 si = 0; si < n_slices; si++) {
            u32 end = sends[si];
            u8 lp = slices[si].logp;
            if (fadd) {
                for (u32 k = prev + tid; k < end; k += blockDim.x) {
                    smem_add_u8_fast(sbuf32, bdata[k] & GPU_BLK_MASK, lp);
                }
            } else {
                for (u32 k = prev + tid; k < end; k += blockDim.x) {
                    smem_sat_add_u8(sbuf32, bdata[k] & GPU_BLK_MASK, lp);
                }
            }
            prev = end;
        }
    }
    __syncthreads();

    // 4. Parallel Survivor Scan + exact per-point log2 check
    for (u32 pos = tid; pos < len; pos += blockDim.x) {
        u32 seg = pos >> GPU_SEG_BITS;
        u8 v0 = sbuf0[pos];
        u8 v1 = sbuf1[pos];
        if (v0 >= seg_thr0[seg] && v1 >= seg_thr1[seg]) {
            if (gpu_check_exact_point(pp, sp, gpos_lo, pos, v0, v1,
                                      d_horiz0, nh0, d_horiz1, nh1,
                                      d_always0, na0, d_always1, na1)) {
                u32 slot = atomicAdd(&s_n_surv, 1u);
                if (slot < GPU_MAX_BLK_SURV) s_surv_pos[slot] = (u16)pos;
                else atomicAdd(&d_ov[OV_BLK_SURV], 1u);
            }
        }
    }
    __syncthreads();

    u32 n_surv = s_n_surv;
    if (n_surv == 0u) return;
    if (n_surv > GPU_MAX_BLK_SURV) n_surv = GPU_MAX_BLK_SURV;

    // 5. Claim global survivor slots (thread 0) and check bounds uniformly
    if (tid == 0) {
        u32 gb = atomicAdd(d_surv_cnt, n_surv);
        s_gbase = gb;
        if (gb + n_surv > max_stripe_surv) atomicAdd(&d_ov[OV_STRIPE_SURV], 1u);
    }
    __syncthreads();

    const u32 gbase = s_gbase;
    if (gbase >= max_stripe_surv) return;
    const u32 emit_n = (gbase + n_surv <= max_stripe_surv) ? n_surv : (max_stripe_surv - gbase);

    // 6. Reuse 64 KB (sbuf0 || sbuf1) shared memory as i16 surv_map[32768] = -1
    for (u32 w = tid; w < (GPU_BLK_SIZE * 2u) / 8u; w += blockDim.x) smem_raw[w] = ~0ULL;
    __syncthreads();

    i16 *surv_map = reinterpret_cast<i16 *>(smem_raw);
    for (u32 idx = tid; idx < emit_n; idx += blockDim.x) {
        u16 pos = s_surv_pos[idx];
        surv_map[pos] = (i16)idx;
        d_surv_out[gbase + idx].gpos = gpos_lo + (u64)pos;
        d_surv_out[gbase + idx].n_fb[0] = 0u;
        d_surv_out[gbase + idx].n_fb[1] = 0u;
    }
    __syncthreads();

    // 7. Parallel In-SM Resieve for BOTH sides
    for (int side = 0; side < 2; side++) {
        const u32 *bdata = (side == 0) ? (d_fine0 + (size_t)blk * fine_cap0)
                                       : (d_fine1 + (size_t)blk * fine_cap1);
        const u32 n_slices = (side == 0) ? n_slices0 : n_slices1;
        const u32 *sends = (side == 0) ? (d_sends0 + (size_t)blk * n_slices0)
                                       : (d_sends1 + (size_t)blk * n_slices1);
        const DeviceSliceMeta *slices = (side == 0) ? d_slices0 : d_slices1;
        const DeviceBucketFBEntry *bfb = (side == 0) ? d_bfb0 : d_bfb1;
        u32 prev = 0;
        for (u32 si = 0; si < n_slices; si++) {
            u32 end = sends[si];
            u32 slice_off = slices[si].offset;
            for (u32 k = prev + tid; k < end; k += blockDim.x) {
                u32 fh = bdata[k];
                i16 sid = surv_map[fh & GPU_BLK_MASK];
                if (sid >= 0) {
                    u32 p = bfb[slice_off + (fh >> GPU_BLK_BITS)].p;
                    DeviceSurvivor &sv = d_surv_out[gbase + (u32)sid];
                    u32 fslot = atomicAdd(&sv.n_fb[side], 1u);
                    if (fslot < GPU_MAX_SURV_FB) sv.fb_p[side][fslot] = p;
                    else atomicAdd(&d_ov[OV_SURV_FB], 1u);
                }
            }
            prev = end;
        }
    }
}

// ============================================================================
// Kernel 4: Fused GPU Cofactorization (1 thread per survivor, 128 threads/blk)
// ============================================================================
__global__ void k_cofac_survivors(
    DevicePoly pp, DeviceSieveParams sp,
    const DeviceSurvivor *__restrict__ d_surv, const u32 *__restrict__ d_surv_cnt, u32 max_stripe_surv,
    const DeviceSmallTDPrime *__restrict__ d_td_p0, const u32 *__restrict__ d_td_r0,
    const DeviceSmallTDPrime *__restrict__ d_td_p1, const u32 *__restrict__ d_td_r1,
    const u32 *__restrict__ d_horiz0, const u32 *__restrict__ d_n_horiz0,
    const u32 *__restrict__ d_horiz1, const u32 *__restrict__ d_n_horiz1,
    const u32 *__restrict__ d_always0, const u32 *__restrict__ d_n_always0,
    const u32 *__restrict__ d_always1, const u32 *__restrict__ d_n_always1,
    DeviceRelation *__restrict__ d_rel_out, u32 *__restrict__ d_rel_cnt, u32 max_rels,
    u32 *__restrict__ d_ov)
{
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    u32 n_surv = *d_surv_cnt;
    if (n_surv > max_stripe_surv) n_surv = max_stripe_surv;
    if (idx >= n_surv) return;

    u32 nh0 = *d_n_horiz0; if (nh0 > GPU_MAX_HORIZ_BKT) nh0 = GPU_MAX_HORIZ_BKT;
    u32 nh1 = *d_n_horiz1; if (nh1 > GPU_MAX_HORIZ_BKT) nh1 = GPU_MAX_HORIZ_BKT;
    u32 na0 = *d_n_always0; if (na0 > GPU_MAX_ALWAYS_BKT) na0 = GPU_MAX_ALWAYS_BKT;
    u32 na1 = *d_n_always1; if (na1 > GPU_MAX_ALWAYS_BKT) na1 = GPU_MAX_ALWAYS_BKT;
    bool global_strip_ov = ((d_ov[OV_COARSE] | d_ov[OV_FINE] | d_ov[OV_HORIZ_BKT] | d_ov[OV_ALWAYS_BKT]) != 0u);

    DeviceRelation rel;
    if (gpu_cofac_one_survivor(pp, sp, d_surv[idx],
                               d_td_p0, d_td_r0, d_td_p1, d_td_r1,
                               d_horiz0, nh0, d_horiz1, nh1,
                               d_always0, na0, d_always1, na1,
                               global_strip_ov, rel)) {
        u32 slot = atomicAdd(d_rel_cnt, 1u);
        if (slot < max_rels) d_rel_out[slot] = rel;
        else atomicAdd(&d_ov[OV_REL_OUT], 1u);
    }
}

// ============================================================================
// Host Orchestration (Shared Read-Only FB + Multi-Stream Async Execution)
// ============================================================================
struct Config {
    std::string poly_path;
    std::string out_path;
    int sqside = 1;
    u64 q0 = 0;
    u64 q1 = 0;
    int logI = 15;
    u32 lim[2] = {10000000u, 16000000u};
    u32 small_lim = 2048u;
    u32 pow_lim = 4096u;
    int lpb[2] = {31, 32};
    int mfb[2] = {93, 96};
    double lambda[2] = {2.95, 3.00};
    int ncurves[2] = {14, 16};
    u32 ecm_b1 = 315u;
    GaloisMode galois = GaloisMode::AUTOM3_2G;
    int streams = 4;
    int device_id = 0;
    bool verify_all = false;
    bool quiet = false;
};

struct SpecialQ {
    u64 q;
    u64 rho;
    QBasis qb;
    u32 J;
};

struct SharedDeviceFB {
    DeviceBucketFBEntry *d_bfb[2] = {nullptr, nullptr};
    DeviceSliceMeta *d_slices[2] = {nullptr, nullptr};
    DeviceSmallTDPrime *d_td_p[2] = {nullptr, nullptr};
    u32 *d_td_r[2] = {nullptr, nullptr};
    u32 n_bfb[2] = {0, 0};
    u32 n_slices[2] = {0, 0};
    u32 n_td_p[2] = {0, 0};
    u32 fine_cap[2] = {0, 0};
    u32 coarse_cap = 0;

    void init(const SideFB fb[2]) {
        double max_hpp = std::max(fb[0].expected_hits_per_pt, fb[1].expected_hits_per_pt);
        coarse_cap = (u32)std::ceil(max_hpp * (double)(GPU_BAND_BLOCKS * GPU_BLK_SIZE) * 1.45) + 65536u;
        coarse_cap = (coarse_cap + 255u) & ~255u;

        for (int side = 0; side < 2; side++) {
            n_bfb[side] = (u32)fb[side].bucket_fb.size();
            n_slices[side] = (u32)fb[side].slices.size();
            fine_cap[side] = (u32)std::ceil(fb[side].expected_hits_per_pt * (double)GPU_BLK_SIZE * 1.45) + 4096u;
            fine_cap[side] = (fine_cap[side] + 255u) & ~255u;

            std::vector<DeviceBucketFBEntry> h_bfb;
            h_bfb.reserve(n_bfb[side]);
            std::vector<DeviceSliceMeta> h_sl(n_slices[side]);
            for (u32 si = 0; si < n_slices[side]; si++) {
                const auto &sl = fb[side].slices[si];
                h_sl[si] = {sl.offset, sl.count, sl.logp, {0, 0, 0}};
                for (u32 k = 0; k < sl.count; k++) {
                    const auto &e = fb[side].bucket_fb[sl.offset + k];
                    h_bfb.push_back({e.p, e.r, (~0ULL) / (u64)e.p, (u16)si, (u16)k});
                }
            }
            CUDA_CHECK(cudaMalloc(&d_bfb[side], std::max<size_t>(1, h_bfb.size()) * sizeof(DeviceBucketFBEntry)));
            if (!h_bfb.empty()) {
                CUDA_CHECK(cudaMemcpy(d_bfb[side], h_bfb.data(), h_bfb.size() * sizeof(DeviceBucketFBEntry), cudaMemcpyHostToDevice));
            }
            CUDA_CHECK(cudaMalloc(&d_slices[side], std::max<size_t>(1, h_sl.size()) * sizeof(DeviceSliceMeta)));
            if (!h_sl.empty()) {
                CUDA_CHECK(cudaMemcpy(d_slices[side], h_sl.data(), h_sl.size() * sizeof(DeviceSliceMeta), cudaMemcpyHostToDevice));
            }

            std::vector<DeviceSmallTDPrime> h_tdp;
            std::vector<u32> h_tdr;
            size_t i = 0;
            const auto &sfb = fb[side].small_fb;
            while (i < sfb.size()) {
                u32 p = sfb[i].p;
                u32 off = (u32)h_tdr.size();
                u8 proj = 0;
                while (i < sfb.size() && sfb[i].p == p) {
                    if (sfb[i].r == p) proj = 1;
                    else h_tdr.push_back(sfb[i].r);
                    i++;
                }
                u64 finv = (~0ULL) / (u64)p;
                u64 pinv = (p & 1u) ? inv_mod_2_64((u64)p) : 0ULL;
                h_tdp.push_back({p, finv, pinv, off, (u8)(h_tdr.size() - off), proj, {0, 0}});
            }
            n_td_p[side] = (u32)h_tdp.size();
            CUDA_CHECK(cudaMalloc(&d_td_p[side], std::max<size_t>(1, h_tdp.size()) * sizeof(DeviceSmallTDPrime)));
            if (!h_tdp.empty()) {
                CUDA_CHECK(cudaMemcpy(d_td_p[side], h_tdp.data(), h_tdp.size() * sizeof(DeviceSmallTDPrime), cudaMemcpyHostToDevice));
            }
            CUDA_CHECK(cudaMalloc(&d_td_r[side], std::max<size_t>(1, h_tdr.size()) * sizeof(u32)));
            if (!h_tdr.empty()) {
                CUDA_CHECK(cudaMemcpy(d_td_r[side], h_tdr.data(), h_tdr.size() * sizeof(u32), cudaMemcpyHostToDevice));
            }
        }
    }

    void destroy() {
        for (int s = 0; s < 2; s++) {
            if (d_bfb[s]) cudaFree(d_bfb[s]);
            if (d_slices[s]) cudaFree(d_slices[s]);
            if (d_td_p[s]) cudaFree(d_td_p[s]);
            if (d_td_r[s]) cudaFree(d_td_r[s]);
        }
    }
};

struct GpuStreamCtx {
    static constexpr u32 MAX_STRIPE_SURV = 262144u;
    static constexpr u32 MAX_STRIPE_RELS = 4096u;
    static constexpr u32 N_BANDS = GPU_STRIPE_BLOCKS >> GPU_BAND_BITS; // 64

    cudaStream_t stream = nullptr;
    u64 *d_coarse = nullptr;
    u32 *d_coarse_cnt = nullptr;
    u32 *d_fine[2] = {nullptr, nullptr};
    u32 *d_sends[2] = {nullptr, nullptr};
    DeviceBPState *d_bps[2] = {nullptr, nullptr};
    DeviceSmallLatPrime *d_sm[2] = {nullptr, nullptr};
    u32 max_sm[2] = {0, 0};

    u32 *d_horiz_bkt[2] = {nullptr, nullptr};
    u32 *d_n_horiz[2] = {nullptr, nullptr};
    u32 *d_always_bkt[2] = {nullptr, nullptr};
    u32 *d_n_always[2] = {nullptr, nullptr};

    DeviceSurvivor *d_surv = nullptr;
    u32 *d_surv_cnt = nullptr;
    DeviceRelation *d_rels = nullptr;
    u32 *d_rel_cnt = nullptr;
    u32 *d_ov = nullptr;

    DeviceSmallLatPrime *h_sm[2] = {nullptr, nullptr};
    DeviceRelation *h_rels = nullptr;
    u32 *h_counts = nullptr;

    void init(const SharedDeviceFB &dfb, const SideFB fb[2]) {
        CUDA_CHECK(cudaStreamCreate(&stream));
        CUDA_CHECK(cudaMalloc(&d_coarse, (size_t)N_BANDS * dfb.coarse_cap * sizeof(u64)));
        CUDA_CHECK(cudaMalloc(&d_coarse_cnt, N_BANDS * sizeof(u32)));
        for (int s = 0; s < 2; s++) {
            CUDA_CHECK(cudaMalloc(&d_fine[s], (size_t)GPU_STRIPE_BLOCKS * dfb.fine_cap[s] * sizeof(u32)));
            CUDA_CHECK(cudaMalloc(&d_sends[s], (size_t)GPU_STRIPE_BLOCKS * std::max(1u, dfb.n_slices[s]) * sizeof(u32)));
            CUDA_CHECK(cudaMalloc(&d_bps[s], std::max(1u, dfb.n_bfb[s]) * sizeof(DeviceBPState)));
            max_sm[s] = std::max(1u, (u32)(fb[s].small_fb.size() + fb[s].pow_fb.size()));
            CUDA_CHECK(cudaMalloc(&d_sm[s], max_sm[s] * sizeof(DeviceSmallLatPrime)));
            CUDA_CHECK(cudaMallocHost(&h_sm[s], max_sm[s] * sizeof(DeviceSmallLatPrime)));
            CUDA_CHECK(cudaMalloc(&d_horiz_bkt[s], GPU_MAX_HORIZ_BKT * sizeof(u32)));
            CUDA_CHECK(cudaMalloc(&d_n_horiz[s], sizeof(u32)));
            CUDA_CHECK(cudaMalloc(&d_always_bkt[s], GPU_MAX_ALWAYS_BKT * sizeof(u32)));
            CUDA_CHECK(cudaMalloc(&d_n_always[s], sizeof(u32)));
        }
        CUDA_CHECK(cudaMalloc(&d_surv, MAX_STRIPE_SURV * sizeof(DeviceSurvivor)));
        CUDA_CHECK(cudaMalloc(&d_surv_cnt, sizeof(u32)));
        CUDA_CHECK(cudaMalloc(&d_rels, MAX_STRIPE_RELS * sizeof(DeviceRelation)));
        CUDA_CHECK(cudaMalloc(&d_rel_cnt, sizeof(u32)));
        CUDA_CHECK(cudaMalloc(&d_ov, OV_COUNT * sizeof(u32)));
        CUDA_CHECK(cudaMallocHost(&h_rels, MAX_STRIPE_RELS * sizeof(DeviceRelation)));
        CUDA_CHECK(cudaMallocHost(&h_counts, (2 + OV_COUNT) * sizeof(u32)));
    }

    void destroy() {
        if (d_coarse) cudaFree(d_coarse);
        if (d_coarse_cnt) cudaFree(d_coarse_cnt);
        for (int s = 0; s < 2; s++) {
            if (d_fine[s]) cudaFree(d_fine[s]);
            if (d_sends[s]) cudaFree(d_sends[s]);
            if (d_bps[s]) cudaFree(d_bps[s]);
            if (d_sm[s]) cudaFree(d_sm[s]);
            if (h_sm[s]) cudaFreeHost(h_sm[s]);
            if (d_horiz_bkt[s]) cudaFree(d_horiz_bkt[s]);
            if (d_n_horiz[s]) cudaFree(d_n_horiz[s]);
            if (d_always_bkt[s]) cudaFree(d_always_bkt[s]);
            if (d_n_always[s]) cudaFree(d_n_always[s]);
        }
        if (d_surv) cudaFree(d_surv);
        if (d_surv_cnt) cudaFree(d_surv_cnt);
        if (d_rels) cudaFree(d_rels);
        if (d_rel_cnt) cudaFree(d_rel_cnt);
        if (d_ov) cudaFree(d_ov);
        if (h_rels) cudaFreeHost(h_rels);
        if (h_counts) cudaFreeHost(h_counts);
        if (stream) cudaStreamDestroy(stream);
    }
};

static void sieve_special_q_gpu(const PolyPair &pp, const DevicePoly &dpp,
                                const SideFB fb[2], const SharedDeviceFB &dfb,
                                const Config &cfg, const SpecialQ &sq, GpuStreamCtx &ctx,
                                std::vector<Relation> &out_rels, u64 &out_surv, u64 &out_pts,
                                u64 ov_totals[OV_COUNT]) {
    const u32 W = 1u << cfg.logI;
    const u32 halfW = W >> 1;
    const u32 J = sq.J;
    const u64 total_pts = (u64)W * (u64)J;
    const u32 total_blocks = (u32)((total_pts + GPU_BLK_SIZE - 1u) >> GPU_BLK_BITS);
    out_pts += total_pts;

    DeviceSieveParams sp{};
    sp.qb = sq.qb;
    sp.valleys[0] = compute_poly_valleys(pp.cd[0], pp.deg[0], sq.qb);
    sp.valleys[1] = compute_poly_valleys(pp.cd[1], pp.deg[1], sq.qb);
    sp.sq_q = sq.q;
    sp.sqside = cfg.sqside;
    sp.logI = cfg.logI;
    sp.W = W;
    sp.halfW = halfW;
    sp.J = J;
    sp.ecm_b1 = cfg.ecm_b1;
    sp.log2_sq = (sq.q > 1) ? fast_log2_pos((double)sq.q) : 0.0;

    for (int side = 0; side < 2; side++) {
        sp.lim[side] = cfg.lim[side];
        sp.lpb[side] = cfg.lpb[side];
        sp.mfb[side] = cfg.mfb[side];
        sp.lambda[side] = cfg.lambda[side];
        sp.ncurves[side] = cfg.ncurves[side];
        sp.slack[side] = std::min((double)cfg.mfb[side], cfg.lambda[side] * (double)cfg.lpb[side]) + 1.8;
        double max_ln = max_log2_norm_upper_bound(pp, side, sq.qb, halfW, J);
        if (max_ln >= 316.0 && !cfg.quiet) {
            fprintf(stderr, "# WARNING: side-%d norm upper bound (%.1f) approaches 320-bit u256 limit on q=%llu\n",
                    side, max_ln, (unsigned long long)sq.q);
        }
        sp.fast_add_ok[side] = (pp.deg[side] >= 2 && max_ln <= 198.0) ? 1 : 0;
        sp.n_td_primes[side] = dfb.n_td_p[side];
        sp.content_truncated[side] = (fb[side].content_primes.size() > GPU_MAX_CONTENT) ? 1 : 0;
        sp.n_content[side] = (u32)std::min<size_t>(fb[side].content_primes.size(), GPU_MAX_CONTENT);
        for (u32 k = 0; k < sp.n_content[side]; k++) sp.content_primes[side][k] = fb[side].content_primes[k];

        u32 n_sm = 0, n_smh = 0;
        for (const auto &e : fb[side].small_fb) {
            if (side == cfg.sqside && (u64)e.p == sq.q) continue;
            u32 r_lat = 0;
            int rc = transform_small_root_mod(e.p, e.r, sq.qb, r_lat);
            if (rc == 1 && n_sm < ctx.max_sm[side]) {
                ctx.h_sm[side][n_sm++] = {e.p, r_lat, (u32)(halfW % e.p), e.logp, {0, 0, 0}};
            } else if (rc == 0 && n_smh < GPU_MAX_HORIZ_SM) {
                sp.sm_horiz[side][n_smh++] = {e.p, e.logp, {0, 0, 0}};
            }
        }
        for (const auto &e : fb[side].pow_fb) {
            if (side == cfg.sqside && sq.q <= e.pk && (e.pk % sq.q) == 0) continue;
            u32 r_lat = 0;
            int rc = transform_small_root_mod(e.pk, e.r, sq.qb, r_lat);
            if (rc == 1 && n_sm < ctx.max_sm[side]) {
                ctx.h_sm[side][n_sm++] = {e.pk, r_lat, (u32)(halfW % e.pk), e.logp, {0, 0, 0}};
            } else if (rc == 0 && n_smh < GPU_MAX_HORIZ_SM) {
                sp.sm_horiz[side][n_smh++] = {e.pk, e.logp, {0, 0, 0}};
            }
        }
        sp.n_sm[side] = n_sm;
        sp.n_sm_horiz[side] = n_smh;
        if (n_sm > 0) {
            CUDA_CHECK(cudaMemcpyAsync(ctx.d_sm[side], ctx.h_sm[side],
                                       n_sm * sizeof(DeviceSmallLatPrime),
                                       cudaMemcpyHostToDevice, ctx.stream));
        }
        CUDA_CHECK(cudaMemsetAsync(ctx.d_n_horiz[side], 0, sizeof(u32), ctx.stream));
        CUDA_CHECK(cudaMemsetAsync(ctx.d_n_always[side], 0, sizeof(u32), ctx.stream));
    }
    CUDA_CHECK(cudaMemsetAsync(ctx.d_ov, 0, OV_COUNT * sizeof(u32), ctx.stream));

    const bool single_stripe = (total_blocks <= GPU_STRIPE_BLOCKS);
    u32 blocks_per_row = (W >= GPU_BLK_SIZE) ? (W >> GPU_BLK_BITS) : 1u;
    u32 stripe_blks = single_stripe ? total_blocks : GPU_STRIPE_BLOCKS;
    if (!single_stripe) {
        if (stripe_blks % blocks_per_row != 0) stripe_blks -= (stripe_blks % blocks_per_row);
        if (stripe_blks < blocks_per_row) stripe_blks = blocks_per_row;
    }

    if (!single_stripe) {
        for (int side = 0; side < 2; side++) {
            if (dfb.n_bfb[side] == 0) continue;
            u32 grid = (dfb.n_bfb[side] + 255u) / 256u;
            k_transform_bps<<<grid, 256, 0, ctx.stream>>>(
                dfb.d_bfb[side], dfb.n_bfb[side], sq.qb, sq.q, side, cfg.sqside, W, halfW,
                ctx.d_bps[side], ctx.d_horiz_bkt[side], ctx.d_n_horiz[side],
                ctx.d_always_bkt[side], ctx.d_n_always[side], ctx.d_ov);
            CUDA_CHECK(cudaGetLastError());
        }
    }

    for (u32 blk_base = 0; blk_base < total_blocks; blk_base += stripe_blks) {
        u32 n_blks = std::min(stripe_blks, total_blocks - blk_base);
        u32 n_bands = (n_blks + GPU_BAND_BLOCKS - 1u) >> GPU_BAND_BITS;
        u64 pos_lo = (u64)blk_base << GPU_BLK_BITS;
        u64 pos_hi = std::min(total_pts, (u64)(blk_base + n_blks) << GPU_BLK_BITS);
        u32 j_lo = (u32)(pos_lo >> cfg.logI);
        u32 j_end = (u32)((pos_hi + W - 1u) >> cfg.logI);

        for (int side = 0; side < 2; side++) {
            CUDA_CHECK(cudaMemsetAsync(ctx.d_coarse_cnt, 0, n_bands * sizeof(u32), ctx.stream));
            if (dfb.n_bfb[side] > 0) {
                u32 grid1 = (dfb.n_bfb[side] + 255u) / 256u;
                if (single_stripe) {
                    k_transform_fill_coarse_single<<<grid1, 256, 0, ctx.stream>>>(
                        dfb.d_bfb[side], dfb.n_bfb[side], sq.qb, sq.q, side, cfg.sqside,
                        cfg.logI, W, halfW, j_end, ctx.d_coarse, ctx.d_coarse_cnt, dfb.coarse_cap,
                        ctx.d_horiz_bkt[side], ctx.d_n_horiz[side],
                        ctx.d_always_bkt[side], ctx.d_n_always[side], ctx.d_ov);
                    CUDA_CHECK(cudaGetLastError());
                } else {
                    k_fill_coarse_multi<<<grid1, 256, 0, ctx.stream>>>(
                        ctx.d_bps[side], dfb.n_bfb[side], cfg.logI, W, halfW, j_lo, j_end, pos_lo,
                        ctx.d_coarse, ctx.d_coarse_cnt, dfb.coarse_cap, ctx.d_ov);
                    CUDA_CHECK(cudaGetLastError());
                }
            }
            if (dfb.n_slices[side] > 0) {
                size_t smem2 = (size_t)GPU_BAND_BLOCKS * dfb.n_slices[side] * sizeof(u32);
                k_scatter_fine<<<n_bands, 256, smem2, ctx.stream>>>(
                    ctx.d_coarse, ctx.d_coarse_cnt, dfb.coarse_cap, n_blks, dfb.n_slices[side],
                    dfb.fine_cap[side], ctx.d_fine[side], ctx.d_sends[side], ctx.d_ov);
                CUDA_CHECK(cudaGetLastError());
            }
        }

        CUDA_CHECK(cudaMemsetAsync(ctx.d_surv_cnt, 0, sizeof(u32), ctx.stream));
        CUDA_CHECK(cudaMemsetAsync(ctx.d_rel_cnt, 0, sizeof(u32), ctx.stream));
        k_sieve_resieve_block<<<n_blks, 256, K3_SMEM_BYTES, ctx.stream>>>(
            dpp, sp, pos_lo, pos_hi, ctx.d_sm[0], ctx.d_sm[1],
            ctx.d_horiz_bkt[0], ctx.d_n_horiz[0], ctx.d_horiz_bkt[1], ctx.d_n_horiz[1],
            ctx.d_always_bkt[0], ctx.d_n_always[0], ctx.d_always_bkt[1], ctx.d_n_always[1],
            ctx.d_fine[0], ctx.d_sends[0], dfb.fine_cap[0], dfb.d_slices[0], dfb.n_slices[0], dfb.d_bfb[0],
            ctx.d_fine[1], ctx.d_sends[1], dfb.fine_cap[1], dfb.d_slices[1], dfb.n_slices[1], dfb.d_bfb[1],
            ctx.d_surv, ctx.d_surv_cnt, GpuStreamCtx::MAX_STRIPE_SURV, ctx.d_ov);
        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaMemcpyAsync(&ctx.h_counts[0], ctx.d_surv_cnt, sizeof(u32), cudaMemcpyDeviceToHost, ctx.stream));
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream));

        u32 n_surv = ctx.h_counts[0];
        if (n_surv > GpuStreamCtx::MAX_STRIPE_SURV) n_surv = GpuStreamCtx::MAX_STRIPE_SURV;
        out_surv += n_surv;

        if (n_surv > 0) {
            u32 grid4 = (n_surv + 127u) / 128u;
            k_cofac_survivors<<<grid4, 128, 0, ctx.stream>>>(
                dpp, sp, ctx.d_surv, ctx.d_surv_cnt, GpuStreamCtx::MAX_STRIPE_SURV,
                dfb.d_td_p[0], dfb.d_td_r[0], dfb.d_td_p[1], dfb.d_td_r[1],
                ctx.d_horiz_bkt[0], ctx.d_n_horiz[0], ctx.d_horiz_bkt[1], ctx.d_n_horiz[1],
                ctx.d_always_bkt[0], ctx.d_n_always[0], ctx.d_always_bkt[1], ctx.d_n_always[1],
                ctx.d_rels, ctx.d_rel_cnt, GpuStreamCtx::MAX_STRIPE_RELS, ctx.d_ov);
            CUDA_CHECK(cudaGetLastError());

            CUDA_CHECK(cudaMemcpyAsync(&ctx.h_counts[1], ctx.d_rel_cnt, sizeof(u32), cudaMemcpyDeviceToHost, ctx.stream));
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream));

            u32 n_rels = ctx.h_counts[1];
            if (n_rels > GpuStreamCtx::MAX_STRIPE_RELS) n_rels = GpuStreamCtx::MAX_STRIPE_RELS;
            if (n_rels > 0) {
                CUDA_CHECK(cudaMemcpyAsync(ctx.h_rels, ctx.d_rels, n_rels * sizeof(DeviceRelation),
                                           cudaMemcpyDeviceToHost, ctx.stream));
                CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
                for (u32 ri = 0; ri < n_rels; ri++) {
                    const auto &dr = ctx.h_rels[ri];
                    Relation rel;
                    rel.a = dr.a;
                    rel.b = dr.b;
                    rel.p0.assign(dr.p0, dr.p0 + dr.n0);
                    rel.p1.assign(dr.p1, dr.p1 + dr.n1);
                    if (cfg.verify_all) {
                        std::string err;
                        if (!verify_relation(pp, rel, cfg.lpb[0], cfg.lpb[1], &err)) {
                            fprintf(stderr, "INTERNAL GPU VERIFY FAILURE on (%lld,%llu): %s\n",
                                    (long long)rel.a, (unsigned long long)rel.b, err.c_str());
                            std::exit(2);
                        }
                    }
                    out_rels.push_back(std::move(rel));
                }
            }
        }
    }

    CUDA_CHECK(cudaMemcpyAsync(&ctx.h_counts[2], ctx.d_ov, OV_COUNT * sizeof(u32), cudaMemcpyDeviceToHost, ctx.stream));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
    for (u32 k = 0; k < OV_COUNT; k++) ov_totals[k] += ctx.h_counts[2 + k];
}

static void print_usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s --poly FILE --q0 Q0 --q1 Q1 [options]\n"
            "  --poly FILE           CADO-NFS .poly file\n"
            "  --out FILE            Output .rels file (default: stdout)\n"
            "  --sqside 0|1          Special-q side (default: 1)\n"
            "  --q0 N --q1 N         Special-q prime interval [q0, q1)\n"
            "  -I N                  Log2 sieve width (10..17, default: 15)\n"
            "  --lim0 N --lim1 N     Factor base limits (default: 10000000, 16000000)\n"
            "  --small-lim N         Tier-1 direct-sieve cutoff (default: 2048)\n"
            "  --lpb0 N --lpb1 N     Large prime bit bounds (default: 31, 32)\n"
            "  --mfb0 N --mfb1 N     Cofactor max bit bounds (default: 93, 96)\n"
            "  --lambda0 F --lambda1 F Threshold multipliers (default: 2.95, 3.00)\n"
            "  --ncurves0 N --ncurves1 N ECM curve counts (default: 14, 16)\n"
            "  --galois none|autom3.2g|autom2.2g  Galois orbit filter (default: autom3.2g)\n"
            "  --streams N           Concurrent CUDA streams (default: 4)\n"
            "  --device ID           CUDA device index (default: 0)\n"
            "  --verify              Verify every emitted relation algebraically on host\n"
            "  --quiet               Suppress progress summary\n",
            prog);
}

} // namespace las_gpu_impl
using namespace las_gpu_impl;

int main(int argc, char **argv) {
    Config cfg;
    u64 lim_u64[2] = {cfg.lim[0], cfg.lim[1]};
    u64 small_lim_u64 = cfg.small_lim;
    try {
        for (int i = 1; i < argc; i++) {
            std::string a = argv[i];
            auto need = [&](const char *flag) -> std::string {
                if (i + 1 >= argc) { fprintf(stderr, "Missing argument for %s\n", flag); std::exit(1); }
                return argv[++i];
            };
            if (a == "--poly" || a == "-poly") cfg.poly_path = need("--poly");
            else if (a == "--out" || a == "-out") cfg.out_path = need("--out");
            else if (a == "--sqside" || a == "-sqside") cfg.sqside = std::stoi(need("--sqside"));
            else if (a == "--q0" || a == "-q0") cfg.q0 = std::stoull(need("--q0"));
            else if (a == "--q1" || a == "-q1") cfg.q1 = std::stoull(need("--q1"));
            else if (a == "-I" || a == "--logI") cfg.logI = std::stoi(need("-I"));
            else if (a == "--lim0" || a == "-lim0") lim_u64[0] = std::stoull(need("--lim0"));
            else if (a == "--lim1" || a == "-lim1") lim_u64[1] = std::stoull(need("--lim1"));
            else if (a == "--small-lim") small_lim_u64 = std::stoull(need("--small-lim"));
            else if (a == "--lpb0" || a == "-lpb0") cfg.lpb[0] = std::stoi(need("--lpb0"));
            else if (a == "--lpb1" || a == "-lpb1") cfg.lpb[1] = std::stoi(need("--lpb1"));
            else if (a == "--mfb0" || a == "-mfb0") cfg.mfb[0] = std::stoi(need("--mfb0"));
            else if (a == "--mfb1" || a == "-mfb1") cfg.mfb[1] = std::stoi(need("--mfb1"));
            else if (a == "--lambda0" || a == "-lambda0") cfg.lambda[0] = std::stod(need("--lambda0"));
            else if (a == "--lambda1" || a == "-lambda1") cfg.lambda[1] = std::stod(need("--lambda1"));
            else if (a == "--ncurves0" || a == "-ncurves0") cfg.ncurves[0] = std::stoi(need("--ncurves0"));
            else if (a == "--ncurves1" || a == "-ncurves1") cfg.ncurves[1] = std::stoi(need("--ncurves1"));
            else if (a == "--galois" || a == "-galois") {
                std::string g = need("--galois");
                if (g == "none") cfg.galois = GaloisMode::NONE;
                else if (g == "autom3.2g") cfg.galois = GaloisMode::AUTOM3_2G;
                else if (g == "autom2.2g") cfg.galois = GaloisMode::AUTOM2_2G;
                else { fprintf(stderr, "Unknown galois mode: %s\n", g.c_str()); return 1; }
            } else if (a == "--streams" || a == "-s") cfg.streams = std::stoi(need("--streams"));
            else if (a == "--device" || a == "-d") cfg.device_id = std::stoi(need("--device"));
            else if (a == "--verify") cfg.verify_all = true;
            else if (a == "--quiet") cfg.quiet = true;
            else { print_usage(argv[0]); return 1; }
        }
    } catch (const std::exception &e) {
        fprintf(stderr, "Invalid CLI numeric argument: %s\n", e.what());
        return 1;
    }

    if (cfg.poly_path.empty() || cfg.q0 < 2 || cfg.q1 <= cfg.q0 || cfg.q1 > (1ULL << 52)) {
        print_usage(argv[0]);
        return 1;
    }
    if (cfg.logI < 10 || cfg.logI > 17) {
        fprintf(stderr, "Unsupported -I %d (expected 10..17)\n", cfg.logI);
        return 1;
    }
    if (cfg.sqside != 0 && cfg.sqside != 1) {
        fprintf(stderr, "Unsupported --sqside %d (expected 0 or 1)\n", cfg.sqside);
        return 1;
    }
    if (small_lim_u64 < 2ULL || small_lim_u64 > (1ULL << 28)) {
        fprintf(stderr, "Unsupported --small-lim %llu (expected 2..2^28)\n", (unsigned long long)small_lim_u64);
        return 1;
    }
    cfg.small_lim = (u32)small_lim_u64;
    for (int s = 0; s < 2; s++) {
        if (lim_u64[s] < 2ULL || lim_u64[s] > (1ULL << 31)) {
            fprintf(stderr, "Unsupported --lim%d %llu (expected 2..2^31)\n", s, (unsigned long long)lim_u64[s]);
            return 1;
        }
        cfg.lim[s] = (u32)lim_u64[s];
        if (cfg.lpb[s] < 1 || cfg.lpb[s] > 63) {
            fprintf(stderr, "Unsupported --lpb%d %d (expected 1..63)\n", s, cfg.lpb[s]);
            return 1;
        }
        if (cfg.mfb[s] < 1 || cfg.mfb[s] > 127) {
            fprintf(stderr, "Unsupported --mfb%d %d (expected 1..127)\n", s, cfg.mfb[s]);
            return 1;
        }
        if (!std::isfinite(cfg.lambda[s]) || cfg.lambda[s] <= 0.0 || cfg.lambda[s] > 100.0) {
            fprintf(stderr, "Unsupported --lambda%d %g (expected finite in (0, 100])\n", s, cfg.lambda[s]);
            return 1;
        }
        if (cfg.ncurves[s] < 0) {
            fprintf(stderr, "Unsupported --ncurves%d %d (expected >= 0)\n", s, cfg.ncurves[s]);
            return 1;
        }
    }
    if (cfg.streams < 1) cfg.streams = 1;

    // Select CUDA device and opt-in dynamic shared memory (accounting for static SMEM)
    CUDA_CHECK(cudaSetDevice(cfg.device_id));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, cfg.device_id));
    int max_smem_optin = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&max_smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, cfg.device_id));
    cudaFuncAttributes k3_attr{};
    CUDA_CHECK(cudaFuncGetAttributes(&k3_attr, k_sieve_resieve_block));
    if (k3_attr.sharedSizeBytes + K3_SMEM_BYTES > (size_t)max_smem_optin) {
        fprintf(stderr, "GPU %s supports only %d B opt-in shared memory; Kernel 3 needs %zu B.\n",
                prop.name, max_smem_optin, k3_attr.sharedSizeBytes + K3_SMEM_BYTES);
        return 1;
    }
    CUDA_CHECK(cudaFuncSetAttribute(k_sieve_resieve_block,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    (int)K3_SMEM_BYTES));

    auto t_start = std::chrono::steady_clock::now();
    PolyPair pp = PolyPair::load(cfg.poly_path);
    DevicePoly dpp{};
    dpp.deg[0] = pp.deg[0]; dpp.deg[1] = pp.deg[1]; dpp.skew = pp.skew;
    for (int s = 0; s < 2; s++)
        for (int k = 0; k <= MAX_DEG; k++) { dpp.c[s][k] = pp.c[s][k]; dpp.cd[s][k] = pp.cd[s][k]; }

    int fb_threads = (int)std::max(1u, std::thread::hardware_concurrency());
    u32 max_lim = std::max(cfg.lim[0], cfg.lim[1]);
    auto all_primes = sieve_primes_upto(max_lim);
    SideFB fb[2];
    fb[0] = build_side_fb(pp, 0, cfg.lim[0], cfg.small_lim, cfg.pow_lim, all_primes, fb_threads);
    fb[1] = build_side_fb(pp, 1, cfg.lim[1], cfg.small_lim, cfg.pow_lim, all_primes, fb_threads);

    SharedDeviceFB dfb;
    dfb.init(fb);

    u32 max_slices = std::max(dfb.n_slices[0], dfb.n_slices[1]);
    if (max_slices > 4095u) {
        fprintf(stderr, "Too many FB slices (%u > 4095 max for 12-bit CoarseHit slice_id)\n", max_slices);
        dfb.destroy();
        return 1;
    }
    size_t max_smem2 = (size_t)GPU_BAND_BLOCKS * (size_t)max_slices * sizeof(u32);
    cudaFuncAttributes k2_attr{};
    CUDA_CHECK(cudaFuncGetAttributes(&k2_attr, k_scatter_fine));
    if (max_smem2 > (size_t)k2_attr.maxDynamicSharedSizeBytes) {
        if (k2_attr.sharedSizeBytes + max_smem2 > (size_t)max_smem_optin) {
            fprintf(stderr, "Too many FB slices (%u) for GPU shared memory (%d B)\n",
                    max_slices, max_smem_optin);
            dfb.destroy();
            return 1;
        }
        CUDA_CHECK(cudaFuncSetAttribute(k_scatter_fine,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        (int)max_smem2));
    }

    double t_fb = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

    std::vector<SpecialQ> sqs;
    auto push_sq = [&](u64 q_val) {
        auto rs = filter_galois_roots(find_poly_roots_mod(pp, cfg.sqside, q_val), q_val, cfg.galois);
        for (u64 r : rs) {
            QBasis qb = reduce_q_lattice(q_val, r, pp.skew);
            sqs.push_back({q_val, r, qb, compute_J_safe(qb, cfg.logI, pp.skew)});
        }
    };
    u64 q = (cfg.q0 <= 2) ? 2 : (cfg.q0 | 1ULL);
    if (cfg.q0 == 2) { push_sq(2); q = 3; }
    for (; q < cfg.q1; q += 2) {
        if (!is_prime64(q)) continue;
        push_sq(q);
    }
    std::sort(sqs.begin(), sqs.end(), [](const SpecialQ &a, const SpecialQ &b) {
        return a.J != b.J ? a.J > b.J : (a.q != b.q ? a.q < b.q : a.rho < b.rho);
    });

    if (!cfg.quiet) {
        fprintf(stderr, "# las_gpu (%s, SM %d.%d): poly=%s I=%d sqside=%d q=[%llu,%llu) sqs=%zu fb=(%u,%u) streams=%d fb=%.2fs\n",
                prop.name, prop.major, prop.minor, cfg.poly_path.c_str(), cfg.logI, cfg.sqside,
                (unsigned long long)cfg.q0, (unsigned long long)cfg.q1, sqs.size(),
                dfb.n_bfb[0], dfb.n_bfb[1], cfg.streams, t_fb);
    }

    std::vector<GpuStreamCtx> ctxs((size_t)cfg.streams);
    for (int s = 0; s < cfg.streams; s++) ctxs[(size_t)s].init(dfb, fb);

    auto t_sieve0 = std::chrono::steady_clock::now();
    std::atomic<size_t> next_sq{0};
    std::atomic<u64> tot_surv{0}, tot_pts{0};
    std::vector<std::vector<Relation>> per_stream_rels((size_t)cfg.streams);
    std::vector<std::array<u64, OV_COUNT>> per_stream_ov((size_t)cfg.streams);
    for (auto &a : per_stream_ov) a.fill(0);

    std::vector<std::thread> workers;
    workers.reserve((size_t)cfg.streams);
    for (int sid = 0; sid < cfg.streams; sid++) {
        workers.emplace_back([&, sid]() {
            CUDA_CHECK(cudaSetDevice(cfg.device_id));
            u64 l_surv = 0, l_pts = 0;
            auto &l_rels = per_stream_rels[(size_t)sid];
            u64 *l_ov = per_stream_ov[(size_t)sid].data();
            while (true) {
                size_t idx = next_sq.fetch_add(1);
                if (idx >= sqs.size()) break;
                sieve_special_q_gpu(pp, dpp, fb, dfb, cfg, sqs[idx], ctxs[(size_t)sid],
                                    l_rels, l_surv, l_pts, l_ov);
            }
            tot_surv.fetch_add(l_surv);
            tot_pts.fetch_add(l_pts);
        });
    }
    for (auto &w : workers) w.join();
    double t_sieve = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_sieve0).count();

    u64 ov_sum[OV_COUNT] = {};
    for (const auto &a : per_stream_ov) for (u32 k = 0; k < OV_COUNT; k++) ov_sum[k] += a[k];
    bool any_ov = false;
    for (u32 k = 0; k < OV_COUNT; k++) if (ov_sum[k] > 0) any_ov = true;
    if (any_ov && !cfg.quiet) {
        fprintf(stderr, "# WARNING: GPU buffer overflows detected (safe min_p fallback applied): coarse=%llu fine=%llu blk_surv=%llu stripe_surv=%llu surv_fb=%llu rel_out=%llu horiz=%llu always=%llu\n",
                (unsigned long long)ov_sum[OV_COARSE], (unsigned long long)ov_sum[OV_FINE],
                (unsigned long long)ov_sum[OV_BLK_SURV], (unsigned long long)ov_sum[OV_STRIPE_SURV],
                (unsigned long long)ov_sum[OV_SURV_FB], (unsigned long long)ov_sum[OV_REL_OUT],
                (unsigned long long)ov_sum[OV_HORIZ_BKT], (unsigned long long)ov_sum[OV_ALWAYS_BKT]);
    }

    FILE *fout = stdout;
    if (!cfg.out_path.empty()) {
        fout = std::fopen(cfg.out_path.c_str(), "w");
        if (!fout) { fprintf(stderr, "Cannot open output file: %s\n", cfg.out_path.c_str()); return 1; }
    }
    size_t total_rels = 0;
    for (int sid = 0; sid < cfg.streams; sid++) {
        for (const auto &rel : per_stream_rels[(size_t)sid]) {
            std::string line = rel.to_cado_line();
            if (std::fwrite(line.data(), 1, line.size(), fout) != line.size() || std::fputc('\n', fout) == EOF) {
                fprintf(stderr, "Error writing output relations\n");
                if (fout != stdout) std::fclose(fout);
                for (auto &c : ctxs) c.destroy();
                dfb.destroy();
                return 1;
            }
            total_rels++;
        }
    }
    if (std::fflush(fout) != 0 || std::ferror(fout)) {
        fprintf(stderr, "Error flushing output relations\n");
        if (fout != stdout) std::fclose(fout);
        for (auto &c : ctxs) c.destroy();
        dfb.destroy();
        return 1;
    }
    if (fout != stdout && std::fclose(fout) != 0) {
        fprintf(stderr, "Error closing output file: %s\n", cfg.out_path.c_str());
        for (auto &c : ctxs) c.destroy();
        dfb.destroy();
        return 1;
    }

    if (!cfg.quiet) {
        fprintf(stderr, "# Done GPU: %zu rels from %zu sqs (%.2f rel/sq, %.1fM pts, surv=%llu) in %.2fs wall (%.3f gpu-s/rel, %.1fM pts/s)\n",
                total_rels, sqs.size(), sqs.empty() ? 0.0 : (double)total_rels / (double)sqs.size(),
                (double)tot_pts.load() / 1e6, (unsigned long long)tot_surv.load(),
                t_sieve, total_rels ? t_sieve / (double)total_rels : 0.0,
                t_sieve > 0 ? (double)tot_pts.load() / (1e6 * t_sieve) : 0.0);
    }

    for (auto &c : ctxs) c.destroy();
    dfb.destroy();
    return 0;
}
