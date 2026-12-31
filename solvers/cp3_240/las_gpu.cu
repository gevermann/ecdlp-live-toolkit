// Clean-room MIT CUDA GPU v4 2D Conjugation NFS Special-q Lattice Siever (RTX 4070/4090/5090/H100).
// v4 High-Throughput Architecture:
//   - Multi-stream async special-q scheduler (default 8 streams, ~650 MB VRAM/stream at I=16).
//   - GPU-side small/medium Tier-1 prime transform (k_transform_small: zero host small-prime loop/H2D).
//   - Direct 1-level per-slice fine bucketing (k_fill_fine_slice + k_record_slice_ends):
//     deletes K2 & d_coarse completely (5x less bucket DRAM traffic, -250 MB VRAM/stream), splits
//     bucket state into 16B RO DeviceBPConst + 8B RW DeviceBPCur with cur.j >= j_end early-exit,
//     and uses warp-aggregated __match_any_sync atomics into L2-resident 8 KB d_fine_cnt[2048].
//   - 40.0 KB single-buffer SM shared-memory K3 (2 blocks/SM occupancy, zero opt-in SMEM):
//     pure-FP32 normalized segment thresholds (zero FP64 in 2048-seg loop), hoisted single-row
//     row_bonus & Tier-1a rx, 4-byte SWAR sbuf Pass-0 scan, walk-based surv_map Tier-1b resieve.
//   - Multi-stripe survivor batching (8 stripes = 512M pts/batch) feeding a 5-stage compacted GPU
//     cofactorizer with 3-limb inline-PTX Mont96 P-1/P+1 + zero-invmod Suyama-12 ECM96 for ALL
//     <=96-bit cofactors (+ 128-bit fallback for 97..127-bit) -> K4c_reduce -> K4_emit.
#include "las_gpu_kernels.h"

#include <cuda_runtime.h>
#include <array>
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

static constexpr u32 BATCH_STRIPES   = 8u;       // 8 * 64M = 512M pts/batch (1 full I=15 sq, 3 batches/I=16 sq)
static constexpr u32 MAX_BATCH_SURV  = 262144u;  // 75 MB VRAM/stream
static constexpr u32 MAX_BATCH_TASKS = 131072u;  // 34 MB VRAM/stream
static constexpr u32 MAX_BATCH_RELS  = 8192u;    // 10.6 MB VRAM/stream

// ============================================================================
// Device Helpers (SM Shared-Memory Byte Updates & Warp-Aggregated Coarse Emit)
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

__device__ __forceinline__ void emit_fine_hit(u32 *d_fine, u32 *d_fine_cnt, u32 n_blks,
                                              u32 fine_cap, u32 *d_ov, u32 blk_in_stripe,
                                              u32 local_id, u32 local_pos) {
    if (blk_in_stripe >= n_blks) return;
    const u32 lane = threadIdx.x & 31u;
    const u32 active = __activemask();
    const u32 peers = __match_any_sync(active, blk_in_stripe);
    const u32 leader = (u32)(__ffs((int)peers) - 1);
    const u32 count = (u32)__popc(peers);
    const u32 rank = (u32)__popc(peers & ((1u << lane) - 1u));
    u32 base = 0u;
    if (lane == leader) base = atomicAdd(&d_fine_cnt[blk_in_stripe], count);
    base = __shfl_sync(peers, base, (int)leader);
    const u32 slot = base + rank;
    if (slot < fine_cap) {
        d_fine[(size_t)blk_in_stripe * fine_cap + slot] = pack_fine_hit(local_id, local_pos);
    } else {
        atomicAdd(&d_ov[OV_FINE], 1u);
    }
}

// ============================================================================
// Kernel 0: GPU-side small & medium Tier-1 prime transform (once per special-q)
// Splits into d_tiny (m <= 256), d_med (256 < m <= med_lim), d_sm_horiz, d_horiz_bkt, d_always_bkt!
// ============================================================================
__global__ void k_transform_small(
    const DeviceSmallRawEntry *__restrict__ d_raw, u32 n_raw,
    QBasis qb, u64 sq_q, int side, int sqside, u32 halfW,
    DeviceSmallLatPrime *__restrict__ d_tiny, u32 *__restrict__ d_n_tiny,
    DeviceSmallLatPrime *__restrict__ d_med, u32 *__restrict__ d_n_med,
    DeviceHorizSmallPrime *__restrict__ d_sm_horiz, u32 *__restrict__ d_n_sm_horiz,
    u32 *__restrict__ d_horiz_bkt, u32 *__restrict__ d_n_horiz_bkt,
    u32 *__restrict__ d_always_bkt, u32 *__restrict__ d_n_always_bkt,
    u32 *__restrict__ d_ov)
{
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_raw) return;

    const DeviceSmallRawEntry e = d_raw[idx];
    DeviceSmallLatPrime lat{};
    int rc = gpu_transform_small_entry(e, qb, sq_q, side, sqside, halfW, lat);
    if (rc == 1) {
        if (lat.m <= GPU_TINY_LIM && !lat.need_resieve) {
            u32 s = atomicAdd(d_n_tiny, 1u);
            d_tiny[s] = lat;
        } else {
            u32 s = atomicAdd(d_n_med, 1u);
            d_med[s] = lat;
        }
    } else if (rc == 0) {
        if (e.need_resieve) {
            u32 s = atomicAdd(d_n_horiz_bkt, 1u);
            if (s < GPU_MAX_HORIZ_BKT) d_horiz_bkt[s] = e.m;
            else atomicAdd(&d_ov[OV_HORIZ_BKT], 1u);
        } else {
            u32 s = atomicAdd(d_n_sm_horiz, 1u);
            if (s < GPU_MAX_HORIZ_SM) d_sm_horiz[s] = {e.m, e.logp, {0, 0, 0}};
            else atomicAdd(&d_ov[OV_SM_HORIZ], 1u);
        }
    } else if (rc == 2) {
        if (!e.is_pow) {
            u32 s = atomicAdd(d_n_always_bkt, 1u);
            if (s < GPU_MAX_ALWAYS_BKT) d_always_bkt[s] = e.m;
            else atomicAdd(&d_ov[OV_ALWAYS_BKT], 1u);
        }
    }
}

// ============================================================================
// Kernel 1a: Transform bucket FB into split 16B RO DeviceBPConst + 8B RW DeviceBPCur
// ============================================================================
__global__ void k_transform_bps(
    const DeviceBucketFBEntry *__restrict__ d_bfb, u32 n_bfb,
    QBasis qb, u64 sq_q, int side, int sqside, u32 W, u32 halfW,
    DeviceBPConst *__restrict__ d_bp_const,
    DeviceBPCur *__restrict__ d_bp_cur,
    u32 *__restrict__ d_horiz_bkt, u32 *__restrict__ d_n_horiz,
    u32 *__restrict__ d_always_bkt, u32 *__restrict__ d_n_always,
    u32 *__restrict__ d_ov)
{
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_bfb) return;

    const DeviceBucketFBEntry e = d_bfb[idx];
    DeviceBPConst bpc;
    DeviceBPCur cur;
    int deg_kind = 0;
    gpu_transform_bucket_entry(e, qb, sq_q, side, sqside, W, halfW, bpc, cur, deg_kind);
    if (deg_kind == 1) {
        u32 s = atomicAdd(d_n_horiz, 1u);
        if (s < GPU_MAX_HORIZ_BKT) d_horiz_bkt[s] = e.p;
        else atomicAdd(&d_ov[OV_HORIZ_BKT], 1u);
    } else if (deg_kind == 2) {
        u32 s = atomicAdd(d_n_always, 1u);
        if (s < GPU_MAX_ALWAYS_BKT) d_always_bkt[s] = e.p;
        else atomicAdd(&d_ov[OV_ALWAYS_BKT], 1u);
    }
    d_bp_const[idx] = bpc;
    d_bp_cur[idx] = cur;
}

// ============================================================================
// Kernel 1b: Direct 1-level per-slice fine bucket fill (ZERO K2, ZERO d_coarse!)
// Reads 8B DeviceBPCur first -> immediate early-exit if cur.j >= j_end!
// ============================================================================
__global__ void k_fill_fine_slice(
    const DeviceBPConst *__restrict__ d_bp_const,
    DeviceBPCur *__restrict__ d_bp_cur,
    u32 sl_offset, u32 sl_count,
    int logI, u32 W, u32 halfW, u32 j_lo, u32 j_end, u64 pos_lo,
    u32 n_blks, u32 *__restrict__ d_fine, u32 *__restrict__ d_fine_cnt,
    u32 fine_cap, u32 *__restrict__ d_ov)
{
    const u32 local_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (local_id >= sl_count) return;

    const u32 idx = sl_offset + local_id;
    DeviceBPCur cur = d_bp_cur[idx];
    if (cur.j >= j_end) return;

    const DeviceBPConst bpc = d_bp_const[idx];
    const u32 mode = bpc.w0 >> 30;
    const int sh_row_to_blk = (int)GPU_BLK_BITS - logI;

    if (mode == 1u) {
        u32 x = cur.x, j = cur.j;
        const u32 a = bpc.w0 & 0x3fffffffu;
        const u32 b = bpc.w1;
        const u32 c = bpc.w2;
        const u32 d = bpc.w3;
        const u32 w_minus_a = W - a;
        const i32 a_minus_c = (i32)a - (i32)c;
        const u32 b_plus_d = b + d;
        if (sh_row_to_blk == 0) {
            while (j < j_end) {
                emit_fine_hit(d_fine, d_fine_cnt, n_blks, fine_cap, d_ov, j - j_lo, local_id, x);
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
                emit_fine_hit(d_fine, d_fine_cnt, n_blks, fine_cap, d_ov, blk, local_id, lpos);
                if (x >= c) { x -= c; j += d; }
                else if (x < w_minus_a) { x += a; j += b; }
                else { x = (u32)((i32)x + a_minus_c); j += b_plus_d; }
            }
        } else {
            const int sh_blk = logI - (int)GPU_BLK_BITS;
            while (j < j_end) {
                u32 blk = ((j - j_lo) << sh_blk) | (x >> GPU_BLK_BITS);
                emit_fine_hit(d_fine, d_fine_cnt, n_blks, fine_cap, d_ov, blk, local_id, x & GPU_BLK_MASK);
                if (x >= c) { x -= c; j += d; }
                else if (x < w_minus_a) { x += a; j += b; }
                else { x = (u32)((i32)x + a_minus_c); j += b_plus_d; }
            }
        }
        cur.x = x;
        cur.j = j;
    } else if (mode == 2u) {
        const u32 step = bpc.w0 & 0x3fffffffu;
        const u32 p = bpc.w1;
        u32 cx = cur.x, j = cur.j;
        while (j < j_end) {
            u64 row_base = (u64)j << logI;
            for (u32 x = cx; x < W; x += p) {
                u64 rel = (row_base | (u64)x) - pos_lo;
                emit_fine_hit(d_fine, d_fine_cnt, n_blks, fine_cap, d_ov,
                              (u32)(rel >> GPU_BLK_BITS), local_id, (u32)(rel & GPU_BLK_MASK));
            }
            cx += step;
            if (cx >= p) cx -= p;
            j++;
        }
        cur.x = cx;
        cur.j = j;
    } else if (mode == 3u) {
        u32 j = cur.j;
        while (j < j_end) {
            u64 rel = (((u64)j << logI) | (u64)halfW) - pos_lo;
            emit_fine_hit(d_fine, d_fine_cnt, n_blks, fine_cap, d_ov,
                          (u32)(rel >> GPU_BLK_BITS), local_id, (u32)(rel & GPU_BLK_MASK));
            j++;
        }
        cur.j = j;
    }
    d_bp_cur[idx] = cur;
}

// Coalesced per-slice fine-bucket end recorder: d_sends[si * n_blks + blk] = min(cnt, fine_cap)
__global__ void k_record_slice_ends(
    const u32 *__restrict__ d_fine_cnt,
    u32 *__restrict__ d_sends,
    u32 n_blks, u32 si, u32 fine_cap)
{
    u32 blk = blockIdx.x * blockDim.x + threadIdx.x;
    if (blk >= n_blks) return;
    u32 c = d_fine_cnt[blk];
    d_sends[(size_t)si * n_blks + blk] = (c <= fine_cap) ? c : fine_cap;
}

// ============================================================================
// Kernel 3: 40.0 KB Single-Buffer SMEM Block Sieve + s0_mask + In-SM Resieve
// 2 blocks/SM occupancy! Hoisted Tier-1a rx, FP32 seg_thr, SWAR 4B scan, surv_map walk resieve!
// ============================================================================
__device__ __forceinline__ void k3_sieve_one_side(
    u8 *sbuf, u32 *sbuf32, u32 *s_tiny_rx, u32 len, u64 gpos_lo,
    u32 j0_blk, u32 x0_blk, u32 j1_blk, u32 x1_blk,
    int logI, u32 W, bool fadd, bool single_row,
    const DeviceSmallLatPrime *d_tiny, u32 n_tiny,
    const DeviceSmallLatPrime *d_med, u32 n_med,
    const u32 *bdata, const u32 *d_sends, u32 blk, u32 n_blks,
    const DeviceSliceMeta *d_slices, u32 n_sl)
{
    const u32 tid = threadIdx.x;

    // 1. Tier-1a (tiny primes m <= 256): each thread owns a disjoint 128-byte slice -> 0 atomics!
    const u32 chunk_off = tid << 7;
    const bool active_chunk = (chunk_off < len);
    const u32 chunk_len = active_chunk ? ((len - chunk_off < 128u) ? (len - chunk_off) : 128u) : 0u;
    const u64 c_gpos = gpos_lo + chunk_off;
    const u32 j_c = (u32)(c_gpos >> logI);
    const u32 x_lo = (u32)(c_gpos & (W - 1u));
    u8 *dst = sbuf + chunk_off;

    if (single_row) {
        // Compute rx ONCE per tiny prime across the block (256x fewer 64-bit Barrett mods!)
        for (u32 base = 0; base < n_tiny; base += 256u) {
            u32 cnt = (n_tiny - base < 256u) ? (n_tiny - base) : 256u;
            if (tid < cnt) {
                const DeviceSmallLatPrime e = d_tiny[base + tid];
                s_tiny_rx[tid] = fast_mod64((u64)e.start0 + (u64)j0_blk * (u64)e.step, e.m, e.fast_inv);
            }
            __syncthreads();
            if (active_chunk) {
                if (fadd) {
                    for (u32 k = 0; k < cnt; k++) {
                        const DeviceSmallLatPrime e = d_tiny[base + k];
                        const u32 m = e.m;
                        const u8 lp = e.logp;
                        const u32 rx = s_tiny_rx[k];
                        u32 d;
                        if (rx >= x_lo) {
                            d = rx - x_lo;
                        } else {
                            u32 rem = fast_mod64((u64)(x_lo - rx), m, e.fast_inv);
                            d = rem ? (m - rem) : 0u;
                        }
                        for (u32 lx = d; lx < chunk_len; lx += m) dst[lx] += lp;
                    }
                } else {
                    for (u32 k = 0; k < cnt; k++) {
                        const DeviceSmallLatPrime e = d_tiny[base + k];
                        const u32 m = e.m;
                        const u8 lp = e.logp;
                        const u32 rx = s_tiny_rx[k];
                        u32 d;
                        if (rx >= x_lo) {
                            d = rx - x_lo;
                        } else {
                            u32 rem = fast_mod64((u64)(x_lo - rx), m, e.fast_inv);
                            d = rem ? (m - rem) : 0u;
                        }
                        for (u32 lx = d; lx < chunk_len; lx += m) {
                            u32 v = (u32)dst[lx] + (u32)lp;
                            dst[lx] = (v > 255u) ? 255u : (u8)v;
                        }
                    }
                }
            }
            __syncthreads();
        }
    } else {
        if (active_chunk) {
            if (fadd) {
                for (u32 k = 0; k < n_tiny; k++) {
                    const DeviceSmallLatPrime e = d_tiny[k];
                    const u32 m = e.m;
                    const u64 inv = e.fast_inv;
                    const u8 lp = e.logp;
                    u32 rx = fast_mod64((u64)e.start0 + (u64)j_c * (u64)e.step, m, inv);
                    u32 d;
                    if (rx >= x_lo) {
                        d = rx - x_lo;
                    } else {
                        u32 rem = fast_mod64((u64)(x_lo - rx), m, inv);
                        d = rem ? (m - rem) : 0u;
                    }
                    for (u32 lx = d; lx < chunk_len; lx += m) dst[lx] += lp;
                }
            } else {
                for (u32 k = 0; k < n_tiny; k++) {
                    const DeviceSmallLatPrime e = d_tiny[k];
                    const u32 m = e.m;
                    const u64 inv = e.fast_inv;
                    const u8 lp = e.logp;
                    u32 rx = fast_mod64((u64)e.start0 + (u64)j_c * (u64)e.step, m, inv);
                    u32 d;
                    if (rx >= x_lo) {
                        d = rx - x_lo;
                    } else {
                        u32 rem = fast_mod64((u64)(x_lo - rx), m, inv);
                        d = rem ? (m - rem) : 0u;
                    }
                    for (u32 lx = d; lx < chunk_len; lx += m) {
                        u32 v = (u32)dst[lx] + (u32)lp;
                        dst[lx] = (v > 255u) ? 255u : (u8)v;
                    }
                }
            }
        }
        __syncthreads();
    }

    // 2. Tier-1b (medium primes 256 < m <= med_lim): 1 thread per prime, division-free Barrett mod!
    if (single_row) {
        for (u32 p_idx = tid; p_idx < n_med; p_idx += blockDim.x) {
            const DeviceSmallLatPrime e = d_med[p_idx];
            const u32 m = e.m;
            const u64 inv = e.fast_inv;
            const u8 lp = e.logp;
            u32 rx = fast_mod64((u64)e.start0 + (u64)j0_blk * (u64)e.step, m, inv);
            u32 lx;
            if (rx >= x0_blk) {
                lx = rx - x0_blk;
            } else {
                u32 rem = fast_mod64((u64)(x0_blk - rx), m, inv);
                lx = rem ? (m - rem) : 0u;
            }
            if (fadd) {
                for (; lx < len; lx += m) smem_add_u8_fast(sbuf32, lx, lp);
            } else {
                for (; lx < len; lx += m) smem_sat_add_u8(sbuf32, lx, lp);
            }
        }
    } else {
        for (u32 p_idx = tid; p_idx < n_med; p_idx += blockDim.x) {
            const DeviceSmallLatPrime e = d_med[p_idx];
            const u32 m = e.m;
            const u32 stp = e.step;
            const u64 inv = e.fast_inv;
            const u8 lp = e.logp;
            u32 row_x = fast_mod64((u64)e.start0 + (u64)j0_blk * (u64)stp, m, inv);
            u32 off = 0;
            for (u32 j = j0_blk; j <= j1_blk; j++) {
                u32 x_start = (j == j0_blk) ? x0_blk : 0u;
                u32 x_end = (j == j1_blk) ? (x1_blk + 1u) : W;
                u32 x;
                if (row_x >= x_start) {
                    x = row_x;
                } else {
                    u32 rem = fast_mod64((u64)(x_start - row_x), m, inv);
                    x = x_start + (rem ? (m - rem) : 0u);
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
    }

    // 3. Tier-2 bucket slices in shared memory (transposed d_sends[si * n_blks + blk])
    u32 prev = 0;
    for (u32 si = 0; si < n_sl; si++) {
        u32 end = d_sends[(size_t)si * n_blks + blk];
        u8 lp = d_slices[si].logp;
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

__global__ __launch_bounds__(256, 2) void k_sieve_resieve_block(
    const DevicePoly *__restrict__ d_pp,
    const DeviceSieveParams *__restrict__ d_sp,
    u64 pos_lo, u64 pos_hi, u32 n_blks,
    const DeviceSmallLatPrime *__restrict__ d_tiny0, const u32 *__restrict__ d_n_tiny0,
    const DeviceSmallLatPrime *__restrict__ d_med0,  const u32 *__restrict__ d_n_med0,
    const DeviceSmallLatPrime *__restrict__ d_tiny1, const u32 *__restrict__ d_n_tiny1,
    const DeviceSmallLatPrime *__restrict__ d_med1,  const u32 *__restrict__ d_n_med1,
    const DeviceHorizSmallPrime *__restrict__ d_smh0, const u32 *__restrict__ d_n_smh0,
    const DeviceHorizSmallPrime *__restrict__ d_smh1, const u32 *__restrict__ d_n_smh1,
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
    DeviceSurvivor *__restrict__ d_surv_out, u32 *__restrict__ d_surv_cnt, u32 max_batch_surv,
    u32 *__restrict__ d_ov)
{
    extern __shared__ u64 smem_raw[]; // 39,936 B dynamic + 1,040 B static = 40.0 KB (2 blocks/SM!)
    __shared__ u32 s_n_surv;
    __shared__ u32 s_gbase;
    __shared__ double s_row_bonus;
    __shared__ u32 s_tiny_rx[256];

    const u32 blk = blockIdx.x;
    const u32 tid = threadIdx.x;
    const u64 gpos_lo = pos_lo + ((u64)blk << GPU_BLK_BITS);
    if (gpos_lo >= pos_hi) return;
    const u64 rem_pts = pos_hi - gpos_lo;
    const u32 len = (rem_pts < (u64)GPU_BLK_SIZE) ? (u32)rem_pts : GPU_BLK_SIZE;
    if (len == 0) return;

    const DevicePoly &pp = *d_pp;
    const DeviceSieveParams &sp = *d_sp;
    const int logI = sp.logI;
    const u32 W = sp.W;

    u8  *sbuf       = reinterpret_cast<u8 *>(smem_raw);
    u32 *sbuf32     = reinterpret_cast<u32 *>(smem_raw);
    u32 *s0_mask    = reinterpret_cast<u32 *>(sbuf + K3_OFF_S0_MASK);
    u8  *seg_thr    = sbuf + K3_OFF_SEG_THR;
    u16 *s_surv_pos = reinterpret_cast<u16 *>(sbuf + K3_OFF_SURV_POS);

    u32 nsmh0 = *d_n_smh0; if (nsmh0 > GPU_MAX_HORIZ_SM) nsmh0 = GPU_MAX_HORIZ_SM;
    u32 nsmh1 = *d_n_smh1; if (nsmh1 > GPU_MAX_HORIZ_SM) nsmh1 = GPU_MAX_HORIZ_SM;
    u32 nh0 = *d_n_horiz0; if (nh0 > GPU_MAX_HORIZ_BKT) nh0 = GPU_MAX_HORIZ_BKT;
    u32 nh1 = *d_n_horiz1; if (nh1 > GPU_MAX_HORIZ_BKT) nh1 = GPU_MAX_HORIZ_BKT;
    u32 na0 = *d_n_always0; if (na0 > GPU_MAX_ALWAYS_BKT) na0 = GPU_MAX_ALWAYS_BKT;
    u32 na1 = *d_n_always1; if (na1 > GPU_MAX_ALWAYS_BKT) na1 = GPU_MAX_ALWAYS_BKT;

    const u32 n_segs = (len + GPU_SEG_SIZE - 1u) >> GPU_SEG_BITS;
    const u32 j0_blk = (u32)(gpos_lo >> logI);
    const u32 x0_blk = (u32)(gpos_lo & (W - 1u));
    const u64 gpos_last = gpos_lo + (u64)(len - 1u);
    const u32 j1_blk = (u32)(gpos_last >> logI);
    const u32 x1_blk = (u32)(gpos_last & (W - 1u));
    const bool single_row = (j0_blk == j1_blk);

    // ===================== PASS 0: SIDE 0 =====================
    for (u32 w = tid; w < GPU_BLK_SIZE / 8u; w += blockDim.x) smem_raw[w] = 0ULL;
    if (tid == 0) {
        s_n_surv = 0u;
        s_gbase = 0u;
        s_row_bonus = single_row ? gpu_row_bonus_side(sp, 0, j0_blk, d_smh0, nsmh0, d_horiz0, nh0, d_always0, na0) : 0.0;
    }
    __syncthreads();

    const double hb0 = s_row_bonus;
    for (u32 seg = tid; seg < n_segs; seg += blockDim.x) {
        seg_thr[seg] = gpu_compute_one_segment_thr_side(pp, sp, 0, gpos_lo, len, seg,
                                                        d_smh0, nsmh0, d_horiz0, nh0, d_always0, na0,
                                                        single_row, hb0);
    }

    const u32 n_tiny0 = *d_n_tiny0;
    const u32 n_med0  = *d_n_med0;
    const u32 *bdata0 = d_fine0 + (size_t)blk * fine_cap0;
    k3_sieve_one_side(sbuf, sbuf32, s_tiny_rx, len, gpos_lo, j0_blk, x0_blk, j1_blk, x1_blk,
                      logI, W, sp.fast_add_ok[0] != 0, single_row,
                      d_tiny0, n_tiny0, d_med0, n_med0, bdata0, d_sends0, blk, n_blks, d_slices0, n_slices0);
    __syncthreads();

    // Side 0 vectorized 4-byte SWAR segment scan + exact FP64 point filter -> 1-bit s0_mask[seg]
    u32 local_any = 0u;
    for (u32 seg = tid; seg < n_segs; seg += blockDim.x) {
        u8 t0 = seg_thr[seg];
        u32 p0 = seg << GPU_SEG_BITS;
        u32 p1 = p0 + GPU_SEG_SIZE;
        if (p1 > len) p1 = len;
        u32 mask = 0u;
        if (p1 - p0 == 32u) {
            const u32 wbase = p0 >> 2;
            for (u32 wi = 0; wi < 8u; wi++) {
                u32 w = sbuf32[wbase + wi];
                u32 ge = swar_ge_u8x4(w, t0);
                if (ge != 0u) {
                    for (u32 bi = 0; bi < 4u; bi++) {
                        if ((ge >> (bi * 8u + 7u)) & 1u) {
                            u32 pos = p0 + (wi << 2) + bi;
                            u8 sv0 = (u8)(w >> (bi * 8u));
                            if (gpu_check_exact_point_side(pp, sp, 0, gpos_lo, pos, sv0,
                                                           d_smh0, nsmh0, d_horiz0, nh0, d_always0, na0,
                                                           single_row, hb0)) {
                                mask |= (1u << ((wi << 2) | bi));
                            }
                        }
                    }
                }
            }
        } else {
            for (u32 pos = p0; pos < p1; pos++) {
                u8 sv0 = sbuf[pos];
                if (sv0 >= t0) {
                    if (gpu_check_exact_point_side(pp, sp, 0, gpos_lo, pos, sv0,
                                                   d_smh0, nsmh0, d_horiz0, nh0, d_always0, na0,
                                                   single_row, hb0)) {
                        mask |= (1u << (pos & 31u));
                    }
                }
            }
        }
        s0_mask[seg] = mask;
        local_any |= mask;
    }
    if (!__syncthreads_or(local_any != 0u)) return;

    // ===================== PASS 1: SIDE 1 (reuses sbuf & seg_thr!) =====================
    for (u32 w = tid; w < GPU_BLK_SIZE / 8u; w += blockDim.x) smem_raw[w] = 0ULL;
    if (tid == 0) {
        s_row_bonus = single_row ? gpu_row_bonus_side(sp, 1, j0_blk, d_smh1, nsmh1, d_horiz1, nh1, d_always1, na1) : 0.0;
    }
    __syncthreads();

    const double hb1 = s_row_bonus;
    for (u32 seg = tid; seg < n_segs; seg += blockDim.x) {
        seg_thr[seg] = gpu_compute_one_segment_thr_side(pp, sp, 1, gpos_lo, len, seg,
                                                        d_smh1, nsmh1, d_horiz1, nh1, d_always1, na1,
                                                        single_row, hb1);
    }

    const u32 n_tiny1 = *d_n_tiny1;
    const u32 n_med1  = *d_n_med1;
    const u32 *bdata1 = d_fine1 + (size_t)blk * fine_cap1;
    k3_sieve_one_side(sbuf, sbuf32, s_tiny_rx, len, gpos_lo, j0_blk, x0_blk, j1_blk, x1_blk,
                      logI, W, sp.fast_add_ok[1] != 0, single_row,
                      d_tiny1, n_tiny1, d_med1, n_med1, bdata1, d_sends1, blk, n_blks, d_slices1, n_slices1);
    __syncthreads();

    // Ultra-fast sparse scan: ONLY inspect bits set in s0_mask!
    for (u32 seg = tid; seg < n_segs; seg += blockDim.x) {
        u32 m = s0_mask[seg];
        if (!m) continue;
        u8 t1 = seg_thr[seg];
        u32 base_pos = seg << GPU_SEG_BITS;
        while (m != 0u) {
            u32 bit = (u32)(__ffs((int)m) - 1);
            m &= (m - 1u);
            u32 pos = base_pos | bit;
            u8 sv1 = sbuf[pos];
            if (sv1 >= t1) {
                if (gpu_check_exact_point_side(pp, sp, 1, gpos_lo, pos, sv1,
                                               d_smh1, nsmh1, d_horiz1, nh1, d_always1, na1,
                                               single_row, hb1)) {
                    u32 slot = atomicAdd(&s_n_surv, 1u);
                    if (slot < GPU_MAX_BLK_SURV) s_surv_pos[slot] = (u16)pos;
                    else atomicAdd(&d_ov[OV_BLK_SURV], 1u);
                }
            }
        }
    }
    __syncthreads();

    u32 n_surv = s_n_surv;
    if (n_surv == 0u) return;
    if (n_surv > GPU_MAX_BLK_SURV) n_surv = GPU_MAX_BLK_SURV;

    // ===================== PASS 2: IN-SM RESIEVE (u8 surv_map in batches of 254!) =====================
    if (tid == 0) s_gbase = atomicAdd(d_surv_cnt, n_surv);
    __syncthreads();

    const u32 gbase = s_gbase;
    if (gbase >= max_batch_surv) {
        if (tid == 0) atomicAdd(&d_ov[OV_BATCH_SURV], n_surv);
        return;
    }
    u32 emit_n = n_surv;
    if (gbase + emit_n > max_batch_surv) {
        if (tid == 0) atomicAdd(&d_ov[OV_BATCH_SURV], (gbase + emit_n) - max_batch_surv);
        emit_n = max_batch_surv - gbase;
    }

    u8 *surv_map = sbuf; // 0xff = no survivor, 0..253 = batch-local survivor index!

    for (u32 b0 = 0; b0 < emit_n; b0 += GPU_RESIEVE_BATCH) {
        u32 bn = (emit_n - b0 < GPU_RESIEVE_BATCH) ? (emit_n - b0) : GPU_RESIEVE_BATCH;
        for (u32 w = tid; w < GPU_BLK_SIZE / 8u; w += blockDim.x) smem_raw[w] = ~0ULL;
        __syncthreads();

        for (u32 idx = tid; idx < bn; idx += blockDim.x) {
            u16 spos = s_surv_pos[b0 + idx];
            surv_map[spos] = (u8)idx;
            d_surv_out[gbase + b0 + idx].gpos = gpos_lo + (u64)spos;
            d_surv_out[gbase + b0 + idx].n_fb[0] = 0u;
            d_surv_out[gbase + b0 + idx].n_fb[1] = 0u;
        }
        __syncthreads();

        for (int side = 0; side < 2; side++) {
            // A. Tier-2 bucket resieve (transposed d_sends[si * n_blks + blk])
            const u32 *bdata = (side == 0) ? bdata0 : bdata1;
            const u32 *d_se  = (side == 0) ? d_sends0 : d_sends1;
            const DeviceSliceMeta *d_sl = (side == 0) ? d_slices0 : d_slices1;
            const u32 n_sl   = (side == 0) ? n_slices0 : n_slices1;
            const DeviceBucketFBEntry *d_bfb = (side == 0) ? d_bfb0 : d_bfb1;
            u32 prev = 0;
            for (u32 si = 0; si < n_sl; si++) {
                u32 end = d_se[(size_t)si * n_blks + blk];
                u32 slice_off = d_sl[si].offset;
                for (u32 k = prev + tid; k < end; k += blockDim.x) {
                    u32 fh = bdata[k];
                    u8 sid = surv_map[fh & GPU_BLK_MASK];
                    if (sid != 0xffu) {
                        u32 p = d_bfb[slice_off + (fh >> GPU_BLK_BITS)].p;
                        u32 dst = gbase + b0 + (u32)sid;
                        u32 slot = atomicAdd(&d_surv_out[dst].n_fb[side], 1u);
                        if (slot < GPU_MAX_SURV_FB) d_surv_out[dst].fb_p[side][slot] = p;
                        else atomicAdd(&d_ov[OV_SURV_FB], 1u);
                    }
                }
                prev = end;
            }

            // B. Tier-1b medium prime resieve: walk surv_map directly (O(len/m) SMEM loads, 0 per-surv mods!)
            const DeviceSmallLatPrime *d_med = (side == 0) ? d_med0 : d_med1;
            const u32 n_med = (side == 0) ? n_med0 : n_med1;
            if (single_row) {
                for (u32 p_idx = tid; p_idx < n_med; p_idx += blockDim.x) {
                    const DeviceSmallLatPrime e = d_med[p_idx];
                    if (!e.need_resieve) continue;
                    const u32 m = e.m;
                    const u64 inv = e.fast_inv;
                    u32 rx = fast_mod64((u64)e.start0 + (u64)j0_blk * (u64)e.step, m, inv);
                    u32 lx;
                    if (rx >= x0_blk) {
                        lx = rx - x0_blk;
                    } else {
                        u32 rem = fast_mod64((u64)(x0_blk - rx), m, inv);
                        lx = rem ? (m - rem) : 0u;
                    }
                    for (; lx < len; lx += m) {
                        u8 sid = surv_map[lx];
                        if (sid != 0xffu) {
                            u32 dst = gbase + b0 + (u32)sid;
                            u32 slot = atomicAdd(&d_surv_out[dst].n_fb[side], 1u);
                            if (slot < GPU_MAX_SURV_FB) d_surv_out[dst].fb_p[side][slot] = m;
                            else atomicAdd(&d_ov[OV_SURV_FB], 1u);
                        }
                    }
                }
            } else {
                for (u32 p_idx = tid; p_idx < n_med; p_idx += blockDim.x) {
                    const DeviceSmallLatPrime e = d_med[p_idx];
                    if (!e.need_resieve) continue;
                    const u32 m = e.m;
                    const u32 stp = e.step;
                    const u64 inv = e.fast_inv;
                    u32 row_x = fast_mod64((u64)e.start0 + (u64)j0_blk * (u64)stp, m, inv);
                    u32 off = 0;
                    for (u32 j = j0_blk; j <= j1_blk; j++) {
                        u32 x_start = (j == j0_blk) ? x0_blk : 0u;
                        u32 x_end = (j == j1_blk) ? (x1_blk + 1u) : W;
                        u32 x;
                        if (row_x >= x_start) {
                            x = row_x;
                        } else {
                            u32 rem = fast_mod64((u64)(x_start - row_x), m, inv);
                            x = x_start + (rem ? (m - rem) : 0u);
                        }
                        u32 row_len = x_end - x_start;
                        for (u32 lx = x - x_start; lx < row_len; lx += m) {
                            u8 sid = surv_map[off + lx];
                            if (sid != 0xffu) {
                                u32 dst = gbase + b0 + (u32)sid;
                                u32 slot = atomicAdd(&d_surv_out[dst].n_fb[side], 1u);
                                if (slot < GPU_MAX_SURV_FB) d_surv_out[dst].fb_p[side][slot] = m;
                                else atomicAdd(&d_ov[OV_SURV_FB], 1u);
                            }
                        }
                        off += row_len;
                        row_x += stp;
                        if (row_x >= m) row_x -= m;
                    }
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// Kernel 4a: Lightweight TD + Norm + Dead-Zone + PRP Filter (ZERO ECM/SQUFOF!)
// Routes into d_done_q, d_q64 (<=64b), d_q96 (65..96b -> Mont96 PTX!), d_q128 (97..127b).
// ============================================================================
__global__ __launch_bounds__(128, 4) void k_cofac_td_filter(
    const DevicePoly *__restrict__ d_pp,
    const DeviceSieveParams *__restrict__ d_sp,
    const DeviceSurvivor *__restrict__ d_surv, u32 n_surv,
    const DeviceSmallTDPrime *__restrict__ d_td_p0, const u32 *__restrict__ d_td_r0,
    const DeviceSmallTDPrime *__restrict__ d_td_p1, const u32 *__restrict__ d_td_r1,
    const u32 *__restrict__ d_horiz0, const u32 *__restrict__ d_n_horiz0,
    const u32 *__restrict__ d_horiz1, const u32 *__restrict__ d_n_horiz1,
    const u32 *__restrict__ d_always0, const u32 *__restrict__ d_n_always0,
    const u32 *__restrict__ d_always1, const u32 *__restrict__ d_n_always1,
    u32 *__restrict__ d_ov,
    DeviceCofacTask *__restrict__ d_tasks, u32 *__restrict__ d_task_cnt, u32 max_tasks,
    u32 *__restrict__ d_done_q, u32 *__restrict__ d_done_cnt,
    u32 *__restrict__ d_q64, u32 *__restrict__ d_q96, u32 *__restrict__ d_q128,
    u32 *__restrict__ d_qcnt)
{
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_surv) return;

    u32 nh0 = *d_n_horiz0; if (nh0 > GPU_MAX_HORIZ_BKT) nh0 = GPU_MAX_HORIZ_BKT;
    u32 nh1 = *d_n_horiz1; if (nh1 > GPU_MAX_HORIZ_BKT) nh1 = GPU_MAX_HORIZ_BKT;
    u32 na0 = *d_n_always0; if (na0 > GPU_MAX_ALWAYS_BKT) na0 = GPU_MAX_ALWAYS_BKT;
    u32 na1 = *d_n_always1; if (na1 > GPU_MAX_ALWAYS_BKT) na1 = GPU_MAX_ALWAYS_BKT;
    bool global_ov = ((d_ov[OV_COARSE] | d_ov[OV_FINE] | d_ov[OV_HORIZ_BKT] |
                       d_ov[OV_ALWAYS_BKT] | d_ov[OV_SM_HORIZ]) != 0u);

    DeviceCofacTask tk;
    int rc = gpu_cofac_td_filter_one(*d_pp, *d_sp, d_surv[idx], idx,
                                     d_td_p0, d_td_r0, d_td_p1, d_td_r1,
                                     d_horiz0, nh0, d_horiz1, nh1,
                                     d_always0, na0, d_always1, na1,
                                     global_ov, tk);
    if (rc == 0) return;

    u32 tid_slot = atomicAdd(d_task_cnt, 1u);
    if (tid_slot >= max_tasks) {
        atomicAdd(&d_ov[OV_TASKS], 1u);
        return;
    }
    d_tasks[tid_slot] = tk;
    if (rc == 1) {
        u32 s = atomicAdd(d_done_cnt, 1u);
        if (s < max_tasks) d_done_q[s] = tid_slot;
        else atomicAdd(&d_ov[OV_TASKS], 1u);
    } else if (rc == 2) {
        u32 s = atomicAdd(&d_qcnt[0], 1u);
        if (s < max_tasks) d_q64[s] = tid_slot;
        else atomicAdd(&d_ov[OV_TASKS], 1u);
    } else if (rc == 3) {
        u32 s = atomicAdd(&d_qcnt[1], 1u);
        if (s < max_tasks) d_q96[s] = tid_slot;
        else atomicAdd(&d_ov[OV_TASKS], 1u);
    } else if (rc == 4) {
        u32 s = atomicAdd(&d_qcnt[2], 1u);
        if (s < max_tasks) d_q128[s] = tid_slot;
        else atomicAdd(&d_ov[OV_TASKS], 1u);
    }
}

// ============================================================================
// Kernel 4b: 64-bit-Only Cofactorizer (ZERO Mont96/Mont128 registers!)
// ============================================================================
__global__ __launch_bounds__(128, 4) void k_cofac_split64(
    const DeviceSieveParams *__restrict__ d_sp,
    DeviceCofacTask *__restrict__ d_tasks,
    const u32 *__restrict__ d_in_q, u32 n_in, u32 max_tasks,
    u32 *__restrict__ d_done_q, u32 *__restrict__ d_done_cnt,
    u32 *__restrict__ d_out_q64, u32 *__restrict__ d_out_q96, u32 *__restrict__ d_out_q128,
    u32 *__restrict__ d_out_qcnt)
{
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_in) return;

    u32 task_id = d_in_q[idx];
    DeviceCofacTask tk = d_tasks[task_id];
    int rc = gpu_cofac_split64_one(tk, *d_sp);
    if (rc == 0) return;

    d_tasks[task_id] = tk;
    if (rc == 1) {
        u32 s = atomicAdd(d_done_cnt, 1u);
        if (s < max_tasks) d_done_q[s] = task_id;
    } else if (rc == 2) {
        u32 s = atomicAdd(&d_out_qcnt[0], 1u);
        if (s < max_tasks) d_out_q64[s] = task_id;
    } else if (rc == 3) {
        u32 s = atomicAdd(&d_out_qcnt[1], 1u);
        if (s < max_tasks) d_out_q96[s] = task_id;
    } else if (rc == 4) {
        u32 s = atomicAdd(&d_out_qcnt[2], 1u);
        if (s < max_tasks) d_out_q128[s] = task_id;
    }
}

// ============================================================================
// Kernel 4c96_pm1: 2x-parallel 3-limb Mont96 P-1 (method 0) & Williams P+1 (method 1)!
// Zero host sync before ECM96 waves; writes g_small directly into d_ecm_fac[t_idx]!
// ============================================================================
// Monotonic 0->nonzero relaxed GPU-scope load matching atomicCAS writes (avoids mixed-atomicity UB).
__device__ __forceinline__ unsigned long long load_ecm_fac_relaxed(const unsigned long long *ptr) {
    unsigned long long val;
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
    return val;
}

__global__ __launch_bounds__(128, 4) void k_cofac_pm1_pp1_96_wave(
    const DeviceCofacTask *__restrict__ d_tasks,
    const u32 *__restrict__ d_in_q, u32 n_in,
    unsigned long long *__restrict__ d_ecm_fac)
{
    u64 gid = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    u64 total = (u64)n_in * 2ULL;
    if (gid >= total) return;

    u32 t_idx = (u32)(gid % (u64)n_in);
    int method = (int)(gid / (u64)n_in);
    if (load_ecm_fac_relaxed(&d_ecm_fac[t_idx]) != 0ULL) return;

    const DeviceCofacTask &tk = d_tasks[d_in_q[t_idx]];
    const u128 cur = tk.rem[tk.active_side];
    u64 g_small = gpu_cofac_pm1_pp1_96_one(cur, method);
    if (g_small > 1ULL) {
        atomicCAS(&d_ecm_fac[t_idx], 0ULL, (unsigned long long)g_small);
    }
}

// ============================================================================
// Kernel 4c96_ecm: 3-limb inline-PTX Mont96 zero-invmod Suyama-12 ECM (100% lockstep!)
// Launched in 3 uniform-(B1,B2) waves: [0..2), [2..5), [5..max_nc).
// ============================================================================
__global__ __launch_bounds__(128, 4) void k_cofac_ecm96_wave(
    const DeviceSieveParams *__restrict__ d_sp,
    const DeviceCofacTask *__restrict__ d_tasks,
    const u32 *__restrict__ d_in_q, u32 n_in,
    int wave_start, int wave_curves,
    unsigned long long *__restrict__ d_ecm_fac)
{
    u64 gid = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    u64 total = (u64)n_in * (u64)wave_curves;
    if (gid >= total) return;

    u32 t_idx = (u32)(gid % (u64)n_in);
    int ci = wave_start + (int)(gid / (u64)n_in);
    if (load_ecm_fac_relaxed(&d_ecm_fac[t_idx]) != 0ULL) return;

    const DeviceCofacTask &tk = d_tasks[d_in_q[t_idx]];
    const int s = (int)tk.active_side;
    const u128 cur = tk.rem[s];
    const int max_c = gpu_ecm128_ncurves(bitlen128(cur), d_sp->lpb[s], d_sp->ncurves[s]);
    if (ci >= max_c) return;

    u64 g_small = gpu_cofac_ecm96_one_curve(cur, ci, d_sp->ecm_b1);
    if (g_small > 1ULL) {
        atomicCAS(&d_ecm_fac[t_idx], 0ULL, (unsigned long long)g_small);
    }
}

// Post-edit: removed k_cofac_rescue64_wave (measured 2.0x slower on RTX 5090 for +2.5% rels).
// ============================================================================
// Kernel 4c_pm1 (97..127-bit fallback): 128-bit P-1 + Williams P+1
// ============================================================================
__global__ __launch_bounds__(128, 3) void k_cofac_pm1_pp1_128(
    const DeviceSieveParams *__restrict__ d_sp,
    DeviceCofacTask *__restrict__ d_tasks,
    const u32 *__restrict__ d_in_q, u32 n_in, u32 max_tasks,
    u32 *__restrict__ d_done_q, u32 *__restrict__ d_done_cnt,
    u32 *__restrict__ d_out_q64, u32 *__restrict__ d_out_q96, u32 *__restrict__ d_out_q128,
    u32 *__restrict__ d_out_qcnt,
    u32 *__restrict__ d_ecm_q, u32 *__restrict__ d_ecm_cnt)
{
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_in) return;

    u32 task_id = d_in_q[idx];
    DeviceCofacTask tk = d_tasks[task_id];
    int rc = gpu_cofac_pm1_pp1_128_one(tk, *d_sp);
    if (rc == 0) return;

    if (rc == 5) {
        u32 s = atomicAdd(d_ecm_cnt, 1u);
        if (s < max_tasks) d_ecm_q[s] = task_id;
        return;
    }
    d_tasks[task_id] = tk;
    if (rc == 1) {
        u32 s = atomicAdd(d_done_cnt, 1u);
        if (s < max_tasks) d_done_q[s] = task_id;
    } else if (rc == 2) {
        u32 s = atomicAdd(&d_out_qcnt[0], 1u);
        if (s < max_tasks) d_out_q64[s] = task_id;
    } else if (rc == 3) {
        u32 s = atomicAdd(&d_out_qcnt[1], 1u);
        if (s < max_tasks) d_out_q96[s] = task_id;
    } else if (rc == 4) {
        u32 s = atomicAdd(&d_out_qcnt[2], 1u);
        if (s < max_tasks) d_out_q128[s] = task_id;
    }
}

// ============================================================================
// Kernel 4c_ecm (97..127-bit fallback): 1-thread-per-(task, curve) Suyama-128 ECM
// ============================================================================
__global__ __launch_bounds__(128, 3) void k_cofac_ecm128_wave(
    const DeviceSieveParams *__restrict__ d_sp,
    const DeviceCofacTask *__restrict__ d_tasks,
    const u32 *__restrict__ d_ecm_q, u32 n_ecm,
    int wave_start, int wave_curves,
    unsigned long long *__restrict__ d_ecm_fac)
{
    u64 gid = (u64)blockIdx.x * (u64)blockDim.x + (u64)threadIdx.x;
    u64 total = (u64)n_ecm * (u64)wave_curves;
    if (gid >= total) return;

    u32 t_idx = (u32)(gid % (u64)n_ecm);
    int ci = wave_start + (int)(gid / (u64)n_ecm);
    if (load_ecm_fac_relaxed(&d_ecm_fac[t_idx]) != 0ULL) return;

    const u32 task_id = d_ecm_q[t_idx];
    const DeviceCofacTask &tk = d_tasks[task_id];
    const int s = (int)tk.active_side;
    const u128 cur = tk.rem[s];
    const int max_c = gpu_ecm128_ncurves(bitlen128(cur), d_sp->lpb[s], d_sp->ncurves[s]);
    if (ci >= max_c) return;

    u64 g_small = gpu_cofac_ecm128_one_curve(cur, ci, d_sp->ecm_b1);
    if (g_small > 1ULL) {
        atomicCAS(&d_ecm_fac[t_idx], 0ULL, (unsigned long long)g_small);
    }
}

// ============================================================================
// Kernel 4c_reduce: Unified factor consumer for BOTH q96 and q128!
// ============================================================================
__global__ __launch_bounds__(128, 4) void k_cofac_reduce(
    const DeviceSieveParams *__restrict__ d_sp,
    DeviceCofacTask *__restrict__ d_tasks,
    const u32 *__restrict__ d_in_q, const unsigned long long *__restrict__ d_ecm_fac,
    u32 n_in, u32 max_tasks,
    u32 *__restrict__ d_done_q, u32 *__restrict__ d_done_cnt,
    u32 *__restrict__ d_out_q64, u32 *__restrict__ d_out_q96, u32 *__restrict__ d_out_q128,
    u32 *__restrict__ d_out_qcnt)
{
    u32 t_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (t_idx >= n_in) return;

    u64 g_small = (u64)d_ecm_fac[t_idx];
    if (g_small <= 1ULL) return;

    u32 task_id = d_in_q[t_idx];
    DeviceCofacTask tk = d_tasks[task_id];
    int rc = gpu_cofac_reduce128_one(tk, *d_sp, g_small);
    if (rc == 0) return;

    d_tasks[task_id] = tk;
    if (rc == 1) {
        u32 s = atomicAdd(d_done_cnt, 1u);
        if (s < max_tasks) d_done_q[s] = task_id;
    } else if (rc == 2) {
        u32 s = atomicAdd(&d_out_qcnt[0], 1u);
        if (s < max_tasks) d_out_q64[s] = task_id;
    } else if (rc == 3) {
        u32 s = atomicAdd(&d_out_qcnt[1], 1u);
        if (s < max_tasks) d_out_q96[s] = task_id;
    } else if (rc == 4) {
        u32 s = atomicAdd(&d_out_qcnt[2], 1u);
        if (s < max_tasks) d_out_q128[s] = task_id;
    }
}

// ============================================================================
// Kernel 4_emit: Re-strip & emit ONLY final smooth relations (zero stack DeviceRelation!)
// ============================================================================
__global__ __launch_bounds__(128, 4) void k_emit_relations(
    const DevicePoly *__restrict__ d_pp,
    const DeviceSieveParams *__restrict__ d_sp,
    const DeviceCofacTask *__restrict__ d_tasks,
    const DeviceSurvivor *__restrict__ d_surv,
    const u32 *__restrict__ d_done_q, u32 n_done,
    const DeviceSmallTDPrime *__restrict__ d_td_p0, const u32 *__restrict__ d_td_r0,
    const DeviceSmallTDPrime *__restrict__ d_td_p1, const u32 *__restrict__ d_td_r1,
    const u32 *__restrict__ d_horiz0, const u32 *__restrict__ d_n_horiz0,
    const u32 *__restrict__ d_horiz1, const u32 *__restrict__ d_n_horiz1,
    const u32 *__restrict__ d_always0, const u32 *__restrict__ d_n_always0,
    const u32 *__restrict__ d_always1, const u32 *__restrict__ d_n_always1,
    DeviceRelation *__restrict__ d_rels_out)
{
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_done) return;

    u32 nh0 = *d_n_horiz0; if (nh0 > GPU_MAX_HORIZ_BKT) nh0 = GPU_MAX_HORIZ_BKT;
    u32 nh1 = *d_n_horiz1; if (nh1 > GPU_MAX_HORIZ_BKT) nh1 = GPU_MAX_HORIZ_BKT;
    u32 na0 = *d_n_always0; if (na0 > GPU_MAX_ALWAYS_BKT) na0 = GPU_MAX_ALWAYS_BKT;
    u32 na1 = *d_n_always1; if (na1 > GPU_MAX_ALWAYS_BKT) na1 = GPU_MAX_ALWAYS_BKT;

    const DeviceCofacTask &tk = d_tasks[d_done_q[idx]];
    DeviceRelation &out_rel = d_rels_out[idx];
    if (!gpu_emit_relation_one(*d_pp, *d_sp, tk, d_surv[tk.surv_idx],
                               d_td_p0, d_td_r0, d_td_p1, d_td_r1,
                               d_horiz0, nh0, d_horiz1, nh1,
                               d_always0, na0, d_always1, na1,
                               out_rel)) {
        out_rel.n0 = 0xffffu;
        out_rel.n1 = 0xffffu;
    }
}

// ============================================================================
// Live GPU Inline-PTX Mont96 & ECM96 Self-Test Kernel (--self-test)
// Verifies PTX Mont96::add/sub/mul/sqr/halve/to/from bit-for-bit against Mont128
// across boundary 96-bit moduli (2^96-1, 2^95+1, 2^64+1, 3, random) + ECM96 splits.
// ============================================================================
__global__ void k_mont96_self_test(u32 *d_res) {
    // d_res[0]=fails, d_res[1]=ecm90_splits, d_res[2]=ecm96_splits, d_res[3]=pm1_splits, d_res[4]=pp1_splits
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 256u) return;

    u128 mod = 0;
    if (idx == 0u)      mod = (((u128)1 << 96) - 1);          // 2^96 - 1 (max 96-bit odd!)
    else if (idx == 1u) mod = (((u128)1 << 95) + 1);          // 2^95 + 1
    else if (idx == 2u) mod = (((u128)1 << 95) - 1);          // 2^95 - 1
    else if (idx == 3u) mod = (((u128)1 << 64) + 1);          // 2^64 + 1
    else if (idx == 4u) mod = 3;                              // smallest odd modulus
    else if (idx == 5u) mod = (((u128)1 << 96) - 17);         // 96-bit prime
    else {
        u64 s1 = (u64)idx * 0x9e3779b97f4a7c15ULL + 0xbf58476d1ce4e5b9ULL;
        s1 ^= s1 >> 30; s1 *= 0xbf58476d1ce4e5b9ULL; s1 ^= s1 >> 27;
        u64 s2 = (u64)idx * 0x94d049bb133111ebULL + 0x2545f4914f6cdd1dULL;
        s2 ^= s2 >> 30; s2 *= 0x94d049bb133111ebULL; s2 ^= s2 >> 27;
        mod = (((u128)(s1 & 0xffffffffULL) << 64) | (u128)s2) | (u128)1;
        if (idx % 3u == 0u) mod |= ((u128)1 << 95); // force 96-bit high bit set
        if (mod < 3) mod = 3;
    }

    Mont96 M96(u96::from_u128(mod), true);
    Mont128 M128(mod, true);

    // Explicitly verify M96.to(u64) including x >= mod (e.g. mod=3) and sub(0, 1) borrow case!
    const u64 probe_u64 = 12345678901234567ULL + (u64)idx;
    if (M96.from(M96.to(probe_u64)).to_u128() != ((u128)probe_u64 % mod)) {
        atomicAdd(&d_res[0], 1u); return;
    }

    u64 seed = (u64)idx * 0xd1b54a32d192ed03ULL + 123456789ULL;
    auto next_u128 = [&]() -> u128 {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        u64 hi = seed;
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        u128 v = ((u128)(hi & 0xffffffffULL) << 64) | (u128)seed;
        return v % mod;
    };

    for (int t = 0; t < 32; t++) {
        u128 a = (t == 0) ? (mod - 1) : ((t == 1) ? (u128)0 : ((t == 2) ? (u128)0 : ((t == 3) ? (u128)1 : next_u128())));
        u128 b = (t == 0) ? (mod - 1) : ((t == 1) ? (u128)1 : ((t == 2) ? (mod - 1) : ((t == 3) ? (mod - 1) : next_u128())));

        u96 a96 = M96.to_u96(u96::from_u128(a));
        u96 b96 = M96.to_u96(u96::from_u128(b));
        u128 a128 = M128.to(a);
        u128 b128 = M128.to(b);

        if (M96.from(M96.add(a96, b96)).to_u128() != M128.from(M128.add(a128, b128))) {
            atomicAdd(&d_res[0], 1u); return;
        }
        if (M96.from(M96.sub(a96, b96)).to_u128() != M128.from(M128.sub(a128, b128))) {
            atomicAdd(&d_res[0], 1u); return;
        }
        if (M96.from(M96.mul(a96, b96)).to_u128() != M128.from(M128.mul(a128, b128))) {
            atomicAdd(&d_res[0], 1u); return;
        }
        if (M96.from(M96.sqr(a96)).to_u128() != M128.from(M128.sqr(a128))) {
            atomicAdd(&d_res[0], 1u); return;
        }
        u96 h96 = M96.halve(a96);
        if (M96.from(M96.add(h96, h96)).to_u128() != a) {
            atomicAdd(&d_res[0], 1u); return;
        }
    }

    // Thread 0..23 verify live GPU ECM96 (90-bit & true 96-bit b==96!) + P-1 & P+1 splits!
    if (idx < 24u) {
        const u64 pA = 1000000007ULL; // pA + 1 is 167-smooth -> Williams P+1 splits!
        const u64 pB = 1000000009ULL; // pB - 1 is 167-smooth -> Pollard P-1 splits!
        const u64 pC = 1000000021ULL;
        u128 comp90 = (u128)pA * (u128)pB * (u128)pC;
        u64 g = gpu_cofac_ecm96_one_curve(comp90, (int)idx, 315u);
        if (g > 1ULL) {
            if (comp90 % (u128)g != 0 || (u128)g >= comp90) { atomicAdd(&d_res[0], 1u); return; }
            atomicAdd(&d_res[1], 1u);
        }
        // True 96-bit product (bitlen == 96, in (2^95, 2^96)) exercising Mont96 b>=96 path!
        const u64 q1 = 3800000003ULL;
        const u64 q2 = 3800000041ULL;
        const u64 q3 = 3800000051ULL;
        u128 comp96 = (u128)q1 * (u128)q2 * (u128)q3;
        u64 g96 = gpu_cofac_ecm96_one_curve(comp96, (int)idx, 315u);
        if (g96 > 1ULL) {
            if (comp96 % (u128)g96 != 0 || (u128)g96 >= comp96) { atomicAdd(&d_res[0], 1u); return; }
            atomicAdd(&d_res[2], 1u);
        }
        if (idx < 2u) {
            // 95-bit product: 2909907001-1 is 210-smooth (P-1), 2939006069+1 is 210-smooth w/ (2/p)=-1 (P+1)!
            const u128 comp_pm = (u128)2909907001ULL * (u128)2939006069ULL * (u128)3800000003ULL;
            u64 gp = gpu_cofac_pm1_pp1_96_one(comp_pm, (int)idx);
            if (gp > 1ULL) {
                if (comp_pm % (u128)gp != 0 || (u128)gp >= comp_pm) { atomicAdd(&d_res[0], 1u); return; }
                atomicAdd(&d_res[3 + idx], 1u);
            }
        }
    }
}

static int run_gpu_self_test(int device_id) {
    CUDA_CHECK(cudaSetDevice(device_id));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));
    u32 *d_res = nullptr;
    CUDA_CHECK(cudaMalloc(&d_res, 5 * sizeof(u32)));
    CUDA_CHECK(cudaMemset(d_res, 0, 5 * sizeof(u32)));
    k_mont96_self_test<<<2, 128>>>(d_res);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    u32 h_res[5] = {1u, 0u, 0u, 0u, 0u};
    CUDA_CHECK(cudaMemcpy(h_res, d_res, 5 * sizeof(u32), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_res));
    if (h_res[0] != 0u || h_res[1] == 0u || h_res[2] == 0u || h_res[3] == 0u || h_res[4] == 0u) {
        fprintf(stderr, "FAIL: GPU Mont96 PTX self-test failed (fails=%u ecm90=%u ecm96=%u pm1=%u pp1=%u) on %s (SM %d.%d)\n",
                h_res[0], h_res[1], h_res[2], h_res[3], h_res[4], prop.name, prop.major, prop.minor);
        return 1;
    }
    printf("[PASS] GPU inline-PTX Mont96 + ECM96 self-test passed (256 moduli x 32 ops, splits: ecm90=%u ecm96=%u pm1=%u pp1=%u) on %s (SM %d.%d)!\n",
           h_res[1], h_res[2], h_res[3], h_res[4], prop.name, prop.major, prop.minor);
    return 0;
}

// ============================================================================
// Host Driver & Multi-Stream VRAM Management
// ============================================================================
struct Config {
    std::string poly_path;
    std::string out_path;
    int sqside = 1;
    u64 q0 = 0, q1 = 0;
    int logI = 15;
    u32 lim[2] = {10000000u, 16000000u};
    u32 td_lim = GPU_TD_LIM_DEFAULT;
    u32 med_lim = GPU_MED_LIM_DEFAULT;
    u32 pow_lim = 4096u;
    int lpb[2] = {31, 32};
    int mfb[2] = {93, 96};
    double lambda[2] = {2.95, 3.00};
    double scale[2] = {GPU_LOG_SCALE, GPU_LOG_SCALE};
    int ncurves[2] = {14, 16};
    u32 ecm_b1 = 315u;
    GaloisMode galois = GaloisMode::AUTOM3_2G;
    int streams = 8;
    int device_id = 0;
    bool self_test = false;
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
    DevicePoly *d_pp = nullptr;
    DeviceBucketFBEntry *d_bfb[2] = {};
    DeviceSliceMeta *d_slices[2] = {};
    std::vector<DeviceSliceMeta> h_slices[2];
    DeviceSmallRawEntry *d_sm_raw[2] = {};
    DeviceSmallTDPrime *d_td_p[2] = {};
    u32 *d_td_r[2] = {};
    u32 n_bfb[2] = {};
    u32 n_slices[2] = {};
    u32 n_sm_raw[2] = {};
    u32 n_tiny_max[2] = {};
    u32 n_med_max[2] = {};
    u32 n_td_p[2] = {};
    u32 fine_cap[2] = {};

    void init(const DevicePoly &h_pp, const SideFB fb[2], u32 td_lim) {
        CUDA_CHECK(cudaMalloc(&d_pp, sizeof(DevicePoly)));
        CUDA_CHECK(cudaMemcpy(d_pp, &h_pp, sizeof(DevicePoly), cudaMemcpyHostToDevice));

        for (int side = 0; side < 2; side++) {
            fine_cap[side] = (u32)std::ceil(fb[side].expected_hits_per_pt * (double)GPU_BLK_SIZE * 1.50) + 4096u;
            fine_cap[side] = (fine_cap[side] + 255u) & ~255u;

            std::vector<DeviceBucketFBEntry> h_bfb;
            h_slices[side].resize(fb[side].slices.size());
            h_bfb.reserve(fb[side].bucket_fb.size());
            for (size_t si = 0; si < fb[side].slices.size(); si++) {
                const auto &sl = fb[side].slices[si];
                h_slices[side][si] = {sl.offset, sl.count, sl.logp, {0, 0, 0}};
                for (u32 k = 0; k < sl.count; k++) {
                    const auto &e = fb[side].bucket_fb[sl.offset + k];
                    h_bfb.push_back({e.p, e.r, (~0ULL) / (u64)e.p, (u16)si, (u16)k});
                }
            }
            n_bfb[side] = (u32)h_bfb.size();
            n_slices[side] = (u32)h_slices[side].size();
            CUDA_CHECK(cudaMalloc(&d_bfb[side], std::max<size_t>(1, h_bfb.size()) * sizeof(DeviceBucketFBEntry)));
            if (!h_bfb.empty())
                CUDA_CHECK(cudaMemcpy(d_bfb[side], h_bfb.data(), h_bfb.size() * sizeof(DeviceBucketFBEntry), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_slices[side], std::max<size_t>(1, h_slices[side].size()) * sizeof(DeviceSliceMeta)));
            if (!h_slices[side].empty())
                CUDA_CHECK(cudaMemcpy(d_slices[side], h_slices[side].data(), h_slices[side].size() * sizeof(DeviceSliceMeta), cudaMemcpyHostToDevice));

            // Small & medium Tier-1 raw table (transformed on GPU by k_transform_small!)
            std::vector<DeviceSmallRawEntry> h_raw;
            h_raw.reserve(fb[side].small_fb.size() + fb[side].pow_fb.size());
            u32 cnt_tiny = 0, cnt_med = 0;
            for (const auto &e : fb[side].small_fb) {
                u8 need_rs = (e.p > td_lim) ? 1 : 0;
                h_raw.push_back({e.p, e.r, (~0ULL) / (u64)e.p, e.logp, 0, need_rs, 0});
                if (e.p <= GPU_TINY_LIM && !need_rs) cnt_tiny++; else cnt_med++;
            }
            for (const auto &e : fb[side].pow_fb) {
                h_raw.push_back({e.pk, e.r, (~0ULL) / (u64)e.pk, e.logp, 1, 0, 0});
                if (e.pk <= GPU_TINY_LIM) cnt_tiny++; else cnt_med++;
            }
            n_sm_raw[side] = (u32)h_raw.size();
            n_tiny_max[side] = std::max(1u, cnt_tiny);
            n_med_max[side]  = std::max(1u, cnt_med);
            CUDA_CHECK(cudaMalloc(&d_sm_raw[side], std::max<size_t>(1, h_raw.size()) * sizeof(DeviceSmallRawEntry)));
            if (!h_raw.empty())
                CUDA_CHECK(cudaMemcpy(d_sm_raw[side], h_raw.data(), h_raw.size() * sizeof(DeviceSmallRawEntry), cudaMemcpyHostToDevice));

            // Small TD table (ONLY primes <= td_lim!)
            std::vector<DeviceSmallTDPrime> h_td_p;
            std::vector<u32> h_td_r;
            size_t i = 0;
            const auto &sfb = fb[side].small_fb;
            while (i < sfb.size() && sfb[i].p <= td_lim) {
                u32 p = sfb[i].p;
                u32 off = (u32)h_td_r.size();
                u8 proj = 0;
                while (i < sfb.size() && sfb[i].p == p) {
                    if (sfb[i].r == p) proj = 1;
                    else h_td_r.push_back(sfb[i].r);
                    i++;
                }
                h_td_p.push_back({p, (~0ULL) / (u64)p, (p & 1u) ? inv_mod_2_64((u64)p) : 0ULL,
                                  off, (u8)(h_td_r.size() - off), proj, {0, 0}});
            }
            n_td_p[side] = (u32)h_td_p.size();
            CUDA_CHECK(cudaMalloc(&d_td_p[side], std::max<size_t>(1, h_td_p.size()) * sizeof(DeviceSmallTDPrime)));
            if (!h_td_p.empty())
                CUDA_CHECK(cudaMemcpy(d_td_p[side], h_td_p.data(), h_td_p.size() * sizeof(DeviceSmallTDPrime), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_td_r[side], std::max<size_t>(1, h_td_r.size()) * sizeof(u32)));
            if (!h_td_r.empty())
                CUDA_CHECK(cudaMemcpy(d_td_r[side], h_td_r.data(), h_td_r.size() * sizeof(u32), cudaMemcpyHostToDevice));
        }
    }

    void destroy() {
        cudaFree(d_pp);
        for (int s = 0; s < 2; s++) {
            cudaFree(d_bfb[s]); cudaFree(d_slices[s]);
            cudaFree(d_sm_raw[s]);
            cudaFree(d_td_p[s]); cudaFree(d_td_r[s]);
        }
    }
};

struct GpuStreamCtx {
    cudaStream_t stream = nullptr;
    DeviceSieveParams *d_sp = nullptr;
    DeviceSieveParams *h_sp = nullptr;

    u32 *d_fine_cnt = nullptr; // 8 KB L2-resident block append cursors (2048 x u32)
    u32 *d_fine[2] = {};
    u32 *d_sends[2] = {};
    DeviceBPConst *d_bp_const[2] = {};
    DeviceBPCur *d_bp_cur[2] = {};

    DeviceSmallLatPrime *d_tiny[2] = {};
    u32 *d_n_tiny[2] = {};
    DeviceSmallLatPrime *d_med[2] = {};
    u32 *d_n_med[2] = {};
    DeviceHorizSmallPrime *d_sm_horiz[2] = {};
    u32 *d_n_sm_horiz[2] = {};
    u32 *d_horiz_bkt[2] = {};
    u32 *d_n_horiz[2] = {};
    u32 *d_always_bkt[2] = {};
    u32 *d_n_always[2] = {};

    // Batched survivor & split-queue K4 buffers
    DeviceSurvivor *d_surv = nullptr;
    u32 *d_surv_cnt = nullptr;
    DeviceCofacTask *d_tasks = nullptr;
    u32 *d_task_cnt = nullptr;
    u32 *d_done_q = nullptr;
    u32 *d_done_cnt = nullptr;
    u32 *d_q64[2] = {};
    u32 *d_q96[2] = {};
    u32 *d_q128[2] = {};
    u32 *d_qcnt[2] = {}; // 3 x u32 per buffer: [0]=q64, [1]=q96, [2]=q128
    u32 *d_ecm_q = nullptr;
    u32 *d_ecm_cnt = nullptr;
    unsigned long long *d_ecm_fac = nullptr;

    DeviceRelation *d_rels = nullptr;
    DeviceRelation *h_rels = nullptr;
    u32 *d_ov = nullptr;
    u32 *h_counts = nullptr; // pinned scratch: [0..3]=misc counts, [4..13]=OV_COUNT

    void init(const SharedDeviceFB &dfb) {
        CUDA_CHECK(cudaStreamCreate(&stream));
        CUDA_CHECK(cudaMalloc(&d_sp, sizeof(DeviceSieveParams)));
        CUDA_CHECK(cudaMallocHost(&h_sp, sizeof(DeviceSieveParams)));

        CUDA_CHECK(cudaMalloc(&d_fine_cnt, GPU_STRIPE_BLOCKS * sizeof(u32)));
        for (int s = 0; s < 2; s++) {
            CUDA_CHECK(cudaMalloc(&d_fine[s], (size_t)GPU_STRIPE_BLOCKS * dfb.fine_cap[s] * sizeof(u32)));
            CUDA_CHECK(cudaMalloc(&d_sends[s], (size_t)GPU_STRIPE_BLOCKS * std::max(1u, dfb.n_slices[s]) * sizeof(u32)));
            CUDA_CHECK(cudaMalloc(&d_bp_const[s], std::max(1u, dfb.n_bfb[s]) * sizeof(DeviceBPConst)));
            CUDA_CHECK(cudaMalloc(&d_bp_cur[s], std::max(1u, dfb.n_bfb[s]) * sizeof(DeviceBPCur)));
            CUDA_CHECK(cudaMalloc(&d_tiny[s], dfb.n_tiny_max[s] * sizeof(DeviceSmallLatPrime)));
            CUDA_CHECK(cudaMalloc(&d_n_tiny[s], sizeof(u32)));
            CUDA_CHECK(cudaMalloc(&d_med[s], dfb.n_med_max[s] * sizeof(DeviceSmallLatPrime)));
            CUDA_CHECK(cudaMalloc(&d_n_med[s], sizeof(u32)));
            CUDA_CHECK(cudaMalloc(&d_sm_horiz[s], GPU_MAX_HORIZ_SM * sizeof(DeviceHorizSmallPrime)));
            CUDA_CHECK(cudaMalloc(&d_n_sm_horiz[s], sizeof(u32)));
            CUDA_CHECK(cudaMalloc(&d_horiz_bkt[s], GPU_MAX_HORIZ_BKT * sizeof(u32)));
            CUDA_CHECK(cudaMalloc(&d_n_horiz[s], sizeof(u32)));
            CUDA_CHECK(cudaMalloc(&d_always_bkt[s], GPU_MAX_ALWAYS_BKT * sizeof(u32)));
            CUDA_CHECK(cudaMalloc(&d_n_always[s], sizeof(u32)));
        }
        CUDA_CHECK(cudaMalloc(&d_surv, MAX_BATCH_SURV * sizeof(DeviceSurvivor)));
        CUDA_CHECK(cudaMalloc(&d_surv_cnt, sizeof(u32)));
        CUDA_CHECK(cudaMalloc(&d_tasks, MAX_BATCH_TASKS * sizeof(DeviceCofacTask)));
        CUDA_CHECK(cudaMalloc(&d_task_cnt, sizeof(u32)));
        CUDA_CHECK(cudaMalloc(&d_done_q, MAX_BATCH_TASKS * sizeof(u32)));
        CUDA_CHECK(cudaMalloc(&d_done_cnt, sizeof(u32)));
        for (int b = 0; b < 2; b++) {
            CUDA_CHECK(cudaMalloc(&d_q64[b], MAX_BATCH_TASKS * sizeof(u32)));
            CUDA_CHECK(cudaMalloc(&d_q96[b], MAX_BATCH_TASKS * sizeof(u32)));
            CUDA_CHECK(cudaMalloc(&d_q128[b], MAX_BATCH_TASKS * sizeof(u32)));
            CUDA_CHECK(cudaMalloc(&d_qcnt[b], 3 * sizeof(u32)));
        }
        CUDA_CHECK(cudaMalloc(&d_ecm_q, MAX_BATCH_TASKS * sizeof(u32)));
        CUDA_CHECK(cudaMalloc(&d_ecm_cnt, sizeof(u32)));
        CUDA_CHECK(cudaMalloc(&d_ecm_fac, MAX_BATCH_TASKS * sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&d_rels, MAX_BATCH_RELS * sizeof(DeviceRelation)));
        CUDA_CHECK(cudaMallocHost(&h_rels, MAX_BATCH_RELS * sizeof(DeviceRelation)));
        CUDA_CHECK(cudaMalloc(&d_ov, OV_COUNT * sizeof(u32)));
        CUDA_CHECK(cudaMallocHost(&h_counts, (4 + OV_COUNT) * sizeof(u32)));
    }

    void destroy() {
        cudaFree(d_sp); cudaFreeHost(h_sp);
        cudaFree(d_fine_cnt);
        for (int s = 0; s < 2; s++) {
            cudaFree(d_fine[s]); cudaFree(d_sends[s]);
            cudaFree(d_bp_const[s]); cudaFree(d_bp_cur[s]);
            cudaFree(d_tiny[s]); cudaFree(d_n_tiny[s]);
            cudaFree(d_med[s]); cudaFree(d_n_med[s]);
            cudaFree(d_sm_horiz[s]); cudaFree(d_n_sm_horiz[s]);
            cudaFree(d_horiz_bkt[s]); cudaFree(d_n_horiz[s]);
            cudaFree(d_always_bkt[s]); cudaFree(d_n_always[s]);
        }
        cudaFree(d_surv); cudaFree(d_surv_cnt);
        cudaFree(d_tasks); cudaFree(d_task_cnt);
        cudaFree(d_done_q); cudaFree(d_done_cnt);
        for (int b = 0; b < 2; b++) {
            cudaFree(d_q64[b]); cudaFree(d_q96[b]);
            cudaFree(d_q128[b]); cudaFree(d_qcnt[b]);
        }
        cudaFree(d_ecm_q); cudaFree(d_ecm_cnt); cudaFree(d_ecm_fac);
        cudaFree(d_rels); cudaFreeHost(h_rels);
        cudaFree(d_ov); cudaFreeHost(h_counts);
        cudaStreamDestroy(stream);
    }
};

// Drain one accumulated batch of survivors through the 5-stage compacted K4 pipeline!
static void flush_survivor_batch_gpu(const PolyPair &pp, const SharedDeviceFB &dfb,
                                     const Config &cfg, GpuStreamCtx &ctx,
                                     std::vector<Relation> &out_rels, u64 &out_survivors,
                                     u64 ov_totals[OV_COUNT])
{
    CUDA_CHECK(cudaMemcpyAsync(&ctx.h_counts[0], ctx.d_surv_cnt, sizeof(u32), cudaMemcpyDeviceToHost, ctx.stream));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
    u32 n_surv = ctx.h_counts[0];
    if (n_surv == 0) return;
    if (n_surv > MAX_BATCH_SURV) n_surv = MAX_BATCH_SURV;
    out_survivors += n_surv;

    int cur = 0;
    CUDA_CHECK(cudaMemsetAsync(ctx.d_task_cnt, 0, sizeof(u32), ctx.stream));
    CUDA_CHECK(cudaMemsetAsync(ctx.d_done_cnt, 0, sizeof(u32), ctx.stream));
    CUDA_CHECK(cudaMemsetAsync(ctx.d_qcnt[cur], 0, 3 * sizeof(u32), ctx.stream));

    // K4a: TD + norm + PRP filter (rejects ~93%)
    u32 grid4a = (n_surv + 127u) / 128u;
    k_cofac_td_filter<<<grid4a, 128, 0, ctx.stream>>>(
        dfb.d_pp, ctx.d_sp, ctx.d_surv, n_surv,
        dfb.d_td_p[0], dfb.d_td_r[0], dfb.d_td_p[1], dfb.d_td_r[1],
        ctx.d_horiz_bkt[0], ctx.d_n_horiz[0], ctx.d_horiz_bkt[1], ctx.d_n_horiz[1],
        ctx.d_always_bkt[0], ctx.d_n_always[0], ctx.d_always_bkt[1], ctx.d_n_always[1],
        ctx.d_ov, ctx.d_tasks, ctx.d_task_cnt, MAX_BATCH_TASKS,
        ctx.d_done_q, ctx.d_done_cnt,
        ctx.d_q64[cur], ctx.d_q96[cur], ctx.d_q128[cur], ctx.d_qcnt[cur]);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpyAsync(&ctx.h_counts[0], ctx.d_qcnt[cur], 3 * sizeof(u32), cudaMemcpyDeviceToHost, ctx.stream));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
    u32 n_q64  = std::min(ctx.h_counts[0], MAX_BATCH_TASKS);
    u32 n_q96  = std::min(ctx.h_counts[1], MAX_BATCH_TASKS);
    u32 n_q128 = std::min(ctx.h_counts[2], MAX_BATCH_TASKS);

    const int max_nc = std::max(cfg.ncurves[0], cfg.ncurves[1]);
    for (int round = 0; round < 8 && (n_q64 > 0 || n_q96 > 0 || n_q128 > 0); round++) {
        int nxt = 1 - cur;
        CUDA_CHECK(cudaMemsetAsync(ctx.d_qcnt[nxt], 0, 3 * sizeof(u32), ctx.stream));

        if (n_q64 > 0) {
            u32 g64 = (n_q64 + 127u) / 128u;
            k_cofac_split64<<<g64, 128, 0, ctx.stream>>>(
                ctx.d_sp, ctx.d_tasks, ctx.d_q64[cur], n_q64, MAX_BATCH_TASKS,
                ctx.d_done_q, ctx.d_done_cnt,
                ctx.d_q64[nxt], ctx.d_q96[nxt], ctx.d_q128[nxt], ctx.d_qcnt[nxt]);
            CUDA_CHECK(cudaGetLastError());
        }

        // Fast 3-limb inline-PTX Mont96 pipeline (ZERO mid-round host syncs!)
        if (n_q96 > 0) {
            CUDA_CHECK(cudaMemsetAsync(ctx.d_ecm_fac, 0, (size_t)n_q96 * sizeof(unsigned long long), ctx.stream));
            u32 gpm96 = (u32)(((u64)n_q96 * 2ULL + 127ULL) / 128ULL);
            k_cofac_pm1_pp1_96_wave<<<gpm96, 128, 0, ctx.stream>>>(
                ctx.d_tasks, ctx.d_q96[cur], n_q96, ctx.d_ecm_fac);
            CUDA_CHECK(cudaGetLastError());
            if (max_nc > 0) {
                const int w_starts[3] = {0, 2, 5};
                const int w_ends[3]   = {std::min(2, max_nc), std::min(5, max_nc), max_nc};
                for (int wi = 0; wi < 3; wi++) {
                    int wc = w_ends[wi] - w_starts[wi];
                    if (wc <= 0) continue;
                    u64 tot_thr = (u64)n_q96 * (u64)wc;
                    u32 gecm = (u32)((tot_thr + 127ULL) / 128ULL);
                    k_cofac_ecm96_wave<<<gecm, 128, 0, ctx.stream>>>(
                        ctx.d_sp, ctx.d_tasks, ctx.d_q96[cur], n_q96,
                        w_starts[wi], wc, ctx.d_ecm_fac);
                    CUDA_CHECK(cudaGetLastError());
                }
            }
            u32 gred96 = (n_q96 + 127u) / 128u;
            k_cofac_reduce<<<gred96, 128, 0, ctx.stream>>>(
                ctx.d_sp, ctx.d_tasks, ctx.d_q96[cur], ctx.d_ecm_fac, n_q96, MAX_BATCH_TASKS,
                ctx.d_done_q, ctx.d_done_cnt,
                ctx.d_q64[nxt], ctx.d_q96[nxt], ctx.d_q128[nxt], ctx.d_qcnt[nxt]);
            CUDA_CHECK(cudaGetLastError());
        }

        // Rare 97..127-bit fallback pipeline
        if (n_q128 > 0) {
            CUDA_CHECK(cudaMemsetAsync(ctx.d_ecm_cnt, 0, sizeof(u32), ctx.stream));
            u32 g128 = (n_q128 + 127u) / 128u;
            k_cofac_pm1_pp1_128<<<g128, 128, 0, ctx.stream>>>(
                ctx.d_sp, ctx.d_tasks, ctx.d_q128[cur], n_q128, MAX_BATCH_TASKS,
                ctx.d_done_q, ctx.d_done_cnt,
                ctx.d_q64[nxt], ctx.d_q96[nxt], ctx.d_q128[nxt], ctx.d_qcnt[nxt],
                ctx.d_ecm_q, ctx.d_ecm_cnt);
            CUDA_CHECK(cudaGetLastError());

            if (max_nc > 0) {
                CUDA_CHECK(cudaMemcpyAsync(&ctx.h_counts[3], ctx.d_ecm_cnt, sizeof(u32), cudaMemcpyDeviceToHost, ctx.stream));
                CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
                u32 n_ecm = std::min(ctx.h_counts[3], MAX_BATCH_TASKS);
                if (n_ecm > 0) {
                    CUDA_CHECK(cudaMemsetAsync(ctx.d_ecm_fac, 0, (size_t)n_ecm * sizeof(unsigned long long), ctx.stream));
                    const int w_starts[3] = {0, 2, 5};
                    const int w_ends[3]   = {std::min(2, max_nc), std::min(5, max_nc), max_nc};
                    for (int wi = 0; wi < 3; wi++) {
                        int wc = w_ends[wi] - w_starts[wi];
                        if (wc <= 0) continue;
                        u64 tot_thr = (u64)n_ecm * (u64)wc;
                        u32 gecm = (u32)((tot_thr + 127ULL) / 128ULL);
                        k_cofac_ecm128_wave<<<gecm, 128, 0, ctx.stream>>>(
                            ctx.d_sp, ctx.d_tasks, ctx.d_ecm_q, n_ecm,
                            w_starts[wi], wc, ctx.d_ecm_fac);
                        CUDA_CHECK(cudaGetLastError());
                    }
                    u32 gred = (n_ecm + 127u) / 128u;
                    k_cofac_reduce<<<gred, 128, 0, ctx.stream>>>(
                        ctx.d_sp, ctx.d_tasks, ctx.d_ecm_q, ctx.d_ecm_fac, n_ecm, MAX_BATCH_TASKS,
                        ctx.d_done_q, ctx.d_done_cnt,
                        ctx.d_q64[nxt], ctx.d_q96[nxt], ctx.d_q128[nxt], ctx.d_qcnt[nxt]);
                    CUDA_CHECK(cudaGetLastError());
                }
            }
        }

        cur = nxt;
        CUDA_CHECK(cudaMemcpyAsync(&ctx.h_counts[0], ctx.d_qcnt[cur], 3 * sizeof(u32), cudaMemcpyDeviceToHost, ctx.stream));
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
        n_q64  = std::min(ctx.h_counts[0], MAX_BATCH_TASKS);
        n_q96  = std::min(ctx.h_counts[1], MAX_BATCH_TASKS);
        n_q128 = std::min(ctx.h_counts[2], MAX_BATCH_TASKS);
    }

    // Emit final smooth relations in MAX_BATCH_RELS chunks (zero drops, zero stack DeviceRelation!)
    CUDA_CHECK(cudaMemcpyAsync(&ctx.h_counts[3], ctx.d_done_cnt, sizeof(u32), cudaMemcpyDeviceToHost, ctx.stream));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
    u32 n_done_tot = ctx.h_counts[3];
    if (n_done_tot > MAX_BATCH_TASKS) {
        ov_totals[OV_REL_OUT] += (u64)(n_done_tot - MAX_BATCH_TASKS);
        n_done_tot = MAX_BATCH_TASKS;
    }
    for (u32 off = 0; off < n_done_tot; off += MAX_BATCH_RELS) {
        u32 chunk = std::min(MAX_BATCH_RELS, n_done_tot - off);
        u32 gemit = (chunk + 127u) / 128u;
        k_emit_relations<<<gemit, 128, 0, ctx.stream>>>(
            dfb.d_pp, ctx.d_sp, ctx.d_tasks, ctx.d_surv, ctx.d_done_q + off, chunk,
            dfb.d_td_p[0], dfb.d_td_r[0], dfb.d_td_p[1], dfb.d_td_r[1],
            ctx.d_horiz_bkt[0], ctx.d_n_horiz[0], ctx.d_horiz_bkt[1], ctx.d_n_horiz[1],
            ctx.d_always_bkt[0], ctx.d_n_always[0], ctx.d_always_bkt[1], ctx.d_n_always[1],
            ctx.d_rels);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(ctx.h_rels, ctx.d_rels, (size_t)chunk * sizeof(DeviceRelation),
                                   cudaMemcpyDeviceToHost, ctx.stream));
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream));

        for (u32 ri = 0; ri < chunk; ri++) {
            const DeviceRelation &dr = ctx.h_rels[ri];
            if (dr.n0 == 0xffffu || dr.n1 == 0xffffu) continue;
            Relation rel;
            rel.a = dr.a;
            rel.b = dr.b;
            rel.p0.assign(dr.p0, dr.p0 + dr.n0);
            rel.p1.assign(dr.p1, dr.p1 + dr.n1);
            if (cfg.verify_all) {
                std::string err;
                if (!verify_relation(pp, rel, cfg.lpb[0], cfg.lpb[1], &err)) {
                    fprintf(stderr, "FATAL: GPU relation failed verify_relation: %s\n", err.c_str());
                    std::exit(1);
                }
            }
            out_rels.push_back(std::move(rel));
        }
    }
}

static void sieve_special_q_gpu(const PolyPair &pp, const SideFB fb[2],
                                const SharedDeviceFB &dfb, const Config &cfg,
                                const SpecialQ &sq, GpuStreamCtx &ctx,
                                std::vector<Relation> &out_rels, u64 &out_survivors,
                                u64 &out_pts, u64 ov_totals[OV_COUNT])
{
    const u32 W = 1u << cfg.logI;
    const u32 halfW = W >> 1;
    const u32 J = sq.J;
    const u64 total_pts = (u64)W * (u64)J;
    out_pts += total_pts;
    const u32 total_blocks = (u32)((total_pts + GPU_BLK_SIZE - 1u) >> GPU_BLK_BITS);
    if (total_blocks == 0) return;

    DeviceSieveParams &sp = *ctx.h_sp;
    std::memset(&sp, 0, sizeof(sp));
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
    sp.fixed_neg_sq = (cfg.galois == GaloisMode::AUTOM2_NEG && is_autom2_neg_fixed_sq(sq.q, sq.rho)) ? 1u : 0u;
    sp.log2_sq = (sq.q > 1) ? fast_log2_pos((double)sq.q) : 0.0;

    for (int side = 0; side < 2; side++) {
        sp.lim[side] = cfg.lim[side];
        sp.lpb[side] = cfg.lpb[side];
        sp.mfb[side] = cfg.mfb[side];
        sp.lambda[side] = cfg.lambda[side];
        sp.ncurves[side] = cfg.ncurves[side];
        sp.sieve_scale[side] = cfg.scale[side];
        // +2.2 bits absorbs 0.75-scale 1.33b quantization jitter while preserving 100% CADO recall.
        double jitter = (cfg.scale[side] == GPU_LOG_SCALE) ? 2.2
            : std::max(1.86, 1.0 / cfg.scale[side] + 0.85);
        sp.slack[side] = std::min((double)cfg.mfb[side], cfg.lambda[side] * (double)cfg.lpb[side]) + jitter;
        double max_ln = max_log2_norm_upper_bound(pp, side, sq.qb, halfW, J);
        // Exact upper bound on max_p (max(1, round(scale * log2(p))) / log2(p)) across all primes p >= 2:
        // check every prime < 256 explicitly, and bound p >= 256 by scale + 0.5 / log2(256).
        const double sc = cfg.scale[side];
        double max_ratio = sc + 0.5 / 8.0;
        for (int p = 2; p < 256; p++) {
            bool is_p = (p == 2) || ((p & 1) != 0);
            for (int d = 3; is_p && d * d <= p; d += 2) if (p % d == 0) is_p = false;
            if (!is_p) continue;
            double lp = std::log2((double)p);
            double r = std::max(1.0, std::round(sc * lp)) / lp;
            if (r > max_ratio) max_ratio = r;
        }
        sp.fast_add_ok[side] = (pp.deg[side] >= 2 && max_ln * max_ratio + 2.0 <= 250.0) ? 1 : 0;
        sp.content_truncated[side] = (fb[side].content_primes.size() > GPU_MAX_CONTENT) ? 1 : 0;
        sp.n_content[side] = (u32)std::min<size_t>(fb[side].content_primes.size(), GPU_MAX_CONTENT);
        for (u32 k = 0; k < sp.n_content[side]; k++) sp.content_primes[side][k] = fb[side].content_primes[k];
        sp.n_td_primes[side] = dfb.n_td_p[side];
    }

    CUDA_CHECK(cudaMemcpyAsync(ctx.d_sp, &sp, sizeof(DeviceSieveParams), cudaMemcpyHostToDevice, ctx.stream));
    CUDA_CHECK(cudaMemsetAsync(ctx.d_ov, 0, OV_COUNT * sizeof(u32), ctx.stream));
    for (int s = 0; s < 2; s++) {
        CUDA_CHECK(cudaMemsetAsync(ctx.d_n_tiny[s], 0, sizeof(u32), ctx.stream));
        CUDA_CHECK(cudaMemsetAsync(ctx.d_n_med[s], 0, sizeof(u32), ctx.stream));
        CUDA_CHECK(cudaMemsetAsync(ctx.d_n_sm_horiz[s], 0, sizeof(u32), ctx.stream));
        CUDA_CHECK(cudaMemsetAsync(ctx.d_n_horiz[s], 0, sizeof(u32), ctx.stream));
        CUDA_CHECK(cudaMemsetAsync(ctx.d_n_always[s], 0, sizeof(u32), ctx.stream));
        if (dfb.n_sm_raw[s] > 0) {
            u32 gsm = (dfb.n_sm_raw[s] + 255u) / 256u;
            k_transform_small<<<gsm, 256, 0, ctx.stream>>>(
                dfb.d_sm_raw[s], dfb.n_sm_raw[s], sq.qb, sq.q, s, cfg.sqside, halfW,
                ctx.d_tiny[s], ctx.d_n_tiny[s], ctx.d_med[s], ctx.d_n_med[s],
                ctx.d_sm_horiz[s], ctx.d_n_sm_horiz[s],
                ctx.d_horiz_bkt[s], ctx.d_n_horiz[s],
                ctx.d_always_bkt[s], ctx.d_n_always[s], ctx.d_ov);
            CUDA_CHECK(cudaGetLastError());
        }
    }

    u32 blocks_per_row = (W >= GPU_BLK_SIZE) ? (W >> GPU_BLK_BITS) : 1u;
    u32 stripe_blks = (total_blocks <= GPU_STRIPE_BLOCKS) ? total_blocks : GPU_STRIPE_BLOCKS;
    if (total_blocks > GPU_STRIPE_BLOCKS) {
        if (stripe_blks % blocks_per_row != 0) stripe_blks -= (stripe_blks % blocks_per_row);
        if (stripe_blks < blocks_per_row) stripe_blks = blocks_per_row;
    }

    for (int side = 0; side < 2; side++) {
        if (dfb.n_bfb[side] == 0) continue;
        u32 grid = (dfb.n_bfb[side] + 255u) / 256u;
        k_transform_bps<<<grid, 256, 0, ctx.stream>>>(
            dfb.d_bfb[side], dfb.n_bfb[side], sq.qb, sq.q, side, cfg.sqside, W, halfW,
            ctx.d_bp_const[side], ctx.d_bp_cur[side],
            ctx.d_horiz_bkt[side], ctx.d_n_horiz[side],
            ctx.d_always_bkt[side], ctx.d_n_always[side], ctx.d_ov);
        CUDA_CHECK(cudaGetLastError());
    }

    CUDA_CHECK(cudaMemsetAsync(ctx.d_surv_cnt, 0, sizeof(u32), ctx.stream));
    u32 stripes_in_batch = 0;

    for (u32 blk_base = 0; blk_base < total_blocks; blk_base += stripe_blks) {
        u32 n_blks = std::min(stripe_blks, total_blocks - blk_base);
        u64 pos_lo = (u64)blk_base << GPU_BLK_BITS;
        u64 pos_hi = std::min(total_pts, (u64)(blk_base + n_blks) << GPU_BLK_BITS);
        u32 j_lo = (u32)(pos_lo >> cfg.logI);
        u32 j_end = (u32)((pos_hi + W - 1u) >> cfg.logI);
        u32 grid_rec = (n_blks + 255u) / 256u;

        // K1: Direct 1-level per-slice fine bucket fill (ZERO K2, ZERO d_coarse!)
        for (int side = 0; side < 2; side++) {
            if (dfb.n_bfb[side] == 0 || dfb.n_slices[side] == 0) continue;
            CUDA_CHECK(cudaMemsetAsync(ctx.d_fine_cnt, 0, (size_t)n_blks * sizeof(u32), ctx.stream));
            for (u32 si = 0; si < dfb.n_slices[side]; si++) {
                const DeviceSliceMeta &sl = dfb.h_slices[side][si];
                if (sl.count > 0) {
                    u32 grid_sl = (sl.count + 255u) / 256u;
                    k_fill_fine_slice<<<grid_sl, 256, 0, ctx.stream>>>(
                        ctx.d_bp_const[side], ctx.d_bp_cur[side], sl.offset, sl.count,
                        cfg.logI, W, halfW, j_lo, j_end, pos_lo,
                        n_blks, ctx.d_fine[side], ctx.d_fine_cnt, dfb.fine_cap[side], ctx.d_ov);
                    CUDA_CHECK(cudaGetLastError());
                }
                k_record_slice_ends<<<grid_rec, 256, 0, ctx.stream>>>(
                    ctx.d_fine_cnt, ctx.d_sends[side], n_blks, si, dfb.fine_cap[side]);
                CUDA_CHECK(cudaGetLastError());
            }
        }

        // K3: 40.0 KB single-buffer SMEM block sieve + resieve (appends directly into batched d_surv!)
        k_sieve_resieve_block<<<n_blks, 256, K3_SMEM_BYTES, ctx.stream>>>(
            dfb.d_pp, ctx.d_sp, pos_lo, pos_hi, n_blks,
            ctx.d_tiny[0], ctx.d_n_tiny[0], ctx.d_med[0], ctx.d_n_med[0],
            ctx.d_tiny[1], ctx.d_n_tiny[1], ctx.d_med[1], ctx.d_n_med[1],
            ctx.d_sm_horiz[0], ctx.d_n_sm_horiz[0], ctx.d_sm_horiz[1], ctx.d_n_sm_horiz[1],
            ctx.d_horiz_bkt[0], ctx.d_n_horiz[0], ctx.d_horiz_bkt[1], ctx.d_n_horiz[1],
            ctx.d_always_bkt[0], ctx.d_n_always[0], ctx.d_always_bkt[1], ctx.d_n_always[1],
            ctx.d_fine[0], ctx.d_sends[0], dfb.fine_cap[0], dfb.d_slices[0], dfb.n_slices[0], dfb.d_bfb[0],
            ctx.d_fine[1], ctx.d_sends[1], dfb.fine_cap[1], dfb.d_slices[1], dfb.n_slices[1], dfb.d_bfb[1],
            ctx.d_surv, ctx.d_surv_cnt, MAX_BATCH_SURV, ctx.d_ov);
        CUDA_CHECK(cudaGetLastError());

        stripes_in_batch++;
        bool is_last_stripe = (blk_base + stripe_blks >= total_blocks);
        if (stripes_in_batch >= BATCH_STRIPES || is_last_stripe) {
            flush_survivor_batch_gpu(pp, dfb, cfg, ctx, out_rels, out_survivors, ov_totals);
            stripes_in_batch = 0;
            if (!is_last_stripe) {
                CUDA_CHECK(cudaMemsetAsync(ctx.d_surv_cnt, 0, sizeof(u32), ctx.stream));
            }
        }
    }

    CUDA_CHECK(cudaMemcpyAsync(&ctx.h_counts[4], ctx.d_ov, OV_COUNT * sizeof(u32), cudaMemcpyDeviceToHost, ctx.stream));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
    for (u32 k = 0; k < OV_COUNT; k++) ov_totals[k] += ctx.h_counts[4 + k];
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
            "  --small-lim N         Small TD prime cutoff (default: 2048)\n"
            "  --med-lim N           Tier-1b direct-sieve cutoff (default: 32768)\n"
            "  --lpb0 N --lpb1 N     Large prime bit bounds (default: 31, 32)\n"
            "  --mfb0 N --mfb1 N     Cofactor max bit bounds (default: 93, 96)\n"
            "  --lambda0 F --lambda1 F Threshold multipliers (default: 2.95, 3.00)\n"
            "  --scale0 F --scale1 F Log-norm sieve scale per side in [0.5, 2.0] (default: 0.75, 0.75)\n"
            "  --ncurves0 N --ncurves1 N ECM curve counts (default: 14, 16)\n"
            "  --galois none|autom3.2g|autom2.2g|autom2-neg  Galois orbit filter (default: autom3.2g; autom2.2g=-1/x, autom2-neg=-x / CADO autom2.2)\n"
            "  --streams N           Concurrent CUDA streams (default: 8)\n"
            "  --device ID           CUDA device index (default: 0)\n"
            "  --self-test           Run live GPU Mont96 PTX & ECM96 self-test and exit\n"
            "  --verify              Verify every emitted relation algebraically on host\n"
            "  --quiet               Suppress progress summary\n",
            prog);
}

} // namespace las_gpu_impl
using namespace las_gpu_impl;

int main(int argc, char **argv) {
    Config cfg;
    u64 lim_u64[2] = {cfg.lim[0], cfg.lim[1]};
    u64 td_lim_u64 = cfg.td_lim;
    u64 med_lim_u64 = cfg.med_lim;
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
            else if (a == "--small-lim") td_lim_u64 = std::stoull(need("--small-lim"));
            else if (a == "--med-lim") med_lim_u64 = std::stoull(need("--med-lim"));
            else if (a == "--lpb0" || a == "-lpb0") cfg.lpb[0] = std::stoi(need("--lpb0"));
            else if (a == "--lpb1" || a == "-lpb1") cfg.lpb[1] = std::stoi(need("--lpb1"));
            else if (a == "--mfb0" || a == "-mfb0") cfg.mfb[0] = std::stoi(need("--mfb0"));
            else if (a == "--mfb1" || a == "-mfb1") cfg.mfb[1] = std::stoi(need("--mfb1"));
            else if (a == "--lambda0" || a == "-lambda0") cfg.lambda[0] = std::stod(need("--lambda0"));
            else if (a == "--lambda1" || a == "-lambda1") cfg.lambda[1] = std::stod(need("--lambda1"));
            else if (a == "--scale0") cfg.scale[0] = std::stod(need("--scale0"));
            else if (a == "--scale1") cfg.scale[1] = std::stod(need("--scale1"));
            else if (a == "--ncurves0" || a == "-ncurves0") cfg.ncurves[0] = std::stoi(need("--ncurves0"));
            else if (a == "--ncurves1" || a == "-ncurves1") cfg.ncurves[1] = std::stoi(need("--ncurves1"));
            else if (a == "--galois" || a == "-galois") {
                std::string g = need("--galois");
                if (g == "none") cfg.galois = GaloisMode::NONE;
                else if (g == "autom3.2g") cfg.galois = GaloisMode::AUTOM3_2G;
                else if (g == "autom2.2g") cfg.galois = GaloisMode::AUTOM2_2G;
                else if (g == "autom2-neg") cfg.galois = GaloisMode::AUTOM2_NEG;
                else { fprintf(stderr, "Unknown galois mode: %s\n", g.c_str()); return 1; }
            } else if (a == "--streams" || a == "-s") cfg.streams = std::stoi(need("--streams"));
            else if (a == "--device" || a == "-d") cfg.device_id = std::stoi(need("--device"));
            else if (a == "--self-test") cfg.self_test = true;
            else if (a == "--verify") cfg.verify_all = true;
            else if (a == "--quiet") cfg.quiet = true;
            else { print_usage(argv[0]); return 1; }
        }
    } catch (const std::exception &e) {
        fprintf(stderr, "Invalid CLI numeric argument: %s\n", e.what());
        return 1;
    }

    if (cfg.self_test) {
        return run_gpu_self_test(cfg.device_id);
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
    if (td_lim_u64 < 2ULL || td_lim_u64 > (1ULL << 20)) {
        fprintf(stderr, "Unsupported --small-lim %llu (expected 2..2^20)\n", (unsigned long long)td_lim_u64);
        return 1;
    }
    if (med_lim_u64 < td_lim_u64 || med_lim_u64 > (1ULL << 20)) {
        fprintf(stderr, "Unsupported --med-lim %llu (expected --small-lim..2^20)\n", (unsigned long long)med_lim_u64);
        return 1;
    }
    cfg.td_lim = (u32)td_lim_u64;
    cfg.med_lim = (u32)med_lim_u64;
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
        if (!std::isfinite(cfg.scale[s]) || cfg.scale[s] < 0.5 || cfg.scale[s] > 2.0) {
            fprintf(stderr, "Unsupported --scale%d %g (expected finite in [0.5, 2.0])\n", s, cfg.scale[s]);
            return 1;
        }
        if (cfg.ncurves[s] < 0 || cfg.ncurves[s] > 1024) {
            fprintf(stderr, "Unsupported --ncurves%d %d (expected 0..1024)\n", s, cfg.ncurves[s]);
            return 1;
        }
    }
    if (cfg.streams < 1) cfg.streams = 1;

    // Select CUDA device and verify SMEM (K3 is 40.0 KB total -> fits 2 blocks/SM without opt-in!)
    CUDA_CHECK(cudaSetDevice(cfg.device_id));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, cfg.device_id));
    int max_smem_optin = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&max_smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, cfg.device_id));
    cudaFuncAttributes k3_attr{};
    CUDA_CHECK(cudaFuncGetAttributes(&k3_attr, k_sieve_resieve_block));
    if (K3_SMEM_BYTES > (size_t)k3_attr.maxDynamicSharedSizeBytes) {
        if (k3_attr.sharedSizeBytes + K3_SMEM_BYTES > (size_t)max_smem_optin) {
            fprintf(stderr, "GPU %s supports only %d B opt-in SMEM; Kernel 3 needs %zu B.\n",
                    prop.name, max_smem_optin, k3_attr.sharedSizeBytes + K3_SMEM_BYTES);
            return 1;
        }
        CUDA_CHECK(cudaFuncSetAttribute(k_sieve_resieve_block,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        (int)K3_SMEM_BYTES));
    }

    auto t_start = std::chrono::steady_clock::now();
    PolyPair pp = PolyPair::load(cfg.poly_path);
    DevicePoly h_dpp = make_device_poly(pp);

    int fb_threads = (int)std::max(1u, std::thread::hardware_concurrency());
    u32 max_lim = std::max(cfg.lim[0], cfg.lim[1]);
    auto all_primes = sieve_primes_upto(max_lim);
    SideFB fb[2];
    fb[0] = build_side_fb(pp, 0, cfg.lim[0], std::min(cfg.med_lim, cfg.lim[0]), cfg.pow_lim, all_primes, fb_threads, cfg.scale[0]);
    fb[1] = build_side_fb(pp, 1, cfg.lim[1], std::min(cfg.med_lim, cfg.lim[1]), cfg.pow_lim, all_primes, fb_threads, cfg.scale[1]);

    SharedDeviceFB dfb;
    dfb.init(h_dpp, fb, cfg.td_lim);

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

    // Auto-cap streams to fit safely within available VRAM (~85% of free VRAM)
    size_t per_stream_bytes =
        (size_t)GPU_STRIPE_BLOCKS * ((size_t)dfb.fine_cap[0] + (size_t)dfb.fine_cap[1]) * sizeof(u32) +
        (size_t)GPU_STRIPE_BLOCKS * ((size_t)std::max(1u, dfb.n_slices[0]) + (size_t)std::max(1u, dfb.n_slices[1])) * sizeof(u32) +
        ((size_t)dfb.n_bfb[0] + (size_t)dfb.n_bfb[1]) * (sizeof(DeviceBPConst) + sizeof(DeviceBPCur)) +
        ((size_t)dfb.n_tiny_max[0] + (size_t)dfb.n_tiny_max[1] + (size_t)dfb.n_med_max[0] + (size_t)dfb.n_med_max[1]) * sizeof(DeviceSmallLatPrime) +
        (size_t)MAX_BATCH_SURV * sizeof(DeviceSurvivor) +
        (size_t)MAX_BATCH_TASKS * (sizeof(DeviceCofacTask) + 9 * sizeof(u32) + sizeof(unsigned long long)) +
        (size_t)MAX_BATCH_RELS * sizeof(DeviceRelation) + (32ULL << 20);
    size_t free_vram = 0, total_vram = 0;
    if (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess && free_vram > (256ULL << 20)) {
        size_t usable = (free_vram * 85ULL) / 100ULL;
        int max_fit = (int)std::max<size_t>(1, usable / std::max<size_t>(1, per_stream_bytes));
        if (cfg.streams > max_fit) {
            if (!cfg.quiet) {
                fprintf(stderr, "# Auto-capping --streams %d -> %d to fit %.1f GB free VRAM (%.0f MB/stream)\n",
                        cfg.streams, max_fit, (double)free_vram / (1024.0 * 1024.0 * 1024.0),
                        (double)per_stream_bytes / (1024.0 * 1024.0));
            }
            cfg.streams = max_fit;
        }
    }

    if (!cfg.quiet) {
        fprintf(stderr, "# las_gpu v4 (%s, SM %d.%d): poly=%s I=%d sqside=%d q=[%llu,%llu) sqs=%zu fb_bkt=(%u,%u) sm=(%u,%u) sl=(%u,%u) streams=%d fb=%.2fs\n",
                prop.name, prop.major, prop.minor, cfg.poly_path.c_str(), cfg.logI, cfg.sqside,
                (unsigned long long)cfg.q0, (unsigned long long)cfg.q1, sqs.size(),
                dfb.n_bfb[0], dfb.n_bfb[1], dfb.n_sm_raw[0], dfb.n_sm_raw[1],
                dfb.n_slices[0], dfb.n_slices[1], cfg.streams, t_fb);
    }

    std::vector<GpuStreamCtx> ctxs((size_t)cfg.streams);
    for (int s = 0; s < cfg.streams; s++) ctxs[(size_t)s].init(dfb);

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
                sieve_special_q_gpu(pp, fb, dfb, cfg, sqs[idx], ctxs[(size_t)sid],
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
        fprintf(stderr, "# WARNING: GPU buffer overflows detected (safe min_p fallback applied): coarse=%llu fine=%llu blk_surv=%llu batch_surv=%llu surv_fb=%llu rel_out=%llu horiz=%llu always=%llu sm_horiz=%llu tasks=%llu\n",
                (unsigned long long)ov_sum[OV_COARSE], (unsigned long long)ov_sum[OV_FINE],
                (unsigned long long)ov_sum[OV_BLK_SURV], (unsigned long long)ov_sum[OV_BATCH_SURV],
                (unsigned long long)ov_sum[OV_SURV_FB], (unsigned long long)ov_sum[OV_REL_OUT],
                (unsigned long long)ov_sum[OV_HORIZ_BKT], (unsigned long long)ov_sum[OV_ALWAYS_BKT],
                (unsigned long long)ov_sum[OV_SM_HORIZ], (unsigned long long)ov_sum[OV_TASKS]);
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
