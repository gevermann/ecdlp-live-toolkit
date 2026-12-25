// Clean-room MIT CUDA 4D special-q lattice line-sieve for MNT4-126 Stage-5B descent & table harvesting.
// 1:1 port of sieve4d.metal: each threadblock owns one (i2, i3) plane and sweeps i1 in [i1_start, H1-1]
// using on-chip shared memory and register-resident uint16_t ideal strides.
//
// Build (via Makefile):
//   make -C solvers/mnt4_126 USE_CUDA=1 SM=120
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <vector>

using u8  = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using i64 = int64_t;

struct ProjIdeal {
    u32 ell;
    u32 s1;
    u32 s2;
    u32 s3;
    u32 lg;
};

struct Sieve4DParams {
    i64 B[16];
    int H0;
    int H1;
    int H2;
    int H3;
    int L0;
    u32 n_pg;
    u32 n_pf;
    u32 thresh_g;
    u32 thresh_f;
    u32 max_out;
    u32 n_planes;
};

struct Sieve4DCand {
    int score;
    float lg_ng;
    float lg_nf;
    int pad;
    i64 c0;
    i64 c1;
    i64 d0;
    i64 d1;
};

__device__ __forceinline__ u32 gcd_u32(u32 a, u32 b) {
    while (b != 0u) {
        u32 t = a % b;
        a = b;
        b = t;
    }
    return a;
}

__device__ __forceinline__ u64 gcd_u64(u64 a, u64 b) {
    while (b != 0ULL) {
        u64 t = a % b;
        a = b;
        b = t;
    }
    return a;
}

__device__ __forceinline__ float norm_log2_penalty(i64 c0, i64 c1, i64 d0, i64 d1, float &out_lg_ng, float &out_lg_nf) {
    float fc0 = (float)c0, fc1 = (float)c1;
    float fd0 = (float)d0, fd1 = (float)d1;
    float mc = fmaxf(fabsf(fc0), fabsf(fc1));
    if (mc < 1.0f) mc = 1.0f;
    int ec = (int)floorf(log2f(mc));
    float sc = exp2f((float)(-ec));
    float cc0 = fc0 * sc, cc1 = fc1 * sc;
    float a02_0 = cc0 * cc0 + 7.0f * cc1 * cc1;
    float a02_1 = 2.0f * cc0 * cc1 + cc1 * cc1;

    float md = fmaxf(fabsf(fd0), fabsf(fd1));
    if (md < 1.0f) md = 1.0f;
    int ed = (int)floorf(log2f(md));
    float sd = exp2f((float)(-ed));
    float dd0 = fd0 * sd, dd1 = fd1 * sd;
    float a12_0 = dd0 * dd0 + 7.0f * dd1 * dd1;
    float a12_1 = 2.0f * dd0 * dd1 + dd1 * dd1;
    float t0 = 17.0f * a12_0 - 35.0f * a12_1;
    float t1 = 12.0f * a12_1 - 5.0f * a12_0;

    // |X_PARAM| = 8261653936315654576 = 1.7914606292... * 2^62
    const float NEG_X_MANT = 1.79146063f;
    int eg_a = 2 * ec;
    int eg_b = 2 * ed + 62;
    int eg = max(eg_a, eg_b);
    float sa_g = exp2f((float)(eg_a - eg));
    float sb_g = exp2f((float)(eg_b - eg)) * NEG_X_MANT;
    float g0 = a02_0 * sa_g + t0 * sb_g;
    float g1 = a02_1 * sa_g + t1 * sb_g;
    float ng_m = fabsf(g0 * g0 + g0 * g1 - 7.0f * g1 * g1);
    float lg_ng = (ng_m > 1e-30f) ? (2.0f * (float)eg + log2f(ng_m)) : 0.0f;

    int ef = max(2 * ec, 2 * ed);
    float sa_f = exp2f((float)(2 * ec - ef));
    float sb_f = exp2f((float)(2 * ed - ef));
    float u0 = a02_0 * sa_f, u1 = a02_1 * sa_f;
    float v0 = t0 * sb_f,    v1 = t1 * sb_f;
    float a4_0 = u0 * u0 + 7.0f * u1 * u1;
    float a4_1 = 2.0f * u0 * u1 + u1 * u1;
    float m0 = u0 * v0 + 7.0f * u1 * v1;
    float m1 = u0 * v1 + u1 * v0 + u1 * v1;
    float t2_0 = v0 * v0 + 7.0f * v1 * v1;
    float t2_1 = 2.0f * v0 * v1 + v1 * v1;
    float f0 = a4_0 + m0 + t2_0;
    float f1 = a4_1 + m1 + t2_1;
    float nf_m = fabsf(f0 * f0 + f0 * f1 - 7.0f * f1 * f1);
    float lg_nf = (nf_m > 1e-30f) ? (4.0f * (float)ef + log2f(nf_m)) : 0.0f;
    out_lg_ng = lg_ng;
    out_lg_nf = lg_nf;
    return lg_ng + lg_nf;
}

__global__ void sieve4d_kernel(
    const ProjIdeal *__restrict__ pg,
    const ProjIdeal *__restrict__ pf,
    Sieve4DParams P,
    Sieve4DCand *__restrict__ out_cands,
    u32 *__restrict__ out_cnt
) {
    const u32 tgid = blockIdx.x;
    const u32 tid  = threadIdx.x;
    if (tgid >= P.n_planes) return;

    int i2, i3;
    if ((int)tgid < P.H2) {
        i3 = 0;
        i2 = (int)tgid;
    } else {
        int rem = (int)tgid - P.H2;
        int span2 = 2 * P.H2;
        i3 = 1 + rem / span2;
        i2 = (rem % span2) - P.H2;
    }
    int i1_start = (i3 == 0 && i2 == 0) ? 0 : -P.H1;

    __shared__ u32 sg[1024];
    __shared__ u32 sf[1024];
    __shared__ u32 any_hit;

    u16 ell_g[16], s1_g[16], idx_g[16];
    u8  lg_g[16];
    u32 n_mine = 0u;
    for (u32 k = tid; k < P.n_pg && n_mine < 16u; k += 256u) {
        ProjIdeal sp = pg[k];
        if (sp.ell == 0u) continue;
        u32 s1 = (sp.s1 >= sp.ell) ? (sp.s1 % sp.ell) : sp.s1;
        i64 r = (i64)s1 * i1_start + (i64)sp.s2 * i2 + (i64)sp.s3 * i3 + P.H0;
        i64 rem = r % (i64)sp.ell;
        if (rem < 0) rem += (i64)sp.ell;
        ell_g[n_mine] = (u16)sp.ell;
        s1_g[n_mine]  = (u16)s1;
        idx_g[n_mine] = (u16)rem;
        lg_g[n_mine]  = (u8)sp.lg;
        n_mine++;
    }

    u16 ell_f[16], s1_f[16], idx_f[16];
    u8  lg_f[16];
    u32 n_mine_f = 0u;
    u32 eff_pf = (P.thresh_f > 0u) ? min(P.n_pf, 4096u) : 0u;
    for (u32 k = tid; k < eff_pf && n_mine_f < 16u; k += 256u) {
        ProjIdeal sp = pf[k];
        if (sp.ell == 0u) continue;
        u32 s1 = (sp.s1 >= sp.ell) ? (sp.s1 % sp.ell) : sp.s1;
        i64 r = (i64)s1 * i1_start + (i64)sp.s2 * i2 + (i64)sp.s3 * i3 + P.H0;
        i64 rem = r % (i64)sp.ell;
        if (rem < 0) rem += (i64)sp.ell;
        ell_f[n_mine_f] = (u16)sp.ell;
        s1_f[n_mine_f]  = (u16)s1;
        idx_f[n_mine_f] = (u16)rem;
        lg_f[n_mine_f]  = (u8)sp.lg;
        n_mine_f++;
    }

    const u32 L0 = (u32)P.L0;
    for (int i1 = i1_start; i1 < P.H1; i1++) {
        for (u32 pos = tid; pos < L0; pos += 256u) sg[pos] = 0u;
        if (tid == 0u) any_hit = 0u;
        __syncthreads();

        for (u32 m = 0u; m < n_mine; m++) {
            u32 ell = (u32)ell_g[m];
            u32 idx = (u32)idx_g[m];
            u32 lg  = (u32)lg_g[m];
            if (ell < L0) {
                for (u32 pos = idx; pos < L0; pos += ell) atomicAdd(&sg[pos], lg);
            } else if (idx < L0) {
                atomicAdd(&sg[idx], lg);
            }
            idx += (u32)s1_g[m];
            if (idx >= ell) idx -= ell;
            idx_g[m] = (u16)idx;
        }
        __syncthreads();

        for (u32 pos = tid; pos < L0; pos += 256u) {
            if (sg[pos] >= P.thresh_g) any_hit = 1u;
        }
        __syncthreads();

        bool hit = (any_hit != 0u);
        if (eff_pf > 0u) {
            if (hit) {
                for (u32 pos = tid; pos < L0; pos += 256u) sf[pos] = 0u;
                __syncthreads();
                for (u32 m = 0u; m < n_mine_f; m++) {
                    u32 ell = (u32)ell_f[m];
                    u32 idx = (u32)idx_f[m];
                    u32 lg  = (u32)lg_f[m];
                    if (ell < L0) {
                        for (u32 pos = idx; pos < L0; pos += ell) atomicAdd(&sf[pos], lg);
                    } else if (idx < L0) {
                        atomicAdd(&sf[idx], lg);
                    }
                    idx += (u32)s1_f[m];
                    if (idx >= ell) idx -= ell;
                    idx_f[m] = (u16)idx;
                }
                __syncthreads();
            } else {
                for (u32 m = 0u; m < n_mine_f; m++) {
                    u32 ell = (u32)ell_f[m];
                    u32 idx = (u32)idx_f[m] + (u32)s1_f[m];
                    if (idx >= ell) idx -= ell;
                    idx_f[m] = (u16)idx;
                }
            }
        }

        if (hit) {
            for (u32 pos = tid; pos < L0; pos += 256u) {
                u32 gv = sg[pos];
                if (gv < P.thresh_g) continue;
                u32 fv = (eff_pf > 0u) ? sf[pos] : 0u;
                if (eff_pf > 0u && fv < P.thresh_f) continue;

                int i0 = (int)pos - P.H0;
                if (i0 == 0 && i1 == 0 && i2 == 0 && i3 == 0) continue;
                u32 g01 = gcd_u32((u32)(i0 < 0 ? -i0 : i0), (u32)(i1 < 0 ? -i1 : i1));
                u32 g23 = gcd_u32((u32)(i2 < 0 ? -i2 : i2), (u32)(i3 < 0 ? -i3 : i3));
                if (gcd_u32(g01, g23) != 1u) continue;

                i64 c0 = (i64)i0 * P.B[0] + (i64)i1 * P.B[4] + (i64)i2 * P.B[8]  + (i64)i3 * P.B[12];
                i64 c1 = (i64)i0 * P.B[1] + (i64)i1 * P.B[5] + (i64)i2 * P.B[9]  + (i64)i3 * P.B[13];
                i64 d0 = (i64)i0 * P.B[2] + (i64)i1 * P.B[6] + (i64)i2 * P.B[10] + (i64)i3 * P.B[14];
                i64 d1 = (i64)i0 * P.B[3] + (i64)i1 * P.B[7] + (i64)i2 * P.B[11] + (i64)i3 * P.B[15];
                if (d0 == 0 && d1 == 0) continue;

                i64 nc2 = c0 * c0 + c0 * c1 - 7 * c1 * c1;
                if (nc2 < 0) nc2 = -nc2;
                i64 nd2 = d0 * d0 + d0 * d1 - 7 * d1 * d1;
                if (nd2 < 0) nd2 = -nd2;
                i64 det = c0 * d1 - c1 * d0;
                if (det < 0) det = -det;
                u64 gg = gcd_u64(gcd_u64((u64)nc2, (u64)nd2), (u64)det);
                if (gg > 1ULL) {
                    while ((gg & 1ULL) == 0ULL) gg >>= 1;
                    while (gg % 3ULL == 0ULL) gg /= 3ULL;
                    while (gg % 29ULL == 0ULL) gg /= 29ULL;
                    if (gg > 1ULL) continue;
                }

                float lg_ng = 0.0f, lg_nf = 0.0f;
                int pen = (int)norm_log2_penalty(c0, c1, d0, d1, lg_ng, lg_nf);
                int sc = (int)gv + (int)fv - pen;
                u32 slot = atomicAdd(out_cnt, 1u);
                if (slot < P.max_out) {
                    out_cands[slot].score = sc;
                    out_cands[slot].lg_ng = lg_ng;
                    out_cands[slot].lg_nf = lg_nf;
                    out_cands[slot].pad = 0;
                    out_cands[slot].c0 = c0;
                    out_cands[slot].c1 = c1;
                    out_cands[slot].d0 = d0;
                    out_cands[slot].d1 = d1;
                }
            }
        }
        // Barrier ensures all threads finish reading sg/sf/any_hit before next i1 iteration resets them
        __syncthreads();
    }
}

namespace {
std::once_flag g_cuda_once;
int g_cuda_ok = 0;

constexpr u32 RAW_CAP = 1048576u;
constexpr int S4D_SLOTS = 4;
struct S4DSlot {
    std::mutex mtx;
    cudaStream_t stream = nullptr;
    ProjIdeal *d_pg = nullptr;
    ProjIdeal *d_pf = nullptr;
    size_t pg_cap = 0, pf_cap = 0;
    Sieve4DCand *d_out = nullptr;
    Sieve4DCand *h_out = nullptr;
    u32 *d_cnt = nullptr;
};
S4DSlot g_s4d_slots[S4D_SLOTS];
std::atomic<u32> g_s4d_rr{0};

void init_cuda_s4d() {
    std::call_once(g_cuda_once, []() {
        int ndev = 0;
        if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
            g_cuda_ok = 0;
            return;
        }
        for (int i = 0; i < S4D_SLOTS; i++) {
            auto &s = g_s4d_slots[i];
            if (cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking) != cudaSuccess ||
                cudaMalloc(&s.d_out, RAW_CAP * sizeof(Sieve4DCand)) != cudaSuccess ||
                cudaMalloc(&s.d_cnt, sizeof(u32)) != cudaSuccess ||
                cudaMallocHost(&s.h_out, RAW_CAP * sizeof(Sieve4DCand)) != cudaSuccess) {
                (void)cudaGetLastError();
                g_cuda_ok = 0;
                return;
            }
        }
        g_cuda_ok = 1;
    });
}
} // namespace

extern "C" int mnt4_cuda_sieve4d_available() {
    init_cuda_s4d();
    return g_cuda_ok;
}

extern "C" int mnt4_cuda_sieve_4d(
    const i64 *B_flat,
    const ProjIdeal *pg, int n_pg,
    const ProjIdeal *pf, int n_pf,
    int H0, int H1, int H2, int H3,
    int thresh_g, int thresh_f,
    int max_out, i64 *out_coords
) {
    init_cuda_s4d();
    if (!g_cuda_ok || !B_flat || !pg || H0 <= 0 || H1 <= 0 || H2 < 0 || H3 < 0 ||
        max_out < 0 || n_pf < 0 || H0 > 512 || n_pg <= 0 || n_pg > 4096 ||
        (thresh_f > 0 && n_pf > 0 && !pf) || (max_out > 0 && !out_coords)) {
        return -1;
    }
    if (max_out == 0 || H3 == 0 || H2 == 0) return 0;
    const u64 n_planes_u64 = (u64)H2 + (u64)(H3 - 1) * 2ULL * (u64)H2;
    if (n_planes_u64 > 2147483647ULL) return -1;
    for (int i = 0; i < n_pg; i++) {
        if (pg[i].ell == 0u || pg[i].ell > 65535u) return -1;
    }
    if (thresh_f > 0) {
        int lim_f = std::min(n_pf, 4096);
        for (int i = 0; i < lim_f; i++) {
            if (pf[i].ell == 0u || pf[i].ell > 65535u) return -1;
        }
    }

    u32 start = g_s4d_rr.fetch_add(1, std::memory_order_relaxed);
    S4DSlot *slot = &g_s4d_slots[start % S4D_SLOTS];
    std::unique_lock<std::mutex> lk(slot->mtx, std::try_to_lock);
    if (!lk.owns_lock()) {
        for (int k = 1; k < S4D_SLOTS; k++) {
            S4DSlot *alt = &g_s4d_slots[(start + k) % S4D_SLOTS];
            std::unique_lock<std::mutex> alt_lk(alt->mtx, std::try_to_lock);
            if (alt_lk.owns_lock()) {
                slot = alt;
                lk = std::move(alt_lk);
                break;
            }
        }
        if (!lk.owns_lock()) lk.lock();
    }

    if ((size_t)n_pg > slot->pg_cap) {
        if (slot->d_pg) cudaFree(slot->d_pg);
        slot->d_pg = nullptr;
        slot->pg_cap = std::max<size_t>((size_t)n_pg, 4096);
        if (cudaMalloc(&slot->d_pg, slot->pg_cap * sizeof(ProjIdeal)) != cudaSuccess) {
            slot->d_pg = nullptr; slot->pg_cap = 0; (void)cudaGetLastError(); return -1;
        }
    }
    if (n_pf > 0 && (size_t)n_pf > slot->pf_cap) {
        if (slot->d_pf) cudaFree(slot->d_pf);
        slot->d_pf = nullptr;
        slot->pf_cap = std::max<size_t>((size_t)n_pf, 2048);
        if (cudaMalloc(&slot->d_pf, slot->pf_cap * sizeof(ProjIdeal)) != cudaSuccess) {
            slot->d_pf = nullptr; slot->pf_cap = 0; (void)cudaGetLastError(); return -1;
        }
    }

    if (cudaMemcpyAsync(slot->d_pg, pg, (size_t)n_pg * sizeof(ProjIdeal), cudaMemcpyHostToDevice, slot->stream) != cudaSuccess) {
        (void)cudaGetLastError(); return -1;
    }
    if (n_pf > 0 && thresh_f > 0) {
        if (cudaMemcpyAsync(slot->d_pf, pf, (size_t)n_pf * sizeof(ProjIdeal), cudaMemcpyHostToDevice, slot->stream) != cudaSuccess) {
            (void)cudaGetLastError(); return -1;
        }
    }
    if (cudaMemsetAsync(slot->d_cnt, 0, sizeof(u32), slot->stream) != cudaSuccess) {
        (void)cudaGetLastError(); return -1;
    }

    Sieve4DParams P{};
    for (int i = 0; i < 16; i++) P.B[i] = B_flat[i];
    P.H0 = H0; P.H1 = H1; P.H2 = H2; P.H3 = H3;
    P.L0 = 2 * H0;
    P.n_pg = (u32)n_pg;
    P.n_pf = (u32)n_pf;
    P.thresh_g = (u32)std::max(0, thresh_g);
    P.thresh_f = (u32)std::max(0, thresh_f);
    P.max_out = RAW_CAP;
    P.n_planes = (u32)n_planes_u64;

    sieve4d_kernel<<<P.n_planes, 256, 0, slot->stream>>>(slot->d_pg, slot->d_pf, P, slot->d_out, slot->d_cnt);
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
    if (raw_n > RAW_CAP) {
        static std::once_flag warn_cap;
        std::call_once(warn_cap, [raw_n]() {
            std::fprintf(stderr, "[mnt4-cuda] warning: raw candidate buffer overflow (%u > %u)\n", raw_n, RAW_CAP);
        });
        raw_n = RAW_CAP;
    }
    if (raw_n == 0u) return 0;

    if (cudaMemcpyAsync(slot->h_out, slot->d_out, (size_t)raw_n * sizeof(Sieve4DCand), cudaMemcpyDeviceToHost, slot->stream) != cudaSuccess ||
        cudaStreamSynchronize(slot->stream) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }

    // Copy raw hits out of pinned slot buffer and release the GPU slot immediately so
    // nth_element, norm computation, and dedup run lock-free across concurrent workers.
    std::vector<Sieve4DCand> local_out(slot->h_out, slot->h_out + raw_n);
    lk.unlock();

    auto cmp_score = [](const Sieve4DCand &a, const Sieve4DCand &b) {
        return a.score > b.score;
    };
    // 4x headroom covers C4 4-way conjugates so post-dedup unique yield stays >= max_out.
    u32 keep_n = (u32)std::min<u64>((u64)raw_n, (u64)max_out * 4ULL);
    if (keep_n < raw_n) {
        std::nth_element(local_out.begin(), local_out.begin() + keep_n, local_out.end(), cmp_score);
    }

    struct HostCand {
        int score;
        double ng_d, nf_d;
        i64 c0, c1, d0, d1;
    };
    std::vector<HostCand> hc(keep_n);
    constexpr double X_PARAM_D = -8261653936315654576.0;
    for (u32 i = 0; i < keep_n; i++) {
        i64 c0 = local_out[i].c0, c1 = local_out[i].c1, d0 = local_out[i].d0, d1 = local_out[i].d1;
        double a02_0 = (double)c0 * c0 + 7.0 * (double)c1 * c1;
        double a02_1 = 2.0 * (double)c0 * c1 + (double)c1 * c1;
        double a12_0 = (double)d0 * d0 + 7.0 * (double)d1 * d1;
        double a12_1 = 2.0 * (double)d0 * d1 + (double)d1 * d1;
        double t0 = 17.0 * a12_0 - 35.0 * a12_1;
        double t1 = 12.0 * a12_1 - 5.0 * a12_0;
        double g0 = a02_0 - X_PARAM_D * t0;
        double g1 = a02_1 - X_PARAM_D * t1;
        double ng_d = std::fabs(g0 * g0 + g0 * g1 - 7.0 * g1 * g1);
        double a4_0 = a02_0 * a02_0 + 7.0 * a02_1 * a02_1;
        double a4_1 = 2.0 * a02_0 * a02_1 + a02_1 * a02_1;
        double m0 = a02_0 * t0 + 7.0 * a02_1 * t1;
        double m1 = a02_0 * t1 + a02_1 * t0 + a02_1 * t1;
        double t2_0 = t0 * t0 + 7.0 * t1 * t1;
        double t2_1 = 2.0 * t0 * t1 + t1 * t1;
        double f0 = a4_0 + m0 + t2_0;
        double f1 = a4_1 + m1 + t2_1;
        double nf_d = std::fabs(f0 * f0 + f0 * f1 - 7.0 * f1 * f1);
        hc[i] = {local_out[i].score, ng_d, nf_d, c0, c1, d0, d1};
    }
    // Deduplicate C4 conjugates across score buckets by sorting on (ng_d, nf_d) with 1e-6 relative
    // tolerance (to absorb FP rounding across conjugate evaluations), then re-sorting by score.
    std::sort(hc.begin(), hc.end(), [](const HostCand &a, const HostCand &b) {
        if (a.ng_d != b.ng_d) return a.ng_d < b.ng_d;
        if (a.nf_d != b.nf_d) return a.nf_d < b.nf_d;
        return a.score > b.score;
    });
    std::vector<HostCand> uniq;
    uniq.reserve(keep_n);
    for (u32 i = 0; i < keep_n; i++) {
        if (!uniq.empty()) {
            const auto &p = uniq.back();
            if (std::fabs(hc[i].ng_d - p.ng_d) <= 1e-6 * (hc[i].ng_d + 1.0) &&
                std::fabs(hc[i].nf_d - p.nf_d) <= 1e-6 * (hc[i].nf_d + 1.0)) {
                continue;
            }
        }
        uniq.push_back(hc[i]);
    }
    std::sort(uniq.begin(), uniq.end(), [](const HostCand &a, const HostCand &b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.ng_d != b.ng_d) return a.ng_d < b.ng_d;
        return a.nf_d < b.nf_d;
    });

    int out_n = std::min<int>((int)uniq.size(), max_out);
    for (int i = 0; i < out_n; i++) {
        out_coords[i * 4 + 0] = uniq[i].c0;
        out_coords[i * 4 + 1] = uniq[i].c1;
        out_coords[i * 4 + 2] = uniq[i].d0;
        out_coords[i * 4 + 3] = uniq[i].d1;
    }
    return out_n;
}
