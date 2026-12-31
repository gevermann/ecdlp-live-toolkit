// Clean-room MIT Apple Metal compute kernel for MNT4-126 Stage-5B 4D line sieve.
// Each threadgroup owns one (i2, i3) plane and sweeps i1 in [i1_start, H1-1] using
// on-chip threadgroup memory and register-resident ushort ideal strides.

#include <metal_stdlib>
using namespace metal;

struct ProjIdealGPU {
    uint ell;
    uint s1;
    uint s2;
    uint s3;
    uint lg;
};

struct Sieve4DParams {
    long B[16];
    int H0;
    int H1;
    int H2;
    int H3;
    int L0;
    uint n_pg;
    uint n_pf;
    uint thresh_g;
    uint thresh_f;
    uint max_out;
    uint n_planes;
};

struct Sieve4DCand {
    int score;
    int pad;
    long c0;
    long c1;
    long d0;
    long d1;
};

static inline uint gcd_u32(uint a, uint b) {
    while (b != 0u) {
        uint t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static inline ulong gcd_u64(ulong a, ulong b) {
    while (b != 0ul) {
        ulong t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static inline float norm_log2_penalty(long c0, long c1, long d0, long d1) {
    float fc0 = (float)c0, fc1 = (float)c1;
    float fd0 = (float)d0, fd1 = (float)d1;
    float mc = max(fabs(fc0), fabs(fc1));
    if (mc < 1.0f) mc = 1.0f;
    int ec = (int)floor(log2(mc));
    float sc = exp2((float)(-ec));
    float cc0 = fc0 * sc, cc1 = fc1 * sc;
    float a02_0 = cc0 * cc0 + 7.0f * cc1 * cc1;
    float a02_1 = 2.0f * cc0 * cc1 + cc1 * cc1;

    float md = max(fabs(fd0), fabs(fd1));
    if (md < 1.0f) md = 1.0f;
    int ed = (int)floor(log2(md));
    float sd = exp2((float)(-ed));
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
    float sa_g = exp2((float)(eg_a - eg));
    float sb_g = exp2((float)(eg_b - eg)) * NEG_X_MANT;
    float g0 = a02_0 * sa_g + t0 * sb_g;
    float g1 = a02_1 * sa_g + t1 * sb_g;
    float ng_m = fabs(g0 * g0 + g0 * g1 - 7.0f * g1 * g1);
    float lg_ng = (ng_m > 1e-30f) ? (2.0f * (float)eg + log2(ng_m)) : 0.0f;

    int ef = max(2 * ec, 2 * ed);
    float sa_f = exp2((float)(2 * ec - ef));
    float sb_f = exp2((float)(2 * ed - ef));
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
    float nf_m = fabs(f0 * f0 + f0 * f1 - 7.0f * f1 * f1);
    float lg_nf = (nf_m > 1e-30f) ? (4.0f * (float)ef + log2(nf_m)) : 0.0f;
    return lg_ng + lg_nf;
}

kernel void sieve4d_kernel(
    device const ProjIdealGPU *pg [[buffer(0)]],
    device const ProjIdealGPU *pf [[buffer(1)]],
    constant Sieve4DParams &P     [[buffer(2)]],
    device Sieve4DCand *out_cands [[buffer(3)]],
    device atomic_uint *out_cnt   [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]
) {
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

    threadgroup atomic_uint sg[1024];
    threadgroup atomic_uint sf[1024];
    threadgroup atomic_uint any_hit;

    // Load per-thread g-ideals into registers once per (i2, i3) plane (zero global loads in i1 loop)
    ushort ell_g[16];
    ushort s1_g[16];
    ushort idx_g[16];
    uchar  lg_g[16];
    uint n_mine = 0u;
    for (uint k = tid; k < P.n_pg && n_mine < 16u; k += 256u) {
        ProjIdealGPU sp = pg[k];
        int r = (int)sp.s1 * i1_start + (int)sp.s2 * i2 + (int)sp.s3 * i3 + P.H0;
        int rem = r % (int)sp.ell;
        if (rem < 0) rem += (int)sp.ell;
        ell_g[n_mine] = (ushort)sp.ell;
        s1_g[n_mine]  = (ushort)sp.s1;
        idx_g[n_mine] = (ushort)rem;
        lg_g[n_mine]  = (uchar)sp.lg;
        n_mine++;
    }

    // Load f-ideals (up to 2048 ideals -> at most 8 per thread) into registers for 100% CPU parity
    ushort ell_f[8];
    ushort s1_f[8];
    ushort idx_f[8];
    uchar  lg_f[8];
    uint n_mine_f = 0u;
    uint eff_pf = (P.thresh_f > 0u) ? min(P.n_pf, 2048u) : 0u;
    for (uint k = tid; k < eff_pf && n_mine_f < 8u; k += 256u) {
        ProjIdealGPU sp = pf[k];
        int r = (int)sp.s1 * i1_start + (int)sp.s2 * i2 + (int)sp.s3 * i3 + P.H0;
        int rem = r % (int)sp.ell;
        if (rem < 0) rem += (int)sp.ell;
        ell_f[n_mine_f] = (ushort)sp.ell;
        s1_f[n_mine_f]  = (ushort)sp.s1;
        idx_f[n_mine_f] = (ushort)rem;
        lg_f[n_mine_f]  = (uchar)sp.lg;
        n_mine_f++;
    }

    const uint L0 = (uint)P.L0;
    for (int i1 = i1_start; i1 < P.H1; i1++) {
        for (uint pos = tid; pos < L0; pos += 256u) {
            atomic_store_explicit(&sg[pos], 0u, memory_order_relaxed);
        }
        if (tid == 0u) atomic_store_explicit(&any_hit, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint m = 0u; m < n_mine; m++) {
            uint ell = (uint)ell_g[m];
            uint idx = (uint)idx_g[m];
            uint lg  = (uint)lg_g[m];
            if (ell < L0) {
                for (uint pos = idx; pos < L0; pos += ell) {
                    atomic_fetch_add_explicit(&sg[pos], lg, memory_order_relaxed);
                }
            } else if (idx < L0) {
                atomic_fetch_add_explicit(&sg[idx], lg, memory_order_relaxed);
            }
            idx += (uint)s1_g[m];
            if (idx >= ell) idx -= ell;
            idx_g[m] = (ushort)idx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint pos = tid; pos < L0; pos += 256u) {
            if (atomic_load_explicit(&sg[pos], memory_order_relaxed) >= P.thresh_g) {
                atomic_store_explicit(&any_hit, 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool hit = (atomic_load_explicit(&any_hit, memory_order_relaxed) != 0u);
        if (eff_pf > 0u) {
            if (hit) {
                for (uint pos = tid; pos < L0; pos += 256u) {
                    atomic_store_explicit(&sf[pos], 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint m = 0u; m < n_mine_f; m++) {
                    uint ell = (uint)ell_f[m];
                    uint idx = (uint)idx_f[m];
                    uint lg  = (uint)lg_f[m];
                    if (ell < L0) {
                        for (uint pos = idx; pos < L0; pos += ell) {
                            atomic_fetch_add_explicit(&sf[pos], lg, memory_order_relaxed);
                        }
                    } else if (idx < L0) {
                        atomic_fetch_add_explicit(&sf[idx], lg, memory_order_relaxed);
                    }
                    idx += (uint)s1_f[m];
                    if (idx >= ell) idx -= ell;
                    idx_f[m] = (ushort)idx;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                // Keep idx_f in sync with zero global memory traffic (2 register adds!)
                for (uint m = 0u; m < n_mine_f; m++) {
                    uint ell = (uint)ell_f[m];
                    uint idx = (uint)idx_f[m] + (uint)s1_f[m];
                    if (idx >= ell) idx -= ell;
                    idx_f[m] = (ushort)idx;
                }
            }
        }

        if (hit) {
            for (uint pos = tid; pos < L0; pos += 256u) {
                uint gv = atomic_load_explicit(&sg[pos], memory_order_relaxed);
                if (gv < P.thresh_g) continue;
                uint fv = (eff_pf > 0u) ? atomic_load_explicit(&sf[pos], memory_order_relaxed) : 0u;
                if (eff_pf > 0u && fv < P.thresh_f) continue;

                int i0 = (int)pos - P.H0;
                if (i0 == 0 && i1 == 0 && i2 == 0 && i3 == 0) continue;
                uint g01 = gcd_u32((uint)(i0 < 0 ? -i0 : i0), (uint)(i1 < 0 ? -i1 : i1));
                uint g23 = gcd_u32((uint)(i2 < 0 ? -i2 : i2), (uint)(i3 < 0 ? -i3 : i3));
                if (gcd_u32(g01, g23) != 1u) continue;

                long c0 = (long)i0 * P.B[0] + (long)i1 * P.B[4] + (long)i2 * P.B[8]  + (long)i3 * P.B[12];
                long c1 = (long)i0 * P.B[1] + (long)i1 * P.B[5] + (long)i2 * P.B[9]  + (long)i3 * P.B[13];
                long d0 = (long)i0 * P.B[2] + (long)i1 * P.B[6] + (long)i2 * P.B[10] + (long)i3 * P.B[14];
                long d1 = (long)i0 * P.B[3] + (long)i1 * P.B[7] + (long)i2 * P.B[11] + (long)i3 * P.B[15];
                if (d0 == 0 && d1 == 0) continue;

                long nc2 = c0 * c0 + c0 * c1 - 7 * c1 * c1;
                if (nc2 < 0) nc2 = -nc2;
                long nd2 = d0 * d0 + d0 * d1 - 7 * d1 * d1;
                if (nd2 < 0) nd2 = -nd2;
                long det = c0 * d1 - c1 * d0;
                if (det < 0) det = -det;
                ulong gg = gcd_u64(gcd_u64((ulong)nc2, (ulong)nd2), (ulong)det);
                if (gg > 1ul) {
                    while ((gg & 1ul) == 0ul) gg >>= 1;
                    while (gg % 3ul == 0ul) gg /= 3ul;
                    while (gg % 29ul == 0ul) gg /= 29ul;
                    if (gg > 1ul) continue;
                }

                int pen = (int)norm_log2_penalty(c0, c1, d0, d1);
                int sc = (int)gv + (int)fv - pen;
                uint slot = atomic_fetch_add_explicit(out_cnt, 1u, memory_order_relaxed);
                if (slot < P.max_out) {
                    out_cands[slot].score = sc;
                    out_cands[slot].pad = 0;
                    out_cands[slot].c0 = c0;
                    out_cands[slot].c1 = c1;
                    out_cands[slot].d0 = d0;
                    out_cands[slot].d1 = d1;
                }
            }
        }
        // Barrier ensures all threads finish reading sg/sf/any_hit before next i1 iteration resets them
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
