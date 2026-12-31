// Clean-room MIT Apple Metal host bridge for MNT4-126 Stage-5A GPU smoothness scoring.
// Compiles stage5a.metal at runtime via macOS Metal framework (no xcrun metal CLI required)
// and uses zero-copy MTLResourceStorageModeShared buffers on Apple Silicon Unified Memory.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <vector>

struct SplitPrimeHost {
    uint32_t p;
    float log2p;
    uint64_t barrett;
    uint32_t tau0, tau1;
    uint32_t tau20, tau21;
    uint32_t tau30, tau31;
    uint32_t m7;
    uint32_t pad;
};

struct ScoreParamsHost {
    uint32_t n_vecs;
    uint32_t n_primes;
    uint32_t max_out;
    float max_rem;
};

struct EnumParamsHost {
    uint32_t n_bases;
    uint32_t n_combos;
    uint32_t n_primes;
    uint32_t max_out;
    float max_nb;
    float max_rem;
};

struct ProjIdealGPUHost {
    uint32_t ell;
    uint32_t s1;
    uint32_t s2;
    uint32_t s3;
    uint32_t lg;
};

struct Sieve4DParamsHost {
    int64_t B[16];
    int32_t H0;
    int32_t H1;
    int32_t H2;
    int32_t H3;
    int32_t L0;
    uint32_t n_pg;
    uint32_t n_pf;
    uint32_t thresh_g;
    uint32_t thresh_f;
    uint32_t max_out;
    uint32_t n_planes;
};

struct Sieve4DCandHost {
    int32_t score;
    int32_t pad;
    int64_t c0;
    int64_t c1;
    int64_t d0;
    int64_t d1;
};

static id<MTLDevice> g_dev = nil;
static id<MTLCommandQueue> g_queue = nil;
static id<MTLComputePipelineState> g_pso = nil;
static id<MTLComputePipelineState> g_pso_enum = nil;
static id<MTLComputePipelineState> g_pso_sieve4d = nil;
static id<MTLBuffer> g_primes_buf = nil;
static id<MTLBuffer> g_combos_buf = nil;
static id<MTLBuffer> g_in_buf = nil;
static id<MTLBuffer> g_bases_buf = nil;
static id<MTLBuffer> g_out_buf = nil;
static id<MTLBuffer> g_cnt_buf = nil;
static id<MTLBuffer> g_pg_buf = nil;
static id<MTLBuffer> g_pf_buf = nil;
static id<MTLBuffer> g_s4d_out_buf = nil;
static id<MTLBuffer> g_s4d_cnt_buf = nil;
static size_t g_in_cap = 0;
static size_t g_bases_cap = 0;
static size_t g_out_cap = 0;
static size_t g_pg_cap = 0;
static size_t g_pf_cap = 0;
static size_t g_s4d_out_cap = 0;
static std::mutex g_s4d_mtx;
static std::mutex g_score_mtx;
static uint32_t g_n_primes = 0;
static uint32_t g_n_combos = 0;
static bool g_metal_tried = false;
static bool g_metal_ok = false;

static uint64_t powmod64_m(uint64_t a, uint64_t e, uint64_t m) {
    uint64_t r = 1;
    a %= m;
    while (e) {
        if (e & 1) r = (uint64_t)(((__uint128_t)r * a) % m);
        a = (uint64_t)(((__uint128_t)a * a) % m);
        e >>= 1;
    }
    return r;
}

static int64_t sqrt_mod64_m(uint64_t a, uint64_t p) {
    a %= p;
    if (a == 0) return 0;
    if (powmod64_m(a, (p - 1) >> 1, p) != 1) return -1;
    if ((p & 3) == 3) return (int64_t)powmod64_m(a, (p + 1) >> 2, p);
    uint64_t q = p - 1; int s = 0;
    while ((q & 1) == 0) { q >>= 1; s++; }
    uint64_t z = 2;
    while (powmod64_m(z, (p - 1) >> 1, p) != p - 1) z++;
    uint64_t m = s, c = powmod64_m(z, q, p), t = powmod64_m(a, q, p), r = powmod64_m(a, (q + 1) >> 1, p);
    while (t != 1) {
        uint64_t tt = t; int i = 0;
        while (tt != 1) { tt = (uint64_t)(((__uint128_t)tt * tt) % p); i++; }
        uint64_t b = powmod64_m(c, 1ULL << (m - i - 1), p);
        m = i; c = (uint64_t)(((__uint128_t)b * b) % p);
        t = (uint64_t)(((__uint128_t)t * c) % p);
        r = (uint64_t)(((__uint128_t)r * b) % p);
    }
    return (int64_t)r;
}

static std::vector<SplitPrimeHost> build_f_split_primes(uint32_t max_count) {
    const uint32_t LIM = 40000;
    std::vector<uint8_t> is_p(LIM + 1, 1);
    is_p[0] = is_p[1] = 0;
    for (uint32_t i = 2; i * i <= LIM; i++)
        if (is_p[i]) for (uint32_t j = i * i; j <= LIM; j += i) is_p[j] = 0;

    std::vector<SplitPrimeHost> out;
    out.reserve(max_count);
    auto make_sp = [](uint32_t p) -> SplitPrimeHost {
        uint64_t mu = (uint64_t)(((__uint128_t)1 << 64) / p);
        SplitPrimeHost sp{};
        sp.p = p;
        sp.log2p = std::log2f((float)p);
        sp.barrett = mu;
        sp.tau0 = 17u % p;
        sp.tau1 = (p - (5u % p)) % p;
        sp.tau20 = 464u % p;
        sp.tau21 = (p - (145u % p)) % p;
        sp.tau30 = 12963u % p;
        sp.tau31 = (p - (4060u % p)) % p;
        sp.m7 = (p - (7u % p)) % p;
        return sp;
    };
    for (uint32_t p = 2; p <= LIM && out.size() < max_count; p++) {
        if (!is_p[p]) continue;
        if (p <= 37) {
            out.push_back(make_sp(p));
            continue;
        }
        if (p % 6 != 1) continue;
        if (powmod64_m(29 % p, (p - 1) >> 1, p) != 1) continue;
        int64_t s29 = sqrt_mod64_m(29, p);
        if (s29 < 0) continue;
        uint64_t inv2 = (p + 1) >> 1;
        uint64_t w0 = ((1ULL + (uint64_t)s29) * inv2) % p;
        uint64_t w1 = (p + 1ULL - w0) % p;
        int64_t s3 = sqrt_mod64_m(p - 3, p);
        if (s3 <= 0) continue;
        uint64_t om0 = ((p - 1ULL + (uint64_t)s3) * inv2) % p;
        uint64_t om1 = ((p - 1ULL + p - (uint64_t)s3) * inv2) % p;
        uint64_t ws[2] = {w0, w1};
        bool split = false;
        for (int wi = 0; wi < 2 && !split; wi++) {
            int64_t t = (17LL - 5LL * (int64_t)ws[wi]) % (int64_t)p;
            uint64_t tl = (uint64_t)(t < 0 ? t + p : t);
            if (powmod64_m((om0 * tl) % p, (p - 1) >> 1, p) == 1 ||
                powmod64_m((om1 * tl) % p, (p - 1) >> 1, p) == 1) split = true;
        }
        if (split) out.push_back(make_sp(p));
    }
    return out;
}

extern "C" int mnt4_metal_init(const char *shader_path) {
    if (g_metal_tried) return g_metal_ok ? 1 : 0;
    g_metal_tried = true;
    @autoreleasepool {
        g_dev = MTLCreateSystemDefaultDevice();
        if (!g_dev) return 0;
        g_queue = [g_dev newCommandQueue];
        if (!g_queue) return 0;
        NSString *path = [NSString stringWithUTF8String:shader_path];
        NSError *err = nil;
        NSString *src = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&err];
        if (!src) {
            fprintf(stderr, "[mnt4-metal] failed to read %s: %s\n", shader_path, err.localizedDescription.UTF8String);
            return 0;
        }
        MTLCompileOptions *opts = [MTLCompileOptions new];
        id<MTLLibrary> lib = [g_dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "[mnt4-metal] shader compile failed: %s\n", err.localizedDescription.UTF8String);
            return 0;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:@"stage5a_score_kernel"];
        if (!fn) {
            fprintf(stderr, "[mnt4-metal] missing kernel stage5a_score_kernel\n");
            return 0;
        }
        g_pso = [g_dev newComputePipelineStateWithFunction:fn error:&err];
        if (!g_pso) {
            fprintf(stderr, "[mnt4-metal] pipeline error: %s\n", err.localizedDescription.UTF8String);
            return 0;
        }
        id<MTLFunction> fn_enum = [lib newFunctionWithName:@"stage5a_enum_score_kernel"];
        if (fn_enum) {
            g_pso_enum = [g_dev newComputePipelineStateWithFunction:fn_enum error:&err];
        }
        // Also compile sibling sieve4d.metal if present for Stage-5B GPU 4D sieving
        NSString *s4d_path = [[path stringByDeletingLastPathComponent] stringByAppendingPathComponent:@"sieve4d.metal"];
        NSString *s4d_src = [NSString stringWithContentsOfFile:s4d_path encoding:NSUTF8StringEncoding error:nil];
        if (s4d_src) {
            id<MTLLibrary> s4d_lib = [g_dev newLibraryWithSource:s4d_src options:opts error:&err];
            if (s4d_lib) {
                id<MTLFunction> fn_s4d = [s4d_lib newFunctionWithName:@"sieve4d_kernel"];
                if (fn_s4d) {
                    g_pso_sieve4d = [g_dev newComputePipelineStateWithFunction:fn_s4d error:&err];
                    if (g_pso_sieve4d) {
                        g_s4d_cnt_buf = [g_dev newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
                    } else {
                        fprintf(stderr, "[mnt4-metal] sieve4d pipeline error: %s\n", err.localizedDescription.UTF8String);
                    }
                }
            } else {
                fprintf(stderr, "[mnt4-metal] sieve4d.metal compile failed: %s\n", err.localizedDescription.UTF8String);
            }
        }
        // Build 36 shortest primitive linear combinations of rows[0..5] (6 single rows + 30 pairs r_i +- r_j)
        // Keeping only shortest combinations keeps nf in 258..274 bits (~4-5x higher smoothness probability!)
        std::vector<int8_t> combos;
        auto add_c = [&](int8_t a0, int8_t a1, int8_t a2, int8_t a3, int8_t a4, int8_t a5) {
            combos.push_back(a0); combos.push_back(a1); combos.push_back(a2);
            combos.push_back(a3); combos.push_back(a4); combos.push_back(a5);
        };
        for (int i = 0; i < 6; i++) {
            int8_t v[6] = {0,0,0,0,0,0}; v[i] = 1;
            add_c(v[0],v[1],v[2],v[3],v[4],v[5]);
        }
        for (int i = 0; i < 6; i++) for (int j = i + 1; j < 6; j++) {
            int8_t vp[6] = {0,0,0,0,0,0}, vm[6] = {0,0,0,0,0,0};
            vp[i] = 1; vp[j] = 1; vm[i] = 1; vm[j] = -1;
            add_c(vp[0],vp[1],vp[2],vp[3],vp[4],vp[5]);
            add_c(vm[0],vm[1],vm[2],vm[3],vm[4],vm[5]);
        }
        g_n_combos = (uint32_t)(combos.size() / 6);
        g_combos_buf = [g_dev newBufferWithBytes:combos.data()
                                          length:combos.size()
                                         options:MTLResourceStorageModeShared];
        auto ps = build_f_split_primes(256);
        g_n_primes = (uint32_t)ps.size();
        g_primes_buf = [g_dev newBufferWithBytes:ps.data()
                                          length:ps.size() * sizeof(SplitPrimeHost)
                                         options:MTLResourceStorageModeShared];
        g_cnt_buf = [g_dev newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
        g_metal_ok = true;
        fprintf(stderr, "[mnt4-metal] initialized on %s (%u f-split primes up to %u)\n",
                g_dev.name.UTF8String, g_n_primes, ps.empty() ? 0u : ps.back().p);
    }
    return 1;
}

extern "C" int mnt4_metal_available() {
    return g_metal_ok ? 1 : 0;
}

// Score n_vecs candidate vectors (each 9 int64_t: gid, v[0..7]) on Apple Metal GPU.
// Emits vectors with approx_nf_deg3_bits(v) - sum_{p|nf} log2(p) <= max_rem into out_vecs.
extern "C" int mnt4_metal_score(const int64_t *in_vecs, int n_vecs, float max_rem,
                                int max_out, int64_t *out_vecs) {
    if (!g_metal_ok || n_vecs <= 0 || max_out <= 0) return 0;
    std::lock_guard<std::mutex> lock(g_score_mtx);
    @autoreleasepool {
        size_t need_in = (size_t)n_vecs * 9 * sizeof(int64_t);
        if (need_in > g_in_cap) {
            g_in_buf = [g_dev newBufferWithLength:need_in options:MTLResourceStorageModeShared];
            g_in_cap = g_in_buf ? need_in : 0;
        }
        size_t need_out = (size_t)max_out * 9 * sizeof(int64_t);
        if (need_out > g_out_cap) {
            g_out_buf = [g_dev newBufferWithLength:need_out options:MTLResourceStorageModeShared];
            g_out_cap = g_out_buf ? need_out : 0;
        }
        if (!g_in_buf || !g_out_buf || !g_cnt_buf || !g_primes_buf) return -1;
        std::memcpy(g_in_buf.contents, in_vecs, need_in);
        uint32_t zero = 0;
        std::memcpy(g_cnt_buf.contents, &zero, sizeof(uint32_t));

        ScoreParamsHost P = {(uint32_t)n_vecs, g_n_primes, (uint32_t)max_out, max_rem};
        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = cmd ? [cmd computeCommandEncoder] : nil;
        if (!cmd || !enc) return -1;
        [enc setComputePipelineState:g_pso];
        [enc setBuffer:g_in_buf offset:0 atIndex:0];
        [enc setBuffer:g_primes_buf offset:0 atIndex:1];
        [enc setBytes:&P length:sizeof(P) atIndex:2];
        [enc setBuffer:g_out_buf offset:0 atIndex:3];
        [enc setBuffer:g_cnt_buf offset:0 atIndex:4];

        NSUInteger tg = std::min<NSUInteger>(g_pso.maxTotalThreadsPerThreadgroup, 256);
        MTLSize grid = MTLSizeMake((NSUInteger)n_vecs, 1, 1);
        MTLSize group = MTLSizeMake(tg, 1, 1);
        [enc dispatchThreads:grid threadsPerThreadgroup:group];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];

        uint32_t cnt = 0;
        std::memcpy(&cnt, g_cnt_buf.contents, sizeof(uint32_t));
        int n = (int)std::min<uint32_t>(cnt, (uint32_t)max_out);
        if (n > 0) {
            std::memcpy(out_vecs, g_out_buf.contents, (size_t)n * 9 * sizeof(int64_t));
        }
        return n;
    }
}

// Enumerate 128 small linear combinations per LLL basis + Barrett-score 256 f-split primes on Metal GPU.
// bases_in: n_bases * 49 int64_t (gid, rows[0..5][0..7]).
// out_vecs: max_out * 9 int64_t (gid, v[0..7]).
extern "C" int mnt4_metal_enum_score(const int64_t *bases_in, int n_bases, float max_nb,
                                     float max_rem, int max_out, int64_t *out_vecs) {
    if (!g_metal_ok || !g_pso_enum || n_bases <= 0 || max_out <= 0) return 0;
    std::lock_guard<std::mutex> lock(g_score_mtx);
    @autoreleasepool {
        size_t need_b = (size_t)n_bases * 49 * sizeof(int64_t);
        if (need_b > g_bases_cap) {
            g_bases_buf = [g_dev newBufferWithLength:need_b options:MTLResourceStorageModeShared];
            g_bases_cap = g_bases_buf ? need_b : 0;
        }
        size_t need_out = (size_t)max_out * 9 * sizeof(int64_t);
        if (need_out > g_out_cap) {
            g_out_buf = [g_dev newBufferWithLength:need_out options:MTLResourceStorageModeShared];
            g_out_cap = g_out_buf ? need_out : 0;
        }
        if (!g_bases_buf || !g_out_buf || !g_cnt_buf || !g_combos_buf || !g_primes_buf) return -1;
        std::memcpy(g_bases_buf.contents, bases_in, need_b);
        uint32_t zero = 0;
        std::memcpy(g_cnt_buf.contents, &zero, sizeof(uint32_t));

        EnumParamsHost P = {(uint32_t)n_bases, g_n_combos, g_n_primes, (uint32_t)max_out, max_nb, max_rem};
        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = cmd ? [cmd computeCommandEncoder] : nil;
        if (!cmd || !enc) return -1;
        [enc setComputePipelineState:g_pso_enum];
        [enc setBuffer:g_bases_buf offset:0 atIndex:0];
        [enc setBuffer:g_combos_buf offset:0 atIndex:1];
        [enc setBuffer:g_primes_buf offset:0 atIndex:2];
        [enc setBytes:&P length:sizeof(P) atIndex:3];
        [enc setBuffer:g_out_buf offset:0 atIndex:4];
        [enc setBuffer:g_cnt_buf offset:0 atIndex:5];

        NSUInteger total = (NSUInteger)n_bases * g_n_combos;
        NSUInteger tg = std::min<NSUInteger>(g_pso_enum.maxTotalThreadsPerThreadgroup, 256);
        [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];

        uint32_t cnt = 0;
        std::memcpy(&cnt, g_cnt_buf.contents, sizeof(uint32_t));
        int n = (int)std::min<uint32_t>(cnt, (uint32_t)max_out);
        if (n > 0) {
            std::memcpy(out_vecs, g_out_buf.contents, (size_t)n * 9 * sizeof(int64_t));
        }
        return n;
    }
}

extern "C" int mnt4_metal_sieve4d_available() {
    return (g_metal_ok && g_pso_sieve4d != nil) ? 1 : 0;
}

extern "C" int mnt4_metal_sieve_4d(const int64_t *B_flat,
                                   const ProjIdealGPUHost *pg, int n_pg,
                                   const ProjIdealGPUHost *pf, int n_pf,
                                   int H0, int H1, int H2, int H3,
                                   int thresh_g, int thresh_f,
                                   int max_out, int64_t *out_coords) {
    if (!g_metal_ok || !g_pso_sieve4d || max_out <= 0) return -1;
    int L0 = 2 * H0;
    if (L0 <= 0 || L0 > 1024 || n_pg <= 0 || n_pg > 4096 || H2 <= 0 || H3 <= 0) return -1;
    for (int i = 0; i < n_pg; i++) {
        if (pg[i].ell > 65535u) return -1;
    }
    if (thresh_f > 0) {
        // sieve4d.metal loads up to min(n_pf, 2048) ideals into ushort ell_f[8].
        int lim_f = std::min(n_pf, 2048);
        for (int i = 0; i < lim_f; i++) {
            if (pf[i].ell > 65535u) return -1;
        }
    }
    std::lock_guard<std::mutex> lock(g_s4d_mtx);
    @autoreleasepool {
        size_t need_pg = (size_t)n_pg * sizeof(ProjIdealGPUHost);
        if (need_pg > g_pg_cap) {
            g_pg_buf = [g_dev newBufferWithLength:need_pg options:MTLResourceStorageModeShared];
            g_pg_cap = g_pg_buf ? need_pg : 0;
        }
        if (!g_pg_buf) return -1;
        std::memcpy(g_pg_buf.contents, pg, need_pg);

        int eff_pf = std::max(1, n_pf);
        size_t need_pf = (size_t)eff_pf * sizeof(ProjIdealGPUHost);
        if (need_pf > g_pf_cap) {
            g_pf_buf = [g_dev newBufferWithLength:need_pf options:MTLResourceStorageModeShared];
            g_pf_cap = g_pf_buf ? need_pf : 0;
        }
        if (!g_pf_buf) return -1;
        if (n_pf > 0) std::memcpy(g_pf_buf.contents, pf, (size_t)n_pf * sizeof(ProjIdealGPUHost));

        uint32_t raw_cap = (uint32_t)std::max(max_out * 16, 1048576);
        size_t need_out = (size_t)raw_cap * sizeof(Sieve4DCandHost);
        if (need_out > g_s4d_out_cap) {
            g_s4d_out_buf = [g_dev newBufferWithLength:need_out options:MTLResourceStorageModeShared];
            g_s4d_out_cap = g_s4d_out_buf ? need_out : 0;
        }
        if (!g_s4d_out_buf || !g_s4d_cnt_buf) return -1;
        uint32_t zero = 0;
        std::memcpy(g_s4d_cnt_buf.contents, &zero, sizeof(uint32_t));

        uint32_t n_planes = (uint32_t)(H2 + (H3 - 1) * 2 * H2);
        Sieve4DParamsHost P;
        for (int i = 0; i < 16; i++) P.B[i] = B_flat[i];
        P.H0 = H0; P.H1 = H1; P.H2 = H2; P.H3 = H3; P.L0 = L0;
        P.n_pg = (uint32_t)n_pg; P.n_pf = (uint32_t)n_pf;
        P.thresh_g = (uint32_t)std::max(0, thresh_g);
        P.thresh_f = (uint32_t)std::max(0, thresh_f);
        P.max_out = raw_cap;
        P.n_planes = n_planes;

        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = cmd ? [cmd computeCommandEncoder] : nil;
        if (!cmd || !enc) return -1;
        [enc setComputePipelineState:g_pso_sieve4d];
        [enc setBuffer:g_pg_buf offset:0 atIndex:0];
        [enc setBuffer:g_pf_buf offset:0 atIndex:1];
        [enc setBytes:&P length:sizeof(P) atIndex:2];
        [enc setBuffer:g_s4d_out_buf offset:0 atIndex:3];
        [enc setBuffer:g_s4d_cnt_buf offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(n_planes, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];

        uint32_t cnt = 0;
        std::memcpy(&cnt, g_s4d_cnt_buf.contents, sizeof(uint32_t));
        uint32_t n_raw = std::min(cnt, raw_cap);
        if (n_raw == 0) return 0;

        auto *cands = (Sieve4DCandHost *)g_s4d_out_buf.contents;
        uint32_t keep_n = std::min<uint32_t>(n_raw, (uint32_t)max_out * 4u);
        if (n_raw > keep_n) {
            std::nth_element(cands, cands + keep_n, cands + n_raw,
                             [](const Sieve4DCandHost &a, const Sieve4DCandHost &b) { return a.score > b.score; });
        }
        struct HostCand {
            int32_t score;
            double ng_d, nf_d;
            int64_t c0, c1, d0, d1;
        };
        std::vector<HostCand> hc(keep_n);
        constexpr double X_PARAM_D = -8261653936315654576.0;
        for (uint32_t i = 0; i < keep_n; i++) {
            int64_t c0 = cands[i].c0, c1 = cands[i].c1, d0 = cands[i].d0, d1 = cands[i].d1;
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
            hc[i] = {cands[i].score, ng_d, nf_d, c0, c1, d0, d1};
        }
        // Deduplicate C4 conjugates across score buckets by sorting on (ng_d, nf_d) first, then re-sorting by score
        std::sort(hc.begin(), hc.end(), [](const HostCand &a, const HostCand &b) {
            if (a.ng_d != b.ng_d) return a.ng_d < b.ng_d;
            if (a.nf_d != b.nf_d) return a.nf_d < b.nf_d;
            return a.score > b.score;
        });
        std::vector<HostCand> uniq;
        uniq.reserve(keep_n);
        for (uint32_t i = 0; i < keep_n; i++) {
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
}
