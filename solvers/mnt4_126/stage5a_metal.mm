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
#include <vector>

struct SplitPrimeHost {
    uint32_t p;
    float log2p;
    uint64_t barrett;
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

static id<MTLDevice> g_dev = nil;
static id<MTLCommandQueue> g_queue = nil;
static id<MTLComputePipelineState> g_pso = nil;
static id<MTLComputePipelineState> g_pso_enum = nil;
static id<MTLBuffer> g_primes_buf = nil;
static id<MTLBuffer> g_combos_buf = nil;
static id<MTLBuffer> g_in_buf = nil;
static id<MTLBuffer> g_bases_buf = nil;
static id<MTLBuffer> g_out_buf = nil;
static id<MTLBuffer> g_cnt_buf = nil;
static size_t g_in_cap = 0;
static size_t g_bases_cap = 0;
static size_t g_out_cap = 0;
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
        return {p, std::log2f((float)p), mu};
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
    @autoreleasepool {
        size_t need_in = (size_t)n_vecs * 9 * sizeof(int64_t);
        if (need_in > g_in_cap) {
            g_in_buf = [g_dev newBufferWithLength:need_in options:MTLResourceStorageModeShared];
            g_in_cap = need_in;
        }
        size_t need_out = (size_t)max_out * 9 * sizeof(int64_t);
        if (need_out > g_out_cap) {
            g_out_buf = [g_dev newBufferWithLength:need_out options:MTLResourceStorageModeShared];
            g_out_cap = need_out;
        }
        std::memcpy(g_in_buf.contents, in_vecs, need_in);
        uint32_t zero = 0;
        std::memcpy(g_cnt_buf.contents, &zero, sizeof(uint32_t));

        ScoreParamsHost P = {(uint32_t)n_vecs, g_n_primes, (uint32_t)max_out, max_rem};
        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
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
    @autoreleasepool {
        size_t need_b = (size_t)n_bases * 49 * sizeof(int64_t);
        if (need_b > g_bases_cap) {
            g_bases_buf = [g_dev newBufferWithLength:need_b options:MTLResourceStorageModeShared];
            g_bases_cap = need_b;
        }
        size_t need_out = (size_t)max_out * 9 * sizeof(int64_t);
        if (need_out > g_out_cap) {
            g_out_buf = [g_dev newBufferWithLength:need_out options:MTLResourceStorageModeShared];
            g_out_cap = need_out;
        }
        std::memcpy(g_bases_buf.contents, bases_in, need_b);
        uint32_t zero = 0;
        std::memcpy(g_cnt_buf.contents, &zero, sizeof(uint32_t));

        EnumParamsHost P = {(uint32_t)n_bases, g_n_combos, g_n_primes, (uint32_t)max_out, max_nb, max_rem};
        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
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
