// Gate 1 GPU E2E + Gate 2 5-prime CRT + Streaming GCS overhead test for bn-128.
//
// 1. Verifies GPU 5-prime Garner CRT-NTT polynomial multiplication bit-exact
//    against schoolbook F_p multiplication (sizes len=64, 512).
// 2. Runs REAL bn-128 end-to-end planted-x G_T DLP solve (d=60, d=120) using
//    the GPU 5-prime CRT-NTT engine + StreamingGcsDupSet + FrobBSGSTable!
// 3. Benchmarks 5-prime CRT-NTT + host copy + GCS hash/compress overhead at
//    k = 20, 22, 24 (measuring real overhead ratio vs pure NTT — checking the
//    assumed 1.25x factor in solvers/bn128/README.md!).
#include "bn128_field.hpp"
#include "gcs_external.hpp"
#include "ntt62_gpu.cuh"
#include "orbit_bn128.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <random>
#include <vector>

using namespace bn128;
using namespace bn128_gpu;

static int g_fails = 0;
#define CHECK(cond, msg) do {                                                                 \
    if (!(cond)) { fprintf(stderr, "FAIL [%d]: %s\n", __LINE__, msg); ++g_fails; }            \
} while (0)

static Poly poly_mul_gpu_wrapper(const Curve128& c, const Poly& a, const Poly& b) {
    if (a.empty() || b.empty()) return {};
    const uint64_t out_len = a.size() + b.size() - 1;
    Fp *da = nullptr, *db = nullptr, *dc = nullptr;
    CUDA_CHECK(cudaMalloc(&da, a.size() * sizeof(Fp)));
    CUDA_CHECK(cudaMalloc(&db, b.size() * sizeof(Fp)));
    CUDA_CHECK(cudaMalloc(&dc, out_len * sizeof(Fp)));
    CUDA_CHECK(cudaMemcpy(da, a.data(), a.size() * sizeof(Fp), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(db, b.data(), b.size() * sizeof(Fp), cudaMemcpyHostToDevice));
    poly_mul_crt5_gpu(c, da, a.size(), db, b.size(), dc, out_len);
    Poly out(out_len);
    CUDA_CHECK(cudaMemcpy(out.data(), dc, out_len * sizeof(Fp), cudaMemcpyDeviceToHost));
    cudaFree(dc);
    cudaFree(db);
    cudaFree(da);
    return out;
}

static void bench_crt5_vs_ntt(const Curve128& c, int logN) {
    const uint64_t N = 1ULL << logN;
    const uint64_t len = N / 2;
    std::mt19937_64 rng(0xB128C5ULL ^ static_cast<uint64_t>(logN));
    Poly h_a(len), h_b(len), h_out(len);
    for (uint64_t i = 0; i < len; ++i) {
        Fp fa{{rng(), rng()}};
        Fp fb{{rng(), rng()}};
        if (u128_cmp(fa.v, c.p.m) >= 0) fa.v[1] &= 0x7fffffffffffffffULL;
        if (u128_cmp(fb.v, c.p.m) >= 0) fb.v[1] &= 0x7fffffffffffffffULL;
        h_a[i] = fa;
        h_b[i] = fb;
    }

    Fp *da = nullptr, *db = nullptr, *dc = nullptr;
    CUDA_CHECK(cudaMalloc(&da, len * sizeof(Fp)));
    CUDA_CHECK(cudaMalloc(&db, len * sizeof(Fp)));
    CUDA_CHECK(cudaMalloc(&dc, len * sizeof(Fp)));
    CUDA_CHECK(cudaMemcpy(da, h_a.data(), len * sizeof(Fp), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(db, h_b.data(), len * sizeof(Fp), cudaMemcpyHostToDevice));

    // Pre-allocate 5 residue buffers + plans once (models real streaming block!)
    uint64_t* d_res[NUM_CRT_PRIMES];
    uint64_t* d_tmp = nullptr;
    NttPlan plans[NUM_CRT_PRIMES];
    for (int i = 0; i < NUM_CRT_PRIMES; ++i) {
        CUDA_CHECK(cudaMalloc(&d_res[i], N * sizeof(uint64_t)));
        plans[i].init(logN, PRIMES[i]);
    }
    CUDA_CHECK(cudaMalloc(&d_tmp, N * sizeof(uint64_t)));
    Garner5Gpu g = make_garner5_gpu(c);
    const uint32_t gridN = static_cast<uint32_t>((N + 255ULL) / 256ULL);
    const uint32_t gridL = static_cast<uint32_t>((len + 255ULL) / 256ULL);

    // Warmup
    for (int i = 0; i < NUM_CRT_PRIMES; ++i) {
        k_fp128_to_ntt_mont<<<gridN, 256u>>>(da, len, d_res[i], N, PRIMES[i]);
        k_fp128_to_ntt_mont<<<gridN, 256u>>>(db, len, d_tmp, N, PRIMES[i]);
        plans[i].forward_ntt(d_res[i]);
        plans[i].forward_ntt(d_tmp);
        k_pointwise_mul<<<gridN, 256u>>>(d_res[i], d_tmp, N, PRIMES[i]);
        plans[i].inverse_ntt(d_res[i]);
    }
    k_crt5_to_fp128<<<gridL, 256u>>>(d_res[0], d_res[1], d_res[2], d_res[3], d_res[4], dc, len, g);
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t e0, e1, e2, e3;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventCreate(&e2));
    CUDA_CHECK(cudaEventCreate(&e3));

    float ms_ntt = 0.0f, ms_pack = 0.0f, ms_crt = 0.0f;
    const int ITERS = 3;
    for (int it = 0; it < ITERS; ++it) {
        float pk = 0.0f, nt = 0.0f;
        for (int i = 0; i < NUM_CRT_PRIMES; ++i) {
            CUDA_CHECK(cudaEventRecord(e0));
            k_fp128_to_ntt_mont<<<gridN, 256u>>>(da, len, d_res[i], N, PRIMES[i]);
            k_fp128_to_ntt_mont<<<gridN, 256u>>>(db, len, d_tmp, N, PRIMES[i]);
            CUDA_CHECK(cudaEventRecord(e1));
            plans[i].forward_ntt(d_res[i]);
            plans[i].forward_ntt(d_tmp);
            k_pointwise_mul<<<gridN, 256u>>>(d_res[i], d_tmp, N, PRIMES[i]);
            plans[i].inverse_ntt(d_res[i]);
            CUDA_CHECK(cudaEventRecord(e2));
            CUDA_CHECK(cudaEventSynchronize(e2));
            float a = 0, b = 0;
            CUDA_CHECK(cudaEventElapsedTime(&a, e0, e1));
            CUDA_CHECK(cudaEventElapsedTime(&b, e1, e2));
            pk += a;
            nt += b;
        }
        CUDA_CHECK(cudaEventRecord(e2));
        k_crt5_to_fp128<<<gridL, 256u>>>(d_res[0], d_res[1], d_res[2], d_res[3], d_res[4], dc, len, g);
        CUDA_CHECK(cudaEventRecord(e3));
        CUDA_CHECK(cudaEventSynchronize(e3));
        float cr = 0;
        CUDA_CHECK(cudaEventElapsedTime(&cr, e2, e3));
        ms_pack += pk;
        ms_ntt += nt;
        ms_crt += cr;
    }
    ms_pack /= ITERS;
    ms_ntt /= ITERS;
    ms_crt /= ITERS;

    // Also measure D2H + StreamingGcsDupSet (hash + sort + Golomb-Rice compress)
    const auto t0 = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaMemcpy(h_out.data(), dc, len * sizeof(Fp), cudaMemcpyDeviceToHost));
    const auto t1 = std::chrono::steady_clock::now();
    const std::filesystem::path tmp = std::filesystem::temp_directory_path() / ("bn128_gate2_k" + std::to_string(logN));
    std::filesystem::remove_all(tmp);
    const uint32_t eff = choose_eff_bits(len, std::max<uint64_t>(16ULL, len / 256ULL));
    StreamingGcsDupSet sg(tmp, eff, 0, static_cast<size_t>(len), 4096);
    for (uint64_t i = 0; i < len; ++i) sg.pass1_insert(StreamingGcsDupSet::hash_pair(h_out[i].v[0], h_out[i].v[1]));
    StreamingGcsStats gs = sg.finalize_pass1();
    const auto t2 = std::chrono::steady_clock::now();
    std::filesystem::remove_all(tmp);

    const double ms_d2h = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double ms_gcs = std::chrono::duration<double, std::milli>(t2 - t1).count();
    const double gpu_tot = ms_pack + ms_ntt + ms_crt;
    printf("GATE2 k=%2d (out=%7llu): ntt=%6.2fms pack=%5.2fms crt=%5.2fms (gpu_oh=%.2fx) | d2h=%5.2fms gcs=%6.2fms (%.2f b/e, sh=%.2f, dups=%llu)\n",
           logN, static_cast<unsigned long long>(len), ms_ntt, ms_pack, ms_crt,
           gpu_tot / ms_ntt, ms_d2h, ms_gcs, gs.bits_per_entry, gs.shannon_bits,
           static_cast<unsigned long long>(gs.dup_keys));

    cudaEventDestroy(e3);
    cudaEventDestroy(e2);
    cudaEventDestroy(e1);
    cudaEventDestroy(e0);
    cudaFree(d_tmp);
    for (int i = 0; i < NUM_CRT_PRIMES; ++i) {
        cudaFree(d_res[i]);
        plans[i].destroy();
    }
    cudaFree(dc);
    cudaFree(db);
    cudaFree(da);
}

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("bn-128 Gate 1/2 GPU test suite on %s (SM %d.%d, %.2f GiB):\n",
           prop.name, prop.major, prop.minor,
           static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));

    Curve128 c = make_bn128_params();

    // 1. Exact 5-prime Garner CRT-NTT poly mul vs schoolbook F_p mul
    std::mt19937_64 rng(0xB1282026ULL);
    for (size_t len : {64ULL, 512ULL}) {
        Poly a(len), b(len);
        for (size_t i = 0; i < len; ++i) {
            a[i] = fp_mod_p(c, Fp{{rng(), rng() & 0x7fffffffffffffffULL}});
            b[i] = fp_mod_p(c, Fp{{rng(), rng() & 0x7fffffffffffffffULL}});
        }
        Poly ref = poly_mul_schoolbook(c, a, b);
        Poly got = poly_mul_gpu_wrapper(c, a, b);
        bool ok = (ref.size() == got.size());
        for (size_t i = 0; ok && i < ref.size(); ++i) {
            if (!fp_eq(ref[i], got[i])) ok = false;
        }
        CHECK(ok, "GPU 5-prime CRT-NTT poly mul matches schoolbook F_p");
        printf("  [ok] CRT5-NTT poly_mul len=%zu matches schoolbook bit-for-bit\n", len);
    }

    // 2. REAL bn-128 E2E planted-x G_T DLP solve using GPU 5-prime CRT-NTT!
    {
        Fp12 g = bn128_gt_generator(c, 1ULL);
        for (uint64_t d : {60ULL, 120ULL}) {
            Fr om = bn128_omega_for_d(c, d);
            const size_t i_star = 17, j_star = 29;
            const Fr alpha = Fr{{111111ULL, 1ULL}};
            const Fr beta = Fr{{222222ULL, 3ULL}};
            const Fr gamma = Fr{{333333ULL, 5ULL}};
            const Fr delta = Fr{{444444ULL, 7ULL}};
            const Fr h_true = fr_pow_u64_canon(c, om, 37ULL % d);
            const Fr rhs = fr_add_canon(c, gamma, fr_mul_canon(c, Fr{{j_star, 0ULL}}, delta));
            const Fr lhs_s = fr_add_canon(c, alpha, fr_mul_canon(c, Fr{{i_star, 0ULL}}, beta));
            const Fr x_true = fr_sub_canon(c, fr_mul_canon(c, h_true, rhs), lhs_s);
            const Fp12 z = fp12_pow_fr(c, g, x_true);

            OrbitSolveConfig128 cfg{};
            cfg.d = d;
            cfg.omega_H = om;
            cfg.M_A = 48;
            cfg.M_B = 48;
            cfg.alpha = alpha;
            cfg.beta = beta;
            cfg.gamma = gamma;
            cfg.delta = delta;
            cfg.work_dir = std::filesystem::temp_directory_path() / ("bn128_gpu_e2e_d" + std::to_string(d));
            std::filesystem::remove_all(cfg.work_dir);
            cfg.pmul = poly_mul_gpu_wrapper;

            OrbitSolveResult128 res = solve_gt_dlp_bn128(c, g, z, cfg);
            std::filesystem::remove_all(cfg.work_dir);
            CHECK(res.found && fr_eq(res.x, x_true), "GPU bn-128 E2E planted-x solve exact");
            printf("  [ok] REAL GPU bn-128 E2E DLP solve d=%llu (M_A=M_B=48): EXACT x recovered!\n",
                   static_cast<unsigned long long>(d));
        }
    }

    // 3. Gate 2 overhead benchmark: 5-prime CRT-NTT + D2H + StreamingGcsDupSet (k=20, 22, 24)
    printf("Gate 2 overhead benchmark (5-prime CRT-NTT + D2H + GCS):\n");
    for (int k : {20, 22, 24}) {
        bench_crt5_vs_ntt(c, k);
    }

    if (g_fails != 0) return 1;
    printf("ALL BN-128 GATE 1/2 GPU E2E TESTS PASSED\n");
    return 0;
}
