#include "ntt62.hpp"

#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#ifdef __APPLE__
#include <sys/sysctl.h>
#include <sys/types.h>
#elif defined(__linux__)
#include <unistd.h>
#endif

namespace {

using namespace bls12_184;

uint64_t query_host_phys_ram_bytes() {
#ifdef __APPLE__
    uint64_t memsize = 0;
    size_t len = sizeof(memsize);
    if (sysctlbyname("hw.memsize", &memsize, &len, nullptr, 0) == 0 && memsize > 0) {
        return memsize;
    }
    return 0;
#elif defined(__linux__)
    long pages = sysconf(_SC_PHYS_PAGES);
    long page_size = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && page_size > 0) {
        return static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_size);
    }
    return 0;
#else
    return 0;
#endif
}

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline uint64_t gen_elem(size_t idx, uint64_t seed, uint64_t q) {
    return splitmix64(static_cast<uint64_t>(idx) ^ seed) % q;
}

void fill_array(uint64_t* a, size_t n, uint64_t seed, uint64_t q, unsigned threads) {
    detail::parallel_for(n, threads, [a, seed, q](size_t begin, size_t end, size_t) {
        for (size_t i = begin; i < end; ++i) {
            a[i] = gen_elem(i, seed, q);
        }
    });
}

// Compute sum_{i=0}^{n-1} a[i] * (w_mont)^i mod q in canonical [0, q) using parallel chunks.
uint64_t eval_poly_at_root(
    const uint64_t* a, size_t n, uint64_t w_mont, const NTTPrime& p, unsigned threads) {
    const unsigned nthreads = detail::resolve_threads(threads);
    const size_t workers = std::min<size_t>(nthreads, std::max<size_t>(1, n / 4096));
    std::vector<uint64_t> partials(workers, 0ULL);

    detail::parallel_for(n, static_cast<unsigned>(workers),
        [a, w_mont, &p, &partials](size_t begin, size_t end, size_t tid) {
            // Horner's method backward on [begin, end) gives sum_{j=0}^{len-1} a[begin+j] * w^j
            // (canonical input -> multiply by w_mont produces result * R^{-1}, wait: keep in Mont!)
            uint64_t acc_mont = 0ULL;
            for (size_t i = end; i > begin; --i) {
                uint64_t coeff_mont = to_mont(a[i - 1], p);
                acc_mont = mont_add(mont_mul(acc_mont, w_mont, p), coeff_mont, p);
            }
            const uint64_t shift = pow_mod_mont(w_mont, static_cast<uint64_t>(begin), p);
            partials[tid] = mont_mul(acc_mont, shift, p);
        });

    uint64_t total_mont = 0ULL;
    for (uint64_t v : partials) {
        total_mont = mont_add(total_mont, v, p);
    }
    return from_mont(total_mont, p);
}

// Quick algebraic self-test on small k = 0..14 (roundtrip + cyclic convolution vs naive)
bool verify_small_k_suite(const PrimeContext& ctx, unsigned threads) {
    const NTTPrime& p = ctx.prime;
    for (size_t k = 0; k <= 14; ++k) {
        const size_t n = size_t(1) << k;
        std::vector<uint64_t> a(n), orig(n);
        fill_array(a.data(), n, 0x123456789abcdef0ULL + k, p.q, threads);
        orig = a;

        // Forward + Inverse roundtrip
        ntt_fwd(a.data(), n, ctx, threads);
        // Check frequency K = min(n - 1, 1 + (k * 3) % n)
        if (n >= 1) {
            const size_t K = (n > 1) ? ((1 + k * 7) % n) : 0;
            const uint64_t w_N_K = pow_mod_mont(ctx.roots_fwd_mont[k], static_cast<uint64_t>(K), p);
            const uint64_t expected_dft = eval_poly_at_root(orig.data(), n, w_N_K, p, threads);
            const size_t layout_idx = ntt_fwd_layout_index(K, k);
            if (a[layout_idx] != expected_dft) {
                std::fprintf(stderr,
                    "Small-k forward DFT mismatch at k=%zu K=%zu: got=0x%" PRIx64
                    " expected=0x%" PRIx64 "\n",
                    k, K, a[layout_idx], expected_dft);
                return false;
            }
        }
        ntt_inv(a.data(), n, ctx, threads);
        if (a != orig) {
            std::fprintf(stderr, "Small-k roundtrip mismatch at k=%zu\n", k);
            return false;
        }

        // Cyclic convolution check against naive O(n^2) for k <= 10, and sparse check for k = 11..14
        std::vector<uint64_t> b(n, 0ULL), b_orig(n, 0ULL);
        if (k <= 10) {
            fill_array(b.data(), n, 0xfedcba9876543210ULL + k, p.q, threads);
            b_orig = b;
            a = orig;
            ntt_convolve_inplace(a.data(), b.data(), n, ctx, threads, /*mont_io=*/false);
            for (size_t i = 0; i < n; ++i) {
                uint64_t expected_mont = 0ULL;
                for (size_t j = 0; j < n; ++j) {
                    const size_t idx_b = (i + n - j) & (n - 1);
                    const uint64_t prod = mont_mul(to_mont(orig[j], p), to_mont(b_orig[idx_b], p), p);
                    expected_mont = mont_add(expected_mont, prod, p);
                }
                if (a[i] != from_mont(expected_mont, p)) {
                    std::fprintf(stderr, "Convolution mismatch at k=%zu i=%zu\n", k, i);
                    return false;
                }
            }
        } else {
            // Sparse polynomial b(X) = c0 + c1 * X^s + c2 * X^t
            const size_t s = n / 3;
            const size_t t = (2 * n) / 3 + 1;
            const uint64_t c0 = gen_elem(0, 0xaaaaULL, p.q);
            const uint64_t c1 = gen_elem(1, 0xbbbbULL, p.q);
            const uint64_t c2 = gen_elem(2, 0xccccULL, p.q);
            b[0] = c0;
            b[s] = c1;
            b[t] = c2;
            a = orig;
            for (size_t i = 0; i < n; ++i) {
                a[i] = to_mont(a[i], p);
                b[i] = to_mont(b[i], p);
            }
            ntt_convolve_inplace(a.data(), b.data(), n, ctx, threads, /*mont_io=*/true);
            for (size_t i = 0; i < n; ++i) {
                uint64_t term0 = mont_mul(to_mont(orig[i], p), to_mont(c0, p), p);
                uint64_t term1 = mont_mul(to_mont(orig[(i + n - s) & (n - 1)], p), to_mont(c1, p), p);
                uint64_t term2 = mont_mul(to_mont(orig[(i + n - t) & (n - 1)], p), to_mont(c2, p), p);
                uint64_t expected = from_mont(mont_add(term0, mont_add(term1, term2, p), p), p);
                if (from_mont(a[i], p) != expected) {
                    std::fprintf(stderr, "Sparse convolution (mont_io) mismatch at k=%zu i=%zu\n", k, i);
                    return false;
                }
            }
        }
    }
    return true;
}

bool verify_large_ntt(
    uint64_t* a, size_t k, const PrimeContext& ctx, unsigned threads, uint64_t seed) {
    const NTTPrime& p = ctx.prime;
    const size_t n = size_t(1) << k;

    fill_array(a, n, seed, p.q, threads);

    // Spot-check frequencies in O(N) before transforming
    std::vector<size_t> test_freqs = {0};
    if (n > 1) {
        test_freqs.push_back(1);
    }
    if (n > 8) {
        const size_t k_sq = (k & 1) ? (k - 1) : k;
        const size_t R = size_t(1) << (k_sq >> 1);
        test_freqs.push_back((R + 3) % n);
        test_freqs.push_back(n - 5);
    }
    std::vector<uint64_t> expected_dft(test_freqs.size());
    for (size_t idx = 0; idx < test_freqs.size(); ++idx) {
        const size_t K = test_freqs[idx];
        const uint64_t w_N_K = pow_mod_mont(ctx.roots_fwd_mont[k], static_cast<uint64_t>(K), p);
        expected_dft[idx] = eval_poly_at_root(a, n, w_N_K, p, threads);
    }

    ntt_fwd(a, n, ctx, threads);

    for (size_t idx = 0; idx < test_freqs.size(); ++idx) {
        const size_t K = test_freqs[idx];
        const size_t layout_idx = ntt_fwd_layout_index(K, k);
        if (a[layout_idx] != expected_dft[idx]) {
            std::fprintf(stderr,
                "Forward DFT spot-check failed at k=%zu K=%zu (layout_idx=%zu): "
                "got=0x%" PRIx64 " expected=0x%" PRIx64 "\n",
                k, K, layout_idx, a[layout_idx], expected_dft[idx]);
            return false;
        }
    }

    ntt_inv(a, n, ctx, threads);

    // Full exact roundtrip verification regenerating expected values on the fly (0 extra RAM)
    std::atomic<size_t> first_mismatch{n};
    detail::parallel_for(n, threads, [a, seed, &p, &first_mismatch](size_t begin, size_t end, size_t) {
        for (size_t i = begin; i < end; ++i) {
            if (a[i] != gen_elem(i, seed, p.q)) {
                size_t cur = first_mismatch.load(std::memory_order_relaxed);
                while (i < cur && !first_mismatch.compare_exchange_weak(cur, i)) {}
                break;
            }
        }
    });
    if (first_mismatch.load() != n) {
        const size_t bad = first_mismatch.load();
        std::fprintf(stderr,
            "Roundtrip INTT(NTT(a)) == a failed at k=%zu idx=%zu: got=0x%" PRIx64
            " expected=0x%" PRIx64 "\n",
            k, bad, a[bad], gen_elem(bad, seed, p.q));
        return false;
    }
    return true;
}

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s [options]\n"
        "  --k <0..35>              Log2 NTT size (repeatable)\n"
        "  --suite <name>           smoke (20,22,24) | local (20,22,24,26,28) | epyc (33,34,35)\n"
        "  --threads <T>            Number of worker threads (default: hardware_concurrency)\n"
        "  --iters <I>              Benchmark iterations per k (default: 3, or 1 for k >= 32)\n"
        "  --prime-idx <0..6>       Index into NTT_PRIMES[7] (default: 0)\n"
        "  --verify / --no-verify   Run O(N) algebraic + full roundtrip verification\n"
        "  --dry-run                Validate prime/twiddles and print memory plan without allocating 8N\n"
        "  --force                  Bypass host 90%% physical RAM safety guard\n"
        "  --help                   Show this help message\n",
        prog);
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<size_t> ks;
    unsigned threads = detail::resolve_threads(0);
    int explicit_iters = -1;
    size_t prime_idx = 0;
    bool verify = false;
    bool dry_run = false;
    bool force = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--k") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for --k\n");
                return 1;
            }
            long val = std::strtol(argv[++i], nullptr, 10);
            if (val < 0 || val > 35) {
                std::fprintf(stderr, "Invalid --k %ld (must be in 0..35)\n", val);
                return 1;
            }
            ks.push_back(static_cast<size_t>(val));
        } else if (arg == "--suite") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for --suite\n");
                return 1;
            }
            const std::string suite = argv[++i];
            if (suite == "smoke") {
                ks.insert(ks.end(), {20, 22, 24});
            } else if (suite == "local") {
                ks.insert(ks.end(), {20, 22, 24, 26, 28});
            } else if (suite == "epyc") {
                ks.insert(ks.end(), {33, 34, 35});
            } else {
                std::fprintf(stderr, "Unknown --suite '%s' (expected smoke|local|epyc)\n", suite.c_str());
                return 1;
            }
        } else if (arg == "--threads") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for --threads\n");
                return 1;
            }
            long val = std::strtol(argv[++i], nullptr, 10);
            if (val <= 0) {
                std::fprintf(stderr, "Invalid --threads %ld\n", val);
                return 1;
            }
            threads = static_cast<unsigned>(val);
        } else if (arg == "--iters") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for --iters\n");
                return 1;
            }
            long val = std::strtol(argv[++i], nullptr, 10);
            if (val <= 0) {
                std::fprintf(stderr, "Invalid --iters %ld\n", val);
                return 1;
            }
            explicit_iters = static_cast<int>(val);
        } else if (arg == "--prime-idx") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for --prime-idx\n");
                return 1;
            }
            long val = std::strtol(argv[++i], nullptr, 10);
            if (val < 0 || val >= static_cast<long>(NUM_NTT_PRIMES)) {
                std::fprintf(stderr, "Invalid --prime-idx %ld (must be in 0..6)\n", val);
                return 1;
            }
            prime_idx = static_cast<size_t>(val);
        } else if (arg == "--verify") {
            verify = true;
        } else if (arg == "--no-verify") {
            verify = false;
        } else if (arg == "--dry-run") {
            dry_run = true;
        } else if (arg == "--force") {
            force = true;
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", arg.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    if (ks.empty()) {
        ks = {20, 22, 24};
    }

    const PrimeContext ctx(prime_idx);
    if (!ctx.self_check()) {
        std::fprintf(stderr, "PrimeContext self_check() failed for prime_idx=%zu\n", prime_idx);
        return 1;
    }

    const uint64_t phys_ram = query_host_phys_ram_bytes();

    // Check RAM guard before allocating anything
    if (!dry_run && !force && phys_ram > 0) {
        for (size_t k : ks) {
            const size_t n = size_t(1) << k;
            const uint64_t array_bytes = static_cast<uint64_t>(n) * sizeof(uint64_t);
            const uint64_t scratch_bytes = static_cast<uint64_t>(ntt_scratch_bytes(n, threads));
            const uint64_t total_bytes = array_bytes + scratch_bytes;
            if (static_cast<__uint128_t>(total_bytes) * 10 >
                static_cast<__uint128_t>(phys_ram) * 9) {
                const double req_gib = static_cast<double>(total_bytes) / double(1ULL << 30);
                const double ram_gib = static_cast<double>(phys_ram) / double(1ULL << 30);
                const double limit_gib = 0.90 * ram_gib;
                std::fprintf(stderr,
                    "RAM guard triggered for k=%zu (N=%" PRIu64 "): required %.3f GiB "
                    "(array %.3f GiB + scratch %.3f MiB) exceeds 90%% of physical host RAM "
                    "(%.3f GiB / %.3f GiB). Re-run with --dry-run to inspect the memory plan "
                    "or --force to override.\n",
                    k, static_cast<uint64_t>(n), req_gib,
                    static_cast<double>(array_bytes) / double(1ULL << 30),
                    static_cast<double>(scratch_bytes) / double(1ULL << 20),
                    limit_gib, ram_gib);
                return 2;
            }
        }
    }

    if (verify && !dry_run) {
        if (!verify_small_k_suite(ctx, threads)) {
            return 1;
        }
    }

    for (size_t k : ks) {
        const size_t n = size_t(1) << k;
        const uint64_t array_bytes = static_cast<uint64_t>(n) * sizeof(uint64_t);
        const uint64_t scratch_bytes = static_cast<uint64_t>(ntt_scratch_bytes(n, threads));
        const uint64_t total_bytes = array_bytes + scratch_bytes;
        const double gib = static_cast<double>(array_bytes) / double(1ULL << 30);

        if (dry_run) {
            const double ram_gib = phys_ram > 0 ? static_cast<double>(phys_ram) / double(1ULL << 30) : 0.0;
            std::printf(
                "k=%zu N=%zu GiB=%.3f threads=%u q_i=0x%016" PRIx64
                " array_GiB=%.3f scratch_MiB=%.3f total_GiB=%.3f host_ram_GiB=%.3f dry_run=OK\n",
                k, n, gib, threads, ctx.prime.q,
                gib,
                static_cast<double>(scratch_bytes) / double(1ULL << 20),
                static_cast<double>(total_bytes) / double(1ULL << 30),
                ram_gib);
            std::fflush(stdout);
            continue;
        }

        const int iters = (explicit_iters > 0) ? explicit_iters : (k >= 32 ? 1 : 3);

        detail::HugePageBuffer<uint64_t> a(n);
        const uint64_t seed = 0x55aa55aa11223344ULL + k;

        bool verify_ok = true;
        if (verify) {
            verify_ok = verify_large_ntt(a.data(), k, ctx, threads, seed);
            if (!verify_ok) {
                std::printf(
                    "k=%zu N=%zu GiB=%.3f threads=%u q_i=0x%016" PRIx64 " verify=FAIL\n",
                    k, n, gib, threads, ctx.prime.q);
                return 1;
            }
        } else {
            fill_array(a.data(), n, seed, ctx.prime.q, threads);
        }

        // Warmup for smaller sizes (skip warmup at k >= 30 to avoid doubling long runs)
        if (k < 30) {
            ntt_fwd(a.data(), n, ctx, threads);
            ntt_inv(a.data(), n, ctx, threads);
        }

        double total_fwd_s = 0.0;
        double total_inv_s = 0.0;
        for (int it = 0; it < iters; ++it) {
            const auto t0 = std::chrono::steady_clock::now();
            ntt_fwd(a.data(), n, ctx, threads);
            const auto t1 = std::chrono::steady_clock::now();
            ntt_inv(a.data(), n, ctx, threads);
            const auto t2 = std::chrono::steady_clock::now();
            total_fwd_s += std::chrono::duration<double>(t1 - t0).count();
            total_inv_s += std::chrono::duration<double>(t2 - t1).count();
        }

        const double fwd_s = total_fwd_s / iters;
        const double inv_s = total_inv_s / iters;
        const double fwd_ms = fwd_s * 1e3;
        const double inv_ms = inv_s * 1e3;
        const double elem_per_s = static_cast<double>(n) / fwd_s;
        const double gb_per_s = (8.0 * static_cast<double>(n)) / fwd_s / 1e9;

        std::printf(
            "k=%zu N=%zu GiB=%.3f threads=%u q_i=0x%016" PRIx64
            " fwd_ms=%.3f inv_ms=%.3f elem_per_s=%.3e gb_per_s=%.3f verify=%s\n",
            k, n, gib, threads, ctx.prime.q,
            fwd_ms, inv_ms, elem_per_s, gb_per_s,
            verify ? "PASS" : "SKIPPED");
        std::fflush(stdout);
    }

    return 0;
}
