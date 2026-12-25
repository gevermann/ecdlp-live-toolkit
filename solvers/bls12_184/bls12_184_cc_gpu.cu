// Clean-room MIT CUDA 7x62-bit inner-NTT verifier & benchmarker for bls12-184
// cyclic-correlation (d = 12 * 148 * 67 * 6,355,609 = 756,266,626,128 = 2^39.46, P = 2^24).
//
// Determinant guard: d * (p - 1)^2 < 2^406.46.
//   - GPU: 7 x <2^62 primes, log2(prod) = 434.00 > 406.46 (896 MiB total at P = 2^24!).
//   - CPU: 9 x <2^50 primes, log2(prod) = 449.95 > 406.46 (4q < 2^52 Harvey-lazy).
// All primes satisfy lcm(12 * 148 * 67, 2^24) | (q - 1).
//
// Reuses the verified Harvey-Shoup inner-NTT CUDA kernel from solvers/bn128_cc/bn128_cc_gpu.cu.
// Build: make -C solvers/bls12_184 cc-gpu SM=120
#define CC_CUSTOM_PRIMES 1
namespace {
struct Prime62CC;
}
#include <cstdint>

namespace {
struct Prime62CC {
    uint64_t q;
    uint64_t q2;
    uint64_t q_inv;
    uint64_t one_mont;
    uint64_t r2;
    uint64_t w_root;   // primitive 2^CC_ROOT_EXP-th root (standard form; 2^24 here)
};
} // namespace

static inline Prime62CC bls184_make_prime(uint64_t q, uint64_t w_2_24_std) {
    uint64_t inv = 1ULL;
    for (int i = 0; i < 6; ++i) inv *= (2ULL - q * inv);
    const uint64_t one_m = static_cast<uint64_t>((static_cast<unsigned __int128>(1) << 64) % q);
    const uint64_t r2 = static_cast<uint64_t>((static_cast<unsigned __int128>(one_m) * one_m) % q);
    return Prime62CC{q, 2ULL * q, static_cast<uint64_t>(0ULL - inv), one_m, r2, w_2_24_std};
}

static constexpr const char *CC_CURVE_NAME = "bls12-184";
static constexpr const char *CC_PRIMES_LABEL = "BLS12_184_PRIMES62";
static constexpr int CC_NUM_PRIMES = 7;
static constexpr int CC_ROOT_EXP = 24;
static constexpr int CC_BENCH_KS[] = {20, 22, 24};
static constexpr uint64_t CC_RNG_SEED = 0xB184CC62ULL;
static const Prime62CC PRIMES_RAW[CC_NUM_PRIMES] = {
    bls184_make_prime(4611681800316518401ULL, 3640671693567742303ULL),
    bls184_make_prime(4611680303050653697ULL, 1751970371249775657ULL),
    bls184_make_prime(4611677308518924289ULL, 3661025694543546172ULL),
    bls184_make_prime(4611675686480904193ULL, 3058757020047611671ULL),
    bls184_make_prime(4611672192860553217ULL, 2565008677262992589ULL),
    bls184_make_prime(4611670695594688513ULL, 1014072859340328664ULL),
    bls184_make_prime(4611668824012357633ULL, 3780516016480317640ULL),
};

#define CC_PRIME_TYPE_DEFINED 1
#include "../bn128_cc/bn128_cc_gpu.cu"
