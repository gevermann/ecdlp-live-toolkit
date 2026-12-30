// Exact verified bls12-184 cyclic-correlation parameters & CRT prime sets.
//
// Credits:
//   - CAND_730B_P20 L3-resident split, 8x<2^50 Hoeffding-bounded CRT primes,
//     and BLS12-184 live break (#3637, 6.46 h / $34.63) by Juho Hanhimaki (MIT License):
//       https://github.com/juho-hanhimaki/bls12-184-campaign
//       https://github.com/juho-hanhimaki/cyclic-correlation-gaussian-period-dlp
//   - AWS i7ie.48xlarge (120 TB NVMe, b=27) deployment data point from
//     Odin Freuler (@odin_free), ecdlp.live proof #4267.
//
// Curve:
//   p = 0x00b551a9c27acd335b8b8e94ab0bb5d9923dd44d82589c4f (184-bit)
//   r = 0x0a7e999cce302f6ff19cd85de7627b71                 (124-bit, u = +0x73310b6c)
//   log2(p) / log2(r) = 1.4872 > 4/3 (L = 1 regime)
//
// Two verified 3-level Frobenius-folded cyclic-correlation presets:
//   1. BLS12_184_756G_P24 (deterministic 9x<2^50 CPU / 7x<2^62 GPU):
//        d = 12 * 148 * 67 * 6,355,609 = 756,266,626,128 (2^39.460), P = 2^24
//   2. CAND_730B_P20 (Hoeffding-bounded 8x<2^50 CPU, Zen 5 L3-resident 16 MiB pair!):
//        d = 12 * 481 * 259 * 488,893 = 730,869,612,564 (2^39.411), P = 2^20
//        log2(Q) = 399.53 vs RMS sigma = 2^383.13 -> (Q/2)/sigma = 2^15.40 (43,336 sigma)
#pragma once

#include <array>
#include <cstdint>

namespace bls12_184_cc {

struct PrimeSpec50 {
    uint64_t q;
    uint64_t prim_root;
    uint64_t w_2_24;
};

static constexpr uint64_t BLS12_184_D = 756266626128ULL;
static constexpr uint64_t BLS12_184_N1 = 148ULL;
static constexpr uint64_t BLS12_184_N2 = 67ULL;
static constexpr uint64_t BLS12_184_N3 = 6355609ULL;
static constexpr int BLS12_184_LOG2_P = 24;
// Exact omega in F_r* of order d = 756,266,626,128 with omega^(d/12) == p mod r (a = 1 exact)
static constexpr uint64_t BLS12_184_OMEGA_LO = 0xc4adab4acafbe2f6ULL;
static constexpr uint64_t BLS12_184_OMEGA_HI = 0x09c25ddfb823ec20ULL;
static constexpr uint64_t BLS12_184_G_R = 10ULL; // primitive root mod r

// 9 x <2^50 Harvey-lazy CPU primes (4q < 2^52, log2(prod) = 449.95 > 406.46)
static constexpr std::array<PrimeSpec50, 9> BLS12_184_PRIMES50 = {{
    {1124945753014273ULL, 10ULL,  493317444238611ULL},
    {1124820980858881ULL, 13ULL,  970819721345184ULL},
    {1124197120081921ULL, 11ULL, 1010544533307548ULL},
    {1122824626372609ULL,  7ULL, 1057977453165640ULL},
    {1121077816197121ULL,  7ULL,  225500995941496ULL},
    {1119705322487809ULL, 19ULL,   35342405826071ULL},
    {1119331006021633ULL,  7ULL,  593462617932341ULL},
    {1118956689555457ULL, 10ULL,  516601815793507ULL},
    {1118582373089281ULL, 29ULL,   34438637609086ULL},
}};

struct PrimeSpec62 {
    uint64_t q;
    uint64_t w_2_24;
};

// 7 x <2^62 CUDA inner-NTT primes (log2(prod) = 434.00 > 406.46)
static constexpr std::array<PrimeSpec62, 7> BLS12_184_PRIMES62 = {{
    {4611681800316518401ULL, 3640671693567742303ULL},
    {4611680303050653697ULL, 1751970371249775657ULL},
    {4611677308518924289ULL, 3661025694543546172ULL},
    {4611675686480904193ULL, 3058757020047611671ULL},
    {4611672192860553217ULL, 2565008677262992589ULL},
    {4611670695594688513ULL, 1014072859340328664ULL},
    {4611668824012357633ULL, 3780516016480317640ULL},
}};

// CAND_730B_P20 L3-resident preset (Juho Hanhimaki, MIT License; bls12-184-campaign):
//   d = 730,869,612,564 = 12 * 481 * 259 * 488,893 (2^39.411), P = 2^20 (16 MiB A+B pair!)
//   8 x <2^50 Hoeffding-bounded CRT primes: lcm(12*481*259, 2^20, 36) = 1,175,674,945,536 | (q - 1)
//   log2(Q) = 399.529 vs RMS sigma = 2^383.125 -> (Q/2)/sigma = 2^15.40 (43,336 sigma)
static constexpr uint64_t BLS12_184_CAND730_D = 730869612564ULL;
static constexpr uint64_t BLS12_184_CAND730_N1A = 481ULL;    // 13 * 37
static constexpr uint64_t BLS12_184_CAND730_N1B = 259ULL;    //  7 * 37
static constexpr uint64_t BLS12_184_CAND730_N2 = 488893ULL;  // prime
static constexpr int BLS12_184_CAND730_LOG2_P = 20;
static constexpr uint64_t BLS12_184_CAND730_OMEGA_LO = 0x2b1c6fef40ceae8dULL;
static constexpr uint64_t BLS12_184_CAND730_OMEGA_HI = 0x04ecdca306fee731ULL;

static constexpr std::array<PrimeSpec50, 8> BLS12_184_CAND730_PRIMES50 = {{
    {1111012823531521ULL, 17ULL, 0ULL},
    {1100431749021697ULL,  5ULL, 0ULL},
    {1096904724185089ULL, 22ULL, 0ULL},
    {1091026349457409ULL, 11ULL, 0ULL},
    {1072215550328833ULL,  5ULL, 0ULL},
    {1071039875383297ULL,  5ULL, 0ULL},
    {1059283125927937ULL,  5ULL, 0ULL},
    {1046350701527041ULL, 19ULL, 0ULL},
}};

} // namespace bls12_184_cc
