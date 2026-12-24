// Exact verified bls12-184 cyclic-correlation parameters & CRT prime sets.
//
// Curve:
//   p = 0x00b551a9c27acd335b8b8e94ab0bb5d9923dd44d82589c4f (184-bit)
//   r = 0x0a7e999cce302f6ff19cd85de7627b71                 (124-bit, u = +0x73310b6c)
//   log2(p) / log2(r) = 1.4872 > 4/3 (L = 1 regime)
//
// 3-level Frobenius-folded cyclic-correlation splitting:
//   d = 12 * 148 * 67 * 6,355,609 = 756,266,626,128 (2^39.460)
//   d | (r - 1), 2 * 6,355,609 = 12,711,218 < P = 2^24 (128 MiB/prime -> 896 MiB for all 7 GPU primes!)
//   Determinant guard: d * (p - 1)^2 < 2^406.46
//   Step: lcm(12 * 148 * 67, 2^24) = 124,772,155,392 (36.86 bits)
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

} // namespace bls12_184_cc
