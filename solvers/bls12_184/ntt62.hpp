#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <thread>
#include <vector>

#ifdef __linux__
#include <sys/mman.h>
#endif

namespace bls12_184 {

// -----------------------------------------------------------------------------
// Seven 58-bit NTT primes: q_i = k_i * 2^40 + 1 < 2^58.
// Product Q = prod q_i > 2^405.99, covering d * (p - 1)^2 < 2^403 for d <= 2^35,
// while leaving 32*q_i < 2^63 signed int64_t headroom for reduction-free lazy
// Barrett Stockham butterflies across all m <= 17 layers (adapted from Chien, Lin & Yang,
// ePrint 2026/3450, ML-DSA NTT on Cortex-M4, scaled to 58-bit signed Barrett arithmetic).
// -----------------------------------------------------------------------------
struct NTTPrime {
    uint64_t q;              // Prime modulus (< 2^58)
    uint64_t q2;             // 2 * q (< 2^59)
    uint64_t q_inv;          // -q^{-1} mod 2^64
    uint64_t one_mont;       // 2^64 mod q
    uint64_t r2;             // 2^128 mod q
    uint64_t prim_root;      // Canonical primitive root mod q
    uint64_t omega_2_40;     // Canonical primitive 2^40-th root of unity
    uint64_t omega_2_40_mont;// Montgomery-form primitive 2^40-th root of unity
};

inline constexpr size_t NUM_NTT_PRIMES = 7;

inline constexpr std::array<NTTPrime, NUM_NTT_PRIMES> NTT_PRIMES = {{
    {
        0x03ffee0000000001ULL,
        0x07ffdc0000000002ULL,
        0x03ffedffffffffffULL,
        0x00047fffffffffc0ULL,
        0x00f554efe937a97bULL,
        3ULL,
        0x023f146965e0f4ecULL,
        0x02a662a431a5a48eULL,
    },
    {
        0x03ffc70000000001ULL,
        0x07ff8e0000000002ULL,
        0x03ffc6ffffffffffULL,
        0x000e3fffffffffc0ULL,
        0x01a501392c6ec92cULL,
        11ULL,
        0x0194fa1f21cf3874ULL,
        0x0337242c29e73839ULL,
    },
    {
        0x03ffc60000000001ULL,
        0x07ff8c0000000002ULL,
        0x03ffc5ffffffffffULL,
        0x000e7fffffffffc0ULL,
        0x011a936d05ace24cULL,
        7ULL,
        0x0026b9fb7edbb582ULL,
        0x0158aab62563bda9ULL,
    },
    {
        0x03ffbe0000000001ULL,
        0x07ff7c0000000002ULL,
        0x03ffbdffffffffffULL,
        0x00107fffffffffc0ULL,
        0x023813eb9cafa954ULL,
        3ULL,
        0x03375ad6ca9a7dc5ULL,
        0x03840b1bada9405dULL,
    },
    {
        0x03ffb40000000001ULL,
        0x07ff680000000002ULL,
        0x03ffb3ffffffffffULL,
        0x0012ffffffffffc0ULL,
        0x018fe5b94cc0c250ULL,
        14ULL,
        0x00d4d7b3cd161e30ULL,
        0x015957c115cd1246ULL,
    },
    {
        0x03ffac0000000001ULL,
        0x07ff580000000002ULL,
        0x03ffabffffffffffULL,
        0x0014ffffffffffc0ULL,
        0x0020cdb6f402142dULL,
        3ULL,
        0x02c76146c0396348ULL,
        0x00c3a25ec76d8a29ULL,
    },
    {
        0x03ff7f0000000001ULL,
        0x07fefe0000000002ULL,
        0x03ff7effffffffffULL,
        0x00203fffffffffc0ULL,
        0x00951cdb3a5e2a5fULL,
        3ULL,
        0x01dd0ecd3b599e54ULL,
        0x00e7ec850b5b1958ULL,
    },
}};

// -----------------------------------------------------------------------------
// Harvey Lazy Montgomery Arithmetic (R = 2^64, [0, 2q) lazy invariant)
// For q < 2^58, up to 46q < 2^64. For a, b in [0, 2q) (or a < 46q, b < q):
// prod = a * b < 46q^2 < 2^64 * q, and t = prod + (uint64_t)(prod * q_inv) * q < 1.72 * 2^64 * q < 2^123.
// Hence (t >> 64) < 2q with zero overflow and no branches.
// -----------------------------------------------------------------------------
inline constexpr uint64_t reduce2q(uint64_t a, const NTTPrime& p) {
    return a >= p.q2 ? a - p.q2 : a;
}

inline constexpr uint64_t reduce1q(uint64_t a, const NTTPrime& p) {
    return a >= p.q ? a - p.q : a;
}

inline constexpr uint64_t mont_mul_lazy(uint64_t a, uint64_t b, const NTTPrime& p) {
    __uint128_t prod = static_cast<__uint128_t>(a) * b;
    uint64_t m = static_cast<uint64_t>(prod) * p.q_inv;
    __uint128_t t = prod + static_cast<__uint128_t>(m) * p.q;
    return static_cast<uint64_t>(t >> 64);
}

inline constexpr uint64_t mont_mul(uint64_t a, uint64_t b, const NTTPrime& p) {
    return reduce1q(mont_mul_lazy(a, b, p), p);
}

// -----------------------------------------------------------------------------
// Signed 58-bit Lazy Barrett Arithmetic (adapted from Chien, Lin & Yang,
// ePrint 2026/3450, ML-DSA NTT on Cortex-M4, scaled to 58-bit signed Barrett arithmetic)
// For q < 2^58, 32*q < 2^63. Storing only Omega_ceil = ceil(w * 2^64 / q) for
// centered w in (-q/2, q/2) lets us recover w = mulhi_s64(Omega_ceil, q) EXACTLY
// (since 0 <= eps*q/2^64 < 1/64 < 1). Butterflies compute x +/- (y*w - t*q) with
// zero conditional reduction across up to m = 17 layers (B_0 <= 2q => B_17 < 22q < 32q).
// -----------------------------------------------------------------------------
inline constexpr int64_t mulhi_s64(int64_t a, int64_t b) {
    return static_cast<int64_t>((static_cast<__int128>(a) * static_cast<__int128>(b)) >> 64);
}

inline constexpr int64_t to_signed_centered(uint64_t w_canon, uint64_t q) {
    return (w_canon > (q >> 1)) ? (static_cast<int64_t>(w_canon) - static_cast<int64_t>(q))
                                : static_cast<int64_t>(w_canon);
}

inline constexpr int64_t barrett_ceil_s64(int64_t w, uint64_t q) {
    const __int128 num = static_cast<__int128>(w) * (static_cast<__int128>(1) << 64);
    const __int128 den = static_cast<__int128>(q);
    __int128 quo = num / den;
    if (num % den > 0) quo += 1;  // ceil toward +inf
    return static_cast<int64_t>(quo);
}

inline constexpr int64_t barrett_round_s64(int64_t w, uint64_t q) {
    const __int128 num = static_cast<__int128>(w) * (static_cast<__int128>(1) << 64);
    const __int128 den = static_cast<__int128>(q);
    if (num >= 0) return static_cast<int64_t>((num + den / 2) / den);
    return -static_cast<int64_t>((-num + den / 2) / den);
}

inline constexpr int64_t barrett_mul_s64(int64_t a, int64_t w, int64_t om, int64_t q) {
    const int64_t t = mulhi_s64(a, om);
    return static_cast<int64_t>(static_cast<uint64_t>(a) * static_cast<uint64_t>(w) -
                                static_cast<uint64_t>(t) * static_cast<uint64_t>(q));
}

inline constexpr int64_t barrett_invq_s64(uint64_t q) {
    return static_cast<int64_t>((static_cast<__uint128_t>(1) << 64) / q);
}

// Exact reduction of x in [-32q, 32q] to canonical [0, q) for q < 2^58.
inline constexpr uint64_t reduce_signed_canon(int64_t x, int64_t q, int64_t invq_s64) {
    const int64_t t = mulhi_s64(x, invq_s64);
    int64_t r = static_cast<int64_t>(static_cast<uint64_t>(x) -
                                     static_cast<uint64_t>(t) * static_cast<uint64_t>(q));
    if (r >= q) r -= q;
    if (r < 0) r += q;
    return static_cast<uint64_t>(r);
}

inline constexpr uint64_t shoup_precomp(uint64_t w, uint64_t q) {
    return static_cast<uint64_t>((static_cast<__uint128_t>(w) << 64) / q);
}

inline constexpr uint64_t shoup_mul_lazy(uint64_t a, uint64_t w, uint64_t w_shoup, uint64_t q) {
    uint64_t t = static_cast<uint64_t>((static_cast<__uint128_t>(a) * w_shoup) >> 64);
    return a * w - t * q;
}

inline constexpr uint64_t mont_add_lazy(uint64_t a, uint64_t b, const NTTPrime& p) {
    uint64_t s = a + b;
    return s >= p.q2 ? s - p.q2 : s;
}

inline constexpr uint64_t mont_sub_lazy(uint64_t a, uint64_t b, const NTTPrime& p) {
    uint64_t d = a + p.q2 - b;
    return d >= p.q2 ? d - p.q2 : d;
}

inline constexpr uint64_t mont_add(uint64_t a, uint64_t b, const NTTPrime& p) {
    uint64_t s = a + b;
    return s >= p.q ? s - p.q : s;
}

inline constexpr uint64_t mont_sub(uint64_t a, uint64_t b, const NTTPrime& p) {
    return a >= b ? (a - b) : (a + p.q - b);
}

inline constexpr uint64_t to_mont(uint64_t a, const NTTPrime& p) {
    return mont_mul(a, p.r2, p);
}

inline constexpr uint64_t from_mont(uint64_t a, const NTTPrime& p) {
    return mont_mul(a, 1ULL, p);
}

inline constexpr uint64_t pow_mod_mont(uint64_t base_mont, uint64_t exp, const NTTPrime& p) {
    uint64_t res = p.one_mont;
    uint64_t cur = reduce1q(base_mont, p);
    while (exp > 0) {
        if (exp & 1ULL) {
            res = mont_mul(res, cur, p);
        }
        exp >>= 1;
        if (exp > 0) {
            cur = mont_mul(cur, cur, p);
        }
    }
    return res;
}

inline constexpr uint64_t pow_mod(uint64_t base_canon, uint64_t exp, const NTTPrime& p) {
    return from_mont(pow_mod_mont(to_mont(base_canon % p.q, p), exp, p), p);
}

inline constexpr uint64_t inv_mod_mont(uint64_t a_mont, const NTTPrime& p) {
    return pow_mod_mont(a_mont, p.q - 2ULL, p);
}

inline constexpr uint64_t inv_mod(uint64_t a_canon, const NTTPrime& p) {
    return pow_mod(a_canon, p.q - 2ULL, p);
}

// Compile-time verification of prime constants
namespace detail {
inline constexpr bool verify_prime_constants(const NTTPrime& p) {
    if (p.q >= (1ULL << 58)) return false;
    // Enforce fp_mod_qi precondition: a.v[i] - (a.v[i] >> 58) * q < 2*q
    if (((1ULL << 58) - p.q) * 63ULL >= p.q) return false;
    if (p.q2 != 2ULL * p.q) return false;
    if (((p.q - 1ULL) & ((1ULL << 40) - 1ULL)) != 0ULL) return false;
    if (p.q * p.q_inv != ~0ULL) return false;
    uint64_t two64_mod_q = static_cast<uint64_t>((static_cast<__uint128_t>(1) << 64) % p.q);
    if (p.one_mont != two64_mod_q) return false;
    uint64_t two128_mod_q = static_cast<uint64_t>(
        (static_cast<__uint128_t>(two64_mod_q) << 64) % p.q);
    if (p.r2 != two128_mod_q) return false;
    if (mont_mul(p.one_mont, p.one_mont, p) != p.one_mont) return false;
    if (to_mont(1ULL, p) != p.one_mont) return false;
    if (from_mont(p.one_mont, p) != 1ULL) return false;
    uint64_t k_exp = (p.q - 1ULL) >> 40;
    if (pow_mod(p.prim_root, k_exp, p) != p.omega_2_40) return false;
    if (to_mont(p.omega_2_40, p) != p.omega_2_40_mont) return false;
    if (pow_mod_mont(p.omega_2_40_mont, 1ULL << 39, p) != p.q - p.one_mont) return false;
    if (pow_mod_mont(p.omega_2_40_mont, 1ULL << 40, p) != p.one_mont) return false;
    // Compile-time signed 58-bit Barrett boundary checks
    const int64_t qs = static_cast<int64_t>(p.q);
    const int64_t half_q = static_cast<int64_t>((p.q - 1ULL) >> 1);
    const int64_t invq = barrett_invq_s64(p.q);
    if (static_cast<__uint128_t>(32) * p.q >= (static_cast<__uint128_t>(1) << 63)) return false;
    const int64_t test_ws[5] = {0, 1, -1, half_q, -half_q};
    for (int64_t w : test_ws) {
        const int64_t oc = barrett_ceil_s64(w, p.q);
        if (mulhi_s64(oc, qs) != w) return false;
        const int64_t ornd = barrett_round_s64(w, p.q);
        const int64_t a_hi = 22 * qs;
        const int64_t r1 = barrett_mul_s64(a_hi, w, oc, qs);
        const int64_t r2 = barrett_mul_s64(-a_hi, w, ornd, qs);
        if (reduce_signed_canon(r1, qs, invq) != 0ULL) return false;
        if (reduce_signed_canon(r2, qs, invq) != 0ULL) return false;
    }
    const int64_t test_xs[6] = {
        -32 * qs, -22 * qs - 1, -1, 0, 22 * qs + 1, 32 * qs
    };
    for (int64_t x : test_xs) {
        const uint64_t c = reduce_signed_canon(x, qs, invq);
        if (c >= p.q) return false;
        int64_t rem = x % qs;
        if (rem < 0) rem += qs;
        if (c != static_cast<uint64_t>(rem)) return false;
    }
    return true;
}

inline constexpr bool verify_all_primes() {
    for (size_t i = 0; i < NUM_NTT_PRIMES; ++i) {
        if (!verify_prime_constants(NTT_PRIMES[i])) return false;
    }
    return true;
}
static_assert(verify_all_primes(), "NTT_PRIMES constant verification failed");
}  // namespace detail

// -----------------------------------------------------------------------------
// PrimeContext: Precomputed roots of unity and 2^{-k} in Montgomery form
// -----------------------------------------------------------------------------
struct PrimeContext {
    NTTPrime prime{};
    std::array<uint64_t, 41> roots_fwd_mont{};
    std::array<uint64_t, 41> roots_inv_mont{};
    std::array<uint64_t, 41> inv_pow2_mont{};
    uint64_t inv_2_mont = 0;

    constexpr PrimeContext() : PrimeContext(NTT_PRIMES[0]) {}

    explicit constexpr PrimeContext(size_t idx)
        : PrimeContext(NTT_PRIMES[idx < NUM_NTT_PRIMES ? idx : 0]) {}

    explicit constexpr PrimeContext(const NTTPrime& p) : prime(p) {
        roots_fwd_mont[40] = p.omega_2_40_mont;
        for (int k = 39; k >= 0; --k) {
            roots_fwd_mont[k] = mont_mul(roots_fwd_mont[k + 1], roots_fwd_mont[k + 1], p);
        }
        roots_inv_mont[40] = inv_mod_mont(roots_fwd_mont[40], p);
        for (int k = 39; k >= 0; --k) {
            roots_inv_mont[k] = mont_mul(roots_inv_mont[k + 1], roots_inv_mont[k + 1], p);
        }
        inv_2_mont = to_mont((p.q + 1ULL) >> 1, p);
        inv_pow2_mont[0] = p.one_mont;
        for (size_t k = 1; k <= 40; ++k) {
            inv_pow2_mont[k] = mont_mul(inv_pow2_mont[k - 1], inv_2_mont, p);
        }
    }

    constexpr bool self_check() const {
        if (!detail::verify_prime_constants(prime)) return false;
        if (roots_fwd_mont[0] != prime.one_mont) return false;
        if (roots_fwd_mont[1] != prime.q - prime.one_mont) return false;
        if (roots_inv_mont[0] != prime.one_mont) return false;
        if (roots_inv_mont[1] != prime.q - prime.one_mont) return false;
        for (size_t k = 0; k <= 40; ++k) {
            if (mont_mul(roots_fwd_mont[k], roots_inv_mont[k], prime) != prime.one_mont) {
                return false;
            }
        }
        uint64_t pow2_mont = prime.one_mont;
        uint64_t two_mont = mont_add(prime.one_mont, prime.one_mont, prime);
        for (size_t k = 0; k <= 40; ++k) {
            if (mont_mul(pow2_mont, inv_pow2_mont[k], prime) != prime.one_mont) {
                return false;
            }
            pow2_mont = mont_mul(pow2_mont, two_mont, prime);
        }
        return true;
    }
};

// -----------------------------------------------------------------------------
// Internal Helpers: Parallel Execution, Stockham NTT, Cache-Blocked Transpose
// -----------------------------------------------------------------------------
namespace detail {

inline unsigned resolve_threads(unsigned threads) {
    if (threads > 0) return threads;
    unsigned hw = std::thread::hardware_concurrency();
    return hw > 0 ? hw : 1u;
}

inline size_t log2_pow2(size_t n) {
    if (n == 0 || (n & (n - 1)) != 0) {
        throw std::invalid_argument("NTT size n must be a non-zero power of 2");
    }
    size_t k = 0;
    while ((size_t(1) << k) < n) {
        ++k;
    }
    if (k > 35) {
        throw std::invalid_argument("NTT size exceeds maximum supported N = 2^35");
    }
    return k;
}

template <typename Fn>
inline void parallel_for(size_t count, unsigned threads, Fn&& fn) {
    if (count == 0) return;
    unsigned nthreads = resolve_threads(threads);
    size_t workers = std::min<size_t>(nthreads, count);
    if (workers <= 1) {
        fn(size_t(0), count, size_t(0));
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(workers - 1);
    const size_t base = count / workers;
    const size_t rem = count % workers;
    size_t cur = 0;
    for (size_t tid = 0; tid < workers; ++tid) {
        const size_t len = base + (tid < rem ? 1 : 0);
        const size_t begin = cur;
        const size_t end = cur + len;
        cur = end;
        if (tid + 1 < workers) {
            pool.emplace_back([&, begin, end, tid]() { fn(begin, end, tid); });
        } else {
            fn(begin, end, tid);
        }
    }
    for (auto& th : pool) {
        th.join();
    }
}

// RAII buffer backed by 2 MiB-aligned mmap + MADV_HUGEPAGE on Linux (for THP / reduced dTLB misses).
// Deliberately does NOT zero-fill so callers can perform parallel first-touch for NUMA locality.
template <typename T>
class HugePageBuffer {
public:
    HugePageBuffer() = default;

    explicit HugePageBuffer(size_t count) : size_(count) {
        if (count == 0) return;
        if (count > std::numeric_limits<size_t>::max() / sizeof(T)) {
            throw std::bad_alloc();
        }
        const size_t bytes = count * sizeof(T);
#ifdef __linux__
        constexpr size_t kHugePage = size_t(2) << 20;  // 2 MiB
        if (bytes >= kHugePage &&
            bytes <= std::numeric_limits<size_t>::max() - (2 * kHugePage - 1)) {
            const size_t aligned_len = (bytes + kHugePage - 1) & ~(kHugePage - 1);
            const size_t alloc_bytes = aligned_len + kHugePage;
            void* raw = ::mmap(nullptr, alloc_bytes, PROT_READ | PROT_WRITE,
                               MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (raw != MAP_FAILED) {
                const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw);
                const uintptr_t aligned_addr = (raw_addr + kHugePage - 1) & ~(kHugePage - 1);
                const size_t prefix = static_cast<size_t>(aligned_addr - raw_addr);
                if (prefix > 0) {
                    ::munmap(raw, prefix);
                }
                const size_t suffix = alloc_bytes - prefix - aligned_len;
                if (suffix > 0) {
                    ::munmap(reinterpret_cast<void*>(aligned_addr + aligned_len), suffix);
                }
                ::madvise(reinterpret_cast<void*>(aligned_addr), aligned_len, MADV_HUGEPAGE);
                ptr_ = reinterpret_cast<T*>(aligned_addr);
                mmap_len_ = aligned_len;
                used_mmap_ = true;
                return;
            }
        }
#endif
        void* p = nullptr;
        if (::posix_memalign(&p, 64, bytes) != 0 || p == nullptr) {
            throw std::bad_alloc();
        }
        ptr_ = static_cast<T*>(p);
    }

    ~HugePageBuffer() { release(); }

    HugePageBuffer(const HugePageBuffer&) = delete;
    HugePageBuffer& operator=(const HugePageBuffer&) = delete;

    HugePageBuffer(HugePageBuffer&& other) noexcept
        : ptr_(other.ptr_), size_(other.size_), mmap_len_(other.mmap_len_), used_mmap_(other.used_mmap_) {
        other.ptr_ = nullptr;
        other.size_ = 0;
        other.mmap_len_ = 0;
        other.used_mmap_ = false;
    }

    HugePageBuffer& operator=(HugePageBuffer&& other) noexcept {
        if (this != &other) {
            release();
            ptr_ = other.ptr_;
            size_ = other.size_;
            mmap_len_ = other.mmap_len_;
            used_mmap_ = other.used_mmap_;
            other.ptr_ = nullptr;
            other.size_ = 0;
            other.mmap_len_ = 0;
            other.used_mmap_ = false;
        }
        return *this;
    }

    T* data() noexcept { return ptr_; }
    const T* data() const noexcept { return ptr_; }
    size_t size() const noexcept { return size_; }
    bool uses_hugepage_mmap() const noexcept { return used_mmap_; }

    T& operator[](size_t i) noexcept { return ptr_[i]; }
    const T& operator[](size_t i) const noexcept { return ptr_[i]; }

private:
    void release() noexcept {
        if (!ptr_) return;
#ifdef __linux__
        if (used_mmap_) {
            ::munmap(static_cast<void*>(ptr_), mmap_len_);
        } else {
            std::free(ptr_);
        }
#else
        std::free(ptr_);
#endif
        ptr_ = nullptr;
        size_ = 0;
        mmap_len_ = 0;
        used_mmap_ = false;
    }

    T* ptr_ = nullptr;
    size_t size_ = 0;
    size_t mmap_len_ = 0;
    bool used_mmap_ = false;
};

// Build packed single-table Stockham twiddle multipliers Omega_ceil = ceil(w * 2^64 / q)
// for centered w in (-q/2, q/2), size R = 2^k (k >= 1).
// Exact w is recovered via mulhi_s64(Omega_ceil, q) with zero extra table storage.
inline void build_stockham_twiddles_s58(
    int64_t* tw_om_ceil, size_t k, uint64_t root_mont, const NTTPrime& p) {
    const size_t R = size_t(1) << k;
    if (k == 0) return;
    tw_om_ceil[0] = barrett_ceil_s64(1, p.q);
    const size_t half = R >> 1;
    int64_t* top = tw_om_ceil + half;
    if (half >= 8) {
        uint64_t cur_mont = p.one_mont;
        uint64_t lane_mont[8];
        for (size_t lane = 0; lane < 8; ++lane) {
            lane_mont[lane] = cur_mont;
            const int64_t w_s = to_signed_centered(from_mont(cur_mont, p), p.q);
            top[lane] = barrett_ceil_s64(w_s, p.q);
            cur_mont = mont_mul(cur_mont, root_mont, p);
        }
        const uint64_t step8 = cur_mont;
        for (size_t i = 8; i < half; i += 8) {
            for (size_t lane = 0; lane < 8; ++lane) {
                lane_mont[lane] = mont_mul(lane_mont[lane], step8, p);
                const int64_t w_s = to_signed_centered(from_mont(lane_mont[lane], p), p.q);
                top[i + lane] = barrett_ceil_s64(w_s, p.q);
            }
        }
    } else {
        uint64_t cur_mont = p.one_mont;
        for (size_t i = 0; i < half; ++i) {
            const int64_t w_s = to_signed_centered(from_mont(cur_mont, p), p.q);
            top[i] = barrett_ceil_s64(w_s, p.q);
            cur_mont = mont_mul(cur_mont, root_mont, p);
        }
    }
    for (size_t s = k - 1; s > 0; --s) {
        const size_t m = size_t(1) << (s - 1);
        const int64_t* next_tw = tw_om_ceil + (m << 1);
        int64_t* cur_tw = tw_om_ceil + m;
        for (size_t u = 0; u < m; ++u) {
            cur_tw[u] = next_tw[u << 1];
        }
    }
}

struct StockhamTwEntry {
    uint64_t key = 0;
    std::vector<int64_t> tw_om_ceil;
};

inline const int64_t* get_cached_tw_om_ceil(size_t m, bool inverse, const PrimeContext& ctx) {
    const uint64_t key = (ctx.prime.q << 6) | (static_cast<uint64_t>(m) << 1) | (inverse ? 1ULL : 0ULL);
    thread_local std::vector<StockhamTwEntry> cache;
    for (size_t i = 0; i < cache.size(); ++i) {
        if (cache[i].key == key) {
            if (i != 0) std::swap(cache[0], cache[i]);
            return cache[0].tw_om_ceil.data();
        }
    }
    if (cache.size() >= 256u) {
        cache.pop_back();
    }
    StockhamTwEntry entry;
    entry.key = key;
    const size_t R = size_t(1) << m;
    entry.tw_om_ceil.resize(R);
    const uint64_t root_mont = inverse ? ctx.roots_inv_mont[m] : ctx.roots_fwd_mont[m];
    build_stockham_twiddles_s58(entry.tw_om_ceil.data(), m, root_mont, ctx.prime);
    cache.insert(cache.begin(), std::move(entry));
    return cache[0].tw_om_ceil.data();
}

// Single-threaded Stockham NTT on length R = 2^k (0 <= k <= 12) using single-table
// signed 58-bit lazy Barrett butterflies (zero conditional reduction on add/sub).
inline void stockham_small(
    uint64_t* a, size_t k, const PrimeContext& ctx, bool inverse,
    uint64_t out_scale_mont, bool canon_out) {
    const NTTPrime& p = ctx.prime;
    const int64_t q = static_cast<int64_t>(p.q);
    const int64_t invq_s64 = barrett_invq_s64(p.q);
    const size_t n = size_t(1) << k;
    if (k == 0) {
        uint64_t v = a[0];
        if (out_scale_mont != p.one_mont) {
            v = mont_mul_lazy(v, out_scale_mont, p);
        }
        a[0] = canon_out ? reduce1q(v, p) : reduce2q(v, p);
        return;
    }

    thread_local std::vector<int64_t> scratch_buf(4096);
    int64_t* const scratch = scratch_buf.data();
    const int64_t* const tw_om_ceil = get_cached_tw_om_ceil(k, inverse, ctx);

    const bool apply_scale = (out_scale_mont != p.one_mont);
    const int64_t scale_w = apply_scale ? to_signed_centered(from_mont(out_scale_mont, p), p.q) : 0;
    const int64_t scale_om = apply_scale ? barrett_round_s64(scale_w, p.q) : 0;
    int64_t* a_s = reinterpret_cast<int64_t*>(a);

    for (size_t s = 0; s < k; ++s) {
        const size_t m = size_t(1) << s;
        const size_t L = n >> (s + 1);
        const int64_t* tw_os = tw_om_ceil + m;
        const int64_t* src = (s & 1) ? scratch : a_s;
        int64_t* dst = (s & 1) ? a_s : scratch;

        if (s + 1 == k && (k & 1) == 0 && (apply_scale || canon_out)) {
            for (size_t u0 = 0; u0 < m; ++u0) {
                const int64_t om = tw_os[u0];
                const int64_t w = mulhi_s64(om, q);
                const int64_t x = src[2 * u0];
                const int64_t y = src[2 * u0 + 1];
                const int64_t wy = barrett_mul_s64(y, w, om, q);
                int64_t v0 = static_cast<int64_t>(static_cast<uint64_t>(x) + static_cast<uint64_t>(wy));
                int64_t v1 = static_cast<int64_t>(static_cast<uint64_t>(x) - static_cast<uint64_t>(wy));
                if (apply_scale) {
                    v0 = barrett_mul_s64(v0, scale_w, scale_om, q);
                    v1 = barrett_mul_s64(v1, scale_w, scale_om, q);
                }
                dst[u0] = canon_out ? static_cast<int64_t>(reduce_signed_canon(v0, q, invq_s64)) : v0;
                dst[u0 + m] = canon_out ? static_cast<int64_t>(reduce_signed_canon(v1, q, invq_s64)) : v1;
            }
        } else if (L == 1) {
            for (size_t u0 = 0; u0 < m; ++u0) {
                const int64_t om = tw_os[u0];
                const int64_t w = mulhi_s64(om, q);
                const int64_t x = src[2 * u0];
                const int64_t y = src[2 * u0 + 1];
                const int64_t wy = barrett_mul_s64(y, w, om, q);
                dst[u0] = static_cast<int64_t>(static_cast<uint64_t>(x) + static_cast<uint64_t>(wy));
                dst[u0 + m] = static_cast<int64_t>(static_cast<uint64_t>(x) - static_cast<uint64_t>(wy));
            }
        } else {
            for (size_t u0 = 0; u0 < m; ++u0) {
                const int64_t om = tw_os[u0];
                const int64_t w = mulhi_s64(om, q);
                const int64_t* in0 = src + u0 * (2 * L);
                const int64_t* in1 = in0 + L;
                int64_t* out0 = dst + u0 * L;
                int64_t* out1 = out0 + (n >> 1);
                for (size_t r = 0; r < L; ++r) {
                    const int64_t x = in0[r];
                    const int64_t y = in1[r];
                    const int64_t wy = barrett_mul_s64(y, w, om, q);
                    out0[r] = static_cast<int64_t>(static_cast<uint64_t>(x) + static_cast<uint64_t>(wy));
                    out1[r] = static_cast<int64_t>(static_cast<uint64_t>(x) - static_cast<uint64_t>(wy));
                }
            }
        }
    }

    if ((k & 1) != 0) {
        if (apply_scale && canon_out) {
            for (size_t i = 0; i < n; ++i) {
                a[i] = reduce_signed_canon(barrett_mul_s64(scratch[i], scale_w, scale_om, q), q, invq_s64);
            }
        } else if (apply_scale) {
            for (size_t i = 0; i < n; ++i) {
                int64_t v = barrett_mul_s64(scratch[i], scale_w, scale_om, q);
                a[i] = static_cast<uint64_t>(v < 0 ? v + q : v);
            }
        } else if (canon_out) {
            for (size_t i = 0; i < n; ++i) {
                a[i] = reduce_signed_canon(scratch[i], q, invq_s64);
            }
        } else {
            std::memcpy(a, scratch, n * sizeof(uint64_t));
        }
    } else if (!canon_out && apply_scale) {
        for (size_t i = 0; i < n; ++i) {
            int64_t v = a_s[i];
            a[i] = static_cast<uint64_t>(v < 0 ? v + q : v);
        }
    }
}

// Row Stockham NTT of length R = 2^m (6 <= m <= 17) using single-table signed 58-bit
// lazy Barrett butterflies (zero conditional add/sub reduction across all m layers).
// Optionally fuses post-twiddle multiplication omega^0..omega^(R-1) (apply_tw = true)
// and/or a constant post-scale `const_scale_mont`, and optionally reduces output to [0, q).
// When apply_tw == true and canon_out == false, output is in [0, 1.72q) subset [0, 2q)
// (safe for Step 4 and mont_mul_lazy). When apply_tw == false and canon_out == true,
// output is canonical [0, q).
inline void row_stockham_ntt(
    uint64_t* row_u,
    uint64_t* scratch_u,
    size_t m,
    const int64_t* tw_om_ceil,
    const NTTPrime& p,
    int64_t invq_s64,
    bool apply_tw,
    uint64_t tw_base_mont,
    uint64_t tw_half_mont,
    uint64_t const_scale_mont,
    bool canon_out) {
    const size_t R = size_t(1) << m;
    const size_t half = R >> 1;
    const int64_t q = static_cast<int64_t>(p.q);
    const bool apply_scale = (const_scale_mont != p.one_mont);
    int64_t* row = reinterpret_cast<int64_t*>(row_u);
    int64_t* scratch = reinterpret_cast<int64_t*>(scratch_u);

    for (size_t s = 0; s < m; ++s) {
        const size_t blk = size_t(1) << s;
        const size_t L = R >> (s + 1);
        const int64_t* tw_os = tw_om_ceil + blk;
        const int64_t* src = (s & 1) ? scratch : row;
        int64_t* dst = (s & 1) ? row : scratch;

        if (L >= 8) {
            for (size_t u0 = 0; u0 < blk; ++u0) {
                const int64_t om = tw_os[u0];
                const int64_t w = mulhi_s64(om, q);
                const int64_t* in0 = src + u0 * (2 * L);
                const int64_t* in1 = in0 + L;
                int64_t* out0 = dst + u0 * L;
                int64_t* out1 = out0 + half;
                for (size_t r = 0; r < L; r += 8) {
                    for (size_t lane = 0; lane < 8; ++lane) {
                        const int64_t x = in0[r + lane];
                        const int64_t y = in1[r + lane];
                        const int64_t wy = barrett_mul_s64(y, w, om, q);
                        out0[r + lane] = static_cast<int64_t>(static_cast<uint64_t>(x) + static_cast<uint64_t>(wy));
                        out1[r + lane] = static_cast<int64_t>(static_cast<uint64_t>(x) - static_cast<uint64_t>(wy));
                    }
                }
            }
        } else if (L > 1) {
            for (size_t u0 = 0; u0 < blk; ++u0) {
                const int64_t om = tw_os[u0];
                const int64_t w = mulhi_s64(om, q);
                const int64_t* in0 = src + u0 * (2 * L);
                const int64_t* in1 = in0 + L;
                int64_t* out0 = dst + u0 * L;
                int64_t* out1 = out0 + half;
                for (size_t r = 0; r < L; ++r) {
                    const int64_t x = in0[r];
                    const int64_t y = in1[r];
                    const int64_t wy = barrett_mul_s64(y, w, om, q);
                    out0[r] = static_cast<int64_t>(static_cast<uint64_t>(x) + static_cast<uint64_t>(wy));
                    out1[r] = static_cast<int64_t>(static_cast<uint64_t>(x) - static_cast<uint64_t>(wy));
                }
            }
        } else {
            // Final stage (L == 1, blk == half >= 32, divisible by 8)
            if ((m & 1) == 0 && apply_tw) {
                const uint64_t bias = 24ULL * p.q;  // shifts [-22q, 22q] into [2q, 46q] < 2^64
                uint64_t w_lo[8], w_hi[8];
                uint64_t cur = p.one_mont;
                for (size_t lane = 0; lane < 8; ++lane) {
                    w_lo[lane] = cur;
                    w_hi[lane] = mont_mul(cur, tw_half_mont, p);
                    cur = mont_mul(cur, tw_base_mont, p);
                }
                const uint64_t step8 = cur;
                for (size_t u0 = 0; u0 < half; u0 += 8) {
                    for (size_t lane = 0; lane < 8; ++lane) {
                        const size_t idx = u0 + lane;
                        const int64_t om = tw_os[idx];
                        const int64_t w = mulhi_s64(om, q);
                        const int64_t x = src[2 * idx];
                        const int64_t y = src[2 * idx + 1];
                        const int64_t wy = barrett_mul_s64(y, w, om, q);
                        const uint64_t v0 = static_cast<uint64_t>(x) + static_cast<uint64_t>(wy) + bias;
                        const uint64_t v1 = static_cast<uint64_t>(x) - static_cast<uint64_t>(wy) + bias;
                        uint64_t z0 = mont_mul_lazy(v0, w_lo[lane], p);
                        uint64_t z1 = mont_mul_lazy(v1, w_hi[lane], p);
                        if (apply_scale) {
                            z0 = mont_mul_lazy(z0, const_scale_mont, p);
                            z1 = mont_mul_lazy(z1, const_scale_mont, p);
                        }
                        dst[idx] = static_cast<int64_t>(canon_out ? reduce1q(z0, p) : z0);
                        dst[idx + half] = static_cast<int64_t>(canon_out ? reduce1q(z1, p) : z1);
                        w_lo[lane] = mont_mul(w_lo[lane], step8, p);
                        w_hi[lane] = mont_mul(w_hi[lane], step8, p);
                    }
                }
            } else if ((m & 1) == 0 && (apply_scale || canon_out)) {
                const int64_t scale_w = apply_scale ? to_signed_centered(from_mont(const_scale_mont, p), p.q) : 0;
                const int64_t scale_om = apply_scale ? barrett_round_s64(scale_w, p.q) : 0;
                for (size_t u0 = 0; u0 < half; u0 += 8) {
                    for (size_t lane = 0; lane < 8; ++lane) {
                        const size_t idx = u0 + lane;
                        const int64_t om = tw_os[idx];
                        const int64_t w = mulhi_s64(om, q);
                        const int64_t x = src[2 * idx];
                        const int64_t y = src[2 * idx + 1];
                        const int64_t wy = barrett_mul_s64(y, w, om, q);
                        int64_t v0 = static_cast<int64_t>(static_cast<uint64_t>(x) + static_cast<uint64_t>(wy));
                        int64_t v1 = static_cast<int64_t>(static_cast<uint64_t>(x) - static_cast<uint64_t>(wy));
                        if (apply_scale) {
                            v0 = barrett_mul_s64(v0, scale_w, scale_om, q);
                            v1 = barrett_mul_s64(v1, scale_w, scale_om, q);
                        }
                        dst[idx] = canon_out ? static_cast<int64_t>(reduce_signed_canon(v0, q, invq_s64)) : v0;
                        dst[idx + half] = canon_out ? static_cast<int64_t>(reduce_signed_canon(v1, q, invq_s64)) : v1;
                    }
                }
            } else {
                for (size_t u0 = 0; u0 < half; u0 += 8) {
                    for (size_t lane = 0; lane < 8; ++lane) {
                        const size_t idx = u0 + lane;
                        const int64_t om = tw_os[idx];
                        const int64_t w = mulhi_s64(om, q);
                        const int64_t x = src[2 * idx];
                        const int64_t y = src[2 * idx + 1];
                        const int64_t wy = barrett_mul_s64(y, w, om, q);
                        dst[idx] = static_cast<int64_t>(static_cast<uint64_t>(x) + static_cast<uint64_t>(wy));
                        dst[idx + half] = static_cast<int64_t>(static_cast<uint64_t>(x) - static_cast<uint64_t>(wy));
                    }
                }
            }
        }
    }

    if ((m & 1) != 0) {
        // Odd m: result is in `scratch[0..R-1]`; copy back fusing twiddle/scale/reduce
        if (apply_tw) {
            const uint64_t bias = 24ULL * p.q;
            uint64_t w[8];
            uint64_t cur = p.one_mont;
            for (size_t lane = 0; lane < 8; ++lane) {
                w[lane] = cur;
                cur = mont_mul(cur, tw_base_mont, p);
            }
            const uint64_t step8 = cur;
            for (size_t c = 0; c < R; c += 8) {
                for (size_t lane = 0; lane < 8; ++lane) {
                    uint64_t v = mont_mul_lazy(static_cast<uint64_t>(scratch[c + lane]) + bias, w[lane], p);
                    if (apply_scale) {
                        v = mont_mul_lazy(v, const_scale_mont, p);
                    }
                    row[c + lane] = static_cast<int64_t>(canon_out ? reduce1q(v, p) : v);
                    w[lane] = mont_mul(w[lane], step8, p);
                }
            }
        } else if (apply_scale && canon_out) {
            const int64_t scale_w = to_signed_centered(from_mont(const_scale_mont, p), p.q);
            const int64_t scale_om = barrett_round_s64(scale_w, p.q);
            for (size_t c = 0; c < R; ++c) {
                row[c] = static_cast<int64_t>(
                    reduce_signed_canon(barrett_mul_s64(scratch[c], scale_w, scale_om, q), q, invq_s64));
            }
        } else if (apply_scale) {
            const int64_t scale_w = to_signed_centered(from_mont(const_scale_mont, p), p.q);
            const int64_t scale_om = barrett_round_s64(scale_w, p.q);
            for (size_t c = 0; c < R; ++c) {
                row[c] = barrett_mul_s64(scratch[c], scale_w, scale_om, q);
            }
        } else if (canon_out) {
            for (size_t c = 0; c < R; ++c) {
                row[c] = static_cast<int64_t>(reduce_signed_canon(scratch[c], q, invq_s64));
            }
        } else {
            std::memcpy(row, scratch, R * sizeof(uint64_t));
        }
    }
}

// Transpose 64x64 tile in-place within padded [64][65] buffer using 8x8 sub-blocks.
inline void transpose_64x64_buf(uint64_t tile[64][65]) {
    for (size_t bi = 0; bi < 64; bi += 8) {
        // Diagonal 8x8 block
        for (size_t i = 0; i < 8; ++i) {
            for (size_t j = i + 1; j < 8; ++j) {
                std::swap(tile[bi + i][bi + j], tile[bi + j][bi + i]);
            }
        }
        // Off-diagonal 8x8 blocks
        for (size_t bj = bi + 8; bj < 64; bj += 8) {
            for (size_t i = 0; i < 8; ++i) {
                for (size_t j = 0; j < 8; ++j) {
                    std::swap(tile[bi + i][bj + j], tile[bj + j][bi + i]);
                }
            }
        }
    }
}

struct TileScratch {
    uint64_t tA[64][65];
    uint64_t tB[64][65];
};

struct EvenStepWorkspace {
    std::vector<std::vector<uint64_t>> worker_bufs;
    std::vector<TileScratch> tile_bufs;

    void ensure(size_t workers, size_t R) {
        if (worker_bufs.size() < workers) worker_bufs.resize(workers);
        for (size_t i = 0; i < workers; ++i) {
            if (worker_bufs[i].size() < R) worker_bufs[i].resize(R);
        }
        if (tile_bufs.size() < workers) tile_bufs.resize(workers);
    }
};

inline EvenStepWorkspace& get_even_workspace(size_t workers, size_t R) {
    thread_local EvenStepWorkspace ws;
    ws.ensure(workers, R);
    return ws;
}

// In-place 64x64 cache-blocked square transpose of R x R matrix `a` (R >= 64, power of 2).
// Uses 512B contiguous row bursts (optimal for DRAM row buffers and cross-NUMA transfers) with
// software prefetching to hide latency on power-of-2 row strides. All indices use 64-bit size_t.
inline void transpose_square_inplace(
    uint64_t* a, size_t R, unsigned threads,
    TileScratch* ext_bufs = nullptr, size_t ext_workers = 0) {
    constexpr size_t kTile = 64;
    const size_t B = R >> 6;  // R / 64 >= 1
    const size_t total_tiles = (B * (B + 1)) >> 1;

    parallel_for(total_tiles, threads, [a, R, B, ext_bufs, ext_workers](size_t idx_begin, size_t idx_end, size_t tid) {
        std::vector<TileScratch> fallback;
        TileScratch* buf_ptr = nullptr;
        if (ext_bufs != nullptr && tid < ext_workers) {
            buf_ptr = &ext_bufs[tid];
        } else {
            fallback.resize(1);
            buf_ptr = &fallback[0];
        }
        auto& buf = *buf_ptr;

        auto prefix = [B](size_t tr) -> size_t {
            return tr * B - ((tr * (tr - 1)) >> 1);
        };
        size_t lo = 0;
        size_t hi = B;
        while (lo + 1 < hi) {
            const size_t mid = lo + ((hi - lo) >> 1);
            if (prefix(mid) <= idx_begin) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        size_t tr = lo;
        size_t tc = tr + (idx_begin - prefix(tr));

        for (size_t idx = idx_begin; idx < idx_end; ++idx) {
            const size_t row_off = tr << 6;
            const size_t col_off = tc << 6;

            if (tr == tc) {
                for (size_t i = 0; i < kTile; ++i) {
                    if (i + 4 < kTile) {
                        __builtin_prefetch(a + (row_off + i + 4) * R + col_off, 0, 1);
                    }
                    std::memcpy(buf.tA[i], a + (row_off + i) * R + col_off, kTile * sizeof(uint64_t));
                }
                transpose_64x64_buf(buf.tA);
                for (size_t i = 0; i < kTile; ++i) {
                    std::memcpy(a + (row_off + i) * R + col_off, buf.tA[i], kTile * sizeof(uint64_t));
                }
            } else {
                for (size_t i = 0; i < kTile; ++i) {
                    if (i + 4 < kTile) {
                        __builtin_prefetch(a + (row_off + i + 4) * R + col_off, 0, 1);
                    }
                    std::memcpy(buf.tA[i], a + (row_off + i) * R + col_off, kTile * sizeof(uint64_t));
                }
                transpose_64x64_buf(buf.tA);
                for (size_t i = 0; i < kTile; ++i) {
                    if (i + 4 < kTile) {
                        __builtin_prefetch(a + (col_off + i + 4) * R + row_off, 1, 1);
                    }
                    std::memcpy(buf.tB[i], a + (col_off + i) * R + row_off, kTile * sizeof(uint64_t));
                    std::memcpy(a + (col_off + i) * R + row_off, buf.tA[i], kTile * sizeof(uint64_t));
                }
                transpose_64x64_buf(buf.tB);
                for (size_t i = 0; i < kTile; ++i) {
                    std::memcpy(a + (row_off + i) * R + col_off, buf.tB[i], kTile * sizeof(uint64_t));
                }
            }

            ++tc;
            if (tc == B) {
                ++tr;
                tc = tr;
            }
        }
    });
}

// Even-k 4-step forward NTT: N = 2^k, k = 2m >= 12 (R = 2^m >= 64).
// Output is in 2D-transposed [k2, k1] layout, reduced to [0, q) if canon_out is true.
inline void ntt_fwd_4step_even(
    uint64_t* a, size_t k, const PrimeContext& ctx, unsigned threads, bool canon_out) {
    const NTTPrime& p = ctx.prime;
    const size_t m = k >> 1;
    const size_t R = size_t(1) << m;
    const uint64_t w_N = ctx.roots_fwd_mont[k];
    const uint64_t w_2R = ctx.roots_fwd_mont[m + 1];

    const int64_t invq_s64 = barrett_invq_s64(p.q);
    const int64_t* tw_om_ceil = get_cached_tw_om_ceil(m, false, ctx);

    // Reuse cached per-worker R-element & transpose scratch across calls
    const size_t workers = std::min<size_t>(resolve_threads(threads), R);
    EvenStepWorkspace& ws = get_even_workspace(workers, R);

    // Step 1: In-place R x R transpose
    transpose_square_inplace(a, R, threads, ws.tile_bufs.data(), workers);

    // Step 2: Parallel row Stockham NTTs fused with geometric twiddles w_N^(r*c)
    parallel_for(R, threads, [&](size_t r_begin, size_t r_end, size_t tid) {
        uint64_t* buf = ws.worker_bufs[tid].data();
        uint64_t tw_base = pow_mod_mont(w_N, r_begin, p);
        uint64_t tw_half = pow_mod_mont(w_2R, r_begin, p);
        for (size_t r = r_begin; r < r_end; ++r) {
            row_stockham_ntt(
                a + r * R, buf, m, tw_om_ceil, p, invq_s64,
                /*apply_tw=*/true, tw_base, tw_half, p.one_mont, /*canon_out=*/false);
            tw_base = mont_mul(tw_base, w_N, p);
            tw_half = mont_mul(tw_half, w_2R, p);
        }
    });

    // Step 3: In-place R x R transpose
    transpose_square_inplace(a, R, threads, ws.tile_bufs.data(), workers);

    // Step 4: Parallel row Stockham NTTs (output is [k2, k1] transposed)
    parallel_for(R, threads, [&](size_t r_begin, size_t r_end, size_t tid) {
        uint64_t* buf = ws.worker_bufs[tid].data();
        for (size_t r = r_begin; r < r_end; ++r) {
            row_stockham_ntt(
                a + r * R, buf, m, tw_om_ceil, p, invq_s64,
                /*apply_tw=*/false, 0ULL, 0ULL, p.one_mont, canon_out);
        }
    });
}

// Even-k 4-step inverse NTT: N = 2^k, k = 2m >= 12 (R = 2^m >= 64).
// Reverses transposed [k2, k1] input back to natural order, scaling by N^{-1} * extra_scale.
inline void ntt_inv_4step_even(
    uint64_t* a, size_t k, const PrimeContext& ctx,
    uint64_t extra_scale_mont, unsigned threads, bool canon_out) {
    const NTTPrime& p = ctx.prime;
    const size_t m = k >> 1;
    const size_t R = size_t(1) << m;
    const uint64_t w_N_inv = ctx.roots_inv_mont[k];
    const uint64_t w_2R_inv = ctx.roots_inv_mont[m + 1];
    const uint64_t total_scale_mont = mont_mul(ctx.inv_pow2_mont[k], extra_scale_mont, p);
    const int64_t invq_s64 = barrett_invq_s64(p.q);

    const int64_t* tw_om_ceil = get_cached_tw_om_ceil(m, true, ctx);

    const size_t workers = std::min<size_t>(resolve_threads(threads), R);
    EvenStepWorkspace& ws = get_even_workspace(workers, R);

    // Inv Step 1 (reverses Fwd Step 4): Row INTTs fused with w_N^{-k2 * c1}
    parallel_for(R, threads, [&](size_t r_begin, size_t r_end, size_t tid) {
        uint64_t* buf = ws.worker_bufs[tid].data();
        uint64_t tw_base = pow_mod_mont(w_N_inv, r_begin, p);
        uint64_t tw_half = pow_mod_mont(w_2R_inv, r_begin, p);
        for (size_t r = r_begin; r < r_end; ++r) {
            row_stockham_ntt(
                a + r * R, buf, m, tw_om_ceil, p, invq_s64,
                /*apply_tw=*/true, tw_base, tw_half, p.one_mont, /*canon_out=*/false);
            tw_base = mont_mul(tw_base, w_N_inv, p);
            tw_half = mont_mul(tw_half, w_2R_inv, p);
        }
    });

    // Inv Step 2 (reverses Fwd Step 3): In-place R x R transpose
    transpose_square_inplace(a, R, threads, ws.tile_bufs.data(), workers);

    // Inv Step 3 (reverses Fwd Step 2): Row INTTs fused with N^{-1} * extra_scale
    parallel_for(R, threads, [&](size_t r_begin, size_t r_end, size_t tid) {
        uint64_t* buf = ws.worker_bufs[tid].data();
        for (size_t r = r_begin; r < r_end; ++r) {
            row_stockham_ntt(
                a + r * R, buf, m, tw_om_ceil, p, invq_s64,
                /*apply_tw=*/false, 0ULL, 0ULL, total_scale_mont, canon_out);
        }
    });

    // Inv Step 4 (reverses Fwd Step 1): In-place R x R transpose back to natural order
    transpose_square_inplace(a, R, threads, ws.tile_bufs.data(), workers);
}

// Odd-k forward DIF pass on A[0..H-1] and A[H..2H-1] with H = 2^(k-1) >= 4096.
inline void odd_dif_pass(
    uint64_t* a, size_t H, uint64_t w_N_mont, const NTTPrime& p, unsigned threads) {
    uint64_t w2 = mont_mul(w_N_mont, w_N_mont, p);
    uint64_t w4 = mont_mul(w2, w2, p);
    uint64_t step8 = mont_mul(w4, w4, p);

    parallel_for(H >> 3, threads, [&](size_t blk_begin, size_t blk_end, size_t) {
        const size_t j_begin = blk_begin << 3;
        const size_t j_end = blk_end << 3;
        uint64_t w[8];
        uint64_t cur = pow_mod_mont(w_N_mont, j_begin, p);
        for (size_t lane = 0; lane < 8; ++lane) {
            w[lane] = cur;
            cur = mont_mul(cur, w_N_mont, p);
        }
        uint64_t* a0 = a;
        uint64_t* a1 = a + H;
        for (size_t j = j_begin; j < j_end; j += 8) {
            for (size_t lane = 0; lane < 8; ++lane) {
                const uint64_t x = a0[j + lane];
                const uint64_t y = a1[j + lane];
                a0[j + lane] = mont_add_lazy(x, y, p);
                const uint64_t d = mont_sub_lazy(x, y, p);
                a1[j + lane] = mont_mul_lazy(d, w[lane], p);
                w[lane] = mont_mul(w[lane], step8, p);
            }
        }
    });
}

// Odd-k inverse DIT pass on A[0..H-1] and A[H..2H-1], fused with half_scale_mont and canon_out.
inline void odd_dit_pass(
    uint64_t* a, size_t H, uint64_t w_N_inv_mont,
    uint64_t half_scale_mont, const NTTPrime& p, unsigned threads, bool canon_out) {
    uint64_t w2 = mont_mul(w_N_inv_mont, w_N_inv_mont, p);
    uint64_t w4 = mont_mul(w2, w2, p);
    uint64_t step8 = mont_mul(w4, w4, p);

    parallel_for(H >> 3, threads, [&](size_t blk_begin, size_t blk_end, size_t) {
        const size_t j_begin = blk_begin << 3;
        const size_t j_end = blk_end << 3;
        uint64_t w[8];
        uint64_t cur = pow_mod_mont(w_N_inv_mont, j_begin, p);
        for (size_t lane = 0; lane < 8; ++lane) {
            w[lane] = cur;
            cur = mont_mul(cur, w_N_inv_mont, p);
        }
        uint64_t* a0 = a;
        uint64_t* a1 = a + H;
        for (size_t j = j_begin; j < j_end; j += 8) {
            for (size_t lane = 0; lane < 8; ++lane) {
                const uint64_t x = a0[j + lane];
                const uint64_t t = mont_mul_lazy(a1[j + lane], w[lane], p);
                const uint64_t sum = mont_add_lazy(x, t, p);
                const uint64_t diff = mont_sub_lazy(x, t, p);
                const uint64_t v0 = mont_mul_lazy(sum, half_scale_mont, p);
                const uint64_t v1 = mont_mul_lazy(diff, half_scale_mont, p);
                a0[j + lane] = canon_out ? reduce1q(v0, p) : v0;
                a1[j + lane] = canon_out ? reduce1q(v1, p) : v1;
                w[lane] = mont_mul(w[lane], step8, p);
            }
        }
    });
}

}  // namespace detail

// -----------------------------------------------------------------------------
// Public NTT API
//
// Domain Contract (`mont_io`):
//   Because the DFT is linear over F_q, the exact same transform maps:
//     - `mont_io == false`: canonical [0, q) input -> canonical [0, q) output
//       (pointwise domain is canonical [0, q), `ntt_inv(ntt_fwd(a)) == a`).
//     - `mont_io == true`: Montgomery [0, q) input (x * R mod q) -> Montgomery
//       [0, q) output (`mont_mul` pointwise stays in Montgomery [0, q)).
//   For k >= 13, `ntt_fwd` outputs 2D-transposed layout (and odd-k splits even/odd
//   halves with identical 2D-transposed layout in each half), which is invariant
//   under pointwise multiplication and restored to exact natural order by `ntt_inv`.
// -----------------------------------------------------------------------------
inline void ntt_fwd(
    uint64_t* a, size_t n, const PrimeContext& ctx,
    unsigned threads = 0, bool mont_io = false) {
    // By linearity over F_q, the exact same transform preserves either canonical or Montgomery form.
    (void)mont_io;
    const size_t k = detail::log2_pow2(n);
    if (k <= 12) {
        detail::stockham_small(a, k, ctx, /*inverse=*/false, ctx.prime.one_mont, /*canon_out=*/true);
        return;
    }
    if ((k & 1) == 0) {
        detail::ntt_fwd_4step_even(a, k, ctx, threads, /*canon_out=*/true);
    } else {
        const size_t H = n >> 1;
        detail::odd_dif_pass(a, H, ctx.roots_fwd_mont[k], ctx.prime, threads);
        detail::ntt_fwd_4step_even(a, k - 1, ctx, threads, /*canon_out=*/true);
        detail::ntt_fwd_4step_even(a + H, k - 1, ctx, threads, /*canon_out=*/true);
    }
}

inline void ntt_inv_scaled(
    uint64_t* a, size_t n, const PrimeContext& ctx,
    uint64_t extra_scale_mont, unsigned threads = 0) {
    const size_t k = detail::log2_pow2(n);
    if (k <= 12) {
        const uint64_t total_scale = mont_mul(ctx.inv_pow2_mont[k], extra_scale_mont, ctx.prime);
        detail::stockham_small(a, k, ctx, /*inverse=*/true, total_scale, /*canon_out=*/true);
        return;
    }
    if ((k & 1) == 0) {
        detail::ntt_inv_4step_even(a, k, ctx, extra_scale_mont, threads, /*canon_out=*/true);
    } else {
        const size_t H = n >> 1;
        detail::ntt_inv_4step_even(a, k - 1, ctx, ctx.prime.one_mont, threads, /*canon_out=*/true);
        detail::ntt_inv_4step_even(a + H, k - 1, ctx, ctx.prime.one_mont, threads, /*canon_out=*/true);
        const uint64_t half_scale = mont_mul(ctx.inv_2_mont, extra_scale_mont, ctx.prime);
        detail::odd_dit_pass(a, H, ctx.roots_inv_mont[k], half_scale, ctx.prime, threads, /*canon_out=*/true);
    }
}

inline void ntt_inv(
    uint64_t* a, size_t n, const PrimeContext& ctx,
    unsigned threads = 0, bool mont_io = false) {
    (void)mont_io;
    ntt_inv_scaled(a, n, ctx, ctx.prime.one_mont, threads);
}

inline void ntt_fwd(
    uint64_t* a, size_t n, const NTTPrime& p,
    unsigned threads = 0, bool mont_io = false) {
    PrimeContext ctx(p);
    ntt_fwd(a, n, ctx, threads, mont_io);
}

inline void ntt_inv(
    uint64_t* a, size_t n, const NTTPrime& p,
    unsigned threads = 0, bool mont_io = false) {
    PrimeContext ctx(p);
    ntt_inv(a, n, ctx, threads, mont_io);
}

inline void ntt_inv_scaled(
    uint64_t* a, size_t n, const NTTPrime& p,
    uint64_t extra_scale_mont, unsigned threads = 0) {
    PrimeContext ctx(p);
    ntt_inv_scaled(a, n, ctx, extra_scale_mont, threads);
}

// Pointwise multiply dst[i] = a[i] * b[i] * R^{-1} mod q (1 mont_mul per element).
// When inputs are canonical [0, q) from ntt_fwd(..., mont_io=false), follow with
// `ntt_inv_scaled(dst, n, ctx, ctx.prime.r2, threads)` to cancel R^{-1} in 0 extra passes.
// When inputs are Montgomery [0, q) from ntt_fwd(..., mont_io=true), follow with `ntt_inv(..., true)`.
inline void ntt_pointwise_mul_mont(
    uint64_t* dst, const uint64_t* a, const uint64_t* b,
    size_t n, const NTTPrime& p, unsigned threads = 0) {
    detail::parallel_for(n, threads, [dst, a, b, &p](size_t begin, size_t end, size_t) {
        for (size_t i = begin; i < end; ++i) {
            dst[i] = mont_mul(a[i], b[i], p);
        }
    });
}

// Pointwise multiply respecting `mont_io` domain (returns canonical [0, q) if mont_io == false).
inline void ntt_pointwise_mul(
    uint64_t* dst, const uint64_t* a, const uint64_t* b,
    size_t n, const NTTPrime& p, unsigned threads = 0, bool mont_io = false) {
    if (mont_io) {
        ntt_pointwise_mul_mont(dst, a, b, n, p, threads);
        return;
    }
    detail::parallel_for(n, threads, [dst, a, b, &p](size_t begin, size_t end, size_t) {
        for (size_t i = begin; i < end; ++i) {
            dst[i] = mont_mul(mont_mul_lazy(a[i], b[i], p), p.r2, p);
        }
    });
}

// Cyclic convolution a = (a * b) mod (X^n - 1) mod p.q in-place (modifies b as well).
inline void ntt_convolve_inplace(
    uint64_t* a, uint64_t* b, size_t n, const PrimeContext& ctx,
    unsigned threads = 0, bool mont_io = false) {
    ntt_fwd(a, n, ctx, threads, mont_io);
    ntt_fwd(b, n, ctx, threads, mont_io);
    ntt_pointwise_mul_mont(a, a, b, n, ctx.prime, threads);
    if (mont_io) {
        ntt_inv(a, n, ctx, threads, true);
    } else {
        ntt_inv_scaled(a, n, ctx, ctx.prime.r2, threads);
    }
}

inline void ntt_convolve_inplace(
    uint64_t* a, uint64_t* b, size_t n, const NTTPrime& p,
    unsigned threads = 0, bool mont_io = false) {
    PrimeContext ctx(p);
    ntt_convolve_inplace(a, b, n, ctx, threads, mont_io);
}

// Compute expected transposed array index for frequency K in [0, N) under `ntt_fwd`.
inline size_t ntt_fwd_layout_index(size_t K, size_t k) {
    if (k <= 12) return K;
    if ((k & 1) == 0) {
        const size_t m = k >> 1;
        const size_t R = size_t(1) << m;
        const size_t k1 = K >> m;
        const size_t k2 = K & (R - 1);
        return k2 * R + k1;
    }
    const size_t H = size_t(1) << (k - 1);
    const size_t b = K & 1ULL;
    const size_t K_half = K >> 1;
    const size_t m = (k - 1) >> 1;
    const size_t R = size_t(1) << m;
    const size_t k1 = K_half >> m;
    const size_t k2 = K_half & (R - 1);
    return b * H + k2 * R + k1;
}

// Estimate peak scratch memory in bytes required by `ntt_fwd` / `ntt_inv` (excluding the 8N-byte buffer).
inline size_t ntt_scratch_bytes(size_t n, unsigned threads = 0) {
    const size_t k = detail::log2_pow2(n);
    if (k <= 12) {
        return size_t(2) * 4096 * sizeof(uint64_t);  // 64 KiB stack scratch
    }
    const size_t k_sq = (k & 1) ? (k - 1) : k;
    const size_t R = size_t(1) << (k_sq >> 1);
    const size_t workers = std::min<size_t>(detail::resolve_threads(threads), R);
    const size_t tw_bytes = R * sizeof(int64_t);  // single-table tw_om_ceil
    const size_t row_scratch = workers * R * sizeof(uint64_t);
    const size_t tile_scratch = workers * size_t(2) * 64 * 65 * sizeof(uint64_t);
    return tw_bytes + std::max(row_scratch, tile_scratch);
}

}  // namespace bls12_184
