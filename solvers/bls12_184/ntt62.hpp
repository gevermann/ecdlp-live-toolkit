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
// Seven 62-bit NTT primes: q_i = k_i * 2^40 + 1 < 2^62.
// Product Q = prod q_i > 2^433, covering d * (p - 1)^2 < 2^403 for d <= 2^35.
// -----------------------------------------------------------------------------
struct NTTPrime {
    uint64_t q;              // Prime modulus (< 2^62)
    uint64_t q2;             // 2 * q (< 2^63)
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
        0x3fffc00000000001ULL,
        0x7fff800000000002ULL,
        0x3fffbfffffffffffULL,
        0x0000fffffffffffcULL,
        0x3ff8bffbfffc000dULL,
        11ULL,
        0x39838af561bd7783ULL,
        0x37a96e1b6725891eULL,
    },
    {
        0x3fffbe0000000001ULL,
        0x7fff7c0000000002ULL,
        0x3fffbdffffffffffULL,
        0x000107fffffffffcULL,
        0x2180d7fbbefb9d04ULL,
        3ULL,
        0x040bfd1a25aad193ULL,
        0x18fc6ce5e411cce7ULL,
    },
    {
        0x3fff840000000001ULL,
        0x7fff080000000002ULL,
        0x3fff83ffffffffffULL,
        0x0001effffffffffcULL,
        0x178c9ff0fbe2e818ULL,
        19ULL,
        0x05d6ae89b783be26ULL,
        0x114e209901997a82ULL,
    },
    {
        0x3fff810000000001ULL,
        0x7fff020000000002ULL,
        0x3fff80ffffffffffULL,
        0x0001fbfffffffffcULL,
        0x018ce2f03fa0be53ULL,
        5ULL,
        0x2fd4758f138e2044ULL,
        0x1e71bc1a5b43cc0eULL,
    },
    {
        0x3fff6d0000000001ULL,
        0x7ffeda0000000002ULL,
        0x3fff6cffffffffffULL,
        0x00024bfffffffffcULL,
        0x15406deae58f8756ULL,
        3ULL,
        0x352994c42355a0c1ULL,
        0x1e561f7d09f8afe7ULL,
    },
    {
        0x3fff540000000001ULL,
        0x7ffea80000000002ULL,
        0x3fff53ffffffffffULL,
        0x0002affffffffffcULL,
        0x2b273fe31bb25a80ULL,
        5ULL,
        0x14e40d2d58ec2587ULL,
        0x08ec02b4b3150b2eULL,
    },
    {
        0x3fff450000000001ULL,
        0x7ffe8a0000000002ULL,
        0x3fff44ffffffffffULL,
        0x0002ebfffffffffcULL,
        0x23a8a1ddd95c372aULL,
        10ULL,
        0x0c46b203c30da561ULL,
        0x3441d4750fff753cULL,
    },
}};

// -----------------------------------------------------------------------------
// Harvey Lazy Montgomery Arithmetic (R = 2^64, [0, 2q) lazy invariant)
// Since q < 2^62, 4q < 2^64. For a, b in [0, 2q) (or a < 4q, b < q):
// prod = a * b < 4q^2 < 2^64 * q, and t = prod + (uint64_t)(prod * q_inv) * q < 2 * 2^64 * q < 2^127.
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

// Precompute Harvey/Shoup multiplier: floor(w * 2^64 / q) for w in [0, q).
inline constexpr uint64_t shoup_precomp(uint64_t w, uint64_t q) {
    return static_cast<uint64_t>((static_cast<__uint128_t>(w) << 64) / q);
}

// Harvey/Shoup lazy modular multiplication: for any a in [0, 2^64) and w in [0, q),
// returns r in [0, 2q) with r == a * w (mod q). Uses 1 mulhi + 2 64-bit imuls, no carry chain.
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
    if (p.q >= (1ULL << 62)) return false;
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

// Build packed Stockham twiddle tables of size R = 2^k for k >= 1:
// `tw` holds canonical roots w in [0, q), `tw_shoup` holds floor(w * 2^64 / q).
// Stage s (0 <= s < k) reads twiddles at offset (1ULL << s) of length (1ULL << s).
inline void build_stockham_twiddles(
    uint64_t* tw, uint64_t* tw_shoup, size_t k, uint64_t root_mont, const NTTPrime& p) {
    const size_t R = size_t(1) << k;
    if (k == 0) return;
    tw[0] = 1ULL;
    tw_shoup[0] = shoup_precomp(1ULL, p.q);
    const size_t half = R >> 1;
    uint64_t* top = tw + half;
    uint64_t* top_s = tw_shoup + half;
    if (half >= 8) {
        uint64_t cur_mont = p.one_mont;
        uint64_t lane_mont[8];
        for (size_t lane = 0; lane < 8; ++lane) {
            lane_mont[lane] = cur_mont;
            const uint64_t w_canon = from_mont(cur_mont, p);
            top[lane] = w_canon;
            top_s[lane] = shoup_precomp(w_canon, p.q);
            cur_mont = mont_mul(cur_mont, root_mont, p);
        }
        const uint64_t step8 = cur_mont;
        for (size_t i = 8; i < half; i += 8) {
            for (size_t lane = 0; lane < 8; ++lane) {
                lane_mont[lane] = mont_mul(lane_mont[lane], step8, p);
                const uint64_t w_canon = from_mont(lane_mont[lane], p);
                top[i + lane] = w_canon;
                top_s[i + lane] = shoup_precomp(w_canon, p.q);
            }
        }
    } else {
        uint64_t cur_mont = p.one_mont;
        for (size_t i = 0; i < half; ++i) {
            const uint64_t w_canon = from_mont(cur_mont, p);
            top[i] = w_canon;
            top_s[i] = shoup_precomp(w_canon, p.q);
            cur_mont = mont_mul(cur_mont, root_mont, p);
        }
    }
    for (size_t s = k - 1; s > 0; --s) {
        const size_t m = size_t(1) << (s - 1);
        const uint64_t* next_tw = tw + (m << 1);
        const uint64_t* next_s = tw_shoup + (m << 1);
        uint64_t* cur_tw = tw + m;
        uint64_t* cur_s = tw_shoup + m;
        for (size_t u = 0; u < m; ++u) {
            cur_tw[u] = next_tw[u << 1];
            cur_s[u] = next_s[u << 1];
        }
    }
}

// Single-threaded Stockham NTT on length R = 2^k (1 <= k <= 12).
// Input in [0, 2q), output in [0, 2q) (or [0, q) if canon_out is true) multiplied by out_scale_mont.
inline void stockham_small(
    uint64_t* a, size_t k, const PrimeContext& ctx, bool inverse,
    uint64_t out_scale_mont, bool canon_out) {
    const NTTPrime& p = ctx.prime;
    const size_t n = size_t(1) << k;
    if (k == 0) {
        uint64_t v = a[0];
        if (out_scale_mont != p.one_mont) {
            v = mont_mul_lazy(v, out_scale_mont, p);
        }
        a[0] = canon_out ? reduce1q(v, p) : reduce2q(v, p);
        return;
    }

    std::array<uint64_t, 4096> scratch{};
    std::array<uint64_t, 4096> tw{};
    std::array<uint64_t, 4096> tw_shoup{};
    const uint64_t root_mont = inverse ? ctx.roots_inv_mont[k] : ctx.roots_fwd_mont[k];
    build_stockham_twiddles(tw.data(), tw_shoup.data(), k, root_mont, p);

    const bool apply_scale = (out_scale_mont != p.one_mont);

    for (size_t s = 0; s < k; ++s) {
        const size_t m = size_t(1) << s;
        const size_t L = n >> (s + 1);
        const uint64_t* tw_s = tw.data() + m;
        const uint64_t* tw_sh = tw_shoup.data() + m;
        const uint64_t* src = (s & 1) ? scratch.data() : a;
        uint64_t* dst = (s & 1) ? a : scratch.data();

        if (s + 1 == k && (k & 1) == 0 && (apply_scale || canon_out)) {
            // Final stage writes directly to `a`; fuse scaling & canonical reduction
            for (size_t u0 = 0; u0 < m; ++u0) {
                const uint64_t w = tw_s[u0];
                const uint64_t ws = tw_sh[u0];
                const uint64_t x = src[2 * u0];
                const uint64_t y = src[2 * u0 + 1];
                const uint64_t t = shoup_mul_lazy(y, w, ws, p.q);
                uint64_t v0 = mont_add_lazy(x, t, p);
                uint64_t v1 = mont_sub_lazy(x, t, p);
                if (apply_scale) {
                    v0 = mont_mul_lazy(v0, out_scale_mont, p);
                    v1 = mont_mul_lazy(v1, out_scale_mont, p);
                }
                dst[u0] = canon_out ? reduce1q(v0, p) : v0;
                dst[u0 + m] = canon_out ? reduce1q(v1, p) : v1;
            }
        } else if (L == 1) {
            for (size_t u0 = 0; u0 < m; ++u0) {
                const uint64_t w = tw_s[u0];
                const uint64_t ws = tw_sh[u0];
                const uint64_t x = src[2 * u0];
                const uint64_t y = src[2 * u0 + 1];
                const uint64_t t = shoup_mul_lazy(y, w, ws, p.q);
                dst[u0] = mont_add_lazy(x, t, p);
                dst[u0 + m] = mont_sub_lazy(x, t, p);
            }
        } else {
            for (size_t u0 = 0; u0 < m; ++u0) {
                const uint64_t w = tw_s[u0];
                const uint64_t ws = tw_sh[u0];
                const uint64_t* in0 = src + u0 * (2 * L);
                const uint64_t* in1 = in0 + L;
                uint64_t* out0 = dst + u0 * L;
                uint64_t* out1 = out0 + (n >> 1);
                for (size_t r = 0; r < L; ++r) {
                    const uint64_t x = in0[r];
                    const uint64_t y = in1[r];
                    const uint64_t t = shoup_mul_lazy(y, w, ws, p.q);
                    out0[r] = mont_add_lazy(x, t, p);
                    out1[r] = mont_sub_lazy(x, t, p);
                }
            }
        }
    }

    if ((k & 1) != 0) {
        // Result is currently in scratch[0..n-1]
        if (apply_scale && canon_out) {
            for (size_t i = 0; i < n; ++i) {
                a[i] = reduce1q(mont_mul_lazy(scratch[i], out_scale_mont, p), p);
            }
        } else if (apply_scale) {
            for (size_t i = 0; i < n; ++i) {
                a[i] = mont_mul_lazy(scratch[i], out_scale_mont, p);
            }
        } else if (canon_out) {
            for (size_t i = 0; i < n; ++i) {
                a[i] = reduce1q(scratch[i], p);
            }
        } else {
            std::memcpy(a, scratch.data(), n * sizeof(uint64_t));
        }
    }
}

// Row Stockham NTT of length R = 2^m (m >= 6, R >= 64) using a single R-element buffer `scratch`.
// Optionally fuses post-twiddle multiplication omega^0, omega^1, ..., omega^(R-1) (when apply_tw = true)
// and/or a constant post-scale `const_scale_mont` (when const_scale_mont != p.one_mont),
// and optionally reduces output to [0, q) (`canon_out`).
inline void row_stockham_ntt(
    uint64_t* row,
    uint64_t* scratch,
    size_t m,
    const uint64_t* tw,
    const uint64_t* tw_shoup,
    const NTTPrime& p,
    bool apply_tw,
    uint64_t tw_base_mont,
    uint64_t tw_half_mont,
    uint64_t const_scale_mont,
    bool canon_out) {
    const size_t R = size_t(1) << m;
    const size_t half = R >> 1;
    const bool apply_scale = (const_scale_mont != p.one_mont);

    for (size_t s = 0; s < m; ++s) {
        const size_t blk = size_t(1) << s;
        const size_t L = R >> (s + 1);
        const uint64_t* tw_s = tw + blk;
        const uint64_t* tw_sh = tw_shoup + blk;
        const uint64_t* src = (s & 1) ? scratch : row;
        uint64_t* dst = (s & 1) ? row : scratch;

        if (L >= 8) {
            for (size_t u0 = 0; u0 < blk; ++u0) {
                const uint64_t w = tw_s[u0];
                const uint64_t ws = tw_sh[u0];
                const uint64_t* in0 = src + u0 * (2 * L);
                const uint64_t* in1 = in0 + L;
                uint64_t* out0 = dst + u0 * L;
                uint64_t* out1 = out0 + half;
                for (size_t r = 0; r < L; r += 8) {
                    for (size_t lane = 0; lane < 8; ++lane) {
                        const uint64_t x = in0[r + lane];
                        const uint64_t y = in1[r + lane];
                        const uint64_t t = shoup_mul_lazy(y, w, ws, p.q);
                        out0[r + lane] = mont_add_lazy(x, t, p);
                        out1[r + lane] = mont_sub_lazy(x, t, p);
                    }
                }
            }
        } else if (L > 1) {
            for (size_t u0 = 0; u0 < blk; ++u0) {
                const uint64_t w = tw_s[u0];
                const uint64_t ws = tw_sh[u0];
                const uint64_t* in0 = src + u0 * (2 * L);
                const uint64_t* in1 = in0 + L;
                uint64_t* out0 = dst + u0 * L;
                uint64_t* out1 = out0 + half;
                for (size_t r = 0; r < L; ++r) {
                    const uint64_t x = in0[r];
                    const uint64_t y = in1[r];
                    const uint64_t t = shoup_mul_lazy(y, w, ws, p.q);
                    out0[r] = mont_add_lazy(x, t, p);
                    out1[r] = mont_sub_lazy(x, t, p);
                }
            }
        } else {
            // Final stage (L == 1, blk == half >= 32, divisible by 8)
            if ((m & 1) == 0 && apply_tw) {
                // Fuse geometric twiddle multiplication directly into final write to `row`
                uint64_t w_lo[8];
                uint64_t w_hi[8];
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
                        const uint64_t x = src[2 * idx];
                        const uint64_t y = src[2 * idx + 1];
                        const uint64_t t = shoup_mul_lazy(y, tw_s[idx], tw_sh[idx], p.q);
                        const uint64_t v0 = mont_add_lazy(x, t, p);
                        const uint64_t v1 = mont_sub_lazy(x, t, p);
                        uint64_t z0 = mont_mul_lazy(v0, w_lo[lane], p);
                        uint64_t z1 = mont_mul_lazy(v1, w_hi[lane], p);
                        if (apply_scale) {
                            z0 = mont_mul_lazy(z0, const_scale_mont, p);
                            z1 = mont_mul_lazy(z1, const_scale_mont, p);
                        }
                        dst[idx] = canon_out ? reduce1q(z0, p) : z0;
                        dst[idx + half] = canon_out ? reduce1q(z1, p) : z1;
                        w_lo[lane] = mont_mul(w_lo[lane], step8, p);
                        w_hi[lane] = mont_mul(w_hi[lane], step8, p);
                    }
                }
            } else if ((m & 1) == 0 && (apply_scale || canon_out)) {
                for (size_t u0 = 0; u0 < half; u0 += 8) {
                    for (size_t lane = 0; lane < 8; ++lane) {
                        const size_t idx = u0 + lane;
                        const uint64_t x = src[2 * idx];
                        const uint64_t y = src[2 * idx + 1];
                        const uint64_t t = shoup_mul_lazy(y, tw_s[idx], tw_sh[idx], p.q);
                        uint64_t v0 = mont_add_lazy(x, t, p);
                        uint64_t v1 = mont_sub_lazy(x, t, p);
                        if (apply_scale) {
                            v0 = mont_mul_lazy(v0, const_scale_mont, p);
                            v1 = mont_mul_lazy(v1, const_scale_mont, p);
                        }
                        dst[idx] = canon_out ? reduce1q(v0, p) : v0;
                        dst[idx + half] = canon_out ? reduce1q(v1, p) : v1;
                    }
                }
            } else {
                for (size_t u0 = 0; u0 < half; u0 += 8) {
                    for (size_t lane = 0; lane < 8; ++lane) {
                        const size_t idx = u0 + lane;
                        const uint64_t x = src[2 * idx];
                        const uint64_t y = src[2 * idx + 1];
                        const uint64_t t = shoup_mul_lazy(y, tw_s[idx], tw_sh[idx], p.q);
                        dst[idx] = mont_add_lazy(x, t, p);
                        dst[idx + half] = mont_sub_lazy(x, t, p);
                    }
                }
            }
        }
    }

    if ((m & 1) != 0) {
        // Odd m: result is in `scratch[0..R-1]`; copy back to `row` fusing twiddle/scale/reduce
        if (apply_tw) {
            uint64_t w[8];
            uint64_t cur = p.one_mont;
            for (size_t lane = 0; lane < 8; ++lane) {
                w[lane] = cur;
                cur = mont_mul(cur, tw_base_mont, p);
            }
            const uint64_t step8 = cur;
            for (size_t c = 0; c < R; c += 8) {
                for (size_t lane = 0; lane < 8; ++lane) {
                    uint64_t v = mont_mul_lazy(scratch[c + lane], w[lane], p);
                    if (apply_scale) {
                        v = mont_mul_lazy(v, const_scale_mont, p);
                    }
                    row[c + lane] = canon_out ? reduce1q(v, p) : v;
                    w[lane] = mont_mul(w[lane], step8, p);
                }
            }
        } else if (apply_scale && canon_out) {
            for (size_t c = 0; c < R; ++c) {
                row[c] = reduce1q(mont_mul_lazy(scratch[c], const_scale_mont, p), p);
            }
        } else if (apply_scale) {
            for (size_t c = 0; c < R; ++c) {
                row[c] = mont_mul_lazy(scratch[c], const_scale_mont, p);
            }
        } else if (canon_out) {
            for (size_t c = 0; c < R; ++c) {
                row[c] = reduce1q(scratch[c], p);
            }
        } else {
            std::memcpy(row, scratch, R * sizeof(uint64_t));
        }
    }
}

// Multiply row[0..R-1] in-place by geometric twiddles tw_base_mont^c (R >= 64, multiple of 8).
inline void row_mul_twiddles_8x(
    uint64_t* row, size_t R, uint64_t tw_base_mont, const NTTPrime& p) {
    uint64_t w[8];
    uint64_t cur = p.one_mont;
    for (size_t lane = 0; lane < 8; ++lane) {
        w[lane] = cur;
        cur = mont_mul(cur, tw_base_mont, p);
    }
    const uint64_t step8 = cur;
    for (size_t c = 0; c < R; c += 8) {
        for (size_t lane = 0; lane < 8; ++lane) {
            row[c + lane] = mont_mul_lazy(row[c + lane], w[lane], p);
            w[lane] = mont_mul(w[lane], step8, p);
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

// In-place 64x64 cache-blocked square transpose of R x R matrix `a` (R >= 64, power of 2).
// Uses 512B contiguous row bursts (optimal for DRAM row buffers and cross-NUMA transfers) with
// software prefetching to hide latency on power-of-2 row strides. All indices use 64-bit size_t.
inline void transpose_square_inplace(uint64_t* a, size_t R, unsigned threads) {
    constexpr size_t kTile = 64;
    const size_t B = R >> 6;  // R / 64 >= 1
    const size_t total_tiles = (B * (B + 1)) >> 1;

    parallel_for(total_tiles, threads, [a, R, B](size_t idx_begin, size_t idx_end, size_t) {
        struct TileScratch {
            uint64_t tA[kTile][kTile + 1];
            uint64_t tB[kTile][kTile + 1];
        };
        std::vector<TileScratch> storage(1);
        auto& buf = storage[0];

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

    std::vector<uint64_t> tw(R);
    std::vector<uint64_t> tw_shoup(R);
    build_stockham_twiddles(tw.data(), tw_shoup.data(), m, ctx.roots_fwd_mont[m], p);

    // Pre-allocate per-worker R-element scratch reused across Steps 2 and 4
    const size_t workers = std::min<size_t>(resolve_threads(threads), R);
    std::vector<std::vector<uint64_t>> worker_bufs(workers, std::vector<uint64_t>(R));

    // Step 1: In-place R x R transpose
    transpose_square_inplace(a, R, threads);

    // Step 2: Parallel row Stockham NTTs fused with geometric twiddles w_N^(r*c)
    parallel_for(R, threads, [&](size_t r_begin, size_t r_end, size_t tid) {
        uint64_t* buf = worker_bufs[tid].data();
        uint64_t tw_base = pow_mod_mont(w_N, r_begin, p);
        uint64_t tw_half = pow_mod_mont(w_2R, r_begin, p);
        for (size_t r = r_begin; r < r_end; ++r) {
            row_stockham_ntt(
                a + r * R, buf, m, tw.data(), tw_shoup.data(), p,
                /*apply_tw=*/true, tw_base, tw_half, p.one_mont, /*canon_out=*/false);
            tw_base = mont_mul(tw_base, w_N, p);
            tw_half = mont_mul(tw_half, w_2R, p);
        }
    });

    // Step 3: In-place R x R transpose
    transpose_square_inplace(a, R, threads);

    // Step 4: Parallel row Stockham NTTs (output is [k2, k1] transposed)
    parallel_for(R, threads, [&](size_t r_begin, size_t r_end, size_t tid) {
        uint64_t* buf = worker_bufs[tid].data();
        for (size_t r = r_begin; r < r_end; ++r) {
            row_stockham_ntt(
                a + r * R, buf, m, tw.data(), tw_shoup.data(), p,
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

    std::vector<uint64_t> tw(R);
    std::vector<uint64_t> tw_shoup(R);
    build_stockham_twiddles(tw.data(), tw_shoup.data(), m, ctx.roots_inv_mont[m], p);

    const size_t workers = std::min<size_t>(resolve_threads(threads), R);
    std::vector<std::vector<uint64_t>> worker_bufs(workers, std::vector<uint64_t>(R));

    // Inv Step 1 (reverses Fwd Step 4): Row INTTs fused with w_N^{-k2 * c1}
    parallel_for(R, threads, [&](size_t r_begin, size_t r_end, size_t tid) {
        uint64_t* buf = worker_bufs[tid].data();
        uint64_t tw_base = pow_mod_mont(w_N_inv, r_begin, p);
        uint64_t tw_half = pow_mod_mont(w_2R_inv, r_begin, p);
        for (size_t r = r_begin; r < r_end; ++r) {
            row_stockham_ntt(
                a + r * R, buf, m, tw.data(), tw_shoup.data(), p,
                /*apply_tw=*/true, tw_base, tw_half, p.one_mont, /*canon_out=*/false);
            tw_base = mont_mul(tw_base, w_N_inv, p);
            tw_half = mont_mul(tw_half, w_2R_inv, p);
        }
    });

    // Inv Step 2 (reverses Fwd Step 3): In-place R x R transpose
    transpose_square_inplace(a, R, threads);

    // Inv Step 3 (reverses Fwd Step 2): Row INTTs fused with N^{-1} * extra_scale
    parallel_for(R, threads, [&](size_t r_begin, size_t r_end, size_t tid) {
        uint64_t* buf = worker_bufs[tid].data();
        for (size_t r = r_begin; r < r_end; ++r) {
            row_stockham_ntt(
                a + r * R, buf, m, tw.data(), tw_shoup.data(), p,
                /*apply_tw=*/false, 0ULL, 0ULL, total_scale_mont, canon_out);
        }
    });

    // Inv Step 4 (reverses Fwd Step 1): In-place R x R transpose back to natural order
    transpose_square_inplace(a, R, threads);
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
        detail::ntt_inv_4step_even(a, k - 1, ctx, ctx.prime.one_mont, threads, /*canon_out=*/false);
        detail::ntt_inv_4step_even(a + H, k - 1, ctx, ctx.prime.one_mont, threads, /*canon_out=*/false);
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
    const size_t tw_bytes = size_t(2) * R * sizeof(uint64_t);  // tw + tw_shoup
    const size_t row_scratch = workers * R * sizeof(uint64_t);
    const size_t tile_scratch = workers * size_t(2) * 64 * 65 * sizeof(uint64_t);
    return tw_bytes + std::max(row_scratch, tile_scratch);
}

}  // namespace bls12_184
