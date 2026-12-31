// Clean-room MIT CUDA batch 128-bit Montgomery Pollard-rho for MNT4-126 Stage-5B cofactor factoring.
// Each CUDA thread factors one odd composite 64..126-bit integer n using 2-limb CIOS Montgomery
// multiplication (native __umul64hi) and Brent cycle detection with batched GCD.
//
// Build (via Makefile):
//   make -C solvers/mnt4_126 USE_CUDA=1 SM=120
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>

using u8  = uint8_t;
using u32 = uint32_t;
using u64 = uint64_t;

struct u128c {
    u64 lo;
    u64 hi;
};

__device__ __forceinline__ bool u128_ge(u128c a, u128c b) {
    return (a.hi != b.hi) ? (a.hi > b.hi) : (a.lo >= b.lo);
}

__device__ __forceinline__ u128c u128_add(u128c a, u128c b) {
    u64 lo = a.lo + b.lo;
    u64 c  = (lo < a.lo) ? 1ULL : 0ULL;
    return {lo, a.hi + b.hi + c};
}

__device__ __forceinline__ u128c u128_sub(u128c a, u128c b) {
    u64 borrow = (a.lo < b.lo) ? 1ULL : 0ULL;
    return {a.lo - b.lo, a.hi - b.hi - borrow};
}

__device__ __forceinline__ u128c u128_add_mod(u128c a, u128c b, u128c n) {
    u128c s = u128_add(a, b);
    if (u128_ge(s, n)) s = u128_sub(s, n);
    return s;
}

__device__ __forceinline__ u128c u128_abs_diff(u128c a, u128c b) {
    return u128_ge(a, b) ? u128_sub(a, b) : u128_sub(b, a);
}

__device__ __forceinline__ u128c u128_shr(u128c a, int k) {
    if (k == 0) return a;
    if (k >= 64) return {a.hi >> (k - 64), 0ULL};
    return {(a.lo >> k) | (a.hi << (64 - k)), a.hi >> k};
}

__device__ __forceinline__ int u128_ctz(u128c a) {
    if (a.lo != 0ULL) return __ffsll((long long)a.lo) - 1;
    if (a.hi != 0ULL) return 64 + __ffsll((long long)a.hi) - 1;
    return 128;
}

__device__ __forceinline__ u128c u128_gcd(u128c u, u128c v) {
    if (u.lo == 0ULL && u.hi == 0ULL) return v;
    if (v.lo == 0ULL && v.hi == 0ULL) return u;
    int su = u128_ctz(u);
    int sv = u128_ctz(v);
    int shift = (su < sv) ? su : sv;
    u = u128_shr(u, su);
    v = u128_shr(v, sv);
    while (u.lo != v.lo || u.hi != v.hi) {
        if (u128_ge(u, v)) {
            u = u128_sub(u, v);
            u = u128_shr(u, u128_ctz(u));
        } else {
            v = u128_sub(v, u);
            v = u128_shr(v, u128_ctz(v));
        }
    }
    if (shift > 0) {
        if (shift >= 64) {
            u.hi = u.lo << (shift - 64);
            u.lo = 0ULL;
        } else {
            u.hi = (u.hi << shift) | (u.lo >> (64 - shift));
            u.lo <<= shift;
        }
    }
    return u;
}

// 2-limb CIOS Montgomery multiplication: returns (a * b * 2^-128) mod n, for odd n < 2^126.
__device__ __forceinline__ u128c mont_mul128(u128c a, u128c b, u128c n, u64 n0inv) {
    // Limb 0: t = a * b.lo
    u64 t0 = a.lo * b.lo;
    u64 c  = __umul64hi(a.lo, b.lo);
    u64 p1 = a.hi * b.lo;
    u64 p1h = __umul64hi(a.hi, b.lo);
    u64 t1 = p1 + c;
    u64 t2 = p1h + (t1 < p1 ? 1ULL : 0ULL);

    // Montgomery reduction step 0
    u64 m  = t0 * n0inv;
    u64 mn0_lo = m * n.lo;
    u64 mn0_hi = __umul64hi(m, n.lo);
    u64 s0 = t0 + mn0_lo;
    u64 rc = mn0_hi + (s0 < t0 ? 1ULL : 0ULL);

    u64 mn1_lo = m * n.hi;
    u64 mn1_hi = __umul64hi(m, n.hi);
    u64 u1 = t1 + mn1_lo;
    u64 c1 = (u1 < t1 ? 1ULL : 0ULL);
    u64 v1 = u1 + rc;
    u64 c2 = (v1 < u1 ? 1ULL : 0ULL);
    t0 = v1;
    u64 u2 = t2 + mn1_hi + c1 + c2;
    t1 = u2;
    t2 = (u2 < t2 ? 1ULL : 0ULL); // t2 is 0 or 1 since n < 2^126

    // Limb 1: t += a * b.hi
    u64 q0_lo = a.lo * b.hi;
    u64 q0_hi = __umul64hi(a.lo, b.hi);
    u64 w0 = t0 + q0_lo;
    u64 wc = q0_hi + (w0 < t0 ? 1ULL : 0ULL);
    t0 = w0;

    u64 q1_lo = a.hi * b.hi;
    u64 q1_hi = __umul64hi(a.hi, b.hi);
    u64 w1 = t1 + q1_lo;
    u64 wc1 = (w1 < t1 ? 1ULL : 0ULL);
    u64 z1 = w1 + wc;
    u64 wc2 = (z1 < w1 ? 1ULL : 0ULL);
    t1 = z1;
    t2 = t2 + q1_hi + wc1 + wc2;

    // Montgomery reduction step 1
    m = t0 * n0inv;
    mn0_lo = m * n.lo;
    mn0_hi = __umul64hi(m, n.lo);
    s0 = t0 + mn0_lo;
    rc = mn0_hi + (s0 < t0 ? 1ULL : 0ULL);

    mn1_lo = m * n.hi;
    mn1_hi = __umul64hi(m, n.hi);
    u1 = t1 + mn1_lo;
    c1 = (u1 < t1 ? 1ULL : 0ULL);
    v1 = u1 + rc;
    c2 = (v1 < u1 ? 1ULL : 0ULL);
    u128c res;
    res.lo = v1;
    res.hi = t2 + mn1_hi + c1 + c2;
    if (u128_ge(res, n)) res = u128_sub(res, n);
    return res;
}

// 2-limb CIOS Montgomery squaring: returns (a * a * 2^-128) mod n, for odd n < 2^126 (3 of 4 product muls).
__device__ __forceinline__ u128c mont_sqr128(u128c a, u128c n, u64 n0inv) {
    u64 p0 = a.lo * a.lo;
    u64 p1 = __umul64hi(a.lo, a.lo);
    u64 c0 = a.lo * a.hi;
    u64 c1 = __umul64hi(a.lo, a.hi);
    u64 p2 = a.hi * a.hi;
    u64 p3 = __umul64hi(a.hi, a.hi);
    // Add 2 * (c1, c0) into (p3, p2, p1)
    u64 t1 = p1 + c0;
    u64 cy = (t1 < p1) ? 1ULL : 0ULL;
    u64 t1b = t1 + c0;
    cy += (t1b < t1) ? 1ULL : 0ULL;
    p1 = t1b;
    u64 t2 = p2 + c1;
    u64 cy2 = (t2 < p2) ? 1ULL : 0ULL;
    u64 t2b = t2 + c1;
    cy2 += (t2b < t2) ? 1ULL : 0ULL;
    u64 t2c = t2b + cy;
    cy2 += (t2c < t2b) ? 1ULL : 0ULL;
    p2 = t2c;
    p3 += cy2;
    // Reduction step 0
    u64 m = p0 * n0inv;
    u64 mn0_lo = m * n.lo, mn0_hi = __umul64hi(m, n.lo);
    u64 s0 = p0 + mn0_lo;
    u64 rc = mn0_hi + (s0 < p0 ? 1ULL : 0ULL);
    u64 mn1_lo = m * n.hi, mn1_hi = __umul64hi(m, n.hi);
    u64 u1 = p1 + mn1_lo;
    u64 ca = (u1 < p1 ? 1ULL : 0ULL);
    u64 v1 = u1 + rc;
    u64 cb = (v1 < u1 ? 1ULL : 0ULL);
    p0 = v1;
    u64 u2 = p2 + mn1_hi;
    u64 cc = (u2 < p2 ? 1ULL : 0ULL);
    u64 v2 = u2 + ca + cb;
    cc += (v2 < u2 ? 1ULL : 0ULL);
    p1 = v2;
    u64 p2n = p3 + cc;
    // Reduction step 1
    m = p0 * n0inv;
    mn0_lo = m * n.lo; mn0_hi = __umul64hi(m, n.lo);
    s0 = p0 + mn0_lo;
    rc = mn0_hi + (s0 < p0 ? 1ULL : 0ULL);
    mn1_lo = m * n.hi; mn1_hi = __umul64hi(m, n.hi);
    u1 = p1 + mn1_lo;
    ca = (u1 < p1 ? 1ULL : 0ULL);
    v1 = u1 + rc;
    cb = (v1 < u1 ? 1ULL : 0ULL);
    u128c res;
    res.lo = v1;
    res.hi = p2n + mn1_hi + ca + cb;
    if (u128_ge(res, n)) res = u128_sub(res, n);
    return res;
}

__global__ void rho128_batch_kernel(
    const u64 *__restrict__ n_lo,
    const u64 *__restrict__ n_hi,
    int count,
    u32 max_steps,
    u64 *__restrict__ f_lo,
    u64 *__restrict__ f_hi,
    u8 *__restrict__ ok
) {
    int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= count) return;

    u128c n = {n_lo[tid], n_hi[tid]};
    ok[tid] = 0;
    f_lo[tid] = 0;
    f_hi[tid] = 0;

    if ((n.lo & 1ULL) == 0ULL) {
        if (n.lo > 2ULL || n.hi > 0ULL) {
            f_lo[tid] = 2ULL;
            ok[tid] = 1;
        }
        return;
    }
    if (n.hi >= (1ULL << 62) || (n.hi == 0ULL && n.lo == 1ULL)) return;

    // n0inv = -n.lo^-1 mod 2^64
    u64 inv = 1ULL;
    for (int i = 0; i < 6; i++) inv *= 2ULL - n.lo * inv;
    u64 n0inv = 0ULL - inv;

    // R = 2^128 mod n via bitlen(n): only 2..4 doublings for 124..126-bit inputs (vs 128).
    int lz = n.hi ? __clzll((long long)n.hi) : (64 + __clzll((long long)n.lo));
    int b = 128 - lz;
    u128c rmod;
    if (b >= 64) {
        u128c powb = {0ULL, (1ULL << (b - 64))};
        rmod = u128_sub(powb, n);
    } else {
        u128c powb = {(1ULL << b), 0ULL};
        rmod = u128_sub(powb, n);
    }
    for (int i = 0; i < lz; i++) {
        rmod = u128_add_mod(rmod, rmod, n);
    }
    // x0 = 2 in Montgomery form, c = 1 in Montgomery form
    u128c two_m = u128_add_mod(rmod, rmod, n);
    u128c c_m   = rmod;

    u128c x = two_m, y = two_m, ys = two_m;
    u128c q = rmod;
    u128c d = {1ULL, 0ULL};
    u32 r = 1u, steps = 0u;

    while (d.lo == 1ULL && d.hi == 0ULL && steps < max_steps) {
        x = y;
        for (u32 i = 0u; i < r && steps < max_steps; i++, steps++) {
            y = u128_add_mod(mont_sqr128(y, n, n0inv), c_m, n);
        }
        u32 k = 0u;
        while (k < r && d.lo == 1ULL && d.hi == 0ULL && steps < max_steps) {
            ys = y;
            u32 lm = (r - k < 128u) ? (r - k) : 128u;
            for (u32 i = 0u; i < lm; i++) {
                y = u128_add_mod(mont_sqr128(y, n, n0inv), c_m, n);
                u128c diff = u128_abs_diff(x, y);
                q = mont_mul128(q, diff, n, n0inv);
            }
            d = u128_gcd(q, n);
            k += lm;
            steps += lm;
        }
        r <<= 1;
    }

    if (d.lo == n.lo && d.hi == n.hi) {
        for (u32 bt = 0u; bt < 256u; bt++) {
            ys = u128_add_mod(mont_sqr128(ys, n, n0inv), c_m, n);
            u128c diff = u128_abs_diff(x, ys);
            d = u128_gcd(diff, n);
            if (d.lo != 1ULL || d.hi != 0ULL) break;
        }
    }

    if ((d.hi > 0ULL || d.lo > 1ULL) && (d.lo != n.lo || d.hi != n.hi)) {
        f_lo[tid] = d.lo;
        f_hi[tid] = d.hi;
        ok[tid] = 1;
    }
}

namespace {
std::once_flag g_rho_once;
int g_rho_ok = 0;

constexpr int RHO_SLOTS = 4;
struct RhoSlot {
    std::mutex mtx;
    cudaStream_t stream = nullptr;
    u64 *d_nlo = nullptr, *d_nhi = nullptr;
    u64 *d_flo = nullptr, *d_fhi = nullptr;
    u8  *d_ok  = nullptr;
    size_t cap = 0;
};
RhoSlot g_rho_slots[RHO_SLOTS];
std::atomic<u32> g_rho_rr{0};

void init_cuda_rho() {
    std::call_once(g_rho_once, []() {
        int ndev = 0;
        if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) return;
        for (int i = 0; i < RHO_SLOTS; i++) {
            if (cudaStreamCreateWithFlags(&g_rho_slots[i].stream, cudaStreamNonBlocking) != cudaSuccess) {
                (void)cudaGetLastError();
                return;
            }
        }
        g_rho_ok = 1;
    });
}
} // namespace

extern "C" int mnt4_cuda_rho128_available() {
    init_cuda_rho();
    return g_rho_ok;
}

extern "C" int mnt4_cuda_rho128_batch(
    const u64 *n_lo, const u64 *n_hi, int count, u32 max_steps,
    u64 *f_lo, u64 *f_hi, u8 *ok
) {
    init_cuda_rho();
    if (!g_rho_ok || count <= 0) return -1;

    u32 start = g_rho_rr.fetch_add(1, std::memory_order_relaxed);
    RhoSlot *slot = &g_rho_slots[start % RHO_SLOTS];
    std::unique_lock<std::mutex> lk(slot->mtx, std::try_to_lock);
    if (!lk.owns_lock()) {
        for (int k = 1; k < RHO_SLOTS; k++) {
            RhoSlot *alt = &g_rho_slots[(start + k) % RHO_SLOTS];
            std::unique_lock<std::mutex> alt_lk(alt->mtx, std::try_to_lock);
            if (alt_lk.owns_lock()) {
                slot = alt;
                lk = std::move(alt_lk);
                break;
            }
        }
        if (!lk.owns_lock()) lk.lock();
    }

    if ((size_t)count > slot->cap) {
        if (slot->d_nlo) cudaFree(slot->d_nlo);
        if (slot->d_nhi) cudaFree(slot->d_nhi);
        if (slot->d_flo) cudaFree(slot->d_flo);
        if (slot->d_fhi) cudaFree(slot->d_fhi);
        if (slot->d_ok)  cudaFree(slot->d_ok);
        slot->d_nlo = slot->d_nhi = slot->d_flo = slot->d_fhi = nullptr;
        slot->d_ok = nullptr;
        slot->cap = std::max<size_t>((size_t)count, 4096);
        if (cudaMalloc(&slot->d_nlo, slot->cap * sizeof(u64)) != cudaSuccess ||
            cudaMalloc(&slot->d_nhi, slot->cap * sizeof(u64)) != cudaSuccess ||
            cudaMalloc(&slot->d_flo, slot->cap * sizeof(u64)) != cudaSuccess ||
            cudaMalloc(&slot->d_fhi, slot->cap * sizeof(u64)) != cudaSuccess ||
            cudaMalloc(&slot->d_ok,  slot->cap * sizeof(u8))  != cudaSuccess) {
            slot->cap = 0;
            (void)cudaGetLastError();
            return -1;
        }
    }

    if (cudaMemcpyAsync(slot->d_nlo, n_lo, (size_t)count * sizeof(u64), cudaMemcpyHostToDevice, slot->stream) != cudaSuccess ||
        cudaMemcpyAsync(slot->d_nhi, n_hi, (size_t)count * sizeof(u64), cudaMemcpyHostToDevice, slot->stream) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }

    int block = 128;
    int grid = (count + block - 1) / block;
    rho128_batch_kernel<<<grid, block, 0, slot->stream>>>(
        slot->d_nlo, slot->d_nhi, count, max_steps, slot->d_flo, slot->d_fhi, slot->d_ok
    );
    if (cudaGetLastError() != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }

    if (cudaMemcpyAsync(f_lo, slot->d_flo, (size_t)count * sizeof(u64), cudaMemcpyDeviceToHost, slot->stream) != cudaSuccess ||
        cudaMemcpyAsync(f_hi, slot->d_fhi, (size_t)count * sizeof(u64), cudaMemcpyDeviceToHost, slot->stream) != cudaSuccess ||
        cudaMemcpyAsync(ok,   slot->d_ok,  (size_t)count * sizeof(u8),  cudaMemcpyDeviceToHost, slot->stream) != cudaSuccess ||
        cudaStreamSynchronize(slot->stream) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    return count;
}
