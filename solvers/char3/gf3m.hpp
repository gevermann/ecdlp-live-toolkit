#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifndef CHAR3_REQUIRE
#define CHAR3_REQUIRE(cond, msg)                                                                   \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            throw std::runtime_error(std::string("CHAR3_REQUIRE failed: ") + (msg));               \
        }                                                                                          \
    } while (0)
#endif

namespace char3 {

inline std::string make_unique_tmp_path(const std::string& path) {
    static std::atomic<uint64_t> seq{0};
    uint64_t t = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    uint64_t r = 0;
    try {
        std::random_device rd;
        r = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
    } catch (...) {
        r = reinterpret_cast<uintptr_t>(&seq);
    }
    uint64_t tag = t ^ r ^ (seq.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ULL);
    static constexpr char HEX[] = "0123456789abcdef";
    std::string suffix = ".tmp.";
    suffix.reserve(5 + 16);
    for (int i = 15; i >= 0; --i) suffix.push_back(HEX[(tag >> (4 * i)) & 0xfu]);
    return path + suffix;
}

inline void cpu_relax_backoff(uint32_t& spins) {
    if (++spins < 1024u) {
#if defined(__aarch64__)
        asm volatile("yield");
#elif defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
        asm volatile("pause");
#else
        std::this_thread::yield();
#endif
    } else {
        std::this_thread::yield();
    }
}

struct ThreadJoinGuard {
    std::vector<std::thread>& threads;
    std::atomic<bool>* cancel_flag = nullptr;

    void join_all() {
        for (auto& th : threads) {
            if (th.joinable()) th.join();
        }
    }

    ~ThreadJoinGuard() {
        if (cancel_flag) cancel_flag->store(true, std::memory_order_relaxed);
        join_all();
    }
};

// ============================================================================
// Minimal self-contained SHA-256 and RFC 9380 expand_message_xmd (SHA-256)
// ============================================================================
class Sha256 {
public:
    Sha256() { reset(); }

    void reset() {
        h_[0] = 0x6a09e667u; h_[1] = 0xbb67ae85u; h_[2] = 0x3c6ef372u; h_[3] = 0xa54ff53au;
        h_[4] = 0x510e527fu; h_[5] = 0x9b05688cu; h_[6] = 0x1f83d9abu; h_[7] = 0x5be0cd19u;
        total_bytes_ = 0;
        buf_len_ = 0;
    }

    void update(const uint8_t* data, size_t len) {
        total_bytes_ += len;
        size_t i = 0;
        if (buf_len_ > 0) {
            while (buf_len_ < 64 && i < len) buf_[buf_len_++] = data[i++];
            if (buf_len_ == 64) {
                compress(buf_);
                buf_len_ = 0;
            }
        }
        while (i + 64 <= len) {
            compress(data + i);
            i += 64;
        }
        while (i < len) buf_[buf_len_++] = data[i++];
    }

    void update(uint8_t byte) { update(&byte, 1); }

    std::array<uint8_t, 32> digest() {
        uint64_t total_bits = total_bytes_ * 8;
        uint8_t pad = 0x80;
        update(&pad, 1);
        uint8_t zero = 0x00;
        while (buf_len_ != 56) update(&zero, 1);
        uint8_t len_be[8];
        for (int i = 7; i >= 0; --i) {
            len_be[7 - i] = static_cast<uint8_t>((total_bits >> (8 * i)) & 0xffu);
        }
        update(len_be, 8);
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[4 * i + 0] = static_cast<uint8_t>((h_[i] >> 24) & 0xffu);
            out[4 * i + 1] = static_cast<uint8_t>((h_[i] >> 16) & 0xffu);
            out[4 * i + 2] = static_cast<uint8_t>((h_[i] >> 8) & 0xffu);
            out[4 * i + 3] = static_cast<uint8_t>(h_[i] & 0xffu);
        }
        return out;
    }

    static std::array<uint8_t, 32> hash(const uint8_t* data, size_t len) {
        Sha256 ctx;
        ctx.update(data, len);
        return ctx.digest();
    }

private:
    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

    void compress(const uint8_t block[64]) {
        static constexpr uint32_t K[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(block[4 * i]) << 24) | (uint32_t(block[4 * i + 1]) << 16) |
                   (uint32_t(block[4 * i + 2]) << 8) | uint32_t(block[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
    }

    uint32_t h_[8]{};
    uint64_t total_bytes_ = 0;
    uint8_t buf_[64]{};
    size_t buf_len_ = 0;
};

inline std::vector<uint8_t> expand_message_xmd_sha256(
    const uint8_t* msg, size_t msg_len, const std::string& dst, size_t len_in_bytes) {
    // RFC 9380 §5.3.1 (SHA-256: b_in_bytes = 32, s_in_bytes = 64)
    constexpr size_t b_in_bytes = 32;
    constexpr size_t s_in_bytes = 64;
    std::vector<uint8_t> dst_prime(dst.begin(), dst.end());
    if (dst_prime.size() > 255) {
        std::string prefix = "H2C-OVERSIZE-DST-";
        Sha256 h;
        h.update(reinterpret_cast<const uint8_t*>(prefix.data()), prefix.size());
        h.update(dst_prime.data(), dst_prime.size());
        auto d = h.digest();
        dst_prime.assign(d.begin(), d.end());
    }
    dst_prime.push_back(static_cast<uint8_t>(dst_prime.size()));

    size_t ell = (len_in_bytes + b_in_bytes - 1) / b_in_bytes;
    if (ell > 255 || len_in_bytes > 0xffffu) {
        throw std::invalid_argument("expand_message_xmd_sha256: len_in_bytes exceeds RFC 9380 limit");
    }
    if (len_in_bytes == 0) return {};
    uint8_t z_pad[s_in_bytes] = {};
    uint8_t l_i_b_str[2] = {
        static_cast<uint8_t>((len_in_bytes >> 8) & 0xffu),
        static_cast<uint8_t>(len_in_bytes & 0xffu)
    };

    Sha256 h0;
    h0.update(z_pad, s_in_bytes);
    h0.update(msg, msg_len);
    h0.update(l_i_b_str, 2);
    h0.update(uint8_t(0));
    h0.update(dst_prime.data(), dst_prime.size());
    auto b0 = h0.digest();

    std::vector<uint8_t> uniform;
    uniform.reserve(ell * b_in_bytes);

    std::array<uint8_t, 32> b_prev{};
    {
        Sha256 h1;
        h1.update(b0.data(), 32);
        h1.update(uint8_t(1));
        h1.update(dst_prime.data(), dst_prime.size());
        b_prev = h1.digest();
        uniform.insert(uniform.end(), b_prev.begin(), b_prev.end());
    }
    for (size_t i = 2; i <= ell; ++i) {
        std::array<uint8_t, 32> xored{};
        for (size_t j = 0; j < 32; ++j) xored[j] = b0[j] ^ b_prev[j];
        Sha256 hi;
        hi.update(xored.data(), 32);
        hi.update(static_cast<uint8_t>(i));
        hi.update(dst_prime.data(), dst_prime.size());
        b_prev = hi.digest();
        uniform.insert(uniform.end(), b_prev.begin(), b_prev.end());
    }
    uniform.resize(len_in_bytes);
    return uniform;
}

// ============================================================================
// Self-contained 320-bit unsigned integer (5 x uint64_t) for scalars & coords
// ============================================================================
struct U320 {
    std::array<uint64_t, 5> w{};

    constexpr U320() = default;
    constexpr explicit U320(uint64_t v) : w{v, 0, 0, 0, 0} {}

    bool is_zero() const { return (w[0] | w[1] | w[2] | w[3] | w[4]) == 0; }
    bool is_odd() const { return (w[0] & 1u) != 0; }

    int bit_length() const {
        for (int i = 4; i >= 0; --i) {
            if (w[i] != 0) return i * 64 + (64 - __builtin_clzll(w[i]));
        }
        return 0;
    }

    bool get_bit(int pos) const {
        if (pos < 0 || pos >= 320) return false;
        return ((w[pos >> 6] >> (pos & 63)) & 1u) != 0;
    }

    void set_bit(int pos) {
        w[pos >> 6] |= (uint64_t(1) << (pos & 63));
    }

    static int cmp(const U320& a, const U320& b) {
        for (int i = 4; i >= 0; --i) {
            if (a.w[i] < b.w[i]) return -1;
            if (a.w[i] > b.w[i]) return 1;
        }
        return 0;
    }

    bool operator==(const U320& o) const { return w == o.w; }
    bool operator!=(const U320& o) const { return w != o.w; }
    bool operator<(const U320& o) const { return cmp(*this, o) < 0; }
    bool operator>=(const U320& o) const { return cmp(*this, o) >= 0; }

    static U320 add(const U320& a, const U320& b, uint64_t* carry_out = nullptr) {
        U320 r;
        unsigned __int128 c = 0;
        for (int i = 0; i < 5; ++i) {
            c += static_cast<unsigned __int128>(a.w[i]) + static_cast<unsigned __int128>(b.w[i]);
            r.w[i] = static_cast<uint64_t>(c);
            c >>= 64;
        }
        if (carry_out) *carry_out = static_cast<uint64_t>(c);
        return r;
    }

    static U320 sub(const U320& a, const U320& b, uint64_t* borrow_out = nullptr) {
        U320 r;
        uint64_t br = 0;
        for (int i = 0; i < 5; ++i) {
            unsigned __int128 ai = a.w[i];
            unsigned __int128 bi = static_cast<unsigned __int128>(b.w[i]) + br;
            if (ai < bi) {
                r.w[i] = static_cast<uint64_t>((static_cast<unsigned __int128>(1) << 64) + ai - bi);
                br = 1;
            } else {
                r.w[i] = static_cast<uint64_t>(ai - bi);
                br = 0;
            }
        }
        if (borrow_out) *borrow_out = br;
        return r;
    }

    U320 shl1() const {
        U320 r;
        uint64_t c = 0;
        for (int i = 0; i < 5; ++i) {
            r.w[i] = (w[i] << 1) | c;
            c = w[i] >> 63;
        }
        return r;
    }

    U320 shr1() const {
        U320 r;
        uint64_t c = 0;
        for (int i = 4; i >= 0; --i) {
            r.w[i] = (w[i] >> 1) | c;
            c = w[i] << 63;
        }
        return r;
    }

    U320 shr(int k) const {
        U320 r = *this;
        while (k >= 64) {
            for (int i = 0; i < 4; ++i) r.w[i] = r.w[i + 1];
            r.w[4] = 0;
            k -= 64;
        }
        if (k > 0) {
            uint64_t c = 0;
            for (int i = 4; i >= 0; --i) {
                uint64_t nc = r.w[i] << (64 - k);
                r.w[i] = (r.w[i] >> k) | c;
                c = nc;
            }
        }
        return r;
    }

    // Multiply by small uint64_t and add small uint64_t; returns carry out of 320 bits.
    uint64_t mul_add_u64(uint64_t m, uint64_t addv = 0) {
        unsigned __int128 c = addv;
        for (int i = 0; i < 5; ++i) {
            c += static_cast<unsigned __int128>(w[i]) * m;
            w[i] = static_cast<uint64_t>(c);
            c >>= 64;
        }
        return static_cast<uint64_t>(c);
    }

    // Divide by small uint64_t, returning remainder
    uint64_t div_u64(uint64_t d) {
        unsigned __int128 rem = 0;
        for (int i = 4; i >= 0; --i) {
            rem = (rem << 64) | w[i];
            w[i] = static_cast<uint64_t>(rem / d);
            rem %= d;
        }
        return static_cast<uint64_t>(rem);
    }

    static U320 add_mod(const U320& a, const U320& b, const U320& mod) {
        uint64_t c = 0;
        U320 r = add(a, b, &c);
        if (c || r >= mod) r = sub(r, mod);
        return r;
    }

    static U320 sub_mod(const U320& a, const U320& b, const U320& mod) {
        if (a >= b) return sub(a, b);
        return sub(add(a, mod), b);
    }

    // O(bit_length) exact modular reduction a mod mod (safe for arbitrary 320-bit a)
    static U320 mod_reduce(const U320& a, const U320& mod) {
        if (mod.is_zero()) throw std::invalid_argument("U320::mod_reduce: zero modulus");
        if (a < mod) return a;
        U320 d = sub(a, mod);
        if (d < mod) return d;
        U320 rem(0);
        int bits = a.bit_length();
        for (int i = bits - 1; i >= 0; --i) {
            uint64_t c = 0;
            rem = add(rem, rem, &c);
            if (a.get_bit(i)) {
                uint64_t c2 = 0;
                rem = add(rem, U320(1), &c2);
                c += c2;
            }
            if (c || rem >= mod) rem = sub(rem, mod);
        }
        return rem;
    }

    static U320 mul_mod(const U320& a, const U320& b, const U320& mod) {
        U320 res(0);
        U320 cur = mod_reduce(a, mod);
        int bits = b.bit_length();
        for (int i = 0; i < bits; ++i) {
            if (b.get_bit(i)) res = add_mod(res, cur, mod);
            cur = add_mod(cur, cur, mod);
        }
        return res;
    }

    static U320 pow_mod(U320 base, const U320& exp, const U320& mod) {
        U320 res(1);
        int bits = exp.bit_length();
        for (int i = bits - 1; i >= 0; --i) {
            res = mul_mod(res, res, mod);
            if (exp.get_bit(i)) res = mul_mod(res, base, mod);
        }
        return res;
    }

    // Modular inverse for prime mod via Fermat (mod - 2)
    static U320 inv_mod_prime(const U320& a, const U320& mod) {
        if (mod.is_zero() || mod < U320(2)) {
            throw std::invalid_argument("U320::inv_mod_prime: invalid modulus");
        }
        U320 red = mod_reduce(a, mod);
        if (red.is_zero()) {
            throw std::invalid_argument("U320::inv_mod_prime: zero is not invertible");
        }
        return pow_mod(red, sub(mod, U320(2)), mod);
    }

    static bool try_from_hex(const std::string& hex, U320& out) {
        U320 r(0);
        size_t i = 0;
        if (hex.size() >= 2 && hex[0] == '0' && (hex[1] == 'x' || hex[1] == 'X')) i = 2;
        if (i == hex.size()) return false;
        for (; i < hex.size(); ++i) {
            char ch = hex[i];
            uint64_t v = 0;
            if (ch >= '0' && ch <= '9') v = static_cast<uint64_t>(ch - '0');
            else if (ch >= 'a' && ch <= 'f') v = static_cast<uint64_t>(10 + (ch - 'a'));
            else if (ch >= 'A' && ch <= 'F') v = static_cast<uint64_t>(10 + (ch - 'A'));
            else return false;
            if (r.mul_add_u64(16, v) != 0) return false;
        }
        out = r;
        return true;
    }

    static U320 from_hex(const std::string& hex) {
        U320 r(0);
        if (!try_from_hex(hex, r)) {
            throw std::invalid_argument("U320::from_hex: invalid or overflowing hex string");
        }
        return r;
    }

    static U320 from_bytes_be(const uint8_t* data, size_t len) {
        U320 r(0);
        for (size_t i = 0; i < len; ++i) r.mul_add_u64(256, data[i]);
        return r;
    }

    static U320 bytes_be_mod(const uint8_t* data, size_t len, const U320& mod) {
        U320 r(0);
        for (size_t i = 0; i < len; ++i) {
            for (int b = 7; b >= 0; --b) {
                r = add_mod(r, r, mod);
                if ((data[i] >> b) & 1u) r = add_mod(r, U320(1), mod);
            }
        }
        return r;
    }

    std::vector<uint8_t> to_bytes_be(size_t len) const {
        std::vector<uint8_t> out(len, 0);
        U320 tmp = *this;
        for (size_t i = len; i > 0; --i) {
            out[i - 1] = static_cast<uint8_t>(tmp.w[0] & 0xffu);
            tmp = tmp.shr(8);
        }
        return out;
    }

    std::string to_hex(size_t byte_width = 0) const {
        static constexpr char HEX[] = "0123456789abcdef";
        if (byte_width > 0) {
            auto bytes = to_bytes_be(byte_width);
            std::string s;
            s.reserve(byte_width * 2);
            for (uint8_t b : bytes) {
                s.push_back(HEX[b >> 4]);
                s.push_back(HEX[b & 0xf]);
            }
            return s;
        }
        int bits = bit_length();
        if (bits == 0) return "0";
        int nibbles = (bits + 3) / 4;
        std::string s;
        s.reserve(nibbles);
        for (int i = nibbles - 1; i >= 0; --i) {
            int bit_off = i * 4;
            int widx = bit_off >> 6;
            int sh = bit_off & 63;
            uint64_t nib = (w[widx] >> sh) & 0xfu;
            s.push_back(HEX[nib]);
        }
        return s;
    }
};

// ============================================================================
// Curve configuration structs for char3-97 and char3-163
// ============================================================================
struct Char3_97Cfg {
    static constexpr const char* ID = "char3-97";
    static constexpr int M = 97;
    static constexpr int K = 12;     // t^97 + t^12 + 2 = 0 => t^97 = 2*t^12 + 1
    static constexpr int C1 = 1;
    static constexpr int C0 = 2;
    static constexpr int B = 1;      // y^2 = x^3 - x + 1
    static constexpr uint64_t H = 7;
    static constexpr size_t COORD_BYTES = 20;
    static constexpr size_t SCALAR_BYTES = 19;
    static constexpr size_t H2C_L = 36;
    static constexpr const char* DST = "ECDLP.LIVE-V1-with-CHAR3_97_XMD:SHA-256_TI_RO_";
    static constexpr const char* Q_HEX = "357f023f0dc204f0cdc846ca921f1add8447283";
    static constexpr const char* N_HEX = "7a46e0901f72546f8d3eba717e08644135de41";
    static constexpr const char* GX_HEX = "00f3902a066c25186e135ae614a70238be4c89cc";
    static constexpr const char* GY_HEX = "001a0291011561a66dbc44c4bde01e70173b29dc";
};

struct Char3_163Cfg {
    static constexpr const char* ID = "char3-163";
    static constexpr int M = 163;
    static constexpr int K = 59;     // t^163 + 2*t^59 + 1 = 0 => t^163 = t^59 + 2
    static constexpr int C1 = 2;
    static constexpr int C0 = 1;
    static constexpr int B = 2;      // y^2 = x^3 - x - 1
    static constexpr uint64_t H = 1;
    static constexpr size_t COORD_BYTES = 33;
    static constexpr size_t SCALAR_BYTES = 33;
    static constexpr size_t H2C_L = 49;
    static constexpr const char* DST = "ECDLP.LIVE-V1-with-CHAR3_163_XMD:SHA-256_TI_RO_";
    static constexpr const char* Q_HEX = "51824e66e76a1e71d84f88487f6c9762f16455bc4c171194169440131ea92759b";
    static constexpr const char* N_HEX = "51824e66e76a1e71d84f88487f6c97632ff0fdd30a54ed1df8d81266f6adaebe5";
    static constexpr const char* GX_HEX = "00b6a3d9791b9d7f2ee23e0de066dab4918cf00d4f56862f3979caa1bceb076f4b";
    static constexpr const char* GY_HEX = "041190ba85e1e8b886157b2c447ef74a9f682ce8228b435c8bacb6c4a13cac9d85";
};

// ============================================================================
// Bit-sliced GF(3^m) = GF(3)[t] / (t^m + c1*t^k + c0)
// ============================================================================
inline const std::array<uint32_t, 256>& spread3_table() {
    static const std::array<uint32_t, 256> tbl = []() {
        std::array<uint32_t, 256> t{};
        for (uint32_t x = 0; x < 256; ++x) {
            uint32_t v = 0;
            for (int b = 0; b < 8; ++b) {
                if ((x >> b) & 1u) v |= (1u << (3 * b));
            }
            t[x] = v;
        }
        return t;
    }();
    return tbl;
}

inline void f3_word_add(uint64_t a0, uint64_t a1, uint64_t b0, uint64_t b1, uint64_t& r0, uint64_t& r1) {
    uint64_t t = a0 ^ b0;
    uint64_t u = a1 ^ b1;
    r0 = (t & ~u) | (a1 & b1);
    r1 = (u & ~t) | (a0 & b0);
}

template <typename Cfg>
struct GF3m {
    static constexpr int M = Cfg::M;
    static constexpr int NLIMBS = (M + 63) / 64;
    static constexpr int TOP_BITS = M - (NLIMBS - 1) * 64;
    static constexpr uint64_t TOP_MASK = (TOP_BITS == 64) ? ~uint64_t(0) : ((uint64_t(1) << TOP_BITS) - 1);

    uint64_t lo[NLIMBS]{};
    uint64_t hi[NLIMBS]{};

    static GF3m zero() { return GF3m{}; }
    static GF3m one() {
        GF3m r;
        r.lo[0] = 1;
        return r;
    }
    static GF3m two() {
        GF3m r;
        r.hi[0] = 1;
        return r;
    }
    static GF3m from_trit(int c) {
        c = ((c % 3) + 3) % 3;
        if (c == 1) return one();
        if (c == 2) return two();
        return zero();
    }
    static GF3m generator_t() {
        GF3m r;
        r.lo[0] = 2; // t^1
        return r;
    }

    bool is_zero() const {
        uint64_t acc = 0;
        for (int i = 0; i < NLIMBS; ++i) acc |= lo[i] | hi[i];
        return acc == 0;
    }

    bool is_one() const {
        if (lo[0] != 1 || hi[0] != 0) return false;
        for (int i = 1; i < NLIMBS; ++i) {
            if (lo[i] != 0 || hi[i] != 0) return false;
        }
        return true;
    }

    bool operator==(const GF3m& o) const {
        for (int i = 0; i < NLIMBS; ++i) {
            if (lo[i] != o.lo[i] || hi[i] != o.hi[i]) return false;
        }
        return true;
    }
    bool operator!=(const GF3m& o) const { return !(*this == o); }

    int coeff(int i) const {
        int w = i >> 6;
        int b = i & 63;
        if ((lo[w] >> b) & 1u) return 1;
        if ((hi[w] >> b) & 1u) return 2;
        return 0;
    }

    void set_coeff(int i, int c) {
        int w = i >> 6;
        int b = i & 63;
        uint64_t mask = uint64_t(1) << b;
        lo[w] &= ~mask;
        hi[w] &= ~mask;
        if (c == 1) lo[w] |= mask;
        else if (c == 2) hi[w] |= mask;
    }

    GF3m neg() const {
        GF3m r;
        for (int i = 0; i < NLIMBS; ++i) {
            r.lo[i] = hi[i];
            r.hi[i] = lo[i];
        }
        return r;
    }

    static GF3m add(const GF3m& a, const GF3m& b) {
        GF3m r;
        for (int i = 0; i < NLIMBS; ++i) {
            f3_word_add(a.lo[i], a.hi[i], b.lo[i], b.hi[i], r.lo[i], r.hi[i]);
        }
        return r;
    }

    static GF3m sub(const GF3m& a, const GF3m& b) {
        GF3m r;
        for (int i = 0; i < NLIMBS; ++i) {
            f3_word_add(a.lo[i], a.hi[i], b.hi[i], b.lo[i], r.lo[i], r.hi[i]);
        }
        return r;
    }

    GF3m operator+(const GF3m& o) const { return add(*this, o); }
    GF3m operator-(const GF3m& o) const { return sub(*this, o); }
    GF3m operator-() const { return neg(); }

    // Reduce wide buffer [0..LEN-1] modulo t^M + C1*t^K + C0
    template <int LEN>
    static GF3m reduce_wide(uint64_t (&p0)[LEN], uint64_t (&p1)[LEN]) {
        constexpr int mW = M / 64;
        constexpr int mB = M % 64;
        constexpr int mInvB = 64 - mB;
        constexpr int kW = Cfg::K / 64;
        constexpr int kB = Cfg::K % 64;
        constexpr int kInvB = 64 - kB;
        static_assert(kW < mW, "GF3m::reduce_wide requires trinomial middle degree K in a lower limb than M");
        static_assert(LEN > mW, "GF3m::reduce_wide requires LEN > M/64");
        constexpr bool negC0 = (Cfg::C0 == 1); // add (-C0)*h: if C0==1 then -C0=2 (swap), else 1 (keep)
        constexpr bool negC1 = (Cfg::C1 == 1);
        constexpr int hLen = LEN - mW;

        uint64_t h0[hLen], h1[hLen];
        while (true) {
            uint64_t high_or = (p0[mW] | p1[mW]) >> mB;
            for (int i = mW + 1; i < LEN; ++i) high_or |= (p0[i] | p1[i]);
            if (high_or == 0) break;

            for (int i = 0; i < hLen; ++i) {
                uint64_t c0 = p0[i + mW];
                uint64_t c1 = p1[i + mW];
                uint64_t n0 = (i + mW + 1 < LEN) ? p0[i + mW + 1] : 0;
                uint64_t n1 = (i + mW + 1 < LEN) ? p1[i + mW + 1] : 0;
                h0[i] = (c0 >> mB) | (n0 << mInvB);
                h1[i] = (c1 >> mB) | (n1 << mInvB);
            }

            p0[mW] &= TOP_MASK;
            p1[mW] &= TOP_MASK;
            for (int i = mW + 1; i < LEN; ++i) { p0[i] = 0; p1[i] = 0; }

            // Add (-C0) * h at offset 0
            for (int i = 0; i < hLen; ++i) {
                uint64_t b0 = negC0 ? h1[i] : h0[i];
                uint64_t b1 = negC0 ? h0[i] : h1[i];
                if (b0 | b1) f3_word_add(p0[i], p1[i], b0, b1, p0[i], p1[i]);
            }

            // Add (-C1) * (h << K) at offset K
            uint64_t carry0 = 0, carry1 = 0;
            for (int i = 0; i <= hLen; ++i) {
                uint64_t s0 = (i < hLen) ? (negC1 ? h1[i] : h0[i]) : 0;
                uint64_t s1 = (i < hLen) ? (negC1 ? h0[i] : h1[i]) : 0;
                uint64_t b0 = s0;
                uint64_t b1 = s1;
                if constexpr (kB != 0) {
                    b0 = (s0 << kB) | carry0;
                    b1 = (s1 << kB) | carry1;
                    carry0 = s0 >> kInvB;
                    carry1 = s1 >> kInvB;
                }
                if (b0 | b1) {
                    int idx = i + kW;
                    f3_word_add(p0[idx], p1[idx], b0, b1, p0[idx], p1[idx]);
                }
            }
        }

        GF3m out;
        for (int i = 0; i < NLIMBS; ++i) {
            out.lo[i] = p0[i];
            out.hi[i] = p1[i];
        }
        return out;
    }

    static GF3m mul(const GF3m& a, const GF3m& b) {
        constexpr int PLEN = 2 * NLIMBS;
        uint64_t p0[PLEN] = {};
        uint64_t p1[PLEN] = {};
        uint64_t sa0[NLIMBS + 1] = {};
        uint64_t sa1[NLIMBS + 1] = {};
        for (int i = 0; i < NLIMBS; ++i) {
            sa0[i] = a.lo[i];
            sa1[i] = a.hi[i];
        }

        for (int bit = 0; bit < 64; ++bit) {
            uint64_t mask = uint64_t(1) << bit;
            for (int w = 0; w < NLIMBS; ++w) {
                if (b.lo[w] & mask) {
                    for (int i = 0; i <= NLIMBS; ++i) {
                        if (w + i < PLEN && (sa0[i] | sa1[i])) {
                            f3_word_add(p0[w + i], p1[w + i], sa0[i], sa1[i], p0[w + i], p1[w + i]);
                        }
                    }
                } else if (b.hi[w] & mask) {
                    for (int i = 0; i <= NLIMBS; ++i) {
                        if (w + i < PLEN && (sa0[i] | sa1[i])) {
                            f3_word_add(p0[w + i], p1[w + i], sa1[i], sa0[i], p0[w + i], p1[w + i]);
                        }
                    }
                }
            }
            for (int i = NLIMBS; i > 0; --i) {
                sa0[i] = (sa0[i] << 1) | (sa0[i - 1] >> 63);
                sa1[i] = (sa1[i] << 1) | (sa1[i - 1] >> 63);
            }
            sa0[0] <<= 1;
            sa1[0] <<= 1;
        }
        return reduce_wide<PLEN>(p0, p1);
    }

    GF3m operator*(const GF3m& o) const { return mul(*this, o); }

    static GF3m sqr(const GF3m& a) { return mul(a, a); }

    static GF3m cube(const GF3m& a) {
        // Max degree after cubing: 3*(M-1) -> needs (3*M + 63)/64 + 1 words
        constexpr int CLEN = (3 * M + 63) / 64 + 1;
        uint64_t p0[CLEN] = {};
        uint64_t p1[CLEN] = {};
        const auto& tbl = spread3_table();
        constexpr int nbytes = (M + 7) / 8;
        for (int bi = 0; bi < nbytes; ++bi) {
            int w = bi >> 3;
            int sh = (bi & 7) << 3;
            uint32_t x0 = static_cast<uint32_t>((a.lo[w] >> sh) & 0xffu);
            uint32_t x1 = static_cast<uint32_t>((a.hi[w] >> sh) & 0xffu);
            int bit_pos = bi * 24;
            int dw = bit_pos >> 6;
            int db = bit_pos & 63;
            if (x0) {
                uint64_t s = tbl[x0];
                p0[dw] |= (s << db);
                if (db > 40) p0[dw + 1] |= (s >> (64 - db));
            }
            if (x1) {
                uint64_t s = tbl[x1];
                p1[dw] |= (s << db);
                if (db > 40) p1[dw + 1] |= (s >> (64 - db));
            }
        }
        return reduce_wide<CLEN>(p0, p1);
    }

    static GF3m frob_pow(GF3m a, int count) {
        for (int i = 0; i < count; ++i) a = cube(a);
        return a;
    }

    // Itoh-Tsujii inversion: z^(-1) = z^(3^m - 2) = z * (z^6)^((3^(m-1) - 1)/2)
    static bool inv(const GF3m& z, GF3m& out) {
        if (z.is_zero()) return false;
        GF3m w = cube(mul(z, z)); // z^6
        auto prod3 = [&](auto&& self, int cnt) -> GF3m {
            if (cnt == 1) return w;
            int half = cnt >> 1;
            GF3m p = self(self, half);
            GF3m res = mul(p, frob_pow(p, half));
            if (cnt & 1) res = mul(w, cube(res));
            return res;
        };
        out = mul(z, prod3(prod3, M - 1));
        return true;
    }

    // Square root in GF(3^m) for odd m: y = z^((3^m + 1)/4)
    static bool sqrt(const GF3m& z, GF3m& out) {
        if (z.is_zero()) {
            out = zero();
            return true;
        }
        constexpr int k = (M - 1) >> 1;
        GF3m w = cube(mul(z, z)); // z^6
        auto prod9 = [&](auto&& self, int cnt) -> GF3m {
            if (cnt == 1) return w;
            int half = cnt >> 1;
            GF3m p = self(self, half);
            GF3m res = mul(p, frob_pow(p, 2 * half));
            if (cnt & 1) res = mul(w, frob_pow(res, 2));
            return res;
        };
        GF3m y = mul(z, prod9(prod9, k));
        if (mul(y, y) == z) {
            out = y;
            return true;
        }
        return false;
    }

    // RFC 9380 §4.1 sgn0: lowest non-zero trit mod 2 (1 -> 1, 2 -> 0, 0 -> 0)
    int sgn0() const {
        for (int i = 0; i < M; ++i) {
            int c = coeff(i);
            if (c != 0) return c & 1;
        }
        return 0;
    }

    static GF3m from_int(U320 v) {
        GF3m r;
        for (int i = 0; i < M; ++i) {
            uint64_t trit = v.div_u64(3);
            if (trit == 1) r.set_coeff(i, 1);
            else if (trit == 2) r.set_coeff(i, 2);
        }
        return r;
    }

    U320 to_int() const {
        U320 v(0);
        for (int i = M - 1; i >= 0; --i) {
            v.mul_add_u64(3, static_cast<uint64_t>(coeff(i)));
        }
        return v;
    }
};

// ============================================================================
// Elliptic Curve E / GF(3^m): y^2 = x^3 - x + b
// ============================================================================
template <typename Cfg>
struct CurvePoint {
    using F = GF3m<Cfg>;
    F x;
    F y;
    bool inf = true;

    static CurvePoint infinity() { return CurvePoint{F::zero(), F::zero(), true}; }
    static CurvePoint affine(const F& x_, const F& y_) { return CurvePoint{x_, y_, false}; }

    bool operator==(const CurvePoint& o) const {
        if (inf && o.inf) return true;
        if (inf != o.inf) return false;
        return x == o.x && y == o.y;
    }
    bool operator!=(const CurvePoint& o) const { return !(*this == o); }
};

template <typename Cfg>
struct JacPoint {
    using F = GF3m<Cfg>;
    F X;
    F Y;
    F Z;
    bool inf = true;
};

template <typename Cfg>
struct Char3Curve {
    using F = GF3m<Cfg>;
    using Pt = CurvePoint<Cfg>;
    using Jac = JacPoint<Cfg>;

    static F curve_b() { return F::from_trit(Cfg::B); }
    static U320 q_order() { return U320::from_hex(Cfg::Q_HEX); }
    static U320 n_order() { return U320::from_hex(Cfg::N_HEX); }

    static Pt generator() {
        return Pt::affine(F::from_int(U320::from_hex(Cfg::GX_HEX)),
                          F::from_int(U320::from_hex(Cfg::GY_HEX)));
    }

    static bool is_on_curve(const Pt& P) {
        if (P.inf) return true;
        F lhs = F::sqr(P.y);
        F rhs = F::cube(P.x) - P.x + curve_b();
        return lhs == rhs;
    }

    static Jac jac_double(const Jac& P) {
        if (P.inf || P.Y.is_zero()) return Jac{F::zero(), F::zero(), F::zero(), true};
        F Z2 = F::sqr(P.Z);
        F Z4 = F::sqr(Z2);
        F Y2 = F::sqr(P.Y);
        F Y4 = F::sqr(Y2);
        F S = P.X * Y2;
        F X3 = F::sqr(Z4) + S;
        F Y3 = (-Z4) * (S - X3) + Y4;
        F Z3 = -(P.Y * P.Z);
        return Jac{X3, Y3, Z3, false};
    }

    static Jac jac_add(const Jac& P, const Jac& Q) {
        if (P.inf) return Q;
        if (Q.inf) return P;
        F Z11 = F::sqr(P.Z);
        F Z22 = F::sqr(Q.Z);
        F U1 = P.X * Z22;
        F U2 = Q.X * Z11;
        F S1 = P.Y * (Q.Z * Z22);
        F S2 = Q.Y * (P.Z * Z11);
        F H = U2 - U1;
        F R = S2 - S1;
        if (H.is_zero()) {
            return R.is_zero() ? jac_double(P) : Jac{F::zero(), F::zero(), F::zero(), true};
        }
        F H2 = F::sqr(H);
        F H3 = H * H2;
        F U1H2 = U1 * H2;
        F X3 = F::sqr(R) - H3 + U1H2;
        F Y3 = R * (U1H2 - X3) - S1 * H3;
        F Z3 = H * (P.Z * Q.Z);
        return Jac{X3, Y3, Z3, false};
    }

    static Pt jac_to_affine(const Jac& P) {
        if (P.inf || P.Z.is_zero()) return Pt::infinity();
        F zi;
        if (!F::inv(P.Z, zi)) return Pt::infinity();
        F zi2 = F::sqr(zi);
        F zi3 = zi2 * zi;
        return Pt::affine(P.X * zi2, P.Y * zi3);
    }

    static Pt add(const Pt& P, const Pt& Q) {
        if (P.inf) return Q;
        if (Q.inf) return P;
        Jac JP{P.x, P.y, F::one(), false};
        Jac JQ{Q.x, Q.y, F::one(), false};
        return jac_to_affine(jac_add(JP, JQ));
    }

    static Pt scalar_mul(const U320& k, const Pt& P) {
        if (k.is_zero() || P.inf) return Pt::infinity();
        Jac R{F::zero(), F::zero(), F::zero(), true};
        Jac A{P.x, P.y, F::one(), false};
        int bits = k.bit_length();
        for (int i = 0; i < bits; ++i) {
            if (k.get_bit(i)) R = jac_add(R, A);
            A = jac_double(A);
        }
        return jac_to_affine(R);
    }

    static std::pair<Pt, uint32_t> hash_to_curve(const uint8_t* msg, size_t msg_len) {
        std::vector<uint8_t> buf(msg_len + 4);
        if (msg_len > 0) std::memcpy(buf.data(), msg, msg_len);
        U320 q = q_order();
        F b = curve_b();
        for (uint32_t counter = 0; counter < 256; ++counter) {
            buf[msg_len + 0] = static_cast<uint8_t>((counter >> 24) & 0xffu);
            buf[msg_len + 1] = static_cast<uint8_t>((counter >> 16) & 0xffu);
            buf[msg_len + 2] = static_cast<uint8_t>((counter >> 8) & 0xffu);
            buf[msg_len + 3] = static_cast<uint8_t>(counter & 0xffu);
            auto uniform = expand_message_xmd_sha256(buf.data(), buf.size(), Cfg::DST, Cfg::H2C_L);
            U320 x_int = U320::bytes_be_mod(uniform.data(), uniform.size(), q);
            F x = F::from_int(x_int);
            F rhs = F::cube(x) - x + b;
            if (rhs.is_zero()) continue;
            F y;
            if (!F::sqrt(rhs, y)) continue;
            if (y.sgn0() == 1) y = -y;
            Pt pt = Pt::affine(x, y);
            if constexpr (Cfg::H > 1) {
                pt = scalar_mul(U320(Cfg::H), pt);
            }
            if (!pt.inf) return {pt, counter};
        }
        throw std::runtime_error("hash_to_curve failed within 256 iterations");
    }

    static U320 bits2int_sha256(const uint8_t* msg, size_t len) {
        auto digest = Sha256::hash(msg, len);
        U320 n = n_order();
        int qlen = n.bit_length();
        U320 v = U320::from_bytes_be(digest.data(), 32);
        if (256 > qlen) v = v.shr(256 - qlen);
        while (v >= n) v = U320::sub(v, n);
        return v;
    }

    static std::vector<uint8_t> sign_ecdsa(const U320& d, const uint8_t* msg, size_t len) {
        U320 n = n_order();
        if (d.is_zero() || d >= n) {
            throw std::invalid_argument("sign_ecdsa: private scalar d out of range (0, n)");
        }
        U320 nm1 = U320::sub(n, U320(1));
        U320 half_n = n.shr1();
        U320 z = bits2int_sha256(msg, len);
        Pt G = generator();
        auto d_bytes = d.to_bytes_be(Cfg::SCALAR_BYTES);

        for (uint32_t attempt = 0; attempt < 64; ++attempt) {
            std::vector<uint8_t> seed;
            seed.insert(seed.end(), d_bytes.begin(), d_bytes.end());
            seed.insert(seed.end(), msg, msg + len);
            seed.push_back(static_cast<uint8_t>((attempt >> 24) & 0xffu));
            seed.push_back(static_cast<uint8_t>((attempt >> 16) & 0xffu));
            seed.push_back(static_cast<uint8_t>((attempt >> 8) & 0xffu));
            seed.push_back(static_cast<uint8_t>(attempt & 0xffu));
            auto h1 = Sha256::hash(seed.data(), seed.size());
            std::vector<uint8_t> s2(h1.begin(), h1.end());
            s2.push_back(static_cast<uint8_t>(attempt & 0xffu));
            auto h2 = Sha256::hash(s2.data(), s2.size());
            uint8_t comb[64];
            std::memcpy(comb, h1.data(), 32);
            std::memcpy(comb + 32, h2.data(), 32);
            U320 k = U320::add(U320::bytes_be_mod(comb, 64, nm1), U320(1));
            Pt R = scalar_mul(k, G);
            if (R.inf) continue;
            U320 r = U320::mod_reduce(R.x.to_int(), n);
            if (r.is_zero()) continue;
            U320 k_inv = U320::inv_mod_prime(k, n);
            U320 s = U320::mul_mod(k_inv, U320::add_mod(z, U320::mul_mod(r, d, n), n), n);
            if (s.is_zero()) continue;
            if (U320::cmp(s, half_n) > 0) s = U320::sub(n, s);
            auto rb = r.to_bytes_be(Cfg::SCALAR_BYTES);
            auto sb = s.to_bytes_be(Cfg::SCALAR_BYTES);
            std::vector<uint8_t> out;
            out.reserve(2 * Cfg::SCALAR_BYTES);
            out.insert(out.end(), rb.begin(), rb.end());
            out.insert(out.end(), sb.begin(), sb.end());
            return out;
        }
        throw std::runtime_error("sign_ecdsa failed");
    }

    static bool verify_ecdsa(const Pt& Q, const uint8_t* msg, size_t len, const std::vector<uint8_t>& sig) {
        if (sig.size() != 2 * Cfg::SCALAR_BYTES) return false;
        U320 n = n_order();
        U320 half_n = n.shr1();
        U320 r = U320::from_bytes_be(sig.data(), Cfg::SCALAR_BYTES);
        U320 s = U320::from_bytes_be(sig.data() + Cfg::SCALAR_BYTES, Cfg::SCALAR_BYTES);
        if (r.is_zero() || r >= n || s.is_zero() || U320::cmp(s, half_n) > 0) return false;
        if (!is_on_curve(Q) || Q.inf) return false;
        if constexpr (Cfg::H > 1) {
            if (!scalar_mul(n, Q).inf) return false;
        }
        U320 z = bits2int_sha256(msg, len);
        U320 w = U320::inv_mod_prime(s, n);
        U320 u1 = U320::mul_mod(z, w, n);
        U320 u2 = U320::mul_mod(r, w, n);
        Pt R = add(scalar_mul(u1, generator()), scalar_mul(u2, Q));
        if (R.inf) return false;
        U320 rx = U320::mod_reduce(R.x.to_int(), n);
        return rx == r;
    }
};

} // namespace char3
