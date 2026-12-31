#pragma once
#include <cstdint>
#include <cstring>
#include <vector>
#include <gmp.h>

namespace mont_ecm {

using u32 = uint32_t;
using u64 = uint64_t;
using u128 = unsigned __int128;

template <int N>
struct Mont {
    u64 n[N];
    u64 r2[N];
    u64 one[N];
    u64 inv64;

    static inline bool mpz_to_limbs(u64 out[N], const mpz_t z) {
        if (mpz_sgn(z) < 0) return false;
        if (mpz_sgn(z) > 0 && (mpz_sizeinbase(z, 2) + 63) / 64 > size_t(N)) return false;
        std::memset(out, 0, sizeof(u64) * N);
        size_t cnt = 0;
        mpz_export(out, &cnt, -1, sizeof(u64), 0, 0, z);
        return cnt <= size_t(N);
    }

    static inline void limbs_to_mpz(mpz_t z, const u64 in[N]) {
        mpz_import(z, N, -1, sizeof(u64), 0, 0, in);
    }

    bool init(const mpz_t mod) {
        if (mpz_cmp_ui(mod, 1) <= 0 || !mpz_odd_p(mod)) return false;
        if (!mpz_to_limbs(n, mod)) return false;
        u64 x = 1;
        for (int i = 0; i < 6; ++i) x *= (2ULL - n[0] * x);
        inv64 = ~x + 1ULL;
        mpz_t t;
        mpz_init_set_ui(t, 1);
        mpz_mul_2exp(t, t, 64 * N);
        mpz_mod(t, t, mod);
        bool ok = mpz_to_limbs(one, t);
        mpz_mul_2exp(t, t, 64 * N);
        mpz_mod(t, t, mod);
        ok = ok && mpz_to_limbs(r2, t);
        mpz_clear(t);
        return ok;
    }

    static inline bool geq(const u64 a[N], const u64 b[N]) {
        for (int i = N - 1; i >= 0; --i) {
            if (a[i] != b[i]) return a[i] > b[i];
        }
        return true;
    }

    static inline void copy(u64 r[N], const u64 a[N]) {
        for (int i = 0; i < N; ++i) r[i] = a[i];
    }

    inline void add(u64 r[N], const u64 a[N], const u64 b[N]) const {
        u64 c = 0;
        for (int i = 0; i < N; ++i) {
            u128 s = (u128)a[i] + b[i] + c;
            r[i] = (u64)s;
            c = (u64)(s >> 64);
        }
        if (c || geq(r, n)) {
            u64 bw = 0;
            for (int i = 0; i < N; ++i) {
                u128 d = (u128)r[i] - n[i] - bw;
                r[i] = (u64)d;
                bw = (u64)(d >> 127) & 1ULL;
            }
        }
    }

    inline void sub(u64 r[N], const u64 a[N], const u64 b[N]) const {
        u64 bw = 0;
        for (int i = 0; i < N; ++i) {
            u128 d = (u128)a[i] - b[i] - bw;
            r[i] = (u64)d;
            bw = (u64)(d >> 127) & 1ULL;
        }
        if (bw) {
            u64 c = 0;
            for (int i = 0; i < N; ++i) {
                u128 s = (u128)r[i] + n[i] + c;
                r[i] = (u64)s;
                c = (u64)(s >> 64);
            }
        }
    }

    inline void mul(u64 r[N], const u64 a[N], const u64 b[N]) const {
        u64 t[N + 2];
        for (int i = 0; i < N + 2; ++i) t[i] = 0;
        for (int i = 0; i < N; ++i) {
            u128 c = 0;
            u64 ai = a[i];
            for (int j = 0; j < N; ++j) {
                u128 s = (u128)t[j] + (u128)ai * b[j] + c;
                t[j] = (u64)s;
                c = s >> 64;
            }
            u128 s = (u128)t[N] + c;
            t[N] = (u64)s;
            t[N + 1] = (u64)(s >> 64);

            u64 m = t[0] * inv64;
            c = ((u128)t[0] + (u128)m * n[0]) >> 64;
            for (int j = 1; j < N; ++j) {
                u128 s2 = (u128)t[j] + (u128)m * n[j] + c;
                t[j - 1] = (u64)s2;
                c = s2 >> 64;
            }
            u128 s2 = (u128)t[N] + c;
            t[N - 1] = (u64)s2;
            t[N] = t[N + 1] + (u64)(s2 >> 64);
        }
        if (t[N] || geq(t, n)) {
            u64 bw = 0;
            for (int j = 0; j < N; ++j) {
                u128 d = (u128)t[j] - n[j] - bw;
                r[j] = (u64)d;
                bw = (u64)(d >> 127) & 1ULL;
            }
        } else {
            for (int j = 0; j < N; ++j) r[j] = t[j];
        }
    }

    inline void sqr(u64 r[N], const u64 a[N]) const { mul(r, a, a); }

    inline void to_mont(u64 r[N], const u64 a[N]) const { mul(r, a, r2); }

    inline void to_mont_mpz(u64 r[N], const mpz_t z) const {
        u64 tmp[N];
        mpz_to_limbs(tmp, z);
        mul(r, tmp, r2);
    }

    inline void to_mont_ui(u64 r[N], u64 v) const {
        u64 tmp[N] = {};
        tmp[0] = v;
        mul(r, tmp, r2);
    }

    inline void pow_ui(u64 r[N], const u64 base[N], u64 exp) const {
        if (exp == 0) { copy(r, one); return; }
        int top = 63 - __builtin_clzll(exp);
        u64 res[N];
        copy(res, base);
        for (int b = top - 1; b >= 0; --b) {
            sqr(res, res);
            if ((exp >> b) & 1ULL) mul(res, res, base);
        }
        copy(r, res);
    }

    // Check gcd(val, mod). Note gcd(val*R mod n, n) == gcd(val, n).
    // Returns 0 if gcd==1, 1 if nontrivial factor written to out, -1 if gcd==n.
    inline int check_gcd(mpz_t out, const u64 val[N], const mpz_t mod, mpz_t tmp, mpz_t g) const {
        limbs_to_mpz(tmp, val);
        mpz_gcd(g, tmp, mod);
        if (mpz_cmp_ui(g, 1) == 0) return 0;
        if (mpz_cmp(g, mod) < 0) { mpz_set(out, g); return 1; }
        return -1;
    }
};

template <int N>
struct Pt {
    u64 X[N];
    u64 Z[N];
};

template <int N>
static inline void xdbl(Pt<N>& R, const Pt<N>& P, const u64 A24[N], const Mont<N>& M) {
    u64 t1[N], t2[N], t3[N], t4[N];
    M.add(t1, P.X, P.Z); M.sqr(t1, t1);
    M.sub(t2, P.X, P.Z); M.sqr(t2, t2);
    M.sub(t3, t1, t2);
    M.mul(R.X, t1, t2);
    M.mul(t4, A24, t3); M.add(t4, t4, t2);
    M.mul(R.Z, t3, t4);
}

template <int N>
static inline void xadd(Pt<N>& R, const Pt<N>& P, const Pt<N>& Q, const Pt<N>& D, const Mont<N>& M) {
    u64 t1[N], t2[N], t3[N], t4[N];
    M.add(t1, P.X, P.Z);
    M.sub(t2, Q.X, Q.Z);
    M.mul(t3, t1, t2);
    M.sub(t1, P.X, P.Z);
    M.add(t2, Q.X, Q.Z);
    M.mul(t4, t1, t2);
    M.add(t1, t3, t4); M.sqr(t1, t1);
    M.sub(t2, t3, t4); M.sqr(t2, t2);
    M.mul(R.X, D.Z, t1);
    M.mul(R.Z, D.X, t2);
}

template <int N>
static inline void mont_ladder(Pt<N>& P, u64 k, const u64 A24[N], const Mont<N>& M) {
    if (k <= 1) return;
    Pt<N> R0 = P, R1, T;
    xdbl(R1, P, A24, M);
    int top = 63 - __builtin_clzll(k);
    for (int bit = top - 1; bit >= 0; --bit) {
        if ((k >> bit) & 1ULL) {
            xadd(T, R0, R1, P, M);
            xdbl(R1, R1, A24, M);
            R0 = T;
        } else {
            xadd(T, R0, R1, P, M);
            xdbl(R0, R0, A24, M);
            R1 = T;
        }
    }
    P = R0;
}

template <int N>
bool brent_rho_t(mpz_t out, const mpz_t mod, int max_steps) {
    Mont<N> M;
    if (!M.init(mod)) return false;
    mpz_t tmp, g; mpz_init(tmp); mpz_init(g);
    bool found = false;
    const u64 c_lim = (max_steps <= 2000) ? 1ULL : 2ULL;
    for (u64 c = 1; c <= c_lim && !found; ++c) {
        u64 x[N], y[N], ys[N], q[N], cm[N], diff[N];
        M.to_mont_ui(y, 2);
        M.to_mont_ui(cm, c);
        M.copy(q, M.one);
        u64 r = 1;
        int steps = 0;
        int gc = 0;
        while (gc == 0 && steps < max_steps) {
            M.copy(x, y);
            for (u64 i = 0; i < r; ++i) { M.sqr(y, y); M.add(y, y, cm); }
            u64 k = 0;
            while (k < r && gc == 0 && steps < max_steps) {
                M.copy(ys, y);
                u64 m = (r - k < 128) ? (r - k) : 128;
                for (u64 i = 0; i < m; ++i) {
                    M.sqr(y, y); M.add(y, y, cm);
                    M.sub(diff, x, y);
                    M.mul(q, q, diff);
                }
                gc = M.check_gcd(out, q, mod, tmp, g);
                k += m;
                steps += int(m);
            }
            r <<= 1;
        }
        if (gc == 1) { found = true; break; }
        if (gc == -1) {
            do {
                M.sqr(ys, ys); M.add(ys, ys, cm);
                M.sub(diff, x, ys);
                gc = M.check_gcd(out, diff, mod, tmp, g);
            } while (gc == 0);
            if (gc == 1) { found = true; break; }
        }
    }
    mpz_clear(tmp); mpz_clear(g);
    return found;
}

template <int N>
bool pollard_pm1_t(mpz_t out, const mpz_t mod, u32 B1, u32 B2, const std::vector<u32>& primes) {
    Mont<N> M;
    if (!M.init(mod)) return false;
    u64 a[N], diff[N];
    M.to_mont_ui(a, 2);
    mpz_t tmp, g; mpz_init(tmp); mpz_init(g);
    bool found = false;
    int cnt = 0;
    size_t idx = 0;
    for (; idx < primes.size(); ++idx) {
        u32 p = primes[idx];
        if (p > B1) break;
        u64 pe = p;
        while (pe * p <= B1) pe *= p;
        M.pow_ui(a, a, pe);
        if ((++cnt & 31) == 0) {
            M.sub(diff, a, M.one);
            int gc = M.check_gcd(out, diff, mod, tmp, g);
            if (gc == 1) { found = true; break; }
            if (gc == -1) { mpz_clear(tmp); mpz_clear(g); return false; }
        }
    }
    if (!found) {
        M.sub(diff, a, M.one);
        int gc = M.check_gcd(out, diff, mod, tmp, g);
        if (gc == 1) found = true;
        else if (gc == -1) { mpz_clear(tmp); mpz_clear(g); return false; }
    }
    // Stage 2: baby-step prime gaps up to B2
    if (!found && B2 > B1 && idx < primes.size()) {
        // Precompute a^2, a^4, ..., a^{2*K} for K=64 (covers gaps up to 128)
        u64 a2[N]; M.sqr(a2, a);
        u64 pows[65][N];
        M.copy(pows[0], M.one);
        M.copy(pows[1], a2);
        for (int k = 2; k <= 64; ++k) M.mul(pows[k], pows[k - 1], a2);

        u64 prev_p = primes[idx];
        if (prev_p > B2) { mpz_clear(tmp); mpz_clear(g); return false; }
        u64 cur[N], prod[N];
        M.pow_ui(cur, a, prev_p);
        M.sub(prod, cur, M.one);
        int scnt = 0;
        for (++idx; idx < primes.size(); ++idx) {
            u32 p = primes[idx];
            if (p > B2) break;
            u32 d = p - (u32)prev_p;
            prev_p = p;
            if ((d & 1) == 0 && (d >> 1) <= 64) {
                M.mul(cur, cur, pows[d >> 1]);
            } else {
                u64 ad[N]; M.pow_ui(ad, a, d);
                M.mul(cur, cur, ad);
            }
            M.sub(diff, cur, M.one);
            M.mul(prod, prod, diff);
            if ((++scnt & 63) == 0) {
                int gc = M.check_gcd(out, prod, mod, tmp, g);
                if (gc == 1) { found = true; break; }
                if (gc == -1) break;
                M.copy(prod, M.one);
            }
        }
        if (!found) {
            int gc = M.check_gcd(out, prod, mod, tmp, g);
            if (gc == 1) found = true;
        }
    }
    mpz_clear(tmp); mpz_clear(g);
    return found;
}

template <int N>
bool ecm_mont_t(mpz_t out, const mpz_t mod, u32 B1, u32 B2, int n_curves, int sigma_offset, const std::vector<u32>& primes) {
    Mont<N> M;
    if (!M.init(mod)) return false;
    mpz_t sig, u, v, num, den, inv, g, tmp;
    mpz_init(sig); mpz_init(u); mpz_init(v);
    mpz_init(num); mpz_init(den); mpz_init(inv); mpz_init(g); mpz_init(tmp);
    bool found = false;

    const u64 base_idx = (sigma_offset < 0) ? 0ULL : u64(sigma_offset);
    for (int ci = 0; ci < n_curves && !found; ++ci) {
        // Suyama parameterization
        mpz_set_ui(sig, 6ULL + (base_idx + u64(ci)) * 17ULL);
        mpz_mul(u, sig, sig); mpz_sub_ui(u, u, 5); mpz_mod(u, u, mod);
        mpz_mul_ui(v, sig, 4); mpz_mod(v, v, mod);
        // X0 = u^3, Z0 = v^3
        mpz_mul(tmp, u, u); mpz_mod(tmp, tmp, mod); mpz_mul(num, tmp, u); mpz_mod(num, num, mod); // u^3
        mpz_mul(tmp, v, v); mpz_mod(tmp, tmp, mod); mpz_mul(den, tmp, v); mpz_mod(den, den, mod); // v^3
        Pt<N> P;
        M.to_mont_mpz(P.X, num);
        M.to_mont_mpz(P.Z, den);
        // A24 = (v-u)^3 * (3u+v) / (16 * u^3 * v) mod n
        mpz_mul_ui(den, num, 16); mpz_mul(den, den, v); mpz_mod(den, den, mod);
        if (!mpz_invert(inv, den, mod)) {
            mpz_gcd(g, den, mod);
            if (mpz_cmp_ui(g, 1) > 0 && mpz_cmp(g, mod) < 0) { mpz_set(out, g); found = true; break; }
            continue;
        }
        mpz_sub(tmp, v, u); if (mpz_sgn(tmp) < 0) mpz_add(tmp, tmp, mod);
        mpz_mul(num, tmp, tmp); mpz_mod(num, num, mod); mpz_mul(num, num, tmp); mpz_mod(num, num, mod);
        mpz_mul_ui(tmp, u, 3); mpz_add(tmp, tmp, v); mpz_mod(tmp, tmp, mod);
        mpz_mul(num, num, tmp); mpz_mod(num, num, mod);
        mpz_mul(num, num, inv); mpz_mod(num, num, mod);
        u64 A24[N];
        M.to_mont_mpz(A24, num);

        // Stage 1
        int cnt = 0;
        for (u32 p : primes) {
            if (p > B1) break;
            u64 pe = p;
            while (pe * p <= B1) pe *= p;
            mont_ladder(P, pe, A24, M);
            if ((++cnt & 63) == 0) {
                int gc = M.check_gcd(out, P.Z, mod, tmp, g);
                if (gc == 1) { found = true; break; }
                if (gc == -1) break;
            }
        }
        if (!found) {
            int gc = M.check_gcd(out, P.Z, mod, tmp, g);
            if (gc == 1) found = true;
            else if (gc == -1) continue;
        }

        // Stage 2 (Montgomery BSGS, D = 210)
        if (!found && B2 > B1) {
            const u32 D = 210;
            Pt<N> P2, cur, prev, nxt;
            xdbl(P2, P, A24, M);
            u64 bX[53][N], bZ[53][N];
            M.copy(bX[0], P.X); M.copy(bZ[0], P.Z);
            xadd(cur, P2, P, P, M);
            M.copy(bX[1], cur.X); M.copy(bZ[1], cur.Z);
            prev = P;
            for (int i = 2; i < 53; ++i) {
                xadd(nxt, cur, P2, prev, M);
                M.copy(bX[i], nxt.X); M.copy(bZ[i], nxt.Z);
                prev = cur; cur = nxt;
            }
            Pt<N> GP = P;
            mont_ladder(GP, D, A24, M);
            u32 m0 = B1 / D; if (m0 < 1) m0 = 1;

            static constexpr int COP210[24] = {
                0, 5, 6, 8, 9, 11, 14, 15, 18, 20, 21, 23,
                26, 29, 30, 33, 35, 36, 39, 41, 44, 48, 50, 51
            }; // (j >> 1) for odd j <= 105 coprime to 210
            u64 prod[N], t1[N], t2[N];
            M.copy(prod, M.one);
            int gcnt = 0;
            Pt<N> Qprev, Q, Qnxt;
            u32 m_start = m0;
            if (m0 == 1) {
                // Handle m=1 directly so the differential ladder starts at (GP, 2*GP)
                // instead of passing difference Q - Qprev = O to xadd.
                Q = GP;
                if (u64(1) * D <= u64(B2) + D / 2) {
                    for (int k = 0; k < 24; ++k) {
                        int bi = COP210[k];
                        M.mul(t1, Q.X, bZ[bi]);
                        M.mul(t2, Q.Z, bX[bi]);
                        M.sub(t1, t1, t2);
                        M.mul(prod, prod, t1);
                    }
                    ++gcnt;
                }
                Qprev = GP;
                xdbl(Q, GP, A24, M);
                m_start = 2;
            } else {
                Qprev = GP;
                Q = GP;
                if (m0 > 2) mont_ladder(Qprev, m0 - 1, A24, M);
                mont_ladder(Q, m0, A24, M);
            }
            const u64 m_lim = u64(B2) + D / 2;
            for (u64 m = m_start; m * D <= m_lim; ++m) {
                for (int k = 0; k < 24; ++k) {
                    int bi = COP210[k];
                    M.mul(t1, Q.X, bZ[bi]);
                    M.mul(t2, Q.Z, bX[bi]);
                    M.sub(t1, t1, t2);
                    M.mul(prod, prod, t1);
                }
                if ((++gcnt & 15) == 0) {
                    int gc = M.check_gcd(out, prod, mod, tmp, g);
                    if (gc == 1) { found = true; break; }
                    if (gc == -1) break;
                    M.copy(prod, M.one);
                }
                xadd(Qnxt, Q, GP, Qprev, M);
                Qprev = Q; Q = Qnxt;
            }
            if (!found) {
                int gc = M.check_gcd(out, prod, mod, tmp, g);
                if (gc == 1) found = true;
            }
        }
    }
    mpz_clear(sig); mpz_clear(u); mpz_clear(v);
    mpz_clear(num); mpz_clear(den); mpz_clear(inv); mpz_clear(g); mpz_clear(tmp);
    return found;
}

// Dispatchers by limb count (2..6 limbs = 65..384 bits)
inline bool brent_rho_dispatch(mpz_t out, const mpz_t mod, int max_steps) {
    if (mpz_cmp_ui(mod, 1) <= 0 || !mpz_odd_p(mod)) return false;
    size_t bits = mpz_sizeinbase(mod, 2);
    if (bits > 384) return false;
    if (bits <= 128) return brent_rho_t<2>(out, mod, max_steps);
    if (bits <= 192) return brent_rho_t<3>(out, mod, max_steps);
    if (bits <= 256) return brent_rho_t<4>(out, mod, max_steps);
    if (bits <= 320) return brent_rho_t<5>(out, mod, max_steps);
    return brent_rho_t<6>(out, mod, max_steps);
}

inline bool pollard_pm1_dispatch(mpz_t out, const mpz_t mod, u32 B1, u32 B2, const std::vector<u32>& primes) {
    if (mpz_cmp_ui(mod, 1) <= 0 || !mpz_odd_p(mod)) return false;
    size_t bits = mpz_sizeinbase(mod, 2);
    if (bits > 384) return false;
    if (bits <= 128) return pollard_pm1_t<2>(out, mod, B1, B2, primes);
    if (bits <= 192) return pollard_pm1_t<3>(out, mod, B1, B2, primes);
    if (bits <= 256) return pollard_pm1_t<4>(out, mod, B1, B2, primes);
    if (bits <= 320) return pollard_pm1_t<5>(out, mod, B1, B2, primes);
    return pollard_pm1_t<6>(out, mod, B1, B2, primes);
}

inline bool ecm_mont_dispatch(mpz_t out, const mpz_t mod, u32 B1, u32 B2, int n_curves, int sigma_offset, const std::vector<u32>& primes) {
    if (mpz_cmp_ui(mod, 1) <= 0 || !mpz_odd_p(mod)) return false;
    size_t bits = mpz_sizeinbase(mod, 2);
    if (bits > 384) return false;
    if (bits <= 128) return ecm_mont_t<2>(out, mod, B1, B2, n_curves, sigma_offset, primes);
    if (bits <= 192) return ecm_mont_t<3>(out, mod, B1, B2, n_curves, sigma_offset, primes);
    if (bits <= 256) return ecm_mont_t<4>(out, mod, B1, B2, n_curves, sigma_offset, primes);
    if (bits <= 320) return ecm_mont_t<5>(out, mod, B1, B2, n_curves, sigma_offset, primes);
    return ecm_mont_t<6>(out, mod, B1, B2, n_curves, sigma_offset, primes);
}

} // namespace mont_ecm
