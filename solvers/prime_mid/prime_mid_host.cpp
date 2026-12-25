// Host verification & microbenchmark suite for solvers/prime_mid/.
// Verifies all six unbroken prime / G_1 stepping-stone curves:
//   curve125, eccp-131, secp144k1 (GLV-6), p160, bn-160 (GLV-6), p192.
//
// Build & run: make -C solvers/prime_mid test
#include "prime_mid.hpp"
#include "fp64_modmul.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

using namespace prime_mid;

static Fe192 parse_hex192(const char* s) {
    if (s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) s += 2;
    Fe192 r = fe_zero();
    for (; *s; ++s) {
        uint64_t nib = 0;
        if (*s >= '0' && *s <= '9') nib = static_cast<uint64_t>(*s - '0');
        else if (*s >= 'a' && *s <= 'f') nib = static_cast<uint64_t>(*s - 'a' + 10);
        else if (*s >= 'A' && *s <= 'F') nib = static_cast<uint64_t>(*s - 'A' + 10);
        else continue;
        r.v[2] = (r.v[2] << 4) | (r.v[1] >> 60);
        r.v[1] = (r.v[1] << 4) | (r.v[0] >> 60);
        r.v[0] = (r.v[0] << 4) | nib;
    }
    return r;
}

static Fe192 rand_fe(std::mt19937_64& rng, const Fe192& mod) {
    for (;;) {
        Fe192 r = {{rng(), rng(), rng()}};
        // Mask top limb to mod bit length
        uint64_t m2 = mod.v[2];
        if (m2 == 0ULL) {
            r.v[2] = 0ULL;
            if (mod.v[1] != 0ULL) r.v[1] &= (1ULL << (64 - __builtin_clzll(mod.v[1]))) - 1ULL;
        } else {
            int bits = 64 - __builtin_clzll(m2);
            r.v[2] &= (bits == 64) ? ~0ULL : ((1ULL << bits) - 1ULL);
        }
        if (!fe_is_zero(r) && fe_cmp(r, mod) < 0) return r;
    }
}

static bool test_curve(CurveSpec c, std::mt19937_64& rng) {
    init_mont_constants(c);
    // 1. Verify field add/sub/mul/inv + specialized reduction vs generic 384->192
    for (int i = 0; i < 1000; ++i) {
        Fe192 a = rand_fe(rng, c.p);
        Fe192 b = rand_fe(rng, c.p);
        Fe192 s = fe_add(a, b, c.p);
        if (!fe_eq(fe_sub(s, b, c.p), a)) {
            fprintf(stderr, "[FAIL] %s add/sub mismatch\n", c.name);
            return false;
        }
        Fe192 prod = fe_mul(a, b, c);
        uint64_t t[6];
        mul3x3(a, b, t);
        Fe192 ref = reduce_384(t, c.p);
        if (!fe_eq(prod, ref)) {
            fprintf(stderr, "[FAIL] %s fast mul != reduce_384\n", c.name);
            return false;
        }
        if (i < 64) {
            Fe192 inv = fe_inv(a, c);
            if (!fe_eq(fe_mul(a, inv, c), fe_one())) {
                fprintf(stderr, "[FAIL] %s inv check failed\n", c.name);
                return false;
            }
        }
    }

    // 2. Verify batch inversion parity
    constexpr int NB = 16;
    Fe192 inp[NB], bout[NB];
    for (int i = 0; i < NB; ++i) inp[i] = rand_fe(rng, c.p);
    fe_batch_inv(inp, bout, NB, c);
    for (int i = 0; i < NB; ++i) {
        if (!fe_eq(fe_mul(inp[i], bout[i], c), fe_one())) {
            fprintf(stderr, "[FAIL] %s batch_inv mismatch at %d\n", c.name, i);
            return false;
        }
    }

    // 3. Verify curve membership & prime order n*G == O
    EcPt G = {c.gx, c.gy, false};
    if (!ec_on_curve(G, c)) {
        fprintf(stderr, "[FAIL] %s G not on curve\n", c.name);
        return false;
    }
    if (!ec_mul(G, c.n, c.n_hi, c).inf) {
        fprintf(stderr, "[FAIL] %s n*G != O\n", c.name);
        return false;
    }

    // 4. Verify 6-fold GLV endomorphism, lam2 == lam^2 mod n, & orbit invariance (if present)
    if (c.has_glv6) {
        uint64_t lt[6];
        mul3x3(c.lam, c.lam, lt);
        Fe192 exp_lam2 = reduce_384(lt, c.n);
        if (fe_is_zero(c.lam2) || !fe_eq(c.lam2, exp_lam2)) {
            fprintf(stderr, "[FAIL] %s c.lam2 != lam^2 mod n\n", c.name);
            return false;
        }
        mul3x3(c.lam, c.lam2, lt);
        if (!fe_eq(reduce_384(lt, c.n), fe_one())) {
            fprintf(stderr, "[FAIL] %s lam * lam2 != 1 mod n\n", c.name);
            return false;
        }
        EcPt phiG = {fe_mul(c.gx, c.beta, c), c.gy, false};
        EcPt lamG = ec_mul(G, c.lam, 0ULL, c);
        if (lamG.inf || !fe_eq(phiG.x, lamG.x) || !fe_eq(phiG.y, lamG.y)) {
            fprintf(stderr, "[FAIL] %s phi(G) != lam*G\n", c.name);
            return false;
        }
        EcPt phi2G = {fe_mul(c.gx, c.beta2, c), c.gy, false};
        EcPt lam2G = ec_mul(G, c.lam2, 0ULL, c);
        if (lam2G.inf || !fe_eq(phi2G.x, lam2G.x) || !fe_eq(phi2G.y, lam2G.y)) {
            fprintf(stderr, "[FAIL] %s phi^2(G) != lam2*G\n", c.name);
            return false;
        }
        // All 6 conjugates share identical canonical x
        EcPt pts[6] = {
            G, {G.x, fe_neg(G.y, c.p), false},
            phiG, {phiG.x, fe_neg(phiG.y, c.p), false},
            phi2G, {phi2G.x, fe_neg(phi2G.y, c.p), false},
        };
        int s0 = 0, g0 = 0;
        Fe192 cx0 = canon_orbit(pts[0], s0, g0, c);
        for (int j = 1; j < 6; ++j) {
            int sj = 0, gj = 0;
            Fe192 cxj = canon_orbit(pts[j], sj, gj, c);
            if (!fe_eq(cx0, cxj)) {
                fprintf(stderr, "[FAIL] %s GLV-6 canon mismatch at %d\n", c.name, j);
                return false;
            }
        }
    }

    // 4b. Verify bit-exact equivalence between ec_mul_jac and affine ec_mul_affine
    {
        Fe192 nm1 = c.n;
        sub_raw(nm1, fe_one(), nm1);
        std::vector<std::pair<Fe192, uint64_t>> scalars = {
            {fe_zero(), 0ULL}, {fe_one(), 0ULL}, {{{2ULL, 0ULL, 0ULL}}, 0ULL},
            {nm1, c.n_hi}, {c.n, c.n_hi},
        };
        for (int i = 0; i < 12; ++i) scalars.push_back({rand_fe(rng, c.n), c.n_hi ? (rng() & 1ULL) : 0ULL});
        for (const auto& sc : scalars) {
            EcPt r_aff = ec_mul_affine(G, sc.first, sc.second, c);
            EcPt r_jac = ec_mul_jac(G, sc.first, sc.second, c);
            if (r_aff.inf != r_jac.inf ||
                (!r_aff.inf && (!fe_eq(r_aff.x, r_jac.x) || !fe_eq(r_aff.y, r_jac.y)))) {
                fprintf(stderr, "[FAIL] %s ec_mul_jac != ec_mul_affine\n", c.name);
                return false;
            }
        }
    }

    // 5. Microbench mul throughput (100k muls) & ec_mul_affine vs ec_mul_jac throughput
    Fe192 x = rand_fe(rng, c.p);
    Fe192 y = rand_fe(rng, c.p);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 100000; ++i) x = fe_mul(x, y, c);
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    volatile uint64_t sink = x.v[0];
    (void)sink;

    constexpr int NMUL_BENCH = 20;
    std::vector<Fe192> bks(NMUL_BENCH);
    for (int i = 0; i < NMUL_BENCH; ++i) bks[i] = rand_fe(rng, c.n);
    auto ba0 = std::chrono::steady_clock::now();
    EcPt acc_a = G;
    for (int i = 0; i < NMUL_BENCH; ++i) {
        acc_a = ec_mul_affine(G, bks[i], c.n_hi, c);
        bks[i].v[0] ^= (acc_a.x.v[0] & 1ULL);
    }
    auto ba1 = std::chrono::steady_clock::now();
    double ms_aff = std::chrono::duration<double, std::milli>(ba1 - ba0).count();
    for (int i = 0; i < NMUL_BENCH; ++i) bks[i] = rand_fe(rng, c.n);
    auto bj0 = std::chrono::steady_clock::now();
    EcPt acc_j = G;
    for (int i = 0; i < NMUL_BENCH; ++i) {
        acc_j = ec_mul_jac(G, bks[i], c.n_hi, c);
        bks[i].v[0] ^= (acc_j.x.v[0] & 1ULL);
    }
    auto bj1 = std::chrono::steady_clock::now();
    double ms_jac = std::chrono::duration<double, std::milli>(bj1 - bj0).count();
    volatile uint64_t sink_pt = acc_a.x.v[0] ^ acc_j.x.v[0];
    (void)sink_pt;

    printf("[PASS] %-10s mode=%d glv6=%d 100k-mul=%.2fms | %dx ec_mul: aff=%.2fms jac=%.2fms (%.1fx)\n",
           c.name, static_cast<int>(c.mode), c.has_glv6 ? 1 : 0, ms,
           NMUL_BENCH, ms_aff, ms_jac, ms_aff / (ms_jac > 1e-6 ? ms_jac : 1e-6));
    return true;
}

int main() {
    std::vector<CurveSpec> curves = {
        {
            "curve125", RED_CRANDALL125,
            parse_hex192("0x1ffffffffffffffffffffffffffffff7"),
            parse_hex192("0x15555555555555555555555341571e0f"),
            parse_hex192("0x0f684bda12f684bda1308f79f3c0fd9b"),
            parse_hex192("0x07fffffffffffffff86372349fbba0eb"), 0ULL, 4ULL,
            parse_hex192("0x15555555555555555555555555562a79"),
            parse_hex192("0x0b976324a6df18ef4c6bca2f90249a7e"),
            false, fe_zero(), fe_zero(), fe_zero(), fe_zero(), 0ULL, fe_zero(),
        },
        {
            "eccp131", RED_MONT192,
            parse_hex192("0x048e1d43f293469e33194c43186b3abc0b"),
            parse_hex192("0x041cb121ce2b31f608a76fc8f23d73cb66"),
            parse_hex192("0x02f74f717e8dec90991e5ea9b2ff03da58"),
            parse_hex192("0x048e1d43f293469e317f7ed728f6b8e6f1"), 0ULL, 1ULL,
            parse_hex192("0x03df84a96b5688ef574fa91a32e197198a"),
            parse_hex192("0x014721161917a44fb7b4626f36f0942e71"),
            false, fe_zero(), fe_zero(), fe_zero(), fe_zero(), 0ULL, fe_zero(),
        },
        {
            "secp144k1", RED_CRANDALL144,
            parse_hex192("0xfffffffffffffffffffffffffffffffff8b3"),
            fe_zero(), parse_hex192("0x7"),
            parse_hex192("0xfffffffffffffffffe75f6f0f0c72fe841d1"), 0ULL, 1ULL,
            parse_hex192("0xb33f4f69a88768a79d3f029c3928d61ff18d"),
            parse_hex192("0x29c5fdf724157d6b1bcca8a783ff6d7676c3"),
            true,
            parse_hex192("0xeac5b724a55094d6438108d9bc8820023805"), fe_zero(),
            parse_hex192("0xc5f07229f41b7e4495807fbb167fb020f819"), fe_zero(),
            0ULL, fe_zero(),
        },
        {
            "p160", RED_SOLINAS160,
            parse_hex192("0xffffffffffffffffffffffffffffffff7fffffff"),
            parse_hex192("0xffffffffffffffffffffffffffffffff7ffffffc"),
            parse_hex192("0x1c97befc54bd7a8b65acf89f81d4d4adc565fa45"),
            // n = 0x01_00000000000000000001f4c8f927aed3ca752257 (161b)
            parse_hex192("0x00000000000000000001f4c8f927aed3ca752257"), 0ULL, 1ULL,
            parse_hex192("0x4a96b5688ef573284664698968c38bb913cbfc82"),
            parse_hex192("0x23a628553168947d59dcc912042351377ac5fb32"),
            false, fe_zero(), fe_zero(), fe_zero(), fe_zero(), 0ULL, fe_zero(),
        },
        {
            "bn160", RED_MONT192,
            parse_hex192("0xffffffda48afd02cccf4fe550dc1ddf3f4046e43"),
            fe_zero(), parse_hex192("0x3"),
            parse_hex192("0xffffffda48afd02cccf3fe550dd4bad595810cdd"), 0ULL, 1ULL,
            parse_hex192("0x1"), parse_hex192("0x2"),
            true,
            parse_hex192("0x13988e11dedda31a637591d8c8ec840"), fe_zero(),
            parse_hex192("0x27311c23bd8b4634ca743f9da0e9839"), fe_zero(),
            0ULL, fe_zero(),
        },
        {
            "p192", RED_SOLINAS192,
            parse_hex192("0xfffffffffffffffffffffffffffffffeffffffffffffffff"),
            parse_hex192("0xfffffffffffffffffffffffffffffffefffffffffffffffc"),
            parse_hex192("0x64210519e59c80e70fa7e9ab72243049feb8deecc146b9b1"),
            parse_hex192("0xffffffffffffffffffffffff99def836146bc9b1b4d22831"), 0ULL, 1ULL,
            parse_hex192("0x188da80eb03090f67cbf20eb43a18800f4ff0afd82ff1012"),
            parse_hex192("0x07192b95ffc8da78631011ed6b24cdd573f977a11e794811"),
            false, fe_zero(), fe_zero(), fe_zero(), fe_zero(), 0ULL, fe_zero(),
        },
    };
    // Exact p160 161-bit order n: limb 2 gets bit 32 set (0x01 << 160)
    curves[3].n.v[2] = (1ULL << 32);

    std::mt19937_64 rng(0x131144160192ULL);
    for (const auto& c : curves) {
        if (!test_curve(c, rng)) return 1;
    }
    // Verify N x 22-bit IEEE-754 FP64 exact-mantissa CIOS Montgomery backend on all 6 curves
    auto verify_fp64 = [&](const CurveSpec& c, auto n_tag) -> bool {
        constexpr int N = decltype(n_tag)::value;
        MontFP64CtxN<N> fctx = make_fp64_mont_ctx_n<N>(c.p.v[0], c.p.v[1], c.p.v[2]);
        // Compute R = 2^(22*N) mod p using exact integer reduce_384 (handles 22*N in 132..198)
        uint64_t r_raw[6] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
        constexpr int rbit = 22 * N;
        r_raw[rbit >> 6] = 1ULL << (rbit & 63);
        Fe192 r_mod = reduce_384(r_raw, c.p);
        uint64_t sq6[6];
        mul3x3(r_mod, r_mod, sq6);
        Fe192 r_sq = reduce_384(sq6, c.p);
        FeFP64N<N> r2_fp = to_fp64_limbs_n<N>(r_sq.v[0], r_sq.v[1], r_sq.v[2]);
        FeFP64N<N> one_fp = to_fp64_limbs_n<N>(1ULL, 0ULL, 0ULL);
        for (int i = 0; i < 10002; ++i) {
            Fe192 a = (i == 10000) ? fe_zero() : (i == 10001) ? fe_sub(c.p, fe_one(), c.p) : rand_fe(rng, c.p);
            Fe192 b = (i == 10000) ? rand_fe(rng, c.p) : (i == 10001) ? fe_sub(c.p, fe_one(), c.p) : rand_fe(rng, c.p);
            uint64_t prod6[6];
            mul3x3(a, b, prod6);
            Fe192 exp_p = reduce_384(prod6, c.p);
            FeFP64N<N> am = fp64_mont_mul_n<N>(to_fp64_limbs_n<N>(a.v[0], a.v[1], a.v[2]), r2_fp, fctx);
            FeFP64N<N> bm = fp64_mont_mul_n<N>(to_fp64_limbs_n<N>(b.v[0], b.v[1], b.v[2]), r2_fp, fctx);
            FeFP64N<N> cm = fp64_mont_mul_n<N>(am, bm, fctx);
            FeFP64N<N> got_fp = fp64_mont_mul_n<N>(cm, one_fp, fctx);
            uint64_t g0, g1, g2;
            from_fp64_limbs_n<N>(got_fp, g0, g1, g2);
            if (g0 != exp_p.v[0] || g1 != exp_p.v[1] || g2 != exp_p.v[2]) {
                fprintf(stderr, "[FAIL] %s fp64_%dx22b mismatch at i=%d\n", c.name, N, i);
                return false;
            }
        }
        printf("[PASS] %-10s fp64_%dx22b exact-mantissa CIOS: 10002/10002 bit-exact (incl. 0, p-1)\n", c.name, N);
        return true;
    };
    if (!verify_fp64(curves[0], std::integral_constant<int, 6>{}) ||
        !verify_fp64(curves[1], std::integral_constant<int, 6>{}) ||
        !verify_fp64(curves[2], std::integral_constant<int, 7>{}) ||
        !verify_fp64(curves[3], std::integral_constant<int, 8>{}) ||
        !verify_fp64(curves[4], std::integral_constant<int, 8>{}) ||
        !verify_fp64(curves[5], std::integral_constant<int, 9>{})) {
        return 1;
    }
    return 0;
}
