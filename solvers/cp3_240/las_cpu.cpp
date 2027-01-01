// Clean-room MIT 2D Conjugation NFS Special-q Lattice Siever (High-Speed CPU Engine).
#include "las_engine.hpp"

#include <iostream>
#include <random>
#include <set>
#include <sstream>

using namespace las;
using namespace las_engine;

namespace {

// ============================================================================
// Built-in Exhaustive Self-Test Suite
// ============================================================================
static int run_self_test() {
    printf("=== las_cpu Self-Test Suite ===\n");
    std::mt19937_64 rng64(1337);

    // 1. Fast arithmetic verification: Barrett mod, Hensel divexact, Mont64 near 2^64-1, Mont128::sqr, 4x invmod/FK
    {
        for (int t = 0; t < 20000; t++) {
            u32 p = (u32)(rng64() % 20000000u) | 1u;
            if (p < 3u) p = 3u;
            u64 inv = (~0ULL) / (u64)p;
            u64 x = (t == 0) ? ~0ULL : ((t == 1) ? 0ULL : rng64());
            if (fast_mod64(x, p, inv) != (u32)(x % p)) {
                fprintf(stderr, "FAIL: fast_mod64 mismatch x=%llu p=%u\n", (unsigned long long)x, p);
                return 1;
            }
            i64 sx = (t == 0) ? INT64_MIN : ((t == 1) ? INT64_MAX : (i64)rng64());
            i64 ref = sx % (i64)p;
            if (ref < 0) ref += (i64)p;
            if (fast_mod_i64(sx, p, inv) != (u32)ref) {
                fprintf(stderr, "FAIL: fast_mod_i64 mismatch sx=%lld p=%u\n", (long long)sx, p);
                return 1;
            }
        }
        // Hensel divexact_u256_odd + strip_pow2_u256
        for (int t = 0; t < 5000; t++) {
            u64 p = (rng64() % 1000000000ULL) | 1ULL;
            if (p < 3ULL) p = 3ULL;
            u64 pinv = inv_mod_2_64(p);
            if (p * pinv != 1ULL) { fprintf(stderr, "FAIL: inv_mod_2_64\n"); return 1; }
            u256 a = {{rng64(), rng64(), rng64(), rng64() & ((1ULL << 50) - 1), 0}};
            u256 prod = mul_u256_u64(a, p);
            u256 q = prod;
            if (!divexact_u256_odd(q, p, pinv) || cmp_u256(q, a) != 0) {
                fprintf(stderr, "FAIL: divexact_u256_odd exact case\n");
                return 1;
            }
            u256 bad = add_u256(prod, u256::from_u64(1ULL + (rng64() % (p - 1ULL))));
            u256 bad_copy = bad;
            if (divexact_u256_odd(bad_copy, p, pinv) || cmp_u256(bad_copy, bad) != 0) {
                fprintf(stderr, "FAIL: divexact_u256_odd non-exact case\n");
                return 1;
            }
        }
        // Mont64 near 2^64-1 (zero 128-bit overflow!) & Mont128::sqr == Mont128::mul
        {
            const u64 huge_mods[3] = {0xffffffffffffffc5ULL, 0xffffffffffffffadULL, 0x800000000000001dULL};
            for (u64 n : huge_mods) {
                Mont64 M(n, true);
                for (int t = 0; t < 500; t++) {
                    u64 a = rng64() % n, b = rng64() % n;
                    u64 got = M.from(M.mul(M.to(a), M.to(b)));
                    u64 ref = (u64)(((u128)a * b) % n);
                    if (got != ref) {
                        fprintf(stderr, "FAIL: Mont64 near 2^64-1 mismatch!\n");
                        return 1;
                    }
                }
            }
            for (int t = 0; t < 500; t++) {
                u128 n = (((u128)(rng64() & ((1ULL << 63) - 1)) | (1ULL << 62)) << 64) | (rng64() | 1ULL);
                Mont128 M(n, true);
                u128 a = (((u128)rng64() << 64) | rng64()) % n;
                u128 am = M.to(a);
                if (M.sqr(am) != M.mul(am, am)) {
                    fprintf(stderr, "FAIL: Mont128::sqr != Mont128::mul!\n");
                    return 1;
                }
            }
        }
        // 4x masked invmod32 & fk_reduce_4x_masked
        {
            u32 ps[4] = {1000003u, 15999989u, 9999991u, 1000033u};
            u32 as[4] = {123456u, 9876543u, 0u, 1000032u};
            u32 out[4];
            invmod32_euclid_4x_masked(as, ps, out);
            for (int k = 0; k < 4; k++) {
                u32 ref = (as[k] == 0) ? 0u : (u32)invmod64(as[k], ps[k]);
                if (out[k] != ref) { fprintf(stderr, "FAIL: invmod32_euclid_4x_masked\n"); return 1; }
            }
            u32 rs[4] = {123456u, 9876543u, 5555555u, 1000032u};
            FKBasis fks[4];
            fk_reduce_4x_masked(ps, rs, 8192u, fks);
            for (int k = 0; k < 4; k++) {
                FKBasis ref = fk_reduce_2d(ps[k], rs[k], 8192u);
                if (fks[k].a != ref.a || fks[k].b != ref.b || fks[k].c != ref.c || fks[k].d != ref.d) {
                    fprintf(stderr, "FAIL: fk_reduce_4x_masked\n");
                    return 1;
                }
            }
        }
        // Verify Mont96 against Mont128 on boundary 96-bit moduli (2^96-1, 2^95+1, 90-bit 3LP) & ecm_suyama_curve_96!
        {
            const u128 m96_mods[3] = {
                (((u128)1 << 96) - 1),
                (((u128)1 << 95) + 1),
                (u128)1000000007ULL * 1000000009ULL * 1000000021ULL
            };
            for (u128 mn : m96_mods) {
                Mont128 M128(mn, true);
                Mont96 M96(u96::from_u128(mn), true);
                u128 a = (mn - 123456789ULL) % mn;
                u128 b = (mn / 3 + 987654321ULL) % mn;
                u128 r128 = M128.from(M128.mul(M128.to(a), M128.to(b)));
                u128 r96  = M96.from(M96.mul(M96.to_u96(u96::from_u128(a)), M96.to_u96(u96::from_u128(b)))).to_u128();
                if (r128 != r96 || M128.sqr(M128.to(a)) != M128.mul(M128.to(a), M128.to(a))) {
                    fprintf(stderr, "FAIL: Mont96/Mont128 parity mismatch!\n");
                    return 1;
                }
            }
            Mont96 M96(u96::from_u128(m96_mods[2]), true);
            u64 g96 = 0;
            for (u64 sig = 6; sig < 30 && g96 == 0; sig++) g96 = ecm_suyama_curve_96(M96, sig, 256u, 3150u);
            if (g96 <= 1ULL || (m96_mods[2] % (u128)g96) != 0) {
                fprintf(stderr, "FAIL: ecm_suyama_curve_96 failed to split 90-bit 3LP!\n");
                return 1;
            }
        }
        printf("[PASS] 1. Fast Barrett, Hensel divexact, Mont64/96/128, ECM96, & 4x invmod/FK verified!\n");
    }

    // 2. Exhaustive Franke-Kleinjung 2D walk exactness check across random (p >= W, r) pairs
    {
        std::mt19937 rng(42);
        const u32 W = 256, halfW = 128, J = 128;
        int checked = 0;
        for (u32 p : sieve_primes_upto(4000)) {
            if (p < W) continue;
            for (int t = 0; t < 3; t++) {
                u32 r = 1 + (rng() % (p - 1));
                FKBasis fk = fk_reduce_2d(p, r, W);
                if (!(fk.a > 0 && fk.a < W && fk.c > 0 && fk.c < W && fk.a + fk.c >= W)) {
                    fprintf(stderr, "FK invariant failed for p=%u r=%u\n", p, r);
                    return 1;
                }
                if ((u64)fk.a * fk.d + (u64)fk.b * fk.c != p) {
                    fprintf(stderr, "FK det != p for p=%u r=%u\n", p, r);
                    return 1;
                }
                std::vector<u64> fk_hits, bf_hits;
                u32 x = halfW, j = 0;
                while (true) {
                    if (x >= fk.c) { x -= fk.c; j += fk.d; }
                    else if (x < W - fk.a) { x += fk.a; j += fk.b; }
                    else { x = (u32)((i32)x + (i32)fk.a - (i32)fk.c); j += fk.b + fk.d; }
                    if (j >= J) break;
                    fk_hits.push_back(((u64)j << 8) | x);
                }
                for (u32 jj = 1; jj < J; jj++) {
                    for (u32 xx = 0; xx < W; xx++) {
                        i64 ii = (i64)xx - (i64)halfW;
                        if ((ii - (i64)r * (i64)jj) % (i64)p == 0) bf_hits.push_back(((u64)jj << 8) | xx);
                    }
                }
                std::sort(fk_hits.begin(), fk_hits.end());
                if (fk_hits != bf_hits) {
                    fprintf(stderr, "FK walk mismatch for p=%u r=%u\n", p, r);
                    return 1;
                }
                checked++;
            }
        }
        printf("[PASS] 2. Franke-Kleinjung 2D walk matched brute-force 100%% across %d (p, r) pairs!\n", checked);
    }

    // 3. Cofactorization 3LP (96-bit = 3 x 32-bit primes) & non-smooth rejection
    {
        u64 p1 = 2147483659ULL, p2 = 2147483693ULL, p3 = 2147483713ULL;
        u128 n3 = (u128)p1 * p2 * p3;
        CofacOut co;
        if (!cofac_split_u128(n3, 1ULL << 32, 96, 16, 315, co, 10000001ULL) || co.count != 3) {
            fprintf(stderr, "FAIL: cofac_split_u128 failed on 96-bit 3LP product (count=%d)\n", co.count);
            return 1;
        }
        std::sort(co.primes, co.primes + co.count);
        if (co.primes[0] != p1 || co.primes[1] != p2 || co.primes[2] != p3) {
            fprintf(stderr, "FAIL: cofac_split_u128 wrong factors\n");
            return 1;
        }
        u64 q1 = 140737488355333ULL, q2 = 140737488355391ULL;
        while (!is_prime64(q1)) q1 += 2;
        while (!is_prime64(q2)) q2 += 2;
        if (cofac_split_u128((u128)q1 * q2, 1ULL << 32, 96, 8, 315, co, 10000001ULL)) {
            fprintf(stderr, "FAIL: cofac_split_u128 falsely accepted 48b*48b composite!\n");
            return 1;
        }
        printf("[PASS] 3. 128-bit P-1 + P+1 + Suyama-ECM + SQUFOF64 split 96-bit 3LP & rejected 48b*48b!\n");
    }

    // 4. Real CP3-240 mini-sieve & exact algebraic verification (probes both cwd and repo root)
    {
        std::string poly_p = "cp3_240.poly";
        if (!std::ifstream(poly_p).good()) poly_p = "solvers/cp3_240/cp3_240.poly";
        std::ifstream chk(poly_p);
        if (chk.good()) {
            PolyPair pp = PolyPair::load(poly_p);
            Config cfg;
            cfg.poly_path = poly_p;
            cfg.sqside = 1;
            cfg.logI = 12;
            cfg.lim[0] = 2000000;
            cfg.lim[1] = 4000000;
            cfg.small_lim = 2048;
            cfg.pow_lim = 4096;
            cfg.lpb[0] = 31; cfg.lpb[1] = 32;
            cfg.mfb[0] = 90; cfg.mfb[1] = 93;
            cfg.lambda[0] = 2.85; cfg.lambda[1] = 2.90;
            cfg.ncurves[0] = 10; cfg.ncurves[1] = 12;
            cfg.galois = GaloisMode::AUTOM3_2G;
            cfg.verify_all = true;

            auto all_p = sieve_primes_upto(4000000);
            SideFB fb[2];
            fb[0] = build_side_fb(pp, 0, cfg.lim[0], cfg.small_lim, cfg.pow_lim, all_p, 4);
            fb[1] = build_side_fb(pp, 1, cfg.lim[1], cfg.small_lim, cfg.pow_lim, all_p, 4);
            SideSmallTD std_td[2] = {build_small_td(fb[0]), build_small_td(fb[1])};

            std::vector<SpecialQ> sqs;
            for (u64 q = 21000001ULL; sqs.size() < 12; q += 2) {
                if (!is_prime64(q)) continue;
                auto rs = filter_galois_roots(find_poly_roots_mod(pp, 1, q), q, cfg.galois);
                for (u64 r : rs) {
                    QBasis qb = reduce_q_lattice(q, r, pp.skew);
                    sqs.push_back({q, r, qb, compute_J_safe(qb, cfg.logI, pp.skew)});
                }
            }
            ThreadWork tw;
            std::memset(tw.surv_map, -1, sizeof(tw.surv_map));
            std::vector<Relation> rels;
            u64 surv = 0, pts = 0;
            for (const auto &sq : sqs) {
                sieve_special_q(pp, fb, std_td, cfg, sq, tw, rels, surv, pts);
            }
            if (rels.empty()) {
                fprintf(stderr, "FAIL: CP3-240 mini-sieve produced 0 relations!\n");
                return 1;
            }
            printf("[PASS] 4. CP3-240 I=12 mini-sieve (%zu sqs, %.1fM pts): %zu/%zu relations 100%% algebraically verified! Example:\n       %s\n",
                   sqs.size(), pts / 1e6, rels.size(), rels.size(), rels[0].to_cado_line().c_str());
        } else {
            fprintf(stderr, "FAIL: cp3_240.poly not found\n");
            return 1;
        }
    }

    // 5. SS-384 320-bit norm + Rolle valley guard + CADO Y/c poly side ordering + autom3.2g {0,q-1} orbit
    {
        PolyPair ss;
        ss.deg[0] = 4; ss.deg[1] = 2; ss.skew = 1.0;
        for (int s = 0; s < 2; s++) for (int k = 0; k <= MAX_DEG; k++) { ss.c[s][k] = i256::zero(); ss.cd[s][k] = 0.0; }
        ss.c[0][0] = i256::from_i64(1); ss.c[0][2] = i256::from_i64(-9); ss.c[0][4] = i256::from_i64(1);
        ss.c[1][0] = PolyPair::parse_i256("-2431987461239874612398746123987461239874612398746123987461");
        ss.c[1][1] = PolyPair::parse_i256("3198746123987461239874612398746123987461239874612398746123");
        ss.c[1][2] = PolyPair::parse_i256("2431987461239874612398746123987461239874612398746123987461");
        for (int s = 0; s < 2; s++) for (int k = 0; k <= ss.deg[s]; k++) ss.cd[s][k] = PolyPair::i256_to_double(ss.c[s][k]);
        u256 ng = eval_homog_abs_u256(ss.c[1], 2, 1234567890LL, 987654321LL);
        if (ng.bit_length() < 245 || ng.bit_length() > 265) {
            fprintf(stderr, "FAIL: SS-384 320-bit norm unexpected bitlen %d\n", ng.bit_length());
            return 1;
        }
        // Verify Rolle valley guard finds all 4 real roots of x^4 - 9x^2 + 1!
        QBasis test_qb{4000, -3000, 3000, 4000};
        PolyValleys pv0 = compute_poly_valleys(ss.cd[0], ss.deg[0], test_qb);
        if (pv0.n_roots != 4 || pv0.n_extrema != 3) {
            fprintf(stderr, "FAIL: SS-384 Rolle valleys expected 4 roots & 3 extrema, got %u & %u\n",
                    pv0.n_roots, pv0.n_extrema);
            return 1;
        }
        // Verify CADO-NFS classic Y0/Y1 (side 0) + c0..c3 (side 1) side assignment + trailing zero trim
        std::istringstream classic_poly("skew: 1.5\nY0: -17\nY1: 1\nc0: 5\nc1: 0\nc2: -3\nc3: 1\nc4: 0\n");
        PolyPair cp = PolyPair::load_stream(classic_poly, "classic_test");
        if (cp.deg[0] != 1 || cp.deg[1] != 3 || cp.c[0][0].mag.w[0] != 17 || !cp.c[0][0].neg || cp.c[1][0].mag.w[0] != 5) {
            fprintf(stderr, "FAIL: classic Y/c poly side ordering mismatch!\n");
            return 1;
        }
        // Verify autom3.2g deduplicates {0, q-1} orbit to {0}!
        std::vector<u64> orb0 = {0ULL, 1000002ULL};
        auto f_orb0 = filter_galois_roots(orb0, 1000003ULL, GaloisMode::AUTOM3_2G);
        if (f_orb0.size() != 1 || f_orb0[0] != 0ULL) {
            fprintf(stderr, "FAIL: autom3.2g did not collapse {0, q-1} orbit to {0}!\n");
            return 1;
        }
        // Verify autom2.2g root filtering
        auto rs = find_poly_roots_mod(ss, 1, 1000003ULL);
        auto frs = filter_galois_roots(rs, 1000003ULL, GaloisMode::AUTOM2_2G);
        if (rs.size() == 2 && frs.size() != 1) {
            fprintf(stderr, "FAIL: autom2.2g root filter expected 1 of 2, got %zu\n", frs.size());
            return 1;
        }
        // Verify autom2-neg (x -> -x, CADO-NFS autom2.2) root filtering (incl. q=2, empty, unsorted)
        // and exact fixed-point duplicate suppression (incl. i==-halfW boundary & q=2, rho=1)
        std::vector<u64> orb_neg = {1000003ULL - 12345ULL, 0ULL, 1000003ULL, 12345ULL};
        auto f_neg = filter_galois_roots(orb_neg, 1000003ULL, GaloisMode::AUTOM2_NEG);
        auto f_neg_empty = filter_galois_roots({}, 1000003ULL, GaloisMode::AUTOM2_NEG);
        auto f_neg_q2 = filter_galois_roots({0ULL, 1ULL, 2ULL}, 2ULL, GaloisMode::AUTOM2_NEG);
        if (f_neg.size() != 3 || !f_neg_empty.empty() || f_neg_q2.size() != 3 ||
            std::find(f_neg.begin(), f_neg.end(), 0ULL) == f_neg.end() ||
            std::find(f_neg.begin(), f_neg.end(), 12345ULL) == f_neg.end() ||
            std::find(f_neg.begin(), f_neg.end(), 1000003ULL) == f_neg.end()) {
            fprintf(stderr, "FAIL: autom2-neg root filter check failed!\n");
            return 1;
        }
        struct FixedCase { u64 q, rho; double skew; };
        const FixedCase fcases[5] = {
            {8000009ULL, 0ULL, 0.3357},
            {5ULL, 0ULL, 10.0},
            {8000009ULL, 8000009ULL, 0.3357},
            {2ULL, 2ULL, 0.3357},
            {2ULL, 1ULL, 0.3357},
        };
        for (const auto &fc : fcases) {
            if (!is_autom2_neg_fixed_sq(fc.q, fc.rho)) {
                fprintf(stderr, "FAIL: is_autom2_neg_fixed_sq missed (%llu, %llu)!\n",
                        (unsigned long long)fc.q, (unsigned long long)fc.rho);
                return 1;
            }
            QBasis qb_fc = reduce_q_lattice(fc.q, fc.rho, fc.skew);
            if (fc.rho == fc.q) {
                i128 det = (i128)qb_fc.a0 * qb_fc.b1 - (i128)qb_fc.a1 * qb_fc.b0;
                if ((det != (i128)fc.q && det != -(i128)fc.q) ||
                    (qb_fc.b0 % (i64)fc.q != 0) || (qb_fc.b1 % (i64)fc.q != 0)) {
                    fprintf(stderr, "FAIL: projective reduce_q_lattice(%llu,%llu) did not satisfy q|b and |det|==q!\n",
                            (unsigned long long)fc.q, (unsigned long long)fc.rho);
                    return 1;
                }
            }
            const u32 hw_fc = 4u, J_fc = 4u;
            std::set<std::pair<i64, i64>> canon_orbs, kept, kept_canon;
            for (u32 j = 1; j < J_fc; j++) {
                for (i32 i = -(i32)hw_fc; i < (i32)hw_fc; i++) {
                    i64 a = i * qb_fc.a0 + (i64)j * qb_fc.a1;
                    i64 b = i * qb_fc.b0 + (i64)j * qb_fc.b1;
                    if (b < 0 || (b == 0 && a < 0)) { a = -a; b = -b; }
                    if (a == 0 && b == 0) continue;
                    u64 aa = (a < 0) ? (u64)(-(a + 1)) + 1ULL : (u64)a;
                    if (gcd64(aa, (u64)b) != 1ULL) continue;
                    canon_orbs.insert({(i64)aa, b});
                    if (a < 0 && autom2_neg_twin_in_box(qb_fc, hw_fc, J_fc, a, b)) continue;
                    if (!kept.insert({a, b}).second || !kept_canon.insert({(i64)aa, b}).second) {
                        fprintf(stderr, "FAIL: autom2-neg emitted duplicate/twin (%lld,%lld) on (%llu,%llu)!\n",
                                (long long)a, (long long)b, (unsigned long long)fc.q, (unsigned long long)fc.rho);
                        return 1;
                    }
                }
            }
            if (kept_canon != canon_orbs) {
                fprintf(stderr, "FAIL: autom2-neg kept %zu != canonical orbits %zu on (%llu,%llu)!\n",
                        kept.size(), canon_orbs.size(), (unsigned long long)fc.q, (unsigned long long)fc.rho);
                return 1;
            }
        }
        // Verify cofac_split_u128 NEVER emits a composite <= lpb_lim even if min_p > cur,
        // and rejects factor 2 when lpb_lim < 2ULL (matching cofac_split_u64)!
        CofacOut co_chk;
        if (cofac_split_u128(4ULL, 1ULL, 90, 8, 315, co_chk, 1ULL)) {
            fprintf(stderr, "FAIL: cofac_split_u128 accepted factor 2 with lpb_lim < 2!\n");
            return 1;
        }
        u64 comp_val = 2053ULL * 2063ULL; // composite < 2^31 and < (10M)^2
        if (!cofac_split_u128(comp_val, 1ULL << 31, 90, 10, 315, co_chk, 10000001ULL) || co_chk.count != 2) {
            fprintf(stderr, "FAIL: cofac_split_u128 failed to split composite < min_p^2!\n");
            return 1;
        }
        // Verify reduce_q_lattice exactness for q > 2^26.5 (e.g. 1e9+7 and ~2^40)
        {
            const u64 big_qs[2] = {1000000007ULL, 1099511627791ULL};
            for (u64 bq : big_qs) {
                u64 rho = bq / 3ULL + 1234567ULL;
                QBasis qb = reduce_q_lattice(bq, rho, 1.0);
                i128 det = (i128)qb.a0 * qb.b1 - (i128)qb.a1 * qb.b0;
                i128 n0 = (i128)qb.a0 * qb.a0 + (i128)qb.b0 * qb.b0;
                i128 n1 = (i128)qb.a1 * qb.a1 + (i128)qb.b1 * qb.b1;
                i128 dot = (i128)qb.a0 * qb.a1 + (i128)qb.b0 * qb.b1;
                i128 c0 = ((i128)qb.a0 - (i128)rho * qb.b0) % (i128)bq;
                i128 c1 = ((i128)qb.a1 - (i128)rho * qb.b1) % (i128)bq;
                if ((det != (i128)bq && det != -(i128)bq) || c0 != 0 || c1 != 0 || n0 > n1 ||
                    (dot < 0 ? -dot : dot) * 2 > n0) {
                    fprintf(stderr, "FAIL: reduce_q_lattice precision check failed for q=%llu\n",
                            (unsigned long long)bq);
                    return 1;
                }
            }
        }
        // Verify transform_small_root_mod rc == 2 (always_bkt) & las_cpu small-prime always_bkt parity!
        {
            QBasis qb_alw{20, 5, 12, 3}; // c0 = 20 - 4*5 = 0, c1 = 12 - 4*3 = 0 mod 5 (det = 60 - 60? Wait: use det = 5)
            // Construct exact determinant-5 lattice: (a0, b0) = (5, 0) + 1*(3, 1)? No: a0=10, b0=5, a1=7, b1=3 => det = 30 - 35 = -5, and for r=4:
            // c0 = 10 - 4*5 = -10 == 0 mod 5; c1 = 7 - 4*3 = -5 == 0 mod 5!
            qb_alw = {10, 5, 7, 3};
            u32 r_lat_dummy = 0;
            if (transform_small_root_mod(5u, 4u, qb_alw, r_lat_dummy) != 2) {
                fprintf(stderr, "FAIL: transform_small_root_mod did not return 2 for c0==0&&c1==0!\n");
                return 1;
            }
            // Synthetic sieve check: side 1 sqside with q=5, side 0 also has root r=4 mod 5 -> small prime 5 MUST go to always_bkt[0]!
            PolyPair syn_pp;
            syn_pp.deg[0] = 2; syn_pp.deg[1] = 2; syn_pp.skew = 1.0;
            for (int s = 0; s < 2; s++) for (int k = 0; k <= MAX_DEG; k++) { syn_pp.c[s][k] = i256::zero(); syn_pp.cd[s][k] = 0.0; }
            // side 0: x^2 + x - 20 (root x=4 mod 5); side 1: x^2 - 4x (root x=4 mod 5)
            syn_pp.c[0][0] = i256::from_i64(-20); syn_pp.c[0][1] = i256::from_i64(1); syn_pp.c[0][2] = i256::from_i64(1);
            syn_pp.c[1][0] = i256::from_i64(0); syn_pp.c[1][1] = i256::from_i64(-4); syn_pp.c[1][2] = i256::from_i64(1);
            for (int s = 0; s < 2; s++) for (int k = 0; k <= 2; k++) syn_pp.cd[s][k] = PolyPair::i256_to_double(syn_pp.c[s][k]);
            SideFB syn_fb[2];
            syn_fb[0].small_fb.push_back({5u, 4u, 2u, {0, 0, 0}});
            syn_fb[1].small_fb.push_back({5u, 4u, 2u, {0, 0, 0}});
            SideSmallTD syn_td[2] = {build_small_td(syn_fb[0]), build_small_td(syn_fb[1])};
            Config syn_cfg;
            syn_cfg.sqside = 1; syn_cfg.logI = 10; syn_cfg.lim[0] = 100; syn_cfg.lim[1] = 100;
            syn_cfg.small_lim = 100; syn_cfg.lpb[0] = 20; syn_cfg.lpb[1] = 20;
            syn_cfg.mfb[0] = 40; syn_cfg.mfb[1] = 40; syn_cfg.lambda[0] = 2.0; syn_cfg.lambda[1] = 2.0;
            syn_cfg.galois = GaloisMode::NONE; syn_cfg.verify_all = true;
            SpecialQ syn_sq{5ULL, 4ULL, qb_alw, 8u};
            ThreadWork syn_tw;
            std::memset(syn_tw.surv_map, -1, sizeof(syn_tw.surv_map));
            std::vector<Relation> syn_rels;
            u64 syn_surv = 0, syn_pts = 0;
            sieve_special_q(syn_pp, syn_fb, syn_td, syn_cfg, syn_sq, syn_tw, syn_rels, syn_surv, syn_pts);
            if (syn_tw.always_bkt[0].size() != 1 || syn_tw.always_bkt[0][0] != 5u) {
                fprintf(stderr, "FAIL: las_cpu sieve_special_q did not place small prime 5 into always_bkt[0]!\n");
                return 1;
            }
        }
        // Verify huge-Cauchy-bound Rolle root finder (H(u) = 1e-20 u^3 + u^2 - 1) & near-2^128 isqrt128!
        const double ill_c[4] = {-1.0, 0.0, 1.0, 1e-20};
        double ill_r[MAX_DEG] = {};
        int n_ill = find_real_roots_1d(ill_c, 3, ill_r);
        bool found_m1 = false, found_p1 = false;
        for (int k = 0; k < n_ill; k++) {
            if (std::fabs(ill_r[k] + 1.0) < 1e-9) found_m1 = true;
            if (std::fabs(ill_r[k] - 1.0) < 1e-9) found_p1 = true;
        }
        if (!found_m1 || !found_p1) {
            fprintf(stderr, "FAIL: find_real_roots_1d missed +/-1 on ill-conditioned cubic (found=%d)!\n", n_ill);
            return 1;
        }
        u128 near_max = ((u128)0xffffffffffffff00ULL) * ((u128)0xffffffffffffff00ULL);
        if (isqrt128(near_max) != 0xffffffffffffff00ULL ||
            isqrt128(near_max - 1) != 0xfffffffffffffeffULL ||
            isqrt128(~(u128)0) != 0xffffffffffffffffULL) {
            fprintf(stderr, "FAIL: isqrt128 boundary verification failed!\n");
            return 1;
        }
        printf("[PASS] 5. SS-384 320-bit norm (%d bits), Rolle valleys, Y/c CADO sides, autom3.2g/autom2-neg, & anti-composite guard verified!\n",
               ng.bit_length());
    }

    // 6. 192-bit (>127b) cofactorizer fallback (for SS-384 I=14..17 degree-2 f1 cofactors)
    {
        // 133-bit 4-prime product: 10000000019 * 10000000033 * 10000000061 * 10000000069 (> 2^132)
        const u64 qs[4] = {10000000019ULL, 10000000033ULL, 10000000061ULL, 10000000069ULL};
        u256 prod = u256::from_u64(qs[0]);
        for (int k = 1; k < 4; ++k) prod = mul_u256_u64(prod, qs[k]);
        CofacOut co192;
        if (prod.bit_length() <= 127 ||
            !cofac_split_u192(prod, 1ULL << 35, 160, 24, 315u, co192, 1000ULL) ||
            co192.count != 4) {
            fprintf(stderr, "FAIL: cofac_split_u192 failed to split %d-bit 4LP composite (count=%d)!\n",
                    prod.bit_length(), co192.count);
            return 1;
        }
        std::sort(co192.primes, co192.primes + co192.count);
        for (int k = 0; k < 4; ++k) {
            if (co192.primes[k] != qs[k]) {
                fprintf(stderr, "FAIL: cofac_split_u192 wrong prime[%d]=%llu!\n", k, (unsigned long long)co192.primes[k]);
                return 1;
            }
        }
        // Verify mp3 dead-zone rejects 133-bit product when min_p > prod^(1/3) (min_p = 2^45 => min_p^3 = 2^135 > prod)
        if (cofac_split_u192(prod, 1ULL << 35, 160, 24, 315u, co192, 1ULL << 45)) {
            fprintf(stderr, "FAIL: cofac_split_u192 did not reject mp3 dead-zone product!\n");
            return 1;
        }
        // Verify ncurves == 0 skips ECM safely (and still rejects a 140-bit prime); check 2^192 - 1 boundary math
        u192 all1(~0ULL, ~0ULL, ~0ULL), g192, q192, r192;
        Mont192 Mmax(all1, true);
        u192 inv_2 = Mmax.inv_mont(Mmax.to(u192(2ULL)), g192);
        if (!(Mmax.from(Mmax.mul(inv_2, Mmax.to(u192(2ULL)))) == 1ULL)) {
            fprintf(stderr, "FAIL: Mont192(2^192-1) inv_mont check failed!\n");
            return 1;
        }
        q192 = divmod_u192(all1, u192(3ULL), r192);
        if (!r192.is_zero() || q192.w[0] != 0x5555555555555555ULL ||
            q192.w[1] != 0x5555555555555555ULL || q192.w[2] != 0x5555555555555555ULL) {
            fprintf(stderr, "FAIL: divmod_u192(2^192-1, 3) mismatch!\n");
            return 1;
        }
        // Reject a 140-bit prime: 2^140 - 27 (also verify ncurves == 0 skips ECM safely on 133-bit composite)
        if (split_composite192(u192::from_u256(prod), 0, 210u) == u192(1ULL)) {
            fprintf(stderr, "FAIL: split_composite192(ncurves=0) returned trivial factor 1!\n");
            return 1;
        }
        u192 pr140(0ULL - 27ULL, ~0ULL, (1ULL << 12) - 1ULL);
        u256 pr140_256 = {{pr140.w[0], pr140.w[1], pr140.w[2], 0ULL, 0ULL}};
        if (!is_prp192_base2(pr140) || cofac_split_u192(pr140_256, 1ULL << 35, 160, 0, 210u, co192, 1000ULL)) {
            fprintf(stderr, "FAIL: cofac_split_u192 did not reject 140-bit prime!\n");
            return 1;
        }
        printf("[PASS] 6. 192-bit (>127b) cofactorizer split %d-bit 4LP, checked mp3/2^192-1, & rejected 140-bit prime!\n",
               prod.bit_length());
    }

    printf("=== ALL SELF-TESTS PASSED ===\n");
    return 0;
}

static void print_usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s --poly FILE --q0 Q0 --q1 Q1 [options]\n"
            "  --self-test           Run exhaustive unit & parity self-tests\n"
            "  --serve               Persistent stdin special-q daemon (ready / SQ ... / DONE)\n"
            "  --poly FILE           CADO-NFS .poly file\n"
            "  --out FILE            Output .rels file (default: stdout)\n"
            "  --sqside 0|1          Special-q side (default: 1)\n"
            "  --q0 N --q1 N         Special-q prime interval [q0, q1)\n"
            "  -I N                  Log2 sieve width (10..17, default: 13)\n"
            "  --lim0 N --lim1 N     Factor base limits (default: 10000000, 16000000)\n"
            "  --small-lim N         Tier-1 direct-sieve cutoff (default: 2048)\n"
            "  --lpb0 N --lpb1 N     Large prime bit bounds (default: 31, 32)\n"
            "  --mfb0 N --mfb1 N     Cofactor max bit bounds (1..191, default: 93, 96)\n"
            "  --lambda0 F --lambda1 F Threshold multipliers (default: 2.85, 2.90)\n"
            "  --ncurves0 N --ncurves1 N ECM curve counts (default: 12, 14)\n"
            "  --galois none|autom3.2g|autom2.2g|autom2-neg  Galois orbit filter (default: autom3.2g; autom2.2g=-1/x, autom2-neg=-x / CADO autom2.2)\n"
            "  -t N                  Worker threads (default: hardware concurrency)\n"
            "  --verify              Verify every emitted relation algebraically\n"
            "  --quiet               Suppress progress summary\n"
            "  --profile             Print phase timing breakdown\n",
            prog);
}

} // namespace


static u64 parse_u64_strict(const std::string &v, const char *name) {
    if (v.empty() || !std::isdigit((unsigned char)v[0])) {
        throw std::runtime_error(std::string("invalid unsigned integer for ") + name + ": " + v);
    }
    size_t pos = 0;
    u64 val = std::stoull(v, &pos, 10);
    if (pos != v.size()) {
        throw std::runtime_error(std::string("trailing characters in ") + name + ": " + v);
    }
    return val;
}

static int parse_int_strict(const std::string &v, const char *name) {
    if (v.empty() || (!std::isdigit((unsigned char)v[0]) && v[0] != '-' && v[0] != '+')) {
        throw std::runtime_error(std::string("invalid integer for ") + name + ": " + v);
    }
    size_t pos = 0;
    int val = std::stoi(v, &pos, 10);
    if (pos != v.size()) {
        throw std::runtime_error(std::string("trailing characters in ") + name + ": " + v);
    }
    return val;
}

static double parse_double_strict(const std::string &v, const char *name) {
    if (v.empty()) {
        throw std::runtime_error(std::string("empty float for ") + name);
    }
    size_t pos = 0;
    double val = std::stod(v, &pos);
    if (pos != v.size()) {
        throw std::runtime_error(std::string("trailing characters in ") + name + ": " + v);
    }
    return val;
}

static int run_serve(const Config &base_cfg, const PolyPair &pp, const SideFB fb[2], const SideSmallTD std_td[2]) {
    ThreadWork tw;
    std::memset(tw.surv_map, -1, sizeof(tw.surv_map));
    if (!base_cfg.quiet) {
        fprintf(stderr, "# las_cpu --serve ready: poly=%s fb0=%zu+%zu fb1=%zu+%zu\n",
                base_cfg.poly_path.c_str(),
                fb[0].small_fb.size(), fb[0].bucket_fb.size(),
                fb[1].small_fb.size(), fb[1].bucket_fb.size());
    }
    std::printf("ready\n");
    std::fflush(stdout);

    std::string line;
    std::vector<Relation> rels;
    while (std::getline(std::cin, line)) {
        std::istringstream iss(line);
        std::vector<std::string> toks;
        std::string tok;
        while (iss >> tok) toks.push_back(tok);
        if (toks.empty() || toks[0][0] == '#') continue;
        if (toks[0] == "PING") {
            std::printf("PONG\n");
            std::fflush(stdout);
            continue;
        }
        if (toks[0] == "QUIT" || toks[0] == "EXIT") {
            break;
        }
        try {
            Config qcfg = base_cfg;
            size_t pos_idx = (toks[0] == "SQ") ? 1 : 0;
            if (pos_idx >= toks.size()) {
                std::printf("ERROR empty SQ query\n");
                std::fflush(stdout);
                continue;
            }
            bool have_side = false, have_q = false, have_rho = false;
            u64 sq_q = 0, sq_rho = 0;

            auto parse_kv = [&](const std::string &k, const std::string &v) {
                if (k == "side" || k == "--sqside" || k == "-sqside") { qcfg.sqside = parse_int_strict(v, "sqside"); have_side = true; }
                else if (k == "q" || k == "--q0" || k == "-q0") { sq_q = parse_u64_strict(v, "q"); have_q = true; }
                else if (k == "rho" || k == "--rho" || k == "-rho") { sq_rho = parse_u64_strict(v, "rho"); have_rho = true; }
                else if (k == "I" || k == "-I" || k == "--logI") { qcfg.logI = parse_int_strict(v, "logI"); }
                else if (k == "lpb0" || k == "--lpb0" || k == "-lpb0") { qcfg.lpb[0] = parse_int_strict(v, "lpb0"); }
                else if (k == "lpb1" || k == "--lpb1" || k == "-lpb1") { qcfg.lpb[1] = parse_int_strict(v, "lpb1"); }
                else if (k == "mfb0" || k == "--mfb0" || k == "-mfb0") { qcfg.mfb[0] = parse_int_strict(v, "mfb0"); }
                else if (k == "mfb1" || k == "--mfb1" || k == "-mfb1") { qcfg.mfb[1] = parse_int_strict(v, "mfb1"); }
                else if (k == "lambda0" || k == "--lambda0" || k == "-lambda0") { qcfg.lambda[0] = parse_double_strict(v, "lambda0"); }
                else if (k == "lambda1" || k == "--lambda1" || k == "-lambda1") { qcfg.lambda[1] = parse_double_strict(v, "lambda1"); }
                else if (k == "ncurves0" || k == "--ncurves0" || k == "-ncurves0") { qcfg.ncurves[0] = parse_int_strict(v, "ncurves0"); }
                else if (k == "ncurves1" || k == "--ncurves1" || k == "-ncurves1") { qcfg.ncurves[1] = parse_int_strict(v, "ncurves1"); }
                else if (k == "exit_early" || k == "--exit-early" || k == "-exit-early") { qcfg.exit_early = (size_t)parse_u64_strict(v, "exit_early"); }
                else if (k == "verify" || k == "--verify") { qcfg.verify_all = (parse_int_strict(v, "verify") != 0); }
                else if (k == "galois" || k == "--galois" || k == "-galois") {
                    if (v == "none") qcfg.galois = GaloisMode::NONE;
                    else if (v == "autom3.2g") qcfg.galois = GaloisMode::AUTOM3_2G;
                    else if (v == "autom2.2g") qcfg.galois = GaloisMode::AUTOM2_2G;
                    else if (v == "autom2-neg") qcfg.galois = GaloisMode::AUTOM2_NEG;
                    else throw std::runtime_error("unknown galois mode");
                } else {
                    throw std::runtime_error("unknown option: " + k);
                }
            };

            std::vector<std::string> pos_args;
            for (size_t ti = pos_idx; ti < toks.size(); ti++) {
                const std::string &t = toks[ti];
                auto eq = t.find('=');
                if (eq != std::string::npos) {
                    parse_kv(t.substr(0, eq), t.substr(eq + 1));
                } else if (t[0] == '-' && (t.size() < 2 || !std::isdigit((unsigned char)t[1]))) {
                    if (t == "--verify") { qcfg.verify_all = true; continue; }
                    if (ti + 1 >= toks.size()) throw std::runtime_error("missing value for " + t);
                    parse_kv(t, toks[++ti]);
                } else {
                    pos_args.push_back(t);
                }
            }
            if (!have_side && pos_args.size() >= 1) { qcfg.sqside = parse_int_strict(pos_args[0], "sqside"); have_side = true; }
            if (!have_q && pos_args.size() >= 2) { sq_q = parse_u64_strict(pos_args[1], "q"); have_q = true; }
            if (!have_rho && pos_args.size() >= 3) {
                if (pos_args[2] != "all" && pos_args[2] != "-1") {
                    sq_rho = parse_u64_strict(pos_args[2], "rho");
                    have_rho = true;
                }
            }
            if (pos_args.size() >= 4) { qcfg.logI = parse_int_strict(pos_args[3], "logI"); }

            if (!have_side || !have_q || (qcfg.sqside != 0 && qcfg.sqside != 1) ||
                sq_q < 2 || sq_q >= (1ULL << 52) ||
                qcfg.logI < 10 || qcfg.logI > 17 ||
                qcfg.lpb[0] < 1 || qcfg.lpb[0] > 63 || qcfg.lpb[1] < 1 || qcfg.lpb[1] > 63 ||
                qcfg.mfb[0] < 1 || qcfg.mfb[0] > 191 || qcfg.mfb[1] < 1 || qcfg.mfb[1] > 191 ||
                !std::isfinite(qcfg.lambda[0]) || qcfg.lambda[0] <= 0.0 || qcfg.lambda[0] > 100.0 ||
                !std::isfinite(qcfg.lambda[1]) || qcfg.lambda[1] <= 0.0 || qcfg.lambda[1] > 100.0 ||
                qcfg.ncurves[0] < 0 || qcfg.ncurves[1] < 0) {
                std::printf("ERROR invalid SQ parameters\n");
                std::fflush(stdout);
                continue;
            }
            if (have_rho && sq_rho > sq_q) {
                std::printf("ERROR rho out of range\n");
                std::fflush(stdout);
                continue;
            }

            std::vector<u64> roots;
            if (have_rho) {
                roots.push_back(sq_rho);
            } else {
                roots = filter_galois_roots(find_poly_roots_mod(pp, qcfg.sqside, sq_q), sq_q, qcfg.galois);
            }

            rels.clear();
            u64 surv = 0, pts = 0;
            for (u64 r : roots) {
                QBasis qb = reduce_q_lattice(sq_q, r, pp.skew);
                SpecialQ sq{sq_q, r, qb, compute_J_safe(qb, qcfg.logI, pp.skew)};
                sieve_special_q(pp, fb, std_td, qcfg, sq, tw, rels, surv, pts);
                if (qcfg.exit_early > 0 && rels.size() >= qcfg.exit_early) break;
            }
            for (const auto &rel : rels) {
                std::string rline = rel.to_cado_line();
                std::fwrite(rline.data(), 1, rline.size(), stdout);
                std::fputc('\n', stdout);
            }
            std::printf("DONE %zu\n", rels.size());
            std::fflush(stdout);
        } catch (const std::exception &e) {
            std::printf("ERROR %s\n", e.what());
            std::fflush(stdout);
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    Config cfg;
    bool serve_mode = false;
    u64 lim_u64[2] = {cfg.lim[0], cfg.lim[1]};
    u64 small_lim_u64 = cfg.small_lim;
    try {
        for (int i = 1; i < argc; i++) {
            std::string a = argv[i];
            auto need = [&](const char *flag) -> std::string {
                if (i + 1 >= argc) { fprintf(stderr, "Missing argument for %s\n", flag); std::exit(1); }
                return argv[++i];
            };
            if (a == "--self-test") cfg.self_test = true;
            else if (a == "--poly" || a == "-poly") cfg.poly_path = need("--poly");
            else if (a == "--out" || a == "-out") cfg.out_path = need("--out");
            else if (a == "--sqside" || a == "-sqside") cfg.sqside = std::stoi(need("--sqside"));
            else if (a == "--q0" || a == "-q0") cfg.q0 = std::stoull(need("--q0"));
            else if (a == "--q1" || a == "-q1") cfg.q1 = std::stoull(need("--q1"));
            else if (a == "-I" || a == "--logI") cfg.logI = std::stoi(need("-I"));
            else if (a == "--lim0" || a == "-lim0") lim_u64[0] = std::stoull(need("--lim0"));
            else if (a == "--lim1" || a == "-lim1") lim_u64[1] = std::stoull(need("--lim1"));
            else if (a == "--small-lim") small_lim_u64 = std::stoull(need("--small-lim"));
            else if (a == "--lpb0" || a == "-lpb0") cfg.lpb[0] = std::stoi(need("--lpb0"));
            else if (a == "--lpb1" || a == "-lpb1") cfg.lpb[1] = std::stoi(need("--lpb1"));
            else if (a == "--mfb0" || a == "-mfb0") cfg.mfb[0] = std::stoi(need("--mfb0"));
            else if (a == "--mfb1" || a == "-mfb1") cfg.mfb[1] = std::stoi(need("--mfb1"));
            else if (a == "--lambda0" || a == "-lambda0") cfg.lambda[0] = std::stod(need("--lambda0"));
            else if (a == "--lambda1" || a == "-lambda1") cfg.lambda[1] = std::stod(need("--lambda1"));
            else if (a == "--ncurves0" || a == "-ncurves0") cfg.ncurves[0] = std::stoi(need("--ncurves0"));
            else if (a == "--ncurves1" || a == "-ncurves1") cfg.ncurves[1] = std::stoi(need("--ncurves1"));
            else if (a == "--galois" || a == "-galois") {
                std::string g = need("--galois");
                if (g == "none") cfg.galois = GaloisMode::NONE;
                else if (g == "autom3.2g") cfg.galois = GaloisMode::AUTOM3_2G;
                else if (g == "autom2.2g") cfg.galois = GaloisMode::AUTOM2_2G;
                else if (g == "autom2-neg") cfg.galois = GaloisMode::AUTOM2_NEG;
                else { fprintf(stderr, "Unknown galois mode: %s\n", g.c_str()); return 1; }
            } else if (a == "-t" || a == "--threads") cfg.threads = std::stoi(need("-t"));
            else if (a == "--verify") cfg.verify_all = true;
            else if (a == "--quiet") cfg.quiet = true;
            else if (a == "--profile") cfg.profile = true;
            else if (a == "--exit-early" || a == "-exit-early") cfg.exit_early = (size_t)std::stoull(need("--exit-early"));
            else if (a == "--serve") serve_mode = true;
            else { print_usage(argv[0]); return 1; }
        }
    } catch (const std::exception &e) {
        fprintf(stderr, "Invalid CLI numeric argument: %s\n", e.what());
        return 1;
    }

    if (cfg.self_test) return run_self_test();
    if (cfg.poly_path.empty() || (!serve_mode && (cfg.q0 < 2 || cfg.q1 <= cfg.q0 || cfg.q1 > (1ULL << 52)))) {
        print_usage(argv[0]);
        return 1;
    }
    if (cfg.logI < 10 || cfg.logI > 17) {
        fprintf(stderr, "Unsupported -I %d (expected 10..17)\n", cfg.logI);
        return 1;
    }
    if (cfg.sqside != 0 && cfg.sqside != 1) {
        fprintf(stderr, "Unsupported --sqside %d (expected 0 or 1)\n", cfg.sqside);
        return 1;
    }
    if (small_lim_u64 < 2ULL || small_lim_u64 > (1ULL << 28)) {
        fprintf(stderr, "Unsupported --small-lim %llu (expected 2..2^28)\n", (unsigned long long)small_lim_u64);
        return 1;
    }
    cfg.small_lim = (u32)small_lim_u64;
    for (int s = 0; s < 2; s++) {
        if (lim_u64[s] < 2ULL || lim_u64[s] > (1ULL << 31)) {
            fprintf(stderr, "Unsupported --lim%d %llu (expected 2..2^31)\n", s, (unsigned long long)lim_u64[s]);
            return 1;
        }
        cfg.lim[s] = (u32)lim_u64[s];
        if (cfg.lpb[s] < 1 || cfg.lpb[s] > 63) {
            fprintf(stderr, "Unsupported --lpb%d %d (expected 1..63)\n", s, cfg.lpb[s]);
            return 1;
        }
        if (cfg.mfb[s] < 1 || cfg.mfb[s] > 191) {
            fprintf(stderr, "Unsupported --mfb%d %d (expected 1..191)\n", s, cfg.mfb[s]);
            return 1;
        }
        if (!std::isfinite(cfg.lambda[s]) || cfg.lambda[s] <= 0.0 || cfg.lambda[s] > 100.0) {
            fprintf(stderr, "Unsupported --lambda%d %g (expected finite in (0, 100])\n", s, cfg.lambda[s]);
            return 1;
        }
        if (cfg.ncurves[s] < 0) {
            fprintf(stderr, "Unsupported --ncurves%d %d (expected >= 0)\n", s, cfg.ncurves[s]);
            return 1;
        }
    }
    if (cfg.threads <= 0) cfg.threads = (int)std::max(1u, std::thread::hardware_concurrency());

    auto t_start = std::chrono::steady_clock::now();
    PolyPair pp = PolyPair::load(cfg.poly_path);

    u32 max_lim = std::max(cfg.lim[0], cfg.lim[1]);
    auto all_primes = sieve_primes_upto(max_lim);
    SideFB fb[2];
    fb[0] = build_side_fb(pp, 0, cfg.lim[0], cfg.small_lim, cfg.pow_lim, all_primes, cfg.threads);
    fb[1] = build_side_fb(pp, 1, cfg.lim[1], cfg.small_lim, cfg.pow_lim, all_primes, cfg.threads);
    SideSmallTD std_td[2] = {build_small_td(fb[0]), build_small_td(fb[1])};
    if (serve_mode) return run_serve(cfg, pp, fb, std_td);
    double t_fb = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

    std::vector<SpecialQ> sqs;
    auto push_sq = [&](u64 q_val) {
        auto rs = filter_galois_roots(find_poly_roots_mod(pp, cfg.sqside, q_val), q_val, cfg.galois);
        for (u64 r : rs) {
            QBasis qb = reduce_q_lattice(q_val, r, pp.skew);
            sqs.push_back({q_val, r, qb, compute_J_safe(qb, cfg.logI, pp.skew)});
        }
    };
    u64 q = (cfg.q0 <= 2) ? 2 : (cfg.q0 | 1ULL);
    if (cfg.q0 == 2) { push_sq(2); q = 3; }
    for (; q < cfg.q1; q += 2) {
        if (!is_prime64(q)) continue;
        push_sq(q);
    }

    // Longest-Processing-Time (LPT) ordering by descending J eliminates heterogeneous P/E-core tail skew!
    std::sort(sqs.begin(), sqs.end(), [](const SpecialQ &a, const SpecialQ &b) {
        return a.J != b.J ? a.J > b.J : (a.q != b.q ? a.q < b.q : a.rho < b.rho);
    });

    if (!cfg.quiet) {
        fprintf(stderr, "# las_cpu: poly=%s I=%d sqside=%d q=[%llu,%llu) sqs=%zu fb0=(%zu sm, %zu bkt, %zu grp, %zu sl) fb1=(%zu sm, %zu bkt, %zu grp, %zu sl) fb=%.2fs threads=%d\n",
                cfg.poly_path.c_str(), cfg.logI, cfg.sqside,
                (unsigned long long)cfg.q0, (unsigned long long)cfg.q1, sqs.size(),
                fb[0].small_fb.size(), fb[0].bucket_fb.size(), fb[0].groups.size(), fb[0].slices.size(),
                fb[1].small_fb.size(), fb[1].bucket_fb.size(), fb[1].groups.size(), fb[1].slices.size(),
                t_fb, cfg.threads);
    }

    auto t_sieve0 = std::chrono::steady_clock::now();
    std::atomic<size_t> next_sq{0};
    std::atomic<u64> tot_surv{0}, tot_pts{0};
    std::vector<std::vector<Relation>> per_thread_rels((size_t)cfg.threads);
    std::vector<PhaseStats> per_thread_stats((size_t)cfg.threads);
    std::vector<std::thread> workers;
    workers.reserve((size_t)cfg.threads);

    for (int tid = 0; tid < cfg.threads; tid++) {
        workers.emplace_back([&, tid]() {
            ThreadWork tw;
            std::memset(tw.surv_map, -1, sizeof(tw.surv_map));
            u64 l_surv = 0, l_pts = 0;
            auto &l_rels = per_thread_rels[(size_t)tid];
            PhaseStats *ps = cfg.profile ? &per_thread_stats[(size_t)tid] : nullptr;
            while (true) {
                size_t idx = next_sq.fetch_add(1);
                if (idx >= sqs.size()) break;
                sieve_special_q(pp, fb, std_td, cfg, sqs[idx], tw, l_rels, l_surv, l_pts, ps);
            }
            tot_surv.fetch_add(l_surv);
            tot_pts.fetch_add(l_pts);
        });
    }
    for (auto &w : workers) w.join();
    double t_sieve = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_sieve0).count();
    if (cfg.profile && !cfg.quiet) {
        PhaseStats tot;
        for (const auto &s : per_thread_stats) tot.add(s);
        double sum = tot.t_transform + tot.t_fill + tot.t_tier1 + tot.t_tier2 + tot.t_scan + tot.t_resieve + tot.t_cofac;
        if (sum <= 0.0) sum = 1.0;
        fprintf(stderr, "# Profile (core-s): transform=%.2f(%.0f%%) fill=%.2f(%.0f%%) tier1=%.2f(%.0f%%) tier2=%.2f(%.0f%%) scan=%.2f(%.0f%%) resieve=%.2f(%.0f%%) cofac=%.2f(%.0f%%)\n",
                tot.t_transform, 100.0*tot.t_transform/sum, tot.t_fill, 100.0*tot.t_fill/sum,
                tot.t_tier1, 100.0*tot.t_tier1/sum, tot.t_tier2, 100.0*tot.t_tier2/sum,
                tot.t_scan, 100.0*tot.t_scan/sum, tot.t_resieve, 100.0*tot.t_resieve/sum,
                tot.t_cofac, 100.0*tot.t_cofac/sum);
    }

    FILE *fout = stdout;
    if (!cfg.out_path.empty()) {
        fout = std::fopen(cfg.out_path.c_str(), "w");
        if (!fout) { fprintf(stderr, "Cannot open output file: %s\n", cfg.out_path.c_str()); return 1; }
    }
    size_t total_rels = 0;
    for (int tid = 0; tid < cfg.threads; tid++) {
        for (const auto &rel : per_thread_rels[(size_t)tid]) {
            std::string line = rel.to_cado_line();
            if (std::fwrite(line.data(), 1, line.size(), fout) != line.size() || std::fputc('\n', fout) == EOF) {
                fprintf(stderr, "Error writing output relations\n");
                if (fout != stdout) std::fclose(fout);
                return 1;
            }
            total_rels++;
        }
    }
    if (std::fflush(fout) != 0 || std::ferror(fout)) {
        fprintf(stderr, "Error flushing output relations\n");
        if (fout != stdout) std::fclose(fout);
        return 1;
    }
    if (fout != stdout && std::fclose(fout) != 0) {
        fprintf(stderr, "Error closing output file: %s\n", cfg.out_path.c_str());
        return 1;
    }

    if (!cfg.quiet) {
        double core_s = t_sieve * cfg.threads;
        fprintf(stderr, "# Done: %zu rels from %zu sqs (%.2f rel/sq, %.1fM pts, surv=%llu) in %.2fs wall (%.2f core-s/rel, %.1fM pts/s)\n",
                total_rels, sqs.size(), sqs.empty() ? 0.0 : (double)total_rels / (double)sqs.size(),
                (double)tot_pts.load() / 1e6, (unsigned long long)tot_surv.load(),
                t_sieve, total_rels ? core_s / (double)total_rels : 0.0,
                t_sieve > 0 ? (double)tot_pts.load() / (1e6 * t_sieve) : 0.0);
    }
    return 0;
}
