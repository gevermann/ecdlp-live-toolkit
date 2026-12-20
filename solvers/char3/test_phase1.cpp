#include "gf3m.hpp"
#include "pairing3.hpp"

#include <chrono>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

using namespace char3;

static std::vector<uint8_t> hex_to_bytes(const std::string& hex) {
    std::vector<uint8_t> out;
    out.reserve(hex.size() / 2);
    auto nib = [](char c) -> uint8_t {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return 0;
    };
    for (size_t i = 0; i + 1 < hex.size(); i += 2) {
        out.push_back(static_cast<uint8_t>((nib(hex[i]) << 4) | nib(hex[i + 1])));
    }
    return out;
}

template <typename Cfg>
static void run_curve_tests(
    const char* expected_q_x_hex,
    const char* expected_q_y_hex,
    const char* beacon_randomness_hex,
    uint32_t expected_gen_counter) {
    using F = GF3m<Cfg>;
    using F6 = GF3_6m<Cfg>;
    using Curve = Char3Curve<Cfg>;

    std::printf("=== Testing %s (m=%d, h=%llu) ===\n", Cfg::ID, Cfg::M, static_cast<unsigned long long>(Cfg::H));

    // 1. Field arithmetic checks
    F t = F::generator_t();
    F a = t + F::one();
    F b = F::cube(a) - F::two() * t + F::one();
    F a_inv;
    bool inv_ok = F::inv(a, a_inv);
    CHAR3_REQUIRE(inv_ok, "GF3m::inv failed");
    CHAR3_REQUIRE((a * a_inv).is_one(), "a * a_inv != 1");
    CHAR3_REQUIRE((a * b) == (b * a), "GF3m mul not commutative");
    CHAR3_REQUIRE(F::cube(a) == a * a * a, "GF3m cube mismatch");
    CHAR3_REQUIRE(F::frob_pow(a, Cfg::M) == a, "GF3m Frobenius m mismatch");
    F sq = F::sqr(b);
    F rt;
    bool rt_ok = F::sqrt(sq, rt);
    CHAR3_REQUIRE(rt_ok, "GF3m::sqrt failed");
    CHAR3_REQUIRE(rt == b || rt == -b, "GF3m::sqrt value mismatch");
    // Int bijection round-trip
    CHAR3_REQUIRE(F::from_int(b.to_int()) == b, "GF3m int bijection failed");
    std::printf("  [PASS] GF(3^%d) add/mul/cube/inv/sqrt/Frobenius/int-bijection\n", Cfg::M);

    // 2. Generator derivation from NUMS string and curve/subgroup checks
    auto G = Curve::generator();
    CHAR3_REQUIRE(Curve::is_on_curve(G), "generator G not on curve");
    std::string gen_seed = std::string("ecdlp.live|generator|v1|") + Cfg::ID;
    auto [G_h2c, g_ctr] = Curve::hash_to_curve(
        reinterpret_cast<const uint8_t*>(gen_seed.data()), gen_seed.size());
    CHAR3_REQUIRE(g_ctr == expected_gen_counter, "generator counter mismatch");
    CHAR3_REQUIRE(G_h2c == G, "generator hash_to_curve mismatch");
    std::printf("  [PASS] NUMS generator G matches hash_to_curve (counter=%u)\n", g_ctr);

    auto nG = Curve::scalar_mul(Curve::n_order(), G);
    CHAR3_REQUIRE(nG.inf, "[n]G != O");
    auto twoG = Curve::add(G, G);
    CHAR3_REQUIRE(Curve::scalar_mul(U320(2), G) == twoG, "[2]G != G + G");
    std::printf("  [PASS] G on curve and [n]G == O\n");

    // 3. Round 34945012 public key derivation check
    auto rnd_bytes = hex_to_bytes(beacon_randomness_hex);
    std::string prefix = "ecdlp.live:v1:round:34945012:";
    std::vector<uint8_t> h2c_msg(prefix.begin(), prefix.end());
    h2c_msg.insert(h2c_msg.end(), rnd_bytes.begin(), rnd_bytes.end());
    auto [Q_live, q_ctr] = Curve::hash_to_curve(h2c_msg.data(), h2c_msg.size());
    std::string qx_got = Q_live.x.to_int().to_hex(Cfg::COORD_BYTES);
    std::string qy_got = Q_live.y.to_int().to_hex(Cfg::COORD_BYTES);
    CHAR3_REQUIRE(qx_got == expected_q_x_hex, "round Q.x mismatch");
    CHAR3_REQUIRE(qy_got == expected_q_y_hex, "round Q.y mismatch");
    CHAR3_REQUIRE(q_ctr == 0, "round Q counter mismatch");
    std::printf("  [PASS] Round 34945012 Q matches live API verbatim (counter=%u)\n", q_ctr);

    // 4. ECDSA sign + verify round-trip
    U320 d_test = U320::from_hex("123456789abcdef0123456789abcdef");
    auto Q_test = Curve::scalar_mul(d_test, G);
    const std::string msg = "ecdlp.live char3 offline test";
    auto sig = Curve::sign_ecdsa(d_test, reinterpret_cast<const uint8_t*>(msg.data()), msg.size());
    CHAR3_REQUIRE(Curve::verify_ecdsa(Q_test, reinterpret_cast<const uint8_t*>(msg.data()), msg.size(), sig),
                  "ECDSA verify failed on valid signature");
    sig[0] ^= 0x01;
    CHAR3_REQUIRE(!Curve::verify_ecdsa(Q_test, reinterpret_cast<const uint8_t*>(msg.data()), msg.size(), sig),
                  "ECDSA verify accepted corrupted signature");
    std::printf("  [PASS] ECDSA-SHA256 sign & strict low-s verify round-trip\n");

    // 5. GF(3^(6m)) arithmetic & Frobenius check
    F6 u{GF3_3m<Cfg>{{a, b, t}}, GF3_3m<Cfg>{{t, a + b, F::one()}}};
    F6 u_inv;
    bool uinv_ok = F6::inv(u, u_inv);
    CHAR3_REQUIRE(uinv_ok, "GF3_6m::inv failed");
    CHAR3_REQUIRE((u * u_inv).is_one(), "u * u_inv != 1");
    CHAR3_REQUIRE(F6::cube(u) == u * u * u, "GF3_6m cube mismatch");
    CHAR3_REQUIRE(u.frob_m() == F6::frob_pow(u, Cfg::M), "GF3_6m frob_m mismatch");
    std::printf("  [PASS] GF(3^(6*%d)) mul/inv/cube/frob_m\n", Cfg::M);

    // 6. Modified Tate pairing: non-degeneracy, order n, bilinearity
    auto t0 = std::chrono::steady_clock::now();
    F6 eGG = tate_pairing(G, G);
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    CHAR3_REQUIRE(!eGG.is_one(), "tate_pairing(G, G) == 1");
    CHAR3_REQUIRE(F6::pow(eGG, Curve::n_order()).is_one(), "e(G, G)^n != 1");

    U320 s1 = U320::from_hex("9e3779b97f4a7c15f39cc0605cedc834");
    U320 s2 = U320::from_hex("6a09e667bb67ae853c6ef372a54ff53a");
    auto P1 = Curve::scalar_mul(s1, G);
    auto P2 = Curve::scalar_mul(s2, G);
    F6 eP1P2 = tate_pairing(P1, P2);
    U320 s12 = U320::mul_mod(s1, s2, Curve::n_order());
    CHAR3_REQUIRE(eP1P2 == F6::pow(eGG, s12), "pairing bilinearity failed");
    CHAR3_REQUIRE(tate_pairing(P1, G) == F6::pow(eGG, s1), "pairing left-linearity failed");
    CHAR3_REQUIRE(tate_pairing(G, P2) == F6::pow(eGG, s2), "pairing right-linearity failed");
    std::printf("  [PASS] Modified Tate pairing non-degenerate, order n, bilinear (%.2f ms/pairing)\n\n", ms);
}

int main() try {
    // Strict U320 hex parser and O(bit-width) modular reduction checks
    {
        U320 tmp(0);
        CHAR3_REQUIRE(!U320::try_from_hex("", tmp), "empty hex accepted");
        CHAR3_REQUIRE(!U320::try_from_hex("0x", tmp), "bare 0x accepted");
        CHAR3_REQUIRE(!U320::try_from_hex("0x123g45", tmp), "invalid hex char accepted");
        CHAR3_REQUIRE(!U320::try_from_hex(std::string(81, 'f'), tmp), "overflowing >320-bit hex accepted");
        CHAR3_REQUIRE(U320::try_from_hex("0xdeadbeef", tmp) && tmp.w[0] == 0xdeadbeefULL, "valid hex failed");
        U320 big;
        big.w = {~0ULL, ~0ULL, ~0ULL, ~0ULL, ~0ULL};
        U320 n97 = Char3Curve<Char3_97Cfg>::n_order();
        U320 r = U320::mul_mod(big, U320(1), n97);
        CHAR3_REQUIRE(r < n97 && r == U320::mod_reduce(big, n97), "U320::mul_mod large reduction failed");
    }

    const char* rnd_34945012 = "cd2699b6572d689ed3abc7a93e95479da23c9d4de51a3ad272fb80af4b237d56";

    run_curve_tests<Char3_97Cfg>(
        "0273f6cc61ec1f7d57e31acd3f4d98b6b1a7de6b",
        "02ac399528b670ec84817299d5ae7436a35b1777",
        rnd_34945012,
        5);

    run_curve_tests<Char3_163Cfg>(
        "02debd4fd09e0c6156c773d0b315dcc8afc188481d0ba9bcd3a606961d36f506f0",
        "03454ed363dc0069b7ec49f4671506176815c54593d580529a456ff6462e441dae",
        rnd_34945012,
        0);

    // Verify grittygrease's live char3-97 proof #3641 (round 34945012) and subgroup rejection on h=7
    {
        using Cfg = Char3_97Cfg;
        using F = GF3m<Cfg>;
        using Curve = Char3Curve<Cfg>;
        auto Q = CurvePoint<Cfg>::affine(
            F::from_int(U320::from_hex("0273f6cc61ec1f7d57e31acd3f4d98b6b1a7de6b")),
            F::from_int(U320::from_hex("02ac399528b670ec84817299d5ae7436a35b1777")));
        std::string proof_msg = "ecdlp.live|v1|char3-97|34945012|grittygrease";
        auto proof_sig = hex_to_bytes("079e4883606318dfb53ab55ad05a8c12dda0d90d65e1d7291574dca64ba34c8c80de611a8a17");
        bool ok = Curve::verify_ecdsa(
            Q, reinterpret_cast<const uint8_t*>(proof_msg.data()), proof_msg.size(), proof_sig);
        CHAR3_REQUIRE(ok, "live proof #3641 verification failed");

        // Find a nontrivial 7-torsion point T on char3-97 and confirm verify_ecdsa rejects Q + T
        CurvePoint<Cfg> T = CurvePoint<Cfg>::infinity();
        for (uint64_t x_try = 1; x_try < 256 && T.inf; ++x_try) {
            F x = F::from_int(U320(x_try));
            F rhs = F::cube(x) - x + Curve::curve_b();
            F y;
            if (!rhs.is_zero() && F::sqrt(rhs, y)) {
                auto P = CurvePoint<Cfg>::affine(x, y);
                auto cand = Curve::scalar_mul(Curve::n_order(), P);
                if (!cand.inf) T = cand;
            }
        }
        CHAR3_REQUIRE(!T.inf && Curve::is_on_curve(T), "failed to find 7-torsion point on char3-97");
        auto Q_bad = Curve::add(Q, T);
        CHAR3_REQUIRE(Curve::is_on_curve(Q_bad) && !Curve::scalar_mul(Curve::n_order(), Q_bad).inf,
                      "Q_bad should be off prime subgroup");
        CHAR3_REQUIRE(!Curve::verify_ecdsa(
                          Q_bad, reinterpret_cast<const uint8_t*>(proof_msg.data()), proof_msg.size(), proof_sig),
                      "verify_ecdsa failed to reject non-subgroup key");
        std::printf("[PASS] Verified live proof #3641 & rejected 7-torsion key on char3-97\n");
    }

    std::printf("ALL PHASE 1 TESTS PASSED.\n");
    return 0;
} catch (const std::exception& ex) {
    std::fprintf(stderr, "TEST FAILURE: %s\n", ex.what());
    return 1;
}
