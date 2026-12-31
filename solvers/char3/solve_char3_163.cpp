#include "descent_163.hpp"

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace char3;

static std::string bytes_to_hex(const std::vector<uint8_t>& b) {
    static constexpr char HEX[] = "0123456789abcdef";
    std::string s;
    s.reserve(b.size() * 2);
    for (uint8_t v : b) {
        s.push_back(HEX[v >> 4]);
        s.push_back(HEX[v & 0xf]);
    }
    return s;
}

static bool parse_int_arg(const char* s, int min_v, int max_v, int& out) {
    if (!s || !*s) return false;
    char* end = nullptr;
    errno = 0;
    long v = std::strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v < min_v || v > max_v) return false;
    out = static_cast<int>(v);
    return true;
}

static bool load_glog(
    const std::string& glog_path, const std::string& expected_fp, const U320& n, U320& out) {
    std::ifstream gin(glog_path);
    if (!gin) return false;
    std::string hex, fp, extra;
    if (!(gin >> hex >> fp) || (gin >> extra)) return false;
    if (fp != expected_fp) return false;
    U320 v(0);
    if (!U320::try_from_hex(hex, v)) return false;
    if (v.is_zero() || v >= n) return false;
    out = v;
    return true;
}

static bool save_glog(
    const std::string& glog_path, const U320& log_g, const std::string& fp, const U320& n) {
    if (log_g.is_zero() || log_g >= n) return false;
    std::string tmp_path = make_unique_tmp_path(glog_path);
    {
        std::ofstream gout(tmp_path, std::ios::trunc);
        if (!gout) return false;
        gout << log_g.to_hex() << " " << fp << "\n";
        gout.flush();
        gout.close();
        if (!gout) {
            std::remove(tmp_path.c_str());
            return false;
        }
    }
    if (std::rename(tmp_path.c_str(), glog_path.c_str()) != 0) {
        std::remove(tmp_path.c_str());
        return false;
    }
    return true;
}

static void print_usage(const char* prog) {
    std::fprintf(stderr, "Usage:\n");
    std::fprintf(stderr, "  %s --fb fb_char3_163.bin --self-test [--threads N]\n", prog);
    std::fprintf(stderr, "  %s --fb fb_char3_163.bin --serve [--threads N]\n", prog);
    std::fprintf(stderr, "  %s --fb fb_char3_163.bin --qx <hex> --qy <hex> [--round R --handle H] [--threads N]\n", prog);
}

int main(int argc, char** argv) try {
    std::string fb_path = "fb_char3_163.bin";
    std::string qx_hex, qy_hex;
    std::string sign_handle;
    std::string sign_round;
    bool self_test = false;
    bool serve_mode = false;
    int nthreads = 0;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--fb") {
            if (i + 1 >= argc) { std::fprintf(stderr, "ERROR: --fb requires a path\n"); return 1; }
            fb_path = argv[++i];
        } else if (arg == "--qx") {
            if (i + 1 >= argc) { std::fprintf(stderr, "ERROR: --qx requires a hex value\n"); return 1; }
            qx_hex = argv[++i];
        } else if (arg == "--qy") {
            if (i + 1 >= argc) { std::fprintf(stderr, "ERROR: --qy requires a hex value\n"); return 1; }
            qy_hex = argv[++i];
        } else if (arg == "--threads") {
            if (i + 1 >= argc || !parse_int_arg(argv[i + 1], 0, 256, nthreads)) {
                std::fprintf(stderr, "ERROR: --threads requires an integer in [0, 256]\n");
                return 1;
            }
            ++i;
        } else if (arg == "--handle") {
            if (i + 1 >= argc) { std::fprintf(stderr, "ERROR: --handle requires a value\n"); return 1; }
            sign_handle = argv[++i];
        } else if (arg == "--round") {
            if (i + 1 >= argc) { std::fprintf(stderr, "ERROR: --round requires a value\n"); return 1; }
            sign_round = argv[++i];
        } else if (arg == "--self-test") {
            self_test = true;
        } else if (arg == "--serve") {
            serve_mode = true;
        } else {
            std::fprintf(stderr, "ERROR: Unknown argument '%s'\n", arg.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    if (sign_round.empty() != sign_handle.empty()) {
        std::fprintf(stderr, "ERROR: --round and --handle must either both be provided or both be omitted\n");
        return 1;
    }
    if (!self_test && !serve_mode && (qx_hex.empty() || qy_hex.empty())) {
        print_usage(argv[0]);
        return 1;
    }

    auto t_all = std::chrono::steady_clock::now();
    Char3_163FrobRep rep(/*need_isomorphism=*/true);
    FactorBaseTable163 fb;
    if (!fb.load(fb_path)) {
        std::fprintf(stderr, "ERROR: Failed to load valid char3-163 factor-base table from %s\n", fb_path.c_str());
        std::fprintf(stderr, "Run ./precompute_fb_163 --out %s first.\n", fb_path.c_str());
        return 1;
    }
    if (fb.num_orbits != rep.num_orbits || fb.n_mod != rep.n_mod) {
        std::fprintf(stderr, "ERROR: Factor-base table mismatch (got %u orbits, expected %u)\n",
                     fb.num_orbits, rep.num_orbits);
        return 1;
    }
    const std::string fb_fp = fb.fingerprint_hex();
    std::printf("[INFO] Loaded char3-163 factor-base table (%u orbits) from %s (init %.2fs)\n",
                fb.num_orbits, fb_path.c_str(),
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count());

    Char3_163Descent desc(rep, fb);
    using Curve = Char3Curve<Char3_163Cfg>;
    using F = GF3m<Char3_163Cfg>;
    auto G = Curve::generator();
    U320 n = Curve::n_order();
    U320 q = Curve::q_order();

    std::string glog_path = fb_path + ".glog";
    auto get_or_compute_log_g = [&]() -> U320 {
        U320 log_g(0);
        if (load_glog(glog_path, fb_fp, n, log_g)) {
            std::printf("[INFO] Loaded verified cached log_fb(g) = 0x%s\n", log_g.to_hex().c_str());
            return log_g;
        }
        auto eGG = tate_pairing(G, G);
        Poly12 phi_g = rep.map_pairing_element(eGG);
        std::printf("[STEP 1] Computing and caching log_fb(e(G, G)) -> %s...\n", glog_path.c_str());
        log_g = desc.individual_log(phi_g, nthreads, true);
        CHAR3_REQUIRE(!log_g.is_zero() && log_g < n, "computed log_fb(e(G, G)) is zero or out of range");
        if (!save_glog(glog_path, log_g, fb_fp, n)) {
            std::fprintf(stderr, "[WARN] Failed to write cached %s\n", glog_path.c_str());
        }
        return log_g;
    };

    if (self_test) {
        std::mt19937_64 rng(20261219163ULL);
        U320 d_secret;
        d_secret.w[0] = rng();
        d_secret.w[1] = rng();
        d_secret.w[2] = rng();
        d_secret.w[3] = rng();
        d_secret.w[4] = rng() & 7ULL;
        d_secret = U320::mod_reduce(d_secret, n);
        if (d_secret.is_zero()) d_secret = U320(163163163);

        auto Q = Curve::scalar_mul(d_secret, G);
        std::printf("[TEST] Synthetic offline char3-163 challenge:\n");
        std::printf("  secret d = 0x%s\n", d_secret.to_hex().c_str());
        std::printf("  Q.x      = 0x%s\n", Q.x.to_int().to_hex(Char3_163Cfg::COORD_BYTES).c_str());
        std::printf("  Q.y      = 0x%s\n", Q.y.to_int().to_hex(Char3_163Cfg::COORD_BYTES).c_str());

        U320 log_g = get_or_compute_log_g();
        std::printf("  log_fb(g) = 0x%s\n", log_g.to_hex().c_str());

        auto eQG = tate_pairing(Q, G);
        Poly12 phi_z = rep.map_pairing_element(eQG);
        std::printf("\n[STEP 2] Computing log_fb(e(Q, G))...\n");
        U320 log_z = desc.individual_log(phi_z, nthreads, true);
        std::printf("  log_fb(z) = 0x%s\n", log_z.to_hex().c_str());

        U320 d_rec = U320::mul_mod(log_z, U320::inv_mod_prime(log_g, n), n);
        double total_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
        std::printf("\n[RESULT] Recovered 259-bit d = 0x%s in %.2fs total wall time!\n",
                    d_rec.to_hex().c_str(), total_sec);

        if (d_rec != d_secret || !(Curve::scalar_mul(d_rec, G) == Q)) {
            std::fprintf(stderr, "ERROR: Self-test failed: recovered scalar does not match secret!\n");
            return 1;
        }
        std::printf("[PASS] EXACT MATCH: d_recovered == d_secret AND [d]G == Q!\n");

        std::string msg = "ecdlp.live|v1|char3-163|0|offline-test";
        auto sig = Curve::sign_ecdsa(d_rec, reinterpret_cast<const uint8_t*>(msg.data()), msg.size());
        if (!Curve::verify_ecdsa(Q, reinterpret_cast<const uint8_t*>(msg.data()), msg.size(), sig)) {
            std::fprintf(stderr, "ERROR: ECDSA signature verification failed!\n");
            return 1;
        }
        std::printf("[PASS] ECDSA-SHA256 low-s signature verified (%s)\n", bytes_to_hex(sig).c_str());
        return 0;
    }

    if (serve_mode) {
        U320 log_g = get_or_compute_log_g();
        U320 inv_log_g = U320::inv_mod_prime(log_g, n);
        std::printf("[SERVE] ready (char3-163, protocol: <qx_hex> <qy_hex> [<round> <handle>] | QUIT)\n");
        std::fflush(stdout);
        std::string line;
        while (std::getline(std::cin, line)) {
            std::istringstream iss(line);
            std::string lqx, lqy, lround, lhandle, extra;
            if (!(iss >> lqx)) continue;
            if (lqx == "QUIT" || lqx == "quit") break;
            if (!(iss >> lqy) || (iss >> lround && !(iss >> lhandle)) || (iss >> extra)) {
                std::printf("ERROR invalid request\n");
                std::fflush(stdout);
                continue;
            }
            U320 qxi(0), qyi(0);
            if (!U320::try_from_hex(lqx, qxi) || !U320::try_from_hex(lqy, qyi) || qxi >= q || qyi >= q) {
                std::printf("ERROR invalid coordinates\n");
                std::fflush(stdout);
                continue;
            }
            auto Qs = CurvePoint<Char3_163Cfg>::affine(F::from_int(qxi), F::from_int(qyi));
            if (!Curve::is_on_curve(Qs) || !Curve::scalar_mul(n, Qs).inf) {
                std::printf("ERROR point not in subgroup\n");
                std::fflush(stdout);
                continue;
            }
            try {
                auto t0 = std::chrono::steady_clock::now();
                auto eQG = tate_pairing(Qs, G);
                Poly12 phi_z = rep.map_pairing_element(eQG);
                U320 log_z = desc.individual_log(phi_z, nthreads, false);
                U320 d_rec = U320::mul_mod(log_z, inv_log_g, n);
                double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (!(Curve::scalar_mul(d_rec, G) == Qs)) {
                    std::printf("ERROR verification failed\n");
                    std::fflush(stdout);
                    continue;
                }
                std::string msg, sig_hex;
                if (!lround.empty() && !lhandle.empty()) {
                    msg = "ecdlp.live|v1|char3-163|" + lround + "|" + lhandle;
                    auto sig = Curve::sign_ecdsa(d_rec, reinterpret_cast<const uint8_t*>(msg.data()), msg.size());
                    if (!Curve::verify_ecdsa(Qs, reinterpret_cast<const uint8_t*>(msg.data()), msg.size(), sig)) {
                        std::printf("ERROR signature self-check failed\n");
                        std::fflush(stdout);
                        continue;
                    }
                    sig_hex = bytes_to_hex(sig);
                }
                std::printf("SOLVED 0x%s %.3fs\n", d_rec.to_hex().c_str(), sec);
                if (!sig_hex.empty()) {
                    std::printf("MESSAGE %s\nSIGNATURE %s\n", msg.c_str(), sig_hex.c_str());
                }
                std::fflush(stdout);
            } catch (const std::exception& e) {
                std::printf("ERROR %s\n", e.what());
                std::fflush(stdout);
            }
        }
        return 0;
    }

    U320 qx_int(0), qy_int(0);
    if (!U320::try_from_hex(qx_hex, qx_int) || !U320::try_from_hex(qy_hex, qy_int) ||
        qx_int >= q || qy_int >= q) {
        std::fprintf(stderr, "ERROR: Invalid or out-of-range hex coordinate for --qx / --qy\n");
        return 1;
    }
    auto Q = CurvePoint<Char3_163Cfg>::affine(F::from_int(qx_int), F::from_int(qy_int));
    if (!Curve::is_on_curve(Q) || !Curve::scalar_mul(n, Q).inf) {
        std::fprintf(stderr, "ERROR: Target public key Q is not on curve or not in prime-order subgroup\n");
        return 1;
    }

    U320 log_g = get_or_compute_log_g();

    auto eQG = tate_pairing(Q, G);
    Poly12 phi_z = rep.map_pairing_element(eQG);
    std::printf("[STEP 2] Computing log_fb(e(Q, G))...\n");
    U320 log_z = desc.individual_log(phi_z, nthreads, true);
    U320 d_rec = U320::mul_mod(log_z, U320::inv_mod_prime(log_g, n), n);
    double total_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();

    if (!(Curve::scalar_mul(d_rec, G) == Q)) {
        std::fprintf(stderr, "ERROR: Recovered scalar d failed [d]G == Q verification!\n");
        return 1;
    }
    std::printf("\n[SOLVED] char3-163 private scalar d = 0x%s (%.2fs wall)\n",
                d_rec.to_hex().c_str(), total_sec);

    if (!sign_round.empty() && !sign_handle.empty()) {
        std::string msg = "ecdlp.live|v1|char3-163|" + sign_round + "|" + sign_handle;
        auto sig = Curve::sign_ecdsa(d_rec, reinterpret_cast<const uint8_t*>(msg.data()), msg.size());
        if (!Curve::verify_ecdsa(Q, reinterpret_cast<const uint8_t*>(msg.data()), msg.size(), sig)) {
            std::fprintf(stderr, "ERROR: Generated ECDSA signature failed self-verification!\n");
            return 1;
        }
        std::printf("MESSAGE:   %s\n", msg.c_str());
        std::printf("SIGNATURE: %s\n", bytes_to_hex(sig).c_str());
    }
    return 0;
} catch (const std::exception& ex) {
    std::fprintf(stderr, "ERROR: %s\n", ex.what());
    return 1;
}
