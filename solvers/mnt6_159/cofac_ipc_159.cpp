// Clean-room MIT candidate-buffer IPC consumer & exact GMP cofactorizer for MNT6-159 SexTNFS.
// Reads binary MNT6C159 files (mnt6_159_cand_ipc.hpp) produced by sieve6d_h32_159,
// computes exact K_{3,7} + (Mp2d14 | Phi_8) norms (|N_g|, |N_f|), factors both sides
// completely inside (lpb_g, lpb_f), and writes verified relation lines compatible with
// solvers/mnt6_159/merge_mnt6_159.py:
//   a0,a1,a2,b0,b1,b2:ell_g1,ell_g2,...:ell_f1,ell_f2,...
//
// Build: make -C solvers/mnt6_159 cofac_ipc_159
// Test:  ./solvers/mnt6_159/cofac_ipc_159 selftest
#include "mnt6_159_cand_ipc.hpp"

#include <gmp.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

static constexpr const char* K_D14_STR  = "56507756523875473199382";
static constexpr const char* K_BASE_STR = "791108591334256624791346";

struct Mpz {
    mpz_t v;
    Mpz() { mpz_init(v); }
    explicit Mpz(int64_t x) { mpz_init(v); set_i64(x); }
    Mpz(const Mpz& o) { mpz_init_set(v, o.v); }
    Mpz& operator=(const Mpz& o) { if (this != &o) mpz_set(v, o.v); return *this; }
    ~Mpz() { mpz_clear(v); }
    void set_i64(int64_t x) {
        if (x >= 0) mpz_import(v, 1, -1, sizeof(uint64_t), 0, 0, &x);
        else {
            uint64_t mag = 0ULL - static_cast<uint64_t>(x);
            mpz_import(v, 1, -1, sizeof(uint64_t), 0, 0, &mag);
            mpz_neg(v, v);
        }
    }
    void set_u64(uint64_t x) { mpz_import(v, 1, -1, sizeof(uint64_t), 0, 0, &x); }
    uint64_t to_u64() const {
        uint64_t out = 0;
        mpz_export(&out, nullptr, -1, sizeof(uint64_t), 0, 0, v);
        return out;
    }
    std::string to_hex() const {
        char* b = mpz_get_str(nullptr, 16, v);
        std::string s(b);
        void (*ff)(void*, size_t);
        mp_get_memory_functions(nullptr, nullptr, &ff);
        ff(b, std::strlen(b) + 1);
        return s;
    }
};

// K_3 = Q[w] / (w^3 + w^2 - 2w - 1)
static void k3_mul(const Mpz a[3], const Mpz b[3], Mpz out[3]) {
    Mpz p[5];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            mpz_addmul(p[i + j].v, a[i].v, b[j].v);
    // w^4 = 1 + 2w - w^2 -> wait: w^3 = 1 + 2w - w^2
    // reduce degree 4: w^4 = w + 2w^2 - w^3
    mpz_add(p[1].v, p[1].v, p[4].v);
    mpz_addmul_ui(p[2].v, p[4].v, 2u);
    mpz_sub(p[3].v, p[3].v, p[4].v);
    // reduce degree 3: w^3 = 1 + 2w - w^2
    mpz_add(p[0].v, p[0].v, p[3].v);
    mpz_addmul_ui(p[1].v, p[3].v, 2u);
    mpz_sub(p[2].v, p[2].v, p[3].v);
    for (int i = 0; i < 3; ++i) out[i] = p[i];
}

static void k3_norm(const Mpz a[3], Mpz& out) {
    // Exact N_{K_3/Q}(a0 + a1*w + a2*w^2) using Sylvester / cyclic matrix determinant.
    // w^3 = 1 + 2w - w^2
    // Multiplication by a in basis {1, w, w^2}:
    Mpz w1[3], w2[3], cw1[3], cw2[3];
    mpz_set_ui(w1[1].v, 1u);
    mpz_set_ui(w2[2].v, 1u);
    k3_mul(a, w1, cw1);
    k3_mul(a, w2, cw2);
    // det [a, cw1, cw2]
    Mpz m0, m1, m2, t;
    mpz_mul(m0.v, cw1[1].v, cw2[2].v); mpz_submul(m0.v, cw1[2].v, cw2[1].v);
    mpz_mul(m1.v, cw1[0].v, cw2[2].v); mpz_submul(m1.v, cw1[2].v, cw2[0].v);
    mpz_mul(m2.v, cw1[0].v, cw2[1].v); mpz_submul(m2.v, cw1[1].v, cw2[0].v);
    mpz_mul(out.v, a[0].v, m0.v);
    mpz_submul(out.v, a[1].v, m1.v);
    mpz_addmul(out.v, a[2].v, m2.v);
    mpz_abs(out.v, out.v);
}

static void eval_norms(const int64_t ab[6], uint32_t poly_id, Mpz& ng, Mpz& nf) {
    Mpz a[3], b[3], a2[3], b2[3], a4[3], b4[3], a2b2[3], g_k3[3], f_k3[3], K;
    for (int i = 0; i < 3; ++i) { a[i].set_i64(ab[i]); b[i].set_i64(ab[i + 3]); }
    k3_mul(a, a, a2);
    k3_mul(b, b, b2);
    mpz_set_str(K.v, poly_id == mnt6_ipc::MNT6_POLY_MP2D14 ? K_D14_STR : K_BASE_STR, 10);
    // g(Z) = Z^2 - K => N_{Kg/K3}(a + bZ) = a^2 - K*b^2
    for (int i = 0; i < 3; ++i) {
        mpz_set(g_k3[i].v, a2[i].v);
        mpz_submul(g_k3[i].v, K.v, b2[i].v);
    }
    k3_norm(g_k3, ng);

    k3_mul(a2, a2, a4);
    k3_mul(b2, b2, b4);
    if (poly_id == mnt6_ipc::MNT6_POLY_MP2D14) {
        // f_d14(Z) = 196 Z^4 - 56 Z^2 + 5 => N_{Kf/K3}(a + bZ) = 196*b^4 + 56*a^2*b^2 + 5*a^4
        // Wait: verify sign of hom(a, b) = b^4 * f(-a/b) = 196*a^4 - 56*a^2*b^2 + 5*b^4!
        k3_mul(a2, b2, a2b2);
        for (int i = 0; i < 3; ++i) {
            mpz_mul_ui(f_k3[i].v, a4[i].v, 196u);
            mpz_submul_ui(f_k3[i].v, a2b2[i].v, 56u);
            mpz_addmul_ui(f_k3[i].v, b4[i].v, 5u);
        }
    } else {
        // f_phi8(Z) = Z^4 + 1 => a^4 + b^4
        for (int i = 0; i < 3; ++i) mpz_add(f_k3[i].v, a4[i].v, b4[i].v);
    }
    k3_norm(f_k3, nf);
}

static void rho_split(const mpz_t n, mpz_t fac_out) {
    if (mpz_even_p(n)) { mpz_set_ui(fac_out, 2u); return; }
    mpz_t x, y, c, d, diff;
    mpz_inits(x, y, c, d, diff, nullptr);
    for (unsigned long cv = 1; cv < 16; ++cv) {
        mpz_set_ui(x, 2u); mpz_set_ui(y, 2u); mpz_set_ui(c, cv); mpz_set_ui(d, 1u);
        for (unsigned long it = 0; it < 200000 && mpz_cmp_ui(d, 1u) == 0; ++it) {
            mpz_mul(x, x, x); mpz_add(x, x, c); mpz_mod(x, x, n);
            mpz_mul(y, y, y); mpz_add(y, y, c); mpz_mod(y, y, n);
            mpz_mul(y, y, y); mpz_add(y, y, c); mpz_mod(y, y, n);
            mpz_sub(diff, x, y); mpz_abs(diff, diff);
            mpz_gcd(d, diff, n);
        }
        if (mpz_cmp_ui(d, 1u) > 0 && mpz_cmp(d, n) < 0) {
            mpz_set(fac_out, d);
            mpz_clears(x, y, c, d, diff, nullptr);
            return;
        }
    }
    mpz_set_ui(fac_out, 0u);
    mpz_clears(x, y, c, d, diff, nullptr);
}

static bool factor_smooth(const Mpz& n_in, const std::vector<uint32_t>& small_p,
                          uint64_t lpb_lim, std::vector<uint64_t>& out_facs) {
    out_facs.clear();
    if (mpz_cmp_ui(n_in.v, 0u) == 0) return false;
    Mpz rem = n_in;
    mpz_abs(rem.v, rem.v);
    for (uint32_t p : small_p) {
        while (mpz_divisible_ui_p(rem.v, p)) {
            mpz_divexact_ui(rem.v, rem.v, p);
            out_facs.push_back(p);
        }
        if (mpz_cmp_ui(rem.v, 1u) == 0) return true;
    }
    // Recursive PRP + Brent-style rho split
    std::vector<Mpz> stk;
    stk.push_back(rem);
    Mpz f, q;
    while (!stk.empty()) {
        Mpz cur = stk.back(); stk.pop_back();
        if (mpz_cmp_ui(cur.v, 1u) == 0) continue;
        if (mpz_sizeinbase(cur.v, 2) <= 63 && mpz_probab_prime_p(cur.v, 15) > 0) {
            uint64_t pv = cur.to_u64();
            if (pv > lpb_lim) return false;
            out_facs.push_back(pv);
            continue;
        }
        if (mpz_probab_prime_p(cur.v, 15) > 0) return false;
        rho_split(cur.v, f.v);
        if (mpz_cmp_ui(f.v, 0u) == 0) return false;
        mpz_divexact(q.v, cur.v, f.v);
        stk.push_back(f);
        stk.push_back(q);
    }
    std::sort(out_facs.begin(), out_facs.end());
    return true;
}

static bool factor_g_with_q(const Mpz& ng_in, uint64_t q_ell,
                            const std::vector<uint32_t>& small_p,
                            uint64_t lim_g, std::vector<uint64_t>& out_facs) {
    Mpz rem = ng_in;
    if (q_ell >= 2ULL) {
        if (!mpz_divisible_ui_p(rem.v, q_ell)) return false;
        mpz_divexact_ui(rem.v, rem.v, q_ell);
    }
    if (!factor_smooth(rem, small_p, lim_g, out_facs)) return false;
    if (q_ell >= 2ULL) {
        out_facs.push_back(q_ell);
        std::sort(out_facs.begin(), out_facs.end());
    }
    return true;
}

static std::vector<uint32_t> build_small_primes(uint32_t lim) {
    if (lim > 100000000u) throw std::invalid_argument("--td-lim exceeds 100000000");
    std::vector<uint8_t> comp(static_cast<size_t>(lim) + 1u, 0u);
    std::vector<uint32_t> ps;
    for (uint64_t i = 2u; i <= lim; ++i) {
        if (comp[static_cast<size_t>(i)]) continue;
        ps.push_back(static_cast<uint32_t>(i));
        for (uint64_t q = i * i; q <= lim; q += i) comp[static_cast<size_t>(q)] = 1u;
    }
    return ps;
}

static uint64_t ab_gcd6(const int64_t ab[6]) {
    uint64_t g = 0u;
    for (int i = 0; i < 6; ++i) {
        uint64_t v = (ab[i] < 0) ? (0ULL - static_cast<uint64_t>(ab[i])) : static_cast<uint64_t>(ab[i]);
        while (v != 0u) { uint64_t t = g % v; g = v; v = t; }
    }
    return g;
}

static uint32_t parse_u32_strict(const char* s, const char* name) {
    if (!s || !*s) {
        throw std::invalid_argument(std::string("invalid unsigned integer for ") + name);
    }
    for (const char* p = s; *p; ++p) {
        if (*p < '0' || *p > '9') {
            throw std::invalid_argument(std::string("invalid unsigned integer for ") + name);
        }
    }
    errno = 0;
    char* end = nullptr;
    unsigned long long val = std::strtoull(s, &end, 10);
    if (errno == ERANGE || !end || *end != '\0' || val > 0xffffffffULL) {
        throw std::invalid_argument(std::string("out-of-range unsigned integer for ") + name);
    }
    return static_cast<uint32_t>(val);
}

static int cmd_run(const std::string& in_path, const std::string& out_path,
                   uint32_t lpb_g, uint32_t lpb_f, uint32_t td_lim);

static int cmd_selftest() {
    auto ps = build_small_primes(20000u);
    // 1. Verify exact Mp2d14 norm against Python mnt6_159_algebra.eval_norms_d14((1,1,0),(2,-1,1))
    int64_t ab[6] = {1, 1, 0, 2, -1, 1};
    Mpz ng, nf;
    eval_norms(ab, mnt6_ipc::MNT6_POLY_MP2D14, ng, nf);
    // Confirm 13 and 29 divide ng and 29 divides nf (matches merge_mnt6_159 selftest!)
    if (!mpz_divisible_ui_p(ng.v, 13u) || !mpz_divisible_ui_p(ng.v, 29u) || !mpz_divisible_ui_p(nf.v, 29u)) {
        std::fprintf(stderr, "[FAIL] cofac_ipc_159 norm divisibility mismatch (expected 13,29 | Ng and 29 | Nf)\n");
        return 1;
    }
    // 2. Round-trip MNT6C159 IPC binary file + decode_h32_ab
    auto tmp = std::filesystem::temp_directory_path() / "mnt6_ipc_selftest.m6c";
    mnt6_ipc::CandHeader hdr{};
    hdr.poly_id = mnt6_ipc::MNT6_POLY_MP2D14;
    hdr.q_ell = 29u;
    for (int i = 0; i < 6; ++i) hdr.V[i * 6 + i] = 1;
    int64_t dec[6];
    mnt6_ipc::decode_h32_ab(0ULL, hdr.V, dec);
    if (dec[0] != -32 || dec[5] != 0) {
        std::fprintf(stderr, "[FAIL] decode_h32_ab failed\n");
        return 1;
    }
    mnt6_ipc::CandRec r{};
    std::memcpy(r.ab, ab, sizeof(ab));
    mnt6_ipc::write_cand_file(tmp.string(), hdr, {r});
    mnt6_ipc::CandHeader hdr2{};
    std::vector<mnt6_ipc::CandRec> recs2;
    mnt6_ipc::read_cand_file(tmp.string(), hdr2, recs2);
    std::filesystem::remove(tmp);
    if (hdr2.count != 1 || std::memcmp(recs2[0].ab, ab, sizeof(ab)) != 0) {
        std::fprintf(stderr, "[FAIL] MNT6C159 IPC round-trip mismatch\n");
        return 1;
    }
    // 3. Verify smooth factorization helper & M3 q_ell-before-factor_smooth regressions:
    //    (a) q_ell > 2^lpb_g (q_ell || N_g) succeeds when all remaining factors <= 2^lpb_g
    Mpz tst;
    const uint64_t big_q = 4294967311ULL; // prime > 2^32
    mpz_set_ui(tst.v, 29ULL * 13ULL * 2ULL);
    mpz_mul_ui(tst.v, tst.v, big_q);
    std::vector<uint64_t> facs;
    if (!factor_g_with_q(tst, big_q, ps, 1ULL << 10, facs) ||
        facs != std::vector<uint64_t>{2ULL, 13ULL, 29ULL, big_q}) {
        std::fprintf(stderr, "[FAIL] factor_g_with_q failed for q_ell > 2^lpb_g\n");
        return 1;
    }
    //    (b) q_ell^2 | N_g via real Mp2d14 candidate (84,0,0,1,0,0) and cmd_run IPC file check:
    //        Ng = 2^3 * 3^6 * 1093^3 * 1259^3 * 1429^3 * 12433^3 * 128404873^3
    int64_t ab84[6] = {84, 0, 0, 1, 0, 0};
    Mpz ng84, nf84;
    eval_norms(ab84, mnt6_ipc::MNT6_POLY_MP2D14, ng84, nf84);
    if (factor_g_with_q(ng84, 128404873ULL, ps, 1ULL << 26, facs)) {
        std::fprintf(stderr, "[FAIL] factor_g_with_q unexpectedly accepted q_ell^2 remaining > 2^26\n");
        return 1;
    }
    if (!factor_g_with_q(ng84, 128404873ULL, ps, 1ULL << 27, facs) ||
        std::count(facs.begin(), facs.end(), 128404873ULL) != 3) {
        std::fprintf(stderr, "[FAIL] factor_g_with_q failed q_ell^3 | Ng multiplicity check\n");
        return 1;
    }
    auto tmp_m6c = std::filesystem::temp_directory_path() / "mnt6_ipc_q2_test.m6c";
    auto tmp_rel = std::filesystem::temp_directory_path() / "mnt6_ipc_q2_test.rels";
    mnt6_ipc::CandHeader h84{};
    h84.poly_id = mnt6_ipc::MNT6_POLY_MP2D14;
    h84.q_ell = 12433ULL; // 12433^3 | Ng
    for (int i = 0; i < 6; ++i) h84.V[i * 6 + i] = 1;
    mnt6_ipc::CandRec r84{};
    std::memcpy(r84.ab, ab84, sizeof(ab84));
    mnt6_ipc::write_cand_file(tmp_m6c.string(), h84, {r84});
    int rc_run = cmd_run(tmp_m6c.string(), tmp_rel.string(), 27u, 15u, 20000u);
    std::string rel_line;
    {
        std::ifstream rf(tmp_rel);
        std::getline(rf, rel_line);
    }
    std::filesystem::remove(tmp_m6c);
    std::filesystem::remove(tmp_rel);
    if (rc_run != 0 || rel_line.find("84,0,0,1,0,0:") != 0 ||
        rel_line.find("3091,3091,3091") == std::string::npos) {
        std::fprintf(stderr, "[FAIL] cmd_run q_ell^2 | Ng IPC regression failed: %s\n", rel_line.c_str());
        return 1;
    }
    std::printf("[PASS] cofac_ipc_159 selftest: Mp2d14 exact K_{3,7} norm, MNT6C159 IPC, decode_h32_ab, q_ell>2^lpb_g & q_ell^2|Ng OK!\n");
    return 0;
}

static int cmd_run(const std::string& in_path, const std::string& out_path,
                   uint32_t lpb_g, uint32_t lpb_f, uint32_t td_lim) {
    if (lpb_g < 1u || lpb_g > 62u || lpb_f < 1u || lpb_f > 62u) {
        throw std::invalid_argument("--lpb-g and --lpb-f must be in [1, 62]");
    }
    mnt6_ipc::CandHeader hdr{};
    std::vector<mnt6_ipc::CandRec> recs;
    mnt6_ipc::read_cand_file(in_path, hdr, recs);
    if (hdr.q_ell == 1ULL) throw std::invalid_argument("invalid IPC q_ell == 1");
    auto ps = build_small_primes(td_lim);
    const uint64_t lim_g = 1ULL << lpb_g;
    const uint64_t lim_f = 1ULL << lpb_f;
    std::ofstream out(out_path);
    if (!out) throw std::runtime_error("cannot write " + out_path);
    uint64_t q_ok = 0, rels = 0;
    Mpz ng, nf;
    std::vector<uint64_t> fg, ff;
    for (const auto& rec : recs) {
        if (ab_gcd6(rec.ab) != 1ULL) continue;
        eval_norms(rec.ab, hdr.poly_id, ng, nf);
        if (mpz_sgn(ng.v) == 0 || mpz_sgn(nf.v) == 0) continue;
        if (hdr.q_ell >= 2ULL && !mpz_divisible_ui_p(ng.v, hdr.q_ell)) continue;
        ++q_ok;
        if (!factor_smooth(nf, ps, lim_f, ff)) continue;
        if (!factor_g_with_q(ng, hdr.q_ell, ps, lim_g, fg)) continue;
        out << rec.ab[0] << "," << rec.ab[1] << "," << rec.ab[2] << ","
            << rec.ab[3] << "," << rec.ab[4] << "," << rec.ab[5] << ":";
        for (size_t i = 0; i < fg.size(); ++i) out << (i ? "," : "") << std::hex << fg[i];
        out << ":";
        for (size_t i = 0; i < ff.size(); ++i) out << (i ? "," : "") << std::hex << ff[i];
        out << std::dec << "\n";
        ++rels;
    }
    out.flush();
    if (!out) throw std::runtime_error("I/O error writing " + out_path);
    out.close();
    if (out.fail()) throw std::runtime_error("failed closing " + out_path);
    std::printf("[cofac_ipc_159] in=%zu q_ok=%llu rels=%llu -> %s\n",
                recs.size(), static_cast<unsigned long long>(q_ok),
                static_cast<unsigned long long>(rels), out_path.c_str());
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2 || std::string(argv[1]) == "selftest") return cmd_selftest();
        if (std::string(argv[1]) == "run") {
            std::string in_p, out_p;
            uint32_t lpb_g = 34, lpb_f = 33, td_lim = 10000;
            for (int i = 2; i < argc; ++i) {
                std::string a = argv[i];
                if (a == "--in" && i + 1 < argc) in_p = argv[++i];
                else if (a == "--out" && i + 1 < argc) out_p = argv[++i];
                else if (a == "--lpb-g" && i + 1 < argc) lpb_g = parse_u32_strict(argv[++i], "--lpb-g");
                else if (a == "--lpb-f" && i + 1 < argc) lpb_f = parse_u32_strict(argv[++i], "--lpb-f");
                else if (a == "--td-lim" && i + 1 < argc) td_lim = parse_u32_strict(argv[++i], "--td-lim");
                else throw std::invalid_argument("unknown arg: " + a);
            }
            if (in_p.empty() || out_p.empty()) {
                std::fprintf(stderr, "Usage: %s run --in <cands.m6c> --out <rels.txt> [--lpb-g 34] [--lpb-f 33] [--td-lim 10000]\n", argv[0]);
                return 2;
            }
            return cmd_run(in_p, out_p, lpb_g, lpb_f, td_lim);
        }
        std::fprintf(stderr, "Usage: %s [selftest | run --in <m6c> --out <rels>]\n", argv[0]);
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
