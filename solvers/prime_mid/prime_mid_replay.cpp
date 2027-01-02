// Clean-room MIT C++20 CPU DP emitter, bit-exact walk replayer, and blind
// multi-shard PMD3 Pollard-rho collision solver for solvers/prime_mid/:
//   - curve125  (2-fold negation, h = 4)
//   - secp144k1 (GLV-6, a = 0, b = 7)
//   - p160      (2-fold negation, a = -3, 161-bit order)
//   - bn160     (GLV-6, a = 0, b = 3, Montgomery domain)
//   - p192      (2-fold negation, a = -3)
//
// Shares all arithmetic, orbit canonicalization, cycle escape, and PMD3 ABI
// verbatim with prime_mid_field.hpp / prime_mid_glv.hpp / prime_mid_rho.cu.
//
// Usage:
//   ./prime_mid_replay selftest
//   ./prime_mid_replay walk  <curve> <qx_hex|-> <qy_hex|-> [dpb] [steps] [walks] [out.pmdp|-] [table_seed] [seed_offset]
//   ./prime_mid_replay solve <curve> <qx_hex> <qy_hex> <shard1.pmdp> [shard2.pmdp ...]

#include "prime_mid_field.hpp"
#include "prime_mid_glv.hpp"
#include "curve125_dp.hpp"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>

using namespace prime_mid_32;

namespace {

int parse_curve_id(const char* name) {
    if (std::strcmp(name, "curve125") == 0) return CID_CURVE125;
    if (std::strcmp(name, "secp144k1") == 0) return CID_SECP144K1;
    if (std::strcmp(name, "p160") == 0) return CID_P160;
    if (std::strcmp(name, "bn160") == 0 || std::strcmp(name, "bn-160") == 0) return CID_BN160;
    if (std::strcmp(name, "p192") == 0) return CID_P192;
    return -1;
}

int parse_pos_int(const char* s) {
    if (!s || !*s) return -1;
    for (const char* p = s; *p; ++p) {
        if (*p < '0' || *p > '9') return -1;
    }
    errno = 0;
    char* end = nullptr;
    unsigned long v = std::strtoul(s, &end, 10);
    if (errno != 0 || !end || *end != '\0' || v == 0ul || v > 0x7fffffffUL) return -1;
    return static_cast<int>(v);
}

bool parse_u64_arg(const char* s, uint64_t& out) {
    if (!s || !*s || s[0] == '-') return false;
    int base = 10;
    const char* p = s;
    if (p[0] == '0' && (p[1] == 'x' || p[1] == 'X')) {
        base = 16;
        p += 2;
        if (!*p) return false;
    }
    for (const char* q = p; *q; ++q) {
        bool ok = (*q >= '0' && *q <= '9')
            || (base == 16 && ((*q >= 'a' && *q <= 'f') || (*q >= 'A' && *q <= 'F')));
        if (!ok) return false;
    }
    errno = 0;
    char* end = nullptr;
    unsigned long long v = std::strtoull(s, &end, base);
    if (errno != 0 || !end || *end != '\0') return false;
    out = static_cast<uint64_t>(v);
    return true;
}

template <int NL>
bool parse_hex_fe32(const char* s, Fe32<NL>& out) {
    if (!s || !*s) return false;
    if (s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) s += 2;
    if (!*s) return false;
    out = fe32_zero<NL>();
    for (; *s; ++s) {
        uint32_t nib = 0u;
        if (*s >= '0' && *s <= '9') nib = static_cast<uint32_t>(*s - '0');
        else if (*s >= 'a' && *s <= 'f') nib = static_cast<uint32_t>(*s - 'a' + 10);
        else if (*s >= 'A' && *s <= 'F') nib = static_cast<uint32_t>(*s - 'A' + 10);
        else return false;
        if ((out.v[NL - 1] >> 28) != 0u) return false;
        for (int i = NL - 1; i > 0; --i) {
            out.v[i] = (out.v[i] << 4) | (out.v[i - 1] >> 28);
        }
        out.v[0] = (out.v[0] << 4) | nib;
    }
    return true;
}

template <int NL>
std::string format_hex_scalar(const Scalar32<NL>& s) {
    static constexpr char HEX[] = "0123456789abcdef";
    std::string out;
    bool started = false;
    if (s.hi != 0u) {
        for (int nib = 7; nib >= 0; --nib) {
            uint32_t d = (s.hi >> (nib * 4)) & 0xfu;
            if (d != 0u || started) {
                out.push_back(HEX[d]);
                started = true;
            }
        }
    }
    for (int i = NL - 1; i >= 0; --i) {
        for (int nib = 7; nib >= 0; --nib) {
            uint32_t d = (s.v[i] >> (nib * 4)) & 0xfu;
            if (d != 0u || started) {
                out.push_back(HEX[d]);
                started = true;
            }
        }
    }
    if (!started) out.push_back('0');
    return out;
}

template <int NL>
bool scalar_eq(const Scalar32<NL>& a, const Scalar32<NL>& b) {
    if (a.hi != b.hi) return false;
    for (int i = 0; i < NL; ++i) {
        if (a.v[i] != b.v[i]) return false;
    }
    return true;
}

template <typename Traits>
Scalar32<Traits::NL> rand_scalar(std::mt19937_64& rng, bool non_zero) {
    constexpr int NL = Traits::NL;
    const Scalar32<NL> ord = scalar_order<Traits>();
    for (;;) {
        Scalar32<NL> r{};
        for (int i = 0; i < NL; ++i) {
            r.v[i] = static_cast<uint32_t>(rng());
        }
        // Mask top limb to order bitwidth
        if (Traits::N_HI > 0u) {
            r.hi = static_cast<uint32_t>(rng() & 1ULL);
        } else {
            r.hi = 0u;
            for (int i = NL - 1; i >= 0; --i) {
                if (ord.v[i] != 0u) {
                    uint32_t mask = ord.v[i];
                    mask |= mask >> 1;
                    mask |= mask >> 2;
                    mask |= mask >> 4;
                    mask |= mask >> 8;
                    mask |= mask >> 16;
                    r.v[i] &= mask;
                    break;
                }
                r.v[i] = 0u;
            }
        }
        if (scalar_cmp<Traits>(r, ord) < 0 && (!non_zero || !scalar_is_zero<Traits>(r))) {
            return r;
        }
    }
}

template <int CID>
bool validate_target_q(const char* qx_hex, const char* qy_hex,
                       Fe32<CurveTraits<CID>::NL>& qx_c,
                       Fe32<CurveTraits<CID>::NL>& qy_c,
                       EcPt32<CurveTraits<CID>::NL>& Q_f,
                       std::string& err) {
    using T = CurveTraits<CID>;
    using F = typename T::Field;
    if (!parse_hex_fe32<T::NL>(qx_hex, qx_c) || !parse_hex_fe32<T::NL>(qy_hex, qy_c)) {
        err = std::string(T::NAME) + ": invalid hex coordinate for Q";
        return false;
    }
    if (fe32_cmp(qx_c, T::P) >= 0 || fe32_cmp(qy_c, T::P) >= 0) {
        err = std::string(T::NAME) + ": target Q coordinate >= p";
        return false;
    }
    Q_f = {F::to_field(qx_c), F::to_field(qy_c), 0u};
    if (Q_f.inf || !ec_on_curve32<T>(Q_f)) {
        err = std::string(T::NAME) + ": target Q is not on curve";
        return false;
    }
    if (!ec_mul32<T>(Q_f, scalar_order<T>()).inf) {
        err = std::string(T::NAME) + ": target Q is not in prime-order subgroup (n*Q != O)";
        return false;
    }
    return true;
}

template <int CID>
bool write_pm_dp_file(const std::string& path,
                      bool q_mode,
                      uint32_t dp_bits,
                      uint64_t table_seed,
                      const Fe32<CurveTraits<CID>::NL>& qx_c,
                      const Fe32<CurveTraits<CID>::NL>& qy_c,
                      const std::vector<PrimeMidDpRec>& recs,
                      std::string& err) {
    using T = CurveTraits<CID>;
    PrimeMidFileHeader hdr{};
    hdr.magic = PM_DP_MAGIC_V3;
    hdr.version = PM_DP_VERSION_V3;
    hdr.curve_id = static_cast<uint32_t>(CID);
    hdr.dp_bits = dp_bits;
    hdr.tab_sz = PM_TAB_SZ;
    hdr.flags = q_mode ? PM_HDR_Q_MODE : 0u;
    hdr.n_rec = static_cast<uint64_t>(recs.size());
    hdr.table_seed = table_seed;
    if (q_mode) {
        for (int k = 0; k < T::NL; ++k) {
            hdr.qx[k] = qx_c.v[k];
            hdr.qy[k] = qy_c.v[k];
        }
    }
    hdr.reserved = 0u;
    seal_pm_hdr(hdr);

    std::FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) {
        err = "cannot write PMD3 file: " + path;
        return false;
    }
    bool ok = (std::fwrite(&hdr, sizeof(hdr), 1, fp) == 1);
    if (ok && !recs.empty()) {
        ok = (std::fwrite(recs.data(), sizeof(PrimeMidDpRec), recs.size(), fp) == recs.size());
    }
    if (std::fclose(fp) != 0) ok = false;
    if (!ok) {
        err = "failed writing PMD3 file: " + path;
        return false;
    }
    return true;
}

template <int CID>
bool read_pm_dp_file(const std::string& path,
                     const Fe32<CurveTraits<CID>::NL>& expect_qx_c,
                     const Fe32<CurveTraits<CID>::NL>& expect_qy_c,
                     bool check_q,
                     bool has_expect_seed,
                     uint64_t expect_table_seed,
                     PrimeMidFileHeader& hdr_out,
                     std::vector<PrimeMidDpRec>& recs_out,
                     std::string& err) {
    using T = CurveTraits<CID>;
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) {
        err = "cannot read PMD3 file: " + path;
        return false;
    }
    if (std::fread(&hdr_out, sizeof(hdr_out), 1, fp) != 1) {
        std::fclose(fp);
        err = "truncated PMD3 header: " + path;
        return false;
    }
    if (!verify_pm_hdr_crc(hdr_out)) {
        std::fclose(fp);
        err = "PMD3 header CRC-32 mismatch: " + path;
        return false;
    }
    if (hdr_out.magic != PM_DP_MAGIC_V3 || hdr_out.version != PM_DP_VERSION_V3) {
        std::fclose(fp);
        err = "bad PMD3 magic/version: " + path;
        return false;
    }
    if (hdr_out.curve_id != static_cast<uint32_t>(CID)) {
        std::fclose(fp);
        err = "PMD3 curve_id mismatch in: " + path;
        return false;
    }
    if (hdr_out.tab_sz != PM_TAB_SZ || hdr_out.dp_bits < 1u || hdr_out.dp_bits > 32u) {
        std::fclose(fp);
        err = "bad PMD3 tab_sz/dp_bits in: " + path;
        return false;
    }
    if ((hdr_out.flags & ~PM_HDR_Q_MODE) != 0u || hdr_out.reserved != 0u) {
        std::fclose(fp);
        err = "unknown PMD3 flags or nonzero reserved in: " + path;
        return false;
    }
    if (has_expect_seed && hdr_out.table_seed != expect_table_seed) {
        std::fclose(fp);
        err = "PMD3 table_seed mismatch in: " + path;
        return false;
    }
    const bool shard_q_mode = (hdr_out.flags & PM_HDR_Q_MODE) != 0u;
    if (shard_q_mode && check_q) {
        for (int k = 0; k < 6; ++k) {
            uint32_t ex = (k < T::NL) ? expect_qx_c.v[k] : 0u;
            uint32_t ey = (k < T::NL) ? expect_qy_c.v[k] : 0u;
            if (hdr_out.qx[k] != ex || hdr_out.qy[k] != ey) {
                std::fclose(fp);
                err = "PMD3 target Q mismatch in: " + path;
                return false;
            }
        }
    } else if (!shard_q_mode) {
        for (int k = 0; k < 6; ++k) {
            if (hdr_out.qx[k] != 0u || hdr_out.qy[k] != 0u) {
                std::fclose(fp);
                err = "table-mode PMD3 shard has nonzero Q field: " + path;
                return false;
            }
        }
    }

    if (::fseeko(fp, 0, SEEK_END) != 0) {
        std::fclose(fp);
        err = "fseeko failed on PMD3 file: " + path;
        return false;
    }
    off_t end_pos = ::ftello(fp);
    if (end_pos < static_cast<off_t>(sizeof(PrimeMidFileHeader))) {
        std::fclose(fp);
        err = "truncated PMD3 file: " + path;
        return false;
    }
    const uint64_t payload = static_cast<uint64_t>(end_pos) - sizeof(PrimeMidFileHeader);
    if (payload % sizeof(PrimeMidDpRec) != 0ULL ||
        hdr_out.n_rec != payload / sizeof(PrimeMidDpRec) ||
        hdr_out.n_rec > static_cast<uint64_t>(std::numeric_limits<size_t>::max() / sizeof(PrimeMidDpRec))) {
        std::fclose(fp);
        err = "PMD3 file size/n_rec mismatch: " + path;
        return false;
    }
    if (::fseeko(fp, static_cast<off_t>(sizeof(PrimeMidFileHeader)), SEEK_SET) != 0) {
        std::fclose(fp);
        err = "fseeko failed on PMD3 payload: " + path;
        return false;
    }
    recs_out.resize(static_cast<size_t>(hdr_out.n_rec));
    if (!recs_out.empty() &&
        std::fread(recs_out.data(), sizeof(PrimeMidDpRec), recs_out.size(), fp) != recs_out.size()) {
        std::fclose(fp);
        err = "truncated PMD3 records: " + path;
        return false;
    }
    if (std::fclose(fp) != 0) {
        err = "failed closing PMD3 file: " + path;
        return false;
    }
    for (size_t i = 0; i < recs_out.size(); ++i) {
        if (!verify_pm_rec_crc(recs_out[i])) {
            err = "PMD3 record CRC-32 mismatch at index " + std::to_string(i) + " in " + path;
            return false;
        }
    }
    return true;
}

struct DpKey {
    uint32_t x[6];
    uint32_t y[6];
    bool operator==(const DpKey& o) const noexcept {
        return std::memcmp(x, o.x, sizeof(x)) == 0 && std::memcmp(y, o.y, sizeof(y)) == 0;
    }
};

struct DpKeyHash {
    size_t operator()(const DpKey& k) const noexcept {
        uint64_t h = (static_cast<uint64_t>(k.x[1]) << 32) | k.x[0];
        h ^= (static_cast<uint64_t>(k.x[3]) << 32) | k.x[2];
        h ^= (static_cast<uint64_t>(k.y[1]) << 32) | k.y[0];
        return static_cast<size_t>(c125_dp::splitmix64(h));
    }
};

template <int CID>
int solve_shards(const Fe32<CurveTraits<CID>::NL>& qx_c,
                 const Fe32<CurveTraits<CID>::NL>& qy_c,
                 const EcPt32<CurveTraits<CID>::NL>& Q_f,
                 const std::vector<std::string>& paths,
                 Scalar32<CurveTraits<CID>::NL>& d_out,
                 std::string& err) {
    using T = CurveTraits<CID>;
    constexpr int NL = T::NL;
    const EcPt32<NL> G32 = {T::GX_F, T::GY_F, 0u};

    struct StoredRec {
        PrimeMidDpRec rec;
        uint32_t dp_mask;
        bool q_mode;
    };

    std::vector<StoredRec> all_recs;
    std::unordered_map<DpKey, uint32_t, DpKeyHash> seen;
    bool have_seed = false;
    uint64_t table_seed = 0ULL;
    std::vector<EcPt32<NL>> tab_pt(PM_TAB_SZ);
    std::vector<Scalar32<NL>> tab_sc(PM_TAB_SZ);

    for (const std::string& path : paths) {
        PrimeMidFileHeader hdr{};
        std::vector<PrimeMidDpRec> recs;
        if (!read_pm_dp_file<CID>(path, qx_c, qy_c, true, have_seed, table_seed, hdr, recs, err)) {
            return 2;
        }
        if (!have_seed) {
            have_seed = true;
            table_seed = hdr.table_seed;
            pm_step_table<T>(tab_pt.data(), tab_sc.data(), table_seed);
        }
        const bool q_mode = (hdr.flags & PM_HDR_Q_MODE) != 0u;
        const uint32_t dp_mask = (hdr.dp_bits >= 32u) ? 0xffffffffu : ((1u << hdr.dp_bits) - 1u);

        for (const PrimeMidDpRec& rec : recs) {
            // Canonical unused high limbs must be zero.
            for (int k = NL; k < 6; ++k) {
                if (rec.x[k] != 0u || rec.y[k] != 0u) {
                    err = "nonzero padding limb in DP record from " + path;
                    return 2;
                }
            }
            DpKey key{};
            std::memcpy(key.x, rec.x, sizeof(key.x));
            std::memcpy(key.y, rec.y, sizeof(key.y));

            auto it = seen.find(key);
            if (it == seen.end()) {
                uint32_t idx = static_cast<uint32_t>(all_recs.size());
                all_recs.push_back({rec, dp_mask, q_mode});
                seen.emplace(key, idx);
                continue;
            }

            const StoredRec& prev = all_recs[it->second];
            if (prev.q_mode == q_mode && prev.rec.seed == rec.seed && prev.rec.step == rec.step) {
                continue;
            }
            if (!prev.q_mode && !q_mode) {
                continue; // both walks are table-mode (b1 == b2 == 0)
            }

            EcPt32<NL> pf1{}, pc1{}, pf2{}, pc2{};
            Scalar32<NL> a1{}, b1{}, a2{}, b2{};
            uint32_t flags1 = 0u, rot1 = 0u, flags2 = 0u, rot2 = 0u;
            if (!pm_replay_walk<T>(prev.rec.seed, prev.q_mode, Q_f, tab_pt.data(), tab_sc.data(),
                                   prev.rec.step, prev.dp_mask, &pf1, &pc1, &a1, &b1, &flags1, &rot1)) {
                err = "failed replaying stored DP record (seed=" + std::to_string(prev.rec.seed) + ")";
                return 2;
            }
            if (!pm_replay_walk<T>(rec.seed, q_mode, Q_f, tab_pt.data(), tab_sc.data(),
                                   rec.step, dp_mask, &pf2, &pc2, &a2, &b2, &flags2, &rot2)) {
                err = "failed replaying colliding DP record (seed=" + std::to_string(rec.seed) + ")";
                return 2;
            }
            for (int k = 0; k < NL; ++k) {
                if (pc1.x.v[k] != prev.rec.x[k] || pc1.y.v[k] != prev.rec.y[k] ||
                    pc2.x.v[k] != rec.x[k] || pc2.y.v[k] != rec.y[k]) {
                    err = "DP replay coordinate mismatch against stored record";
                    return 2;
                }
            }
            if (flags1 != prev.rec.flags || rot1 != prev.rec.rot ||
                flags2 != rec.flags || rot2 != rec.rot) {
                err = "DP replay flags/rot mismatch against stored record";
                return 2;
            }
            if (!fe32_eq(pc1.x, pc2.x) || !fe32_eq(pc1.y, pc2.y) ||
                !fe32_eq(pf1.x, pf2.x) || !fe32_eq(pf1.y, pf2.y)) {
                err = "colliding DP canonical points disagree after replay";
                return 2;
            }

            Scalar32<NL> db = scalar_sub<T>(b1, b2);
            if (scalar_is_zero<T>(db)) {
                continue; // degenerate b1 == b2 collision; keep searching
            }
            Scalar32<NL> da = scalar_sub<T>(a2, a1);
            Scalar32<NL> d = scalar_mul<T>(da, scalar_inv<T>(db));
            EcPt32<NL> check_q = ec_mul32<T>(G32, d);
            if (!check_q.inf && fe32_eq(check_q.x, Q_f.x) && fe32_eq(check_q.y, Q_f.y)) {
                d_out = d;
                return 0;
            }
            err = "collision recovered d fails d*G == Q check";
            return 2;
        }
    }
    err = "no usable collision found across " + std::to_string(all_recs.size()) + " unique DPs";
    return 1;
}

template <int CID>
int run_walk_cmd(const char* qx_hex, const char* qy_hex,
                 uint32_t dp_bits, uint32_t steps, uint32_t walks,
                 const char* out_path, uint64_t table_seed, uint64_t seed_offset = 0ULL) {
    using T = CurveTraits<CID>;
    using F = typename T::Field;
    constexpr int NL = T::NL;

    if (dp_bits < 1u || dp_bits > 32u) {
        std::fprintf(stderr, "Invalid dp_bits=%u (must be in [1, 32])\n", dp_bits);
        return 2;
    }

    bool q_mode = false;
    Fe32<NL> qx_c = fe32_zero<NL>();
    Fe32<NL> qy_c = fe32_zero<NL>();
    EcPt32<NL> Q_f{};
    const bool qx_dash = (std::strcmp(qx_hex, "-") == 0);
    const bool qy_dash = (std::strcmp(qy_hex, "-") == 0);
    if (qx_dash != qy_dash) {
        std::fprintf(stderr, "Both qx and qy must be '-' for table mode, or both hex for Q-mode\n");
        return 2;
    }
    if (!qx_dash) {
        q_mode = true;
        std::string err;
        if (!validate_target_q<CID>(qx_hex, qy_hex, qx_c, qy_c, Q_f, err)) {
            std::fprintf(stderr, "[FAIL] %s\n", err.c_str());
            return 2;
        }
    }

    std::vector<EcPt32<NL>> tab_pt(PM_TAB_SZ);
    std::vector<Scalar32<NL>> tab_sc(PM_TAB_SZ);
    pm_step_table<T>(tab_pt.data(), tab_sc.data(), table_seed);

    const uint32_t dp_mask = (dp_bits >= 32u) ? 0xffffffffu : ((1u << dp_bits) - 1u);
    const uint64_t seed_base = 0x100000000ULL * static_cast<uint64_t>(CID + 1)
                             + (q_mode ? 0x80000000ULL : 0ULL)
                             + seed_offset;
    std::vector<PrimeMidDpRec> recs;

    for (uint32_t w = 0u; w < walks; ++w) {
        const uint64_t seed = seed_base + static_cast<uint64_t>(w);
        Scalar32<NL> a0{}, b0{};
        EcPt32<NL> pf{}, pc{};
        uint32_t neg = 0u, rot = 0u;
        pm_walk_start_point<T>(seed, q_mode, Q_f, a0, b0, pf, pc, neg, rot);
        uint32_t j = pc.x.v[0] & (PM_TAB_SZ - 1u);
        uint32_t cyc_tag = pc.x.v[0];
        uint32_t esc = 0u;

        for (uint32_t st = 1u; st <= steps; ++st) {
            if (fe32_is_zero(F::sub(tab_pt[j].x, pf.x))) {
                j = (j + 1u) & (PM_TAB_SZ - 1u);
                continue;
            }
            EcPt32<NL> nf{}, nc{};
            uint32_t nneg = 0u, nrot = 0u;
            canon_orbit32<T>(ec_add32<T>(pf, tab_pt[j]), nf, nc, nneg, nrot);
            uint32_t nj = nc.x.v[0] & (PM_TAB_SZ - 1u);
            if ((nneg != 0u || nrot != 0u) && nj == j) {
                j = (j + 1u) & (PM_TAB_SZ - 1u);
                continue;
            }
            pf = nf;
            pc = nc;
            const uint32_t ph = st & (PM_CYC_PERIOD - 1u);
            if (ph == 0u) {
                cyc_tag = pc.x.v[0];
            } else if (ph == PM_CYC_LAG && pc.x.v[0] == cyc_tag) {
                nj = (nj + PM_CYC_BUMP) & (PM_TAB_SZ - 1u);
                esc |= PM_FLAG_ESCAPED;
            }
            if ((pc.x.v[0] & dp_mask) == 0u) {
                uint32_t rec_flags = esc
                    | ((nneg & 1u) ? PM_FLAG_NEG_BIT : 0u)
                    | ((nrot & 3u) << PM_FLAG_ROT_SHIFT);
                PrimeMidDpRec rec{};
                pack_pm_rec<NL>(rec, pc.x, pc.y, seed, st, rec_flags, nrot);
                recs.push_back(rec);
            }
            j = nj;
        }
    }

    if (out_path && std::strcmp(out_path, "-") != 0) {
        std::string err;
        if (!write_pm_dp_file<CID>(out_path, q_mode, dp_bits, table_seed, qx_c, qy_c, recs, err)) {
            std::fprintf(stderr, "[FAIL] %s\n", err.c_str());
            return 1;
        }
    }
    std::printf("[walk] %-10s mode=%s dpb=%u walks=%u steps=%u table_seed=0x%llx -> %zu DPs\n",
                T::NAME, q_mode ? "Q" : "table", dp_bits, walks, steps,
                static_cast<unsigned long long>(table_seed), recs.size());
    return 0;
}

template <int CID>
bool selftest_curve(std::mt19937_64& rng) {
    using T = CurveTraits<CID>;
    using F = typename T::Field;
    constexpr int NL = T::NL;
    const EcPt32<NL> G32 = {T::GX_F, T::GY_F, 0u};
    const Scalar32<NL> ord = scalar_order<T>();
    const Scalar32<NL> one = scalar_one<T>();
    const Scalar32<NL> two = scalar_from_u128<T>(2ULL, 0ULL);
    const Scalar32<NL> nm1 = scalar_sub<T>(ord, one);

    // 1. scalar_inv edge cases (incl. p160 161-bit N_HI = 1) + random scalars
    if (!scalar_is_zero<T>(scalar_inv<T>(scalar_zero<T>()))) {
        std::fprintf(stderr, "[FAIL] %s scalar_inv(0) != 0\n", T::NAME);
        return false;
    }
    std::vector<Scalar32<NL>> inv_cases = {one, two, nm1};
    if (T::N_HI > 0u) {
        Scalar32<NL> hi_edge{};
        hi_edge.hi = 1u;
        inv_cases.push_back(hi_edge); // 2^160 < n for p160
        Scalar32<NL> lo_max{};
        for (int i = 0; i < NL; ++i) lo_max.v[i] = 0xffffffffu;
        inv_cases.push_back(lo_max);  // 2^160 - 1
    }
    for (int i = 0; i < 128; ++i) {
        inv_cases.push_back(rand_scalar<T>(rng, true));
    }
    for (const auto& s : inv_cases) {
        Scalar32<NL> inv = scalar_inv<T>(s);
        Scalar32<NL> prod = scalar_mul<T>(s, inv);
        if (!scalar_eq<NL>(prod, one)) {
            std::fprintf(stderr, "[FAIL] %s scalar_inv verification failed\n", T::NAME);
            return false;
        }
    }
    if (!scalar_eq<NL>(scalar_inv<T>(nm1), nm1)) {
        std::fprintf(stderr, "[FAIL] %s scalar_inv(n-1) != n-1\n", T::NAME);
        return false;
    }

    // Build shared step table & planted target Q
    const uint64_t tseed = PM_DEFAULT_TABLE_SEED ^ static_cast<uint64_t>(CID * 0x101);
    std::vector<EcPt32<NL>> tab_pt(PM_TAB_SZ);
    std::vector<Scalar32<NL>> tab_sc(PM_TAB_SZ);
    pm_step_table<T>(tab_pt.data(), tab_sc.data(), tseed);

    const Scalar32<NL> d_secret = rand_scalar<T>(rng, true);
    const EcPt32<NL> Q_f = ec_mul32<T>(G32, d_secret);
    const Fe32<NL> qx_c = F::from_field(Q_f.x);
    const Fe32<NL> qy_c = F::from_field(Q_f.y);
    if (!ec_mul32<T>(Q_f, ord).inf) {
        std::fprintf(stderr, "[FAIL] %s planted Q not in subgroup\n", T::NAME);
        return false;
    }

    // 2. Table-mode & Q-mode walk + replay verification (incl. canonical [0,p) check for bn160)
    auto find_dp_rec = [&](uint64_t seed, bool q_mode, uint32_t dp_mask,
                           PrimeMidDpRec& out_rec, bool& found_bump_step, uint32_t& bump_step) {
        Scalar32<NL> a0{}, b0{};
        EcPt32<NL> pf{}, pc{};
        uint32_t neg = 0u, rot = 0u;
        pm_walk_start_point<T>(seed, q_mode, Q_f, a0, b0, pf, pc, neg, rot);
        uint32_t j = pc.x.v[0] & (PM_TAB_SZ - 1u);
        uint32_t cyc_tag = pc.x.v[0];
        uint32_t esc = 0u;
        found_bump_step = false;
        bump_step = 0u;
        for (uint32_t st = 1u; st <= 2000u; ++st) {
            if (fe32_is_zero(F::sub(tab_pt[j].x, pf.x))) {
                j = (j + 1u) & (PM_TAB_SZ - 1u);
                if (!found_bump_step) {
                    found_bump_step = true;
                    bump_step = st;
                }
                continue;
            }
            EcPt32<NL> nf{}, nc{};
            uint32_t nneg = 0u, nrot = 0u;
            canon_orbit32<T>(ec_add32<T>(pf, tab_pt[j]), nf, nc, nneg, nrot);
            uint32_t nj = nc.x.v[0] & (PM_TAB_SZ - 1u);
            if ((nneg != 0u || nrot != 0u) && nj == j) {
                j = (j + 1u) & (PM_TAB_SZ - 1u);
                if (!found_bump_step) {
                    found_bump_step = true;
                    bump_step = st;
                }
                continue;
            }
            pf = nf;
            pc = nc;
            const uint32_t ph = st & (PM_CYC_PERIOD - 1u);
            if (ph == 0u) {
                cyc_tag = pc.x.v[0];
            } else if (ph == PM_CYC_LAG && pc.x.v[0] == cyc_tag) {
                nj = (nj + PM_CYC_BUMP) & (PM_TAB_SZ - 1u);
                esc |= PM_FLAG_ESCAPED;
            }
            if ((pc.x.v[0] & dp_mask) == 0u) {
                uint32_t rec_flags = esc
                    | ((nneg & 1u) ? PM_FLAG_NEG_BIT : 0u)
                    | ((nrot & 3u) << PM_FLAG_ROT_SHIFT);
                pack_pm_rec<NL>(out_rec, pc.x, pc.y, seed, st, rec_flags, nrot);
                return true;
            }
            j = nj;
        }
        return false;
    };

    const uint32_t test_dp_bits = 4u;
    const uint32_t test_dp_mask = (1u << test_dp_bits) - 1u;
    PrimeMidDpRec t_rec{}, q_rec{};
    bool saw_bump = false;
    uint32_t bump_st = 0u;
    if (!find_dp_rec(0xaa00ULL + static_cast<uint64_t>(CID), false, test_dp_mask, t_rec, saw_bump, bump_st) ||
        !find_dp_rec(0xbb00ULL + static_cast<uint64_t>(CID), true, test_dp_mask, q_rec, saw_bump, bump_st)) {
        std::fprintf(stderr, "[FAIL] %s failed to find sample DPs in selftest\n", T::NAME);
        return false;
    }
    for (int mode = 0; mode < 2; ++mode) {
        const PrimeMidDpRec& r = (mode == 0) ? t_rec : q_rec;
        const bool qm = (mode == 1);
        EcPt32<NL> pf{}, pc{};
        Scalar32<NL> a{}, b{};
        uint32_t fl = 0u, rt = 0u;
        if (!pm_replay_walk<T>(r.seed, qm, Q_f, tab_pt.data(), tab_sc.data(), r.step, test_dp_mask,
                               &pf, &pc, &a, &b, &fl, &rt)) {
            std::fprintf(stderr, "[FAIL] %s replay returned false (q_mode=%d)\n", T::NAME, mode);
            return false;
        }
        if (!verify_pm_rec_crc(r) || fl != r.flags || rt != r.rot) {
            std::fprintf(stderr, "[FAIL] %s replay CRC/flags mismatch\n", T::NAME);
            return false;
        }
        Fe32<NL> rx{}, ry{};
        for (int k = 0; k < NL; ++k) {
            rx.v[k] = r.x[k];
            ry.v[k] = r.y[k];
        }
        if (!fe32_eq(F::to_field(rx), pf.x) || !fe32_eq(F::to_field(ry), pf.y) ||
            !fe32_eq(rx, pc.x) || !fe32_eq(ry, pc.y)) {
            std::fprintf(stderr, "[FAIL] %s stored DP coordinates not canonical [0, p)\n", T::NAME);
            return false;
        }
        EcPt32<NL> chk = ec_mul32<T>(G32, a);
        if (qm) chk = ec_add32<T>(chk, ec_mul32<T>(Q_f, b));
        if (chk.inf || !fe32_eq(chk.x, pf.x) || !fe32_eq(chk.y, pf.y)) {
            std::fprintf(stderr, "[FAIL] %s a*G + b*Q != P\n", T::NAME);
            return false;
        }
        if (qm) {
            if (pm_replay_walk<T>(r.seed, true, Q_f, tab_pt.data(), tab_sc.data(), 0u, 0u,
                                  &pf, &pc, &a, &b, &fl, &rt)) {
                std::fprintf(stderr, "[FAIL] %s step=0 should return false\n", T::NAME);
                return false;
            }
        }
    }
    if (saw_bump) {
        if (pm_replay_walk<T>(0xbb00ULL + static_cast<uint64_t>(CID), true, Q_f,
                              tab_pt.data(), tab_sc.data(), bump_st, 0u,
                              nullptr, nullptr, nullptr, nullptr, nullptr, nullptr)) {
            std::fprintf(stderr, "[FAIL] %s bump step %u should be rejected\n", T::NAME, bump_st);
            return false;
        }
    }

    // 3. GLV-6 (36 pairs) / 2-fold (4 pairs) orbit collision algebra
    {
        const Scalar32<NL> a1 = rand_scalar<T>(rng, true);
        const Scalar32<NL> b2 = rand_scalar<T>(rng, true);
        const Scalar32<NL> a2 = scalar_sub<T>(a1, scalar_mul<T>(b2, d_secret));
        const int n_rot = T::HAS_GLV6 ? 3 : 1;
        for (int r1 = 0; r1 < n_rot; ++r1) {
            for (int n1 = 0; n1 < 2; ++n1) {
                Scalar32<NL> A1 = apply_orbit_scalar<T>(a1, static_cast<uint32_t>(n1), static_cast<uint32_t>(r1));
                Scalar32<NL> B1 = scalar_zero<T>();
                for (int r2 = 0; r2 < n_rot; ++r2) {
                    for (int n2 = 0; n2 < 2; ++n2) {
                        const int rot_diff = (r1 - r2 + n_rot) % n_rot;
                        const uint32_t neg_diff = static_cast<uint32_t>(n1 ^ n2);
                        Scalar32<NL> sa2 = apply_orbit_scalar<T>(a2, neg_diff, static_cast<uint32_t>(rot_diff));
                        Scalar32<NL> sb2 = apply_orbit_scalar<T>(b2, neg_diff, static_cast<uint32_t>(rot_diff));
                        // P1 = a1*G -> conjugate c1 = (-1)^n1 * phi^r1(P1)
                        EcPt32<NL> P1 = ec_mul32<T>(G32, a1);
                        Fe32<NL> px1 = (r1 == 0) ? P1.x : (r1 == 1) ? F::mul(P1.x, T::BETA_F) : F::mul(P1.x, T::BETA2_F);
                        EcPt32<NL> C1 = {px1, n1 ? F::neg(P1.y) : P1.y, 0u};
                        // P2 = sa2*G + sb2*Q -> conjugate c2 = (-1)^n2 * phi^r2(P2) == C1
                        EcPt32<NL> P2 = ec_add32<T>(ec_mul32<T>(G32, sa2), ec_mul32<T>(Q_f, sb2));
                        Fe32<NL> px2 = (r2 == 0) ? P2.x : (r2 == 1) ? F::mul(P2.x, T::BETA_F) : F::mul(P2.x, T::BETA2_F);
                        EcPt32<NL> C2 = {px2, n2 ? F::neg(P2.y) : P2.y, 0u};
                        if (!fe32_eq(C1.x, C2.x) || !fe32_eq(C1.y, C2.y)) {
                            std::fprintf(stderr, "[FAIL] %s orbit conjugate construction failed\n", T::NAME);
                            return false;
                        }
                        Scalar32<NL> A2 = apply_orbit_scalar<T>(sa2, static_cast<uint32_t>(n2), static_cast<uint32_t>(r2));
                        Scalar32<NL> B2 = apply_orbit_scalar<T>(sb2, static_cast<uint32_t>(n2), static_cast<uint32_t>(r2));
                        Scalar32<NL> d_got = scalar_mul<T>(scalar_sub<T>(A2, A1), scalar_inv<T>(scalar_sub<T>(B1, B2)));
                        if (!scalar_eq<NL>(d_got, d_secret)) {
                            std::fprintf(stderr, "[FAIL] %s orbit algebra failed at (r1=%d,n1=%d,r2=%d,n2=%d)\n",
                                         T::NAME, r1, n1, r2, n2);
                            return false;
                        }
                    }
                }
            }
        }
    }

    // 4. Constructed genuine 2-cycle escape test through unmodified pm_replay_walk.
    //    Step 1 enters {p0, p1} from p_start so st=12 does NOT match cyc_tag;
    //    then ph==0 at st=2048 refreshes cyc_tag=p1.x[0], st=2060 matches and bumps j1 by 13.
    {
        const uint64_t cyc_seed = 0xc1c1e000ULL + static_cast<uint64_t>(CID);
        EcPt32<NL> ps_f{}, ps_c{};
        Scalar32<NL> a0{}, b0{};
        uint32_t neg0 = 0u, rot0 = 0u;
        pm_walk_start_point<T>(cyc_seed, false, Q_f, a0, b0, ps_f, ps_c, neg0, rot0);
        const uint32_t j_start = ps_c.x.v[0] & (PM_TAB_SZ - 1u);

        std::vector<EcPt32<NL>> cyc_pt = tab_pt;
        std::vector<Scalar32<NL>> cyc_sc = tab_sc;
        EcPt32<NL> p0_f{}, p0_c{}, p1_c{};
        uint32_t j0 = 0u, j1 = 0u;
        bool built_pre = false;
        for (uint32_t k = 1u; k < 4096u; ++k) {
            Scalar32<NL> sk = scalar_from_u128<T>(k, 0ULL);
            EcPt32<NL> step_pt = ec_mul32<T>(G32, sk);
            if (fe32_is_zero(F::sub(step_pt.x, ps_f.x))) continue;
            uint32_t n0 = 0u, r0 = 0u;
            canon_orbit32<T>(ec_add32<T>(ps_f, step_pt), p0_f, p0_c, n0, r0);
            uint32_t cand_j0 = p0_c.x.v[0] & (PM_TAB_SZ - 1u);
            if (n0 == 0u && r0 == 0u && cand_j0 != j_start && p0_c.x.v[0] != ps_c.x.v[0]) {
                cyc_sc[j_start] = sk;
                cyc_pt[j_start] = step_pt;
                j0 = cand_j0;
                built_pre = true;
                break;
            }
        }
        bool built_cycle = false;
        if (built_pre) {
            for (uint32_t k = 1u; k < 4096u; ++k) {
                Scalar32<NL> sk = scalar_from_u128<T>(k, 0ULL);
                EcPt32<NL> step_pt = ec_mul32<T>(G32, sk);
                if (fe32_is_zero(F::sub(step_pt.x, p0_f.x))) continue;
                EcPt32<NL> p1_f{};
                uint32_t n1 = 0u, r1 = 0u;
                canon_orbit32<T>(ec_add32<T>(p0_f, step_pt), p1_f, p1_c, n1, r1);
                uint32_t cand_j1 = p1_c.x.v[0] & (PM_TAB_SZ - 1u);
                if (n1 == 0u && r1 == 0u && cand_j1 != j_start && cand_j1 != j0 &&
                    p1_c.x.v[0] != ps_c.x.v[0] && p1_c.x.v[0] != p0_c.x.v[0] &&
                    ((cand_j1 + PM_CYC_BUMP) & (PM_TAB_SZ - 1u)) != j0) {
                    cyc_sc[j0] = sk;
                    cyc_pt[j0] = step_pt;
                    cyc_sc[cand_j1] = scalar_neg<T>(sk);
                    cyc_pt[cand_j1] = {step_pt.x, F::neg(step_pt.y), 0u};
                    j1 = cand_j1;
                    built_cycle = true;
                    break;
                }
            }
        }
        if (!built_cycle) {
            std::fprintf(stderr, "[FAIL] %s could not construct 2-cycle fixture\n", T::NAME);
            return false;
        }
        EcPt32<NL> pf_pre{}, pc_pre{}, pf_hit{}, pc_hit{}, pf_post{}, pc_post{};
        Scalar32<NL> a_pre{}, b_pre{}, a_hit{}, b_hit{}, a_post{}, b_post{};
        uint32_t f_pre = 0u, f_hit = 0u, f_post = 0u;
        pm_replay_walk<T>(cyc_seed, false, Q_f, cyc_pt.data(), cyc_sc.data(),
                          PM_CYC_PERIOD + PM_CYC_LAG - 2u, 0u,
                          &pf_pre, &pc_pre, &a_pre, &b_pre, &f_pre, nullptr);
        pm_replay_walk<T>(cyc_seed, false, Q_f, cyc_pt.data(), cyc_sc.data(),
                          PM_CYC_PERIOD + PM_CYC_LAG, 0u,
                          &pf_hit, &pc_hit, &a_hit, &b_hit, &f_hit, nullptr);
        pm_replay_walk<T>(cyc_seed, false, Q_f, cyc_pt.data(), cyc_sc.data(),
                          PM_CYC_PERIOD + PM_CYC_LAG + 1u, 0u,
                          &pf_post, &pc_post, &a_post, &b_post, &f_post, nullptr);
        if ((f_pre & PM_FLAG_ESCAPED) != 0u || (f_hit & PM_FLAG_ESCAPED) == 0u ||
            (f_post & PM_FLAG_ESCAPED) == 0u) {
            std::fprintf(stderr, "[FAIL] %s 2-cycle escape flag timing failed (pre=%u hit=%u post=%u)\n",
                         T::NAME, f_pre, f_hit, f_post);
            return false;
        }
        // At st=2060 (even), walk is at p1 with branch j1, bumped to (j1 + 13) & 63.
        EcPt32<NL> exp_post_raw = ec_add32<T>(pf_hit, cyc_pt[(j1 + PM_CYC_BUMP) & (PM_TAB_SZ - 1u)]);
        EcPt32<NL> exp_pf{}, exp_pc{};
        uint32_t en = 0u, er = 0u;
        canon_orbit32<T>(exp_post_raw, exp_pf, exp_pc, en, er);
        EcPt32<NL> chk_post = ec_mul32<T>(G32, a_post);
        if (!fe32_eq(pc_hit.x, p1_c.x) || !fe32_eq(pc_post.x, exp_pc.x) || !fe32_eq(pc_post.y, exp_pc.y) ||
            fe32_eq(pc_post.x, p0_c.x) || !fe32_eq(chk_post.x, pf_post.x) || !fe32_eq(chk_post.y, pf_post.y)) {
            std::fprintf(stderr, "[FAIL] %s 2-cycle post-escape point/scalar check failed\n", T::NAME);
            return false;
        }
    }

    // 5. Blind multi-shard PMD3 collision solve + tamper rejection tests
    {
        // First pick a table-mode walk hitting a DP at step >= 5, capturing its state at step 2.
        const uint64_t seed_t = 0x7ab1e000ULL + static_cast<uint64_t>(CID);
        const uint64_t seed_q = 0x90de0000ULL + static_cast<uint64_t>(CID);
        Scalar32<NL> c_mid{};
        EcPt32<NL> pf_mid{};
        uint32_t step_t = 0u;
        PrimeMidDpRec rec_t{};
        {
            Scalar32<NL> a0{}, b0{};
            EcPt32<NL> pf{}, pc{};
            uint32_t neg = 0u, rot = 0u;
            pm_walk_start_point<T>(seed_t, false, Q_f, a0, b0, pf, pc, neg, rot);
            Scalar32<NL> a = apply_orbit_scalar<T>(a0, neg, rot);
            uint32_t j = pc.x.v[0] & (PM_TAB_SZ - 1u);
            uint32_t cyc_tag = pc.x.v[0];
            uint32_t esc = 0u;
            bool have_mid = false;
            for (uint32_t st = 1u; st <= 2000u; ++st) {
                if (fe32_is_zero(F::sub(tab_pt[j].x, pf.x))) {
                    j = (j + 1u) & (PM_TAB_SZ - 1u);
                    continue;
                }
                EcPt32<NL> nf{}, nc{};
                uint32_t nneg = 0u, nrot = 0u;
                canon_orbit32<T>(ec_add32<T>(pf, tab_pt[j]), nf, nc, nneg, nrot);
                uint32_t nj = nc.x.v[0] & (PM_TAB_SZ - 1u);
                if ((nneg != 0u || nrot != 0u) && nj == j) {
                    j = (j + 1u) & (PM_TAB_SZ - 1u);
                    continue;
                }
                a = apply_orbit_scalar<T>(scalar_add<T>(a, tab_sc[j]), nneg, nrot);
                pf = nf;
                pc = nc;
                const uint32_t ph = st & (PM_CYC_PERIOD - 1u);
                if (ph == 0u) {
                    cyc_tag = pc.x.v[0];
                } else if (ph == PM_CYC_LAG && pc.x.v[0] == cyc_tag) {
                    nj = (nj + PM_CYC_BUMP) & (PM_TAB_SZ - 1u);
                    esc |= PM_FLAG_ESCAPED;
                }
                if (st == 2u) {
                    c_mid = a;
                    pf_mid = pf;
                    have_mid = true;
                }
                if (have_mid && st >= 5u && (pc.x.v[0] & test_dp_mask) == 0u) {
                    step_t = st;
                    uint32_t rec_flags = esc
                        | ((nneg & 1u) ? PM_FLAG_NEG_BIT : 0u)
                        | ((nrot & 3u) << PM_FLAG_ROT_SHIFT);
                    pack_pm_rec<NL>(rec_t, pc.x, pc.y, seed_t, st, rec_flags, nrot);
                    break;
                }
                j = nj;
            }
            if (step_t == 0u) {
                std::fprintf(stderr, "[FAIL] %s failed generating blind collision table DP\n", T::NAME);
                return false;
            }
        }
        // Choose d_blind so seed_q's initial point is a non-trivial conjugate of pf_mid.
        const uint32_t init_rot = T::HAS_GLV6 ? 2u : 0u;
        const uint32_t init_neg = 1u;
        Scalar32<NL> a0q{}, b0q{};
        pm_walk_start_scalars<T>(seed_q, true, a0q, b0q);
        Scalar32<NL> c_conj = apply_orbit_scalar<T>(c_mid, init_neg, init_rot);
        Scalar32<NL> d_blind = scalar_mul<T>(scalar_sub<T>(c_conj, a0q), scalar_inv<T>(b0q));
        EcPt32<NL> Qb_f = ec_mul32<T>(G32, d_blind);
        Fe32<NL> qbx_c = F::from_field(Qb_f.x);
        Fe32<NL> qby_c = F::from_field(Qb_f.y);
        // Verify seed_q genuinely lands at pf_mid at step 0 and hits the same DP at step_t - 2.
        const uint32_t step_q = step_t - 2u;
        EcPt32<NL> qpf{}, qpc{};
        uint32_t qflags = 0u, qrot = 0u;
        if (!pm_replay_walk<T>(seed_q, true, Qb_f, tab_pt.data(), tab_sc.data(), step_q, test_dp_mask,
                               &qpf, &qpc, nullptr, nullptr, &qflags, &qrot)) {
            std::fprintf(stderr, "[FAIL] %s blind Q-walk did not hit expected DP at step %u\n",
                         T::NAME, step_q);
            return false;
        }
        PrimeMidDpRec rec_q{};
        pack_pm_rec<NL>(rec_q, qpc.x, qpc.y, seed_q, step_q, qflags, qrot);
        if (std::memcmp(rec_t.x, rec_q.x, sizeof(rec_t.x)) != 0 ||
            std::memcmp(rec_t.y, rec_q.y, sizeof(rec_t.y)) != 0) {
            std::fprintf(stderr, "[FAIL] %s blind collision DP coords mismatch\n", T::NAME);
            return false;
        }

        // Write two temp PMD3 shards in an isolated mkdtemp directory (+ decoy records) and run blind solve_shards!
        char dir_tmpl[] = "/tmp/pm_selftest_XXXXXX";
        const char* tmp_dir = ::mkdtemp(dir_tmpl);
        if (!tmp_dir) {
            std::fprintf(stderr, "[FAIL] %s mkdtemp failed: %s\n", T::NAME, std::strerror(errno));
            return false;
        }
        const std::string p_tab = std::string(tmp_dir) + "/tab.pmdp";
        const std::string p_q   = std::string(tmp_dir) + "/q.pmdp";
        auto cleanup_tmp = [&]() {
            std::remove(p_tab.c_str());
            std::remove(p_q.c_str());
            ::rmdir(tmp_dir);
        };
        std::string err;
        Fe32<NL> zfe = fe32_zero<NL>();
        std::vector<PrimeMidDpRec> t_recs = {t_rec, rec_t};
        std::vector<PrimeMidDpRec> q_recs = {rec_q};
        bool ok = write_pm_dp_file<CID>(p_tab, false, test_dp_bits, tseed, zfe, zfe, t_recs, err)
               && write_pm_dp_file<CID>(p_q, true, test_dp_bits, tseed, qbx_c, qby_c, q_recs, err);
        if (!ok) {
            cleanup_tmp();
            std::fprintf(stderr, "[FAIL] %s writing temp PMD3 shards: %s\n", T::NAME, err.c_str());
            return false;
        }

        // Blind solve: solver receives ONLY Qb_f and the two PMD3 shard paths!
        Scalar32<NL> d_found{};
        int rc = solve_shards<CID>(qbx_c, qby_c, Qb_f, {p_tab, p_q}, d_found, err);
        if (rc != 0 || !scalar_eq<NL>(d_found, d_blind) ||
            !fe32_eq(ec_mul32<T>(G32, d_found).x, Qb_f.x) ||
            !fe32_eq(ec_mul32<T>(G32, d_found).y, Qb_f.y)) {
            cleanup_tmp();
            std::fprintf(stderr, "[FAIL] %s blind solve failed (rc=%d, err=%s)\n",
                         T::NAME, rc, err.c_str());
            return false;
        }

        // Rejection checks: wrong Q, wrong table_seed, wrong curve_id, tampered header & record CRC
        PrimeMidFileHeader dummy_hdr{};
        std::vector<PrimeMidDpRec> dummy_recs;
        if (read_pm_dp_file<CID>(p_q, qx_c, qy_c, true, true, tseed, dummy_hdr, dummy_recs, err)) {
            cleanup_tmp();
            std::fprintf(stderr, "[FAIL] %s wrong Q was not rejected\n", T::NAME);
            return false;
        }
        if (read_pm_dp_file<CID>(p_q, qbx_c, qby_c, true, true, tseed ^ 1ULL, dummy_hdr, dummy_recs, err)) {
            cleanup_tmp();
            std::fprintf(stderr, "[FAIL] %s wrong table_seed was not rejected\n", T::NAME);
            return false;
        }
        constexpr int OTHER_CID = (CID + 1) % 5;
        Fe32<CurveTraits<OTHER_CID>::NL> o_qx{}, o_qy{};
        if (read_pm_dp_file<OTHER_CID>(p_tab, o_qx, o_qy, false, false, 0ULL, dummy_hdr, dummy_recs, err)) {
            cleanup_tmp();
            std::fprintf(stderr, "[FAIL] %s wrong curve_id was not rejected\n", T::NAME);
            return false;
        }
        // Tamper a byte in the header
        {
            std::FILE* fp = std::fopen(p_q.c_str(), "r+b");
            uint8_t b = 0u;
            bool rw_ok = fp && std::fseek(fp, 20, SEEK_SET) == 0 && std::fread(&b, 1, 1, fp) == 1;
            b ^= 0x40u;
            rw_ok = rw_ok && std::fseek(fp, 20, SEEK_SET) == 0 && std::fwrite(&b, 1, 1, fp) == 1;
            if (fp) std::fclose(fp);
            if (!rw_ok || read_pm_dp_file<CID>(p_q, qbx_c, qby_c, true, true, tseed, dummy_hdr, dummy_recs, err)) {
                cleanup_tmp();
                std::fprintf(stderr, "[FAIL] %s tampered header was not rejected\n", T::NAME);
                return false;
            }
            // Restore header, tamper record byte
            fp = std::fopen(p_q.c_str(), "r+b");
            b ^= 0x40u;
            rw_ok = fp && std::fseek(fp, 20, SEEK_SET) == 0 && std::fwrite(&b, 1, 1, fp) == 1;
            rw_ok = rw_ok && std::fseek(fp, static_cast<long>(sizeof(PrimeMidFileHeader)), SEEK_SET) == 0
                          && std::fread(&b, 1, 1, fp) == 1;
            b ^= 0x01u;
            rw_ok = rw_ok && std::fseek(fp, static_cast<long>(sizeof(PrimeMidFileHeader)), SEEK_SET) == 0
                          && std::fwrite(&b, 1, 1, fp) == 1;
            if (fp) std::fclose(fp);
            if (!rw_ok || read_pm_dp_file<CID>(p_q, qbx_c, qby_c, true, true, tseed, dummy_hdr, dummy_recs, err)) {
                cleanup_tmp();
                std::fprintf(stderr, "[FAIL] %s tampered record was not rejected\n", T::NAME);
                return false;
            }
        }
        cleanup_tmp();
        (void)pf_mid;
    }

    std::printf("[PASS] %-10s scalar_inv + PMD3 CRC/reject + %s-algebra + 2-cyc-esc + blind-solve OK\n",
                T::NAME, T::HAS_GLV6 ? "GLV6" : "2fold");
    return true;
}

template <int CID>
int run_solve_cmd(const char* qx_hex, const char* qy_hex, const std::vector<std::string>& paths) {
    using T = CurveTraits<CID>;
    Fe32<T::NL> qx_c{}, qy_c{};
    EcPt32<T::NL> Q_f{};
    std::string err;
    if (!validate_target_q<CID>(qx_hex, qy_hex, qx_c, qy_c, Q_f, err)) {
        std::fprintf(stderr, "[FAIL] %s\n", err.c_str());
        return 2;
    }
    Scalar32<T::NL> d_found{};
    int rc = solve_shards<CID>(qx_c, qy_c, Q_f, paths, d_found, err);
    if (rc == 0) {
        std::printf("SOLVED d=0x%s\n", format_hex_scalar<T::NL>(d_found).c_str());
        return 0;
    }
    std::fprintf(stderr, "[%s] %s: %s\n", (rc == 1) ? "INFO" : "FAIL", T::NAME, err.c_str());
    return rc;
}

} // namespace

int main(int argc, char** argv) {
    const std::string cmd = (argc > 1) ? argv[1] : "selftest";

    if (cmd == "selftest") {
        std::mt19937_64 rng(0x5090e1d1c0deULL);
        bool ok = selftest_curve<CID_CURVE125>(rng)
               && selftest_curve<CID_SECP144K1>(rng)
               && selftest_curve<CID_P160>(rng)
               && selftest_curve<CID_BN160>(rng)
               && selftest_curve<CID_P192>(rng);
        return ok ? 0 : 1;
    }

    if (cmd == "walk") {
        if (argc < 5) {
            std::fprintf(stderr,
                "Usage: %s walk <curve125|secp144k1|p160|bn160|p192> <qx_hex|-> <qy_hex|-> [dpb] [steps] [walks] [out.pmdp|-] [table_seed] [seed_offset]\n",
                argv[0]);
            return 2;
        }
        int cid = parse_curve_id(argv[2]);
        const char* qx_hex = argv[3];
        const char* qy_hex = argv[4];
        int dpb = (argc > 5) ? parse_pos_int(argv[5]) : 12;
        int steps = (argc > 6) ? parse_pos_int(argv[6]) : 256;
        int walks = (argc > 7) ? parse_pos_int(argv[7]) : 64;
        const char* out = (argc > 8) ? argv[8] : "-";
        uint64_t table_seed = PM_DEFAULT_TABLE_SEED;
        if (argc > 9 && !parse_u64_arg(argv[9], table_seed)) {
            std::fprintf(stderr, "Invalid table_seed: %s\n", argv[9]);
            return 2;
        }
        uint64_t seed_offset = 0ULL;
        if (argc > 10 && !parse_u64_arg(argv[10], seed_offset)) {
            std::fprintf(stderr, "Invalid seed_offset: %s\n", argv[10]);
            return 2;
        }
        if (cid < 0 || dpb < 1 || dpb > 32 || steps <= 0 || walks <= 0) {
            std::fprintf(stderr, "Invalid walk parameters (dpb in [1,32], steps > 0, walks > 0)\n");
            return 2;
        }
        switch (cid) {
            case CID_CURVE125:  return run_walk_cmd<CID_CURVE125>(qx_hex, qy_hex, dpb, steps, walks, out, table_seed, seed_offset);
            case CID_SECP144K1: return run_walk_cmd<CID_SECP144K1>(qx_hex, qy_hex, dpb, steps, walks, out, table_seed, seed_offset);
            case CID_P160:      return run_walk_cmd<CID_P160>(qx_hex, qy_hex, dpb, steps, walks, out, table_seed, seed_offset);
            case CID_BN160:     return run_walk_cmd<CID_BN160>(qx_hex, qy_hex, dpb, steps, walks, out, table_seed, seed_offset);
            case CID_P192:      return run_walk_cmd<CID_P192>(qx_hex, qy_hex, dpb, steps, walks, out, table_seed, seed_offset);
        }
    }

    if (cmd == "solve") {
        if (argc < 6) {
            std::fprintf(stderr,
                "Usage: %s solve <curve125|secp144k1|p160|bn160|p192> <qx_hex> <qy_hex> <shard1.pmdp> [shard2.pmdp ...]\n",
                argv[0]);
            return 2;
        }
        int cid = parse_curve_id(argv[2]);
        if (cid < 0) {
            std::fprintf(stderr, "Unknown curve: %s\n", argv[2]);
            return 2;
        }
        std::vector<std::string> paths;
        for (int i = 5; i < argc; ++i) {
            paths.emplace_back(argv[i]);
        }
        switch (cid) {
            case CID_CURVE125:  return run_solve_cmd<CID_CURVE125>(argv[3], argv[4], paths);
            case CID_SECP144K1: return run_solve_cmd<CID_SECP144K1>(argv[3], argv[4], paths);
            case CID_P160:      return run_solve_cmd<CID_P160>(argv[3], argv[4], paths);
            case CID_BN160:     return run_solve_cmd<CID_BN160>(argv[3], argv[4], paths);
            case CID_P192:      return run_solve_cmd<CID_P192>(argv[3], argv[4], paths);
        }
    }

    std::fprintf(stderr, "Usage: %s [selftest|walk|solve] [args...]\n", argv[0]);
    return 2;
}
