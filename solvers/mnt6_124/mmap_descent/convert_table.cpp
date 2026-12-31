#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <string>
#include <vector>
#include <fstream>
#include <iostream>
#include <unistd.h>

struct ColRec {
    uint32_t ell;
    uint32_t r_a;
    uint32_t r_z;
    uint8_t  side;
    uint8_t  pad[3];
};
static_assert(sizeof(ColRec) == 16, "ColRec must be 16 bytes");

struct Slot {
    uint32_t ell;      // 0 == empty
    uint32_t r_a;
    uint32_t r_z;
    uint32_t side;     // 0 = g, 1 = f
    uint64_t vlog_lo;
    uint64_t vlog_hi;
};
static_assert(sizeof(Slot) == 32, "Slot must be 32 bytes");

struct Header {
    char     magic[8];     // "MNT6HT01"
    uint32_t version;      // 1
    uint32_t n_sm;         // 3
    uint64_t n_known;
    uint64_t n_slots;
    uint32_t n_g_known;
    uint32_t n_f_known;
    uint32_t max_ell_g;
    uint32_t max_ell_f;
    uint64_t r_lo;
    uint64_t r_hi;
    uint64_t sm_vlogs[6];  // 3 * (lo, hi)
    uint8_t  pad[4096 - 112];
};
static_assert(sizeof(Header) == 4096, "Header must be 4096 bytes");

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline uint64_t hash_key(uint32_t side, uint32_t ell, uint32_t r_a, uint32_t r_z) {
    uint64_t k0 = (uint64_t(ell) << 32) | uint64_t(r_a);
    uint64_t k1 = (uint64_t(r_z) << 1) | uint64_t(side & 1U);
    return splitmix64(k0 ^ splitmix64(k1));
}

int main(int argc, char** argv) {
    std::string in_dir = ".";
    std::string out_path;
    bool out_set = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--help" || a == "-h") {
            std::cout << "Usage: convert_table [--dir DIR] [--out FILE]\n"
                         "  DIR  directory holding Raullen Chai's col_map.bin and vlogs.bin (default: .)\n"
                         "  FILE output MNT6HT01 mmap hash table (default: DIR/mnt6_raullen_fb.bin)\n";
            return 0;
        } else if ((a == "--dir" || a == "--out") && i + 1 < argc) {
            if (a == "--dir") in_dir = argv[++i];
            else { out_path = argv[++i]; out_set = true; }
        } else {
            std::cerr << "Unknown or incomplete option: " << a << " (see --help)\n";
            return 2;
        }
    }
    if (!out_set) out_path = in_dir + "/mnt6_raullen_fb.bin";

    auto t0 = std::chrono::steady_clock::now();

    std::string col_path = in_dir + "/col_map.bin";
    std::ifstream fc(col_path, std::ios::binary);
    if (!fc) { std::cerr << "Cannot open " << col_path << "\n"; return 1; }
    uint32_t c_hdr[4] = {};
    fc.read(reinterpret_cast<char*>(c_hdr), 16);
    if (!fc) { std::cerr << "Short header read on " << col_path << "\n"; return 1; }
    if (c_hdr[0] != 0x434D4150U) { std::cerr << "Invalid magic in " << col_path << "\n"; return 1; }
    uint32_t tot = c_hdr[1];
    if (tot == 0 || tot > (1U << 29)) { std::cerr << "Invalid col count in " << col_path << ": " << tot << "\n"; return 1; }
    std::vector<ColRec> cols(tot);
    fc.read(reinterpret_cast<char*>(cols.data()), size_t(tot) * sizeof(ColRec));
    if (!fc) { std::cerr << "Short read on " << col_path << "\n"; return 1; }
    fc.close();

    std::string vlog_path = in_dir + "/vlogs.bin";
    std::ifstream fv(vlog_path, std::ios::binary);
    if (!fv) { std::cerr << "Cannot open " << vlog_path << "\n"; return 1; }
    uint32_t v_hdr[4] = {};
    fv.read(reinterpret_cast<char*>(v_hdr), 16);
    if (!fv) { std::cerr << "Short header read on " << vlog_path << "\n"; return 1; }
    if (v_hdr[0] != 0x564C4F47U) { std::cerr << "Invalid magic in " << vlog_path << "\n"; return 1; }
    if (v_hdr[1] != tot || v_hdr[2] != 3) {
        std::cerr << "Header mismatch: tot=" << v_hdr[1] << " vs " << tot << ", n_sm=" << v_hdr[2] << "\n";
        return 1;
    }
    uint32_t n_known_hdr = v_hdr[3];
    if (n_known_hdr == 0 || n_known_hdr > tot) {
        std::cerr << "Invalid n_known header value: " << n_known_hdr << " (tot=" << tot << ")\n";
        return 1;
    }
    uint64_t sm_vlogs[6];
    fv.read(reinterpret_cast<char*>(sm_vlogs), 48);
    std::vector<uint8_t> known(tot);
    fv.read(reinterpret_cast<char*>(known.data()), tot);
    std::vector<uint64_t> vlogs(size_t(tot) * 2);
    fv.read(reinterpret_cast<char*>(vlogs.data()), size_t(tot) * 16);
    if (!fv) { std::cerr << "Short read on " << vlog_path << "\n"; return 1; }
    fv.close();

    auto t1 = std::chrono::steady_clock::now();

    uint64_t n_slots = 1;
    uint64_t target = (uint64_t(n_known_hdr) * 4ULL) / 3ULL + 1;
    const uint64_t MAX_SLOTS = 1ULL << 31;
    while (n_slots < target) {
        if (n_slots >= MAX_SLOTS) { std::cerr << "Table too large for n_known=" << n_known_hdr << "\n"; return 1; }
        n_slots <<= 1;
    }
    uint64_t mask = n_slots - 1;

    std::vector<Slot> table(n_slots);
    std::memset(table.data(), 0, n_slots * sizeof(Slot));

    uint64_t inserted = 0, dup_same = 0, dup_conflict = 0, total_probes = 0;
    uint32_t max_probe = 0;
    uint32_t n_g = 0, n_f = 0, max_ell_g = 0, max_ell_f = 0;

    for (uint32_t i = 0; i < tot; ++i) {
        if (!known[i]) continue;
        const ColRec& c = cols[i];
        if (c.ell == 0) {
            std::cerr << "FATAL: known entry " << i << " has ell=0 (reserved empty-slot sentinel)\n";
            return 2;
        }
        if (c.side > 1) {
            std::cerr << "FATAL: known entry " << i << " has invalid side=" << unsigned(c.side) << " (expected 0 or 1)\n";
            return 2;
        }
        uint64_t vlo = vlogs[size_t(i) * 2];
        uint64_t vhi = vlogs[size_t(i) * 2 + 1];
        uint64_t idx = hash_key(c.side, c.ell, c.r_a, c.r_z) & mask;
        uint32_t probes = 1;
        bool placed = false;
        for (uint64_t step = 0; step < n_slots; ++step) {
            Slot& s = table[idx];
            if (s.ell == 0) {
                s.ell = c.ell;
                s.r_a = c.r_a;
                s.r_z = c.r_z;
                s.side = c.side;
                s.vlog_lo = vlo;
                s.vlog_hi = vhi;
                ++inserted;
                if (c.side == 0) { ++n_g; if (c.ell > max_ell_g) max_ell_g = c.ell; }
                else             { ++n_f; if (c.ell > max_ell_f) max_ell_f = c.ell; }
                placed = true;
                break;
            }
            if (s.ell == c.ell && s.r_a == c.r_a && s.r_z == c.r_z && s.side == c.side) {
                if (s.vlog_lo == vlo && s.vlog_hi == vhi) ++dup_same;
                else ++dup_conflict;
                placed = true;
                break;
            }
            idx = (idx + 1) & mask;
            ++probes;
        }
        if (!placed) {
            std::cerr << "FATAL: hash table full (n_known header understated unique entries)\n";
            return 2;
        }
        total_probes += probes;
        if (probes > max_probe) max_probe = probes;
    }

    if (dup_conflict > 0) {
        std::cerr << "FATAL: " << dup_conflict << " conflicting duplicate keys!\n";
        return 2;
    }
    if (inserted == 0) {
        std::cerr << "FATAL: zero known entries inserted!\n";
        return 2;
    }
    if (inserted >= n_slots) {
        std::cerr << "FATAL: hash table 100% full (inserted=" << inserted << " >= n_slots=" << n_slots << ")\n";
        return 2;
    }
    if (inserted + dup_same != uint64_t(n_known_hdr)) {
        std::cerr << "WARNING: inserted+dup_same=" << (inserted + dup_same)
                  << " differs from vlogs header n_known=" << n_known_hdr << "\n";
    }

    auto t2 = std::chrono::steady_clock::now();

    Header hdr{};
    std::memcpy(hdr.magic, "MNT6HT01", 8);
    hdr.version = 1;
    hdr.n_sm = 3;
    hdr.n_known = inserted;
    hdr.n_slots = n_slots;
    hdr.n_g_known = n_g;
    hdr.n_f_known = n_f;
    hdr.max_ell_g = max_ell_g;
    hdr.max_ell_f = max_ell_f;
    hdr.r_lo = 0x6e64e13b4e5969b7ULL;
    hdr.r_hi = 0x0e9a93c834234c24ULL;
    std::memcpy(hdr.sm_vlogs, sm_vlogs, 48);

    std::string tmp_path = out_path + "." + std::to_string(getpid()) + ".tmp";
    std::ofstream fo(tmp_path, std::ios::binary | std::ios::trunc);
    if (!fo) { std::cerr << "Cannot open " << tmp_path << " for writing\n"; return 1; }
    fo.write(reinterpret_cast<const char*>(&hdr), sizeof(Header));
    fo.write(reinterpret_cast<const char*>(table.data()), n_slots * sizeof(Slot));
    fo.flush();
    fo.close();
    if (!fo) {
        std::cerr << "Write error on " << tmp_path << "\n";
        std::remove(tmp_path.c_str());
        return 1;
    }
    if (std::rename(tmp_path.c_str(), out_path.c_str()) != 0) {
        std::cerr << "Failed to rename " << tmp_path << " -> " << out_path << "\n";
        std::remove(tmp_path.c_str());
        return 1;
    }

    auto t3 = std::chrono::steady_clock::now();
    auto secs = [](auto a, auto b) {
        return std::chrono::duration<double>(b - a).count();
    };
    double load = 100.0 * double(inserted) / double(n_slots);
    double avg_probe = double(total_probes) / double(inserted);
    uint64_t fsize = sizeof(Header) + n_slots * sizeof(Slot);

    std::printf("Built %s (%.2f MiB)\n", out_path.c_str(), double(fsize) / (1024.0 * 1024.0));
    std::printf("  inserted=%llu (expected=%u), g=%u (max_ell=%u), f=%u (max_ell=%u)\n",
                (unsigned long long)inserted, n_known_hdr, n_g, max_ell_g, n_f, max_ell_f);
    std::printf("  slots=%llu (load=%.2f%%), avg_probe=%.3f, max_probe=%u, dup_same=%llu\n",
                (unsigned long long)n_slots, load, avg_probe, max_probe, (unsigned long long)dup_same);
    std::printf("  timing: read=%.2fs, build=%.2fs, write=%.2fs, total=%.2fs\n",
                secs(t0, t1), secs(t1, t2), secs(t2, t3), secs(t0, t3));
    return 0;
}
