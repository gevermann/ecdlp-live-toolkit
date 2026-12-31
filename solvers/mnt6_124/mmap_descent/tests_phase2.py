#!/usr/bin/env python3
"""Phase 2 end-to-end verification & benchmark suite for MNT6-124."""
from __future__ import annotations
import random, struct, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mnt6_algebra as m6
import solve_mnt6 as s6

import os

# Raullen table directory; override with MNT6_RAULLEN_DIR
TABLE_DIR = Path(os.environ.get("MNT6_RAULLEN_DIR", str(Path(__file__).resolve().parents[3] / "data" / "tables" / "mnt6_124")))
HT_PATH = TABLE_DIR / "mnt6_raullen_fb.bin"
N = m6.R
OM = m6.OMEGA6


def _sm_worker(chunk):
    return [m6.sm_contrib(a0, a1, sm_vlogs) for a0, a1, sm_vlogs in chunk]


def main():
    # 1. Cold mmap load timing
    t0 = time.perf_counter()
    tbl = s6.MmapFBTable(HT_PATH)
    t_load_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[1] MmapFBTable open: {t_load_ms:.3f} ms | n_known={tbl.n_known:,}, slots={tbl.n_slots:,}, "
          f"g={tbl.n_g_known:,}, f={tbl.n_f_known:,}")
    assert tbl.sm_vlogs == m6.SM_VLOGS

    # 2. Load raw col_map.bin + vlogs.bin for ground-truth sampling
    with open(TABLE_DIR / "col_map.bin", "rb") as fc:
        _, tot, _, _ = struct.unpack("<4I", fc.read(16))
        col_raw = fc.read(tot * 16)
    with open(TABLE_DIR / "vlogs.bin", "rb") as fv:
        _, vtot, _, n_known = struct.unpack("<4I", fv.read(16))
        assert vtot == tot and n_known == tbl.n_known
        fv.read(48)
        known_raw = fv.read(tot)
        vlog_raw = fv.read(tot * 16)

    rng = random.Random(20261218)
    known_idxs = []
    miss_idxs = []
    while len(known_idxs) < 50000 or len(miss_idxs) < 10000:
        idx = rng.randrange(tot)
        if known_raw[idx]:
            if len(known_idxs) < 50000:
                known_idxs.append(idx)
        else:
            if len(miss_idxs) < 10000:
                miss_idxs.append(idx)

    # 2a. Benchmark canonical O(1) lookup throughput on 50,000 random known keys
    sample_keys = []
    for idx in known_idxs:
        ell, r_a, r_z, side = struct.unpack_from("<IIIB3x", col_raw, idx * 16)
        lo, hi = struct.unpack_from("<2Q", vlog_raw, idx * 16)
        sample_keys.append((side, ell, r_a, r_z, lo | (hi << 64)))

    t0 = time.perf_counter()
    for side, ell, r_a, r_z, expected in sample_keys:
        got = tbl.lookup_canonical(side, ell, r_a, r_z)
        if got != expected:
            raise AssertionError(f"Mismatch on {(side, ell, r_a, r_z)}: got={got} expected={expected}")
    dt_canon = time.perf_counter() - t0
    print(f"[2a] 50,000 random known canonical lookups: 100% match in {dt_canon:.3f}s "
          f"({50000/dt_canon:,.0f} ops/s, {dt_canon/50000*1e6:.2f} us/op)")

    # 2b. Verify C6-rotated queries via tbl.lookup() on 2,000 random known keys
    for side, ell, r_a, r_z, expected in sample_keys[:2000]:
        # Apply Phi^k for random k in 0..5
        k = rng.randrange(6)
        wa, wz = r_a, r_z
        for _ in range(k):
            wa, wz = (1 - wa - wa * wa) % ell, (-wz) % ell
        got = tbl.lookup(side, ell, wa, wz)
        want = (expected * m6.W6_POW[k]) % N
        assert got == want, f"C6-rotated lookup failed for k={k}: got={got} want={want}"
    print("[2b] 2,000 random C6-rotated lookups (Phi^k -> W6_POW[k] phase): 100% exact match")

    # 2c. Verify 10,000 unknown ideals return None
    for idx in miss_idxs:
        ell, r_a, r_z, side = struct.unpack_from("<IIIB3x", col_raw, idx * 16)
        assert tbl.lookup_canonical(side, ell, r_a, r_z) is None
    print("[2c] 10,000 random unknown ideals: 100% MISS (None)")

    # 3. End-to-end 1,000 verify_rels.bin using ONLY MmapFBTable + sm_contrib (NO vlogs.bin, NO stored SMs!)
    rels = []
    with open(TABLE_DIR / "verify_rels.bin", "rb") as fp:
        _, n_rels, n_sm, _ = struct.unpack("<4I", fp.read(16))
        for _ in range(n_rels):
            a0 = struct.unpack("<3q", fp.read(24))
            a1 = struct.unpack("<3q", fp.read(24))
            (ne,) = struct.unpack("<I", fp.read(4))
            ents = [struct.unpack("<Ihh", fp.read(8)) for _ in range(ne)]
            fp.read(n_sm * 16)  # intentionally ignore stored SMs!
            rels.append((a0, a1, ents))

    t0 = time.perf_counter()
    ideal_sums = []
    total_ideal_lookups = 0
    for a0, a1, ents in rels:
        acc = 0
        for col, c0, c1 in ents:
            ell, r_a, r_z, side = struct.unpack_from("<IIIB3x", col_raw, col * 16)
            v = tbl.lookup_canonical(side, ell, r_a, r_z)
            assert v is not None, f"Missing ideal col={col}"
            acc = (acc + (c0 + c1 * OM) * v) % N
            total_ideal_lookups += 1
        ideal_sums.append(acc)
    dt_fb = time.perf_counter() - t0

    sm_jobs = [(a0, a1, tbl.sm_vlogs) for a0, a1, _ in rels]
    n_workers = 24
    chunks = [sm_jobs[k::n_workers] for k in range(n_workers)]
    sm_dots_by_chunk = []
    t1 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        sm_dots_by_chunk = list(pool.map(_sm_worker, chunks))
    sm_dots = [0] * len(rels)
    for k, ch in enumerate(sm_dots_by_chunk):
        for j, val in enumerate(ch):
            sm_dots[k + j * n_workers] = val
    dt_sm = time.perf_counter() - t1

    ok = sum(1 for acc, smd in zip(ideal_sums, sm_dots) if (acc + smd) % N == 0)
    print(f"[3] End-to-end 1,000 verify_rels (MmapFBTable + sm_contrib, zero vlogs.bin/stored SMs): "
          f"{ok}/{len(rels)} PASS (fb={dt_fb*1e3:.1f}ms for {total_ideal_lookups:,} lookups, sm={dt_sm:.2f}s)")
    assert ok == len(rels)
    tbl.close()

    # 4. Persistent serve mode end-to-end smoke test
    t_start = time.perf_counter()
    proc = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve().parent / "solve_mnt6.py"),
         "serve", "--table", str(HT_PATH)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    ready_line = proc.stdout.readline().strip()
    t_ready_ms = (time.perf_counter() - t_start) * 1000.0
    assert ready_line == "ready", f"Expected 'ready', got {ready_line!r}"

    def ask(cmd: str) -> tuple[str, float]:
        t = time.perf_counter()
        proc.stdin.write(cmd + "\n")
        proc.stdin.flush()
        resp = proc.stdout.readline().strip()
        return resp, (time.perf_counter() - t) * 1000.0

    r_ping, dt_ping = ask("PING")
    assert r_ping == "PONG"
    r_info, dt_info = ask("INFO")
    assert "n_known=24623467" in r_info

    # Test canonical + C6-rotated LOOKUP + MISS
    s0, e0, wa0, wz0, exp0 = sample_keys[0]
    r_lk1, dt_lk1 = ask(f"LOOKUP {s0} {e0} {wa0} {wz0}")
    assert int(r_lk1, 16) == exp0
    wa1, wz1 = (1 - wa0 - wa0 * wa0) % e0, (-wz0) % e0
    r_lk2, _ = ask(f"LOOKUP {s0} {e0} {wa1} {wz1}")
    assert int(r_lk2, 16) == (exp0 * OM) % N
    m_ell, m_ra, m_rz, m_side = struct.unpack_from("<IIIB3x", col_raw, miss_idxs[0] * 16)
    r_miss, _ = ask(f"LOOKUP {m_side} {m_ell} {m_ra} {m_rz}")
    assert r_miss == "MISS"

    # Test SM command on rel[0]
    a0, a1, _ = rels[0]
    r_sm, dt_sm_cmd = ask(f"SM {a0[0]} {a0[1]} {a0[2]} {a1[0]} {a1[1]} {a1[2]}")
    sm_parts = [int(x, 16) for x in r_sm.split()]
    assert len(sm_parts) == 4 and sm_parts[3] == sm_dots[0]

    # Test STAGE5A on real curve point Q = 12345 * G
    Q = m6.ec_mul(12345, (m6.GX, m6.GY))
    r_5a, dt_5a = ask(f"STAGE5A {Q[0]:x} {Q[1]:x}")
    assert r_5a.startswith("OK bits_g="), f"Unexpected STAGE5A response: {r_5a}"

    # Test PreServer raw 'Qx Qy' hook rejects off-curve points cleanly
    r_pre, dt_pre = ask("1 2")
    assert r_pre.startswith("ERR "), f"Expected ERR on off-curve point, got: {r_pre}" 

    # Clean QUIT
    proc.stdin.write("QUIT\n")
    proc.stdin.flush()
    rc = proc.wait(timeout=5)
    stderr_out = proc.stderr.read()
    assert rc == 0 and stderr_out == "", f"serve exit rc={rc}, stderr={stderr_out!r}"

    print(f"[4] serve mode smoke test PASS: startup_to_ready={t_ready_ms:.1f}ms, "
          f"PING={dt_ping:.2f}ms, LOOKUP={dt_lk1:.2f}ms, SM={dt_sm_cmd:.1f}ms, STAGE5A={dt_5a:.1f}ms")
    print(f"    INFO    -> {r_info}")
    print(f"    STAGE5A -> {r_5a[:110]}...")


if __name__ == "__main__":
    main()
