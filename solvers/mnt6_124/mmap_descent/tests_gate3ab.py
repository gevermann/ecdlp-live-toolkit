#!/usr/bin/env python3
import struct, time
import mnt6_algebra as m6
import solve_mnt6 as s6
import descent_engine as de

import os
from pathlib import Path

# Raullen table directory; override with MNT6_RAULLEN_DIR
TABLE = os.environ.get("MNT6_RAULLEN_DIR", str(Path(__file__).resolve().parents[3] / "data" / "tables" / "mnt6_124"))
HT = os.environ.get("MNT6_TABLE", f"{TABLE}/mnt6_raullen_fb.bin")
tbl = s6.MmapFBTable(HT)
dlib = de.DescentLib(HT)
N, OM = m6.R, m6.OMEGA6

# Gate 3A: Verify factor_elem_ideals_exact on 50 real verify_rels.bin relations (including all e>=2 powers!)
t0 = time.perf_counter()
ok_3a = 0
with open(f"{TABLE}/verify_rels.bin", "rb") as fp:
    _, n_rels, n_sm, _ = struct.unpack("<4I", fp.read(16))
    for i in range(50):
        a0 = struct.unpack("<3q", fp.read(24))
        a1 = struct.unpack("<3q", fp.read(24))
        (ne,) = struct.unpack("<I", fp.read(4))
        fp.read(ne * 8 + n_sm * 16)
        ng, nf = m6.eval_norms(a0, a1)
        pe_g = dlib.factor_smooth(ng, 33)
        pe_f = dlib.factor_smooth(nf, 32)
        assert pe_g is not None and pe_f is not None, f"factor_smooth failed on rel {i}"
        gid = de.factor_elem_ideals_exact(0, a0, a1, pe_g)
        fid = de.factor_elem_ideals_exact(1, a0, a1, pe_f)
        assert gid is not None and fid is not None, f"ideal factor failed on rel {i}"
        acc = m6.sm_contrib(a0, a1, tbl.sm_vlogs)
        for key, jp, e in gid:
            v = tbl.lookup_canonical(*key)
            assert v is not None, f"missing g key {key}"
            acc = (acc + e * m6.W6_POW[jp] * v) % N
        for key, jp, e in fid:
            v = tbl.lookup_canonical(*key)
            assert v is not None, f"missing f key {key}"
            acc = (acc - e * m6.W6_POW[jp] * v) % N
        assert acc == 0, f"rel {i} sum != 0 mod R!"
        ok_3a += 1
print(f"[PASS] Gate 3A: {ok_3a}/50 verify_rels reconstructed purely from (a0, a1) in {time.perf_counter()-t0:.2f}s!", flush=True)

# Gate 3B: Self-descend a known 31-bit g-side ideal WITHOUT reading its table entry!
with open(f"{TABLE}/col_map.bin", "rb") as fc:
    _, tot, _, _ = struct.unpack("<4I", fc.read(16))
    fc.seek(16 + (16256881 - 500) * 16)
    for _ in range(500):
        ell, wl, rl, side = struct.unpack("<IIIB3x", fc.read(16))
        v = tbl.lookup_canonical(side, ell, wl, rl)
        if side == 0 and ell > (1 << 30) and v is not None:
            target_key = (side, ell, wl, rl)
            true_vlog = v
            break

print(f"\n[Gate 3B] Self-descending known 31b ideal {target_key} (true_vlog={hex(true_vlog)})...", flush=True)
solver = de.DescentSolver(tbl, dlib, n_threads=28, verbose=True)
t1 = time.perf_counter()
got_vlog = solver.descend_ideal(target_key, force_descend=True)
dt = time.perf_counter() - t1
print(f"[Gate 3B] descended={hex(got_vlog)} in {dt:.2f}s | match={got_vlog == true_vlog} | stats={solver.stats}", flush=True)
assert got_vlog == true_vlog, f"VLOG MISMATCH: got {hex(got_vlog)} != true {hex(true_vlog)}"
print("[PASS] Gate 3B: Stage 5b + 5c self-descent matched table vlog BIT-FOR-BIT!", flush=True)
