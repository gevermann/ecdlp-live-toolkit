#!/usr/bin/env python3
"""Verify sm_folded_3(a, b) and sm_contrib(a, b) directly from (a0, a1) on all 1,000 verify_rels.bin."""
from __future__ import annotations
import struct, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mnt6_algebra as m6

N = m6.R
OM = m6.OMEGA6
import os

# Raullen table directory; override with MNT6_RAULLEN_DIR
TABLE = Path(os.environ.get("MNT6_RAULLEN_DIR", str(Path(__file__).resolve().parents[3] / "data" / "tables" / "mnt6_124")))


def _worker(chunk):
    ok_sm = 0
    ok_rel = 0
    bad = []
    for idx, a0, a1, sms_stored, ideal_sum, sm_vlogs in chunk:
        pred = m6.sm_folded_3(a0, a1)
        if pred == sms_stored:
            ok_sm += 1
        acc = (ideal_sum + pred[0] * sm_vlogs[0] + pred[1] * sm_vlogs[1] + pred[2] * sm_vlogs[2]) % N
        if acc == 0:
            ok_rel += 1
        else:
            bad.append(idx)
    return ok_sm, ok_rel, bad


def main():
    t0 = time.time()
    with open(TABLE / "vlogs.bin", "rb") as fv:
        magic, tot, n_sm, n_known = struct.unpack("<4I", fv.read(16))
        sm_vlogs = tuple((hi << 64) | lo for lo, hi in (struct.unpack("<2Q", fv.read(16)) for _ in range(n_sm)))
        assert sm_vlogs == m6.SM_VLOGS
        fv.read(tot)
        vraw = fv.read(tot * 16)

    items = []
    with open(TABLE / "verify_rels.bin", "rb") as fp:
        magic, n_rels, n_sm, _ = struct.unpack("<4I", fp.read(16))
        for i in range(n_rels):
            a0 = struct.unpack("<3q", fp.read(24))
            a1 = struct.unpack("<3q", fp.read(24))
            (ne,) = struct.unpack("<I", fp.read(4))
            ents = [struct.unpack("<Ihh", fp.read(8)) for _ in range(ne)]
            sms = tuple((hi << 64) | lo for lo, hi in (struct.unpack("<2Q", fp.read(16)) for _ in range(n_sm)))
            acc = 0
            for col, c0, c1 in ents:
                lo, hi = struct.unpack_from("<2Q", vraw, col * 16)
                acc = (acc + (c0 + c1 * OM) * ((hi << 64) | lo)) % N
            items.append((i, a0, a1, sms, acc, sm_vlogs))

    n_workers = 24
    chunks = [items[k::n_workers] for k in range(n_workers)]
    tot_sm = tot_rel = 0
    bad_all = []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for ok_sm, ok_rel, bad in pool.map(_worker, chunks):
            tot_sm += ok_sm
            tot_rel += ok_rel
            bad_all.extend(bad)
    dt = time.time() - t0
    print(f"[PASS] SM 1000-rel direct verify in {dt:.2f}s (24 workers): "
          f"exact_3col={tot_sm}/{len(items)}, zero_sum_mod_N={tot_rel}/{len(items)}, bad={bad_all[:10]}")
    assert tot_sm == len(items) and tot_rel == len(items), f"SM verification failed: {bad_all[:10]}"


if __name__ == "__main__":
    main()
