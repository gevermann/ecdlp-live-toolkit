#!/usr/bin/env python3
"""Phase 1 gates for Raullen-tower MNT6-124 algebra.

Gate 1A: mnt6_algebra.selftest (Tate + C6) — invoked separately.
Gate 1B: every col_map.bin entry is already C6-canonical under our canon_orbit_c6,
         and our orbit of each entry stays inside the same canonical key.
Gate 1C: verify_rels.bin 1000/1000 with published SM_vlog (re-implements Raullen check
         using our OMEGA6 / N), plus optional SM coordinate reconstruction probe.
"""
from __future__ import annotations
import argparse, struct, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mnt6_algebra as m6

import os

# Raullen table directory (col_map.bin, vlogs.bin, verify_rels.bin); override with MNT6_RAULLEN_DIR
TABLE = Path(os.environ.get("MNT6_RAULLEN_DIR", str(Path(__file__).resolve().parents[3] / "data" / "tables" / "mnt6_124")))
N = m6.R
OMEGA6 = m6.OMEGA6
MAGIC_VLOGS = 0x564C4F47
MAGIC_COLMAP = 0x434D4150
MAGIC_VERIFY = 0x56524631


def load_col_map(path: Path):
    data = path.read_bytes()
    magic, tot, n_sm, _ = struct.unpack_from("<4I", data, 0)
    assert magic == MAGIC_COLMAP and n_sm == 3
    entries = []
    off = 16
    for i in range(tot):
        p, ra, rz, side, ob, c2, pad = struct.unpack_from("<III4B", data, off)
        off += 16
        entries.append((p, ra, rz, side, ob, c2))
    return entries


def gate_1b(col_map_path: Path, sample_limit: int | None = None, known_mask: bytes | None = None):
    """Check that every *known* col_map representative is C6-canonical under our Phi.

    Unknown columns (known_mask[i]==0) are placeholders and may not satisfy the
    degree-1 root equations; Gate 1B only scores known ideals (n_known=24,623,467).
    """
    t0 = time.time()
    entries = load_col_map(col_map_path)
    n = len(entries) if sample_limit is None else min(sample_limit, len(entries))
    bad_canon = 0
    bad_poly = 0
    checked = 0
    key_to_cols = {}
    for i in range(n):
        if known_mask is not None and known_mask[i] == 0:
            continue
        p, ra, rz, side, ob, c2 = entries[i]
        if p < 2:
            continue
        # poly root checks
        if (ra * ra * ra + ra * ra - 2 * ra - 1) % p != 0:
            bad_poly += 1
            continue
        if side == 0:
            if (rz * rz - m6.M_PARAM) % p != 0:
                bad_poly += 1
                continue
        else:
            if (pow(rz, 4, p) - 8 * pow(rz, 2, p) + 17) % p != 0:
                bad_poly += 1
                continue
        key, j = m6.canon_orbit_c6(side, p, ra, rz)
        if key != (side, p, ra, rz) or j != 0:
            # entry should already be the lex-min orbit rep => j_pos==0 and key roots match
            bad_canon += 1
        else:
            key_to_cols.setdefault(key, []).append(i)
        checked += 1
        if checked % 2_000_000 == 0:
            print(f"  ...1B scanned {checked:,}/{n:,}", flush=True)
    dt = time.time() - t0
    print(
        f"[Gate 1B] scanned={checked:,} bad_poly={bad_poly} bad_canon={bad_canon} "
        f"unique_canon_keys={len(key_to_cols):,} in {dt:.1f}s",
        flush=True,
    )
    ok = bad_poly == 0 and bad_canon == 0
    return ok, key_to_cols, entries


def gate_1c(table_dir: Path):
    """Re-verify 1000/1000 relations using our N/OMEGA6 (must match Raullen)."""
    vpath = table_dir / "vlogs.bin"
    cpath = table_dir / "col_map.bin"
    rpath = table_dir / "verify_rels.bin"
    with open(vpath, "rb") as fv:
        magic_v, tot_cols_v, n_sm_v, n_known = struct.unpack("<4I", fv.read(16))
        assert magic_v == MAGIC_VLOGS and n_sm_v == 3
        sm_vlogs = [(hi << 64) | lo for lo, hi in (struct.unpack("<2Q", fv.read(16)) for _ in range(n_sm_v))]
        known_mask = fv.read(tot_cols_v)
        vlogs_raw = fv.read(tot_cols_v * 16)
    print(f"[Gate 1C] SM_vlog = {[hex(x) for x in sm_vlogs]}", flush=True)
    # cross-check published constants
    expected = [
        0xBA99288255062F53D7B8BB7FB68BA16,
        0x53C517D6EA901CAE5DC3DF8D40E54E2,
        0x3DF28D12D1683E574EB4CAA17D59F0D,
    ]
    for i, (got, exp) in enumerate(zip(sm_vlogs, expected)):
        assert got == exp, f"SM_vlog[{i}] mismatch: {hex(got)} != {hex(exp)}"
    print("[Gate 1C] SM_vlog matches Raullen README constants.", flush=True)

    with open(rpath, "rb") as fp:
        magic, n_rels, n_sm, _ = struct.unpack("<4I", fp.read(16))
        assert magic == MAGIC_VERIFY and n_sm == 3
        failed = []
        for i in range(n_rels):
            _a0 = struct.unpack("<3q", fp.read(24))
            _a1 = struct.unpack("<3q", fp.read(24))
            (ne,) = struct.unpack("<I", fp.read(4))
            ents = [struct.unpack("<Ihh", fp.read(8)) for _ in range(ne)]
            sms = [(hi << 64) | lo for lo, hi in (struct.unpack("<2Q", fp.read(16)) for _ in range(n_sm))]
            acc = 0
            for j in range(n_sm):
                acc = (acc + sms[j] * sm_vlogs[j]) % N
            for col, c0, c1 in ents:
                if known_mask[col] == 0:
                    failed.append((i, f"unknown col {col}"))
                    break
                lo, hi = struct.unpack_from("<2Q", vlogs_raw, col * 16)
                v = (hi << 64) | lo
                acc = (acc + (c0 + c1 * OMEGA6) * v) % N
            else:
                if acc != 0:
                    failed.append((i, f"acc={acc}"))
        print(
            f"[Gate 1C] relations pass {n_rels - len(failed)}/{n_rels} "
            f"(OMEGA6=p mod N via mnt6_algebra)",
            flush=True,
        )
        if failed[:5]:
            print("  first failures:", failed[:5], flush=True)
        return len(failed) == 0, sm_vlogs, n_rels - len(failed), n_rels


def probe_sm_basis(table_dir: Path, n_probe: int = 20):
    """Try to discover which of our full sm_g (6) / sm_f (12) coords match the 3 reduced SM columns.

    For each verify_rels record, compute full sm_g(a0,a1) and sm_f(a0,a1) and compare to the
    stored 3 SM coordinates. Report linear-match hypotheses of the form
    stored[j] == ± our_coord[k]  (mod N).
    """
    rpath = table_dir / "verify_rels.bin"
    votes = {j: {} for j in range(3)}  # stored_idx -> {(sign, which, k): count}
    with open(rpath, "rb") as fp:
        magic, n_rels, n_sm, _ = struct.unpack("<4I", fp.read(16))
        for i in range(min(n_probe, n_rels)):
            a0 = struct.unpack("<3q", fp.read(24))
            a1 = struct.unpack("<3q", fp.read(24))
            (ne,) = struct.unpack("<I", fp.read(4))
            fp.read(ne * 8)
            sms = [(hi << 64) | lo for lo, hi in (struct.unpack("<2Q", fp.read(16)) for _ in range(n_sm))]
            try:
                sg = m6.sm_g(a0, a1)
                sf = m6.sm_f(a0, a1)
            except Exception as e:
                print(f"  SM probe rel {i}: compute failed: {e!r}", flush=True)
                continue
            coords = [("g", k, sg[k]) for k in range(6)] + [("f", k, sf[k]) for k in range(12)]
            for j, s in enumerate(sms):
                for which, k, val in coords:
                    if val == 0:
                        continue
                    if s == val % N:
                        key = ("+", which, k)
                        votes[j][key] = votes[j].get(key, 0) + 1
                    if s == (-val) % N:
                        key = ("-", which, k)
                        votes[j][key] = votes[j].get(key, 0) + 1
            # skip rest of file efficiently already consumed per-iter
        # consume remaining relations if we stopped early — not needed
    print(f"[SM probe] over first {n_probe} relations, top matches per stored SM column:", flush=True)
    for j in range(3):
        top = sorted(votes[j].items(), key=lambda kv: -kv[1])[:6]
        print(f"  SM[{j}] top: {top}", flush=True)
    return votes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table-dir", type=Path, default=TABLE)
    ap.add_argument("--1b-limit", type=int, default=None, help="optional cap for Gate 1B scan")
    ap.add_argument("--sm-probe", type=int, default=30)
    ap.add_argument("--skip-1b", action="store_true")
    args = ap.parse_args()

    print("=== Gate 1A (algebra selftest) ===", flush=True)
    m6.selftest()

    if not args.skip_1b:
        print("=== Gate 1B (col_map C6-canonical under our Phi) ===", flush=True)
        with open(args.table_dir / "vlogs.bin", "rb") as fv:
            _m, _tot, _nsm, _ = struct.unpack("<4I", fv.read(16)); fv.read(_nsm * 16); kmask = fv.read(_tot)
        ok_b, _, _ = gate_1b(args.table_dir / "col_map.bin", sample_limit=args.__dict__["1b_limit"], known_mask=kmask)
    else:
        ok_b = None
        print("[Gate 1B] skipped", flush=True)

    print("=== Gate 1C (verify_rels 1000/1000 with our OMEGA6) ===", flush=True)
    ok_c, sm_vlogs, passed, total = gate_1c(args.table_dir)

    print("=== SM basis probe (full sm_g/sm_f vs stored 3-col) ===", flush=True)
    probe_sm_basis(args.table_dir, n_probe=args.sm_probe)

    print("=== SUMMARY ===", flush=True)
    print(f"Gate 1A: PASS", flush=True)
    print(f"Gate 1B: {'PASS' if ok_b else ('SKIP' if ok_b is None else 'FAIL')}", flush=True)
    print(f"Gate 1C: {'PASS' if ok_c else 'FAIL'} ({passed}/{total})", flush=True)
    if ok_b is False or not ok_c:
        sys.exit(1)


if __name__ == "__main__":
    main()
