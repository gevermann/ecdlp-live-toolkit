#!/usr/bin/env python3
"""Download and SHA-256-verify the precomputed MNT4-126 STNFS discrete-log table.

Downloads the 2,631,061-ideal C4-folded STNFS log table (~76 MB compressed -> 84.2 MB
uncompressed) published under the Apache License 2.0 by Raullen Chai & MachineFi Labs:
  https://github.com/raullenchai/open-research/tree/main/mnt4-126/table

Usage:
  python3 solvers/mnt4_126/fetch_table.py [output_path]
  (default output: runner/tables/mnt4_126_fb_logs.bin)
"""
import gzip
import hashlib
import os
import struct
import sys
import urllib.request
from pathlib import Path

BASE_URL = "https://raw.githubusercontent.com/raullenchai/open-research/main/mnt4-126/table"
PARTS = ("mnt4_126_fb_logs.bin.gz.part00", "mnt4_126_fb_logs.bin.gz.part01")
EXPECTED_SHA256 = "68d0f6671cda36ba6babc04f38223b0aad44992bb434b0636517521e09e3c9e8"
EXPECTED_IDEALS = 2631061
UA = {"User-Agent": "ecdlp-live-toolkit/0.1"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_table(out_path: Path) -> Path:
    if out_path.exists():
        digest = sha256_file(out_path)
        if digest == EXPECTED_SHA256:
            print(f"[mnt4-126] table already present and verified: {out_path} ({out_path.stat().st_size:,} B)")
            return out_path
        print(f"[mnt4-126] existing {out_path} has wrong SHA-256 ({digest}); re-downloading...", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    gz_chunks = []
    for part in PARTS:
        url = f"{BASE_URL}/{part}"
        print(f"[mnt4-126] downloading {url} ...", flush=True)
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = resp.read()
        print(f"[mnt4-126]   received {len(data) / 1e6:.2f} MB", flush=True)
        gz_chunks.append(data)

    raw = gzip.decompress(b"".join(gz_chunks))
    digest = hashlib.sha256(raw).hexdigest()
    if digest != EXPECTED_SHA256:
        raise RuntimeError(f"SHA-256 mismatch: got {digest}, expected {EXPECTED_SHA256}")

    n_solved, sm2_lo, sm2_hi, sm6_lo, sm6_hi = struct.unpack_from("<I4Q", raw, 0)
    if n_solved != EXPECTED_IDEALS or len(raw) != 36 + n_solved * 32:
        raise RuntimeError(f"unexpected header/size: n_solved={n_solved}, len={len(raw)}")

    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(raw)
    os.replace(tmp, out_path)
    print(f"[mnt4-126] verified & wrote {out_path} ({n_solved:,} ideals, SHA-256 OK)")
    return out_path


def main():
    root = Path(__file__).resolve().parent.parent.parent
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else (root / "runner" / "tables" / "mnt4_126_fb_logs.bin")
    fetch_table(out)


if __name__ == "__main__":
    main()
