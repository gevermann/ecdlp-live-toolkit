#!/usr/bin/env python3
"""Download and SHA-256-verify the precomputed MNT6-124 SexTNFS virtual-log table.

Downloads the 24,623,467-ideal C6-folded SexTNFS virtual-log table (~688 MB compressed ->
1.02 GB raw: vlogs.bin, col_map.bin, verify_rels.bin) published under the Apache License 2.0
by Raullen Chai & Xinxin Fan (MachineFi Labs):
  https://github.com/raullenchai/open-research/tree/main/mnt6-124

Usage:
  python3 solvers/mnt6_124/fetch_table.py [output_dir]
  (default output_dir: data/tables/mnt6_124)
"""
import hashlib
import os
import struct
import sys
import tarfile
import urllib.request
from pathlib import Path

ARCHIVE_URL = (
    "https://github.com/raullenchai/open-research/releases/download/"
    "mnt6-124-vlogs-v1/mnt6_124_vlogs_v1.tar.gz"
)
VERIFY_RELS_URL = (
    "https://raw.githubusercontent.com/raullenchai/open-research/main/"
    "mnt6-124/table/verify_rels.bin"
)
ARCHIVE_SHA256 = "d0c39f2f352cb3e321699a9f78c92e6b3af0ac6882e946bc21643ea4efce855d"
EXPECTED_SHA256 = {
    "vlogs.bin": "370f36b1f9f57ac6c820fd29c641767189cbea7cb858ed353b871dd3c5c24918",
    "col_map.bin": "2dc91e7b63e6c2c54f15ddc6dc3150ea8e0e7ca8d01a7d0adbf012f839b85e7b",
    "verify_rels.bin": "e1162ba84b2401dd0f085d93e026086c56bd7fe5e43c871c9fa2128011377f2b",
}
MAGIC_VLOGS = 0x564C4F47
MAGIC_COLMAP = 0x434D4150
EXPECTED_TOT_COLS = 32319605
EXPECTED_N_KNOWN = 24623467
UA = {"User-Agent": "ecdlp-live-toolkit/0.1"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers=UA)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        got = 0
        last_mb = -1
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            got += len(chunk)
            mb = got // (20 * 1024 * 1024)
            if mb != last_mb:
                last_mb = mb
                if total:
                    print(f"[mnt6-124]   {got / 1e6:.1f} / {total / 1e6:.1f} MB ({100.0 * got / total:.1f}%)", flush=True)
                else:
                    print(f"[mnt6-124]   {got / 1e6:.1f} MB", flush=True)
    os.replace(tmp, dest)


def verify_headers(out_dir: Path) -> None:
    with open(out_dir / "vlogs.bin", "rb") as fv:
        magic_v, tot_cols_v, n_sm_v, n_known = struct.unpack("<4I", fv.read(16))
    with open(out_dir / "col_map.bin", "rb") as fc:
        magic_c, tot_cols_c, n_sm_c, _ = struct.unpack("<4I", fc.read(16))
    if magic_v != MAGIC_VLOGS or magic_c != MAGIC_COLMAP:
        raise RuntimeError(f"Invalid header magic: vlogs={hex(magic_v)} col_map={hex(magic_c)}")
    if tot_cols_v != EXPECTED_TOT_COLS or tot_cols_c != EXPECTED_TOT_COLS:
        raise RuntimeError(f"Unexpected tot_cols: {tot_cols_v} / {tot_cols_c}")
    if n_sm_v != 3 or n_sm_c != 3 or n_known != EXPECTED_N_KNOWN:
        raise RuntimeError(f"Unexpected header counts: n_sm={n_sm_v}/{n_sm_c}, n_known={n_known}")


def fetch_table(out_dir: Path, keep_archive: bool = False) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    all_ok = True
    for name, expected in EXPECTED_SHA256.items():
        fp = out_dir / name
        if not fp.exists() or sha256_file(fp) != expected:
            all_ok = False
            break
    if all_ok:
        verify_headers(out_dir)
        print(f"[mnt6-124] table already present and verified in {out_dir}")
        return out_dir

    archive_path = out_dir / "mnt6_124_vlogs_v1.tar.gz"
    if not archive_path.exists() or sha256_file(archive_path) != ARCHIVE_SHA256:
        print(f"[mnt6-124] downloading {ARCHIVE_URL} ...", flush=True)
        download_file(ARCHIVE_URL, archive_path)
        got = sha256_file(archive_path)
        if got != ARCHIVE_SHA256:
            raise RuntimeError(f"Archive SHA-256 mismatch: got {got}, expected {ARCHIVE_SHA256}")
        print(f"[mnt6-124] archive SHA-256 verified: {got}", flush=True)

    print(f"[mnt6-124] extracting {archive_path} into {out_dir} ...", flush=True)
    with tarfile.open(archive_path, "r:gz") as tf:
        for member in tf.getmembers():
            base = Path(member.name).name
            if base in EXPECTED_SHA256 and member.isfile():
                src = tf.extractfile(member)
                assert src is not None
                tmp = out_dir / (base + ".tmp")
                with open(tmp, "wb") as dst:
                    while True:
                        buf = src.read(1 << 20)
                        if not buf:
                            break
                        dst.write(buf)
                os.replace(tmp, out_dir / base)

    # Ensure verify_rels.bin is present (it may live outside the release tarball)
    vrel = out_dir / "verify_rels.bin"
    if not vrel.exists() or sha256_file(vrel) != EXPECTED_SHA256["verify_rels.bin"]:
        print(f"[mnt6-124] downloading {VERIFY_RELS_URL} ...", flush=True)
        download_file(VERIFY_RELS_URL, vrel)

    for name, expected in EXPECTED_SHA256.items():
        fp = out_dir / name
        if not fp.exists():
            raise RuntimeError(f"Missing extracted file: {fp}")
        got = sha256_file(fp)
        if got != expected:
            raise RuntimeError(f"SHA-256 mismatch for {name}: got {got}, expected {expected}")
        print(f"[mnt6-124] verified {name}: {fp.stat().st_size:,} B (sha256={got[:16]}...)", flush=True)

    verify_headers(out_dir)
    if not keep_archive and archive_path.exists():
        archive_path.unlink()
    print(f"[mnt6-124] ready: {out_dir} ({EXPECTED_N_KNOWN:,} known C6 ideals + 3 SM vlogs)")
    return out_dir


def main() -> None:
    root = Path(__file__).resolve().parent.parent.parent
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "data" / "tables" / "mnt6_124"
    fetch_table(out_dir)


if __name__ == "__main__":
    main()
