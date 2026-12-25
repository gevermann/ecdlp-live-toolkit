#!/usr/bin/env python3
"""Resumable GPU + optional Hybrid CPU siever with batched Hugging Face uploads.

Designed for long-running CP3-240 I=16 sieving on Google Colab G4 (NVIDIA RTX PRO
6000 Blackwell 96 GB + 48 vCPU EPYC 9B45) as well as Vast.ai / local CUDA hosts.

Key properties:
  - Source of truth is the Hugging Face dataset repo (default:
    gevermann/cp3-240-nfs-relations). On startup it downloads sieved_q_ranges.json
    (skipping already-sieved I >= target_I intervals, while keeping I <= 15 ranges
    eligible for I=16) and recursively lists already-uploaded shards in --hf-subdir
    (following Hub pagination) so restarts never duplicate work.
  - Shards are organized into 100M-wide q subfolders (`q0000m/`, `q0100m/`, ...)
    under --hf-subdir to stay well below Hugging Face Hub's 10,000 files/folder cap.
  - Dynamic lock-protected work queue: GPU worker pulls large chunks (default
    400,000 q-span, ~9 min on Colab G4) and optional CPU worker (nice -n 5 las_cpu)
    pulls smaller chunks (default 80,000 q-span) from the same queue -> 100% GPU
    duty cycle with zero tail wait.
  - Auto-detects GPU SM arch & VRAM for --device and compiles las_gpu (v4) +
    las_cpu cleanly; runs ./las_gpu --device <id> --self-test once per boot and
    --verify on the first chunk per worker.
  - Validates every emitted relation line + gzip CRC + strict `# Done` relation
    count parity + zero-overflow stderr before staging shards, then pushes batched
    atomic commits to Hugging Face in a non-blocking uploader (never stalling GPU)
    with jittered exponential-backoff retry.
  - Emits a periodic 60s heartbeat so Colab/SSH proxies stay alive, and handles
    SIGTERM/SIGINT and --max-hours cleanly, flushing all completed shards before exit.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
import urllib.error
import urllib.request

HERE = Path(__file__).resolve().parent
DEFAULT_POLY = HERE / "cp3_240.poly"
DEFAULT_HF_REPO = "gevermann/cp3-240-nfs-relations"
DEFAULT_SIEVED_JSON_NAME = "sieved_q_ranges.json"

# Valid canonical CADO-NFS relation line: "a,b:p0_hex,...:p1_hex,..."
# a is signed decimal integer, b is positive decimal integer, factor lists are
# comma-separated hex integers (possibly empty on one side).
_REL_LINE_RE = re.compile(r"^-?\d+,[1-9]\d*:[0-9a-fA-F,]*:[0-9a-fA-F,]*$")
_SHARD_NEW_RE = re.compile(r"^cp3_sq([01])_I(\d+)_(\d+)_(\d+)\.rels\.gz$")
_SHARD_OLD_RE = re.compile(r"^cp3_sq([01])_(\d+)_(\d+)\.rels\.gz$")
_BAND_I_RE = re.compile(r"\bI\s*=\s*(\d+)")
_LINK_NEXT_RE = re.compile(r'<([^>]+)>;\s*rel="next"')
_DONE_GPU_RE = re.compile(
    r"# Done GPU:\s+(\d+)\s+rels\s+from\s+(\d+)\s+sqs\s+\([^,]+,\s+([0-9.]+)M\s+pts,\s+surv=(\d+)\)\s+in\s+([0-9.]+)s\s+wall"
)
_DONE_CPU_RE = re.compile(
    r"# Done:\s+(\d+)\s+rels\s+from\s+(\d+)\s+sqs\s+\([^,]+,\s+([0-9.]+)M\s+pts,\s+surv=(\d+)\)\s+in\s+([0-9.]+)s\s+wall"
)
_OVERFLOW_WORD_RE = re.compile(r"\bOVERFLOWS?\b", re.IGNORECASE)
_OV_COUNTS_RE = re.compile(
    r"coarse=(\d+)\s+fine=(\d+)\s+blk_surv=(\d+)\s+batch_surv=(\d+)\s+"
    r"surv_fb=(\d+)\s+rel_out=(\d+)\s+horiz=(\d+)\s+always=(\d+)\s+"
    r"sm_horiz=(\d+)\s+tasks=(\d+)"
)
# Only these buffer overflows can lose a significant number of relations or corrupt
# completeness. blk_surv (single 32KB block >1024 survivors; e.g. 0.00002% at q=21M)
# and surv_fb (safe min_p trial-division fallback in K4a) are benign soft warnings.
_HARD_OV_KEYS = ("coarse", "fine", "batch_surv", "rel_out", "horiz", "always", "sm_horiz", "tasks")

_PRINT_LOCK = threading.Lock()


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    with _PRINT_LOCK:
        print(f"[{ts}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Pure interval & shard helpers (unit-tested offline)
# ---------------------------------------------------------------------------

def shard_filename(sqside: int, log_i: int, q0: int, q1: int) -> str:
    return f"cp3_sq{sqside}_I{log_i}_{q0}_{q1}.rels.gz"


def shard_repo_path(hf_subdir: str, fname: str, q0: int) -> str:
    """Bucket shards into 100M-wide subfolders (e.g. q0000m, q0100m, ..., q1400m)
    to stay well below Hugging Face Hub's 10,000 files/folder limit."""
    bucket_m = (q0 // 100_000_000) * 100
    sub = hf_subdir.strip("/")
    return f"{sub}/q{bucket_m:04d}m/{fname}"


def parse_shard_filename(name: str, default_log_i: Optional[int] = None) -> Optional[Tuple[int, int, int, int]]:
    """Return (sqside, log_i, q0, q1) for a recognized shard filename, else None."""
    base = name.rsplit("/", 1)[-1]
    m = _SHARD_NEW_RE.match(base)
    if m:
        sqside, log_i, q0, q1 = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
        if q1 > q0 >= 2:
            return (sqside, log_i, q0, q1)
        return None
    if default_log_i is not None:
        m = _SHARD_OLD_RE.match(base)
        if m:
            sqside, q0, q1 = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if q1 > q0 >= 2:
                return (sqside, default_log_i, q0, q1)
    return None


def merge_intervals(intervals: Iterable[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Merge overlapping or adjacent half-open [a, b) integer intervals."""
    valid = sorted((int(a), int(b)) for a, b in intervals if int(b) > int(a))
    if not valid:
        return []
    merged: List[Tuple[int, int]] = [valid[0]]
    for a, b in valid[1:]:
        la, lb = merged[-1]
        if a <= lb:
            if b > lb:
                merged[-1] = (la, b)
        else:
            merged.append((a, b))
    return merged


def subtract_intervals(base: Tuple[int, int], covered: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Compute base \\ covered as a sorted list of disjoint half-open [a, b) intervals."""
    start, end = int(base[0]), int(base[1])
    if end <= start:
        return []
    cov = merge_intervals(covered)
    out: List[Tuple[int, int]] = []
    cur = start
    for a, b in cov:
        if b <= cur:
            continue
        if a >= end:
            break
        if a > cur:
            out.append((cur, min(a, end)))
        cur = max(cur, b)
        if cur >= end:
            break
    if cur < end:
        out.append((cur, end))
    return out


def extract_covered_intervals_from_sieved_json(
    data: Dict[str, Any],
    sqside: int,
    target_log_i: int,
) -> List[Tuple[int, int]]:
    """Extract intervals already sieved at I >= target_log_i for sqside.

    Important: When sieving at I=16, we intentionally DO NOT skip ranges that were
    only sieved at I <= 15 (75% of the I=16 q-lattice lies outside I <= 15). We
    only skip ranges already covered at I >= target_log_i.
    """
    out: List[Tuple[int, int]] = []

    for entry in data.get("cp3_post_local", []) or []:
        if not isinstance(entry, dict):
            continue
        if int(entry.get("sqside", -1)) != sqside:
            continue
        entry_i = int(entry.get("I", 0))
        if entry_i >= target_log_i:
            q0, q1 = int(entry.get("q0", 0)), int(entry.get("q1", 0))
            if q1 > q0 >= 2:
                out.append((q0, q1))

    cov_map = data.get("covered_intervals", {}) or {}
    if isinstance(cov_map, dict):
        for _key, entry in cov_map.items():
            if not isinstance(entry, dict):
                continue
            if int(entry.get("sqside", -1)) != sqside:
                continue
            hint = str(entry.get("band_hint", ""))
            m = _BAND_I_RE.search(hint)
            if not m:
                continue
            entry_i = int(m.group(1))
            if entry_i < target_log_i:
                continue
            for pair in entry.get("merged_intervals", []) or []:
                if isinstance(pair, (list, tuple)) and len(pair) == 2:
                    q0, q1 = int(pair[0]), int(pair[1])
                    if q1 > q0 >= 2:
                        out.append((q0, q1))

    return merge_intervals(out)


class WorkQueue:
    """Thread-safe dynamic interval queue with atomic max-chunk reservation."""

    def __init__(self, uncovered: Sequence[Tuple[int, int]], reverse: bool = False, max_chunks: int = 0):
        self._lock = threading.Lock()
        self._segments: List[Tuple[int, int]] = merge_intervals(uncovered)
        self._reverse = bool(reverse)
        self._max_chunks = max(0, int(max_chunks))
        self._reserved_chunks = 0
        self._initial_q = sum(b - a for a, b in self._segments)
        self._dispatched_q = 0

    @property
    def initial_q(self) -> int:
        return self._initial_q

    def remaining_q(self) -> int:
        with self._lock:
            return sum(b - a for a, b in self._segments)

    def pop(self, max_width: int) -> Optional[Tuple[int, int]]:
        if max_width <= 0:
            raise ValueError(f"max_width must be positive, got {max_width}")
        with self._lock:
            if not self._segments:
                return None
            if self._max_chunks > 0 and self._reserved_chunks >= self._max_chunks:
                return None
            self._reserved_chunks += 1
            if not self._reverse:
                a, b = self._segments[0]
                hi = min(a + max_width, b)
                if hi >= b:
                    self._segments.pop(0)
                else:
                    self._segments[0] = (hi, b)
                self._dispatched_q += (hi - a)
                return (a, hi)
            else:
                a, b = self._segments[-1]
                lo = max(b - max_width, a)
                if lo <= a:
                    self._segments.pop()
                else:
                    self._segments[-1] = (a, lo)
                self._dispatched_q += (b - lo)
                return (lo, b)

    def requeue(self, interval: Tuple[int, int]) -> None:
        a, b = int(interval[0]), int(interval[1])
        if b <= a:
            return
        with self._lock:
            self._segments.append((a, b))
            self._segments = merge_intervals(self._segments)
            self._dispatched_q = max(0, self._dispatched_q - (b - a))
            self._reserved_chunks = max(0, self._reserved_chunks - 1)


# ---------------------------------------------------------------------------
# Output validation & compression
# ---------------------------------------------------------------------------

@dataclass
class ChunkStats:
    worker: str
    sqside: int
    log_i: int
    q0: int
    q1: int
    rels: int
    sqs: int
    mpts: float
    wall_s: float
    filename: str
    repo_path: str
    gz_bytes: int
    sha256: str


def parse_las_stderr(stderr_text: str) -> Tuple[Optional[Dict[str, float]], Optional[str]]:
    """Inspect las_gpu / las_cpu stderr for fatal/hard-overflow errors and require `# Done`.

    Returns (stats_dict_or_none, error_message_or_none).
    """
    soft_ov_warn: Optional[str] = None
    for line in stderr_text.splitlines():
        s = line.strip()
        if not s:
            continue
        if "FATAL:" in s or "CUDA error" in s or "cudaError" in s:
            return None, f"Fatal error in las stderr: {s}"
        # Skip startup banner lines (# las_gpu v4 (...): poly=... / # las_cpu: poly=...)
        # so paths containing the word "overflow" cannot false-positive.
        if s.startswith("# las_gpu") or s.startswith("# las_cpu:"):
            continue
        if "GPU buffer overflows detected" in s:
            m_ov = _OV_COUNTS_RE.search(s)
            if not m_ov:
                return None, f"Unparseable overflow warning in las stderr: {s}"
            counts = {
                "coarse": int(m_ov.group(1)),
                "fine": int(m_ov.group(2)),
                "blk_surv": int(m_ov.group(3)),
                "batch_surv": int(m_ov.group(4)),
                "surv_fb": int(m_ov.group(5)),
                "rel_out": int(m_ov.group(6)),
                "horiz": int(m_ov.group(7)),
                "always": int(m_ov.group(8)),
                "sm_horiz": int(m_ov.group(9)),
                "tasks": int(m_ov.group(10)),
            }
            hard_hits = {k: counts[k] for k in _HARD_OV_KEYS if counts[k] > 0}
            if hard_hits:
                return None, f"Hard GPU buffer overflow {hard_hits}: {s}"
            soft_ov_warn = s
            continue
        if _OVERFLOW_WORD_RE.search(s):
            return None, f"Overflow reported in las stderr: {s}"

    stats: Optional[Dict[str, float]] = None
    for line in reversed(stderr_text.splitlines()):
        m = _DONE_GPU_RE.search(line) or _DONE_CPU_RE.search(line)
        if m:
            rels = int(m.group(1))
            sqs = int(m.group(2))
            mpts = float(m.group(3))
            wall_s = float(m.group(5))
            stats = {"rels": float(rels), "sqs": float(sqs), "mpts": mpts, "wall_s": wall_s}
            break
    if stats is None:
        return None, "Missing `# Done` summary line in las stderr (possible truncated run)"
    if soft_ov_warn:
        log(f"[INFO] Benign soft GPU overflow (accepted valid shard): {soft_ov_warn}")
    return stats, None


def validate_and_compress_rels(raw_path: Path, gz_out_path: Path) -> Tuple[int, int, str]:
    """Validate every non-comment relation line, write atomic .rels.gz, verify gzip CRC.

    Returns (relation_count, gz_bytes, sha256_hex).
    """
    tmp_gz = gz_out_path.with_name(gz_out_path.name + f".tmp.{os.getpid()}.{threading.get_ident()}")
    rel_count = 0
    try:
        with open(raw_path, "r", encoding="ascii", errors="strict") as fin, gzip.open(
            tmp_gz, "wt", encoding="ascii", compresslevel=6
        ) as fout:
            for lineno, line in enumerate(fin, 1):
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                if not _REL_LINE_RE.match(s):
                    raise ValueError(f"Malformed relation at {raw_path}:{lineno}: {s[:80]!r}")
                fout.write(s)
                fout.write("\n")
                rel_count += 1

        # Verify gzip integrity (CRC + ISIZE) and compute sha256 of the compressed shard
        h = hashlib.sha256()
        with open(tmp_gz, "rb") as fraw:
            while True:
                buf = fraw.read(1 << 20)
                if not buf:
                    break
                h.update(buf)
        verified_lines = 0
        with gzip.open(tmp_gz, "rt", encoding="ascii") as fchk:
            for _ in fchk:
                verified_lines += 1
        if verified_lines != rel_count:
            raise ValueError(
                f"Gzip verification line-count mismatch: wrote {rel_count}, read {verified_lines}"
            )

        gz_bytes = tmp_gz.stat().st_size
        os.replace(tmp_gz, gz_out_path)
        return rel_count, gz_bytes, h.hexdigest()
    except BaseException:
        if tmp_gz.exists():
            try:
                tmp_gz.unlink()
            except OSError:
                pass
        raise


# ---------------------------------------------------------------------------
# Hardware detection & auto-build
# ---------------------------------------------------------------------------

@dataclass
class GpuHardware:
    name: str
    vram_mib: int
    cc_major: int
    cc_minor: int
    nvcc_major: int
    nvcc_minor: int
    ncpu: int
    ram_gib: float

    @property
    def cc_num(self) -> int:
        return self.cc_major * 10 + self.cc_minor

    def recommended_streams(self) -> int:
        if self.cc_num >= 120 and self.vram_mib >= 48_000:
            return 16  # Colab G4 RTX PRO 6000 96 GB peak: 15.62 Bpts/s
        if self.cc_num >= 120 and self.vram_mib >= 28_000:
            return 12  # RTX 5090 32 GB peak: 16.97 Bpts/s
        return 8

    def recommended_med_lim(self) -> int:
        if self.cc_num >= 120 and self.vram_mib >= 28_000:
            return 131072
        return 32768

    def recommended_nvcc_arch_flags(self) -> List[str]:
        cc_str = f"{self.cc_major}{self.cc_minor}"
        # Blackwell datacenter (sm_100) and workstation/consumer (sm_120) require CUDA >= 12.8
        if self.cc_num >= 100 and (self.nvcc_major, self.nvcc_minor) < (12, 8):
            return ["-gencode", "arch=compute_89,code=compute_89"]
        return [f"-arch=sm_{cc_str}"]

    def recommended_cpu_threads(self, gpu_streams: int) -> int:
        reserve = max(8, gpu_streams)
        if self.ncpu <= reserve + 2:
            return max(0, self.ncpu - reserve)
        return self.ncpu - reserve


def detect_hardware(device: int = 0) -> GpuHardware:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "-i", str(device),
            "--query-gpu=name,memory.total,compute_cap",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip().splitlines()[0]
    parts = [p.strip() for p in out.split(",")]
    name = parts[0]
    vram_mib = int(float(parts[1]))
    cc_parts = parts[2].split(".")
    cc_major, cc_minor = int(cc_parts[0]), int(cc_parts[1])

    nvcc_out = subprocess.check_output(["nvcc", "--version"], text=True)
    m = re.search(r"release\s+(\d+)\.(\d+)", nvcc_out)
    nvcc_major, nvcc_minor = (int(m.group(1)), int(m.group(2))) if m else (12, 0)

    ncpu = os.cpu_count() or 4
    ram_gib = 0.0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    ram_gib = int(line.split()[1]) / (1024.0 * 1024.0)
                    break
    except OSError:
        pass

    return GpuHardware(
        name=name,
        vram_mib=vram_mib,
        cc_major=cc_major,
        cc_minor=cc_minor,
        nvcc_major=nvcc_major,
        nvcc_minor=nvcc_minor,
        ncpu=ncpu,
        ram_gib=ram_gib,
    )


def needs_rebuild(binary: Path, sources: Sequence[Path]) -> bool:
    if not binary.exists() or not os.access(binary, os.X_OK):
        return True
    bin_mtime = binary.stat().st_mtime
    return any(src.exists() and src.stat().st_mtime > bin_mtime for src in sources)


def ensure_binaries(
    src_dir: Path,
    build_dir: Path,
    hw: GpuHardware,
    device: int,
    build_cpu: bool,
    run_self_test: bool,
) -> Tuple[Path, Optional[Path]]:
    build_dir.mkdir(parents=True, exist_ok=True)
    gpu_bin = build_dir / "las_gpu"
    cpu_bin = build_dir / "las_cpu"

    gpu_srcs = [src_dir / "las_gpu.cu", src_dir / "las_gpu_kernels.h", src_dir / "las_common.h"]
    if needs_rebuild(gpu_bin, gpu_srcs):
        arch_flags = hw.recommended_nvcc_arch_flags()
        cmd = [
            "nvcc", "-O3", "-std=c++17", *arch_flags, "--use_fast_math",
            "-Xcompiler", "-pthread",
            "-o", str(gpu_bin), str(src_dir / "las_gpu.cu"),
        ]
        log(f"Compiling las_gpu: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)

    if run_self_test:
        log(f"Running ./las_gpu --device {device} --self-test ...")
        res = subprocess.run(
            [str(gpu_bin), "--device", str(device), "--self-test"],
            text=True,
            capture_output=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"las_gpu --self-test FAILED:\n{res.stdout}\n{res.stderr}")
        for line in (res.stdout + "\n" + res.stderr).splitlines():
            if line.strip():
                log(f"  {line.strip()}")

    out_cpu: Optional[Path] = None
    if build_cpu:
        cpu_srcs = [src_dir / "las_cpu.cpp", src_dir / "las_common.h", src_dir / "cofac_u192.hpp"]
        if needs_rebuild(cpu_bin, cpu_srcs):
            cmd = [
                "g++", "-O3", "-march=native", "-std=c++20", "-pthread",
                "-o", str(cpu_bin), str(src_dir / "las_cpu.cpp"),
            ]
            log(f"Compiling las_cpu: {' '.join(cmd)}")
            subprocess.run(cmd, check=True)
        out_cpu = cpu_bin

    return gpu_bin, out_cpu


# ---------------------------------------------------------------------------
# Hugging Face Hub client wrapper (paginated reads + jittered batched commits)
# ---------------------------------------------------------------------------

def resolve_hf_token(token_file: Optional[Path] = None) -> Optional[str]:
    if token_file and token_file.exists():
        tok = token_file.read_text(encoding="utf-8").strip()
        if tok:
            return tok
    env_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if env_tok and env_tok.strip():
        return env_tok.strip()
    default_cache = Path.home() / ".cache" / "huggingface" / "token"
    if default_cache.exists():
        tok = default_cache.read_text(encoding="utf-8").strip()
        if tok:
            return tok
    # Support Google Colab notebook Secrets seamlessly when run in browser
    try:
        from google.colab import userdata  # type: ignore
        tok = userdata.get("HF_TOKEN")
        if tok and tok.strip():
            return tok.strip()
    except Exception:
        pass
    return None


def _http_get_with_retry(
    url: str,
    token: Optional[str] = None,
    timeout: int = 30,
    max_retries: int = 5,
) -> Tuple[bytes, Dict[str, str]]:
    headers = {"User-Agent": "cp3-240-sieve-gpu-hf/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    delay = 2.0
    for attempt in range(1, max_retries + 1):
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read()
                resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                return body, resp_headers
        except urllib.error.HTTPError as exc:
            if exc.code == 404 or (400 <= exc.code < 500 and exc.code != 429):
                raise
            if attempt == max_retries:
                raise
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            wait_s = float(retry_after) if retry_after and retry_after.isdigit() else delay * random.uniform(0.7, 1.3)
            log(f"HTTP {exc.code} on GET {url} (attempt {attempt}/{max_retries}); retrying in {wait_s:.1f}s...")
            time.sleep(min(wait_s, 120.0))
            delay = min(delay * 2.0, 60.0)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if attempt == max_retries:
                raise
            wait_s = delay * random.uniform(0.7, 1.3)
            log(f"Network error on GET {url} ({exc}, attempt {attempt}/{max_retries}); retrying in {wait_s:.1f}s...")
            time.sleep(min(wait_s, 120.0))
            delay = min(delay * 2.0, 60.0)
    raise RuntimeError(f"Exhausted retries on GET {url}")


def fetch_json_http(url: str, token: Optional[str] = None, timeout: int = 30) -> Any:
    body, _ = _http_get_with_retry(url, token=token, timeout=timeout)
    return json.loads(body.decode("utf-8"))


def fetch_hf_tree_paginated(
    repo_id: str,
    subdir: str,
    token: Optional[str] = None,
    timeout: int = 30,
) -> List[Dict[str, Any]]:
    """Fetch ALL files recursively under `subdir` from HF Hub Tree API, following Link pagination."""
    clean_sub = subdir.strip("/")
    url: Optional[str] = (
        f"https://huggingface.co/api/datasets/{repo_id}/tree/main/{clean_sub}?recursive=true"
    )
    entries: List[Dict[str, Any]] = []
    seen_urls: Set[str] = set()
    while url:
        if url in seen_urls:
            break
        seen_urls.add(url)
        try:
            body, resp_headers = _http_get_with_retry(url, token=token, timeout=timeout)
        except urllib.error.HTTPError as exc:
            if exc.code == 404 and len(seen_urls) == 1:
                return []
            raise
        page = json.loads(body.decode("utf-8"))
        if isinstance(page, list):
            for item in page:
                if isinstance(item, dict) and item.get("type", "file") == "file":
                    entries.append(item)
        link_hdr = resp_headers.get("link", "")
        m = _LINK_NEXT_RE.search(link_hdr)
        url = m.group(1) if m else None
    return entries


class HFDatasetStore:
    """Thin wrapper over huggingface_hub.HfApi with retry-hardened batched commits."""

    def __init__(self, repo_id: str, token: Optional[str], enabled: bool = True):
        self.repo_id = repo_id
        self.token = token
        self.enabled = enabled
        self._api = None
        if enabled:
            try:
                from huggingface_hub import HfApi  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    "huggingface_hub is required for uploads. Install with: pip install -U huggingface_hub"
                ) from exc
            if not token:
                raise RuntimeError(
                    "No Hugging Face token found. Set HF_TOKEN, pass --hf-token-file, or store in Colab Secrets."
                )
            self._api = HfApi(token=token)
            who = self._api.whoami()
            log(f"Authenticated to Hugging Face as '{who.get('name', 'unknown')}' -> dataset {repo_id}")

    def fetch_sieved_q_ranges(self) -> Optional[Dict[str, Any]]:
        url = f"https://huggingface.co/datasets/{self.repo_id}/resolve/main/{DEFAULT_SIEVED_JSON_NAME}"
        try:
            return fetch_json_http(url, token=self.token, timeout=30)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                log(f"Note: {DEFAULT_SIEVED_JSON_NAME} not found in {self.repo_id}; starting without it.")
                return None
            raise

    def list_uploaded_shards(self, hf_subdir: str) -> Set[str]:
        """Recursively list all uploaded shard basenames under hf_subdir (handles >1000 files)."""
        subdir = hf_subdir.strip("/")
        if self._api is not None:
            try:
                items = self._api.list_repo_tree(
                    repo_id=self.repo_id,
                    path_in_repo=subdir,
                    repo_type="dataset",
                    recursive=True,
                )
                names: Set[str] = set()
                for it in items:
                    p = getattr(it, "path", None) or getattr(it, "rfilename", "")
                    if p and p.endswith(".rels.gz"):
                        names.add(p.rsplit("/", 1)[-1])
                return names
            except Exception as exc:
                msg = str(exc)
                if "404" in msg or "EntryNotFound" in msg or "Not Found" in msg:
                    return set()
                raise

        entries = fetch_hf_tree_paginated(self.repo_id, subdir, token=self.token, timeout=30)
        return {
            e["path"].rsplit("/", 1)[-1]
            for e in entries
            if e.get("path", "").endswith(".rels.gz")
        }

    def commit_files(
        self,
        files: Sequence[Tuple[Path, str]],
        commit_message: str,
        max_retries: int = 6,
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        if not self.enabled or not files:
            return
        from huggingface_hub import CommitOperationAdd  # type: ignore

        delay = 5.0
        last_err: Optional[Exception] = None
        for attempt in range(1, max_retries + 1):
            # Always rebuild CommitOperationAdd fresh per attempt (create_commit mutates ops in-place)
            ops = [
                CommitOperationAdd(path_in_repo=repo_path.lstrip("/"), path_or_fileobj=str(local_path))
                for local_path, repo_path in files
            ]
            try:
                self._api.create_commit(
                    repo_id=self.repo_id,
                    repo_type="dataset",
                    operations=ops,
                    commit_message=commit_message,
                )
                return
            except Exception as exc:
                last_err = exc
                if attempt == max_retries:
                    break
                retry_after_s: Optional[float] = None
                resp = getattr(exc, "response", None)
                if resp is not None and getattr(resp, "headers", None):
                    ra = resp.headers.get("Retry-After")
                    if ra and str(ra).isdigit():
                        retry_after_s = float(ra)
                wait_s = retry_after_s if retry_after_s is not None else delay * random.uniform(0.7, 1.3)
                wait_s = min(wait_s, 180.0)
                log(
                    f"HF commit attempt {attempt}/{max_retries} failed ({exc}); "
                    f"retrying in {wait_s:.1f}s..."
                )
                if cancel_event is not None:
                    if cancel_event.wait(timeout=wait_s):
                        break
                else:
                    time.sleep(wait_s)
                delay = min(delay * 2.0, 180.0)
        raise RuntimeError(f"HF commit failed after {max_retries} attempts: {last_err}") from last_err


# ---------------------------------------------------------------------------
# Runner orchestration
# ---------------------------------------------------------------------------

@dataclass
class SessionMetrics:
    lock: threading.Lock = field(default_factory=threading.Lock)
    start_ts: float = field(default_factory=time.time)
    shards_done: int = 0
    shards_uploaded: int = 0
    total_rels: int = 0
    total_sqs: int = 0
    total_mpts: float = 0.0
    gpu_rels: int = 0
    gpu_mpts: float = 0.0
    cpu_rels: int = 0
    cpu_mpts: float = 0.0
    last_shard: str = ""
    errors: int = 0

    def record(self, st: ChunkStats) -> None:
        with self.lock:
            self.shards_done += 1
            self.total_rels += st.rels
            self.total_sqs += st.sqs
            self.total_mpts += st.mpts
            if st.worker == "gpu":
                self.gpu_rels += st.rels
                self.gpu_mpts += st.mpts
            else:
                self.cpu_rels += st.rels
                self.cpu_mpts += st.mpts
            self.last_shard = st.filename

    def snapshot(self, worker_id: str, remaining_q: int, gpu_name: str, extra_uploaded: int = 0) -> Dict[str, Any]:
        with self.lock:
            elapsed_s = max(1e-3, time.time() - self.start_ts)
            return {
                "worker_id": worker_id,
                "gpu": gpu_name,
                "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "elapsed_hours": round(elapsed_s / 3600.0, 4),
                "shards_done": self.shards_done,
                "shards_uploaded": self.shards_uploaded + extra_uploaded,
                "total_rels": self.total_rels,
                "total_sqs": self.total_sqs,
                "total_tpts": round(self.total_mpts / 1e6, 4),
                "effective_bpts_per_s": round((self.total_mpts / 1e3) / elapsed_s, 3),
                "gpu_rels": self.gpu_rels,
                "gpu_tpts": round(self.gpu_mpts / 1e6, 4),
                "cpu_rels": self.cpu_rels,
                "cpu_tpts": round(self.cpu_mpts / 1e6, 4),
                "remaining_q_span": remaining_q,
                "last_shard": self.last_shard,
                "errors": self.errors,
            }


def build_las_gpu_cmd(
    gpu_bin: Path,
    poly: Path,
    q0: int,
    q1: int,
    out_raw: Path,
    args: argparse.Namespace,
    streams: int,
    med_lim: int,
    verify: bool,
) -> List[str]:
    cmd = [
        str(gpu_bin),
        "--poly", str(poly),
        "--sqside", str(args.sqside),
        "--q0", str(q0),
        "--q1", str(q1),
        "-I", str(args.log_i),
        "--lim0", str(args.lim0),
        "--lim1", str(args.lim1),
        "--med-lim", str(med_lim),
        "--lpb0", str(args.lpb0),
        "--lpb1", str(args.lpb1),
        "--mfb0", str(args.mfb0),
        "--mfb1", str(args.mfb1),
        "--lambda0", str(args.lambda0),
        "--lambda1", str(args.lambda1),
        "--ncurves0", str(args.ncurves0),
        "--ncurves1", str(args.ncurves1),
        "--galois", str(args.galois),
        "--streams", str(streams),
        "--device", str(args.device),
        "--out", str(out_raw),
    ]
    if verify:
        cmd.append("--verify")
    return cmd


def build_las_cpu_cmd(
    cpu_bin: Path,
    poly: Path,
    q0: int,
    q1: int,
    out_raw: Path,
    args: argparse.Namespace,
    cpu_threads: int,
    verify: bool,
) -> List[str]:
    cmd = [
        "nice", "-n", "5",
        str(cpu_bin),
        "--poly", str(poly),
        "--sqside", str(args.sqside),
        "--q0", str(q0),
        "--q1", str(q1),
        "-I", str(args.log_i),
        "--lim0", str(args.lim0),
        "--lim1", str(args.lim1),
        "--lpb0", str(args.lpb0),
        "--lpb1", str(args.lpb1),
        "--mfb0", str(args.mfb0),
        "--mfb1", str(args.mfb1),
        "--lambda0", str(args.lambda0),
        "--lambda1", str(args.lambda1),
        "--ncurves0", str(args.ncurves0),
        "--ncurves1", str(args.ncurves1),
        "--galois", str(args.galois),
        "-t", str(cpu_threads),
        "--out", str(out_raw),
    ]
    if verify:
        cmd.append("--verify")
    return cmd


def run_chunk_subprocess(
    cmd: Sequence[str],
    hard_stop_event: threading.Event,
) -> Tuple[int, str, bool]:
    """Run las_gpu or las_cpu; cleanly closes pipes and returns (rc, stderr_text, was_terminated)."""
    stderr_chunks: List[str] = []
    terminated = False
    with subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    ) as proc:
        def _drain() -> None:
            assert proc.stderr is not None
            try:
                for line in proc.stderr:
                    stderr_chunks.append(line)
            except ValueError:
                pass

        t = threading.Thread(target=_drain, daemon=True)
        t.start()
        try:
            while proc.poll() is None:
                if hard_stop_event.wait(timeout=0.5):
                    terminated = True
                    proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    break
        finally:
            t.join(timeout=5.0)
            if proc.stderr is not None:
                try:
                    proc.stderr.close()
                except OSError:
                    pass
        rc = proc.returncode if proc.returncode is not None else -1
    return rc, "".join(stderr_chunks), terminated


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Resumable CP3-240 GPU (+ optional hybrid CPU) siever with batched Hugging Face uploads."
    )
    p.add_argument("--src-dir", type=Path, default=HERE, help="Directory with las_gpu.cu, las_cpu.cpp, headers")
    p.add_argument("--build-dir", type=Path, default=None, help="Directory for compiled binaries (default: <out-dir>/bin)")
    p.add_argument("--poly", type=Path, default=DEFAULT_POLY, help="Path to cp3_240.poly")
    p.add_argument("--out-dir", type=Path, default=Path("/content/cp3_work"), help="Local staging directory")

    # Special-q & sieve parameters (CP3-240 I=16 virgin frontier defaults)
    p.add_argument("--sqside", type=int, default=1, choices=(0, 1))
    p.add_argument("-I", "--log-i", type=int, default=16)
    p.add_argument("--q-start", type=int, default=21_000_000)
    p.add_argument("--q-end", type=int, default=1_500_000_000)
    p.add_argument("--gpu-chunk-q", type=int, default=400_000, help="Special-q span per GPU shard (~8-10 min on G4)")
    p.add_argument("--cpu-chunk-q", type=int, default=80_000, help="Special-q span per hybrid CPU shard (~12-15 min)")
    p.add_argument("--reverse", action="store_true", help="Work downward from --q-end (for parallel 2nd fleet)")
    p.add_argument("--lim0", type=int, default=20_000_000)
    p.add_argument("--lim1", type=int, default=32_000_000)
    p.add_argument("--lpb0", type=int, default=31)
    p.add_argument("--lpb1", type=int, default=32)
    p.add_argument("--mfb0", type=int, default=93)
    p.add_argument("--mfb1", type=int, default=96)
    p.add_argument("--lambda0", type=float, default=2.95)
    p.add_argument("--lambda1", type=float, default=3.00)
    p.add_argument("--ncurves0", type=int, default=18)
    p.add_argument("--ncurves1", type=int, default=22)
    p.add_argument("--galois", type=str, default="autom3.2g", choices=("none", "autom3.2g", "autom2.2g", "autom2-neg"))

    # GPU / Hybrid tuning (0 = auto-detect from GPU SM + VRAM)
    p.add_argument("--streams", type=int, default=0, help="CUDA streams (0=auto: 16 on G4, 12 on 5090, 8 else)")
    p.add_argument("--med-lim", type=int, default=0, help="Tier-1b med-lim (0=auto: 131072 on sm_120, 32768 else)")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--hybrid", action="store_true", default=True, help="Also run las_cpu concurrently (default: on)")
    p.add_argument("--no-hybrid", action="store_false", dest="hybrid", help="GPU-only mode (disable las_cpu)")
    p.add_argument("--cpu-threads", type=int, default=0, help="CPU threads for hybrid mode (0=auto: nproc - streams)")

    # Verification & runtime bounds
    p.add_argument("--verify-first", action="store_true", default=True, help="Run --verify on first chunk per worker")
    p.add_argument("--no-verify-first", action="store_false", dest="verify_first")
    p.add_argument("--verify-all", action="store_true", help="Run --verify on every chunk")
    p.add_argument("--skip-self-test", action="store_true", help="Skip startup ./las_gpu --self-test")
    p.add_argument("--max-hours", type=float, default=11.5, help="Graceful stop after this many hours (0=unlimited)")
    p.add_argument("--max-chunks", type=int, default=0, help="Stop after N completed chunks (0=unlimited)")
    p.add_argument("--heartbeat-sec", type=float, default=60.0, help="Log liveness heartbeat interval (0=off)")

    # Hugging Face upload & state
    p.add_argument("--hf-repo", type=str, default=DEFAULT_HF_REPO)
    p.add_argument("--hf-subdir", type=str, default="", help="Repo subdir (default: raw_canonical_i{I}/sq{sqside})")
    p.add_argument("--hf-token-file", type=Path, default=None, help="Path to file containing HF token")
    p.add_argument("--delete-token-file", action="store_true", help="Delete --hf-token-file immediately after reading")
    p.add_argument("--no-upload", action="store_true", help="Stage shards locally without committing to HF")
    p.add_argument("--no-sieved-ranges", action="store_true", help="Do not download sieved_q_ranges.json")
    p.add_argument("--upload-every-shards", type=int, default=3, help="Batch HF commit every N shards")
    p.add_argument("--upload-every-sec", type=float, default=1200.0, help="Or commit after N seconds since last push")
    p.add_argument("--keep-local", action="store_true", help="Keep local .rels.gz shards after successful HF upload")
    p.add_argument("--worker-id", type=str, default="", help="Worker tag for HF status heartbeat")

    # Testing / override hooks
    p.add_argument("--gpu-bin", type=Path, default=None, help="Use prebuilt las_gpu binary (skip nvcc build)")
    p.add_argument("--cpu-bin", type=Path, default=None, help="Use prebuilt las_cpu binary (skip g++ build)")
    p.add_argument("--dry-run", action="store_true", help="Compute uncovered work plan and exit without sieving")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.q_end <= args.q_start or args.q_start < 2:
        raise ValueError(f"Invalid q range [{args.q_start}, {args.q_end})")

    hf_subdir = args.hf_subdir.strip("/") if args.hf_subdir else f"raw_canonical_i{args.log_i}/sq{args.sqside}"
    worker_id = args.worker_id or f"{socket.gethostname()}_{os.getpid()}"
    out_dir: Path = args.out_dir
    shards_dir = out_dir / "shards"
    tmp_dir = out_dir / "tmp"
    build_dir = args.build_dir or (out_dir / "bin")
    shards_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    prev_sigterm = None
    prev_sigint = None
    in_main_thread = threading.current_thread() is threading.main_thread()

    try:
        if args.hf_token_file and args.hf_token_file.exists():
            try:
                os.chmod(args.hf_token_file, 0o600)
            except OSError:
                pass
        token = resolve_hf_token(args.hf_token_file)
        # Immediately unlink ephemeral token file once loaded into memory (do not leave on disk 11.5h)
        if args.delete_token_file and args.hf_token_file and args.hf_token_file.exists():
            try:
                args.hf_token_file.unlink()
            except OSError:
                pass

        store = HFDatasetStore(args.hf_repo, token=token, enabled=(not args.no_upload and not args.dry_run))

        # 1. Discover already-covered intervals from HF sieved_q_ranges.json + HF subdir + local shards
        covered: List[Tuple[int, int]] = []
        if not args.no_sieved_ranges:
            sieved_data = store.fetch_sieved_q_ranges()
            if sieved_data:
                sieved_cov = extract_covered_intervals_from_sieved_json(sieved_data, args.sqside, args.log_i)
                log(
                    f"Loaded {len(sieved_cov)} already-sieved I>={args.log_i} intervals "
                    f"({sum(b - a for a, b in sieved_cov):,} q-span) from {DEFAULT_SIEVED_JSON_NAME}"
                )
                covered.extend(sieved_cov)

        remote_names = store.list_uploaded_shards(hf_subdir)
        remote_cov: List[Tuple[int, int]] = []
        for fname in remote_names:
            parsed = parse_shard_filename(fname)
            if parsed and parsed[0] == args.sqside and parsed[1] >= args.log_i:
                remote_cov.append((parsed[2], parsed[3]))
        if remote_cov:
            log(
                f"Found {len(remote_names)} uploaded shards in {args.hf_repo}/{hf_subdir} "
                f"({sum(b - a for a, b in merge_intervals(remote_cov)):,} q-span)"
            )
            covered.extend(remote_cov)

        # Check any pending local completed shards (e.g., from an interrupted upload)
        pending_local: List[Tuple[Path, int]] = []
        for p in sorted(shards_dir.glob("*.rels.gz")):
            parsed = parse_shard_filename(p.name)
            if parsed and parsed[0] == args.sqside and parsed[1] >= args.log_i:
                covered.append((parsed[2], parsed[3]))
                if p.name not in remote_names:
                    pending_local.append((p, parsed[2]))

        uncovered = subtract_intervals((args.q_start, args.q_end), covered)
        total_span = args.q_end - args.q_start
        rem_span = sum(b - a for a, b in uncovered)
        log(
            f"Work plan sqside={args.sqside} I={args.log_i} q=[{args.q_start:,}, {args.q_end:,}): "
            f"{len(uncovered)} uncovered segment(s), {rem_span:,} / {total_span:,} q-span remaining "
            f"({100.0 * (total_span - rem_span) / total_span:.2f}% covered)"
        )

        if args.dry_run:
            for a, b in uncovered[:10]:
                log(f"  uncovered: [{a:,}, {b:,}) (width {b - a:,})")
            if len(uncovered) > 10:
                log(f"  ... ({len(uncovered) - 10} more segments)")
            return 0

        # Flush any previously stranded local shards first
        if pending_local and not args.no_upload:
            log(f"Uploading {len(pending_local)} stranded local shard(s) before sieving...")
            files_to_push = [(p, shard_repo_path(hf_subdir, p.name, q0)) for p, q0 in pending_local]
            store.commit_files(files_to_push, f"cp3_240: flush {len(pending_local)} pending shards ({worker_id})")
            if not args.keep_local:
                for p, _ in pending_local:
                    p.unlink(missing_ok=True)

        if rem_span == 0:
            log("Target q range is 100% covered! Nothing left to sieve.")
            return 0

        # 2. Detect hardware & compile/verify binaries (unless overridden for tests)
        if args.gpu_bin:
            hw = GpuHardware("custom-gpu", 32768, 12, 0, 12, 8, os.cpu_count() or 4, 64.0)
            gpu_bin = args.gpu_bin
            cpu_bin = args.cpu_bin if args.hybrid else None
        else:
            hw = detect_hardware(args.device)
            log(
                f"Hardware (device {args.device}): {hw.name} ({hw.vram_mib} MiB, sm_{hw.cc_major}{hw.cc_minor}), "
                f"nvcc {hw.nvcc_major}.{hw.nvcc_minor}, {hw.ncpu} vCPUs, {hw.ram_gib:.1f} GiB RAM"
            )
            gpu_bin, cpu_bin = ensure_binaries(
                args.src_dir,
                build_dir,
                hw,
                device=args.device,
                build_cpu=args.hybrid,
                run_self_test=(not args.skip_self_test),
            )

        streams = args.streams if args.streams > 0 else hw.recommended_streams()
        med_lim = args.med_lim if args.med_lim > 0 else hw.recommended_med_lim()
        cpu_threads = 0
        if args.hybrid and cpu_bin is not None:
            cpu_threads = args.cpu_threads if args.cpu_threads > 0 else hw.recommended_cpu_threads(streams)
            if cpu_threads < 2:
                log(f"Disabling hybrid CPU worker (only {hw.ncpu} vCPUs vs {streams} GPU streams)")
                cpu_threads = 0

        log(
            f"Active config: GPU streams={streams} med_lim={med_lim} chunk_q={args.gpu_chunk_q:,} | "
            f"CPU hybrid={'ON (t=' + str(cpu_threads) + ', chunk_q=' + f'{args.cpu_chunk_q:,}' + ')' if cpu_threads > 0 else 'OFF'} | "
            f"max_hours={args.max_hours}"
        )

        # 3. Signals, work queue, non-blocking uploader, and liveness heartbeat
        wq = WorkQueue(uncovered, reverse=args.reverse, max_chunks=args.max_chunks)
        metrics = SessionMetrics()
        stop_dispatch = threading.Event()
        hard_stop = threading.Event()
        all_done = threading.Event()
        upload_wakeup = threading.Event()
        pending_lock = threading.Lock()
        commit_lock = threading.Lock()
        pending_uploads: List[Tuple[Path, ChunkStats]] = []
        last_upload_ts = [time.time()]
        next_upload_allowed_ts = [0.0]
        fatal_errors: List[str] = []
        status_local = out_dir / f"status_{worker_id}.json"
        log_jsonl = out_dir / "completed_shards.jsonl"

        def _handle_sig(signum: int, _frame: Any) -> None:
            log(f"Received signal {signum}; terminating active workers and flushing completed shards...")
            stop_dispatch.set()
            hard_stop.set()

        if in_main_thread:
            prev_sigterm = signal.signal(signal.SIGTERM, _handle_sig)
            prev_sigint = signal.signal(signal.SIGINT, _handle_sig)

        def flush_uploads(force: bool = False) -> bool:
            """Commit pending shards WITHOUT holding pending_lock across network I/O."""
            # Serialize HF commits (one at a time) without blocking worker threads from staging shards
            if not force and not commit_lock.acquire(blocking=False):
                return True
            if force:
                commit_lock.acquire()
            try:
                with pending_lock:
                    if not pending_uploads:
                        return True
                    now = time.time()
                    if not force:
                        if now < next_upload_allowed_ts[0]:
                            return True
                        if (
                            len(pending_uploads) < args.upload_every_shards
                            and (now - last_upload_ts[0]) < args.upload_every_sec
                        ):
                            return True
                    batch = list(pending_uploads)
                    pending_uploads.clear()

                status_tmp: Optional[Path] = None
                committed = False
                try:
                    snap = metrics.snapshot(worker_id, wq.remaining_q(), hw.name, extra_uploaded=len(batch))
                    status_tmp = status_local.with_name(f"{status_local.name}.tmp.{os.getpid()}")
                    status_tmp.write_text(json.dumps(snap, indent=2) + "\n", encoding="utf-8")

                    files_to_push: List[Tuple[Path, str]] = [
                        (path, st.repo_path) for path, st in batch
                    ]
                    files_to_push.append((status_tmp, f"{hf_subdir}/status/{worker_id}.json"))

                    q_lo = min(st.q0 for _, st in batch)
                    q_hi = max(st.q1 for _, st in batch)
                    batch_rels = sum(st.rels for _, st in batch)
                    msg = (
                        f"cp3_240 I={args.log_i} sq{args.sqside}: +{len(batch)} shards "
                        f"({batch_rels:,} canon rels, q=[{q_lo:,},{q_hi:,})) [{worker_id}]"
                    )
                    if not args.no_upload:
                        log(f"Committing batch to HF: {msg}")
                        # On forced shutdown under SIGTERM, cap retries so we finish inside Colab's grace window
                        retries = 3 if (force and hard_stop.is_set()) else 6
                        store.commit_files(
                            files_to_push,
                            msg,
                            max_retries=retries,
                            cancel_event=(None if force else hard_stop),
                        )
                    committed = True
                    with metrics.lock:
                        metrics.shards_uploaded += len(batch)
                    with pending_lock:
                        last_upload_ts[0] = time.time()
                        next_upload_allowed_ts[0] = 0.0
                    # Update local status before unlinking shards; warn rather than requeue if local cleanup fails.
                    try:
                        os.replace(status_tmp, status_local)
                    except OSError as exc:
                        try:
                            status_tmp.unlink(missing_ok=True)
                        except OSError:
                            pass
                        log(f"WARN: failed to replace local status file {status_local}: {exc}")
                    if not args.no_upload and not args.keep_local:
                        for path, _ in batch:
                            try:
                                path.unlink(missing_ok=True)
                            except OSError as exc:
                                log(f"WARN: failed to unlink uploaded shard {path}: {exc}")
                    return True
                except Exception as exc:
                    if status_tmp is not None:
                        try:
                            status_tmp.unlink(missing_ok=True)
                        except OSError:
                            pass
                    if not committed:
                        # Re-prepend failed batch so shards are preserved for the next upload attempt
                        with pending_lock:
                            pending_uploads[:0] = batch
                            next_upload_allowed_ts[0] = time.time() + 120.0
                        log(f"ERROR during batched HF upload (shards preserved on disk; cooldown 120s): {exc}")
                    else:
                        log(f"WARN post-commit cleanup error in flush_uploads (commit already succeeded): {exc}")
                    with metrics.lock:
                        metrics.errors += 1
                    return False
            finally:
                commit_lock.release()

        def uploader_loop() -> None:
            """Background uploader thread so GPU/CPU workers never stall on HF commits."""
            while not all_done.is_set():
                upload_wakeup.wait(timeout=5.0)
                upload_wakeup.clear()
                if all_done.is_set():
                    break
                try:
                    flush_uploads(force=False)
                except Exception as exc:
                    log(f"ERROR in uploader_loop (continuing): {exc}")

        def heartbeat_loop() -> None:
            if args.heartbeat_sec <= 0:
                return
            while not all_done.wait(timeout=args.heartbeat_sec):
                snap = metrics.snapshot(worker_id, wq.remaining_q(), hw.name)
                log(
                    f"[HEARTBEAT] elapsed={snap['elapsed_hours']:.2f}h "
                    f"shards={snap['shards_done']} (up={snap['shards_uploaded']}) "
                    f"rels={snap['total_rels']:,} tpts={snap['total_tpts']:.3f} "
                    f"eff={snap['effective_bpts_per_s']:.2f} Bpts/s rem_q={snap['remaining_q_span']:,}"
                )

        def check_limits() -> bool:
            if stop_dispatch.is_set() or hard_stop.is_set():
                return True
            if args.max_hours > 0 and (time.time() - metrics.start_ts) >= args.max_hours * 3600.0:
                log(f"Reached --max-hours ({args.max_hours}h); stopping dispatch gracefully.")
                stop_dispatch.set()
                return True
            return False

        def worker_loop(kind: str) -> None:
            chunk_q = args.gpu_chunk_q if kind == "gpu" else args.cpu_chunk_q
            first_chunk = True
            consecutive_failures = 0
            while not check_limits():
                item = wq.pop(chunk_q)
                if item is None:
                    break
                q0, q1 = item
                fname = shard_filename(args.sqside, args.log_i, q0, q1)
                rpath = shard_repo_path(hf_subdir, fname, q0)
                raw_path = tmp_dir / f"{kind}_{q0}_{q1}_{os.getpid()}.rels"
                gz_path = shards_dir / fname
                do_verify = args.verify_all or (args.verify_first and first_chunk)

                if kind == "gpu":
                    cmd = build_las_gpu_cmd(gpu_bin, args.poly, q0, q1, raw_path, args, streams, med_lim, do_verify)
                else:
                    assert cpu_bin is not None
                    cmd = build_las_cpu_cmd(cpu_bin, args.poly, q0, q1, raw_path, args, cpu_threads, do_verify)

                t0 = time.time()
                log(f"[{kind.upper()}] Starting q=[{q0:,}, {q1:,}) (width={q1 - q0:,}, verify={do_verify})")
                rc, err_txt, was_term = run_chunk_subprocess(cmd, hard_stop)
                wall_s = time.time() - t0

                if was_term or (rc != 0 and hard_stop.is_set()):
                    raw_path.unlink(missing_ok=True)
                    wq.requeue((q0, q1))
                    log(f"[{kind.upper()}] Interrupted q=[{q0:,}, {q1:,}); requeued cleanly.")
                    break

                parsed_stats, stderr_err = parse_las_stderr(err_txt)
                if rc != 0 or stderr_err is not None or parsed_stats is None or not raw_path.exists():
                    raw_path.unlink(missing_ok=True)
                    wq.requeue((q0, q1))
                    consecutive_failures += 1
                    with metrics.lock:
                        metrics.errors += 1
                    tail = "\n".join(err_txt.splitlines()[-8:])
                    err_msg = f"[{kind.upper()}] FAILED q=[{q0:,}, {q1:,}) rc={rc} err={stderr_err}: {tail}"
                    log(err_msg)
                    if consecutive_failures >= 3:
                        with metrics.lock:
                            fatal_errors.append(err_msg)
                        stop_dispatch.set()
                        break
                    hard_stop.wait(timeout=5.0)
                    continue

                try:
                    rel_count, gz_bytes, sha256 = validate_and_compress_rels(raw_path, gz_path)
                    expected_rels = int(parsed_stats["rels"])
                    if rel_count != expected_rels:
                        gz_path.unlink(missing_ok=True)
                        raise ValueError(
                            f"Truncated/mismatched shard: stderr reported {expected_rels} rels "
                            f"but validated file contained {rel_count}"
                        )
                except Exception as exc:
                    raw_path.unlink(missing_ok=True)
                    gz_path.unlink(missing_ok=True)
                    wq.requeue((q0, q1))
                    consecutive_failures += 1
                    with metrics.lock:
                        metrics.errors += 1
                    err_msg = f"[{kind.upper()}] Validation/gzip failed q=[{q0:,}, {q1:,}): {exc}"
                    log(err_msg)
                    if consecutive_failures >= 3:
                        with metrics.lock:
                            fatal_errors.append(err_msg)
                        stop_dispatch.set()
                        break
                    continue
                finally:
                    raw_path.unlink(missing_ok=True)

                consecutive_failures = 0
                first_chunk = False
                sqs = int(parsed_stats["sqs"])
                mpts = float(parsed_stats["mpts"])

                st = ChunkStats(
                    worker=kind,
                    sqside=args.sqside,
                    log_i=args.log_i,
                    q0=q0,
                    q1=q1,
                    rels=rel_count,
                    sqs=sqs,
                    mpts=mpts,
                    wall_s=wall_s,
                    filename=fname,
                    repo_path=rpath,
                    gz_bytes=gz_bytes,
                    sha256=sha256,
                )
                metrics.record(st)
                bpts_s = (mpts / 1e3) / max(wall_s, 1e-3)
                log(
                    f"[{kind.upper()}] Done {fname}: {rel_count:,} canon rels from {sqs:,} sqs "
                    f"({mpts/1e3:.2f} Bpts in {wall_s:.1f}s = {bpts_s:.2f} Bpts/s, {gz_bytes/1024:.1f} KiB)"
                )

                with pending_lock:
                    with open(log_jsonl, "a", encoding="utf-8") as flog:
                        flog.write(json.dumps(st.__dict__) + "\n")
                    pending_uploads.append((gz_path, st))
                    if len(pending_uploads) >= args.upload_every_shards:
                        upload_wakeup.set()

        worker_threads: List[threading.Thread] = [
            threading.Thread(target=worker_loop, args=("gpu",), name="gpu-worker")
        ]
        if cpu_threads > 0:
            worker_threads.append(threading.Thread(target=worker_loop, args=("cpu",), name="cpu-worker"))

        up_thread = threading.Thread(target=uploader_loop, name="hf-uploader", daemon=True)
        hb_thread = threading.Thread(target=heartbeat_loop, name="heartbeat", daemon=True)
        up_thread.start()
        hb_thread.start()

        for t in worker_threads:
            t.start()
        for t in worker_threads:
            t.join()

        all_done.set()
        upload_wakeup.set()
        up_thread.join(timeout=60.0)
        hb_thread.join(timeout=5.0)

        # Final flush of all remaining completed shards
        final_flush_ok = flush_uploads(force=True)
        snap = metrics.snapshot(worker_id, wq.remaining_q(), hw.name)
        log(f"Session summary: {json.dumps(snap)}")

        if not final_flush_ok:
            log("ERROR: Final Hugging Face flush failed; completed shards remain saved locally.")
            return 1
        if fatal_errors:
            log(f"Exiting non-zero due to {len(fatal_errors)} fatal worker error(s).")
            return 1
        return 0
    finally:
        if in_main_thread and prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)
        if in_main_thread and prev_sigint is not None:
            signal.signal(signal.SIGINT, prev_sigint)
        if args.delete_token_file and args.hf_token_file and args.hf_token_file.exists():
            try:
                args.hf_token_file.unlink()
            except OSError:
                pass


if __name__ == "__main__":
    sys.exit(main())
