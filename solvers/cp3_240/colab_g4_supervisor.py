#!/usr/bin/env python3
"""Local supervisor driving resumable multi-session Colab G4 sieving via `colab` CLI.

Runs on your local machine (macOS/Linux with `colab` CLI authenticated) and
orchestrates back-to-back Colab G4 (NVIDIA RTX PRO 6000 Blackwell 96 GB + 48 vCPU
EPYC 9B45) sessions safely:
  - Checks `colab usage` before EVERY session, halts if remaining Compute Units
    fall below `--min-cus` (default: 50 CUs) or if `--max-cus-spend` is reached,
    AND auto-caps each session's `--max-hours` to remaining usable CUs so a single
    session never overshoots your budget.
  - Inspects Hugging Face (`sieved_q_ranges.json` + paginated recursive uploaded
    shards) using stdlib HTTP only (no local `huggingface_hub` install required).
  - Uploads a ~100 KB source bundle (`las_gpu.cu`, `las_cpu.cpp`, headers, poly,
    `sieve_gpu_hf.py`) plus a 0600-scoped HF token file (deleted locally & remotely
    immediately after read and in `finally:`).
  - Streams `sieve_gpu_hf.py` live via `colab exec --timeout 900` (paired with a
    60s remote heartbeat and explicit IOPub stdout pumping so long chunks never
    hit `colab exec`'s 30s default idle timeout).
  - Handles `SIGINT`/`SIGTERM` cleanly (interrupting `colab exec` immediately),
    aborts on consecutive failures/zero-progress sessions (preventing infinite
    CU-burning crash loops), and ALWAYS runs verified retry-hardened `colab stop`
    in `finally:` so an idle G4 runtime never leaks 12.35 CU/hr.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from typing import Any, List, Optional, Sequence, Tuple
import urllib.error

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from sieve_gpu_hf import (  # noqa: E402
    DEFAULT_HF_REPO,
    DEFAULT_SIEVED_JSON_NAME,
    extract_covered_intervals_from_sieved_json,
    fetch_hf_tree_paginated,
    fetch_json_http,
    merge_intervals,
    parse_shard_filename,
    resolve_hf_token,
    subtract_intervals,
)

BUNDLE_FILES = (
    "las_common.h",
    "cofac_u192.hpp",
    "las_gpu_kernels.h",
    "las_gpu.cu",
    "las_cpu.cpp",
    "cp3_240.poly",
    "sieve_gpu_hf.py",
)

# Conservative approximate CU/hr rates for session-duration budget capping
# (G4 measured live at 12.35/hr; override with --cu-rate if Google adjusts rates).
DEFAULT_CU_RATES = {
    "G4": 12.35,
    "H100": 20.0,
    "A100": 13.0,
    "L4": 4.8,
    "T4": 1.8,
}

_BALANCE_RE = re.compile(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute units", re.IGNORECASE)
_RATE_RE = re.compile(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)/hr", re.IGNORECASE)
_ASSIGN_RE = re.compile(r"Active assignments:\s*(\d+)", re.IGNORECASE)
# Matches real colab_cli output:
#   [cp3-g4] m-s-abc123 | Hardware: G4 | Shape: Standard | Variant: GPU
#   [?] gpu-g4-s-use5b0-2v9wao5uknqpj | Hardware: G4 | Shape: Standard | Variant: GPU
_SESSION_LINE_RE = re.compile(r"^\[([^\]]+)\]\s+(\S+)\s*\|")


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    print(f"[supervisor {ts}] {msg}", flush=True)


def parse_colab_usage(text: str) -> Tuple[float, float, int]:
    """Parse `colab usage` stdout into (balance_cus, rate_per_hr, active_assignments)."""
    mb = _BALANCE_RE.search(text)
    mr = _RATE_RE.search(text)
    ma = _ASSIGN_RE.search(text)
    if not mb:
        raise ValueError(f"Could not parse Colab balance from `colab usage` output:\n{text}")
    balance = float(mb.group(1))
    rate = float(mr.group(1)) if mr else 0.0
    active = int(ma.group(1)) if ma else 0
    return balance, rate, active


def parse_colab_sessions(text: str) -> List[Tuple[str, str]]:
    """Parse `colab sessions` output into list of (session_name, endpoint) tuples.

    For browser/orphan sessions (`[?] <endpoint> | ...`), session_name is `"?"`.
    """
    out: List[Tuple[str, str]] = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("[colab]"):
            continue
        m = _SESSION_LINE_RE.match(s)
        if m:
            out.append((m.group(1).strip(), m.group(2).strip()))
            continue
        # Fallback for any future plain format "name | ..."
        if "|" in s:
            left = s.split("|", 1)[0].strip()
            if left:
                out.append((left, left))
    return out


def select_attach_target(
    sessions_text: str,
    session_name: str,
    gpu: str,
    attach_endpoint: str = "",
) -> Tuple[str, str, bool]:
    """Select an existing Colab session to attach to from raw `colab sessions` output.

    Returns (name_or_q, endpoint, needs_adopt).
    `needs_adopt` is True when the target is an orphan/browser session (`[?]`).
    """
    entries: List[Tuple[str, str, str]] = []
    for line in sessions_text.splitlines():
        s = line.strip()
        if not s or s.startswith("[colab]"):
            continue
        m = _SESSION_LINE_RE.match(s)
        if m:
            entries.append((m.group(1).strip(), m.group(2).strip(), s))

    if attach_endpoint:
        for name, ep, _raw in entries:
            if ep == attach_endpoint or name == attach_endpoint:
                return (name, ep, name == "?")
        raise RuntimeError(f"Requested --attach-endpoint '{attach_endpoint}' not found in active Colab sessions: {entries}")

    # Prefer an already-named CLI session matching --session
    for name, ep, _raw in entries:
        if name == session_name:
            return (name, ep, False)

    # Otherwise match an orphan/browser session with the requested GPU (e.g. "Hardware: G4")
    gpu_pat = re.compile(rf"Hardware:\s*{re.escape(gpu)}\b", re.IGNORECASE)
    gpu_matches = [(name, ep) for name, ep, raw in entries if name == "?" and gpu_pat.search(raw)]
    if len(gpu_matches) == 1:
        name, ep = gpu_matches[0]
        return (name, ep, True)
    if len(gpu_matches) > 1:
        eps = [ep for _, ep in gpu_matches]
        raise RuntimeError(
            f"Multiple active {gpu} browser sessions found ({eps}); pass --attach-endpoint <endpoint> to pick one."
        )

    # If there is exactly one active orphan session regardless of label, fail clearly if GPU mismatches
    if entries:
        summary = [(n, ep) for n, ep, _ in entries]
        raise RuntimeError(
            f"No active session named '{session_name}' or orphan {gpu} session found. Active sessions: {summary}"
        )
    raise RuntimeError(
        f"No active Colab sessions found to attach to. Connect to a {gpu} runtime in the browser first "
        f"(or omit --attach to allocate one via `colab new`)."
    )


def find_colab_python(colab_bin: str = "colab") -> str:
    """Resolve the Python interpreter used by the `colab` CLI entrypoint shebang."""
    resolved = shutil.which(colab_bin)
    if not resolved:
        raise RuntimeError(f"Could not locate '{colab_bin}' on PATH.")
    real = os.path.realpath(resolved)
    with open(real, "r", encoding="utf-8", errors="ignore") as f:
        first = f.readline().strip()
    if first.startswith("#!"):
        interp = first[2:].strip().split()[0]
        if interp == "/usr/bin/env":
            parts = first[2:].strip().split()
            if len(parts) >= 2:
                env_py = shutil.which(parts[1])
                if env_py:
                    return env_py
        elif os.path.exists(interp):
            return interp
    raise RuntimeError(f"Could not determine Python interpreter from '{real}' shebang: {first!r}")


def build_source_bundle(src_dir: Path, out_tar_gz: Path) -> Path:
    """Create a compact .tar.gz containing only the C++/CUDA/Python sources + poly."""
    missing = [f for f in BUNDLE_FILES if not (src_dir / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing required source files in {src_dir}: {missing}")
    with tarfile.open(out_tar_gz, "w:gz") as tf:
        for fname in BUNDLE_FILES:
            tf.add(src_dir / fname, arcname=fname)
    return out_tar_gz


def query_uncovered_q_span(
    hf_repo: str,
    hf_subdir: str,
    sqside: int,
    log_i: int,
    q_start: int,
    q_end: int,
    token: Optional[str],
    use_sieved_ranges: bool = True,
) -> List[Tuple[int, int]]:
    covered: List[Tuple[int, int]] = []
    if use_sieved_ranges:
        url = f"https://huggingface.co/datasets/{hf_repo}/resolve/main/{DEFAULT_SIEVED_JSON_NAME}"
        try:
            data = fetch_json_http(url, token=token, timeout=30)
            covered.extend(extract_covered_intervals_from_sieved_json(data, sqside, log_i))
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise

    entries = fetch_hf_tree_paginated(hf_repo, hf_subdir, token=token, timeout=30)
    for entry in entries:
        p = entry.get("path", "")
        if not p.endswith(".rels.gz"):
            continue
        parsed = parse_shard_filename(p)
        if parsed and parsed[0] == sqside and parsed[1] >= log_i:
            covered.append((parsed[2], parsed[3]))

    return subtract_intervals((q_start, q_end), merge_intervals(covered))


def compute_effective_session_hours(
    requested_hours: float,
    balance_cus: float,
    min_cus: float,
    max_cus_spend: float,
    spent_cus: float,
    cu_rate: float,
    buffer_cus: float = 2.0,
) -> float:
    """Cap session duration so a single session cannot overshoot min_cus or max_cus_spend."""
    usable = balance_cus - min_cus
    if max_cus_spend > 0:
        usable = min(usable, max_cus_spend - spent_cus)
    usable -= buffer_cus
    if usable <= 0 or cu_rate <= 0:
        return 0.0
    max_affordable = usable / cu_rate
    return round(min(requested_hours, max_affordable), 3)


def generate_remote_bootstrap_script(worker_args: Sequence[str]) -> str:
    """Generate the Python script executed via `colab exec -s <name> -f ...`.

    Explicitly pumps subprocess stdout/stderr line-by-line to Python's sys.stdout
    so Jupyter IOPub streams every log & heartbeat line back to `colab exec`,
    and always deletes `/content/.hf_token` in `finally:`.
    """
    args_json = json.dumps(list(worker_args))
    return f"""import json, os, subprocess, sys

TOKEN_PATH = "/content/.hf_token"
rc = 1
try:
    os.makedirs("/content/cp3_src", exist_ok=True)
    if os.path.exists(TOKEN_PATH):
        os.chmod(TOKEN_PATH, 0o600)
    subprocess.run(["tar", "xzf", "/content/cp3_g4_bundle.tar.gz", "-C", "/content/cp3_src"], check=True)

    try:
        import huggingface_hub  # noqa: F401
    except ImportError:
        p_pip = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        if p_pip.stdout:
            sys.stdout.write(p_pip.stdout)
            sys.stdout.flush()
        if p_pip.returncode != 0:
            sys.exit(p_pip.returncode)

    worker_args = json.loads({args_json!r})
    cmd = [sys.executable, "-u", "/content/cp3_src/sieve_gpu_hf.py"] + worker_args
    with subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    ) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
        rc = proc.wait()
finally:
    if os.path.exists(TOKEN_PATH):
        try:
            os.unlink(TOKEN_PATH)
        except OSError:
            pass
sys.exit(rc)
"""


def render_colab_notebook_snippet(args: argparse.Namespace) -> str:
    """Print a self-contained cell for Colab Pro+ browser Background Execution."""
    hf_subdir = args.hf_subdir.strip("/") if args.hf_subdir else f"raw_canonical_i{args.log_i}/sq{args.sqside}"
    hyb_flag = "--hybrid" if args.hybrid else "--no-hybrid"
    rev_flag = " --reverse" if args.reverse else ""
    q_repo = shlex.quote(args.hf_repo)
    q_sub = shlex.quote(hf_subdir)
    return f"""# Paste into a Google Colab G4 (RTX PRO 6000) notebook cell.
# Store your Hugging Face write token in Colab Secrets (key icon on left) as HF_TOKEN.
import os, subprocess
from google.colab import userdata

os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
if not os.path.exists("/content/ecdlp-live-toolkit"):
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/gevermann/ecdlp-live-toolkit.git", "/content/ecdlp-live-toolkit"], check=True)
else:
    subprocess.run(["git", "-C", "/content/ecdlp-live-toolkit", "pull", "--ff-only"], check=True)

!python3 -u /content/ecdlp-live-toolkit/solvers/cp3_240/sieve_gpu_hf.py \\
    --hf-repo {q_repo} --hf-subdir {q_sub} \\
    --sqside {args.sqside} -I {args.log_i} \\
    --q-start {args.q_start} --q-end {args.q_end} \\
    --gpu-chunk-q {args.gpu_chunk_q} --cpu-chunk-q {args.cpu_chunk_q} \\
    {hyb_flag}{rev_flag} --max-hours {args.session_hours}
"""


class ColabCLI:
    """Thin mockable wrapper around the `colab` CLI with timeouts and retries."""

    def __init__(self, colab_bin: str = "colab", auth: Optional[str] = None, public_api: bool = False):
        self.colab_bin = colab_bin
        self.auth = auth
        self.public_api = public_api
        self.base_flags: List[str] = []
        if auth:
            self.base_flags.extend(["--auth", auth])
        if public_api:
            self.base_flags.append("--public-api")

    def _cmd(self, *args: str) -> List[str]:
        return [self.colab_bin, *self.base_flags, *args]

    def _run_retry(self, cmd: Sequence[str], timeout: float = 60.0, retries: int = 3) -> subprocess.CompletedProcess:
        delay = 5.0
        last_err: Optional[Exception] = None
        for attempt in range(1, retries + 1):
            try:
                res = subprocess.run(cmd, text=True, capture_output=True, timeout=timeout)
                if res.returncode == 0:
                    return res
                last_err = RuntimeError(
                    f"Command {' '.join(cmd)} failed (rc={res.returncode}): {res.stdout.strip()} {res.stderr.strip()}"
                )
            except (subprocess.TimeoutExpired, OSError) as exc:
                last_err = exc
            if attempt < retries:
                time.sleep(delay)
                delay = min(delay * 2.0, 30.0)
        assert last_err is not None
        raise last_err

    def usage(self) -> Tuple[float, float, int]:
        res = self._run_retry(self._cmd("usage"), timeout=60.0, retries=3)
        return parse_colab_usage(res.stdout)

    def sessions_raw(self) -> str:
        res = self._run_retry(self._cmd("sessions"), timeout=60.0, retries=3)
        return res.stdout

    def sessions(self) -> List[Tuple[str, str]]:
        return parse_colab_sessions(self.sessions_raw())

    def adopt_assignment(self, endpoint: str, name: str) -> None:
        """Register an existing server-side (browser/orphan) Colab assignment under `name`.

        Uses colab_cli's own authenticated Client & StateStore inside colab's venv Python
        so subsequent `colab upload`, `colab exec`, and `colab stop` work directly.
        """
        colab_py = find_colab_python(self.colab_bin)
        auth_val = self.auth or "oauth2"
        pub_val = "True" if self.public_api else "None"
        helper = (
            "import os, sys\n"
            "from colab_cli.auth import AuthProvider, get_credentials\n"
            "from colab_cli.client import Client, Prod\n"
            "from colab_cli.state import SessionState, SettingsStore, StateStore\n"
            "endpoint, name, auth_val, pub_raw = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]\n"
            "settings_store = SettingsStore()\n"
            "use_public = settings_store.load().use_public_api if pub_raw == 'None' else (pub_raw == 'True')\n"
            "oauth_cfg = os.path.expanduser('~/.colab-cli-oauth-config.json')\n"
            "creds = get_credentials(oauth_cfg, provider=AuthProvider(auth_val))\n"
            "client = Client(Prod(), creds, use_public_api=use_public, settings_store=settings_store)\n"
            "assignments = client.list_assignments()\n"
            "match = next((a for a in assignments if a.endpoint == endpoint), None)\n"
            "if match is None:\n"
            "    sys.stderr.write(f'Assignment {endpoint} not found on server\\n')\n"
            "    sys.exit(1)\n"
            "info = match.runtime_proxy_info\n"
            "s = SessionState(\n"
            "    name=name,\n"
            "    token=info.token,\n"
            "    url=info.url,\n"
            "    endpoint=match.endpoint,\n"
            "    token_expires_at=info.expires_at(),\n"
            "    variant=match.variant.name if hasattr(match.variant, 'name') else str(match.variant),\n"
            "    accelerator=match.accelerator.value if hasattr(match.accelerator, 'value') else str(match.accelerator),\n"
            "    machine_shape=match.machine_shape.name if hasattr(match.machine_shape, 'name') else str(match.machine_shape),\n"
            ")\n"
            "StateStore().add(s)\n"
            "print(f'Adopted {match.endpoint} ({s.accelerator}) as {name}')\n"
        )
        res = subprocess.run(
            [colab_py, "-c", helper, endpoint, name, auth_val, pub_val],
            text=True,
            capture_output=True,
            timeout=60.0,
        )
        if res.returncode != 0:
            raise RuntimeError(f"Failed to adopt Colab assignment '{endpoint}': {res.stdout}\n{res.stderr}")
        if res.stdout.strip():
            log(res.stdout.strip())

    def new_session(self, name: str, gpu: str) -> None:
        res = subprocess.run(
            self._cmd("new", "-s", name, "--gpu", gpu),
            text=True,
            capture_output=True,
            timeout=300.0,
        )
        if res.returncode != 0:
            raise RuntimeError(f"colab new failed (rc={res.returncode}): {res.stdout}\n{res.stderr}")

    def upload(self, name: str, local_path: Path, remote_path: str) -> None:
        self._run_retry(
            self._cmd("upload", "-s", name, str(local_path), remote_path),
            timeout=120.0,
            retries=3,
        )

    def exec_file(
        self,
        name: str,
        script_path: Path,
        idle_timeout_sec: float = 900.0,
        stop_event: Optional[threading.Event] = None,
    ) -> int:
        cmd = self._cmd("exec", "-s", name, "--timeout", str(idle_timeout_sec), "-f", str(script_path))
        with subprocess.Popen(cmd) as proc:
            while proc.poll() is None:
                if stop_event is not None and stop_event.wait(timeout=0.5):
                    log(f"Interrupting running `colab exec` for '{name}'...")
                    proc.terminate()
                    try:
                        proc.wait(timeout=15.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    return -1
                if stop_event is None:
                    time.sleep(0.5)
            return proc.returncode if proc.returncode is not None else -1

    def stop(self, name_or_endpoint: str) -> bool:
        """Stop session with timeout + retries; returns True if stop command succeeded."""
        delay = 5.0
        for attempt in range(1, 6):
            try:
                res = subprocess.run(
                    self._cmd("stop", "-s", name_or_endpoint),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=60.0,
                    check=False,
                )
                if res.returncode == 0 or "not found" in res.stdout.lower():
                    return True
                log(f"colab stop '{name_or_endpoint}' attempt {attempt}/5 failed (rc={res.returncode}): {res.stdout.strip()}")
            except (subprocess.TimeoutExpired, OSError) as exc:
                log(f"colab stop '{name_or_endpoint}' attempt {attempt}/5 error: {exc}")
            if attempt < 5:
                time.sleep(delay)
                delay = min(delay * 2.0, 30.0)
        return False


def safe_stop_and_verify(cli: ColabCLI, session_name: str) -> None:
    """Stop `session_name` while shielded from duplicate SIGINT/SIGTERM, then verify it is gone."""
    in_main = threading.current_thread() is threading.main_thread()
    old_int = signal.signal(signal.SIGINT, signal.SIG_IGN) if in_main else None
    old_term = signal.signal(signal.SIGTERM, signal.SIG_IGN) if in_main else None
    try:
        cli.stop(session_name)
        try:
            remaining = cli.sessions()
            for sname, endpoint in remaining:
                if sname == session_name or endpoint == session_name:
                    log(f"WARNING: Session '{session_name}' ({endpoint}) still present after stop; stopping by endpoint...")
                    cli.stop(endpoint)
        except Exception as exc:
            log(f"WARNING: Could not verify post-stop sessions: {exc}")
    finally:
        if in_main and old_int is not None:
            signal.signal(signal.SIGINT, old_int)
        if in_main and old_term is not None:
            signal.signal(signal.SIGTERM, old_term)


def run_supervised_campaign(args: argparse.Namespace, cli: Optional[ColabCLI] = None) -> int:
    cli = cli or ColabCLI(colab_bin=args.colab_bin, auth=args.colab_auth, public_api=args.public_api)
    hf_subdir = args.hf_subdir.strip("/") if args.hf_subdir else f"raw_canonical_i{args.log_i}/sq{args.sqside}"
    cu_rate = args.cu_rate if args.cu_rate > 0 else DEFAULT_CU_RATES.get(args.gpu.upper(), 12.35)

    if args.print_notebook_cell:
        print(render_colab_notebook_snippet(args))
        return 0

    token = resolve_hf_token(args.hf_token_file)
    if not token and not args.no_upload and not args.dry_run:
        raise RuntimeError(
            "No Hugging Face token found locally. Set HF_TOKEN, pass --hf-token-file, or login via `hf auth login`."
        )

    start_balance, cur_rate, active_count = cli.usage()
    log(
        f"Colab account: {start_balance:.2f} CUs available "
        f"(rate={cur_rate:.2f}/hr, active_assignments={active_count})"
    )

    uncovered = query_uncovered_q_span(
        args.hf_repo,
        hf_subdir,
        args.sqside,
        args.log_i,
        args.q_start,
        args.q_end,
        token=token,
        use_sieved_ranges=(not args.no_sieved_ranges),
    )
    rem_q = sum(b - a for a, b in uncovered)
    log(
        f"HF target {args.hf_repo}/{hf_subdir}: {len(uncovered)} uncovered segment(s), "
        f"{rem_q:,} q-span left in [{args.q_start:,}, {args.q_end:,})"
    )

    usable_cus = max(0.0, start_balance - args.min_cus)
    if args.max_cus_spend > 0:
        usable_cus = min(usable_cus, args.max_cus_spend)
    est_hrs = usable_cus / cu_rate if cu_rate > 0 else 0.0
    log(
        f"Budget guardrail: min_cus={args.min_cus:.1f}, max_spend={args.max_cus_spend or 'all'} -> "
        f"usable={usable_cus:.1f} CUs (~{est_hrs:.1f} {args.gpu} hrs @ {cu_rate:.2f} CU/hr)"
    )

    if args.dry_run:
        log("Dry run complete (0 CUs spent, no VM allocated).")
        return 0

    if rem_q == 0:
        log("Target q range is already 100% covered on Hugging Face!")
        return 0

    stop_event = threading.Event()
    in_main = threading.current_thread() is threading.main_thread()
    prev_int = None
    prev_term = None

    def _sig_handler(signum: int, _frame: Any) -> None:
        stop_event.set()
        log(f"Received signal {signum}; interrupting active Colab exec and stopping VM cleanly.")

    if in_main:
        prev_int = signal.signal(signal.SIGINT, _sig_handler)
        prev_term = signal.signal(signal.SIGTERM, _sig_handler)

    session_idx = 0
    consecutive_failures = 0
    exit_code = 0
    try:
        while not stop_event.is_set():
            if args.max_sessions > 0 and session_idx >= args.max_sessions:
                log(f"Reached --max-sessions ({args.max_sessions}); done.")
                break

            bal, _rate, active = cli.usage()
            spent = max(0.0, start_balance - bal)
            eff_hours = compute_effective_session_hours(
                requested_hours=args.session_hours,
                balance_cus=bal,
                min_cus=args.min_cus,
                max_cus_spend=args.max_cus_spend,
                spent_cus=spent,
                cu_rate=cu_rate,
            )
            log(
                f"Pre-session check #{session_idx + 1}: balance={bal:.2f} CUs "
                f"(spent={spent:.2f}, active={active}, eff_hours={eff_hours:.2f}h)"
            )
            if bal < args.min_cus:
                log(f"Balance {bal:.2f} < --min-cus {args.min_cus:.2f}; stopping safely.")
                break
            if args.max_cus_spend > 0 and spent >= args.max_cus_spend:
                log(f"Spent {spent:.2f} >= --max-cus-spend {args.max_cus_spend:.2f}; stopping safely.")
                break
            if eff_hours < args.min_session_hours:
                log(
                    f"Affordable session duration {eff_hours:.2f}h < --min-session-hours "
                    f"{args.min_session_hours:.2f}h; stopping safely without overshooting CU budget."
                )
                break

            uncovered_before = query_uncovered_q_span(
                args.hf_repo,
                hf_subdir,
                args.sqside,
                args.log_i,
                args.q_start,
                args.q_end,
                token=token,
                use_sieved_ranges=(not args.no_sieved_ranges),
            )
            rem_q_before = sum(b - a for a, b in uncovered_before)
            if rem_q_before == 0:
                log("Target q range is now 100% covered on Hugging Face! Campaign complete.")
                break

            attach_mode = bool(args.attach or args.attach_endpoint)
            if attach_mode:
                raw_sessions = cli.sessions_raw()
                tgt_name, tgt_ep, needs_adopt = select_attach_target(
                    raw_sessions, args.session, args.gpu, args.attach_endpoint
                )
                if needs_adopt:
                    log(f"Adopting browser/orphan Colab session '{tgt_ep}' as '{args.session}'...")
                    cli.adopt_assignment(tgt_ep, args.session)
                else:
                    log(f"Attaching to existing Colab session '{tgt_name}' ({tgt_ep})...")
                active_session_name = args.session if needs_adopt else tgt_name
                allocated = True
            else:
                active_session_name = args.session
                # Clean up any stale session with our name AND check for unrelated active sessions
                existing = cli.sessions()
                matching = [(n, ep) for n, ep in existing if n == args.session or ep == args.session]
                others = [(n, ep) for n, ep in existing if n != args.session and ep != args.session]
                if matching:
                    for n, ep in matching:
                        log(f"Stopping stale session '{n}' ({ep}) before fresh allocation...")
                        safe_stop_and_verify(cli, ep)
                    if stop_event.wait(timeout=3.0):
                        break
                if others and not args.force:
                    raise RuntimeError(
                        f"Another Colab session is already active ({others}); "
                        f"stop it first, pass --attach, or pass --force."
                    )

                known_endpoints = {ep for _, ep in others}
                # Allocate fresh G4 VM with backoff on transient 503 (checking for orphans on timeout)
                allocated = False
                delay = 30.0
                for attempt in range(1, args.alloc_retries + 1):
                    if stop_event.is_set():
                        break
                    try:
                        log(f"Provisioning Colab {args.gpu} session '{args.session}' (attempt {attempt}/{args.alloc_retries})...")
                        cli.new_session(args.session, args.gpu)
                        allocated = True
                        break
                    except Exception as exc:
                        log(f"Allocation attempt {attempt} failed: {exc}")
                        # Guard against ReadTimeout having actually created a backend assignment
                        # (which appears as "?" because sessions.json isn't written until return).
                        try:
                            for n, ep in cli.sessions():
                                if n == args.session or (n == "?" and ep not in known_endpoints):
                                    log(f"Cleaning up partial allocation '{n}' ({ep}) after error...")
                                    safe_stop_and_verify(cli, ep)
                        except Exception:
                            pass
                        if attempt == args.alloc_retries:
                            break
                        log(f"Waiting {delay:.0f}s before retry...")
                        if stop_event.wait(timeout=delay):
                            break
                        delay = min(delay * 2.0, 300.0)

            if not allocated:
                if not stop_event.is_set():
                    log("Could not allocate Colab runtime after retries; exiting non-zero.")
                    exit_code = 1
                break

            if stop_event.is_set():
                if not args.no_stop_on_exit:
                    log("Stop requested right after allocation; terminating VM immediately...")
                    safe_stop_and_verify(cli, active_session_name)
                break

            session_idx += 1
            worker_id = f"colab_{args.gpu.lower()}_s{session_idx}_{int(time.time())}"
            rc = 1

            with tempfile.TemporaryDirectory(prefix="cp3_colab_") as td:
                td_path = Path(td)
                bundle_path = td_path / "cp3_g4_bundle.tar.gz"
                build_source_bundle(args.src_dir, bundle_path)

                bootstrap_path = td_path / "bootstrap.py"
                tok_tmp: Optional[Path] = None

                try:
                    cli.upload(active_session_name, bundle_path, "/content/cp3_g4_bundle.tar.gz")

                    worker_args = [
                        "--src-dir", "/content/cp3_src",
                        "--poly", "/content/cp3_src/cp3_240.poly",
                        "--out-dir", "/content/cp3_work",
                        "--hf-repo", args.hf_repo,
                        "--hf-subdir", hf_subdir,
                        "--sqside", str(args.sqside),
                        "-I", str(args.log_i),
                        "--q-start", str(args.q_start),
                        "--q-end", str(args.q_end),
                        "--gpu-chunk-q", str(args.gpu_chunk_q),
                        "--cpu-chunk-q", str(args.cpu_chunk_q),
                        "--streams", str(args.streams),
                        "--med-lim", str(args.med_lim),
                        "--cpu-threads", str(args.cpu_threads),
                        "--max-hours", str(eff_hours),
                        "--heartbeat-sec", str(args.heartbeat_sec),
                        "--upload-every-shards", str(args.upload_every_shards),
                        "--upload-every-sec", str(args.upload_every_sec),
                        "--worker-id", worker_id,
                    ]
                    if args.hybrid:
                        worker_args.append("--hybrid")
                    else:
                        worker_args.append("--no-hybrid")
                    if args.reverse:
                        worker_args.append("--reverse")
                    if args.no_upload:
                        worker_args.append("--no-upload")
                    if args.no_sieved_ranges:
                        worker_args.append("--no-sieved-ranges")
                    if args.max_chunks_per_session > 0:
                        worker_args.extend(["--max-chunks", str(args.max_chunks_per_session)])

                    if token and not args.no_upload:
                        tok_tmp = td_path / ".hf_token"
                        fd = os.open(str(tok_tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                        try:
                            os.write(fd, (token + "\n").encode("utf-8"))
                        finally:
                            os.close(fd)
                        cli.upload(active_session_name, tok_tmp, "/content/.hf_token")
                        tok_tmp.unlink(missing_ok=True)
                        worker_args.extend(["--hf-token-file", "/content/.hf_token", "--delete-token-file"])

                    bootstrap_path.write_text(generate_remote_bootstrap_script(worker_args), encoding="utf-8")
                    log(
                        f"Running remote worker '{worker_id}' on '{active_session_name}' "
                        f"(max {eff_hours:.2f}h, idle timeout {args.exec_idle_timeout:.0f}s)..."
                    )
                    rc = cli.exec_file(
                        active_session_name,
                        bootstrap_path,
                        idle_timeout_sec=args.exec_idle_timeout,
                        stop_event=stop_event,
                    )
                    log(f"Remote session '{active_session_name}' exited with rc={rc}")
                finally:
                    if tok_tmp is not None:
                        tok_tmp.unlink(missing_ok=True)
                    if args.no_stop_on_exit:
                        log(
                            f"WARNING: --no-stop-on-exit set; leaving Colab session '{active_session_name}' "
                            f"RUNNING (still burning CUs until stopped)."
                        )
                    else:
                        log(f"Stopping Colab session '{active_session_name}' to prevent idle CU burn...")
                        safe_stop_and_verify(cli, active_session_name)

            if attach_mode:
                if rc != 0:
                    exit_code = rc if rc > 0 else 1
                break

            if stop_event.is_set():
                break

            # Progress & consecutive-failure guardrail (prevents infinite CU-burning crash loops)
            made_progress = True
            if not args.no_upload:
                try:
                    uncovered_after = query_uncovered_q_span(
                        args.hf_repo,
                        hf_subdir,
                        args.sqside,
                        args.log_i,
                        args.q_start,
                        args.q_end,
                        token=token,
                        use_sieved_ranges=(not args.no_sieved_ranges),
                    )
                    rem_q_after = sum(b - a for a, b in uncovered_after)
                    made_progress = rem_q_after < rem_q_before
                    log(
                        f"Post-session HF progress: rem_q {rem_q_before:,} -> {rem_q_after:,} "
                        f"(delta={rem_q_before - rem_q_after:,})"
                    )
                except Exception as exc:
                    log(f"WARNING: Could not query post-session HF progress: {exc}")

            if rc != 0 or not made_progress:
                consecutive_failures += 1
                log(
                    f"WARNING: Session #{session_idx} failed or made no HF progress "
                    f"(rc={rc}, made_progress={made_progress}, streak={consecutive_failures}/{args.max_consecutive_failures})"
                )
                if consecutive_failures >= args.max_consecutive_failures:
                    log("Aborting campaign to prevent burning CUs on repeated failures.")
                    exit_code = 1
                    break
                backoff = min(args.cooldown_sec * (2 ** (consecutive_failures - 1)), 600.0)
                if stop_event.wait(timeout=backoff):
                    break
            else:
                consecutive_failures = 0
                if args.max_sessions == 0 or session_idx < args.max_sessions:
                    log(f"Cooling down {args.cooldown_sec}s before next session check...")
                    if stop_event.wait(timeout=args.cooldown_sec):
                        break
    finally:
        if in_main and prev_int is not None:
            signal.signal(signal.SIGINT, prev_int)
        if in_main and prev_term is not None:
            signal.signal(signal.SIGTERM, prev_term)

    try:
        bal_end, rate_end, active_end = cli.usage()
        log(
            f"Supervisor finished after {session_idx} session(s): "
            f"balance={bal_end:.2f} CUs (spent={max(0.0, start_balance - bal_end):.2f} CUs), "
            f"rate={rate_end:.2f}/hr, active={active_end}"
        )
    except Exception as exc:
        log(f"Supervisor finished after {session_idx} session(s) (final usage query failed: {exc})")
    return exit_code


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Local supervisor for resumable multi-session Colab G4 + Hugging Face sieving."
    )
    p.add_argument("--src-dir", type=Path, default=HERE)
    p.add_argument("--session", type=str, default="cp3-g4", help="Colab session name")
    p.add_argument("--gpu", type=str, default="G4", help="Colab GPU accelerator (default: G4)")
    p.add_argument("--colab-bin", type=str, default="colab")
    p.add_argument("--colab-auth", type=str, default=None, choices=("oauth2", "adc"))
    p.add_argument("--public-api", action="store_true")

    # Campaign & sieve range
    p.add_argument("--hf-repo", type=str, default=DEFAULT_HF_REPO)
    p.add_argument("--hf-subdir", type=str, default="")
    p.add_argument("--hf-token-file", type=Path, default=None)
    p.add_argument("--no-upload", action="store_true")
    p.add_argument("--no-sieved-ranges", action="store_true")
    p.add_argument("--sqside", type=int, default=1, choices=(0, 1))
    p.add_argument("-I", "--log-i", type=int, default=16)
    p.add_argument("--q-start", type=int, default=21_000_000)
    p.add_argument("--q-end", type=int, default=1_500_000_000)
    p.add_argument("--gpu-chunk-q", type=int, default=400_000)
    p.add_argument("--cpu-chunk-q", type=int, default=80_000)
    p.add_argument("--streams", type=int, default=0)
    p.add_argument("--med-lim", type=int, default=0)
    p.add_argument("--cpu-threads", type=int, default=0)
    p.add_argument("--hybrid", action="store_true", default=True)
    p.add_argument("--no-hybrid", action="store_false", dest="hybrid")
    p.add_argument("--reverse", action="store_true")

    # Session & CU guardrails
    p.add_argument("--session-hours", type=float, default=11.5, help="Max wall hours per Colab session")
    p.add_argument("--min-session-hours", type=float, default=0.25, help="Minimum affordable hours to launch a session")
    p.add_argument("--max-sessions", type=int, default=0, help="Max sessions to run (0=until done or CU floor)")
    p.add_argument("--max-chunks-per-session", type=int, default=0, help="Cap chunks/session (useful for smoke tests)")
    p.add_argument("--min-cus", type=float, default=50.0, help="Stop when Colab balance drops below this floor")
    p.add_argument("--max-cus-spend", type=float, default=0.0, help="Max CUs to spend across this run (0=unlimited)")
    p.add_argument("--cu-rate", type=float, default=0.0, help="Override GPU CU/hr rate for budget capping (0=default)")
    p.add_argument("--heartbeat-sec", type=float, default=60.0, help="Remote heartbeat log interval")
    p.add_argument("--exec-idle-timeout", type=float, default=900.0, help="colab exec --timeout seconds (0=unlimited)")
    p.add_argument("--max-consecutive-failures", type=int, default=3, help="Abort after N failed/no-progress sessions")
    p.add_argument("--upload-every-shards", type=int, default=3)
    p.add_argument("--upload-every-sec", type=float, default=1200.0)
    p.add_argument("--alloc-retries", type=int, default=6)
    p.add_argument("--cooldown-sec", type=float, default=30.0)
    p.add_argument("--force", action="store_true", help="Proceed even if another Colab session is active")
    p.add_argument(
        "--attach",
        action="store_true",
        help="Attach to an already-active session (named --session or sole browser [?] GPU runtime) instead of calling `colab new`",
    )
    p.add_argument(
        "--attach-endpoint",
        type=str,
        default="",
        help="Explicitly attach to an existing Colab runtime endpoint from `colab sessions`",
    )
    p.add_argument(
        "--no-stop-on-exit",
        action="store_true",
        help="Leave the Colab session running after exit (useful with --attach when chaining runs on a warm G4)",
    )
    p.add_argument("--dry-run", action="store_true", help="Check CU balance & HF uncovered work without allocating")
    p.add_argument("--print-notebook-cell", action="store_true", help="Print a pasteable Colab notebook cell and exit")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    return run_supervised_campaign(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
