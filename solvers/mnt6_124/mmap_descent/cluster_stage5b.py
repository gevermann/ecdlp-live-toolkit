#!/usr/bin/env python3
"""Persistent multi-GPU Stage 5b work-stealing & racing pool for MNT6-124.

Manages the local GPU plus optional persistent SSH GPU workers on other hosts.

Remote worker list: by default no remote workers are used.  They are read from the JSON
file named by the environment variable MNT6_5B_WORKERS, a list of objects
  [{"name": "gpu2", "ssh": "user@gpu2", "threads": 16, "dir": "/path/to/mmap_descent", "rank": 1}, ...]
where "dir" is the directory holding stage5b_gpu_worker.py, the descent library and
mnt6_raullen_fb.bin on that host.  MNT6_5B_HOSTS optionally restricts the list to a
comma-separated subset of worker names.

Supports:
  - Dynamic work-stealing across heterogeneous GPUs (fast GPUs pull more jobs).
  - Multi-W schedule racing when idle GPUs are available, with immediate
    as-completed streaming and cancellation of unstarted jobs.
  - Piggybacked monotonic extra-ideal cache sync between search calls.
  - Graceful offline-host tolerance and mid-run failover to remaining GPUs.
"""
from __future__ import annotations

import collections
import heapq
import json
import os
import posixpath
import selectors
import shlex
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

def load_default_gpu_workers() -> list[dict]:
    """Remote GPU workers listed in $MNT6_5B_WORKERS (JSON file); none by default."""
    cfg = os.environ.get("MNT6_5B_WORKERS", "").strip()
    if not cfg:
        return []
    out = []
    with open(cfg) as f:
        for i, w in enumerate(json.load(f), start=1):
            w = dict(w)
            if not w.get("ssh"):
                raise ValueError(f"MNT6_5B_WORKERS entry {i} needs an 'ssh' target")
            if not w.get("dir"):
                raise ValueError(f"MNT6_5B_WORKERS entry {i} needs a remote 'dir'")
            w.setdefault("name", w["ssh"])
            w.setdefault("threads", 16)
            w.setdefault("rank", i)
            out.append(w)
    return out


DEFAULT_GPU_WORKERS = None  # resolved lazily by load_default_gpu_workers()


@dataclass
class Stage5bJob:
    job_id: int
    priority: int
    params: dict[str, Any]
    cancelled: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)
    result: Optional[list[tuple[tuple[int, int, int], tuple[int, int, int], int, int]]] = None
    worker_name: str = ""
    dt: float = 0.0
    error: Optional[Exception] = None
    retries: int = 0
    on_complete: Optional[Callable[['Stage5bJob'], None]] = None

    def finish(self, result, worker_name: str, dt: float, error: Optional[Exception] = None):
        self.result = result
        self.worker_name = worker_name
        self.dt = dt
        self.error = error
        self.done.set()
        if self.on_complete is not None:
            try:
                self.on_complete(self)
            except Exception:
                pass


class _WorkerState:
    def __init__(self, name: str, rank: int, threads: int, local: bool = False, cfg: Optional[dict] = None):
        self.name = name
        self.rank = rank
        self.threads = threads
        self.local = local
        self.cfg = cfg or {}
        self.proc: Optional[subprocess.Popen] = None
        self.alive = False
        self.busy = False
        self.has_cuda = False
        self.synced_extra_idx = 0
        self.jobs_done = 0
        self.cands_found = 0
        self.gpu_s = 0.0
        self.errors = 0
        self.thread: Optional[threading.Thread] = None
        self.boot_thread: Optional[threading.Thread] = None
        self.stderr_thread: Optional[threading.Thread] = None
        self.stdin_lock = threading.Lock()
        self.stdout_buf: bytearray = bytearray()
        self.stderr_tail: collections.deque = collections.deque(maxlen=32)


def _close_pipes(
    proc: Optional[subprocess.Popen],
    include_stdin: bool = True,
    include_stdout: bool = True,
    include_stderr: bool = True,
) -> None:
    if proc is None:
        return
    streams = []
    if include_stdin:
        streams.append(proc.stdin)
    if include_stdout:
        streams.append(proc.stdout)
    if include_stderr:
        streams.append(proc.stderr)
    for st in streams:
        if st is not None:
            try:
                st.close()
            except Exception:
                pass


def _close_proc(
    proc: Optional[subprocess.Popen],
    kill: bool = True,
    err_thread: Optional[threading.Thread] = None,
    include_stdin: bool = True,
    include_stdout: bool = True,
) -> None:
    if proc is None:
        return
    if kill:
        try:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=2)
        except Exception:
            pass
    if err_thread is not None and err_thread.is_alive() and err_thread is not threading.current_thread():
        err_thread.join(timeout=0.5)
    err_alive = err_thread is not None and err_thread.is_alive()
    _close_pipes(
        proc,
        include_stdin=include_stdin,
        include_stdout=include_stdout,
        include_stderr=not err_alive,
    )


def _start_stderr_drain(tail: collections.deque, proc: subprocess.Popen, name: str) -> Optional[threading.Thread]:
    err_stream = proc.stderr
    if err_stream is None:
        return None

    def _drain():
        try:
            for line in err_stream:
                tail.append(line.rstrip("\r\n"))
        except Exception:
            pass

    th = threading.Thread(target=_drain, name=f"stderr-{name}", daemon=True)
    th.start()
    return th


def _stderr_summary(ws: _WorkerState) -> str:
    if not ws.stderr_tail:
        return ""
    return " | stderr: " + " ; ".join(list(ws.stderr_tail)[-3:])


def _quote_remote_arg(val: str) -> str:
    if val.startswith("~/"):
        return "~/" + shlex.quote(val[2:])
    return shlex.quote(val)


class _NonTransientBootError(RuntimeError):
    pass


def _build_remote_cmd(cfg: dict, threads: int, name: str) -> list[str]:
    wdir = cfg["dir"]
    script = posixpath.join(wdir, "stage5b_gpu_worker.py")
    so_cfg = cfg.get("so") or "libdescent_mnt6.so"
    table_cfg = cfg.get("table") or "mnt6_raullen_fb.bin"
    so_path = so_cfg if so_cfg.startswith(("/", "~/")) else posixpath.join(wdir, so_cfg)
    table_path = table_cfg if table_cfg.startswith(("/", "~/")) else posixpath.join(wdir, table_cfg)
    remote_cmd = (
        f"nice -n 10 python3 -u {_quote_remote_arg(script)} "
        f"--so {_quote_remote_arg(so_path)} "
        f"--table {_quote_remote_arg(table_path)} "
        f"--threads {max(1, int(threads))} --name {shlex.quote(name)}"
    )
    return [
        "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
        "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3",
        "-T", "--", cfg["ssh"], remote_cmd,
    ]


def _readline_timeout_buf(stream, timeout_s: float, buf: Optional[bytearray] = None) -> Optional[str]:
    """Read one newline-terminated UTF-8 line using selectors + os.read + monotonic deadline.

    Callers owning a persistent stream should pass a per-stream bytearray `buf`
    (never a module-global fd-keyed map) so closing/reusing fds cannot leak or cross-read.
    """
    if buf is None:
        buf = bytearray()
    try:
        fd = stream.fileno()
    except (OSError, ValueError):
        return None
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    try:
        sel = selectors.DefaultSelector()
    except (OSError, ValueError):
        return None
    with sel:
        try:
            sel.register(fd, selectors.EVENT_READ)
        except (OSError, ValueError):
            return None
        while True:
            nl = buf.find(b"\n")
            if nl >= 0:
                raw = bytes(buf[:nl + 1])
                del buf[:nl + 1]
                return raw.decode("utf-8", errors="replace")
            rem = deadline - time.monotonic()
            if rem <= 0:
                return None
            try:
                events = sel.select(timeout=rem)
            except (OSError, ValueError):
                return None
            if not events:
                return None
            try:
                chunk = os.read(fd, 4096)
            except OSError:
                return None
            if not chunk:
                if buf:
                    raw = bytes(buf)
                    buf.clear()
                    return raw.decode("utf-8", errors="replace")
                return None
            buf.extend(chunk)


def _readline_timeout(stream, timeout_s: float, buf: Optional[bytearray] = None) -> Optional[str]:
    return _readline_timeout_buf(stream, timeout_s, buf)


_DEFAULT_READLINE_TIMEOUT = _readline_timeout
_REAL_TIME_SLEEP = time.sleep


def _read_line_with_buf(stream, timeout_s: float, buf: bytearray) -> Optional[str]:
    if _readline_timeout is _DEFAULT_READLINE_TIMEOUT:
        return _readline_timeout_buf(stream, timeout_s, buf)
    return _readline_timeout(stream, timeout_s)


class Stage5bClusterPool:
    """Persistent multi-GPU pool for Stage 5b 6D sieve + Stage 2 cofactoring."""

    def __init__(
        self,
        local_dlib,
        local_threads: int = 28,
        remote_workers: Optional[list[dict]] = None,
        verbose: bool = True,
        startup_timeout_s: float = 45.0,
    ):
        self.local_dlib = local_dlib
        self.local_threads = local_threads
        self.remote_cfgs = list(load_default_gpu_workers() if remote_workers is None else remote_workers)
        self.verbose = verbose
        self.startup_timeout_s = startup_timeout_s

        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._closed = False
        self._close_ev = threading.Event()
        self._job_seq = 0
        self._heap: list[tuple[int, int, Stage5bJob]] = []

        self._extra_lock = threading.Lock()
        self._extra_log: list[tuple[int, int, int, int]] = []

        self._workers: list[_WorkerState] = []
        self._remote_states: list[_WorkerState] = []
        self._boot_threads: list[threading.Thread] = []
        self._started = False

    def start(self, initial_extra: Optional[list[tuple[int, int, int, int]]] = None):
        with self._lock:
            if self._started or self._closed:
                return
            self._started = True

        if initial_extra:
            with self._extra_lock:
                self._extra_log.extend(initial_extra)

        # Worker 0: the local GPU (direct ctypes call into local_dlib)
        local_w = _WorkerState(name="local", rank=0, threads=max(1, int(self.local_threads)), local=True)
        local_w.alive = True
        local_w.has_cuda = bool(getattr(self.local_dlib, 'has_cuda', False))
        # local_dlib already loaded initial_extra during DescentSolver.__init__
        with self._extra_lock:
            local_w.synced_extra_idx = len(self._extra_log)
        with self._lock:
            if self._closed:
                return
            self._workers.append(local_w)

        # Spawn all remote SSH GPU workers in parallel
        remote_states: list[_WorkerState] = []
        only_env = os.environ.get('MNT6_5B_HOSTS', '').strip()
        allowed = {h.strip() for h in only_env.split(',') if h.strip()} if only_env else None
        seen_names: set[str] = {"local"}

        for cfg in self.remote_cfgs:
            raw_name = str(cfg.get('name') or cfg.get('ssh') or 'remote')
            if allowed is not None and raw_name not in allowed:
                continue
            name = raw_name
            suf = 2
            while name in seen_names:
                name = f'{raw_name}-{suf}'
                suf += 1
            seen_names.add(name)
            ws = _WorkerState(
                name=name,
                rank=int(cfg.get('rank', 10)),
                threads=max(1, int(cfg.get('threads', 16))),
                local=False,
                cfg=cfg,
            )
            remote_states.append(ws)

        def _boot_remote(ws: _WorkerState):
            cmd = _build_remote_cmd(ws.cfg, ws.threads, ws.name)
            max_attempts = 3
            backoffs = (2.0, 4.0)
            last_exc: Optional[Exception] = None
            for attempt in range(1, max_attempts + 1):
                with self._lock:
                    if self._closed:
                        return
                    ws.stderr_thread = None
                proc = None
                err_th = None
                proc_registered = False
                tail: collections.deque = collections.deque(maxlen=32)
                ws.stderr_tail = tail
                ws.stdout_buf = bytearray()
                try:
                    proc = subprocess.Popen(
                        cmd,
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        errors="replace",
                        bufsize=1,
                    )
                    err_th = _start_stderr_drain(tail, proc, ws.name)
                    with self._lock:
                        ws.stderr_thread = err_th
                        if self._closed:
                            should_abort = True
                        else:
                            ws.proc = proc
                            proc_registered = True
                            should_abort = False
                    if should_abort:
                        _close_proc(proc, kill=True, err_thread=err_th)
                        return
                    line = _read_line_with_buf(proc.stdout, self.startup_timeout_s, ws.stdout_buf)
                    if not line:
                        raise RuntimeError(f'handshake timeout / EOF{_stderr_summary(ws)}')
                    msg = json.loads(line)
                    if not isinstance(msg, dict) or msg.get('type') != 'ready':
                        raise _NonTransientBootError(f'bad handshake: {msg}{_stderr_summary(ws)}')
                    if not msg.get('has_cuda'):
                        raise _NonTransientBootError(f'remote worker reports has_cuda=False{_stderr_summary(ws)}')
                    with self._lock:
                        if self._closed:
                            p_abort = ws.proc
                            ws.proc = None
                            abort_err_th = ws.stderr_thread
                            abort_closed = True
                        else:
                            ws.has_cuda = True
                            ws.alive = True
                            p_abort = None
                            abort_err_th = None
                            abort_closed = False
                    if abort_closed:
                        if p_abort is not None:
                            _close_proc(p_abort, kill=True, err_thread=abort_err_th)
                        return
                    if self.verbose:
                        att_tag = f', attempt={attempt}' if attempt > 1 else ''
                        print(f'  [5b-cluster] {ws.name} ready (CUDA, {ws.threads}t, init={msg.get("init_ms")}ms{att_tag})', flush=True)
                    return
                except _NonTransientBootError as exc:
                    last_exc = exc
                    with self._lock:
                        ws.alive = False
                        p_kill = ws.proc
                        ws.proc = None
                        err_th_local = ws.stderr_thread
                    if p_kill is not None:
                        _close_proc(p_kill, kill=True, err_thread=err_th_local)
                    elif proc is not None and not proc_registered:
                        # Clean up proc if failure occurred before ws.proc registration (e.g. _start_stderr_drain raised).
                        _close_proc(proc, kill=True, err_thread=err_th)
                    if self.verbose:
                        print(f'  [5b-cluster] {ws.name} non-transient boot failure ({exc}); skipping host', flush=True)
                    return
                except Exception as exc:
                    last_exc = exc
                    with self._lock:
                        ws.alive = False
                        p_kill = ws.proc
                        ws.proc = None
                        err_th_local = ws.stderr_thread
                    if p_kill is not None:
                        _close_proc(p_kill, kill=True, err_thread=err_th_local)
                    elif proc is not None and not proc_registered:
                        _close_proc(proc, kill=True, err_thread=err_th)
                    if self._close_ev.is_set():
                        return
                    if attempt < max_attempts:
                        delay = backoffs[min(attempt - 1, len(backoffs) - 1)]
                        if self.verbose:
                            print(f'  [5b-cluster] {ws.name} boot attempt {attempt}/{max_attempts} failed ({exc}); retrying in {delay:.0f}s', flush=True)
                        if time.sleep is _REAL_TIME_SLEEP:
                            if self._close_ev.wait(delay):
                                return
                        else:
                            time.sleep(delay)
                            if self._close_ev.is_set():
                                return
            if self.verbose:
                print(f'  [5b-cluster] {ws.name} unavailable after {max_attempts} attempts ({last_exc}); continuing without it', flush=True)

        boot_threads = []
        for ws in remote_states:
            bt = threading.Thread(target=_boot_remote, args=(ws,), daemon=True)
            ws.boot_thread = bt
            boot_threads.append(bt)
        with self._lock:
            if self._closed:
                return
            self._remote_states = remote_states
            self._boot_threads = boot_threads
        for t in boot_threads:
            t.start()
        for t in boot_threads:
            t.join()

        with self._lock:
            self._boot_threads = []
            self._remote_states = []
            if self._closed:
                return
            for ws in sorted(remote_states, key=lambda w: w.rank):
                if ws.alive:
                    self._workers.append(ws)
            active_workers = list(self._workers)

        if self.verbose:
            names = ', '.join(w.name for w in active_workers)
            print(f'  [5b-cluster] active pool ({len(active_workers)} GPUs): {names}', flush=True)

        # Start one dedicated worker loop thread per active GPU
        for ws in active_workers:
            t = threading.Thread(target=self._worker_loop, args=(ws,), name=f'gpu5b-{ws.name}', daemon=True)
            with self._lock:
                if self._closed:
                    return
                ws.thread = t
            t.start()

    @property
    def num_workers(self) -> int:
        with self._lock:
            return sum(1 for w in self._workers if w.alive)

    @property
    def idle_workers(self) -> int:
        with self._lock:
            return sum(1 for w in self._workers if w.alive and not w.busy)

    def suggest_batch_size(self, remaining_sched: int) -> int:
        if remaining_sched <= 1:
            return remaining_sched
        with self._lock:
            idle = sum(1 for w in self._workers if w.alive and not w.busy)
            queued = len(self._heap)
        avail = max(1, idle - queued)
        return min(remaining_sched, avail)

    def add_extra(self, side: int, ell: int, wl: int, rl: int):
        if ell < (1 << 64):
            with self._extra_lock:
                self._extra_log.append((int(side), int(ell), int(wl), int(rl)))

    def _drain_extra(self, ws: _WorkerState) -> list[tuple[int, int, int, int]]:
        with self._extra_lock:
            cur = len(self._extra_log)
            if cur <= ws.synced_extra_idx:
                return []
            delta = self._extra_log[ws.synced_extra_idx:cur]
            ws.synced_extra_idx = cur
            return delta

    def submit_search(
        self,
        params: dict[str, Any],
        priority: int = 10,
        on_complete: Optional[Callable[[Stage5bJob], None]] = None,
    ) -> Stage5bJob:
        with self._cv:
            if self._closed:
                raise RuntimeError('Stage5bClusterPool is closed')
            self._job_seq += 1
            job = Stage5bJob(job_id=self._job_seq, priority=priority, params=params, on_complete=on_complete)
            heapq.heappush(self._heap, (priority, job.job_id, job))
            self._cv.notify_all()
            return job

    def _requeue_job(self, job: Stage5bJob, last_exc: Optional[Exception] = None):
        finish_args = None
        with self._cv:
            if self._closed or job.cancelled.is_set():
                finish_args = ([], 'cancelled', 0.0, None)
            else:
                job.retries += 1
                if job.retries > 2:
                    err = last_exc if last_exc is not None else RuntimeError('job failed after retries')
                    finish_args = (None, 'failed', 0.0, err)
                else:
                    job.priority -= 1
                    heapq.heappush(self._heap, (job.priority, job.job_id, job))
                    self._cv.notify_all()
        if finish_args is not None:
            job.finish(*finish_args)

    def _run_local(self, ws: _WorkerState, job: Stage5bJob):
        # Apply any newly learned extra ideals strictly BETWEEN search calls (thread-safe with g_extra_known)
        for side, ell, wl, rl in self._drain_extra(ws):
            self.local_dlib.add_extra(side, ell, wl, rl)
        p = job.params
        t0 = time.perf_counter()
        cands = self.local_dlib.stage5b_search(
            p['q_side'], p['q'], p['basis6'], p['H'],
            p['tg'], p['tf'], p['max_p_g'], p['max_p_f'], p['max_miss'],
            max_cands=p.get('max_cands', 12),
            n_threads=ws.threads,
            max_ms=p.get('max_ms', 15000),
        )
        dt = time.perf_counter() - t0
        with self._lock:
            ws.jobs_done += 1
            ws.cands_found += len(cands)
            ws.gpu_s += dt
        job.finish(cands, ws.name, dt)

    def _run_remote(self, ws: _WorkerState, job: Stage5bJob):
        with self._lock:
            proc = ws.proc
        if proc is None or proc.poll() is not None:
            raise RuntimeError(f'remote worker process exited{_stderr_summary(ws)}')
        delta = self._drain_extra(ws)
        p = job.params
        req = {
            'cmd': 'search',
            'id': job.job_id,
            'q_side': int(p['q_side']),
            'q': str(int(p['q'])),
            'basis6': [[int(x) for x in row] for row in p['basis6']],
            'H': [int(x) for x in p['H']],
            'tg': int(p['tg']),
            'tf': int(p['tf']),
            'max_p_g': int(p['max_p_g']),
            'max_p_f': int(p['max_p_f']),
            'max_miss': int(p['max_miss']),
            'max_cands': int(p.get('max_cands', 12)),
            'n_threads': ws.threads,
            'max_ms': int(p.get('max_ms', 15000)),
            'extra': [[s, e, w, r] for (s, e, w, r) in delta],
        }
        t0 = time.perf_counter()
        with ws.stdin_lock:
            proc.stdin.write(json.dumps(req) + '\n')
            proc.stdin.flush()
        timeout_s = max(45.0, (int(p.get('max_ms', 15000)) / 1000.0) + 35.0)
        line = _read_line_with_buf(proc.stdout, timeout_s, ws.stdout_buf)
        if not line:
            raise RuntimeError(f'remote timeout/EOF after {timeout_s:.0f}s{_stderr_summary(ws)}')
        resp = json.loads(line)
        if not isinstance(resp, dict):
            raise RuntimeError(f'remote response is not a JSON object: {type(resp).__name__}')
        resp_id = resp.get('id')
        if isinstance(resp_id, bool) or not isinstance(resp_id, int) or resp_id != job.job_id:
            raise RuntimeError(f'remote response id mismatch: got {resp_id!r}, expected {job.job_id}')
        if not resp.get('ok'):
            raise RuntimeError(f'remote error: {resp.get("error")}{_stderr_summary(ws)}')
        dt = time.perf_counter() - t0
        cands = [
            ((int(a[0]), int(a[1]), int(a[2])), (int(b[0]), int(b[1]), int(b[2])), int(nm), int(mm))
            for a, b, nm, mm in resp.get('cands', ())
        ]
        with self._lock:
            ws.jobs_done += 1
            ws.cands_found += len(cands)
            ws.gpu_s += float(resp.get('dt', dt))
        job.finish(cands, ws.name, dt)

    def _worker_loop(self, ws: _WorkerState):
        while True:
            cancelled_job = None
            with self._cv:
                while not self._closed:
                    if self._heap:
                        # Prefer faster idle GPUs (lower rank) when fewer jobs than idle workers
                        faster_idle = sum(1 for w in self._workers if w.alive and not w.busy and w.rank < ws.rank)
                        if len(self._heap) > faster_idle:
                            break
                        self._cv.wait(timeout=0.01)
                    else:
                        self._cv.wait(timeout=0.5)
                if self._closed:
                    return
                _, _, job = heapq.heappop(self._heap)
                if job.cancelled.is_set():
                    cancelled_job = job
                else:
                    ws.busy = True
            if cancelled_job is not None:
                cancelled_job.finish([], 'cancelled', 0.0)
                continue
            try:
                if ws.local:
                    self._run_local(ws, job)
                else:
                    self._run_remote(ws, job)
            except Exception as exc:
                with self._lock:
                    ws.errors += 1
                if ws.local:
                    job.finish(None, ws.name, 0.0, exc)
                else:
                    if self.verbose:
                        print(f'  [5b-cluster] {ws.name} failed ({exc}); dropping worker and requeuing job {job.job_id}', flush=True)
                    with self._lock:
                        ws.alive = False
                        ws.busy = False
                        proc = ws.proc
                        ws.proc = None
                        err_th = ws.stderr_thread
                    _close_proc(proc, kill=True, err_thread=err_th)
                    self._requeue_job(job, last_exc=exc)
                    return
            finally:
                with self._cv:
                    ws.busy = False
                    # Wake any slower idle GPUs that deferred so a faster GPU could take the job
                    self._cv.notify_all()

    def summary(self) -> str:
        with self._lock:
            parts = []
            for w in self._workers:
                st = 'ok' if w.alive else 'DEAD'
                parts.append(f'{w.name}({st}):{w.jobs_done}j/{w.cands_found}c/{w.gpu_s:.1f}s')
            return ' | '.join(parts)

    def close(self):
        pending_jobs: list[Stage5bJob] = []
        with self._cv:
            if self._closed:
                return
            self._closed = True
            self._close_ev.set()
            while self._heap:
                _, _, job = heapq.heappop(self._heap)
                job.cancelled.set()
                pending_jobs.append(job)
            boot_threads = list(self._boot_threads)
            remote_states = list(self._remote_states)
            workers = list(self._workers)
            self._cv.notify_all()
        for job in pending_jobs:
            job.finish([], 'closed', 0.0)

        # Grab remote procs from both active workers and in-flight boot states so close()
        # unblocks boot threads and worker reads immediately instead of waiting on timeouts.
        remote_procs: list[tuple[_WorkerState, subprocess.Popen]] = []
        seen_ids: set[int] = set()
        for w in workers + remote_states:
            if w.local or id(w) in seen_ids:
                continue
            seen_ids.add(id(w))
            with self._lock:
                proc = w.proc
                w.proc = None
            if proc is not None:
                remote_procs.append((w, proc))

        # Best-effort non-blocking 'quit' across all remotes in parallel, then one shared wait window.
        quit_bytes = (json.dumps({'cmd': 'quit'}) + '\n').encode('utf-8')
        for w, proc in remote_procs:
            if proc.poll() is None and proc.stdin is not None and w.stdin_lock.acquire(blocking=False):
                try:
                    fd_in = proc.stdin.fileno()
                    os.set_blocking(fd_in, False)
                    os.write(fd_in, quit_bytes)
                except Exception:
                    pass
                finally:
                    w.stdin_lock.release()
        deadline = time.monotonic() + 1.0
        for _, proc in remote_procs:
            if proc.poll() is None:
                rem = max(0.0, deadline - time.monotonic())
                try:
                    proc.wait(timeout=rem)
                except Exception:
                    pass
        # Kill remaining remote procs first (without closing pipes while reader threads may still read).
        for _, proc in remote_procs:
            if proc.poll() is None:
                try:
                    proc.kill()
                    proc.wait(timeout=2)
                except Exception:
                    pass

        for t in boot_threads:
            if t.is_alive() and t is not threading.current_thread():
                t.join(timeout=5)
        for w in workers:
            if w.thread is not None and w.thread.is_alive() and w.thread is not threading.current_thread():
                w.thread.join(timeout=None if w.local else 5)

        for w, proc in remote_procs:
            err_th = w.stderr_thread
            if err_th is not None and err_th.is_alive() and err_th is not threading.current_thread():
                err_th.join(timeout=0.5)
            w_boot_alive = w.boot_thread is not None and w.boot_thread.is_alive()
            w_run_alive = w.thread is not None and w.thread.is_alive()
            reader_alive = w_boot_alive or w_run_alive
            err_alive = err_th is not None and err_th.is_alive()
            _close_pipes(
                proc,
                include_stdin=not reader_alive,
                include_stdout=not reader_alive,
                include_stderr=not err_alive,
            )
