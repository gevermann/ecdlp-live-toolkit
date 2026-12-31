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
        self.stderr_tail: collections.deque = collections.deque(maxlen=32)


_LINE_BUFS_LOCK = threading.Lock()
_LINE_BUFS: dict[int, bytearray] = {}


def _clear_stream_buf(stream) -> None:
    if stream is None:
        return
    try:
        fd = stream.fileno()
    except Exception:
        return
    with _LINE_BUFS_LOCK:
        _LINE_BUFS.pop(fd, None)


def _close_proc(proc: Optional[subprocess.Popen], kill: bool = True) -> None:
    if proc is None:
        return
    if kill:
        try:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=2)
        except Exception:
            pass
    _clear_stream_buf(proc.stdout)
    for st in (proc.stdin, proc.stdout, proc.stderr):
        if st is not None:
            try:
                st.close()
            except Exception:
                pass


def _start_stderr_drain(ws: _WorkerState, proc: subprocess.Popen) -> None:
    err_stream = proc.stderr
    if err_stream is None:
        return

    def _drain():
        try:
            for line in err_stream:
                ws.stderr_tail.append(line.rstrip("\r\n"))
        except Exception:
            pass

    threading.Thread(target=_drain, name=f"stderr-{ws.name}", daemon=True).start()


def _stderr_summary(ws: _WorkerState) -> str:
    if not ws.stderr_tail:
        return ""
    return " | stderr: " + " ; ".join(list(ws.stderr_tail)[-3:])


class _NonTransientBootError(RuntimeError):
    pass


def _build_remote_cmd(cfg: dict, threads: int, name: str) -> list[str]:
    wdir = cfg["dir"]
    script = posixpath.join(wdir, "stage5b_gpu_worker.py")
    so_cfg = cfg.get("so", "libdescent_mnt6.so")
    table_cfg = cfg.get("table", "mnt6_raullen_fb.bin")
    so_path = so_cfg if so_cfg.startswith("/") else posixpath.join(wdir, so_cfg)
    table_path = table_cfg if table_cfg.startswith("/") else posixpath.join(wdir, table_cfg)
    remote_cmd = (
        f"nice -n 10 python3 -u {shlex.quote(script)} "
        f"--so {shlex.quote(so_path)} "
        f"--table {shlex.quote(table_path)} "
        f"--threads {int(threads)} --name {shlex.quote(name)}"
    )
    return [
        "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
        "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3",
        "-T", "--", cfg["ssh"], remote_cmd,
    ]


def _readline_timeout(stream, timeout_s: float) -> Optional[str]:
    """Read one newline-terminated UTF-8 line using selectors + os.read + monotonic deadline."""
    fd = stream.fileno()
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    with _LINE_BUFS_LOCK:
        buf = _LINE_BUFS.setdefault(fd, bytearray())
    while True:
        nl = buf.find(b"\n")
        if nl >= 0:
            raw = bytes(buf[:nl + 1])
            del buf[:nl + 1]
            return raw.decode("utf-8", errors="replace")
        rem = deadline - time.monotonic()
        if rem <= 0:
            return None
        with selectors.DefaultSelector() as sel:
            sel.register(fd, selectors.EVENT_READ)
            events = sel.select(timeout=rem)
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
        self._job_seq = 0
        self._heap: list[tuple[int, int, Stage5bJob]] = []

        self._extra_lock = threading.Lock()
        self._extra_log: list[tuple[int, int, int, int]] = []

        self._workers: list[_WorkerState] = []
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
        local_w = _WorkerState(name="local", rank=0, threads=self.local_threads, local=True)
        local_w.alive = True
        local_w.has_cuda = bool(getattr(self.local_dlib, 'has_cuda', False))
        # local_dlib already loaded initial_extra during DescentSolver.__init__
        with self._extra_lock:
            local_w.synced_extra_idx = len(self._extra_log)
        with self._lock:
            self._workers.append(local_w)

        # Spawn all remote SSH GPU workers in parallel
        remote_states: list[_WorkerState] = []
        only_env = os.environ.get('MNT6_5B_HOSTS', '').strip()
        allowed = {h.strip() for h in only_env.split(',') if h.strip()} if only_env else None

        for cfg in self.remote_cfgs:
            if allowed is not None and cfg['name'] not in allowed:
                continue
            ws = _WorkerState(
                name=cfg['name'],
                rank=int(cfg.get('rank', 10)),
                threads=int(cfg.get('threads', 16)),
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
                proc = None
                ws.stderr_tail.clear()
                try:
                    proc = subprocess.Popen(
                        cmd,
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        bufsize=1,
                    )
                    _start_stderr_drain(ws, proc)
                    ws.proc = proc
                    line = _readline_timeout(proc.stdout, self.startup_timeout_s)
                    if not line:
                        raise RuntimeError(f'handshake timeout / EOF{_stderr_summary(ws)}')
                    msg = json.loads(line)
                    if msg.get('type') != 'ready':
                        raise _NonTransientBootError(f'bad handshake: {msg}{_stderr_summary(ws)}')
                    if not msg.get('has_cuda'):
                        raise _NonTransientBootError(f'remote worker reports has_cuda=False{_stderr_summary(ws)}')
                    with self._lock:
                        if self._closed:
                            _close_proc(proc, kill=True)
                            ws.proc = None
                            return
                        ws.has_cuda = True
                        ws.alive = True
                    if self.verbose:
                        att_tag = f', attempt={attempt}' if attempt > 1 else ''
                        print(f'  [5b-cluster] {ws.name} ready (CUDA, {ws.threads}t, init={msg.get("init_ms")}ms{att_tag})', flush=True)
                    return
                except _NonTransientBootError as exc:
                    last_exc = exc
                    with self._lock:
                        ws.alive = False
                    if proc is not None:
                        _close_proc(proc, kill=True)
                        ws.proc = None
                    if self.verbose:
                        print(f'  [5b-cluster] {ws.name} non-transient boot failure ({exc}); skipping host', flush=True)
                    return
                except Exception as exc:
                    last_exc = exc
                    with self._lock:
                        ws.alive = False
                    if proc is not None:
                        _close_proc(proc, kill=True)
                        ws.proc = None
                    if attempt < max_attempts:
                        delay = backoffs[min(attempt - 1, len(backoffs) - 1)]
                        if self.verbose:
                            print(f'  [5b-cluster] {ws.name} boot attempt {attempt}/{max_attempts} failed ({exc}); retrying in {delay:.0f}s', flush=True)
                        time.sleep(delay)
            if self.verbose:
                print(f'  [5b-cluster] {ws.name} unavailable after {max_attempts} attempts ({last_exc}); continuing without it', flush=True)

        boot_threads = [threading.Thread(target=_boot_remote, args=(ws,), daemon=True) for ws in remote_states]
        with self._lock:
            self._boot_threads = boot_threads
        for t in boot_threads:
            t.start()
        for t in boot_threads:
            t.join()

        with self._lock:
            self._boot_threads = []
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
        proc.stdin.write(json.dumps(req) + '\n')
        proc.stdin.flush()
        timeout_s = max(45.0, (int(p.get('max_ms', 15000)) / 1000.0) + 35.0)
        line = _readline_timeout(proc.stdout, timeout_s)
        if not line:
            raise RuntimeError(f'remote timeout/EOF after {timeout_s:.0f}s{_stderr_summary(ws)}')
        resp = json.loads(line)
        if resp.get('id') is not None and int(resp['id']) != job.job_id:
            raise RuntimeError(f'remote response id mismatch: got {resp.get("id")}, expected {job.job_id}')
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
                    _close_proc(proc, kill=True)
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
            while self._heap:
                _, _, job = heapq.heappop(self._heap)
                job.cancelled.set()
                pending_jobs.append(job)
            boot_threads = list(self._boot_threads)
            workers = list(self._workers)
            self._cv.notify_all()
        for job in pending_jobs:
            job.finish([], 'closed', 0.0)
        for t in boot_threads:
            if t.is_alive():
                t.join(timeout=5)
        # First join worker threads that are idle/finishing remote RPCs; kill remote procs
        # to unblock any thread stuck inside a remote read, then wait for local_dlib to return
        # cleanly so callers never invoke dlib.close() while a local search is still active.
        for w in workers:
            if not w.local:
                with self._lock:
                    proc = w.proc
                    w.proc = None
                if proc is not None:
                    try:
                        if proc.poll() is None:
                            proc.stdin.write(json.dumps({'cmd': 'quit'}) + '\n')
                            proc.stdin.flush()
                            proc.wait(timeout=3)
                    except Exception:
                        pass
                    _close_proc(proc, kill=True)
        for w in workers:
            if w.thread is not None and w.thread.is_alive():
                w.thread.join(timeout=None if w.local else 5)
