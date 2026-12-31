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
import heapq
import json
import os
import queue
import select
import subprocess
import sys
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


def _readline_timeout(stream, timeout_s: float) -> Optional[str]:
    fd = stream.fileno()
    r, _, _ = select.select([fd], [], [], timeout_s)
    if not r:
        return None
    line = stream.readline()
    return line if line else None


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
        self._started = False

    def start(self, initial_extra: Optional[list[tuple[int, int, int, int]]] = None):
        if self._started:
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
            cfg = ws.cfg
            wdir = cfg['dir']
            remote_cmd = (
                f'nice -n 10 python3 -u {wdir}/stage5b_gpu_worker.py '
                f'--so {wdir}/{cfg.get("so", "libdescent_mnt6.so")} '
                f'--table {wdir}/{cfg.get("table", "mnt6_raullen_fb.bin")} '
                f'--threads {ws.threads} --name {ws.name}'
            )
            cmd = [
                'ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
                '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=3',
                '-T', cfg['ssh'], remote_cmd,
            ]
            max_attempts = 3
            backoffs = (2.0, 4.0)
            last_exc: Optional[Exception] = None
            for attempt in range(1, max_attempts + 1):
                proc = None
                try:
                    proc = subprocess.Popen(
                        cmd,
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        bufsize=1,
                    )
                    ws.proc = proc
                    line = _readline_timeout(proc.stdout, self.startup_timeout_s)
                    if not line:
                        raise RuntimeError('handshake timeout / EOF')
                    msg = json.loads(line)
                    if msg.get('type') != 'ready':
                        raise RuntimeError(f'bad handshake: {msg}')
                    if not msg.get('has_cuda'):
                        raise RuntimeError('remote worker reports has_cuda=False')
                    ws.has_cuda = True
                    ws.alive = True
                    if self.verbose:
                        att_tag = f', attempt={attempt}' if attempt > 1 else ''
                        print(f'  [5b-cluster] {ws.name} ready (CUDA, {ws.threads}t, init={msg.get("init_ms")}ms{att_tag})', flush=True)
                    return
                except Exception as exc:
                    last_exc = exc
                    ws.alive = False
                    if proc is not None:
                        try:
                            proc.kill()
                            proc.wait(timeout=2)
                        except Exception:
                            pass
                        for st in (proc.stdin, proc.stdout, proc.stderr):
                            if st is not None:
                                try:
                                    st.close()
                                except Exception:
                                    pass
                        ws.proc = None
                    if attempt < max_attempts:
                        delay = backoffs[attempt - 1]
                        if self.verbose:
                            print(f'  [5b-cluster] {ws.name} boot attempt {attempt}/{max_attempts} failed ({exc}); retrying in {delay:.0f}s', flush=True)
                        time.sleep(delay)
            if self.verbose:
                print(f'  [5b-cluster] {ws.name} unavailable after {max_attempts} attempts ({last_exc}); continuing without it', flush=True)

        boot_threads = [threading.Thread(target=_boot_remote, args=(ws,), daemon=True) for ws in remote_states]
        for t in boot_threads:
            t.start()
        for t in boot_threads:
            t.join()

        for ws in sorted(remote_states, key=lambda w: w.rank):
            if ws.alive:
                self._workers.append(ws)

        if self.verbose:
            names = ', '.join(w.name for w in self._workers)
            print(f'  [5b-cluster] active pool ({len(self._workers)} GPUs): {names}', flush=True)

        # Start one dedicated worker loop thread per active GPU
        for ws in self._workers:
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

    def _requeue_job(self, job: Stage5bJob):
        with self._cv:
            if self._closed or job.cancelled.is_set():
                job.finish([], 'cancelled', 0.0)
                return
            job.retries += 1
            if job.retries > 2:
                job.finish(None, 'failed', 0.0, RuntimeError('job failed after retries'))
                return
            heapq.heappush(self._heap, (job.priority - 1, job.job_id, job))
            self._cv.notify_all()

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
        ws.jobs_done += 1
        ws.cands_found += len(cands)
        ws.gpu_s += dt
        job.finish(cands, ws.name, dt)

    def _run_remote(self, ws: _WorkerState, job: Stage5bJob):
        proc = ws.proc
        if proc is None or proc.poll() is not None:
            raise RuntimeError('remote worker process exited')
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
            raise RuntimeError(f'remote timeout/EOF after {timeout_s:.0f}s')
        resp = json.loads(line)
        if not resp.get('ok'):
            raise RuntimeError(f'remote error: {resp.get("error")}')
        dt = time.perf_counter() - t0
        cands = [
            ((int(a[0]), int(a[1]), int(a[2])), (int(b[0]), int(b[1]), int(b[2])), int(nm), int(mm))
            for a, b, nm, mm in resp.get('cands', ())
        ]
        ws.jobs_done += 1
        ws.cands_found += len(cands)
        ws.gpu_s += float(resp.get('dt', dt))
        job.finish(cands, ws.name, dt)

    def _worker_loop(self, ws: _WorkerState):
        while True:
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
                    job.finish([], 'cancelled', 0.0)
                    continue
                ws.busy = True
            try:
                if ws.local:
                    self._run_local(ws, job)
                else:
                    self._run_remote(ws, job)
            except Exception as exc:
                ws.errors += 1
                if ws.local:
                    job.finish(None, ws.name, 0.0, exc)
                else:
                    if self.verbose:
                        print(f'  [5b-cluster] {ws.name} failed ({exc}); dropping worker and requeuing job {job.job_id}', flush=True)
                    with self._lock:
                        ws.alive = False
                        ws.busy = False
                    if ws.proc is not None:
                        try:
                            ws.proc.kill()
                            ws.proc.wait(timeout=2)
                        except Exception:
                            pass
                        ws.proc = None
                    self._requeue_job(job)
                    return
            finally:
                with self._cv:
                    ws.busy = False
                    # Wake any slower idle GPUs that deferred so a faster GPU could take the job
                    self._cv.notify_all()

    def summary(self) -> str:
        parts = []
        for w in self._workers:
            st = 'ok' if w.alive else 'DEAD'
            parts.append(f'{w.name}({st}):{w.jobs_done}j/{w.cands_found}c/{w.gpu_s:.1f}s')
        return ' | '.join(parts)

    def close(self):
        with self._cv:
            if self._closed:
                return
            self._closed = True
            while self._heap:
                _, _, job = heapq.heappop(self._heap)
                job.cancelled.set()
                job.finish([], 'closed', 0.0)
            self._cv.notify_all()
        for w in self._workers:
            if not w.local and w.proc is not None:
                try:
                    if w.proc.poll() is None:
                        w.proc.stdin.write(json.dumps({'cmd': 'quit'}) + '\n')
                        w.proc.stdin.flush()
                        w.proc.wait(timeout=3)
                except Exception:
                    try:
                        w.proc.kill()
                        w.proc.wait(timeout=2)
                    except Exception:
                        pass
                w.proc = None
        for w in self._workers:
            if w.thread is not None and w.thread.is_alive():
                w.thread.join(timeout=2)
