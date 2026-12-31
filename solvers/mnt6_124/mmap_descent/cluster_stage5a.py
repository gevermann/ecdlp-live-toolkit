#!/usr/bin/env python3
"""Cluster-distributed Stage 5a coordinator for MNT6-124.

Spawns a local Stage 5a worker plus optional SSH workers on other hosts, each with
disjoint random seeds.  Returns the first valid <=max_p_bits split and immediately
terminates all remaining workers.  Gracefully tolerates any unreachable/failed remote host.

Worker list: by default only the local host is used.  Additional remote workers are read
from the JSON file named by the environment variable MNT6_5A_WORKERS, a list of objects
  [{"name": "node2", "ssh": "user@node2", "threads": 16, "dir": "/path/to/mmap_descent"}, ...]
where "dir" is the directory holding stage5a_worker.py and libdescent_mnt6_cpu.so on that
host (defaults to this directory).  An unreachable host just exits via ssh ConnectTimeout=5
and is dropped from the budget.
"""
from __future__ import annotations

import json
import os
import posixpath
import queue
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mnt6_algebra as m6

def _cpu_count() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def load_default_workers() -> list[dict]:
    """Local worker plus any remote workers listed in $MNT6_5A_WORKERS (JSON file)."""
    workers = [{"name": "local", "ssh": None, "threads": _cpu_count(), "dir": str(HERE)}]
    cfg = os.environ.get("MNT6_5A_WORKERS", "").strip()
    if cfg:
        with open(cfg) as f:
            for w in json.load(f):
                w = dict(w)
                w.setdefault("dir", str(HERE))
                w.setdefault("threads", _cpu_count())
                w.setdefault("name", w.get("ssh") or "local")
                workers.append(w)
    return workers


DEFAULT_WORKERS = None  # resolved lazily by load_default_workers()


_SM64_MASK = (1 << 64) - 1


def _splitmix64(x: int) -> int:
    z = (x + 0x9E3779B97F4A7C15) & _SM64_MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _SM64_MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _SM64_MASK
    return (z ^ (z >> 31)) & _SM64_MASK


def stage5a_worker_seed(seed: int, idx: int) -> int:
    """Per-worker RNG seed derived from the Stage 5a attempt seed.

    splitmix64 is a bijection, and the key packs (seed mod 2^32, idx) injectively for
    idx < 2^31 with a domain tag in bit 63, so distinct (seed, idx) pairs give distinct
    64-bit worker seeds.  descent_engine.stage5a_attempt_seed hands every (target, call,
    attempt) a distinct 32-bit seed, hence all (attempt, worker) streams are disjoint.
    The worker seeds its single random.Random stream with this value and draws s values
    sequentially, so each (attempt, worker) pair walks its own s sequence.
    """
    if not (0 <= idx < (1 << 31)):
        raise ValueError(f"worker index out of range: {idx}")
    key = (1 << 63) | ((int(seed) & 0xFFFFFFFF) << 31) | idx
    return _splitmix64(key)


def _kill_proc(p: subprocess.Popen):
    if p is None:
        return
    try:
        if p.stdin:
            p.stdin.close()
    except Exception:
        pass
    if p.poll() is None:
        try:
            p.terminate()
        except Exception:
            pass


def _reap_procs(procs: list[tuple[str, subprocess.Popen, threading.Thread]]):
    for _, p, _ in procs:
        _kill_proc(p)
    deadline = time.perf_counter() + 1.5
    for _, p, _ in procs:
        rem = max(0.05, deadline - time.perf_counter())
        try:
            p.wait(timeout=rem)
        except subprocess.TimeoutExpired:
            try:
                p.kill()
                p.wait(timeout=0.5)
            except Exception:
                pass
    for _, p, rth in procs:
        if rth is not None and rth.is_alive():
            rth.join(timeout=0.5)
        streams = (p.stderr,) if (rth is not None and rth.is_alive()) else (p.stdout, p.stderr)
        for st in streams:
            if st is not None:
                try:
                    st.close()
                except Exception:
                    pass


def _quote_remote_arg(val: str) -> str:
    if val.startswith("~/"):
        return "~/" + shlex.quote(val[2:])
    return shlex.quote(val)


def _build_worker_cmd(w: dict, name: str, threads: int) -> list[str]:
    w_dir = w["dir"]
    if not w.get("ssh"):
        ext = ".dylib" if sys.platform == "darwin" else ".so"
        so_path = w.get("so") or str(Path(w_dir) / f"libdescent_mnt6_cpu{ext}")
        return [
            "nice", "-n", "10",
            sys.executable, "-u", str(Path(w_dir) / "stage5a_worker.py"),
            "--host", name, "--threads", str(threads),
            "--so", so_path,
        ]
    script_path = posixpath.join(w_dir, "stage5a_worker.py")
    so_arg = w.get("so") or "libdescent_mnt6_cpu.so"
    so_path = so_arg if so_arg.startswith(("/", "~/")) else posixpath.join(w_dir, so_arg)
    remote_cmd = (
        "nice -n 10 python3 -u "
        f"{_quote_remote_arg(script_path)} --host {shlex.quote(name)} "
        f"--threads {int(threads)} --so {_quote_remote_arg(so_path)}"
    )
    return [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=5",
        "-o", "ServerAliveInterval=10",
        "-o", "ServerAliveCountMax=2",
        "-T",
        "--",
        w["ssh"],
        remote_cmd,
    ]


def stage5a_cluster_split(
    target_gt,
    t_g,
    verify_fn,
    factor_ideals_fn,
    max_p_bits: int = 70,
    cof_lim_bits: int = 345,
    ecm_B1: int = 8000,
    ecm_curves: int = 6,
    max_rounds: int = 200,
    seed: int = 20261220,
    workers: list[dict] | None = None,
    verbose: bool = True,
    exclude_s=None,
    max_total_bases: int | None = None,
):
    """Run Stage 5a in parallel across the cluster.

    Returns (s, uv, pe, ideals, elapsed_s, winner_host, host_stats).

    exclude_s: optional collection of s values that already failed Stage 5b; hits with
    such an s are skipped and the search continues.
    max_total_bases: shared cluster-wide base budget.  Default max_rounds * sum(threads)
    over the workers that were spawned (same total work as the old per-worker cap of
    max_rounds rounds each).  Each worker is given a per-worker round cap large enough to
    cover the whole shared budget alone, and the coordinator stops everyone as soon as the
    reported bases reach max_total_bases, so fast hosts keep contributing instead of
    idling after their own max_rounds.
    """
    if workers is None:
        workers = load_default_workers()

    ev_q: queue.Queue = queue.Queue()
    procs: list[tuple[str, subprocess.Popen, threading.Thread]] = []
    host_stats: dict[str, dict] = {}
    t0 = time.perf_counter()

    def reader_thread(name: str, proc: subprocess.Popen):
        try:
            for raw in proc.stdout:
                line = raw.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                    if not isinstance(msg, dict):
                        ev_q.put((name, {"type": "log", "host": name, "text": line}))
                    else:
                        ev_q.put((name, msg))
                except json.JSONDecodeError:
                    ev_q.put((name, {"type": "log", "host": name, "text": line}))
        except Exception as exc:
            ev_q.put((name, {"type": "error", "host": name, "error": repr(exc)}))
        finally:
            rc = proc.wait()
            ev_q.put((name, {"type": "exit", "host": name, "rc": rc}))

    excluded = {int(x) for x in exclude_s} if exclude_s else set()
    dead_before_ready: set[str] = set()
    n_skipped_excluded = 0
    planned_threads = [max(1, int(w["threads"])) for w in workers]
    if max_total_bases is None:
        planned_budget = int(max_rounds) * sum(planned_threads)
    else:
        planned_budget = int(max_total_bases)
    # A single surviving worker must be able to cover the whole shared budget by itself.
    min_threads = min(planned_threads) if planned_threads else 1
    worker_max_rounds = max(
        int(max_rounds) * max(len(workers), 4),
        -(-planned_budget // min_threads) + 2,
    )

    try:
        seen_names: set[str] = set()
        for idx, w in enumerate(workers):
            raw_name = str(w.get("name") or w.get("ssh") or "local")
            name = raw_name
            suf = 2
            while name in seen_names:
                name = f"{raw_name}-{suf}"
                suf += 1
            seen_names.add(name)
            threads = max(1, int(w["threads"]))
            w_seed = stage5a_worker_seed(seed, idx)
            cmd = _build_worker_cmd(w, name, threads)
            try:
                p = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    errors="replace",
                    bufsize=1,
                )
            except Exception as exc:
                if verbose:
                    print(f"  [5a-cluster] failed to spawn {name}: {exc}", flush=True)
                continue

            job = {
                "host": name,
                "target_gt": [[str(x) for x in target_gt[0]], [str(x) for x in target_gt[1]]],
                "t_g": [[str(x) for x in t_g[0]], [str(x) for x in t_g[1]]],
                "max_p_bits": max_p_bits,
                "cof_lim_bits": cof_lim_bits,
                "ecm_B1": ecm_B1,
                "ecm_curves": ecm_curves,
                "threads": threads,
                "batch_size": threads,
                "max_rounds": worker_max_rounds,
                "seed": w_seed,
                "exclude_s": [str(x) for x in sorted(excluded)],
            }
            try:
                p.stdin.write(json.dumps(job) + "\n")
                p.stdin.flush()
            except Exception as exc:
                if verbose:
                    print(f"  [5a-cluster] failed to send job to {name}: {exc}", flush=True)
                _kill_proc(p)
                try:
                    p.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    try:
                        p.kill()
                        p.wait(timeout=0.5)
                    except Exception:
                        pass
                except Exception:
                    pass
                for st in (p.stdout, p.stderr):
                    if st is not None:
                        try:
                            st.close()
                        except Exception:
                            pass
                continue

            host_stats[name] = {"threads": threads, "rounds": 0, "bases": 0, "elapsed_s": 0.0, "ready": False}
            rth = threading.Thread(target=reader_thread, args=(name, p), daemon=True)
            procs.append((name, p, rth))
            rth.start()

        if not procs:
            raise RuntimeError("Stage 5a cluster: no workers could be spawned")

        def live_threads() -> int:
            return sum(host_stats[n]["threads"] for n, _, _ in procs if n not in dead_before_ready)

        spawned_threads = live_threads()
        if max_total_bases is None:
            budget = int(max_rounds) * spawned_threads
        else:
            budget = int(max_total_bases)
        if verbose:
            print(
                f"  [5a-cluster] shared budget {budget} bases across {len(procs)} workers "
                f"({spawned_threads} threads); per-worker round cap {worker_max_rounds}",
                flush=True,
            )

        def total_bases() -> int:
            return sum(int(v["bases"]) for v in host_stats.values())

        def _update_stats(st: dict, msg: dict) -> None:
            if "round" in msg:
                try:
                    st["rounds"] = int(msg["round"])
                except (TypeError, ValueError):
                    pass
            if "bases_done" in msg:
                try:
                    st["bases"] = int(msg["bases_done"])
                except (TypeError, ValueError):
                    pass
            if "elapsed_s" in msg:
                try:
                    st["elapsed_s"] = float(msg["elapsed_s"])
                except (TypeError, ValueError):
                    pass

        budget_hit = False
        active = len(procs)
        while active > 0:
            try:
                name, msg = ev_q.get(timeout=5.0)
            except queue.Empty:
                continue
            mtype = msg.get("type")
            if mtype == "ready":
                host_stats[name]["ready"] = True
                if verbose:
                    print(f"  [5a-cluster] {name} ready ({msg.get('threads')}t)", flush=True)
            elif mtype == "progress":
                st = host_stats[name]
                _update_stats(st, msg)
                tot_bases = total_bases()
                if verbose and (st["rounds"] % 3 == 0):
                    dt = time.perf_counter() - t0
                    print(
                        f"  [5a-cluster] {name} r={st['rounds']} | total={tot_bases}/{budget} bases in {dt:.1f}s "
                        f"({tot_bases / max(dt, 0.01):.1f} bases/s)",
                        flush=True,
                    )
                if tot_bases >= budget:
                    budget_hit = True
                    break
            elif mtype == "hit":
                st = host_stats[name]
                _update_stats(st, msg)
                try:
                    s = int(msg["s"])
                    uv = [int(x) for x in msg["uv"]]
                    if len(uv) != 12:
                        raise ValueError(f"expected 12 uv ints, got {len(uv)}")
                    pe = [(int(p_s), int(e)) for p_s, e in msg["pe"]]
                except (KeyError, TypeError, ValueError) as exc:
                    if verbose:
                        print(f"  [5a-cluster] {name} sent malformed hit ({exc}), ignoring", flush=True)
                    if total_bases() >= budget:
                        budget_hit = True
                        break
                    continue
                if s in excluded:
                    n_skipped_excluded += 1
                    if verbose:
                        print(f"  [5a-cluster] {name} hit already-failed s={s}; skipping and continuing search", flush=True)
                    if total_bases() >= budget:
                        budget_hit = True
                        break
                    continue
                z = m6.fp6_mul(target_gt, m6.fp6_pow(t_g, s))
                if not verify_fn(uv, z):
                    if verbose:
                        print(f"  [5a-cluster] {name} hit failed torus check, continuing", flush=True)
                    if total_bases() >= budget:
                        budget_hit = True
                        break
                    continue
                ideals = factor_ideals_fn(uv, pe)
                if ideals is None:
                    if verbose:
                        print(f"  [5a-cluster] {name} hit failed ideal factorization, continuing", flush=True)
                    if total_bases() >= budget:
                        budget_hit = True
                        break
                    continue
                dt = time.perf_counter() - t0
                max_b = max((p.bit_length() for p, _, _, _, _ in ideals), default=0)
                n_big = sum(1 for p, _, _, _, _ in ideals if p.bit_length() > 31)
                if verbose:
                    print(
                        f"  [5a-cluster] HIT by {name} (r={st['rounds']}) in {dt:.2f}s! "
                        f"max_p={max_b}b, n_big={n_big}, s={s}",
                        flush=True,
                    )
                return s, uv, pe, ideals, dt, name, host_stats
            elif mtype == "exit":
                active -= 1
                st = host_stats.get(name)
                if st is not None and not st["ready"] and int(st["bases"]) == 0 and name not in dead_before_ready:
                    # Host unreachable / worker failed to start: drop its threads from the shared
                    # budget so the surviving workers are not asked to cover work nobody will do.
                    dead_before_ready.add(name)
                    if max_total_bases is None:
                        old_budget = budget
                        budget = int(max_rounds) * live_threads()
                        if verbose:
                            print(f"  [5a-cluster] {name} never became ready; shared budget {old_budget} -> {budget} bases", flush=True)
                if verbose and msg.get("rc", 0) != 0:
                    print(f"  [5a-cluster] {name} exited rc={msg.get('rc')} (remaining={active})", flush=True)

        tot = total_bases()
        skipped = f", skipped {n_skipped_excluded} already-failed s" if n_skipped_excluded else ""
        if budget_hit:
            raise RuntimeError(
                f"Stage 5a cluster: shared base budget exhausted (total_bases={tot} >= "
                f"max_total_bases={budget}) without split{skipped}"
            )
        raise RuntimeError(
            f"Stage 5a cluster: all workers finished (per-worker cap {worker_max_rounds} rounds) "
            f"without split (total_bases={tot}, max_total_bases={budget}){skipped}"
        )
    finally:
        _reap_procs(procs)

