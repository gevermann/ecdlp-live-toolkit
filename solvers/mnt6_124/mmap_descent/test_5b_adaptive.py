#!/usr/bin/env python3
"""Mock tests for Stage 5b adaptive timeouts, suspended-split resume, and worker boot retry."""
from __future__ import annotations

import atexit
import io
import json
import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path
from unittest import mock

os.environ["MNT6_NO_CUDA"] = "1"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cluster_stage5b as c5b
import descent_engine as de

RUN_DIR = Path(tempfile.mkdtemp(prefix="mnt6_5b_adaptive_"))
atexit.register(shutil.rmtree, RUN_DIR, True)


class DummyDlib:
    has_cuda = True


class FakeTbl:
    sm_vlogs = [0] * 12

    def lookup_canonical(self, side, ell, wl, rl):
        return 1 if ell < (1 << 26) else None


class FakeDlib2:
    has_cuda = False

    def add_extra(self, *args):
        pass


def _make_solver(cache_name: str, log_t_g: int = 987654321) -> de.DescentSolver:
    solver = de.DescentSolver.__new__(de.DescentSolver)
    solver.tbl = FakeTbl()
    solver.dlib = FakeDlib2()
    solver.n_threads = 4
    solver.verbose = True
    solver._lock = threading.Lock()
    solver._pool5b = None
    solver.cache_path = str(RUN_DIR / cache_name)
    solver.extra_logs = {}
    solver.log_t_g = log_t_g
    solver.stats = {"nodes": 0, "max_depth": 0, "max_q_bits": 0, "t_5a": 0.0, "t_5b": 0.0, "t_5c": 0.0}
    return solver


# ------------------------------------------------------------------
# TEST 1: cluster_stage5b startup_timeout_s=45.0 & 3x retry w/ backoff
# ------------------------------------------------------------------
pool = c5b.Stage5bClusterPool(DummyDlib(), local_threads=4, remote_workers=[], verbose=False)
assert pool.startup_timeout_s == 45.0, f"Expected 45.0, got {pool.startup_timeout_s}"

attempts_by_host = {"host-flaky": 0, "host-dead": 0, "host-ok": 0}
attempts_lock = threading.Lock()
seen_ssh_opts: list[str] = []


class FakeProc:
    def __init__(self, line):
        self.stdin = io.StringIO()
        self.stdout = self._FakeStdout(line)
        self.stderr = io.StringIO()

    class _FakeStdout:
        def __init__(self, line):
            self._line = line

        def fileno(self):
            return 0

        def readline(self):
            return self._line

        def close(self):
            pass

    def kill(self):
        pass

    def wait(self, timeout=None):
        pass

    def poll(self):
        return None


def fake_popen(cmd, **kwargs):
    seen_ssh_opts.append(" ".join(cmd))
    name = cmd[-1].split("--name ")[1].strip()
    with attempts_lock:
        attempts_by_host[name] += 1
        n = attempts_by_host[name]
    if name == "host-ok":
        return FakeProc(json.dumps({"type": "ready", "has_cuda": True, "init_ms": 12}) + "\n")
    if name == "host-flaky":
        if n < 3:
            return FakeProc("")
        return FakeProc(json.dumps({"type": "ready", "has_cuda": True, "init_ms": 34}) + "\n")
    return FakeProc("")


fake_workers = [
    {"name": "host-ok", "ssh": "user@worker-ok", "threads": 8, "dir": "/tmp/mmap_descent", "rank": 1},
    {"name": "host-flaky", "ssh": "user@worker-flaky", "threads": 8, "dir": "/tmp/mmap_descent", "rank": 2},
    {"name": "host-dead", "ssh": "user@worker-dead", "threads": 8, "dir": "/tmp/mmap_descent", "rank": 3},
]
pool2 = c5b.Stage5bClusterPool(DummyDlib(), local_threads=4, remote_workers=fake_workers, verbose=True)
with mock.patch.object(c5b.subprocess, "Popen", side_effect=fake_popen), \
        mock.patch.object(c5b, "_readline_timeout", side_effect=lambda s, to: s.readline() or None), \
        mock.patch.object(c5b.time, "sleep") as m_sleep:
    with mock.patch.object(c5b.Stage5bClusterPool, "_worker_loop", lambda self, ws: None):
        pool2.start()

alive_names = [w.name for w in pool2._workers if w.alive]
assert alive_names == ["local", "host-ok", "host-flaky"], f"Unexpected alive: {alive_names}"
assert attempts_by_host == {"host-ok": 1, "host-flaky": 3, "host-dead": 3}, f"Unexpected attempts: {attempts_by_host}"
sleep_args = sorted(c.args[0] for c in m_sleep.call_args_list)
assert sleep_args == [2.0, 2.0, 4.0, 4.0], f"Unexpected backoffs: {sleep_args}"
assert seen_ssh_opts, "expected SSH boot commands"
assert all("ConnectTimeout=10" in opt for opt in seen_ssh_opts), f"ConnectTimeout=10 missing: {seen_ssh_opts}"
print("PASS Test 1: _boot_remote 45s default + 3x retry w/ (2s, 4s) backoff")

# ------------------------------------------------------------------
# TEST 2: resumed split skips cached roots and descends only the missing root
# ------------------------------------------------------------------
p30 = (1 << 29) + 7
p42 = (1 << 41) + 21
cache_copy = RUN_DIR / "descent_cache.json"
cache_copy.write_text(json.dumps({f"1,{p30},1,2": hex(111)}))

solver = _make_solver("descent_cache.json", log_t_g=123456789)
raw_cache = json.load(open(cache_copy))
for k, v in raw_cache.items():
    s, e, w, r = map(int, k.split(","))
    solver.extra_logs[(s, e, w, r)] = (int(v, 0) if isinstance(v, str) else int(v)) % de.R

uv4 = [1] * 12
ideals4 = [(p30, 1, 2, 0, 1), (p42, 1, 2, 0, 1)]
called_roots = []


def fake_descend_solve_one(key, depth=0, visiting=None, failed=None, force_descend=False, budget=None, cancel_event=None):
    called_roots.append(key)
    solver.put_vlog(key, 424242)
    return 424242


solver.descend_ideal = fake_descend_solve_one
with mock.patch.object(de.m6, "sm_f_deg3_contrib", return_value=0):
    log_z_1 = solver._log_kf_deg3_u(uv4, ideals4)
    assert len(called_roots) == 1, f"Expected exactly 1 missing root, got {len(called_roots)}: {called_roots}"
    assert called_roots[0][1].bit_length() == 42, f"Expected 42b missing root, got {called_roots[0][1].bit_length()}b"

    called_roots.clear()
    log_z_2 = solver._log_kf_deg3_u(uv4, ideals4)
    assert len(called_roots) == 0, f"Expected 0 calls when all cached, got {len(called_roots)}"
    assert log_z_1 == log_z_2
print("PASS Test 2: resumed split skipped cached roots, descended only the 1 missing 42b root (then 0 on re-run)")

# ------------------------------------------------------------------
# TEST 3: Suspend-not-kill + shortest-path ranking + stagnation abandonment + 3-fresh cap
# ------------------------------------------------------------------
solver3 = _make_solver("cache3.json")

# Split A (s=101): 2 missing roots (38b, 45b) + 1 pre-cached (30b) -> rank (2, 45, -1)
# Split B (s=102): 1 missing root  (42b)      + 2 pre-cached      -> rank (1, 42, -2)
# Split C (s=103): 1 missing root  (40b)      + 2 pre-cached      -> rank (1, 40, -2)  <-- best ranked
p30a = (1 << 29) + 7
p30b = (1 << 29) + 19
p38 = (1 << 37) + 15
p40 = (1 << 39) + 17
p42 = (1 << 41) + 21
p45 = (1 << 44) + 23
solver3.put_vlog((1, p30a, 1, 2), 111)
solver3.put_vlog((1, p30b, 1, 2), 222)

synth_splits = [
    (101, [1] * 12, [], [(p30a, 1, 2, 0, 1), (p38, 1, 2, 0, 1), (p45, 1, 2, 0, 1)]),
    (102, [2] * 12, [], [(p30a, 1, 2, 0, 1), (p30b, 1, 2, 0, 1), (p42, 1, 2, 0, 1)]),
    (103, [3] * 12, [], [(p30a, 1, 2, 0, 1), (p30b, 1, 2, 0, 1), (p40, 1, 2, 0, 1)]),
]
split_idx = [0]


def fake_find_split(target_gt, max_p_bits=70, seed=0, exclude_s=None):
    i = split_idx[0]
    split_idx[0] += 1
    if i >= len(synth_splits):
        raise RuntimeError("no more splits")
    s, uv, pe, ids = synth_splits[i]
    return s, uv, pe, ids


solver3.find_initial_split = fake_find_split

descend_trace = []
p42_calls = [0]


def fake_descend_3(key, depth=0, visiting=None, failed=None, force_descend=False, budget=None, cancel_event=None):
    p = key[1]
    descend_trace.append(p.bit_length())
    if p == p42:
        p42_calls[0] += 1
        if p42_calls[0] == 2:
            solver3.put_vlog(key, 777777)
            return 777777
    while cancel_event is not None and not cancel_event.is_set():
        time.sleep(0.02)
    raise RuntimeError("cancelled")


solver3.descend_ideal = fake_descend_3

env_patch = {
    "MNT6_5B_ATTEMPT_TIMEOUT_S": "0.25",
    "MNT6_5B_STAGNATION_TIMEOUT_S": "0.15",
    "MNT6_MAX_FRESH_5B_ATTEMPTS": "3",
    "MNT6_WINDOW_S": "60",
    "MNT6_FRESH_5A_MIN_REM_S": "5",
}
with mock.patch.dict(os.environ, env_patch, clear=False), mock.patch.object(de.m6, "sm_f_deg3_contrib", return_value=0):
    res = solver3.log_gt(None, max_p_bits=62, seed=1234)

assert isinstance(res, int) and 0 <= res < de.R
assert split_idx[0] == 3, f"Expected exactly 3 fresh Stage-5a calls before resume, got {split_idx[0]}"
assert descend_trace[-2:] == [40, 42], f"Expected shortest-path resume order [40, 42], got trace={descend_trace}"

susp_file = RUN_DIR / "suspended_splits.json"
assert susp_file.exists(), "suspended_splits.json was not written!"
susp_data = json.load(open(susp_file))
assert len(susp_data) == 3, f"Expected 3 suspended entries, got {len(susp_data)}"
by_s = {e["s"]: e for e in susp_data}
assert by_s["103"]["abandoned"] is True, "Split C (s=103) should be marked abandoned after stagnation"
assert by_s["102"]["abandoned"] is False, "Split B (s=102) solved on resume"
print("PASS Test 3: 3 fresh -> suspend -> shortest-path resume [40b stagnated & abandoned -> 42b solved], suspended_splits.json verified")

# ------------------------------------------------------------------
# TEST 4: Short remaining time triggers resume before starting another fresh 5a
# ------------------------------------------------------------------
solver4 = _make_solver("cache4.json")
solver4.put_vlog((1, p30a, 1, 2), 111)

fa_calls = [0]


def fake_find_4(target_gt, max_p_bits=70, seed=0, exclude_s=None):
    fa_calls[0] += 1
    return 201 + fa_calls[0], [1] * 12, [], [(p30a, 1, 2, 0, 1), (p40, 1, 2, 0, 1)]


solver4.find_initial_split = fake_find_4

d4_calls = [0]


def fake_descend_4(key, depth=0, visiting=None, failed=None, force_descend=False, budget=None, cancel_event=None):
    d4_calls[0] += 1
    if d4_calls[0] == 2:
        solver4.put_vlog(key, 999)
        return 999
    while cancel_event is not None and not cancel_event.is_set():
        time.sleep(0.02)
    raise RuntimeError("cancelled")


solver4.descend_ideal = fake_descend_4

env_patch4 = {
    "MNT6_5B_ATTEMPT_TIMEOUT_S": "0.2",
    "MNT6_5B_STAGNATION_TIMEOUT_S": "1.0",
    "MNT6_MAX_FRESH_5B_ATTEMPTS": "3",
    "MNT6_WINDOW_S": "10",
    "MNT6_FRESH_5A_MIN_REM_S": "400",
}
with mock.patch.dict(os.environ, env_patch4, clear=False), mock.patch.object(de.m6, "sm_f_deg3_contrib", return_value=0):
    res4 = solver4.log_gt(None, max_p_bits=62, seed=5678)

assert fa_calls[0] == 1, f"Expected only 1 fresh 5a call when rem < 400s, got {fa_calls[0]}"
assert d4_calls[0] == 2, f"Expected 1 fresh + 1 resume descend call, got {d4_calls[0]}"
assert isinstance(res4, int) and 0 <= res4 < de.R
print("PASS Test 4: rem < 400s switches immediately to resume instead of starting fresh Stage-5a")

shutil.rmtree(RUN_DIR)
print("ALL_STAGE5B_ADAPTIVE_TESTS_PASSED")
