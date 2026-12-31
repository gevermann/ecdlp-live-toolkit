#!/usr/bin/env python3
"""CPU-only unit tests for cluster/worker IPC, SSH quoting, and lifecycle hardening."""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cluster_stage5a as c5a
import cluster_stage5b as c5b


class _PipeWrap:
    def __init__(self, rfd: int):
        self._rfd = rfd

    def fileno(self) -> int:
        return self._rfd


class TestClusterHardening(unittest.TestCase):
    def test_ssh_command_quoting_and_option_terminator(self):
        cfg5b = {
            "name": "gpu;rm -rf /",
            "ssh": "-oProxyCommand=bad",
            "dir": "/path with spaces/dir",
            "so": "/opt/custom lib.so",
            "table": "tbl name.bin",
            "threads": 8,
        }
        cmd5b = c5b._build_remote_cmd(cfg5b, 8, cfg5b["name"])
        self.assertIn("--", cmd5b)
        self.assertLess(cmd5b.index("--"), cmd5b.index(cfg5b["ssh"]))
        tokens = shlex.split(cmd5b[-1])
        self.assertIn("/opt/custom lib.so", tokens)
        self.assertIn("/path with spaces/dir/tbl name.bin", tokens)
        self.assertIn("gpu;rm -rf /", tokens)

        w5a = {
            "name": "node 2;echo",
            "ssh": "user@host",
            "dir": "/my dir",
            "threads": 4,
        }
        cmd5a = c5a._build_worker_cmd(w5a, w5a["name"], 4)
        self.assertIn("--", cmd5a)
        self.assertLess(cmd5a.index("--"), cmd5a.index("user@host"))
        tokens5a = shlex.split(cmd5a[-1])
        self.assertIn("/my dir/stage5a_worker.py", tokens5a)
        self.assertIn("node 2;echo", tokens5a)

    def test_readline_timeout_partial_and_multiline_pipe(self):
        rfd, wfd = os.pipe()
        try:
            st = _PipeWrap(rfd)
            # Partial line must time out instead of blocking
            os.write(wfd, b"partial-no-newline")
            t0 = time.monotonic()
            self.assertIsNone(c5b._readline_timeout(st, 0.15))
            self.assertLess(time.monotonic() - t0, 1.0)
            # Complete first line and deliver second line in same write
            os.write(wfd, b"-done\nline-two\n")
            self.assertEqual(c5b._readline_timeout(st, 0.5), "partial-no-newline-done\n")
            self.assertEqual(c5b._readline_timeout(st, 0.5), "line-two\n")
            os.close(wfd)
            wfd = -1
            self.assertIsNone(c5b._readline_timeout(st, 0.2))
        finally:
            c5b._clear_stream_buf(_PipeWrap(rfd))
            os.close(rfd)
            if wfd >= 0:
                os.close(wfd)

    def test_stderr_drain_over_128k_does_not_deadlock(self):
        proc = subprocess.Popen(
            [sys.executable, "-c", "import sys; sys.stderr.write('x\\n' * 80000); sys.stderr.flush(); print('ok')"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1,
        )
        ws = c5b._WorkerState(name="drain", rank=1, threads=1)
        c5b._start_stderr_drain(ws, proc)
        line = c5b._readline_timeout(proc.stdout, 5.0)
        self.assertEqual(line, "ok\n")
        self.assertEqual(proc.wait(timeout=5), 0)
        c5b._close_proc(proc, kill=False)
        self.assertTrue(len(ws.stderr_tail) > 0)

    def test_callback_can_call_pool_methods_without_deadlock(self):
        class BusyDlib:
            has_cuda = True

            def add_extra(self, *args):
                pass

            def stage5b_search(self, *args, **kwargs):
                return []

        pool = c5b.Stage5bClusterPool(BusyDlib(), local_threads=1, verbose=False)
        pool.start()
        seen = []
        done = threading.Event()

        def cb(job):
            seen.append(pool.num_workers)
            done.set()

        try:
            j = pool.submit_search(
                {"q_side": 0, "q": 29, "basis6": [[0] * 6] * 6, "H": [1] * 6,
                 "tg": 10, "tf": 10, "max_p_g": 32, "max_p_f": 32, "max_miss": 1},
                on_complete=cb,
            )
            self.assertTrue(j.done.wait(timeout=5))
            self.assertTrue(done.wait(timeout=5))
            self.assertEqual(seen, [1])
            # Cancel path while pool is closing also must not deadlock inside on_complete
            j2_seen = []
            with pool._cv:
                j2 = c5b.Stage5bJob(
                    job_id=999, priority=10, params={},
                    on_complete=lambda jj: j2_seen.append(pool.num_workers),
                )
                pool._heap.append((10, 999, j2))
            pool.close()
            self.assertEqual(j2_seen, [1])
        finally:
            pool.close()

    def test_non_transient_boot_error_does_not_retry(self):
        class FakeDlib:
            has_cuda = True

        attempts = [0]

        def fake_popen(cmd, **kwargs):
            attempts[0] += 1
            p = mock.Mock()
            p.poll.return_value = None
            p.stdin = mock.Mock()
            p.stdout = mock.Mock()
            p.stderr = None
            return p

        pool = c5b.Stage5bClusterPool(
            FakeDlib(),
            local_threads=1,
            remote_workers=[{"name": "nocuda", "ssh": "u@h", "dir": "/tmp", "threads": 4}],
            verbose=False,
        )
        with (
            mock.patch.object(c5b.subprocess, "Popen", side_effect=fake_popen),
            mock.patch.object(c5b, "_readline_timeout", return_value=json.dumps({"type": "ready", "has_cuda": False})),
        ):
            pool.start()
        pool.close()
        self.assertEqual(attempts[0], 1)

    def test_close_waits_for_running_local_search(self):
        finished = [False]

        class SlowLocalDlib:
            has_cuda = True

            def add_extra(self, *args):
                pass

            def stage5b_search(self, *args, **kwargs):
                time.sleep(0.25)
                finished[0] = True
                return []

        pool = c5b.Stage5bClusterPool(SlowLocalDlib(), local_threads=1, verbose=False)
        pool.start()
        pool.submit_search(
            {"q_side": 0, "q": 29, "basis6": [[0] * 6] * 6, "H": [1] * 6,
             "tg": 10, "tf": 10, "max_p_g": 32, "max_p_f": 32, "max_miss": 1},
        )
        time.sleep(0.05)
        pool.close()
        self.assertTrue(finished[0])

    def test_remote_response_id_mismatch_and_retry_error_preserved(self):
        pool = c5b.Stage5bClusterPool(mock.Mock(has_cuda=True), local_threads=1, verbose=False)
        ws = c5b._WorkerState(name="gpu2", rank=1, threads=4)
        ws.proc = mock.Mock()
        ws.proc.poll.return_value = None
        job = c5b.Stage5bJob(
            job_id=7, priority=10,
            params={"q_side": 0, "q": 29, "basis6": [[0] * 6] * 6, "H": [1] * 6,
                    "tg": 10, "tf": 10, "max_p_g": 32, "max_p_f": 32, "max_miss": 1},
        )
        with mock.patch.object(c5b, "_readline_timeout", return_value=json.dumps({"ok": True, "id": 999, "cands": []})):
            with self.assertRaises(RuntimeError):
                pool._run_remote(ws, job)

        orig = RuntimeError("boom-original")
        pool._requeue_job(job, last_exc=orig)
        self.assertEqual(job.priority, 9)
        pool._requeue_job(job, last_exc=orig)
        self.assertEqual(job.priority, 8)
        pool._requeue_job(job, last_exc=orig)
        self.assertIs(job.error, orig)

    def test_stage5a_duplicate_names_and_malformed_hit_and_zero_threads(self):
        # Spawn a tiny python worker via mock Popen that sends malformed hit then exits
        events = [
            json.dumps({"type": "ready", "threads": 1}) + "\n",
            json.dumps({"type": "hit", "s": "not-an-int", "uv": [], "pe": []}) + "\n",
        ]
        spawned_cmds = []

        def fake_popen(cmd, **kwargs):
            spawned_cmds.append(cmd)
            p = mock.Mock()
            p.stdin = mock.Mock()
            p.stdout = iter(list(events))
            p.stderr = None
            p.poll.return_value = 0
            p.wait.return_value = 0
            return p

        workers = [
            {"name": "dup", "ssh": None, "threads": 0, "dir": str(HERE)},
            {"name": "dup", "ssh": None, "threads": -2, "dir": str(HERE)},
        ]
        with mock.patch.object(c5a.subprocess, "Popen", side_effect=fake_popen):
            with self.assertRaises(RuntimeError):
                c5a.stage5a_cluster_split(
                    ((1, 0, 0), (0, 0, 0)),
                    ((1, 0, 0), (0, 0, 0)),
                    lambda uv, z: False,
                    lambda uv, pe: None,
                    max_rounds=1,
                    workers=workers,
                    verbose=False,
                )
        hosts = [c[c.index("--host") + 1] for c in spawned_cmds]
        threads = [int(c[c.index("--threads") + 1]) for c in spawned_cmds]
        self.assertEqual(len(set(hosts)), 2)
        self.assertEqual(threads, [1, 1])

    def test_stage5b_gpu_worker_survives_malformed_search(self):
        script = (
            "import io, sys\n"
            f"sys.path.insert(0, {str(HERE)!r})\n"
            "import stage5b_gpu_worker as w\n"
            "from unittest import mock\n"
            "fl = mock.Mock()\n"
            "fl.mnt6_fb_close.return_value = None\n"
            "sys.argv = ['stage5b_gpu_worker.py', '--so', 'x', '--table', 'y', '--threads', '2', '--name', 't']\n"
            "sys.stdin = io.StringIO("
            "'{\"cmd\": \"search\", \"id\": 1}\\n'"
            "'{\"cmd\": \"search\", \"id\": 2, \"max_cands\": 0, \"q_side\": 0, \"q\": \"29\", \"basis6\": [], \"H\": [], \"tg\": 1, \"tf\": 1, \"max_p_g\": 32, \"max_p_f\": 32, \"max_miss\": 1}\\n'"
            "'{\"cmd\": \"ping\"}\\n'"
            "'{\"cmd\": \"quit\"}\\n')\n"
            "with mock.patch.object(w, 'load_lib', return_value=(fl, False)):\n"
            "    w.main()\n"
        )
        r = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
        self.assertEqual(r.returncode, 0, r.stderr)
        lines = [json.loads(line) for line in r.stdout.splitlines() if line.strip()]
        self.assertEqual(lines[0]["type"], "ready")
        self.assertFalse(lines[1]["ok"])
        self.assertEqual(lines[1]["id"], 1)
        self.assertFalse(lines[2]["ok"])
        self.assertEqual(lines[2]["id"], 2)
        self.assertTrue(lines[3]["pong"])
        self.assertTrue(lines[4]["bye"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
