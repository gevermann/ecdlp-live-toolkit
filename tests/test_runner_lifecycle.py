#!/usr/bin/env python3
"""Unit tests for runner/daily.py, runner/fastpath.py, and tools/check_tables.py lifecycle paths."""
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "runner"))

import daily
import fastpath


class _HangingProc:
    def __init__(self, unblock_ev):
        self.stdin = io.StringIO()
        self.stdout = self
        self.killed = False
        self.waited = False
        self.stdout_closed = False
        self._ev = unblock_ev

    def readline(self):
        self._ev.wait(timeout=2.0)
        return ""

    def close(self):
        self.stdout_closed = True

    def kill(self):
        self.killed = True
        self._ev.set()

    def wait(self, timeout=None):
        self.waited = True
        return -9


class TestRunnerLifecycle(unittest.TestCase):
    def test_preserver_wait_ready_timeout_reaps_and_reads_err_tail(self):
        with tempfile.TemporaryDirectory() as td:
            logs = Path(td)
            err_path = logs / "fake.err"
            # Write >16 KiB so the 8 KiB tail seek is exercised.
            err_path.write_text(("noise line\n" * 2000) + "line-a\nline-b\nline-c\n")

            ev = threading.Event()
            proc = _HangingProc(ev)
            srv = daily.PreServer.__new__(daily.PreServer)
            srv.p = proc
            srv.errf = open(err_path, "a")
            srv._lock = threading.Lock()
            errf = srv.errf

            with mock.patch.object(daily, "LOGS", logs), mock.patch("builtins.print") as mp:
                srv._wait_ready("fake", timeout=0.05)

            self.assertIsNone(srv.p)
            self.assertIsNone(srv.errf)
            self.assertTrue(proc.killed)
            self.assertTrue(proc.waited)
            self.assertFalse(proc.stdout_closed)
            self.assertTrue(errf.closed)
            msg = " ".join(str(a) for call in mp.call_args_list for a in call.args)
            self.assertIn("line-a | line-b | line-c", msg)

    def test_preserver_spawn_closes_errf_on_popen_oserror(self):
        with tempfile.TemporaryDirectory() as td:
            logs = Path(td)
            srv = daily.PreServer.__new__(daily.PreServer)
            srv.p = None
            srv.errf = None
            srv._lock = threading.Lock()
            opened = []
            real_open = open

            def _track_open(*args, **kwargs):
                f = real_open(*args, **kwargs)
                opened.append(f)
                return f

            with mock.patch.object(daily, "LOGS", logs), \
                    mock.patch("builtins.open", side_effect=_track_open), \
                    mock.patch.object(daily.subprocess, "Popen", side_effect=OSError("boom")):
                with self.assertRaises(OSError):
                    srv._spawn("fake", ["/nonexistent"])

            self.assertEqual(len(opened), 1)
            self.assertTrue(opened[0].closed)
            self.assertIsNone(srv.errf)

    def test_beacon_run_closes_warm_on_error_and_cancel(self):
        closed = []

        class _FakeWarm:
            def __init__(self, host):
                self.host = host

            def open(self):
                raise RuntimeError("connect fail")

            def call(self, *args, **kwargs):
                raise RuntimeError("should not be reached")

            def close(self):
                closed.append(self.host)

        beacon = fastpath.Beacon.__new__(fastpath.Beacon)
        beacon.round = 1
        beacon.t0 = time.time() + 10.0
        beacon.ev = threading.Event()
        beacon.ev.set()
        beacon.trace = []
        beacon.path = "/test"

        with mock.patch.object(fastpath, "Warm", _FakeWarm):
            beacon._run("example.invalid", "poll", 0.0, 0.0, 0.1)

        self.assertEqual(closed, ["example.invalid"])

    def test_check_tables_skips_non_cpu_even_with_only(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bindir = root / "bin"
            tabdir = root / "tables"
            bindir.mkdir()
            tabdir.mkdir()
            exe = bindir / "pre80"
            exe.write_text("#!/bin/sh\nexit 99\n")
            os.chmod(exe, 0o755)
            (tabdir / "pre80.bin").write_bytes(b"")

            res = subprocess.run(
                [sys.executable, str(ROOT / "tools" / "check_tables.py"), "--root", str(root), "--only", "pre80"],
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(res.returncode, 1)
            self.assertIn("SKIP  not a plain CPU serve binary", res.stdout)
            self.assertIn("pre80 selftest <table>", res.stdout)


if __name__ == "__main__":
    unittest.main()
