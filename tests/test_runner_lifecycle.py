#!/usr/bin/env python3
"""Unit tests for runner/daily.py, runner/fastpath.py, and tools/check_tables.py lifecycle paths."""
from datetime import date
import hashlib
import io
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
import urllib.error

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "runner"))

import daily
import derive_q
import ecdlp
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
        beacon.lk = threading.Lock()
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

    def test_check_tables_cpu_vs_cuda_pre64(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bindir = root / "bin"
            tabdir = root / "tables"
            bindir.mkdir()
            tabdir.mkdir()
            (tabdir / "pre64.bin").write_bytes(b"")

            # 1. CUDA pre64.cu binary banner -> skipped with CUDA hint
            cuda_exe = bindir / "pre64"
            cuda_exe.write_text(
                "#!/bin/sh\n"
                "echo 'usage: pre64 bench [dev] | selftest|serve <table> [dev]' >&2\n"
                "exit 1\n"
            )
            os.chmod(cuda_exe, 0o755)
            res = subprocess.run(
                [sys.executable, str(ROOT / "tools" / "check_tables.py"), "--root", str(root), "--only", "pre64"],
                capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(res.returncode, 1)
            self.assertIn("SKIP  not a plain CPU serve binary", res.stdout)
            self.assertIn("pre64 selftest <table>", res.stdout)

            # 2. CPU pre.c -DBITS=64 binary -> NOT skipped; invoked with serve <table> <threads>
            cpu_exe = bindir / "pre64"
            cpu_exe.write_text(
                "#!/usr/bin/env python3\n"
                "import sys\n"
                "if len(sys.argv) < 3:\n"
                "    sys.stderr.write('usage: pre build <table> <log2T> [threads<=16] | serve <table> [threads]\\n')\n"
                "    sys.exit(1)\n"
                "print('ready', flush=True)\n"
                "sys.stdin.readline()\n"
                "print(str(0xC40092C548829254), flush=True)\n"
            )
            os.chmod(cpu_exe, 0o755)
            res2 = subprocess.run(
                [sys.executable, str(ROOT / "tools" / "check_tables.py"), "--root", str(root), "--only", "pre64"],
                capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(res2.returncode, 0, res2.stdout + res2.stderr)
            self.assertIn("pre64", res2.stdout)
            self.assertIn("PASS", res2.stdout)

    def test_ecdlp_on_curve_infinity_and_registry_parity(self):
        C = ecdlp.Curve("ecdlp-36")
        self.assertTrue(C.on_curve(None))
        self.assertTrue(C.on_curve(C.G))
        self.assertFalse(C.on_curve((C.G[0], (C.G[1] + 1) % C.p)))

        for cid, c in ecdlp.CURVES.items():
            self.assertIn(cid, derive_q.CURVES)
            p, a, b, n, _h, gx, gy, _mp, _L, _zs = derive_q.CURVES[cid]
            ea = c.get("a", c["p"] - 3) % c["p"]
            self.assertEqual((p, a, b, n, (gx, gy)), (c["p"], ea, c["b"], c["n"], c["G"]))

    def test_derive_q_fetch_drand_verifies_round(self):
        sig = "9578fad75fbdda4a24278a995939f237fb3bdd0698554f55685b930c7623fff17ef7c2831351d0dc13a5e592f7f5ff8b"
        rnd_hex = hashlib.sha256(bytes.fromhex(sig)).hexdigest()

        class _Resp:
            def __init__(self, payload):
                self._b = json.dumps(payload).encode()
            def read(self):
                return self._b
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False

        # First relay returns wrong round; second returns requested round 34685812.
        calls = []
        def _fake_urlopen(req, timeout=20):
            calls.append(req.full_url)
            if len(calls) == 1:
                return _Resp({"round": 999999, "randomness": rnd_hex, "signature": sig})
            return _Resp({"round": 34685812, "randomness": rnd_hex, "signature": sig})

        with mock.patch.object(derive_q.urllib.request, "urlopen", side_effect=_fake_urlopen):
            got = derive_q.fetch_drand(34685812)
        self.assertEqual(got["round"], 34685812)
        self.assertEqual(len(calls), 2)

        with mock.patch.object(
            derive_q.urllib.request,
            "urlopen",
            return_value=_Resp({"round": 123, "randomness": rnd_hex, "signature": sig}),
        ):
            with self.assertRaises(RuntimeError):
                derive_q.fetch_drand(34685812)

    def test_derive_q_batch_matches_single(self):
        sig = "9578fad75fbdda4a24278a995939f237fb3bdd0698554f55685b930c7623fff17ef7c2831351d0dc13a5e592f7f5ff8b"
        rnd = 34685812
        qs = derive_q.derive_all_curves(rnd, sig, check=True)
        self.assertEqual(set(qs.keys()), set(derive_q.CURVES.keys()))
        for cid, q in qs.items():
            self.assertEqual(derive_q.derive_q(cid, rnd, sig, check=False), q)

    def test_sntp_query_dns_before_t1_and_ipv6(self):
        # Verify getaddrinfo runs BEFORE t1 = time.time(), and AF_INET6 is supported.
        events = []

        class _FakeSock:
            def __init__(self, af, socktype, proto):
                events.append(("socket", af))
            def settimeout(self, t):
                pass
            def sendto(self, pkt, addr):
                events.append(("sendto", addr))
            def recvfrom(self, n):
                now_ntp = int(time.time() + fastpath._NTP_EPOCH_DELTA)
                pkt = bytearray(48)
                pkt[0] = (0 << 6) | (3 << 3) | 4
                pkt[1] = 2
                struct.pack_into("!II", pkt, 32, now_ntp, 0)
                struct.pack_into("!II", pkt, 40, now_ntp, 0)
                return bytes(pkt), ("::1", 123, 0, 0)
            def close(self):
                pass

        def _fake_gai(host, port, type=0):
            events.append(("getaddrinfo", host))
            time.sleep(0.08)  # simulated slow DNS must NOT inflate NTP RTT
            return [(socket.AF_INET6, socket.SOCK_DGRAM, 0, "", ("::1", 123, 0, 0))]

        with mock.patch.object(fastpath.socket, "getaddrinfo", side_effect=_fake_gai), \
                mock.patch.object(fastpath.socket, "socket", side_effect=_FakeSock):
            off, rtt = fastpath._sntp_query("ntp6.example", timeout=1.5)

        self.assertEqual(events[0], ("getaddrinfo", "ntp6.example"))
        self.assertEqual(events[1], ("socket", socket.AF_INET6))
        self.assertEqual(events[2][0], "sendto")
        self.assertLess(rtt, 0.05, f"DNS latency leaked into RTT: {rtt}")
        self.assertLess(abs(off), 2.0)

    def test_beacon_trace_protected_by_lock(self):
        class _CountingLock:
            def __init__(self):
                self._lk = threading.Lock()
                self.acquires = 0
            def __enter__(self):
                self._lk.acquire()
                self.acquires += 1
                return self
            def __exit__(self, *a):
                self._lk.release()

        beacon = fastpath.Beacon.__new__(fastpath.Beacon)
        beacon.lk = _CountingLock()
        beacon.trace = []
        ths = [
            threading.Thread(target=beacon._record_trace, args=(("h", i),))
            for i in range(20)
        ]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        self.assertEqual(len(beacon.trace), 20)
        self.assertEqual(beacon.lk.acquires, 20)

    def _make_run(self, tmpdir, curves=("ecdlp-36",), dry=False):
        with mock.patch.object(daily, "RUNS", Path(tmpdir) / "runs"), \
                mock.patch.object(daily, "LOGS", Path(tmpdir) / "logs"), \
                mock.patch.object(daily, "HANDLE", "testhandle"):
            run = daily.Run(date(2026, 12, 10), list(curves), dry)
        return run

    def test_run_http_empty_dict_and_arm_beacon_ntp(self):
        with tempfile.TemporaryDirectory() as td:
            run = self._make_run(td)
            try:
                captured = {}

                class _Resp:
                    status = 200
                    headers = {}
                    def read(self):
                        return b'{"ok":true}'
                    def __enter__(self):
                        return self
                    def __exit__(self, *a):
                        return False

                def _fake_urlopen(req, timeout=10):
                    captured["data"] = req.data
                    return _Resp()

                with mock.patch.object(daily.urllib.request, "urlopen", side_effect=_fake_urlopen):
                    st, r = run.http("POST", "/api/ping", {})
                self.assertEqual(st, 200)
                self.assertEqual(r, {"ok": True})
                self.assertEqual(captured["data"], b"{}")

                with mock.patch.object(daily.urllib.request, "urlopen", side_effect=_fake_urlopen):
                    run.http("GET", "/api/ping", None)
                self.assertIsNone(captured["data"])

                armed = {}
                class _FakeBeacon:
                    def __init__(self, rnd, t0, clock_offset_s=0.0):
                        armed["rnd"] = rnd
                        armed["t0"] = t0
                        armed["clock_offset_s"] = clock_offset_s
                    def arm(self):
                        armed["armed"] = True

                with mock.patch.object(fastpath, "measure_ntp_offset", return_value=(0.037, {"samples": [("a", 0.037, 0.01)], "warn": None})), \
                        mock.patch.object(fastpath, "Beacon", _FakeBeacon):
                    run.arm_beacon()

                self.assertEqual(armed["clock_offset_s"], 0.037)
                self.assertTrue(armed["armed"])
            finally:
                run.logf.close()

    def test_run_submit_reuses_warm_preserves_retry_after_and_guards_submission(self):
        with tempfile.TemporaryDirectory() as td:
            run = self._make_run(td)
            try:
                run.clock_offset_s = 0.0
                C = ecdlp.Curve("ecdlp-36")
                d = 12345
                Q = C.mul(d, C.G)

                class _RetryWarm:
                    def __init__(self):
                        self.calls = 0
                    def call(self, method, path, body=None, headers=None, timeout=None):
                        self.calls += 1
                        if self.calls == 1:
                            return 429, b'{"error":"slow down"}', {"Retry-After": "0.02"}
                        if self.calls == 2:
                            return 503, b"<html>bad gateway</html>", {}
                        # Missing "submission" key must not KeyError
                        return 200, b'{"ok":true,"dailyRank":1}', {}

                prep = mock.MagicMock()
                prep.sign.return_value = "00" * 10
                prep.conn = _RetryWarm()

                sleeps = []
                with mock.patch.object(daily, "HANDLE", "testhandle"), \
                        mock.patch.object(daily.time, "sleep", side_effect=lambda s: sleeps.append(s)), \
                        mock.patch.object(run, "http", side_effect=AssertionError("should not drop Warm to http()")):
                    run.submit("ecdlp-36", C, Q, None, d, 1.5, prep=prep)

                self.assertEqual(prep.conn.calls, 3)
                self.assertFalse(run.failed)
                self.assertTrue(run.state["ecdlp-36"]["submitted"])
                self.assertGreaterEqual(len(sleeps), 2)

                # Fallback http() path preserves Retry-After on 429 HTTPError
                run2 = self._make_run(td + "_fb")
                try:
                    run2.clock_offset_s = 0.0
                    http_calls = []

                    def _fake_urlopen(req, timeout=15):
                        http_calls.append(1)
                        if len(http_calls) == 1:
                            raise urllib.error.HTTPError(
                                req.full_url, 429, "Too Many",
                                {"Retry-After": "0.25"}, io.BytesIO(b'{"error":"rate"}'),
                            )
                        class _OK:
                            status = 201
                            headers = {}
                            def read(self):
                                return b'{"ok":true,"submission":{"id":"s1","solveMs":12}}'
                            def __enter__(self):
                                return self
                            def __exit__(self, *a):
                                return False
                        return _OK()

                    sleeps2 = []
                    with mock.patch.object(daily, "HANDLE", "testhandle"), \
                            mock.patch.object(daily.urllib.request, "urlopen", side_effect=_fake_urlopen), \
                            mock.patch.object(daily.time, "sleep", side_effect=lambda s: sleeps2.append(s)):
                        run2.submit("ecdlp-36", C, Q, None, d, 1.5, prep=None)

                    self.assertFalse(run2.failed)
                    self.assertEqual(len(http_calls), 2)
                    # Retry-After=0.25 * jitter(0.7..1.3) => [0.175, 0.325] (distinct from 0.05*1.6^1 jitter)
                    self.assertGreaterEqual(sleeps2[0], 0.17)
                finally:
                    run2.logf.close()
            finally:
                run.logf.close()

    def test_run_submit_offset_aware_400_cutoff(self):
        with tempfile.TemporaryDirectory() as td:
            run = self._make_run(td)
            try:
                C = ecdlp.Curve("ecdlp-36")
                d = 99
                Q = C.mul(d, C.G)
                # Suppose local clock is 30s ahead of UTC: local time is t0 + 20s, which is still t0 - 10s UTC!
                run.t0 = time.time() - 20.0
                run.clock_offset_s = -30.0  # remote_utc - local = -30s -> beacon.t0 = t0 - (-30) = now + 10s
                calls = [0]

                class _FakeWarm400:
                    def call(self, *a, **kw):
                        calls[0] += 1
                        if calls[0] == 1:
                            return 400, b'{"error":"pre_beacon_arrival"}', {}
                        return 200, b'{"ok":true,"submission":{"id":"1","solveMs":5}}', {}

                prep = mock.MagicMock()
                prep.sign.return_value = "00" * 10
                prep.conn = _FakeWarm400()
                with mock.patch.object(daily, "HANDLE", "testhandle"), \
                        mock.patch.object(daily.time, "sleep"):
                    run.submit("ecdlp-36", C, Q, None, d, 1.0, prep=prep)

                self.assertEqual(calls[0], 2)
                self.assertFalse(run.failed)
            finally:
                run.logf.close()

    def test_run_go_detaches_stalled_ping_and_orders_derive_q(self):
        with tempfile.TemporaryDirectory() as td:
            run = self._make_run(td, curves=("mnt4-126", "ecdlp-36", "ss-36"))
            try:
                run.clock_offset_s = 0.0
                run.t0 = time.time() + 1.2
                sig = "9578fad75fbdda4a24278a995939f237fb3bdd0698554f55685b930c7623fff17ef7c2831351d0dc13a5e592f7f5ff8b"

                class _FakeBeacon:
                    def __init__(self, rnd, t0, clock_offset_s=0.0):
                        self.round = rnd
                        self.t0 = t0
                        self.ev = threading.Event()
                        self.sig = sig
                        self.src = ("fake", "test", 0.01)
                    def arm(self):
                        threading.Timer(0.15, self.ev.set).start()

                stalled_ping_released = threading.Event()
                class _StallWarm:
                    def __init__(self, host="ecdlp.live"):
                        self.host = host
                        self.close_count = 0
                        self.closed_ev = threading.Event()
                    def open(self):
                        return self
                    def call(self, method, path, body=None, headers=None, timeout=None):
                        if method == "GET":
                            stalled_ping_released.wait(timeout=3.0)
                            return 200, b"{}", {}
                        raise AssertionError("stalled Warm must never receive POST")
                    def close(self):
                        self.close_count += 1
                        self.closed_ev.set()

                class _FastSubmitWarm:
                    def __init__(self, host="ecdlp.live"):
                        self.host = host
                    def call(self, method, path, body=None, headers=None, timeout=None):
                        return 200, b'{"ok":true,"submission":{"id":"1","solveMs":1}}', {}

                derive_order = []
                orig_derive = derive_q.derive_q_from_msg
                def _rec_derive(cid, msg, check=False):
                    derive_order.append(cid)
                    return orig_derive(cid, msg, check=check)

                stalled_conns = {}
                for cid in ("mnt4-126", "ecdlp-36", "ss-36"):
                    p = mock.MagicMock()
                    p.C = ecdlp.Curve(cid)
                    p.sign.return_value = "00" * (2 * p.C.nb)
                    sw = _StallWarm()
                    p.conn = sw
                    stalled_conns[cid] = sw
                    run.prep[cid] = p

                # Use instant mock PreServers so test has zero BSGS timing dependency.
                expected_d = {"ecdlp-36": 0xB775A3AF7, "ss-36": 0x8A7EF862D}
                run.servers = {}
                for cid, d_val in expected_d.items():
                    srv = mock.MagicMock()
                    srv.p = True
                    srv.solve.return_value = d_val
                    run.servers[cid] = srv

                # Mock fastpath.Warm used when detaching stalled ping connections
                with mock.patch.object(daily, "HANDLE", "testhandle"), \
                        mock.patch.object(fastpath, "Beacon", _FakeBeacon), \
                        mock.patch.object(fastpath, "Warm", _FastSubmitWarm), \
                        mock.patch.object(derive_q, "derive_q_from_msg", side_effect=_rec_derive), \
                        mock.patch.object(run, "solve_gpu"), \
                        mock.patch.object(daily, "notify"):
                    # Replace run.setup with arm_beacon only so preps stay intact
                    def _setup(todo):
                        run.arm_beacon()
                        run._setup_done = True
                    run.setup = _setup
                    # Make run.t0 close enough that ping_one triggers and hits join timeout
                    run.t0 = time.time() + 1.2
                    run.go()

                stalled_ping_released.set()
                for sw in stalled_conns.values():
                    self.assertTrue(sw.closed_ev.wait(timeout=2.0), "stalled ping socket was not closed")
                self.assertFalse(run.failed)
                self.assertTrue(run.state["ecdlp-36"]["submitted"])
                self.assertTrue(run.state["ss-36"]["submitted"])
                # Verify stalled conns were detached & closed exactly once, and fast curves derived first
                self.assertTrue(all(sw.close_count == 1 for sw in stalled_conns.values()))
                self.assertEqual(derive_order, ["ecdlp-36", "ss-36", "mnt4-126"])
            finally:
                run.logf.close()

    def test_run_go_early_beacon_detaches_in_flight_ping_before_submit(self):
        with tempfile.TemporaryDirectory() as td:
            run = self._make_run(td, curves=("ecdlp-36",))
            try:
                run.clock_offset_s = 0.0
                sig = "9578fad75fbdda4a24278a995939f237fb3bdd0698554f55685b930c7623fff17ef7c2831351d0dc13a5e592f7f5ff8b"
                ping_entered = threading.Event()
                ping_release = threading.Event()

                class _FakeBeacon:
                    def __init__(self, rnd, t0, clock_offset_s=0.0):
                        self.round = rnd
                        self.t0 = t0
                        self.ev = threading.Event()
                        self.sig = sig
                        self.src = ("fake", "test", 0.01)
                    def arm(self):
                        def _fire():
                            ping_entered.wait(timeout=2.0)
                            self.ev.set()
                        threading.Thread(target=_fire, daemon=True).start()

                class _InFlightWarm:
                    def __init__(self, host="ecdlp.live"):
                        self.host = host
                        self.close_count = 0
                        self.closed_ev = threading.Event()
                    def call(self, method, path, body=None, headers=None, timeout=None):
                        if method == "GET":
                            ping_entered.set()
                            ping_release.wait(timeout=3.0)
                            return 200, b"{}", {}
                        raise AssertionError("in-flight ping Warm must never receive POST")
                    def close(self):
                        self.close_count += 1
                        self.closed_ev.set()

                posted = []
                class _FreshSubmitWarm:
                    def __init__(self, host="ecdlp.live"):
                        self.host = host
                    def call(self, method, path, body=None, headers=None, timeout=None):
                        posted.append((method, path))
                        return 200, b'{"ok":true,"submission":{"id":"2","solveMs":1}}', {}

                sw = _InFlightWarm()
                p = mock.MagicMock()
                p.C = ecdlp.Curve("ecdlp-36")
                p.sign.return_value = "00" * (2 * p.C.nb)
                p.conn = sw
                run.prep["ecdlp-36"] = p

                srv = mock.MagicMock()
                srv.p = True
                srv.solve.return_value = 0xB775A3AF7
                run.servers = {"ecdlp-36": srv}

                with mock.patch.object(daily, "HANDLE", "testhandle"), \
                        mock.patch.object(fastpath, "Beacon", _FakeBeacon), \
                        mock.patch.object(fastpath, "Warm", _FreshSubmitWarm), \
                        mock.patch.object(daily, "notify"):
                    def _setup(todo):
                        run.arm_beacon()
                        run._setup_done = True
                    run.setup = _setup
                    run.t0 = time.time() + 1.8
                    run.go()

                ping_release.set()
                self.assertTrue(sw.closed_ev.wait(timeout=2.0), "in-flight ping socket was not closed")
                self.assertFalse(run.failed)
                self.assertEqual(posted, [("POST", "/api/submissions")])
                self.assertEqual(sw.close_count, 1)
            finally:
                run.logf.close()

    def test_dispatch_qs_isolates_per_curve_errors(self):
        with tempfile.TemporaryDirectory() as td:
            run = self._make_run(td, curves=("ecdlp-36", "mnt4-126"))
            try:
                sig = "9578fad75fbdda4a24278a995939f237fb3bdd0698554f55685b930c7623fff17ef7c2831351d0dc13a5e592f7f5ff8b"
                run.beacon = mock.MagicMock()
                run.beacon.sig = sig
                run.beacon.src = ("fake", "test", 0.01)
                run.beacon.ev = threading.Event()
                run.beacon.ev.set()
                orig = derive_q.derive_q_from_msg
                def _boom_mnt4(cid, msg, check=False):
                    if cid == "mnt4-126":
                        raise ValueError("simulated mnt4 failure")
                    return orig(cid, msg, check=check)
                with mock.patch.object(derive_q, "derive_q_from_msg", side_effect=_boom_mnt4):
                    run._prepare_q_events(["ecdlp-36", "mnt4-126"], time.time() + 2.0)
                    qx, qy, _ = run.wait_q("ecdlp-36", time.time() + 2.0)
                    self.assertIsNotNone(qx)
                    self.assertIsNotNone(qy)
                    with self.assertRaises(ValueError):
                        run.wait_q("mnt4-126", time.time() + 2.0)
            finally:
                run.logf.close()

    def test_submit_clamps_bad_retry_after(self):
        with tempfile.TemporaryDirectory() as td:
            run = self._make_run(td, curves=("ecdlp-36",))
            try:
                C = ecdlp.Curve("ecdlp-36")
                d = 12345
                Q = C.mul(d, C.G)
                sleeps = []
                responses = [
                    (429, {}, {"Retry-After": "-5"}),
                    (429, {}, {"Retry-After": "nan"}),
                    (429, {}, {"Retry-After": "3600"}),
                    (200, {"ok": True, "submission": {"id": "9", "solveMs": 1}}, {}),
                ]
                def _fake_http(method, path, body=None, timeout=10):
                    return responses.pop(0)
                with mock.patch.object(daily, "HANDLE", "testhandle"), \
                        mock.patch.object(run, "_http_call", side_effect=_fake_http), \
                        mock.patch.object(daily.time, "sleep", side_effect=sleeps.append):
                    run.submit("ecdlp-36", C, Q, None, d, 1.0)
                self.assertEqual(len(sleeps), 3)
                self.assertTrue(all(0.0 <= s <= 60.0 for s in sleeps), sleeps)
            finally:
                run.logf.close()

    def test_http_call_handles_non_json_200(self):
        with tempfile.TemporaryDirectory() as td:
            run = self._make_run(td, curves=("ecdlp-36",))
            try:
                resp = mock.MagicMock()
                resp.status = 200
                resp.headers = {}
                resp.read.return_value = b"<html>ok</html>"
                resp.__enter__.return_value = resp
                resp.__exit__.return_value = False
                with mock.patch.object(daily.urllib.request, "urlopen", return_value=resp):
                    st, body, _hdrs = run._http_call("GET", "/api/health")
                self.assertEqual(st, 200)
                self.assertEqual(body, {})
            finally:
                run.logf.close()

    def test_preserver_metal_and_refresh_table80_env(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bindir = root / "bin"
            tabdir = root / "tables"
            other_mount = root / "other_mount"
            bindir.mkdir()
            tabdir.mkdir()
            other_mount.mkdir()
            custom_tbl = other_mount / "custom_pre80.bin"
            custom_tbl.write_bytes(b"tbl")
            raw_tbl = tabdir / "pre80.raw"
            raw_tbl.write_bytes(b"\x00" * 24)  # < 2^26 entries -> hits early return after reading PRE80_TABLE

            exe = bindir / "pre80"
            exe.write_text("#!/bin/sh\necho ready\n")
            os.chmod(exe, 0o755)

            seen_env = {}
            def _fake_popen(cmd, **kwargs):
                seen_env.update(kwargs.get("env", {}))
                p = mock.MagicMock()
                p.stdout.readline.return_value = "ready\n"
                p.stdin = io.StringIO()
                p.stderr = io.StringIO()
                return p

            with mock.patch.object(daily, "BIN", bindir), \
                    mock.patch.object(daily, "SSD_TABLES", tabdir), \
                    mock.patch.object(daily, "LOGS", root / "logs"), \
                    mock.patch.dict(os.environ, {
                        "PRE80_METAL": "/custom/pre80.metal",
                        "PRE80_TABLE": str(custom_tbl),
                    }), \
                    mock.patch.object(daily.subprocess, "Popen", side_effect=_fake_popen):
                srv = daily.PreServer("ecdlp-80")
                srv.close()

            self.assertEqual(seen_env.get("PRE80_METAL"), "/custom/pre80.metal")

            # Verify refresh_table80 skips when PRE80_TABLE is newer than pre80.raw (even if tables/pre80.bin doesn't exist)
            now = time.time()
            os.utime(raw_tbl, (now - 10, now - 10))
            os.utime(custom_tbl, (now, now))
            with mock.patch.object(daily, "SSD_TABLES", tabdir), \
                    mock.patch.dict(os.environ, {"PRE80_TABLE": str(custom_tbl)}):
                daily.refresh_table80(["ecdlp-80"], 1000.0)

            # Verify refresh_table80 stages .tmp in tbl.parent (avoiding EXDEV across mounts)
            with open(raw_tbl, "wb") as rf:
                rf.truncate((1 << 26) * 24)
            os.utime(raw_tbl, (now + 10, now + 10))
            custom_tbl.unlink()
            seen_cmds = []

            def _fake_finalize(cmd, capture_output=True, text=True, timeout=None):
                seen_cmds.append(cmd)
                tmp_out = Path(cmd[3])
                tmp_out.write_bytes(b"finalized-pre80")
                Path(str(tmp_out) + ".sidecar").write_bytes(b"sidecar")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="ok")

            with mock.patch.object(daily, "SSD_TABLES", tabdir), \
                    mock.patch.object(daily, "BIN", bindir), \
                    mock.patch.dict(os.environ, {"PRE80_TABLE": str(custom_tbl)}), \
                    mock.patch.object(daily.subprocess, "run", side_effect=_fake_finalize):
                daily.refresh_table80(["ecdlp-80"], 1000.0)

            self.assertEqual(len(seen_cmds), 1)
            staged = Path(seen_cmds[0][3])
            self.assertEqual(staged.parent, custom_tbl.parent)
            self.assertEqual(staged.name, "custom_pre80.bin.tmp")
            self.assertEqual(custom_tbl.read_bytes(), b"finalized-pre80")
            self.assertEqual(Path(str(custom_tbl) + ".sidecar").read_bytes(), b"sidecar")


if __name__ == "__main__":
    unittest.main()
