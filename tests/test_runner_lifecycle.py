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
sys.path.insert(0, str(ROOT / "solvers" / "common"))
sys.path.insert(0, str(ROOT / "tools"))

import daily
import derive_q
import ecdlp
import fastpath
import py_nt
import toolkit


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
            ea = c.get("a", c["p"] - 3) % c["p"]
            if cid in derive_q.SHA512_CURVES:
                sc = derive_q.SHA512_CURVES[cid]
                self.assertEqual(
                    (sc["p"], sc["a"], sc["b"], sc["n"], (sc["gx"], sc["gy"])),
                    (c["p"], ea, c["b"], c["n"], c["G"]),
                )
            else:
                self.assertIn(cid, derive_q.CURVES)
                p, a, b, n, _h, gx, gy, _mp, _L, _zs = derive_q.CURVES[cid]
                self.assertEqual((p, a, b, n, (gx, gy)), (c["p"], ea, c["b"], c["n"], c["G"]))
        for cid, c in ecdlp.CHAR3_CURVES.items():
            self.assertIn(cid, derive_q.CHAR3_CURVES)
            dc = derive_q.CHAR3_CURVES[cid]
            self.assertEqual(
                (dc["m"], dc["k"], dc["c1"], dc["c0"], dc["b"], dc["q"], dc["n"], dc["h"], (dc["gx"], dc["gy"])),
                (c["m"], c["k"], c["c1"], c["c0"], c["b"], c["q"], c["n"], c["h"], c["G"]),
            )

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

        # Reject non-int round (bool/float/str) and empty/bad randomness when key is present.
        for bad_payload in (
            {"round": True, "randomness": rnd_hex, "signature": sig},
            {"round": 34685812.0, "randomness": rnd_hex, "signature": sig},
            {"round": "34685812", "randomness": rnd_hex, "signature": sig},
            {"round": 34685812, "randomness": "", "signature": sig},
            {"round": 34685812, "randomness": 123, "signature": sig},
        ):
            with mock.patch.object(
                derive_q.urllib.request, "urlopen", return_value=_Resp(bad_payload)
            ):
                with self.assertRaises(RuntimeError):
                    derive_q.fetch_drand(34685812)

    def test_derive_q_batch_matches_single(self):
        sig = "9578fad75fbdda4a24278a995939f237fb3bdd0698554f55685b930c7623fff17ef7c2831351d0dc13a5e592f7f5ff8b"
        rnd = 34685812
        qs = derive_q.derive_all_curves(rnd, sig, check=True)
        self.assertEqual(set(qs.keys()), set(derive_q.ALL_CURVES))
        self.assertEqual(len(qs), 34)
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


class TestPyNtAndExpandedCurves(unittest.TestCase):
    def test_py_nt_primitives(self):
        # is_prime_mr
        for p in (2, 3, 5, 17, 65537, 2**36 - 5, 0x800edc33324abaad30caa07b):
            self.assertTrue(py_nt.is_prime_mr(p), p)
        for comp in (-7, 0, 1, 4, 9, 561, 1105, 1729, 341550071728321):  # Carmichael + strong pseudoprimes
            self.assertFalse(py_nt.is_prime_mr(comp), comp)

        # tonelli_shanks: p % 4 == 3 and p % 4 == 1
        for p in (17, 41, 0xb551a9c27acd335b8b8e94ab0bb5d9923dd44d82589c4f):
            r = py_nt.tonelli_shanks(9, p)
            self.assertEqual((r * r) % p, 9 % p)
        self.assertEqual(py_nt.tonelli_shanks(0, 17), 0)
        self.assertEqual(py_nt.tonelli_shanks(3, 17), 0)  # 3 is NQR mod 17
        with self.assertRaises(ValueError):
            py_nt.tonelli_shanks(3, 17, raise_on_nonresidue=True)

        # poly_mul_mod & poly_pow_mod over F_17[x]/(x^3 + 2x + 1)
        p = 17
        mod = [1, 2, 0, 1]
        self.assertEqual(py_nt.poly_mul_mod([2, 3], [4, 5], mod, p), [8, 5, 15])
        # x^(17^3) == x mod irreducible (x^3 + 2x + 1) over F_17
        self.assertEqual(py_nt.poly_pow_mod([0, 1], p**3, mod, p), [0, 1])

        # gauss_reduce_2d preserves lattice det and produces shortest vector
        s1, s2 = py_nt.gauss_reduce_2d((1000003, 0), (654321, 1))
        self.assertEqual(abs(s1[0] * s2[1] - s1[1] * s2[0]), 1000003)
        self.assertLessEqual(s1[0]**2 + s1[1]**2, s2[0]**2 + s2[1]**2)

        # int_lll (4D) reduces norm, preserves exact determinant, and satisfies Lovasz (delta=3/4)
        from fractions import Fraction

        def _det(mat):
            m = [[Fraction(x) for x in row] for row in mat]
            n_m = len(m)
            sgn = 1
            for i in range(n_m):
                piv = next((r for r in range(i, n_m) if m[r][i] != 0), None)
                if piv is None:
                    return Fraction(0)
                if piv != i:
                    m[i], m[piv] = m[piv], m[i]
                    sgn = -sgn
                pv = m[i][i]
                for r in range(i + 1, n_m):
                    fac = m[r][i] / pv
                    for c_i in range(i, n_m):
                        m[r][c_i] -= fac * m[i][c_i]
            prod = Fraction(sgn)
            for i in range(n_m):
                prod *= m[i][i]
            return prod

        basis = [
            [1000000007, 0, 0, 0],
            [123456789, 1, 0, 0],
            [987654321, 0, 1, 0],
            [555555555, 0, 0, 1],
        ]
        red = py_nt.int_lll(basis)
        self.assertEqual(len(red), 4)
        self.assertEqual(abs(_det(red)), abs(_det(basis)))
        self.assertLess(sum(x * x for x in red[0]), sum(x * x for x in basis[0]))
        self.assertLess(sum(x * x for x in red[0]), 10**9)
        ortho = []
        norms = []
        for i, row in enumerate(red):
            vi = [Fraction(x) for x in row]
            for j in range(i):
                mu = sum(Fraction(row[t]) * ortho[j][t] for t in range(4)) / norms[j]
                self.assertLessEqual(abs(mu), Fraction(1, 2))
                vi = [vi[t] - mu * ortho[j][t] for t in range(4)]
            ortho.append(vi)
            norms.append(sum(x * x for x in vi))
        for k in range(1, 4):
            mu_k = sum(Fraction(red[k][t]) * ortho[k - 1][t] for t in range(4)) / norms[k - 1]
            self.assertGreaterEqual(norms[k], (Fraction(3, 4) - mu_k * mu_k) * norms[k - 1])

        # ec_add & ec_mul
        C = ecdlp.Curve("bn-96")
        self.assertIsNone(py_nt.ec_mul(0, C.G, C.a, C.p))
        self.assertEqual(py_nt.ec_mul(-1, C.G, C.a, C.p), (C.G[0], (-C.G[1]) % C.p))
        self.assertEqual(
            py_nt.ec_add(py_nt.ec_mul(3, C.G, C.a, C.p), py_nt.ec_mul(5, C.G, C.a, C.p), C.a, C.p),
            py_nt.ec_mul(8, C.G, C.a, C.p),
        )
        self.assertIsNone(py_nt.ec_mul(C.n, C.G, C.a, C.p))

        # expand_message_xmd SHA-256, SHA-512, oversize DST, and hash_to_field
        out256 = py_nt.expand_message_xmd(b"abc", b"DST", 96, hash_name="SHA-256")
        out512 = py_nt.expand_message_xmd(b"abc", b"DST", 192, hash_name="SHA-512")
        self.assertEqual(len(out256), 96)
        self.assertEqual(len(out512), 192)
        long_dst = b"X" * 300
        self.assertEqual(
            py_nt.expand_message_xmd(b"abc", long_dst, 48),
            py_nt.expand_message_xmd(b"abc", hashlib.sha256(b"H2C-OVERSIZE-DST-" + long_dst).digest(), 48),
        )
        u = py_nt.hash_to_field(b"abc", 2, C.p, 28, b"DST")
        self.assertEqual(len(u), 2)
        self.assertTrue(all(0 <= v < C.p for v in u))

    def test_expanded_derive_q_and_ecdlp_vectors_round_35319412(self):
        # Archived live ecdlp.live round 35319412 (2027-01-01) publicKey vectors
        rnd = 35319412
        sig = "b0ad77c7dfd6a8babba6f73e63a96bfa15d83248e8bd0391c31d0c0b507a63a4dcdf8149cbe182547bcb747a407bcc29"
        expected = {
            "ecdlp-96": (0xf1b0cc89ec97e89683a5540b, 0xad21aefb1ae5494e6fbc4f03),
            "bn-96": (0x3818855214b8412b3c9ad252, 0x5aaf52d88d959816bab78917),
            "eccp-109": (0x0256c2dd9c30ff482b8ee9465488, 0x141f88bd68993995cb5d36ff9d6c),
            "secp112r1": (0x9cd3073a6d3f86b5a9d08df92424, 0x99515cac4a5b87b2ff8f1db65444),
            "curve125": (0x10a7f58fe04c26cffaa90fcd031ee577, 0x011ca9ca10b8bc8d21b82c012be22989),
            "secp144k1": (0xf4d13a9d2945136e9f0d6b5a0591983df765, 0xb3de0bfcef67dc97ac0318b383c152a3ae0a),
            "p160": (0x4a05adf0d1b4b99644fbc4b998e4e078bd6217d1, 0x327ef0edf8a2228b2166d6e5c5d98ea4a9046bbc),
            "p192": (0x3d52f3d3d2d7457b4c4879d30052e5bd0108a5d02020e063, 0x4035a3986093e8714e1a31c74b3a4fce6f7ab7ff8ff23d99),
            "bn-160": (0xf132224c0a7584ae1f72c78c95556c1c3623c56c, 0xafb56a539abdf19112071dbfe3e08c4b61a10675),
            "ss-192": (0x397a092f1fb1a050f22aa5d7dbe0ac35c9518572493857ff, 0x1900f4a62a9adac28656bbc1b680bf49de2fa3981c8720a3),
            "ss-320": (0x4cf3688e765db9461a586441e813007a5d34a97f724f5ad3fc921c9d2c791f10db23db3b04bdb51b,
                       0xcfc595bef42fb699c95320f0b6d11b49db3af834b92052b4d6f514c53707f31b0f7e9d727d50cf65),
            "ss-384": (0xa83213523c16c7d90c71637aaa8813f9ac3b760bb763c714d45f01da1aa36aba07b1e1a30c73596381b0a1e0e85d9ed5,
                       0x2fe51abe9100ccc4a69c414c0dc0174a1692fbf613d11c9f109eb713b7d4a87ed4276baa2d763183537ee0abacb8d4be),
            "ss-512": (0x693b08d426af04165828eb51fc39e7001963b9404d1148bc60d245dab6e587cbdf9bfdf62924a005c5e930ea2aff480057ef0f1238b8188d752333f82a59b2fb,
                       0x078e01d40b2bd726a00e0b9ee7d19f9410bba1e3abf3b697c712b6a36272e4aea9049006a3f62c590be01ecefd01d470f4a823eb434080d010a5062a4af917ba),
            "ss-512-trapdoor": (0x6fbbbe95a25942c0ae6e6fb535f47296a6dc43e5865c66cd396f0a2ae0faa7ddbad2cdb72edc224be91260b7fd60334324263c4bfc83672c52e3df58dd81782b,
                                0x4073101da142a37e6dc5a2ec62c694eb7adb51f0b702cd9d32c1d60581030fc71695a2edd051f0666d2a9bda02418148d9ce1ed7f4ad9e53123471a17922e32a),
            "char3-97": (0x02c1307d707fa717eeed71e48ff33c30a461f09d, 0x021aac7578c99abc3fabb52dd576b74514fde467),
            "char3-163": (0x000fdf4b8ffc86b5c5a15d4d91d6243f59186be5ed1747d851ef00ae831bc442c9,
                          0x03098d665e707946303c040a33265d1af24586dc1fb2dd348bfc60ad65e7178b94),
            "mnt4-298": (0x0187399cb464a4fe71d23d322454f64f4a6039fc729bb419a19aee12c17e187b8bea2805b624,
                         0x0322c5b05fcebfa4e91a259bfa71360ca4fd1fdbc2af0661d7d232f0ac2ebd34283844af25a0),
            "mnt6-159": (0x2d61c76cace781c20037506f20e6b0faad40e08e, 0x552f803acd5e74e87ec37a58c31b2706c836cb73),
            "cp3-240": (0x802ff5bdb9f913d5ea4160bbb59302eed68a24f11788c57381967f2823f8,
                        0x49c53991724a35941b4e8c52b19521c54233dd447350a32334dee0340865),
            "bls12-184": (0x9bfa5d044e0ab8969c6a34900041ffcfcdeecacf4ba9e1,
                          0xa6422046c58a0fc56c209916ca3e7a027feff581499e2c),
            "bls12-256": (0x82496ebdde5658efb0483b67bf2fbf05ea8899fe68c717561f69ee2b92ba07c3,
                          0xb2037381a34743260924654793693081d8f79c340f9a11c8750a2dceba76ea2c),
            "bn-128": (0x552b2b50d9fa1b5dc66eac270ed132a7, 0x5104cd95ae1fb510c7c4f063899403c9),
        }
        for cid, exp in expected.items():
            got = derive_q.derive_q(cid, rnd, sig, check=True)
            self.assertEqual(got, exp, cid)
            C = ecdlp.Curve(cid)
            self.assertTrue(C.on_curve(got), cid)
            self.assertTrue(C.on_curve(None), cid)
            d_test = 0x1234567 % C.n or 1
            Q_test = C.mul(d_test, C.G)
            msg = f"ecdlp.live|v1|{cid}|{rnd}|test_user".encode()
            sig_hex = C.sign(d_test, msg)
            self.assertTrue(C.verify(Q_test, msg, sig_hex), cid)
            # Also verify fastpath.Prep handles n > 256 bits (ss-320, ss-512, char3-163)
            prep = fastpath.Prep(C, cid, rnd, "test_user")
            self.assertTrue(C.verify(Q_test, msg, prep.sign(d_test)), cid)

        # Verify clean separation of families in derive_q
        self.assertNotIn("ss-512", derive_q.CURVES)
        self.assertNotIn("char3-97", derive_q.CURVES)
        self.assertIn("ss-512", derive_q.SHA512_CURVES)
        self.assertIn("char3-97", derive_q.CHAR3_CURVES)
        self.assertEqual(len(derive_q.ALL_CURVES), 34)

    def test_ss512_sha512_ecdsa_sign_verify_and_prep(self):
        rnd = 35319412
        handle = "lifecycle_test"
        for cid in ("ss-512", "ss-512-trapdoor"):
            C = ecdlp.Curve(cid)
            self.assertEqual(C.sig_hash, "sha512")
            d = 11
            Q = C.mul(d, C.G)
            msg = f"ecdlp.live|v1|{cid}|{rnd}|{handle}".encode()
            sig_c = C.sign(d, msg)
            sig_p = fastpath.Prep(C, cid, rnd, handle).sign(d)

            z512 = (int.from_bytes(hashlib.sha512(msg).digest(), "big") >> max(0, 512 - C.n.bit_length())) % C.n
            for sig_hex in (sig_c, sig_p):
                raw = bytes.fromhex(sig_hex)
                self.assertEqual(len(raw), 2 * C.nb)
                r = int.from_bytes(raw[:C.nb], "big")
                s = int.from_bytes(raw[C.nb:], "big")
                self.assertTrue(1 <= r < C.n and 1 <= s <= C.n // 2)
                w = pow(s, -1, C.n)
                X = C.add(C.mul((z512 * w) % C.n, C.G), C.mul((r * w) % C.n, Q))
                self.assertIsNotNone(X)
                self.assertEqual(X[0] % C.n, r)
                self.assertTrue(C.verify(Q, msg, sig_hex))

            # SHA-256 signature must be rejected on ECDSA-SHA512 curves
            z256 = (int.from_bytes(hashlib.sha256(msg).digest(), "big") >> max(0, 256 - C.n.bit_length())) % C.n
            k = 17
            r256 = C.mul(k, C.G)[0] % C.n
            s256 = (pow(k, -1, C.n) * (z256 + r256 * d)) % C.n
            if s256 > C.n // 2:
                s256 = C.n - s256
            sig_256 = r256.to_bytes(C.nb, "big").hex() + s256.to_bytes(C.nb, "big").hex()
            self.assertFalse(C.verify(Q, msg, sig_256))


class TestDailyProtocolsAndToolkit(unittest.TestCase):
    def test_parse_solve_response_contracts(self):
        self.assertEqual(daily._parse_solve_response("123456789", 10), 123456789)
        self.assertEqual(daily._parse_solve_response("deadbeef", 16), 0xDEADBEEF)
        self.assertEqual(daily._parse_solve_response("0xdeadbeef", 10), 0xDEADBEEF)
        self.assertEqual(daily._parse_solve_response("SOLVED 0x1a2b3c 0.412s", 16), 0x1A2B3C)
        with self.assertRaises(RuntimeError):
            daily._parse_solve_response("ERROR bad coords", 16)
        with self.assertRaises(RuntimeError):
            daily._parse_solve_response("error", 16)
        with self.assertRaises(EOFError):
            daily._parse_solve_response("", 16)

        srv = daily.PreServer.__new__(daily.PreServer)
        srv.ready_prefix = ("ready", "[SERVE] ready")
        srv.allow_preamble = True
        self.assertTrue(srv._is_ready_line("ready"))
        self.assertTrue(srv._is_ready_line("[SERVE] ready (char3-97)"))
        self.assertFalse(srv._is_ready_line("ready check failed"))
        srv.ready_prefix = "ready"
        self.assertTrue(srv._is_ready_line("ready"))
        self.assertFalse(srv._is_ready_line("ready check failed"))

        # Malformed --curve-cmd quote and unwired curve fail before lock acquisition.
        with mock.patch.object(sys, "argv", ["daily.py", "--curves", "ecdlp-36", "--curve-cmd", "ecdlp-36='unterminated"]):
            with self.assertRaises(SystemExit):
                daily.main()
        with mock.patch.object(sys, "argv", ["daily.py", "--curves", "eccp-109"]):
            with self.assertRaises(SystemExit):
                daily.main()

    def test_preserver_generic_curve_cmd_and_builtin_protocols(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            logs_dir = root / "logs"
            bin_dir = root / "bin"
            tbl_dir = root / "tables"
            logs_dir.mkdir()
            bin_dir.mkdir()
            tbl_dir.mkdir()

            # 1. Mock char3-97 server: [INFO] preamble + [SERVE] ready + SOLVED 0x<hex>
            char3_exe = bin_dir / "solve_char3_97"
            char3_exe.write_text(
                "#!/usr/bin/env python3\n"
                "import sys\n"
                "print('[INFO] Loaded factor-base table (10 orbits)', flush=True)\n"
                "print('[SERVE] ready (char3-97, protocol: ...)', flush=True)\n"
                "line = sys.stdin.readline().strip().split()\n"
                "assert not line[0].startswith('0x'), line\n"
                "print('SOLVED 0x1234abcd 0.050s', flush=True)\n"
            )
            os.chmod(char3_exe, 0o755)
            fb_file = tbl_dir / "fb_char3_97.bin"
            fb_file.write_bytes(b"fb")

            # 2. Mock ss-128 server: expects 0x-prefixed stdin (int(..., 0)) + returns hex
            ss128_srv = root / "mock_ss128.py"
            ss128_srv.write_text(
                "import sys\n"
                "print('ready', flush=True)\n"
                "parts = sys.stdin.readline().strip().split()\n"
                "assert parts[0].startswith('0x') and parts[1].startswith('0x'), parts\n"
                "print(f'{int(parts[0], 0) ^ 0x1:x}', flush=True)\n"
            )

            # 3. Mock pre96 server: ready + bare hex stdin + hex output
            pre96_exe = bin_dir / "pre96"
            pre96_exe.write_text(
                "#!/usr/bin/env python3\n"
                "import sys\n"
                "print('ready', flush=True)\n"
                "parts = sys.stdin.readline().strip().split()\n"
                "assert not parts[0].startswith('0x'), parts\n"
                "print('abcdef0123456789', flush=True)\n"
            )
            os.chmod(pre96_exe, 0o755)
            (tbl_dir / "pre96.bin").write_bytes(b"tbl")

            with mock.patch.object(daily, "BIN", bin_dir), \
                    mock.patch.object(daily, "SSD_TABLES", tbl_dir), \
                    mock.patch.object(daily, "LOGS", logs_dir):
                s_c3 = daily.PreServer("char3-97")
                try:
                    self.assertIsNotNone(s_c3.p)
                    self.assertEqual(s_c3.solve(0xAA, 0xBB), 0x1234ABCD)
                finally:
                    s_c3.close()

                s_96 = daily.PreServer("ecdlp-96")
                try:
                    self.assertIsNotNone(s_96.p)
                    self.assertEqual(s_96.solve(0xAA, 0xBB), 0xABCDEF0123456789)
                finally:
                    s_96.close()

                s_gen = daily.PreServer("ss-128", cmd=f"{sys.executable} {ss128_srv}")
                try:
                    self.assertIsNotNone(s_gen.p)
                    self.assertEqual(s_gen.solve(0x42, 0x99), 0x43)
                finally:
                    s_gen.close()

    def test_toolkit_null_solver_dir_and_nested_lint_docs(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            cat_entries = [
                {
                    "id": "p256",
                    "track": "prime",
                    "bits": 256,
                    "eff_bits": 128,
                    "status": "unbroken",
                    "attack_class": "production-canary",
                    "solver_dir": None,
                    "table_note": "Infeasible",
                    "best_live_at": "-",
                    "build_cmd": None,
                    "bench_cmd": None,
                },
            ]
            for cid in derive_q.ALL_CURVES:
                cat_entries.append({
                    "id": cid,
                    "track": "char3" if cid.startswith("char3-") else "prime",
                    "bits": 36,
                    "eff_bits": 18,
                    "status": "broken",
                    "attack_class": "precomputed-rho",
                    "solver_dir": "solvers/small",
                    "table_note": "4 MB",
                    "best_live_at": "159ms",
                    "build_cmd": "make",
                    "bench_cmd": "make test",
                })
            cat_file = td_p / "curves.json"
            cat_file.write_text(json.dumps({
                "schema_version": 1,
                "snapshot_date": "2027-01-01",
                "curves": cat_entries,
            }), encoding="utf-8")

            with mock.patch.object(toolkit, "CURVES_JSON", cat_file):
                self.assertEqual(toolkit.cmd_verify_curves(mock.MagicMock()), 0)
                self.assertEqual(toolkit.cmd_list(mock.MagicMock(status=None, track=None)), 0)
                self.assertEqual(toolkit.cmd_bench_cmd(mock.MagicMock(curve="p256")), 0)

            # Missing derive_q.ALL_CURVES entries must fail verify-curves
            missing_cat = td_p / "missing_curves.json"
            missing_cat.write_text(json.dumps({
                "schema_version": 1,
                "snapshot_date": "2027-01-01",
                "curves": cat_entries[:-1],
            }), encoding="utf-8")
            with mock.patch.object(toolkit, "CURVES_JSON", missing_cat):
                self.assertEqual(toolkit.cmd_verify_curves(mock.MagicMock()), 1)

            # Bad solver_dir (missing, traversal, broken+null) and bool bits must fail verify-curves
            for override in (
                {"solver_dir": "solvers/does_not_exist"},
                {"solver_dir": "../outside"},
                {"solver_dir": "/tmp"},
                {"status": "broken", "solver_dir": None},
                {"bits": True},
                {"bits": 10, "eff_bits": 18},
            ):
                mutated = [dict(e) for e in cat_entries]
                mutated[1].update(override)
                bad_cat = td_p / "bad_curves.json"
                bad_cat.write_text(json.dumps({
                    "schema_version": 1,
                    "snapshot_date": "2027-01-01",
                    "curves": mutated,
                }), encoding="utf-8")
                with mock.patch.object(toolkit, "CURVES_JSON", bad_cat):
                    self.assertEqual(toolkit.cmd_verify_curves(mock.MagicMock()), 1, override)

            # lint-docs scans nested README.md (skips data/, bin/, private/), strips inline code & titles, rejects root escape
            fake_root = td_p / "repo"
            (fake_root / "docs").mkdir(parents=True)
            (fake_root / "formal").mkdir(parents=True)
            (fake_root / "solvers" / "s1" / "sub").mkdir(parents=True)
            (fake_root / "solvers" / "s1" / "data").mkdir(parents=True)
            (fake_root / "solvers" / "s1" / "bin").mkdir(parents=True)
            (fake_root / "solvers" / "s1" / "private").mkdir(parents=True)
            (fake_root / "README.md").write_text("# Root\n", encoding="utf-8")
            (fake_root / "CONTRIBUTING.md").write_text("# Contrib\n", encoding="utf-8")
            (fake_root / "CREDITS.md").write_text("# Credits\n", encoding="utf-8")
            for skip in ("data", "bin", "private"):
                (fake_root / "solvers" / "s1" / skip / "README.md").write_text("[bad](./missing.md)\n", encoding="utf-8")
            (fake_root / "solvers" / "s1" / "sub" / "README.md").write_text(
                '[ok](../../../README.md "Root")\n'
                '[ok2](<../../../README.md#root> "Title")\n'
                '`[ignored](./missing.md)`\n',
                encoding="utf-8",
            )
            with mock.patch.object(toolkit, "ROOT", fake_root):
                self.assertEqual(toolkit.cmd_lint_docs(mock.MagicMock()), 0)
                (fake_root / "solvers" / "s1" / "sub" / "README.md").write_text("[broken](./missing.md)\n", encoding="utf-8")
                self.assertEqual(toolkit.cmd_lint_docs(mock.MagicMock()), 1)
                (fake_root / "solvers" / "s1" / "sub" / "README.md").write_text("[escape](/etc/hosts)\n", encoding="utf-8")
                self.assertEqual(toolkit.cmd_lint_docs(mock.MagicMock()), 1)


if __name__ == "__main__":
    unittest.main()
