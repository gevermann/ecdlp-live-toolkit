"""Low-latency midnight path for the ecdlp.live daily runner.

The score is solveMs = server stamp - beacon time, so the race is latency. This module
holds the three things that have to be fast and must be set up BEFORE 00:00:00 UTC:

  Warm    one persistent keep-alive HTTPS connection (TLS handshake done in advance)
  Beacon  one shared drand fetch that races every relay in parallel, parks an early
          blocking GET and tight-polls, and sanity-checks the round number and
          randomness == sha256(signature). HTTP relays are trusted over TLS; only the
          optional drand_pubsub racer verifies the BLS signature itself.
  Prep    the per-curve ECDSA pieces that do NOT depend on d (z, nonce k, r, k^-1) and
          a warm connection to ecdlp.live, so signing after the solve is one multiply

Nothing here submits anything; daily.py drives it. `rehearse()` exercises the whole
beacon path against an ordinary 3-second round (there are 28,800 a day) and prints a
timeline, so the midnight path can be calibrated without waiting for midnight.
"""
import hashlib, http.client, json, os, secrets, socket, ssl, subprocess, threading, time
from pathlib import Path

import derive_q

CTX = ssl.create_default_context()          # built once (CA load + ctx setup), reused by every Warm
_UA = "ecdlp-live-toolkit/0.1"


class _FastHTTPS(http.client.HTTPSConnection):
    """HTTPSConnection with TCP_NODELAY=1 and single-buffer header+body send (1 TLS record,
    1 TCP packet — eliminates Nagle + 40ms Linux delayed ACK on split header/body POSTs)."""
    def connect(self):
        super().connect()
        if self.sock:
            try: self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError: pass

    def _send_output(self, message_body=None, encode_chunked=False):
        if isinstance(message_body, (bytes, bytearray, memoryview)) and not encode_chunked:
            self._buffer.extend((b"", b""))
            msg = b"\r\n".join(self._buffer)
            del self._buffer[:]
            self.send(msg + bytes(message_body))
            return
        super()._send_output(message_body, encode_chunked=encode_chunked)


class Warm:
    """One persistent HTTPS connection; reconnects on a dropped socket."""
    def __init__(self, host, timeout=8):
        self.host, self.timeout, self.c = host, timeout, None

    def open(self):
        if self.c:
            try: self.c.close()
            except Exception: pass
        self.c = _FastHTTPS(self.host, timeout=self.timeout, context=CTX)
        self.c.connect()                     # TCP + TLS happen here, not on first request
        return self

    def call(self, method, path, body=None, headers=None):
        h = {"User-Agent": _UA, "Content-Type": "application/json"}
        if headers: h.update(headers)
        for attempt in (0, 1):               # one transparent reconnect on a stale socket
            try:
                if self.c is None: self.open()
                self.c.request(method, path, body=body, headers=h)
                r = self.c.getresponse()
                return r.status, r.read(), r.headers
            except (OSError, http.client.HTTPException):
                try: self.c.close()           # close before dropping it, or the TLS socket/fd leaks
                except Exception: pass
                self.c = None
                if attempt: raise

    def close(self):
        if self.c:
            try: self.c.close()
            except Exception: pass
            self.c = None


class Beacon:
    """Race every relay for one drand round. Call arm() at ~T-20s; wait on .ev."""
    # (host, supports_park): park = a GET for a not-yet-published round blocks until it emits.
    RELAYS = [("drand.cloudflare.com", False), ("api2.drand.sh", True),
              ("api.drand.sh", False), ("api3.drand.sh", False)]

    def __init__(self, rnd, t0):
        self.round, self.t0 = rnd, t0
        self.path = "/%s/public/%d" % (derive_q.CHAIN, rnd)
        self.sig = None; self.src = None
        self.ev = threading.Event(); self.lk = threading.Lock()
        self.trace = []                      # (host, role, t_send_ms, t_recv_ms, status, round_ok, cache)

    def arm(self, offsets=(0.135, 0.140, 0.145, 0.150), park_offsets=(0.02, 0.07, 0.12), poll_from=0.0, period=0.020):
        """Hedged acquisition. Parking relays (api2.drand.sh) fire early holds at +20/70/120ms;
        non-parking relays (drand.cloudflare.com, api.drand.sh, api3.drand.sh) fire 4 tight
        5ms-staggered sockets starting at +135ms with 20ms re-poll to cover the +150..220ms
        publication window with minimal pre-pub 404 waste."""
        self.nthreads = 0
        for i, (host, can_park) in enumerate(self.RELAYS):
            offs = park_offsets if can_park else offsets
            for j, off in enumerate(offs):
                first = off + i * 0.002        # tiny per-relay skew so sockets don't fire in lockstep
                threading.Thread(target=self._run, args=(host, "hold%d" % j, first, poll_from, period),
                                 daemon=True).start()
                self.nthreads += 1
        # Optional libp2p GossipSub racer (drand.love pubsub) — runs in parallel with HTTP relays
        # when bin/drand_pubsub is present, taking min(PubSub, HTTP) with zero regression risk.
        ps_bin = Path(__file__).resolve().parent / "bin" / "drand_pubsub"
        if ps_bin.is_file() and os.access(ps_bin, os.X_OK):
            threading.Thread(target=self._run_pubsub, args=(str(ps_bin),), daemon=True).start()
            self.nthreads += 1

    def _accept(self, host, role, data, hd, t_recv):
        # Total: any malformed field returns False, never raises (a raise here would kill the
        # relay thread, since _run calls this outside its try). Accept a response that omits
        # "randomness" (quicknet relays may) and check it when present. NOTE: this is a
        # consistency check, not authentication -- anyone can pick a sig and its sha256. HTTP
        # relays are trusted via TLS; the drand_pubsub racer does real BLS verification.
        try:
            d = json.loads(data)
            if not isinstance(d, dict): return False
            sig = d.get("signature", "")
            if not (isinstance(sig, str) and len(sig) == 96): return False
            if int(d.get("round", -1)) != self.round: return False
            want = hashlib.sha256(bytes.fromhex(sig)).hexdigest()
            rand = d.get("randomness")
            if rand and str(rand).lower() != want: return False
        except Exception:
            return False
        with self.lk:
            if not self.sig:
                self.sig, self.src = sig, (host, role, t_recv - self.t0)
        self.ev.set()
        return True

    def _rewarm(self, w, host):
        """Keep an idle socket hot WITHOUT tearing it down: w.call reconnects only if the server
        dropped it, so a healthy keep-alive is preserved (w.open() would force a cold handshake)."""
        try:
            w.call("GET", "/%s/info" % derive_q.CHAIN); return True
        except Exception as e:
            self.trace.append((host, "rewarm", "fail", repr(e)[:50])); return False

    def _run(self, host, role, first, poll_from, period):
        w = Warm(host)
        try:
            w.open(); w.call("GET", "/%s/info" % derive_q.CHAIN)   # warm ~T-20s
        except Exception as e:
            self.trace.append((host, role, "connect-fail", repr(e)[:50]))
        # re-warm ~2s before the drop (keep-alive ping, no teardown) so park_at=-1 has headroom
        if self.ev.wait(max(0.0, self.t0 - 2.0 - time.time())): return
        if self.t0 - time.time() > 0.3: self._rewarm(w, host)
        nxt = self.t0 + first
        while not self.ev.is_set():
            if self.ev.wait(max(0.0, nxt - time.time())): return
            ts = time.time()
            try:
                st, data, hd = w.call("GET", self.path)
            except Exception as e:
                self.trace.append((host, role, round((ts - self.t0) * 1e3), "err", repr(e)[:40]))
                nxt = time.time() + 0.02; continue
            te = time.time()
            ok = (st == 200) and self._accept(host, role, data, hd, te)
            self.trace.append((host, role, round((ts - self.t0) * 1e3), round((te - self.t0) * 1e3),
                               st, ok, hd.get("cf-cache-status") if hd else None))
            if ok: return
            # 404/425 = round not out yet (or a CDN-cached miss): poll again on the same socket
            nxt = max(te + 0.004, ts + period, self.t0 + poll_from)
        return

    def _run_pubsub(self, bin_path):
        """Subscribe to drand quicknet GossipSub via bin/drand_pubsub and race HTTP relays.
        bin/drand_pubsub cryptographically verifies the BLS12-381 quicknet signature before emitting."""
        ttl = max(30, int(self.t0 - time.time()) + 35)
        proc = None
        proc_lk = threading.Lock()
        try:
            proc = subprocess.Popen(
                [bin_path, "-round", str(self.round), "-timeout", "%ds" % ttl],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            )
            # Reap subprocess promptly once HTTP or PubSub wins the race
            def _reap():
                self.ev.wait(timeout=ttl)
                with proc_lk:
                    try:
                        if proc.poll() is None:
                            proc.terminate()
                    except Exception:
                        pass
            threading.Thread(target=_reap, daemon=True).start()
            for raw in proc.stdout:
                te = time.time()
                if self.ev.is_set():
                    break
                ok = self._accept("drand.pubsub", "gossipsub", raw, None, te)
                self.trace.append(("drand.pubsub", "gossipsub", 0, round((te - self.t0) * 1e3),
                                   200 if ok else 0, ok, None))
                if ok:
                    break
        except Exception as e:
            self.trace.append(("drand.pubsub", "gossipsub", 0, "err", repr(e)[:40]))
        finally:
            if proc is not None:
                with proc_lk:
                    try:
                        if proc.poll() is None:
                            proc.terminate()
                    except Exception:
                        pass
                try:
                    proc.wait(timeout=1)
                except Exception:
                    with proc_lk:
                        try: proc.kill()
                        except Exception: pass
                    try: proc.wait(timeout=1)
                    except Exception: pass
                try:
                    if proc.stdout:
                        proc.stdout.close()
                except Exception:
                    pass


class Prep:
    """Per-curve work that does not depend on d, done before midnight."""
    def __init__(self, curve, cid, rnd, handle):
        self.C, self.cid, self.round, self.handle = curve, cid, rnd, handle
        n = curve.n
        self.msg = ("ecdlp.live|v1|%s|%d|%s" % (cid, rnd, handle)).encode()
        self.z = (int.from_bytes(hashlib.sha256(self.msg).digest(), "big") >> (256 - n.bit_length())) % n
        while True:                          # one single-use nonce; it only ever signs this one message
            k = secrets.randbelow(n - 1) + 1
            self.r = curve.mul(k, curve.G)[0] % n
            if self.r:
                self.kinv = pow(k, -1, n); break
        # One warm connection, opened before T0 so the submit never pays a TLS handshake.
        self.conn = Warm("ecdlp.live")

    def open(self):
        try: self.conn.open()
        except Exception: pass
        return self

    def sign(self, d):
        n, nb = self.C.n, self.C.nb
        s = self.kinv * (self.z + self.r * d) % n
        if s == 0:                           # astronomically unlikely; fall back to a fresh signature
            return self.C.sign(d, self.msg)
        if s > n // 2: s = n - s
        return self.r.to_bytes(nb, "big").hex() + s.to_bytes(nb, "big").hex()


def rehearse(curves, seconds_ahead=25, handle="rehearsal"):
    """Dry calibration against an ordinary near-future round: time beacon acquisition and
    Q derivation, and measure a warm RTT to ecdlp.live. Submits nothing."""
    from ecdlp import Curve
    now = time.time()
    t0 = (int((now - derive_q.GENESIS) // derive_q.PERIOD) + 1) * derive_q.PERIOD + derive_q.GENESIS
    while t0 - now < seconds_ahead:          # pick a round at least `seconds_ahead` out
        t0 += derive_q.PERIOD
    rnd = round((t0 - derive_q.GENESIS) / derive_q.PERIOD) + 1
    print("rehearsal: round %d drops at T0 = now + %.1fs" % (rnd, t0 - now), flush=True)

    from ecdlp import CURVES as ECDLP_CURVES
    preps = {c: Prep(Curve(c), c, rnd, handle) for c in curves if c in derive_q.CURVES and c in ECDLP_CURVES}
    if not preps:
        print("FAIL: no valid curves to rehearse")
        return
    for p in preps.values():
        try: p.conn.open()
        except Exception as e: print("  warm-conn %s: %r" % (p.cid, e))

    b = Beacon(rnd, t0); b.arm()
    time.sleep(max(0, t0 - 2 - time.time()))
    for c, p in preps.items():               # keep-alive ping at T-2s -- ORIGIN route, to warm the Worker
        try:
            st, _, _ = p.conn.call("GET", "/api/curve/%s" % c)
            if st != 200: print("  %s keep-alive HTTP %s" % (c, st))
        except Exception as e:
            print("  %s keep-alive failed: %r" % (c, e))

    if not b.ev.wait(timeout=max(0, t0 + 30 - time.time())):
        print("FAIL: no beacon within 30s of T0")
        for t in b.trace[-12:]: print("   ", t)
        return
    host, role, got = b.src
    print("beacon: +%.0f ms via %s (%s)" % (got * 1e3, host, role), flush=True)

    t = time.time(); qs = {}
    for c, p in preps.items():
        qs[c] = derive_q.derive_q(c, rnd, b.sig, check=False)
    print("derive all %d Qs: %.2f ms" % (len(qs), (time.time() - t) * 1e3))

    # signatures are d-independent; measure the sign path with a dummy d
    t = time.time()
    for c, p in preps.items(): p.sign(12345)
    print("sign all: %.2f ms" % ((time.time() - t) * 1e3))

    c0 = next(iter(preps))
    t = time.time(); preps[c0].conn.call("GET", "/cdn-cgi/trace"); edge_rtt = (time.time() - t) * 1e3
    # Honest RTT: /cdn-cgi/trace is answered by the Cloudflare EDGE and never reaches the
    # ecdlp.live origin, where the real POST /api/submissions is verified and stamped. Hit an
    # origin API route to measure the leg the submit actually pays.
    t = time.time(); preps[c0].conn.call("GET", "/api/curve/%s" % c0); origin_rtt = (time.time() - t) * 1e3
    print("warm RTT: edge(/cdn-cgi/trace) %.1f ms | origin(/api/curve) %.1f ms" % (edge_rtt, origin_rtt))

    time.sleep(0.5)                              # let late relay threads record their final trace line
    print("\n%d relay threads; beacon trace (host, role, sent+ms, recv+ms, status, round_ok, cf-cache):" % getattr(b, "nthreads", 0))
    for tr in sorted(b.trace, key=lambda x: x[3] if len(x) > 3 and isinstance(x[3], int) else 0):
        print("   ", tr)
    floor = got * 1e3 + origin_rtt + 1
    print("\nestimated small-curve floor tonight ~ %.0f ms + compute (beacon %.0f + origin RTT %.0f)"
          % (floor, got * 1e3, origin_rtt))
    print("NOTE: still omits the server verify+stamp term; compare to real solveMs in runs/<date>/timing.jsonl")


if __name__ == "__main__":
    import sys
    cs = sys.argv[1].split(",") if len(sys.argv) > 1 else ["ecdlp-36", "ss-36", "ecdlp-52", "ss-52", "ss-68", "ecdlp-64"]
    rehearse(cs, int(sys.argv[2]) if len(sys.argv) > 2 else 25)
