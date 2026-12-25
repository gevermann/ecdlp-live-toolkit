#!/usr/bin/env python3
"""Standalone drand relay offset sweep — a diagnostic, not part of the hot path.

For each relay, open its own socket and fire ONE GET for the next round at a range of
offsets around T0, recording status, send/recv time and how long the request was held.
This settles which relays block a pre-publication GET until it emits (a "park") versus
404/425/500, and at what offset the first 200 arrives — the data Beacon.arm() wants.
Submits nothing; only talks to drand relays.

  python3 drand_sweep.py [seconds_ahead]
"""
import json, sys, threading, time

import derive_q
from fastpath import Beacon, Warm

OFFSETS = [-1.0, -0.3, -0.05, 0.0, 0.02, 0.07, 0.12]


def main():
    secs = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    now = time.time()
    t0 = (int((now - derive_q.GENESIS) // derive_q.PERIOD) + 1) * derive_q.PERIOD + derive_q.GENESIS
    while t0 - now < secs:
        t0 += derive_q.PERIOD
    rnd = round((t0 - derive_q.GENESIS) / derive_q.PERIOD) + 1
    path = "/%s/public/%d" % (derive_q.CHAIN, rnd)
    relays = [e[0] for e in Beacon.RELAYS if not (len(e) > 2 and e[2])]
    print("sweep round %d, T0 = now + %.1fs, path %s" % (rnd, t0 - now, path), flush=True)

    rows = []
    lk = threading.Lock()

    def probe(host, off):
        w = Warm(host)
        try:
            try:
                w.open(); w.call("GET", "/%s/info" % derive_q.CHAIN)   # warm the socket
            except Exception as e:
                with lk: rows.append([host, off, "connfail", None, None, repr(e)[:40]])
                return
            dt = t0 + off - time.time()
            if dt > 0: time.sleep(dt)
            ts = time.time()
            try:
                st, data, hd = w.call("GET", path)
            except Exception as e:
                with lk: rows.append([host, off, "err", round((ts - t0) * 1e3), None, repr(e)[:40]])
                return
            te = time.time()
            ok = False
            try: ok = (st == 200 and int(json.loads(data).get("round", -1)) == rnd)
            except Exception: pass
            note = "OK" if ok else ((hd.get("cf-cache-status") or "") if hd else "")
            with lk: rows.append([host, off, st, round((ts - t0) * 1e3), round((te - t0) * 1e3), note])
        finally:
            try: w.close()
            except Exception: pass

    ths = []
    for host in relays:
        for off in OFFSETS:
            t = threading.Thread(target=probe, args=(host, off), daemon=True); t.start(); ths.append(t)
    for t in ths:
        t.join(timeout=max(0.0, t0 + 30 - time.time()))

    print("\n%-22s %7s %7s %8s %8s %8s  %s" % ("host", "offset", "status", "sent+ms", "recv+ms", "hold_ms", "note"))
    for host, off, st, sent, recv, note in sorted(rows, key=lambda x: (x[0], x[1])):
        hold = (recv - sent) if (isinstance(sent, int) and isinstance(recv, int)) else ""
        print("%-22s %7.2f %7s %8s %8s %8s  %s" % (host, off, str(st), str(sent), str(recv), str(hold), note))
    got = [(r[0], r[1], r[4]) for r in rows if r[2] == 200 and isinstance(r[4], int)]
    if got:
        b = min(got, key=lambda x: x[2])
        print("\nearliest 200 at recv +%dms via %s (sent at offset %.2f)" % (b[2], b[0], b[1]))
        parks = sorted({r[0] for r in rows if r[2] == 200 and isinstance(r[3], int) and r[3] < 100 and isinstance(r[4], int) and r[4] - r[3] > 80})
        print("relays that HELD a pre-publication GET (park-capable):", parks or "(none)")
    else:
        print("\nno relay returned a valid round within the window")


if __name__ == "__main__":
    main()
