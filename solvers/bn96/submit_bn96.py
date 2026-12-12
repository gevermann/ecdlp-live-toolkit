#!/usr/bin/env python3
"""Self-contained drand-direct fetcher, RFC 9380 SVDW key deriver, verifier, signer,
and autonomous midnight armed-runner for bn-96 on ecdlp.live.

Usage:
  bn96/submit_bn96.py derive <round> <drand_sig_hex>
  bn96/submit_bn96.py fetch  <expected_round> <target_out_file>
  bn96/submit_bn96.py submit <expected_round> <d_hex> [--compute-ms MS] [--meta STR] [--dry-run]
  bn96/submit_bn96.py armed-run <expected_round> <run_dir> [--meta STR] [--max-wait-s 1080]
      (Launch on the GPU host BEFORE midnight; sleeps until T0-0.1s, races drand relays directly,
       derives Q via RFC 9380 SVDW at ~00:00:00.2Z, writes <run_dir>/target.txt, waits for
       dpserver109 to write <run_dir>/dps/solution.txt (or <run_dir>/solution.out), verifies
       d*G==Q, submits to ecdlp.live, then stops the local rho109 / dpserver109 processes.)

Set ECDLP_HANDLE to your ecdlp.live handle before `submit` or `armed-run`.
"""
import argparse, hashlib, json, os, re, secrets, subprocess, sys, threading, time
import urllib.request, urllib.error

P = 0x800edc33324abaad30caa07b
N = 0x800edc33324a059dbcf2a185
GX = 1
GY = 2
NB = 12  # 96-bit curve: 12-byte r, 12-byte s -> 48 hex chars
DST = b"ECDLP.LIVE-V1-with-BN96G1_XMD:SHA-256_SVDW_RO_"
L_BYTES = 28
Z_SVDW = 1
CHAIN = "52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971"
GENESIS = 1692803367
PERIOD = 3
DRAND_RELAYS = [
    "https://drand.cloudflare.com",
    "https://api.drand.sh",
    "https://api2.drand.sh",
    "https://api3.drand.sh",
]
HANDLE = os.environ.get("ECDLP_HANDLE", "").strip()
API = "https://ecdlp.live"
UA = {"User-Agent": "ecdlp-live-toolkit/0.1", "Content-Type": "application/json"}


def ec_add(p1, p2):
    if p1 is None: return p2
    if p2 is None: return p1
    x1, y1 = p1; x2, y2 = p2
    if x1 == x2:
        if (y1 + y2) % P == 0: return None
        lam = (3 * x1 * x1) * pow(2 * y1, -1, P) % P
    else:
        lam = (y2 - y1) * pow(x2 - x1, -1, P) % P
    x3 = (lam * lam - x1 - x2) % P
    y3 = (lam * (x1 - x3) - y1) % P
    return (x3, y3)


def ec_mul(k, pt):
    r = None; b = pt; k %= N
    while k:
        if k & 1: r = ec_add(r, b)
        b = ec_add(b, b)
        k >>= 1
    return r


def compress(pt):
    return f"{2 + (pt[1] & 1):02x}" + pt[0].to_bytes(NB, "big").hex()


def decompress(comp_hex):
    b = bytes.fromhex(comp_hex)
    if len(b) != NB + 1 or b[0] not in (2, 3):
        raise ValueError(f"bad compressed key {comp_hex}")
    x = int.from_bytes(b[1:], "big")
    if x >= P:
        raise ValueError(f"x out of field range: {comp_hex}")
    rhs = (pow(x, 3, P) + 3) % P
    y = pow(rhs, (P + 1) // 4, P)
    if (y * y) % P != rhs:
        raise ValueError(f"point not on bn-96: {comp_hex}")
    if (y & 1) != (b[0] & 1):
        y = P - y
    # BN-96 has cofactor 1, so any canonical on-curve point is in the prime-order subgroup.
    return (x, y)


def _expand_xmd(msg, dst, out_len):
    ell = -(-out_len // 32)
    dst_p = dst + bytes([len(dst)])
    b0 = hashlib.sha256(bytes(64) + msg + out_len.to_bytes(2, "big") + b"\x00" + dst_p).digest()
    b1 = hashlib.sha256(b0 + b"\x01" + dst_p).digest()
    out, prev = b1, b1
    for i in range(2, ell + 1):
        prev = hashlib.sha256(bytes(x ^ y for x, y in zip(b0, prev)) + bytes([i]) + dst_p).digest()
        out += prev
    return out[:out_len]


def _map_svdw_bn96(u):
    g = lambda x: (x * x * x + 3) % P
    inv0 = lambda x: 0 if x % P == 0 else pow(x % P, -1, P)
    is_sq = lambda x: x % P == 0 or pow(x % P, (P - 1) >> 1, P) == 1
    c1 = g(Z_SVDW)
    c2 = (-Z_SVDW * pow(2, -1, P)) % P
    t = (3 * Z_SVDW * Z_SVDW) % P
    c3 = pow((-c1 * t) % P, (P + 1) >> 2, P)
    if c3 & 1: c3 = P - c3
    c4 = (-4 * c1 * pow(t, -1, P)) % P
    tv1i = (u * u % P) * c1 % P
    tv2 = (1 + tv1i) % P
    tv1 = (1 - tv1i) % P
    tv3 = inv0(tv1 * tv2)
    tv4 = u * tv1 % P * tv3 % P * c3 % P
    x1 = (c2 - tv4) % P
    e1 = is_sq(g(x1))
    x2 = (c2 + tv4) % P
    e2 = is_sq(g(x2)) and not e1
    x3 = ((tv2 * tv2 % P * tv3) % P) ** 2 % P * c4 % P
    x3 = (x3 + Z_SVDW) % P
    x = x1 if e1 else x2 if e2 else x3
    y = pow(g(x), (P + 1) >> 2, P)
    if (u & 1) != (y & 1): y = P - y
    return (x, y)


def derive_q_bn96(rnd, sig_hex):
    randomness = hashlib.sha256(bytes.fromhex(sig_hex)).digest()
    msg = b"ecdlp.live:v1:round:" + str(rnd).encode() + b":" + randomness
    uni = _expand_xmd(msg, DST, 2 * L_BYTES)
    u0 = int.from_bytes(uni[:L_BYTES], "big") % P
    u1 = int.from_bytes(uni[L_BYTES:], "big") % P
    Q = ec_add(_map_svdw_bn96(u0), _map_svdw_bn96(u1))
    assert Q is not None and (Q[1] * Q[1] - (Q[0] ** 3 + 3)) % P == 0
    return Q


def race_drand_for_q(expected_round, timeout_s=90.0):
    """Race all 4 drand quicknet relays in parallel; return (round, comp, x, y, src)."""
    ev = threading.Event()
    lock = threading.Lock()
    res = {}
    dl = time.time() + timeout_s

    def worker(base):
        url = f"{base}/{CHAIN}/public/{expected_round}"
        while not ev.is_set() and time.time() < dl:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": UA["User-Agent"]})
                with urllib.request.urlopen(req, timeout=5) as resp:
                    d = json.loads(resp.read().decode())
                sig = d.get("signature", "")
                if int(d.get("round", 0)) == expected_round and len(sig) == 96:
                    rnd_hex = hashlib.sha256(bytes.fromhex(sig)).hexdigest()
                    if d.get("randomness") and d["randomness"].lower() != rnd_hex:
                        continue
                    x, y = derive_q_bn96(expected_round, sig)
                    with lock:
                        if not ev.is_set():
                            res["val"] = (expected_round, compress((x, y)), x, y, base)
                            ev.set()
                    return
            except Exception:
                pass
            time.sleep(0.04)

    for b in DRAND_RELAYS:
        threading.Thread(target=worker, args=(b,), daemon=True).start()
    if ev.wait(timeout=timeout_s):
        return res["val"]
    # Fallback to ecdlp.live API if all drand relays failed
    rnd, comp, x, y = fetch_bn96_api(expected_round, timeout_s=30.0)
    return rnd, comp, x, y, API


def fetch_bn96_api(expected_round, timeout_s=60.0):
    dl = time.time() + timeout_s
    while time.time() < dl:
        url = f"{API}/api/curve/bn-96?t={int(time.time() * 1000)}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA["User-Agent"]})
            with urllib.request.urlopen(req, timeout=8) as resp:
                d = json.loads(resp.read().decode())
            rnd = (d.get("beacon") or {}).get("round")
            pk = (d.get("curve") or {}).get("publicKey") or {}
            comp = pk.get("compressedHex")
            if rnd == expected_round and pk.get("round") == expected_round and comp:
                x, y = decompress(comp)
                if pk.get("xHex") and pk.get("yHex"):
                    assert x == int(pk["xHex"], 16) and y == int(pk["yHex"], 16)
                return rnd, comp, x, y
        except Exception as e:
            print(f"api fetch retry: {e}", file=sys.stderr, flush=True)
        time.sleep(0.15)
    raise SystemExit(f"timeout waiting for bn-96 round {expected_round}")


def sign_ecdsa(d, rnd, handle=HANDLE):
    msg = f"ecdlp.live|v1|bn-96|{rnd}|{handle}".encode()
    z = int.from_bytes(hashlib.sha256(msg).digest(), "big") >> (256 - N.bit_length())
    while True:
        k = secrets.randbelow(N - 1) + 1
        R = ec_mul(k, (GX, GY))
        r = R[0] % N
        if r == 0: continue
        s = (pow(k, -1, N) * (z + r * d)) % N
        if s == 0: continue
        if s > N // 2: s = N - s
        return r.to_bytes(NB, "big").hex() + s.to_bytes(NB, "big").hex()


def post_json(path, payload):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(f"{API}{path}", data=data, headers=UA, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")
        try: return e.code, json.loads(body)
        except Exception: return e.code, {"raw": body}
    except Exception as e:
        return 0, {"error": repr(e)}


def submit_d(rnd, d_str, expected_Q=None, compute_ms=None, meta=None, dry_run=False):
    d_str = d_str.strip()
    if d_str.startswith("d="): d_str = d_str[2:]
    d = int(d_str, 16)
    assert 0 < d < N, f"d out of range: {hex(d)}"
    Q = ec_mul(d, (GX, GY))
    assert Q is not None
    comp_d = compress(Q)
    if expected_Q is not None:
        assert Q == expected_Q, f"d*G={Q} != expected Q={expected_Q}"
    sig = sign_ecdsa(d, rnd)
    print(f"VERIFIED d=0x{d:x} d*G={comp_d} sig={sig}", flush=True)
    if dry_run:
        st, r = post_json("/api/verify", {
            "curve_id": "bn-96", "round": rnd, "handle": HANDLE,
            "signature_hex": sig, "public_key_hex": comp_d,
        })
        print(f"DRY-RUN /api/verify HTTP {st}: {r}", flush=True)
        return st == 200 and bool(r.get("valid"))
    payload = {"curve_id": "bn-96", "round": rnd, "handle": HANDLE,
               "signature_hex": sig, "public_key_hex": comp_d}
    if compute_ms is not None: payload["compute_ms"] = int(compute_ms)
    if meta: payload["client_meta"] = meta
    for attempt in range(1, 16):
        st, r = post_json("/api/submissions", payload)
        print(f"SUBMIT attempt {attempt} HTTP {st}: {r}", flush=True)
        if st in (200, 201): return True
        if st == 409:
            if "nonce" in str(r.get("error", "")).lower():
                payload["signature_hex"] = sign_ecdsa(d, rnd)
                time.sleep(0.2); continue
            return True
        time.sleep(1.5)
    return False


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p0 = sub.add_parser("derive")
    p0.add_argument("round", type=int)
    p0.add_argument("sig_hex")

    p1 = sub.add_parser("fetch")
    p1.add_argument("round", type=int)
    p1.add_argument("out")

    p2 = sub.add_parser("submit")
    p2.add_argument("round", type=int)
    p2.add_argument("d_hex")
    p2.add_argument("--compute-ms", type=int, default=None)
    p2.add_argument("--meta", type=str, default=None)
    p2.add_argument("--dry-run", action="store_true")
    p2.add_argument("--pubkey", type=str, default=None)

    p3 = sub.add_parser("armed-run")
    p3.add_argument("round", type=int)
    p3.add_argument("run_dir")
    p3.add_argument("--meta", type=str, default=None, help="optional client_meta string shown on the leaderboard")
    p3.add_argument("--max-wait-s", type=int, default=1080)
    p3.add_argument("--kill-local", action="store_true", help="pkill -x rho109/dpserver109 after solve (opt-in; only on dedicated box)")

    a = ap.parse_args()
    if a.cmd in ("submit", "armed-run") and not re.fullmatch(r"[A-Za-z0-9_]{1,15}", HANDLE):
        sys.exit("set ECDLP_HANDLE to your ecdlp.live handle (1-15 of A-Z a-z 0-9 _; submissions are signed for it)")

    if a.cmd == "derive":
        x, y = derive_q_bn96(a.round, a.sig_hex)
        print(f"{compress((x, y))} {x:x} {y:x}")
        return

    if a.cmd == "fetch":
        rnd, comp, x, y, src = race_drand_for_q(a.round)
        tmp = a.out + ".tmp"
        with open(tmp, "w") as f:
            f.write(f"{x:x} {y:x}\n")
        os.replace(tmp, a.out)
        print(f"FETCHED round={rnd} src={src} pubkey={comp} Q=({x:x}, {y:x}) -> {a.out}", flush=True)
        return

    if a.cmd == "submit":
        exp_Q = decompress(a.pubkey) if a.pubkey else race_drand_for_q(a.round, timeout_s=30.0)[2:4]
        ok = submit_d(a.round, a.d_hex, expected_Q=exp_Q, compute_ms=a.compute_ms, meta=a.meta, dry_run=a.dry_run)
        sys.exit(0 if ok else 1)

    if a.cmd == "armed-run":
        t0 = GENESIS + (a.round - 1) * PERIOD
        os.makedirs(a.run_dir, exist_ok=True)
        target_path = os.path.join(a.run_dir, "target.txt")
        sol_dps = os.path.join(a.run_dir, "dps", "solution.txt")
        sol_out = os.path.join(a.run_dir, "solution.out")
        now = time.time()
        print(f"[armed-run] armed for round={a.round} t0={t0} (in {t0 - now:.1f}s) dir={a.run_dir}", flush=True)
        while time.time() < t0 - 0.10:
            rem = (t0 - 0.10) - time.time()
            time.sleep(min(rem, 15.0) if rem > 2.0 else max(0.01, rem))
        rnd, comp, x, y, src = race_drand_for_q(a.round, timeout_s=120.0)
        tmp = target_path + ".tmp"
        with open(tmp, "w") as f:
            f.write(f"{x:x} {y:x}\n")
        os.replace(tmp, target_path)
        t_trig = time.time()
        print(f"[armed-run] T+{(t_trig - t0)*1e3:.0f}ms TARGET DROPPED src={src} pubkey={comp} Q=({x:x}, {y:x})", flush=True)
        dl = t_trig + a.max_wait_s
        d_line = ""
        while time.time() < dl:
            for p in (sol_dps, sol_out):
                if os.path.exists(p) and os.path.getsize(p) > 0:
                    with open(p) as f:
                        for line in f:
                            if line.startswith("d="):
                                cand_hex = line.strip().split("=", 1)[1].strip()
                                try:
                                    if ec_mul(int(cand_hex, 16), (GX, GY)) == (x, y):
                                        d_line = line.strip()
                                        break
                                except ValueError:
                                    pass
                if d_line: break
            if d_line: break
            time.sleep(0.15)
        compute_ms = int((time.time() - t_trig) * 1000)
        print(f"[armed-run] SOLVE DONE ({compute_ms} ms): {d_line or 'TIMEOUT'}", flush=True)
        ok = False
        if d_line:
            ok = submit_d(a.round, d_line, expected_Q=(x, y), compute_ms=compute_ms, meta=a.meta, dry_run=False)
            print(f"[armed-run] SUBMIT ok={ok}", flush=True)
        if a.kill_local:
            for exe in ("rho109", "dpserver109"):
                subprocess.run(["pkill", "-x", exe], check=False)
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
