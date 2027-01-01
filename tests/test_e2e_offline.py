#!/usr/bin/env python3
"""100% offline end-to-end solve tests using a real historical ecdlp.live round.

No network access and no submissions. Exercises:
  1. drand beacon randomness check + RFC 9380 Q derivation (all 12 curves, cross-checking
     derive_q.py vs submit_bn96.py and verifying against known historical round 34685812 keys)
  2. Pure-Python BSGS solve on real historical ecdlp-36 and ss-36 targets
  3. Compiled C precomputed-table build + serve (solvers/small/pre.c) on ecdlp-36 & ss-36
  4. Distributed Pollard's rho + DP server (solvers/eccp109: rho109cpu + dpserver109) on ecdlp-36
  5. Real 109-bit Certicom ECCp-109 planted-table solve (rho109cpu -> dpserver109 convert ->
     dpserver109 serve --table -> solution.txt) + mkfilter109 Bloom filter build/verify
  6. Offline ECDSA submission signing (runner/fastpath.Prep) + local signature verification

Run from the repository root:
  python3 tests/test_e2e_offline.py
"""
import hashlib
import resource
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "runner"))
sys.path.insert(0, str(ROOT / "solvers" / "bn96"))

import derive_q
import ecdlp
import fastpath
import submit_bn96

# Real historical drand quicknet beacon for 2026-12-10 00:00:00 UTC (round 34685812).
ROUND = 34685812
RANDOMNESS = "0a0448b3ad0708354ed15701299f3840950b1b7579711c65acf72499d170ce69"
SIGNATURE = (
    "9578fad75fbdda4a24278a995939f237fb3bdd0698554f55"
    "685b930c7623fff17ef7c2831351d0dc13a5e592f7f5ff8b"
)

# Publicly verifiable discrete logs for archived round 34685812 (checked via d*G == Q).
EXPECTED_D = {
    "ecdlp-36": 0xB775A3AF7,
    "ss-36": 0x8A7EF862D,
    "ecdlp-52": 0x8E8A2E49883A8,
    "ss-52": 0x4880A7253712,
    "ecdlp-64": 0xC40092C548829254,
    "ecdlp-80": 0xE4B2E5D924250D6C14D5,
}


def verify_ecdsa(C, Q, msg, sig_hex):
    """Verify an ecdlp.live raw r||s ECDSA signature against public key Q."""
    raw = bytes.fromhex(sig_hex)
    bl = (C.n.bit_length() + 7) // 8
    assert len(raw) == 2 * bl, f"bad sig length {len(raw)} != {2 * bl}"
    r = int.from_bytes(raw[:bl], "big")
    s = int.from_bytes(raw[bl:], "big")
    assert 1 <= r < C.n and 1 <= s <= C.n // 2
    z = (int.from_bytes(hashlib.sha256(msg).digest(), "big") >> (256 - C.n.bit_length())) % C.n
    w = pow(s, -1, C.n)
    u1 = (z * w) % C.n
    u2 = (r * w) % C.n
    P = C.add(C.mul(u1, C.G), C.mul(u2, Q))
    assert P is not None and (P[0] % C.n) == r, "ECDSA verification failed"


def test_derivation_and_vectors():
    t0 = time.time()
    assert hashlib.sha256(bytes.fromhex(SIGNATURE)).hexdigest() == RANDOMNESS
    qs = {}
    for cid in derive_q.ALL_CURVES:
        x, y = derive_q.derive_q(cid, ROUND, SIGNATURE, check=True)
        qs[cid] = (x, y)

    # Cross-check independent BN-96 implementation in submit_bn96.py
    bx, by = submit_bn96.derive_q_bn96(ROUND, SIGNATURE)
    assert (bx, by) == qs["bn-96"], "derive_q.py and submit_bn96.py disagree on bn-96"
    comp = submit_bn96.compress((bx, by))
    assert submit_bn96.decompress(comp) == (bx, by)

    # Verify all 6 historical solutions satisfy d*G == Q
    for cid, d in EXPECTED_D.items():
        C = ecdlp.Curve(cid)
        assert C.mul(d, C.G) == qs[cid], f"{cid}: historical d*G != derived Q"

    print(f"[PASS] Stage 1: RFC 9380 Q derivation ({len(qs)} curves) + 6 historical d*G==Q checks ({time.time() - t0:.2f}s)")
    return qs


def test_python_bsgs(qs):
    t0 = time.time()
    for cid in ("ecdlp-36", "ss-36"):
        C = ecdlp.Curve(cid)
        d = C.bsgs(qs[cid])
        assert d == EXPECTED_D[cid], f"{cid}: BSGS got {hex(d)}, expected {hex(EXPECTED_D[cid])}"
        assert C.mul(d, C.G) == qs[cid]
    print(f"[PASS] Stage 2: pure-Python BSGS solved ecdlp-36 & ss-36 ({time.time() - t0:.2f}s)")


def test_small_c_pre_build_and_serve(qs, tmp):
    t0 = time.time()
    src = str(ROOT / "solvers" / "small" / "pre.c")
    specs = [
        ("ecdlp-36", ["-DBITS=36", "-DDPBITS=5"]),
        ("ss-36", ["-DSS=36", "-DDPBITS=5"]),
    ]
    for cid, flags in specs:
        exe = tmp / f"pre_{cid}"
        tbl = tmp / f"pre_{cid}.bin"
        subprocess.run(["cc", "-O3", *flags, src, "-lpthread", "-o", str(exe)], check=True)
        # 2^15 entries (~256 KB) builds in <0.5s and solves 36-bit targets in milliseconds
        subprocess.run([str(exe), "build", str(tbl), "15", "4"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        p = subprocess.Popen(
            [str(exe), "serve", str(tbl), "4"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        try:
            assert p.stdout.readline().strip() == "ready"
            x, y = qs[cid]
            p.stdin.write(f"{x:x} {y:x}\n")
            p.stdin.flush()
            d = int(p.stdout.readline().strip(), 10)
            assert d == EXPECTED_D[cid], f"{cid}: pre.c serve got {hex(d)}, expected {hex(EXPECTED_D[cid])}"
        finally:
            p.kill()
            p.wait()
    print(f"[PASS] Stage 3: pre.c compile + build + serve solved ecdlp-36 & ss-36 ({time.time() - t0:.2f}s)")


def test_small_c_ss68_field128_and_input_guards(qs, tmp):
    """Cover pre.c's only 128-bit field path (-DSS=68 -> field68.inc, Montgomery R=2^128).

    ss-68 cannot be solved in CI: n is ~2^60, so a solve needs W*2^DPBITS ~ 2^40, and
    shrinking the table makes the search exponentially *longer*, not shorter. What is
    cheap is `build`, whose closing `replay check 8/8` re-walks stored entries and
    compares key32 -- that exercises to_mont, mulm, addm, subm, the batched inversion,
    the DP predicate and key32 over the real 68-bit prime. Under the sanitizers job it
    is also the only ASan/UBSan coverage the FE128 path gets.

    Then assert the fe_hex input guards reject malformed coordinates *fast*. A bad
    coordinate used to parse to a wrong Q and `serve` searched forever for a DP that
    cannot exist: no error, no exit, and daily.py's PreServer blocks on readline() with
    no timeout, so the curve is silently lost for the night. The timeouts below are the
    point of the test: a regression hangs, and a hang must fail rather than pass slowly.
    """
    t0 = time.time()
    src = str(ROOT / "solvers" / "small" / "pre.c")
    exe, tbl = tmp / "pre_ss68", tmp / "pre_ss68.bin"
    subprocess.run(["cc", "-O3", "-DSS=68", "-DDPBITS=5", src, "-lpthread", "-o", str(exe)], check=True)
    r = subprocess.run([str(exe), "build", str(tbl), "12", "4"], check=True, timeout=600,
                       capture_output=True, text=True)
    out = r.stdout + r.stderr          # pre.c writes build progress to stderr
    assert "replay check 8/8" in out, f"ss-68 build did not self-verify: {out!r}"

    for bad, why in [("zzzz", "non-hex bytes"),
                     ("f" * 33, "33 digits in a 16-byte element")]:
        r = subprocess.run([str(exe), "serve", str(tbl), "2"], input=f"{bad} 1\n", timeout=60,
                           capture_output=True, text=True)
        assert r.returncode != 0, f"fe_hex accepted {why} ({bad[:8]}...) instead of rejecting it"
        assert "fe_hex" in r.stderr, f"fe_hex rejected {why} without saying why: {r.stderr!r}"

    # A 0x prefix is legal -- the strtoull this replaced accepted it, and rejecting it
    # would be a silent behaviour change for anyone driving `serve` by hand. Here a
    # *timeout* is the pass: the coordinate parsed, and a 2^12 table cannot solve a
    # 68-bit curve, so serve legitimately searches. Only a parse error is a failure.
    p = subprocess.Popen([str(exe), "serve", str(tbl), "2"], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert p.stdout.readline().strip() == "ready", "ss-68 serve did not come up"
        p.stdin.write("0x19 0x1\n")
        p.stdin.flush()
        # Accepted means: still running and searching. Asserting only "no fe_hex on stderr"
        # would also pass if serve had died for an unrelated reason before reading the line.
        time.sleep(2.0)
        assert p.poll() is None, (
            f"serve exited {p.returncode} on a 0x-prefixed coordinate; it should have parsed it")
    finally:
        p.kill()
        p.wait()
    print(f"[PASS] Stage 3b: ss-68 FE128 build self-check + fe_hex input guards ({time.time() - t0:.2f}s)")


def test_distributed_rho109_e2e(qs, tmp):
    t0 = time.time()
    src_dir = ROOT / "solvers" / "eccp109" / "src"
    params = ROOT / "solvers" / "eccp109" / "params" / "ecdlp36.txt"
    rho = tmp / "rho109cpu"
    srv = tmp / "dpserver109"
    dp_dir = tmp / "dps"
    dp_dir.mkdir()
    cflags = ["-O3", "-std=gnu11", "-DW109_R116", "-pthread"]
    subprocess.run(["cc", *cflags, "-o", str(rho), str(src_dir / "rho109cpu.c"), "-lm"], check=True)
    subprocess.run(["cc", *cflags, "-o", str(srv), str(src_dir / "dpserver109.c"), "-lm"], check=True)

    x, y = qs["ecdlp-36"]
    qx, qy = f"{x:x}", f"{y:x}"
    seed = "0xe2e36"
    dpb = "6"
    sol_file = dp_dir / "solution.txt"

    p_srv = subprocess.Popen(
        [str(srv), "serve", str(params), qx, qy, "--dir", str(dp_dir), "--seed", seed, "--dpb", dpb, "--cap", "18"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    p_rho = subprocess.Popen(
        [str(rho), str(params), qx, qy, "--node", "0", "--seed", seed, "--dpb", dpb, "--epoch", "1",
         "--out", str(dp_dir), "--threads", "4"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.time() + 30.0
        found_d = None
        while time.time() < deadline:
            if sol_file.exists() and sol_file.stat().st_size > 0:
                for line in sol_file.read_text().splitlines():
                    if line.startswith("d="):
                        found_d = int(line.split("=", 1)[1].strip(), 16)
                        break
            if found_d is not None:
                break
            time.sleep(0.05)
        assert found_d == EXPECTED_D["ecdlp-36"], f"dpserver109 got {found_d}, expected {hex(EXPECTED_D['ecdlp-36'])}"
    finally:
        for p in (p_rho, p_srv):
            p.terminate()
            try:
                p.wait(timeout=3)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
    print(f"[PASS] Stage 4: rho109cpu + dpserver109 solved ecdlp-36 end-to-end ({time.time() - t0:.2f}s)")


def test_eccp109_certicom_planted_e2e(tmp):
    """Test the real 109-bit Certicom ECCp-109 curve end-to-end:
    rho109cpu -> dpserver109 convert -> dpserver109 serve --table -> solution.txt
    plus mkfilter109 build & verify. Recovers Chris Monico's 2002 Certicom private key."""
    t0 = time.time()
    p = 0x1BD579792B380B5B521E6D9FB599
    a = 0x0FD4C926FD178E9805E663021744
    b = 0x153D3CBB508FFE3A7F31FF4FAFFD
    n = 0x1BD579792B380B049C4D13A75AE5
    G = (0x04CC974EBBCBFDC3636FEB9F11C7, 0x07611B0EB1229C0BFC5F35521692)
    d_cert = 281183840311601949668207954530684  # 0xddd09fd44daccb22abbebc0917c

    def ec_add(P, Q):
        if P is None: return Q
        if Q is None: return P
        x1, y1 = P; x2, y2 = Q
        if x1 == x2:
            if (y1 + y2) % p == 0: return None
            lam = (3 * x1 * x1 + a) * pow(2 * y1, -1, p) % p
        else:
            lam = (y2 - y1) * pow(x2 - x1, -1, p) % p
        x3 = (lam * lam - x1 - x2) % p
        return (x3, (lam * (x1 - x3) - y1) % p)

    def ec_mul(k, P):
        R, B = None, P
        while k:
            if k & 1: R = ec_add(R, B)
            B = ec_add(B, B); k >>= 1
        return R

    Q_cert = ec_mul(d_cert, G)
    assert (Q_cert[1] ** 2 - (Q_cert[0] ** 3 + a * Q_cert[0] + b)) % p == 0
    qx, qy = f"{Q_cert[0]:x}", f"{Q_cert[1]:x}"
    d_hex = f"{d_cert:x}"

    src_dir = ROOT / "solvers" / "eccp109" / "src"
    params = ROOT / "solvers" / "eccp109" / "params" / "eccp109.txt"
    rho = tmp / "rho109cpu"
    srv = tmp / "dpserver109"
    mkf = tmp / "mkfilter109"
    cflags = ["-O3", "-std=gnu11", "-DW109_R116", "-pthread"]
    if not rho.exists():
        subprocess.run(["cc", *cflags, "-o", str(rho), str(src_dir / "rho109cpu.c"), "-lm"], check=True)
    if not srv.exists():
        subprocess.run(["cc", *cflags, "-o", str(srv), str(src_dir / "dpserver109.c"), "-lm"], check=True)
    subprocess.run(["cc", *cflags, "-o", str(mkf), str(src_dir / "mkfilter109.c"), "-lm"], check=True)

    # 1. Generate real 109-bit online DPs for Q_cert (dpb=8 -> ~256 steps/DP, <0.1s)
    online_dir = tmp / "eccp109_online"
    online_dir.mkdir()
    seed = "0xce109"
    dpb = "8"
    subprocess.run(
        [str(rho), str(params), qx, qy, "--node", "0", "--seed", seed, "--dpb", dpb, "--epoch", "1",
         "--out", str(online_dir), "--threads", "2", "--max-dps", "4"],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    dp_file = online_dir / "node000.e00001.dp"
    assert dp_file.exists() and dp_file.stat().st_size >= 32

    # 2. Convert those real online DPs into a 109-bit table via dpserver109 convert
    tbl_file = tmp / "eccp109_planted.tbl"
    subprocess.run(
        [str(srv), "convert", str(params), qx, qy, "--seed", seed, "--dpb", dpb, "--d", d_hex,
         "--out", str(tbl_file), "--threads", "2", str(dp_file)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    assert tbl_file.exists() and tbl_file.stat().st_size >= 24

    # 3. Run dpserver109 serve --table against the online DP dir -> recovers 109-bit d_cert!
    res = subprocess.run(
        [str(srv), "serve", str(params), qx, qy, "--dir", str(online_dir), "--seed", seed,
         "--dpb", dpb, "--cap", "16", "--table", str(tbl_file)],
        capture_output=True, text=True, timeout=15,
    )
    assert res.returncode == 0, f"dpserver109 serve failed (rc={res.returncode}): {res.stderr}"
    sol_file = online_dir / "solution.txt"
    assert sol_file.exists()
    found_d = None
    for line in sol_file.read_text().splitlines():
        if line.startswith("d="):
            found_d = int(line.split("=", 1)[1].strip(), 16)
            break
    assert found_d == d_cert, f"eccp109 solve got {found_d}, expected {hex(d_cert)}"

    # 4. Also exercise table-mode shard + mkfilter109 build & verify on eccp-109
    bf_dir = tmp / "eccp109_bf_dps"
    bf_dir.mkdir()
    bf_file = tmp / "eccp109_test.bf"
    subprocess.run(
        [str(rho), str(params), "-", "-", "--table-mode", "--node", "1", "--seed", "0x1097ab1e",
         "--dpb", dpb, "--epoch", "1", "--out", str(bf_dir), "--threads", "2", "--max-dps", "16"],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    subprocess.run([str(mkf), "build", "--dir", str(bf_dir), "--out", str(bf_file), "--log2-mb", "0"],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run([str(mkf), "verify", "--filter", str(bf_file), "--dir", str(bf_dir), "--fpr-probes", "10000"],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    print(f"[PASS] Stage 5: 109-bit Certicom ECCp-109 planted-table solve (d={hex(found_d)}) + mkfilter109 ({time.time() - t0:.2f}s)")


def test_hitwatch109_offline(tmp):
    """Offline E2E suite for hitwatch109 + fastinv109.h (also runs under ASan+UBSan in CI)."""
    t0 = time.time()
    p = 0x1BD579792B380B5B521E6D9FB599
    a = 0x0FD4C926FD178E9805E663021744
    b = 0x153D3CBB508FFE3A7F31FF4FAFFD
    n = 0x1BD579792B380B049C4D13A75AE5
    G = (0x04CC974EBBCBFDC3636FEB9F11C7, 0x07611B0EB1229C0BFC5F35521692)
    d_cert = 281183840311601949668207954530684

    def ec_add(P, Q):
        if P is None:
            return Q
        if Q is None:
            return P
        x1, y1 = P
        x2, y2 = Q
        if x1 == x2:
            if (y1 + y2) % p == 0:
                return None
            lam = (3 * x1 * x1 + a) * pow(2 * y1, -1, p) % p
        else:
            lam = (y2 - y1) * pow(x2 - x1, -1, p) % p
        x3 = (lam * lam - x1 - x2) % p
        return (x3, (lam * (x1 - x3) - y1) % p)

    def ec_mul(k, P):
        R, B = None, P
        while k:
            if k & 1:
                R = ec_add(R, B)
            B = ec_add(B, B)
            k >>= 1
        return R

    Q_cert = ec_mul(d_cert, G)
    qx, qy = f"{Q_cert[0]:x}", f"{Q_cert[1]:x}"
    d_hex = f"{d_cert:x}"

    src_dir = ROOT / "solvers" / "eccp109" / "src"
    params = ROOT / "solvers" / "eccp109" / "params" / "eccp109.txt"
    rho = tmp / "rho109cpu"
    srv = tmp / "dpserver109"
    hw = tmp / "hitwatch109"
    cflags = ["-O3", "-std=gnu11", "-Wall", "-Wextra", "-DW109_R116", "-pthread"]
    if not rho.exists():
        subprocess.run(["cc", *cflags, "-o", str(rho), str(src_dir / "rho109cpu.c"), "-lm"], check=True)
    if not srv.exists():
        subprocess.run(["cc", *cflags, "-o", str(srv), str(src_dir / "dpserver109.c"), "-lm"], check=True)
    subprocess.run(["cc", *cflags, "-o", str(hw), str(src_dir / "hitwatch109.c"), "-lm"], check=True)

    hw_root = tmp / "hw_suite"
    hw_root.mkdir()
    seed = "0xce109"
    tseed = "0x1097ab1e"
    dpb = "8"

    # Real online record (32B) for Q_cert
    onl_dir = hw_root / "onl"
    onl_dir.mkdir()
    subprocess.run(
        [str(rho), str(params), qx, qy, "--node", "0", "--seed", seed, "--dpb", dpb, "--epoch", "1",
         "--out", str(onl_dir), "--threads", "2", "--max-dps", "2"],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    onl_dp = onl_dir / "node000.e00001.dp"
    onl_raw = onl_dp.read_bytes()[:32]
    key, oid, a_lo, a_hi_s = struct.unpack("<QQQQ", onl_raw)
    onl_mf_text = (onl_dir / "node000.e00001.dp.manifest").read_text()

    def write_mf(path, table_mode, sd, mqx, mqy):
        lines = []
        for ln in onl_mf_text.splitlines():
            if ln.startswith("table_mode="):
                lines.append(f"table_mode={table_mode}")
            elif ln.startswith("seed="):
                lines.append(f"seed={sd}")
            elif ln.startswith("qx="):
                lines.append(f"qx={mqx}")
            elif ln.startswith("qy="):
                lines.append(f"qy={mqy}")
            else:
                lines.append(ln)
        Path(str(path) + ".manifest").write_text("\n".join(lines) + "\n")

    # 1. Real table_mode=1 .dp + .dp16
    t1_dir = hw_root / "t1"
    t1_dir.mkdir()
    subprocess.run(
        [str(rho), str(params), "-", "-", "--table-mode", "--node", "1", "--seed", tseed,
         "--dpb", dpb, "--epoch", "1", "--out", str(t1_dir), "--threads", "2", "--max-dps", "2"],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    t1_dp = t1_dir / "node001.e00001.dp"
    t1_raw = t1_dp.read_bytes()[:32]
    t1_mf_text = (t1_dir / "node001.e00001.dp.manifest").read_text()

    # Build a 24B .tbl from the online record via dpserver109 convert
    tbl_dir = hw_root / "tbl"
    tbl_dir.mkdir()
    tbl_file = tbl_dir / "planted.tbl"
    subprocess.run(
        [str(srv), "convert", str(params), qx, qy, "--seed", seed, "--dpb", dpb, "--d", d_hex,
         "--out", str(tbl_file), "--threads", "2", str(onl_dp)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    write_mf(tbl_file, 1, seed, "-", "-")

    # Helper to run hitwatch109 with commands and assert output lines
    def run_hw(shard_dir, cmds, extra_args=(), preexec=None):
        sol_file = hw_root / f"sol_{shard_dir.name}.txt"
        if sol_file.exists():
            sol_file.unlink()
        proc = subprocess.run(
            [str(hw), str(params), str(shard_dir), "--dpb", dpb, "--cap-log2", "16",
             "--threads", "2", "--out", str(sol_file), *extra_args],
            input="\n".join(cmds) + "\n",
            capture_output=True, text=True, timeout=20, preexec_fn=preexec,
        )
        return proc, sol_file

    # Case A: .tbl fast_online=1 (6-field) + fast_online=0 (4-field) + protocol checks
    overlong = "X" * 1200
    bad_a_hi = f"{(n >> 64) + 1:016x}"
    bare_seed = f"0{seed[2:]}"  # leading-zero unprefixed hex seed (must parse as hex, not octal)
    cmds = [
        overlong,
        "BADCMD",
        "LOOKUP nothex",
        f"HIT {seed} 0 {key:016x} {oid:016x} 0",
        f"HIT {seed} 0x0 {key:016x} {oid:016x}",
        f"HIT -1 0 {key:016x} {oid:016x}",
        f"HIT +1 0 {key:016x} {oid:016x}",
        f"HIT 0x 0 {key:016x} {oid:016x}",
        "TARGET bad bad",
        f"HIT {seed} 0 {key:016x} {oid:016x}",  # NO_TARGET_SET before TARGET
        f"TARGET {qx} {qy}",
        f"HIT {bare_seed} 7 {key:016x} {oid:016x} {a_lo:016x} {a_hi_s:016x}",  # bare hex seed + node mismatch + fast_online=1
        f"HIT {seed} 0 {key:016x} {oid:016x}",  # replay online
        f"HIT {seed} 0 {key:016x} {oid:016x} {a_lo:016x} {bad_a_hi}",  # invalid a>=n fallback
        "STATS",
        "QUIT",
    ]
    res, sol = run_hw(tbl_dir, cmds)
    assert res.returncode == 0, res.stderr
    out = res.stdout
    assert "TABLE_READY " in out
    assert "CMD_ERR overlong_line" in out
    assert "CMD_ERR unknown_cmd" in out
    assert "CMD_ERR bad_lookup" in out
    assert out.count("CMD_ERR bad_hit") == 5, out
    assert "TARGET_ERR" in out
    assert f"NO_TARGET_SET key={key:016x} online_id={oid:016x}" in out
    assert f"TABLE_LOG key={key:016x} online_id={oid:016x}" in out
    assert "WARN node_mismatch arg=7 id_node=0" in out
    assert "invalid a>=n on HIT; falling back to replay" in out
    assert out.count(f"SOLVED d=0x{d_hex} verified=1") == 3, out
    assert out.count("sol_saved=1") == 3, out
    assert sol.exists() and "tbl_rec=" in sol.read_text()
    assert not list(hw_root.glob(f"{sol.name}.tmp.*"))

    # Case B: .dp (32B) and .dp16 (16B) table_mode=1 via matching online d=0 test
    # For table_mode=1 self-collision, verify TABLE_LOG and REAL_MATCH using real t1 shard
    t1_key, t1_id = struct.unpack("<QQ", t1_raw[:16])
    t1_16_dir = hw_root / "t1_16"
    t1_16_dir.mkdir()
    t1_16 = t1_16_dir / "node001.e00001.dp16"
    t1_16.write_bytes(t1_raw[:16])
    Path(str(t1_16) + ".manifest").write_text(t1_mf_text)
    for sdir, label in ((t1_dir, "dp32"), (t1_16_dir, "dp16")):
        r, _ = run_hw(sdir, [f"LOOKUP {t1_key:016x}", f"HIT {tseed} 1 {t1_key:016x} {t1_id:016x}", "QUIT"])
        assert r.returncode == 0, f"{label}: {r.stderr}"
        assert f"FOUND key={t1_key:016x}" in r.stdout, f"{label}: {r.stdout}"
        assert f"TABLE_LOG key={t1_key:016x} online_id={t1_id:016x}" in r.stdout, f"{label}: {r.stdout}"

    # Case C: solved table_mode=0 .dp via --solved QX:QY:D (solves d_cert!)
    r, sol = run_hw(
        onl_dir,
        [f"TARGET {qx} {qy}", f"HIT {seed} 0 {key:016x} {oid:016x}", "QUIT"],
        extra_args=("--solved", f"{qx}:{qy}:{d_hex}"),
    )
    assert r.returncode == 0, r.stderr
    assert f"SOLVED d=0x{d_hex} verified=1" in r.stdout, r.stdout
    assert sol.exists() and "tbl_id=" in sol.read_text()

    # Case D: >64 zero-key records (dynamic g_zeros growth + recyclable worker slots)
    zdir = hw_root / "zeros"
    zdir.mkdir()
    zfile = zdir / "z.dp16"
    zfile.write_bytes(b"".join(struct.pack("<QQ", 0, i + 1) for i in range(70)))
    write_mf(zfile, 1, tseed, "-", "-")
    r, _ = run_hw(zdir, ["LOOKUP 0000000000000000", "HIT 0x1 0 0000000000000000 0000000000000001", "QUIT"])
    assert r.returncode == 0, r.stderr
    assert r.stdout.count("FOUND key=0000000000000000") == 70, r.stdout.count("FOUND key=0000000000000000")
    assert r.stdout.count("REAL_MATCH key=0000000000000000") == 70

    # Case E: truncated shard fails non-zero
    trunc_dir = hw_root / "trunc"
    trunc_dir.mkdir()
    tf = trunc_dir / "bad.dp16"
    tf.write_bytes(b"\x01" * 17)
    write_mf(tf, 1, tseed, "-", "-")
    r, _ = run_hw(trunc_dir, ["QUIT"])
    assert r.returncode != 0 and "truncated shard" in r.stderr

    # Case F: undersized --cap-log2 fails 90% load guard ((65536 // 10) * 9 == 58977)
    full_dir = hw_root / "full"
    full_dir.mkdir()
    ff = full_dir / "big.dp16"
    ff.write_bytes(b"\x02" * (60000 * 16))
    write_mf(ff, 1, tseed, "-", "-")
    r, _ = run_hw(full_dir, ["QUIT"])
    assert r.returncode != 0 and "90%" in r.stderr

    # Case G: EMFILE safety — 110 .dp shards with soft RLIMIT_NOFILE=96, plus real collision HIT
    fd_dir = hw_root / "fdtest"
    fd_dir.mkdir()
    for i in range(110):
        sf = fd_dir / f"s{i:03d}.dp"
        sf.write_bytes(onl_raw)
        write_mf(sf, 0, seed, qx, qy)
    _, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if hard == resource.RLIM_INFINITY or hard >= 96:
        def lower_nofile():
            resource.setrlimit(resource.RLIMIT_NOFILE, (96, hard))
        r, sol = run_hw(
            fd_dir,
            [f"TARGET {qx} {qy}", f"HIT {seed} 0 {key:016x} {oid:016x} {a_lo:016x} {a_hi_s:016x}", "QUIT"],
            extra_args=("--solved", f"{qx}:{qy}:{d_hex}"),
            preexec=lower_nofile,
        )
        assert r.returncode == 0 and "TABLE_READY n_keys=110 n_files=110" in r.stdout, (r.stdout, r.stderr)
        assert f"SOLVED d=0x{d_hex} verified=1" in r.stdout and "sol_saved=1" in r.stdout, (r.stdout, r.stderr)
        assert sol.exists()

    print(f"[PASS] Stage 5b: hitwatch109 offline E2E (.tbl/.dp/.dp16/solved/zeros/guards/NOFILE) ({time.time() - t0:.2f}s)")


def test_offline_signing(qs):
    t0 = time.time()
    handle = "test_user"
    for cid, d in EXPECTED_D.items():
        C = ecdlp.Curve(cid)
        prep = fastpath.Prep(C, cid, ROUND, handle)
        sig = prep.sign(d)
        msg = f"ecdlp.live|v1|{cid}|{ROUND}|{handle}".encode()
        verify_ecdsa(C, qs[cid], msg, sig)
    # Also regression-test submit_bn96.py signing & (GX, GY) candidate check offline
    bn_d = 0x123456789ABCDEF012345678
    bn_Q = submit_bn96.ec_mul(bn_d, (submit_bn96.GX, submit_bn96.GY))
    assert bn_Q is not None and submit_bn96.decompress(submit_bn96.compress(bn_Q)) == bn_Q
    old_h = submit_bn96.HANDLE
    try:
        submit_bn96.HANDLE = handle
        bn_sig = submit_bn96.sign_ecdsa(bn_d, ROUND)
        assert len(bn_sig) == 4 * submit_bn96.NB
    finally:
        submit_bn96.HANDLE = old_h
    print(f"[PASS] Stage 6: fastpath.Prep + submit_bn96 offline ECDSA sign + verify ({time.time() - t0:.2f}s)")


def test_mnt4_126_offline():
    t0 = time.time()
    mnt4_script = ROOT / "solvers" / "mnt4_126" / "solve_mnt4.py"
    subprocess.run([sys.executable, str(mnt4_script), "selftest"], check=True, stdout=subprocess.DEVNULL)
    # Verify our clean-room STNFS solution for real round 34743412 satisfies d*G == Q
    C = ecdlp.Curve("mnt4-126")
    d = 0x1854B4B8F8B9B5310421BC60115E8FF2
    Q = (0x019076CC31A70759D928F78803BB6A82, 0x1852CC956106C2DEA300AFCE9CFF7E41)
    assert C.mul(d, C.G) == Q, "mnt4-126: d*G != Q for round 34743412"
    # Unit-test NUMA affinity planner on a synthetic 2-NUMA, 4-GPU, 16-thread (8 physical cores) topology
    sys.path.insert(0, str(ROOT / "solvers" / "mnt4_126"))
    import solve_mnt4 as m4
    assert m4._parse_cpulist("0-3,8-11") == [0, 1, 2, 3, 8, 9, 10, 11]
    assert m4._parse_max_p_bits("38,40,41") == [38, 40, 41]
    gpu_map = {
        "0": [0, 1, 2, 3, 8, 9, 10, 11],
        "1": [0, 1, 2, 3, 8, 9, 10, 11],
        "2": [4, 5, 6, 7, 12, 13, 14, 15],
        "3": [4, 5, 6, 7, 12, 13, 14, 15],
    }
    def fake_cores(cpus):
        s = set(cpus)
        return [(c, [c, c + 8]) for c in sorted(cpus) if c < 8 and (c + 8) in s]
    aff_smt = m4._plan_worker_affinities(4, ["0", "1", "2", "3"], no_smt=False, _gpu_map=gpu_map, _allowed=list(range(16)), _cores_fn=fake_cores)
    assert aff_smt == [[0, 1, 8, 9], [2, 3, 10, 11], [4, 5, 12, 13], [6, 7, 14, 15]], f"unexpected SMT aff: {aff_smt}"
    aff_nosmt = m4._plan_worker_affinities(4, ["0", "1", "2", "3"], no_smt=True, _gpu_map=gpu_map, _allowed=list(range(16)), _cores_fn=fake_cores)
    assert aff_nosmt == [[0, 1], [2, 3], [4, 5], [6, 7]], f"unexpected no_smt aff: {aff_nosmt}"
    print(f"[PASS] Stage 7: mnt4-126 Tate pairing + round 34743412 + NUMA planner ({time.time() - t0:.2f}s)")


def main():
    t0 = time.time()
    qs = test_derivation_and_vectors()
    test_python_bsgs(qs)
    with tempfile.TemporaryDirectory(prefix="ecdlp_e2e_") as td:
        tmp = Path(td)
        test_small_c_pre_build_and_serve(qs, tmp)
        test_small_c_ss68_field128_and_input_guards(qs, tmp)
        test_distributed_rho109_e2e(qs, tmp)
        test_eccp109_certicom_planted_e2e(tmp)
        test_hitwatch109_offline(tmp)
    test_offline_signing(qs)
    test_mnt4_126_offline()
    print(f"\nALL OFFLINE E2E TESTS PASSED in {time.time() - t0:.2f}s (zero network, zero submissions)")


if __name__ == "__main__":
    main()
