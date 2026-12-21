#!/usr/bin/env python3
"""ecdlp.live daily runner: wait for 00:00 UTC, derive the new keys, solve ecdlp-36/52/64/80 and
ss-36/52/68 from precomputed tables, submit each on success.

Usage: ECDLP_HANDLE=<handle> daily.py [--now] [--date YYYY-MM-DD] [--curves ecdlp-36,...] [--dry-run]
       daily.py --rehearse [--curves ...]
  default: if the next UTC midnight is < 80 min away, wait for it and solve the new day;
           otherwise catch up on today's unsolved curves (e.g. after the machine slept through midnight).
"""
import argparse, fcntl, gc, json, math, os, random, re, signal, subprocess, sys, threading, time, urllib.request, urllib.error
from datetime import datetime, timedelta, timezone
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ecdlp import Curve, CURVES as ECDLP_CURVES
import derive_q
import fastpath

BASE = Path(__file__).resolve().parent
BIN = Path(os.environ.get('ECDLP_BIN_DIR', str(BASE / 'bin')))
LOGS = Path(os.environ.get('ECDLP_LOGS_DIR', str(BASE / 'logs')))
RUNS = Path(os.environ.get('ECDLP_RUNS_DIR', str(BASE / 'runs')))
API = 'https://ecdlp.live'
HANDLE = os.environ.get('ECDLP_HANDLE', '').strip()
GENESIS = 1692803367
UA = {'User-Agent': 'ecdlp-live-toolkit/0.1', 'content-type': 'application/json'}
ALL = ['ecdlp-36', 'ss-36', 'ecdlp-52', 'ss-52', 'ss-68', 'ecdlp-64', 'ecdlp-80', 'mnt4-126', 'mnt6-124']
SMALL = ['ecdlp-36', 'ss-36', 'ecdlp-52', 'ss-52', 'ss-68', 'ecdlp-64']
# Optional per-curve pre-POST delay in ms (e.g. ECDLP_STAGGER="ecdlp-36:55,ss-36:55,ecdlp-52:25").
# Only useful if you run a backup machine on the same handle: delay the backup so it cannot commit
# first and get your faster primary's submission rejected with 409 (see docs/ARCHITECTURE.md).
STAGGER_MS = {}
for _tok in os.environ.get('ECDLP_STAGGER', '').split(','):
    if ':' in _tok:
        _k, _v = _tok.split(':', 1)
        try: STAGGER_MS[_k.strip()] = float(_v.strip())
        except ValueError: pass
CPU_THREADS = os.cpu_count() or 8
# ECDLP_PAUSE_PRE80=1: SIGSTOP every process named pre80 (e.g. a table build) during the run.
PAUSE_PRE80 = os.environ.get('ECDLP_PAUSE_PRE80') == '1'

# The curves whose solve is long enough to still be running when the tiny ones have finished.
# ss-68 joined ecdlp-64 here: both are ~100 ms, so when both run they must share the machine.
HEAVY = ('ecdlp-64', 'ss-68')
# Set from --curves in main(); small_threads needs to know which curves actually contend.
RUNNING = list(SMALL)

def small_threads(cid):
    """Per-curve serve thread count so concurrent small solves don't oversubscribe the CPU.
    The tiny curves finish in ~1-2 ms and free their cores at once, leaving the heavy curves
    effectively the whole machine; the sum at the drop stays ~CPU_THREADS.

    Two heavy curves cannot each have the whole machine. With ss-68 and ecdlp-64 both asking
    for CPU_THREADS, a 12-core box oversubscribes 28 threads onto 12 cores at the drop and
    both curves miss their measured times, so they split the cores instead. A box running
    only one heavy curve is unaffected -- in particular ecdlp-64 alone still gets exactly
    what it got before this curve existed.

    The split costs less than the oversubscription it avoids, including on the small box
    where it halves each curve's threads. Measured on 4 vCPU with both curves solving the
    same round concurrently, 120 targets each, interleaved passes so box drift cannot be
    mistaken for an effect (split = 2+2, which this function returns; before = 4+4, which
    it used to):

        ss-68     split 176.1 ms [154-199]  before 217.7 ms [191-247]  diff -41.6 [-78,-6]
        ecdlp-64  split 267.9 ms [230-308]  before 278.4 ms [245-316]  diff -10.5 [-63,+43]

    95% bootstrap CIs. ss-68 clearly gains; ecdlp-64 is indistinguishable, i.e. it does not
    pay for ss-68's gain even though it gives up half its threads. Re-measure before adding
    a third heavy curve -- this balance is not something the model predicts."""
    if cid in ('ecdlp-36', 'ss-36'): return 1
    if cid in ('ecdlp-52', 'ss-52'): return min(2, CPU_THREADS)
    if cid in HEAVY:
        n = max(1, len([c for c in RUNNING if c in HEAVY]))
        if n == 1: return CPU_THREADS if CPU_THREADS <= 4 else max(2, CPU_THREADS - 2)
        return max(2, CPU_THREADS // n)
    return CPU_THREADS

SSD_TABLES = Path(os.environ.get('ECDLP_TABLES_DIR', str(BASE / 'tables')))

def _nice10():
    try: os.nice(10)
    except OSError: pass

class PreServer:
    """Precomputed-table solver process: loads its table up front, then solves 'Qx Qy' lines from stdin."""
    def _wait_ready(self, name, timeout=180.0):
        out = [None]
        def _rd():
            try: out[0] = self.p.stdout.readline().strip()
            except Exception: out[0] = ''
        t = threading.Thread(target=_rd, daemon=True)
        t.start()
        try:
            t.join(timeout)
        except BaseException:
            self.close(stdout_busy=t.is_alive())
            raise
        if out[0] != 'ready':
            err_tail = ''
            try:
                err_path = LOGS / f'{name}.err'
                if err_path.exists():
                    with open(err_path, 'rb') as ef:
                        ef.seek(0, os.SEEK_END)
                        sz = ef.tell()
                        ef.seek(max(0, sz - 8192))
                        err_tail = ' | '.join(ef.read().decode('utf-8', errors='replace').splitlines()[-3:])
            except Exception:
                pass
            print(f'{name}: solver failed to start ready={out[0]!r} timeout={t.is_alive()} {err_tail}', flush=True)
            self.close(stdout_busy=t.is_alive())

    def _spawn(self, name, cmd, **kwargs):
        LOGS.mkdir(parents=True, exist_ok=True)
        self.errf = open(LOGS / f'{name}.err', 'a')
        try:
            self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=self.errf, text=True, **kwargs)
            self._wait_ready(name)
        except BaseException:
            self.close()
            raise

    def __init__(self, cid):
        self.p = None
        self.errf = None
        self._lock = threading.Lock()
        if cid == 'mnt4-126':
            script = BASE.parent / 'solvers' / 'mnt4_126' / 'solve_mnt4.py'
            table = Path(os.environ['MNT4_TABLE']) if os.environ.get('MNT4_TABLE') else (SSD_TABLES / 'mnt4_126_fb_logs.bin')
            if not (script.exists() and table.exists()): return
            extra = os.environ['MNT4_ARGS'].split() if os.environ.get('MNT4_ARGS') else []
            self.base = 16
            self._spawn('mnt4_126', [sys.executable, str(script), 'serve', '--table', str(table)] + extra)
            return
        if cid == 'mnt6-124':
            script = BASE.parent / 'solvers' / 'mnt6_124' / 'solve_mnt6.py'
            if os.environ.get('MNT6_TABLE_DIR'):
                table_dir = Path(os.environ['MNT6_TABLE_DIR'])
            elif (SSD_TABLES / 'mnt6_124' / 'vlogs.bin').exists() and (SSD_TABLES / 'mnt6_124' / 'col_map.bin').exists():
                table_dir = SSD_TABLES / 'mnt6_124'
            else:
                table_dir = BASE.parent / 'data' / 'tables' / 'mnt6_124'
            if not (script.exists() and (table_dir / 'vlogs.bin').exists() and (table_dir / 'col_map.bin').exists()):
                return
            extra = os.environ['MNT6_ARGS'].split() if os.environ.get('MNT6_ARGS') else []
            self.base = 16
            self._spawn('mnt6_124', [sys.executable, str(script), 'serve', '--table-dir', str(table_dir)] + extra)
            return
        bits = cid.split('-')[1]; name = f'pre{bits}' if cid.startswith('ecdlp') else f'pre_ss{bits}'; exe = BIN / name
        override = None   # bound in both branches: nice_fn below reads it
        if bits == '80':   # GPU table solver, table via PRE80_TABLE override or tables/pre80.bin
            table = Path(os.environ['PRE80_TABLE']) if os.environ.get('PRE80_TABLE') else (SSD_TABLES / 'pre80.bin')
            args = os.environ['PRE80_ARGS'].split() if os.environ.get('PRE80_ARGS') else []
            env, self.base = {'PRE80_METAL': str(BASE.parent / 'solvers' / 'pre80' / 'pre80.metal')}, 16
        else:
            table = SSD_TABLES / f'{name}.bin'
            override = os.environ.get(f'{name.upper()}_ARGS')  # PRE64_ARGS, PRE_SS68_ARGS, ...
            args = override.split() if override else [str(small_threads(cid))]
            env, self.base = {}, 10
        if not (exe.exists() and table.exists()): return
        # Yield to the tiny curves' first milliseconds. Both heavy curves, or ss-68's un-niced
        # threads would preempt the niced threads of the curve we are #1 on.
        nice_fn = _nice10 if (cid in HEAVY and not override) else None
        self._spawn(name, [str(exe), 'serve', str(table)] + args,
                    env={**os.environ, **env}, preexec_fn=nice_fn)
    def solve(self, x, y):
        self.p.stdin.write(f'{x:x} {y:x}\n'); self.p.stdin.flush()
        return int(self.p.stdout.readline().strip(), self.base)
    def close(self, stdout_busy=False):
        with self._lock:
            p, self.p = self.p, None
            errf, self.errf = self.errf, None
        if p:
            try: p.kill()
            except OSError: pass
            try: p.wait(timeout=5)
            except Exception: pass
            if p.stdin:
                try: p.stdin.close()
                except Exception: pass
            if p.stdout and not stdout_busy:
                try: p.stdout.close()
                except Exception: pass
        if errf:
            try: errf.close()
            except Exception: pass

def utcnow(): return datetime.now(timezone.utc)
def midnight(day): return datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
def round_for(day): return math.ceil((midnight(day).timestamp() - GENESIS) / 3) + 1

class Run:
    def __init__(self, day, curves, dry):
        self.day, self.curves, self.dry = day, curves, dry
        self.round = round_for(day); self.t0 = midnight(day).timestamp()
        self.dir = RUNS / day.isoformat(); self.dir.mkdir(parents=True, exist_ok=True)
        self.statef = self.dir / f'state_{HANDLE}.json'
        self.state = json.loads(self.statef.read_text()) if self.statef.exists() else {}
        LOGS.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock(); self.logf = open(LOGS / f'{day.isoformat()}.log', 'a')
        self.servers = {}
        self.beacon = None; self.prep = {}; self._setup_done = False; self.failed = False
        self.savelock = threading.Lock()

    def log(self, msg):
        line = f'{utcnow().strftime("%H:%M:%S.%f")[:-3]}Z  {msg}'
        with self.lock:
            print(line, flush=True)
            if not self.logf.closed:
                self.logf.write(line + '\n'); self.logf.flush()

    def save(self, cid, **kw):
        # own lock (not the log lock) + atomic temp->rename so a crash mid-write can't corrupt state
        with self.savelock:
            self.state.setdefault(cid, {}).update(kw)
            tmp = self.statef.with_suffix('.json.tmp')
            tmp.write_text(json.dumps(self.state, indent=1))
            os.replace(tmp, self.statef)

    def http(self, method, path, body=None, timeout=10):
        req = urllib.request.Request(API + path, data=json.dumps(body).encode() if body else None, method=method, headers=UA)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r: return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            try: return e.code, json.loads(e.read())
            except Exception: return e.code, {}

    def arm_beacon(self):
        """Create and arm the shared drand fetcher (races every relay, parks an early GET)."""
        self.beacon = fastpath.Beacon(self.round, self.t0)
        self.beacon.arm()

    def wait_q(self, cid, deadline):
        """Block until the beacon lands, then derive Q for cid. Shared signature across curves."""
        if self.beacon is None: self.arm_beacon()
        if not self.beacon.ev.wait(timeout=max(0.0, deadline - time.time())):
            raise TimeoutError(f'{cid}: beacon for round {self.round} not published')
        x, y = derive_q.derive_q(cid, self.round, self.beacon.sig, check=False)
        self.log(f'{cid}: Q derived (+{time.time()-self.t0:.3f}s, beacon {self.beacon.src[0]}/{self.beacon.src[1]})')
        return x, y, None

    def _timing(self, cid, tsend, solve_ms, rank):
        """Per-curve latency breakdown so a real drop is diagnosable: beacon offset,
        when our POST left the Mac, the server's solveMs, and the inferred server-side term
        (verify+stamp+origin leg) = solveMs - sent_ms. Written only on a successful submit."""
        try:
            bms = round(self.beacon.src[2] * 1e3) if (self.beacon and self.beacon.src) else None
            sent = round((tsend - self.t0) * 1e3)
            term = (solve_ms - sent) if solve_ms is not None else None
            rec = dict(cid=cid, round=self.round, beacon_ms=bms, sent_ms=sent,
                       server_solveMs=solve_ms, server_term_ms=term, rank=rank)
            with (self.dir / 'timing.jsonl').open('a') as f: f.write(json.dumps(rec) + '\n')
            self.log(f'{cid}: timing beacon+{bms}ms sent+{sent}ms solveMs={solve_ms} server_term≈{term}ms')
        except Exception as e:
            self.log(f'{cid}: timing log failed {e!r}')

    def submit(self, cid, C, Q, comp, d, compute_ms, prep=None):
        assert C.mul(d, C.G) == Q, 'recovered d does not match Q'
        msg = f'ecdlp.live|v1|{cid}|{self.round}|{HANDLE}'.encode()
        sig = prep.sign(d) if prep is not None else C.sign(d, msg)
        if self.dry:
            self.save(cid, d=hex(d), signature=sig, compute_ms=compute_ms)
            vb = dict(curve_id=cid, round=self.round, handle=HANDLE, signature_hex=sig)
            if comp is not None: vb['public_key_hex'] = comp
            st, r = self.http('POST', '/api/verify', vb)
            ok = (st == 200 and bool(r.get('valid')))
            if not ok: self.failed = True
            self.log(f'{cid}: DRY RUN, verify HTTP {st} -> valid={r.get("valid")} matches={r.get("matchesDailyChallengeKey")}'
                     + (f' error={r["error"]!r}' if r.get('error') else '')); return
        body = dict(curve_id=cid, round=self.round, handle=HANDLE, signature_hex=sig, compute_ms=int(compute_ms))
        if comp is not None: body['public_key_hex'] = comp
        payload = json.dumps(body).encode()
        conn = prep.conn if prep is not None else None
        stag = STAGGER_MS.get(cid, 0.0)
        if stag > 0.0:
            time.sleep(stag / 1000.0)
        save_first = cid in ('ecdlp-80', 'mnt4-126', 'mnt6-124')   # long compute: persist d BEFORE the first send
        if save_first: self.save(cid, d=hex(d), signature=sig, compute_ms=compute_ms)
        saved = save_first
        deadline = time.time() + 1800        # keep trying for 30 min: one 429/network blip must not lose a win
        attempt = 0
        while time.time() <= deadline:
            attempt += 1
            tsend = time.time()
            raw = None
            try:
                if conn is not None and attempt == 1:
                    st, raw, hdrs = conn.call('POST', '/api/submissions', payload)
                else:
                    st, r = self.http('POST', '/api/submissions', body, timeout=15); hdrs = {}
            except Exception as e:            # transport error: reconnect and ALWAYS back off (no tight loop)
                if not saved: self.save(cid, d=hex(d), signature=sig, compute_ms=compute_ms); saved = True
                if conn is not None:
                    try: conn.open()
                    except Exception: pass
                w = min(0.05 * 1.6 ** min(attempt, 10), 10.0) * random.uniform(0.7, 1.3)
                self.log(f'{cid}: submit error {e!r} (#{attempt}); backoff {w:.2f}s'); time.sleep(w); continue
            if not saved: self.save(cid, d=hex(d), signature=sig, compute_ms=compute_ms); saved = True
            if raw is not None:               # defensive parse: an HTML error page must not throw into retry
                try: r = json.loads(raw or b'{}')
                except ValueError: r = {}
            if st in (200, 201) and r.get('ok'):
                s = r['submission']
                self.log(f'{cid}: SUBMITTED id={s["id"]} rank={r.get("dailyRank")} solveMs={s["solveMs"]} firstBlood={r.get("isFirstBlood")}')
                self._timing(cid, tsend, s.get('solveMs'), r.get('dailyRank'))
                self.save(cid, submitted=True, rank=r.get('dailyRank'), solveMs=s['solveMs']); return
            if st == 409:
                err_s = str(r.get('error', '')).lower()
                if 'nonce' in err_s:
                    sig = C.sign(d, msg)
                    body['signature_hex'] = sig
                    payload = json.dumps(body).encode()
                    self.log(f'{cid}: reused_nonce 409; re-signing and retrying')
                    time.sleep(0.2); continue
                self.log(f'{cid}: already recorded; not retrying'); self.save(cid, submitted=True); return
            if st in (401, 403, 404):         # permanent client errors: don't hammer for 30 min
                self.failed = True
                self.log(f'{cid}: FATAL submit {st} {r}; not retrying'); return
            if st in (400, 422) and time.time() > self.t0 + 15:
                self.failed = True
                self.log(f'{cid}: FATAL submit {st} {r}; not retrying'); return
            # 400/422 within ~15s of the drop = pre_beacon_arrival or clock skew; retry.
            ra = None
            try: ra = float(hdrs.get('Retry-After')) if hdrs and hdrs.get('Retry-After') else None
            except (TypeError, ValueError): ra = None
            w = ra if ra else min(0.05 * 1.6 ** min(attempt, 10), 10.0)
            w *= random.uniform(0.7, 1.3)     # jitter so 5-6 curves don't retry in lockstep
            self.log(f'{cid}: submit HTTP {st} {r} (#{attempt}); backoff {w:.2f}s'); time.sleep(w)
        self.failed = True
        self.log(f'{cid}: SUBMIT DEADLINE EXCEEDED (d={hex(d)} saved); giving up')

    def solve_small(self, cid, deadline):
        prep = self.prep.get(cid); C = prep.C if prep else Curve(cid)
        x, y, comp = self.wait_q(cid, deadline); Q = (x, y)
        t = time.time()
        srv = self.servers.get(cid); d = None
        if srv and srv.p:
            try: d = srv.solve(x, y); how = 'precomputed table'
            except Exception as e: self.log(f'{cid}: table solver failed ({e!r}), falling back')
        if d is not None and C.mul(d, C.G) == Q: pass
        elif cid in ('ecdlp-36', 'ss-36'):
            d = C.bsgs(Q); how = 'BSGS'
        else:
            raise RuntimeError(f'{cid}: no working table solver (build bin/ and tables/ per docs/TABLES.md)')
        ms = (time.time() - t) * 1000
        self.log(f'{cid}: solved in {ms / 1000:.3f}s ({how}, +{time.time()-self.t0:.3f}s)')
        self.submit(cid, C, Q, comp, d, ms, prep=prep)

    def solve_gpu(self, cid, deadline):
        prep = self.prep.get(cid); C = prep.C if prep else Curve(cid)
        x, y, comp = self.wait_q(cid, deadline); Q = (x, y)
        srv = self.servers.get(cid); t = time.time()
        if srv and srv.p:
            self.log(f'{cid}: solving with precomputed GPU table')
            try:
                d = srv.solve(x, y)
                if C.mul(d, C.G) == Q:
                    ms = (time.time() - t) * 1000
                    self.log(f'{cid}: solved in {ms / 1000:.2f}s (precomputed table)')
                    self.submit(cid, C, Q, comp, d, ms, prep=prep); return
            except Exception as e:
                self.log(f'{cid}: table solver failed ({e!r})')
            srv.close()
        self.failed = True
        self.log(f'{cid}: no working GPU table solver; skipping (see docs/TABLES.md)')

    def setup(self, todo):
        """Pre-midnight work: per-curve ECDSA nonce + warm ecdlp.live connection, and arm the beacon.
        Call this BEFORE t0 so TLS handshakes and the n*G nonce multiply are off the hot path."""
        for cid in todo:
            try:
                self.prep[cid] = fastpath.Prep(Curve(cid), cid, self.round, HANDLE).open()
            except Exception as e:
                self.log(f'{cid}: prep/warm-conn failed {e!r} (will sign+submit the slow way)')
        self.arm_beacon()
        self._setup_done = True

    def go(self):
        todo = list(self.curves) if self.dry else [c for c in self.curves if not self.state.get(c, {}).get('submitted')]
        self.log(f'run {self.day} round {self.round} handle={HANDLE} curves={todo} dry={self.dry}')
        deadline = self.t0 + 86400 - 120
        if not getattr(self, '_setup_done', False): self.setup(todo)
        threads = []
        # Spawn the per-curve threads FIRST; each blocks on the shared beacon (~T+0.2s) and then
        # derives, solves, signs and submits in parallel. Starting them before the keep-alive pings
        # means a stalled ping can never delay the start of the race.
        smalls = [c for c in SMALL if c in todo]
        for cid in smalls:
            th = threading.Thread(target=self.guard, args=(self.solve_small, cid, deadline)); th.start(); threads.append(th)
        for cid in ('ecdlp-80', 'mnt4-126', 'mnt6-124'):
            if cid in todo:
                th = threading.Thread(target=self.guard, args=(self.solve_gpu, cid, deadline)); th.start(); threads.append(th)
        # keep-alive ping at ~T-3s, in PARALLEL per connection with a short deadline, so no submit
        # conn is cold at the drop AND a stalled ping can never collide with the submit.
        if self.t0 - time.time() > 0:
            time.sleep(max(0.0, self.t0 - 3.0 - time.time()))
            def ping_one(cid, w):
                old_to = w.timeout
                try:
                    w.timeout = 1.2
                    if w.c and w.c.sock: w.c.sock.settimeout(1.2)
                    w.call('GET', f'/api/curve/{cid}?t=ka_{int(time.time())}')
                except Exception as e:
                    self.log(f'{cid}: keep-alive ping failed {e!r}')
                finally:
                    w.timeout = old_to
                    if w.c and w.c.sock:
                        try: w.c.sock.settimeout(old_to)
                        except Exception: pass
            pts = [threading.Thread(target=ping_one, args=(c, self.prep[c].conn), daemon=True)
                   for c in todo if self.prep.get(c)]
            for t in pts: t.start()
            dl = time.time() + 1.5
            for t in pts: t.join(max(0.0, dl - time.time()))
        for th in threads: th.join()
        summary = ', '.join(f'{c}: rank {self.state.get(c, {}).get("rank", "-")}' for c in todo)
        self.log(f'finished: {summary}')
        notify(f'ecdlp {self.day}: {summary}')

    def guard(self, fn, *a):
        try: fn(*a)
        except Exception as e:
            self.failed = True
            self.log(f'ERROR in {fn.__name__}{a[:1]}: {e!r}')

def refresh_table80(curves, budget_s):
    """Sort the latest raw ECDLP-80 endpoints into pre80.bin, if worthwhile and there is time.
    budget_s caps the finalize so it can NEVER run through midnight (earlier it was
    unguarded with a 1800 s timeout right before the drop)."""
    raw, tbl = SSD_TABLES / 'pre80.raw', SSD_TABLES / 'pre80.bin'
    if 'ecdlp-80' not in curves or not raw.exists(): return
    n = raw.stat().st_size // 24
    if n < (1 << 26): print(f'pre80.raw has only {n} entries; not worth a table yet', flush=True); return
    if tbl.exists() and tbl.stat().st_mtime >= raw.stat().st_mtime: return
    if budget_s < 120:
        print(f'skipping pre80 finalize: only {budget_s:.0f}s to midnight', flush=True); return
    # finalize to a temp file and os.replace only on success, publishing table + sidecar together.
    t = time.time(); tmp = SSD_TABLES / 'pre80.bin.tmp'
    tmp_side = Path(str(tmp) + '.sidecar'); tbl_side = Path(str(tbl) + '.sidecar')
    try:
        r = subprocess.run([str(BIN / 'pre80'), 'finalize', str(raw), str(tmp)],
                           capture_output=True, text=True, timeout=min(budget_s - 90, 1800))
        if r.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
            if tmp_side.exists():
                os.replace(tmp_side, tbl_side)
            elif tbl_side.exists():
                tbl_side.unlink()
            os.replace(tmp, tbl)
            print(f'pre80 snapshot: {r.stderr.strip()} (exit 0, {time.time() - t:.0f}s)', flush=True)
        else:
            print(f'pre80 finalize failed (exit {r.returncode}); keeping existing table', flush=True)
    except subprocess.TimeoutExpired:
        print(f'pre80 finalize timed out after {time.time() - t:.0f}s; keeping existing table', flush=True)
    except Exception as e:
        print(f'pre80 finalize error {e!r}; keeping existing table', flush=True)
    finally:
        for p in (tmp, tmp_side):
            try: p.unlink()
            except FileNotFoundError: pass
            except Exception: pass

def notify(text):
    if sys.platform == 'darwin':
        subprocess.run(['osascript', '-e', f'display notification {json.dumps(text)} with title "ecdlp.live"'], capture_output=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--now', action='store_true', help="don't wait; solve today's (or --date) round now")
    ap.add_argument('--date'); ap.add_argument('--curves', default=','.join(ALL)); ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--rehearse', action='store_true', help='time the beacon/sign path against a live 3s round; submit nothing')
    a = ap.parse_args()
    curves = [c for c in a.curves.split(',') if c]
    global RUNNING
    RUNNING = list(curves)
    sys.setswitchinterval(0.0001)   # 100us GIL round-robin so parallel derive/sign/submit threads never stall at T0
    if a.rehearse:
        valid = [c for c in curves if c in derive_q.CURVES and c in ECDLP_CURVES]
        if not valid:
            sys.exit(f'no rehearsable curves in {curves!r} (supported: {",".join(ALL)})')
        fastpath.rehearse(valid); return
    bad = [c for c in curves if c not in ALL]
    if bad:
        sys.exit(f'unsupported curve(s) for daily.py: {",".join(bad)} (supported: {",".join(ALL)}; see README.md for ecdlp-96/bn-96/eccp-109)')
    if not re.fullmatch(r'[A-Za-z0-9_]{1,15}', HANDLE):
        sys.exit('set ECDLP_HANDLE to your ecdlp.live handle (1-15 of A-Z a-z 0-9 _; submissions are signed for it)')
    lockf = open(BASE / 'runner.lock', 'w')
    try: fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError: print('another runner is active'); return
    if sys.platform == 'darwin':
        subprocess.Popen(['caffeinate', '-i', '-w', str(os.getpid())])   # no idle sleep while we run
    servers = {}
    paused = False
    def cleanup():
        nonlocal cleaned
        if cleaned: return
        cleaned = True
        for s in servers.values(): s.close()
        if paused:
            subprocess.run(['pkill', '-CONT', '-x', 'pre80'], capture_output=True)
    def stop(*_):
        raise SystemExit(1)
    cleaned = False
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        if PAUSE_PRE80:   # opt-in: pause a background `pre80 build` to free the GPU; resumed at exit
            subprocess.run(['pkill', '-STOP', '-x', 'pre80'], capture_output=True)
            paused = True
        now = utcnow(); nxt = midnight((now + timedelta(days=1)).date())
        waiting = not a.now and not a.date and nxt - now < timedelta(minutes=80)
        refresh_table80(curves, (nxt.timestamp() - time.time()) if waiting else 1e9)
        for c in curves:
            servers[c] = PreServer(c)
        print('table solvers ready: ' + ', '.join(c for c, s in servers.items() if s.p), flush=True)
        if a.date: day = datetime.strptime(a.date, '%Y-%m-%d').date()
        elif waiting: day = nxt.date()
        else: day = now.date()
        run = Run(day, curves, a.dry_run); run.servers = servers
        if waiting:
            # build Prep (nonce + warm TLS) and arm the beacon BEFORE the drop, then wait out the last stretch
            todo = [c for c in curves if not run.state.get(c, {}).get('submitted')]
            print(f'waiting {run.t0 - time.time():.0f}s for {nxt.isoformat()} (warming connections at T-20s)', flush=True)
            while run.t0 - time.time() > 20: time.sleep(min(run.t0 - 20 - time.time(), 30))
            run.setup(todo)
            gc.collect(); gc.freeze(); gc.disable()   # zero GC pauses across the T0 hot path
        run.go()
    finally:
        cleanup()
        if 'run' in locals() and getattr(run, 'logf', None):
            with run.lock:
                try: run.logf.close()
                except Exception: pass
        try: lockf.close()
        except Exception: pass
    if run.failed:
        sys.exit(1)

if __name__ == '__main__': main()
