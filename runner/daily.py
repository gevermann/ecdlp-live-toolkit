#!/usr/bin/env python3
"""ecdlp.live daily runner: wait for 00:00 UTC, derive the new keys, solve ecdlp-36/52/64/80 and
ss-36/52/68 from precomputed tables, submit each on success.

Usage: ECDLP_HANDLE=<handle> daily.py [--now] [--date YYYY-MM-DD] [--curves ecdlp-36,...] [--dry-run]
       daily.py --rehearse [--curves ...]
  default: if the next UTC midnight is < 80 min away, wait for it and solve the new day;
           otherwise catch up on today's unsolved curves (e.g. after the machine slept through midnight).
"""
import argparse, fcntl, gc, json, math, os, queue, random, re, shlex, signal, subprocess, sys, threading, time, urllib.request, urllib.error
from datetime import datetime, timedelta, timezone
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ecdlp import ALL_CURVES as ECDLP_ALL_CURVES, Curve, CURVES as ECDLP_CURVES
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
SUPPORTED_CURVES = set(derive_q.ALL_CURVES) & set(ECDLP_ALL_CURVES)
BUILTIN_SERVE_CURVES = frozenset({
    'ecdlp-36', 'ecdlp-52', 'ecdlp-64', 'ecdlp-80', 'ecdlp-96',
    'ss-36', 'ss-52', 'ss-68', 'ss-128', 'ss-192', 'ss-224', 'ss-256', 'ss-320',
    'char3-97', 'char3-163', 'bn-96', 'mnt4-126', 'mnt6-124', 'cp3-240',
})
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

# Latency-ordered Q derivation priority at T0: tiny curves first so they never contend on the GIL
# with 128-bit Tonelli-Shanks / STNFS curves.
DERIVE_ORDER = (
    'ecdlp-36', 'ss-36', 'ecdlp-52', 'ss-52', 'ss-68', 'ecdlp-64', 'ecdlp-80',
    'ss-128', 'ss-192', 'ss-224', 'ss-256', 'ss-320',
    'char3-97', 'char3-163', 'bn-96', 'ecdlp-96',
    'mnt4-126', 'mnt6-124', 'cp3-240',
)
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

def _find_exe(name, *fallbacks):
    cand = BIN / name
    if cand.exists():
        return cand
    for fb in fallbacks:
        p = Path(fb)
        if p.exists():
            return p
    return None


def _first_existing(*candidates):
    for c in candidates:
        if not c:
            continue
        p = Path(c)
        if p.exists():
            return p
    return None


def _parse_solve_response(line, base):
    s = (line or '').strip()
    if not s:
        raise EOFError('solver exited without response')
    if s.startswith('ERROR') or s.lower() == 'error':
        raise RuntimeError(s)
    if s.startswith('SOLVED '):
        parts = s.split()
        if len(parts) < 2:
            raise ValueError(f'malformed SOLVED line: {s!r}')
        tok = parts[1]
        return int(tok, 0) if tok.startswith(('0x', '0X')) else int(tok, base)
    if s.startswith(('0x', '0X')):
        return int(s, 16)
    return int(s, base)


class PreServer:
    """Persistent solver process: loads its table/FB up front, then solves 'Qx Qy' lines from stdin."""
    def _is_ready_line(self, s):
        ready_prefix = getattr(self, 'ready_prefix', 'ready')
        if isinstance(ready_prefix, tuple):
            return any((s == 'ready' if pfx == 'ready' else s.startswith(pfx)) for pfx in ready_prefix)
        if ready_prefix == 'ready':
            return s == 'ready'
        return s.startswith(ready_prefix)

    def _wait_ready(self, name, timeout=180.0):
        deadline = time.monotonic() + timeout
        allow_preamble = getattr(self, 'allow_preamble', False)
        last_line = None
        timed_out = False
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                timed_out = True
                break
            out = [None]
            def _rd():
                try: out[0] = self.p.stdout.readline()
                except Exception: out[0] = ''
            t = threading.Thread(target=_rd, daemon=True)
            t.start()
            try:
                t.join(rem)
            except BaseException:
                self.close(stdout_busy=t.is_alive())
                raise
            if t.is_alive():
                timed_out = True
                break
            raw = out[0]
            if not raw:
                last_line = ''
                break
            s = raw.strip()
            last_line = s
            if self._is_ready_line(s):
                return
            if not allow_preamble:
                break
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
        print(f'{name}: solver failed to start ready={last_line!r} timeout={timed_out} {err_tail}', flush=True)
        self.close(stdout_busy=timed_out)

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

    def __init__(self, cid, cmd=None):
        self.p = None
        self.errf = None
        self._lock = threading.Lock()
        self.base = 10 if cid in SMALL else 16
        self.hex_prefix = cid in ('ss-128', 'ss-192', 'ss-224', 'ss-256', 'ss-320', 'cp3-240')
        self.ready_prefix = 'ready'
        self.allow_preamble = False
        if cmd is not None:
            argv = shlex.split(cmd) if isinstance(cmd, str) else list(cmd)
            if not argv:
                raise ValueError(f'{cid}: empty --curve-cmd')
            self.ready_prefix = '[SERVE] ready' if cid.startswith('char3-') else ('ready', '[SERVE] ready')
            self.allow_preamble = True
            self._spawn(cid.replace('-', '_'), argv)
            return
        if cid == 'mnt4-126':
            script = BASE.parent / 'solvers' / 'mnt4_126' / 'solve_mnt4.py'
            table = Path(os.environ['MNT4_TABLE']) if os.environ.get('MNT4_TABLE') else (SSD_TABLES / 'mnt4_126_fb_logs.bin')
            if not (script.exists() and table.exists()): return
            extra = shlex.split(os.environ['MNT4_ARGS']) if os.environ.get('MNT4_ARGS') else []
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
            extra = shlex.split(os.environ['MNT6_ARGS']) if os.environ.get('MNT6_ARGS') else []
            self.base = 16
            self._spawn('mnt6_124', [sys.executable, str(script), 'serve', '--table-dir', str(table_dir)] + extra)
            return
        if cid == 'ecdlp-96':
            exe = _find_exe('pre96', BASE.parent / 'solvers' / 'pre96' / 'pre96')
            table = Path(os.environ['PRE96_TABLE']) if os.environ.get('PRE96_TABLE') else (SSD_TABLES / 'pre96.bin')
            if not (exe and table.exists()): return
            extra = shlex.split(os.environ['PRE96_ARGS']) if os.environ.get('PRE96_ARGS') else []
            self.base = 16
            self._spawn('pre96', [str(exe), 'serve', str(table)] + extra)
            return
        if cid in ('char3-97', 'char3-163'):
            bits = cid.split('-')[1]
            exe = _find_exe(f'solve_char3_{bits}', BASE.parent / 'solvers' / 'char3' / f'solve_char3_{bits}')
            fb = _first_existing(
                os.environ.get(f'CHAR3_{bits}_FB'),
                SSD_TABLES / f'fb_char3_{bits}.bin',
                BASE.parent / 'solvers' / 'char3' / f'fb_char3_{bits}.bin',
            )
            if not (exe and fb): return
            extra = shlex.split(os.environ[f'CHAR3_{bits}_ARGS']) if os.environ.get(f'CHAR3_{bits}_ARGS') else []
            self.base = 16
            self.ready_prefix = '[SERVE] ready'
            self.allow_preamble = True
            self._spawn(f'char3_{bits}', [str(exe), '--fb', str(fb), '--serve'] + extra)
            return
        if cid == 'ss-128':
            script = BASE.parent / 'solvers' / 'ss_128' / 'solve_ss128.py'
            table = _first_existing(os.environ.get('SS128_TABLE'), SSD_TABLES / 'ss128.bin', SSD_TABLES / 'ss128_fb.bin')
            if not (script.exists() and table): return
            extra = shlex.split(os.environ['SS128_ARGS']) if os.environ.get('SS128_ARGS') else []
            self.base = 16
            self.hex_prefix = True
            self.allow_preamble = True
            self._spawn('ss_128', [sys.executable, str(script), '--serve', '--table', str(table)] + extra)
            return
        if cid in ('ss-192', 'ss-224', 'ss-256', 'ss-320'):
            bits = cid.split('-')[1]
            script = BASE.parent / 'solvers' / 'ss_k2' / 'solve_ss_k2.py'
            table = _first_existing(
                os.environ.get(f'SS{bits}_TABLE'),
                SSD_TABLES / f'ss{bits}_fb.bin',
                SSD_TABLES / f'ss{bits}.bin',
                SSD_TABLES / f'ss_{bits}.bin',
            )
            poly = _first_existing(
                os.environ.get(f'SS{bits}_POLY'),
                SSD_TABLES / f'ss{bits}_conj42_even.poly',
                BASE.parent / 'solvers' / 'ss_k2' / 'polys' / f'ss{bits}_conj42_even.poly',
                BASE.parent / 'solvers' / 'ss_k2' / f'ss{bits}.poly',
            )
            if not (script.exists() and table and poly): return
            extra = shlex.split(os.environ[f'SS{bits}_ARGS']) if os.environ.get(f'SS{bits}_ARGS') else []
            self.base = 16
            self.hex_prefix = True
            self.allow_preamble = True
            self._spawn(f'ss_{bits}', [sys.executable, str(script), 'serve', '--table', str(table), '--poly', str(poly)] + extra)
            return
        if cid == 'bn-96':
            exe = _find_exe('bn96_cc', BASE.parent / 'solvers' / 'bn96' / 'bn96_cc')
            if not exe: return
            extra = shlex.split(os.environ['BN96_ARGS']) if os.environ.get('BN96_ARGS') else []
            self.base = 16
            self.allow_preamble = True
            self._spawn('bn96_cc', [str(exe), '--serve'] + extra)
            return
        if cid == 'cp3-240':
            script = BASE.parent / 'solvers' / 'cp3_240' / 'solve_cp3.py'
            logs = _first_existing(os.environ.get('CP3_LOGS'), SSD_TABLES / 'cp3_240_logs.bin', SSD_TABLES / 'cp3_240.bin')
            cado_build = _first_existing(
                os.environ.get('CP3_CADO_BUILD'),
                os.environ.get('CADO_BUILD'),
                BASE.parent / 'solvers' / 'cp3_240' / 'cado-build',
            )
            if not (script.exists() and logs and cado_build): return
            extra = shlex.split(os.environ['CP3_ARGS']) if os.environ.get('CP3_ARGS') else []
            self.base = 16
            self.hex_prefix = True
            self.allow_preamble = True
            self._spawn('cp3_240', [sys.executable, str(script), '--serve', '--logs', str(logs), '--cado-build', str(cado_build)] + extra)
            return
        if cid not in ('ecdlp-36', 'ecdlp-52', 'ecdlp-64', 'ecdlp-80', 'ss-36', 'ss-52', 'ss-68'):
            return
        bits = cid.split('-')[1]
        if not bits.isdigit():
            return
        name = f'pre{bits}' if cid.startswith('ecdlp') else f'pre_ss{bits}'; exe = BIN / name
        override = None   # bound in both branches: nice_fn below reads it
        if bits == '80':   # GPU table solver, table via PRE80_TABLE override or tables/pre80.bin
            table = Path(os.environ['PRE80_TABLE']) if os.environ.get('PRE80_TABLE') else (SSD_TABLES / 'pre80.bin')
            args = shlex.split(os.environ['PRE80_ARGS']) if os.environ.get('PRE80_ARGS') else []
            env, self.base = {'PRE80_METAL': os.environ.get('PRE80_METAL', str(BASE.parent / 'solvers' / 'pre80' / 'pre80.metal'))}, 16
        else:
            table = SSD_TABLES / f'{name}.bin'
            override = os.environ.get(f'{name.upper()}_ARGS')  # PRE64_ARGS, PRE_SS68_ARGS, ...
            args = shlex.split(override) if override else [str(small_threads(cid))]
            env, self.base = {}, 10
        if not (exe.exists() and table.exists()): return
        # Yield to the tiny curves' first milliseconds. Both heavy curves, or ss-68's un-niced
        # threads would preempt the niced threads of the curve we are #1 on.
        nice_fn = _nice10 if (cid in HEAVY and not override) else None
        self._spawn(name, [str(exe), 'serve', str(table)] + args,
                    env={**os.environ, **env}, preexec_fn=nice_fn)
    def solve(self, x, y):
        req = f'0x{x:x} 0x{y:x}\n' if getattr(self, 'hex_prefix', False) else f'{x:x} {y:x}\n'
        self.p.stdin.write(req); self.p.stdin.flush()
        return _parse_solve_response(self.p.stdout.readline(), getattr(self, 'base', 10))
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
        self._log_q = queue.SimpleQueue()
        self._log_q_lock = threading.Lock()
        self._log_stop = object()
        self._log_thread = threading.Thread(target=self._log_writer, args=(self._log_q,), daemon=True)
        self._log_thread.start()
        self.servers = {}
        self.beacon = None; self.prep = {}; self._setup_done = False; self.failed = False
        self.savelock = threading.Lock()
        self.clock_offset_s = None
        self._q_lock = threading.Lock()
        self._q_events = {}
        self._q_order = []
        self._q_values = {}
        self._q_errors = {}
        self._q_error = None
        self._ping_lock = threading.Lock()
        self._ping_states = {}

    def _emit_log_line(self, item):
        with self.lock:
            try:
                print(item, flush=True)
            except OSError:
                pass
            if not self.logf.closed:
                try:
                    self.logf.write(item + '\n'); self.logf.flush()
                except (OSError, ValueError):
                    pass

    def _log_writer(self, lq):
        while True:
            item = lq.get()
            if item is self._log_stop:
                return
            self._emit_log_line(item)

    def close_logs(self):
        qlk = getattr(self, '_log_q_lock', None)
        if qlk is not None:
            with qlk:
                lq = getattr(self, '_log_q', None)
                self._log_q = None
        else:
            lq = getattr(self, '_log_q', None)
            self._log_q = None
        if lq is not None:
            th = getattr(self, '_log_thread', None)
            if th is not None and th.is_alive():
                lq.put(self._log_stop)
                th.join(timeout=2.0)
            while not lq.empty():
                try:
                    rem = lq.get_nowait()
                except Exception:
                    break
                if rem is not self._log_stop:
                    self._emit_log_line(rem)
        with self.lock:
            if not self.logf.closed:
                try: self.logf.close()
                except Exception: pass

    def log(self, msg):
        line = f'{utcnow().strftime("%H:%M:%S.%f")[:-3]}Z  {msg}'
        qlk = getattr(self, '_log_q_lock', None)
        if qlk is not None:
            with qlk:
                lq = getattr(self, '_log_q', None)
                th = getattr(self, '_log_thread', None)
                if lq is not None and th is not None and th.is_alive():
                    lq.put(line)
                    return
        self._emit_log_line(line)

    def save(self, cid, **kw):
        # own lock (not the log lock) + atomic temp->rename so a crash mid-write can't corrupt state
        with self.savelock:
            self.state.setdefault(cid, {}).update(kw)
            tmp = self.statef.with_suffix('.json.tmp')
            tmp.write_text(json.dumps(self.state, indent=1))
            os.replace(tmp, self.statef)

    def _http_call(self, method, path, body=None, timeout=10):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(API + path, data=data, method=method, headers=UA)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read() or b'{}'
                try:
                    parsed = json.loads(raw)
                    return r.status, (parsed if isinstance(parsed, dict) else {}), r.headers
                except ValueError:
                    return r.status, {}, r.headers
        except urllib.error.HTTPError as e:
            try:
                parsed = json.loads(e.read() or b'{}')
                return e.code, (parsed if isinstance(parsed, dict) else {}), e.headers
            except Exception:
                return e.code, {}, e.headers
            finally:
                e.close()

    def http(self, method, path, body=None, timeout=10):
        st, r, _hdrs = self._http_call(method, path, body=body, timeout=timeout)
        return st, r

    def calibrate_clock(self):
        if self.clock_offset_s is not None:
            return self.clock_offset_s
        try:
            off, info = fastpath.measure_ntp_offset(timeout=0.8)
            self.clock_offset_s = float(off)
            if info.get('warn'):
                self.log(f'clock: {info["warn"]} (offset={off*1e3:+.2f}ms)')
            elif info.get('samples'):
                self.log(f'clock: NTP offset={off*1e3:+.2f}ms ({len(info["samples"])} samples)')
        except Exception as e:
            self.clock_offset_s = 0.0
            self.log(f'clock: NTP check failed {e!r}; using 0.0ms')
        return self.clock_offset_s

    def arm_beacon(self):
        """Create and arm the shared drand fetcher (races every relay, parks an early GET)."""
        off = self.calibrate_clock()
        self.beacon = fastpath.Beacon(self.round, self.t0, clock_offset_s=off)
        self.beacon.arm()

    def _prepare_q_events(self, todo, deadline):
        with self._q_lock:
            self._q_order = [c for c in DERIVE_ORDER if c in todo] + [c for c in todo if c not in DERIVE_ORDER]
            self._q_events = {c: threading.Event() for c in self._q_order}
            self._q_values = {}
            self._q_errors = {}
            self._q_error = None
        threading.Thread(target=self._dispatch_qs, args=(deadline,), daemon=True).start()

    def _dispatch_qs(self, deadline):
        try:
            if self.beacon is None:
                self.arm_beacon()
            if not self.beacon.ev.wait(timeout=max(0.0, deadline - time.time())):
                self._q_error = TimeoutError(f'beacon for round {self.round} not published')
            else:
                msg = derive_q.round_message(self.round, self.beacon.sig)
                for c in self._q_order:
                    try:
                        self._q_values[c] = derive_q.derive_q_from_msg(c, msg, check=False)
                    except Exception as e:
                        self._q_errors[c] = e
                    finally:
                        self._q_events[c].set()
                return
        except Exception as e:
            self._q_error = e
        for ev in self._q_events.values():
            ev.set()

    def wait_q(self, cid, deadline):
        """Block until the beacon lands, then derive Q for cid. Shared signature across curves."""
        if self.beacon is None: self.arm_beacon()
        ev = self._q_events.get(cid)
        if ev is not None:
            if not ev.wait(timeout=max(0.0, deadline - time.time())):
                raise TimeoutError(f'{cid}: beacon for round {self.round} not published')
            if self._q_error is not None:
                raise self._q_error
            if cid in self._q_errors:
                raise self._q_errors[cid]
            x, y = self._q_values[cid]
        else:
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

    def submit(self, cid, C, Q, comp, d, compute_ms, prep=None, verified=False):
        if not verified:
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
        conn = self._detach_active_ping(cid, prep) if prep is not None else None
        stag = STAGGER_MS.get(cid, 0.0)
        if stag > 0.0:
            time.sleep(stag / 1000.0)
        save_first = cid not in SMALL   # long compute: persist d BEFORE the first send
        if save_first: self.save(cid, d=hex(d), signature=sig, compute_ms=compute_ms)
        saved = save_first
        deadline = time.monotonic() + 1800   # keep trying for 30 min: one 429/network blip must not lose a win
        drop_t0 = self.beacon.t0 if self.beacon else (self.t0 - (self.clock_offset_s or 0.0))
        cutoff_mono = time.monotonic() + ((drop_t0 + 15.0) - time.time())
        attempt = 0
        while time.monotonic() <= deadline:
            attempt += 1
            tsend = time.time()
            raw = None
            try:
                if conn is not None:
                    st, raw, hdrs = conn.call('POST', '/api/submissions', payload)
                else:
                    st, r, hdrs = self._http_call('POST', '/api/submissions', body, timeout=15)
            except Exception as e:            # transport error: Warm.call handles reconnect on next try; ALWAYS back off
                if not saved: self.save(cid, d=hex(d), signature=sig, compute_ms=compute_ms); saved = True
                w = min(0.05 * 1.6 ** min(attempt, 10), 10.0) * random.uniform(0.7, 1.3)
                self.log(f'{cid}: submit error {e!r} (#{attempt}); backoff {w:.2f}s'); time.sleep(w); continue
            if not saved: self.save(cid, d=hex(d), signature=sig, compute_ms=compute_ms); saved = True
            if raw is not None:               # defensive parse: an HTML error page or non-dict JSON must not throw into retry
                try:
                    parsed = json.loads(raw or b'{}')
                    r = parsed if isinstance(parsed, dict) else {}
                except ValueError:
                    r = {}
            if st in (200, 201) and r.get('ok'):
                s = r.get('submission') or {}
                sid, sms = s.get('id'), s.get('solveMs')
                self.log(f'{cid}: SUBMITTED id={sid} rank={r.get("dailyRank")} solveMs={sms} firstBlood={r.get("isFirstBlood")}')
                self._timing(cid, tsend, sms, r.get('dailyRank'))
                self.save(cid, submitted=True, rank=r.get('dailyRank'), solveMs=sms); return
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
            if st in (400, 422) and time.monotonic() > cutoff_mono:
                self.failed = True
                self.log(f'{cid}: FATAL submit {st} {r}; not retrying'); return
            # 400/422 within ~15s of the drop = pre_beacon_arrival or clock skew; retry.
            ra = None
            try:
                raw_ra = float(hdrs.get('Retry-After')) if hdrs and hdrs.get('Retry-After') else None
                if raw_ra is not None and math.isfinite(raw_ra) and raw_ra > 0.0:
                    ra = min(max(raw_ra, 0.05), 60.0)
            except (TypeError, ValueError):
                ra = None
            rem = max(0.0, deadline - time.monotonic())
            w = ra if ra is not None else min(0.05 * 1.6 ** min(attempt, 10), 10.0)
            w = min(max(w * random.uniform(0.7, 1.3), 0.0), 60.0, rem)  # jitter so 5-6 curves don't retry in lockstep
            self.log(f'{cid}: submit HTTP {st} {r} (#{attempt}); backoff {w:.2f}s'); time.sleep(w)
        self.failed = True
        self.log(f'{cid}: SUBMIT DEADLINE EXCEEDED (d={hex(d)} saved); giving up')

    def solve_small(self, cid, deadline):
        prep = self.prep.get(cid); C = prep.C if prep else Curve(cid)
        x, y, comp = self.wait_q(cid, deadline); Q = (x, y)
        t = time.time()
        srv = self.servers.get(cid); d = None; verified = False
        if srv and srv.p:
            try: d = srv.solve(x, y); how = 'precomputed table'
            except Exception as e: self.log(f'{cid}: table solver failed ({e!r}), falling back')
        if d is not None and C.mul(d, C.G) == Q: verified = True
        elif cid in ('ecdlp-36', 'ss-36'):
            d = C.bsgs(Q); how = 'BSGS'
        else:
            raise RuntimeError(f'{cid}: no working table solver (build bin/ and tables/ per docs/TABLES.md)')
        ms = (time.time() - t) * 1000
        self.log(f'{cid}: solved in {ms / 1000:.3f}s ({how}, +{time.time()-self.t0:.3f}s)')
        self.submit(cid, C, Q, comp, d, ms, prep=prep, verified=verified)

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
                    self.submit(cid, C, Q, comp, d, ms, prep=prep, verified=True); return
                self.log(f'{cid}: table solver returned invalid d (d*G != Q)')
            except Exception as e:
                self.log(f'{cid}: table solver failed ({e!r})')
            srv.close()
        self.failed = True
        self.log(f'{cid}: no working GPU table solver; skipping (see docs/TABLES.md)')

    def setup(self, todo):
        """Pre-midnight work: per-curve ECDSA nonce + warm ecdlp.live connection, and arm the beacon.
        Call this BEFORE t0 so TLS handshakes and the n*G nonce multiply are off the hot path."""
        self.calibrate_clock()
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
        self._prepare_q_events(todo, deadline)
        threads = []
        # Spawn the per-curve threads FIRST; each blocks on the shared beacon (~T+0.2s) and then
        # derives, solves, signs and submits in parallel. Starting them before the keep-alive pings
        # means a stalled ping can never delay the start of the race.
        smalls = [c for c in SMALL if c in todo]
        for cid in smalls:
            th = threading.Thread(target=self.guard, args=(self.solve_small, cid, deadline), daemon=True); th.start(); threads.append(th)
        for cid in todo:
            if cid not in SMALL:
                th = threading.Thread(target=self.guard, args=(self.solve_gpu, cid, deadline), daemon=True); th.start(); threads.append(th)
        # keep-alive ping at ~T-3s, in PARALLEL per connection with a short deadline, so no submit
        # conn is cold at the drop AND a stalled ping can never collide with the submit.
        drop_t0 = self.beacon.t0 if self.beacon else self.t0
        if drop_t0 - time.time() > 0.5:
            if not (self.beacon and self.beacon.ev.wait(timeout=max(0.0, drop_t0 - 3.0 - time.time()))):
                if drop_t0 - time.time() > 0.5 and not (self.beacon and self.beacon.ev.is_set()):
                    def ping_one(cid, w, st):
                        try:
                            w.call('GET', f'/api/curve/{cid}?t=ka_{int(time.time())}', timeout=1.2)
                        except Exception as e:
                            self.log(f'{cid}: keep-alive ping failed {e!r}')
                        finally:
                            should_close = False
                            with st['lk']:
                                st['done'] = True
                                if st['detached']:
                                    should_close = True
                            if should_close:
                                try: w.close()
                                except Exception: pass
                    pts = []
                    with self._ping_lock:
                        if not (self.beacon and self.beacon.ev.is_set()):
                            for c in todo:
                                p = self.prep.get(c)
                                if p and p.conn is not None:
                                    st = {'lk': threading.Lock(), 'done': False, 'detached': False}
                                    self._ping_states[c] = st
                                    t = threading.Thread(target=ping_one, args=(c, p.conn, st), daemon=True)
                                    t.start()
                                    pts.append((c, p, st, t))
                    dl = min(time.time() + 1.5, max(time.time(), drop_t0 - 0.25))
                    for c, p, st, t in pts:
                        t.join(max(0.0, dl - time.time()))
                        detached_now = False
                        with st['lk']:
                            if not st['done'] and not st['detached']:
                                st['detached'] = True
                                p.conn = fastpath.Warm('ecdlp.live')
                                detached_now = True
                        if detached_now:
                            self.log(f'{c}: keep-alive ping timed out; detached stalled conn')
        for th in threads:
            while th.is_alive():
                th.join(0.2)
        summary = ', '.join(f'{c}: rank {self.state.get(c, {}).get("rank", "-")}' for c in todo)
        self.log(f'finished: {summary}')
        notify(f'ecdlp {self.day}: {summary}')

    def _detach_active_ping(self, cid, prep):
        with self._ping_lock:
            st = self._ping_states.get(cid)
        if st is not None:
            detached_now = False
            with st['lk']:
                if not st['done'] and not st['detached']:
                    st['detached'] = True
                    prep.conn = fastpath.Warm('ecdlp.live')
                    detached_now = True
            if detached_now:
                self.log(f'{cid}: detached in-flight keep-alive conn before submit')
        return prep.conn

    def guard(self, fn, *a):
        try: fn(*a)
        except Exception as e:
            self.failed = True
            self.log(f'ERROR in {fn.__name__}{a[:1]}: {e!r}')

def refresh_table80(curves, budget_s):
    """Sort the latest raw ECDLP-80 endpoints into pre80.bin, if worthwhile and there is time.
    budget_s caps the finalize so it can NEVER run through midnight (earlier it was
    unguarded with a 1800 s timeout right before the drop)."""
    raw = SSD_TABLES / 'pre80.raw'
    tbl = Path(os.environ['PRE80_TABLE']) if os.environ.get('PRE80_TABLE') else (SSD_TABLES / 'pre80.bin')
    if 'ecdlp-80' not in curves or not raw.exists(): return
    n = raw.stat().st_size // 24
    if n < (1 << 26): print(f'pre80.raw has only {n} entries; not worth a table yet', flush=True); return
    if tbl.exists() and tbl.stat().st_mtime >= raw.stat().st_mtime: return
    if budget_s < 120:
        print(f'skipping pre80 finalize: only {budget_s:.0f}s to midnight', flush=True); return
    # finalize to a temp file in the same directory/filesystem as tbl (avoiding EXDEV with PRE80_TABLE)
    t = time.time(); tmp = Path(str(tbl) + '.tmp')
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
    ap.add_argument('--curve-cmd', action='append', default=[], metavar='CURVE=CMD',
                    help='override/register persistent --serve solver command for CURVE')
    a = ap.parse_args()
    curves = [c for c in a.curves.split(',') if c]
    global RUNNING
    RUNNING = list(curves)
    sys.setswitchinterval(0.0001)   # 100us GIL round-robin so parallel derive/sign/submit threads never stall at T0
    if a.rehearse:
        valid = [c for c in curves if c in derive_q.ALL_CURVES and c in ECDLP_ALL_CURVES]
        if not valid:
            sys.exit(f'no rehearsable curves in {curves!r} (supported: {",".join(sorted(SUPPORTED_CURVES))})')
        fastpath.rehearse(valid); return
    bad = [c for c in curves if c not in SUPPORTED_CURVES]
    if bad:
        sys.exit(f'unsupported curve(s) for daily.py: {",".join(bad)} (supported: {",".join(sorted(SUPPORTED_CURVES))})')
    curve_cmds = {}
    for spec in a.curve_cmd:
        if '=' not in spec:
            sys.exit(f'invalid --curve-cmd {spec!r} (expected CURVE=CMD)')
        cid_k, cmd_v = spec.split('=', 1)
        cid_k = cid_k.strip()
        cmd_s = cmd_v.strip()
        if cid_k not in SUPPORTED_CURVES or not cmd_s:
            sys.exit(f'invalid --curve-cmd {spec!r}')
        try:
            argv = shlex.split(cmd_s)
        except ValueError as e:
            sys.exit(f'invalid --curve-cmd {spec!r}: {e}')
        if not argv:
            sys.exit(f'invalid --curve-cmd {spec!r}: empty command')
        curve_cmds[cid_k] = argv
    unwired = [c for c in curves if c not in BUILTIN_SERVE_CURVES and c not in curve_cmds]
    if unwired:
        sys.exit(
            f'curve(s) have no built-in daily.py launcher and no --curve-cmd: {",".join(unwired)} '
            f'(built-in: {",".join(sorted(BUILTIN_SERVE_CURVES))})'
        )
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
            servers[c] = PreServer(c, cmd=curve_cmds.get(c))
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
            run.close_logs()
        try: lockf.close()
        except Exception: pass
    if run.failed:
        sys.exit(1)

if __name__ == '__main__': main()
