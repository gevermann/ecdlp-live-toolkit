import os, sys, threading, inspect, re
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import descent_engine as de

ROOT = (1, 221803539219233, 5, 7)   # side-1 48b root like the replay
def mk(side, bits, i):
    return (side, (1 << (bits - 1)) + 2 * i + 1, 3, 5)

class Dlib:
    def __init__(self, responder, has_cuda=True):
        self.responder = responder; self.has_cuda = has_cuda; self.calls = []
    def stage5b_search(self, side, q, red, H, tg, tf, mpg, mpf, max_miss, max_cands=12, n_threads=1, max_ms=0):
        # recover W from red? we stash W via weighted_sq_lll monkeypatch
        W = red
        self.calls.append((side, q, W, max_miss))
        return self.responder(side, q, W, max_miss)

def make_solver(dlib):
    s = de.DescentSolver.__new__(de.DescentSolver)
    s.dlib = dlib; s.n_threads = 4; s.verbose = True
    s._lock = threading.RLock(); s._pool5b = None
    s.stats = {"nodes": 0, "max_depth": 0, "max_q_bits": 0, "t_5a": 0.0, "t_5b": 0.0, "t_5c": 0.0}
    s.extra_logs = {}
    s.get_vlog = lambda key: None
    return s

de.weighted_sq_lll = lambda q, wq, rq, W=256: W
de.m6.canon_orbit_c6 = lambda side, q, wq, rq: ((side, q, wq, rq), 0)

results = []
def check(name, cond, info=""):
    results.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name + (" | " + info if info else ""), flush=True)

# ---------- Test 1: depth-0 multi-W collection ----------
def run_root(collect=None):
    if collect is None: os.environ.pop("MNT6_5B_ROOT_COLLECT_W", None)
    else: os.environ["MNT6_5B_ROOT_COLLECT_W"] = str(collect)
    hard = [mk(0, 34, i) for i in range(4)]
    easy = [mk(0, 33, 10)]
    cand_map = {}
    def responder(side, q, W, mm):
        if q != ROOT[1]: return []
        if W == 64:
            out = []
            for i, nm in enumerate([3, 4, 4, 4, 3, 4]):
                c = ((i + 1, 0, 0), (0, 1, 0), nm, 0); cand_map[c[0]] = hard[:nm]; out.append(c)
            return out
        if W == 96:
            c = ((100, 0, 0), (0, 1, 0), 1, 0); cand_map[c[0]] = easy; return [c]
        return []
    d = Dlib(responder)
    s = make_solver(d)
    tried = []
    budgets = []
    def parse(canon_key, side, q, mpg, mpf, mtc, cands, ce):
        out = []
        for a, b, nm, _ in cands:
            miss = cand_map[tuple(a)]
            out.append(((len(miss) > 0, 0, len(miss), 0), a, b, [], [], 1, list(miss)))
        return out
    s._parse_cands_for_ideal = parse
    orig_desc = de.DescentSolver.descend_ideal
    child_keys = set(hard) | set(easy)
    def fake_child(self, key, depth=0, visiting=None, failed=None, force_descend=False, budget=None, cancel_event=None):
        if tuple(key) in child_keys:
            tried.append((tuple(key), budget[0] if budget else None))
            if budget is not None:
                budget[0] -= 1
            if tuple(key) in easy:
                return 1
            # hard child: burn the whole branch budget
            if budget is not None:
                budget[0] = 0
            raise de._BudgetExhausted()
        return orig_desc(self, key, depth, visiting, failed, force_descend, budget, cancel_event)
    de.DescentSolver.descend_ideal = fake_child
    # final combination uses tbl logs; stub it out
    de.m6.sm_contrib = lambda a, b, v: 0
    s.tbl = type("T", (), {"sm_vlogs": None})()
    s.put_vlog = lambda k, v: None
    s.get_vlog = lambda key: None
    try:
        val = de.DescentSolver.descend_ideal(s, ROOT, depth=0)
        err = None
    except Exception as e:
        val = None; err = e
    finally:
        de.DescentSolver.descend_ideal = orig_desc
    root_Ws = [c[2] for c in d.calls if c[1] == ROOT[1]]
    return val, err, root_Ws, tried, len(d.calls)

val, err, Ws, tried, ncalls = run_root()
print("new: root W searched:", Ws, " children tried (key bits, budget at entry):", [(k[1].bit_length(), b) for k, b in tried], "err", err)
check("Fix1 depth-0 collects W=64 and W=96 before descending", 64 in Ws and 96 in Ws)
check("Fix1 n_miss=1 candidate from W=96 tried first", len(tried) >= 1 and tried[0][0][1].bit_length() == 33, f"first child bits={tried[0][0][1].bit_length() if tried else None}")
check("Fix1 no n_miss>=3 branch descended", all(k[1].bit_length() == 33 for k, b in tried), f"children tried={len(tried)}")
check("Fix1 root solved", val is not None)

# budget for hard candidates: force no easy candidate at all -> hard candidates tried with budget 16
def run_hard_budget():
    os.environ.pop("MNT6_5B_ROOT_COLLECT_W", None)
    hard = [mk(0, 34, i) for i in range(4)]
    cand_map = {}
    def responder(side, q, W, mm):
        if q != ROOT[1]: return []
        c = ((W, 0, 0), (0, 1, 0), 3, 0); cand_map[c[0]] = hard[:3]; return [c]
    d = Dlib(responder); s = make_solver(d)
    tried = []
    def parse(canon_key, side, q, mpg, mpf, mtc, cands, ce):
        return [((1, 0, 3, 34), a, b, [], [], 1, list(cand_map[tuple(a)])) for a, b, nm, _ in cands]
    s._parse_cands_for_ideal = parse
    orig = de.DescentSolver.descend_ideal
    def fake_child(self, key, depth=0, visiting=None, failed=None, force_descend=False, budget=None, cancel_event=None):
        if tuple(key) in hard:
            tried.append(budget[0]); budget[0] = 0; raise de._BudgetExhausted()
        return orig(self, key, depth, visiting, failed, force_descend, budget, cancel_event)
    de.DescentSolver.descend_ideal = fake_child
    try:
        de.DescentSolver.descend_ideal(s, ROOT, depth=0)
    except Exception:
        pass
    finally:
        de.DescentSolver.descend_ideal = orig
    return tried
os.environ.pop("MNT6_5B_ROOT_HARD_BUDGET", None)
tb = run_hard_budget()
print("hard-branch budgets seen:", tb)
check("Fix1 n_miss>=3 root branch budget default 64 (tuned 2026-12-24, was 16)", len(tb) > 0 and all(b == 64 for b in tb))
os.environ["MNT6_5B_ROOT_HARD_BUDGET"] = "16"
tb = run_hard_budget()
check("Fix1 MNT6_5B_ROOT_HARD_BUDGET=16 honoured (old value)", len(tb) > 0 and all(b == 16 for b in tb))
os.environ.pop("MNT6_5B_ROOT_HARD_BUDGET", None)
os.environ["MNT6_5B_ROOT_HARD_BUDGET"] = "24"
tb = run_hard_budget()
check("Fix1 MNT6_5B_ROOT_HARD_BUDGET=24 honoured", len(tb) > 0 and all(b == 24 for b in tb))
os.environ.pop("MNT6_5B_ROOT_HARD_BUDGET", None)

# ---------- Test 2: leaf empty-W cap ----------
def run_leaf(cap=None, depth=5, success_on=None, side=0, bits=32):
    if cap is None: os.environ.pop("MNT6_5B_LEAF_EMPTY_CAP", None)
    else: os.environ["MNT6_5B_LEAF_EMPTY_CAP"] = str(cap)
    leaf = mk(side, bits, 77)
    def responder(s_, q, W, mm):
        if success_on is not None and len([c for c in d.calls]) >= success_on:
            return [((1, 0, 0), (0, 1, 0), 0, 0)]
        return []
    d = Dlib(responder); s = make_solver(d)
    s._parse_cands_for_ideal = lambda *a, **k: []
    try:
        de.DescentSolver.descend_ideal(s, leaf, depth=depth, budget=[50])
    except Exception as e:
        pass
    return len(d.calls), [c[3] for c in d.calls]

n, mms = run_leaf()
print("leaf default cap: searches", n)
check("Fix2 leaf stops after 3 consecutive empty W (default)", n == 3, f"searches={n}")
n, _ = run_leaf(cap=2)
check("Fix2 MNT6_5B_LEAF_EMPTY_CAP=2", n == 2, f"searches={n}")
n, _ = run_leaf(cap=0)
check("Fix2 cap=0 disables (full schedule)", n > 3, f"searches={n}")
n, _ = run_leaf(depth=2)
print("leaf depth2 default: searches", n)

# non-leaf side-1 small ideal unaffected by leaf cap
n, _ = run_leaf(side=1, bits=31, depth=1)
check("Fix2 cap only applies to side-0 <=33b leaves", n > 3, f"side-1 searches={n}")

# ---------- Test 3: depth-6 max_miss ----------
def run_d6(budget_left, env=None, side=0, bits=32):
    if env is None: os.environ.pop("MNT6_5B_D6_MAXMISS1", None)
    else: os.environ["MNT6_5B_D6_MAXMISS1"] = env
    os.environ.pop("MNT6_5B_LEAF_EMPTY_CAP", None)
    leaf = mk(side, bits, 78)
    d = Dlib(lambda *a: []); s = make_solver(d)
    try:
        de.DescentSolver.descend_ideal(s, leaf, depth=6, budget=None if budget_left is None else [budget_left])
    except Exception:
        pass
    return sorted(set(c[3] for c in d.calls))

m = run_d6(20)
check("Fix2b depth-6 max_miss=1 when budget allows", m == [1], f"max_miss={m}")
m = run_d6(2)
check("Fix2b depth-6 keeps max_miss=0 when budget < 4", m == [0], f"max_miss={m}")
m = run_d6(20, env="0")
check("Fix2b MNT6_5B_D6_MAXMISS1=0 restores old behaviour", m == [0], f"max_miss={m}")
m = run_d6(20, side=0, bits=36)
check("Fix2b depth-6 non-leaf side-0 36b max_miss=1", m == [1], f"max_miss={m}")
m = run_d6(20, side=1, bits=31)
check("Fix2b depth-6 side-1 31b max_miss=1", m == [1], f"max_miss={m}")

# depth-5 leaf still capped at max_miss<=1 (unchanged)
def run_d5():
    leaf = mk(0, 32, 79)
    d = Dlib(lambda *a: []); s = make_solver(d)
    try: de.DescentSolver.descend_ideal(s, leaf, depth=5, budget=[20])
    except Exception: pass
    return sorted(set(c[3] for c in d.calls))
check("depth-5 leaf max_miss unchanged (<=1)", all(x <= 1 for x in run_d5()))


# ---------- Test 4 (tuned 2026-12-24): depth-0 pooling keeps scanning while best n_miss >= 3 ----------
def run_pool(plan, collect=None):
    """plan: {W: [(n_miss, [child_bits...]), ...]} for the root; returns (root W searched, pooled order printed)."""
    if collect is None: os.environ.pop("MNT6_5B_ROOT_COLLECT_W", None)
    else: os.environ["MNT6_5B_ROOT_COLLECT_W"] = str(collect)
    cand_map = {}
    ctr = [0]
    def responder(side, q, W, mm):
        if q != ROOT[1]: return []
        out = []
        for nm, bits in plan.get(W, []):
            ctr[0] += 1
            c = ((ctr[0], 0, 0), (0, 1, 0), nm, 0)
            cand_map[tuple(c[0])] = [mk(0, b, 100 * ctr[0] + j) for j, b in enumerate(bits)]
            out.append(c)
        return out
    d = Dlib(responder); s = make_solver(d)
    def parse(canon_key, side, q, mpg, mpf, mtc, cands, ce):
        return [((1, 0, nm, 0), a, b, [], [], 1, list(cand_map[tuple(a)])) for a, b, nm, _ in cands]
    s._parse_cands_for_ideal = parse
    tried = []
    orig = de.DescentSolver.descend_ideal
    kids = {}
    for lst in cand_map.values():
        pass
    def fake_child(self, key, depth=0, visiting=None, failed=None, force_descend=False, budget=None, cancel_event=None):
        if tuple(key)[1] != ROOT[1] and depth >= 1 and tuple(key)[2:] == (3, 5):
            tried.append((tuple(key), budget[0] if budget else None))
            raise RuntimeError("mock child fail")
        return orig(self, key, depth, visiting, failed, force_descend, budget, cancel_event)
    de.DescentSolver.descend_ideal = fake_child
    import io, contextlib
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            de.DescentSolver.descend_ideal(s, ROOT, depth=0)
    except Exception:
        pass
    finally:
        de.DescentSolver.descend_ideal = orig
    root_Ws = [int(m.group(1)) for l in buf.getvalue().splitlines()
               for m in [re.search(r"\[5b d=0\] \(1, 48b q=\d+\) W=(\d+) .*\[collect", l)] if m]
    pooled_line = [l for l in buf.getvalue().splitlines() if "pooled" in l and "d=0" in l]
    return root_Ws, pooled_line, tried

SCHED48 = None
_s = make_solver(Dlib(lambda *a: []))
SCHED48 = [e[0] for e in _s._box_schedule(1, 48, 0)]
print("side-1 48b root schedule W order:", SCHED48)

# 55b-like: first 5 W give only n_miss>=3, a later W (6th) gives n_miss=1
plan = {SCHED48[0]: [(5, [40, 41, 42, 43, 44])], SCHED48[3]: [(4, [37, 41, 44, 45])],
        SCHED48[5]: [(1, [33])]}
Ws, pl, tried = run_pool(plan)
print("pool hard-only first5:", Ws, pl)
check("pool: continues past 5 W when best n_miss>=3", len(Ws) >= 6 and SCHED48[5] in Ws, f"Ws={Ws}")
check("pool: stops as soon as n_miss<=1 found", Ws[-1] == SCHED48[5], f"Ws={Ws}")
check("pool: n_miss=1 candidate (child 33b) tried first",
      len(tried) > 0 and tried[0][0][1].bit_length() == 33, f"first={tried[0][0][1].bit_length() if tried else None}b")

# no candidates at all in first 5 W -> keep scanning
plan = {SCHED48[6]: [(2, [36, 37])]}
Ws, pl, tried = run_pool(plan)
print("pool empty first5:", Ws, pl)
check("pool: continues past 5 W when nothing pooled yet", len(Ws) >= 7, f"Ws={Ws}")
check("pool: stops at W#5+ when n_miss<=2 pooled", Ws[-1] == SCHED48[6] or len(Ws) == len(SCHED48), f"Ws={Ws}")

# best n_miss==2 within first 5 W -> stop after 5 (unchanged behaviour)
plan = {SCHED48[1]: [(2, [36, 37])], SCHED48[7]: [(1, [30])]}
Ws, pl, tried = run_pool(plan)
print("pool n_miss=2 in first5:", Ws)
check("pool: stops after 5 W when best n_miss==2 (unchanged)", len(Ws) == min(5, len(SCHED48)), f"Ws={Ws}")

# n_miss<=1 in first W -> stop immediately
plan = {SCHED48[0]: [(1, [33])], SCHED48[1]: [(0, [])]}
Ws, pl, tried = run_pool(plan)
check("pool: stops early on n_miss<=1 (unchanged)", len(Ws) == 1, f"Ws={Ws}")

# sorting: n_miss ascending, then max child bits ascending
plan = {SCHED48[0]: [(2, [30, 51]), (3, [20, 21, 22]), (2, [36, 37]), (1, [45])], SCHED48[1]: [(2, [40, 41])]}
Ws, pl, tried = run_pool(plan)
order = [t[0][1].bit_length() for t in tried]
print("pool sort tried child bits:", order, pl)
# every candidate fails -> all children tried in candidate order; first child of each candidate marks it
check("pool sort: n_miss asc, then max child bits asc (1:45; 2:36/37 before 2:30/51; then 3:20/21/22)",
      order[:4] == [45, 36, 30, 20], f"order={order}")

# ---------- Test 5 (tuned 2026-12-24): default side-0 leaf W order ----------
def leaf_ws(env=None, depth=1):
    if env is None: os.environ.pop("MNT6_5B_S0_LEAF_W_ORDER", None)
    else: os.environ["MNT6_5B_S0_LEAF_W_ORDER"] = env
    os.environ["MNT6_5B_LEAF_EMPTY_CAP"] = "0"
    leaf = mk(0, 32, 91)
    d = Dlib(lambda *a: []); s = make_solver(d)
    try: de.DescentSolver.descend_ideal(s, leaf, depth=depth, budget=[50])
    except Exception: pass
    os.environ.pop("MNT6_5B_LEAF_EMPTY_CAP", None)
    os.environ.pop("MNT6_5B_S0_LEAF_W_ORDER", None)
    return [c[2] for c in d.calls]
w = leaf_ws()
print("side-0 leaf W order (default):", w)
check("s0 leaf default W order starts 2,4,16,32,64", w[:5] == [2, 4, 16, 32, 64], f"W={w}")
w = leaf_ws(env="default")
check("s0 leaf MNT6_5B_S0_LEAF_W_ORDER=default restores raw order 2,32,4,...", w[:3] == [2, 32, 4], f"W={w}")
w = leaf_ws(env="1,3,2")
check("s0 leaf explicit MNT6_5B_S0_LEAF_W_ORDER honoured", w[:3] == [1, 3, 2], f"W={w}")

# ---------- signatures ----------
for fn, want in [
    ("descend_ideal", "(self, ideal_key: 'tuple[int, int, int, int]', depth: 'int' = 0, visiting: 'Optional[set]' = None, failed: 'Optional[dict]' = None, force_descend: 'bool' = False, budget: 'Optional[list]' = None, cancel_event: 'Optional[threading.Event]' = None) -> 'int'"),
]:
    got = str(inspect.signature(getattr(de.DescentSolver, fn)))
    check(f"signature {fn} unchanged", got == want, got)
import importlib.util, subprocess
# Reference = descent_engine.py as committed in 4f3ca6d (PR branch before these optimizations).
try:
    import subprocess as _sp
    src_old = _sp.check_output(["git", "show", "4f3ca6d:solvers/mnt6_124/mmap_descent/descent_engine.py"],
                               cwd=os.path.dirname(os.path.abspath(__file__)), stderr=_sp.DEVNULL).decode()
except Exception:
    src_old = None
with open(HERE / "descent_engine.py") as _f:
    src_new = _f.read()
import re
def sigs(src):
    return re.findall(r"^\s*def (\w+)\((.*?)\)(?:\s*->\s*[^:]+)?:", src, re.S | re.M)
if src_old is None:
    print("SKIP signature comparison against 4f3ca6d (git history not available)")
else:
    so, sn = dict(sigs(src_old)), dict(sigs(src_new))
    # Intentional Stage 5a tuning changed only the default arguments of these two functions
    # (max_p_bits 70->60 / max_rounds 200->400, and max_p_bits 58->60 / cof_lim_bits 235->335).
    # _log_kf_deg3_u gained optional timeout_s / stagnation_timeout_s for suspended-split resume.
    expected_default_changes = {"find_initial_split", "stage5a_kf_split", "_log_kf_deg3_u"}
    changed = [k for k in so if so[k] != sn.get(k) and k not in expected_default_changes]
    check("all pre-existing function signatures unchanged", not changed, f"changed={changed}; new={[k for k in sn if k not in so]}")
check("Stage 5a easy-win defaults still present", "0.925" in src_new and "MNT6_5A_EXTRA60_BASES" in src_new)

passed = sum(ok for _, ok in results)
total = len(results)
print("SUMMARY:", passed, "/", total, "passed")
if passed != total:
    sys.exit(1)
