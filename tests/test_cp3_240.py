"""Unit tests for CP3-240 algebra, Tate pairing, and Conjugation polynomial."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "solvers" / "cp3_240"))

import cp3_algebra as c3  # noqa: E402
import gen_conj_poly as gcp  # noqa: E402
import solve_cp3 as s3  # noqa: E402


def test_cp3_algebra_selftest():
    c3.selftest()


def test_cp3_solver_selftest():
    s3.selftest()


def test_cp3_poly_file_valid():
    poly_path = ROOT / "solvers" / "cp3_240" / "cp3_240.poly"
    lines = [ln.strip() for ln in poly_path.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    kv = dict(ln.split(": ", 1) for ln in lines)
    assert int(kv["n"]) == c3.P
    f = [int(x) for x in kv["poly0"].split(",")]
    g = [int(x) for x in kv["poly1"].split(",")]
    assert len(f) == 7 and f[-1] == 1
    assert len(g) == 4 and g[-1] > 0
    # f(x) == 0 mod (g(x), P)
    rem = c3._poly_mod([c % c3.P for c in f], [c % c3.P for c in g], c3.P)
    assert not any(rem), "poly0 not divisible by poly1 mod P"
    assert gcp.is_irred_mod_p([c % c3.P for c in g], c3.P), "poly1 not irreducible mod P"
    assert gcp.is_irred_over_q_monic(f), "poly0 failed irreducibility check over Q"
