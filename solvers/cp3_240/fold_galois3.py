#!/usr/bin/env python3
"""Order-3 Galois (autom3.2: x -> -1 - 1/x) discrete-log relation & orbit helper for CP3-240.

Verified on CP3-240's Galois-3 Conjugation polynomial:
  sigma(x) = -1 - 1/x  ==  x^(P^2)  mod (g(x), P)
Therefore, for every prime ideal I = (q, r) on side 0 or side 1:
  log(sigma(I))   == OMEGA * log(I)       (mod R),  where OMEGA = P^2 mod R
  log(sigma^2(I)) == OMEGA_INV * log(I)   (mod R),  where OMEGA_INV = P mod R

Uses:
  1. Online descent / dlog table closure: triples the effective known-ideal table
     and cross-checks every recovered log against its Galois conjugates mod R.
  2. Optional 3x-smaller (9x-faster) Galois-folded BWC:
     Each canonical autom3.2g relation maps every ideal h to its orbit rep hrep
     with weight 1, OMEGA, or OMEGA^2 -> splits M into three small-integer matrices
     M = M0 + OMEGA * M1 + OMEGA^2 * M2 (all int32 entries, 3x smaller dimension).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import cp3_algebra as c3  # noqa: E402

P = c3.P
R = c3.R
OMEGA = pow(P, 2, R)      # eigenvalue of sigma(x) = -1 - 1/x on GF(p^3)
OMEGA_INV = P % R         # eigenvalue of sigma^2(x) = -1 / (x + 1)
assert (OMEGA * OMEGA_INV) % R == 1
assert pow(OMEGA, 3, R) == 1 and OMEGA != 1


def sigma_root(r: int, q: int) -> int:
    """Apply autom3.2 (x -> -1 - 1/x) to a root r in P^1(F_q) (using q for infinity)."""
    if r == q:
        return (q - 1) % q  # -1 - 0 = -1
    if r == 0:
        return q            # infinity
    return (-1 - pow(r, -1, q)) % q


def ideal_orbit(q: int, r: int) -> List[Tuple[int, int]]:
    """Return [(r, 1), (sigma(r), OMEGA), (sigma^2(r), OMEGA_INV)] for ideal (q, r)."""
    r1 = sigma_root(r, q)
    r2 = sigma_root(r1, q)
    return [(r, 1), (r1, OMEGA), (r2, OMEGA_INV)]


def close_dlog_table(logs: Dict[Tuple[int, int, int], int]) -> Tuple[int, int]:
    """Close a {(side, q, r): log} dict under autom3.2 and verify consistency mod R.

    Returns (added_count, mismatch_count).
    """
    added = 0
    mismatches = 0
    items = list(logs.items())
    for (side, q, r), val in items:
        if r < 0:  # skip special/rat markers
            continue
        for r_orb, mult in ideal_orbit(q, r)[1:]:
            key = (side, q, r_orb)
            expected = (val * mult) % R
            if key in logs:
                if logs[key] % R != expected:
                    mismatches += 1
            else:
                logs[key] = expected
                added += 1
    return added, mismatches


if __name__ == "__main__":
    # Quick self-test on prime q=101
    for r0 in (0, 1, 2, 17, 100, 101):
        r1 = sigma_root(r0, 101)
        r2 = sigma_root(r1, 101)
        r3 = sigma_root(r2, 101)
        assert r3 == r0, f"order-3 failed for r0={r0}: {r0}->{r1}->{r2}->{r3}"
    print(f"fold_galois3 selftest PASSED (OMEGA={hex(OMEGA)}, OMEGA_INV={hex(OMEGA_INV)})")
