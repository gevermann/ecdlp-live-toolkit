# `bls12_184` — Orbit-Batch & 4-Step 58-Bit NTT Solver

Self-contained C++20 implementation for `bls12-184` pairing-field arithmetic (`fp184.hpp`, `pairing184.hpp`), 7-prime 58-bit signed lazy Barrett 4-step Stockham NTT (`ntt62.hpp`, `poly_crt.hpp`), Frobenius BSGS / orbit solver (`frob_bsgs.hpp`, `orbit_solver.hpp`), and disk-backed collision bucket sorting (`bucket_sort.hpp`).

## Build & Test
```bash
make -C solvers/bls12_184 all test
python3 tests/test_bls12_184.py --quick
```

Pass `PAIRING_CURVES_JSON=/path/to/pairing_curves.json` optionally to cross-check curve constants against an external JSON file; otherwise the test suite runs completely standalone with stdlib Python 3.9+.
