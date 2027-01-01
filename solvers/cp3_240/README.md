# `cp3_240` — 2D Conjugation NFS Siever & Solver (`cp3-240`)

`cp3-240` is a 240-bit Cocks–Pinch pairing-friendly curve ($k = 3$, 720-bit target field $\mathbb{F}_{p^3}$) on [ecdlp.live](https://ecdlp.live). To crack it, this solver uses the **2D Conjugation Number Field Sieve (NFS)**: it finds millions of small polynomial pairs whose norms split completely into prime ideals, combines them to solve for virtual logarithms, and then runs an online individual-log descent for each target key. Beyond `cp3-240`, its high-speed CPU/CUDA v4 lattice sievers (`las_cpu` and `las_gpu`) are reused by `ss_k2` (`ss-128`..`ss-320`), `ss384`, and `ss512`.

> **Jargon Guide (First-Use Definitions):** **NFS** (*Number Field Sieve*); **Special-Q** (picking a prime ideal $q$ and sieving its sublattice to find smooth pairs); **LPB / MFB** (*Large Prime Bound / Maximum Factor Bits* for relation cofactoring); **ECM** (*Elliptic-Curve Method* integer factorization); **LLL** (*Lenstra–Lenstra–Lovász* lattice basis reduction, used here in Stage-5A 6D rational reconstruction and Guillevic deg-5 splitting); **Galois `autom3.2g`** (order-3 symmetry $x \mapsto -1 - 1/x$ cutting work by $3\times$); **`autom2-neg`** (order-2 symmetry $x \mapsto -x$ used by `ss_k2`/`ss384`/`ss512`); and **HF** (*Hugging Face* dataset shard storage).

---

## Live Standings (`2027-01-01`)

- **Live `ecdlp.live` #1:** **`292,088 ms` (`4.87 m`)** by **`hellkama_eu`** (`2026-12-22`, writeup: [hellkama.eu/cp3-240](https://hellkama.eu/cp3-240)).
- **First solver / #3:** **`zkgbo`** (first `cp3-240` solve on `2026-12-21`, ESP-32 #3).
- Archived HF canonical `autom3.2g` dataset holds `125.5M` rows (~49% of full closure).

---

## Key Components & Upgrades

- **Persistent `las_cpu --serve` (`las_cpu.cpp`, `las_engine.hpp`):** Keeps factor-base tables resident across special-q stdin queries (`ready` / `SQ side=.. q=..` / `DONE`), eliminating process startup overhead during online descent.
- **Native C++/GMP 6D LLL (`cp3_fast.cpp` -> `libcp3_fast.{so,dylib}`):** Accelerates `solve_cp3.py` Stage-5A 6D rational reconstruction (`CP3_NO_FAST=1` selects pure-Python fallback).
- **Online solver (`solve_cp3.py --serve --logs <path> --cado-build <dir>`):** Preserves the persistent `ready` / `<qx> <qy>` -> `<d_hex>` protocol and integrates with [`runner/daily.py`](../../runner/daily.py).
- **Reusable v4 sievers & orchestration:** `las_common.h`, `las_gpu_kernels.h`, `las_gpu.cu`, `test_gpu_emu.cpp`, `init_split_sieve.c` (Cantor–Zassenhaus root finding), `sieve_gpu_hf.py`, `colab_g4_supervisor.py`, `analyze_rels.py`, `fold_galois3.py`, `expand_galois3.py`.

---

## Build & Verification

- **Host-verified (`make -C solvers/cp3_240 test` & `python3 tests/test_cp3_240.py`):** Runs `las_cpu --self-test` (including 192-bit `cofac_split_u192`), `test_gpu_emu` (`6/6` suites), `test_cp3_fast` (when GMP is installed), `test_colab_g4_runner.py` (`15/15`), and `tests/test_cp3_240.py` (`9/9`).
- **`nvcc`-CI-compiled:** `las_gpu.cu` compiled on `sm_89` and `sm_120`.

```bash
make -C solvers/cp3_240 all test       # las_cpu, libcp3_fast (if GMP present), test_gpu_emu, runner tests
python3 tests/test_cp3_240.py          # stdlib algebra, non-monic resultant, CP3FB03 & Galois-3 checks
make -C solvers/cp3_240 gpu SM=120     # CUDA v4 siever (SM=89 Ada, SM=120 Blackwell)
make -C solvers/cp3_240 init-split     # optional GMP/OpenMP initial-splitting helper
```

## Data-Table Compatibility Invariants
- Preserve `cp3_240.poly`, `<hf_subdir>/q{bucket_m:04d}m/` bucketing, `sieved_q_ranges.json`, `CP3FB02`/`CP3FB03`/`CP3FB04` log headers, `colab_g4_supervisor.py:BUNDLE_FILES`, and `las_gpu.cu`'s 10 `coarse=...tasks=` overflow summary fields.
