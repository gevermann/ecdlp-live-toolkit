# `cp3_240` — 2D Conjugation NFS Siever & Colab/HF Runner

**Status:** `CP3-240` was solved on `ecdlp.live` by `zkgbo` on `2026-12-21`. This directory is preserved because the v4 CPU/CUDA 2D Conjugation NFS siever and resumable Hugging Face / Colab G4 runner are reusable for future NFS targets.

## Key Components
- **Reusable v4 siever:** `las_common.h`, `las_gpu_kernels.h`, `las_gpu.cu`, `las_cpu.cpp`, `test_gpu_emu.cpp`, `Makefile`
- **Resumable HF + Colab G4 orchestration:** `sieve_gpu_hf.py`, `colab_g4_supervisor.py`, `test_colab_g4_runner.py`
- **Analysis & Galois-3 tooling:** `analyze_rels.py`, `fold_galois3.py`, `expand_galois3.py`, `cp3_algebra.py`, `solve_cp3.py`, `init_split_sieve.c`, `run_cado_dlp.sh`
- **Legacy / CP3-240-specific:** `cp3_240.poly`, `sieve_cp3.py` (CADO `las` wrapper), `gen_conj_poly.py`, `check_excess_lpb30.py` (superseded by `analyze_rels.py`)

## Build & Test
```bash
make -C solvers/cp3_240 all test       # las_cpu + GPU emulation + Python runner tests
make -C solvers/cp3_240 gpu SM=120     # CUDA v4 siever (SM=89 for Ada, SM=120 for Blackwell)
make -C solvers/cp3_240 init-split     # optional GMP/OpenMP initial-splitting helper for solve_cp3.py
```

## Data-Table Compatibility Invariants
- Keep `cp3_240.poly` unchanged for all archived HF and local shards.
- Keep HF path bucketing (`<hf_subdir>/q{bucket_m:04d}m/`), `sieved_q_ranges.json`, both legacy and `I`-tagged `.rels.gz` filename patterns, canonical CADO relation lines, and `CP3FB02`/`CP3FB03`/`CP3FB04` binary log headers backward compatible.
- `colab_g4_supervisor.py:BUNDLE_FILES` lists the exact files staged to Colab VMs; update it if splitting headers.
- Keep all 10 overflow fields (`coarse=` ... `tasks=`) in `las_gpu.cu`'s stderr summary line in sync with `sieve_gpu_hf.py:_OV_COUNTS_RE`.
