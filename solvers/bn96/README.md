# `solvers/bn96` — `bn-96` (6-Fold GLV Pollard's Rho)

CUDA and CPU distributed Pollard's rho solver for **`bn-96`** (`a = 0`, `3 | (p - 1)`, `3 | (n - 1)`, 6-fold GLV + negation equivalence class), built around `-DW109_R96` 3-limb PTX CIOS Montgomery arithmetic.

> **Note:** `solvers/bn96/` originated as a fork of `solvers/eccp109/` and has diverged (`-DW109_R96` vs `-DW109_R116`). Always build each directory separately.

## Host Build & Test (No GPU)

```bash
make -C solvers/bn96 test
```

## CUDA Build & Midnight Submitter

```bash
nvcc -O3 -std=c++17 -arch=sm_120 -DW109_R96 -I solvers/bn96/src \
  solvers/bn96/src/rho109.cu -o solvers/bn96/rho109 -lpthread
python3 solvers/bn96/submit_bn96.py --help
```

This solver produced a verified live `bn-96` solve in **`217.7 s`** wall-clock (with a `22.4 GiB`, `1.0B` DP table).
