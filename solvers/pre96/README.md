# `solvers/pre96` — `ecdlp-96` ($p = 2^{96} - 17$)

Bernstein–Lange precomputed Pollard's rho solver for **`ecdlp-96`** ($p = 2^{96} - 17$), walk-identical between the CPU reference (`field96_host.inc` / `pre96_host.inc`) and the CUDA kernel (`pre96.cu` + `pre96_field32.cuh`).

## Architecture (PR #94)

- **Word-aligned `3×32` PTX Crandall arithmetic (`pre96_field32.cuh`):** 20-instruction pure 32-bit `mul.lo/hi` + `mad/madc` `fmul32` (zero `.reg .u64`, zero extra temps), branchless `red1_32`, `crandall_fold96` Fold 3, `fadd32`, `fsub32`, and `kinv96_t` post-loop shift.
- **Cooperative `block_inv96`:** 128-thread product-tree batch inversion (1 Kaliski `kinv96_t` per warp-0 lane).
- **Fixed `fe32` defaults (PR #94):** `build` defaults to `T=262144, W=8, it=128` (`NW=2^21`, `pwalk32<8,2>`) and `serve` defaults to `T=130560, W=8` (`NW=1,044,480`, `k_serve96_32<8,2>`). Passing `W` outside `{4, 8}` or `T % 128 != 0` prints a stderr warning and falls back to the legacy `4×24` kernel.

## Host Build & Test (No GPU)

```bash
make -C solvers/pre96 test inccheck
python3 formal/verify_field_ptx.py   # bit-exact PTX simulator check for pre96_field32.cuh
```

## CUDA Build & Usage

```bash
make -C solvers/pre96 cuda SM=120
./solvers/pre96/pre96 fieldtest 0
./solvers/pre96/pre96 bench 0 8      # compares legacy_4x24 vs fe32_block_inv96
./solvers/pre96/pre96 selftest 0
./solvers/pre96/pre96 build out.raw sess.state 31 0
./solvers/pre96/pre96 finalize out.raw table.bin
./solvers/pre96/pre96 serve table.bin --devs 0 --T 130560 --W 8
```

> **Note:** Pre-PR #94 RTX 5090 `bench` measured `29.57 Gsteps/s` (`W=8`). The PR #94 PTX rewrite is compiled by CI (`sm_89`/`sm_120`) and simulator-verified, and has not yet been re-benchmarked on live GPU hardware.
