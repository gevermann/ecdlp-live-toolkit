# `solvers/pre80` — `ecdlp-80` ($p = 2^{80} - 65$)

Multi-GPU CUDA (and experimental macOS Metal) Bernstein–Lange precomputed Pollard's rho solver for **`ecdlp-80`** ($p = 2^{80} - 65$, `a = -3`).

## Highlights

- **3×32-bit inline PTX Crandall arithmetic** (`2^80 ≡ 65 mod p`) + dedicated 6-product `fsqr`.
- **Product-tree `block_inv80` + Kaliski `kinv_t`:** 128-thread block-cooperative batch inversion (4 dependent `fmul`s instead of 8).
- **12-byte `(full_x, scalar)` sidecar:** Cuts replay latency from `~50 ms` to `~6 ms` mean (single 50 ns RAM lookup replaces full table-trail replay).
- **Verified RTX 5090 numbers (`sm_120`, 600 W):** `60.32 Gsteps/s` `bench` (`PRE80_T=87040 PRE80_W=4`, 0 spills), `27.9 Gsteps/s` `build`, **`67.5 ms` mean `selftest`** on `8× RTX 5090` with sidecar. See [docs/ARCHITECTURE.md](../../docs/ARCHITECTURE.md) §2.

## CUDA Build & Run

```bash
nvcc -O3 -std=c++17 -arch=sm_120 -I solvers/pre80 solvers/pre80/pre80.cu -o runner/bin/pre80 -lpthread
./runner/bin/pre80 fieldtest 0
./runner/bin/pre80 bench 0
./runner/bin/pre80 build raw.bin 0 1 0
./runner/bin/pre80 finalize raw.bin pre80.bin
./runner/bin/pre80 selftest pre80.bin --devs 0
./runner/bin/pre80 serve pre80.bin --devs 0,1,2,3 --T 87040 --W 4
```

## Experimental macOS Metal Port

```bash
clang -O3 -fobjc-arc -framework Metal -framework Foundation \
  -I solvers/pre80 solvers/pre80/pre80.m -o runner/bin/pre80
```
