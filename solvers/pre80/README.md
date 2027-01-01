# `solvers/pre80` — `ecdlp-80` ($p = 2^{80} - 65$)

`ecdlp-80` is an 80-bit generic prime elliptic-curve challenge on [ecdlp.live](https://ecdlp.live). At 80 bits, solving from scratch takes ~1 trillion steps, so precomputing a `25.7 GB` checkpoint table (`3.21B` **distinguished points**) ahead of time lets a multi-GPU rig find a match in **~100 milliseconds** at midnight. This directory contains the CUDA GPU solver (which currently holds the **`330 ms`** all-time #1 record on `ecdlp.live`) alongside an experimental macOS Metal port.

> **Jargon Guide (First-Use Definitions):** **Pollard's rho** (random-walk collision search); **DP** (*Distinguished Point*, saved walk checkpoint); **PTX** (*Parallel Thread Execution*, NVIDIA GPU assembly); **Crandall prime** ($p = 2^{80} - 65$, allowing fast shift-add modular reduction); **Kaliski `kinv_t`** (binary extended-GCD modular inversion); **Product-Tree `block_inv80`** (128-thread cooperative batch inversion using 4 dependent multiplies instead of 8); **WarpSpec** (`15+1` GPU warp specialization); and **Sidecar** (matched `38.5 GB` `12 B/entry` file storing the missing 8 bits of `x` and exact scalar `a` to skip host table-trail replay).

---

## Live Standings (`2027-01-01`) & Measured Performance

- **Live `ecdlp.live` #1:** **`330 ms`** wall (`105 ms` compute) by **`odinfree`** (`2026-12-26`, `vast-8x5090-fl pre80-6gpu` — **toolkit holds #1**).
- **Live GPU-benchmarked (RTX 5090 `sm_120`, 600 W):** **`70.69 Gsteps/s`** (`15+1` WarpSpec default `W=8, T=81600`), `60.32 Gsteps/s` (`legacy W=4, T=87040`), `27.9 Gsteps/s` `build` (`T=65536, W=4`), and **`67.5 ms` mean `selftest`** across 8× RTX 5090s with sidecar (`~50 ms -> ~6 ms` replay).
- **Host-verified (macOS Metal):** `pre80.m` + `pre80.metal` compiles with `clang -fobjc-arc` in CI and passes `selftest` boundary checks (`MAXLEN` & `Dx==nx` guards).
- **`nvcc`-CI-compiled:** `pre80.cu` compiled on `sm_89` and `sm_120` in CI.

---

## CUDA Build & Run

See [docs/TABLES.md](../../docs/TABLES.md) §2 for downloading the matched `pre_ecdlp80_24gb_sc.bin` + `.sidecar` pair or building shards across GPUs.

```bash
nvcc -O3 -std=c++17 -arch=sm_120 -I solvers/pre80 solvers/pre80/pre80.cu -o runner/bin/pre80 -lpthread
./runner/bin/pre80 fieldtest 0
./runner/bin/pre80 bench 0
./runner/bin/pre80 build raw.bin 0 1 0
./runner/bin/pre80 finalize raw.bin pre80.bin
./runner/bin/pre80 selftest pre80.bin --devs 0
./runner/bin/pre80 serve pre80.bin --devs 0,1,2,3 --T 81600 --W 8
```
*(WarpSpec `k_serve80_ws` activates only when `PRE80_WS=1` [default], `T % 480 == 0`, and `W in {4, 6, 8}`, e.g. `--T 81600 --W 8`. Passing `--T 87040 --W 4` uses legacy `k_serve80` because `87040 % 480 != 0`.)*

## Experimental macOS Metal Port

```bash
clang -O3 -fobjc-arc -framework Metal -framework Foundation \
  -I solvers/pre80 solvers/pre80/pre80.m -o runner/bin/pre80
```
*(The Metal port takes positional `serve <table> [T] [W]` and uses `PRE80_METAL` to locate `pre80.metal`.)*
