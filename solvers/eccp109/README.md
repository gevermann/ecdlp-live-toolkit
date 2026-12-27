# `solvers/eccp109` — ECCp-109 & secp112r1 (`-DW109_R116`, `15+1` WarpSpec)

CUDA and CPU distributed Pollard's rho solver for **Certicom `ECCp-109`** (`params/eccp109.txt`) and **`secp112r1`** (`params/secp112r1.txt`), plus `dpserver109` and the 1 GiB 256-bit Blocked Bloom Filter (`mkfilter109`).

## Key Performance Numbers (`sm_120`, 500 W RTX 5090, `r = 8192`)

| Curve | Kernel | `Gsteps/s` | Regs / Spills | Notes |
|---|---|---:|---|---|
| `eccp-109` | `coop` (`k_pwalk_coop_noa_109`, `--no-a`) | `24.41–24.50` | `66` / `224 B` stack | Kaliski almost-inverse baseline |
| `eccp-109` | **WarpSpec (`--no-a --ws`, PR #93)** | **`30.24`** (`28s`) | **`102` / `0`** | `97.5 KiB <= 99 KiB` SMEM, 2-phase `sh_comm[5]` |
| `secp112r1` | **WarpSpec (`--no-a --ws`, PR #93)** | **`29.86`** | `102` / `0` | Same `15+1` double-buffered kernel |

Bit-exact `-DW109_R116` walk parity matches the published `21.8 Psteps` HF Bloom filter (`step_digest = d5fededd6918362f`, `dpb = 25`, `step_bits = 13`, `cyc_period = 2048`, `cyc_lag = 12`). See [docs/ARCHITECTURE.md](../../docs/ARCHITECTURE.md) §3.1 for the full ablation table.

## Host Build & Test (No GPU)

```bash
make -C solvers/eccp109 test
```

## CUDA Build & Validation (`SM=120` RTX 5090, `SM=89` RTX 4090)

```bash
nvcc -O3 -std=c++17 -arch=sm_120 -DW109_R116 -I solvers/eccp109/src \
  solvers/eccp109/src/rho109.cu -o solvers/eccp109/rho109 -lpthread
./solvers/eccp109/rho109 fieldtest solvers/eccp109/params/eccp109.txt
./solvers/eccp109/rho109 selftest  solvers/eccp109/params/eccp109.txt --dpb 16 --no-a --ws
./solvers/eccp109/rho109 bench     solvers/eccp109/params/eccp109.txt --dpb 25 --no-a --ws
```

To run `secp112r1`, pass `solvers/eccp109/params/secp112r1.txt` instead. Requirements for `--ws`: `--no-a`, `dpb >= 16`, `PRE_W=14`, `PRE_T % 480 == 0` (default `81600/14/1024`, `PRE_IT <= 4096`).

## Shard Pooling & Bloom Filter

- Always pick a random 64-bit `--seed` (increment `--epoch` on restarts) so walks are 100% disjoint.
- Build/verify a 1 GiB blocked Bloom filter with `./solvers/eccp109/mkfilter109`.
- Verify untrusted shards with `./solvers/eccp109/dpserver109 verify` before merging.
