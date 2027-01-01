# `solvers/eccp109` — ECCp-109 & secp112r1 (`-DW109_R116`, `15+1` WarpSpec)

CUDA and CPU distributed Pollard's rho solver for **Certicom `ECCp-109`** (`params/eccp109.txt`) and **`secp112r1`** (`params/secp112r1.txt`), plus `dpserver109`, the fast-replay `hitwatch109` collision watcher (`fastinv109.h`, PR #110), and the 256-bit Blocked Bloom Filter (`mkfilter109`, currently `8.0 GiB` / `113.99 Psteps` on HF).

## Live Record (`2027-01-01`, First Blood & AT #1)

- **`jeff_gunnar` (`jok2000 + gunnar`):** **[proof #4367](https://ecdlp.live/proof/4367)** (round `35319412`, `d = 0x18ec6f7aecfed9a53d74f215d6e1`, `solveMs = 3,008,583` = **`50m 08.6s`**, `32× RTX 5090` + `110.82 Psteps` HF table; prior record was `7.54 h`). Its `32` `.dp16` shards (`94.5M` DPs, `+3.17 Psteps`) are folded into `pre_eccp109_114p_8g.bf`.

## Key Performance Numbers (`sm_120`, 500 W RTX 5090, `r = 8192`)

| Curve | Kernel | `Gsteps/s` | Regs / Spills | Notes |
|---|---|---:|---|---|
| `eccp-109` | `coop` (`k_pwalk_coop_noa_109`, `--no-a`) | `24.41–24.50` | `66` / `224 B` stack | Kaliski almost-inverse baseline |
| `eccp-109` | WarpSpec (`--no-a --ws`, PR #93) | `30.24` (`28s`) | `102` / `0` | `97.5 KiB <= 99 KiB` SMEM, 2-phase `sh_comm[5]` |
| `eccp-109` | **WarpSpec `K_REG=3` (`--no-a --ws`, PR #108)** | **`32.67`** (`+2.14%` vs `31.99`) | **`116` / `0`** | `55.0 KiB <= 64 KiB` carveout (`~73 KiB` L1 for `MXY`), `sh_comm[10]` |
| `secp112r1` | **WarpSpec `K_REG=3` (`--no-a --ws`, PR #108)** | **`32.13`** (`+2.09%` vs `31.47`) | **`116` / `0`** | Same `15+1` double-buffered kernel (PR #93 was `29.86`) |

Bit-exact `-DW109_R116` walk parity matches the published **`113.99 Psteps` HF Bloom filter (`pre_eccp109_114p_8g.bf`, `3.397B` DPs, `8.0 GiB`, `0.0386%` FPR, `0/140,032` FN)** as well as `pre_eccp109_110p_8g.bf` (`8.0 GiB`, `110.82 Psteps`, `0.0330%` FPR), `pre_eccp109_merged.bf` (`4.0 GiB`, `92.72 Psteps`), and legacy `pre_eccp109_21p.bf` (`1.0 GiB`, `21.8 Psteps`) (`step_digest = d5fededd6918362f`, `dpb = 25`, `step_bits = 13`, `cyc_period = 2048`, `cyc_lag = 12`). See [docs/ARCHITECTURE.md](../../docs/ARCHITECTURE.md) §3.1 for the full ablation table.

## Fast CPU Replay (`hitwatch109`, PR #110)

- `src/fastinv109.h` implements multi-bit CTZ Kaliski almost-Montgomery-inverse with a `u64` fast path (`3.26M inv/s` vs `0.57M/s` Fermat = **`5.74×`** on Apple Silicon; replayed the `2027-01-01` `78,162,897`-step trail in **`24.61s`** = **`10.4×`** faster than `~4m 15s`).
- `hitwatch109` preloads mixed `.tbl` (24 B, `< 1 ms`), `.dp` (32 B, `< 1 ms`), and `.dp16` (16 B, parallel Kaliski-CTZ replay) shards into RAM using short-lived `open`/`pread`/`close` (EMFILE-safe), atomic `solution.txt` writes, and recyclable worker slots.
- Non-`--no-a` `rho109` emits `a_lo`/`a_hi_s` on `FILTER_HIT` lines so `hitwatch109` skips online replay completely (`0 ms`). (`--no-a`/`--ws` omits `a` on GPU and continues to emit 4-field `FILTER_HIT` lines.)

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
- Build/verify a 256-bit blocked Bloom filter with `./solvers/eccp109/mkfilter109` (`--log2-mb 13` for `8.0 GiB`, `--params` + `--solved <QX:QY:D>` to include solved `table_mode=0` shards).
- For `dpserver109 serve` over multi-seed shards plus solved `table_mode=0` shards, pass `--cap 32 --allow-table-mode --allow-multi-seed --solved <QX:QY:D>`.
- Verify untrusted shards with `./solvers/eccp109/dpserver109 verify` before merging.
