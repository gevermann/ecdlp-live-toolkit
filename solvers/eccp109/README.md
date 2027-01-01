# `solvers/eccp109` — ECCp-109 & `secp112r1` (`-DW109_R116`, `15+1` WarpSpec)

`eccp-109` is a classic 109-bit prime elliptic curve originally issued as a Certicom cryptographic challenge in 2002, and `secp112r1` is its 112-bit sibling. Unlike pairing-friendly curves, these generic curves have no algebraic shortcuts — breaking them requires millions of GPU-parallel random walks (**Pollard's rho**) dropping checkpoints (**distinguished points**, or **DPs**) until two paths collide. This directory contains the GPU walker, distributed DP server, compact **Bloom filter**, and fast collision watcher that won the `eccp-109` all-time #1 record on `ecdlp.live`.

> **Jargon Guide (First-Use Definitions):** **Pollard's rho** (random-walk collision search); **DP** (*Distinguished Point*, walk endpoint saved when trailing bits are zero); **WarpSpec** (`15` worker warps + `1` coordinator warp sharing a GPU block's fast shared memory); **Bloom filter** (a compact `8.0 GiB` bit-array checking `3.397B` DPs in RAM with a `0.0386%` false-positive rate and zero false negatives); **Kaliski-CTZ** (*Count-Trailing-Zeros* binary extended-GCD modular inverse); **CIOS** (*Coarsely Integrated Operand Scanning* radix-$2^{29}$ 4-limb Montgomery arithmetic); **SMEM** (*GPU Shared Memory*); **ASan / UBSan** (*AddressSanitizer / UndefinedBehaviorSanitizer* compiler runtime safety checks); and **`W109_R116`** (radix-$2^{116}$ flag shared with unified host C code in [`solvers/common/w109/`](../common/README.md)).

---

## Live `ecdlp.live` Records (`2027-01-01`)

- **`eccp-109` AT #1 & First Blood (`jeff_gunnar` = `jok2000 + gunnar`):** **[proof #4367](https://ecdlp.live/proof/4367)** (round `35319412`, `d = 0x18ec6f7aecfed9a53d74f215d6e1`, `solveMs = 3,008,583` = **`50m 08.6s`**, `32× RTX 5090` + `110.82 Psteps` HF table). Its `32` `.dp16` shards (`94.5M` DPs, `+3.17 Psteps`) are folded into the current `pre_eccp109_114p_8g.bf` (`113.99 Psteps`, `3.397B` DPs).
- **`secp112r1` AT #1:** `29.05 h` (`104,581,055 ms`, `MAXSIM`, `2026-12-07`).

---

## Live GPU Benchmarks (`sm_120`, 500 W RTX 5090, `r = 8192`)

| Curve | Kernel | `Gsteps/s` | Regs / Spills | Notes |
|---|---|---:|---|---|
| `eccp-109` | `coop` (`k_pwalk_coop_noa_109`, `--no-a`) | `24.41–24.50` | `66` / `224 B` stack | Kaliski almost-inverse baseline |
| `eccp-109` | WarpSpec (`--no-a --ws`, initial 2-phase `sh_comm[5]`) | `30.24` (`28s`) | `102` / `0` | `97.5 KiB <= 99 KiB` SMEM, 2-phase `sh_comm[5]` |
| `eccp-109` | **WarpSpec `K_REG=3` (`--no-a --ws`, `sh_comm[10]`)** | **`32.67`** (`+2.14%` vs `31.99`) | **`116` / `0`** | `55.0 KiB <= 64 KiB` carveout (`~73 KiB` L1 for `MXY`); `35.45 G/s` @ `600 W` on earlier tuning |
| `secp112r1` | **WarpSpec `K_REG=3` (`--no-a --ws`, `sh_comm[10]`)** | **`32.13`** (`+2.09%` vs `31.47`) | **`116` / `0`** | Same `15+1` double-buffered kernel (prior WarpSpec was `29.86`) |

Bit-exact `-DW109_R116` parity (`step_digest = d5fededd6918362f`, `dpb = 25`, `step_bits = 13`) matches all published HF Bloom filters (`pre_eccp109_114p_8g.bf`, `110p_8g`, `merged`, `21p`).

---

## Fast CPU Replay & Unified `W109` Host Code

- **`hitwatch109` + `fastinv109.h`:** Multi-bit CTZ Kaliski inverse (`3.26M inv/s` = `5.74×` vs Fermat on Apple Silicon; replayed the `78.16M`-step `2027-01-01` online trail in `24.61 s` = `10.4×` faster). Reads mixed `.tbl`/`.dp`/`.dp16` shards safely under low `RLIMIT_NOFILE`.
- **Unified `W109` host sources:** `walk109.h`, `rho109cpu.c`, `dpserver109.c`, and `hosttest.c` now live canonically in [`solvers/common/w109/`](../common/README.md) with thin forwarding shims in `solvers/eccp109/src/`.

---

## Verification & Build

- **Host-verified (`make -C solvers/eccp109 test` & `tests/test_e2e_offline.py`):** Tests `-DW109_R116` and `R=2^128` field/EC parity, `fastinv109_test`, `cxxcheck`, a full 109-bit Certicom planted-table solve, `mkfilter109`, and `hitwatch109` under ASan/UBSan.
- **`nvcc`-CI-compiled:** `src/rho109.cu` (`-DW109_R116`) compiled on `sm_89` and `sm_120`.

```bash
make -C solvers/eccp109 test
nvcc -O3 -std=c++17 -arch=sm_120 -DW109_R116 -I solvers/eccp109/src \
  solvers/eccp109/src/rho109.cu -o solvers/eccp109/rho109 -lpthread
./solvers/eccp109/rho109 fieldtest solvers/eccp109/params/eccp109.txt
./solvers/eccp109/rho109 selftest  solvers/eccp109/params/eccp109.txt --dpb 16 --no-a --ws
./solvers/eccp109/rho109 bench     solvers/eccp109/params/eccp109.txt --dpb 25 --no-a --ws
```
*(Pass `solvers/eccp109/params/secp112r1.txt` for `secp112r1`. Requirements for `--ws`: `--no-a`, `dpb >= 16`, `PRE_W=14`, `PRE_T % 480 == 0`.)*
