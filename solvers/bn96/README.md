# `solvers/bn96` — `bn-96` Cyclic-Correlation (`bn96_cc`) & GLV-6 Pollard's Rho

`bn-96` is a 96-bit pairing-friendly elliptic curve on [ecdlp.live](https://ecdlp.live) (all-time #1: **`71,891 ms`** / `71.89 s` by **`zkgbo`** on a single ESP-32; #2 `124.6 s` `mjos` orbit-batch; #3 `148.6 s` `odinfree` Thm 4.1). Because `bn-96` embeds into $\mathbb{F}_{p^{12}}^\times$ where $r - 1$ has smooth divisors, a zero-table **cyclic-correlation** solver solves it in roughly a minute on a modern CPU, whereas a plain Pollard's rho random walk on the curve takes tens of minutes or requires a `22.4 GiB` precomputed table. This directory ships **both** the fast zero-table `bn96_cc` solver and the legacy 6-fold GLV CUDA/CPU Pollard's rho solver.

> **Jargon Guide (First-Use Definitions):** **Pollard's rho** (random-walk collision search); **DP** (*Distinguished Point*, saved walk checkpoint); **GLV-6** (*Gallant–Lambert–Vanstone* 6-fold symmetry on $y^2 = x^3 + 3$); **WarpSpec** (`15+1` GPU warp specialization, splitting 15 arithmetic warps from 1 coordinator warp); **CRT / NTT** (*Chinese Remainder Theorem / Number-Theoretic Transform*, fast polynomial multiplication mod primes); **Kummer eigenbasis** (basis diagonalizing Frobenius rotations in $\mathbb{F}_{p^{12}}$); **Comb** (precomputed inversion-free exponentiation table); **Torsor-BSGS** (*Baby-Step Giant-Step* search); **CIOS** (*Coarsely Integrated Operand Scanning* Montgomery multiplication); and **`W109_R96`** (96-bit 3-limb radix parameter flag unifying host C code in [`solvers/common/w109/`](../common/README.md)).

---

## 1. `bn96_cc` — Zero-Table C++20 Cyclic-Correlation Solver

`bn96_cc.cpp` implements an exact clean-room MIT $G_T$ cyclic-correlation / orbit-batch solver over $\mathbb{F}_{p^{12}}$:
- **Subgroup & NTT split:** $d_{\text{full}} = 12 \cdot 13 \cdot 47 \cdot 15467 = 113{,}404{,}044$ ($n_1 = 611$, $n_2 = 15467$, $P = 32768$) using $5 \times 50$-bit Harvey-lazy CRT primes with zero-cost $R_M^{-2}$ cancellation and 16-byte compact CRT accumulation.
- **Kummer $\le 14$-mul eigenbasis + signed-digit comb + Zig-Zag $P_\infty$ multi-threaded search** — requires **no precomputed disk table**, runs within a configurable `--mem-mb` RAM budget (default `2048 MiB`, using hash-partitioned multi-pass scanning or single-pass `--freeze-stream`), defaults to `--dp-bits 0` and `--tiles 20` ($20 \times 20$), and integrates directly with [`runner/daily.py`](../../runner/daily.py) via `serve` / `--serve`.
- **Host-verified throughput (`12` threads, `bn96_cc bench`):** Full $d = 113{,}404{,}044$ tile evaluated in **`18,627.2 ms/tile`** (**`6.09 M elems/s`**: `vtx=6,049.5 ms + 5x50b corr=12,577.7 ms`; down from `23,350.6–23,681.1 ms/tile` before division-free Barrett+Shoup `centered_mod_q_fast`, specialized `M=3`/`M=4` + unscaled inverse `dft12`, odd-prime even/odd symmetric DFT folding, hoisted worker buffers, pre-multiplied `ep * gamma`, and 2-stage fused radix-4 `Pow2NTT`, which cut single-thread P-core 32K NTT latency from `0.203` to `0.126 ms/NTT`). Note this is **per-tile** evaluation time on a `12`-core Apple M6 (`2` Super / `4` Performance / `6` Efficiency) macOS laptop, not end-to-end solve time: `packed_fp_ws` is `7,076.9 MiB` (`6.91 GiB`), so row-major packed-$F_p$ streaming first activates at `--mem-mb 15269` (`121` passes; re-disabled at `16384–23460 MiB` when the power-of-2 table doubles to `16 GiB`, re-enabled at `23461 MiB` / `61` passes), true single-pass needs `~908.2 GiB` total (`901.25 GiB` table + `6.91 GiB` workspace), and default `--mem-mb 2048` falls back to `483` passes with prime-by-prime vertex recomputation. When packed-$F_p$ streaming is active, `~15.75 s/tile` amortized over the `20×20 = 400`-tile grid (`E[coll]=2.94`, `94.7%` solve probability) takes `~105 min` worst-case per pass (`~51 min` median), so closing the gap to `zkgbo`'s `71.9 s` AT #1 still requires a GPU/SIMD port or an improved attack.

```bash
make -C solvers/bn96 bn96_cc
./solvers/bn96/bn96_cc selftest [--threads N]
./solvers/bn96/bn96_cc bench [--threads N]
./solvers/bn96/bn96_cc plan [--dp-bits B] [--tiles K] [--mem-mb M] [--threads N] [--freeze-stream] [--test-preset]
./solvers/bn96/bn96_cc solve <qx_hex> <qy_hex> [--dp-bits B] [--tiles K] [--mem-mb M] [--threads N] [--freeze-stream] [--test-preset]
./solvers/bn96/bn96_cc serve | --serve [--dp-bits B] [--tiles K] [--mem-mb M] [--threads N] [--freeze-stream] [--test-preset]
```
*(Defaults: `--dp-bits 0`, `--tiles 20`, `--mem-mb 2048`, `--threads <hw_concurrency>`; `solve` also accepts `--qx <hex> --qy <hex>`, and `serve` / `--serve` prints `ready`, reads `<qx_hex> <qy_hex>`, and prints `<d_hex>` or `error`.)*

---

## 2. Legacy `rho109` (`-DW109_R96`) & `dpserver109`

Shared host C files (`walk109.h`, `rho109cpu.c`, `dpserver109.c`, `hosttest.c`) are unified in [`solvers/common/w109/`](../common/README.md) with thin forwarding shims in `solvers/bn96/src/` (always build `bn96` and `eccp109` from their own directories so `-DW109_R96` vs `-DW109_R116` match the target curve).

- **Host-verified (`make -C solvers/bn96 test`):** Compiles with `-Wall -Wextra -Werror`, cross-checks `W109_R96` and `R=2^128` field/EC ops against Python big integers, verifies `cxxcheck`, and runs `bn96_cc selftest`.
- **`nvcc`-CI-compiled:** `src/rho109.cu` (`-DW109_R96`) compiled for `sm_89` and `sm_120`.
- **Live GPU-benchmarked (`600 W` RTX 5090):** `rho109` `15+1` WarpSpec hit **`21.542 Gsteps/s`** (`2.54×` over `8.491`); earlier live run solved `bn-96` in `217.7 s` with a `22.4 GiB` (`1.0B` DP) table via `submit_bn96.py`.

```bash
make -C solvers/bn96 test
nvcc -O3 -std=c++17 -arch=sm_120 -DW109_R96 -I solvers/bn96/src \
  solvers/bn96/src/rho109.cu -o solvers/bn96/rho109 -lpthread
python3 solvers/bn96/submit_bn96.py --help
```

## Credits
- **Juho Hanhimäki** (`MIT License`: [`cyclic-correlation-gaussian-period-dlp`](https://github.com/juho-hanhimaki/cyclic-correlation-gaussian-period-dlp), [`bls12-184-campaign`](https://github.com/juho-hanhimaki/bls12-184-campaign)) — Multiplicative-shift cyclic correlation, Kummer eigenbasis conversion, 50-bit Harvey-lazy packing, and Zig-Zag $P_\infty$ framework.
