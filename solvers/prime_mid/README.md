# `solvers/prime_mid` — Mid-Sized Prime & `G_1` WarpSpec Solvers (`125`–`192` bits)

When elliptic curves have no special pairing or small-characteristic shortcuts, solving them relies on brute-force parallel random walks (**Pollard's rho**) that save occasional checkpoints (**distinguished points**, or **DPs**) until two walks collide. Every cycle saved per GPU step translates directly into thousands of dollars saved on cloud GPUs. This directory holds our high-speed **`15+1` WarpSpec** CUDA solvers and host-verified arithmetic headers for the unbroken mid-sized stepping-stone curves on [ecdlp.live](https://ecdlp.live): **`curve125`**, **`secp144k1`**, **`p160`**, **`bn-160`**, and **`p192`**.

> **Scope Exclusion:** Per project scope, **`eccp-131`** is explicitly excluded from SOTA upgrade requirements (`params/eccp131.txt` is preserved for completeness only).

> **Jargon Guide (First-Use Definitions):** **SOTA** (*State of the Art*, fastest known algorithm/implementation); **Pollard's rho** (random-walk collision search); **DP** (*Distinguished Point*, walk checkpoint); **WarpSpec** (`15` worker warps + `1` coordinator warp sharing a GPU block's fast **SMEM** *Shared Memory*); **PTX** (*Parallel Thread Execution*, NVIDIA GPU assembly); **Crandall / Solinas primes** (primes near powers of 2 like $2^{125}-9$, $2^{144}-1869$, $2^{160}-2^{31}-1$, $2^{192}-2^{64}-1$ enabling fast shift-add reduction); **Pornin `divsteps`** (constant-time binary extended-GCD modular inverse); **GLV-6** (*Gallant–Lambert–Vanstone* 6-fold curve symmetry folding $(\beta x, \pm y)$ into a minimum-$x$ canonical point); and **2-cycle rejection** (`nj == j` look-ahead preventing negation-map stalls).

---

## Architecture & `2027-01-01` WarpSpec Upgrade

1. **`curve125_ws.cu` + `curve125_dp.hpp` + `curve125_replay.cpp` (`curve125`, $p = 2^{125}-9$):**
   - `4×32b` PTX Crandall arithmetic, `divsteps30`, `93 KiB` SMEM, and `nj != j` look-ahead eliminating 100% of negation 2-cycles (`394 -> 0` in `curve125_replay bench-walk`).
   - **Live GPU-benchmarked (`600 W` RTX 5090):** **`44.23–44.45 B raw/s`** (`62.55–62.86 B equiv/s`, `0` spills).
2. **`prime_mid_field.hpp` + `prime_mid_glv.hpp` + `prime_mid_rho.cu` + `prime_mid_replay.cpp` (`curve125`, `secp144k1`, `p160`, `bn-160`, `p192`):**
   - Factors `5×32b` Crandall-144 ($2^{144}-1869$), `5×32b` Solinas-160 ($2^{160}-2^{31}-1$, 161-bit order), `5×32b` Mont-160 (`bn-160`), `6×32b` Solinas-192 ($2^{192}-2^{64}-1$), Pornin `divsteps` modular inversion, mod-$n$ binary extended-GCD `scalar_inv`, and GLV-6 minimum-$x$ canonicalization (`secp144k1`, `bn-160`) into `__host__ __device__` C++17/C++20 headers tested locally without `nvcc`.
   - `prime_mid_rho.cu` is a full **`15+1` WarpSpec ECDLP Distinguished-Point solver** supporting both table mode (`a0*G`) and target **`Q`-mode** (`a0*G + b0*Q`, validated on-curve and in the prime-order subgroup), periodic lag-tag cycle escape (`PERIOD=2048`, `LAG=12`, `BUMP=13`, `PM_FLAG_ESCAPED`; catches cycle lengths dividing `12`, and walks with `iters < 2048` keep the step-0 tag), optional `[seed_offset]` for disjoint multi-shard runs, and self-describing `96`-byte **`PMD3`** headers (`PrimeMidFileHeader`, CRC-32 checked) followed by `72`-byte CRC-32 `PrimeMidDpRec` records in canonical `[0, p)` coordinates (note `PM_TAB_SZ=64` differs from `C125_TAB_SZ=256` in `curve125_ws.cu`).
   - `prime_mid_replay.cpp` is the matching CPU DP emitter, step-for-step replayer, and blind multi-shard `PMD3` collision solver (`selftest | walk | solve`), recovering $d = (a_2 - a_1)(b_1 - b_2)^{-1} \bmod n$ and checking $d \cdot G = Q$.

---

## Build & Verification

- **Host-verified (`make -C solvers/prime_mid test` & `python3 formal/verify_field_ptx.py`):** Compiles `prime_mid_host`, `prime_mid_replay`, and `curve125_replay` with `-Wall -Wextra -Werror`, verifies all 32-bit Crandall/Solinas/Montgomery limbs, `divsteps`, `scalar_inv`, GLV-6/2-fold collision algebra, `PMD3` CRC-32 and tamper rejection, constructed 2-cycle escape (`PERIOD=2048`, `LAG=12`, `BUMP=13`), blind multi-shard `PMD3` solves across all 5 curves, and `curve125_replay selftest`.
- **`nvcc`-CI-compiled:** Both `curve125_ws.cu` and `prime_mid_rho.cu` target `sm_89` and `sm_120`.
- **Live GPU-benchmarked:** `curve125_ws.cu` measured at `44.23–44.45 B raw/s` (600 W RTX 5090); live RTX 5090 benchmark of the upgraded `prime_mid_rho.cu` solver is still pending on an NVIDIA host.

```bash
make -C solvers/prime_mid test                       # host-verified C++20 checks (no GPU needed)
make -C solvers/prime_mid gpu curve125-ws SM=120     # build CUDA kernels on an NVIDIA host
./solvers/prime_mid/prime_mid_rho all                # fieldtest + selftest + bench across 5 curves
./solvers/prime_mid/prime_mid_rho walk secp144k1 <qx> <qy> 16 512 256 q_shard.pmdp [table_seed] [seed_offset]
./solvers/prime_mid/prime_mid_replay walk secp144k1 - - 12 256 64 tab_shard.pmdp [table_seed] [seed_offset]
./solvers/prime_mid/prime_mid_replay solve secp144k1 <qx> <qy> tab_shard.pmdp q_shard.pmdp
```
