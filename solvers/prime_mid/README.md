# `solvers/prime_mid` — Mid-Sized Prime & `G_1` WarpSpec Solvers (`125`–`192` bits)

When elliptic curves have no special pairing or small-characteristic shortcuts, solving them relies on brute-force parallel random walks (**Pollard's rho**) that save occasional checkpoints (**distinguished points**, or **DPs**) until two walks collide. Every cycle saved per GPU step translates directly into thousands of dollars saved on cloud GPUs. This directory holds our high-speed **`15+1` WarpSpec** CUDA solvers and host-verified arithmetic headers for the unbroken mid-sized stepping-stone curves on [ecdlp.live](https://ecdlp.live): **`curve125`**, **`secp144k1`**, **`p160`**, **`bn-160`**, and **`p192`**.

> **Scope Exclusion:** Per project scope, **`eccp-131`** is explicitly excluded from SOTA upgrade requirements (`params/eccp131.txt` is preserved for completeness only).

> **Jargon Guide (First-Use Definitions):** **SOTA** (*State of the Art*, fastest known algorithm/implementation); **Pollard's rho** (random-walk collision search); **DP** (*Distinguished Point*, walk checkpoint); **WarpSpec** (`15` worker warps + `1` coordinator warp sharing a GPU block's fast **SMEM** *Shared Memory*); **PTX** (*Parallel Thread Execution*, NVIDIA GPU assembly); **Crandall / Solinas primes** (primes near powers of 2 like $2^{125}-9$, $2^{144}-1869$, $2^{160}-2^{31}-1$, $2^{192}-2^{64}-1$ enabling fast shift-add reduction); **Pornin `divsteps`** (constant-time binary extended-GCD modular inverse); **GLV-6** (*Gallant–Lambert–Vanstone* 6-fold curve symmetry folding $(\beta x, \pm y)$ into a minimum-$x$ canonical point); and **2-cycle rejection** (`nj == j` look-ahead preventing negation-map stalls).

---

## Architecture & `2027-01-01` WarpSpec Upgrade

1. **`curve125_ws.cu` + `curve125_dp.hpp` + `curve125_replay.cpp` (`curve125`, $p = 2^{125}-9$):**
   - `4×32b` PTX Crandall arithmetic, `divsteps30`, `93 KiB` SMEM, and `nj != j` look-ahead eliminating 100% of negation 2-cycles (`394 -> 0` in `curve125_replay bench-walk`).
   - **Live GPU-benchmarked (`600 W` RTX 5090):** **`44.23–44.45 B raw/s`** (`62.55–62.86 B equiv/s`, `0` spills).
2. **`prime_mid_field.hpp` + `prime_mid_glv.hpp` + `prime_mid_rho.cu` (`curve125`, `secp144k1`, `p160`, `bn-160`, `p192`):**
   - Factors `5×32b` Crandall-144 ($2^{144}-1869$), `5×32b` Solinas-160 ($2^{160}-2^{31}-1$), `5×32b` Mont-160 (`bn-160`), `6×32b` Solinas-192 ($2^{192}-2^{64}-1$), Pornin `divsteps` modular inversion, and GLV-6 minimum-$x$ canonicalization (`secp144k1`, `bn-160`) into `__host__ __device__` C++20 headers tested locally without `nvcc`.
   - Upgrades `prime_mid_rho.cu` from its earlier 3×64b `coop32` benchmark (`5.61–7.23 Gsteps/s`) to a **`15+1` WarpSpec kernel benchmark and random-walk replay harness** emitting CRC-32 `PrimeMidDpRec` records (`fieldtest|selftest|bench|walk`). **Limitations:** `prime_mid_rho.cu` does not yet accept a target point `Q` for live ECDLP solving, does not yet include a general short-cycle escape kernel beyond single-step `(j+1)` bumping, and uses `PM_TAB_SZ=64` (versus `C125_TAB_SZ=256` in `curve125_dp.hpp` / `curve125_ws.cu`).

---

## Build & Verification

- **Host-verified (`make -C solvers/prime_mid test` & `python3 formal/verify_field_ptx.py`):** Compiles `prime_mid_host` and `curve125_replay` with `-Wall -Wextra -Werror`, verifies all 32-bit Crandall/Solinas/Montgomery limbs, `divsteps`, GLV-6 canonicalization, Jacobian EC ops, and `curve125_replay selftest` (`0` spills / exact parity).
- **`nvcc`-CI-compiled:** Both `curve125_ws.cu` and `prime_mid_rho.cu` compiled on `sm_89` and `sm_120`.
- **Live GPU-benchmarked:** `curve125_ws.cu` measured at `44.23–44.45 B raw/s` (600 W RTX 5090); `prime_mid_rho.cu` `15+1` WarpSpec awaits live GPU benchmarking on CUDA hardware.

```bash
make -C solvers/prime_mid test                       # host-verified C++20 checks (no GPU needed)
make -C solvers/prime_mid gpu curve125-ws SM=120     # build CUDA kernels on an NVIDIA host
./solvers/prime_mid/prime_mid_rho all                # fieldtest + selftest + bench across 5 curves
./solvers/prime_mid/prime_mid_rho walk secp144k1 16 512 256 out.pmdp
```
