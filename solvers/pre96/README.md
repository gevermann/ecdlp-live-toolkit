# `solvers/pre96` — `ecdlp-96` ($p = 2^{96} - 17$)

`ecdlp-96` is a 96-bit generic prime elliptic-curve challenge on [ecdlp.live](https://ecdlp.live) (all-time #1: **`32,084 ms`** / `21.48 s` compute by `Hatted_Magi` on `8× RTX PRO 6000`). Solving a 96-bit curve requires roughly 256× more work than `ecdlp-80`, so `pre96` pairs a `5.7 GiB` precomputed checkpoint table (`~765M` DPs) with hand-tuned `3×32`-bit GPU assembly (**PTX**) and a `15+1` **WarpSpec** kernel.

> **Jargon Guide (First-Use Definitions):** **Pollard's rho** (random-walk collision search); **DP** (*Distinguished Point*, walk checkpoint); **PTX** (*Parallel Thread Execution*, NVIDIA GPU intermediate assembly); **Crandall prime** ($p = 2^{96} - 17$, allowing fast bit-shift folding); **Kaliski `kinv96_t`** (binary extended-GCD modular inverse); **Product-Tree `block_inv96`** (128-thread cooperative batch inversion); **WarpSpec** (`15` worker warps + `1` coordinator warp); and **Z3 SMT** (*Satisfiability Modulo Theories* automated formal theorem prover).

---

## Architecture & Build Hygiene

- **Word-aligned `3×32` PTX Crandall arithmetic (`pre96_field32.cuh`):** 20-instruction pure 32-bit `mul.lo/hi` + `mad/madc` `fmul32` (zero `.reg .u64`), branchless `red1_32`, `crandall_fold96` Fold 3, `fadd32`, `fsub32`, `kinv96_t`, and `iszero32(dd)` / `MAXLEN` boundary guards.
- **`15+1` WarpSpec (`k_pwalk96_ws`):** Reached **`59.24 Gsteps/s`** (`W=8, T=81600`, **`2.08×`** vs `28.42`, **`4.06×`** vs legacy `14.61`) on a live 600 W RTX 5090.
- **Strict `-Wall -Wextra -Werror` host headers (`field96_host.inc`, `pre96_host.inc`):** All unused static warnings were removed in the `2027-01-01` overhaul, and `-Werror` is strictly enforced in `solvers/pre96/Makefile` and CI.
- **Runner integration:** [`runner/daily.py`](../../runner/daily.py) supports `ecdlp-96` via `pre96 serve` (`PRE96_TABLE`, `PRE96_ARGS`).

---

## Verification & Usage

- **Host-verified (`make -C solvers/pre96 test inccheck` + `python3 formal/verify_field_ptx.py`):** Compiles with `-Wall -Wextra -Werror` as both C11 and C++17 (`inccheck`), runs `hosttest96` (`313,232 passed, 0 failed`), and verifies `pre96_field32.cuh` arithmetic via bit-exact PTX simulation (and Z3 SMT proofs when `z3-solver` is installed).
- **`nvcc`-CI-compiled:** `pre96.cu` compiled on `sm_89` and `sm_120`.
- **Live GPU-benchmarked (`600 W` RTX 5090):** `59.24 Gsteps/s` (`W=8, T=81600`).

```bash
# Host verification (no GPU required)
make -C solvers/pre96 test inccheck
python3 formal/verify_field_ptx.py

# CUDA build & run
make -C solvers/pre96 cuda SM=120
./solvers/pre96/pre96 fieldtest 0
PRE96_WS=1 ./solvers/pre96/pre96 bench 0 8
./solvers/pre96/pre96 selftest 0
./solvers/pre96/pre96 build out.raw sess.state 31 0
./solvers/pre96/pre96 finalize out.raw table.bin
./solvers/pre96/pre96 serve table.bin --devs 0 --T 130560 --W 8
```
