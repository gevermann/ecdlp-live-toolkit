# `solvers/mnt4_126` — Phase-B STNFS Solver for `mnt4-126`

`mnt4-126` is a 126-bit pairing-friendly elliptic curve on [ecdlp.live](https://ecdlp.live) (all-time #1: **`2,105 ms`** / `2.11 s` by `lockbox`). Because it embeds into a 504-bit degree-4 extension field $\mathbb{F}_{p^4}^\times$, a **Special Tower Number Field Sieve (STNFS)** attack can map any challenge key into that extension field, split it into small prime ideals using lattice reduction and a 4D sieve, and look up their logarithms in a precomputed `84.2 MB` table (`2,631,061` ideals) to solve the puzzle in ~2–3 seconds on a laptop or GPU.

> **Jargon Guide (First-Use Definitions):** **STNFS** (*Special Tower Number Field Sieve*); **Tate pairing** (map from curve points into $\mathbb{F}_{p^4}^\times$); **Stage 5A** (8D **LLL** *Lenstra–Lenstra–Lovász* lattice reduction finding a smooth degree-3 initial split); **Stage 5B** (4D special-q lattice sieve + recursive descent into the table); **Bernstein batch smoothness** (product/remainder-tree factorization screening via **GMP**, the *GNU Multiple Precision* library); **SMs** (*Schirokauer Maps*, `sm2` and `sm6` obstruction columns); **$C_4$ folding** (4-fold Galois symmetry shrinking the table); **NUMA** (*Non-Uniform Memory Access*, multi-socket CPU memory pinning); and **Metal / CUDA** (Apple Silicon and NVIDIA GPU backends for Stage-5A scoring & 4D sieving).

---

## Table Attribution (`Apache-2.0` External Download)

`fetch_table.py` downloads and SHA-256-verifies the precomputed `2,631,061`-ideal $C_4$-folded table published under Apache-2.0 by **Raullen Chai & Xinxin Fan (MachineFi Labs, [`raullenchai/open-research`](https://github.com/raullenchai/open-research/tree/main/mnt4-126/table))** (`mnt4_126_fb_logs.bin`, not bundled in git). `enrich_table.py` can grow it into an `.extra.bin` side table locally.

---

## Verification & Benchmarks

- **Host-verified (`make -C solvers/mnt4_126`, `solve_mnt4.py selftest`, `tests/test_cuda_parity.py`, `tests/test_e2e_offline.py`):**
  - Verifies Tate pairing bilinearity, $d\cdot G = Q$ on real round `34743412`, NUMA affinity planning, `mnt4_pollard_rho128`, CPU/Metal Stage-5A parity, and `ERR` handling on malformed `serve` input.
  - Apple M6 CPU hits `400k` full $2^{24}$ Bernstein norms/s.
- **`nvcc`-CI-compiled:** `sieve4d.cu`, `stage5a_cuda.cu`, `rho_cuda.cu` compiled on `sm_89` and `sm_120`.
- **Live GPU-benchmarked (RTX 5090):** `rho_cuda` `1.074×` (`65,536` 124b), `stage5a_cuda` `1.22×`.

---

## Build & Run

```bash
# Build CPU + Apple Metal library (add NO_METAL=1 on Linux/portable CPU, or USE_CUDA=1 SM=120 for CUDA)
make -C solvers/mnt4_126
python3 solvers/mnt4_126/fetch_table.py
python3 solvers/mnt4_126/solve_mnt4.py selftest
python3 tests/test_cuda_parity.py

# Persistent serve mode (also auto-launched by runner/daily.py)
python3 solvers/mnt4_126/solve_mnt4.py serve --table runner/tables/mnt4_126_fb_logs.bin
```
