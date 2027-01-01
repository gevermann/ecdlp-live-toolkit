# `solvers/mnt6_124` — Phase-B SexTNFS Solver (`mnt6-124`)

`mnt6-124` is a 124-bit pairing-friendly elliptic curve on [ecdlp.live](https://ecdlp.live) (all-time #1: **`214,889 ms` / `3.58 m`** by `mjos` on CSC Roihu 4× GH200). Its pairing moves the puzzle into a 744-bit degree-6 extension field $\mathbb{F}_{p^6}^\times$. This directory implements the clean-room MIT **Sextic Tower Number Field Sieve (SexTNFS)** online descent solver (`solve_mnt6.py` + `descent6d.cpp` + CUDA Stage-5A/6D sievers) against the `~1.07 GB` (`24.62M`-ideal) precomputed table.

For the alternative memory-mapped `MNT6HT01` hash-table solver (`PR #99`) with optional multi-host clustering, see [`mmap_descent/README.md`](mmap_descent/README.md).

> **Jargon Guide (First-Use Definitions):** **SexTNFS** (*Sextic Tower Number Field Sieve* over $K_{3,7} + \Phi_8$); **Tate pairing** (map from curve points into $\mathbb{F}_{p^6}^\times$); **Stage 5A** (12D Minkowski-embedded **LLL** *Lenstra–Lenstra–Lovász* torus compression); **Stage 5B** (6D special-q line sieve + **ECM** *Elliptic-Curve Method* cofactorization via **GMP**); **$C_6$ folding** (6-fold Galois symmetry); **CIOS** (*Coarsely Integrated Operand Scanning* 2-limb Montgomery arithmetic); and **SMs** (*Schirokauer Maps*, 3 exact columns).

---

## Table Attribution (`Apache-2.0` External Download)

`fetch_table.py` downloads and SHA-256-verifies `vlogs.bin`, `col_map.bin`, and `verify_rels.bin` from **Raullen Chai & Xinxin Fan (MachineFi Labs, [`raullenchai/open-research`](https://github.com/raullenchai/open-research/tree/main/mnt6-124))** (`mnt6-124-vlogs-v1`, **Apache-2.0**, not bundled in git) into `data/tables/mnt6_124/`.

---

## Verification & Performance

- **Host-verified (`make -C solvers/mnt6_124`, `solve_mnt6.py selftest`, `tests/test_mnt6_124.py`):**
  - Verifies curve parameters, Tate pairing bilinearity, $C_6$ invariance, 3 SMs, `gmp_ecm_split` (`B1_limit=1500` regression), `mnt6_algebra.py` (canonical module re-exported by `mmap_descent/mnt6_algebra.py`), and `runner/ecdlp.py` / `runner/derive_q.py` parity.
  - 2-limb CIOS arithmetic in `descent6d.cpp` gives `9.53×` `fp_mul` and `25.60×` `fp_inv` on Apple M6.
- **`nvcc`-CI-compiled:** `sieve6d_sq.cu` and `stage5a_cuda.cu` (`make -C solvers/mnt6_124 USE_CUDA=1`) compiled on `sm_89` and `sm_120`.

---

## Build & Run

```bash
make -C solvers/mnt6_124                  # CPU libdescent_mnt6 (add USE_CUDA=1 SM=120 for CUDA)
python3 solvers/mnt6_124/fetch_table.py
python3 solvers/mnt6_124/solve_mnt6.py selftest
python3 tests/test_mnt6_124.py

# Persistent serve mode (wired into runner/daily.py via MNT6_TABLE_DIR):
python3 solvers/mnt6_124/solve_mnt6.py serve --table-dir data/tables/mnt6_124
```
