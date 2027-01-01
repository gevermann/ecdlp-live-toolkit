# `bwc_gfr` — Clean-Room MIT $\mathrm{GF}(r)$ GPU Block Wiedemann Linear Algebra

In plain English, after a Number Field Sieve (**NFS**) solver collects millions of polynomial equations, solving for the hidden secret comes down to solving a massive, mostly-empty system of linear equations modulo a large prime $r$. Existing public GPU linear algebra tools only handle modulo-2 arithmetic (used for integer factoring), whereas elliptic-curve puzzles require full big-integer arithmetic modulo $r$. `bwc_gfr` is a standalone, clean-room MIT C++20/CUDA **Block Wiedemann** sparse linear algebra engine built for prime fields $\mathrm{GF}(r)$ (`128`–`384`-bit).

> **Jargon Guide (First-Use Definitions):** **BWC / Block Wiedemann** (*Block Wiedemann Coppersmith*, an algorithm finding nullspace vectors of giant sparse matrices); **$\mathrm{GF}(r)$** (finite field modulo odd prime $r$); **SpMV / SpMM** (*Sparse Matrix-Vector / Matrix-Matrix Multiplication*); **CSR** (*Compressed Sparse Row* matrix format); **AoS** (*Array of Structures*, interleaved multi-lane vector layout in memory); **CIOS** (*Coarsely Integrated Operand Scanning* Montgomery multiplication); **SMs** (*Schirokauer Maps*, dense obstruction columns); **RNS** (*Residue Number System*, representing big integers by residues mod small primes); **CRT / NTT** (*Chinese Remainder Theorem / Number-Theoretic Transform*, accelerating Berlekamp–Massey half-GCD); **CTA** (*Cooperative Thread Array*, CUDA block); and **VRAM** (*GPU Video Memory*).

---

## Architecture

- **`gfr_field.hpp` & `gfr_field_n.hpp`:** Overflow-proof `__host__ __device__` $N$-limb CIOS Montgomery arithmetic (`U128` for `cp3-240`, `U192` for `mnt6-159`, `U384` for `ss-384`), unit-weight $\pm 1/\pm 2$ fast paths, zero-multiply branchless 4-bucket `Phi6BucketCsr` (`2.4×–3.6×` faster than explicit $\omega_6^j$ multiplies), `.phi6`/`.sm` loaders, and batched $W$-lane AoS Wiedemann.
- **`bm_hgcd.hpp`:** Domain-resident RNS/NTT Half-GCD Berlekamp–Massey (`test_bm_hgcd --bench`: `n=8192` in `0.3204 s`, `2.90×` over scalar BM; `n=65536` in `3.2877 s`).
- **`bwc_gfr.cu`, `bwc_phi6_192.cu`, `bwc_phi6_slab_192.cu`, `bwc_u384.cu`:** Device-resident CUDA Krylov engines with density-split dispatch, merge-path CSR partitioning, and L2 column-slabbing (`72 MiB` L2 slab for `ss-384`, `W=1` AOS slabbing for `mnt6-159`).

---

## Verification & Benchmarks

- **Host-verified (`make -C solvers/bwc_gfr test`):** Runs `test_bwc_gfr` and `test_bm_hgcd` (`U128`, `U192`, `U384`, singular Jordan blocks, `Phi_6` + SM nullspace verification). Also cross-checked E2E against `solvers/mnt6_159/collect_mnt6_159.py` exports in CI.
- **`nvcc`-CI-compiled:** `bwc_gfr.cu`, `bwc_phi6_192.cu`, `bwc_phi6_slab_192.cu`, and `bwc_u384.cu` compiled on `sm_89` and `sm_120`.
- **Live GPU-benchmarked (RTX 5090 `sm_120`, synthetic uniform `deg=24`/`40`):**
  - `bwc_gfr` (`U128`, `n=65k`): **`11.941 Gnz/s`**.
  - `bwc_phi6_192` (`U192`, `n=262k, deg=24`): `batch4 spmv` **`78.873 eff-Gnz/s`**; `bwc_phi6_slab_192` (`n=16M, deg=40, W=1`): **`54.57 scalar Gnz/s`**.
  - `bwc_u384` (`U384`): `slab-3b W=1` **`28.90–29.30 Gnz/s`** (`1.98–2.00×` vs scalar) and `batch4 spmv` **`44.452 eff-Gnz/s`**.

## Build & Run

```bash
make -C solvers/bwc_gfr test                               # host-verified unit tests (zero deps)
make -C solvers/bwc_gfr gpu SM=120                         # CUDA binaries (SM=89 Ada, SM=120 Blackwell)
./solvers/bwc_gfr/bwc_gfr selftest
./solvers/bwc_gfr/bwc_phi6_192 selftest
./solvers/bwc_gfr/bwc_u384 selftest
```

## Clean-Room License Audit
Architectural ideas only (zero code copied) were informed by `kyleaskine/cuda-sieve` (`CC0 1.0`, excluding 4 CADO-derived `LGPL-2.1+` files), `gchilders/msieve_nfsathome` (Public Domain), `doublegate/cado-nfs-modern` (`LGPL-2.1-or-later`), and `CUDA-MPQS` (`arXiv:2610.07126`, `LGPL-3.0-only`). All code in `solvers/bwc_gfr/` is original clean-room MIT.
