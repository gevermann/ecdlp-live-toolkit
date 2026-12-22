# `bwc_gfr` — Clean-Room MIT $\mathrm{GF}(r)$ GPU Block Wiedemann Prototype

Standalone, zero-dependency C++20 host / C++17 CUDA prototype for **prime-field $\mathrm{GF}(r)$** sparse linear algebra ($r < 2^{128}$ odd prime), targeting pairing-friendly and NFS DLP curves (`cp3-240`, `mnt6-124`, `mnt4-126`, and future targets).

## Why This Exists

Public 2026 GPU linear-algebra implementations for NFS/QS (`doublegate/cado-nfs-modern`, `CUDA-MPQS`, `msieve_nfsathome`) accelerate **$\mathrm{GF}(2)$** factoring matrices. Discrete-logarithm targets on `ecdlp.live` require **$\mathrm{GF}(r)$** (`splitwidth=1`) over a ~118–126-bit prime subgroup order $r$ with sparse signed integer entries (predominantly $\pm 1$).

## Architecture

- **`gfr_field.hpp`** — Portable `__host__ __device__` overflow-proof 2-limb CIOS Montgomery arithmetic for any odd prime $r < 2^{128}$ (including primes with bit 127 set), with unit-weight `±1` / `±2` fast paths skipping Montgomery multiplication.
- **`gfr_field_n.hpp`** — Generalized `__host__ __device__` overflow-proof $N$-limb CIOS Montgomery arithmetic (`U192` / `MontCtx192` for `mnt6-159` 158-bit `R`, `U384` / `MontCtx384` for `ss-384` 382-bit `N`), zero-multiply `Phi_6` CSR SpMV (`spmv_phi6_2bucket` + pre-split branchless 4-bucket `Phi6BucketCsr` / `spmv_phi6_branchless`, measured **`2.4×–3.6×` faster** than explicit `omega_6^j` multiply on ARM64 `n=4096, nnz=98k`, with `5.25×` smaller per-nonzero `cols` vs `(col + U192 val)` / `~4.55×` total CSR incl. `row_ptr` and overflow list), strict `.phi6` / `.sm` text I/O (`Phi6CsrMatrix`, `DenseSmMatrix<N>`), fused `[Phi_6 | nsm SM]` SpMV, batched `W`-lane AoS `spmv_phi6_branchless_batch_sm` (measured **`0.393 eff-Gnz/s` at `W=4` vs `0.208 Gnz/s` 1-lane** on ARM64 CPU, **`1.89×` additional speedup**), and batched `W`-lane AoS Wiedemann (`wiedemann_solve_batch_gfr_n`).
- **`bwc_phi6_192.cu`** — CUDA branchless 4-bucket `U192` `Phi_6` + fused dense SM SpMV kernels (scalar, warp-per-row, and batched `W=4` AoS) with device-resident Krylov `bench` and host-driven Wiedemann `selftest` (targeting `mnt6-159` 158-bit `R`, compile-gated on `sm_89` and `sm_120`).
- **`bwc_u384.cu`** — CUDA signed 2-bucket `U384` + fused dense SM SpMV kernels (scalar and batched `W=4` AoS) with device-resident Krylov `bench` and host-driven Wiedemann `selftest` (targeting `ss-384` 382-bit `N`, compile-gated on `sm_89` and `sm_120`).
- **`bwc_csr.hpp`** — SoA CSR format matching CADO-NFS signed-weight DLP conventions (`load_sparse_text` / `save_sparse_text`), `transpose()`, `PartitionedCsr` (dense vs. sparse row split), exact binary-search `merge_path_search`, and a power-law NFS-like singular matrix generator.
- **`bwc_gfr_cpu.hpp`** — Host reference SpMV (naive, merge-path partitioned, batched multi-column AoS `W`), dot product, exact Berlekamp–Massey over $\mathrm{GF}(r)$, and end-to-end Wiedemann nullspace recovery (`M * x == 0`, `x != 0`).
- **`bwc_gfr.cu`** — Device-resident CUDA implementation:
  - Keeps both $M$ and $M^\top$ CSR, Krylov vectors, sequence buffer, and dot-product state resident in VRAM (zero per-iteration PCIe round-trips; `cmd_bench` runs the full device-resident loop).
  - Density-split dispatch: 1 CTA per ultra-dense row (`k_spmv_dense_rows`, warp-shuffle + shared-memory tree reduction) and merge-path balanced sparse kernel (`k_spmv_sparse_mergepath` + parallel deterministic `k_fixup_carries` over monotonic 2-slot carry arrays, zero 128-bit atomics).
  - Coalesced multi-column AoS kernel (`k_spmv_batch_sparse`) ready for batched `splitwidth=1` block sweeps (current `wiedemann_solve_gfr` driver is scalar `W=1`).
  - Two-stage parallel dot product (`k_dot_partial` + `k_dot_finalize`) writing `d_seq[seq_idx]` and issuing a system-scope release store (`st.release.sys.global.u32`) to the host-polled `done_flag`.

## Build & Test

```bash
make -C solvers/bwc_gfr test            # CPU host unit tests & benchmark (zero deps)
make -C solvers/bwc_gfr gpu SM=120      # CUDA binaries (SM=89 Ada, SM=120 Blackwell)
./solvers/bwc_gfr/bwc_gfr selftest      # End-to-end GPU SpMV parity & Wiedemann solve
./solvers/bwc_gfr/bwc_phi6_192 selftest # MNT6-159 Phi_6 + 3SM GPU parity & Wiedemann
./solvers/bwc_gfr/bwc_u384 selftest     # SS-384 U384 + 2SM GPU parity & Wiedemann
```

## Measured RTX 5090 (`sm_120`, CUDA 12.8) Results

- **`bwc_gfr` (`U128`, `cp3-240 r`):** `selftest` PASS; `n=65,536, nnz=2,095,839, iters=200` → **`11.941 Gnz/s`**.
- **`bwc_phi6_192` (`U192`, `mnt6-159 R`, `+3SM`):** `selftest` PASS (`63x(60+3SM)` scalar/warp/batch4 + Wiedemann nullspace):
  - `n=65,536, deg=24` (`1.57M nnz`): `scalar krylov` `18.713 Gnz/s` | `warp spmv` `9.913` | **`batch4 spmv` `70.416 eff-Gnz/s`**
  - `n=262,144, deg=24` (`6.29M nnz`): `scalar krylov` **`32.595 Gnz/s`** | `warp spmv` `10.246` | **`batch4 spmv` `78.873 eff-Gnz/s`** (`6.6×` higher vs `bwc_gfr` `U128` single-lane Krylov at `n=65k`)
  - On uniform `deg=24` rows, `scalar` beat `warp` by `3.2×` (warp lanes sit mostly idle on short bucket lists), confirming density-split (scalar for sparse rows, warp/CTA only for dense rows).
  - Projected `3n` SpMVs @ `78.9 eff-Gnz/s` (`deg=40`): `250k` → **`~1.6 min`**, `500k` → **`~6.3 min`**, `1M` → **`~25.4 min`**.
- **`bwc_u384` (`U384`, `ss-384 N`, `+2SM`):** `selftest` PASS (`63x(61+2SM)` scalar/batch4 + `dot(513)` exact parity + Wiedemann nullspace mod `N`):
  - `n=65,536, deg=24` (`1.57M nnz`): `scalar krylov` `14.542 Gnz/s` | `scalar spmv` `36.525 Gnz/s` | **`batch4 spmv` `40.293 eff-Gnz/s`**
  - `n=262,144, deg=24` (`6.29M nnz`): `scalar krylov` **`27.718 Gnz/s`** | `scalar spmv` **`42.949 Gnz/s`** | **`batch4 spmv` `44.452 eff-Gnz/s`** (`3.7×` faster than `bwc_gfr` `U128` at `n=65k`)
  - *Note:* Synthetic uniform `deg=24` benchmarks are friendlier than real skewed post-merge matrices; expect ~`1.5×–3×` slowdown on real workloads without density-split dispatch.

## License Audit & Clean-Room Acknowledgments

Before writing this solver we inspected the licenses of the public GPU NFS/QS repositories reviewed on 2026-12-21:

| Reference | License | How Used |
|---|---|---|
| [`kyleaskine/cuda-sieve`](https://github.com/kyleaskine/cuda-sieve) | CC0 1.0 *(except 4 CADO-derived LGPL-2.1+ files listed in its `THIRD_PARTY_NOTICES.md`: `bench/plattice.cuh`, `bench/prp.cuh`, `oracle/cado-after-sieve-survdump.patch`, `oracle/las-threads-work-data.cpp.orig`, none touched)* | Source-audited for CC0 `slab.h` (region-relative auto-$j$-slabbing) and `cofac.cuh` (`mz_ecm_stage2_pass` shared-denominator baby-step trick, `-4.46%` on RTX 4090 algebraic queue) for future `las_gpu.cu` tuning. |
| [`gchilders/msieve_nfsathome`](https://github.com/gchilders/msieve_nfsathome) | Public Domain (Msieve 1.54 base) | Merge-path nonzero partitioning idea for skewed CSR rows. |
| [`doublegate/cado-nfs-modern`](https://github.com/doublegate/cado-nfs-modern) | LGPL-2.1-or-later | **Ideas only (no code copied):** full VRAM vector residency, simultaneous $M + M^\top$ CSR layout, and coalesced dense-row reduction. |
| `CUDA-MPQS` (`arXiv:2610.07126`, Januszewski & Heinrichs) | LGPL-3.0-only (+ GPLv3 §7 CUDA exception) | **Ideas only (no code copied):** density-split SpMV/SpMM dispatch and zero-sync host-polled device status flag. |

All code in `solvers/bwc_gfr/` is original, clean-room MIT.
