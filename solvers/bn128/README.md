# `bn128` — Orbit-Batch Storage-Wall Breaker (`GCS-DupSet`) & GPU 62-Bit NTT

Clean-room MIT building blocks for attacking `bn-128` (`ecdlp.live`) via `G_T` orbit-batching:

1. **`gcs_dupset.hpp` — Shannon-optimal 2-pass duplicate finder (`GCS-DupSet`).** Drops the index field completely in Pass 1 and Golomb-Rice delta-encodes sorted bucket-relative truncated hashes (preserving `gap == 0` for duplicates). Pass 2 streams outputs once more and checks an `O(K)`-RAM `DupSet` with zero false negatives.
2. **`ntt62_gpu.cu` — In-place CUDA 62-bit Harvey-lazy-Montgomery multi-axis NTT.** Zero scratch buffer, 100% coalesced `TILE=16` (`128 B` cache line) global accesses, BSGS shared-memory twiddle tables (1 multiply per element), fused `inv_n_mont` exit scaling (eliminates the separate scaling DRAM pass), and minimal-pass axis splitting (`k=24..27` in 3 passes, `k=28..30` in 4 passes). Uses the first 5 primes `q_i = k_i * 2^40 + 1 < 2^62` from [`solvers/bls12_184/ntt62.hpp`](../bls12_184/ntt62.hpp) (`prod ~= 2^310.0 > 2^297 >= d * (p-1)^2`).

> **Status:** Gate 1 (host & GPU `bn-128` planted-`x` E2E solves), Gate 2 (`k = 20..24` CRT5 overhead probe), and **Gate 3 prep** (1-all-to-all multi-GPU NVLink NTT verified for `P = 2, 4, 8`, multi-threaded bucket-prefixed real-NVMe `FastBucketGcs` hitting **`142.2 M/s`**, `prop:cyclic` 5-block streaming verified, and single-command `gate3_bench.sh` runbook) are **wired and passing**.

---

## Build & Test

Host (`GCS-DupSet` + Gate 1 end-to-end + `FastBucketGcs` & `prop:cyclic` scale tests, zero external deps):
```bash
make -C solvers/bn128 clean test
./solvers/bn128/test_bn128_scale bench-gcs 23
```

GPU (`ntt62_gpu` + Gate 1/2 `orbit_gpu_test` + 1-all-to-all `multi_gpu_ntt`, CUDA 12/13, set `SM=80` for A100, `SM=89` for L4/4090, `SM=90` for H100/H200, `SM=120` for 5090):
```bash
make -C solvers/bn128 gpu gpu_e2e multi_gpu SM=80
./solvers/bn128/ntt62_gpu verify
./solvers/bn128/orbit_gpu_test
./solvers/bn128/multi_gpu_ntt verify-dist
```

Single-command Gate 3 benchmark on a rented `4x`/`8x A100 SXM4` or `8x H100/H200 SXM` node:
```bash
bash solvers/bn128/gate3_bench.sh 27 /tmp/bn128_gcs
```

### Files
- `bn128_field.hpp`: Native 2-limb (128-bit) Montgomery `Fp`/`Fr`, `F_{p^12}` tower (`i^2+1`, `v^3-(5+i)`, `w^2-v`), Frobenius, `G_T` generator (exact base-`p` hard part), and `torus12_orbit_leaf`.
- `frob_bsgs128.hpp`: `O(sqrt(d/12))` Frobenius-quotiented BSGS collision recovery.
- `gcs_dupset.hpp` / `gcs_external.hpp` / `gcs_fast.hpp`: In-memory reference, single-threaded streaming shard prototype, and multi-threaded bucket-prefixed real-NVMe `FastBucketGcs` (`64`-bit buffered bit I/O, `142.2 M/s` at `M = 2^23`).
- `orbit_bn128.hpp`: End-to-end 2-pass `GCS-DupSet` orbit-batch solver (`build_orbit_tree`, Newton inversion, rational expansion) with pluggable `PolyMulFn`.
- `ntt62_gpu.cuh` / `ntt62_gpu.cu`: Reusable CUDA 62-bit Harvey-lazy-Montgomery multi-axis NTT + 5-prime Garner CRT reconstruction (`k_crt5_to_fp128`).
- `multi_gpu_ntt.cu`: 1-all-to-all P2P/NVLink distributed 4-step 62-bit NTT (`P in {1, 2, 4, 8}`, zero NCCL dependency).
- `test_gcs_dupset.cpp`, `test_bn128_e2e.cpp`, `test_bn128_scale.cpp`, `orbit_gpu_test.cu`, `gate3_bench.sh`: Host/GPU tests and Gate 3 runbook.

---

## 1. Exact `bn-128` Constants & `r - 1` Factorization

- `p = 0x800035859fb80c906d94fd828a58b687` (128-bit)
- `r = 0x800035859fb80c8fb88fe477193955c1` (128-bit, `p / r = 1.0000000000`)
- `u = 1474441105` (`0x57e22f91`), `k = 12`, `E: y^2 = x^3 + 3`, `v_2(p - 1) = 1`
- `6u = 8,846,646,630 = 2 * 3 * 5 * 23 * 12,821,227`
- Complete factorization of `r - 1`:
  ```text
  r - 1 = 2^6 * 3 * 5 * 23 * 37 * 59 * 3469 * 12821227 * 79364361421896080119
  ```
- Divisors `12 | d | (r - 1)` exist all the way up to `2^60.9`, including `d = 6,717,297,249,840` (`2^42.61`, nearest suitable divisor ~21% above `r^(1/3) = 2^42.33`). All divisors `d <= 2^43` still fit in **5 CRT primes** (`prod ~= 2^310.0 > 2^297 >= d * (p-1)^2`), down from 7 for `bls12-184`.

---

## 2. Empirical `L = 1` Orbit-Batch False-Positive Check

`bn-128` has `log p / log r = 1.0000 < 4/3`, so `L = 1` Frobenius traces `T(a) = sum_{h in H} g^(a*h) in F_p` are heuristic rather than covered by the `log p / log r > 4/3` theorem. Full exhaustive coset enumerations on toy BN curves (`p / r ~ 1.000`) show `T(a)` behaves identically to uniform random `F_p`:

| Curve | `p` (bits) | `r` | `p/r` | `|H|` | Cosets | Distinct `T` | Observed FP pairs | Uniform random | Ratio | Max mult |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `u = -2` | 373 (9b) | 349 | 1.0688 | 12 | 29 | 27/29 (93.1%) | 2 | 1.1 | 1.84x | 2 |
| `u = 6` | 55,333 (16b) | 55,117 | 1.0039 | 12 | 4,593 | 4,431/4,593 (96.5%) | 169 | 190.6 | 0.89x | 4 |
| `u = 6` | 55,333 (16b) | 55,117 | 1.0039 | 36 | 1,531 | 1,505/1,531 (98.3%) | 26 | 21.2 | 1.23x | 2 |
| `u = 20` | 6,057,721 (23b) | 6,055,321 | 1.0004 | 12 | 504,610 | 484,200/504,610 (96.0%) | 20,977 | 21,017.0 | 1.00x | 4 |

At 128-bit, this remains a heuristic check (easy to guard by checking `L = 2` if any unexpected collision cluster ever appears in Pass 2).

---

## 3. Verified `GCS-DupSet` Compression vs Shannon Bound

Local `test_gcs_dupset` results (compiled `-O3 -std=c++20 -Wall -Wextra -Werror`, also verified under ASan+UBSan):

| Test | `M` | `K` | `eff_bits` | `bucket_bits` | Measured | Shannon bound | Gap | vs 16 B/entry | Planted recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2-way & 3-way | `2^20` | 4,096 | 27b | 10b | **8.55 b/e** | 8.44 b/e | **+0.11 b** | **15.0x** | 100% |
| `bn-128`-ratio | `2^22` | 16,384 | 29b | 12b | **8.55 b/e** | 8.44 b/e | **+0.11 b** | **15.0x** | 100% |

**Production streaming note:** To keep peak NVMe scratch near `1.0x` final compressed size during Pass 1 (never writing raw `12-16 B/entry` records to disk), compress each RAM-sized shard directly into sorted `GCS` runs and k-way merge compressed runs straight into the final bucket files. For `K = 2^31`, the Pass-2 `DupSet` stores `16 GiB` of keys (`~24–32 GiB` in a compact open-addressed table, or `~64–96 GiB` in `std::unordered_set<uint64_t>` as used in the reference header).

### Storage-Wall Reduction Across `bn-128` Divisors (`M0 = sqrt(pi/2 * r / d)`, `K = 2^31`)

| `d` | `log2(d)` | 1-prime RAM | `M0` | Raw 12 B/e | `GCS-DupSet` (+0.15 b) | Reduction |
|---:|---:|---:|---:|---:|---:|---:|
| `8,360,401,008` | 32.96 | 67 GB | 178.8T | 2,146 TB | **385.5 TB** | 5.6x |
| `33,441,604,032` | 34.96 | 268 GB | 89.4T | 1,073 TB | **181.6 TB** | 5.9x |
| `70,773,173,040` | 36.04 | 566 GB | 61.5T | 737 TB | **121.3 TB** | 6.1x |
| `141,546,346,080` | 37.04 | 1.13 TB | 43.5T | 521 TB | **83.0 TB** | 6.3x |
| `283,092,692,160` | 38.04 | 2.26 TB | 30.7T | 369 TB | **56.8 TB** | 6.5x |
| `1,067,444,075,112` | 39.96 | 8.54 TB | 15.8T | 190 TB | **27.2 TB** | 7.0x |
| `6,717,297,249,840` | 42.61 | 53.7 TB | 6.3T | 76 TB | **10.3 TB** | 7.3x |

Applying a **`t`-bit distinguished-output filter** (`M' = 2^(t/2) * M0` work, `S' = M0 / 2^(t/2)` kept) shrinks `d = 2^34.96` (`t = 4b`) to **39.8 TB** (`4x` compute) and `d = 2^36.04` (`t = 4b`) to **26.5 TB** (`4x` compute), eliminating dedicated PB-scale storage clusters altogether.

---

## 4. Measured GPU 62-Bit NTT Benchmark (`NVIDIA L4`, `SM 8.9`, CUDA 13.0)

Compiled warning-free with `nvcc -O3 -std=c++17 -arch=sm_89 -Xcompiler "-Wall -Wextra" -Xptxas=-v` (`0` spills, `40` regs max for `k_axis_ntt_strided_fast`, `34` regs for `k_axis_ntt_row`). All 10 `verify` checks passed (`k = 8, 12, 16, 20, 24, 26` on `p0`, exercising `num_hi >= 65536` on `k_axis_ntt_row` and `9x9x8` on `k=26`; `blockIdx.z` in `k_axis_ntt_strided_fast` is exercised at `k = 30` in `bench`; plus `p1..p4` round-trip & cyclic convolution at `k = 16`).

- **Measured `cudaMemcpy` D2D roofline (512 MiB):** **`231.4 GB/s`** (card theoretical peak ~300 GB/s).
- **Reference DDR5 CPU baseline (`EPYC 9354`, 64 vCPU, `$5.07/hr`):** `k = 34` fwd `12.831 s` (`1.339e9 elem/s`); `k = 35` opt fwd `31.669 s` (`1.085e9 elem/s`).

| `k` (`log2 N`) | Array | Axes | Fwd | Inv (fused scale) | Rate (`elem/s`) | Effective DRAM BW | % of D2D Roofline | Butterfly |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 24 | 0.12 GiB | `8x8x8` | 4.05 ms | 4.09 ms | `4.142e9` | 198.8 GB/s | 85.9% | 49.7 G/s |
| 26 | 0.50 GiB | `9x9x8` | 21.68 ms | 20.98 ms | `3.096e9` | 148.6 GB/s | 64.2% | 40.2 G/s |
| 27 | 1.00 GiB | `9x9x9` | 43.49 ms | 42.37 ms | `3.086e9` | 148.1 GB/s | 64.0% | 41.7 G/s |
| **28** | **2.00 GiB** | **`7x7x7x7`** | **78.66 ms** | **76.65 ms** | **`3.413e9`** | **218.4 GB/s** | **94.4%** | **47.8 G/s** |
| 29 | 4.00 GiB | `8x7x7x7` | 163.59 ms | 170.66 ms | `3.282e9` | 210.0 GB/s | 90.8% | 47.6 G/s |
| 30 | 8.00 GiB | `8x8x7x7` | 356.47 ms | 360.83 ms | `3.012e9` | 192.8 GB/s | 83.3% | 45.2 G/s |

- Fusing `inv_n_mont` into the final inverse axis cut `k = 30` inverse time from **`419.02 ms -> 360.83 ms` (`-13.9%`)** and `k = 28` from **`107.28 ms -> 76.65 ms` (`-28.6%`)**. *(Prior run before tail-lane zero-init hit `226.1 GB/s` / `97.7%` of D2D roofline on `k = 28`.)*
- At `k = 28..30`, a single `300 GB/s` `L4` runs **`2.25x–2.55x` faster** than an entire 64-vCPU `EPYC 9354` DDR5 box at `k = 34` (and `2.78x–3.15x` faster than `k = 35`).
- Note on occupancy: `7x7x7x7` (`20 KB` SMEM) hit **`94.4%`** of `cudaMemcpy` D2D roofline, whereas `9x9x9` (`70 KB` SMEM, 1 CTA/SM on `L4`) dropped to `64.0%`.

---

## 5. Honest End-to-End `bn-128` Cost Model (Measured vs Projected)

Model assumptions:
- **Streaming:** `7.44` `d`-NTT-equivs per prime per block (calibrated to `bls12-184` `11.1 min/block` on `EPYC 9354`, 5 CRT primes instead of 7).
- **One-time setup:** `(3.5 * log2(d) + 8) * d` NTT-equivs per prime (subproduct tree for `N, D` + Newton inversion).
- **Overhead:** `1.25x` (CRT, hashing, Pass-1/2 GCS I/O).
- **Storage rental reference:** `$10/TB-week` short-term burst NVMe.
- **Projected `8x H100 SXM` (`*`):** `$20/hr`, conservative `1.0e11 elem/s` (`640 GB` HBM3, `26.8 TB/s` aggregate with ~50% NVLink/all-to-all penalty; **`1.5x` swap penalty applied consistently for `d >= 2^35`** when holding `N, D, I` in host DDR5). **Not yet measured on `8x H100` hardware.** Note also `EPYC 9354` column uses the `k = 34` rate (`1.339e9 elem/s`) uniformly; `k = 35` is `1.085e9 elem/s` and larger `d` may slow further.

| `d` | `t` | Work `M'` | Kept `S'` | `GCS-DupSet` | NVMe/wk | `EPYC 9354` (meas. `k=34` rate) | `8x H100 SXM`* (proj.) | Total* (`8x H100` + NVMe) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `2^34.96` | 0b | 89.4T | 89.4T | 181.6 TB | $1,816 | $4,401 | $232 (11.6 h) | **$2,048** |
| `2^34.96` | 2b | 178.8T | 44.7T | 85.2 TB | $852 | $8,773 | $463 (23.2 h) | **$1,315** |
| `2^34.96` | 4b | 357.6T | 22.3T | **39.8 TB** | $398 | $17,518 | $925 (46.3 h) | **$1,323** |
| `2^36.04` | 2b | 122.9T | 30.7T | 56.8 TB | $568 | $6,074 | $481 (24.1 h) | **$1,049** |
| `2^36.04` | 4b | 245.9T | 15.4T | **26.5 TB** | $265 | $12,085 | $957 (47.9 h) | **$1,222** |
| `2^38.04` | 2b | 61.5T | 15.4T | **26.5 TB** | $265 | $3,268 | $259 (12.9 h) | **$524** |

*(Note: even at `d = 2^34.96`, `268 GB`/prime × 3 arrays `N, D, I` = `804 GB > 640 GB` HBM3, so swap overhead applies there too unless streamed differently; with `1.5x` on `d = 2^34.96, t = 4b`, compute is `~$1,388`.)*

**Caveats:**
1. Multi-GPU NVLink transpose (`k = 33..36`) and host-DDR5 prime-swapping (`d >= 2^35`) are **projected**, not yet benchmarked.
2. `d = 2^38.04` (`2.26 TB`/prime) exceeds single-node HBM3 (`640 GB`) and needs a multi-node fabric or large host DDR5.
3. On an `8x H100 SXM` node with `30–60 TB` local NVMe included, `d = 2^36.04` (`t = 4b`, `26.5 TB`) or `d = 2^34.96` (`t = 4b`, `39.8 TB`) fits on **a single rented node** (`~$957–$1,388` compute with `1.5x` swap penalty).
4. `GCS-DupSet` also applies directly to `bls12-184` (cutting `571 TB` raw / `321 TB` `Hash9` down to **`~69.5 TB`** at `K = 2^31` using the same `ceil(eff_bits) + 0.15 b` formula).

---

## 6. Gate 1 & Gate 2 End-to-End Verification Results

### Gate 1 — Host (`test_bn128_e2e`, `-Wall -Wextra -Werror` + ASan/UBSan)
- `fp128` / `fr128` / `F_{p^12}` / `fp12_frobenius_1(g) == g^p` / `g^r == 1` / `g * conj(g) == 1`: **PASS**
- `torus12_orbit_leaf` vs direct `F_{p^12}` Frobenius trace (`16/16` terms, all 11 higher coords `== 0`): **PASS**
- `StreamingGcsDupSet` (`M = 2^18`, 8 shards): compacted **`7.55 b/e` vs `7.44` Shannon (`+0.11 b/e`)**, exact `dup_keys = 1,931`, `peak_disk = 0.33 MiB`, `dupset_ram = 64 KiB` (raw per-shard `10.55 b/e` = `+log2(8)` prior to bucket-prefix partitioning): **PASS**
- Real `bn-128` planted-`x` E2E `G_T` DLP solves at `d = 60` and `d = 120` (`M_A = M_B = 48`): **exact `x` recovered (`cands = 1, fps = 0`)**: **PASS**

### Gate 1/2 — GPU (`orbit_gpu_test`, Colab `NVIDIA L4`, `sm_89`, CUDA 13.0)
Compiled in `9.9 s` (`-std=c++17`) with **zero warnings, zero spills** (`k_crt5_to_fp128`: `36` regs, `1216 B` cmem).
- `CRT5-NTT poly_mul` (`len = 64, 512`) vs schoolbook `F_p`: **bit-exact PASS**
- Real GPU `bn-128` planted-`x` E2E `G_T` DLP solves (`d = 60, 120`, `M_A = M_B = 48`): **exact `x` recovered PASS**
- **Measured 5-prime CRT-NTT + D2H + GCS overhead** (GPU-only pack+CRT is `1.17x–1.23x`; adding D2H brings `k = 24` to `1.52x` before GCS):

| `k` | Outputs | 5-prime NTT | Pack | Garner CRT5 | GPU overhead (`(ntt+pack+crt)/ntt`) | D2H | Single-thread GCS | Compressed (`dups`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 524,288 | 2.31 ms | 0.28 ms | 0.15 ms | **1.18x** | 1.87 ms | 80.97 ms | `8.55 b/e` (sh `8.44`, `2,022`) |
| 22 | 2,097,152 | 13.94 ms | 2.48 ms | 0.69 ms | **1.23x** | 7.21 ms | 338.54 ms | `8.55 b/e` (sh `8.44`, `8,240`) |
| 24 | 8,388,608 | 80.91 ms | 10.87 ms | 2.83 ms | **1.17x** | 28.52 ms | 1,421.98 ms | `8.55 b/e` (sh `8.44`, `32,163`) |

- **Gate 2 engineering finding (fixed by `FastBucketGcs`):** The initial single-threaded `StreamingGcsDupSet` (`5.9M elem/s`) was `17.6x` slower than the `L4` GPU NTT at `k = 24`. Replacing it with multi-threaded bucket-prefixed `FastBucketGcs` (`gcs_fast.hpp`, `64`-bit buffered bit I/O writing real compacted NVMe bucket files) hit **`142.2 M/s` (`~59 ms` for `M = 2^23`, `24.1x` faster — now faster than the `L4` GPU NTT!)** at **`8.55 b/e` vs `8.44` Shannon (`+0.11 b/e`, `326.5 MB/s` NVMe write)**.

### Gate 3 Prep — Multi-GPU 1-All-to-All NTT & Scale Tests
- `prop:cyclic` 5-block streaming (`d = 120, B = 64, M = 320`): **bit-exact PASS**
- Real `bn-128` planted-`x` E2E solves at `d = 240, 480` (`M_A = M_B = 64`): **exact `x` recovered PASS**
- `FastBucketGcs` (`4` runs × `256` real NVMe buckets, `M = 2^20`, ASan+UBSan clean): final **`8.59 b/e` vs `8.44` Shannon (`+0.14 b/e`)**, peak `10.70 b/e`, exact `dups = 3,940`.
- `multi_gpu_ntt verify-dist` (Colab `NVIDIA L4`, `sm_89`, `6.1 s` compile, `0` warnings, `0` spills): **1-all-to-all round-trip + cyclic convolution bit-exact PASS for `P = 2, 4, 8`** (`N = 16,384`) + real `1`-GPU `k = 20` round-trip PASS.

### Gate 3 — Real `8x A100-SXM4-80GB` & Arithmetic Showdown (2026-12-21, `$0.59` total!)
- **Hardware:** Vast.ai `67225282` (`8x A100-SXM4-80GB`, `NV12` full-mesh NVLink, `128` vCPU, `1.0 TiB` RAM, Texas US, `$7.96/hr`; destroyed immediately after).
- **100% PASS on first run (`58 s`):** host Gate 1 + scale + `prop:cyclic`, `ntt62_gpu verify`, `orbit_gpu_test`, `multi_gpu_ntt verify-dist` (`P = 2, 4, 8`), and **real `8-GPU` round-trip** over `NV12`.
- **Measured `8-GPU k = 35` (`256 GiB`) 1-A2A NTT** (now committed to `multi_gpu_ntt.cu`):
  - Initial incast run: `local=571.2 ms + tw=669.1 ms + comm=458.1 ms (65.6 GB/s/gpu) + radP=72.6 ms = 1,771.1 ms` (`1.94e10 e/s`).
  - Conflict-free **`RING-DMA`** (`(s + step) % P`): `comm` **`458.1 -> 118.1 ms` (`3.88x` faster — `254.6 GB/s/gpu` unidir / `509.2 GB/s/gpu` bidir = `85%` of `NV12` peak!)**.
  - 2-level **`BSGS-TW`** (replaces `mont_pow`): `tw` **`669.1 -> 61.5 ms` (`10.9x` faster — `1,117 GB/s/gpu`)**.
  - Combined measured component total: **`823.4 ms` (`4.17e10 e/s`, `2.15x` faster)** — putting `bn-128` (`d = 2^34.96`, incl. `1.17x` CRT & `1.5x` swap) at **`$311` compute** (`t = 0`, `181.1 TB` GCS), **`$621`** (`t = 2`, `85.0 TB`), or **`$1,239`** (`t = 4`, `39.7 TB`).
- **Measured `A100` CRT5 & real-disk `FastBucketGcs`:** `k = 24` CRT5 GPU-only overhead **`1.13x`** (`crt = 1.52 ms` vs `28.98 ms` NTT); `FastBucketGcs` (`M = 2^27 = 134M` items, `1,024` files on `overlayfs`): **`66.6 M/s`**, **`8.55 b/e` vs `8.44` Shannon (`+0.11 b/e`)**, exact `dups = 521,491`.
- **Arithmetic showdown (`solinas64_ntt_gpu`, real `1x A100-SXM4-40GB`, `$0.42/hr`, `k = 32` = `32 GiB`):**

| Backend | `k = 28` fwd / inv | `k = 30` fwd / inv | `k = 32` fwd / inv | `bfly/s` (`k=32`) |
|---|---:|---:|---:|---:|
| **`shoup62`** (Mont elems + Shoup std roots, `3` mul64/bfly) | **`28.14 / 29.13 ms`** | **`122.10 / 127.36 ms`** | **`511.42 / 525.31 ms`** | **`134.4 G/s`** |
| **`mont62`** (lazy Mont, `4` mul64/bfly) | `30.27 / 31.88 ms` | `126.53 / 136.61 ms` | `525.88 / 563.32 ms` | `130.7 G/s` |
| `goldilocks` (`2^64 - 2^32 + 1`, `v_2 = 32`) | `36.65 / 37.37 ms` | `156.29 / 159.56 ms` | `651.71 / 660.31 ms` | `105.4 G/s` |
| `solinas64` (`2^64 - 2^40 + 1`, `v_2 = 40`) | `48.53 / 50.80 ms` | `206.60 / 215.14 ms` | `861.22 / 895.56 ms` | `79.8 G/s` |

- **Next real speedup — DONE (`REG-256` + `Shoup62` + L2 twiddles + fused `ext_tw`):**
  - Per-pass profiling at `k = 32` (`32 GiB`, `68.7 GB/pass` R+W, `A100-SXM4-40GB` D2D roofline `1,374 GB/s`) revealed the shared-memory kernel was ALU-bound on `mul64` (`106.7 ms` `bfly_notw` + `26–27 ms` twiddle per strided axis, `89.0 ms` row axis).
  - Moving `L = 256` to **16-elems/thread register-only `REG-256`** (1 barrier vs 8, `0` barriers via `__syncwarp()` on `k_ntt256_reg_row`, skipping `w = 1` butterflies), adding **Harvey-Shoup butterflies (`3 mul64/bfly`)**, **L1 8-bit `tw_tab` + L2 `tw_full` (`256×256` Shoup for `suf=256`) / `bK` Shoup (`suf<=65536`)**, **fusing `k_dist_twiddle_bsgs` into `k_ntt256_reg_row`**, and templating `k_radixP_only_t<P>` (`0 B` stack frame, down from `64 B`) cut `k = 32` from **`525.88 ms → 292.07 ms` fwd (`1.80×`)** and **`563.32 ms → 317.91 ms` inv (`1.77×`)** (`941.1 GB/s`, `235.3 G bfly/s`, `0` spills)!

| `A100-SXM4-40GB` (`k = 32`, `32 GiB`, `8×8×8×8`) | Fwd | Inv | `dram_eff` | `bfly/s` |
|---|---:|---:|---:|---:|
| `mont62` baseline | `525.88 ms` | `563.32 ms` | `522.9 GB/s` | `130.7 G/s` |
| `shoup62` showdown | `511.42 ms` | `525.31 ms` | `537.5 GB/s` | `134.4 G/s` |
| `shoup62` + `tw_tab` (SMEM) | `487.69 ms` | `493.32 ms` | `563.6 GB/s` | `140.9 G/s` |
| **`REG-256` + `shoup62` + L2-tw** | **`292.07 ms`** | **`317.91 ms`** | **`941.1 GB/s`** | **`235.3 G/s`** |

  - Per-axis breakdown (`k = 32`, `fwd`): `axis 3` (`REG-ROW`) **`51.81 ms` (`1,326 GB/s` = `96.6%` of D2D!)**, `axis 2` (`L2 256×256 Shoup`) **`64.35 ms` (`1,068 GB/s`)**, `axis 1` (`L2 bK Shoup`) **`79.38 ms` (`866 GB/s`)**, `axis 0` (`1-chain`) **`~91.2 ms` (`753 GB/s`)**.
  - Verified bit-exact: `ntt62_gpu verify` (`10/10`), full `4.29B`-element round-trip at `k = 28, 30, 32` (`errs = 0`), `orbit_gpu_test` (`CRT5-NTT` + real `d = 60, 120` E2E solves + `k = 24` CRT5 NTT dropped from `28.98 ms` on 80GB to **`16.53 ms`** on 40GB!), and `multi_gpu_ntt verify-dist` (`P = 2, 4, 8`) with fused `ext_tw`.
  - **Measured `8× A100-SXM4-80GB` (`NV12`, full-mesh NVLink, `k = 35` = `256 GiB`, synchronized):**
    - `local+tw` **`339.92 ms`** + `RING-DMA` `comm` **`118.23 ms` (`254.3 GB/s/gpu` unidir)** + `k_radixP_only_t<8>` `radP` **`41.48 ms` (`1,656 GB/s/gpu` = `96.3%` of `1,720 GB/s` D2D!)** = **`499.63 ms` (`6.877e10 e/s`)** — **`1.65×` faster than `823.43 ms` and `3.54×` faster than the original `1,771.09 ms`!**
    - `k = 34` (`128 GiB`): `local+tw = 187.68 ms`, `comm = 59.38 ms` (`253.1 GB/s/gpu`), `radP = 20.81 ms`, **`tot = 267.87 ms` (`6.413e10 e/s`)**.
    - Single-GPU `k = 32` (`80GB`, D2D `1,720.1 GB/s`): `288.67 ms` fwd / `312.80 ms` inv (`952.2 GB/s`, `238.1 G bfly/s`).
    - `orbit_gpu_test` `k = 24` (`80GB`): CRT5 NTT **`16.58 ms`** (down from `28.98 ms`), `gpu_oh = 1.23×`.
    - **Updated measured `bn-128` compute (`d = 2^34.96`, incl. `1.17×` CRT & `1.5×` swap margin at `$7.90/hr`):** `t = 0`: **`23.7 h` = `$187`** (`181.1 TB`), `t = 2`: **`47.3 h` = `$374`** (`85.0 TB`), `t = 3`: **`66.9 h` = `$529`** (`58.1 TB`), `t = 4`: **`94.5 h` = `$747`** (`39.7 TB`).
