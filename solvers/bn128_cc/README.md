# `bn128_cc` — Multiplicative-Shift Cyclic-Correlation Solver for `bn-128`

Clean-room MIT implementation of the **multiplicative-shift cyclic-correlation Gaussian-period** framework for `bn-128` (`ecdlp.live`), replacing Botrel's rational-series orbit-batch pipeline (`solvers/bn128/`) with:

1. **Zero subproduct trees, zero Newton inversion, zero rational-series streaming** — evaluates
   $$C_{\alpha,\beta}[j] = \sum_{m=0}^{d-1} g^{\alpha \omega^m} z^{\beta \omega^{m+j}}$$
   via 3-level Frobenius-folded splitting (`d = 12 * 370 * 23 * 12,821,227 = 2^40.252`, `kappa = 1`, `P = 2^25`).
2. **Sharpened ≤14-mul Kummer $\sigma^2$-eigenbasis conversion** (`xi = 5 + i`, shift-add `0`-mul `mul_xi`) with **zero-cost `R_M^{-2}` Montgomery cancellation** absorbed into Explicit-CRT.
3. **Signed-digit free-inversion multi-window comb** (`x^{-1} = sigma^6(x)`) + **Comb-Powered Frobenius Direct Torsor-BSGS** (`0` variable-base exponentiations, `0`-mul Frobenius-invariant `c_{0,0}` hash).
4. **Two deterministic CRT prime sets** (both strictly above `d * (p - 1)^2 ≈ 2^294.25` — **25% fewer primes than `bls12-184`** because `bn-128` `p` is 128-bit!):
   - **CPU:** `6 × < 2^50` Harvey-lazy primes (`log2(prod) = 299.92`, `4q < 2^52`, fused 50-bit packer `6.25 B/elem`).
   - **GPU (`bn128_cc_gpu.cu`):** `5 × < 2^62` primes (`log2(prod) = 310.00`, `P = 2^25` = `256 MiB`/prime — `< 10 GB` VRAM!).
5. **1-slot rolling Zig-Zag `P_∞` + `Option-A` + `GCS-87b` / `FrozenShard10` planner** fitting **`bn-128` on a single `138 TB` local-NVMe node (`136.6 TB` peak, `M0 = 9`, `E[M] = 13.61`, zero remote upload bottleneck)**.

## Credits
- **Juho Hanhimäki** (`@hellkama_eu`) — Multiplicative-shift cyclic correlation, ≤14-mul Kummer $\sigma^2$-eigenbasis conversion (Prop. 3.3), zero-cost `R_M^{-2}` cancellation, signed-digit free-inversion comb (Lemma 3.8), Comb-Powered Frobenius Direct Torsor-BSGS (Lemma 3.9), 50-bit Harvey-lazy packing, **`CAND_2619B_P20x25`** (`12 * 4,255 * 4 * 12,821,227`, `P = 2^20 * 5^2`), `6×48b` Hoeffding-bounded CRT (`6 B/elem`, `pack8_48bit`), branchless `half_q` `Rader-7/13/37`, V2 `'FZ12'` `FrozenShard10` (`32 KiB` `coarse_sum[4096]`), `GR78` + write-once `43`-bit index sidecar (`WriteOnceIndex43Sidecar`), live Freeze-and-Stream (`#3829`, `10.05 h / $114.50` on `15× L32aos_v4`), and Zig-Zag `P_∞` / Option-A scheduling (`MIT License`):
  - [`juho-hanhimaki/cyclic-correlation-gaussian-period-dlp`](https://github.com/juho-hanhimaki/cyclic-correlation-gaussian-period-dlp)
  - [`juho-hanhimaki/bls12-184-campaign`](https://github.com/juho-hanhimaki/bls12-184-campaign)
- **Gautam Botrel** — Prior `G_T` Gaussian-period cube-root framework (`orbit-batch`, `gbotrel/papers`).

## Build & Test

Host (zero external dependencies, `-Wall -Wextra -Werror`):
```bash
make -C solvers/bn128_cc test
./solvers/bn128_cc/bn128_cc plan
./solvers/bn128_cc/bn128_cc bench
```

GPU (`5 × 62-bit`, `P = 2^25`, `< 10 GB` VRAM; set `SM=80` for A100, `SM=89` for L4/4090, `SM=90` for H100/H200, `SM=120` for 5090):
```bash
make -C solvers/bn128_cc gpu SM=80
./solvers/bn128_cc/bn128_cc_gpu
```

## Exact `bn-128` Blueprint (`./bn128_cc plan`)

- `d = 1,309,303,701,240` (`2^40.252`) = `12 * 370 * 23 * 12,821,227`, `kappa = 1` exact (`omega = 0x153a8d7f53e8fc55ac9f5bdb50dc2947`).
- `1` prime (`50b` packed, `12 * n * 6.25 B`): **`8.18 TB`** | `1` vertex (`6p`): **`49.10 TB`** | `Option-A` (`8p`): **`65.47 TB`**.
- `1` frozen tile: `FrozenShard10` (`10 B/rec`) = **`13.09 TB`** | `GCS-87b` (`48.30 b/e` exact Shannon + `0.11 b`, recomputes only `2` colliding tiles on hit) = **`7.90 TB`** | `GCS-56b` (`2-pass`) = **`2.83 TB`**.

| Schedule / Storage Mode | `M0` | `E[M]` | `E[F]` | Eff. Work | Peak NVMe |
|---|---:|---:|---:|---:|---:|
| `Option-A + FrozenShard10 (1p)` | `5` | `18.11` | `32.33` | `23.71 T` | `130.9 TB` |
| `Option-A + GCS-87b (i7ie,120)` | `6` | `16.27` | `27.77` | `23.92 T` | `112.9 TB` |
| **`Option-A + GCS-87b (138TB!)`** | **`9`** | **`13.61`** | **`20.15`** | **`20.44 T`** | **`136.6 TB`** |
| `2-Vtx + GCS-87b (138TB!)` | `5` | `18.11` | `32.33` | `26.32 T` | `137.7 TB` |
| `2-Vtx + GCS-56b (2-pass)` | `12` | `12.67` | `16.57` | `33.18 T` | `132.2 TB` |
| `2-Vtx + FrozenShard10` | `12` | `12.67` | `16.57` | `16.59 T` | `255.3 TB` |
| `Option-A + FrozenShard10 (inf)` | `20` | `12.16` | `13.53` | `15.92 T` | `327.3 TB` |

*Note: `bn-128` has `p / r = 1.0000`, so `L = 1` remains heuristic (synthetic `k = 2` BN-like audits and our toy BN checks matched uniform random collision rates).*

## Where to Rent a Single `120–138 TB` Local-NVMe AVX-512 Box

| Provider / SKU | CPU / ISA | RAM | Local NVMe | On-Demand | Spot (approx.) | Best Preset |
|---|---|---:|---:|---:|---:|---|
| **Azure `Standard_L160iaos_v5`** (`eastus`, `westus3`) | AMD EPYC 9005 Turin (80c/160t, AVX-512 IFMA52) | `1,040 GiB` | **`138.2 TB`** (9 drives) | `$26.82/hr` | **`~$5.36/hr`** | `Option-A + GCS-87b, M0 = 9` (`136.6 TB`) |
| **AWS `i7ie.48xlarge` / `metal-48xl`** (`us-east-1`, `us-west-2`, `eu-north-1`) | Intel Xeon 5th Gen Emerald Rapids (192 vCPU, AVX-512 IFMA52) | `1,536 GiB` | **`120.0 TB`** (16×7.5 TB Gen5) | `$24.95/hr` | **`~$2.61–$6.30/hr`** | `Option-A + GCS-87b, M0 = 6` (`112.9 TB`) |
| **Custom Bare Metal** (AlphaVPS, Leaseweb, NovoServe, DataPacket) | AMD EPYC 9004/9005 (AVX-512) | `512 GiB–1 TiB` | `120–150 TB` U.2/U.3 | Monthly quote | — | Custom 1-month lease |

*Tip: Local NVMe is ephemeral on Spot — keep `campaign_state.json` + tiles on RAID-0 and remember AWS/Azure give short preemption notices (up to 2 min).*

## Campaign Engine & Provisioning Scripts

New campaign modules in `solvers/bn128_cc/`:
- `bn128_cc_simd.hpp`: AVX-512 **IFMA52** (`vpmadd52huq`/`vpmadd52luq`) 8-lane 50-bit Harvey-lazy Shoup butterflies (`4q < 2^52`) with bit-exact scalar fallback on ARM64/non-IFMA hosts.
- `bn128_cc_io.hpp`: `io_uring` + `O_DIRECT` (auto-detected via `pkg-config liburing` on Linux, POSIX `pread`/`pwrite` fallback elsewhere; `io_uring` is enabled only on large Phase 3 striped files), `GCS-87b` Golomb-Rice codec (whole-header+payload FNV-1a-seeded 64-bit word-wide integrity checksums), `FrozenShard10` (`39b` hash + `41b` index), and atomic `campaign_state.json` checkpoints.
- `bn128_cc_campaign.hpp`: multi-threaded per-prime tile evaluator, disk-backed Option-A scratch files, single-pass `GCS-87b` hit-tile recompute, `--resume` crash recovery, and `--dry-run` preflight.
- `bn128_cc_stream.hpp`: Out-of-core **fused Phase 1–4 Consume-and-Replace Option-A** streaming engine (peak = `7 × 8.18 TB = 57.3 TB` during Phases 1–3 + `M0 × 7.90 TB` frozen `GCS-87b` tiles — strictly inside `136.6 TB` at `M0 = 9`, `112.9 TB` at `M0 = 6`; streamed tiles past `M0` are merge-joined and discarded without persisting `.g87` shards):
  - **Fused Phase 1+2:** Generates `A_hat` / `B_hat` directly in one `j`-striped pass with zero-heap `DFTWorkspace` (**eliminates Phase 2 disk reads/writes**).
  - **Lock-free Phase 3:** Per-thread `DirectStripeFile` (`O_DIRECT` + `io_uring`, `4 KiB`-aligned rows: `+0.0018%` on `bn-128`), **zero `io_mu` mutex**, writes `S_slot` directly (**eliminates separate `IDFT_{n1}` pass**).
  - **Fused Phase 4:** Streams `S_slot` directly across all 6 primes & 12 channels, runs `IDFT_{n1} + IDFT12 + Explicit-CRT + zero-sentinel + Hash87` in RAM (**eliminates `out_s` pass**), stages compact **`10 B/rec`** records via short-lived `O_APPEND` writes (never holding `4,096` FDs open) when `num_shards` is pow2 in `[256, 2^23]` (`4096` shards ≈ **`8.3–12.2 GB`/shard** RAM when unpacked + sorted + joined on `bn-128`), runs two-pointer sorted merge-join, recomputes only colliding tiles on hit (multi-threaded), and skips persisting tiles past `M0`.
  - **Measured on `PRESET_BN128_TEST` (`102,120` elems, `use_direct=false` apples-to-apples):** disk I/O **`61.13 MB → 28.01 MB` (`2.18×` less!)**, tile wall time **`1.23 s → 0.32 s` (`3.84×` faster!)**, exact `a` recovered!
  - **Projected full `bn-128` (`Option-A + GCS-87b, M0 = 9, E[M] = 13.61`, Azure `L160iaos_v5` `~$5.36/hr` Spot):** **`~399.8 TB/tile`** (10 B staging) → **`~35 hrs` (`~$186`) at `43.5 GB/s`** or **`~18–21 hrs` (`~$95–$115`) at `70–85 GB/s`** sustained!
- `scripts/setup_nvme_raid.sh` (dry-run by default; `--apply` formats `mdadm` RAID-0 + XFS `reflink=0,rmapbt=0`) and `scripts/run_bn128_campaign.sh` (runs `selftest`, `bench`, disk E2E, `test-stream`, `io_bench`, and `--dry-run`).

```bash
# On a rented Azure L160iaos_v5 (138 TB, M0=9) or AWS i7ie.48xlarge (120 TB, M0=6):
./solvers/bn128_cc/scripts/setup_nvme_raid.sh
./solvers/bn128_cc/scripts/setup_nvme_raid.sh --apply --devs '/dev/nvme1n1 /dev/nvme2n1 ...'
./solvers/bn128_cc/scripts/run_bn128_campaign.sh /mnt/nvme0/bn128_cc opta-gcs87 9

# Launch full bn-128 campaign (24 hex limbs: g.c[0..5].(c0,c1), z.c[0..5].(c0,c1)):
tmux new -s bn128 './solvers/bn128_cc/bn128_cc run --preset full --mode opta-gcs87 --m0 9 \
  --work-dir /mnt/nvme0/bn128_cc --threads 80 --shards 4096 --comb-bits 20 \
  --target-file /path/to/bn128_target.hex --resume 2>&1 | tee -a /mnt/nvme0/bn128_cc/campaign.log'
```

*Readiness status:* Full out-of-core **Consume-and-Replace Option-A + sharded `GCS-87b` Phase 1–4 streaming** is implemented, verified **bit-exact across all `102,120/102,120` elements** (`PRESET_BN128_TEST`, `16` shards, multi-stripe `Phase 2`, crash-resume, Freeze-and-Stream eviction, exact `a` recovery), and wired to `--preset full`. Next step is a live bring-up benchmark (`io_bench` + `bench` + AVX-512 IFMA52 + `liburing` check) on a rented `120–138 TB` local-NVMe node before launching the full solve.

## Measured Verification & Benchmarks

All host selftests (`Mod128`, `F_{p^12}`, Kummer `≤14`-mul primal/dual trace `16/16`, `50b` packer, `SignedComb128` `16/16`, `6×50b` & `5×62b` Explicit-CRT `R_M^{-2}` cancellation, 3-level cyclic correlation `d = 102,120` `16/16` bit-exact, blind Zig-Zag `P_∞` E2E recovery `d = 102,120`) pass on both macOS ARM64 (`-Wall -Wextra -Werror` + ASan/UBSan) and Linux x86_64.

### Single-Thread Host Microbenchmarks (Measured)

| Benchmark | Linux x86_64 (1T, portable) | Linux x86_64 (1T, AVX-512 IFMA52 i7-11800H) | macOS ARM64 (1T) |
|---|---:|---:|---:|
| `comb12` + Kummer `to_normal12` | `0.038 M leaves/s` | `0.062 M leaves/s` | `0.133–0.170 M leaves/s` |
| `50b` Harvey-Shoup NTT `P = 2^20` (`fwd+inv`) | `65.89 ms` (`31.8 M elem/s`) | **`20.03 ms` (`104.7 M elem/s`, `3.29×`)** | `12.03–21.02 ms` (`99.8–174.3 M elem/s`) |
| `50`-bit fused pack (`6.25 B/elem`) | `5.88 GB/s` | **`10.56 GB/s`** | `10.55–11.56 GB/s` |
| `6`-prime Explicit-CRT | `4.54 M recs/s` | **`13.18 M recs/s`** | `16.45–23.94 M recs/s` |

### GPU `5 × 62-bit` Inner-NTT Suite (`NVIDIA A100-SXM4-40GB`, `sm_80`, Measured)

- `ptxas`: `0` spills, `0 B` stack frame (`k_strided_shoup`: `40` regs, `k_row_shoup`: `29` regs, `k_pointwise_mul`: `22` regs).
- Correctness: **`5/5` `BN128_PRIMES62[0..4]`** verified bit-exact on `k = 16` cyclic convolution.

| Size `P` | Buffer / Prime | Full Conv (`fwd+fwd+pw+inv`) | Throughput |
|---|---:|---:|---:|
| `2^20` | `8.0 MiB` | `0.32 ms` | `3.15e+03 conv/s` (`9.9 G elem/s`) |
| `2^24` | `128.0 MiB` | `4.78 ms` | `2.09e+02 conv/s` (`10.5 G elem/s`) |
| **`2^25`** | **`256.0 MiB`** | **`10.16 ms`** | **`9.84e+01 conv/s` (`9.9 G elem/s`)** |

### Extrapolation vs Measurement Note (Inner-NTT GPU ALU Only)

- **Projected from measured `10.16 ms` (`8× A100`, linear scaling, no `REG-256`):** `12 * 5 * 8,510 = 510,600` `P = 2^25` convs/tile → **`~10.8 min/tile`**. At `E[M] = 12.16`–`13.61` tiles, that is **`~2.2–2.5 hrs`** of inner-NTT GPU ALU (excluding tile-generation/comb, host I/O, and outer `n1/n2` steps).
- **Projected with `REG-256` port (`unmeasured` in `bn128_cc_gpu.cu`):** `~6.8 min/tile` → **`~1.4–1.5 hrs`** inner-NTT GPU ALU across `8× A100`.

## Comparison vs Prior `solvers/bn128/` (Botrel Rational-Series)

- **Algorithmic work:** `2^52.67 → 2^50.50` $\mathbb{F}_p$-eq (**`4.50×` less work**, Table 3 of `cyclic-correlation-gaussian-period-dlp`).
- **Active FFT memory:** `> 268 GB`/prime (`804 GB` for `N, D, I`) → **`< 10 GB` per GPU** (`P = 2^25` = `256 MiB`/prime).
- **Single-node feasibility:** Fits inside a single **`138 TB` local-NVMe** CPU VM (`Option-A + GCS-87b`, `136.6 TB` peak) or a **single `< 10 GB`/GPU** node with `256–300 TB` NVMe, eliminating remote upload bottlenecks.
