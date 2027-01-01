# `bn128` — Legacy Orbit-Batch Storage-Wall Breaker (`GCS-DupSet`) & GPU 62-Bit NTT

In plain English, `bn-128` is a 128-bit pairing-friendly curve on [ecdlp.live](https://ecdlp.live) (all-time #1: **`10.73 h` / `38,642,343 ms`** by `hellkama_eu`). This directory tackles the "storage wall" of storing billions of intermediate polynomial outputs by compressing sorted hash differences down to `8.55 bits/entry` and running high-bandwidth 62-bit polynomial transforms (**NTTs**) across multiple GPUs.

> **Jargon Guide (First-Use Definitions):** **DLP** (*Discrete Logarithm Problem*); **GCS / `GCS-DupSet`** (*Golomb-Coded Sets* two-pass duplicate finder achieving near-Shannon-limit compression); **NTT** (*Number-Theoretic Transform*, exact fast Fourier transform mod a prime); **`REG-256`** (*register-resident 256-point GPU NTT block tile*); **CRT** (*Chinese Remainder Theorem*, combining 5 62-bit primes to represent 310-bit integers); **Harvey-lazy / Shoup** (overflow-free modular butterfly tricks); **BSGS** (*Baby-Step Giant-Step* collision search); **NVLink / `RING-DMA`** (conflict-free peer-to-peer GPU ring transfers); and **SMEM** (*GPU Shared Memory*).

> **Deprecation / Lineage Note:** `solvers/bn128/` is the **earlier rational-series orbit-batch prototype** for `bn-128`. For **production `bn-128` runs**, use **[`solvers/bn128_cc/`](../bn128_cc/README.md)** (the clean-room MIT multiplicative-shift cyclic-correlation engine, which cuts algebraic work by `4.50×`, shrinks active GPU memory from `> 268 GB/prime` to `< 10 GB/GPU`, and fits a full solve on a single `138 TB` local-NVMe VM). `solvers/bn128/` is preserved and tested because its `REG-256` 62-bit GPU NTT (`ntt62_gpu.cu`), multi-GPU `RING-DMA` (`multi_gpu_ntt.cu`), and `GCS-DupSet` compression (`gcs_dupset.hpp` / `gcs_fast.hpp`) remain foundational building blocks.

---

## Build & Verification

- **Host-verified (`make -C solvers/bn128 clean test`):** `test_gcs_dupset`, `test_bn128_e2e` (real `bn-128` planted-`x` solves at `d = 60, 120`), and `test_bn128_scale` (`FastBucketGcs`, `prop:cyclic`, `d = 240, 480`).
- **`nvcc`-CI-compiled:** `ntt62_gpu.cu`, `orbit_gpu_test.cu`, `multi_gpu_ntt.cu`, `solinas64_ntt_gpu.cu` on `sm_89` and `sm_120`.
- **Live GPU-benchmarked (`NVIDIA L4` `sm_89` & `8× A100-SXM4`):** `k = 32` `REG-256` `shoup62` hit **`288.67 ms`** fwd (`952.2 GB/s`) on A100-80GB; `8× A100` `k = 35` (`256 GiB`) 1-all-to-all NTT hit **`499.63 ms`** (`6.877e10 elem/s`).

```bash
# Host unit & scale tests (zero external dependencies)
make -C solvers/bn128 clean test
./solvers/bn128/test_bn128_scale bench-gcs 23

# CUDA build & GPU tests (SM=80 A100, SM=89 Ada/L4, SM=120 RTX 5090)
make -C solvers/bn128 gpu gpu_e2e multi_gpu solinas SM=80
./solvers/bn128/ntt62_gpu verify
./solvers/bn128/orbit_gpu_test
./solvers/bn128/multi_gpu_ntt verify-dist
```

---

## Key Files
- `bn128_field.hpp`, `frob_bsgs128.hpp`, `orbit_bn128.hpp`: Native 128-bit Montgomery arithmetic, $\mathbb{F}_{p^{12}}$ tower, Frobenius BSGS, and 2-pass `GCS-DupSet` solver.
- `gcs_dupset.hpp`, `gcs_external.hpp`, `gcs_fast.hpp`: Reference, streaming, and multi-threaded NVMe `FastBucketGcs` (`142.2 M/s` host, `66.6 M/s` on A100 overlayfs).
- `ntt62_gpu.cuh` / `ntt62_gpu.cu`, `multi_gpu_ntt.cu`, `solinas64_ntt_gpu.cu`: Reusable 62-bit GPU NTTs and multi-GPU `RING-DMA` (`solvers/bn128_cc/` and `solvers/bls12_184/` build directly on these techniques).
