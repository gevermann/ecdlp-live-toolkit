# `bn128_cc` — Production Cyclic-Correlation Solver for `bn-128`

In plain English, `bn-128` is a 128-bit pairing-friendly curve on [ecdlp.live](https://ecdlp.live) (all-time #1: **`10.73 h` / `38,642,343 ms`** by `hellkama_eu`). Earlier approaches required hundreds of gigabytes of active RAM per prime (`solvers/bn128/`). `bn128_cc` is the **production solver**: it reorganizes the math around multiplicative cyclic cross-correlations so a full `bn-128` attack runs out-of-core on a single high-NVMe server (`< 10 GB` VRAM per GPU on the CUDA path, or `136.6 TB` peak NVMe on CPU).

> **Jargon Guide (First-Use Definitions):** **DLP** (*Discrete Logarithm Problem*); **CRT / NTT** (*Chinese Remainder Theorem / Number-Theoretic Transform*, fast exact polynomial multiplication across 6×50-bit CPU primes or 5×62-bit GPU primes); **Kummer $\sigma^2$-eigenbasis** (basis diagonalizing Frobenius rotations in $\mathbb{F}_{p^{12}}$); **Comb** (precomputed table avoiding modular inversions); **Torsor-BSGS** (*Baby-Step Giant-Step* collision search); **IFMA52** (Intel AVX-512 52-bit integer fused multiply-add instructions); **`GCS-87b` / `FrozenShard10`** (Golomb-Rice compressed vs uncompressed 10-byte shard formats); and **`O_DIRECT` / `io_uring`** (Linux asynchronous direct NVMe I/O).

---

## Architecture Highlights

1. **Multiplicative-Shift Cyclic Correlation:** Evaluates $C_{\alpha,\beta}[j] = \sum_{m=0}^{d-1} g^{\alpha \omega^m} z^{\beta \omega^{m+j}}$ via 3-level Frobenius-folded splitting (`d = 1,309,303,701,240 = 2^40.252`, `P = 2^25`), eliminating subproduct trees and Newton inversions (`4.50×` less work than rational-series orbit-batch).
2. **Sharpened $\le 14$-mul Kummer Basis & Zero-Cost `R_M^{-2}`:** Absorbs Montgomery scaling cancellation directly into Explicit-CRT.
3. **Signed-Digit Free-Inversion Comb + Torsor-BSGS:** Uses $x^{-1} = \sigma^6(x)$ and `0` variable-base exponentiations.
4. **Consume-and-Replace Option-A + `GCS-87b` / `FrozenShard10` Streaming (`bn128_cc_stream.hpp`, `bn128_cc_campaign.hpp`):**
   - `6 × < 2^50` Harvey-lazy CPU primes (`bn128_cc_simd.hpp` AVX-512 IFMA52 + portable ARM64/x86 fallback) and `5 × < 2^62` GPU primes (`bn128_cc_gpu.cu`, `P = 2^25`, `< 10 GB` VRAM).
   - Single-node footprint: `Option-A + GCS-87b, M0 = 9` peaks at **`136.6 TB`** (fits Azure `Standard_L160iaos_v5` `138.2 TB` NVMe; `M0 = 6` fits AWS `i7ie.48xlarge` `120 TB` NVMe at `112.9 TB`).

---

## Verification & Benchmarks

- **Host-verified (`make -C solvers/bn128_cc test`):** Passes `-Wall -Wextra -Werror` on macOS ARM64 and Linux x86_64 (`Mod128`, $\mathbb{F}_{p^{12}}$, Kummer primal/dual trace `16/16`, `50b` packer, `SignedComb128`, `ExplicitCRT`, `d = 102,120` blind Zig-Zag $P_\infty$ recovery, fused Phase 1–4 streaming `102,120/102,120`, disk crash-resume, and Freeze-and-Stream eviction).
- **`nvcc`-CI-compiled:** `bn128_cc_gpu.cu` compiled on `sm_89` and `sm_120` in CI.
- **Live GPU-benchmarked (`NVIDIA A100-SXM4-40GB`, `sm_80`):** `5/5` `BN128_PRIMES62` exact; `P = 2^25` full convolution in **`10.16 ms`** (`9.9 G elem/s`).

---

## Build & Run

```bash
# Host build & tests (zero external dependencies)
make -C solvers/bn128_cc test
./solvers/bn128_cc/bn128_cc plan
./solvers/bn128_cc/bn128_cc bench

# CUDA inner-NTT build (SM=80 A100, SM=89 Ada/L4, SM=120 RTX 5090)
make -C solvers/bn128_cc gpu SM=120
./solvers/bn128_cc/bn128_cc_gpu

# Full campaign dry-run / launch (see solvers/bn128_cc/scripts/setup_nvme_raid.sh & solvers/bn128_cc/scripts/run_bn128_campaign.sh)
./solvers/bn128_cc/bn128_cc run --preset full --mode opta-gcs87 --m0 9 \
  --work-dir /mnt/nvme0/bn128_cc --threads 80 --shards 4096 --comb-bits 20 \
  --target-file /path/to/bn128_target.hex --dry-run
```

## Credits
- **Juho Hanhimäki** (`MIT License`: [`cyclic-correlation-gaussian-period-dlp`](https://github.com/juho-hanhimaki/cyclic-correlation-gaussian-period-dlp), [`bls12-184-campaign`](https://github.com/juho-hanhimaki/bls12-184-campaign)) — Multiplicative-shift cyclic correlation, Kummer eigenbasis conversion, `CAND_2619B_P20x25`, Hoeffding CRT, `Rader-7/13/37`, `FrozenShard10`, `GR78`, and Freeze-and-Stream.
- **Gautam Botrel** (`gbotrel/orbit-batch`) — Prior $G_T$ Gaussian-period framework.
