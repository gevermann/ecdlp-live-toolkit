# `bls12_184` — Cyclic-Correlation (CPU + CUDA) & Orbit-Batch Solver

`bls12-184` is a pairing-friendly elliptic curve puzzle on [ecdlp.live](https://ecdlp.live) whose secret order $r$ happens to have a smooth number $r - 1$. Because $r - 1$ breaks down into tiny factors, instead of taking square-root steps ($\approx 2^{62}$ steps), a solver can fold the target group into cyclic Gaussian periods and find collisions via giant polynomial correlations (**NTTs**) in cube-root-scale work ($\approx 2^{39.4}$ elements). This directory implements the full clean-room MIT **cyclic-correlation Freeze-and-Stream engine** (`bls12_184_cc` + `bls12_184_cc_gpu`) as well as the earlier Botrel orbit-batch components.

> **Jargon Guide (First-Use Definitions):** **ECDLP / DLP** (*Elliptic-Curve / Discrete Logarithm Problem*); **CRT / NTT** (*Chinese Remainder Theorem / Number-Theoretic Transform*, exact large-integer polynomial multiplication via fast Fourier transforms mod primes); **Kummer $\sigma^2$-eigenbasis** (basis in $\mathbb{F}_{p^{12}}$ that diagonalizes Frobenius rotations); **Comb** (precomputed table for fast exponentiation without modular inversions); **Torsor-BSGS** (*Baby-Step Giant-Step* collision search); **Hoeffding bound** (probabilistic bound letting us use 8 primes instead of 9 with negligible error); **Rader / Cooley–Tukey** (fast DFT algorithms for prime and composite sizes); **Freeze-and-Stream** (disk-bounded out-of-core tile correlation); and **`O_DIRECT` / `io_uring`** (Linux direct-to-NVMe asynchronous I/O bypassing page cache).

---

## Live Standings (`2027-01-01`) & Parameters (`bls12_184_cc_primes.hpp`)

- **Live `ecdlp.live` #1:** **`23,439,011 ms` (`6.51 h`)** by **`hellkama_eu`** (`2026-12-19`, Azure `Standard_L160iaos_v5`); **#2:** `59,093,986 ms` by **`odinfree`** (`AWS i7ie.48xlarge`, `CAND_730B_P20_PI6`, [proof #4267](https://ecdlp.live/proof/4267)).
- **Curve constants:** `p = 184b`, `r = 124b`, $\log_2 p / \log_2 r = 1.4872 > 4/3$ (`L = 1` regime).
- **Two verified presets in `bls12_184_cc`:**
  1. **`BLS12_184_756G_P24` (`--preset full` / deterministic):** `d = 756,266,626,128` (`2^39.460`) = `12 * 148 * 67 * 6,355,609` (`P = 2^24`), `9 × < 2^50` CPU CRT primes (`log2(prod) = 449.95 > 406.46`), `7 × < 2^62` GPU primes (`896 MiB` VRAM).
  2. **`CAND_730B_P20` (`--preset CAND_730B_P20`, L3-resident Hoeffding):** `d = 730,869,612,564` (`2^39.411`) = `12 * 481 (13*37) * 259 (7*37) * 488,893` (`P = 2^20`, `16 MiB` L3-resident A+B pair), **`8 × < 2^50`** Hoeffding CRT (`43,336 sigma` margin + Las Vegas $g^a = z$ check), `'FZ13'` `FrozenShard10` (**`7.31 TB/tile`** actual = `10 B/rec` + `65,568 B/shard` header/index; `mode_peak_tb_184` uses a conservative `10.08` multiplier = `7.37 TB/tile`).
- **`opta-fz10` hash bits & peak NVMe estimate:** In `bls12_184_cc_stream.hpp`, `fz10` computes a 64-bit hash `h64`, routes shards by `fz10_shard_64` (top `12` bits `[52..63]` for `4096` shards), indexes all `13` middle bits `[39..51]` via `FZ13Index::coarse_sum[8192]`, and packs the low `39` bits (`h39`) + `41`-bit `phi_idx` into `FrozenRec10` (**exact `64`-bit** effective hash for power-of-two `--shards >= 4096`, preserving 10 B/rec on disk). Two-stage prime-buffer scratch plus one `1/12` channel requires `(2 * n_primes + 1/12) * one_prime_tb` in `mode_peak_tb_184` (`73.47 TB` + `m0 * 7.37 TB` conservative = `117.67 TB` at `m0=6`, `132.40 TB` at `m0=8` vs actual `117.32 TB` / `131.94 TB` for `CAND_730B_P20`; `85.47 TB` + `m0 * 7.56 TB` for `BLS12_184_756G_P24`).

---

## Architecture & Streaming Campaign Engine

- **`bls12_184_cc.hpp` / `bls12_184_cc_comb.hpp`:** Exact $\mathbb{F}_{p^{12}}$ tower arithmetic, Kummer conversion, signed-digit comb (`SignedComb184`), cached $\omega^j$ lookup, and empty-vector guards on `solve_bls12_184_cc_zigzag`.
- **`bls12_184_cc_stream.hpp` / `bls12_184_cc_campaign.hpp`:** Out-of-core **Freeze-and-Stream** engine (`opta-gcs87` and `opta-fz10`) with `O_DIRECT` + Linux `io_uring` auto-detection (`bn128_cc_io.hpp`), `--resume` crash recovery, and `--dry-run` preflight.
- **`bls12_184_cc_gpu.cu`:** Reuses `../bn128_cc/bn128_cc_gpu.cu` for `7 × 62`-bit GPU NTTs.

---

## Verification & Benchmarks

- **Host-verified (`make -C solvers/bls12_184 test` & `python3 tests/test_bls12_184.py`):**
  - `test_phase1`, `test_phase2`, `test_phase3_dlp --quick`, `test_phase4_bucket`, `ntt_bench --suite smoke --verify`.
  - `bls12_184_cc selftest`: verifies `omega^(D/12) == p mod r`, Kummer primal/dual trace (`16/16`), `CAND_730B_P20` (`8×<2^50` CRT `16/16`, `n1 = 7*13*37^2` Cooley–Tukey + Rader), disk crash-resume (`opta-gcs87` & `opta-fz10`), fused Phase 1–4 streaming (`118,992/118,992` exact), Freeze-and-Stream eviction, and `load_fp12_target_file_184`.
- **`nvcc`-CI-compiled:** `bls12_184_cc_gpu.cu` compiled on `sm_89` and `sm_120` in CI.
- **Live GPU-benchmarked (RTX 5090 `sm_120`):** `bls12_184_cc_gpu` `7/7` primes exact; `P=2^24` NTT in `2.63 ms` (`19.2G elem/s`).

---

## Build & Run

```bash
make -C solvers/bls12_184 all test
./solvers/bls12_184/bls12_184_cc plan
./solvers/bls12_184/bls12_184_cc bench
./solvers/bls12_184/bls12_184_cc io_bench /tmp 128
./solvers/bls12_184/bls12_184_cc run --preset CAND_730B_P20 --mode opta-fz10 --work-dir /tmp/bls184 --dry-run
make -C solvers/bls12_184 cc-gpu SM=120
python3 tests/test_bls12_184.py --quick
```

## Credits
- **Juho Hanhimäki** (`MIT License`: [`cyclic-correlation-gaussian-period-dlp`](https://github.com/juho-hanhimaki/cyclic-correlation-gaussian-period-dlp), [`bls12-184-campaign`](https://github.com/juho-hanhimaki/bls12-184-campaign)) — `CAND_730B_P20`, `8×50b` Hoeffding CRT, branchless `half_q` `Rader-7/13/37`, V2 `'FZ12'` `FrozenShard10`, and §7 roofline findings.
- **Oli Freuler (`@odin_free`)** — Public proof [`#4267`](https://ecdlp.live/proof/4267) AWS `i7ie.48xlarge` `b=27` reference.
- **Gautam Botrel** (`gbotrel/orbit-batch`) — Original cube-root Gaussian-period framework.
