# ecdlp-live-toolkit

[![ci](https://github.com/gevermann/ecdlp-live-toolkit/actions/workflows/ci.yml/badge.svg)](https://github.com/gevermann/ecdlp-live-toolkit/actions/workflows/ci.yml)

**What this project is (in plain English):** Every day at midnight UTC, [ecdlp.live](https://ecdlp.live) publishes a fresh math puzzle based on elliptic-curve cryptography — the same kind of math that protects HTTPS websites and digital signatures, shrunk down to educational benchmark sizes. Given a public starting point $G$ and a target point $Q = dG$, the goal is to recover the secret multiplier $d$ (called the **ECDLP**, or *Elliptic-Curve Discrete Logarithm Problem*) and submit a signed proof as fast as possible. This repository provides the low-latency midnight race runner, public randomness listeners (`drand`), and specialized solvers across CPU, NVIDIA CUDA GPUs, and Apple Metal.

> **Educational & Benchmark Scope:** Every solver here targets public `ecdlp.live` benchmark curves (`36`–`512`-bit fields across prime-field, supersingular, characteristic-3, and pairing-friendly ladders). Real-world cryptography uses much larger curves (`256`-bit+ generic prime curves or `128`-bit+ effective security) that remain completely out of reach. Also per project scope, `eccp-131` is explicitly excluded from state-of-the-art (**SOTA**) upgrade targets (`solvers/prime_mid/params/eccp131.txt` is preserved for completeness).

> **Jargon Guide (First-Use Definitions):** **Pollard's rho** is a memory-light random-walk collision search; **BSGS** (*Baby-Step Giant-Step*) is a fast meet-in-the-middle lookup for tiny curves; **DP** (*Distinguished Point*) is a walk checkpoint saved so parallel workers can detect collisions; **GLV** (*Gallant–Lambert–Vanstone*) exploits curve symmetry to shrink search work; **WarpSpec** is a GPU warp-specialization layout (`15` worker warps + `1` coordinator warp); **PTX** (*Parallel Thread Execution*) is NVIDIA's low-level GPU assembly language; **VRAM** (*Video RAM*) is onboard GPU memory; **FB** (*Factor Base*) is a table of precomputed prime-ideal logarithms; **HF** (*Hugging Face*) hosts large external precomputed table archives; **NFS / STNFS / SexTNFS** (*Number Field Sieve / Special Tower NFS / Sextic Tower NFS*) with **3LP** (*Three-Large-Prime* cofactoring), **LPB** (*Large Prime Bound* filtering cutoff), and **QPA** (*Quasi-Polynomial Algorithm*) solve special pairing-friendly curves using algebra; **BWC** (*Block Wiedemann Coppersmith*) and **CG** (*Conjugate Gradient*) solve sparse linear equation systems; **GCS** (*Golomb-Coded Sets*) compresses hash sets for streaming; **XGCD** (*Extended Greatest Common Divisor*, with `half-XGCD` splitting wide Euclidean steps) computes modular inverses and lattice reductions; **TLS** (*Transport Layer Security*) encrypts HTTPS connections; **ECDSA** (*Elliptic Curve Digital Signature Algorithm*) signs submitted proofs; **LLL** (*Lenstra–Lenstra–Lovász*) shrinks lattice vectors; **CRT / NTT** (*Chinese Remainder Theorem / Number-Theoretic Transform*) multiply giant polynomials; and **RFC 9380** (**SSWU / SVDW / TI**) defines standard ways to map public randomness onto curve points.

---

## Live `ecdlp.live` Results (`2027-01-01` Snapshot)

The live standings below come from the verified `2027-01-01` `ecdlp.live/api/overview` (`round 35319412`, `47` curves, `4,370` total verified breaks) and `ecdlp.live/api/leaderboard?scope=alltime&curve=all` responses. Open [docs/hall_of_fame_all.html](docs/hall_of_fame_all.html) in a browser for live standings.

**Evidence labels used throughout this repository:**
- **Host-verified:** Compiled and run directly on the CPU/host (via `make test-all`, `ctest`/`unittest`, or `-Wall -Wextra -Werror` C/C++ builds).
- **`nvcc`-CI-compiled:** Compiled for NVIDIA `sm_89` (RTX 4090) and `sm_120` (RTX 5090) by GitHub Actions ([`.github/workflows/cuda-compile.yml`](.github/workflows/cuda-compile.yml)), without a live GPU runtime attached in CI.
- **Live GPU-benchmarked:** Measured on real rented NVIDIA hardware (RTX 5090 / A100 / L4) or submitted on `ecdlp.live`.

| Curve | Repo Solver / Backend | Precomputed Table / Footprint | Host-Verified / GPU Benchmark | Live `ecdlp.live` #1 (`2027-01-01`) |
|---|---|---|---|---|
| **`ecdlp-36`** | CPU (`solvers/small/pre.c`) | `4 MB` (local build) | `< 1 ms` solve (host-verified) | **`159 ms`** (`2 ms` cmp, `jok2000`) |
| **`ss-36`** | CPU (`solvers/small/pre.c`) | `4 MB` (local build) | `< 1 ms` solve (host-verified) | **`160 ms`** (`2 ms` cmp, `jok2000`) |
| **`ecdlp-52`** | CPU (`solvers/small/pre.c`) | `512 MB` (local build) | `1–6 ms` solve (host-verified) | **`174 ms`** (`6 ms` cmp, `jok2000`) |
| **`ss-52`** | CPU (`solvers/small/pre.c`) | `512 MB` (local build) | `8–9 ms` solve (host-verified) | **`173 ms`** (`3 ms` cmp, `jok2000`) |
| **`ss-68`** | CPU (`pre.c` + `field68.inc`) | `2.0 GiB` (`2^28`, `DPBITS=12`) | `43 ms` mean `SB=32` M6; `FE128` build self-check (host-verified) | **`182 ms`** (`17 ms` cmp, `jok2000`) |
| **`ecdlp-64`** | CPU (`pre.c`); CUDA (`pre64.cu` + `pre64_host.h`) | `2.0 GiB` (`268M` DPs) | `small_hosttest` (host-verified); `36.57 Gsteps/s` (`pre64.cu` `W=4`, RTX 5090, live GPU-benchmarked) | **`208 ms`** (`2 ms` cmp, `rossng`, 1× RTX 5090) |
| **`ecdlp-80`** | CUDA (`solvers/pre80/pre80.cu`, `15+1` WarpSpec) + Metal | `25.7 GB` + `38.5 GB` sidecar | `70.69 Gsteps/s` (`W=8, T=81600`, RTX 5090, live GPU-benchmarked); `pre80.m` Metal host-verified | **`330 ms`** (`105 ms` cmp, `odinfree`, `pre80-6gpu` — **toolkit holds #1**) |
| **`ecdlp-96`** | CUDA (`solvers/pre96/pre96.cu`, `15+1` WarpSpec + `fe32`) | `5.7 GiB` (`~765M` DPs) | `hosttest96` `313,232` checks + PTX verifier (host-verified); `59.24 Gsteps/s` (RTX 5090, live GPU-benchmarked) | **`32,084 ms`** (`21.48 s` cmp, `Hatted_Magi`, 8× PRO 6000) |
| **`eccp-109`** | CUDA (`solvers/eccp109/`, `15+1` WarpSpec) + `hitwatch109` + Bloom | `113.99 Psteps` (`3.397B` DPs, `8 GiB` Bloom filter) | `make -C solvers/eccp109 test` + planted Certicom E2E (host-verified); `32.67` (`500 W`) / `35.45` (`600 W`) `Gsteps/s` (RTX 5090, live GPU-benchmarked) | **`50m 09s`** (`3,008,583 ms`, `jeff_gunnar`, [proof #4367](https://ecdlp.live/proof/4367), `110.82 P` table — **toolkit holds #1**) |
| **`secp112r1`** | CUDA (`solvers/eccp109/`, `-DW109_R116 --no-a --ws`) | Fresh rho (no public table) | `make -C solvers/eccp109 test` (host-verified); `32.13 Gsteps/s` (500 W RTX 5090, live GPU-benchmarked) | **`29.05 h`** (`104,581,055 ms`, `MAXSIM`) |
| **`bn-96`** | C++20 `G_T` cyclic-correlation (`bn96_cc`) + GLV-6 rho (`rho109`) | Zero-table (`bn96_cc`) or `22.4 GiB` (`rho109`) | `bn96_cc selftest` + `W109_R96` host checks (host-verified); `21.54 Gsteps/s` `rho109` (RTX 5090, live GPU-benchmarked) | **`71.89 s`** (`71,891 ms`, `zkgbo`, 1 ESP-32; #2 `124.6 s` `mjos`) |
| **`char3-97`** | C++20 QPA + CG (`solvers/char3/solve_char3_97 --serve`) | `1.77 MB` FB + `.glog` | `make -C solvers/char3 test` (host-verified); `2.80–3.27 s` solve (M6) | **`3.03 s`** (`3,033 ms`, `gunnar` — **toolkit holds #1**) |
| **`char3-163`** | C++20 QPA + Block Wiedemann (`solve_char3_163 --serve`) | `3.54 MB` FB + `.glog` | `test_phase2_163` + single-pass `(r1, t1)` half-XGCD (host-verified) | **`15.56 s`** (`15,556 ms`, `jgajek`, 32 threads; #2 `16.83 s` `odinfree`) |
| **`ss-128`** | `Even(4,2)` $T_2(\mathbb{F}_p)$ Gauss lift + `libss128_fast` (`--serve`) | `SS128FB1` (2D Gauss lift table; no public CLI builder in `solve_ss128.py`) | `make -C solvers/ss_128 test` (C++20/GMP + Python parity, host-verified) | **`228 ms`** (`grittygrease`, Apple M3 Ultra) |
| **`ss-192`** | Unified `Even(4,2)` NFS + `libss_k2_fast` (`solve_ss_k2.py serve`) | `SSK2FB01` (`solve_ss_k2.py build-table`) + 2-clean poly | `make -C solvers/ss_k2 test` (host-verified); `20.18 rel/sq` `las_gpu` (RTX 5090, live GPU-benchmarked) | **`255 ms`** (`grittygrease`, Apple M3 Ultra) |
| **`ss-224`** | Unified `Even(4,2)` NFS + `libss_k2_fast` (`solve_ss_k2.py serve`) | `SSK2FB01` + 2-clean poly | `make -C solvers/ss_k2 test` (host-verified); `29.78 rel/sq` `las_gpu` (RTX 5090, live GPU-benchmarked) | **`4.68 s`** (`4,678 ms`, `lockbox`) |
| **`ss-256`** | Unified `Even(4,2)` NFS + `libss_k2_fast` (`solve_ss_k2.py serve`) | `SSK2FB01` + 2-clean poly | `make -C solvers/ss_k2 test` (host-verified); `17.62B pts/s` `las_gpu` (RTX 5090, live GPU-benchmarked) | **`1.20 s`** (`1,204 ms`, `zkgbo`) |
| **`ss-320`** | Unified `Even(4,2)` NFS + `libss_k2_fast` (`solve_ss_k2.py serve`) | `SSK2FB01` + 2-clean poly | `make -C solvers/ss_k2 test` (host-verified); `21.74B pts/s` `las_gpu` (RTX 5090, live GPU-benchmarked) | **`2.98 s`** (`2,984 ms`, `lockbox`) |
| **`mnt4-126`** | Phase-B STNFS + CUDA/Metal (`solve_mnt4.py serve`) | `84.2 MB` (`fetch_table.py`) | `test_cuda_parity.py` + `d*G==Q` round `34743412` (host-verified) | **`2.11 s`** (`2,105 ms`, `lockbox`) |
| **`mnt6-124`** | Phase-B SexTNFS + CUDA 6D (`solve_mnt6.py` + `mmap_descent/`) | `~1.07 GB` (`fetch_table.py`) | `test_mnt6_124.py` + `mmap_descent` mocks (host-verified) | **`3.58 m`** (`214,889 ms`, `mjos`, CSC Roihu 4× GH200) |
| **`cp3-240`** | 2D Conjugation NFS (`las_cpu --serve` + `libcp3_fast` + `las_gpu`) | `CP3FB04` / HF shards (`125.5M` rows) | `make -C solvers/cp3_240 test` + `test_cp3_240.py` (host-verified) | **`4.87 m`** (`292,088 ms`, `hellkama_eu`; `zkgbo` first) |
| **`bls12-184`** | Cyclic-correlation Freeze-and-Stream (`bls12_184_cc run`) + GPU | `CAND_730B_P20` `FrozenShard10` / `896 MiB` VRAM | `test_bls12_184.py` + `bls12_184_cc selftest` (host-verified); `2.63 ms` GPU NTT (RTX 5090, live GPU-benchmarked) | **`6.51 h`** (`23,439,011 ms`, `hellkama_eu`; #2 `odinfree` `CAND_730B_P20_PI6`) |
| **`bn-128`** | Cyclic-correlation (`solvers/bn128_cc/`, `Option-A + GCS-87b`) | `136.6 TB` peak single-node | `make -C solvers/bn128_cc test` (host-verified); `10.16 ms` `P=2^25` (A100, live GPU-benchmarked) | **`10.73 h`** (`38,642,343 ms`, `hellkama_eu`, [writeup](https://hellkama.eu/bn-128)) |
| **`ss-384`** | 2D `Even(4,2)` Conjugation NFS (`solvers/ss384/`, `las_gpu` + `filter_ss384` + `bwc_u384`) | Checkpoint A (`227.2M` uniq) on HF | `make -C solvers/ss384 test` (host-verified); `505.6 rel/s` `las_gpu` `I=16` & `28.9–29.3 Gnz/s` `bwc_u384` (RTX 5090) | **`18.64 h`** (`67,117,514 ms` wall / `11m 07s` compute, `hellkama_eu`, [proof #4383](https://ecdlp.live/proof/4383), `2027-01-01`) |

`runner/derive_q.py` and `runner/ecdlp.py` support **34** in-scope `ecdlp.live` challenge curves (30 SHA-256 prime/GLV/pairing curves, 2 SHA-512 supersingular curves, and 2 characteristic-3 curves). `runner/daily.py` defaults to **9 core curves** (`ecdlp-36`, `ss-36`, `ecdlp-52`, `ss-52`, `ss-68`, `ecdlp-64`, `ecdlp-80`, `mnt4-126`, `mnt6-124`) unless `--curves` is passed, and can additionally drive `ecdlp-96`, `bn-96` (`bn96_cc`), `char3-97/163`, `ss-128..320`, and `cp3-240` (via auto-detected `--serve` binaries or `--curve-cmd CURVE=CMD`).

---

## Start Here (Root CLI & Make Targets)

```bash
make help                                   # list all targets
python3 tools/toolkit.py doctor             # check compilers, proof tools & local tables
python3 tools/toolkit.py list               # browse all 47 curves (docs/curves.json)
python3 tools/toolkit.py bench-cmd eccp-109 # print exact build/bench commands for a curve
make test-fast                              # fast offline host checks (~15 s)
make test-all                               # full offline host suite (~60 s)
make lint-docs                              # verify all relative links across all 33 markdown docs
```

---

## Repository Layout

```text
ecdlp-live-toolkit/
├── runner/                  # Midnight orchestrator, hedged beacon & RFC 9380 Q derivation (34 curves)
│   ├── daily.py             # End-to-end daily runner (drand + warm TLS + --serve / --curve-cmd + submit)
│   ├── fastpath.py          # Persistent TCP_NODELAY HTTPS, hedged drand relays + pubsub racer
│   ├── derive_q.py          # RFC 9380 hash-to-curve (SSWU, SVDW, char-3 TI_RO_, SHA-512)
│   ├── ecdlp.py             # Pure-Python reference EC / char-3 arithmetic, BSGS & ECDSA signing
│   └── drand_sweep.py       # Relay latency measurement & calibration tool
├── tools/
│   ├── toolkit.py           # Unified CLI: doctor, list, bench-cmd, verify-curves, lint-docs
│   ├── check_tables.py      # Offline binary/table lineage gate against archived round 34685812
│   ├── gpu_bench.sh         # One-command CUDA benchmark runner for GPU hosts
│   └── drand_pubsub/        # Go libp2p GossipSub subscriber with BLS12-381 verification
├── formal/                  # Scoped Lean 4 drafts & runnable bit-exact PTX/algebra verifier
├── solvers/
│   ├── common/              # Shared pure-stdlib Python NT (py_nt.py) & unified W109 host C (w109/)
│   ├── small/               # pre.c (CPU 36/52/64 + ss36/52/68), pre64.cu + pre64_host.h / small_hosttest.c
│   ├── pre80/               # pre80.cu (3x32b PTX + 15+1 WarpSpec + 12B sidecar) & experimental Metal port
│   ├── pre96/               # pre96.cu + pre96_field32.cuh + hosttest96.c (ecdlp-96)
│   ├── bn96/                # bn96_cc (C++20 G_T cyclic-correlation) + rho109 (-DW109_R96 GLV-6) + submit_bn96.py
│   ├── eccp109/             # eccp-109 & secp112r1 (-DW109_R116 15+1 WarpSpec), dpserver109, hitwatch109, mkfilter109
│   ├── prime_mid/           # curve125_ws.cu + prime_mid_rho.cu (WarpSpec + 32b Crandall/Solinas + divsteps + GLV-6)
│   ├── mnt4_126/            # Clean-room MIT Phase-B STNFS descent solver (8D LLL + GMP Bernstein + CUDA/Metal)
│   ├── mnt4_298/            # STNFS O_{K_2} = Z[(1+sqrt(17))/2] algebraic core & norm sampler for mnt4-298
│   ├── mnt6_124/            # Clean-room MIT Phase-B SexTNFS descent solver + mmap_descent/ (MNT6HT01)
│   ├── mnt6_159/            # SexTNFS Mp2d14 algebraic core, H=32 3-tier CUDA sieve, cofac128 & Z[w_6] merger
│   ├── ss_128/              # ss-128 T_2(F_p) 2D Gauss lift solver + C++20/GMP libss128_fast acceleration
│   ├── ss_k2/               # Unified Even(4,2) Conjugation NFS (ss-128..320) + C++20/GMP libss_k2_fast
│   ├── ss384/               # Exact LLL Even(4,2) selector, C_2+sub-LPB filter & BWC driver for ss-384
│   ├── ss512/               # 2-clean Even(4,2) polyselect & 3-SM rank-3 verifier for ss-512 / ss-512-trapdoor
│   ├── ss512_trapdoor/      # Hidden-SNFS backdoor & structural scanner (ss-512-trapdoor, robinson-1)
│   ├── char3/               # Characteristic-3 (char3-97, char3-163) QPA + Block Wiedemann + --serve
│   ├── bwc_gfr/             # Clean-room GPU/CPU Block Wiedemann linear algebra over GF(r)
│   ├── bls12_184/           # Cyclic-correlation Freeze-and-Stream engine (bls12_184_cc run) & GPU NTT
│   ├── bls12_256/           # Cyclic-correlation L=1 parameter verifier & memory-bound planner (d=2^57.62)
│   ├── bn128_cc/            # Production cyclic-correlation bn-128 solver (AVX-512 IFMA52, CUDA 5x62b, streaming)
│   ├── bn128/               # Legacy rational-series orbit-batch prototypes (use bn128_cc/ for production)
│   └── cp3_240/             # 2D Conjugation NFS CPU/CUDA v4 siever (las_cpu --serve, libcp3_fast) & Colab/HF runner
└── tests/                   # Offline E2E, table lineage, runner lifecycle, solver & CUDA compile/bench suites
```

---

## Try It in 30 Seconds (Laptop, Zero Dependencies)

Every command below runs directly from the repository root with Python 3.9+ stdlib and a C compiler (no GPU or `pip` packages needed):

```bash
# 1. 100% offline end-to-end test (~24 s, zero network, zero submissions):
#    verifies RFC 9380 Q derivation, BSGS, pre.c build+serve, rho109cpu + dpserver109,
#    a real 109-bit Certicom ECCp-109 planted-table solve, hitwatch109, mkfilter109, and ECDSA signing.
python3 tests/test_e2e_offline.py

# 2. Time your live drand quicknet beacon + ecdlp.live edge latency (submits nothing):
python3 runner/daily.py --rehearse --curves ecdlp-36
```

Open [docs/hall_of_fame_all.html](docs/hall_of_fame_all.html) in any browser to inspect live `ecdlp.live` standings with exact millisecond precision.

---

## Quickstart

### A. Laptop / CPU-Only Setup (`ecdlp-36 / 52 / 64`, `ss-36 / 52 / 68`, Host Tests)

**1. Build the small/medium CPU table solvers:**
```bash
mkdir -p runner/bin runner/tables
cc -O3 -DBITS=36 solvers/small/pre.c -lpthread -o runner/bin/pre36
cc -O3 -DSS=36   solvers/small/pre.c -lpthread -o runner/bin/pre_ss36
cc -O3 -DBITS=52 solvers/small/pre.c -lpthread -o runner/bin/pre52
cc -O3 -DSS=52   solvers/small/pre.c -lpthread -o runner/bin/pre_ss52
cc -O3 -DBITS=64 solvers/small/pre.c -lpthread -o runner/bin/pre64
cc -O3 -DSS=68   solvers/small/pre.c -lpthread -o runner/bin/pre_ss68
```
*(Download prebuilt tables from **[huggingface.co/datasets/gevermann/ecdlp-live-tables](https://huggingface.co/datasets/gevermann/ecdlp-live-tables)** — see [docs/TABLES.md](docs/TABLES.md) for exact filenames, SHA-256 hashes, and the note on rebuilding the four older small tables locally. `ecdlp-36` and `ss-36` also include a pure-Python BSGS fallback.)*

**2. Optional: Build the BLS12-381 verified `drand` GossipSub client** (requires Go matching `tools/drand_pubsub/go.mod`):
```bash
(cd tools/drand_pubsub && go build -o ../../runner/bin/drand_pubsub .)
./runner/bin/drand_pubsub -count 2 -timeout 15s
```

**3. Run all host unit tests:**
```bash
make test-all
```

**4. Run the daily runner** (`ECDLP_HANDLE` is required; 1–15 chars of `A-Z a-z 0-9 _`):
```bash
ECDLP_HANDLE="your_handle" python3 runner/daily.py --curves ecdlp-36,ss-36,ecdlp-52,ss-52 --dry-run
ECDLP_HANDLE="your_handle" python3 runner/daily.py --curves ecdlp-36,ss-36,ecdlp-52,ss-52
```
You can also pass `--curve-cmd CURVE=CMD` to wire any custom persistent `--serve` solver command for any supported curve.

### B. NVIDIA GPU Setup (`sm_120` = RTX 5090; `sm_89` = RTX 4090; `sm_86` = RTX 3090)

```bash
# 1. Full 5-solver CUDA + Bloom filter end-to-end test (~3-5 min on a CUDA host):
SM=120 bash tests/test_cuda_e2e.sh

# 2. Build and benchmark pre80 (ecdlp-80):
mkdir -p runner/bin runner/tables
nvcc -O3 -std=c++17 -arch=sm_120 -I solvers/pre80 solvers/pre80/pre80.cu -o runner/bin/pre80 -lpthread
./runner/bin/pre80 fieldtest 0
./runner/bin/pre80 bench 0
```

---

## Documentation
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — Low-latency midnight networking, Blackwell `sm_120` WarpSpec playbook + negative ablations, `bn96_cc` / `ss_128` / `ss_k2` / `char3` / `bls12_184` engineering, and the 3LP NFS joint-tuple cliff.
- **[docs/ATTACK_LADDER.md](docs/ATTACK_LADDER.md)** — Visual map from every `ecdlp.live` curve family to its fastest known algorithm and solver directory.
- **[docs/TABLES.md](docs/TABLES.md)** — Exact commands to build, merge, and verify precomputed tables for every curve.
- **[docs/UNBROKEN_SOTA.md](docs/UNBROKEN_SOTA.md)** — Complete `2027-01-01` SOTA audit & toolkit matrix for all 23 unbroken `ecdlp.live` curves (plus `ss-384`, broken `2027-01-01`; `eccp-131` excluded from upgrade scope).
- **[docs/curves.json](docs/curves.json)** — Machine-readable catalog of all 47 `ecdlp.live` curves (`2027-01-01`).
- **[formal/README.md](formal/README.md)** — Scoped formal proofs (Lean 4) & bit-exact PTX / algebra verifier (`formal/verify_field_ptx.py`).
- **[CONTRIBUTING.md](CONTRIBUTING.md)** — PR workflow, test/bench commands, and zero-trust shard sharing rules.
- **[docs/REPO_AUDIT_REPORT.md](docs/REPO_AUDIT_REPORT.md)** — Archived `2026-12-25` full-repository audit snapshot with `2027-01-01` resolution header.
- **[CREDITS.md](CREDITS.md)** — Complete contributor, community, and mathematical acknowledgments.
- **[LICENSE](LICENSE)** — MIT License.

---

## Related Repositories
- **[grittygrease/ecdlp.live](https://github.com/grittygrease/ecdlp.live)** — Official `ecdlp.live` arena, curve specs, and verification Worker.
- **[DrWhax/mnt4-126](https://github.com/DrWhax/mnt4-126)** — Pairing-friendly `mnt4-126` solver for `ecdlp.live`.
- **[raullenchai/open-research](https://github.com/raullenchai/open-research)** — Open research papers and Apache-2.0 precomputed tables (`mnt4-126`, `mnt6-124`) by Raullen Chai & Xinxin Fan (MachineFi Labs).
- **[jgajek/ecdlp-live](https://github.com/jgajek/ecdlp-live)** — Native CPU/CUDA client, precomputation, and RTX 4090 benchmarks across `ecdlp.live` curves.
- **[brianstrauch/ecdlp](https://github.com/brianstrauch/ecdlp)** — Apple Metal solvers for `ecdlp.live` prime puzzles through `ecdlp-96`.
- **[nate-santos/ss256-mov-nfs](https://github.com/nate-santos/ss256-mov-nfs)** — Rust MOV/Tate + NFS pipeline for `ss-256`.
- **[juho-hanhimaki/cyclic-correlation-gaussian-period-dlp](https://github.com/juho-hanhimaki/cyclic-correlation-gaussian-period-dlp)** — Multiplicative-shift cyclic-correlation Gaussian-period DLP framework (`MIT License`).
- **[juho-hanhimaki/bls12-184-campaign](https://github.com/juho-hanhimaki/bls12-184-campaign)** — `bls12-184` cyclic-correlation campaign implementation (`MIT License`).
