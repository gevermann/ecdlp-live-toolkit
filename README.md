# ecdlp-live-toolkit

[![ci](https://github.com/gevermann/ecdlp-live-toolkit/actions/workflows/ci.yml/badge.svg)](https://github.com/gevermann/ecdlp-live-toolkit/actions/workflows/ci.yml)

Open-source low-latency runners, `drand` GossipSub beacon ingestion, and CUDA / Metal / CPU Bernstein–Lange precomputed Pollard's rho solvers for the educational daily challenges on [ecdlp.live](https://ecdlp.live).

> **Educational & Benchmark Scope:** Every solver in this repository targets public `ecdlp.live` benchmark curves (`36`–`512`-bit fields across prime-field, supersingular, characteristic-3, and pairing-friendly ladders) using textbook Pollard's rho, Bernstein–Lange precomputation, index calculus / QPA, and NFS/exTNFS. It does not target real-world production curves.

---

## Results on `ecdlp.live`

The best live results below come from the public leaderboard (`ecdlp.live/api/overview`). Original benchmark rows reflect **2026-12-12**, while `eccp-109`, `secp112r1`, `ecdlp-96`, `bn-96`, `mnt4-126`, `mnt6-124`, `bls12-184`, `ss-128`, `char3-*`, and `cp3-240` were refreshed **2026-12-26** (PRs #93–#94). Rankings change daily, so open [docs/hall_of_fame_all.html](docs/hall_of_fame_all.html) for live standings. "Offline" numbers come from local benchmarks and self-tests on synthetic keys — they exclude beacon fetch, key derivation, and network time.

| Curve | Backend in this repo | Precomputed table | Offline benchmark / self-test | Best live result (see date note above) |
|---|---|---|---|---|
| **`ecdlp-36`** | CPU (`pre.c`) | `4 MB` | `< 1 ms` solve | **`205 ms`** wall (all-time #1) |
| **`ss-36`** | CPU (`pre.c`) | `4 MB` | `< 1 ms` solve | `227 ms` wall (daily #1 on its day) |
| **`ecdlp-52`** | CPU (`pre.c`) | `512 MB` | `1–6 ms` solve | **`187 ms`** wall (all-time #1) |
| **`ss-52`** | CPU (`pre.c`) | `512 MB` | `8–9 ms` solve | `238 ms` wall (daily #1 on its day) |
| **`ss-68`** | CPU (`pre.c` + `field68.inc`, Montgomery `R=2^128`) | `2.0 GB` (`268M` DPs, `DPBITS=12`) | `98.7 ms` mean / `80.2 ms` median (4 vCPU, 150 targets, 95% CI `87.9-110.7`) | *first attempt 2026-12-13; curve went live that day* |
| **`ecdlp-64`** | 64-core CPU (`pre.c`); CUDA port `pre64.cu` | `2.0 GiB` (`268M` DPs) | `11–40 ms` (64-core CPU); **`36.57 Gsteps/s`** (`pre64.cu` `W=4`, RTX 5090 600W, PR #100, `+5.3%`) | `431 ms` wall / `11 ms` compute, CPU (daily #1 on its day) |
| **`ecdlp-80`** | CUDA `sm_120` (`pre80.cu`, `15+1` WarpSpec default, PR #100) + 12-byte sidecar | `25.7 GB` (`3.21B` DPs) + `38.5 GB` sidecar | **`70.69 Gsteps/s`** (`W=8, T=81600`, RTX 5090 600W, PR #100, `+30.1%` vs `54.34` legacy `W=4`); `67.5 ms` mean `selftest` on 8× 5090 (pre-PR #100) | `701 ms` wall / `230 ms` compute (daily #1 and first solve that day; all-time #3) |
| **`ecdlp-96`** | CUDA (`pre96.cu`, `15+1` WarpSpec `k_pwalk96_ws` + `fe32` `3×32` PTX, PR #94/#100) | `5.7 GiB` (`~765M` DPs) | RTX 5090 600W (PR #100): **`59.24 Gsteps/s`** (`W=8, T=81600`, `2.08×` vs `28.42`, `4.06×` vs legacy `14.61`); `hosttest96` + `verify_field_ptx.py` PASS | AT #1: `32.08 s` (`Hatted_Magi`); repo run: `1,668 s` |
| **`secp112r1`** | CUDA (`eccp109/src/rho109.cu`, `-DW109_R116`, `--no-a --ws`, PR #93/#100/#108) | — | RTX 5090 (`500 W`, PR #108): **`32.13 Gsteps/s`** (`+2.09%` vs `31.47`, `WS109_K_REG=3`, `0` spills; PR #93 was `29.86`); `selftest` `29.1M` recs, `0` bad | AT #1: `29.05 h` (`MAXSIM`, 1 solve) |
| **`eccp-109`** | CUDA (`eccp109/src/rho109.cu`, `-DW109_R116`, `--no-a --ws`, `REG_META=1`, PR #93/#100/#108) + `dpserver109` / `hitwatch109` (`fastinv109.h`, PR #110) + 8 GiB Bloom filter | `113.99 Psteps` (`3.397B` DPs, `dpb=25`, `0.0386%` FP) on HF (`pre_eccp109_114p_8g.bf`; prior `110.82 P` / `4 GiB` `92.72 P` / `1 GiB` `21.8 P`) | RTX 5090 `600 W` (PR #100): **`35.449 Gsteps/s`** (peak `35.584`); `500 W` (PR #108): **`32.67 Gsteps/s`** (`+2.14%` vs `31.99`, PR #93 was `30.24`); `hitwatch109` replay: `3.26M inv/s` (`5.74×`); `selftest` `29.8M` recs, `0` bad | **AT #1 (`jeff_gunnar`, 2027-01-01): `50m 09s`** ([proof #4367](https://ecdlp.live/proof/4367), `32× 5090` + `110.82P` table; prior `7.54 h` `odinfree`) |
| **`bn-96`** (6-fold GLV) | CUDA (`bn96/src/rho109.cu`, `-DW109_R96`, `15+1` WarpSpec, PR #100) + `dpserver109` + `submit_bn96.py` | `22.4 GiB` (`1.0B` DPs) | RTX 5090 600W (PR #100): **`21.542 Gsteps/s`** (`WS96_B_BANK=4, T=81600`, **`2.54×`** vs `8.491`) | Repo run: `217.7 s`; AT #1: `1.2 m` (`zkgbo`) |
| **`mnt4-126`** (Phase-B STNFS) | CPU C++20 + GMP Bernstein + Apple Metal / CUDA GPU (`solvers/mnt4_126/`) | `84.2 MB` (`2.63M` ideals, fetched via `fetch_table.py`, growable via `enrich_table.py`) | **`400k` full `2^24` Bernstein norms/s** on M6 CPU; RTX 5090 (this PR): `rho_cuda` `1.074×` (`65,536` 124b), `stage5a_cuda` **`1.22×`**; end-to-end `d * G == Q` verified on round `34743412` | AT #1: `2.10 s` (`lockbox`) |
| **`mnt6-124`** (Phase-B SexTNFS) | CPU C++20 + GMP + CUDA 6D special-Q (`solvers/mnt6_124/`, shared `rho_cuda.cu`, CIOS `descent6d.cpp`) | `vlogs.bin` + `col_map.bin` (~1.07 GB, fetched via `fetch_table.py`) | M6 (this PR): `descent6d` `fp_mul` **`9.53×`**, `fp_inv` **`25.60×`**; `tests/test_mnt6_124.py` & CUDA `sm_120` build PASS | AT #1: `3.6 m` (`mjos`) |
| **`char3-97` / `char3-163`** | C++20 QPA / Block Wiedemann (`solvers/char3/`, `--serve` persistent daemon) | Precomputed FB + `.glog` (`fb_char3_*.bin`) | See [solvers/char3/README.md](solvers/char3/README.md); this PR adds `--serve` (`char3-97` solve `3.267 s`) + division-free `gf3_12::mod_qm1_fast` | **AT #1 (`gunnar`): `3.03 s` / `19.48 s`** |
| **`bls12-184`** | Cyclic-correlation engine (`solvers/bls12_184/bls12_184_cc.cpp` + `bls12_184_cc_gpu.cu`, `d=2^39.46`, `P=2^24`, `9×50b` CPU / `7×62b` GPU) | `896 MiB` VRAM (all 7 GPU primes) | PR #98 Xeon 6530: 1 tile eval **`1.221 -> 0.792 s` (`1.54×`)**, 2 vertices **`1.15×`**; prior RTX 5090 `bls12_184_cc_gpu` `P=2^24`: `2.63 ms` (`19.2G elem/s`); separate `bn128_cc_gpu` `P=2^24`: **`1.305 ms` (`38.6 G/s`, `2.01×` vs `2.62 ms`, 101% STREAM)** | AT #1: `6.51 h` (`hellkama_eu`, 1 solve) |
| **`ss-128`..`ss-320`** | Unified `Even(4,2)` Conjugation NFS (`solvers/ss_k2/`, **5/5 2-clean polys**) + `solvers/ss_128/` (PR #94/#97: Jacobian Tate **`2.66×`**, batch `t2_compress` **`6.42×`**, `gauss_lift` **`2.58×`**, **`6.07×`** Bareiss `int_lll_4d`) | `SSK2FB01` (`696 KB` for `ss-128`) | `ss-128`: **5/5** blind `d*G == Q`; PR #94 `solve_ss128` **`50,767 trials/s`** host lift; `las_gpu` 2-clean: `ss-192` **`20.18 rel/sq`**, `ss-224` **`29.78`**, `ss-256` **`17.62B pts/s`**, `ss-320` **`21.74B pts/s`** | AT #1 `ss-128`: `228 ms` (`grittygrease`) |
| **`cp3-240`** (2D Conjugation NFS) | C++20/CUDA v4 siever + Colab/HF runner (`solvers/cp3_240/`) | HF canonical `autom3.2g` shards (`125.5M` rows, ~49% of closure) | `make -C solvers/cp3_240 test` passes | AT #1: `4.9 m` (`hellkama_eu`, 4 solves) |

`daily.py` drives the six small curves (`ecdlp-36/52/64`, `ss-36/52/68`), `ecdlp-80`, `mnt4-126`, and `mnt6-124`. The `bn-96` run used `submit_bn96.py armed-run`. For `ecdlp-96`, this repo has the solver and table tools, but not the multi-GPU orchestration script used for the live run.

---

## Start Here (Root CLI & Make Targets)

```bash
make help                  # list all targets
python3 tools/toolkit.py doctor          # check compilers, tools & local tables
python3 tools/toolkit.py list            # browse curve catalog (docs/curves.json)
python3 tools/toolkit.py bench-cmd eccp-109  # print exact build/bench commands
make test-fast             # catalog validation, formal PTX/algebra checks, pre96/ss_k2/ss_128 tests
make test-all              # full host suite including tests/test_e2e_offline.py
```

---

## Repository Layout

```text
ecdlp-live-toolkit/
├── runner/                  # Midnight orchestrator, hedged beacon & RFC 9380 Q derivation
│   ├── daily.py             # End-to-end daily runner (drand + warm TLS + solve + submit)
│   ├── fastpath.py          # Persistent TCP_NODELAY HTTPS, hedged drand relays + pubsub racer
│   ├── derive_q.py          # RFC 9380 hash-to-curve challenge derivation (ecdlp.live spec)
│   ├── ecdlp.py             # Reference pure-Python elliptic curve + BSGS
│   └── drand_sweep.py       # Relay latency measurement & calibration tool
├── tools/
│   ├── check_tables.py      # Offline binary/table lineage gate against archived round 34685812
│   └── drand_pubsub/        # Go libp2p GossipSub subscriber with full BLS12-381 verification
├── solvers/
│   ├── small/               # pre.c (CPU 36/52/64 + ss36/52/68) & pre64.cu (CUDA RTX 5090)
│   ├── pre80/               # pre80.cu (PTX field arithmetic, 32-group inversion, 12-byte sidecar) & Metal port
│   ├── pre96/               # pre96.cu + hosttest96.c (ecdlp-96)
│   ├── bn96/                # 6-fold GLV CUDA walker, dpserver, and midnight submitter (fork of eccp109/)
│   ├── eccp109/             # 109-bit CUDA walker, dpserver, and 8 GiB Blocked Bloom Filter (incl. secp112r1 host params)
│   ├── prime_mid/           # curve125_ws.cu (15+1 WarpSpec + DP/fleet) + 3x64b prototype (eccp-131, secp144k1, p160, bn-160, p192)
│   ├── mnt4_126/            # Clean-room MIT Phase-B STNFS descent solver (8D LLL + GMP Bernstein + 4D sieve)
│   ├── mnt4_298/            # STNFS K_2(disc=17) algebraic core & balanced divisor norm sampler for mnt4-298
│   ├── mnt6_124/            # Clean-room MIT Phase-B SexTNFS descent solver (CUDA 6D special-Q + GMP)
│   │   └── mmap_descent/    # mmap hash-table descent solver + convert_table for Raullen Chai's Apache-2.0 mnt6-124-vlogs-v1 release
│   ├── mnt6_159/            # Algebraic core, H=32 3-tier sieve (real-lg emitter), cofac128, MNT6C159 IPC, Z[omega_6] merger & pipeline driver (Mp2d14)
│   ├── ss_k2/               # Unified Even(4,2) Conjugation NFS toolkit for ss-128/192/224/256/320 (4D LLL + descent)
│   ├── ss_128/              # Supersingular k=2 (128-bit) Tate-pairing + T_2(F_p) 2D Lagrange-Gauss lift solver
│   ├── ss384/               # Exact LLL Even(4,2) selector, C_2+sub-LPB+.rels.gz filter & U384 LA driver for ss-384
│   ├── ss512/               # 2-clean Even(4,2) polyselect & 3-SM rank-3 verifier for ss-512 / ss-512-trapdoor
│   ├── char3/               # Characteristic-3 (char3-97, char3-163) QPA + Block Wiedemann solvers
│   ├── bwc_gfr/             # Clean-room GPU/CPU Block Wiedemann linear algebra over GF(r)
│   ├── bls12_184/           # C++20 orbit-batch + 4-step 62-bit NTT solver
│   ├── bls12_256/           # Cyclic-correlation L=1 parameter verifier & planner (d=2^57.623) + G_1 GLV-6
│   ├── bn128/               # Earlier rational-series orbit-batch bn-128 solver
│   ├── bn128_cc/            # Clean-room MIT cyclic-correlation bn-128 solver (AVX-512 IFMA52, CUDA 5x62b, streaming)
│   ├── cp3_240/             # Reusable 2D Conjugation NFS CPU/CUDA siever & Colab/HF runner
│   └── ss512_trapdoor/      # Structure & hidden-SNFS trapdoor scanner (ss-512-trapdoor, robinson-1)
├── tests/
│   ├── test_e2e_offline.py  # 100% offline CPU end-to-end solve test (archived round 34685812 + Certicom 109-bit)
│   ├── test_table_lineage.py# Regression test for pre.c DPBITS/lineage startup self-check
│   ├── test_runner_lifecycle.py # Runner lifecycle, NTP, Warm/Beacon & check_tables unit tests
│   ├── test_audit_regressions.py # Cross-repo audit regression & reproducer suite
│   ├── test_mnt6_124.py     # MNT6-124 unit & mocked serve tests
│   ├── test_cuda_parity.py  # MNT4-126 CPU/CUDA parity & fast-cancellation smoke tests
│   ├── test_bls12_184.py    # BLS12-184 acceptance & C++20 tests
│   ├── test_cp3_240.py      # CP3-240 algebra, relation analysis & solver tests
│   └── test_cuda_e2e.sh     # End-to-end CUDA compile + fieldtest + selftest across GPU solvers
└── docs/
    ├── ARCHITECTURE.md      # Networking, CUDA sm_120 microarchitecture & queueing analysis
    ├── TABLES.md            # How to generate, merge, verify, and serve all precomputed tables
    ├── UNBROKEN_SOTA.md     # SOTA audit & toolkit matrix for all 24 unbroken ecdlp.live curves
    ├── REPO_AUDIT_REPORT.md # Full-repository audit report (bugs, optimizations, benchmarks)
    └── hall_of_fame_all.html# Live client-side Hall of Fame viewer (all curves, exact ms)
```

---

## Try It in 30 Seconds (Laptop, Zero Dependencies)

Every command below runs directly from the repository root (Python 3.9+ stdlib + a C compiler; no GPU or pip packages required):

```bash
# 1. 100% offline end-to-end solve test (~23 s, zero network, zero submissions):
#    verifies RFC 9380 Q derivation (12 curves), BSGS, pre.c build+serve (ecdlp-36/ss-36),
#    distributed rho109cpu + dpserver109, a real 109-bit Certicom ECCp-109 planted-table solve,
#    mkfilter109 Bloom filter build/verify, and offline ECDSA signing/verification.
python3 tests/test_e2e_offline.py

# 2. Time your live drand quicknet beacon + ecdlp.live edge/origin latency (submits nothing):
python3 runner/daily.py --rehearse --curves ecdlp-36
```

You can also open [docs/hall_of_fame_all.html](docs/hall_of_fame_all.html) directly in any browser to view the live `ecdlp.live/api/leaderboard` data (including sub-1s speed curves hidden from the main Hall of Fame UI) with exact millisecond precision.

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
*(Download prebuilt tables from **[huggingface.co/datasets/gevermann/ecdlp-live-tables](https://huggingface.co/datasets/gevermann/ecdlp-live-tables)** or build them from scratch per [docs/TABLES.md](docs/TABLES.md). **Note:** `pre_ecdlp36.bin`, `pre_ecdlp52.bin`, `pre_ss36.bin`, and `pre_ss52.bin` on HF predate the current `pre.c` walk and must be built locally — see the warning in [docs/TABLES.md](docs/TABLES.md). `ecdlp-36` and `ss-36` also have a built-in pure-Python BSGS fallback if no table is present.)*

**2. Optional: Build the BLS12-381 verified `drand` GossipSub client** (requires Go 1.21+ with `GOTOOLCHAIN=auto`, or Go matching `tools/drand_pubsub/go.mod`):
```bash
(cd tools/drand_pubsub && go build -o ../../runner/bin/drand_pubsub .)
./runner/bin/drand_pubsub -count 2 -timeout 15s
```
When `runner/bin/drand_pubsub` is present, `fastpath.py` automatically races GossipSub in parallel with HTTP relays and takes `min(PubSub, HTTP)`.

**3. Run the heavy-curve CPU host unit tests:**
```bash
make -C solvers/pre96 test
make -C solvers/bn96 test
make -C solvers/eccp109 test
```

**4. Run the daily runner** (`ECDLP_HANDLE` is required; 1–15 chars of `A-Z a-z 0-9 _`):
```bash
ECDLP_HANDLE="your_handle" python3 runner/daily.py --curves ecdlp-36,ss-36,ecdlp-52,ss-52 --dry-run   # verify only
ECDLP_HANDLE="your_handle" python3 runner/daily.py --curves ecdlp-36,ss-36,ecdlp-52,ss-52
# add ,ss-68 once you have its table: a 2 GB download, or a ~2 h build (see docs/TABLES.md).
# Without the table the run exits 1 even under --dry-run -- there is no BSGS fallback above ss-36.
```
Optional environment variables: `ECDLP_TABLES_DIR` (default `runner/tables`), `PRE64_ARGS` / `PRE_SS68_ARGS` / etc. -- `<BINARY NAME>_ARGS`, so solver args can be overridden per curve (pass `PRE64_ARGS="0"` if using `pre64.cu` as `runner/bin/pre64`), `ECDLP_STAGGER` (per-curve POST delay for a backup runner on the same handle), `ECDLP_PAUSE_PRE80=1` (pause a background `pre80 build` while the runner is active).

---

### B. NVIDIA GPU Setup (`sm_120` = RTX 5090; `sm_89` = RTX 4090; `sm_86` = RTX 3090)

**1. Run the full 5-solver CUDA + Bloom filter end-to-end test (~3–5 min):**
```bash
SM=120 bash tests/test_cuda_e2e.sh   # change SM=89 for RTX 4090
```

**2. Build and benchmark `pre80` (`ecdlp-80`):**
```bash
mkdir -p runner/bin runner/tables
nvcc -O3 -std=c++17 -arch=sm_120 -I solvers/pre80 solvers/pre80/pre80.cu -o runner/bin/pre80 -lpthread
./runner/bin/pre80 fieldtest 0     # verifies 65,536 random fmul/fmul_lz/fsqr/fadd/fsub/finv/kinv ops (and host invm_kal) -> 0 mismatches
./runner/bin/pre80 bench 0         # walk-only Gsteps/s, no table lookup (~70.7 Gs/s W=8 WS / ~60.3 Gs/s legacy W=4 on 600 W RTX 5090)
```
Then build the `ecdlp-80` table + 12-byte sidecar (see [docs/TABLES.md](docs/TABLES.md)) and run:
```bash
ECDLP_HANDLE="your_handle" \
PRE80_TABLE="/path/to/pre80_24gb.bin" \
PRE80_ARGS="--devs 0,1,2,3 --T 87040 --W 4" \
python3 runner/daily.py --curves ecdlp-80
```
*(An experimental macOS Metal port also lives at `solvers/pre80/pre80.m` + `pre80.metal`, built with `clang -O3 -fobjc-arc -framework Metal -framework Foundation -I solvers/pre80 solvers/pre80/pre80.m -o runner/bin/pre80`; it takes positional `serve <table> [T] [W]`.)*

---

## Open "Beat This" Challenges

Want a crisp, self-contained project to contribute? Try one of these:

1. **GPU speed:** Beat **`35.45 Gsteps/s`** on `eccp-109` (`r = 8192`, `dpb = 25`, 600 W RTX 5090, bit-exact `-DW109_R116` parity; `32.67 G/s` at 500 W post-PR #108), or submit the first **RTX 4090 (`sm_89`) / RTX 3090 (`sm_86`)** WarpSpec `pre80`/`pre96`/`bn96`/`eccp109` benchmarks via `bash tools/gpu_bench.sh`.
2. **Low-latency record:** Beat **`228 ms`** on `ss-128` using `solvers/ss_k2/` or `solvers/ss_128/` (`--serve`) + `runner/fastpath.py`.
3. **Formal verification:** Type-check and extend [formal/EcDlpProofs.lean](formal/EcDlpProofs.lean) in CI with Lean 4 (or add Z3/CBMC checks for `pre80` / `curve125_ws.cu` PTX sequences).
4. **Algorithmic breakthrough:** Cut `bls12-256` cyclic-correlation storage (`1.39 EB/prime` naive) below practical single-node/cluster memory, or close the `~1.02B` `ss-384` empirical 2-core cliff with better `I`-selection/polyselect.

See [CONTRIBUTING.md](CONTRIBUTING.md) and the **Benchmark Submission** issue template to share results.

## Collaborating on `eccp-109` & Benchmarks

`eccp-109` is the most compelling open target in this repo — the `15+1` WarpSpec solver (`32.67 G/s` at 500 W post-PR #108; `35.45 G/s` at 600 W PR #100), fast-replay `hitwatch109` verifier (PR #110, `10.4×` faster `.dp16` replay), distributed DP server, and `8.0 GiB` `113.99 Psteps` blocked Bloom filter (`pre_eccp109_114p_8g.bf`, `3.397B` DPs incl. `jok2000`'s `70.93 Psteps` MIT shards + solved `2026-12-11` [proof #4322](https://ecdlp.live/proof/4322) + solved `2027-01-01` [proof #4367](https://ecdlp.live/proof/4367), `50m 08.6s` AT #1) are verified end-to-end, and pooling GPU hours across contributors is self-serve with no central bottleneck:

- **Parameters that MUST match across all contributors:**
  - Build flags: `-DW109_R116` and default `W109_STEP_BITS=13` (`r = 8192`)
  - Curve file: `solvers/eccp109/params/eccp109.txt`
  - Shared `--dpb` (e.g. `25`) and (for online runs) the same target `Q`
- **No waiting for assignments:**
  - Because `dpserver109` and `mkfilter109` support cross-seed table shards, picking any random 64-bit `--seed` (and incrementing `--epoch` on restarts) automatically produces 100% disjoint walks with zero overlap — or claim an open `--node` range (`0..255`) in a GitHub Discussion.
- **Zero-trust shard pooling:**
  - Don't commit multi-GB shards to git PRs — share `.dp` / `.dp16` + `.manifest` files via a Pull Request on **[huggingface.co/datasets/gevermann/ecdlp-live-tables](https://huggingface.co/datasets/gevermann/ecdlp-live-tables)** or a download link in a GitHub Issue/Discussion. Every shard is independently verified with `dpserver109 verify` before merging into the shared table and updated `mkfilter109` Bloom filter.
- **Want to collaborate or share benchmarks?**
  - Open a GitHub Issue / PR (especially `SM=89` / `SM=86` `tests/test_cuda_e2e.sh` numbers or kernel/table optimizations) or reach out on X at **[@dadstrengthday](https://x.com/dadstrengthday)**.

---

## Hardware & Development

- **AI-assisted development:** Much of this code was written and tuned with AI coding assistants (Claude and Gemini models). Results were checked with the self-tests above and on the live leaderboard.
- **Hardware used:** an Apple Silicon Mac mini (development, Metal experiments, backup runner), AWS EC2 CPU instances (EU runner for the small curves), and rented RTX 5090 GPUs on [Vast.ai](https://vast.ai) (table builds and the `64`/`80`/`96`/`bn-96`/`eccp-109` runs).
- **Code layout note:** `solvers/bn96/` started as a copy of `solvers/eccp109/` and the two have diverged (different limb layouts: `-DW109_R96` vs `-DW109_R116`). Build each from its own directory.

---

## Documentation
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — Low-latency submission pipeline, Blackwell `sm_120` WarpSpec tuning playbook + negative ablations, `pre96` / `ss-128` / `ss_k2` engineering, and the 3LP NFS joint-tuple cliff.
- **[docs/ATTACK_LADDER.md](docs/ATTACK_LADDER.md)** — Visual map from every `ecdlp.live` curve family to its fastest known algorithm and solver directory.
- **[docs/TABLES.md](docs/TABLES.md)** — Exact commands to build, merge, and verify precomputed tables for every curve.
- **[docs/UNBROKEN_SOTA.md](docs/UNBROKEN_SOTA.md)** — Complete SOTA audit & toolkit matrix for all 24 unbroken `ecdlp.live` curves.
- **[formal/README.md](formal/README.md)** — Scoped formal proofs (Lean 4) & bit-exact PTX / algebra verifier (`formal/verify_field_ptx.py`).
- **[CONTRIBUTING.md](CONTRIBUTING.md)** — PR workflow, test/bench commands, and zero-trust shard sharing rules.
- **[docs/REPO_AUDIT_REPORT.md](docs/REPO_AUDIT_REPORT.md)** — Full-repository correctness, optimization, and benchmark audit report.
- **[CREDITS.md](CREDITS.md)** — Acknowledgments and upstream references (including Juho Hanhimäki's MIT cyclic-correlation framework implemented in `solvers/bn128_cc/`).
- **[LICENSE](LICENSE)** — MIT License.

---

## Related Repositories
- **[grittygrease/ecdlp.live](https://github.com/grittygrease/ecdlp.live)** — Official `ecdlp.live` arena, curve specs, and verification Worker.
- **[DrWhax/mnt4-126](https://github.com/DrWhax/mnt4-126)** — Pairing-friendly `mnt4-126` solver for `ecdlp.live`.
- **[raullenchai/open-research](https://github.com/raullenchai/open-research)** — Open research papers and reproducible cryptographic artifacts by Raullen Chai & MachineFi Labs.
- **[jgajek/ecdlp-live](https://github.com/jgajek/ecdlp-live)** — Native CPU/CUDA client, precomputation, and RTX 4090 benchmarks across `ecdlp.live` curves.
- **[brianstrauch/ecdlp](https://github.com/brianstrauch/ecdlp)** — Apple Metal solvers for `ecdlp.live` prime puzzles through `ecdlp-96`.
- **[nate-santos/ss256-mov-nfs](https://github.com/nate-santos/ss256-mov-nfs)** — Rust MOV/Tate + NFS pipeline for `ss-256`.
- **[juho-hanhimaki/cyclic-correlation-gaussian-period-dlp](https://github.com/juho-hanhimaki/cyclic-correlation-gaussian-period-dlp)** — Multiplicative-shift cyclic-correlation Gaussian-period DLP framework and preprint (`MIT License`, credited in `solvers/bn128_cc/`).
- **[juho-hanhimaki/bls12-184-campaign](https://github.com/juho-hanhimaki/bls12-184-campaign)** — `bls12-184` cyclic-correlation campaign implementation (`MIT License`).
