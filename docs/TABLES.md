# Building & Managing Precomputed Tables

When solving medium-sized elliptic-curve puzzles repeatedly at midnight, doing all the work from scratch every night takes too long. Instead, solvers build a **precomputed table** ahead of time — essentially a giant sorted phonebook of random-walk endpoints (or precomputed prime-ideal logarithms for pairing curves). At midnight, the solver only walks a short distance from the day's challenge key until it bumps into an entry already stored in the phonebook, instantly revealing the secret.

Because these tables range from `4 MB` to `64 GB`+, they are excluded from git (`*.bin`, `*.dp`, `*.tbl`, `*.bf` are git-ignored). Prebuilt tables are hosted at **[huggingface.co/datasets/gevermann/ecdlp-live-tables](https://huggingface.co/datasets/gevermann/ecdlp-live-tables)** (MIT license, verified `SHA256SUMS.txt`), or you can build and verify every table locally using the commands below.

> **Jargon Guide (First-Use Definitions):** **DP** (*Distinguished Point*, a walk endpoint matching a bit pattern); **`DPBITS`** (number of zero bits defining a DP, e.g. `12` means 1 in `2^12` steps is stored); **`SB`** (number of parallel walkers per CPU thread); **Montgomery `R`** (fast modular arithmetic scaling factor); **Crandall / Solinas primes** (special primes allowing shift-add modular reduction); **Bloom filter** (compact probabilistic set membership structure checking billions of DPs in RAM without storing full keys); **FPR** (*False Positive Rate*, probability of a spurious Bloom-filter hit); **STNFS / SexTNFS** (*Special / Sextic Tower Number Field Sieve*); and **FB** (*Factor Base*, table of small prime ideals and their logarithms).

---

## 1. Small & Medium CPU Tables (`ecdlp-36`, `ss-36`, `ecdlp-52`, `ss-52`, `ecdlp-64`, `ss-68`)

Compiled from [`solvers/small/pre.c`](../solvers/small/pre.c) (run from repo root):
```bash
mkdir -p runner/bin runner/tables
cc -O3 -DBITS=36 solvers/small/pre.c -lpthread -o runner/bin/pre36
cc -O3 -DSS=36   solvers/small/pre.c -lpthread -o runner/bin/pre_ss36
cc -O3 -DBITS=52 solvers/small/pre.c -lpthread -o runner/bin/pre52
cc -O3 -DSS=52   solvers/small/pre.c -lpthread -o runner/bin/pre_ss52
cc -O3 -DBITS=64 solvers/small/pre.c -lpthread -o runner/bin/pre64
cc -O3 -DSS=68   solvers/small/pre.c -lpthread -o runner/bin/pre_ss68
```

### Critical Compatibility Rules (`DPBITS`, `SELFCHECK`, & Legacy HF Tables)

- **A binary and its table must agree on `DPBITS` and walk lineage.** Before printing `ready`, `pre.c serve` (and now `pre64.cu serve` via `pre64_host.h`) replays `SELFCHECK` stored entries (`8` by default) and exits immediately with an explicit `DPBITS` diagnostic if the table does not match the binary's walk. Never rebuild a binary without ensuring its table matches.
- **`SB` is purely solve-side:** retuning `SB` never requires rebuilding a table.
- **Two `ss-68` tables are published on HF:**
  - `pre_ss68_d12_t28.bin` (`2.0 GiB`, `2^28` entries, `DPBITS=12`, sha256 `f554131d…`) matches `-DSS=68` (**default**). Rename it to `pre_ss68.bin` in `runner/tables/`.
  - `pre_ss68.bin` (`512 MiB`, `2^26` entries, `DPBITS=14`, sha256 `b7306898…`) requires `-DSS=68 -DDPBITS=14`.
- **Legacy small HF tables (`pre_ecdlp36.bin`, `pre_ecdlp52.bin`, `pre_ss36.bin`, `pre_ss52.bin`):** These four older uploads predate the current `pre.c` walk and are rejected by `SELFCHECK`. Build them locally with the commands below (`pre_ecdlp64.bin` and `pre_ss68_d12_t28.bin` are unaffected):

```bash
# 4 MB tables (2^19 entries) for ecdlp-36 / ss-36 (~20 s each on 12-core Apple Silicon)
./runner/bin/pre36    build runner/tables/pre36.bin    19 16
./runner/bin/pre_ss36 build runner/tables/pre_ss36.bin 19 16

# 512 MB tables (2^26 entries) for ecdlp-52 / ss-52 (20+ min each on Apple Silicon)
./runner/bin/pre52    build runner/tables/pre52.bin    26 16
./runner/bin/pre_ss52 build runner/tables/pre_ss52.bin 26 16

# 2.0 GiB tables (2^28 entries) for ecdlp-64 & ss-68
./runner/bin/pre64    build runner/tables/pre64.bin    28 16
./runner/bin/pre_ss68 build runner/tables/pre_ss68.bin 28 16
```

Verify deployed binary + table pairs end-to-end against archived round `34685812` with:
```bash
python3 tools/check_tables.py --root runner
```

---

## 2. `ecdlp-80` GPU Table + 12-Byte Sidecar (`25.7 GB` + `38.5 GB`)

Download `pre_ecdlp80_24gb_sc.bin` (`25,713,844,476` B, sha256 `84a66f31…`) and its matched positional sidecar `pre_ecdlp80_24gb_sc.bin.sidecar` (`38,470,103,364` B, sha256 `db14145c…`) from HF (always keep the sidecar beside the table as `<table>.sidecar`), or build locally on CUDA (`sm_120` = RTX 5090, `sm_89` = RTX 4090):

```bash
nvcc -O3 -std=c++17 -arch=sm_120 -I solvers/pre80 solvers/pre80/pre80.cu -o runner/bin/pre80 -lpthread
./runner/bin/pre80 fieldtest 0
# Collect raw shards (e.g., 12 sessions across GPUs), then finalize + selftest:
./runner/bin/pre80 finalize /dev/shm/pre80_shards/s{0..11}.raw runner/tables/pre80_24gb.bin
./runner/bin/pre80 selftest runner/tables/pre80_24gb.bin --devs 0,1,2,3,4,5 --T 81600 --W 8
```
*(WarpSpec `k_serve80_ws` activates only when `PRE80_WS=1` [default], `T % 480 == 0`, and `W in {4, 6, 8}`, e.g. `--T 81600 --W 8`. Passing `--T 87040 --W 4` uses legacy `k_serve80` because `87040 % 480 != 0`.)*
Pass `PRE80_TABLE=/path/to/pre80_24gb.bin` to `runner/daily.py`.

---

## 3. `ecdlp-96`, `bn-96`, & `eccp-109` Distributed Tables + Bloom Filter

- **`ecdlp-96` (`solvers/pre96/`):**
  ```bash
  make -C solvers/pre96 cuda SM=120
  ./solvers/pre96/pre96 build pre96.raw sess.txt 31 0
  ./solvers/pre96/pre96 finalize pre96.raw runner/tables/pre96.bin
  ```
- **`bn-96` (`solvers/bn96/`):**
  - `bn96_cc` (`make -C solvers/bn96 bn96_cc`) requires **zero precomputed tables** (`$G_T$` cyclic-correlation).
  - For legacy `rho109` (`-DW109_R96`): collect `.dp` shards with `rho109 walk solvers/bn96/params/bn96.txt - - --node 0 --seed 0x424e3936 --dpb 20 --epoch 1 --out shard0.dp --table-mode` and compact with `./solvers/bn96/dpserver109 convert <params> <Qx> <Qy> --seed <S> --dpb <B> --d <DHEX> --out <TABLE.tbl> <dpfiles...>` (table-mode `- -` also works without `--d`).
- **`eccp-109` (`solvers/eccp109/`):**
  ```bash
  nvcc -O3 -std=c++17 -arch=sm_120 -DW109_R116 -I solvers/eccp109/src \
    solvers/eccp109/src/rho109.cu -o solvers/eccp109/rho109 -lpthread
  make -C solvers/eccp109 all
  mkdir -p dp_dir
  ./solvers/eccp109/rho109 walk solvers/eccp109/params/eccp109.txt - - \
    --node 0 --seed 0x1097ab1e --dpb 25 --epoch 1 --out dp_dir --table-mode
  ./solvers/eccp109/mkfilter109 build --dir dp_dir --log2-mb 13 --out table_114p_8g.bf
  ./solvers/eccp109/mkfilter109 verify --filter table_114p_8g.bf --dir dp_dir
  ```
  *(HF publishes `pre_eccp109_114p_8g.bf`, `8.0 GiB`, `113.99 Psteps`, `3.397B` DPs, `0.0386%` FPR.*
  *Combine table shards with solved `table_mode=0` shards via `./solvers/eccp109/dpserver109 serve <params> <Qx> <Qy> --seed <S> --dpb <B> --dir <dp_dir> --cap <LOG2SLOTS> --allow-table-mode --allow-multi-seed --solved <QX:QY:D>`.*
  *Run fast collision watching via `./solvers/eccp109/hitwatch109 <params> <shards_dir> [--dpb 25] [--solved QX:QY:D]`.)*

---

## 4. Pairing, Characteristic-3, and NFS Tables

- **`mnt4-126`:** `python3 solvers/mnt4_126/fetch_table.py` (downloads & SHA-256-verifies `mnt4_126_fb_logs.bin` from `raullenchai/open-research`, Apache-2.0; optionally grow with `enrich_table.py`).
- **`mnt6-124`:** `python3 solvers/mnt6_124/fetch_table.py` (downloads & SHA-256-verifies `vlogs.bin`, `col_map.bin`, `verify_rels.bin` into `data/tables/mnt6_124/`). For `mmap_descent/`, build the local `1024 MiB` mmap table with `make -C solvers/mnt6_124/mmap_descent convert_table && ./solvers/mnt6_124/mmap_descent/convert_table --dir data/tables/mnt6_124` (see [solvers/mnt6_124/mmap_descent/README.md](../solvers/mnt6_124/mmap_descent/README.md)).
- **`char3-97` / `char3-163`:** Built locally with `./solvers/char3/precompute_fb` / `./solvers/char3/precompute_fb_163` (see [solvers/char3/README.md](../solvers/char3/README.md)).
- **`ss-128`:** Uses `SS128FB1` (2D Gauss lift table over $T_2(\mathbb{F}_p)$; note `solve_ss128.py` loads/serves existing tables and has no public CLI builder).
- **`ss-192`..`ss-320` (`ss_k2`):** Build `SSK2FB01` (`Even(4,2)` Conjugation NFS) tables locally via `python3 solvers/ss_k2/solve_ss_k2.py build-table` (see [`solvers/ss_k2/README.md`](../solvers/ss_k2/README.md)).
- **`cp3-240`:** Canonical `autom3.2g` relation shards (`raw_canonical_i16/` + `CP3FB04` logs, see [`solvers/cp3_240/README.md`](../solvers/cp3_240/README.md)).
