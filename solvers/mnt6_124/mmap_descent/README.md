# `mnt6_124/mmap_descent` — Memory-Mapped Hash-Table Descent Solver (`mnt6-124`)

In plain English, solving a pairing-friendly curve like `mnt6-124` requires looking up millions of tiny prime-ideal logarithms from a precomputed table (`~1.07 GB`). Rather than parsing and loading that entire table into ordinary Python dictionaries on every restart, `mmap_descent` converts the downloaded factor base into a single `1024 MiB` **memory-mapped (`mmap`) hash table** (`MNT6HT01`) that the operating system pages straight from disk in microseconds, and runs a multi-threaded CPU/CUDA descent engine behind the `PreServer` `serve` protocol.

> **Jargon Guide (First-Use Definitions):** **SexTNFS** (*Sextic Tower Number Field Sieve*, solving discrete logs in degree-6 extension fields $\mathbb{F}_{p^6}$); **`mmap`** (*memory-mapped file*, letting C++ read a binary hash table directly via virtual memory); **FB** (*Factor Base*, precomputed prime-ideal logarithms); **Stage 5a / Stage 5b** (splitting a target element into medium primes via 12D **LLL** lattice reduction, then recursively sieving them down into the FB); **SM** (*Schirokauer Map*, obstruction columns in NFS); and **HF** (*Hugging Face*).

*(For the sibling directory-based solver used by `runner/daily.py` `mnt6-124`, see [../README.md](../README.md).)*

---

## Table Data & Attribution

Factor-base virtual logs come from **Raullen Chai & Xinxin Fan (MachineFi Labs)**'s [`raullenchai/open-research`](https://github.com/raullenchai/open-research/tree/main/mnt6-124) release [`mnt6-124-vlogs-v1`](https://github.com/raullenchai/open-research/releases/tag/mnt6-124-vlogs-v1) (**Apache License 2.0**):

| File | SHA-256 |
|---|---|
| `mnt6_124_vlogs_v1.tar.gz` | `d0c39f2f352cb3e321699a9f78c92e6b3af0ac6882e946bc21643ea4efce855d` |
| `vlogs.bin` | `370f36b1f9f57ac6c820fd29c641767189cbea7cb858ed353b871dd3c5c24918` |
| `col_map.bin` | `2dc91e7b63e6c2c54f15ddc6dc3150ea8e0e7ca8d01a7d0adbf012f839b85e7b` |
| `verify_rels.bin` | `e1162ba84b2401dd0f085d93e026086c56bd7fe5e43c871c9fa2128011377f2b` |

**No table data is redistributed in this repository.** `solvers/mnt6_124/fetch_table.py` downloads and SHA-256-verifies those files locally, and `convert_table` generates `mnt6_raullen_fb.bin` (`1024 MiB`) on your own machine (`*.bin` is git-ignored). Note that `mmap_descent/mnt6_algebra.py` is a thin re-export shim to the canonical [`../mnt6_algebra.py`](../mnt6_algebra.py), and `cluster_stage5b.py` / `tests_phase5_dryrun.py` are Python 3.9 compatible (`from __future__ import annotations`).

---

## Build, Prepare Table & Run

```sh
# Build (host C++20 + GMP; CUDA optional)
make -C solvers/mnt6_124/mmap_descent                      # CPU libdescent_mnt6.so/.dylib + convert_table
make -C solvers/mnt6_124/mmap_descent USE_CUDA=1 SM=120    # + CUDA for sm_120 (or make fatbin)
make -C solvers/mnt6_124/mmap_descent stage5a-cpu          # CPU-only Stage 5a worker library

# Download table and build local MNT6HT01 mmap hash table
python3 solvers/mnt6_124/fetch_table.py
./solvers/mnt6_124/mmap_descent/convert_table \
  --dir data/tables/mnt6_124 --out data/tables/mnt6_124/mnt6_raullen_fb.bin

# Run selftest, persistent serve, or single solve
python3 solvers/mnt6_124/mmap_descent/solve_mnt6.py --selftest --table data/tables/mnt6_124/mnt6_raullen_fb.bin
python3 solvers/mnt6_124/mmap_descent/solve_mnt6.py serve --table data/tables/mnt6_124/mnt6_raullen_fb.bin --threads 28
python3 solvers/mnt6_124/mmap_descent/solve_mnt6.py solve --table data/tables/mnt6_124/mnt6_raullen_fb.bin --qx <hex> --qy <hex>
```

- `serve` implements `PING`, `INFO`, `LOOKUP`, `SM`, `STAGE5A`, `<Qx> <Qy>` -> `<k>`, and `QUIT`.
- Multi-host Stage 5a/5b workers are opt-in via `MNT6_CLUSTER_5A=1` / `STAGE5B_CLUSTER=1` (`MNT6_5A_WORKERS`, `MNT6_5B_WORKERS`, `MNT6_5B_HOSTS`).
- Stage 5b attempt budgets are tunable via `MNT6_MAX_SPLITS` (default `12`), `MNT6_5B_ATTEMPT_TIMEOUT_S` (default `1500` s for multi-GPU; set `180` for single-node), `MNT6_5B_STAGNATION_TIMEOUT_S` (`300` s), and `MNT6_WINDOW_S` (`5400` s).

---

## Verification

- **Host-verified (no downloaded table required):** `test_5b_fixes_mock.py`, `test_5b_adaptive.py`, `test_mmap_hardening.py`, `test_cluster_hardening.py`, and `test_cuda_hardening.py` (all run in CI).
- **`nvcc`-CI-compiled:** `make -C solvers/mnt6_124/mmap_descent USE_CUDA=1` compiled on `sm_89` and `sm_120`.
- Integration tests requiring the fetched table (`MNT6_RAULLEN_DIR`): `tests_phase1_gates.py`, `tests_sm_1000.py`, `tests_phase2.py`, `tests_gate3ab.py`, `tests_phase5_dryrun.py`.
