# MNT6-124 mmap-descent solver

Clean-room MIT online descent solver for the `mnt6-124` SexTNFS challenge
(`K_{3,7} + Phi_8`), living alongside the existing `solvers/mnt6_124/` solver.
It memory-maps a single open-addressed hash table (`MNT6HT01`) built from the
precomputed MNT6-124 virtual-log table published by **Raullen Chai & Xinxin Fan
(MachineFi Labs)**, and exposes the `PreServer` stdin/stdout protocol
(`solve_mnt6.py serve`).

## Table data and attribution

The factor-base virtual logs come from Raullen Chai & MachineFi Labs'
[`raullenchai/open-research`](https://github.com/raullenchai/open-research/tree/main/mnt6-124)
release
[`mnt6-124-vlogs-v1`](https://github.com/raullenchai/open-research/releases/tag/mnt6-124-vlogs-v1),
published under the **Apache License 2.0**:

| File | SHA-256 |
|---|---|
| `mnt6_124_vlogs_v1.tar.gz` (release archive) | `d0c39f2f352cb3e321699a9f78c92e6b3af0ac6882e946bc21643ea4efce855d` |
| `vlogs.bin` | `370f36b1f9f57ac6c820fd29c641767189cbea7cb858ed353b871dd3c5c24918` |
| `col_map.bin` | `2dc91e7b63e6c2c54f15ddc6dc3150ea8e0e7ca8d01a7d0adbf012f839b85e7b` |
| `verify_rels.bin` | `e1162ba84b2401dd0f085d93e026086c56bd7fe5e43c871c9fa2128011377f2b` |

**No table data is included in this repository.** This MIT-licensed directory
contains only solver and converter source code. The table files are downloaded
on demand by the existing `solvers/mnt6_124/fetch_table.py`, which checks the
SHA-256 values above, and `convert_table` then builds the local mmap hash table
`mnt6_raullen_fb.bin` (1024 MiB) from `col_map.bin` and `vlogs.bin` on your own
machine. The generated table is derived from the Apache-2.0 release and stays
local; it is not redistributed here (and `*.bin` is git-ignored).

## Build

Requires a C++20 compiler and GMP; CUDA (`nvcc`) is optional for the GPU
Stage 5b sieve / Stage 2 cofactoring.

```sh
cd solvers/mnt6_124/mmap_descent
make                      # CPU libdescent_mnt6.so + convert_table
make USE_CUDA=1 SM=89     # + CUDA for one architecture (default SM=120)
make fatbin               # portable CUDA library for sm_86, sm_89 and sm_120
make stage5a-cpu          # CPU-only libdescent_mnt6_cpu.so for Stage 5a workers
```

`MNT6_DESCENT_LIB` overrides which descent shared library the Python code loads.

## Prepare the table

```sh
python3 solvers/mnt6_124/fetch_table.py            # -> data/tables/mnt6_124/{vlogs,col_map,verify_rels}.bin
cd solvers/mnt6_124/mmap_descent
./convert_table --dir ../../../data/tables/mnt6_124 --out ../../../data/tables/mnt6_124/mnt6_raullen_fb.bin
```

## Run

```sh
python3 solve_mnt6.py --selftest --table ../../../data/tables/mnt6_124/mnt6_raullen_fb.bin
python3 solve_mnt6.py serve --table ../../../data/tables/mnt6_124/mnt6_raullen_fb.bin --threads 28
python3 solve_mnt6.py solve --table ../../../data/tables/mnt6_124/mnt6_raullen_fb.bin --qx <hex> --qy <hex>
```

`serve` speaks the `PreServer` protocol (`PING`, `INFO`, `LOOKUP`, `SM`,
`STAGE5A`, `<Qx> <Qy>` -> `<k>`, `QUIT`). It performs no network requests and
never submits anything itself. Note that this CLI is standalone (`--table <FILE>`
and `ensure_log_tg()` before `ready`), whereas `runner/daily.py` invokes the
sibling `solvers/mnt6_124/solve_mnt6.py serve --table-dir <DIR>`.

## Optional multi-host workers

By default everything runs on the local host. Extra workers are opt-in through
JSON files named by environment variables:

- `MNT6_CLUSTER_5A=1` (or `--cluster-5a`) enables the Stage 5a coordinator; `MNT6_5A_WORKERS` lists
  extra SSH CPU workers: `[{"name": "node2", "ssh": "user@node2", "threads": 16, "dir": "/path/to/mmap_descent"}]`.
- `STAGE5B_CLUSTER=1` (or `MNT6_CLUSTER_5B=1` or `--cluster-5b`) enables the Stage 5b GPU pool;
  `MNT6_5B_WORKERS` lists extra SSH GPU workers:
  `[{"name": "gpu2", "ssh": "user@gpu2", "threads": 16, "dir": "/path/to/mmap_descent", "rank": 1}]`.
  `MNT6_5B_HOSTS` restricts the remote workers to a comma-separated subset of names (the local GPU remains included).
  Remote Stage 5b workers use a 45 s handshake timeout, SSH `ConnectTimeout=10`,
  and up to 3 boot attempts with 2 s then 4 s backoff. Unreachable hosts are
  skipped after those retries.

## Stage 5b attempt control

`log_gt` tries up to 12 Stage 5a splits by default (`MNT6_MAX_SPLITS` overrides
this, including when the caller passed the historical default of 6). By default,
`log_gt` uses a 1500 s per-element Stage 5b budget (`MNT6_5B_ATTEMPT_TIMEOUT_S`
overrides this; calling `_log_kf_deg3_u` directly without an explicit timeout
uses 180 s when any missing root is at least 64 bits and 1500 s otherwise).

The 1500 s Stage 5b per-element budget is a deliberate multi-GPU tuning choice,
not a bug. This solver is tuned for a multi-GPU cluster, where Stage 5b descent
work is parallelized across GPUs, so a single element is given a much larger
wall-clock budget (1500 s) than a typical single-node run would use (180 s).
A single-node operator may want to lower the cap, for example with
`MNT6_5B_ATTEMPT_TIMEOUT_S=180`.

When an attempt hits its time cap with roots still missing, the split is
suspended instead of discarded. After `MNT6_MAX_FRESH_5B_ATTEMPTS` fresh
attempts (default 3), or sooner if fewer than `MNT6_FRESH_5A_MIN_REM_S` seconds
remain (default 400), suspended splits are resumed shortest-path first (fewest
missing roots, then smallest largest-missing-root bit length). A resume that
solves no new root within `MNT6_5B_STAGNATION_TIMEOUT_S` (default 300) is
abandoned. `MNT6_WINDOW_S` (or `FAILSAFE_S`) is the overall `log_gt` budget in
seconds (default 5400; `0` disables the budget). Suspended-split state is
written to `MNT6_SUSPENDED_SPLITS_PATH`, or to `suspended_splits.json` next to
the descent cache when that variable is unset.

## Tests

Standalone mock/hardening tests (no downloaded table required):

```sh
python3 test_5b_fixes_mock.py      # Stage 5b descent mock tests
python3 test_5b_adaptive.py        # adaptive timeout, resume, and worker-retry mocks
python3 test_mmap_hardening.py     # C++ / convert_table / Python core hardening tests
```

Integration tests requiring the fetched Raullen table and compiled `libdescent_mnt6`
(set `MNT6_RAULLEN_DIR` to override the default `data/tables/mnt6_124/`):

```sh
python3 tests_phase1_gates.py
python3 tests_sm_1000.py
python3 tests_phase2.py            # writes runtime caches under data/
python3 tests_gate3ab.py           # writes runtime caches under data/
python3 tests_phase5_dryrun.py     # strict NO_SUBMIT contest dry-run; writes under data/
```

Runtime caches (`data/log_tg.json`, `data/tg_split.json`,
`data/descent_cache.json`, and `data/suspended_splits.json`) are written next to
the solver on first use and are git-ignored.
