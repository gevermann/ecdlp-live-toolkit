# `solvers/small` — CPU & CUDA Precomputed Rho (`ecdlp-36/52/64`, `ss-36/52/68`)

For small `ecdlp.live` puzzles (`36` to `68` bits), a laptop CPU or single GPU can precompute a sorted lookup table of random-walk checkpoints ahead of midnight and then solve any daily puzzle in milliseconds. This directory provides `pre.c` (covering all six small prime and supersingular curves on CPU) and `pre64.cu` (a CUDA RTX 5090 solver for `ecdlp-64`).

> **Jargon Guide (First-Use Definitions):** **Pollard's rho / BL** (*Bernstein–Lange* precomputed random-walk collision search); **DP / `DPBITS`** (*Distinguished Point* bit mask determining how often checkpoints are saved); **HF** (*Hugging Face*, dataset mirror hosting precomputed tables); **Montgomery $R = 2^{128}$** (fast modular multiplication scaling used for 68-bit `ss-68` in `field68.inc`); **Binary-EEA** (binary extended Euclidean modular inverse); and **`SELFCHECK`** (startup table-replay check catching binary/table mismatches before `ready`).

---

## Live Standings (`2027-01-01`) & Benchmarks

| Curve | Backend | Table Size | Live `ecdlp.live` #1 (`2027-01-01`) |
|---|---|---|---|
| `ecdlp-36` | `pre.c -DBITS=36` | `4 MB` | **`159 ms`** (`2 ms` cmp, `jok2000`) |
| `ss-36` | `pre.c -DSS=36` | `4 MB` | **`160 ms`** (`2 ms` cmp, `jok2000`) |
| `ecdlp-52` | `pre.c -DBITS=52` | `512 MB` | **`174 ms`** (`6 ms` cmp, `jok2000`) |
| `ss-52` | `pre.c -DSS=52` | `512 MB` | **`173 ms`** (`3 ms` cmp, `jok2000`) |
| `ss-68` | `pre.c -DSS=68` (`field68.inc`) | `2.0 GiB` (`DPBITS=12`) | **`182 ms`** (`17 ms` cmp, `jok2000`) |
| `ecdlp-64` | `pre.c -DBITS=64` / `pre64.cu` | `2.0 GiB` (`DPBITS=14`) | **`208 ms`** (`2 ms` cmp, `rossng`, 1× RTX 5090); `pre64.cu` `36.57 Gs/s` live GPU-benchmarked |

---

## `pre64.cu` Hardening (`pre64_host.h` + `small_hosttest.c`)

- **`pre64_host.h`:** Factors strict hex validation (`pre64_parse_fe_hex`: `<= 16` hex digits, `< P_HOST`), bounded `strtoul` env parsing (`PRE64_T`, `PRE64_W`), and `pre64_table_selfcheck` (`PRE64_SELFCHECK=8`) into a host-compilable header wired into `pre64.cu` before printing `ready`.
- **`small_hosttest.c`:** Host unit test verifying `pre64_parse_fe_hex`, `PRE64_T`/`PRE64_W` bounds, and `SELFCHECK` without requiring `nvcc`.

---

## Build & Verification

- **Host-verified (`make test-fast` / `tests/test_e2e_offline.py` / `tests/test_table_lineage.py`):**
  ```bash
  cc -O2 -std=gnu11 -Wall -Wextra -Werror -I solvers/small solvers/small/small_hosttest.c -o solvers/small/small_hosttest
  ./solvers/small/small_hosttest
  ```
- **Build all 6 CPU binaries for `runner/daily.py`:**
  ```bash
  mkdir -p runner/bin runner/tables
  cc -O3 -DBITS=36 solvers/small/pre.c -lpthread -o runner/bin/pre36
  cc -O3 -DSS=36   solvers/small/pre.c -lpthread -o runner/bin/pre_ss36
  cc -O3 -DBITS=52 solvers/small/pre.c -lpthread -o runner/bin/pre52
  cc -O3 -DSS=52   solvers/small/pre.c -lpthread -o runner/bin/pre_ss52
  cc -O3 -DBITS=64 solvers/small/pre.c -lpthread -o runner/bin/pre64
  cc -O3 -DSS=68   solvers/small/pre.c -lpthread -o runner/bin/pre_ss68
  ```
- **`nvcc`-CI-compiled (`pre64.cu` on `sm_89` & `sm_120`):**
  ```bash
  nvcc -O3 -std=c++17 -arch=sm_120 -I solvers/small solvers/small/pre64.cu -o runner/bin/pre64 -lpthread
  ```
See [docs/TABLES.md](../../docs/TABLES.md) §1 for `DPBITS` matching rules and rebuilding the four older HF tables locally.
