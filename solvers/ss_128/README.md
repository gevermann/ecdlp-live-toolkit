# `solvers/ss_128` — `ss-128` $T_2(\mathbb{F}_p)$ 2D Gauss Lift Solver

`ss-128` is a 128-bit supersingular elliptic curve on [ecdlp.live](https://ecdlp.live) (all-time #1: **`228 ms`** by `grittygrease` on Apple M3 Ultra). Even though 128 bits sounds large, supersingular curves have embedding degree $k = 2$, meaning a pairing maps the curve puzzle into a tiny 256-bit quadratic field $\mathbb{F}_{p^2}$ where numbers behave like complex numbers $a + bi$. Using 2D lattice reduction, we compress each target into a pair of ~64-bit numbers $(a, b)$, check if $a^2 + b^2$ factors into small primes in our precomputed table, and recover the secret in fractions of a second.

> **Jargon Guide (First-Use Definitions):** **Tate pairing** (map from curve points into $\mathbb{F}_{p^2}^\times$); **$T_2(\mathbb{F}_p)$ torus compression** (representing $\mathbb{F}_{p^2}$ elements as $(c+i)/(c-i)$); **2D Lagrange–Gauss lift** (finding the shortest $(a, b)$ with $a \equiv bc \pmod p$); **Bernstein remainder tree** (batch-testing hundreds of norms against the factor-base product simultaneously); **`OneMissTable`** (birthday table eliminating one missing split prime $p \equiv 1 \pmod 4$ via $C_2$-folded tags `("anti", p, r_lo)`); and **GMP** (*GNU Multiple Precision* arithmetic library).

---

## Architecture & Native C++20/GMP Acceleration

- **Pure-Python + C++20/GMP fast path (`ss128_fast.cpp` -> `libss128_fast.{so,dylib}`):**
  - `solve_ss128.py` preserves its pure-Python fallback (`SS128_NO_FAST=1` disables native loading) and automatically loads `libss128_fast` when built via `make -C solvers/ss_128`.
  - Accelerates `ss128_tate_pairing`, batch `ss128_t2_compress_batch`, `ss128_gauss_lift_batch`, `ss128_batch_strip_product` (Bernstein remainder tree), and `ss128_lift_log`.
- **Midnight runner integration:** `solve_ss128.py --serve --table <path>` prints `ready`, reads `<qx> <qy>` (`int(..., 0)`), and prints `<d_hex>` (wired into [`runner/daily.py`](../../runner/daily.py)).
- **Offline `SS128FB1` table builder (`solve_ss128.py build-table`):** Collects smooth antisymmetric $\mathbb{Z}[i]$ relations for $g_T^e \equiv (a+bi)/(a-bi)$ over split primes $p \equiv 1 \pmod 4$, saves/resumes relations via `--rels-out` / repeatable `--from-rels` (`e:p,sgn*mult,...`), peels degree-1 singletons (skipping isolated undetermined pairs), solves mod $N$ via sparse Gaussian elimination (`gauss`) or [`solvers/ss_k2/solve_mat_gfr`](../ss_k2/README.md) (`bwc`; auto-selected when `core_cols > 400`, `core_rows >= core_cols + 1`, and `solve_mat_gfr` is already built and executable; runs two distinct seeds to reject rank-deficient consistent cores), verifies residuals (`--verify-rels`), writes `SS128FB1` atomically with `log_g = 1`, and optionally runs `--verify-solves K` via `solve_ss128`.
- For faster degree-4 sieve `SSK2FB01` table building across `ss-128`..`ss-320`, see [`solvers/ss_k2/README.md`](../ss_k2/README.md).

---

## Build, Verification & Usage

- **Host-verified (`make -C solvers/ss_128 test`):** Compiles `libss128_fast` with `-Wall -Wextra -Werror` (when `gmp.h` is installed), runs `test_ss128_fast`, `ss128_algebra.py`, and `solve_ss128.py --selftest` (including `C_2` `OneMissTable`, `Q=(0,0)` guard, `log_g == 0` guard, C++20/GMP parity, singleton peeling/isolated-pair guard, relation I/O, and `log_g = 1` recovery).
```bash
make -C solvers/ss_128 test
python3 solvers/ss_128/solve_ss128.py build-table --out runner/tables/ss128.bin --max-prime-bits 22 --rels-out ss128_rels.txt --max-trials 50000000 --verify-rels  # collects a resumable chunk (~17 min / ~3.4k rels on Apple ARM64)
python3 solvers/ss_128/solve_ss128.py build-table --out runner/tables/ss128.bin --max-prime-bits 22 --from-rels ss128_rels.txt --max-trials 0 --solver auto --verify-rels --verify-solves 3
python3 solvers/ss_128/solve_ss128.py --serve --table runner/tables/ss128.bin
```

### Measured Local Relation-Collection Throughput (Apple ARM64, single-threaded, `batch_size=512`)

| `--max-prime-bits` | Split primes ($p \equiv 1 \pmod 4$) | Fastlib (`norms/s`) | Observed hits (sample) |
| ---: | ---: | ---: | :--- |
| 14 | 941 | 504,384 | 0 / 262,144 norms (0.52s) |
| 16 | 3,257 | 448,615 | 0 / 262,144 norms (0.58s) |
| 18 | 11,472 | 375,165 | 0 / 262,144 norms (0.70s) |
| 20 | 40,952 | 293,033 | 0 / 262,144 norms (0.89s) |
| 22 | 147,936 | 194,726 | 9 / 524,288 norms (2.69s, ~3.3 rels/s) |

With pure Python (`SS128_NO_FAST=1`) at `--max-prime-bits 22`, collection ran at **1,986 norms/s** (~98x slower; byte-identical output for the same `--seed`). Because random $g_T^e$ lifts produce $\sim 2^{129\text{--}130}$ norms, collecting a full 147,952-relation table at `--max-prime-bits 22` takes **~12+ hours single-threaded** (pool multiple `--seed` runs with `--rels-out` and `--from-rels` across cores; smaller bounds `14..18` have far lower smoothness probability). For faster offline builds on `ss-128`, prefer the degree-4 sieve in [`solvers/ss_k2/README.md`](../ss_k2/README.md).
