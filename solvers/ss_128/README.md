# `solvers/ss_128` — `ss-128` $T_2(\mathbb{F}_p)$ 2D Gauss Lift Solver

`ss-128` is a 128-bit supersingular elliptic curve on [ecdlp.live](https://ecdlp.live) (all-time #1: **`228 ms`** by `grittygrease` on Apple M3 Ultra). Even though 128 bits sounds large, supersingular curves have embedding degree $k = 2$, meaning a pairing maps the curve puzzle into a tiny 256-bit quadratic field $\mathbb{F}_{p^2}$ where numbers behave like complex numbers $a + bi$. Using 2D lattice reduction, we compress each target into a pair of ~64-bit numbers $(a, b)$, check if $a^2 + b^2$ factors into small primes in our precomputed table, and recover the secret in fractions of a second.

> **Jargon Guide (First-Use Definitions):** **Tate pairing** (map from curve points into $\mathbb{F}_{p^2}^\times$); **$T_2(\mathbb{F}_p)$ torus compression** (representing $\mathbb{F}_{p^2}$ elements as $(c+i)/(c-i)$); **2D Lagrange–Gauss lift** (finding the shortest $(a, b)$ with $a \equiv bc \pmod p$); **Bernstein remainder tree** (batch-testing hundreds of norms against the factor-base product simultaneously); **`OneMissTable`** (birthday table eliminating one missing split prime $p \equiv 1 \pmod 4$ via $C_2$-folded tags `("anti", p, r_lo)`); and **GMP** (*GNU Multiple Precision* arithmetic library).

---

## Architecture & Native C++20/GMP Acceleration

- **Pure-Python + C++20/GMP fast path (`ss128_fast.cpp` -> `libss128_fast.{so,dylib}`):**
  - `solve_ss128.py` preserves its pure-Python fallback (`SS128_NO_FAST=1` disables native loading) and automatically loads `libss128_fast` when built via `make -C solvers/ss_128`.
  - Accelerates `ss128_tate_pairing`, batch `ss128_t2_compress_batch`, `ss128_gauss_lift_batch`, `ss128_batch_strip_product` (Bernstein remainder tree), and `ss128_lift_log`.
- **Midnight runner integration:** `solve_ss128.py --serve --table <path>` prints `ready`, reads `<qx> <qy>` (`int(..., 0)`), and prints `<d_hex>` (wired into [`runner/daily.py`](../../runner/daily.py)).
- For building `SSK2FB01` tables from scratch across `ss-128`..`ss-320`, see [`solvers/ss_k2/README.md`](../ss_k2/README.md).

---

## Build, Verification & Usage

- **Host-verified (`make -C solvers/ss_128 test`):** Compiles `libss128_fast` with `-Wall -Wextra -Werror` (when `gmp.h` is installed), runs `test_ss128_fast`, `ss128_algebra.py`, and `solve_ss128.py --selftest` (including `C_2` `OneMissTable`, `Q=(0,0)` guard, `log_g == 0` guard, and C++20/GMP parity).
```bash
make -C solvers/ss_128 test
python3 solvers/ss_128/solve_ss128.py --serve --table runner/tables/ss128.bin
```
