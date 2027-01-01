# `ss_k2` — Unified Supersingular `k=2` Conjugation NFS Toolkit (`ss-128`..`ss-320`)

Supersingular elliptic curves on [ecdlp.live](https://ecdlp.live) ($y^2 = x^3 + x$, $p \equiv 3 \pmod 4$) have embedding degree $k = 2$: a pairing moves the puzzle from the curve into $\mathbb{F}_{p^2} = \mathbb{F}_p[t]/(t^2 + 1)$, cutting the security bits roughly in half. `ss_k2` is a complete **Conjugation Number Field Sieve (NFS)** pipeline covering `ss-128`, `ss-192`, `ss-224`, `ss-256`, and `ss-320`, plus native C++20/GMP acceleration (`libss_k2_fast`) so online solves do not pay repeated subprocess startup costs.

> **Jargon Guide (First-Use Definitions):** **NFS** (*Number Field Sieve*); **`Even(4,2)` Conjugation NFS** (polynomial pair $(f_0, f_1)$ invariant under $x \mapsto -x$, yielding $C_2$ symmetry); **2-clean polynomial** (side-0 quadratic whose discriminant avoids $p=2$ non-maximality); **SMs** (*Schirokauer Maps*, 3 odd columns handling obstruction terms); **LLL / Cohen Alg. 2.6.7** (*Lenstra–Lenstra–Lovász* integer Bareiss 4D lattice reduction); **Special-Q descent** (splitting large prime ideals recursively into smaller ones via `las_cpu`); **GF($N$) Wiedemann** (sparse matrix nullspace solver mod subgroup order $N$); **ECDSA** (*Elliptic Curve Digital Signature Algorithm*, proof format submitted to `ecdlp.live`); and **GMP** (*GNU Multiple Precision* arithmetic library).

---

## Live Standings (`2027-01-01`) & 2-Clean Polynomials

| Curve | Field $p$ | Subgroup $n$ | `Even(4,2)` Poly (`autom2-neg`) | `c(x)` | Live `ecdlp.live` #1 (`2027-01-01`) |
|---|---:|---:|---|---|---|
| **`ss-128`** | 128b | 126b | `polys/ss128_conj42_even.poly` | `5x^4 + 15x^2 - 11` | **`228 ms`** (`grittygrease`, M3 Ultra) |
| **`ss-192`** | 192b | 190b | `polys/ss192_conj42_even.poly` | `9x^4 - 7x^2 + 19` | **`255 ms`** (`grittygrease`, M3 Ultra) |
| **`ss-224`** | 224b | 222b | `polys/ss224_conj42_even.poly` | `7x^4 - 3x^2 + 19` | **`4.68 s`** (`4,678 ms`, `lockbox`) |
| **`ss-256`** | 256b | 254b | `polys/ss256_conj42_even.poly` | `7x^4 - 11x^2 + 13` | **`1.20 s`** (`1,204 ms`, `zkgbo`) |
| **`ss-320`** | 320b | 318b | `polys/ss320_conj42_even.poly` | `x^4 - 3x^2 - 1` | **`2.98 s`** (`2,984 ms`, `lockbox`) |

---

## Components & C++20/GMP Acceleration

- **`ss_k2_curves.py`:** Curve specs (`ss-36`..`ss-320`), Tate pairing, $T_2$ compression, and ECDSA signing (`selftest_all()` passes 8/8 curves).
- **`polyselect_ss_k2.py` & `filter_ss_k2.py`:** Exact LLL `Even(4,2)` selector, maximal-order $\mathcal{O}_{K_0}$ $C_2$ folding, singleton purge, deg-2 merge, and exact 3-SM exporter.
- **`solve_mat_gfr.cpp`:** Zero-dependency C++20 sparse Wiedemann nullspace solver over $\mathrm{GF}(N)$ (reusing `../bwc_gfr/gfr_field_n.hpp`).
- **`ss_k2_fast.cpp` -> `libss_k2_fast.{so,dylib}`:** Native C++20/GMP fast path implementing 4D/projective-deg-3 Bareiss LLL, in-memory $C_2$ orbit lookup, and **in-process special-q descent** (reusing `../cp3_240/las_engine.hpp` directly instead of forking `las_cpu` per node). Pure-Python fallback stays intact.
- **`solve_ss_k2.py serve --table <path> --poly <path>`:** Prints `ready`, reads `<qx> <qy>`, prints `<d_hex>`, and integrates directly with [`runner/daily.py`](../../runner/daily.py).

---

## Build, Verification & Live GPU Benchmarks

- **Host-verified (`make -C solvers/ss_k2 test`):** Builds `solve_mat_gfr` and `libss_k2_fast` (when `gmp.h` is installed), runs `solve_mat_gfr --selftest`, `test_ss_k2_fast`, `ss_k2_curves.py`, `polyselect_ss_k2.py --verify-only`, `filter_ss_k2.py --selftest`, and `solve_ss_k2.py unit-test`.
- **Live GPU-benchmarked (RTX 5090 `sm_120`, `las_gpu --sqside 0 --galois autom2-neg`):** `ss-128`: `733.81 rel/sq`; `ss-192`: `20.18 rel/sq`; `ss-224`: `29.78 rel/sq`; `ss-256`: `17.62B pts/s`; `ss-320`: `21.74B pts/s`.

```bash
make -C solvers/cp3_240 las_cpu
make -C solvers/ss_k2 all test

# Build compact SSK2FB01 binary lookup table from filtered col-map + Wiedemann solution:
python3 solvers/ss_k2/solve_ss_k2.py build-table \
  --curve ss-192 --poly solvers/ss_k2/polys/ss192_conj42_even.poly \
  --col-map work/col_map.txt --sol work/sol.txt \
  --rels work/rels.txt --out data/tables/ss192_fb.bin \
  --mode auto --max-trials 64 --threads 8

# Persistent serve mode (wired into runner/daily.py via SS{192,224,256,320}_TABLE & _POLY):
python3 solvers/ss_k2/solve_ss_k2.py serve \
  --table data/tables/ss192_fb.bin --poly solvers/ss_k2/polys/ss192_conj42_even.poly
```
