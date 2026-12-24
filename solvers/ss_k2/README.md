# `ss_k2` — Unified Supersingular `k=2` Conjugation NFS Toolkit

Covers all five previously uncovered broken supersingular $k=2$ curves on `ecdlp.live` (`y^2 = x^3 + x`, $p \equiv 3 \pmod 4$, $p + 1 = 4n$, target field $\mathbb{F}_{p^2} = \mathbb{F}_p[t]/(t^2+1)$):

| Curve | Field $p$ | Subgroup $n$ | `Even(4,2)` Poly (`autom2-neg`) | `c(x)` | `sqrt\|uv\|` | `d0 % 8` | `s0_odd_split` | `skip_side1` | `Res/p` |
|---|---:|---:|---|---|---:|---:|---|---|---:|
| **`ss-128`** | 128b | 126b | `polys/ss128_conj42_even.poly` | `5x^4 + 15x^2 - 11` | 60.37b | 6 | `{}` | `[]` (2-clean) | 1 |
| **`ss-192`** | 192b | 190b | `polys/ss192_conj42_even.poly` | `x^4 - 12x^2 - 2` | 93.57b | 1 (`2` splits) | `{3: 1}` | `[2]` | 1 |
| **`ss-224`** | 224b | 222b | `polys/ss224_conj42_even.poly` | `2x^4 + 3x^2 + 12` | 110.85b | 3 | `{}` | `[2]` | 2 |
| **`ss-256`** | 256b | 254b | `polys/ss256_conj42_even.poly` | `3x^4 + 4x^2 + 9` | 125.79b | 7 | `{}` | `[2]` | 1 |
| **`ss-320`** | 320b | 318b | `polys/ss320_conj42_even.poly` | `3x^4 - 2x^2 + 6` | 158.54b | 7 | `{}` | `[2]` | 1 |

Every polynomial pair is verified to share an exact common root $m = (0, s) \in \mathbb{F}_{p^2} \setminus \mathbb{F}_p$ with $\sigma(x) = -x$ acting as $-1$ on $G_n$, satisfies $x^{N^2} \equiv x \pmod{N, c(x)}$ (`exp1 = N^2 - 1`), and is directly compatible with `solvers/cp3_240/las_cpu` and `las_gpu` (`--sqside 0 --galois autom2-neg`).

## Components
- **`ss_k2_curves.py`** — Exact curve specs (`ss-36/52/68/128/192/224/256/320`), $\mathbb{F}_{p^2}$ / $E(\mathbb{F}_p)$, reduced Tate pairing, $T_2(\mathbb{F}_p)$ compression, 2D Lagrange-Gauss lift, and ECDSA-SHA256 low-$s$ signing. All 8/8 curves pass `selftest_all()`.
- **`polyselect_ss_k2.py`** — Generalized exact LLL `Even(4,2)` selector (reusing `solvers/ss384/polyselect_ss384.py`).
- **`filter_ss_k2.py`** — Exact maximal-order $\mathcal{O}_{K_0}$ signed $C_2$-folding (handles $p=2$ splitting when $d_0 \equiv 1 \pmod 8$, odd $p \mid s_0$ splitting when $p^2 \mid Y_0 Y_2$ and $(d_0 \mid p)=1$, and `skip_side1_primes` for non-maximal index primes at $p=2$), iterative singleton purge, unit-weight degree-2 merge, degree-safe heaviest-row trimming, and parallel exact odd-SM exporter (automatically detects `exp1 = N^2 - 1` vs `N^4 - 1`).
- **`solve_mat_gfr.cpp`** — Zero-dependency C++20 multi-threaded sparse right-nullspace Wiedemann solver over $\mathrm{GF}(N)$ (reusing `solvers/bwc_gfr/gfr_field_n.hpp` for 2–6 limbs: `ss-128` through `ss-384`) with persistent thread pool and full original-matrix verification.
- **`solve_ss_k2.py`** — Compact binary `SSK2FB01` table builder (1-missing-ideal log propagation + relation verification + double-checked $\log(g_T)$ on `side1`), online individual-log solver with `--mode {auto,side0,side1}`:
  - `side0` (`p <= 80b`, e.g., `ss-36`): rational-basis 2D lift with Bernstein remainder-tree screening (**5/5** blind `ss-36` solves in `20.8–62.7 ms`).
  - `side1` (`ss-128+`): exact integer de Weger 4D LLL on `side 1` (degree-3 $h(x)$ with ~134b $|\mathrm{Res}(c, h)|$ instead of ~190b side-0 norms), programmatic Bareiss Sylvester resultant, Bernstein product-tree stripping, Hensel $e > 1$ check, and recursive `las_cpu` special-Q descent (`--lpb 22 --mfb 44`, `--max-steps 60000`).

> **Note on `ss-384`:** The existing `solvers/ss384/ss384_conj42_even.poly` has `d0 % 8 == 1` (`s0 = 8`, `2_splits = True`), meaning $2$ splits into conjugate ideals in $\mathcal{O}_{K_0}$ there too. `ss-384` is unbroken and was not modified here, so apply `fold_side0_exact`-style handling if running `ss-384` relations.

## Verified RTX 5090 (`SM=120`) `las_gpu` Benchmarks (`--sqside 0 --galois autom2-neg`)

| Curve | Sieve Params | `rel/sq` | Throughput |
|---|---|---:|---:|
| **`ss-128`** | `I=12, lpb=24, mfb=48` | **`733.8`** | `3.06B pts/s` |
| **`ss-192`** | `I=13, lpb=22, mfb=(66,44)` | **`16.60`** | `10.34B pts/s` (`11.86B` smaller `lim`) |
| **`ss-192`** | `I=14, lpb=21, mfb=(63,42)` | **`9.62`** | **`19.63B pts/s`** |
| **`ss-224`** | `I=13, lpb=25, mfb=(75,50)` | **`27.24`** | `9.57B pts/s` |
| **`ss-256`** | `I=14, lpb=26, mfb=(78,52)` | **`23.65`** | `15.67B pts/s` |
| **`ss-320`** | `I=14, lpb=28, mfb=(84,56)` | **`1.29`** | **`17.87B pts/s`** |

*Note:* On a full `ss-192` run (`I=13, lpb=21, q=[200k, 2.2M)`), `las_gpu` produced `222,061` raw relations in `98.9s` (`14.12B pts/s`), reducing to `80,472` unique relations after deduplication and `skip_side1={2}` filtering (upgrading `ss-192..320` to 2-clean odd-coefficient `c(x)` polynomials like `ss-128` avoids dropping even `c(a,b)` relations).

## Verified `ss-128` End-to-End Results (Apple Silicon CPU)

- **Linear algebra (`solve_mat_gfr`):** `20,705 / 20,705` rows verified `== 0 mod N` in `50.16s` (and `547 / 547` on `ss-36` in `0.10s`).
- **Table build (`solve_ss_k2.py build-table`):** `+7,809` propagated logs → `28,479` total (`17,353` side-0, `11,126` side-1), `25/25` sampled relations `== 0 mod N`, `side1 log_g` matched across 2 independent seeds (`19.62s` / `133,896` norms and `8.85s` / `61,843` norms), wrote `data/tables/ss128.bin` (`712,228 B`) in `54.11s`.
- **Blind key recovery (`solve_ss_k2.py selftest --count 5`):** **5/5** exact `d == k_true` solves in `9.05s`, `22.30s`, `6.83s`, `7.17s`, and `18.91s` (`43,251–152,437` norms each).

## Quickstart (`ss-128` End-to-End on a Laptop)

```bash
make -C solvers/cp3_240 las_cpu
make -C solvers/ss_k2 all test

# 1. Collect verified Even(4,2) relations
./solvers/cp3_240/las_cpu \
  --poly solvers/ss_k2/polys/ss128_conj42_even.poly \
  --sqside 0 --galois autom2-neg \
  --q0 10000 --q1 350000 -I 10 \
  --lim0 131072 --lim1 65536 --lpb0 18 --lpb1 18 --mfb0 54 --mfb1 48 \
  --threads 8 > /tmp/ss128.rels

# 2. C_2-fold, purge, merge & compute exact 3 odd SMs
python3 solvers/ss_k2/filter_ss_k2.py \
  --curve ss-128 --poly solvers/ss_k2/polys/ss128_conj42_even.poly \
  --rels /tmp/ss128.rels \
  --mat-out /tmp/ss128.mat --sm-out /tmp/ss128.sm --col-map-out /tmp/ss128.cmap \
  --max-weight 60 --threads 10

# 3. Solve sparse GF(N) nullspace (verified on all rows)
./solvers/ss_k2/solve_mat_gfr \
  --mat /tmp/ss128.mat --sm /tmp/ss128.sm --out /tmp/ss128.sol --threads 8

# 4. Propagate logs, double-check log(g_T), write SSK2FB01 table, and run 5 blind d*G == Q solves
python3 solvers/ss_k2/solve_ss_k2.py build-table \
  --curve ss-128 --poly solvers/ss_k2/polys/ss128_conj42_even.poly \
  --col-map /tmp/ss128.cmap --sol /tmp/ss128.sol --rels /tmp/ss128.rels \
  --out data/tables/ss128.bin
python3 solvers/ss_k2/solve_ss_k2.py selftest \
  --table data/tables/ss128.bin --poly solvers/ss_k2/polys/ss128_conj42_even.poly --count 5
```

For `ss-192` through `ss-320`, swap the curve id and `.poly` file and scale `I`, `q`, `lim`, `lpb`, and `mfb` (using `las_gpu` + larger merge/LA infrastructure for `ss-256`/`ss-320`).
