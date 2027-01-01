# `ss384` — `Even(4,2)` Conjugation NFS Pipeline for `ss-384`

`ss-384` is a supersingular pairing-friendly curve on [ecdlp.live](https://ecdlp.live) (`60` effective security bits, 384-bit prime $p$, 768-bit target field $\mathbb{F}_{p^2}$). **First Blood & AT #1 (`2027-01-01`):** broken by **`hellkama_eu`** ([proof #4383](https://ecdlp.live/proof/4383), round `35319412`, `solveMs = 67,117,514` = **`18h 38m 38s`**, `computeMs = 667,338` = **`11m 07s`**, Palindromic $C_2$ Conjugation NFS placeholder at [hellkama.eu/ss-384](https://hellkama.eu/ss-384)). This directory provides the open-source end-to-end **Conjugation Number Field Sieve (NFS)** pipeline: polynomial selection, relation filtering with $C_2$ symmetry and Schirokauer maps, an empirical 2-core percolation estimator, a `Checkpoint A` (`227.2M` unique relations) resume script, and a GPU Block Wiedemann linear algebra bridge.

> **Jargon Guide (First-Use Definitions):** **NFS / `Even(4,2)` Conj** (*Number Field Sieve* with even degree-4/degree-2 polynomials symmetric under $x \mapsto -x$); **$C_2$ folding** (merging $\pm x$ pairs to cut the factor base by $2\times$); **SMs** (*Schirokauer Maps*, 3 odd columns handling obstruction characters); **LPB / Sub-LPB** (*Large Prime Bound* filtering cutoff); **Markowitz merge** (greedy sparse-matrix row compression); **2-core percolation cliff** (sudden threshold where enough equations exist to survive singleton pruning); **3LP** (*Three-Large-Prime* cofactoring); **BWC** (*Block Wiedemann Coppersmith* sparse linear algebra); and **LLL** (*Lenstra–Lenstra–Lovász* lattice basis reduction).

---

## Polynomial Selection & Empirical 2-Core Cliff

- **Recommended polynomial (`ss384_conj42_even.poly`):** $f_0(x) = 3x^4 + 3x^2 + 16$ (`5b`), $\|f_1\|_\infty = 190\text{b}$, $C_2: x \mapsto -x$ (`autom2-neg`), $3$ odd SMs (`side 0: x; side 1: x, x^3`). Note `d0 % 8 == 1`, so $p = 2$ splits into conjugate ideals `(0, 2, 0)` in $\mathcal{O}_{K_0}$ (handled identically across `filter_ss384.{py,cpp}`, `descend_ss384.py`, and `Even42SmCtx`).
- **Checkpoint A (`227.2M` unique / `253.4M` raw relations, `q = [128M, 285M)`):** Published at [`gevermann/ss384-i16-checkpoint-a`](https://huggingface.co/datasets/gevermann/ss384-i16-checkpoint-a) (`~18 GB` gzipped).
- **Empirical Joint-Tuple 2-Core Cliff (`estimate_ss384.py`):** Because fixed `mfb0=98, mfb1=112` bounds anti-correlate large primes, naive Poisson 2-core estimates fail. Exact empirical joint-tuple simulation shows a sharp **first-order transition at `R_uniq ~ 1.02B–1.10B`** (`0%` survival below `1.0B`, jumping to `14%–30%` above). Sub-LPB `(33,31)` filtering shrinks the 2-core `2×–3×` (`32.6M–48.7M` columns right above the cliff).

---

## Verification & Live GPU Benchmarks

- **Host-verified (`make -C solvers/ss384 test` & `python3 solvers/ss384/descend_ss384.py selftest`):**
  - Runs `filter_ss384` (C++20/GMP + Python) -> `solve_mat_gfr` -> `verify_ss384_dlog.py` -> `descend_ss384.py == 0 mod N` E2E, plus byte-identical `polyselect_ss384.py --export-cado` diff against `ss384_stdjl43.poly` and `test_audit_regressions.py` (`(0,2,0)` splitting + `square_trim_2core`).
- **Live GPU-benchmarked (RTX 5090 `sm_120`, CUDA 12.8):**
  - `las_gpu` `I=16` (`mfb0=98, lambda0=2.9`): **`505.6 rel/s`** (`9.18 Bpts/s`, `66.25 rel/sq` at `q=128M`, decaying to `57.21` at `q=256M` and `48.41` at `q=512M`; earlier probe measured `9.39 Bpts/s`, `66.15 rel/sq`, `515.9 rel/s`).
  - `bwc_u384` (`slab-3b W=1`): **`28.90–29.30 Gnz/s`**.
  - **Remaining 1× RTX 5090 estimate:** **`1,026–1,452 GPU-h`** (`$475–$799` @ `$0.463–$0.55/hr`: `726–864 h` sieve + `300–588 h` LA).

---

## Build & Run

```bash
make -C solvers/ss384 test
python3 solvers/ss384/descend_ss384.py selftest
bash solvers/ss384/resume_ss384.sh         # dry-run by default; resumes Checkpoint A -> filter -> bwc_u384
```
