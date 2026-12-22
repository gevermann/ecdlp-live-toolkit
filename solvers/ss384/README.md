# `ss384` — Exact LLL Joux-Lercier Polynomial Selection for `ss-384`

Clean-room MIT, zero-dependency polynomial selector and verifier for the unbroken `ss-384` pairing target on `ecdlp.live` (`384`-bit SHA-512 NUMS prime `p ≡ 3 (mod 4)`, `p + 1 == 4*n`, `768`-bit `F_{p^2} = F_p[t]/(t^2 + 1)`).

## Generated & Verified Polynomial Families (`python3 solvers/ss384/polyselect_ss384.py`)

| Family | Base Ring | `f_0(x)` | `||f_1||_∞` / norm | Symmetry | Tool Compatibility |
|---|---|---|---:|---|---|
| **`Even(4, 2)` Conj** *(recommended)* | `Q[x]` | `3x^4 + 3x^2 + 16` (`5b`) | **`190b` / `189.2b`** (`skew=0.723`, `imag=False`) | **`C_2`: `x -> -x`** (`autom2-neg` / CADO `autom2.2`) | 2D `CADO-NFS` / `cp3_240` ([`ss384_conj42_even.poly`](ss384_conj42_even.poly)) |
| **`autom2.2g` Conj(4, 2)** | `Q[x]` | `4x^4 - 7x^3 - 4x^2 + 7x + 4` | `192b` / `191.8b` (`L2`) | `C_2`: `x -> -1/x` (`autom2.2g`*) | 2D `cp3_240` ([`ss384_conj42_a22g.poly`](ss384_conj42_a22g.poly)) |
| **`StdJL(4, 3)`** *(baseline)* | `Q[x]` | `x^4 + x^2 + 3` (`2b`) | `193b` (deg 3) | None | 2D `CADO-NFS` ([`ss384_stdjl43.poly`](ss384_stdjl43.poly)) |
| **`TowerJL(3, 2)`** | `Q[t]/(t^2+1)[x]` | `x^3 + x + 4` (`3b`) | `128b` | — | 4D tower lattice sieve |
| **`TowerJL(4, 3)`** | `Q[t]/(t^2+1)[x]` | `x^4 - 2` (`2b`) | `96b` | — | 4D tower lattice sieve (`~2^55.6` Dickman toy-model est.) |

Every pair is verified to share an exact common root `m ∈ F_{p^2} \ F_p` (`f_0(m) = f_1(m) = 0`), and `Even(4, 2)` satisfies `Res(g_0, g_1) == 1 * P` (where `f_i(x) = g_i(x^2)`, so `Res(f_0, f_1) = P^2`) and `f_0(±m) = f_1(±m) = 0`.

## Measured Head-to-Head Sieve Yield (`las_cpu --verify`, `q=[8M, 8.2M)`, `I=12`, `sqside=0`, `lim=4M/2M`, `lpb=32/30`, `mfb=96/90`)

| Polynomial | Galois | `sqs` | Pts | Survivors | Verified Rels | Core-s / rel |
|---|---|---:|---:|---:|---:|---:|
| `StdJL(4, 3)` | `none` | `12,553` | `60.42B` | `79,362` | `26` | `24.68` |
| `autom2.2g Conj(4, 2)` | `autom2.2g` | `6,228` | `30.18B` | `876,657` | `341` | `1.02` |
| `Even(4, 2)` (`3x^4 + 6x^2 + 4`) | `autom2-neg` | `6,196` | `30.34B` | `979,636` | `365` | `0.95` |
| **`Even(4, 2)` (`3x^4 + 3x^2 + 16`)** | **`autom2-neg`** | **`6,278`** | **`30.50B`** | **`1,049,674`** | **`475`** | **`0.73`** |

*\*Note: `cp3_240`'s historical `--galois autom2.2g` implements `x -> -1/x` (not upstream CADO-NFS `autom2.2`, which is `x -> -x`, mapped to `--galois autom2-neg` here).*

*Note:* From a `7,145`-quadratic sweep (`a2 <= 8, |a1|, |a0| <= 24`), `3x^4 + 3x^2 + 16` (`alpha0=-0.75, alpha1=-0.84, skew=0.723, sqrt|uv|=189.21b, max_bits(f1)=190b`) beat `StdJL(4,3)` by **`26.2×` survivors/pt**, **`36.2×` verified rels/pt**, and **`33.8×` core-s/rel**, and beat the earlier `3x^4 + 6x^2 + 4` (`12`-bound winner) by **`+29.5%` rels/pt (`475` vs `365`)**. `C_2` also folds the factor base by `2×` (`4×` faster LA). With `sigma(x) = -x` acting as `-1` on `G_N` (`m^p = -m` in `F_{p^2}`), `Even(4, 2)` carries **`3` odd Schirokauer maps** (`1` on `Y` side: `x`; `2` on `c` side: `{x, x^3}`, verified linearly independent mod `N` in [`filter_ss384.py`](filter_ss384.py)).

## Measured `I=12 -> I=15` Scaling (`Even(4, 2)` `3x^4 + 3x^2 + 16`, `las_cpu --verify`, `sqside=0`, `autom2-neg`, 12 threads)

*Side numbering note:* In CADO-NFS / `cp3_240` (`las_common.h` and `ss384_conj42_even.poly`), **`side 0` is the heavy `~218b` (post-`/q`) quadratic `Y` polynomial** (`sqside=0`), and **`side 1` is the light `~110b` degree-4 `c` polynomial (`3x^4 + 3x^2 + 16`)** (inverted relative to `f_0`/`f_1` in `polyselect_ss384.py`).

| `I` | `q` range | `lim0 / lim1` | `lpb0 / lpb1` | `mfb0 / mfb1` | `lambda0 / lambda1` | `sqs` | `rel / sq` | Surv | Verified Rels | Core-s / rel |
|---:|---|---|---|---:|---|---:|---:|---:|---:|---:|
| `12` | `[8M, 8.2M)` | `4M / 2M` | `32 / 30` | `96 / 90` | default (`2.85 / 2.90`) | `6,278` | `0.076` | `1,049,674` | `475` | `0.73` |
| `13` | `[16M, 16.05M)` | `8M / 4M` | `33 / 31` | `99 / 124` | `3.0 / 3.8` | `1,492` | `0.46` | `2,155,606` | `680` | `0.48` |
| **`14`** | **`[32M, 32.01M)`** | **`16M / 8M`** | **`34 / 32`** | **`94 / 108`** | **`2.8 / 3.4`** | **`271`** | **`2.44`** | **`1,203,414`** | **`661`** | **`0.38`** |
| `14` | `[32M, 32.01M)` | `16M / 8M` | `34 / 32` | `102 / 127` | `3.0 / 3.8` | `271` | `2.82` | `3,051,133` | `765` | `0.44` |
| `14` | `[32M, 32.01M)` | `16M / 8M` | `34 / 32` | `102 / 160` | `3.0 / 4.5` | `271` | `2.82` | `3,051,133` | `765` | `0.45` |
| `14` | `[32M, 32.01M)` | `16M / 8M` | `34 / 32` | `127 / 108` | `3.8 / 3.4` | `271` | **`6.78`** | `45,858,766` | **`1,838`** | `1.78` |
| **`15`** | **`[64M, 64.002M)`** | **`32M / 16M`** | **`35 / 33`** | **`94 / 112`** | **`2.8 / 3.4`** | **`54`** | **`11.02`** | **`1,319,484`** | **`595`** | **`0.30`** |
| `15` | `[64M, 64.002M)` | `32M / 16M` | `35 / 33` | `98 / 112` | `2.9 / 3.4` | `54` | `13.74` | `2,060,776` | `742` | **`0.30`** |
| `15` | `[64M, 64.002M)` | `32M / 16M` | `35 / 33` | `102 / 112` | `3.0 / 3.4` | `54` | `14.67` | `3,196,582` | `792` | `0.39` |

*Note on `I=15`:* `mfb0=94, lambda0=2.8` hit **`0.30 core-s/rel`** (`1,117.5M pts/s`, `fill=36%`, `cofac=33%`, `tier1=13%`, `tier2=6%`, `resieve=6%`, `transform=4%`, `scan=1%`) — **`1.27×` faster** than `I=14` (`0.38`) and **`82.3×` faster** than `StdJL(4,3)` at `I=12` (`24.68`). Because `lpb=35/33` increases the factor base and resulting LA matrix size vs `lpb=34/32`, choosing `I=14` vs `I=15` for a full solve should balance sieve savings against LA cost (and duplicate/yield rate across the full `q` range).

*Measured `MULTI_STRIPE_BLKS` sweep in `las_cpu.cpp` (`I=15`, `q=[64M, 64.001M)`, `29` sqs, `8,736.3M` pts, `322` rels, `699,816` surv):* `128`: `fill=50.88s` (`0.37 core-s/rel`) → `256`: `40.40s` (`0.34`) → `512`: `32.17s` (`0.31`) → **`1024`: `28.38–28.93s` (`0.29–0.30 core-s/rel`, `-11%` fill / `1,099–1,112M pts/s`)** → `2048`: `29.42s` (`0.30`) → `4096`: `35.78s` (`0.33`). Default raised `512u -> 1024u`.

*Heavy-side (`side 0 = Y`) `mfb0 / lambda0` Pareto sweep (`I=14`, `q=[32M, 32.002M)`, `58` sqs, `4,811.5M` pts, `lim=16M/8M`, `lpb=34/32`, `mfb1=108, lambda1=3.4`, `--profile`):*

| `mfb0 / lambda0` | Surv | Rels (`rel/sq`) | `cofac` share | `core-s / rel` | `pts/s` |
|---:|---:|---:|---:|---:|---:|
| `88 / 2.6` | `134,001` | `87` (`1.50`) | `9%` | `0.64` | `1,044.4M` |
| **`94 / 2.8`** | **`274,551`** | **`149` (`2.57`)** | **`22%`** | **`0.38`** | **`1,015.3M`** |
| `98 / 2.9` | `439,570` | `161` (`2.78`) | `32%` | `0.42` | `853.7M` |
| `102 / 3.0` | `697,297` | `170` (`2.93`) | `45%` | `0.48` | `707.5M` |
| `106 / 3.1` | `1,027,472` | `172` (`2.97`) | `58%` | `0.61` | `552.4M` |
| `110 / 3.25` | `1,716,502` | `190` (`3.28`) | `69%` | `0.77` | `396.3M` |
| `116 / 3.4` | `3,168,323` | `257` (`4.43`) | `82%` | `0.98` | `229.3M` |

*Takeaway for GPU porting & cofactor tuning:*
- **Optimal CPU point (`mfb0=94, lambda0=2.8`):** On the full `271`-sq window (`1,000.3M pts/s`), **`0.38 core-s/rel`** beats `mfb0=102` (`0.44`) by **`1.16×`** and `StdJL(4,3)` at `I=12` (`24.68`) by **`64.9×`**, with `fill=42%`, `cofac=23%`, `tier1=14%`, `transform=10%`, `tier2=6%`, `resieve=5%`, `scan=1%`.
- **Light `c` side (`side 1`):** Raising `mfb1` from `127 -> 160` (`lambda1` `3.8 -> 4.5`) recovered `0` extra rels (`765` vs `765`, identical `3,051,133` surv; on `q=[32M, 32.0005M)`, `surv` rose from `19,537` at `mfb1=64` → `78,186` at `90` → `101,809` at `100` → `107,920` at `105` → plateaued at `108,032` from `mfb1=110..160`), because `side 1`'s entire norm is only `~110b` at `I=14`.
- **Heavy `Y` side (`side 0`):** Raising `mfb0` from `102 -> 127` (`lambda0` `3.0 -> 3.8`) increased yield **`2.40×`** (`2.82 -> 6.78 rel/sq`) but blew up survivors `15.0×` (`3.05M -> 45.86M`), making CPU cofactorization **`4.0×` slower per rel (`0.44 -> 1.78 core-s/rel`)**. An `mfb0=160, lambda0=4.5` run on the same `271` sqs did not finish after `>50 min` and was canceled. So `u192` (`>127b`) cofactorization on `side 0` remains **untested to completion** and is only worth porting to `las_gpu.cu` alongside faster multi-stage cofactor filtering (and `mfb0=94, lambda0=2.8` wins on CPU throughput today).

## Measured RTX 5090 (`sm_120`, CUDA 12.8) Sieve Benchmarks (`las_gpu` v4, `Even(4, 2)` `3x^4 + 3x^2 + 16`, `sqside=0`, `autom2-neg`)

| `I` | `q` range | `mfb0 / lambda0` | `sqs` | `rel / sq` | Throughput | Rel Rate | `100M / 200M / 300M` rels (`1×` RTX 5090) |
|---:|---|---|---:|---:|---:|---:|---|
| `14` | `[32M, 32.01M)` | `94 / 2.8` | `271` | `2.52` | `7.96 Bpts/s` | `258.7 rel/s` (`0.00387 gpu-s/rel`) | `107.4h / 214.7h / 322.1h` |
| `15` | `[64M, 64.02M)` | `94 / 2.8` | `547` | `11.78` | `9.45 Bpts/s` | `348.8 rel/s` (`0.00287 gpu-s/rel`) | `79.6h / 159.3h / 238.9h` |
| `15` | `[64M, 64.01M)` | `98 / 2.9` | `267` | `14.18` | `8.80 Bpts/s` | `399.1 rel/s` (`0.00251 gpu-s/rel`) | `69.6h / 139.2h / 208.8h` |
| `16` | `[128M, 128.005M)` | `94 / 2.8` | `146` | `50.55` | **`10.48 Bpts/s`** | `440.1 rel/s` (`0.00227 gpu-s/rel`) | `63.1h / 126.2h / 189.4h` |
| **`16`** | **`[128M, 128.005M)`** | **`98 / 2.9`** | **`146`** | **`66.25`** | **`9.18 Bpts/s`** | **`505.6 rel/s` (`0.00198 gpu-s/rel`)** | **`54.9h / 109.9h / 164.8h`** |
| `16` | `[128M, 128.005M)` | `102 / 3.0` | `146` | `75.52` | `6.76 Bpts/s` | `424.2 rel/s` (`0.00236 gpu-s/rel`) | `65.5h / 131.0h / 196.4h` |
| `16` | `[256M, 256.005M)` | `98 / 2.9` | `136` | `57.21` | `9.18 Bpts/s` | `436.9 rel/s` (`0.00229 gpu-s/rel`) | `63.6h / 127.2h / 190.7h` |
| `16` | `[512M, 512.005M)` | `98 / 2.9` | `130` | `48.41` | `9.09 Bpts/s` | `391.4 rel/s` (`0.00256 gpu-s/rel`) | `71.0h / 142.0h / 212.9h` |

- `I=16` (`mfb0=98, lambda0=2.9`) passed `--verify` on `q=[128M, 128.001M)` (`1,496` rels from `24` sqs, `62.33 rel/sq`, `0` overflows).
- `mfb0=98, lambda0=2.9` is also the GPU optimum at `I=16` (`mfb0=102` drops `505.6 -> 424.2 rel/s`).
- Measured `q`-range yield decay at `I=16, mfb0=98`: `66.25 rel/sq` (`q=128M`) → `57.21` (`q=256M`) → `48.41` (`q=512M`).
- *Tradeoff (`I=15` vs `I=16`):* `I=16` (`lpb=36/34`) cuts GPU sieve time by `~21%` vs `I=15` (`lpb=35/33`) at matching `mfb0=98`, but doubles the upper prime-bound space (`2×` larger factor base, raising purge/merge and `U384` LA matrix dimension). Choose `I=15` vs `I=16` after measuring actual active-column count post-filtering (and note `las_gpu` handles `mfb0=98 <= 127b` without needing `u192` GPU cofactorization).

## Measured Relation Sample & `0.502` Special-Q Density (`las_gpu` v4, `autom2-neg`, RTX 5090)

Exact `C_2`-folded `(side, p, min(r, p-r))` ideal-orbit analysis across `60,938` collected relations:

| Config | `q` range | `sqs` | Raw rels | `rel / sq` | Rate | `dups` | Unique `C_2` ideals (`s0 / s1`) | Avg ideals/rel | Singletons |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| `I=14 (34/32)` | `[32M, 32.35M)` | `10,159` | `23,975` | `2.36` | `239.3 rel/s` (`7.90 Bpts/s`) | `35` (`0.15%`) | `220,064` (`150k / 70k`) | `20.60` | `85.5%` |
| **`I=16 (36/34)`** | **`[128M, 128.02M)`** | **`552`** | **`36,963`** | **`66.96`** | **`517.9 rel/s` (`9.52 Bpts/s`)** | **`0` (`0.00%`)** | **`340,325` (`223k / 117k`)** | **`20.53`** | **`89.9%`** |

- **`autom2-neg` special-Q folding (`0.502` sqs/prime):** `[32M, 32.35M)` yielded `10,159` side-0 special-Qs vs `~20,247` primes (`0.502`, NOT `1.0`). Because `I=14` must scan `2×` farther in `q`, **this flips the optimal parameter set from `I=14` to `I=16`**:
  - `I=14 (34/32)`: reaching `R_uniq=100M` (`2-core ~2.6M`) pushes `q_max` to `4,238M` (`132×` span, just below `2^32`, and past `2^32` at `R_uniq=150M` / `7,305M` or with `20%` dups at `100M` / `5,715M`) at **`233.3 GPU-h`** (optimistic, ignoring late-`q` special-Q singletons).
  - **`I=16 (36/34)` (`estimate_ss384.py`):** `R_uniq=200M–300M` (`2-core ~2.2M–8.8M`, `q_max=252M–321M`, `2.0×–2.5×` span) totals **`115.7–191.1 GPU-h`** pre-dup/skew (`114.8–177.0h` sieve + `0.9–14.1h` LA at `bwc_u384 = 44.45 eff-Gnz/s`, `merge_shrink=0.35, merge_deg=80`). Across `dup=10%–30%` and `1.5×–3×` skewed-matrix LA overhead, `estimate_ss384.py` spans **`129.8–303.2 GPU-h`** (`~16–38h` on `8× RTX 5090s`; midpoint `dup=20%, 2×` LA is **`147.4–253.6 GPU-h`**).
- *Caveat:* The 2-core survival curve is Molloy-Reed modeled from the measured top-8-octave hit counts; full-span duplicate rate and post-merge `N_merge` remain to be verified by purging a full `200M+`-relation dataset.

## Usage
```bash
# Sweep Even(4, 2) candidates (--w0 0.6 ranks 3x^4+6x^2+4 first by heuristic eff;
# ss384_conj42_even.poly is 3x^4+3x^2+16, the top measured candidate from a2<=8, |a1|,|a0|<=24):
python3 solvers/ss384/polyselect_ss384.py --max-a2 8 --even-bound 24 --w0 0.6 \
  --export-cado solvers/ss384/ss384_stdjl43.poly \
  --export-autom22g solvers/ss384/ss384_conj42_a22g.poly
./solvers/cp3_240/las_cpu --poly solvers/ss384/ss384_conj42_even.poly --sqside 0 --galois autom2-neg \
  --q0 8000000 --q1 8200000 -I 12 --lim0 4000000 --lim1 2000000 --lpb0 32 --lpb1 30 --mfb0 96 --mfb1 90 --verify
```

*Note:* `solvers/bwc_gfr/gfr_field_n.hpp` provides `U384` / `MontCtx384` and batched `W=4` Wiedemann verified on SS-384's 382-bit `N`, [`solvers/bwc_gfr/bm_hgcd.hpp`](../bwc_gfr/bm_hgcd.hpp) provides an opt-in Karatsuba Half-GCD Berlekamp–Massey (`test_bm_hgcd` verified across singular `C[L]==0` Jordan blocks, impulses, leading zeros, and random sequences; slower than scalar BM up to `L <= 4096` until paired with NTT/FLINT), [`solvers/bwc_gfr/bwc_u384.cu`](../bwc_gfr/bwc_u384.cu) provides the CUDA `U384` signed 2-bucket + dense-SM SpMV kernel and **device-resident** `solve --mat <m> --sm <s> [--out <x>] [--seed <k>]` driver (**measured `44.452 eff-Gnz/s` `batch4` at `n=262k, deg=24` on RTX 5090**; live E2E **`filter_ss384` → `bwc_u384 solve` → [`verify_ss384_dlog.py`](verify_ss384_dlog.py) verified** at `dim=6 (3+3SM)` in `0.001s` and `dim=1024 (1021+3SM, deg=24, nnz=24,576)` in **`0.249s`** mod `N`), [`filter_ss384.py`](filter_ss384.py) and multi-threaded GMP [`filter_ss384.cpp`](filter_ss384.cpp) (uncompressed `.rels` only) perform exact `C_2`-signed folding, iterative singleton purge, unit-weight degree-2 merge, `3` odd Schirokauer maps (`side 0: x; side 1: x, x^3`), and `.mat`/`.sm` export, [`estimate_ss384.py`](estimate_ss384.py) runs the measured-density 2-core estimator, and `solvers/cp3_240/cofac_u192.hpp` extends `las_cpu` cofactorization from `127b` up to `191b`. Full solve requires completing the `I=16` relation collection (`q=[128M, 252M–321M]`), running `filter_ss384` → `bwc_u384 solve` (with NTT/FLINT half-GCD BM for `dim ~ 0.8M–3M`), and executing the individual-log descent feeding `verify_ss384_dlog.py`.
