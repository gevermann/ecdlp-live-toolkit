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

*Note:* From a `7,145`-quadratic sweep (`a2 <= 8, |a1|, |a0| <= 24`), `3x^4 + 3x^2 + 16` (`alpha0=-0.75, alpha1=-0.84, skew=0.723, sqrt|uv|=189.21b, max_bits(f1)=190b`) beat `StdJL(4,3)` by **`26.2×` survivors/pt**, **`36.2×` verified rels/pt**, and **`33.8×` core-s/rel**, and beat the earlier `3x^4 + 6x^2 + 4` (`12`-bound winner) by **`+29.5%` rels/pt (`475` vs `365`)**. `C_2` also folds the factor base by `2×` (`4×` faster LA). With `imag=False` (`unit_rank_g=1`), `Even(4, 2)` carries `2` odd Schirokauer maps (`1` on each side).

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

*Note:* `solvers/bwc_gfr/gfr_field_n.hpp` provides `U384` / `MontCtx384` and batched `W=4` Wiedemann verified on SS-384's 382-bit `N`, and `solvers/cp3_240/cofac_u192.hpp` extends `las_cpu` cofactorization from `127b` up to `191b` (reusing `pm1_stage12`, `pp1_stage12`, and Suyama ECM). Full solve remains a multi-node CPU or GPU cluster campaign (porting `u192` cofactor + `j`-slabbing to `las_gpu.cu`, or building a 4D `TowerJL(4, 3)` siever).
