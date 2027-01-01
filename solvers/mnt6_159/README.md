# `mnt6_159` — SexTNFS `Mp2d14` & `Phi_8` Pipeline for `mnt6-159`

`mnt6-159` is the easiest remaining unbroken pairing-friendly curve on [ecdlp.live](https://ecdlp.live) (`58` effective security bits, 954-bit target field $\mathbb{F}_{p^6}$). Unlike `mnt6-124`, nobody has yet published a precomputed factor-base table for it. This directory provides the full end-to-end **Sextic Tower Number Field Sieve (SexTNFS)** pipeline — algebraic parameter selection, 6-dimensional GPU lattice sieving, 128-bit GPU/CPU cofactorization, and $C_6$ orbit merging feeding [`solvers/bwc_gfr/`](../bwc_gfr/README.md) — ready for a full campaign.

> **Jargon Guide (First-Use Definitions):** **SexTNFS** (*Sextic Tower Number Field Sieve*, using a cubic base field $K_3$ and quadratic/quartic extensions); **6D Lattice Sieve** (searching 6-integer tuples $(a_0,a_1,a_2,b_0,b_1,b_2)$ over $K_3$); **Special-Q** (sublattice anchored at a prime ideal $q$); **LLL / Minkowski LLL** (*Lenstra–Lenstra–Lovász* lattice basis reduction in Euclidean vs canonical algebraic embedding); **Cofactorization (`cofac128` / `td128` / `rho128`)** (splitting remaining un-sieved composites via trial division and Brent's Pollard rho); **$C_6 / \Phi_6$ folding** (using order-6 Galois symmetry to shrink the matrix by $6\times$); **SMs** (*Schirokauer Maps*, 3 dense columns eliminating obstruction characters); **AOS** (*Array of Structures*, interleaved memory layout); **SMEM** (*GPU Shared Memory*); **FB** (*Factor Base*); and **CAS** (*Compare-And-Swap* atomic operation).

---

## Algebraic Towers (`phi8` & `mp2d14`)

- **Base cubic field:** $K_3 = \mathbb{Q}[w]/(w^3 + w^2 - 2w - 1)$ ($p \bmod 7 = 5$, class number 1, $\operatorname{Gal} = C_3$).
- **Default `phi8` tower:** $g(Z) = Z^2 - M$ ($M = 2|x|$ is 80-bit), $f(Z) = Z^4 + 1$ (pure $\Phi_8$, `C_6 = C_3 × C_2`).
- **Optimized `mp2d14` tower (`--poly mp2d14`):** $g_{d14}(Z) = Z^2 - K_{D14}$ ($76\text{b}$, inert mod $P$ and $R$), $f_{d14}(Z) = 196 Z^4 - 56 Z^2 + 5$ ($\operatorname{disc} = 2^{14}\cdot 5\cdot 7^6$; both `sm_g_d14` and `sm_f_d14` use exponent $R^2 - 1$).
- **3 dense $\omega_6^1$-eigenspace SM columns** (`Pi_6` projection) verified homomorphic across `phi8` and `mp2d14`.

---

## Verification & Live GPU Benchmarks

- **Host-verified (`make -C solvers/mnt6_159 test`, `mnt6_159_algebra.py all`, `collect_mnt6_159.py selftest`, `pipeline_mnt6_159.py --selftest`):**
  - Verifies curve membership, $R\cdot G = O$, Tate pairing bilinearity, $C_6$ orbit folding, `Z^4+1` & `Mp2d14` ideal maps ($2 \le \ell < 250$), `cofac_ipc_159` work-stealing cofactorization (incl. $q_\ell^2, q_\ell^3 \mid N_g$), `merge_mnt6_159.py` ($8.23\times$ root-cached `fold_relation_phi6`), and cross-language `.phi6` + `.sm` nullspace export into `solvers/bwc_gfr/test_bwc_gfr --verify-phi6`.
- **`nvcc`-CI-compiled:** `sieve6d_sq_159.cu`, `sieve6d_bucket_159.cu`, `sieve6d_h32_159.cu`, and `cofac128_159.cu` compiled on `sm_89` and `sm_120`.
- **Live GPU-benchmarked (RTX 5090 `sm_120`, 600 W, `Mp2d14`, `H=32` 3-tier sieve):**
  - `sieve6d_h32_159`: **`27.87 Bp/s`** FULL (`+9.4%`), **`18.84 Bp/s`** HALF (`+31.9%`), `64K u32` single-pass SMEM emitter (`ov=0`, `9.92 s` for `110M` raw hits).
  - `cofac128_159`: **`9.69M/s`** `125b_3x34+23`, `4.04–7.52 B/s` `td128`.
  - `bwc_phi6_slab_192`: `50.86–54.57 Gnz/s` (`W=1` AOS).
  - **Projected 1× RTX 5090 campaign (`Mp2d14, H=32, (34,33), Bg=2^28`):** **`~3,902 – 4,080 GPU-h`** (`~$1,807–$2,244` @ `$0.463–$0.55/hr` OD, or `~$429–$612` @ `$0.11–$0.15/hr` bulk).

---

## Build & Run

```bash
make -C solvers/mnt6_159 all test
python3 solvers/mnt6_159/mnt6_159_algebra.py all
python3 solvers/mnt6_159/collect_mnt6_159.py selftest
python3 solvers/mnt6_159/pipeline_mnt6_159.py --selftest
make -C solvers/mnt6_159 gpu SM=120
```
