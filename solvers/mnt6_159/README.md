# `mnt6_159` — SexTNFS `K_{3,7} + PURE Phi_8 (Z^4 + 1)` Core for `mnt6-159`

Clean-room MIT algebraic foundation and empirical 6D norm sampler for the unbroken `mnt6-159` pairing target on `ecdlp.live` (`p = 159b`, `n = 158b`, `h = 3`, `k = 6`, `954`-bit `F_{p^6}`).

## Key Upgrade Over `solvers/mnt6_124/`
- **Exact identity:** `p = t^2 - 2t + 2 = 4x^2 + 1`, `|x| = 395,554,295,667,128,312,395,673` (`79b`).
- **Same base cubic field:** `p mod 7 == 5`, so `K_3 = Q[w]/(w^3 + w^2 - 2w - 1)` is irreducible mod `p`.
- **Cleaner `Phi_8` twist (`c = 0`):** `M = +2|x| = 791,108,591,334,256,624,791,346` (`80b`) satisfies **both** `(M | p) = -1` (non-square in `F_{p^3}`) **and** `M^2 + 1 ≡ 0 (mod p)`.
  - `g`-side: `K_g = K_3[Z]/(Z^2 - M)` (`deg 6`).
  - `f`-side: **`K_f = K_3[Z]/(Z^4 + 1)`** (`deg 12`, pure `Phi_8` — replaces `Z^4 - 8Z^2 + 17`, cutting both `Nf` and Schirokauer multiplication cost!).
  - Common automorphism: `C_6 = C_3 × C_2`.

## Verified Results (`python3 solvers/mnt6_159/mnt6_159_algebra.py all`)
- Curve membership, `R * G == O`, Tate pairing bilinearity in `F_{p^6}^*`, Frobenius (`w^p = sigma^1(w)`, `X^p = -X`), `C_6` orbit canonical direction (`6` ideals), and `Z^4 + 1 == 0` ring identity: **PASS**.
- Empirical 6D norm distribution (`2,000` random samples, `a != 0` and coprime `gcd(*a, *b) == 1`):
  - `H = 32` (`box ~2^32.5`, `n=1958`): `Ng` med `267b` (`p10 = 258b`) | `Nf(Z^4 + 1)` med **`65b`** (`p10 = 57b`).
  - `H = 64` (`box ~2^38.5`, `n=1969`): `Ng` med `272b` (`p10 = 265b`) | `Nf(Z^4 + 1)` med **`77b`** (`p10 = 69b`).
  - `H = 96` (`box ~2^42.0`, `n=1963`): `Ng` med `276b` (`p10 = 268b`) | `Nf(Z^4 + 1)` med **`84b`** (`p10 = 76b`).

## `C_6` Linear-Algebra Folding (`ePrint 2026/560` Alignment)
- **Order-6 Frobenius eigenvalue in `F_R`:** `R % 6 == 1` (`6 | (R - 1)`), with `omega_6 = p mod R = -M (mod R)` where `M = 2|x|` is **80-bit** and `M^2 + M + 1 ≡ 0 (mod R)`.
- **Zero-mul 2-bucket `Phi_6` SpMV design:** Every `omega_6^j` (`j = 0..5`) reduces to `c_0 + c_1 * M` with `c_0, c_1 ∈ {-1, 0, +1}`, so `bwc_gfr` (widened from `U128` to `U192`) can accumulate `(acc0, acc1)` using pure add/sub per nonzero and run **one** `80b × 158b` multiply (`acc0 + M * acc1 mod R`) per row (`5–6×` less CSR bandwidth than full `U192` weights).
- **Exact `omega_6`-eigenspace Schirokauer projection:** Applying the `omega_6^1`-eigenspace projection `sum_{j=0}^5 omega_6^{-j} * Pi_6(sm(phi^j(x))_{Z^k})` with `Pi_6(v_0, v_1, v_2) = (v_1 + M * v_2) mod R` in the power basis `{1, w, w^2}` (no trace-0 requirement, since `sigma(1) = 1` contributes `0` to `w, w^2`) vanishes on `Z^0, Z^2` (which transform by `omega_6^4 = M`) and collapses to `6 * Pi_6(sm(x)_{Z^k})` on `K_g` `Z^1` and `K_f` `Z^1, Z^3`, yielding **3 dense SM columns total**.
- **`Z^4 + 1` ideal mapping note:** Drops `mnt6-124`'s ramified prime `17` (leaving only `2`, which is inert in `K_3` and totally ramified as `(2, Z+1)^4`, fixed by `C_6` -> free, plus `7` from `K_3`); `ell % 8 == 1` splits into degree-1 ideals, `ell % 8 == 5` is fixed by `Z -> -Z` (free), and `ell % 8 in (3, 7)` yields degree-2 `Z -> -Z`-swapped pairs (`quad2_swapped`) which are **also provably free on `Z`-linear `(a + bZ)` sieve relations** (`is_free_linear_phi8`: `q_i(Z) | (a_w + b_w Z) mod ell <=> a_w == b_w == 0 mod ell`, so `v_{P_1} == v_{P_2}` cancels identically mod `R`; verified over all `15` `K_3`-split `quad2_swapped` primes `< 500`).
- **Scale & literature note:** `C_6` folding reduces matrix dimension by `6×` (`36×` faster sparse LA, already used in `mnt6-124`; [Al Aswad–Pierrot–Thomé, CRYPTO 2026 / ePrint 2026/560](https://eprint.iacr.org/2026/560) generalizes Galois-compatible Schirokauer maps to `k=6, 12` — companion repo `hal-aswad/tnfs-galois-automorphisms`).

- **Live RTX 5090 (`sm_120`, CUDA 12.8) measurements:**
  - `sieve6d_sq_159.cu`: **`8/8`** exact `ab` parity vs `sieve6d_sq_159_cpu_emu`; **`7.80–8.16 Bpts/s`** (`402.7M` 6D pts in `0.0493s`, `pg=2048, pf=1024, H0=128, H1=48, slices=16384`).
  - `cofac_bench_159_gpu` (GMP TD + P-1 + Brent Rho linked to `sieve6d_sq_159.cu`): `selftest` **PASS** (exact `K_{3,7}+Phi_8` norms & cofac checks); diagnostic sweep across 4× `805.3M` pt runs (`Bg=42k` truncated to `4,096` ideals, `Bf=16k`, `lpb=(30,26)` and `(32,28)`, `max_lp=(4,2)` and `(4,3)`, `q_start=10000`, `8` sqs) produced `q_fail=0`, `smooth_f` up to `26.0%` (`34,065/131,072`), and **`0` full relations** — confirming that `sieve6d_sq_159.cu`'s `4,096`-ideal register-array cap (`Bg ≈ 40k`) is far too small for `Ng/q ≈ 250–272b` (`u ≈ 8.5–9`).
  - `sieve6d_bucket_159.cu` (unlimited-FB 6D Franke-Kleinjung sieve, `cofac_bench_159_gpu --cuda --bucket`, `q_start=10000`, `H0=128, H1=64`, `q_fail=0` across all 9 runs):
    - `Bg=1M, Bf=100k` (`slices=1024`, `268.4M` pts, `lpb=30/26`, `max_lp=4/2`): **`0.58–0.63 Bpts/s`**, `smooth_f=3.6%–10.4%`, `0` rels (`tg=60..80, tf=12..15`).
    - `Bg=2M, Bf=200k` (`slices=2048`, `268.4M` pts, `lpb=32/26`, `max_lp=4/2`, `tg=90, tf=15`): **`0.58 Bpts/s`**, `0` rels.
    - **`Bg=4M, Bf=400k` (`slices=16384`, `8` sqs, `4.295B` pts, `lpb=32/26`, `max_lp=4/3`, `tg=110, tf=25`, `td=524288`):** **`0.64 Bpts/s`**, `cofac=19.4k cands/s` (`29,933` cands, `smooth_f=5.3%`), **`rels=2` (`0.25 rel/sq`, `0.24 rel/s`, `4.14 gpu-s/rel`)** *(same `2` rels at `lpb=34/28, 32/28, 30/26` with `max_lp=5/3`)*.
    - `Bg=8M, Bf=400k` (`slices=16384`, `8` sqs, `4.295B` pts, `lpb=32/26`, `max_lp=4/3`, `tg=120, tf=25`): **`0.38 Bpts/s`**, **`rels=2` (`0.25 rel/sq`, `0.16 rel/s`, `6.16 gpu-s/rel`)**.
    - *Caveat:* Only `2` relations (`±70%` Poisson uncertainty; `q_start=10k` only, `q`-decay unmeasured). At **`0.24 rel/s` (`~1,150 GPU-h` per `1M` raw rels)**, `mnt6-159` currently trails `ss-384` (`las_gpu`, `258.7 rel/s` at `I=14`) by **`>1,000×` in `rel/s`**. Meaningful speedup requires true bucket scatter (replacing the `256`-slice FK loop per ideal), tuned thresholds, and GPU cofactorization.
  - `bwc_phi6_192.cu`: `selftest` **PASS** (`63x(60+3SM)` scalar/warp/batch4 + Wiedemann nullspace mod `R`); **`78.873 eff-Gnz/s`** (`batch4`, `n=262k, deg=24`) — projected `3n` SpMVs (`deg=40`): `~1.6 min` (`250k`), `~6.3 min` (`500k`), `~25.4 min` (`1M`) (synthetic uniform rows; expect ~`1.5×–3×` overhead on skewed post-merge matrices).

## `Mp2d14` + `H=32` 3-Tier Pipeline (`< $400` RTX 5090 Path)
An opt-in `Mp2d14` polynomial pair (`d=14, c=-2`) and `H=32` 3-tier sieve stack is available alongside the original `Phi_8` baseline:
- **Polynomials:** `g_d14(Z) = Z^2 - K_D14` (`K_D14 = (M + 2)/14 = 56507756523875473199382`, `76b`, inert mod `P` and mod `R` — so **both** `sm_g_d14` and `sm_f_d14` use exponent `R^2 - 1`), `f_d14(Z) = (14 Z^2 - 2)^2 + 1 = 196 Z^4 - 56 Z^2 + 5` (`disc = 2^14 * 5 * 7^6`, no `K_3`-split prime ramifies; `0`-linear-root primes are provably free on `Z`-linear `(a + bZ)` relations via `is_free_linear_d14`).
- **Python API / CLI:** `mnt6_159_algebra.py` (`selftest_d14`, `eval_norms_d14`, `sm_g_proj6_d14`, `sm_f_proj6_d14`, `classify_ideal_d14`, `is_free_linear_d14`, `ideal_map_d14`) and `collect_mnt6_159.py --poly mp2d14` (default `phi8`).
- **GPU targets (`make -C solvers/mnt6_159 gpu SM=120` & `make -C solvers/bwc_gfr bwc_phi6_slab_192 SM=120`):**
  - [`sieve6d_h32_159.cu`](sieve6d_h32_159.cu): unified `H=32` 3-tier sieve (`k_lll_smem` FP32 + exact FP64 `k_lll_b32` retry fallback, `k_small_plane_smem [11..4096]` `8 KB u16` hardware `atomicAdd`, `k_small_gauss_l2 [4097..65536]` hardware `atomicAdd` + precomputed `ra_f/rb_f` + hoisted stepping, `k_big_cta` / `k_med_flat` / `k_lg` `-maxrregcount=72`, `k_apply_u16_64k_smem`) plus host `build_sq_V_minkowski()` helper, `--d14|--base`, `--half` (2-slice VRAM mode), `--lll-d64`, `--selftest`.
    - Verified RTX 5090 (`sm_120`, `Mp2d14`, `H=32`, `ov=0`) isolated-kernel timings:
      - `[LLL]` `k_lll_smem (f32+d64)` (`14.62M` ideals): `1,188.6 → 231.0 ms/SQ` (**`5.15×`** vs FP64 `k_lll_b32`; `retried_d64=172, fail=172`, exact `19.22B` hit parity).
      - `[11..4k]` `k_small_plane_smem`: `2,504.3 → 278.4 ms/SQ` (**`8.99×`** vs CAS; zero `u16` wrap).
      - `[4k..16k]` `k_small_gauss_l2`: `715.0 → 300.4 ms/SQ` (**`2.38×`**, `18.4 Bh/s`); `[16k..65k]`: `k_big_cta` = `482.6 ms/SQ` (`gauss_l2` = `483.6 ms`, `1.26×` vs CAS).
      - `(65k..2^28]` `v7` sweep: `big_hi=524288, med_hi=4194304, big_tpb=128, r72` = `1,343.7 ms/SQ` (`25.57 Bpts/s` vs `1,444.7 ms` old defaults).
      - `[apply64k]` `k_apply_u16_64k_smem`: `261.3 ms/SQ` (`73.83 Bh/s`).
      - Combined `[11..2^28]` sum from isolated kernel benchmarks: **`2,897.4 ms/SQ` (`11.86 Bpts/s`, `1.98×` vs CAS `5,733.8 ms/SQ`)**.
    - `build_sq_V_minkowski()` (`K_{3,7}` Minkowski-embedding 6×6 `LLL` special-Q lattice reduction): exact `TD < 2^16` probe gives **`1.10×` Dickman (`1.25×` tail)** at `q ~ 2^29` and **`1.19×` (`1.33×` tail)** at `q ~ 2^24` vs Euclidean `LLL`. A `6D` sphere vs `H=32` cube of equal volume (`2^35`) adds **`1.09×` Dickman** (`1.20×` combined at `q ~ 2^29`).
  - [`cofac128_159.cu`](cofac128_159.cu): `td128` (`516.2–984.1 M/s`), `124b_PRP` (`669.5 M/s`), `rho128` (`124b` semiprime reject `2.72–5.47 M/s`, `125b_35x35x30x25` `3.44 M/s` `99.9%` split, `125b_3x34+23` `5.82 M/s` `100%` split).
  - [`solvers/bwc_gfr/bwc_phi6_slab_192.cu`](../bwc_gfr/bwc_phi6_slab_192.cu): column-slabbed L2-blocked `W=1` `U192` `Phi_6` SpMV (`45.85 Gnz/s` at `n=24M, S=10`; `40.36 Gnz/s` at `n=36M, S=14`, `2.54–2.68×` unblocked). RTX 5090 `W=1/2/4` sweep (`n=16M, avg_deg=40`, `52.3 MB` `x` slab in `96 MB` L2) confirms **`W=1` AOS (`S=7`, `54.57 scalar Gnz/s`) wins** over `W=2` (`43.51`) and `W=4` (`25.50`, `2.14×` slower due to `W×` slab count inflating DRAM `y[r]`/`rp` traffic).
- **End-to-end estimate (`Mp2d14, H=32, (34,33), Bg=2^28`):** Using the corrected exact non-free `C_6` orbit count **`FB_orb(34,33) = 192.8M`** (density `1/6` on both sides) and true prime-`q` **`q_max = 2^29.07`** (with Minkowski `LLL` + `6D` sphere; `2^29.43` Euclidean baseline), the optimized pipeline totals **`4,278 GPU-h`** (`3,814h` sieve + `273h` cofac + `191h` `m=8, n=1` `W=1` LA at empirical `N_m=10%`; `4,473 GPU-h` at `N_m=14.2%`) — **`~$471` at `$0.11/hr`**, **`~$642` at `$0.15/hr`**.

## Status
Algebraic core (`phi8` + `mp2d14`), exact `omega_6^1`-eigenspace SM projections (`pi6_proj`, `sm_g_proj6[_d14]`, `sm_f_proj6[_d14]` — 3 dense SM cols), ideal maps (`classify_ideal_phi8` / `classify_ideal_d14`, `is_free_linear_phi8` / `is_free_linear_d14`), `H=32` 3-tier CUDA sieve (`sieve6d_h32_159.cu`), `cofac128_159.cu`, legacy `sieve6d_sq_159.cu` & `sieve6d_bucket_159.cu`, 6D special-Q collector + `.phi6`/`.sm` exporter (`collect_mnt6_159.py --poly {phi8,mp2d14}`), and `bwc_gfr` `U192` `Phi_6` solvers (`bwc_phi6_192.cu` + column-slabbed `bwc_phi6_slab_192.cu`) are implemented. Next step: wire end-to-end production candidate dump + `cofac128` + `phi6` merge/SGE driver for a full `mnt6-159` run.
