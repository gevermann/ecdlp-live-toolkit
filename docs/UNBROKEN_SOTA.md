# Unbroken `ecdlp.live` Curves — SOTA Audit & Toolkit Matrix

Snapshot grounded against `ecdlp.live/api/overview` (2026-12-24, `totalVerifiedBreaks: 3924`: **23 broken**, **24 unbroken**).

The 24 unbroken curves split cleanly into **12 stepping-stone curves** (`belowProductionLine: false`, `58`–`96` effective bits) and **12 production-line canaries** (`belowProductionLine: true`, `97`–`261` effective bits).

---

## 1. Stepping-Stone Unbroken Curves (`12` curves, `belowProductionLine: false`)

| Curve | Track | Field / Order | Eff | True SOTA Algorithm | Toolkit Module | Verified Status |
|---|---|---|---:|---|---|---|
| **`mnt6-159`** | Pairing (`k=6`, `954b`) | `p=159b`, `r=158b` | `58` | SexTNFS `Mp2d14` (`K_{3,7}`, `Z^2-K_D14`, `196Z^4-56Z^2+5`, `C_6/Phi_6`, `3` SM) + `H=32` 3-tier GPU sieve (PR #106 `64K u32` smem) + `cofac128` (Brent rho + recp `td128`) + `bwc_phi6_slab_192` | `solvers/mnt6_159/` ([`mnt6_159_cand_ipc.hpp`](../solvers/mnt6_159/mnt6_159_cand_ipc.hpp), [`cofac_ipc_159.cpp`](../solvers/mnt6_159/cofac_ipc_159.cpp), [`merge_mnt6_159.py`](../solvers/mnt6_159/merge_mnt6_159.py), [`pipeline_mnt6_159.py`](../solvers/mnt6_159/pipeline_mnt6_159.py)) | **PASS** — RTX 5090 600W (PR #106): **`27.87 Bp/s`** FULL (`+9.4%`), **`18.84 Bp/s`** HALF (`+31.9%`), `raw_hits=110,017,993` (`13.03 -> 9.92 s`), `cofac128` `1.51–1.56×` eq-walk & `td128` `3.5–6.7×`, `cofac_ipc_159` `~42.4×` combined (`8T` work-steal); `pipeline_mnt6_159.py --selftest` PASS |
| **`ss-384`** | Pairing (`k=2`, `768b`) | `p=384b`, `n=382b` | `60` | 2D `Even(4,2)` Conjugation NFS (`3x^4+3x^2+16`, `C_2`, `3` odd SM) + `las_gpu` v4 + `filter_ss384` (PR #103 `mont768` + flat ingest) + `bwc_u384` (PR #103 `72 MiB` L2 slab + `2^26` Shoup NTT) | `solvers/ss384/` ([`filter_ss384.cpp`](../solvers/ss384/filter_ss384.cpp), [`resume_ss384.sh`](../solvers/ss384/resume_ss384.sh)) | **PASS** — PR #103: `bwc_u384` `slab-3b` **`28.90–29.30 Gnz/s`** (`1.98–2.00×` vs scalar), `bm_hgcd` `poly_mul_raw` **`1.51×`**, `filter_ss384` **`2.05×`** (`29.89 -> 14.61 s`, exact SHA256); ready-to-launch `resume_ss384.sh` (dry-run default) |
| **`curve125`** | Prime | `p=2^125-9`, `n=123b`, `h=4` | `61` | Crandall `2^125-9` **`15+1` WarpSpec** Pollard rho (`4×32b` PTX, `divsteps30`, `93 KiB` SMEM, 2-fold negation + `neg&&nj==j`, `C125_VERSION=3`, opt-in `C125_GUARD`/`C125_V8` + host `6×22b` FP64 backend) | `solvers/prime_mid/` ([`curve125_ws.cu`](../solvers/prime_mid/curve125_ws.cu), [`curve125_dp.hpp`](../solvers/prime_mid/curve125_dp.hpp), [`curve125_replay.cpp`](../solvers/prime_mid/curve125_replay.cpp), [`fp64_modmul.hpp`](../solvers/prime_mid/fp64_modmul.hpp), [`curve125_fleet.py`](../solvers/prime_mid/curve125_fleet.py)) | **PASS** — RTX 5090 verified: PR #89 `39.31–41.84 B raw/s` (`500 W`); **PR #100 (`600 W`): `44.23–44.45 B raw/s` (`62.55–62.86 B equiv/s`, `+3.9–4.4%`)**, `0` spills, `0/65536`, `256/256` replay |
| **`eccp-131`** | Prime | `p=131b`, `n=131b`, `h=1` | `65` | Generic `131b` `5×28b` `15+1` WarpSpec Pollard rho (external `ECCp-131-solver`); in-repo `prime_mid_rho.cu` is CIOS Mont192 prototype | `solvers/prime_mid/` ([`eccp131.txt`](../solvers/prime_mid/params/eccp131.txt)) | **PROTOTYPE IN-REPO** — PR #100 raised `prime_mid_rho.cu` **`3.87 -> 6.57–6.59 Gs/s` (`1.70×`)**; external `ECCp-131-solver` remains `34.21 B/s` (`5.2×` faster) |
| **`ss-512`** | Pairing (`k=2`, `1023b`) | `p=512b`, `n=510b`, `h=4` | `70` | 2D 2-clean `Even(4,2)` Conjugation NFS (`7x^4-9x^2-31`, `sqrt|uv|=253.76b`, `C_2`, `3` odd SM; PR #103 `--allow-even-side1` `-1.34b` option) | `solvers/ss512/` ([`polyselect_ss512.py`](../solvers/ss512/polyselect_ss512.py), [`ss512_even42.poly`](../solvers/ss512/ss512_even42.poly)) | **POLY + SIEVE BENCH ONLY** — Side-0 2-clean, `Res==+-P`, `x^{n^2}==x`, `3`-SM rank-3 mod `n`, `las_gpu` `I=17 --verify` (`1.130 s/rel`, `1.29×` rel/s); no `ss-512` filter/2-core calibration or 512b LA |
| **`ss-512-trapdoor`** | Pairing (`k=2`, `1024b`) | `p=512b`, `n=489b`, `h=11,577,260` | `70` | Hidden-SNFS check + 2D 2-clean `Even(4,2)` Conjugation NFS (`13x^4+17x^2+19`, `sqrt|uv|=254.22b`, `C_2`, `3` odd SM) | `solvers/ss512_trapdoor/` + `solvers/ss512/` ([`ss512_trapdoor_even42.poly`](../solvers/ss512/ss512_trapdoor_even42.poly)) | **POLY + SIEVE BENCH ONLY** — Trapdoor scanner + side-0 2-clean poly + `las_gpu` `I=17 --verify` (`0.960 s/rel`); no `ss-512` filter/2-core calibration or 512b LA |
| **`secp144k1`** | Prime | `p=2^144-1869`, `a=0,b=7`, `n=144b` | `71` | Crandall `2^144-1869` **6-fold GLV** Pollard rho (`phi(x,y)=(beta*x,y)`) | `solvers/prime_mid/` ([`secp144k1.txt`](../solvers/prime_mid/params/secp144k1.txt)) | **PROTOTYPE** — Host `1.14 ms / 100k muls`, `phi(G)==lam*G`, 6-orbit OK; GPU `prime_mid_rho.cu` `5.99 Gs/s` (throughput bench only, no `WarpSpec`) |
| **`mnt4-298`** | Pairing (`k=4`, `1192b`) | `p=x^2+x+1` (`298b`), `r=x^2+1` | `75` | **STNFS** over `K_2=Q[s]/(s^2-17)` (`O_{K_2}=Z[(1+s)/2]` + `d=d_1*d_2`, `g(Z)=d_1*Z^2-s*(x/d)`, `f(Z)=d_2^2 Z^4+s*d_2 Z^2+17`) | `solvers/mnt4_298/` ([`mnt4_298_algebra.py`](../solvers/mnt4_298/mnt4_298_algebra.py)) | **ALGEBRA ONLY** — `R*G==O`, `s*x` QNR in `F_{p^2}`, `f(Z)==0 mod p` across 7 divisors, `Res=(17 d_2^2 p)^2`, `C_4` Frobenius, `O_{K_2}` balanced `(45,22)` box `log10=-9.51` (`1.52×` vs equal-count balanced `Z[s] d=196`); no 4D GPU sieve/cofac/merge/LA |
| **`p160`** | Prime | `p=2^160-2^31-1`, `a=-3`, `n=161b` | `80` | Solinas `2^160-2^31-1` Pollard rho | `solvers/prime_mid/` ([`p160.txt`](../solvers/prime_mid/params/p160.txt)) | **PROTOTYPE** — Host `1.02 ms / 100k muls`, `n*G==O` (161b `n`); GPU `prime_mid_rho.cu` `4.98 Gs/s` (throughput bench only, no `WarpSpec`) |
| **`bn-160`** | Pairing (`k=12`, `1920b`, `G_1`-limited) | `p=160b`, `r=160b`, `a=0,b=3` | `80` | **6-fold GLV** `G_1` Pollard rho (`r-1` has no `r^(1/3)` CC sweet spot) | `solvers/prime_mid/` ([`bn160.txt`](../solvers/prime_mid/params/bn160.txt)) | **PROTOTYPE** — Host `phi(G)==lam*G`, 6-orbit OK; GPU `prime_mid_rho.cu` `3.72 Gs/s` (throughput bench only, no `WarpSpec`) |
| **`bls12-256`** | Pairing (`k=12`, `3070b`) | `p=256b`, `r=172b`, `u=0x77a11f9b687` | `85` (`~58` CC ops) | **Cyclic-Correlation Gaussian-period DLP** (`L=1`, `p/r=1.4908>4/3`, **`d=221,988,125,131,963,224 = 2^57.623`**, `1.34× r^(1/3)`) — PR #98 `18*D=2^61.793`, 11×`<50b` CRT primes (`DP=20`: `296.2 TB` peak, `4.93×` smaller; `DP=24`: `74.1 TB`); fallback `G_1` GLV-6 rho (`2^84.88`) | `solvers/bls12_256/` ([`bls12_256_cc_plan.py`](../solvers/bls12_256/bls12_256_cc_plan.py)) | **PLAN ONLY** — `omega^(d/12)==p mod r`, `11×<50b` Hoeffding-bounded primes (`1045 s`), ops `2^80.14 -> 2^76.88` (`9.58×`, PR #98); no memory-reduced CC implementation |
| **`p192`** | Prime | `p=2^192-2^64-1`, `a=-3`, `n=192b` | `96` | NIST Solinas `2^192-2^64-1` zero-mul-fold Pollard rho | `solvers/prime_mid/` ([`p192.txt`](../solvers/prime_mid/params/p192.txt)) | **PROTOTYPE** — Host `0.89 ms / 100k muls`, `n*G==O`; GPU `prime_mid_rho.cu` `4.52 Gs/s` (throughput bench only, no `WarpSpec`) |

### Notable Algorithmic Findings from This Audit
- **`bls12-256`:** `r - 1 = 2^4 · 3^3 · 9001 · 208111 · 4937791 · 16913489 · 8220868982407^2` gives an exact `L=1` cyclic-correlation subgroup `d = 2^57.623` (`1.34× r^(1/3)`), cutting tile elements **`~2^27×`** vs `G_1` GLV-6 rho (`2^57.62` vs `2^84.84`). `v_2(D) = 3` precludes any `< 2^50` single-`P` power-of-2 NTT prime (`min_lcm = 2^55.72`), so `bls12_256_cc_plan.py` uses mixed-radix / Bluestein 5-smooth CRT (`12×50b = 600b` baseline; updated in PR #98 to `18*D = 2^61.793` with `11×<50b` Hoeffding-bounded primes, cutting `DP=20` peak GCS from `1,459 TB` to **`296.2 TB`**, `DP=24`: `74.1 TB`, and ops from `2^80.14` to **`2^76.88`**).
- **`mnt4-298`:** `x = 2^17 · 3 · 7^2 · 43 · p_120` allows dividing `x` by `d = d_1 · d_2`. Switching from the index-2 subring `Z[s]` to the full maximal order `O_{K_2} = Z[(1+s)/2]` (`2000` samples, equal-element-count `~64^4` aspect-balanced boxes, `B=(34,33)`) improves joint Dickman smoothness from `-9.69` (`Z[s] d=196`, `(64,16)`) to `-9.52` (`O_{K_2} d_1=(196,0)`, `(45,22)`, **`1.49×`**) and `-9.51` (`O_{K_2} d_1=(777,315), d_2=(1,0)`, **`1.52×`** — `d_1` balancing adds `~1.02×` over plain `d_1=196`). (Square `(32,32)` `Z[s]` boxes are skewed `4.12:1` by `|s|=√17`, inflating the uncorrected square-box comparison to `2.56×` vs `Z[s] d=196` / `4.47×` vs `Z[s] d=1`.) Sublattice-reduced `F_{p^2}` initial splitting (`init-split-bench`, Al Aswad–Pierrot / Zhu et al.) cuts target coordinates `297b → 149b` and median `g`-norm `1190b → 894b` (`-296b`).
- **`ss-384`:** `(d_h + 1)`-dim LLL (`d_h = 5, 7, 9`) for `Even(4,2)` individual-log descent was tested in `descend_ss384.py bench-lll` and confirmed **not** to improve `|Res(c, h)|` below `~p^(1/4)` (`385–393b` across `d_h = 3..9`) because `c(x), x·c(x), …` belong to the same lattice; 4D `d_h = 3` (`385–390b`) remains optimal. Robinson (2024) random-vector descent (`rand-desc`) is available as a fallback supplying distinct equal-size (`+0b` median delta at same `k_exp`, `target#2: -1b`, `basis0=False` on `5/8` tested targets) candidates for stubborn composite cofactors.
- **`bn-160`:** Factoring `r - 1 = 2^2 · 3 · 12,132,793 · 164,442,871,007 · 448,873,741,399 · 135,993,458,106,516,349` confirms no smooth divisor near `r^(1/3) = 2^53.3`, so `G_1` GLV-6 rho (`~2^79–2^80`) remains SOTA.

---

## 2. Live RTX 5090 (`sm_120`, `500 W / 600 W`) Benchmarks & Tight Cost/Time Estimates

All rates below were measured live on a **single RTX 5090** (`Vast.ai`, CUDA 12.8, driver `580.178.04`, **South Korea `$0.463/hr` incl. disk**; upper range uses `$0.55/hr` verified rate). Instances `67817828` (`600 W`, `~$0.14`), `67821566` (`~$0.06`), `67828857` (`500 W`, `~$0.02`), `67832347` (`500 W`, `~$0.04`), and `67838493` (`500 W`, `~$0.02`, `hgcd-ntt` + `.phi6/.sm` solve + `u32` real-`lg` + `64/64` escape-log replay) were all destroyed after benchmarking.

### Prime & `G_1` Stepping Stones — Honest SOTA Grading

> **Important correction:** `solvers/prime_mid/prime_mid_rho.cu` (`coop32 W=4`, `3×64b` limbs) is a **benchmark prototype**, **not** SOTA. Against the dedicated `~/git/ECCp-131-solver/` engine (**`34.21 B raw/s`** / **`48.38 B equiv/s`** on a 600 W RTX 5090 using `5×28b` redundant limbs, `15+1` WarpSpec, Pornin 2020 `divsteps` binary XGCD, and `97.5 KiB` SMEM-resident `uint4` prefix buffers), `prime_mid_rho.cu` (`6.59 B/s` post-PR #100; `3.87 B/s` pre-PR #100 baseline) is **`5.2×` slower** on `eccp-131`.

| Curve | Sym | `prime_mid_rho` Prototype | True SOTA Reference / Target (`500–600 W` 5090) | `E[steps]` | SOTA GPU-h | SOTA Est. Cost (`$0.463/hr`) |
|---|---:|---:|---:|---:|---:|---:|
| **`curve125`** | `k=2` | `10.19 Gs/s` *(PR #100)* | **[`curve125_ws.cu`](../solvers/prime_mid/curve125_ws.cu)** **`44.23–44.45 B raw/s`** (`600 W`, PR #100; `41.84` @ `500 W`) | `2^61.37` | **`18,622 – 19,784 h`** | **`$8.6k – $9.2k`** *(`~$6.5k–$6.9k` @ `$0.35/hr` spot)* |
| **`eccp-131`** | `k=2` | `6.59 Gs/s` *(PR #100)* | **[`ECCp-131-solver`](https://github.com/gevermann/ECCp-131-solver)** **`34.21 B/s`** *(measured!)* | `2^64.96` | **`283.9k h`** *(ex-`1.03×`)* / **`291.8k h`** | **`~$131k–$135k`** *(`~$99k–$115k` blended spot)* |
| **`secp144k1`** | `k=6` | `7.23 Gs/s` *(PR #100)* | *`WarpSpec` target `~30–40 B/s` (unbuilt)* | `2^71.08` | `~17M – 23M h` | `~$8M – $11M` |
| **`bn-160`** (`G_1`) | `k=6` | `5.61 Gs/s` *(PR #100)* | *`WarpSpec` target `~20–28 B/s` (unbuilt)* | `2^79.08` | `~6.3B – 8.8B h` | `~$2.9B – $4.1B` |
| **`p160`** | `k=2` | `7.16 Gs/s` *(PR #100)* | *`WarpSpec` target `~25–35 B/s` (unbuilt)* | `2^79.87` | `~8.8B – 12.3B h` | `~$4.1B – $5.7B` |
| **`bls12-256`** (`G_1`) | `k=6` | `~2.23 Gs/s` *(proxy)* | *`WarpSpec` target `~12–18 B/s` (unbuilt); CC `DP=20` `296.2 TB` peak (PR #98)* | `2^84.88` | `~550B – 820B h` | `~$255B – $380B` |
| **`p192`** | `k=2` | `6.44 Gs/s` *(PR #100)* | *`WarpSpec` target `~22–30 B/s` (unbuilt)* | `2^95.87` | `~670T – 913T h` | `~$310T – $423T` |

*(Prime `E[steps] = sqrt(pi · n / (2 · k)) · 1.03` accounts for `r=64` walk + DP tail overhead; `eccp-131` SOTA `283.9k h` is the published `ECCp-131-solver` Track A expected GPU-hours figure without the `1.03×` multiplier, vs `291.8k h` with `1.03×`.)*

### Pairing / NFS Stepping Stones (Live RTX 5090 Kernel Measurements)

| Curve | Live Measured Throughput (`sm_120`) | Total 1× 5090 GPU-h | Est. Cost (`$0.463–$0.55/hr`) | Tight Notes |
|---|---|---:|---:|---|
| **`ss-384`** *(cheapest remaining!)* | `las_gpu` `I=16`: **`9.39 Bpts/s`, `66.15 rel/sq`, `515.9 rel/s`** (`0.00194 s/rel`); `bwc_u384`: `39.28 eff-Gnz/s` *(batch4, prior)* / PR #103 `slab-3b W=1` **`28.90–29.30 Gnz/s`** | **`1,026 – 1,452 h` rem.** *(+`156 h` in Ckpt A)* | **`$475 – $799` rem.** | Sieve: `726–864 h` rem. (`$336–$475`); LA (`33,31`, `N_m=10–14M`): `300–588 h` (`$139–$323`). |
| **`mnt6-159`** *(lowest unbroken eff=58!)* | PR #106 `600 W`: `sieve6d_h32_159` **`27.87 Bp/s`** FULL (`+9.6%` vs `25.42`, `+9.4%` vs `25.46`), **`18.84 Bp/s`** HALF (`+31.9%`); `cofac128` **`9.69M/s`** `125b_3x34+23`, `4.04–7.52B/s` `td128`; `bwc_phi6_slab_192`: `50.86 Gnz/s` | **`~3,902 – 4,080 h`** *(proj. from `4,278–4,473 h` @ `25.42 Bp/s`)* | **`$1,807 – $2,244`** *(`$429–$612` at `$0.11–$0.15/hr` bulk)* | Full pipeline wired: `64K u32` single-pass emitter (`ov=0`) → `cofac_ipc_159` (`8T` work-steal) → `merge_mnt6_159` → `bwc_phi6_slab_192 solve --bm hgcd`. |
| **`mnt4-298`** *(model-calibrated)* | Raw Dickman `10^-9.51` (`O_{K_2}` balanced `(45,22)`, `B=(34,33)`); full 4D GPU sieve unbuilt | **`~34.8M – 1.08B h`** *(simple `g`-side SQ model, `B=38,37` to `34,33`)* | **`~$16.1M – $592M`** | Uncalibrated (`mnt4_298_algebra.py plan`, `C_2` FB, `10 Bp/s` proxy; excludes cofac, 2-core & LA). |
| **`ss-512-trapdoor`** | `las_gpu` `I=17` (`13x^4+17x^2+19`, `37/35, mfb0=127, --verify`): **`57` rels / `132` sqs, `0.43 rel/sq`, `0.960 s/rel`**, `11.57 Bp/s` | **`400k – 800k h`** *(sieve only, `1.5–3.0B` rels)* | **`$185k – $440k`** | Verified on side-0 2-clean poly (`254.22b`); 2-core cliff uncalibrated. |
| **`ss-512`** | `las_gpu` `I=17` (`7x^4-9x^2-31`, `37/35, mfb0=127, --verify`): **`47` rels / `130` sqs, `0.36 rel/sq`, `1.130 s/rel`**, `11.70 Bp/s` | **`471k – 942k h`** *(sieve only, `1.5–3.0B` rels)* | **`$218k – $518k`** | Verified on side-0 2-clean poly (`253.76b`, **`1.29×` rel/s / `22.6%` less wall time** vs prior `7x^4+13x^2+13`); 2-core cliff uncalibrated; `+LA` adds `1.6k–6.2k h` (`0.3%–0.7%` model estimate). |

---

## 3. Production-Line Canaries (`12` curves, `belowProductionLine: true`)

All twelve are cryptographically secure against current public algorithms and hardware; listed here solely for completeness of SOTA classification:

| Curve | Track | Bits | Eff | Best Known Attack Class |
|---|---|---:|---:|---|
| **`rfc6509`** | Pairing (`k=2`, `2048b`) | `1022` | `97` | Conjugation / Tower NFS (`GF(p^2)` 2,048b) |
| **`bn254`** | Pairing (`k=12`, `3044b`) | `254` | `100` | SexTNFS / exTNFS (`GF(p^12)` 3,044b) |
| **`fourq`** | Prime (`GF(p^2)`) | `246` | `122` | 4D GLV-GLS Pollard rho (`~2^122` ops) |
| **`bls12-381`** | Pairing (`k=12`, `4569b`) | `255` | `124` | exTNFS / `G_1` GLV-6 rho (balanced) |
| **`ed25519`** | Prime | `255` | `126` | Pollard rho (`~2^126` ops) |
| **`secp256k1`** | Prime (`a=0, b=7`) | `256` | `128` | 6-fold GLV Pollard rho (`~2^126.7` ops) |
| **`p256`** | Prime (`a=-3`) | `256` | `128` | Pollard rho (`~2^128` ops) |
| **`brainpoolp256r1`** | Prime | `256` | `128` | Pollard rho (`~2^128` ops) |
| **`bls24-509`** | Pairing (`k=24`, `12205b`) | `409` | `185` | exTNFS / `G_1` rho |
| **`p384`** | Prime (`a=-3`) | `384` | `192` | Pollard rho (`~2^192` ops) |
| **`ed448`** | Prime | `448` | `223` | Pollard rho (`~2^223` ops) |
| **`p521`** | Prime (`a=-3`) | `521` | `261` | Pollard rho (`~2^261` ops) |
