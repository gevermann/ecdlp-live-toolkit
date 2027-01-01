# Unbroken `ecdlp.live` Curves — `2027-01-01` SOTA Audit & Toolkit Matrix

In plain English, an **unbroken** curve on [ecdlp.live](https://ecdlp.live) is one where nobody has yet submitted a verified solution for a daily puzzle. Out of `47` total curves on `ecdlp.live` as of **`2027-01-01`** (`round 35319412`, `4,369` total verified breaks), **`23` are broken** (including `eccp-109`, broken on `2027-01-01` in `50m 09s` by `jeff_gunnar` via [proof #4367](https://ecdlp.live/proof/4367)) and **`24` remain unbroken**: **12 stepping-stone curves** (`belowProductionLine: false`, `58`–`96` effective security bits) and **12 production-line canaries** (`belowProductionLine: true`, `97`–`261` effective bits, matching real-world cryptography).

> **Scope Exclusion:** Per project scope, **`eccp-131`** is explicitly excluded from SOTA upgrade requirements (`solvers/prime_mid/params/eccp131.txt` is preserved solely for completeness).

> **Jargon Guide (First-Use Definitions):** **SOTA** (*State of the Art*, fastest known public algorithm/implementation); **HF** (*Hugging Face*, dataset host); **Pollard's rho** (memory-light random-walk collision search); **DP** (*Distinguished Point*, walk checkpoint); **GLV** (*Gallant–Lambert–Vanstone*, 6-fold curve symmetry); **WarpSpec** (`15+1` GPU warp specialization); **PTX** (*Parallel Thread Execution*, NVIDIA GPU assembly); **SMEM** (*GPU Shared Memory*); **Pornin `divsteps`** (constant-time binary extended-GCD modular inverse); **Crandall / Solinas primes** (primes near powers of 2 allowing fast shift-add reduction); **SNFS / STNFS / SexTNFS** (*Special / Special Tower / Sextic Tower Number Field Sieve*); **LLL** (*Lenstra–Lenstra–Lovász* lattice reduction); **BWC / SpMV** (*Block Wiedemann Coppersmith / Sparse Matrix-Vector* linear algebra); **SM** (*Schirokauer Map*, obstruction column in NFS); **CRT / NTT** (*Chinese Remainder Theorem / Number-Theoretic Transform*); **GCS** (*Golomb-Coded Sets* compression); and **QNR** (*Quadratic Non-Residue*).

---

## 1. Stepping-Stone Unbroken Curves (`12` curves, `belowProductionLine: false`)

| Curve | Track | Field / Order | Eff | True SOTA Algorithm | Toolkit Module | Evidence Status (`2027-01-01`) |
|---|---|---|---:|---|---|---|
| **`mnt6-159`** | Pairing (`k=6`, `954b`) | `p=159b`, `r=158b` | `58` | SexTNFS `Mp2d14` (`K_{3,7}`, `Z^2-K_D14`, `196Z^4-56Z^2+5`, `C_6/Phi_6`, `3` SM) + `H=32` 3-tier GPU sieve + `cofac128` + `bwc_phi6_slab_192` | [`solvers/mnt6_159/`](../solvers/mnt6_159/README.md) | **Host-verified + Live GPU-benchmarked** — RTX 5090 600W (`H=32` 3-tier sieve): **`27.87 Bp/s`** FULL, **`18.84 Bp/s`** HALF, `cofac128` `4.04–7.52 B/s` `td128`; `make -C solvers/mnt6_159 test` + `pipeline_mnt6_159.py --selftest` host-verified. |
| **`ss-384`** | Pairing (`k=2`, `768b`) | `p=384b`, `n=382b` | `60` | 2D `Even(4,2)` Conjugation NFS (`3x^4+3x^2+16`, `C_2`, `3` odd SM) + `las_gpu` v4 + `filter_ss384` + `bwc_u384` | [`solvers/ss384/`](../solvers/ss384/README.md) | **Host-verified + Live GPU-benchmarked** — RTX 5090: `bwc_u384` **`28.90–29.30 Gnz/s`**, `las_gpu` `I=16` **`505.6 rel/s`**; `make -C solvers/ss384 test` host-verified; Checkpoint A (`227.2M` uniq) on HF. |
| **`curve125`** | Prime | `p=2^125-9`, `n=123b`, `h=4` | `61` | Crandall `2^125-9` `15+1` WarpSpec rho (`4×32b` PTX, `divsteps30`, `93 KiB` SMEM, `neg&&nj==j`) | [`solvers/prime_mid/`](../solvers/prime_mid/README.md) | **Host-verified + Live GPU-benchmarked** — `curve125_ws.cu` RTX 5090 `600 W`: **`44.23–44.45 B raw/s`** (`62.55–62.86 B equiv/s`); `prime_mid_rho.cu` `15+1` WarpSpec **`nvcc`-CI-compiled**; `make -C solvers/prime_mid test` host-verified. |
| **`eccp-131`** *(EXCLUDED)* | Prime | `p=131b`, `n=131b`, `h=1` | `65` | Generic `131b` `5×28b` `15+1` WarpSpec Pollard rho | `solvers/prime_mid/params/eccp131.txt` | **Excluded from SOTA upgrade scope** per project requirement (`params/eccp131.txt` preserved for completeness only). |
| **`ss-512`** | Pairing (`k=2`, `1023b`) | `p=512b`, `n=510b`, `h=4` | `70` | 2D 2-clean `Even(4,2)` Conjugation NFS (`7x^4-9x^2-31`, `sqrt|uv|=253.76b`, `C_2`, `3` odd SM) | [`solvers/ss512/`](../solvers/ss512/README.md) | **Poly + Live GPU Sieve Probe Only** — `polyselect_ss512.py --selftest` host-verified; `las_gpu` `I=17` **`0.36 rel/sq` (`1.130 s/rel`)** live GPU-benchmarked; no filter/2-core calibration or 512b LA. |
| **`ss-512-trapdoor`** | Pairing (`k=2`, `1024b`) | `p=512b`, `n=489b`, `h=11,577,260` | `70` | Hidden-SNFS check + 2D 2-clean `Even(4,2)` Conjugation NFS (`13x^4+17x^2+19`) | [`solvers/ss512_trapdoor/`](../solvers/ss512_trapdoor/README.md) | **Host-verified + Live GPU Sieve Probe Only** — `unittest` (`6/6`) host-verified; `las_gpu` `I=17` **`0.43 rel/sq` (`0.960 s/rel`)** live GPU-benchmarked. |
| **`secp144k1`** | Prime | `p=2^144-1869`, `a=0,b=7`, `n=144b` | `71` | `5×32b` Crandall `2^144-1869` + Pornin `divsteps` + **6-fold GLV** `15+1` WarpSpec rho | [`solvers/prime_mid/`](../solvers/prime_mid/README.md) | **Host-verified + `nvcc`-CI-compiled** — `prime_mid_field.hpp` / `prime_mid_glv.hpp` + `prime_mid_host` + `verify_field_ptx.py` host-verified; `prime_mid_rho.cu` `15+1` WarpSpec **`nvcc`-CI-compiled** (live RTX 5090 benchmark pending; prior 3×64b `coop32` prototype was `7.23 Gs/s`). |
| **`mnt4-298`** | Pairing (`k=4`, `1192b`) | `p=x^2+x+1` (`298b`), `r=x^2+1` | `75` | **STNFS** over maximal order `O_{K_2}=Z[(1+s)/2]` (`s^2=17`, `d=d_1 d_2`) | [`solvers/mnt4_298/`](../solvers/mnt4_298/README.md) | **Algebra Host-Verified Only** — `mnt4_298_algebra.py selftest` passes; `O_{K_2}` balanced `(45,22)` box `1.52×` Dickman improvement vs `Z[s] d=196`; no 4D GPU sieve/cofac/LA built. |
| **`p160`** | Prime | `p=2^160-2^31-1`, `a=-3`, `n=161b` | `80` | `5×32b` Solinas `2^160-2^31-1` + Pornin `divsteps` `15+1` WarpSpec rho | [`solvers/prime_mid/`](../solvers/prime_mid/README.md) | **Host-verified + `nvcc`-CI-compiled** — `prime_mid_field.hpp` + `prime_mid_host` + `verify_field_ptx.py` host-verified; `prime_mid_rho.cu` `15+1` WarpSpec **`nvcc`-CI-compiled** (live GPU benchmark pending; prior `coop32` was `7.16 Gs/s`). |
| **`bn-160`** | Pairing (`k=12`, `1920b`, `G_1`-limited) | `p=160b`, `r=160b`, `a=0,b=3` | `80` | `5×32b` Mont-160 + Pornin `divsteps` + **6-fold GLV** `15+1` WarpSpec `G_1` rho | [`solvers/prime_mid/`](../solvers/prime_mid/README.md) | **Host-verified + `nvcc`-CI-compiled** — `prime_mid_field.hpp` / `prime_mid_glv.hpp` + `prime_mid_host` host-verified; `prime_mid_rho.cu` `15+1` WarpSpec **`nvcc`-CI-compiled** (live GPU benchmark pending; prior `coop32` was `5.61 Gs/s`). |
| **`bls12-256`** | Pairing (`k=12`, `3070b`) | `p=256b`, `r=172b`, `u=0x77a11f9b687` | `85` (`~58` CC ops) | **Cyclic-Correlation** (`L=1`, `d=2^57.623`, `18*D=2^61.793`, `11×<50b` Hoeffding CRT, `DP=20`: `296.2 TB` peak, `DP=24`: `74.1 TB`); fallback `G_1` GLV-6 rho (`2^84.84` ex-tail, `2^84.88` with `1.03×` tail) | [`solvers/bls12_256/`](../solvers/bls12_256/README.md) | **Planner Host-Verified Only** — `bls12_256_cc_plan.py selftest` passes; memory-bound without a new storage-reduction breakthrough. |
| **`p192`** | Prime | `p=2^192-2^64-1`, `a=-3`, `n=192b` | `96` | `6×32b` NIST Solinas `2^192-2^64-1` + Pornin `divsteps` `15+1` WarpSpec rho | [`solvers/prime_mid/`](../solvers/prime_mid/README.md) | **Host-verified + `nvcc`-CI-compiled** — `prime_mid_field.hpp` + `prime_mid_host` + `verify_field_ptx.py` host-verified; `prime_mid_rho.cu` `15+1` WarpSpec **`nvcc`-CI-compiled** (live GPU benchmark pending; prior `coop32` was `6.44 Gs/s`). |

---

## 2. Live RTX 5090 (`sm_120`) Benchmarks & Cost/Time Estimates

All rates below were measured live on a single rented **RTX 5090** (`Vast.ai`, CUDA 12.8, `$0.463–$0.55/hr` on-demand). Unmeasured WarpSpec kernels (`secp144k1`, `p160`, `bn-160`, `p192`) are explicitly separated from live RTX 5090 measurements below. Cost ranges use exact arithmetic: `low_h = E[steps] / (rate_hi * 3600)`, `high_h = E[steps] / (rate_lo * 3600)`, and `cost = [low_h * $0.463, high_h * $0.55]`.

### Prime & `G_1` Stepping Stones (Excluding `eccp-131`)

| Curve | Sym | Prior `coop32` (`3×64b`, Measured) | Current `15+1` WarpSpec Kernel Status | `E[steps]` | 1× 5090 GPU-h | Est. Cost (`$0.463–$0.55/hr`) |
|---|---:|---:|---|---:|---:|---:|
| **`curve125`** | `k=2` | `10.19 Gs/s` | **[`curve125_ws.cu`](../solvers/prime_mid/curve125_ws.cu) `44.23–44.45 B raw/s`** (`600 W` **live GPU-benchmarked**) | `2^61.37` | `18,622 – 18,715 h` | **`$8,622 – $10,293`** *(`~$6.5k` @ `$0.35/hr` spot)* |
| **`secp144k1`** | `k=6` | `7.23 Gs/s` | `prime_mid_rho.cu` `5×32b` Crandall + `divsteps` + GLV-6 WarpSpec (**`nvcc`-CI-compiled**, live GPU bench pending) | `2^71.08` | `17.3M – 23.1M h` | `~$8.0M – $12.7M` *(at `30–40 B/s` target)* |
| **`bn-160`** (`G_1`) | `k=6` | `5.61 Gs/s` | `prime_mid_rho.cu` `5×32b` Mont-160 + `divsteps` + GLV-6 WarpSpec (**`nvcc`-CI-compiled**, live GPU bench pending) | `2^79.08` | `6.34B – 8.87B h` | `~$2.93B – $4.88B` *(at `20–28 B/s` target)* |
| **`p160`** | `k=2` | `7.16 Gs/s` | `prime_mid_rho.cu` `5×32b` Solinas-160 + `divsteps` WarpSpec (**`nvcc`-CI-compiled**, live GPU bench pending) | `2^79.87` | `8.77B – 12.28B h` | `~$4.06B – $6.75B` *(at `25–35 B/s` target)* |
| **`bls12-256`** (`G_1`) | `k=6` | `~2.23 Gs/s` *(proxy)* | Unbuilt `G_1` rho; CC `DP=20` `296.2 TB` peak (`bls12_256_cc_plan.py`) | `2^84.84` *(ex-tail)* | `4.31T h` | `~$2.00T – $2.37T` *(`$2.05T–$2.44T` w/ `1.03×` tail `2^84.88`; `$159B–$353B` @ `15–28 B/s` target)* |
| **`p192`** | `k=2` | `6.44 Gs/s` | `prime_mid_rho.cu` `6×32b` Solinas-192 + `divsteps` WarpSpec (**`nvcc`-CI-compiled**, live GPU bench pending) | `2^95.87` | `670T – 914T h` | `~$310T – $503T` *(at `22–30 B/s` target)* |

### Pairing / NFS Stepping Stones (Live RTX 5090 Kernel Measurements)

| Curve | Live Measured Throughput (`sm_120`) | Total 1× 5090 GPU-h | Est. Cost (`$0.463–$0.55/hr`) | Notes |
|---|---|---:|---:|---|
| **`ss-384`** *(cheapest remaining!)* | `las_gpu` `I=16` (`q=128M`): **`9.18 Bpts/s`, `66.25 rel/sq`, `505.6 rel/s`** *(earlier probe: `9.39 Bpts/s`, `66.15 rel/sq`)*; `bwc_u384` `slab-3b`: **`28.90–29.30 Gnz/s`** | **`1,026 – 1,452 h` rem.** *(+`156 h` in Ckpt A)* | **`$475 – $799` rem.** | Sieve `726–864 h` (`$336–$475`) + LA `300–588 h` (`$139–$323`); empirical cliff `~1.02B` uniq. |
| **`mnt6-159`** *(lowest unbroken eff=58!)* | `sieve6d_h32_159`: **`27.87 Bp/s`** FULL, **`18.84 Bp/s`** HALF; `cofac128` `4.04–7.52 B/s` `td128`; `bwc_phi6_slab_192`: `50.86–54.57 Gnz/s` | **`~3,902 – 4,080 h`** | **`$1,807 – $2,244`** *(`$429–$612` @ `$0.11–$0.15/hr` bulk)* | Full pipeline wired: `64K u32` SMEM emitter → `cofac_ipc_159` → `merge_mnt6_159` → `bwc_phi6_slab_192`. |
| **`mnt4-298`** *(model-calibrated)* | Raw Dickman `10^-9.51` (`O_{K_2}` balanced `(45,22)`, `B=(34,33)`); 4D GPU sieve unbuilt | **`~34.8M – 1.08B h`** *(model)* | **`~$16.1M – $594M`** | Uncalibrated (`mnt4_298_algebra.py plan`, `10 Bp/s` proxy). |
| **`ss-512-trapdoor`** | `las_gpu` `I=17` (`13x^4+17x^2+19`, `--verify`): **`0.43 rel/sq`, `0.960 s/rel`**, `11.57 Bp/s` | **`400k – 800k h`** *(sieve only)* | **`$185k – $440k`** | 2-core cliff uncalibrated. |
| **`ss-512`** | `las_gpu` `I=17` (`7x^4-9x^2-31`, `--verify`): **`0.36 rel/sq`, `1.130 s/rel`**, `11.70 Bp/s` | **`471k – 942k h`** *(sieve only)* | **`$218k – $518k`** | 2-core cliff uncalibrated. |

---

## 3. Production-Line Canaries (`12` curves, `belowProductionLine: true`)

All twelve are cryptographically strong against all known public algorithms and hardware (`solver_dir: null` in [curves.json](curves.json)):

| Curve | Track | Bits | Eff | Best Known Attack Class |
|---|---|---:|---:|---|
| **`rfc6509`** | Pairing (`k=2`, `2048b`) | `1022` | `97` | Conjugation / Tower NFS (`GF(p^2)` 2,048b) |
| **`bn254`** | Pairing (`k=12`, `3044b`) | `254` | `100` | SexTNFS / exTNFS (`GF(p^12)` 3,044b) |
| **`fourq`** | Prime (`GF(p^2)`) | `246` | `122` | 4D GLV-GLS Pollard rho (`~2^122` ops) |
| **`bls12-381`** | Pairing (`k=12`, `4569b`) | `255` | `124` | exTNFS / `G_1` GLV-6 rho |
| **`ed25519`** | Prime | `255` | `126` | Pollard rho (`~2^126` ops) |
| **`secp256k1`** | Prime (`a=0, b=7`) | `256` | `128` | 6-fold GLV Pollard rho (`~2^126.7` ops) |
| **`p256`** | Prime (`a=-3`) | `256` | `128` | Pollard rho (`~2^128` ops) |
| **`brainpoolp256r1`** | Prime | `256` | `128` | Pollard rho (`~2^128` ops) |
| **`bls24-509`** | Pairing (`k=24`, `12205b`) | `409` | `185` | exTNFS / `G_1` rho |
| **`p384`** | Prime (`a=-3`) | `384` | `192` | Pollard rho (`~2^192` ops) |
| **`ed448`** | Prime | `448` | `223` | Pollard rho (`~2^223` ops) |
| **`p521`** | Prime (`a=-3`) | `521` | `261` | Pollard rho (`~2^261` ops) |
