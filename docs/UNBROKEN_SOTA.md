# Unbroken `ecdlp.live` Curves — SOTA Audit & Toolkit Matrix

Snapshot grounded against `ecdlp.live/api/overview` (2026-12-24, `totalVerifiedBreaks: 3924`: **23 broken**, **24 unbroken**).

The 24 unbroken curves split cleanly into **12 stepping-stone curves** (`belowProductionLine: false`, `58`–`96` effective bits) and **12 production-line canaries** (`belowProductionLine: true`, `97`–`261` effective bits).

---

## 1. Stepping-Stone Unbroken Curves (`12` curves, `belowProductionLine: false`)

| Curve | Track | Field / Order | Eff | True SOTA Algorithm | Toolkit Module | Verified Status |
|---|---|---|---:|---|---|---|
| **`mnt6-159`** | Pairing (`k=6`, `954b`) | `p=159b`, `r=158b` | `58` | SexTNFS `Mp2d14` (`K_{3,7}`, `Z^2-K_D14`, `196Z^4-56Z^2+5`, `C_6/Phi_6`, `3` SM) + `H=32` 3-tier GPU sieve + `cofac128` + `bwc_phi6_slab_192` | `solvers/mnt6_159/` ([`merge_mnt6_159.py`](../solvers/mnt6_159/merge_mnt6_159.py), [`pipeline_mnt6_159.py`](../solvers/mnt6_159/pipeline_mnt6_159.py)) | **PASS** — `Z[omega_6]` unit/merge conservation, `Mp2d14` `H=32` kernels (`4,278–4,473` RTX 5090 GPU-h); remaining: wire GPU candidate-buffer IPC |
| **`ss-384`** | Pairing (`k=2`, `768b`) | `p=384b`, `n=382b` | `60` | 2D `Even(4,2)` Conjugation NFS (`3x^4+3x^2+16`, `C_2`, `3` odd SM) + `las_gpu` v4 + `filter_ss384` + `bwc_u384` | `solvers/ss384/` ([`filter_ss384.cpp`](../solvers/ss384/filter_ss384.cpp)) | **PASS** — Checkpoint A (`227.2M` uniq) on HF; upgraded `filter_ss384` with **`--lpb0-cut/--lpb1-cut`** sub-LPB filtering & shell-free **`.rels.gz`** streaming (`-Wall -Wextra -Werror`) |
| **`curve125`** | Prime | `p=2^125-9`, `n=123b`, `h=4` | `61` | Crandall `2^125-9` Pollard rho (generic, 2-fold negation) | `solvers/prime_mid/` ([`curve125.txt`](../solvers/prime_mid/params/curve125.txt)) | **PASS** — Host `1.08 ms / 100k muls`, `1000`-mul/inv/batch16/`n*G==O`; GPU full walk kernel pending RTX 5090 run |
| **`eccp-131`** | Prime | `p=131b`, `n=131b`, `h=1` | `65` | Generic `131b` CIOS Montgomery (`R=2^192`) Pollard rho | `solvers/prime_mid/` ([`eccp131.txt`](../solvers/prime_mid/params/eccp131.txt)) | **PASS** — Host `1000`-mul/inv/batch16/`n*G==O` (use `fe_mul_fast` inside Mont walk loop) |
| **`ss-512`** | Pairing (`k=2`, `1024b`) | `p=512b`, `n=510b`, `h=4` | `70` | 2D 2-clean `Even(4,2)` Conjugation NFS (`7x^4+13x^2+13`, `sqrt|uv|=254.62b`, `C_2`, `3` odd SM) | `solvers/ss512/` ([`polyselect_ss512.py`](../solvers/ss512/polyselect_ss512.py), [`ss512_even42.poly`](../solvers/ss512/ss512_even42.poly)) | **PASS** — Verified `Res==+-P`, `x^{n^2}==x`, 2-clean, `3`-SM rank-3 mod `n` |
| **`ss-512-trapdoor`** | Pairing (`k=2`, `1024b`) | `p=512b`, `n=489b`, `h=11,577,260` | `70` | Hidden-SNFS check + 2D 2-clean `Even(4,2)` Conjugation NFS (`11x^4+3x^2+7`, `sqrt|uv|=254.06b`, `C_2`, `3` odd SM) | `solvers/ss512_trapdoor/` + `solvers/ss512/` ([`ss512_trapdoor_even42.poly`](../solvers/ss512/ss512_trapdoor_even42.poly)) | **PASS** — Trapdoor scanner + verified `Res==+-P`, `x^{n^2}==x`, 2-clean, `3`-SM rank-3 mod `n` |
| **`secp144k1`** | Prime | `p=2^144-1869`, `a=0,b=7`, `n=144b` | `71` | Crandall `2^144-1869` **6-fold GLV** Pollard rho (`phi(x,y)=(beta*x,y)`) | `solvers/prime_mid/` ([`secp144k1.txt`](../solvers/prime_mid/params/secp144k1.txt)) | **PASS** — Host `1.14 ms / 100k muls`, `phi(G)==lam*G`, 6-orbit canonicalization OK |
| **`mnt4-298`** | Pairing (`k=4`, `1192b`) | `p=x^2+x+1` (`298b`), `r=x^2+1` | `75` | **STNFS** over `K_2=Q[s]/(s^2-17)` (`g(Z)=Z^2-s*(x/d)`, `f(Z)=d^2 Z^4 + s d Z^2 + 17`, `d | x` up to `828,506,112` cutting `Ng` `325.2b → 265.9b`, `Nf=166.2b`) | `solvers/mnt4_298/` ([`mnt4_298_algebra.py`](../solvers/mnt4_298/mnt4_298_algebra.py)) | **PASS** — `R*G==O`, `s*x` QNR in `F_{p^2}`, `f(Z)==0 mod p` across 7 divisors, `C_4` Frobenius, 4D norm trade-off |
| **`p160`** | Prime | `p=2^160-2^31-1`, `a=-3`, `n=161b` | `80` | Solinas `2^160-2^31-1` Pollard rho | `solvers/prime_mid/` ([`p160.txt`](../solvers/prime_mid/params/p160.txt)) | **PASS** — Host `1.02 ms / 100k muls`, `n*G==O` (161-bit `n` verified) |
| **`bn-160`** | Pairing (`k=12`, `1920b`, `G_1`-limited) | `p=160b`, `r=160b`, `a=0,b=3` | `80` | **6-fold GLV** `G_1` Pollard rho (`r-1` has no `r^(1/3)` CC sweet spot) | `solvers/prime_mid/` ([`bn160.txt`](../solvers/prime_mid/params/bn160.txt)) | **PASS** — Host `phi(G)==lam*G`, 6-orbit canonicalization OK |
| **`bls12-256`** | Pairing (`k=12`, `3070b`) | `p=256b`, `r=172b`, `u=0x77a11f9b687` | `85` (`~58` CC ops) | **Cyclic-Correlation Gaussian-period DLP** (`L=1`, `p/r=1.4908>4/3`, **`d=221,988,125,131,963,224 = 2^57.623`**, `1.34× r^(1/3)`) — memory-bound (`1.39 EB/prime`); fallback `G_1` GLV-6 rho (`2^84.8` ops) | `solvers/bls12_256/` ([`bls12_256_cc_plan.py`](../solvers/bls12_256/bls12_256_cc_plan.py)) | **PASS** — `omega^(d/12)==p mod r`, `12×50b` / `10×62b` CRT primes > `det` (`569.28b`), `G_1` GLV-6 verified |
| **`p192`** | Prime | `p=2^192-2^64-1`, `a=-3`, `n=192b` | `96` | NIST Solinas `2^192-2^64-1` zero-mul-fold Pollard rho | `solvers/prime_mid/` ([`p192.txt`](../solvers/prime_mid/params/p192.txt)) | **PASS** — Host `0.89 ms / 100k muls`, `n*G==O` |

### Notable Algorithmic Findings from This Audit
- **`bls12-256`:** `r - 1 = 2^4 · 3^3 · 9001 · 208111 · 4937791 · 16913489 · 8220868982407^2` gives an exact `L=1` cyclic-correlation subgroup `d = 2^57.623` (`1.34× r^(1/3)`), cutting operation count **`~2^27×`** vs `G_1` GLV-6 rho (`2^57.6` vs `2^84.8`), though storage is `~1.39 EB/prime` (`~16.65 EB/tile`) without a new memory-reduced variant.
- **`mnt4-298`:** `x = 2^17 · 3 · 7^2 · 43 · p_117` allows shifting `29.6` bits directly off `g(Z)` onto `f(Z)` over `K_2 = Q[s]/(s^2 - 17)` (`d = 828,506,112`: median `Ng = 265.9b`, `Nf = 166.2b`, vs `325.2b / 56.1b` at `d = 1`).
- **`bn-160`:** Factoring `r - 1 = 2^2 · 3 · 12,132,793 · 164,442,871,007 · 448,873,741,399 · 135,993,458,106,516,349` confirms no smooth divisor near `r^(1/3) = 2^53.3`, so `G_1` GLV-6 rho (`~2^79–2^80`) remains SOTA.

---

## 2. Production-Line Canaries (`12` curves, `belowProductionLine: true`)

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
