# The `ecdlp.live` Attack Ladder

Every benchmark curve on [ecdlp.live](https://ecdlp.live) falls into a specific algebraic attack class. This map links each curve family to the **fastest known public algorithm**, its solver in this repository, and its current measured performance.

```mermaid
flowchart TD
    Q["Target Curve E / F_p, order n, embedding degree k"]
    Q -->|"Small / Prime (no pairing, k huge)"| P["Pollard's Rho / Precomputed BL"]
    Q -->|"Endomorphism (a = 0, 3 divides p-1)"| GLV["GLV 6-Fold Rho (bn-96, secp144k1, bn-160)"]
    Q -->|"Supersingular k = 2 (T_2 torus)"| SS["Conjugation NFS Even(4,2) + 2D/4D Lift"]
    Q -->|"Char-3 small k"| C3["QPA / Function-Field Index Calculus"]
    Q -->|"Pairing-friendly k = 3, 4, 6"| NFS["STNFS / SexTNFS / 2D Conjugation NFS"]
    Q -->|"Pairing k = 12 with smooth r - 1"| CC["Cyclic-Correlation Gaussian-Period DLP"]
    Q -->|"Hidden SNFS trapdoor?"| TD["Trapdoor Scanner (ss-512-trapdoor)"]

    P --> P1["CPU: ecdlp-36/52/64, ss-36/52/68"]
    P --> P2["CUDA Crandall + block_inv: ecdlp-80, ecdlp-96"]
    P --> P3["CUDA 15+1 WarpSpec: eccp-109, secp112r1, curve125"]

    SS --> SS1["ss-128..ss-320 (solvers/ss_k2, solvers/ss_128)"]
    SS --> SS2["ss-384 (solvers/ss384, Ckpt A on HF)"]
    SS --> SS3["ss-512 (solvers/ss512, poly + sieve bench)"]

    C3 --> C31["char3-97, char3-163 (solvers/char3)"]

    NFS --> N1["mnt4-126 (STNFS, solvers/mnt4_126)"]
    NFS --> N2["mnt6-124 (SexTNFS, solvers/mnt6_124)"]
    NFS --> N3["cp3-240 (2D Conj NFS, solvers/cp3_240)"]
    NFS --> N4["mnt6-159 (SexTNFS Mp2d14, solvers/mnt6_159)"]
    NFS --> N5["mnt4-298 (STNFS O_K2 algebra, solvers/mnt4_298)"]

    CC --> CC1["bn-128 (solvers/bn128_cc)"]
    CC --> CC2["bls12-184 (solvers/bls12_184)"]
    CC --> CC3["bls12-256 (solvers/bls12_256, memory-bound plan)"]
```

## Choosing Where to Dive In

| If you want to… | Best starting curve(s) | Solver directory | Why |
|---|---|---|---|
| **Test everything on a laptop in 25 s** | `ecdlp-36`, `ss-36` | `solvers/small/` | Zero dependencies; `python3 tests/test_e2e_offline.py` runs end-to-end. |
| **Learn sub-second networking & `drand` racing** | `ecdlp-36`..`64`, `ss-36`..`68`, `ss-128` | `runner/` + `tools/drand_pubsub/` | Live records sit at `159–228 ms`; pure RTT, NTP, TLS, and pre-warming engineering. |
| **Study Blackwell `sm_120` CUDA tuning** | `eccp-109`, `secp112r1`, `ecdlp-80`, `ecdlp-96` | `solvers/eccp109/`, `solvers/pre80/`, `solvers/pre96/` | Best-in-repo PTX arithmetic, `15+1` double-buffered WarpSpec (`32.67 G/s` @ 500 W PR #108, `35.45 G/s` @ 600 W PR #100), `block_inv`, and Blocked Bloom filters. |
| **Study pairing-field NFS & LLL descent** | `ss-128`, `mnt4-126`, `mnt6-124`, `ss-384` | `solvers/ss_128/`, `solvers/ss_k2/`, `solvers/mnt4_126/`, `solvers/mnt6_124/`, `solvers/ss384/` | Clean Python/C++ implementations of Tate/$T_2$ lifts, `C_2`-folded `OneMissTable`, Cohen Alg 2.6.7 LLL, and Block Wiedemann. |
| **Explore cyclic-correlation NTT attacks** | `bn-128`, `bls12-184`, `bls12-256` | `solvers/bn128_cc/`, `solvers/bls12_184/`, `solvers/bls12_256/` | Exact Gaussian-period reductions cutting complexity from `r^(1/2)` to `r^(1/3)` (when `r - 1` cooperates). |
| **Chase an unbroken first solve** | `ss-384`, `mnt6-159`, `curve125` | `solvers/ss384/`, `solvers/mnt6_159/`, `solvers/prime_mid/` | Lowest-cost unbroken targets (`$475–$799`, `$1,981–$2,460`, `~$6.9k–$9.2k`); see [UNBROKEN_SOTA.md](UNBROKEN_SOTA.md). |

## Attack-Class Tradeoffs (Why Bit Size Lies)

| Curve | Field `p` bits | Order `n` bits | Eff. security | Real algorithm | Why it differs from generic rho |
|---|---:|---:|---:|---|---|
| `ecdlp-96` | 96 | 96 | 48 | BL precomputed rho | No pairing or endomorphism beyond $\pm P$; cost splits between offline table and online walk. |
| `bn-96` | 96 | 96 | 47 | 6-fold GLV rho | `a = 0`, $3 \mid (p-1)$, $3 \mid (n-1)$ cuts rho work by $\sqrt{3}$. |
| `eccp-109` | 109 | 109 | 54 | `15+1` WarpSpec rho | Pure generic curve; `32× RTX 5090` + HF `113.99P` table projects **`39.5 min` mean (`~$9.54`)**; won `2027-01-01` AT #1 in **`50m 09s`** ([proof #4367](https://ecdlp.live/proof/4367)). |
| `ss-128` | 128 | 126 | 34 | `Even(4,2)` Conj. NFS | Embedding degree $k = 2$ drops DLP into $\mathbb{F}_{p^2}$ (`256b` target field, `~2 MB` table, `< 228 ms` online). |
| `ss-384` | 384 | 382 | 60 | `Even(4,2)` Conj. NFS | `768b` $\mathbb{F}_{p^2}$ field; sharp empirical 3LP 2-core cliff at `~1.02B` unique rows. |
| `mnt6-124` | 124 | 124 | 54 | SexTNFS (`k=6`) | `744b` $\mathbb{F}_{p^6}$ field needs only `29.8M` rels (sparse polynomial + $C_6$ tower). |
| `cp3-240` | 240 | 118 | 57 | 2D Conj. NFS (`k=3`) | `720b` $\mathbb{F}_{p^3}$ field needs `~253M–260M` rels (dense Cocks–Pinch $p$, prime $k=3$). |
| `bls12-184` | 184 | 124 | 61 | Cyclic Correlation | Smooth $d \approx 2^{39.46} \mid (r - 1)$ reduces DLP to NTT correlation (`2.63 ms`/prime on RTX 5090). |
| `bls12-256` | 256 | 172 | 85 (`~58` ops) | Cyclic Correlation | `d = 2^57.62` ops exist, but naive storage is `1.39 EB/prime` (memory-bound!). |
| `ss-512-trapdoor` | 512 | 489 | 70 | Hidden-SNFS check | Models Eurocrypt 2017 opaque backdoor; no naive integer-base SNFS root for $d \in [2..10]$. |

For the full 24-curve unbroken matrix and cost derivations, see [UNBROKEN_SOTA.md](UNBROKEN_SOTA.md). For machine-readable metadata powering `tools/toolkit.py`, see [curves.json](curves.json).
