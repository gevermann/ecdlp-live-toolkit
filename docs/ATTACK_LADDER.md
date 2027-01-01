# The `ecdlp.live` Attack Ladder

Imagine trying to find one specific grain of sand on a beach. A **generic elliptic curve** gives you no shortcuts: you have to wander around taking random steps until your path crosses someone else's path. On **special curves** (such as supersingular, characteristic-3, or pairing-friendly curves), hidden mathematical bridges connect the curve to an easier world — ordinary numbers or polynomials — where you can factor the puzzle into smaller pieces and solve it dramatically faster. This map shows which algorithm cracks each curve family on [ecdlp.live](https://ecdlp.live), which directory implements it, and how fast the current records are.

> **Jargon Guide (First-Use Definitions):** **ECDLP** (*Elliptic-Curve Discrete Logarithm Problem*); **Pollard's rho / BL** (*Bernstein–Lange* precomputed random-walk collision search); **DP** (*Distinguished Point*, a saved walk checkpoint); **NTP / RTT** (*Network Time Protocol / Round-Trip Time*); **TLS** (*Transport Layer Security*, HTTPS encryption); **PTX** (*Parallel Thread Execution*, NVIDIA GPU assembly); **GCS** (*Golomb-Coded Sets* compression); **GLV** (*Gallant–Lambert–Vanstone*, curve symmetry folding 6 equivalent points into 1); **WarpSpec** (`15+1` GPU warp specialization); **QPA** (*Quasi-Polynomial Algorithm*, subexponential/quasi-polynomial index calculus in small characteristic); **NFS / SNFS / STNFS / SexTNFS** (*Number Field Sieve / Special NFS / Special Tower NFS / Sextic Tower NFS*); **LLL** (*Lenstra–Lenstra–Lovász* lattice basis reduction); **BWC** (*Block Wiedemann Coppersmith* sparse linear algebra); **CRT / NTT** (*Chinese Remainder Theorem / Number-Theoretic Transform*); **SMs** (*Schirokauer Maps*, linear-algebra obstruction columns); and **3LP** (*Three-Large-Prime* NFS relation cofactoring).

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

    P --> P1["CPU: ecdlp-36/52/64, ss-36/52/68 (solvers/small)"]
    P --> P2["CUDA Crandall + block_inv: ecdlp-80 (pre80), ecdlp-96 (pre96)"]
    P --> P3["CUDA 15+1 WarpSpec: eccp-109, secp112r1, curve125, p160, p192"]

    SS --> SS1["ss-128..ss-320 (solvers/ss_128, solvers/ss_k2)"]
    SS --> SS2["ss-384 (solvers/ss384, Ckpt A on HF)"]
    SS --> SS3["ss-512 (solvers/ss512, poly + sieve bench)"]

    C3 --> C31["char3-97, char3-163 (solvers/char3)"]

    NFS --> N1["mnt4-126 (STNFS, solvers/mnt4_126)"]
    NFS --> N2["mnt6-124 (SexTNFS, solvers/mnt6_124)"]
    NFS --> N3["cp3-240 (2D Conj NFS, solvers/cp3_240)"]
    NFS --> N4["mnt6-159 (SexTNFS Mp2d14, solvers/mnt6_159)"]
    NFS --> N5["mnt4-298 (STNFS O_K2 algebra, solvers/mnt4_298)"]

    CC --> CC1["bn-96 (bn96_cc), bn-128 (solvers/bn128_cc)"]
    CC --> CC2["bls12-184 (solvers/bls12_184)"]
    CC --> CC3["bls12-256 (solvers/bls12_256, memory-bound plan)"]
```

## Choosing Where to Dive In

| If you want to… | Best starting curve(s) | Solver directory | Why |
|---|---|---|---|
| **Test everything on a laptop in 25 s** | `ecdlp-36`, `ss-36` | [`solvers/small/`](../solvers/small/README.md) | Zero dependencies; `python3 tests/test_e2e_offline.py` runs end-to-end. |
| **Learn sub-second networking & `drand` racing** | `ecdlp-36`..`64`, `ss-36`..`68`, `ss-128` | `runner/` + `tools/drand_pubsub/` | Live records sit at `159–228 ms`; pure RTT, NTP, TLS, and pre-warming engineering. |
| **Study Blackwell `sm_120` CUDA tuning** | `eccp-109`, `secp112r1`, `ecdlp-80`, `ecdlp-96`, `curve125` | [`solvers/eccp109/`](../solvers/eccp109/README.md), [`solvers/pre80/`](../solvers/pre80/README.md), [`solvers/pre96/`](../solvers/pre96/README.md), [`solvers/prime_mid/`](../solvers/prime_mid/README.md) | PTX arithmetic, `15+1` double-buffered WarpSpec (`32.67 G/s` @ `500 W`, `35.45 G/s` @ `600 W` on `eccp-109`), `divsteps`, and Blocked Bloom filters. |
| **Study pairing-field NFS & LLL descent** | `ss-128`..`320`, `mnt4-126`, `mnt6-124`, `ss-384` | [`solvers/ss_128/`](../solvers/ss_128/README.md), [`solvers/ss_k2/`](../solvers/ss_k2/README.md), [`solvers/mnt4_126/`](../solvers/mnt4_126/README.md), [`solvers/mnt6_124/`](../solvers/mnt6_124/mmap_descent/README.md), [`solvers/ss384/`](../solvers/ss384/README.md) | Clean Python/C++ implementations of Tate/$T_2$ lifts, `C_2`-folded `OneMissTable`, Cohen Alg. 2.6.7 LLL, and Block Wiedemann. |
| **Explore cyclic-correlation NTT attacks** | `bn-96`, `bn-128`, `bls12-184`, `bls12-256` | [`solvers/bn96/`](../solvers/bn96/README.md), [`solvers/bn128_cc/`](../solvers/bn128_cc/README.md), [`solvers/bls12_184/`](../solvers/bls12_184/README.md), [`solvers/bls12_256/`](../solvers/bls12_256/README.md) | Exact Gaussian-period reductions cutting complexity from $r^{1/2}$ to $r^{1/3}$ when $r - 1$ has smooth divisors. |
| **Chase an unbroken first solve** | `mnt6-159`, `curve125` | [`solvers/mnt6_159/`](../solvers/mnt6_159/README.md), [`solvers/prime_mid/`](../solvers/prime_mid/README.md) | Lowest-cost remaining targets (`$1,807–$2,244`, and `$8.6k–$10.3k` on-demand / `~$6.5k` spot `@ $0.35/hr`); see [UNBROKEN_SOTA.md](UNBROKEN_SOTA.md). (`ss-384` was broken `2027-01-01`!) |

## Attack-Class Tradeoffs (Why Bit Size Lies)

| Curve | Field `p` bits | Order `n` bits | Eff. security | Real algorithm | Why it differs from generic rho |
|---|---:|---:|---:|---|---|
| `ecdlp-96` | 96 | 96 | 48 | BL precomputed rho | No pairing or endomorphism beyond $\pm P$; cost splits between offline table and online walk. |
| `bn-96` | 96 | 96 | 47 | Cyclic Correlation / GLV-6 rho | $G_T$ cyclic-correlation (`bn96_cc`) solves in $O(r^{1/3})$ without tables; GLV-6 rho cuts generic $G_1$ work by $\sqrt{3}$. |
| `eccp-109` | 109 | 109 | 54 | `15+1` WarpSpec rho | Pure generic curve; won `2027-01-01` AT #1 in **`50m 09s`** ([proof #4367](https://ecdlp.live/proof/4367), `jeff_gunnar`, `32× 5090` + `110.82P` table). |
| `ss-128` | 128 | 126 | 34 | `Even(4,2)` Conj. NFS | Embedding degree $k = 2$ drops DLP into $\mathbb{F}_{p^2}$ (`256b` target field, `< 1 MB` table, `228 ms` live AT #1). |
| `ss-384` | 384 | 382 | 60 | `Even(4,2)` Conj. NFS | `768b` $\mathbb{F}_{p^2}$ field; sharp empirical 3LP 2-core cliff at `~1.02B` unique rows. **Broken `2027-01-01` AT #1 (`hellkama_eu`, `18h 39m` wall / `11m 07s` compute, [proof #4383](https://ecdlp.live/proof/4383))**. |
| `mnt6-124` | 124 | 124 | 54 | SexTNFS (`k=6`) | `744b` $\mathbb{F}_{p^6}$ field needs only `29.8M` rels (sparse polynomial + $C_6$ tower). |
| `cp3-240` | 240 | 118 | 57 | 2D Conj. NFS (`k=3`) | `720b` $\mathbb{F}_{p^3}$ field needs `~253M–260M` rels (dense Cocks–Pinch $p$, prime $k=3$). |
| `bls12-184` | 184 | 124 | 61 | Cyclic Correlation | Smooth $d \approx 2^{39.46} \mid (r - 1)$ reduces DLP to NTT correlation (`6.51 h` live AT #1 `hellkama_eu`). |
| `bls12-256` | 256 | 172 | 85 (`~58` ops) | Cyclic Correlation | `d = 2^57.62` ops exist, but `11×50b` DP=20 peak GCS is `296.2 TB` (memory-bound!). |
| `ss-512-trapdoor` | 512 | 489 | 70 | Hidden-SNFS check | Models Eurocrypt 2017 opaque backdoor; no naive integer-base SNFS root for $d \in [2..10]$. |

For the full 23-curve unbroken matrix and verified cost derivations, see [UNBROKEN_SOTA.md](UNBROKEN_SOTA.md). For machine-readable metadata covering all 47 curves powering `tools/toolkit.py`, see [curves.json](curves.json).
