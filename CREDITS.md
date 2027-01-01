# Credits, Contributors & References

`ecdlp-live-toolkit` is an open-source collection of puzzle solvers, timing tools, and mathematical verification scripts built for the daily elliptic-curve challenges on [ecdlp.live](https://ecdlp.live). Think of these challenges as public speed-and-math races: every midnight UTC, a public randomness beacon generates a fresh cryptographic puzzle, and participants compete to find the hidden secret number as fast as possible using clever math and fast hardware.

None of this works in isolation. Every solver here stands on decades of public cryptographic research, open-source engineering from the `ecdlp.live` community, and direct contributions from developers, hardware operators, and AI coding assistants.

> **Quick Jargon Guide:** **ECDLP** (*Elliptic-Curve Discrete Logarithm Problem*) is the core math puzzle of finding a secret multiplier $d$ given $Q = dG$; **Pollard's rho** is a random-walk collision search; **BSGS** (*Baby-Step Giant-Step*) is a meet-in-the-middle collision search; **DP** (*Distinguished Point*) is a walk checkpoint saved to disk; **WarpSpec** (`15+1` GPU warp specialization) splits work between `15` worker warps and `1` coordinator warp; **GLV** (*Gallant–Lambert–Vanstone*) uses curve symmetry to shrink search space; **NFS / STNFS / SexTNFS** (*Number Field Sieve* variants) and **QPA** (*Quasi-Polynomial Algorithm*) crack special pairing-friendly curves; **ECM** (*Elliptic-Curve Method*) factors intermediate composite integers; **SMs** (*Schirokauer Maps*) handle obstruction terms in NFS linear algebra; **BWC** (*Block Wiedemann Coppersmith*) solves giant sparse equation systems over **CSR** (*Compressed Sparse Row*) matrices using **SpMV / SpMM** (*Sparse Matrix-Vector / Matrix-Matrix Multiplication*); **LLL** (*Lenstra–Lenstra–Lovász*) shrinks lattice vectors; **CRT / NTT** (*Chinese Remainder Theorem / Number-Theoretic Transform*) multiply giant polynomials fast; and **RFC 9380 (SSWU / SVDW / TI)** are standard ways to hash public randomness into curve points.

---

## 1. Benchmark Platform & Public Randomness Infrastructure

- **[`ecdlp.live`](https://ecdlp.live) (`grittygrease` / [`grittygrease/ecdlp.live`](https://github.com/grittygrease/ecdlp.live))** — Arena creator, curve specifications, RFC 9380 challenge derivation, verification Worker, and live `ss-128` (`228 ms`) / `ss-192` (`255 ms`) Apple M3 Ultra records.
- **League of Entropy / [`drand`](https://drand.love)** — Public `quicknet` unchained BLS12-381 randomness beacon and libp2p GossipSub network used to seed daily `ecdlp.live` challenges.
- **ConsenSys `gnark-crypto` & `go-libp2p`** — Elliptic-curve pairing signature verification and peer-to-peer GossipSub networking in [`tools/drand_pubsub`](tools/drand_pubsub/).

---

## 2. Repository Contributors (`git log --all`)

- **Gunnar Evermann (`gevermann` / `gunnar`, `gunnar.evermann@gmail.com`)** — Toolkit author and maintainer; `char3-97` all-time #1 (`3.03 s`), `eccp-109` `15+1` WarpSpec co-author and `#4367` co-holder.
- **`jok2000` (`jok2000ca`, `jok2000ca@gmail.com`)** — PR #99 (`solvers/mnt6_124/mmap_descent/` + `convert_table`), `eccp-109` all-time #1 co-holder (`jeff_gunnar`, `70.93 Psteps` MIT shards + proofs [`#4322`](https://ecdlp.live/proof/4322) and [`#4367`](https://ecdlp.live/proof/4367)), and live #1 records on `ecdlp-36` (`159 ms`), `ss-36` (`160 ms`), `ecdlp-52` (`174 ms`), `ss-52` (`173 ms`), and `ss-68` (`182 ms`).
- **AI Co-Authors & Automation (`git log` trailers):**
  - **Claude (`Claude Opus 5`, `Claude Opus 5.5`)** — Co-authored kernel optimizations, algebra modules, test suites, and code/documentation audits recorded in git commit trailers.
  - **Gemini coding assistants** — Co-authored kernel audits, runner hardening, and production overhaul reviews.
  - **`dependabot[bot]`** — Automated dependency update PRs configured via [`.github/dependabot.yml`](.github/dependabot.yml).

---

## 3. Open-Source Community Benchmarks, Tables & Ideas

- **Brian Strauch ([`brianstrauch/ecdlp`](https://github.com/brianstrauch/ecdlp))** — Apple Metal prime-curve solvers through `ecdlp-96`.
- **`DrWhax` ([`DrWhax/mnt4-126`](https://github.com/DrWhax/mnt4-126))** — Open-source `mnt4-126` pairing solver for `ecdlp.live`.
- **`jgajek` ([`jgajek/ecdlp-live`](https://github.com/jgajek/ecdlp-live) & `ECCp-131-solver`)** — Native CPU/CUDA client, precomputation, WarpSpec conventions, and live `char3-163` all-time #1 (`15.56 s`, 32 threads).
- **`nate-santos` ([`nate-santos/ss256-mov-nfs`](https://github.com/nate-santos/ss256-mov-nfs))** — Rust MOV/Tate + NFS pipeline for `ss-256`.
- **Raullen Chai & Xinxin Fan (MachineFi Labs, [`raullenchai/open-research`](https://github.com/raullenchai/open-research))** — Apache-2.0 precomputed 2,631,061-ideal `mnt4-126` STNFS discrete-log table and `mnt6-124` (`mnt6-124-vlogs-v1`) `vlogs.bin` / `col_map.bin` / `verify_rels.bin` tables downloaded on demand and SHA-256 verified by [`solvers/mnt4_126/fetch_table.py`](solvers/mnt4_126/fetch_table.py) and [`solvers/mnt6_124/fetch_table.py`](solvers/mnt6_124/fetch_table.py). No Apache-2.0 table data is redistributed in this repository; `solvers/mnt6_124/mmap_descent/` builds a local mmap hash table on the user's machine from those downloaded files.
- **Juho Hanhimäki ([`cyclic-correlation-gaussian-period-dlp`](https://github.com/juho-hanhimaki/cyclic-correlation-gaussian-period-dlp) & [`bls12-184-campaign`](https://github.com/juho-hanhimaki/bls12-184-campaign), `MIT License`)** — Multiplicative-shift cyclic cross-correlation, 3-level Frobenius-folded CRT-diagonalization, sharpened ≤14-mul Kummer $\sigma^2$-eigenbasis conversion with zero-cost `R_M^{-2}` cancellation, signed-digit free-inversion combs, Comb-Powered Frobenius Direct Torsor-BSGS, 50-bit Harvey-lazy packing, Zig-Zag $P_\infty$ / Option-A scheduling, `CAND_730B_P20` (`bls12-184`) and `CAND_2619B_P20x25` (`bn-128`) L3-resident splits, Hoeffding-bounded CRT prime relaxation, branchless `half_q` `Rader-7/13/37`, V2 `'FZ12'` `FrozenShard10` (`32 KiB` `coarse_sum[4096]`), `GR78` + write-once `43`-bit index sidecar, DP-free Freeze-and-Stream ($T \cdot d \cdot S_{\text{disk}} = \tilde{O}(r)$), and §7 production roofline findings (clean-room MIT implementations in `solvers/bn128_cc/`, `solvers/bls12_184/`, `solvers/bls12_256/`, and `solvers/bn96/bn96_cc.cpp`).
- **Odin Freuler (`@odin_free` / `odinfree`, Uraniborg Lab)** — Public `ecdlp.live` `bls12-184` proof [`#4267`](https://ecdlp.live/proof/4267) (`AWS i7ie.48xlarge` / `CAND_730B_P20` `b=27`), `ecdlp-80` all-time #1 (`330 ms`), `bn-96` Thm 4.1 benchmark (`148.6 s`), and [Cryptographic Research Update](https://github.com/odinfree/cryptographic-research-update) (`CC BY 4.0`).
- **Gautam Botrel ([`gbotrel/orbit-batch`](https://github.com/gbotrel/orbit-batch), [`gbotrel/papers`](https://github.com/gbotrel/papers))** — Unconditional cube-root Gaussian-period framework for pairing target-group DLP referenced by `solvers/bn128/`, `solvers/bn128_cc/`, `solvers/bls12_184/`, and `solvers/bls12_256/`.
- **Additional `ecdlp.live` Record Holders & Community Pioneers:**
  - **`hellkama_eu`** — All-time #1 records and public writeups on `cp3-240` (`292,088 ms`), `bls12-184` (`23,439,011 ms` / `6.51 h`), and `bn-128` (`38,642,343 ms` / `10.73 h`).
  - **`lockbox`** — All-time #1 records on `mnt4-126` (`2,105 ms`), `ss-224` (`4,678 ms`), and `ss-320` (`2,984 ms`).
  - **`zkgbo`** — All-time #1 records on `bn-96` (`71,891 ms` on 1 ESP-32) and `ss-256` (`1,204 ms`), plus first `cp3-240` solve.
  - **`mjos`** — All-time #1 record on `mnt6-124` (`214,889 ms` on CSC Roihu 4× GH200) and `bn-96` #2 (`124.6 s` orbit-batch).
  - **`Hatted_Magi`** (`ecdlp-96` #1, `32,084 ms`), **`rossng`** (`ecdlp-64` #1, `208 ms`), and **`MAXSIM`** (`secp112r1` #1, `29.05 h`).

### Public NFS / BWC Idea Audits (Clean-Room, Zero Code Copied)
- **CADO-NFS** — Number Field Sieve linear algebra, filtering, and relation format conventions referenced by `solvers/cp3_240/`.
- **[`kyleaskine/cuda-sieve`](https://github.com/kyleaskine/cuda-sieve)** (`CC0 1.0`, excluding its 4 CADO-derived `LGPL-2.1+` files in its `THIRD_PARTY_NOTICES.md`) — Reference benchmarks on single-level bucketing, region-relative $j$-slabbing, and shared-denominator ECM Stage 2 baby steps.
- **[`gchilders/msieve_nfsathome`](https://github.com/gchilders/msieve_nfsathome)** (Public Domain) — Merge-path nonzero partitioning idea for skewed CSR sparse matrix-vector multiplication referenced by `solvers/bwc_gfr/`.
- **[`doublegate/cado-nfs-modern`](https://github.com/doublegate/cado-nfs-modern)** (`LGPL-2.1-or-later`, architectural ideas only; clean-room MIT reimplementation in `solvers/bwc_gfr/`) — Full device vector residency, simultaneous $M + M^\top$ CSR residency, and coalesced dense-row reduction design for Block Wiedemann.
- **`CUDA-MPQS`** (Fabian Januszewski & Christoph Heinrichs, `arXiv:2610.07126`, `LGPL-3.0-only` + GPLv3 §7 CUDA exception, architectural ideas only; clean-room MIT reimplementation in `solvers/bwc_gfr/`) — Density-split SpMV/SpMM dispatch and zero-sync host-polled device completion flags.

---

## 4. Cryptographic & Mathematical Foundations

- **John M. Pollard** — *Monte Carlo Methods for Index Computation (mod p)* (*Mathematics of Computation* 32, 1978), Pollard's rho walk used across all prime-curve solvers.
- **Paul C. van Oorschot & Michael J. Wiener** — *Parallel Collision Search with Cryptanalytic Applications* (*Journal of Cryptology*, 1999), parallel distinguished-point collision search in `bn96`, `eccp109`, and `prime_mid`.
- **Daniel J. Bernstein & Tanja Lange** — *Computing Small Discrete Logarithms Faster* (INDOCRYPT 2012), precomputed Pollard's rho tables (`small/`, `pre80/`, `pre96/`, `bn96/`, `eccp109/`); and **Daniel J. Bernstein** — *How to Find Smooth Parts of Integers* (2004), product/remainder-tree batch smoothness testing (`mnt4_126`, `ss_128`, `ss_k2`).
- **Daniel J. Bernstein, Tanja Lange & Peter Schwabe (BLS)** — *On the Correct Use of the Negation Map in the Pollard Rho Method* ([ePrint 2011/003](https://eprint.iacr.org/2011/003), Appendix A) and **Michael J. Wiener & Robert J. Zuccherato** — Negation-map 2-cycle detection and handling (`curve125_ws.cu`, `prime_mid_rho.cu`, `rho109.cu`), alongside **ePrint 2009/389** (error-accepting Pollard's rho hot-loop analysis cited in `curve125_ws.cu` `-DC125_GUARD=0`).
- **Jens Franke & Thorsten Kleinjung** — Special-q lattice sieving (Franke–Kleinjung 2D lattice sieving cited in `solvers/cp3_240/las_engine.hpp` & `las_cpu.cpp`, and `solvers/mnt6_159/sieve6d_bucket_159.cu`).
- **ePrint 2026/3450** — Reduction-free lazy Barrett Stockham NTT butterflies across $m \le 17$ layers (cited in `solvers/bls12_184/ntt62.hpp`).
- **Robert P. Gallant, Robert J. Lambert & Scott A. Vanstone** (CRYPTO 2001, GLV endomorphism) and **Laura Fuentes-Castañeda, Edward Knapp & Francisco Rodríguez-Henríquez** — 6-fold GLV decomposition and canonicalization used in `bn96` and `prime_mid` (`secp144k1`, `bn-160`).
- **Richard P. Brent** — *An Improved Monte Carlo Factorization Algorithm* (BIT 20, 1980), Brent's cycle-finding and batched-GCD Pollard's rho (`mnt6_159`, `mnt4_126/rho_cuda.cu`).
- **Peter L. Montgomery** (1985, Montgomery REDC), **Çetin Kaya Koç, Tolga Acar & Burton S. Kaliski Jr.** (1996, CIOS schedule), and **Paul Barrett** (CRYPTO 1986, Barrett reduction) — Modular arithmetic across `bn96`, `eccp109`, `prime_mid`, `ss384`, `bwc_gfr`, `mnt6_159`, `mnt4_126`, and `mnt6_124`.
- **Torbjörn Granlund & Peter L. Montgomery** (PLDI 1994) and **Niels Möller & Torbjörn Granlund** (IEEE Trans. Computers, 2011) — Division-free reciprocal multiplication (`ss384`, `mnt6_159`, `char3`).
- **David Harvey** (*J. Symbolic Computation*, 2014) — Lazy `[0, 2p)` Shoup/Harvey NTT butterflies (`bwc_gfr`, `bn128_cc`, `bls12_184`, `bn96_cc`).
- **Burton S. Kaliski Jr.** (IEEE Trans. Computers, 1995, Montgomery inverse) and **Thomas Pornin** (ePrint 2020/972, constant-time `divsteps` / safegcd) — Modular inversion across `small/`, `pre80/`, `pre96/`, `eccp109/`, and `prime_mid/`.
- **Jonathan Sorenson & Jonathan Webster** (*Mathematics of Computation* 86, 2017; arXiv:1509.00864, 2015) — Deterministic 12-base Miller–Rabin primality test (`< 3.317e24`) used in `solvers/common/py_nt.py` and `solvers/mnt6_159/`.
- **Arjen K. Lenstra, Hendrik W. Lenstra Jr. & László Lovász** (1982) and **Benne de Weger / Henri Cohen** (Algorithm 2.6.7) — Exact integer Bareiss LLL lattice reduction used across `ss_k2`, `ss384`, `mnt4_126`, `mnt6_124`, `mnt6_159`, `cp3_240`, and `solvers/common/py_nt.py`.
- **Taechan Kim & Razvan Barbulescu** (CRYPTO 2016) — Extended Tower Number Field Sieve (STNFS / exTNFS / SexTNFS) used in `mnt4_126`, `mnt6_124`, `mnt6_159`, and `mnt4_298`.
- **Aurore Guillevic** — Degree-5 projective initial splitting used in `cp3_240`.
- **Oliver Schirokauer** — Schirokauer maps (SMs) eliminating obstruction characters in NFS linear algebra (`ss_k2`, `ss384`, `ss512`, `mnt4_126`, `mnt6_124`, `mnt6_159`, `cp3_240`).
- **Razvan Barbulescu, Pierrick Gaudry, Antoine Joux & Emmanuel Thomé** (EUROCRYPT 2014, BGJT / QPA) and **Faruk Göloğlu, Robert Granger, Gary McGuire & Jens Zumbrägel** (GKZ) — Quasi-polynomial small-characteristic discrete-log algorithm in `solvers/char3/`.
- **Khaled Al Aswad, Cécile Pierrot & Emmanuel Thomé** (CRYPTO 2026 / [ePrint 2026/560](https://eprint.iacr.org/2026/560)) & **Zhu et al. (2025)** — Galois-compatible Schirokauer projections and sublattice initial splitting (`mnt6_159`, `mnt4_298`).
- **Robinson (2024, `arXiv:2306.10593`)** — Random-vector individual-log descent (`robinson-1` / `ss512_trapdoor`, `ss384` `descend_ss384.py`).
- **Chris Monico** — Certicom `ECCp-109` (2002) milestone and companion NFS tools/bounds.
- **Douglas H. Wiedemann** (1986) & **Don Coppersmith** (1994) — Block Wiedemann sparse linear algebra over $\mathrm{GF}(r)$ (`bwc_gfr`, `char3`, `ss_k2`).
- **Alberto Tonelli & Daniel Shanks** (modular square root) and **David G. Cantor & Hans Zassenhaus** (1981, polynomial root-finding over finite fields) — Shared in `solvers/common/py_nt.py`, `cp3_240/init_split_sieve.c`, and `ss512_trapdoor`.
- **RFC 9380** — *Hashing to Elliptic Curves* (`SSWU_RO_` / `SVDW_RO_`, plus `TI_RO_` try-and-increment for characteristic-3) in `runner/derive_q.py` and `solvers/common/py_nt.py`.
