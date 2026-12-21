# Credits & References

- **[ecdlp.live](https://ecdlp.live)** — Public daily elliptic-curve discrete-logarithm benchmark and challenge specifications.
- **League of Entropy / [drand](https://drand.love)** — Public `quicknet` unchained BLS12-381 randomness beacon and libp2p GossipSub network.
- **Paul C. van Oorschot & Michael J. Wiener** — *Parallel Collision Search with Cryptanalytic Applications* (Journal of Cryptology, 1999), the parallel distinguished-point collision search used in `bn96` and `eccp109`.
- **Daniel J. Bernstein & Tanja Lange** — *Computing Small Discrete Logarithms Faster* (INDOCRYPT 2012), the precomputed Pollard's rho method used across `pre.c`, `pre64.cu`, `pre80.cu`, `pre96.cu`, `bn96`, and `eccp109`.
- **RFC 9380** — *Hashing to Elliptic Curves* (`SSWU` / `SVDW` challenge derivation in `derive_q.py` and `submit_bn96.py`).
- **ConsenSys `gnark-crypto` & `go-libp2p`** — BLS12-381 signature verification and GossipSub networking in `tools/drand_pubsub`.
- **Raullen Chai & MachineFi Labs ([raullenchai/open-research](https://github.com/raullenchai/open-research))** — Precomputed 2,631,061-ideal C4-folded MNT4-126 STNFS discrete-log table and MNT6-124 `vlogs.bin` / `col_map.bin` release tarball plus `verify_rels.bin` (`Apache-2.0`), downloaded on demand and SHA-256 verified by `solvers/mnt4_126/fetch_table.py` and `solvers/mnt6_124/fetch_table.py` (our Phase-B descent solvers are clean-room MIT implementations).
- **Taechan Kim & Razvan Barbulescu** — *Extended Tower Number Field Sieve: A New Complexity for the Medium Prime Case* (CRYPTO 2016), and **Daniel J. Bernstein** — *How to Find Smooth Parts of Integers* (2004), used in `solvers/mnt4_126/` and `solvers/mnt6_124/`.
- **Razvan Barbulescu, Pierrick Gaudry, Antoine Joux & Emmanuel Thomé** — Quasi-polynomial algorithm for discrete logarithms in finite fields of small characteristic (EUROCRYPT 2014), used in `solvers/char3/`.
- **CADO-NFS** — Number Field Sieve linear algebra, filtering, and relation format conventions referenced by `solvers/cp3_240/`.
- **[`kyleaskine/cuda-sieve`](https://github.com/kyleaskine/cuda-sieve)** (`CC0 1.0`; excluding its 4 CADO-derived LGPL-2.1+ files listed in its `THIRD_PARTY_NOTICES.md`) — Reference benchmarks on single-level bucketing, region-relative $j$-slabbing, and shared-denominator ECM Stage 2 baby steps.
- **[`gchilders/msieve_nfsathome`](https://github.com/gchilders/msieve_nfsathome)** (Public Domain) — Merge-path nonzero partitioning idea for skewed CSR sparse matrix-vector multiplication referenced by `solvers/bwc_gfr/`.
- **[`doublegate/cado-nfs-modern`](https://github.com/doublegate/cado-nfs-modern)** (`LGPL-2.1-or-later`, architectural ideas only; clean-room MIT reimplementation in `solvers/bwc_gfr/`) — Full device vector residency, simultaneous $M + M^\top$ CSR residency, and coalesced dense-row reduction design for Block Wiedemann.
- **`CUDA-MPQS`** (Fabian Januszewski & Christoph Heinrichs, `arXiv:2610.07126`, `LGPL-3.0-only` + GPLv3 §7 CUDA exception, architectural ideas only; clean-room MIT reimplementation in `solvers/bwc_gfr/`) — Density-split SpMV/SpMM dispatch and zero-sync host-polled device completion flags.
