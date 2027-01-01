# Architecture & Performance Engineering

Why does winning an [ecdlp.live](https://ecdlp.live) race depend as much on networking and memory layout as on pure algebra? For small curves, every solver finishes in a few milliseconds — so the winner is whoever hears the midnight randomness beacon first, wakes up the right solver without stalling, and sends the signed answer over a pre-warmed connection. For large curves, the bottleneck flips to raw GPU instruction scheduling, cache locality, and disk I/O throughput. This document explains both halves of `ecdlp-live-toolkit`.

> **Jargon Guide (First-Use Definitions):** **ECDLP** (*Elliptic-Curve Discrete Logarithm Problem*); **RTT** (*Round-Trip Time*, network packet latency); **DNS** (*Domain Name System*, hostname-to-IP lookup); **NTP / SNTP** (*Network Time Protocol*, local clock calibration); **TLS** (*Transport Layer Security*, HTTPS encryption); **ECDSA** (*Elliptic Curve Digital Signature Algorithm*, proof signature); **GIL** (*Python Global Interpreter Lock*); **GC** (*Garbage Collection*); **DP** (*Distinguished Point*, walk checkpoint); **FPR** (*False Positive Rate*, probability of a spurious Bloom-filter hit); **PTX** (*Parallel Thread Execution*, NVIDIA GPU assembly); **SM** (*Streaming Multiprocessor*, GPU core cluster, or *Schirokauer Map* in NFS); **SMEM** (*Shared Memory* inside a GPU block); **WarpSpec** (`15+1` GPU warp specialization); **CIOS** (*Coarsely Integrated Operand Scanning*, multi-limb Montgomery multiplication); **Crandall prime** ($2^k - c$, fast modular reduction); **Kaliski / Pornin `divsteps`** (binary extended-GCD modular inversion); **CTZ** (*Count Trailing Zeros*, bit-scan accelerating binary GCD steps); **XGCD** (*Extended Greatest Common Divisor*, with `half-XGCD` splitting wide Euclidean steps); **GLV** (*Gallant–Lambert–Vanstone*, 6-fold curve symmetry); **CRT / NTT** (*Chinese Remainder Theorem / Number-Theoretic Transform*); **STNFS / SexTNFS** (*Special / Sextic Tower Number Field Sieve*); **QPA** (*Quasi-Polynomial Algorithm*); **LLL** (*Lenstra–Lenstra–Lovász* lattice reduction); **3LP** (*Three-Large-Prime* NFS cofactoring); and **RFC 9380 (SSWU / SVDW / TI)** (*hash-to-curve standards*).

---

## 1. Low-Latency Midnight Submission Pipeline (`runner/fastpath.py`, `runner/daily.py`, `runner/derive_q.py`)

On `ecdlp.live` (`v4.15.1+`), wall-clock `solveMs` is stamped on POST body arrival at the receiving Cloudflare edge Worker. Winning sub-second curves is therefore a distributed systems latency problem:

1. **Hedged Multi-Source `drand` Acquisition (`fastpath.Beacon`):**
   - Calibrates local clock skew against SNTP (`measure_ntp_offset()` in `Run.calibrate_clock()`, resolving DNS before recording `t1` and supporting IPv6) and passes `clock_offset_s` to `Beacon(round, t0, clock_offset_s=...)`.
   - Races two independent paths in parallel and accepts the first valid beacon:
     1. **libp2p GossipSub (`tools/drand_pubsub`):** Connects to `drand` `quicknet` relays (`D=14, Dlo=8, Dhi=20`), cryptographically verifies the BLS12-381 `bls-unchained-g1-rfc9380` signature via `gnark-crypto`, and emits JSON over stdout. Opt-in `-optimistic` emits `verified:false` on protobuf decode and `verified:true` asynchronously after pairing verification.
     2. **Hedged HTTP/TLS Relays:** Pre-opens persistent TLS sockets (`Warm`) at `T-20s`, re-warms at `T-2s`, parks 3 early GETs on `api2.drand.sh` (`-80/-30/+20 ms`), and fires 4 `5 ms`-staggered polls across `drand.cloudflare.com`, `api.drand.sh`, `api3.drand.sh`, and `ecdlp.live` (`/api/overview`), sanity-checking `round` and `randomness == sha256(signature)`.
   - **34-Curve RFC 9380 Derivation (`runner/derive_q.py` + `runner/ecdlp.py`):** Supports 30 SHA-256 prime/GLV/pairing curves (`SSWU`/`SVDW`), 2 SHA-512 supersingular curves (`ss-512`, `ss-512-trapdoor`, `L=96`), and 2 characteristic-3 curves (`char3-97`, `char3-163`, $\mathbb{F}_{3^m}$ `TI_RO_` + char-3 ECDSA).
   - **Latency-Ordered `DERIVE_ORDER` Dispatch (`runner/daily.py`):** A single dispatcher hashes the round message once and signals curves fastest-first (`ecdlp-36 -> ss-36 -> ...`) so tiny curves never wait behind heavy curves on the Python GIL.
2. **Coalesced TLS POST & Pre-Computed Signing (`_FastHTTPS` + `Prep`):**
   - Sets `TCP_NODELAY=1` and coalesces HTTP headers + JSON body into one `send()` buffer; pre-computes $k$, $R=kG$, $r=R_x \bmod n$, and $k^{-1} \bmod n$ before `T0`.
3. **Runtime Jitter Elimination & Persistent `--serve` / `--curve-cmd` Dispatch:**
   - Sets `sys.setswitchinterval(1e-4)` and disables GC across `T0`.
   - `PreServer` supports `small`, `pre80`, `pre96`, `bn96_cc --serve`, `char3-97/163 --serve` (parsing `[SERVE] ready` + `SOLVED 0x...`), `ss-128 --serve`, `ss-192..320 serve`, `mnt4-126 serve`, `mnt6-124 serve`, `cp3-240 --serve`, or any custom `--curve-cmd CURVE=CMD`.
4. **Multi-Machine `409` Prevention (`ECDLP_STAGGER`):**
   - Delays backup runner POSTs via `ECDLP_STAGGER` so a slower region never commits first and triggers `409` against a faster primary's edge timestamp.

---

## 2. Blackwell (`sm_120`) CUDA Microarchitecture (`solvers/pre80/pre80.cu`)

`pre80.cu` implements Bernstein–Lange precomputed Pollard's rho over $p = 2^{80} - 65$ (`a = -3`, negation map $\pm P$). On a single live 600 W RTX 5090, legacy `k_serve80<4,0>` reached **`60.32 Gsteps/s`** (`--T 87040 --W 4`), while the default `15+1` WarpSpec kernel (`k_serve80_ws`) reached **`70.69 Gsteps/s`** (`--T 81600 --W 8`). Note that `k_serve80_ws` activates only when `PRE80_WS=1` (default), `T % 480 == 0`, and `W in {4, 6, 8}` (e.g. `--T 81600 --W 8`); `--T 87040 --W 4` falls back to legacy `k_serve80` because `87040 % 480 != 0`.

- **3×32-Bit Inline PTX Crandall Arithmetic:** `fmul` uses `mul.lo`/`mad.lo.cc`/`madc.hi.cc` + `__funnelshift_r` + 5-IMAD folding ($2^{80} \equiv 65 \pmod p$); `fsqr` uses a 6-product squaring.
- **Product-Tree `block_inv80` + Kaliski `kinv_t`:** 128-thread block-cooperative batch inversion (4 dependent `fmul`s instead of 8) paired with binary extended-GCD Kaliski inversion.
- **First-Passage Queueing & 12-Byte Sidecar:** Pre-stored `(full_x, scalar)` sidecar (`pre80.bin.sidecar`) verifies all 80 bits of `x` in 50 ns RAM lookup and skips table-trail CPU replay (`~50 ms -> ~6 ms` mean; `67.5 ms` mean `selftest` across 8× RTX 5090).

---

## 3. Heavy Prime & Pairing Curves (`bn-96`, `eccp-109`, `ecdlp-96`, `prime_mid`)

- **`bn-96` (`solvers/bn96/`):** Ships both `bn96_cc` (a zero-table C++20 `G_T` cyclic-correlation solver using 12-fold Frobenius, $\le 14$-mul Kummer eigenbasis, $5 \times 50\text{b}$ Explicit-CRT NTT, and signed-digit comb, targeting sub-100 s solves matching `zkgbo` / `mjos` / `odinfree`) and the legacy 6-fold GLV CUDA walker `rho109` (`-DW109_R96`, `21.54 Gs/s` on 600 W RTX 5090). Unified `W109` host C code lives in [`solvers/common/w109/`](../solvers/common/README.md).
- **`eccp-109` & `secp112r1` (`solvers/eccp109/`):** Radix-$2^{29}$ 4-limb CIOS Montgomery CUDA walker (`-DW109_R116`, `--no-a --ws`) paired with a 256-bit Blocked Bloom Filter (`pre_eccp109_114p_8g.bf`, `8.0 GiB`, `113.99 Psteps`, `0.0386%` FPR) and `hitwatch109` (`fastinv109.h`, `10.4×` faster Kaliski-CTZ replay). Won `2027-01-01` AT #1 in **`50m 09s`** ([proof #4367](https://ecdlp.live/proof/4367), `jeff_gunnar`, `32× RTX 5090` + `110.82P` table).
  - **Blackwell `sm_120` `15+1` WarpSpec (`WS109_K_REG=3`, live GPU-benchmarked):** **`32.67 Gsteps/s`** at `500 W` (`35.45 Gsteps/s` at `600 W` on earlier tuning), **`+33.4–33.9%`** over `coop` (`24.41 G/s`), `0` spills; `secp112r1` hits **`32.13 G/s`** (`500 W`).
  - **Negative ablations:** Splitting `MX`/`MY` with `L1::no_allocate` lost `-14.1%` (`29.74 -> 25.56 G/s`); shrinking `B_BANK` (`b3`/`b4`) or forcing `2 CTAs/SM` (`152 B` spills) lost `15–23%`.
- **`ecdlp-96` (`solvers/pre96/`, live GPU-benchmarked + host-verified):** Word-aligned `3×32` PTX Crandall ($p = 2^{96}-17$) `fe32` + `15+1` WarpSpec (`59.24 Gsteps/s` on 600 W RTX 5090, `2.08×` over `28.42`); `hosttest96` (`313,232` checks) and `formal/verify_field_ptx.py` pass with `-Wall -Wextra -Werror` enforced in CI.
- **`prime_mid` (`solvers/prime_mid/`):** `curve125_ws.cu` achieves **`44.23–44.45 B raw/s`** (`600 W` RTX 5090, live GPU-benchmarked) with `nj == j` look-ahead 2-cycle rejection (`0` 2-cycles vs `394` baseline). For `secp144k1`, `p160`, `bn-160`, and `p192` (excluding `eccp-131`), `prime_mid_field.hpp` and `prime_mid_glv.hpp` provide host-verified `32`-bit Crandall/Solinas/Montgomery limbs, Pornin `divsteps` inversion, and GLV-6 canonicalization, wired into the `15+1` WarpSpec kernel in `prime_mid_rho.cu` (`nvcc`-CI-compiled; live RTX 5090 benchmark pending).

---

## 4. Pairing, Characteristic-3, and NFS Solvers

- **`ss-128` (`solvers/ss_128/`) & `ss_k2` (`solvers/ss_k2/`):** Upgraded with C++20/GMP native acceleration (`libss128_fast` for Tate pairing, batch `t2_compress`, 2D Gauss lift, and `SS128FB1` remainder-tree stripping; `libss_k2_fast` for GMP 4D LLL + in-memory $C_2$ lookup + in-process special-q descent replacing `las_cpu` subprocess startup overhead across `ss-192..320`), while keeping pure-Python fallbacks and `--serve`/`serve` contracts verbatim.
- **`char3-97` / `char3-163` (`solvers/char3/`):** `char3-163` Layer 1 now computes `(r1, t1)` inline in a single half-XGCD pass (eliminating double XGCD replay on candidate hits), checks Frobenius smoothness degrees descending (`20..11`) for early rejection, and exposes `--l1-window-ms` and `--fast-cost` tuning flags alongside `--serve`.
- **`cp3-240` (`solvers/cp3_240/`):** `las_cpu --serve` keeps factor-base tables resident across special-q queries, and optional C++/GMP `libcp3_fast` accelerates Stage-5A 6D LLL.
- **`bls12-184` (`solvers/bls12_184/`) & `bn-128` (`solvers/bn128_cc/`):** `bls12_184_cc` now runs the full out-of-core Freeze-and-Stream (`CAND_730B_P20` `8×50b` Hoeffding CRT, `Rader-7/13/37`, `FrozenShard10`, `O_DIRECT` + `io_uring`) engine (`run`, `--dry-run`, `io_bench`) matching `bn128_cc` (`solvers/bn128/` is preserved as the earlier rational-series prototype).
- **`mnt4-126`, `mnt6-124`, `mnt6-159`, `bwc_gfr`:** Phase-B STNFS/SexTNFS descent solvers (`mmap_descent/` + `convert_table` for `mnt6-124`, `H=32` 3-tier `Mp2d14` sieve + `cofac128` for `mnt6-159`, and column-slabbed `U192`/`U384` Block Wiedemann in `bwc_gfr`).

### Why Naive 3LP NFS Estimates Lie (Empirical Joint-Tuple Cliff)

On `ss-384` (`Even(4,2)`, `I=16`, `mfb0=98, mfb1=112`), fixed norm caps anti-correlate large primes (`P(#non-q >= 2^30 == 0)` is `3.24%` vs `10.03%` Poisson). At Checkpoint A (`227.2M` unique relations), `filter_ss384` returns `after_purge=0`; exact empirical joint-tuple 2-core simulation shows a sharp **first-order cliff** at **`R_uniq ~ 1.02B–1.10B`**. Always run empirical joint-tuple 2-core checks (`estimate_ss384.py`) on real shard output before scaling a 3LP NFS campaign.
