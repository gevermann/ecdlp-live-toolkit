# Architecture & Performance Engineering

This document details the systems engineering, networking, and GPU microarchitecture techniques behind `ecdlp-live-toolkit`.

---

## 1. Low-Latency Midnight Submission Pipeline (`runner/fastpath.py`, `runner/daily.py`)

On `ecdlp.live` (`v4.15.1+`), wall-clock `solveMs` is stamped on POST body arrival at the receiving Cloudflare edge Worker before D1 persistence. Winning sub-second curves is therefore a distributed systems latency problem:

1. **Hedged Multi-Source `drand` Acquisition (`fastpath.Beacon`):**
   - Calibrates local clock skew against Cloudflare/Google SNTP (`measure_ntp_offset()` in `Run.arm_beacon()`, resolving DNS before recording `t1` and supporting IPv6) and passes `clock_offset_s` to `Beacon(round, t0, clock_offset_s=...)`.
   - Races two independent paths in parallel and accepts the first valid beacon for the target round:
     1. **libp2p GossipSub (`tools/drand_pubsub`):** Connects to `drand` `quicknet` relays with raised mesh degree (`D=14, Dlo=8, Dhi=20`), cryptographically verifies the BLS12-381 `bls-unchained-g1-rfc9380` signature via `gnark-crypto`, and emits JSON over stdout. Default mode verifies synchronously before emit; an opt-in `-optimistic` flag emits `verified:false` on protobuf decode and emits `verified:true` asynchronously after BLS pairing (`~0.49 ms`).
     2. **Hedged HTTP/TLS Relays:** Pre-opens persistent TLS sockets (`Warm`, with cached `getaddrinfo` addresses) at `T-20s`, re-warms at `T-2s` without teardown, parks 3 early GETs on `api2.drand.sh` (`park_offsets=(-80, -30, +20) ms` + `i * 2 ms` per-relay skew = `-78/-28/+22 ms`), and fires 4 `5 ms`-staggered polls (`offsets=(+135, +140, +145, +150) ms` + `i * 2 ms` per-relay skew, `20 ms` re-poll cadence) across `drand.cloudflare.com`, `api.drand.sh`, `api3.drand.sh`, and `ecdlp.live` (`/api/overview`). These responses are trusted via TLS and only sanity-checked (`round` match and `randomness == sha256(signature)`); they are **not** BLS-verified. A forged beacon could only make the runner solve the wrong key, since the server derives the real one.
   - **Latency-Ordered `derive_q` Dispatch (`runner/daily.py` `DERIVE_ORDER`):** A single dispatcher wakes on `Beacon.ev`, computes the round message once, and derives/signals curves in strict speed priority (`ecdlp-36 -> ss-36 -> ecdlp-52 -> ss-52 -> ss-68 -> ecdlp-64 -> ecdlp-80 -> mnt4-126 -> mnt6-124`) so sub-millisecond curves do not contend on the GIL with heavy curves.
2. **Coalesced TLS POST (`_FastHTTPS`):**
   - Sets `TCP_NODELAY=1` and coalesces HTTP headers + JSON body into a single `send()` buffer to avoid Nagle + 40 ms Linux delayed ACK on split header/body POSTs.
3. **Pre-Computed ECDSA Signing (`Prep`):**
   - Generates the nonce $k$, $R = kG$, $r = R_x \bmod n$, and $k^{-1} \bmod n$ before `T0`. Once `d` is recovered, signing is a single modular multiply (`~0.01 ms`).
4. **Python Runtime Jitter Elimination:**
   - Sets `sys.setswitchinterval(1e-4)` (100 µs GIL round-robin) and calls `gc.collect(); gc.freeze(); gc.disable()` right before `T0` to eliminate GC pauses on the hot path.
5. **Multi-Machine `409` Prevention (`ECDLP_STAGGER`):**
   - Because Cloudflare D1 is single-primary (US-East) and first-committer-wins, running two machines on the same handle & curve allows a US backup to commit ahead of an EU primary and discard the EU primary's faster edge timestamp with `409`. Clean per-curve ownership + `ECDLP_STAGGER` (delay the backup's POST) prevents self-`409`s.

---

## 2. Blackwell (`sm_120`) CUDA Microarchitecture (`solvers/pre80/pre80.cu`)

`pre80.cu` implements Bernstein–Lange precomputed Pollard's rho over $p = 2^{80} - 65$ (`a = -3`, negation map $\pm P$) and reaches **`60.32 Gsteps/s`** in `bench` on a single RTX 5090 at `--T 87040 --W 4` (600 W card, idle box). `build` is a different workload (it also detects and writes DPs) and runs at `27.9 Gs/s` per GPU at `T=65536, W=4`, vs `17.8 Gs/s` at `W=8`:

### 2.1 3×32-Bit Inline PTX Crandall Arithmetic
- Field elements are represented as 3×32-bit limbs `(a, b, c)` with $c < 2^{16}$.
- **`fmul`:** 3×3 schoolbook multiply using `mul.lo`/`mad.lo.cc`/`madc.hi.cc` with strict early-clobber (`=&r`) constraints, followed by funnel-shift (`__funnelshift_r`) split at bit 80 and 5-IMAD Crandall folding ($2^{80} \equiv 65 \pmod p$).
- **`fsqr`:** Dedicated 6-product PTX squaring (11 multiplies vs 18 in `fmul`), accelerating $\lambda^2$. The 91-op addition-chain `finv` (81 `fsqr` + 10 `fmul` for $p - 2 = 2^7(2^{73} - 1) + 61$) is no longer on the production path — `kinv_t` replaced it — and remains as the `fieldtest` reference.

### 2.2 Product-Tree `block_inv80` + Kaliski Inversion
- A 128-thread block (4 warps × 32 lanes) batches all `128 × W` walkers into a single block-cooperative Montgomery inversion.
- Lane `L` of warp 0 inverts the four values of threads `L`, `L+32`, `L+64`, `L+96` with a **product tree**: 2 dependent products up, one inversion, 2 down — `4` dependent `fmul`s instead of the `8` of a serial prefix chain.
- The single inversion is `kinv_t`, a **3×32-bit Kaliski** (binary extended-GCD) inversion in the swapped frame with a `2^-k mod p` fixup table, replacing the 91-op Fermat addition chain.

### 2.3 Zero-Spill Register Packing & GPU P0 Clock Keepalive
- Local prefix products `s_lpre[128 * W]` live in shared memory instead of registers.
- Per-walker `(off, len)` is bit-packed into one `u32` (12-bit `off` + 20-bit `len`, checking `len >= pr.maxlen` before wrap), and `Dx`/`Dy` are loaded only inside `__noinline__ restart_reg`, eliminating spills in `k_serve80<4, 0>` (0 B stack, 0 B spills; `--W 4` is the default for `serve`, `selftest`, `bench` and `build`).
- While `serve` waits on `stdin`, `poll(&pfd, 1, 50)` launches a tiny 1-block `k_keepalive80` kernel every 50 ms so NVIDIA boost clocks never drop to P8 idle before `T0`.

### 2.4 First-Passage Queueing Geometry (`T × W`)
With a `23.9 GiB` (`25.7 GB`) table ($N_T = 3.21\times 10^9$ entries, `DPB=16`, mean trail length $L = 65{,}536$), expected total steps to first collision is $\mu_{\text{coll}} = \frac{N/2}{N_T L} \approx 2.86\text{ Gsteps}$. With $K = G \cdot T \cdot W$ walkers across $G$ GPUs at aggregate rate $R$:

$$P(T_{\text{solve}} > t) = \exp\!\left(-\lambda\left(t - \frac{1 - e^{-\mu t}}{\mu}\right)\right), \quad \lambda = \frac{R}{\mu_{\text{coll}}}, \quad \mu = \frac{R}{K L}.$$

In the short-time regime ($\mu t \ll 1$), median solve time scales as $p_{50} \propto \sqrt{K} / R$ (independent of $L$ for fixed $N_T$). Over-parallelizing (`T=87040, W=8`, 696k walkers/GPU) inflated the DP-arrival transient (`667 ms` on 4 GPUs) on the earlier kernel, whereas under-parallelizing (`T=21760, W=4`, 1 block/SM) exposes the `block_inv80` barrier stall (`8.37 Gs/s`). On RTX 5090 (170 SMs), **`--T 87040 --W 4`** (`60.32 Gs/s` in `bench`, 4 blocks/SM) minimizes $\sqrt{K}/R$, giving **`67.5 ms` mean** in `selftest` over 40 random solves (synthetic keys, warm GPUs, sidecar present) across 8× RTX 5090s. The `148 ms` previously quoted here was the earlier kernel without a sidecar. The best live solve so far is `701 ms` wall-clock / `230 ms` compute; live runs add beacon fetch, Q derivation, cold-start and network time.

### 2.5 12-Byte `(full_x, scalar)` Sidecar (`~50 ms → ~6 ms` Replay)
- Standard `pre80.bin` stores 8 bytes/entry (`(mid32 << 32) | id`). Because walkers hit table trails in proportion to trail length (size-biased mean $2L \approx 131\text{k}$ steps), replaying the table trail on CPU takes ~45–60 ms (up to ~150 ms p99).
- `BUILD_MODE=1` tracks the exact 80-bit scalar `a mod N` on GPU (via `fadd_n` / `fneg_n` in L2 cache, verified against host `replay()` on spot checks, adding zero instructions to `BUILD_MODE=0` `serve`).
- `finalize` emits a parallel `pre80.bin.sidecar` (`12 bytes/entry`: 80-bit `a` + the remaining 8 bits of `x` not in `pre80.bin`, sorted in lockstep with `tent[]`).
- At solve time, `serve` performs a single 50 ns RAM read `h_side[pos]` to verify all 80 bits of `x` (instant false-hit rejection) and recover `L` directly — only the short Q-walker trail (`~6 ms` mean) needs host replay.

---

## 3. Heavy Curves (`bn-96` & `eccp-109`)

- **`bn-96` (`solvers/bn96/`):** Exploits the 6-fold GLV + negation equivalence class ($a=0$, $3 \mid (p-1)$, $3 \mid (n-1)$) with 3-limb PTX CIOS Montgomery arithmetic (`-DW109_R96`), deferred `(A0, A1)` scalar accumulation, GPU start-point init, and `--wait-target` pre-loaded RAM table (`dpserver109`).
- **`eccp-109` (`solvers/eccp109/`):** Radix-$2^{29}$ 4-limb CIOS Montgomery CUDA walker (`-DW109_R116`, with inline PTX scalar mod-$n$ and CTZ-BGCD inversion, `~10.0 Gs/s` / RTX 5090) paired with a **1 GiB 256-bit Blocked Bloom Filter** (`dpfilter109.h`, `mkfilter109.c`):
  - For a `21.8 Psteps` (`649M` DP) table, `mkfilter109` packs all keys into a 1 GiB filter (`1024 MiB`, 32-byte blocks) with a measured `0.33%` false-positive rate, checked directly on the worker host (`--filter table_21p.bf`). It emits `FILTER_HIT` lines on stdout for external DP shippers while still recording local `.dp` files, so only ~0.3% of non-matching DPs need to be shipped. (Like any Bloom filter it has no false negatives, so no real table hit is dropped.)

---

## 4. Pairing, Characteristic-3, and NFS Solvers

- **`mnt4-126` (`solvers/mnt4_126/`):** Phase-B STNFS descent (8D LLL, GMP Bernstein smoothness, 4D special-Q sieve, CUDA/Metal Stage-5A scoring).
- **`mnt6-124` (`solvers/mnt6_124/`):** Phase-B SexTNFS descent (CUDA 6D special-Q sieve, shared `rho_cuda.cu` batch Pollard's rho, GMP verification).
- **`ss-128` (`solvers/ss_128/`):** Supersingular $k=2$ (128-bit) Tate-pairing + $T_2(\mathbb{F}_p)$ 2D Lagrange–Gauss lift solver.
- **`char3-97` / `char3-163` (`solvers/char3/`):** Characteristic-3 QPA + Block Wiedemann / Block CG solvers (see [solvers/char3/README.md](../solvers/char3/README.md)).
- **`bls12-184` (`solvers/bls12_184/`):** C++20 orbit-batch + 4-step 62-bit NTT solver (see [solvers/bls12_184/README.md](../solvers/bls12_184/README.md)).
- **`cp3-240` (`solvers/cp3_240/`):** Reusable 2D Conjugation NFS CPU/CUDA v4 siever and Colab/HF runner (see [solvers/cp3_240/README.md](../solvers/cp3_240/README.md)).
- **`ss512_trapdoor` (`solvers/ss512_trapdoor/`):** Structural & hidden-SNFS trapdoor scanner covering `ss-512-trapdoor` and Vault curve `robinson-1` (`ss-512-j0`).
