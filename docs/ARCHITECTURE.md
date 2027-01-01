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

`pre80.cu` implements Bernstein–Lange precomputed Pollard's rho over $p = 2^{80} - 65$ (`a = -3`, negation map $\pm P$). Its legacy `k_serve80<4,0>` kernel reached **`60.32 Gsteps/s`** in `bench` on a single RTX 5090 at `--T 87040 --W 4` (600 W card, idle box); PR #100's default `15+1` WarpSpec kernel (`k_serve80_ws`) reaches **`70.69 Gsteps/s`** at `--T 81600 --W 8` (see §5). `build` is a different workload (it also detects and writes DPs) and runs at `27.9 Gs/s` per GPU at `T=65536, W=4`, vs `17.8 Gs/s` at `W=8`:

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

In the short-time regime ($\mu t \ll 1$), median solve time scales as $p_{50} \propto \sqrt{K} / R$ (independent of $L$ for fixed $N_T$). Over-parallelizing (`T=87040, W=8`, 696k walkers/GPU) inflated the DP-arrival transient (`667 ms` on 4 GPUs) on the earlier kernel, whereas under-parallelizing (`T=21760, W=4`, 1 block/SM) exposes the `block_inv80` barrier stall (`8.37 Gs/s`). On RTX 5090 (170 SMs), **`--T 87040 --W 4`** (`60.32 Gs/s` in legacy `k_serve80<4,0>` `bench`, 4 blocks/SM) minimized $\sqrt{K}/R$, giving **`67.5 ms` mean** in `selftest` over 40 random solves (synthetic keys, warm GPUs, sidecar present) across 8× RTX 5090s. The `148 ms` previously quoted here was the earlier kernel without a sidecar. The best live solve so far is `701 ms` wall-clock / `230 ms` compute; live runs add beacon fetch, Q derivation, cold-start and network time.

### 2.5 12-Byte `(full_x, scalar)` Sidecar (`~50 ms → ~6 ms` Replay)
- Standard `pre80.bin` stores 8 bytes/entry (`(mid32 << 32) | id`). Because walkers hit table trails in proportion to trail length (size-biased mean $2L \approx 131\text{k}$ steps), replaying the table trail on CPU takes ~45–60 ms (up to ~150 ms p99).
- `BUILD_MODE=1` tracks the exact 80-bit scalar `a mod N` on GPU (via `fadd_n` / `fneg_n` in L2 cache, verified against host `replay()` on spot checks, adding zero instructions to `BUILD_MODE=0` `serve`).
- `finalize` emits a parallel `pre80.bin.sidecar` (`12 bytes/entry`: 80-bit `a` + the remaining 8 bits of `x` not in `pre80.bin`, sorted in lockstep with `tent[]`).
- At solve time, `serve` performs a single 50 ns RAM read `h_side[pos]` to verify all 80 bits of `x` (instant false-hit rejection) and recover `L` directly — only the short Q-walker trail (`~6 ms` mean) needs host replay.

---

## 3. Heavy Curves (`bn-96` & `eccp-109`)

- **`bn-96` (`solvers/bn96/`):** Exploits the 6-fold GLV + negation equivalence class ($a=0$, $3 \mid (p-1)$, $3 \mid (n-1)$) with 3-limb PTX CIOS Montgomery arithmetic (`-DW109_R96`), deferred `(A0, A1)` scalar accumulation, GPU start-point init, and `--wait-target` pre-loaded RAM table (`dpserver109`).
- **`eccp-109` (`solvers/eccp109/`):** Radix-$2^{29}$ 4-limb CIOS Montgomery CUDA walker (`-DW109_R116`, with inline PTX scalar mod-$n$ and CTZ-BGCD inversion) paired with a **256-bit Blocked Bloom Filter** (`dpfilter109.h`, `mkfilter109.c`):
  - The current published table on HF (`pre_eccp109_114p_8g.bf`, `113.99 Psteps` / `3.397B` DPs: `414` `table_mode=1` shards incl. `jok2000`'s `70.93 Psteps` MIT contribution + `112` solved `2026-12-11` shards from [proof #4322](https://ecdlp.live/proof/4322) + `32` solved `2027-01-01` shards from [proof #4367](https://ecdlp.live/proof/4367)) uses an **8.0 GiB** filter (`--log2-mb 13`, `20.23` bits/key) with a measured **`0.0386%` false-positive rate** (`0/140,032` FN), checked directly on the worker host (`--filter pre_eccp109_114p_8g.bf`). Legacy filters remain on HF (`pre_eccp109_110p_8g.bf`: `8.0 GiB`, `110.82 Psteps`, `0.0330%` FPR; `pre_eccp109_merged.bf`: `4.0 GiB`, `92.72 Psteps`, `0.439%` FPR; `pre_eccp109_21p.bf`: `1.0 GiB`, `21.8 Psteps`, `0.33%` FPR). It emits `FILTER_HIT` lines on stdout for external DP shippers while still recording local `.dp`/`.dp16` files, so only `~0.039%` of non-matching DPs need to be checked against the shards. (Like any Bloom filter it has no false negatives, so no real table hit is dropped.)
  - **Fast collision replay (`hitwatch109`, `fastinv109.h`, PR #110):** Replaces Fermat `w109_mpow(p - 2)` inversion during CPU `.dp16` replay with multi-bit CTZ Kaliski almost-Montgomery-inverse (`u64` fast path, `3.26M inv/s` vs `0.57M/s` = **`5.74×`** on Apple Silicon; replayed the real `2027-01-01` `78,162,897`-step online trail in **`24.61s`** = **`10.4×`** faster than `~4m 15s`). Mixed `.tbl`/`.dp` shards resolve in `< 1 ms` via short-lived `open`/`pread`/`close`, and non-`--no-a` `rho109` emits `a_lo`/`a_hi_s` on `FILTER_HIT` so the online trail is also skipped in `0 ms`.

### 3.1 Blackwell (`sm_120`) `15+1` Double-Buffered WarpSpec (`k_pwalk_ws_noa_109`, PR #93/#108)

The opt-in `--ws` / `PRE_WS=1` kernel in `solvers/eccp109/src/rho109.cu` preserves **bit-exact `-DW109_R116` walk parity** with `walk109.h` and the published `113.99 Psteps` / `110.82 Psteps` / `21.8 Psteps` HF Bloom filters (`step_digest = d5fededd6918362f`, `dpb = 25`, `step_bits = 13`, `r = 8192`) while reaching **`32.67 Gsteps/s`** on a single `500 W` RTX 5090 post-PR #108 (`WS109_K_REG=3`, **`35.449 Gsteps/s`** at `600 W` in PR #100 prior to #108; PR #93 was `30.24 G/s` at `500 W`, **`+23.4–23.9%`** over Kaliski `coop` `24.41–24.50 G/s`).

**Key microarchitectural lessons:**
- **Consumer Blackwell `sm_120` caps dynamic SMEM at `99 KiB` (`101,376 B`), NOT `227 KiB`:** Allocating `B_BANK = 7` (`W = 14`) with a naive `sh_comm[10]` buffer hits `100 KiB` and fails `cudaFuncSetAttribute` with `invalid argument`. Switching to a **2-phase `sh_comm[5]`** exchange fits cleanly at **`97.5 KiB`** on both `sm_89` and `sm_120`.
- **Prologue `bank=0` WAR barrier:** In a double-buffered `15+1` producer/consumer loop, the initial `bank=0` communication slot requires a named barrier (`d_bar_sync_named(grp + 1u, 96u)`) before `bank=1` reuses `comm_at(grp)`.
- **Fused excess-borrow `4×29b` PTX:** `d_msqr_sub2_p2_29` computes $a^2/2^{116} + 2p - x - m_x \in [0, 4p)$ and `d_mm_sub_p_29` computes $ab/2^{116} + p - y \in [0, 3p)$ directly inside the CIOS reduction loop, paired with PTX `sub.cc`/`subc.cc` in `d_f_sub4` and epoch-stamped streaming `ws_pol`.
- **Why interleaved `MXY` matters:** Putting `L1::evict_last` + `L2::evict_last` on the interleaved 256 KiB `(mx, my)` table keeps the hot half of each 32 B sector prefetched in L2.

**Measured RTX 5090 progression (`500 W`, `170` SMs, `r=8192`, `dpb=25`, `eccp-109`):**

| Variant | `Gsteps/s` | Delta vs `coop` | Regs / Spills | Notes |
|---|---:|---:|---|---|
| Baseline `coop` (`W=6`, `510×256`) | `24.405–24.497` | — | `66` / `224 B` stack | Kaliski almost-inverse + `__constant__ d_cN0` |
| WS v1 (`B_BANK=6`, `W=12`, C++ `d_mm_lazy`) | `25.318` | `+3.7%` | `96` / `0` | Double-buffered `15+1` WarpSpec |
| WS v2 (+ PTX `mul/mad.wide` + fused `sub2/sub_p`) | `29.742` | `+21.9%` | `100` / `0` | Epoch-stamped `ws_pol` streaming |
| WS v3 (+ PTX `sub.cc/subc.cc` in `d_f_sub4`) | `30.354` | `+24.4%` | `100` / `0` | Tighter borrow chain |
| WS v4 (+ `L1::evict_last` / `L2::evict_last` `MXY`) | `30.469` | `+24.8%` | `100` / `0` | Interleaved `MXY` stays resident |
| WS v5 — PR #93 (`B_BANK=7`, `W=14`, `sh_comm[5]`) | `30.238` (`28s`) | `+23.4–23.9%` | `102` / `0` | `97.5 KiB <= 99 KiB`; `secp112r1`: `29.860 G/s` |
| **WS v6 — shipped PR #108 (`WS109_K_REG=3`, `sh_comm[10]`)** | **`32.668`** (`+2.14%` vs `31.985` A/B) | **`+33.4–33.9%`** | **`116` / `0`** | `55.0 KiB <= 64 KiB` carveout (`~73 KiB` L1 for `MXY`); `secp112r1`: **`32.130 G/s`** (`+2.09%` vs `31.472`) |

**Negative ablations (what did *not* work):**

| Idea tested | Result | Why it lost |
|---|---|---|
| Split `MX`/`MY` with `L1::no_allocate` on `MY` | `29.74 → 25.56 G/s` (**`-14.1%`**) | Loses free 32 B L2 sector prefetch between `mx` and `my` |
| Shrink `B_BANK` (`b3` / `b4` vs `b6` / `b7`) | `25.35` / `28.41` vs `30.35–30.57 G/s` | Batch-inversion / barrier amortization dominates L1 footprint |
| Force `2 CTAs/SM` (`__launch_bounds__(512, 2)`, `64` regs) | `b4: 26.12`, `b3: 23.51 G/s` | Spills `152 B/thread` to local memory |
| `#pragma unroll 1` | `25.41` vs `25.62 G/s` | Higher regs (`108` vs `104`), worse ILP |
| L1 carveout `0%` / `50%` | `30.35` / `30.26` vs `30.47 G/s` | Default carveout already balances SMEM + L1 |

*(Diagnostic `r=256` WS v1 hit `28.92 G/s`, `+14.2%` vs `r=8192` WS v1 `25.32 G/s`, confirming the remaining ceiling vs tiny-table SMEM kernels is the 256 KiB `MXY` table required for `pre_eccp109_21p.bf` parity.)*

**`32× RTX 5090` projected time & cost (at measured `32.67 G/s` @ `500 W` post-PR #108, `$0.453/GPU-h` OD):**
- With `113.99 P` HF table (`pre_eccp109_114p_8g.bf`, `2.48 P` mean / `1.72 P` median online): **`39.5 min` mean (`27.4 min` median)**, **`~$9.54` mean**. (Previous `110.82 P` table won `2027-01-01` First Blood & AT #1 in **`50m 08.6s`**, [proof #4367](https://ecdlp.live/proof/4367), `jeff_gunnar`.)
- With legacy `21.8 P` HF table (`13.08 P` mean online, Exponential): `3.48 h` mean (`2.41 h` median), `~$50` mean (was `3.75 h` / `~$54` at PR #93's `30.24 G/s`).
- Fresh / no table (`21.27 P` mean, Rayleigh): `5.65 h` mean (`4.70 h` median), `~$82` mean (was `6.11 h` / `~$89` at PR #93's `30.24 G/s`).

### 3.2 `ecdlp-96` (`solvers/pre96/`, PR #94)

- **Word-aligned `3×32` PTX Crandall ($p = 2^{96} - 17$):** `fmul32` uses a 20-instruction pure 32-bit `mul.lo/hi` + `mad/madc` schoolbook 3×3→6 sequence (**zero `.reg .u64` declarations, zero extra temps**); `red1_32`, `crandall_fold96` Fold 3, `fadd32`, `fsub32`, and `kinv96_t`'s post-loop shift are all branchless without loading `P96_0..2`. Verified symbolically and via bit-exact simulator in `formal/verify_field_ptx.py` (live GPU throughput not yet re-benchmarked post-PR #94).
- **Fixed silent legacy fallback:** Default `build` (`T=262144, W=8, it=128`, `NW=2^21`) and `serve` (`T=130560, W=8`, `NW=1,044,480`) now satisfy `T % 128 == 0 && W in {4, 8}`, dispatching `pwalk32<8,2>` / `k_serve96_32<8,2>` instead of silently falling back to the legacy `4×24` Fermat kernel.

---

## 4. Pairing, Characteristic-3, and NFS Solvers

- **`mnt4-126` (`solvers/mnt4_126/`):** Phase-B STNFS descent (8D LLL, GMP Bernstein smoothness, 4D special-Q sieve, CUDA/Metal Stage-5A scoring).
- **`mnt6-124` (`solvers/mnt6_124/`):** Phase-B SexTNFS descent (CUDA 6D special-Q sieve, shared `rho_cuda.cu` batch Pollard's rho, GMP verification).
- **`ss-128` (`solvers/ss_128/`) & `ss_k2` (`solvers/ss_k2/`):** Supersingular $k=2$ Tate-pairing + $T_2(\mathbb{F}_p)$ 2D Lagrange–Gauss lift (`solve_ss128.py`) and unified `Even(4,2)` Conjugation NFS (`solve_ss_k2.py`). PR #94 upgraded both with:
  - Incremental `g_t` stepping (`1` `fp2_mul`/trial vs `fp2_pow`/trial) and Bernstein remainder-tree batch stripping (`50,767 trials/s` in pure Python on host).
  - Fixed **`C_2`-folded `OneMissTable`** keying (`("anti", p, r_lo)` vs `("one", p, r)`): previously a missing split prime $p \equiv 1 \pmod 4$ contributed *both* $(p, r)$ and $(p, p-r)$, giving `len(unknown) == 2` so `OneMissTable` never fired.
  - Incremental **Cohen Alg 2.6.7 Bareiss** Gram–Schmidt updates in `int_lll_4d` (`484.1 ms → 79.8 ms` = **`6.07×` speedup** across 500 64–256b congruence lattices, bit-exact).
  - Deferred smallest-prime-first `las_cpu` fallback in `Side1DescentCtx.find_vlog`.
- **`char3-97` / `char3-163` (`solvers/char3/`):** Characteristic-3 QPA + Block Wiedemann / Block CG solvers (see [solvers/char3/README.md](../solvers/char3/README.md)).
- **`bls12-184` (`solvers/bls12_184/`):** C++20 orbit-batch + 4-step 62-bit NTT solver (see [solvers/bls12_184/README.md](../solvers/bls12_184/README.md)).
- **`cp3-240` (`solvers/cp3_240/`):** Reusable 2D Conjugation NFS CPU/CUDA v4 siever and Colab/HF runner (see [solvers/cp3_240/README.md](../solvers/cp3_240/README.md)).
- **`ss512_trapdoor` (`solvers/ss512_trapdoor/`):** Structural & hidden-SNFS trapdoor scanner covering `ss-512-trapdoor` and Vault curve `robinson-1` (`ss-512-j0`).

### 4.1 Why Naive 3LP NFS Estimates Lie (Empirical Joint-Tuple Cliff)

A critical lesson from the `ss-384` and `cp3-240` campaigns:
- **Never trust independent-Poisson 2-core estimates for 3LP fixed-norm relations.** On `ss-384` (`Even(4,2)`, `I=16`, `mfb0=98, mfb1=112`), fixed norm caps anti-correlate large primes: `P(#non-q >= 2^30 == 0)` is **`3.24%`** vs `10.03%` Poisson, and `max_non_q <= 2^28` is **`0.43%`** vs `3.90%`.
- At Checkpoint A (`227.2M` unique relations, archived on Hugging Face), `filter_ss384` returned **`after_purge=0`**. Re-running an exact empirical joint-tuple 2-core estimator on real shard tuples revealed a sharp **first-order phase transition** around **`R_uniq ~ 1.02B–1.10B`**: `0.000%` survival below `1.0B`, jumping directly to `14%–30%`.
- Similarly, **`720-bit` `cp3-240`** requires `~253M–260M` unique rows (`~125.5M` archived on HF) vs only `29.8M` for `744-bit` `mnt6-124`, because dense Cocks–Pinch $p$ blocks Special-NFS (`S`) and prime $k = 3$ blocks Tower-NFS (`exTNFS`).
- Always run empirical joint-tuple 2-core simulation on real shard output *before* scaling past a small probe!

---

## 5. Full-Toolkit Optimization Summary (PRs #97, #98, #100, #103, #106, and `mnt4`/`mnt6`/`char3` PR)

All gains below were measured against clean baselines on Apple M6 (`arm64`), Xeon Gold 6530 (`AVX-512`), or a single rented RTX 5090 600W (`sm_120`, CUDA 12.8.1).

| Area / PR | Key Techniques | Verified Result |
|---|---|---|
| **Host, `drand_pubsub`, `field68`, `ss-128`/`ss_k2` (PR #97)** | `gnark-crypto` `PrecomputeLines`/`MillerLoopFixedQ`; `P_HI=12` `redc4` + odd-invariant Kaliski `div2k_68`; Jacobian Tate + batch `t2_compress` + half-EEA Gauss lift; persistent worker pools | `drand_pubsub`: `497.9 -> 314.0 µs` (**`1.59×`**); `field68` `invm` **`1.97×`** / `mulm` **`1.11×`**; `ss-128` Tate **`2.66×`**, `t2_compress` **`6.42×`**, `gauss_lift` **`2.58×`** |
| **Cyclic-Correlation NTT / GPU / Streaming (PR #98)** | Fused register/warp `L=256/512/1024` NTTs + in-place 3-axis convolution (`21 -> 15` transfers); Shoup `GenericDFTPlan`; `ExplicitCRT` 3/4-limb MAC; `bls12_256` 11×`<50b` plan | RTX 5090 `bn128_cc_gpu` `P=2^20` **`1.47×`**, `P=2^24` **`2.01×`** (`101.0%` STREAM), `P=2^25` **`2.36×`** (`97.3%` STREAM); Xeon `ExplicitCRT` **`1.90×`**; `bls12_184` tile **`1.54×`**; `bls12_256` `DP=20` **`4.93×`** smaller peak |
| **CUDA Prime Rho & `dpserver109` (PR #100)** | Generalized `15+1` WarpSpec (`pre80`, `pre96`, `bn96`) + `REG_META=1` (`eccp109`); `XOR`-butterfly 10-mul warp inv (`pre64`, `prime_mid_rho`); `__funnelshift_r` Crandall folds (`curve125_ws`); 64-FD LRU cache | RTX 5090 600W: `pre64` **`+5.3%`**, `pre80_ws` **`70.69 Gs/s` (`+30.1%`)**, `pre96_ws` **`59.24 Gs/s` (`2.08×`)**, `bn96_ws` **`21.54 Gs/s` (`2.54×`)**, `eccp109_ws` **`35.45 Gs/s` (`+4.6–5.0%`)**, `curve125_ws` **`44.23–44.45 B/s` (`+3.9–4.4%`)**, `prime_mid_rho` **`+15–86%`** |
| **`ss-384`, `bwc_u384`, `bm_hgcd`, `cp3_240`, `ss-512` (PR #103)** | `72 MiB` L2 column-slabbed 3-byte W=1 SpMV (`S=6`); 14-prime `k*2^26+1` Harvey lazy NTT; `mont768` + Granlund–Möller SMs & flat ingest (`filter_ss384`); `las_gpu` `gpu_route_rem` + stack fold; `--allow-even-side1` | RTX 5090 `bwc_u384` **`28.90–29.30 Gnz/s` (`1.98–2.00×`)**; Xeon `bm_hgcd` `poly_mul_raw` **`1.51×`**, `bm_hgcd` **`1.31×`**; M6 `filter_ss384` **`2.05×`** (`SHA256` parity); `ss-512` **`-1.34b`** option |
| **`mnt6-159` SexTNFS Pipeline (PR #106)** | Brent Pollard-rho + reciprocal `k_td128`; per-kernel `__launch_bounds__` (0 spills), `w5[5]` slice tightening, `MODE==3` `64K u32` single-pass SMEM emitter; work-stealing `u128` `cofac_ipc_159`; `C_6` SM shortcut + `sqr_fn` + dirty-queue merge | RTX 5090 `cofac128` **`1.51–1.56×`** eq-walk & **`3.5–6.7×`** `td128`; `sieve6d_h32_159` FULL **`+9.4%`**, HALF **`+31.9%`**, wall **`1.31×`** (`raw_hits=110,017,993`); M6 `cofac_ipc_159` **`~42.4×`** (`8T`), `algebra` **`10.5–12.4×`**, sparse merge **`1.43×`** |
| **`mnt4-126`, `mnt6-124`, `char3` (this PR)** | `bitlen` `rmod` + `mont_sqr128` (`rho_cuda.cu`); precomputed `tau/m7` `SplitPrime` (`stage5a`); 2-limb CIOS `descent6d.cpp`; `gf3_12::mod_qm1_fast` + `--serve` daemon (`char3-97/163`) | RTX 5090 `rho_cuda` **`1.074×`**, `stage5a_cuda` **`1.22×`**; M6 `descent6d` `fp_mul` **`9.53×`**, `fp_inv` **`25.60×`**; `char3-97 --serve` real solve `3.267 s` |
