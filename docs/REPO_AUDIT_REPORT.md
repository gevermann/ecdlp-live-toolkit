# Full-Repository Audit Report (`ecdlp-live-toolkit`)

**Audit Scope:** Complete repository across `runner/`, `tools/`, `tests/`, `docs/`, `.github/`, and all 22 `solvers/*` subdirectories (`private/`, `data/`, and `bin/` are local/gitignored and excluded from source edits; committed `data/bn96/*.manifest` preserved as a read-only compatibility constraint).
**Verification Policy:** Every bug, inconsistency, optimization, and algorithmic speedup reported below is backed by a concrete reproducer, regression test, compiler/static check, or reproducible benchmark executed on this repository. Unconfirmed candidates, intentional designs, and negative benchmark outcomes are documented separately in Section 4. CUDA-only `.cu`/`.cuh` changes that cannot be compiled without `nvcc` on macOS arm64 are isolated in Section 7 with zero unverified GPU runtime claims.

---

## 1. Executive Summary & Host Verification Environment

- **Host Environment:** macOS arm64 (Apple Silicon), Apple Clang `21.0.0` (`clang-2100.5.3.3`, C11/C++20), Go `go1.27.5 darwin/arm64`, Python `3.9.6` (stdlib floor) & Python `3.15.3`, GMP `6.3.0` (`/opt/homebrew`), Apple Metal framework. **`nvcc` / CUDA runtime: absent on host** (`which nvcc` -> not found; `ruff` also absent locally).
- **Outcomes Summary:**
  - **50+ verified bugs & inconsistencies** fixed across runner networking/lifecycle, Go GossipSub DNS/exit handling, small/medium prime walkers, STNFS/SexTNFS algebra & cofactoring, supersingular $k=2$ filtering/descent, `cp3_240`/`char3` sievers & descent, cyclic-correlation orbit/collision handling, and repository documentation/CI.
  - **4 candidate findings reclassified / negative results documented** (including `.dp16` intentional format omission and the `d_h = 5..9` LLL non-improvement in `ss384`).
  - **Key measured optimizations & algorithmic breakthroughs (sequential Gate 1 verification on Apple M6 arm64):**
    - `runner/derive_q.py`: **1.15×** all-12-curve A/B speedup (`1.431 ms -> 1.247 ms/round`; **`1.067 ms/round`** uncontended Gate 1 sequential), **1.41×–1.60×** on SVDW curves; latency-ordered `DERIVE_ORDER` dispatch speeds `ss-36` by **1.64×** under 9-curve contention.
    - `tools/drand_pubsub`: parallel `resolveDNSAddrs` (`3 * 120 ms -> 0.12 s`) and opt-in `-optimistic` async BLS12-381 emit (**7.31×** faster critical path in Gate 1: `488,646 ns -> 66,812 ns/op`).
    - `solvers/prime_mid`: Jacobian `ec_mul_jac` (**25.6×–34.3×** across all 6 curves vs affine `ec_mul_affine`); look-ahead `nj != j` walk eliminates **100% of 2-cycle traps** (`394 -> 0` in `curve125_replay bench-walk 512 11 4096`, boosting DP yield **3.69×** vs random baseline and **39.55×** vs linear `(j+1)G`).
    - `solvers/mnt4_126` & `solvers/mnt6_159` & `solvers/mnt4_298`: `Bernstein5BPool` reuse (**2.76×**), `fold_relation_phi6` root/ideal caching (**8.23×**), and `O_{K_2} = Z[(1+s)/2]` maximal-order STNFS norms on `mnt4-298` (**1.49×–1.52×** joint Dickman smoothness vs equal-count aspect-balanced `Z[s] d=196`; `4.47×` vs skewed square `Z[s] d=1`).
    - `solvers/ss384` & `solvers/ss512`: `polyselect_ss384.py` (**6.02×**, `3.786s` uncontended, byte-identical `ss384_stdjl43.poly`), `polyselect_ss512.py` (**9.53×**), `fast_res_even4_deg3` (**16.32×**), `filter_ss384.cpp` PQ Markowitz (**1.18×**).
    - `solvers/cp3_240` & `solvers/char3`: Cantor-Zassenhaus root finding in `init_split_sieve.c` (**75.7×** at `B1=80000`, `0.003s` selftest), Shoup/Harvey `Ntt60` (**11.6×** NTT / **4.83×** `poly_mat_mul_slice` / **1.99×** `pm_basis`, `precompute_fb_163 --test-only` `0.693s`), and 1-mul SpMV (**1.30×** on `char3-97`).
    - `solvers/bwc_gfr` & `solvers/bls12_256`: Domain-resident RNS/NTT `bm_hgcd_gfr_n` (**1.76×** at `n=4096`, **2.90×** at `n=8192`, scaling cleanly to `n=65536` in `3.2877s`) and Bluestein 5-smooth CRT + birthday-safe DP-folded storage model (`GCS-115b` DP20: `1.56 TB/tile`, `1,459 TB` peak, `E[FP]=0.50`, `2^67.49` tile-elems / `2^80.14` FFT+CRT ops vs `16.65 EB/tile` unfiltered).

---

## 2. Full-Repository Coverage Matrix

| Subsystem / Directory | Files Audited | Host Verification Executed | Status |
|---|---|---|---|
| `runner/` | `daily.py`, `fastpath.py`, `derive_q.py`, `ecdlp.py`, `drand_sweep.py` | `compileall`, stdlib imports, `tests/test_runner_lifecycle.py` (`19/19`), `tests/test_e2e_offline.py` | Verified |
| `tools/` | `check_tables.py`, `drand_pubsub/{main.go,main_test.go}` | `go build`, `go vet ./...`, `go test -v -skip TestHostTCPOnly ./...` (`8/8`; `TestHostTCPOnly` hits sandbox loopback `EPERM`), `test_runner_lifecycle.py` | Verified |
| `tests/` | `test_e2e_offline.py`, `test_table_lineage.py`, `test_runner_lifecycle.py`, `test_audit_regressions.py`, `test_mnt6_124.py`, `test_cuda_parity.py`, `test_bls12_184.py`, `test_cp3_240.py`, `test_cuda_e2e.sh` | All Python suites pass on Python 3.9.6 with stdlib only (`test_audit_regressions.py` `14/14` passing on both Python 3.9.6 & 3.15.3; `test_cp3_240.py` ported from `pytest` to `unittest`); `test_cuda_e2e.sh` audited by inspection (requires `nvcc`) | Verified (`.sh` `nvcc`-only) |
| `docs/`, `README.md`, `.github/` | `ARCHITECTURE.md`, `TABLES.md`, `UNBROKEN_SOTA.md`, `hall_of_fame_all.html`, `REPO_AUDIT_REPORT.md`, `README.md`, `.github/workflows/ci.yml` | Cross-checked against live sources; YAML validated | Verified |
| `solvers/small/` | `pre.c`, `pre64.cu`, `field68.inc` | `cc -O2 -Wall -Wextra -Werror` across all 6 `-DBITS`/`-DSS` variants + `selftest` (`BITS=36`, `SS=68`) + `test_e2e_offline.py` + `test_table_lineage.py` | Verified (`pre64.cu` `nvcc`-only) |
| `solvers/pre80/` | `pre80.cu`, `pre80.m`, `pre80.metal` | `clang -O3 -fobjc-arc -framework Metal -framework Foundation` compile + `pre80.m` `selftest` (`MAXLEN` & `Dx==nx` guards) | Verified (`pre80.cu` `nvcc`-only) |
| `solvers/pre96/` | `pre96.cu`, `pre96_host.inc`, `pre96_field32.cuh`, `field96_host.inc`, `hosttest96.c` | `make -C solvers/pre96 inccheck test` (`313,232 passed, 0 failed`) | Verified (`pre96.cu` `nvcc`-only) |
| `solvers/bn96/` | `src/{dpserver109.c,hosttest.c,walk109.h,rho109.cu,...}`, `submit_bn96.py` | `make -C solvers/bn96 test` (`W109_RBITS=96` & `128`, `w109_step_digest == 0x1929d69ab0c3a1e2`) + `-Werror` | Verified (`rho109.cu` `nvcc`-only) |
| `solvers/eccp109/` | `src/{dpserver109.c,hosttest.c,walk109.h,rho109.cu,rho109cpu.c,mkfilter109.c,dpfilter109.h}`, `Makefile` | `make -C solvers/eccp109 test` (`W109_R116` & `R=2^128` digest checks) + `-Werror` + `test_e2e_offline.py` | Verified (`rho109.cu` `nvcc`-only) |
| `solvers/prime_mid/` | `prime_mid.hpp`, `prime_mid_host.cpp`, `curve125_ws.cu`, `curve125_dp.hpp`, `curve125_replay.cpp`, `curve125_fleet.py`, `prime_mid_rho.cu` | `make -C solvers/prime_mid test` (`6/6` curves + `curve125_replay selftest` + `bench-walk`) | Verified (`.cu` `nvcc`-only) |
| `solvers/mnt4_126/` | `sieve_cpu.cpp`, `solve_mnt4.py`, `enrich_table.py`, `stage5a_metal.mm`, `rho_cuda.cu`, `fetch_table.py` | `make -C solvers/mnt4_126` (Metal + `NO_METAL=1`), `solve_mnt4.py selftest`, `tests/test_cuda_parity.py` | Verified (`rho_cuda.cu` `nvcc`-only) |
| `solvers/mnt4_298/` | `mnt4_298_algebra.py` | `python3 solvers/mnt4_298/mnt4_298_algebra.py selftest` | Verified |
| `solvers/mnt6_124/` | `descent6d.cpp`, `solve_mnt6.py`, `fetch_table.py` | `make -C solvers/mnt6_124`, `solve_mnt6.py selftest`, `tests/test_mnt6_124.py` | Verified |
| `solvers/mnt6_159/` | `collect_mnt6_159.py`, `merge_mnt6_159.py`, `cofac_ipc_159.cpp`, `cofac_bench_159.cpp`, `mnt6_159_algebra.py`, `sieve6d_h32_159.cu`, `cofac128_159.cu` | `make -C solvers/mnt6_159 test`, `mnt6_159_algebra.py all`, `collect_mnt6_159.py selftest`, `.phi6+.sm` E2E with `test_bwc_gfr` | Verified (`.cu` `nvcc`-only) |
| `solvers/ss_128/` | `solve_ss128.py`, `ss128_algebra.py` | `compileall`, `ss128_algebra.py` / `solve_ss128.py` unit checks | Verified |
| `solvers/ss_k2/` | `solve_ss_k2.py`, `ss_k2_curves.py`, `polyselect_ss_k2.py`, `filter_ss_k2.py`, `solve_mat_gfr.cpp` | `make -C solvers/ss_k2 test` (`solve_mat_gfr --selftest`, `ss_k2_curves.py`, `polyselect_ss_k2.py --verify-only`, `filter_ss_k2.py --selftest`, `solve_ss_k2.py unit-test`) | Verified |
| `solvers/ss384/` | `filter_ss384.{py,cpp}`, `polyselect_ss384.py`, `descend_ss384.py`, `verify_ss384_dlog.py`, `shard_ss384.py` | `make -C solvers/ss384 test`, `diff -u ss384_stdjl43.poly`, `descend_ss384.py bench-lll` | Verified |
| `solvers/ss512/` | `polyselect_ss512.py`, `.poly` files | `compileall`, `polyselect_ss512.py` selftest / search benchmark | Verified |
| `solvers/ss512_trapdoor/` | `scan_trapdoor.py`, tests | `python3 -m unittest discover -s solvers/ss512_trapdoor -v` (`6/6`) | Verified |
| `solvers/cp3_240/` | `las_common.h`, `las_cpu.cpp`, `las_gpu.cu`, `init_split_sieve.c`, `solve_cp3.py`, `colab_g4_supervisor.py`, `sieve_gpu_hf.py`, `run_hybrid.sh`, `Makefile` | `make -C solvers/cp3_240 test` (`las_cpu --self-test`, `test_gpu_emu`, `test_colab_g4_runner.py` `15/15`), `python3 tests/test_cp3_240.py` (`9/9`) | Verified (`las_gpu.cu` `nvcc`-only) |
| `solvers/char3/` | `block_wiedemann.hpp`, `lin_alg.hpp`, `lin_alg_block.hpp`, `gf3m.hpp`, `gf3_12.hpp`, `descent.hpp`, `descent_163.hpp`, `frob_rep*.hpp`, `precompute_fb_163.cpp`, `test_phase3.cpp` | `make -C solvers/char3 all test` (default + `-DNDEBUG -Wall -Wextra -Werror`) | Verified |
| `solvers/bls12_184/` | `bls12_184_cc.hpp`, `bls12_184_cc.cpp`, `bls12_184_cc_gpu.cu`, `ntt62.hpp`, `poly_crt.hpp` | `python3 tests/test_bls12_184.py --quick`, `bls12_184_cc selftest`, `ntt_bench` | Verified (`.cu` `nvcc`-only) |
| `solvers/bls12_256/` | `bls12_256_cc_plan.py` | `python3 solvers/bls12_256/bls12_256_cc_plan.py selftest` & `plan` | Verified |
| `solvers/bn128/` | `ntt62_gpu.cu`, `ntt62_gpu.cuh`, host tests | `make -C solvers/bn128 clean test` | Verified (`.cu`/`.cuh` `nvcc`-only) |
| `solvers/bn128_cc/` | `bn128_cc.cpp`, `bn128_cc_engine.hpp`, `bn128_cc_campaign.hpp`, `bn128_cc_stream.hpp`, `bn128_cc_gpu.cu` | `make -C solvers/bn128_cc clean test plan` | Verified (`.cu` `nvcc`-only) |
| `solvers/bwc_gfr/` | `bm_hgcd.hpp`, `test_bm_hgcd.cpp`, `test_bwc_gfr.cpp`, CUDA `.cu` files | `make -C solvers/bwc_gfr test` (`test_bwc_gfr` + `test_bm_hgcd` + `--bench`) | Verified (`.cu` `nvcc`-only) |

---

## 3. Verified Bugs & Inconsistencies Fixed

### 3.1 Runner, PubSub, Tools & Test Harness (M1 + M7)

| Location | Root Cause | Fix Implemented | Reproducer / Verification |
|---|---|---|---|
| `runner/daily.py:473-529`, `runner/fastpath.py:169-208` | `ping_one` mutated `w.timeout` unlocked and called `w.call` on `self.prep[c].conn`; `Run.go()` only joined for `1.5s`, allowing a stalled ping to race `submit()` on the same `HTTPSConnection`, and could still launch/race pings after early beacon wakeup. | Added `Warm._lock` and per-call `timeout` on `Warm.call` (restored in `finally`). `Run.go()` uses per-ping `st['lk']`, joins up to `min(now + 1.5, drop_t0 - 0.25)`, skips pings if beacon already arrived, and exposes `_detach_active_ping` so `submit()` detaches any in-flight ping while `ping_one` closes the detached socket. | `tests/test_runner_lifecycle.py` (`test_run_go_detaches_stalled_ping_and_orders_derive_q`) + `tests/test_audit_regressions.py` |
| `runner/daily.py:248-267` | `Run.arm_beacon()` instantiated `Beacon(round, t0)` without calibrating via `fastpath.measure_ntp_offset()`. | Added `Run.calibrate_clock()` cached on `self.clock_offset_s` (invoked in `setup()` and `arm_beacon()`), passing `clock_offset_s` to `Beacon`. | `test_run_http_empty_dict_and_arm_beacon_ntp` |
| `runner/daily.py:232-246, 329-400, 463-509` | `if body else None` turned `{}` into `None`; `submit()` dropped `Warm` for `self.http()` on `attempt > 1`; `http()` discarded `Retry-After` headers; `HTTPError` wasn't closed on `_http_call` (Python 3.15.3 `ResourceWarning`); `r['submission']` crashed on `200 {"ok":true}`; `time.time() > t0 + 15` ignored `clock_offset_s` & wall jumps; non-daemon solver threads could hang `SIGINT`. | Checked `if body is not None`; added `_http_call` returning `(status, json, headers)` with `e.close()` in `finally`; `submit()` reuses `Warm` across retries, honors `Retry-After` in both paths, guards `r.get('submission') or {}`, uses monotonic `deadline` and `cutoff_mono`, and spawns `daemon=True` solver threads joined in `0.2s` slices. | `test_run_http_empty_dict_and_arm_beacon_ntp`, `test_run_submit_*`, `tests/test_audit_regressions.py` |
| `runner/daily.py:157, 536-566` | `PreServer` overwrote caller `PRE80_METAL`; `refresh_table80` ignored `PRE80_TABLE` and wrote `.tmp` to `SSD_TABLES` (causing `EXDEV` on cross-filesystem `PRE80_TABLE`). | `PreServer` uses `os.environ.get('PRE80_METAL', ...)`; `refresh_table80` honors `PRE80_TABLE` and writes `Path(str(tbl) + '.tmp')` in the same directory/filesystem as `tbl`. | `test_preserver_metal_and_refresh_table80_env` |
| `runner/fastpath.py:28-50` | `_sntp_query` hardcoded `AF_INET` and resolved DNS inside `sendto()` after `t1 = time.time()`, biasing NTP RTT/offset. | Resolves `socket.getaddrinfo(server, 123, type=socket.SOCK_DGRAM)` before recording `t1` and iterates returned address families (supporting IPv6). | `test_sntp_query_dns_before_t1_and_ipv6` |
| `runner/fastpath.py:284-359, 448, 474`, `tests/test_runner_lifecycle.py:128` | Concurrent relay, rewarm, and pubsub threads appended to `self.trace` without holding `self.lk`. | Added `_record_trace()` under `self.lk`, guarded `rehearse()` reads under `b.lk`, and initialized `beacon.lk` in `test_beacon_run_closes_warm_on_error_and_cancel`. | `test_beacon_trace_protected_by_lock` |
| `runner/derive_q.py:50-65` | `fetch_drand(round)` did not verify `int(d["round"]) == round`. | Enforced `int(d["round"]) == round` so stale relay responses fail over. | `test_derive_q_fetch_drand_verifies_round` |
| `runner/ecdlp.py:29-33` | `Curve.on_curve(None)` raised `TypeError`. | Returns `True` for `None` (point at infinity). | `test_ecdlp_on_curve_infinity_and_registry_parity` |
| `runner/drand_sweep.py:34-58` | Early `connfail`/`err` returns in `probe()` leaked `Warm` sockets. | Wrapped `Warm` usage in `try ... finally: w.close()`. | `python3 -m compileall` + inspection |
| `tools/check_tables.py:82-96, 175-183` | Unconditionally adding `"pre64"` to `NON_CPU` would skip CPU `pre.c -DBITS=64`; without detection, CUDA `pre64.cu` would receive CPU thread count as `[dev]`. | Added `_is_cuda_pre64(exe)` inspecting usage text while preserving full checks for CPU `pre64`, and ensured `Popen` pipe cleanup. | `test_check_tables_cpu_vs_cuda_pre64` |
| `tools/drand_pubsub/main.go:158-219, 271-306, 401-496` | `resolveDNSAddrs` ran sequential 5s `LookupTXT` calls (up to 15s); `os.Exit(2)` skipped `defer h.Close()` / `cancel()`; `optSeen` needed a strict memory bound under single-round invalid-signature floods. | Parallelized DNS TXT lookups with bounded WaitGroup (`sem` 8) preserving host order; bounded `optSeen` at `4096` entries; extracted `run() int` called via `os.Exit(run())`. | `go test -v -skip TestHostTCPOnly ./...` (`TestResolveDNSAddrsParallel`, `TestBeaconProcessorSyncAndOptimistic`) |
| `tests/test_cp3_240.py` | Imported `pytest` (absent from stdlib-only environment, omitted from CI). | Ported to stdlib `unittest.TestCase` + `tempfile.TemporaryDirectory`. | `python3 tests/test_cp3_240.py` (`9/9` OK) |
| `docs/hall_of_fame_all.html:180-191`, `docs/ARCHITECTURE.md:11-18`, `README.md:75-100, 209-216`, `.github/workflows/ci.yml:18` | `fetch()` lacked `!r.ok` check; `ARCHITECTURE.md` omitted exact `arm()` offsets/NTP/dispatch details; `README.md` omitted `test_runner_lifecycle.py`, `test_audit_regressions.py` & new docs; `ci.yml` said `"9 curves"` instead of 12 and omitted newly ported stdlib tests. | Added `if (!r.ok)` status error in `hall_of_fame_all.html`; aligned `ARCHITECTURE.md`, `README.md`, `TABLES.md`, `UNBROKEN_SOTA.md`, and updated `.github/workflows/ci.yml` (`12 curves`, `test_audit_regressions.py`, `test_cp3_240.py`, `bls12_256`/`mnt4_298` selftests, `ss_k2`, `prime_mid`, `cp3_240`, `ss384`, `mnt6_159`, `test_cuda_parity.py`). | `python3 -m compileall`, `diff`, `tests/test_audit_regressions.py`, local execution of all CI commands |

### 3.2 Small & Medium Prime Solvers (M2)

| Location | Root Cause | Fix Implemented | Reproducer / Verification |
|---|---|---|---|
| `solvers/small/pre.c:192, 264-292, 325-355` | `build_worker` allowed `MAXLEN + 1` steps vs `replay()` (`s < MAXLEN`); `solve_worker` lacked `S.inf` retry; `fe_hex` accepted values `>= P` (wrapping `BITS=36/52`). | Aligned `build_worker` on `len[i] >= MAXLEN`; added `sample_non_inf_q_shift`; enforced `v < P` in `fe_hex`; aligned `h_replay` (`s < MAXLEN`) in `solvers/small/pre64.cu:118`. | `pre selftest` (`BITS=36`, `SS=68`, `BITS=64`, etc. under `-Wall -Wextra -Werror`) |
| `solvers/pre80/pre80.cu:135`, `pre80.m:49, 70-268`, `pre80.metal:90-140` | `replay()` used `s <= MAXLEN` vs `len >= pr.maxlen`; `pre80.metal` lacked `iszero(dd)` guard in `restart` and used `len > pr.maxlen`; `pre80.m` lacked Metal/malloc `NULL` checks. | Aligned `s < MAXLEN` in `pre80.cu` & `pre80.m`; added `iszero(dd)` DEAD guard and `len >= pr.maxlen` in `pre80.metal`; added `NULL`/buffer checks and `selftest` boundary checks in `pre80.m`. | `clang -O3 -fobjc-arc -framework Metal -framework Foundation -I solvers/pre80 solvers/pre80/pre80.m` |
| `solvers/pre96/pre96.cu:48-55, 267-274, 381-384, 518-521` | `pwalk32`/`k_serve96_32` `MAXLEN` check `(len_lo == 0 || pr.maxlen < 0x10000u)` skipped up to 65,535 steps past `pr.maxlen`; `restart`/`k_restart32` did not guard `Dx == nx` before inversion. | Added `len_lo == ((pr.maxlen + 1u) & 0xFFFFu)` trigger and `iszero(dd)` / `iszero32(dd)` DEAD guards before inversion. | `make -C solvers/pre96 inccheck test` (`hosttest96.c:140` `test_pre96_kernel_guards`, `313,232 passed`) |
| `solvers/eccp109/src/walk109.h:1131-1138` | `w109_step_digest` did not distinguish `#ifndef W109_R116` (`R=2^128`) from default `W109_R116` (`R=2^116`). | Mixed `0x128128ULL` **only** in `#ifndef W109_R116`, preserving `W109_R116` (`0xd5fededd6918362f`) and `W109_R96` (`0x1929d69ab0c3a1e2`) digests unchanged. | `make -C solvers/eccp109 test` & `make -C solvers/bn96 test` |
| `solvers/bn96/src/dpserver109.c:664-705, 849, 1004`, `solvers/eccp109/src/dpserver109.c:658-675, 822, 984` | `load_table` lacked `MAX_TABLES` bounds check and leaked `fd` on read/malloc failure; `poll_file` exited without closing `fd`; `cmd_serve` could leak `mem`/`buf` on partial allocation failure. | Added `MAX_TABLES` guard, `close(fd)` + `s->ntbl--` rollback on errors, `close(fd)` before `exit(4)`, and `free(mem); free(buf)` on OOM. | `make -C solvers/bn96` & `solvers/eccp109` (`-Wall -Wextra -Werror`) |
| `solvers/prime_mid/prime_mid.hpp:518-526` | `c.lam2` was left zero in `init_mont_constants` for GLV-6 curves (`secp144k1`, `bn160`). | Computed `c.lam2 = lam^2 mod n` when `c.has_glv6` is true. | `make -C solvers/prime_mid test` (`lam2 == lam^2 mod n`, `lam*lam2 == 1 mod n`, `phi^2(G) == lam2*G`) |

### 3.3 Pairing-Friendly STNFS / SexTNFS Solvers (M3)

| Location | Root Cause | Fix Implemented | Reproducer / Verification |
|---|---|---|---|
| `solvers/mnt6_124/descent6d.cpp:580-634`, `solve_mnt6.py:79-85` | `gmp_ecm_split` skipped prime powers `{2^13, 3^8, 5^5, 7^4, 11^3, 13^3}` whenever `pe > B1_limit` (`B1_limit <= 8000`). | Clamped `p^e <= B1_limit` per `B1_limit` without skipping primes `p <= B1_limit`; exported `mnt6_ecm_split_str`. | `tests/test_mnt6_124.py:269-278` (`1125899911766017 * 1125899906842679` at `B1_limit=1500`) |
| `solvers/mnt6_159/collect_mnt6_159.py:339-470`, `merge_mnt6_159.py:134-185` | `_match_dividing_ideal` failed for `val_exp >= 3` with multiple degree-1 ideals (`P_1^2 * P_2`) or `K_3` ideal factors on `f`-side (`Mp2d14`). | Implemented `_hensel_lift_root` + `_padic_val` matching with `2*tw` quadratic contribution and `root_cache`. | `collect_mnt6_159.py selftest` & `merge_mnt6_159.py` (`ab=(-20,-3,0,6,1,0)` & `ab=(-7,1,0,-49,0,1)`, `strict=True`) |
| `solvers/mnt6_159/cofac_ipc_159.cpp:191-204, 249-360` | `cmd_run` checked `lpb_g` without dividing `q_ell` out of `N_g` first. | Added `factor_g_with_q` dividing `q_ell` out of `N_g` before `factor_smooth` and reinserting `q_ell`. | `./solvers/mnt6_159/cofac_ipc_159 selftest` (`q_ell > 2^lpb_g`, `q_ell^2 | N_g`, `q_ell^3 | N_g`) |
| `solvers/mnt6_159/cofac_bench_159.cpp:330-420` | Unbounded `double` LLL loop in `lll_reduce_6x6` risked non-termination / precision loss for `q > 2^53`. | Switched `lll_reduce_6x6` to `__int128` with overflow guards and `MAX_LLL_ITER=2048`. | `cofac_bench_159` host `q > 2^53` selftest |
| `solvers/mnt4_126/sieve_cpu.cpp:424, 581`, `stage5a_metal.mm` | `u8` sieve accumulator wrapped mod 256; `eval_norms_u256` could overflow `i128` for `|u| >= 2^26`; `mnt4_pollard_rho128` backtrack loop lacked `d = 1;` reset (failing small composites such as `35`, `391`); `stage5a_metal.mm` lacked Metal nil checks. | Widened sieve accumulator to `u16`; added exact GMP `eval_norms_u256_gmp` fallback for `uabs64 >= 2^26`; reset `d = 1;` before backtrack in `mnt4_pollard_rho128`; added nil checks in `stage5a_metal.mm`. | `make -C solvers/mnt4_126`, `solve_mnt4.py selftest`, `tests/test_cuda_parity.py:173` (`35`, `391`) |
| `solvers/mnt4_126/solve_mnt4.py`, `enrich_table.py` | `assert` crashed `serve` on malformed requests; unlocked `logs`/`failed` across `ThreadPoolExecutor`; `CUDA_VISIBLE_DEVICES` clobbered caller env. | Added `state_lock`/`logs_lock`, preserved existing `CUDA_VISIBLE_DEVICES`, and returned `ERR` protocol responses instead of crashing `serve`. | `tests/test_cuda_parity.py` |

### 3.4 Supersingular $k=2$ NFS Solvers (M4)

| Location | Root Cause | Fix Implemented | Reproducer / Verification |
|---|---|---|---|
| `solvers/ss384/filter_ss384.py:115-140`, `filter_ss384.cpp:384, 1035-1041`, `descend_ss384.py:267` | `p == 2` was unconditionally dropped even when `d0 == 1 mod 8` (`ss384_conj42_even.poly`), where `2` splits in `O_{K_0}` and produces odd-eigenspace column `(0, 2, 0)`. | Emitted `(0, 2, 0)` when `d0 == 1 mod 8` (matching `Even42SmCtx.fold_side0_exact`), preserving inert/ramified `p == 2` handling otherwise. | `make -C solvers/ss384 test` (full E2E `filter_ss384 -> solve_mat_gfr -> verify_ss384_dlog -> descend_ss384 == 0 mod N`) |
| `solvers/ss_k2/solve_mat_gfr.cpp:94-120, 253, 294, 466-500` | Rejected `#` comment headers and bare column tokens (`c` without `:1`) emitted by `filter_ss384`, truncated merged weights to `int32_t` without range checks, had signed `INT32_MIN` negation UB in `SpMV`, and lacked `try/catch` in `main()`. | Added `#` header skip, bare token `v=1` parsing, strict `int32_t` bounds check (`std::stoll`), `ctx.mac_i32` avoiding `INT32_MIN` negation UB, and `try/catch` in `main()`. | `./solvers/ss_k2/solve_mat_gfr --selftest` |
| `solvers/ss384/filter_ss384.{py,cpp}` (`filter_ss384.cpp:852-880, 1114-1145`) | `col_heavy` never cleared when `mdeg <= max_deg`, leaving unpurged singletons; `purge_singletons()` missed `cascade_q`; `run_markowitz_pq` could stall when PQ emptied with pending `newly_light_cols` after `purge_singletons()`; blind `[:target_rows]` trim created singletons / `nrows != ncols + 3`. | Added `newly_light_cols` clearing + `while (!newly_light_cols.empty() || !singleton_stk.empty())` cascade loop after `purge_singletons()`, `cascade_q` enqueue, and `square_trim_2core`. | `./solvers/ss384/filter_ss384 selftest` & `python3 solvers/ss384/filter_ss384.py selftest` |
| `solvers/ss_k2/filter_ss_k2.py` | Unbounded coefficient blowup in `merge_deg2` and `len <= 4` cascade cap missed valid cascades. | Capped merged coefficient magnitude (`1000`) and replaced `len <= 4` cap with set-tracked cascades. | `python3 solvers/ss_k2/filter_ss_k2.py --selftest` |
| `solvers/ss_128/solve_ss128.py:67-72, 239-258, 280`, `ss128_algebra.py:79, 135`, `solvers/ss_k2/ss_k2_curves.py:141, 190`, `solve_ss_k2.py:905` | `Q = (0, 0)` (`y == 0`) crashed `tate_pairing` with `ZeroDivisionError`; `on_curve`/`ec_is_on_curve` did not enforce canonical `0 <= x, y < p`; `lift_log_from_table` (`239-258`) / `load_ss128_table` (`67-72`) / `solve_ss128()` (`280`) had `log_g == 0` falsiness/None bugs; missing `ec_in_subgroup` check. | Guarded vertical tangent `y == 0` in `tate_pairing` (`ss128_algebra.py:135`, `ss_k2_curves.py:190`), enforced `0 <= x < p and 0 <= y < p` in `ec_is_on_curve` (`ss128_algebra.py:79`) / `on_curve` (`ss_k2_curves.py:141`), fixed `is None` / `log_g` checks (`solve_ss128.py:67-72, 239-258, 280`), and added `ec_in_subgroup`. | `make -C solvers/ss_k2 test` (`solve_ss_k2.py:905` `unit-test`, `ss_k2_curves.py`) & `solve_ss128.py --selftest` |
| `solvers/ss512/polyselect_ss512.py:175-228` | `_ell_adic_contrib` (`175-190`) and `_alpha_even42` (`193-228`) omitted `(cnt * ell) / (ell^2 - 1)` Hensel term and non-simple root valuations. | Implemented exact Hensel valuation + recursive non-simple root lift. | `python3 solvers/ss512/polyselect_ss512.py --selftest` |

### 3.5 `cp3_240` & `char3` Solvers (M5)

| Location | Root Cause | Fix Implemented | Reproducer / Verification |
|---|---|---|---|
| `solvers/cp3_240/colab_g4_supervisor.py`, `sieve_gpu_hf.py` | `cofac_u192.hpp` was omitted from `BUNDLE_FILES` and `cpu_srcs`; status JSON path ignored `--hf-subdir`. | Added `"cofac_u192.hpp"` to both lists and honored `--hf-subdir` on status uploads. | `python3 -W error::ResourceWarning solvers/cp3_240/test_colab_g4_runner.py` (`15/15` OK) |
| `solvers/cp3_240/las_common.h:1911`, `las_cpu.cpp:570-615` | `cofac_split_u128` lacked `lpb_lim < 2ULL` check for factor `2`; `reduce_q_lattice` lost precision in `double` for `q > 2^26.5`; `transform_small_root_mod` dropped `rc == -1` / `rc == 2` from `always_bkt`. | Added `lpb_lim < 2ULL` check, `i128` / 24-bit fixed-point `reduce_q_lattice`, and `rc == 2` `always_bkt` parity with `las_gpu.cu`. | `./solvers/cp3_240/las_cpu --self-test` & `./solvers/cp3_240/test_gpu_emu` |
| `solvers/cp3_240/run_hybrid.sh`, `solve_cp3.py`, `init_split_sieve.c`, `Makefile` | `run_hybrid.sh` forwarded GPU flags to `las_cpu`; `solve_cp3.py` mishandled non-monic `f_poly` degree drop in `interpolate_resultant_poly`; `init_split_sieve.c` required `<omp.h>` unconditionally and missed projective roots. | Filtered GPU/CPU flags (`--gpu-extra`/`--cpu-extra`), fixed non-monic resultant scaling, guarded `<omp.h>` with `#ifdef _OPENMP` + `NO_OMP=1` auto-detection, and handled projective roots. | `make -C solvers/cp3_240 test` & `python3 tests/test_cp3_240.py` |
| `solvers/char3/lin_alg_block.hpp:624`, `gf3m.hpp:697`, `gf3_12.hpp:572` | `rand_m259` did not reduce mod `n` before `is_zero()`/`to_mont()`; `reduce_wide` lacked `static_assert(kW < mW)`; `Poly12::factor_over_subfield(f, 6)` did not validate `is_in_gf729`. | Added `U320::mod_reduce`, `static_assert(kW < mW)`, and `is_in_gf729` enforcement. | `make -C solvers/char3 all test` (incl. `test_phase3.cpp`) |
| `solvers/char3/descent.hpp`, `descent_163.hpp`, `precompute_fb_163.cpp` | `try_deg2_promote` could cycle in `Pm`'s Galois orbit during `D=3` descent; `precompute_fb_163` ran synthetic tests on normal invocation. | Added thread-local RAII `ActiveOrbitGuard` cycle guard across `D=3` descent; gated synthetic tests behind `--test-only` / `--run-tests`. | `make -C solvers/char3 all test` (`test_phase3.cpp` cycle guard regression) |

### 3.6 Cyclic-Correlation & `bwc_gfr` (M6)

| Location | Root Cause | Fix Implemented | Reproducer / Verification |
|---|---|---|---|
| `solvers/bls12_184/bls12_184_cc.hpp:540-560`, `bls12_184_cc.cpp:196-217` | `solve_bls12_184_cc_zigzag` only tested `s = 0` (`alpha[ref.u] - va.coeff`), missing 11/12 of Frobenius orbit collisions (`s = 1..11`). | Checked all `s = 0..11` orbit shifts `omega^{s * n_orb}` against `alphas[ref.u] + t2*a == omega^{s*n_orb} * (va.coeff + t1*a)`. | `./solvers/bls12_184/bls12_184_cc selftest` (`6b. Blind s=5 Frobenius orbit Zig-Zag DLP recovery EXACT`) |
| `solvers/bn128_cc/bn128_cc_engine.hpp:222-236`, `bn128_cc_campaign.hpp:318-326`, `bn128_cc.cpp:218-265` | Query-before-insert missed within-tile (`tile == m, j1 != j2`) collisions; `uint64_t d_ord` was truncated to `uint32_t` in `evaluate_tile_mt_disk` / `run_campaign_disk_e2e`; asymmetric `(B+1, B)` `max_tiles`/`limit_tiles` had an off-by-one (`min(2*A-1, 2*B)` instead of `(2*A-1, 2*B)` bounds check). | Inserted into index incrementally during tile scan (catching `tile == m, j1 < j2`), widened `d_ord` / `j` indices to `uint64_t`, and fixed `max_tiles` / `limit_tiles` to `min(2 * alphas.size() - 1, 2 * betas.size())`. | `make -C solvers/bn128_cc clean test` (within-tile + asymmetric `(B+1, B)` test `7c` exact in in-memory, `opta-gcs87`, and `opta-fz10`) |
| `solvers/bwc_gfr/test_bm_hgcd.cpp:255` | `ntt_crt U192 MNT6-159 R` test used a non-MNT6-159 prime hex. | Updated `test_bm_hgcd.cpp:255` to the true MNT6-159 prime hex `0x248abc9cebcc918727469694bc7f6b835b34c6fd`. | `make -C solvers/bwc_gfr clean test` |
| `solvers/bn128_cc/bn128_cc_stream.hpp:1145-1146` | `derive_coeff` omitted final SplitMix64 `h0 ^= h0 >> 31` / `h1 ^= h1 >> 31` avalanche shift. | Restored `h0 ^= h0 >> 31; h1 ^= h1 >> 31;`. | `make -C solvers/bn128_cc clean test plan` |
| `solvers/bls12_256/bls12_256_cc_plan.py:93-135` | `find_crt_primes` ignored odd divisors of `D` and did not model the `v_2(D) = 3` obstruction (`lcm(12*n1, P) >= D/4 ≈ 2^55.623`), which leaves zero `< 2^50` power-of-2 NTT primes. | Added `required_div` (`_lcm(step, required_div)`), `enumerate_single_p_splits()`, and `find_mixed_radix_crt_primes()`. | `python3 solvers/bls12_256/bls12_256_cc_plan.py selftest` |

---

## 4. Reclassified / Dropped Candidates & Negative Results

1. **`solvers/eccp109/src/dpserver109.c:873` (`!f->is16` skipping relation checks on `.dp16`) — INTENTIONAL BY DESIGN (Reclassified):**
   - Verified at `dpserver109.c:851-857, 873`: 16-byte `.dp16` records intentionally omit `a_lo` and `a_hi_s` (`r.a_lo = 0; r.a_hi_s = 0`) to halve shard storage/bandwidth, so `w109_check_relation` cannot be run on `.dp16` records. Table-mode filtering (`W109_FLAG_TABLE`) and manifest checks still apply.
2. **`solvers/cp3_240/las_common.h:1834-1878` (`cofac_split_u64` `lpb_lim < 2ULL`) — ALREADY GUARDED (Dropped):**
   - Inspection confirmed `cofac_split_u64` (`las_common.h:1845`) already enforced `if (lpb_lim < 2ULL || out.count >= 12) return false;`. Only the sibling `cofac_split_u128` (`las_common.h:1911`) lacked this check and was fixed.
3. **`solvers/ss_k2/solve_ss_k2.py:619-630` (`C4 = 9` composite handling) — VERIFIED CLEAN + HARDENED:**
   - Verified `solve_ss_k2.py` properly resolves `3 || rn` on `ss192_conj42_even.poly` (`C4 = 9`) and rejects projective / multi-valuation cases at `p | C4`; added explicit regression assertions in `_unit_test_side1_math()`.
4. **`solvers/ss384/descend_ss384.py bench-lll` (Higher-degree `(d_h + 1)`-dim LLL `d_h = 5, 7, 9`) — NEGATIVE RESULT:**
   - Hypothesis: Lifting target degree `d_h` from `3` to `5, 7, 9` in `Even(4,2)` individual-log descent might drop `|Res(c, h)|` from `~390b` toward `~185b`.
   - Measured result (`python3 solvers/ss384/descend_ss384.py bench-lll --targets 3 --dhs 3,5,7,9`, sequential Gate 1 run):
     - `target#0` (`side0_norm=573b`): `dh=3: res=385b (9.5ms)` | `dh=5: res=390b (35.2ms)` | `dh=7: res=393b (86.2ms)` | `dh=9: res=392b (165.3ms)`
     - `target#1` (`side0_norm=572b`): `dh=3: res=390b (10.0ms)` | `dh=5: res=388b (38.1ms)` | `dh=7: res=390b (91.5ms)` | `dh=9: res=388b (177.3ms)`
     - `target#2` (`side0_norm=572b`): `dh=3: res=390b (10.1ms)` | `dh=5: res=392b (38.9ms)` | `dh=7: res=390b (94.1ms)` | `dh=9: res=393b (181.2ms)`
   - Root cause: `c(x), x*c(x), ...` lie inside the algebraic lattice, keeping `|Res(c, h)| ~ p^(1/4)` regardless of `d_h` while increasing LLL cost by `~10–18×`. 4D `d_h = 3` remains optimal.

---

## 5. Simplifications & Optimizations (Equivalence Verified, Benchmarked)

| Location | Change & Equivalence Check | Baseline | Optimized | Speedup / Gain |
|---|---|---|---|---|
| `runner/derive_q.py:84-279` | Precomputed SVDW constants, precomputed `_DST_PRIME`, int-XOR `_expand_message_xmd_prime` (`line 84`), shared `round_message` through `derive_q` (`line 255`) & `derive_all_curves` (`line 277`). Verified bit-exact `(x, y)` on all 12 curves vs `HEAD` across 5 rounds + round `34685812`. | `1.431 ms/round` (all 12); `ss-52: 71.8 us`; `ss-128: 216.3 us` | `1.247 ms/round` (A/B) / **`1.067 ms/round`** (Gate 1 uncontended); `ss-52: 37.9 us`; `ss-128: 130.4 us` | **1.15×** A/B (**1.34×** uncontended); **1.41×–1.60×** on SVDW |
| `tools/drand_pubsub/main.go:158-219` | Parallel `resolveDNSAddrs` across bootstrap hosts (`sem=8`). Verified in `TestResolveDNSAddrsParallel`. | `3 * 120 ms` = `~0.36 s` (15s worst-case) | `0.12 s` (5s worst-case) | **~3.0×** |
| `solvers/prime_mid/prime_mid.hpp:459-485` | Replaced 256-inversion affine `ec_mul` with Jacobian `ec_mul_jac` (single final inversion). Verified bit-exact against `ec_mul_affine` on edge & 12 random scalars per curve (`6/6` curves). | `20x aff` (Gate 1): `curve125 12.36ms`, `eccp131 58.61ms`, `secp144k1 14.70ms`, `p160 15.77ms`, `bn160 62.07ms`, `p192 18.75ms` | `20x jac` (Gate 1): `0.42ms`, `1.86ms`, `0.47ms`, `0.61ms`, `1.81ms`, `0.73ms` | **25.6×–34.3×** |
| `solvers/mnt4_126/sieve_cpu.cpp` | Reuse `Bernstein5BPool` across `mnt4_bernstein_check` calls (`4096` vecs, `max_p=2^28`, 4 threads); incremental `idx_f` stepping in `mnt4_sieve_4d`. Verified via `solve_mnt4.py selftest` + `test_cuda_parity.py`. | `6.26 ms` (`bernstein_check`); `96.94 ms` (`sieve_4d`) | `2.27 ms` (`bernstein_check`); `89.89 ms` (`sieve_4d`) | **2.76×** (`bernstein`); **1.08×** (`sieve_4d`) |
| `solvers/mnt6_159/merge_mnt6_159.py` | Memoized `(side, ell)` roots + `ideal_cache` in `fold_relation_phi6` (200 `Mp2d14` rels) + multi-pass `merge_deg2_phi6`. Verified via `./solvers/bwc_gfr/test_bwc_gfr --verify-phi6`. | `261.80 ms` | `31.81 ms` | **8.23×** |
| `solvers/ss384/filter_ss384.cpp` | Intrusive bucket-PQ Markowitz + flat CSR (`120k`-row `ss384` benchmark, `max_deg=24, max_weight=185`). | `250.2 ms` | `212.4 ms` (+574 elims) | **1.18×** |
| `solvers/ss384/polyselect_ss384.py` | Jacobi symbol + fast quadratic `x^{N^2} == x` check + integer `lll_2d`. Verified byte-identical `diff -u solvers/ss384/ss384_stdjl43.poly` = `0` diff. | `22.954 s` | `3.786 s` (Gate 1 uncontended) | **6.02×** (M4 A/B `3.814s`) |
| `solvers/ss512/polyselect_ss512.py`, `solvers/ss_k2/solve_ss_k2.py` | Fast `search_even42("ss-512", max_c4=13, bound=31)` and closed-form `fast_res_even4_deg3` (20k evals). | `21.575 s` (`ss512`); `0.239 s` (`res`) | `2.265 s` (`ss512`); `0.015 s` (`res`) | **9.53×** (`ss512`); **16.32×** (`res`) |
| `solvers/cp3_240/init_split_sieve.c`, `las_cpu.cpp` | Replaced $O(p)$ brute-force root scan (`B1=80000`) with $O(\log p)$ Cantor-Zassenhaus; stack-allocated `facs_buf`, precomputed `pinv`, even-`j` parity skip (`49/49` identical rels). | `1.2871 s` (`init_split`); `2.93 s` / `116.8M pts/s` (`las_cpu`) | `0.0170 s` (`init_split`); `2.83 s` / `120.9M pts/s` (`las_cpu`) | **75.7×** (`init_split`); **1.035×** (`las_cpu`) |
| `solvers/char3/lin_alg.hpp`, `lin_alg_block.hpp`, `frob_rep*.hpp`, `descent*.hpp` | `1 ± c1 + c2 == 0` 1-mul SpMV; `map_pairing_element` + lazy `t1` + cached `factor_over_subfield` + stack `SmallPoly12`. | `388.18 ms` (`char3-97` 20x SpMV); `27,791 trials/s` (Layer-1) | `298.39 ms` (`char3-97`); `29,795 trials/s` (Layer-1) | **1.30×** (SpMV); **1.07×** (Layer-1) |
| `solvers/bls12_184/ntt62.hpp`, `poly_crt.hpp` | Cached `tw_om_ceil` + `EvenStepWorkspace` buffers (removing 64 KB stack alloc in `stockham_small`); unreduced 4-limb integer MAC in `explicit_crt_to_fp`. Verified via `test_phase1/2` & `test_bls12_184.py --quick`. | `ntt_bench --suite smoke --iters 10` `k=20..24` (`12` threads, Gate 1) | `fwd=1.283/4.800/21.832 ms` (`6.15–6.99 GB/s`) | Zero per-call allocs; `7->1` `fp_mont_mul_raw` per coeff |

---

## 6. Algorithmic Breakthroughs & Benchmarked Speedups

1. **Latency-Ordered Single-Wakeup `derive_q` Dispatch (`runner/daily.py:43, 271`):**
   - Replaces 9-way `Beacon.ev` wakeup contention with one dispatcher hashing the round message once and deriving in `DERIVE_ORDER` (`ecdlp-36 -> ss-36 -> ecdlp-52 -> ...`).
   - **Benchmark (50 rounds, 9 concurrent curves, `sys.setswitchinterval(1e-4)`):** `ecdlp-36` `0.580 ms -> 0.519 ms` (**1.12×**), `ss-36` `0.576 ms -> 0.352 ms` (**1.64×**), all-9 `1.326 ms -> 1.181 ms` (**1.12×**).
2. **Opt-in `-optimistic` Async BLS12-381 PubSub Emit (`tools/drand_pubsub/main.go:271-365`, optimistic branch `288-344`):**
   - Preserves default strict pairing verification before stdout emit (`-optimistic=false`). With `-optimistic`, emits `verified:false` upon protobuf decode and runs `verifyQuicknetSig` asynchronously, emitting `verified:true` only if valid (with `optSeen` capped at `4096`).
   - **Offline Benchmark (Gate 1 sequential `go test -bench`):** `BenchmarkBeaconSyncVerifyPath-12` `488,646 ns/op` (`0.489 ms`) vs `BenchmarkBeaconOptimisticCriticalPath-12` `66,812 ns/op` (`0.067 ms`) — **7.31×** faster critical-path emit (`BenchmarkVerifyQuicknetSig-12`: `488,497 ns/op`). *(Measured with `io.Discard`, skipping `os.File.Sync()`, and with background pairing goroutines competing in the timed loop.)*
3. **Look-Ahead 2-Cycle Rejection (`nj == j`) for `curve125` 2-Fold Negation Walk (`solvers/prime_mid/curve125_ws.cu:780`, `curve125_replay.cpp:188`):**
   - **Benchmark (Gate 1 `./solvers/prime_mid/curve125_replay bench-walk 512 11 4096`, `TAB_SZ=256`, `512` walks, `dp_bits=11`, `max_steps=4096`, no escape):**
     - Linear `(j+1)G` baseline: `11` DPs (`2.1%`), `39` 2-cycles, `282` `3..16`-cycles.
     - Random `c_j * G` baseline: `118` DPs (`23.0%`), `394` 2-cycles (`77.0%`).
     - Random `c_j * G` + `nj != j`: **`435` DPs (`85.0%`), `0` 2-cycles (`0.0%`)** — **3.69×** DP yield vs random baseline (**39.55×** vs linear).
4. **`mnt4-298` Maximal Order `O_{K_2} = Z[(1+s)/2]` + Balanced `d = d_1 d_2` STNFS Norm Reduction (`solvers/mnt4_298/mnt4_298_algebra.py`):**
   - **Benchmark (Fair Equal-Element-Count `~64^4` Aspect-Balanced Comparison, `2000` samples, `seed=298`, `B=(34, 33)`):**
     - `Z[s] d=196` balanced `(64, 16)`: `Ng=307.4b, Nf=71.6b, tot=379.0b, log10=-9.69` (`1.00×`).
     - `O_{K_2} d_1=(196, 0)` balanced `(45, 22)`: `Ng=305.4b, Nf=67.8b, tot=373.2b, log10=-9.52` (**1.49×** vs balanced `Z[s] d=196`).
     - `O_{K_2} bal(pi2^10*3*7) d_1=(777, 315), d_2=(1, 0)` balanced `(45, 22)`: `Ng=301.9b, Nf=74.6b, tot=376.4b, log10=-9.51` (**1.52×** vs balanced `Z[s] d=196`; `d_1` balancing adds `~1.02×` over plain `d_1=196`).
   - *(Note: On skewed square `(32, 32)` boxes — where `|s|=√17≈4.12` penalizes `Z[s]` — `O_{K_2}` scores `4.47×` vs `Z[s] d=1` and `2.56×` vs `Z[s] d=196`.)*
5. **`char3` Shoup/Harvey `Ntt60` + Tuned `pm_basis` Cutoff (`solvers/char3/block_wiedemann.hpp`):**
   - Eliminated `__int128` `% p` division in `Ntt60` butterflies via Harvey/Shoup precomputation + `barrett_u128` and tuned `pm_basis` cutoff (`<= 32`).
   - **Benchmark:** `Ntt60::ntt(32768)` x20 `81.78 ms -> 7.03 ms` (**11.6×**), `poly_mat_mul_slice` `333.27 ms -> 68.95 ms` (**4.83×**), `pm_basis` `2361.66 ms -> 1189.53 ms` (**1.99×**), `precompute_fb_163 --test-only` `1.83 s -> 0.693 s` (Gate 1 uncontended).
6. **Domain-Resident RNS/NTT `bm_hgcd_gfr_n` (`solvers/bwc_gfr/bm_hgcd.hpp`):**
   - Implemented `NttGlobalCache` precomputed twiddles, domain-resident RNS/NTT `Mat2x2` multiplication (4 transforms vs 8 convolutions + 8 CRTs), half-size middle-product Newton inverse (`poly_inv_mod_xn`), and lifted NTT limit from `2^23` to `2^24`.
   - **Benchmark (Gate 1 `./solvers/bwc_gfr/test_bm_hgcd --bench` on `SS384_N`):**
     - `n=4096 (L=2048)`: `hgcd=0.1454 s` vs `scalar_bm=0.2566 s` (**1.76×**), `poly_inv=0.0076 s`, 100% exact.
     - `n=8192 (L=4096)`: `hgcd=0.3204 s` vs `scalar_bm=0.9305 s` (**2.90×**), `poly_inv=0.0155 s`, 100% exact.
     - `n=16384..65536`: `0.7011 s` (`n=16384`), `1.5162 s` (`n=32768`), `3.2877 s` (`n=65536`, `poly_inv=0.1374 s`), 100% exact `true_c` + annihilation.
7. **`bls12-256` Mixed-Radix / Bluestein 5-Smooth CRT & DP-Folded Storage Planner (`solvers/bls12_256/bls12_256_cc_plan.py`):**
   - Proved `v_2(D)=3` eliminates `< 2^50` single-`P` power-of-2 NTT primes (`min_lcm = 2^55.72`), found `12 x <2^50` (`600.00b`) and `10 x <2^62` (`620.00b`) 5-smooth CRT primes (`M = 2^11 * 3^4 * 5^3`) in `2.31 ms`, and quantified birthday-safe DP-folded `GCS-115b` trade-offs (`16.65 EB/tile` unfiltered -> `1.559 TB/tile`, `1,459.177 TB` peak across `935.7` tiles at `DP=20`, `E[FP]=0.50`, `2^67.49` tile-elems / `2^80.14` FFT+CRT ops vs `2^84.84` `G_1` GLV-6 rho; using `bn-128`'s `87b` causes `>10^8` FPs).

*(Impact on live top-line GPU cost/time estimates: **None** — all verified speedups in this PR target host/CPU/offline/runner paths or algebra/planning models. `curve125_ws.cu` adds `dx_zero` branch-bump handling (avoiding any `finv125()` call in walker warps) and `nj == j` 2-cycle rejection pending RTX 5090 re-benchmarking.)*

---

## 7. Uncompiled CUDA-Only Scope (Source-Verified / Host-Mirrored, `nvcc`-Pending)

Because `nvcc` and an NVIDIA GPU runtime are unavailable on the macOS arm64 host, the following `.cu` / `.cuh` modifications were verified by **source inspection** and/or **host C++20/Metal mirrors**, and **must be compiled & tested via `tests/test_cuda_e2e.sh` on a CUDA box before production GPU deployment**:

- `solvers/small/pre64.cu:118`: `h_replay` `s < MAXLEN` parity fix (host `solvers/small/pre.c` verified).
- `solvers/pre80/pre80.cu:135`: `replay()` `s < MAXLEN` parity fix (`pre80.m` + `pre80.metal` Metal build/selftest verified).
- `solvers/pre96/pre96.cu:48-55, 267-274, 381-384, 518-521`: `iszero(dd)`/`iszero32(dd)` DEAD guards and `len_lo == ((pr.maxlen + 1u) & 0xFFFFu)` `MAXLEN` boundary check (boundary state machine verified in `hosttest96.c::test_pre96_kernel_guards`).
- `solvers/prime_mid/curve125_ws.cu:780`: Look-ahead `nj == j` 2-cycle rejection + `step_scalar_entropy` shared header (`curve125_dp.hpp`, verified in `curve125_replay` `selftest` & `bench-walk`).
- `solvers/mnt4_126/rho_cuda.cu`: Tortoise `steps` + bounded backtrack (`bt < 256u`) guard (CUDA-only inspection; host CPU/Metal parity tested in `tests/test_cuda_parity.py`).
- `solvers/mnt6_124/descent6d.cpp:2566-2650`: CUDA Stage-5B `prescreen` / `bernstein_strip_mpz` item (source-audited; uncompiled without CUDA Stage-5B harness).
- `solvers/mnt6_159/{sieve6d_h32_159.cu,cofac128_159.cu}`: `long double` / `k_rho128` source-audited (`cofac_bench_159.cpp` host `__int128` LLL verified).
- `solvers/cp3_240/las_gpu.cu`: Verified indirectly via host-emulation parity in `./solvers/cp3_240/test_gpu_emu` (`6/6` suites pass).
- `solvers/bls12_184/bls12_184_cc_gpu.cu:24`: Renamed `w_2_25` -> `w_root` (`2^CC_ROOT_EXP`-th root) by inspection.
- `solvers/bn128/{ntt62_gpu.cu,ntt62_gpu.cuh}`: Added `cudaDevAttrMaxSharedMemoryPerBlockOptin` query and automatic axis splitting when `smem_for_L(L) > max_optin` by inspection.
- `solvers/bn128_cc/bn128_cc_gpu.cu` & `solvers/bwc_gfr/*.cu`: Audited for `uint64_t d_ord` / `<<<1, 1>>>` finalize kernels (`bwc_gfr` host kernels verified via `test_bwc_gfr` and `test_bm_hgcd`).
