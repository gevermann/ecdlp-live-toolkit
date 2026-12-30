# `bls12_184` — Cyclic-Correlation (CPU + CUDA) & Orbit-Batch Solver

Includes both the clean-room MIT **cyclic-correlation Gaussian-period DLP engine** (`bls12_184_cc`, `bls12_184_cc_gpu`) and the earlier Botrel orbit-batch / 4-step 58-bit NTT implementation (`fp184.hpp`, `pairing184.hpp`, `ntt62.hpp`, `poly_crt.hpp`, `frob_bsgs.hpp`, `orbit_solver.hpp`, `bucket_sort.hpp`).

## Cyclic-Correlation Parameters (`bls12_184_cc_primes.hpp`)
- **`p = 184b`**, **`r = 124b`**, `log2(p)/log2(r) = 1.4872 > 4/3` (`L = 1` regime).
- **Two verified presets:**
  1. **Deterministic (`BLS12_184_756G_P24`):** `d = 756,266,626,128` (`2^39.460`) = `12 * 148 * 67 * 6,355,609` (`P = 2^24`), `9 × < 2^50` CPU (`log2(prod) = 449.95 > 406.46`), `7 × < 2^62` GPU (`896 MiB` VRAM @ `P = 2^24`), `4.73 TB/prime`, `42.54 TB/vtx`.
  2. **L3-Resident Hoeffding (`CAND_730B_P20`, Juho Hanhimäki, MIT License):** `d = 730,869,612,564` (`2^39.411`) = `12 * 481 (13*37) * 259 (7*37) * 488,893` (`P = 2^20`, **`16 MiB` A+B L3-resident pair!**), **`8 × < 2^50`** Hoeffding-bounded CRT (`log2(prod) = 399.53` vs. RMS `383.13` → `(Q/2)/σ = 2^15.40 = 43,336 σ`; Las Vegas `g^a = z` prevents false positives), `4.57 TB/prime`, `36.54 TB/vtx`, V2 `'FZ12'` `FrozenShard10` `7.44 TB/tile` (`32 KiB` `coarse_sum[4096]` merge index).
- Exact `omega`: `0x09c25ddfb823ec20c4adab4acafbe2f6` (`BLS12_184_756G_P24`) / `0x04ecdca306fee7312b1c6fef40ceae8d` (`CAND_730B_P20`), both verified `omega^(d/12) == p mod r`.
- **Live campaign benchmarks & §7 roofline notes:**
  - `@hellkama_eu` (`#3637`, Azure `Standard_L160iaos_v5`, `138.2 TB` NVMe, `b=28` `384 GiB` comb, `M0=8`, `134.0 TB` peak): `6.46 h / $34.63` Spot (3 tiles).
  - `@odin_free` (`#4267`, AWS `i7ie.48xlarge` Spot, `120.0 TB` NVMe, `b=27` comb): `16h 25m` elapsed (Day 3).
  - **§7 optimization headroom vs. frozen v1 (`~114 → ~54–61 min/tile`, `1.9–2.1×`):** use separate `conv_p{s}.bin` + immediate `unlink` (avoids ~29% same-inode `O_DIRECT` overwrite stall at `M0=7`), L2-tile the 259-way DRAM transpose and 46,176-way Phase 1/3+4 pack/unpack, and replicate the signed comb per vNUMA node.

## Credits
- **Juho Hanhimäki** (`@hellkama_eu`, `MIT License`: [`cyclic-correlation-gaussian-period-dlp`](https://github.com/juho-hanhimaki/cyclic-correlation-gaussian-period-dlp), [`bls12-184-campaign`](https://github.com/juho-hanhimaki/bls12-184-campaign)) — `CAND_730B_P20`, `8×50b` Hoeffding CRT, branchless `half_q` `Rader-7/13/37`, V2 `'FZ12'` `coarse_sum[4096]`, and §7 roofline findings.
- **Odin Freuler** (`@odin_free`) — Public proof [`#4267`](https://ecdlp.live/proof/4267) AWS `i7ie.48xlarge` `b=27` configuration reference.
- **Gautam Botrel** (`gbotrel/orbit-batch`) — Original cube-root Gaussian-period framework.

## Verified Results
- **`bls12_184_cc selftest` (`-Wall -Wextra -Werror`, ASan/UBSan):**
  - Exact `omega^(D/12) == p mod r`, real `G_T` generator (`optimal_ate_pairing`), `KummerEigen184` primal/dual trace (`16/16`), `FROB_ORD` exact `-1` cyclic shift, `ExplicitCRT184` zero-cost `R_M^{-2}` cancellation (`16/16`), zero-sentinel (`j = 12345`, `d = 118,992`), and **blind Zig-Zag `P_inf` DLP recovery (`tiles=3, vtx=4, checks=1, fp=0` in `6.00s`!)**.
- **`bls12_184_cc_gpu` (RTX 5090 `sm_120`):** all **7/7** primes exact; `P=2^20`: `0.15 ms` (`20.6G elem/s`), `P=2^22`: `0.46 ms` (`27.1G`), `P=2^24`: **`2.63 ms` (`19.2G elem/s`, `~140×` faster/elem than legacy CPU NTT)**.

## Build & Test
```bash
make -C solvers/bls12_184 all test
./solvers/bls12_184/bls12_184_cc plan
./solvers/bls12_184/bls12_184_cc bench
make -C solvers/bls12_184 cc-gpu SM=120 && ./solvers/bls12_184/bls12_184_cc_gpu
python3 tests/test_bls12_184.py --quick
```

Pass `PAIRING_CURVES_JSON=/path/to/pairing_curves.json` optionally to cross-check curve constants against an external JSON file; otherwise the test suite runs completely standalone with stdlib Python 3.9+.
