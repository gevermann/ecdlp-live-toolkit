# `bls12_184` — Cyclic-Correlation (CPU + CUDA) & Orbit-Batch Solver

Includes both the clean-room MIT **cyclic-correlation Gaussian-period DLP engine** (`bls12_184_cc`, `bls12_184_cc_gpu`) and the earlier Botrel orbit-batch / 4-step 58-bit NTT implementation (`fp184.hpp`, `pairing184.hpp`, `ntt62.hpp`, `poly_crt.hpp`, `frob_bsgs.hpp`, `orbit_solver.hpp`, `bucket_sort.hpp`).

## Cyclic-Correlation Parameters (`bls12_184_cc_primes.hpp`)
- **`p = 184b`**, **`r = 124b`**, `log2(p)/log2(r) = 1.4872 > 4/3` (`L = 1` regime).
- **`d = 756,266,626,128` (`2^39.460`)** = `12 * 148 * 67 * 6,355,609` (`kappa = 1`, `P = 2^24`).
- Exact `omega = 0x09c25ddfb823ec20c4adab4acafbe2f6` (`omega^(d/12) == p mod r`).
- **Determinant bound:** `d * (p - 1)^2 < 2^406.46`.
- **CPU CRT:** `9 × < 2^50` Harvey-lazy primes (`log2(prod) = 449.95`, `4q < 2^52`), reusing `solvers/bn128_cc/bn128_cc_ntt.hpp`.
- **GPU CRT:** `7 × < 2^62` primes (`log2(prod) = 434.00`, **`896 MiB`** VRAM total at `P = 2^24`), reusing `solvers/bn128_cc/bn128_cc_gpu.cu`.
- **Tile footprint:** `1` 50b prime = `4.73 TB`, `1` vertex (9p) = `42.54 TB`, `FrozenShard10` = `7.56 TB`, `GCS-87b` = `8.22 TB`.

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
