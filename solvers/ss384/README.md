# `ss384` — Exact LLL Joux-Lercier Polynomial Selection for `ss-384`

Clean-room MIT, zero-dependency polynomial selector and verifier for the unbroken `ss-384` pairing target on `ecdlp.live` (`384`-bit SHA-512 NUMS prime `p ≡ 3 (mod 4)`, `p + 1 == 4*n`, `768`-bit `F_{p^2} = F_p[t]/(t^2 + 1)`).

## Generated & Verified Polynomial Families (`python3 solvers/ss384/polyselect_ss384.py`)

All three avoid trivial multiples (`d_1 < d_0`) and hit Minkowski's theoretical limit within `0–1` bit:

| Family | Base Ring | `f_0(x)` | `||f_1||_∞` | Minkowski Limit | Tool Compatibility |
|---|---|---|---:|---:|---|
| **`StdJL(4, 3)`** | `Q[x]` | `x^4 + x^2 + 3` (`2b`) | **`193b`** | `192b` | 2D `CADO-NFS` (exported: [`ss384_stdjl43.poly`](ss384_stdjl43.poly)) |
| **`TowerJL(3, 2)`** | `Q[t]/(t^2+1)[x]` | `x^3 + x + 4` (`3b`) | **`128b`** | **`128b`** | 4D tower lattice sieve |
| **`TowerJL(4, 3)`** | `Q[t]/(t^2+1)[x]` | `x^4 - 2` (`2b`) | **`96b`** | **`96b`** | 4D tower lattice sieve (`~2^55.6` Dickman toy-model est.) |

Every pair is verified to share an exact common root `m ∈ F_{p^2} \ F_p` (`f_0(m) = f_1(m) = 0`).

## Usage
```bash
python3 solvers/ss384/polyselect_ss384.py --export-cado solvers/ss384/ss384_stdjl43.poly
```

*Note:* `ss384_stdjl43.poly` is ready for `CADO-NFS` poly/sieve experiments. Full solve remains a multi-GPU cluster campaign (large filtered sparse matrix for `solvers/bwc_gfr/`).
