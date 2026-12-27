# `solvers/ss_128` — `ss-128` $T_2(\mathbb{F}_p)$ 2D Gauss Lift Solver

Clean-room MIT low-latency online solver for **`ss-128`** (supersingular $k = 2$, $p = 128\text{b}$, $n = 126\text{b}$), targeting sub-`228 ms` daily sprint solves with precomputed `SS128FB1` virtual-log tables and `--serve` integration.

For the full end-to-end `Even(4,2)` Conjugation NFS table builder (`SSK2FB01`) supporting `ss-128` through `ss-320`, see [solvers/ss_k2/README.md](../ss_k2/README.md).

## Upgrades (PR #94)

- **Incremental `g_t` stepping:** `1` `fp2_mul` per trial instead of `fp2_pow` per trial.
- **Rational-content stripping:** Divides out `gcd(|a|, |b|)` before factoring `a^2 + b^2`, canceling inert `p ≡ 3 (mod 4)` primes.
- **Bernstein remainder-tree batch stripping (`_batch_strip_product`):** Caches `fb_prod` across queries and avoids Pollard rho on non-smooth norms (**`50,767 trials/s`** in pure Python on host).
- **Fixed `C_2`-folded `OneMissTable`:** Tags missing split pairs as `("anti", p, r_lo)` vs single-side `("one", p, r)` so a single missing prime $p \equiv 1 \pmod 4$ produces `len(unknown) == 1` and eliminates in $O(1)$.

## Verify & Run

```bash
python3 solvers/ss_128/ss128_algebra.py
python3 solvers/ss_128/solve_ss128.py --selftest
python3 solvers/ss_128/solve_ss128.py --table ss128.bin --serve
```
