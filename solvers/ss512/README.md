# `solvers/ss512` — `Even(4,2)` Polyselect & Cost Estimator (`ss-512` / `ss-512-trapdoor`)

`ss-512` and `ss-512-trapdoor` are unbroken 512-bit supersingular elliptic curves on [ecdlp.live](https://ecdlp.live) (`70` effective security bits, 1,024-bit target field $\mathbb{F}_{p^2}$). Even though a pairing drops their security from 512-bit curves down to 1,024-bit $\mathbb{F}_{p^2}$ fields, full Number Field Sieve (**NFS**) collection would still take hundreds of thousands of GPU-hours. This directory supplies the verified 2-clean **`Even(4,2)`** polynomial selector (`polyselect_ss512.py`), 3-SM rank-3 verifier, and sieve-to-LA cost estimator (`estimate_ss512.py`).

> **Jargon Guide (First-Use Definitions):** **NFS / `Even(4,2)` Conj** (*Conjugation Number Field Sieve* with even degree-4/degree-2 polynomials symmetric under $x \mapsto -x$); **2-clean polynomial** (side-0 quadratic whose discriminant avoids non-maximal $p=2$ index); **Hensel valuation** (exact $p$-adic root-lift contribution to polynomial smoothness $\alpha$); **SMs** (*Schirokauer Maps*, 3 odd columns verified full rank mod $n$); **2-core cliff** (minimum relation count where equations survive singleton pruning); and **LA** (*Linear Algebra*).

---

## Verified Results

- **Host-verified (`python3 solvers/ss512/polyselect_ss512.py --selftest`):**
  - Verifies exact common root $m \in \mathbb{F}_{p^2}\setminus\mathbb{F}_p$ with $m^p = -m$, $\operatorname{Res}(g_0, g_1) = \pm P$, side-0 2-clean invariants, irreducibility over $\mathbb{Q}$, and rank-3 antisymmetric SMs mod $n$ for both `ss-512` (`ss512_even42.poly`) and `ss-512-trapdoor` (`ss512_trapdoor_even42.poly`).
- **Live GPU-benchmarked (`las_gpu` `I=17`, RTX 5090 `sm_120`, `--verify`):**
  - `ss-512` (`7x^4 - 9x^2 - 31`): **`0.36 rel/sq`**, `1.130 s/rel`, `11.70 Bp/s` (`~471k–942k` 1×5090 GPU-h sieve estimate; 2-core cliff uncalibrated).
  - `ss-512-trapdoor` (`13x^4 + 17x^2 + 19`): **`0.43 rel/sq`**, `0.960 s/rel`, `11.57 Bp/s` (`~400k–800k` GPU-h sieve estimate; 2-core cliff uncalibrated).

```bash
python3 solvers/ss512/polyselect_ss512.py --selftest
python3 solvers/ss512/estimate_ss512.py
```
