# `solvers/mnt4_298` — Maximal-Order STNFS Algebra & Norm Sampler (`mnt4-298`)

`mnt4-298` is an unbroken 298-bit pairing-friendly curve on [ecdlp.live](https://ecdlp.live) (`75` effective security bits, 1,192-bit target field $\mathbb{F}_{p^4}$). Unlike simpler curves, `mnt4-298`'s defining parameter $x$ has small integer factors ($2^{17} \cdot 3 \cdot 7^2 \cdot 43$). By moving from a naive quadratic ring $\mathbb{Z}[\sqrt{17}]$ into the full **maximal order** $\mathcal{O}_{K_2} = \mathbb{Z}[(1+\sqrt{17})/2]$ and splitting $x$ across both polynomial sides, we shrink the numbers we have to factor and improve smoothness yield. This directory provides the verified algebraic core, balanced divisor sampler, and sublattice initial-splitting benchmark (`mnt4_298_algebra.py`).

> **Jargon Guide (First-Use Definitions):** **STNFS** (*Special Tower Number Field Sieve*); **Maximal Order $\mathcal{O}_{K_2}$** (the complete ring of algebraic integers in $K_2 = \mathbb{Q}[s]/(s^2 - 17)$, eliminating index-2 skew); **QNR** (*Quadratic Non-Residue*, non-square defining $\mathbb{F}_{p^4}$ over $\mathbb{F}_{p^2}$); **Dickman $\rho$ smoothness** (probability that random norms of size $N_g, N_f$ factor below bounds $B$); **C_2 / C_4 symmetry** (automorphisms reducing factor-base size); and **Sublattice initial splitting** (Al Aswad–Pierrot / Zhu et al. $\mathbb{F}_{p^2}$ reduction shrinking initial target coordinates).

---

## Verified Algebraic Findings (`mnt4_298_algebra.py`)

- **Curve & tower:** $p = x^2 + x + 1$ (`298b`), $r = x^2 + 1$ (`298b` prime, $h = 1$), $s^2 = 17$, $g(Z) = d_1 Z^2 - s(x/d)$, $f(Z) = d_2^2 Z^4 + s d_2 Z^2 + 17$, $\operatorname{Res}_Z(g, f) = (17 d_2^2 p)^2$.
- **Maximal order $\mathcal{O}_{K_2}$ improvement (`eval_norms_ok2`):** Across `2,000` samples on equal-element-count aspect-balanced boxes (`B = (34, 33)`), switching from `Z[s] d=196` `(64, 16)` (`log10 = -9.69`) to `O_{K_2}` balanced `d_1 = (777, 315), d_2 = (1, 0)` `(45, 22)` raises joint Dickman smoothness to `log10 = -9.51` (**`1.52×`**).
- **Sublattice initial splitting (`init-split-bench`):** Cuts target coordinates from `297b -> 149b` and median $g$-norm from `1190b -> 894b` (`-296b`).
- **Status:** Algebraic core and planner are **host-verified**; no 4D GPU sieve, cofactorizer, or linear algebra pipeline has been built yet (`~34.8M–1.08B` GPU-h model estimate).

---

## Verification & Run

- **Host-verified (`make test-fast` / `tests/test_audit_regressions.py`):** Verifies $R\cdot G = O$, QNR property of $s\cdot x$, $f(Z) \equiv 0 \pmod p$ across 7 divisors, resultant identity, $C_4$ Frobenius, and $\mathcal{O}_{K_2}$ vs $\mathbb{Z}[s]$ norm parity.
```bash
python3 solvers/mnt4_298/mnt4_298_algebra.py selftest
python3 solvers/mnt4_298/mnt4_298_algebra.py plan
python3 solvers/mnt4_298/mnt4_298_algebra.py init-split-bench
```
