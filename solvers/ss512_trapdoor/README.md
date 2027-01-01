# `solvers/ss512_trapdoor` — Hidden-SNFS Backdoor & Structural Scanner (`ss-512-trapdoor`)

In 2017, cryptographers showed a subtle backdoor trick: someone could publish a 512-bit prime $p$ that looks totally random on the surface, yet secretly satisfies a neat algebraic formula $k \cdot p = b^d f(a/b)$ so an insider can crack the curve thousands of times faster using the **Special Number Field Sieve (SNFS)**. `ecdlp.live` hosts `ss-512-trapdoor` (`70` effective security bits, cofactor $h = 11{,}577{,}260$) as an educational puzzle modeling that Eurocrypt 2017 trapdoor. This directory provides a fast pure-Python structural and algebraic root scanner (`scan_trapdoor.py`) covering `ss-512-trapdoor` and Vault curve `robinson-1` (`ss-512-j0`).

> **Jargon Guide (First-Use Definitions):** **SNFS** (*Special Number Field Sieve*, vastly faster than generic NFS when $p$ has a low-degree small-coefficient polynomial form); **NUMS** (*Nothing-Up-My-Sleeve*, verifiably un-backdoored prime derived from a hash); **Pollard $p-1$ / Williams $p+1$** (factorization checks for smooth subgroup orders); **Cantor–Zassenhaus** (fast randomized root-finding in $\mathbb{F}_p[x]$); **2D Gauss–Lagrange reduction** (finding tiny integer pairs $(a, b)$ with $a \equiv b r \pmod p$); and **RFC 9380 SVDW** (*Shallue–van de Woestijne* hash-to-curve verification).

---

## Scanner Capabilities (`scan_trapdoor.py`)

1. Verifies curve and subgroup invariants ($p$ prime, $p + 1 = h n$, $G \in E$, $n G = O$) and **RFC 9380 SHA-512 SVDW** challenge derivation.
2. Factors $h$, $p - 1$, $n - 1$, and $n + 1$ using trial division + Pollard $p-1$ + Williams $p+1$.
3. Searches for naive SNFS forms $k p = c_d m^d + \text{tail}$ and balanced base-$m$ expansions.
4. Hunts any-cofactor algebraic roots $k p = b^d f(a/b)$ via Cantor–Zassenhaus mod $p$ + 2D Gauss reduction across cyclotomic ($\Phi_e$), binomial ($a x^d + c$), trinomial ($x^d + s x^e + t$), and Lucas ($V_e(x) - c$) families.

---

## Verification & Run

- **Host-verified (`python3 -m unittest discover -s solvers/ss512_trapdoor -v`, `6/6` tests pass in CI):**
  - Verifies curve invariants, SVDW derivation, small-factor reporting, nontrivial-root filtering, planted cyclotomic/rational trapdoor detection, and Williams $p+1$ recovery.
```bash
python3 -m unittest discover -s solvers/ss512_trapdoor -v
python3 solvers/ss512_trapdoor/scan_trapdoor.py --curve ss-512-trapdoor
```
