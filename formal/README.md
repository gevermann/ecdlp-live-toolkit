# Scoped Formal Verification & Bit-Exact Arithmetic Proofs

When writing ultra-fast elliptic-curve arithmetic by hand in **PTX** (NVIDIA's low-level GPU assembly) or integer lattice solvers, a single off-by-one carry bug can silently corrupt one in a billion steps. Rather than trying to formally verify an entire multi-thousand-line solver at once, this directory targets the **exact high-risk mathematical invariants** where subtle carry, borrow, or lattice bugs hide.

> **Quick Terms:** **ECDLP** (*Elliptic-Curve Discrete Logarithm Problem*) is the puzzle solved by this toolkit; **PTX** (*Parallel Thread Execution*) is NVIDIA's GPU intermediate assembly; **SMT** (*Satisfiability Modulo Theories*, e.g. Z3) proves algebraic statements over all possible inputs at once; **Crandall / Solinas primes** are special primes like $2^{96} - 17$ or $2^{160} - 2^{31} - 1$ whose modular reduction simplifies to shifts and small multiplies; **LLL** (*Lenstra–Lenstra–Lovász*) shrinks lattice basis vectors; and **GLV** (*Gallant–Lambert–Vanstone*) uses curve endomorphisms to fold 6 equivalent points into one canonical representative.

---

## Verification Artifacts

| Artifact | Verification Status | What It Proves / Checks |
|---|---|---|
| [`verify_field_ptx.py`](verify_field_ptx.py) | **Host-verified & CI-gated** (`make verify-ptx`; zero dependencies; optional `--require-z3` SMT mode) | 1. **`pre96_field32.cuh` ($p = 2^{96} - 17$):** Bit-exact PTX simulation of `red1_32`, `crandall_fold96` (incl. Fold-3 `ov2 == 1` stress), `fadd32`, `fsub32`, `fmul32` (incl. all-`0xFFFFFFFF` carry proof). Runs **Z3 `BitVec(96/192)` universal `unsat` proofs** when `z3-solver` is installed.<br>2. **`eccp109/src/rho109.cu` (`4×29b`, `-DW109_R116`):** Exact limb-bound & excess-borrow simulation of fused `d_mm_sub_p_29` ($ab/2^{116} + p - y \in [0, 3p)$) and `d_msqr_sub2_p2_29` ($a^2/2^{116} + 2p - x - m_x \in [0, 4p)$) on `eccp-109` and `secp112r1`.<br>3. **`prime_mid/prime_mid_field.hpp` & `prime_mid_glv.hpp`:** Exact limb bounds, Crandall/Solinas folding ($2^{144}-1869$, $2^{160}-2^{31}-1$, $2^{192}-2^{64}-1$), `divsteps` inverse, and GLV-6 canonicalization checks (`secp144k1`, `bn-160`).<br>4. **`ss_128` & `ss_k2`:** `C_2`-folded `OneMissTable` soundness & exact Cohen Alg. 2.6.7 Bareiss `int_lll_4d` Gram–Schmidt invariant (`d[0..4]`, `mu[i][j]`) against full recomputation. |
| [`EcDlpProofs.lean`](EcDlpProofs.lean) | **Draft — not type-checked by `lean` on host/CI** (`lean` not installed in CI) | Core `sorry`-free Lean 4 theorems for Crandall $2^{96} - 17$ folding, `red1_32` carry-iff-$\ge p$, `fsub32` non-borrow bound, `OneMissTable` recovery over `Int`, and $C_2$ antisymmetric folding. |

---

## Running

```bash
# Built-in Python verifier (zero dependencies, ~0.5 s; part of `make test-fast`)
make verify-ptx
# or directly:
python3 formal/verify_field_ptx.py

# Optional universal SMT proofs (if z3-solver is installed)
pip install z3-solver
python3 formal/verify_field_ptx.py --require-z3

# Optional Lean 4 check (requires Lean 4 / elan)
lean formal/EcDlpProofs.lean
```

> **Evidence note:** `verify_field_ptx.py` is **host-verified** in every `make test-fast` / CI run. `EcDlpProofs.lean` is a draft that has **not** yet been type-checked by `lean` in CI — PRs wiring Lean 4 into CI or extending SMT proofs to `pre80` / `curve125_ws.cu` are welcome.
