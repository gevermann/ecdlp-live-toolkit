# Scoped Formal Verification & Bit-Exact Arithmetic Proofs

When writing ultra-fast elliptic-curve arithmetic by hand in **PTX** (NVIDIA's low-level GPU assembly) or integer lattice solvers, a single off-by-one carry bug can silently corrupt one in a billion steps. Rather than trying to formally verify an entire multi-thousand-line solver at once, this directory targets the **exact high-risk mathematical invariants** where subtle carry, borrow, or lattice bugs hide.

> **Quick Terms:** **ECDLP** (*Elliptic-Curve Discrete Logarithm Problem*) is the puzzle solved by this toolkit; **PTX** (*Parallel Thread Execution*) is NVIDIA's GPU intermediate assembly; **SMT** (*Satisfiability Modulo Theories*, e.g. Z3) proves algebraic statements over all possible inputs at once; **Crandall / Solinas primes** are special primes like $2^{96} - 17$ or $2^{160} - 2^{31} - 1$ whose modular reduction simplifies to shifts and small multiplies; **LLL** (*Lenstra–Lenstra–Lovász*) shrinks lattice basis vectors; and **GLV** (*Gallant–Lambert–Vanstone*) uses curve endomorphisms to fold 6 equivalent points into one canonical representative.

---

## Verification Artifacts

| Artifact | Verification Status | What It Proves / Checks |
|---|---|---|
| [`verify_field_ptx.py`](verify_field_ptx.py) | **Host-verified & CI-gated Python specification model** (`make verify-ptx`; zero dependencies; does **not** parse/compile `.cu`/`.cuh`/`.hpp` files directly; optional `--require-z3` SMT mode) | 1. **Model of `pre96_field32.cuh` ($p = 2^{96} - 17$):** Python PTX-carry model of `red1_32`, fused `crandall_fold96` (`ov2 \| cy`, incl. Fold-3 `ov2 == 1` stress), `fadd32`, `fsub32`, and `fmul32` (incl. all-`0xFFFFFFFF` carry checks). When optional `z3-solver` is installed, runs **Z3 `BitVec(96/192)` universal `unsat` proofs for `red1_32`, `fadd32`, and `fsub32`** (skipped when `z3-solver` is absent).<br>2. **Model of `eccp109/src/rho109.cu` (`4×29b`, `-DW109_R116`):** Python limb-bound & excess-borrow model of fused `d_mm_sub_p_29` ($ab/2^{116} + p - y \in [0, 3p)$) and `d_msqr_sub2_p2_29` ($a^2/2^{116} + 2p - x - m_x \in [0, 4p)$) on `eccp-109` and `secp112r1`.<br>3. **Model of `prime_mid/prime_mid_field.hpp` (32-bit limb engines):** Python models of Crandall/Solinas folding ($2^{144}-1869$, $2^{160}-2^{31}-1$, $2^{192}-2^{64}-1$) and 5×32b CIOS Montgomery multiply (`bn-160`, incl. `uint64_t` accumulator non-overflow and `t[5] == 1` final subtraction checks).<br>4. **Direct Python imports from `ss_128` & `ss_k2`:** Imports and tests `solve_ss128.OneMissTable` (legacy 2-tuple & `C_2`-folded 3-tuple elimination soundness) and `solve_ss_k2.int_lll_4d` (Cohen Alg. 2.6.7 Bareiss vs full Gram–Schmidt recomputation). |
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
