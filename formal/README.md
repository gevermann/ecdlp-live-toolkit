# Scoped Formal Verification & Bit-Exact Arithmetic Proofs

Rather than trying to formalize all of NFS or entire CUDA kernels, this directory targets the **exact high-risk algebraic and limb-bound invariants** where subtle bugs hide:

| Artifact | Status | What It Proves / Checks |
|---|---|---|
| [`verify_field_ptx.py`](verify_field_ptx.py) | **Runnable & CI-ready** (zero deps; optional Z3 SMT mode) | 1. **`pre96_field32.cuh` ($p = 2^{96} - 17$):** Bit-exact PTX simulation of `red1_32`, `crandall_fold96` (incl. Fold-3 `ov2 == 1` stress), `fadd32`, `fsub32`, `fmul32` (incl. all-`0xFFFFFFFF` carry proof). Automatically runs **Z3 `BitVec(96/192)` universal `unsat` proofs** when `z3-solver` is installed.<br>2. **`eccp109/src/rho109.cu` (`4×29b`, `-DW109_R116`):** Exact limb-bound & excess-borrow simulation of fused `d_mm_sub_p_29` ($ab/2^{116} + p - y \in [0, 3p)$) and `d_msqr_sub2_p2_29` ($a^2/2^{116} + 2p - x - m_x \in [0, 4p)$) on the real `eccp109` and `secp112r1` primes.<br>3. **`ss_128` & `ss_k2`:** `C_2`-folded `OneMissTable` soundness & exact Cohen Alg 2.6.7 Bareiss `int_lll_4d` Gram–Schmidt invariant (`d[0..4]`, `mu[i][j]`) against full recomputation. |
| [`EcDlpProofs.lean`](EcDlpProofs.lean) | **Draft — not locally type-checked** (`lean` not installed on authoring host) | Core `sorry`-free Lean 4 theorems for Crandall `2^96 - 17` folding, `red1_32` carry-iff-`≥ p`, `fsub32` non-borrow bound, `OneMissTable` recovery over `ZMod N`, and `C_2` antisymmetric folding. |

## Running

```bash
# Built-in Python verifier (zero dependencies, ~0.5 s)
make verify-ptx
# or directly:
python3 formal/verify_field_ptx.py

# Optional universal SMT proofs (if z3-solver is installed)
pip install z3-solver
python3 formal/verify_field_ptx.py --require-z3

# Optional Lean 4 check (requires Lean 4 / elan)
lean formal/EcDlpProofs.lean
```

> **Verification honesty note:** `verify_field_ptx.py` runs and passes cleanly in standard Python 3 on this host and in CI. `EcDlpProofs.lean` has **not** yet been type-checked by `lean` on this host — PRs installing Lean 4 in CI or extending proofs to `pre80` / `curve125_ws.cu` are explicitly invited (see Open Challenges in `README.md`).
