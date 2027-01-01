# `solvers/common` — Shared Pure-Stdlib Python & Unified `W109` C Modules

Rather than copying the same mathematical helpers and distributed collision-search servers into a dozen separate solver folders (where a bug fix in one copy silently misses another), `solvers/common/` holds the single canonical implementation of shared building blocks used across `ecdlp-live-toolkit`.

> **Jargon Guide (First-Use Definitions):** **Stdlib** (Python 3.9+ standard library, zero `pip` installs); **Miller–Rabin** (fast deterministic/probabilistic prime test); **Tonelli–Shanks** (modular square root mod prime $p$); **LLL / 2D Gauss** (*Lenstra–Lenstra–Lovász* and 2D Lagrange–Gauss lattice basis reduction); **RFC 9380 `expand_message_xmd`** (standard cryptographic byte expander for hash-to-curve); **Pollard's rho** (random-walk collision search); **DP** (*Distinguished Point*, walk checkpoint); and **`W109_R96` / `W109_R116`** (compile-time radix flags distinguishing `bn-96` 3×32b vs `eccp-109`/`secp112r1` 4×29b Montgomery arithmetic).

---

## 1. `py_nt.py` — Shared Pure-Stdlib Python Number Theory

[`py_nt.py`](py_nt.py) provides clean-room Python 3.9+ implementations reused by `runner/derive_q.py`, `runner/ecdlp.py`, and Python scripts across `solvers/` (`bls12_256`, `bn96`, `cp3_240`, `mnt4_126`, `mnt4_298`, `mnt6_124`, `mnt6_159`, `ss_128`, `ss_k2`, `ss384`, `ss512_trapdoor`):
- `is_prime_mr(n)` — Sorenson–Webster deterministic Miller–Rabin for $n < 3.317\times 10^{24}$ (and strong bases above).
- `tonelli_shanks(a, p, raise_on_nonresidue=False)` — Modular square root mod prime $p$.
- `poly_trim`, `poly_divmod`, `poly_mul_mod`, `poly_pow_mod` — Polynomial arithmetic over $\mathbb{F}_p[x]$.
- `gauss_reduce_2d(u, v)` & `int_lll(basis, delta=(3, 4))` — Exact integer 2D and rational-Gram–Schmidt LLL lattice reduction.
- `ec_add(P, Q, a, p)` & `ec_mul(k, P, a, p)` — Short Weierstrass affine addition and Jacobian scalar multiplication.
- `expand_message_xmd_prime`, `expand_message_xmd`, `hash_to_field` — RFC 9380 SHA-256 / SHA-512 expanders.

---

## 2. `w109/` — Unified `W109` Host C Code (`bn96` + `eccp109`)

[`w109/`](w109/) unifies the host C implementation shared by [`solvers/bn96/`](../bn96/README.md) (`-DW109_R96`) and [`solvers/eccp109/`](../eccp109/README.md) (`-DW109_R116`, plus `-DW109_R128`):
- `walk109.h` — Parameterized Montgomery field/EC arithmetic, deterministic walk step table, and `.dp`/`.dp16`/`.tbl` record headers.
- `rho109cpu.c` — Multi-threaded CPU Pollard's rho walker (`table_mode` & online).
- `dpserver109.c` — Distributed DP collision server (`serve`, `convert`, `verify`, Bloom/shard hardening).
- `hosttest.c` — Host arithmetic & step parity verifier cross-checked against Python big integers.

Thin forwarding shims (`#include "../../common/w109/..."`) remain in `solvers/bn96/src/` and `solvers/eccp109/src/` so every Makefile, `tests/test_e2e_offline.py`, and CUDA CI target works unchanged.

---

## Verification
- **Host-verified:** `python3 tests/test_runner_lifecycle.py`, `python3 tests/test_audit_regressions.py`, `make -C solvers/bn96 test`, and `make -C solvers/eccp109 test`.
