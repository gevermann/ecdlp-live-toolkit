# Characteristic-3 Supersingular Pairing DLP Solver (`char3-97` & `char3-163`)

Most elliptic curves in cryptography work over clock-arithmetic modulo a prime $p$. **Characteristic-3** curves instead work over polynomials whose coefficients live in $\{0, 1, 2\}$ (base-3 arithmetic). That extra algebraic structure makes them vulnerable to a fast **Quasi-Polynomial Algorithm (QPA)** that breaks down target elements into tiny degree-1 polynomials, looks up their precomputed logs, and recovers the secret key in seconds — with zero external libraries like Magma or FLINT.

> **Jargon Guide (First-Use Definitions):** **DLP** (*Discrete Logarithm Problem*); **QPA / BGJT / GKZ** (*Quasi-Polynomial Algorithm* by Barbulescu–Gaudry–Joux–Thomé and Göloğlu–Granger–McGuire–Zumbrägel); **$\mathbb{F}_{3^m}$** (finite field of $3^m$ elements represented via bitsliced base-3 arithmetic); **Tate pairing** (map from curve points into $\mathbb{F}_{3^{6m}}^\times$); **FB** (*Factor Base*, table of irreducible degree-1 orbit logarithms); **CG / Block Wiedemann** (*Conjugate Gradient / Block Wiedemann* sparse linear algebra); **PM-Basis / NTT / CRT** (subquadratic polynomial matrix reduction using 60-bit *Number-Theoretic Transforms* and *Chinese Remainder Theorem*); **Half-XGCD** (fast subquadratic extended polynomial GCD for continued-fraction rational reconstruction); and **RFC 9380 `TI_RO_`** (try-and-increment hash-to-curve).

---

## Live Standings (`2027-01-01`) & Curve Specs

- **`char3-97`:** $E(\mathbb{F}_{3^{97}}): y^2 = x^3 - x + 1$, $n$ 151-bit, $h = 7$, `44,336` orbits (`1.77 MB` FB). **Live `ecdlp.live` #1: `3.03 s` (`3,033 ms`, `gunnar` — toolkit holds #1).**
- **`char3-163`:** $E(\mathbb{F}_{3^{163}}): y^2 = x^3 - x - 1$, $n$ 259-bit, $h = 1$, `88,680` orbits (`3.54 MB` FB). **Live `ecdlp.live` #1: `15.56 s` (`15,556 ms`, `jgajek` 32 threads; #2 `16.83 s` `odinfree`).**

---

## Architecture & `char3-163` Layer-1 Upgrade

1. **Bitsliced $\mathbb{F}_{3^m}$, Tate Pairing & Isomorphism (`gf3m.hpp`, `gf3_12.hpp`, `frob_rep*.hpp`):** Maps $\mathbb{F}_{3^{6m}}^\times$ into $\mathbb{F}_{3^6}[X]/(I_m(X))$ with $q=81$ Frobenius representation and Galois orbit reduction (`12`-fold for `char3-97`, `6`-fold for `char3-163`).
2. **Factor-Base Linear Algebra (`precompute_fb.cpp`, `precompute_fb_163.cpp`, `block_wiedemann.hpp`):** Sparse CG (`char3-97`) and Block Wiedemann (`NW=12, M=36`, optional `--algo cg`) with 60-bit Harvey/Shoup `Ntt60` `PM-Basis` (`precompute_fb_163 --test-only` host-verified).
3. **3-Layer Individual-Log Descent (`descent.hpp`, `descent_163.hpp`):**
   - **Layer 1 (`char3-163` upgrade):** Computes `(r1, t1)` inline during a **single half-XGCD pass** (eliminating double XGCD replay on every hit), tests Frobenius smoothness degrees **descending (`20..11`)** for fast rejection, and exposes `--l1-window-ms MS` and `--fast-cost COST` tuning flags.
   - **Layer 2 & Layer 3:** Wave-parallel Classical Special-$Q$ lattice descent + Galois-deduplicated $q=81$ bilinear QPA descent (`Q27FastSearch` + direct $O(81)$ `2 -> 1` eliminant). Caches $\log_{\mathrm{FB}}(e(G, G))$ in `<fb_path>.glog`.
4. **Persistent `--serve` Mode (`solve_char3_{97,163}`):** Prints `[SERVE] ready (...)`, reads `<qx_hex> <qy_hex> [<round> <handle>] | QUIT`, prints `SOLVED 0x<d_hex> <sec>s`, and integrates directly with [`runner/daily.py`](../../runner/daily.py).

---

## Build, Verification & Usage

All checks below are **host-verified** (`-Wall -Wextra -Werror` C++20, zero external dependencies):
```bash
make -C solvers/char3 all test

# Precompute factor-base tables (one-time per curve)
./solvers/char3/precompute_fb --out solvers/char3/fb_char3_97.bin --threads 10
./solvers/char3/precompute_fb_163 --out solvers/char3/fb_char3_163.bin --threads 12

# Self-test, single solve, and persistent --serve daemon
./solvers/char3/solve_char3_97 --fb solvers/char3/fb_char3_97.bin --self-test --threads 10
./solvers/char3/solve_char3_163 --fb solvers/char3/fb_char3_163.bin --self-test --threads 12 \
  --l1-window-ms 1200 --fast-cost 3500
./solvers/char3/solve_char3_163 --fb solvers/char3/fb_char3_163.bin --serve --threads 12
```
