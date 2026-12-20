# Characteristic-3 Supersingular Pairing DLP Solver (`char3-97` & `char3-163`)

Zero-dependency, pure C++20 quasi-polynomial algorithm (QPA / BGJT / GKZ) discrete logarithm solver for the `ecdlp.live` characteristic-3 supersingular $k=6$ pairing curves:

- **`char3-97`**: $E(\mathbb{F}_{3^{97}}): y^2 = x^3 - x + 1$, modulus $t^{97} + t^{12} + 2$, cofactor $h=7$, 151-bit prime subgroup $n$, 923-bit target field $\mathbb{F}_{3^{6\cdot 97}}$.
- **`char3-163`**: $E(\mathbb{F}_{3^{163}}): y^2 = x^3 - x - 1$, modulus $t^{163} + 2t^{59} + 1$, cofactor $h=1$, 259-bit prime subgroup $n$, 1,550-bit target field $\mathbb{F}_{3^{6\cdot 163}}$.

No Magma, Sage, FLINT, NTL, or external libraries required — only a standard C++20 compiler (`clang++` or `g++`).

---

## Architecture

1. **Pairing & Curve Arithmetic (`gf3m.hpp`, `pairing3.hpp`)**
   - Bitsliced $\mathbb{F}_{3^m}$ arithmetic (`m=97` and `m=163`), modified Tate pairing with $\mathbb{F}_{3^{6m}}$ final exponentiation, RFC 9380 try-and-increment curve derivation, and ECDSA-SHA256 low-$s$ signing/verification.
2. **Frobenius Representation & Field Isomorphism (`gf3_12.hpp`, `frob_rep.hpp`, `frob_rep_163.hpp`)**
   - $\mathbb{F}_{3^{12}}$ arithmetic using Zech logarithms and an Artin–Schreier cubic solver.
   - Maps $\mathbb{F}_{3^{6m}}^\times$ into $\mathbb{F}_{3^6}[X]/(I_m(X))$ with $q = 81$ Frobenius representation $X \cdot h_1(X^{81}) - h_0(X^{81}) \equiv 0 \pmod{I_m(X)}$ (characteristic-3 trace splitting computes the isomorphism in ~3.5 s for $m=163$).
   - Exploits Galois automorphism orbits of the degree-1 factor base (`44,336` orbits for `char3-97` via 12-fold symmetry; `88,680` orbits for `char3-163` via 6-fold symmetry).
3. **Factor-Base Linear Algebra (`lin_alg.hpp`, `lin_alg_block.hpp`, `block_wiedemann.hpp`, `precompute_fb.cpp`, `precompute_fb_163.cpp`)**
   - **`char3-97`**: Sparse conjugate gradient (`Wiedemann / CG`) over the 151-bit subgroup $n$ (`44,336` unknowns).
   - **`char3-163`**: Full **Block Wiedemann** (`NW=12, M=36`, plus optional `--algo cg` Block CG backend in `lin_alg_block.hpp`) over the 259-bit prime $n$ (`88,680` unknowns):
     - Bucket-sorted CSR matrix exploiting $1 + c_1 + c_2 \equiv 0 \pmod n$ (only 1 Montgomery multiply per row) + 1-limb 60-bit Montgomery diagonal + 64 extra relations folded across all rows for full rank.
     - Zero-barrier 2-phase Krylov across CPU cores.
     - Subquadratic **Giorgi–Jeannerod–Villard `PM-Basis`** using 10-prime 60-bit NTT multiplication + Garner CRT reconstruction.
     - Sparse-$V$ Horner kernel evaluation.
4. **3-Layer Individual Logarithm Descent (`descent.hpp`, `descent_163.hpp`, `solve_char3_97.cpp`, `solve_char3_163.cpp`)**
   - **Layer 1**: Parallel continued-fraction rational reconstruction splitting degree $m$ into $\{1..8, 10, 12\}$-smooth (`char3-97`) or $\le 20$-smooth (`char3-163`) numerator/denominator polynomials over $\mathbb{F}_{3^6}$.
   - **Layer 2**: Single-threaded Classical Special-$Q$ lattice descent (`deg 13..20 -> <=12 -> <=8 -> A4 = {1,2,3,4,6,8}`).
   - **Layer 3**: On-the-fly $q=81$ bilinear QPA descent (`D=4 -> 3 -> 2 -> 1`, halving degrees 6 and 8 over $\mathbb{F}_{3^{12}}$ via GKZ parsimony) using $\sigma^i h_1^{M-i}$ templates, GKZ Remark 1 for $X^2 + X + p_0$, Frobenius flip, $q'=27$ fallback, and a 6/12-fold Galois orbit log cache.
   - Caches $\log_{\mathrm{FB}}(e(G, G))$ (bound to the factor-base SHA-256 fingerprint) in `<fb_path>.glog` after the first run so subsequent daily challenges only need a single target descent.

---

## Build & Test

```sh
make -C solvers/char3 all
make -C solvers/char3 test
```

The test suite verifies:
- `test_phase1`: $\mathbb{F}_{3^m}$ arithmetic, curve points, RFC 9380 derivation, ECDSA-SHA256 round-trip, Tate pairing bilinearity, and live `char3-97` proof verification.
- `test_phase2` / `test_phase2_163`: $\mathbb{F}_{3^{12}}$ arithmetic, Artin–Schreier solver, isomorphism $\phi$, GKZ Remark 1, Frobenius flip, and Classical Special-$Q$ identities mod $I_m$.
- `test_phase3`: Subfield coordinate bijections, fast smoothness filter, and `char3-97` Special-$Q$ descent.
- `precompute_fb_163 --test-only`: 60-bit NTT, `PM-Basis`, and end-to-end synthetic Block Wiedemann kernel tests (`<4,12>` and `<12,36>`).

---

## Usage

### 1. Precompute Factor-Base Tables (One-Time per Curve)

```sh
# char3-97 (~1.77 MB table, 44,336 orbits)
./solvers/char3/precompute_fb --out solvers/char3/fb_char3_97.bin --threads 10

# char3-163 (~3.54 MB table, 88,680 orbits)
./solvers/char3/precompute_fb_163 --out solvers/char3/fb_char3_163.bin --threads 12
```

### 2. Solve a Challenge & Sign an `ecdlp.live` Proof

```sh
# Offline self-test
./solvers/char3/solve_char3_97 --fb solvers/char3/fb_char3_97.bin --self-test --threads 10
./solvers/char3/solve_char3_163 --fb solvers/char3/fb_char3_163.bin --self-test --threads 10

# Live challenge (caches log_fb(e(G,G)) in <fb>.glog on first run)
./solvers/char3/solve_char3_97 \
  --fb solvers/char3/fb_char3_97.bin \
  --qx <xHex> --qy <yHex> --round <round> --handle <handle> --threads 10

./solvers/char3/solve_char3_163 \
  --fb solvers/char3/fb_char3_163.bin \
  --qx <xHex> --qy <yHex> --round <round> --handle <handle> --threads 10
```

---

## Measured Benchmarks (Apple M6, 12-Core Laptop)

| Curve | Orbits | Table Size | Precomputation | Cold Solve (`g` + `Q`) | Warm Solve (cached `.glog`) | Live Round `34973812` Result |
|---|---:|---:|---:|---:|---:|---|
| **`char3-97`** | 44,336 | 1.77 MB | ~4 min (CG) | ~4 min | **2m 14s** (`133.98s`) | Verified Proof `#3689` (`gunnar`) |
| **`char3-163`** | 88,680 | 3.54 MB | ~30m 30s (`~11m` w/ tuned NTT cutoff) | **12m 30s** (`749.99s`) | **~6m 06s** (`365.8s`) | Server-verified receipt `#3` (`pending_validation`, `leafIndex=1`, `gunnar`) |
