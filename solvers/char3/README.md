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
   - Maps $\mathbb{F}_{3^{6m}}^\times$ into $\mathbb{F}_{3^6}[X]/(I_m(X))$ with $q = 81$ Frobenius representation $X \cdot h_1(X^{81}) - h_0(X^{81}) \equiv 0 \pmod{I_m(X)}$ using deterministic embedded roots $t_{\text{img}}(X)$ algebraically verified at startup (`~9 ms` init).
   - Exploits Galois automorphism orbits of the degree-1 factor base (`44,336` orbits for `char3-97` via 12-fold symmetry; `88,680` orbits for `char3-163` via 6-fold symmetry).
3. **Factor-Base Linear Algebra (`lin_alg.hpp`, `lin_alg_block.hpp`, `block_wiedemann.hpp`, `precompute_fb.cpp`, `precompute_fb_163.cpp`)**
   - **`char3-97`**: Sparse conjugate gradient (`Wiedemann / CG`) over the 151-bit subgroup $n$ (`44,336` unknowns).
   - **`char3-163`**: Full **Block Wiedemann** (`NW=12, M=36`, plus optional `--algo cg` Block CG backend in `lin_alg_block.hpp`) over the 259-bit prime $n$ (`88,680` unknowns):
     - Bucket-sorted CSR matrix exploiting $1 + c_1 + c_2 \equiv 0 \pmod n$ (only 1 Montgomery multiply per row) + 1-limb 60-bit Montgomery diagonal + 64 extra relations folded across all rows for full rank.
     - Zero-barrier 2-phase Krylov across CPU cores.
     - Subquadratic **Giorgi–Jeannerod–Villard `PM-Basis`** using 10-prime 60-bit NTT multiplication + Garner CRT reconstruction.
     - Sparse-$V$ Horner kernel evaluation.
4. **3-Layer Individual Logarithm Descent (`descent.hpp`, `descent_163.hpp`, `solve_char3_97.cpp`, `solve_char3_163.cpp`)**
   - **Layer 1**: Parallel continued-fraction rational reconstruction over $\mathbb{F}_{3^6}[X]$ using branchless 10-bit-per-trit packed `GF729::exp64` polynomial arithmetic and a short cost-scored search window, splitting degree $m$ into $\{1..12\}$-smooth (`char3-97`) or $\le 20$-smooth (`char3-163`) numerator/denominator polynomials.
   - **Layer 2**: Wave-parallel Classical Special-$Q$ lattice descent (`deg 13..20 -> <=12 -> <=8 -> A4 = {1,2,3,4,6,8}`) with parallel $\delta=0$ / $\delta=1$ search, degree-prioritized parallel batches, and $R_{\text{real}}$-first early rejection for $D \le 5$.
   - **Layer 3**: Batched, Galois-deduplicated $q=81$ bilinear QPA descent (`Phase B1` parallel `deg 4` expansion + `Phase B2` zero-barrier dynamic queue for all unique `deg 3` and `deg 2` leaves across all CPU cores):
     - $O(81)$ $\mathbb{F}_{81}^3$ algebraic eliminant solver for Direct Projective `2 -> 1` (50x faster than projective line scanning).
     - Lower-Hessenberg degree-6 polynomial resultant/GCD root finder (`Q27FastSearch`) over $\mathbb{F}_{27}$ with early structural-trap detection.
     - Zero-allocation stack `SmallPoly12` factorers, forward-only $\mathbb{F}_{81}$ Gaussian elimination, 3-bucket unreduced Montgomery linear-log accumulation (`Mod151Ctx` / `Mod259Ctx`), and a 64-shard Galois orbit log cache.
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

| Curve | Orbits | Table Size | Precomputation | Warm Solve (cached `.glog`, 12 thr) | Live Round `34973812` Result |
|---|---:|---:|---:|---:|---|
| **`char3-97`** | 44,336 | 1.77 MB | ~4 min (CG) | **2.80s** live / **3.25s** self-test (was `59.94s` / `133.98s`) | Verified Proof `#3689` (`gunnar`) |
| **`char3-163`** | 88,680 | 3.54 MB | ~30m 30s (`~11m` w/ tuned NTT cutoff) | **17.55s** live / **18.94s** self-test (was `365.8s`) | Server-verified receipt `#3` (`leafIndex=1`, `gunnar`) |
