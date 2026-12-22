# `mnt6_159` — SexTNFS `K_{3,7} + PURE Phi_8 (Z^4 + 1)` Core for `mnt6-159`

Clean-room MIT algebraic foundation and empirical 6D norm sampler for the unbroken `mnt6-159` pairing target on `ecdlp.live` (`p = 159b`, `n = 158b`, `h = 3`, `k = 6`, `954`-bit `F_{p^6}`).

## Key Upgrade Over `solvers/mnt6_124/`
- **Exact identity:** `p = t^2 - 2t + 2 = 4x^2 + 1`, `|x| = 395,554,295,667,128,312,395,673` (`79b`).
- **Same base cubic field:** `p mod 7 == 5`, so `K_3 = Q[w]/(w^3 + w^2 - 2w - 1)` is irreducible mod `p`.
- **Cleaner `Phi_8` twist (`c = 0`):** `M = +2|x| = 791,108,591,334,256,624,791,346` (`80b`) satisfies **both** `(M | p) = -1` (non-square in `F_{p^3}`) **and** `M^2 + 1 ≡ 0 (mod p)`.
  - `g`-side: `K_g = K_3[Z]/(Z^2 - M)` (`deg 6`).
  - `f`-side: **`K_f = K_3[Z]/(Z^4 + 1)`** (`deg 12`, pure `Phi_8` — replaces `Z^4 - 8Z^2 + 17`, cutting both `Nf` and Schirokauer multiplication cost!).
  - Common automorphism: `C_6 = C_3 × C_2`.

## Verified Results (`python3 solvers/mnt6_159/mnt6_159_algebra.py all`)
- Curve membership, `R * G == O`, Tate pairing bilinearity in `F_{p^6}^*`, Frobenius (`w^p = sigma^1(w)`, `X^p = -X`), `C_6` orbit canonical direction (`6` ideals), and `Z^4 + 1 == 0` ring identity: **PASS**.
- Empirical 6D norm distribution (`2,000` random samples, `a != 0` and coprime `gcd(*a, *b) == 1`):
  - `H = 32` (`box ~2^32.5`, `n=1958`): `Ng` med `267b` (`p10 = 258b`) | `Nf(Z^4 + 1)` med **`65b`** (`p10 = 57b`).
  - `H = 64` (`box ~2^38.5`, `n=1969`): `Ng` med `272b` (`p10 = 265b`) | `Nf(Z^4 + 1)` med **`77b`** (`p10 = 69b`).
  - `H = 96` (`box ~2^42.0`, `n=1963`): `Ng` med `276b` (`p10 = 268b`) | `Nf(Z^4 + 1)` med **`84b`** (`p10 = 76b`).

## Status
Algebraic core verified locally (zero-spend). Full solve requires scaling `solvers/mnt6_124/` 6D GPU sieve + `solvers/bwc_gfr/` LA (`~208×` sieve work / `~17M` pre-filter FB vs `mnt6-124`).
