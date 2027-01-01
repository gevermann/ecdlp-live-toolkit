# `solvers/bls12_256` — Cyclic-Correlation Planner & Analysis (`bls12-256`)

`bls12-256` is an unbroken 256-bit pairing-friendly elliptic curve on [ecdlp.live](https://ecdlp.live) (`172`-bit prime subgroup $r$, 3,070-bit target field $\mathbb{F}_{p^{12}}$). On paper, its generic curve security is ~85 bits. However, because $r - 1$ breaks down into unusually small prime factors, a **cyclic-correlation** attack shrinks the required arithmetic work down to ~$2^{57.6}$ operations — nearly **27 orders of magnitude** in base-2 smaller than Pollard's rho! The catch is memory: even with aggressive compression, storing intermediate results currently takes hundreds of terabytes, making `bls12-256` memory-bound rather than compute-bound. This directory provides the exact parameter verifier and storage/compute planner (`bls12_256_cc_plan.py`) for researchers hunting for a memory-breaking variant.

> **Jargon Guide (First-Use Definitions):** **ECDLP** (*Elliptic-Curve Discrete Logarithm Problem*); **SOTA** (*State of the Art*, fastest known public algorithm/analysis); **Cyclic Correlation** (converting discrete logs into polynomial cross-correlations over a smooth subgroup of order $d \mid r - 1$); **CRT / NTT** (*Chinese Remainder Theorem / Number-Theoretic Transform*, exact polynomial multiplication mod smaller primes); **Bluestein / Mixed-Radix 5-Smooth NTT** (handling transform sizes whose power-of-2 factor $v_2(D)=3$ prevents standard radix-2 NTTs under $2^{50}$); **Hoeffding bound** (probabilistic bound letting us use `11` 50-bit primes instead of `12` with negligible false-positive risk); **GCS** (*Golomb-Coded Sets* disk compression); **DP** (*Distinguished Point* filter cutting storage by $2^{t/2}$); and **GLV-6** (*Gallant–Lambert–Vanstone* 6-fold curve symmetry).

---

## Key SOTA Parameter Findings (`bls12_256_cc_plan.py`)

- **Curve parameters:** $u = \text{0x77a11f9b687}$, $p$ 256-bit, $r$ 172-bit, $\log_2 p / \log_2 r = 1.4908 > 4/3$ (`L = 1` exact theorem applies).
- **Exact smooth subgroup:** $r - 1 = 2^4 \cdot 3^3 \cdot 9001 \cdot 208111 \cdot 4937791 \cdot 16913489 \cdot 8220868982407^2$, giving $d = 2^3 \cdot 3 \cdot 9001 \cdot 208111 \cdot 4937791 = 221{,}988{,}125{,}131{,}963{,}224 \approx 2^{57.623}$ ($1.34\times r^{1/3}$) and $\omega^{d/12} \equiv p \pmod r$.
- **Why single-$P$ power-of-2 NTT fails:** $v_2(D) = 3$ forces $\operatorname{lcm}(12 n_1, P) \ge D/4 \approx 2^{55.62}$, leaving zero $< 2^{50}$ primes. Switching to **5-smooth Bluestein / mixed-radix CRT** ($M = 2^{11} \cdot 3^4 \cdot 5^3$) yields `12 × < 2^50` deterministic primes (`600b`) or **`11 × < 2^50`** Hoeffding-bounded primes (`18*D = 2^61.793`, `DP=20`: **`296.2 TB`** peak GCS at `2^76.88` ops; `DP=24`: `74.1 TB`).

---

## Verification & Run

- **Host-verified (`make test-fast` / `tests/test_audit_regressions.py`):** Verifies $R\cdot G = O$, $\omega^{d/12} \equiv p \pmod r$, 5-smooth CRT prime sufficiency, Hoeffding peak-storage estimates, and $G_1$ GLV-6 fallback constants in pure Python 3.9+ stdlib.
```bash
python3 solvers/bls12_256/bls12_256_cc_plan.py selftest
python3 solvers/bls12_256/bls12_256_cc_plan.py plan
```

## Credits
- **Juho Hanhimäki** (`MIT License`: [`cyclic-correlation-gaussian-period-dlp`](https://github.com/juho-hanhimaki/cyclic-correlation-gaussian-period-dlp), [`bls12-184-campaign`](https://github.com/juho-hanhimaki/bls12-184-campaign)) — Hoeffding-bounded CRT relaxation, DP-free Freeze-and-Stream law, and write-once index sidecar.
- **Gautam Botrel** (`gbotrel/orbit-batch`) — Cube-root Gaussian-period framework.
