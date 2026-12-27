# `solvers/small` — CPU/CUDA Precomputed Rho (`ecdlp-36/52/64`, `ss-36/52/68`)

Lightweight Bernstein–Lange precomputed Pollard's rho solvers for the six small/medium `ecdlp.live` curves:
- **`pre.c`**: Portable C11 CPU solver for `ecdlp-36/52/64` and `ss-36/52/68` (`field68.inc` supplies Montgomery $R = 2^{128}$ + binary-EEA inverse for 68-bit `ss-68`).
- **`pre64.cu`**: CUDA RTX 5090 port for `ecdlp-64` (`~35 Gsteps/s`).

## Build

```bash
mkdir -p runner/bin runner/tables
cc -O3 -DBITS=36 solvers/small/pre.c -lpthread -o runner/bin/pre36
cc -O3 -DSS=36   solvers/small/pre.c -lpthread -o runner/bin/pre_ss36
cc -O3 -DBITS=52 solvers/small/pre.c -lpthread -o runner/bin/pre52
cc -O3 -DSS=52   solvers/small/pre.c -lpthread -o runner/bin/pre_ss52
cc -O3 -DBITS=64 solvers/small/pre.c -lpthread -o runner/bin/pre64
cc -O3 -DSS=68   solvers/small/pre.c -lpthread -o runner/bin/pre_ss68
```

`pre.c` enforces a startup **`DPBITS` + walk-lineage self-check** so mismatched binaries and tables fail immediately instead of hanging forever. See [docs/TABLES.md](../../docs/TABLES.md) for table build/download details (including the note on rebuilding the four older HF tables locally).
