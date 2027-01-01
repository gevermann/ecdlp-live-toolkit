# Contributing to `ecdlp-live-toolkit`

Welcome! Whether you are fixing a bug, adding a solver optimization, sharing precomputed curve shards, or writing tests, this guide walks through how contributions are built, verified, and merged into `ecdlp-live-toolkit`.

> **Quick Terms:** **ECDLP** (*Elliptic-Curve Discrete Logarithm Problem*) is the puzzle solved by this toolkit; **DP** (*Distinguished Point*) is a walk checkpoint saved so parallel workers can find collisions; **NFS** (*Number Field Sieve*) is the subexponential index-calculus algorithm used on pairing-friendly curves; **PTX** (*Parallel Thread Execution*) is NVIDIA's low-level GPU assembly language; **SMT** (*Satisfiability Modulo Theories*, via Z3) mathematically proves bit-level identities; **PR** (*Pull Request*) is the GitHub review workflow; and **CI** (*Continuous Integration*) automatically tests every PR on Linux and macOS.

---

## Workflow

1. **Always use a feature branch and Pull Request** — never push directly to `main`.
2. Run the fast local checks and markdown link checker before opening a PR:
   ```bash
   make test-fast
   make lint-docs
   ```
3. Run the full offline host suite whenever touching runners, shared math, or host C/C++ solvers:
   ```bash
   make test-all
   ```
4. For changes touching `*.cu` / `*.cuh` arithmetic:
   - Run `make verify-ptx` (and `python3 formal/verify_field_ptx.py --require-z3` if `z3-solver` is installed).
   - GitHub Actions [`.github/workflows/cuda-compile.yml`](.github/workflows/cuda-compile.yml) compile-checks all 17 CUDA targets across `sm_89` (RTX 4090) and `sm_120` (RTX 5090).

---

## Submitting GPU / CPU Benchmarks

Use the one-command benchmark script on any NVIDIA CUDA host:

```bash
SM=120 bash tools/gpu_bench.sh all      # RTX 5090 (use SM=89 for RTX 4090, SM=86 for RTX 3090)
```

Paste the generated Markdown table into a GitHub Issue using the **Benchmark Submission** template.

---

## Evidence & Honesty Standards

- Clearly separate **host-verified** checks, **simulator/SMT-verified** checks, **`nvcc`-CI-compiled** targets, and **live GPU-benchmarked** measurements.
- Never extrapolate unmeasured GPU speedups or naive independent-Poisson NFS percolation estimates as verified campaign costs.

---

## Sharing Precomputed Tables & Shards

- **Never commit compiled binaries, `.so`/`.dylib` files, multi-GB tables, or `.dp` shards to git.**
- Publish or submit PRs on **[huggingface.co/datasets/gevermann/ecdlp-live-tables](https://huggingface.co/datasets/gevermann/ecdlp-live-tables)**, or share download links in a GitHub Discussion.
- All `eccp-109` shards must use `-DW109_R116`, default `W109_STEP_BITS=13`, and [`solvers/eccp109/params/eccp109.txt`](solvers/eccp109/params/eccp109.txt) with a fresh random 64-bit `--seed`. Every shard is independently verified with `dpserver109 verify` before merging.
