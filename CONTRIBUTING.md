# Contributing to `ecdlp-live-toolkit`

Thank you for helping push these educational `ecdlp.live` solvers, docs, and proofs further!

## Workflow

1. **Always use a feature branch and Pull Request** (never push directly to `main`).
2. Run the fast local checks before opening a PR:
   ```bash
   make test-fast
   make lint-docs
   ```
3. For changes touching `solvers/eccp109/`, `solvers/bn96/`, or `runner/`, also run:
   ```bash
   make test-all
   ```
4. For changes touching `*.cu` / `*.cuh` arithmetic:
   - Run `make verify-ptx` (and `python3 formal/verify_field_ptx.py --require-z3` if you have `z3-solver` installed).
   - GitHub Actions `cuda-compile` builds `sm_89` (RTX 4090) and `sm_120` (RTX 5090).

## Submitting GPU / CPU Benchmarks

Use the one-command benchmark script on any NVIDIA CUDA host:

```bash
SM=120 bash tools/gpu_bench.sh all      # RTX 5090 (use SM=89 for RTX 4090, SM=86 for RTX 3090)
```

Paste the generated Markdown table into a GitHub Issue using the **Benchmark Submission** template.

## Evidence & Honesty Standards

- Clearly separate **host-tested**, **simulator-verified**, **`nvcc` CI-compiled**, and **live GPU-benchmarked** numbers.
- Do not extrapolate unmeasured throughput or independent-Poisson 2-core estimates as verified campaign costs.

## Sharing Precomputed Tables & Shards

- **Never commit multi-GB tables or `.dp` shards to git.**
- Publish or submit PRs on **[huggingface.co/datasets/gevermann/ecdlp-live-tables](https://huggingface.co/datasets/gevermann/ecdlp-live-tables)**, or share links in a GitHub Discussion.
- All `eccp-109` shards must use `-DW109_R116`, default `W109_STEP_BITS=13`, and `solvers/eccp109/params/eccp109.txt` with a fresh random 64-bit `--seed`. Shards are always verified with `dpserver109 verify` before merging.
