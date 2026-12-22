#!/usr/bin/env bash
# Preflight + build + launch helper for bn128_cc on a local-NVMe Linux host.
set -euo pipefail

WORK_DIR="${1:-/mnt/nvme0/bn128_cc}"
MODE="${2:-opta-gcs87}"
M0="${3:-9}"
THREADS="${4:-$(nproc)}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CC_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

echo "=== Building bn128_cc (native + liburing if installed) ==="
make -C "$CC_DIR" clean all

echo "=== Running selftest ==="
"$CC_DIR/bn128_cc" selftest

echo "=== Running CPU microbench ==="
"$CC_DIR/bn128_cc" bench

echo "=== Running disk-backed E2E test (preset=test) ==="
"$CC_DIR/bn128_cc" run --preset test --mode "$MODE" --work-dir "$WORK_DIR/_test_e2e" --threads "$THREADS"
rm -rf "$WORK_DIR/_test_e2e"

echo "=== Running out-of-core streaming test (preset=test-stream) ==="
"$CC_DIR/bn128_cc" run --preset test-stream --mode "$MODE" --work-dir "$WORK_DIR/_test_stream" --threads "$THREADS" --shards 16 --max-tiles 2
rm -rf "$WORK_DIR/_test_stream"

echo "=== Running NVMe O_DIRECT + io_uring bench (2048 MiB) ==="
"$CC_DIR/bn128_cc" io_bench "$WORK_DIR" 2048

echo "=== Running full campaign dry-run preflight ==="
"$CC_DIR/bn128_cc" run --preset full --mode "$MODE" --m0 "$M0" --work-dir "$WORK_DIR" --threads "$THREADS" --dry-run

echo ""
echo "Preflight complete. Use tmux + --target-file + --resume when running full campaign:"
echo "  tmux new -s bn128 '$CC_DIR/bn128_cc run --preset full --mode $MODE --m0 $M0 --work-dir $WORK_DIR --threads $THREADS --shards 4096 --comb-bits 20 --target-file /path/to/bn128_target.hex --resume 2>&1 | tee -a $WORK_DIR/campaign.log'"
