#!/usr/bin/env bash
# Single-command Gate 3 benchmark for 4x/8x A100 SXM4 or 8x H100/H200 SXM.
# Usage:
#   bash solvers/bn128/gate3_bench.sh [LOG_M_GCS=26] [NVME_DIR=/tmp/bn128_gcs]
set -euo pipefail

LOG_M_GCS="${1:-26}"
NVME_DIR="${2:-/tmp/bn128_gcs}"
DIR="$(cd "$(dirname "$0")" && pwd)"

echo "=== [1/5] Hardware info ==="
nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv
nvidia-smi topo -m || true
nproc
free -h
df -h "$NVME_DIR" 2>/dev/null || df -h /tmp

SM="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '.')"
echo "=== [2/5] Building (SM=$SM) ==="
make -C "$DIR" clean all gpu gpu_e2e multi_gpu scale SM="$SM"

echo "=== [3/5] Host Gate 1 & Scale Tests ==="
"$DIR/test_gcs_dupset"
"$DIR/test_bn128_e2e"
"$DIR/test_bn128_scale"

echo "=== [4/5] GPU Correctness & Real Multi-GPU NVLink NTT ==="
"$DIR/ntt62_gpu" verify
"$DIR/orbit_gpu_test"
"$DIR/multi_gpu_ntt" verify-dist
NGPU="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l | tr -d ' ')"
if [ "$NGPU" -ge 2 ]; then
    "$DIR/multi_gpu_ntt" verify
    "$DIR/multi_gpu_ntt" bench
else
    "$DIR/ntt62_gpu" bench
fi

echo "=== [5/5] Real NVMe FastBucketGcs Benchmark (M=2^$LOG_M_GCS) ==="
"$DIR/test_bn128_scale" bench-gcs "$LOG_M_GCS" "$NVME_DIR"

echo "=== GATE 3 COMPLETE ==="
