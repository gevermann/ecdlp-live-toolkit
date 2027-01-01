#!/usr/bin/env bash
# End-to-end CUDA compilation + fieldtest + selftest suite for all 6 GPU solvers.
# Run on any machine with an NVIDIA GPU + nvcc (~3-5 minutes total, zero submissions):
#   SM=120 bash tests/test_cuda_e2e.sh   # RTX 5090 (Blackwell)
#   SM=89  bash tests/test_cuda_e2e.sh   # RTX 4090 (Ada)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SM="${SM:-120}"
DEV="${DEV:-0}"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/ecdlp_cuda_e2e.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

echo "=== CUDA E2E Suite (sm_${SM}, dev=${DEV}, tmp=${TMP}) ==="

echo "[1/6] pre64.cu: compile + fieldtest"
nvcc -O3 -std=c++17 -arch="sm_${SM}" "${ROOT}/solvers/small/pre64.cu" -o "${TMP}/pre64" -lpthread
"${TMP}/pre64" fieldtest "${DEV}"

echo "[2/6] pre80.cu: compile + fieldtest + bench + overwrite-guard"
nvcc -O3 -std=c++17 -arch="sm_${SM}" -I "${ROOT}/solvers/pre80" "${ROOT}/solvers/pre80/pre80.cu" -o "${TMP}/pre80" -lpthread
"${TMP}/pre80" fieldtest "${DEV}"
"${TMP}/pre80" bench "${DEV}"
touch "${TMP}/existing.raw"
if "${TMP}/pre80" build "${TMP}/existing.raw" 0 1 "${DEV}" 2>/dev/null; then
  echo "FAIL: pre80 build overwrote existing shard" >&2
  exit 1
fi
echo "  pre80 build overwrite guard: OK"

echo "[3/6] pre96.cu: compile + fieldtest + selftest"
nvcc -O3 -std=c++17 -arch="sm_${SM}" -I "${ROOT}/solvers/pre96" "${ROOT}/solvers/pre96/pre96.cu" -o "${TMP}/pre96" -lpthread
"${TMP}/pre96" fieldtest "${DEV}"
"${TMP}/pre96" selftest "${DEV}"

echo "[4/6] bn96/rho109.cu (-DW109_R96): compile + fieldtest + selftest"
nvcc -O3 -std=c++17 -arch="sm_${SM}" -DW109_R96 -I "${ROOT}/solvers/bn96/src" \
  "${ROOT}/solvers/bn96/src/rho109.cu" -o "${TMP}/rho96" -lpthread
"${TMP}/rho96" fieldtest "${ROOT}/solvers/bn96/params/bn96.txt" --dev "${DEV}"
"${TMP}/rho96" selftest  "${ROOT}/solvers/bn96/params/bn96.txt" --dpb 16 --seconds 10 --dev "${DEV}"

echo "[5/6] eccp109/rho109.cu (-DW109_R116): compile + fieldtest + selftest (32B & 16B --no-a) + Bloom filter"
nvcc -O3 -std=c++17 -arch="sm_${SM}" -DW109_R116 -I "${ROOT}/solvers/eccp109/src" \
  "${ROOT}/solvers/eccp109/src/rho109.cu" -o "${TMP}/rho109" -lpthread
cc -O3 -std=gnu11 -DW109_R116 -pthread -o "${TMP}/mkfilter109" "${ROOT}/solvers/eccp109/src/mkfilter109.c" -lm
"${TMP}/rho109" fieldtest "${ROOT}/solvers/eccp109/params/eccp109.txt" --dev "${DEV}"
"${TMP}/rho109" selftest  "${ROOT}/solvers/eccp109/params/eccp109.txt" --dpb 16 --seconds 10 --dev "${DEV}"
"${TMP}/rho109" selftest  "${ROOT}/solvers/eccp109/params/eccp109.txt" --dpb 16 --seconds 10 --no-a --dev "${DEV}"

# End-to-end GPU table-mode walk -> mkfilter109 build/verify -> cross-seed GPU online walk with --filter
mkdir -p "${TMP}/bf_tbl" "${TMP}/bf_online"
"${TMP}/rho109" walk "${ROOT}/solvers/eccp109/params/eccp109.txt" - - \
  --table-mode --node 0 --seed 0x1097ab1e --dpb 16 --epoch 1 --out "${TMP}/bf_tbl" --max-seconds 3 --dev "${DEV}"
"${TMP}/mkfilter109" build --dir "${TMP}/bf_tbl" --out "${TMP}/test.bf" --log2-mb 2
"${TMP}/mkfilter109" verify --filter "${TMP}/test.bf" --dir "${TMP}/bf_tbl" --fpr-probes 100000
"${TMP}/rho109" walk "${ROOT}/solvers/eccp109/params/eccp109.txt" \
  04cc974ebbcbfdc3636feb9f11c7 07611b0eb1229c0bfc5f35521692 \
  --node 1 --seed 0x0a11ce01 --dpb 16 --epoch 1 --out "${TMP}/bf_online" \
  --filter "${TMP}/test.bf" --max-seconds 3 --dev "${DEV}" > "${TMP}/bf_hits.out"
if [ -s "${TMP}/bf_hits.out" ]; then
  if grep -Evq '^FILTER_HIT node=[0-9]+ key=[0-9a-f]{16} id=[0-9a-f]{16} a_lo=[0-9a-f]{16} a_hi_s=[0-9a-f]{16}$' "${TMP}/bf_hits.out"; then
    echo "FAIL: malformed FILTER_HIT line(s):" >&2
    grep -Ev '^FILTER_HIT node=[0-9]+ key=[0-9a-f]{16} id=[0-9a-f]{16} a_lo=[0-9a-f]{16} a_hi_s=[0-9a-f]{16}$' "${TMP}/bf_hits.out" | head -n 5 >&2
    exit 1
  fi
fi
echo "  GPU Bloom filter e2e: OK ($(wc -l < "${TMP}/bf_hits.out") FILTER_HIT lines)"

echo "[6/6] prime_mid/prime_mid_rho.cu: compile + fieldtest + selftest"
nvcc -O3 -std=c++17 -arch="sm_${SM}" "${ROOT}/solvers/prime_mid/prime_mid_rho.cu" -o "${TMP}/prime_mid_rho" -lpthread
"${TMP}/prime_mid_rho" fieldtest
"${TMP}/prime_mid_rho" selftest

echo "=== ALL 6 CUDA SOLVERS + BLOOM FILTER PASSED ==="
