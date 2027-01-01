#!/usr/bin/env bash
# One-command CUDA benchmark runner emitting a copy-paste Markdown table
# for GitHub Issues / Discussions.
#
# Usage:
#   SM=120 bash tools/gpu_bench.sh [eccp109|secp112r1|pre96|pre80|all]
set -euo pipefail

SM="${SM:-120}"
TARGET="${1:-all}"
TMPBIN="$(mktemp -d "${TMPDIR:-/tmp}/ecdlp_bench.XXXXXX")"
trap 'rm -rf "$TMPBIN"' EXIT

if ! command -v nvcc >/dev/null 2>&1; then
  echo "ERROR: nvcc not found in PATH. Run on an NVIDIA CUDA host (SM=120 RTX 5090, SM=89 RTX 4090, SM=86 RTX 3090)." >&2
  exit 1
fi

GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n1 || echo "unknown")"
GPU_PWR="$(nvidia-smi --query-gpu=power.limit --format=csv,noheader 2>/dev/null | head -n1 || echo "unknown")"
NVCC_VER="$(nvcc --version | grep -oE 'release [0-9]+\.[0-9]+' || echo "unknown")"

echo "### GPU Benchmark Report"
echo "- **GPU:** ${GPU_NAME} (${GPU_PWR})"
echo "- **Build:** \`sm_${SM}\`, \`nvcc ${NVCC_VER}\`"
echo "- **Commit:** \`$(git rev-parse --short HEAD 2>/dev/null || echo unknown)\`"
echo ""
echo "| Solver | Variant | Throughput | Verification |"
echo "|---|---|---:|---|"

run_eccp109_variant() {
  local label="$1"
  local params="$2"
  local extra="$3"
  local bin="$TMPBIN/rho109"
  if [[ ! -x "$bin" ]]; then
    nvcc -O3 -std=c++17 -arch="sm_${SM}" -DW109_R116 \
      -I solvers/eccp109/src solvers/eccp109/src/rho109.cu -o "$bin" -lpthread >/dev/null
  fi
  env -u PRE_WS "$bin" fieldtest "$params" >/dev/null
  local out
  # shellcheck disable=SC2086
  out="$("$bin" bench "$params" --dpb 25 --no-a $extra 2>&1)"
  local rate
  rate="$(printf '%s\n' "$out" | sed -nE 's/.*accepted=[^ ]+ \(([0-9]+\.[0-9]+ G steps\/s)\).*/\1/p' | tail -n1)"
  rate="${rate:-see log}"
  echo "| \`${label}\` | \`${extra:-coop}\` | \`${rate}\` | \`fieldtest\` ok |"
}

run_pre96() {
  local bin="$TMPBIN/pre96"
  nvcc -O3 -std=c++17 -arch="sm_${SM}" -I solvers/pre96 solvers/pre96/pre96.cu -o "$bin" -lpthread >/dev/null
  "$bin" fieldtest 0 >/dev/null
  "$bin" selftest 0 >/dev/null
  local out
  out="$("$bin" bench 0 8 2>&1)"
  local line
  line="$(printf '%s\n' "$out" | grep 'fe32_block_inv96' | tail -n1 || true)"
  local rate
  rate="$(printf '%s\n' "$line" | grep -oE '[0-9]+\.[0-9]+ Gsteps/s' || echo "see log")"
  echo "| \`ecdlp-96\` | \`fe32_block_inv96 W=8\` | \`${rate}\` | \`fieldtest\`+\`selftest\` ok |"
}

run_pre80() {
  local bin="$TMPBIN/pre80"
  nvcc -O3 -std=c++17 -arch="sm_${SM}" -I solvers/pre80 solvers/pre80/pre80.cu -o "$bin" -lpthread >/dev/null
  "$bin" fieldtest 0 >/dev/null
  local line
  # Note: k_serve80_ws (WarpSpec) activates only when T % 480 == 0 and W in {4,6,8} (e.g. PRE80_T=81600 PRE80_W=8);
  # the default PRE80_T=87040 PRE80_W=4 uses legacy k_serve80 because 87040 % 480 != 0.
  local t="${PRE80_T:-87040}"
  local w="${PRE80_W:-4}"
  case "$w" in 1|2|4|6|8) ;; *) w=4 ;; esac
  line="$(PRE80_T="$t" PRE80_W="$w" "$bin" bench 0 | tail -n 3)"
  local rate
  rate="$(printf '%s\n' "$line" | grep -oE '[0-9]+\.[0-9]+ ?G ?(steps/)?s' | tail -n1 || echo "see log")"
  local variant="k_serve80 W=${w} T=${t}"
  if (( t % 480 == 0 && (w == 4 || w == 6 || w == 8) )) && [[ "${PRE80_WS:-1}" =~ ^[0-9]+$ ]] && (( 10#${PRE80_WS:-1} == 1 )); then
    variant="k_serve80_ws W=${w} T=${t}"
  fi
  echo "| \`ecdlp-80\` | \`${variant}\` | \`${rate}\` | \`fieldtest\` ok |"
}

case "$TARGET" in
  eccp109)   run_eccp109_variant "eccp-109" "solvers/eccp109/params/eccp109.txt" "--ws" ;;
  secp112r1) run_eccp109_variant "secp112r1" "solvers/eccp109/params/secp112r1.txt" "--ws" ;;
  pre96)     run_pre96 ;;
  pre80)     run_pre80 ;;
  all)
    run_eccp109_variant "eccp-109" "solvers/eccp109/params/eccp109.txt" ""
    run_eccp109_variant "eccp-109" "solvers/eccp109/params/eccp109.txt" "--ws"
    run_eccp109_variant "secp112r1" "solvers/eccp109/params/secp112r1.txt" "--ws"
    run_pre96
    run_pre80
    ;;
  *)
    echo "Usage: SM=120 bash tools/gpu_bench.sh [eccp109|secp112r1|pre96|pre80|all]" >&2
    exit 1
    ;;
esac
