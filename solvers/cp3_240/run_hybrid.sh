#!/usr/bin/env bash
# Run las_gpu (CUDA) and las_cpu (host CPU cores) simultaneously on disjoint
# special-q ranges on the same GPU+CPU machine.
#
# Live RTX 5090 + Ryzen 9 7945HX validation showed <0.5% GPU slowdown when
# leaving ~6-8 vCPUs free for GPU stream dispatch and running las_cpu at nice -n 5.
#
# Usage:
#   ./run_hybrid.sh --poly cp3_240.poly --q0 200000000 --q1 200100000 \
#       --out-prefix /tmp/cp3_hyb [--gpu-share 0.85] [--streams 8] [--cpu-threads N] \
#       [-- extra las flags...]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LAS_GPU="${LAS_GPU:-${SCRIPT_DIR}/las_gpu}"
LAS_CPU="${LAS_CPU:-${SCRIPT_DIR}/las_cpu}"

POLY=""
Q0=""
Q1=""
OUT_PREFIX=""
GPU_SHARE="0.85"
STREAMS="8"
CPU_THREADS=""
EXTRA_ARGS=()
GPU_EXTRA=()
CPU_EXTRA=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --poly|-poly) POLY="$2"; shift 2 ;;
        --q0|-q0) Q0="$2"; shift 2 ;;
        --q1|-q1) Q1="$2"; shift 2 ;;
        --out-prefix) OUT_PREFIX="$2"; shift 2 ;;
        --gpu-share) GPU_SHARE="$2"; shift 2 ;;
        --streams|-s) STREAMS="$2"; shift 2 ;;
        --cpu-threads|-t) CPU_THREADS="$2"; shift 2 ;;
        --gpu-extra) _tmp_extra=(); read -r -a _tmp_extra <<< "${2:-}" || true; GPU_EXTRA+=(${_tmp_extra[@]+"${_tmp_extra[@]}"}); shift 2 ;;
        --cpu-extra) _tmp_extra=(); read -r -a _tmp_extra <<< "${2:-}" || true; CPU_EXTRA+=(${_tmp_extra[@]+"${_tmp_extra[@]}"}); shift 2 ;;
        --) shift; EXTRA_ARGS+=("$@"); break ;;
        *) EXTRA_ARGS+=("$1"); shift ;;
    esac
done

# Route GPU-only and CPU-only flags cleanly so neither worker errors on peer-only options.
i=0
while (( i < ${#EXTRA_ARGS[@]} )); do
    arg="${EXTRA_ARGS[$i]}"
    case "$arg" in
        --med-lim|--device|-d)
            GPU_EXTRA+=("$arg")
            if (( i + 1 < ${#EXTRA_ARGS[@]} )); then
                GPU_EXTRA+=("${EXTRA_ARGS[$((i + 1))]}")
                i=$((i + 2))
            else
                echo "Error: $arg requires a value" >&2
                exit 1
            fi
            ;;
        --med-lim=*|--device=*)
            GPU_EXTRA+=("$arg")
            i=$((i + 1))
            ;;
        --profile)
            CPU_EXTRA+=("$arg")
            i=$((i + 1))
            ;;
        *)
            GPU_EXTRA+=("$arg")
            CPU_EXTRA+=("$arg")
            i=$((i + 1))
            ;;
    esac
done

if [[ -z "$POLY" || -z "$Q0" || -z "$Q1" || -z "$OUT_PREFIX" ]]; then
    echo "Usage: $0 --poly FILE --q0 Q0 --q1 Q1 --out-prefix PREFIX [--gpu-share 0.85] [--streams 8] [--cpu-threads N] [las flags...]" >&2
    exit 1
fi
if [[ ! -x "$LAS_GPU" || ! -x "$LAS_CPU" ]]; then
    echo "Error: build both las_gpu and las_cpu first (make -C solvers/cp3_240 all gpu)" >&2
    exit 1
fi

NCPU="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 8)"
if [[ -z "$CPU_THREADS" ]]; then
    RESERVE="$STREAMS"
    if (( RESERVE < 4 )); then RESERVE=4; fi
    if (( NCPU > RESERVE + 1 )); then
        CPU_THREADS=$(( NCPU - RESERVE ))
    elif (( NCPU > 2 )); then
        CPU_THREADS=$(( NCPU - 2 ))
    else
        CPU_THREADS=1
    fi
fi

Q_MID="$(python3 -c "q0, q1, s = int('$Q0'), int('$Q1'), float('$GPU_SHARE'); s = max(0.05, min(0.99, s)); print(q0 + int((q1 - q0) * s))")"
if (( Q_MID <= Q0 || Q_MID >= Q1 )); then
    echo "Error: invalid split q0=$Q0 q_mid=$Q_MID q1=$Q1" >&2
    exit 1
fi

echo "# Hybrid sieve: GPU(streams=$STREAMS) q=[$Q0,$Q_MID) + CPU(t=$CPU_THREADS, nice=5) q=[$Q_MID,$Q1)" >&2
"$LAS_GPU" --poly "$POLY" --q0 "$Q0" --q1 "$Q_MID" --streams "$STREAMS" \
    --out "${OUT_PREFIX}_gpu.rels" ${GPU_EXTRA[@]+"${GPU_EXTRA[@]}"} 2> "${OUT_PREFIX}_gpu.log" &
PID_G=$!

nice -n 5 "$LAS_CPU" --poly "$POLY" --q0 "$Q_MID" --q1 "$Q1" -t "$CPU_THREADS" \
    --out "${OUT_PREFIX}_cpu.rels" ${CPU_EXTRA[@]+"${CPU_EXTRA[@]}"} 2> "${OUT_PREFIX}_cpu.log" &
PID_C=$!

RC_G=0
RC_C=0
wait "$PID_G" || RC_G=$?
wait "$PID_C" || RC_C=$?

cat "${OUT_PREFIX}_gpu.log" >&2
cat "${OUT_PREFIX}_cpu.log" >&2

if (( RC_G != 0 || RC_C != 0 )); then
    echo "Error: hybrid worker failed (gpu_rc=$RC_G cpu_rc=$RC_C)" >&2
    exit 1
fi

cat "${OUT_PREFIX}_gpu.rels" "${OUT_PREFIX}_cpu.rels" > "${OUT_PREFIX}.rels"
echo "# Hybrid combined relations written to ${OUT_PREFIX}.rels ($(wc -l < "${OUT_PREFIX}.rels") lines)" >&2
