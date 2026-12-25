#!/usr/bin/env bash
# Ready-to-run Checkpoint A resume -> sub-LPB (33,31) .rels.gz filter -> bwc_u384 LA pipeline for ss-384.
# Defaults to --dry-run so no GPU compute or large files are launched accidentally.
#
# Expected remaining RTX 5090 budget after Checkpoint A (227.2M uniq, q0=285,000,000):
#   - Sieve:  726 - 864 GPU-h  ($336 - $475 @ $0.463-$0.55/hr)
#   - LA:     300 - 588 GPU-h  ($139 - $323 @ $0.463-$0.55/hr, N_m = 10M-14M, deg=80)
#   - Total: 1026 - 1452 GPU-h ($475 - $799)
set -euo pipefail

DRY_RUN=1
SHARD_DIR="${SS384_SHARD_DIR:-/data/ss384_i16_shards}"
OUT_DIR="${SS384_OUT_DIR:-/data/ss384_la}"
Q0="${SS384_Q0:-285000000}"
Q1="${SS384_Q1:-1260000000}"
SHARD_SIZE="${SS384_SHARD_SIZE:-200000}"
NUM_SHARDS="${SS384_NUM_SHARDS:-1}"
SHARD_IDX="${SS384_SHARD_IDX:-0}"
DEVICE="${SS384_DEVICE:-0}"
THREADS="${SS384_THREADS:-16}"
LPB0_CUT="${SS384_LPB0_CUT:-33}"
LPB1_CUT="${SS384_LPB1_CUT:-31}"
STAGE="all"

usage() {
    cat <<EOF
Usage: $0 [--run] [--stage plan|sieve|filter|la|all] [--shard-dir DIR] [--out-dir DIR]
          [--q0 N] [--q1 N] [--shard-size N] [--num-shards M] [--shard-idx I]
          [--device D] [--threads T] [--lpb0-cut B0] [--lpb1-cut B1]
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --run) DRY_RUN=0; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        --stage) STAGE="${2:?}"; shift 2 ;;
        --shard-dir) SHARD_DIR="${2:?}"; shift 2 ;;
        --out-dir) OUT_DIR="${2:?}"; shift 2 ;;
        --q0) Q0="${2:?}"; shift 2 ;;
        --q1) Q1="${2:?}"; shift 2 ;;
        --shard-size) SHARD_SIZE="${2:?}"; shift 2 ;;
        --num-shards) NUM_SHARDS="${2:?}"; shift 2 ;;
        --shard-idx) SHARD_IDX="${2:?}"; shift 2 ;;
        --device) DEVICE="${2:?}"; shift 2 ;;
        --threads) THREADS="${2:?}"; shift 2 ;;
        --lpb0-cut) LPB0_CUT="${2:?}"; shift 2 ;;
        --lpb1-cut) LPB1_CUT="${2:?}"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
    esac
done

case "$STAGE" in
    plan|sieve|filter|la|all) ;;
    *) echo "Invalid --stage: $STAGE" >&2; usage; exit 2 ;;
esac

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LAS_BIN="$ROOT/solvers/cp3_240/las_gpu"
POLY="$ROOT/solvers/ss384/ss384_conj42_even.poly"
FILTER_BIN="$ROOT/solvers/ss384/filter_ss384"
BWC_BIN="$ROOT/solvers/bwc_gfr/bwc_u384"
MAT_OUT="$OUT_DIR/ss384_${LPB0_CUT}_${LPB1_CUT}.mat"
SM_OUT="$OUT_DIR/ss384_${LPB0_CUT}_${LPB1_CUT}.sm"
COLMAP_OUT="$OUT_DIR/ss384_${LPB0_CUT}_${LPB1_CUT}.colmap"
X_OUT="$OUT_DIR/ss384_${LPB0_CUT}_${LPB1_CUT}.x"

run_cmd() {
    echo "+ $*"
    if [[ "$DRY_RUN" -eq 0 ]]; then
        "$@"
    fi
}

if [[ "$STAGE" == "all" && "$NUM_SHARDS" -gt 1 ]]; then
    echo "ERROR: --stage all with --num-shards > 1 would filter only 1/$NUM_SHARDS of shards. Run --stage sieve per worker, then --stage filter and --stage la once." >&2
    exit 2
fi

if [[ "$DRY_RUN" -eq 0 ]]; then
    if [[ "$STAGE" == "sieve" || "$STAGE" == "all" ]] && [[ ! -x "$LAS_BIN" ]]; then
        echo "ERROR: missing executable $LAS_BIN (build with make -C solvers/cp3_240 las_gpu SM=120)" >&2; exit 1
    fi
    if [[ "$STAGE" == "filter" || "$STAGE" == "all" ]] && [[ ! -x "$FILTER_BIN" ]]; then
        echo "ERROR: missing executable $FILTER_BIN (build with make -C solvers/ss384 filter_ss384)" >&2; exit 1
    fi
    if [[ "$STAGE" == "la" || "$STAGE" == "all" ]] && [[ ! -x "$BWC_BIN" ]]; then
        echo "ERROR: missing executable $BWC_BIN (build with make -C solvers/bwc_gfr bwc_u384 SM=120)" >&2; exit 1
    fi
fi

if [[ "$STAGE" == "plan" || "$STAGE" == "all" ]]; then
    run_cmd python3 "$ROOT/solvers/ss384/shard_ss384.py" plan \
        --q-start "$Q0" --q-end "$Q1" --shard-size "$SHARD_SIZE" \
        --num-shards "$NUM_SHARDS" --shard-idx "$SHARD_IDX"
fi

if [[ "$STAGE" == "sieve" || "$STAGE" == "all" ]]; then
    run_cmd python3 "$ROOT/solvers/ss384/shard_ss384.py" run \
        --las-bin "$LAS_BIN" --poly "$POLY" --out-dir "$SHARD_DIR" \
        --q-start "$Q0" --q-end "$Q1" --shard-size "$SHARD_SIZE" \
        --num-shards "$NUM_SHARDS" --shard-idx "$SHARD_IDX" \
        --device "$DEVICE" --gzip
fi

if [[ "$STAGE" == "filter" || "$STAGE" == "all" ]]; then
    run_cmd mkdir -p "$OUT_DIR"
    if [[ "$DRY_RUN" -eq 1 ]]; then
        echo "+ $FILTER_BIN build \"$SHARD_DIR\"/*.rels.gz --mat-out $MAT_OUT --sm-out $SM_OUT --col-map-out $COLMAP_OUT --lpb0-cut $LPB0_CUT --lpb1-cut $LPB1_CUT --markowitz --max-deg 24 --max-weight 185 --threads $THREADS"
    else
        shopt -s nullglob
        SHARDS=("$SHARD_DIR"/*.rels.gz)
        shopt -u nullglob
        if [[ "${#SHARDS[@]}" -eq 0 ]]; then
            echo "ERROR: no .rels.gz shards found in $SHARD_DIR" >&2
            exit 1
        fi
        # Ensure Checkpoint A ([128M, 285M)) shards are present before filtering.
        HAS_CKPT_A=0
        for s in "${SHARDS[@]}"; do
            if [[ "$(basename "$s")" == *_128000000_* ]]; then HAS_CKPT_A=1; break; fi
        done
        if [[ "$HAS_CKPT_A" -eq 0 ]]; then
            echo "WARN: no Checkpoint A shard (*_128000000_*) detected in $SHARD_DIR; ensure Checkpoint A (227.2M uniq) is included." >&2
        fi
        "$FILTER_BIN" build "${SHARDS[@]}" \
            --mat-out "$MAT_OUT" --sm-out "$SM_OUT" --col-map-out "$COLMAP_OUT" \
            --lpb0-cut "$LPB0_CUT" --lpb1-cut "$LPB1_CUT" \
            --markowitz --max-deg 24 --max-weight 185 --threads "$THREADS"
    fi
fi

if [[ "$STAGE" == "la" || "$STAGE" == "all" ]]; then
    echo "# Note: bwc_u384 solve currently uses scalar O(L^2) Berlekamp-Massey; integrate NTT/FLINT half-GCD BM before running at N_m=10M-14M."
    run_cmd "$BWC_BIN" solve --mat "$MAT_OUT" --sm "$SM_OUT" --out "$X_OUT"
fi
