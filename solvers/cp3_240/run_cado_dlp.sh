#!/usr/bin/env bash
# Clean-room MIT offline CADO-NFS DLP pipeline for CP3-240 (k=3, Conjugation deg 6/3, 118-bit r).
# Runs: freerel -> dup1 -> dup2 -> purge -> merge-dl -> replay-dl -> sm -> bwc -> reconstructlog-dl
#
# Usage:
#   ./run_cado_dlp.sh <cado_build_dir> <work_dir> <poly_file> <rels_dir> [threads]
set -euo pipefail

BUILD_DIR="${1:?usage: $0 <cado_build_dir> <work_dir> <poly_file> <rels_dir> [threads]}"
WORK="${2:?missing work_dir}"
POLY="${3:?missing poly_file}"
RELS_DIR="${4:?missing rels_dir}"
DEFAULT_THREADS=$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)
THREADS="${5:-$DEFAULT_THREADS}"

ELL="246479236981074439932377300624096617"
LPB0="${LPB0:-31}"
LPB1="${LPB1:-32}"
GALOIS3="${GALOIS3:-1}"
DUP1_LOGN="${DUP1_LOGN:-4}"
NRELS="${NRELS:-}"
KEEP="${KEEP:-160}"
TARGET_DENSITY="${TARGET_DENSITY:-100}"
SKIP_PURGE="${SKIP_PURGE:-0}"
RESUME_BWC="${RESUME_BWC:-0}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Derive a balanced AxB thread grid for bwc.pl unless BWC_THR is explicitly set
if [[ -z "${BWC_THR:-}" ]]; then
    BWC_A=1
    i=1
    while (( i * i <= THREADS )); do
        if (( THREADS % i == 0 )); then
            BWC_A=$i
        fi
        i=$((i + 1))
    done
    BWC_B=$((THREADS / BWC_A))
    BWC_THR="${BWC_A}x${BWC_B}"
fi

if [[ "$LPB0" -ge 32 || "$LPB1" -ge 32 ]]; then
    echo "[cp3-240] Note: lpb=$LPB0/$LPB1 requires CADO-NFS built with FLAGS_SIZE=\"-DSIZEOF_P_R_VALUES=8\" for freerel/renumber."
fi

mkdir -p "$WORK"/{dup1,bwc}
if [[ "$RESUME_BWC" == "1" ]]; then
    SKIP_PURGE=1
fi
if [[ "$SKIP_PURGE" == "1" ]]; then
    echo "[cp3-240] SKIP_PURGE=1: reusing existing $WORK/purged.gz, $WORK/relsdel.gz, $WORK/renumber.gz"
    for req in "$WORK/purged.gz" "$WORK/relsdel.gz" "$WORK/renumber.gz"; do
        if [[ ! -s "$req" ]]; then
            echo "ERROR: SKIP_PURGE=1 but required file $req is missing or empty" >&2
            exit 1
        fi
    done
else
    INPUT_RELS_DIR="$RELS_DIR"
    if [[ "$GALOIS3" == "1" ]]; then
        echo "[0/8] Expanding canonical autom3.2g shards 3x into $WORK/exp_rels..."
        mkdir -p "$WORK/exp_rels"
        python3 "$SCRIPT_DIR/expand_galois3.py" --in-dir "$RELS_DIR" --out-dir "$WORK/exp_rels" --workers "$THREADS"
        INPUT_RELS_DIR="$WORK/exp_rels"
    fi

    find "$INPUT_RELS_DIR" -type f -name '*.rels.gz' | sort > "$WORK/rels.list"
    N_FILES=$(wc -l < "$WORK/rels.list")
    echo "[cp3-240] Found $N_FILES relation shards in $INPUT_RELS_DIR (galois3=$GALOIS3, threads=$THREADS, bwc_thr=$BWC_THR)"
    if [[ "$N_FILES" -eq 0 ]]; then
        echo "ERROR: no .rels.gz files found" >&2
        exit 1
    fi

    echo "[1/8] freerel + renumber table..."
    if [[ ! -s "$WORK/renumber.gz" || ! -s "$WORK/freerel.gz" ]]; then
        "$BUILD_DIR/sieve/freerel" -poly "$POLY" -renumber "$WORK/renumber.gz" \
            -lpb0 "$LPB0" -lpb1 "$LPB1" -dl -out "$WORK/freerel.gz" -t "$THREADS"
    fi

    echo "[2/8] dup1 (2^$DUP1_LOGN slices; raw/expanded shards only — freerel.gz is already renumbered)..."
    # Clean dup1 directory so re-runs on the same WORK dir do not mix stale shards
    rm -rf "$WORK/dup1"
    mkdir -p "$WORK/dup1"
    "$BUILD_DIR/filter/dup1" -prefix dup1 -out "$WORK/dup1" -mkdir -filelist "$WORK/rels.list" -n "$DUP1_LOGN"

    echo "[3/8] dup2 (parallel per-slice across 2^$DUP1_LOGN slices)..."
    find "$WORK/dup1" -type f -name '*.gz' | sort > "$WORK/dup1.list"
    NSLICES=$((1 << DUP1_LOGN))
    if [[ -z "$NRELS" ]]; then
        NRELS=$(xargs -P "$THREADS" -I{} sh -c 'gzip -dc "$1" | grep -vc "^#" || true' _ {} < "$WORK/dup1.list" | awk '{s+=$1} END {print s+0}')
        if [[ -z "$NRELS" || "$NRELS" -lt 1000000 ]]; then
            NRELS=1000000
        fi
    fi
    SLICE_NRELS=$(( (NRELS / NSLICES) * 12 / 10 + 100000 ))
    DUP2_JOBS=$(( THREADS < NSLICES ? THREADS : NSLICES ))
    echo "[cp3-240] dup2 per-slice -nrels $SLICE_NRELS ($NSLICES slices, $DUP2_JOBS parallel workers)"
    # Each slice is independent after dup1 hashing; run dup2 in parallel per slice (env vars avoid shell interpolation)
    seq 0 $((NSLICES - 1)) | WORK="$WORK" BUILD_DIR="$BUILD_DIR" POLY="$POLY" SLICE_NRELS="$SLICE_NRELS" \
        xargs -P "$DUP2_JOBS" -I{} bash -c '
        set -euo pipefail
        s="$1"
        [[ -d "$WORK/dup1/$s" ]] || exit 0
        find "$WORK/dup1/$s" -type f -name "*.gz" | sort > "$WORK/dup1/slice_${s}.list"
        if [[ -s "$WORK/dup1/slice_${s}.list" ]]; then
            "$BUILD_DIR/filter/dup2" -poly "$POLY" -renumber "$WORK/renumber.gz" \
                -nrels "$SLICE_NRELS" -dl -filelist "$WORK/dup1/slice_${s}.list"
        fi
    ' _ {}

    echo "[4/8] purge (dup2 output + freerel.gz)..."
    rm -f "$WORK/purged.gz" "$WORK/relsdel.gz"
    cp "$WORK/dup1.list" "$WORK/purge.list"
    echo "$WORK/freerel.gz" >> "$WORK/purge.list"
    "$BUILD_DIR/filter/purge" -out "$WORK/purged.gz" -outdel "$WORK/relsdel.gz" \
        -keep "$KEEP" -t "$THREADS" -filelist "$WORK/purge.list"
    PURGE_HEAD=""
    if [[ -s "$WORK/purged.gz" ]]; then
        PURGE_HEAD=$(set +o pipefail; gzip -dc "$WORK/purged.gz" 2>/dev/null | head -n 1 || true)
    fi
    if [[ -z "$PURGE_HEAD" ]]; then
        echo "ERROR: purge did not close (nrows < ncols + $KEEP); $WORK/purged.gz is missing or empty" >&2
        exit 1
    fi
fi

if [[ "$RESUME_BWC" == "1" ]]; then
    echo "[cp3-240] RESUME_BWC=1: reusing existing $WORK/matrix.bin, $WORK/sm.txt, $WORK/ideals.gz, $WORK/bwc"
    for req in "$WORK/matrix.bin" "$WORK/sm.txt" "$WORK/ideals.gz"; do
        if [[ ! -s "$req" ]]; then
            echo "ERROR: RESUME_BWC=1 but required file $req is missing or empty" >&2
            exit 1
        fi
    done
else
    echo "[5/8] merge-dl..."
    "$BUILD_DIR/filter/merge-dl" -mat "$WORK/purged.gz" -out "$WORK/history.gz" \
        -skip 0 -target_density "$TARGET_DENSITY" -t "$THREADS"

    echo "[6/8] replay-dl + sm..."
    "$BUILD_DIR/filter/replay-dl" -purged "$WORK/purged.gz" -his "$WORK/history.gz" \
        -index "$WORK/index.gz" -out "$WORK/matrix.bin" -ideals "$WORK/ideals.gz"
    OMP_NUM_THREADS="$THREADS" "$BUILD_DIR/filter/sm" -poly "$POLY" -purged "$WORK/purged.gz" \
        -index "$WORK/index.gz" -ell "$ELL" -sm-mode 2018 -out "$WORK/sm.txt"

    rm -rf "$WORK/bwc"
    mkdir -p "$WORK/bwc"
fi

if [[ ! -s "$WORK/sm.txt" ]]; then
    echo "ERROR: $WORK/sm.txt is missing or empty" >&2
    exit 1
fi
NRHS=$(awk 'NR==1{print $2}' "$WORK/sm.txt")
if [[ -z "$NRHS" || ! "$NRHS" =~ ^[0-9]+$ || "$NRHS" -le 0 ]]; then
    echo "ERROR: could not parse positive NRHS from $WORK/sm.txt header" >&2
    exit 1
fi
# Round BWC_N up to >= 16 (multiple of NRHS) for better sparse-matrix cache reuse in krylov
if [[ -z "${BWC_N:-}" ]]; then
    BWC_N=$NRHS
    while (( BWC_N < 16 )); do
        BWC_N=$((BWC_N + NRHS))
    done
fi
BWC_M="${BWC_M:-$((2 * BWC_N))}"

echo "[7/8] bwc (mod 118-bit r=$ELL, thr=$BWC_THR, nrhs=$NRHS, m=$BWC_M, n=$BWC_N)..."
"$BUILD_DIR/linalg/bwc/bwc.pl" :complete \
    matrix="$WORK/matrix.bin" rhs="$WORK/sm.txt" prime="$ELL" \
    thr="$BWC_THR" wdir="$WORK/bwc" m="$BWC_M" n="$BWC_N" nullspace=right \
    interleaving=0

BWC_SOL="$WORK/bwc/K.sols0-1.0.txt"
if [[ ! -s "$BWC_SOL" ]]; then
    echo "ERROR: expected BWC solution vector $BWC_SOL is missing or empty" >&2
    exit 1
fi

echo "[8/8] reconstructlog-dl..."
"$BUILD_DIR/filter/reconstructlog-dl" -ell "$ELL" -log "$BWC_SOL" \
    -out "$WORK/cp3_240.dlog" -renumber "$WORK/renumber.gz" \
    -poly "$POLY" -purged "$WORK/purged.gz" -relsdel "$WORK/relsdel.gz" \
    -ideals "$WORK/ideals.gz" -sm-mode 2018 -mt "$THREADS"

if [[ "$GALOIS3" == "1" ]]; then
    echo "[8b/8] Verifying Galois-3 orbit consistency on $WORK/cp3_240.dlog..."
    python3 "$SCRIPT_DIR/solve_cp3.py" --logs "$WORK/cp3_240.dlog" --verify-galois
fi

echo "[DONE] Discrete logs written to $WORK/cp3_240.dlog"
