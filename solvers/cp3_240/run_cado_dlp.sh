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
NRELS="${NRELS:-}"
KEEP="${KEEP:-160}"
TARGET_DENSITY="${TARGET_DENSITY:-100}"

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
find "$RELS_DIR" -type f -name '*.rels.gz' | sort > "$WORK/rels.list"
N_FILES=$(wc -l < "$WORK/rels.list")
echo "[cp3-240] Found $N_FILES relation shards in $RELS_DIR (threads=$THREADS, bwc_thr=$BWC_THR)"
if [[ "$N_FILES" -eq 0 ]]; then
    echo "ERROR: no .rels.gz files found" >&2
    exit 1
fi

echo "[1/8] freerel + renumber table..."
if [[ ! -f "$WORK/renumber.gz" || ! -f "$WORK/freerel.gz" ]]; then
    "$BUILD_DIR/sieve/freerel" -poly "$POLY" -renumber "$WORK/renumber.gz" \
        -lpb0 "$LPB0" -lpb1 "$LPB1" -dl -out "$WORK/freerel.gz" -t "$THREADS"
fi
echo "$WORK/freerel.gz" >> "$WORK/rels.list"

echo "[2/8] dup1..."
# Clean dup1 directory so re-runs on the same WORK dir do not mix stale shards
rm -rf "$WORK/dup1"
mkdir -p "$WORK/dup1"
"$BUILD_DIR/filter/dup1" -prefix dup1 -out "$WORK/dup1" -mkdir -filelist "$WORK/rels.list" -n 1

echo "[3/8] dup2..."
find "$WORK/dup1" -type f -name '*.gz' | sort > "$WORK/dup1.list"
if [[ -z "$NRELS" ]]; then
    NRELS=$(while IFS= read -r f; do gzip -dc "$f"; done < "$WORK/dup1.list" | grep -vc '^#' || true)
    if [[ -z "$NRELS" || "$NRELS" -lt 1000000 ]]; then
        NRELS=1000000
    fi
fi
echo "[cp3-240] dup2 -nrels $NRELS (overwrites dup1/*.gz in-place)"
# By default dup2 overwrites its input files in-place (dup2.cpp), so purge reads deduplicated files from dup1.list
"$BUILD_DIR/filter/dup2" -poly "$POLY" -renumber "$WORK/renumber.gz" \
    -nrels "$NRELS" -dl -filelist "$WORK/dup1.list"

echo "[4/8] purge..."
"$BUILD_DIR/filter/purge" -out "$WORK/purged.gz" -outdel "$WORK/relsdel.gz" \
    -keep "$KEEP" -t "$THREADS" -filelist "$WORK/dup1.list"

echo "[5/8] merge-dl..."
"$BUILD_DIR/filter/merge-dl" -mat "$WORK/purged.gz" -out "$WORK/history.gz" \
    -skip 0 -target_density "$TARGET_DENSITY" -t "$THREADS"

echo "[6/8] replay-dl + sm..."
"$BUILD_DIR/filter/replay-dl" -purged "$WORK/purged.gz" -his "$WORK/history.gz" \
    -index "$WORK/index.gz" -out "$WORK/matrix.bin" -ideals "$WORK/ideals.gz"
OMP_NUM_THREADS="$THREADS" "$BUILD_DIR/filter/sm" -poly "$POLY" -purged "$WORK/purged.gz" \
    -index "$WORK/index.gz" -ell "$ELL" -sm-mode 2018 -out "$WORK/sm.txt"

if [[ ! -s "$WORK/sm.txt" ]]; then
    echo "ERROR: $WORK/sm.txt is missing or empty" >&2
    exit 1
fi
NRHS=$(awk 'NR==1{print $2}' "$WORK/sm.txt")
if [[ -z "$NRHS" || ! "$NRHS" =~ ^[0-9]+$ || "$NRHS" -le 0 ]]; then
    echo "ERROR: could not parse positive NRHS from $WORK/sm.txt header" >&2
    exit 1
fi
BWC_N="${BWC_N:-$NRHS}"
BWC_M="${BWC_M:-$((2 * NRHS))}"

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

echo "[DONE] Discrete logs written to $WORK/cp3_240.dlog"
