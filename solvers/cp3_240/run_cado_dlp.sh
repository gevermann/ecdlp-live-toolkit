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
NRELS="${NRELS:-160000000}"
KEEP="${KEEP:-160}"
COL_MIN_INDEX="${COL_MIN_INDEX:-2000000}"
COL_MAX_INDEX="${COL_MAX_INDEX:-320000000}"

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
        -lpb0 "$LPB0" -lpb1 "$LPB1" -out "$WORK/freerel.gz" -t "$THREADS"
fi
echo "$WORK/freerel.gz" >> "$WORK/rels.list"

echo "[2/8] dup1..."
rm -rf "$WORK/dup1"
mkdir -p "$WORK/dup1"
"$BUILD_DIR/filter/dup1" -prefix dup1 -out "$WORK/dup1" -mkdir -filelist "$WORK/rels.list" -n 1

echo "[3/8] dup2..."
find "$WORK/dup1" -type f -name '*.gz' | sort > "$WORK/dup1.list"
"$BUILD_DIR/filter/dup2" -poly "$POLY" -renumber "$WORK/renumber.gz" \
    -nrels "$NRELS" -dl -filelist "$WORK/dup1.list"

echo "[4/8] purge..."
"$BUILD_DIR/filter/purge" -out "$WORK/purged.gz" -outdel "$WORK/relsdel.gz" -nrels "$NRELS" \
    -keep "$KEEP" -col-min-index "$COL_MIN_INDEX" -col-max-index "$COL_MAX_INDEX" \
    -t "$THREADS" -filelist "$WORK/dup1.list"

echo "[5/8] merge-dl..."
"$BUILD_DIR/filter/merge-dl" -mat "$WORK/purged.gz" -out "$WORK/history.gz" \
    -skip 32 -target_density 170 -t "$THREADS"

echo "[6/8] replay-dl + sm..."
"$BUILD_DIR/filter/replay-dl" -purged "$WORK/purged.gz" -his "$WORK/history.gz" \
    -index "$WORK/index.gz" -out "$WORK/matrix.bin" -ideals "$WORK/ideals.gz"
"$BUILD_DIR/filter/sm" -poly "$POLY" -purged "$WORK/purged.gz" -index "$WORK/index.gz" \
    -ell "$ELL" -sm-mode 2019 -t "$THREADS" -out "$WORK/sm.txt"

echo "[7/8] bwc (mod 118-bit r=$ELL, thr=$BWC_THR)..."
"$BUILD_DIR/linalg/bwc/bwc.pl" :complete \
    matrix="$WORK/matrix.bin" rhs="$WORK/sm.txt" prime="$ELL" \
    thr="$BWC_THR" wdir="$WORK/bwc" m=1 n=1 nullspace=right \
    interleaving=0

echo "[8/8] reconstructlog-dl..."
"$BUILD_DIR/filter/reconstructlog-dl" -ell "$ELL" -log "$WORK/bwc/W" \
    -out "$WORK/cp3_240.dlog" -renumber "$WORK/renumber.gz" \
    -poly "$POLY" -purged "$WORK/purged.gz" -relsdel "$WORK/relsdel.gz" \
    -ideals "$WORK/ideals.gz" -his "$WORK/history.gz" \
    -sm "$WORK/sm.txt" -sm-mode 2019 -mt "$THREADS"

echo "[DONE] Discrete logs written to $WORK/cp3_240.dlog"
