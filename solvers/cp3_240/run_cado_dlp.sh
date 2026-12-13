#!/usr/bin/env bash
# Clean-room MIT offline CADO-NFS DLP pipeline for CP3-240 (k=3, Conjugation deg 6/3, 118-bit r).
# Runs: dup1 -> dup2 -> purge -> merge-dl -> replay-dl -> sm -> bwc -> reconstructlog-dl
#
# Usage:
#   ./run_cado_dlp.sh <cado_build_dir> <work_dir> <poly_file> <rels_dir> [threads]
set -euo pipefail

BUILD_DIR="${1:?usage: $0 <cado_build_dir> <work_dir> <poly_file> <rels_dir> [threads]}"
WORK="${2:?missing work_dir}"
POLY="${3:?missing poly_file}"
RELS_DIR="${4:?missing rels_dir}"
THREADS="${5:-$(nproc)}"

ELL="246479236981074439932377300624096617"
LPB0=29
LPB1=30

mkdir -p "$WORK"/{dup1,bwc}
find "$RELS_DIR" -maxdepth 2 -name '*.rels.gz' | sort > "$WORK/rels.list"
N_FILES=$(wc -l < "$WORK/rels.list")
echo "[cp3-240] Found $N_FILES relation shards in $RELS_DIR (threads=$THREADS)"
if [[ "$N_FILES" -eq 0 ]]; then
    echo "ERROR: no .rels.gz files found" >&2
    exit 1
fi

echo "[1/7] dup1..."
"$BUILD_DIR/filter/dup1" -prefix "$WORK/dup1" -outfmt .gz -filelist "$WORK/rels.list" -n 1

echo "[2/7] dup2..."
find "$WORK/dup1" -name '*.gz' | sort > "$WORK/dup1.list"
"$BUILD_DIR/filter/dup2" -poly "$POLY" -nrels 30000000 -dl -filelist "$WORK/dup1.list"

echo "[3/7] purge..."
"$BUILD_DIR/filter/purge" -out "$WORK/purged.gz" -nrels 30000000 \
    -keep 160 -col-min-index 2000000 -col-max-index 60000000 \
    -t "$THREADS" -filelist "$WORK/dup1.list"

echo "[4/7] merge-dl..."
"$BUILD_DIR/filter/merge-dl" -mat "$WORK/purged.gz" -out "$WORK/history.gz" \
    -skip 32 -target_density 170 -t "$THREADS"

echo "[5/7] replay-dl + sm..."
"$BUILD_DIR/filter/replay-dl" -purged "$WORK/purged.gz" -his "$WORK/history.gz" \
    -index "$WORK/index.gz" -out "$WORK/matrix.bin" -ideals "$WORK/ideals.gz"
"$BUILD_DIR/filter/sm" -poly "$POLY" -purged "$WORK/purged.gz" -index "$WORK/index.gz" \
    -ell "$ELL" -sm-mode 2019 -t "$THREADS" -out "$WORK/sm.txt"

echo "[6/7] bwc (mod 118-bit r=$ELL)..."
"$BUILD_DIR/linalg/bwc/bwc.pl" :complete \
    matrix="$WORK/matrix.bin" rhs="$WORK/sm.txt" prime="$ELL" \
    thr=8x8 wdir="$WORK/bwc" m=1 n=1 nullspace=right \
    interleaving=0

echo "[7/7] reconstructlog-dl..."
"$BUILD_DIR/filter/reconstructlog-dl" -ell "$ELL" -log "$WORK/bwc/W" \
    -out "$WORK/cp3_240.dlog" -renumber "$WORK/renumber.gz" \
    -poly "$POLY" -purged "$WORK/purged.gz" -ideals "$WORK/ideals.gz" \
    -his "$WORK/history.gz" -sm "$WORK/sm.txt" -sm-mode 2019 \
    -t "$THREADS" -mt "$THREADS"

echo "[DONE] Discrete logs written to $WORK/cp3_240.dlog"
