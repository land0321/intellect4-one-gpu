#!/usr/bin/env bash
# INTELLECT-4 (MXFP8, 296 GB) -> EXL3 2.53 bpw (head 6 bits, MTP 3 bits, mul1 codebook). Resumable.
# usage: EXLLAMAV3_DIR=/path/to/exllamav3 ./convert.sh /path/to/INTELLECT-4 /path/to/out /path/to/work
set -euo pipefail
SRC=$1; OUT=$2; WORK=$3
mkdir -p "$OUT" "$WORK"
cd "$EXLLAMAV3_DIR"
RESUME=""; [ -f "$WORK/args.json" ] && RESUME="-r"
exec python -u convert.py -i "$SRC" -w "$WORK" -o "$OUT" -b 2.53 -hb 6 -mb 3 -cb mul1 -d 0,1 $RESUME
