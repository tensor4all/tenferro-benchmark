#!/usr/bin/env bash
# Harvest the p389.1 evo2 results into this probe directory (run on evo).
# Pulls results/, logs/, events.log and jobs.tsv from the evo2 work folder,
# then builds rows.tsv and summary.{tsv,csv,md} with analyze.py.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:-$SCRIPT_DIR}"
REMOTE_WORK="${P389_WORK_ROOT:-/home/shinaoka/work/p389.1-tenferro3486}"

mkdir -p "$OUT"
ssh -o BatchMode=yes -o ConnectTimeout=10 evo2 \
    "tar -C '$REMOTE_WORK' -cf - results jobs.tsv events.log logs" |
    tar -C "$OUT" -xf -
python3 -I "$SCRIPT_DIR/analyze.py" "$OUT"
cat "$OUT/summary.md"
