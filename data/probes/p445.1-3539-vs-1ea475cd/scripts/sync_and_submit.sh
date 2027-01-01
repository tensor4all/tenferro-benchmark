#!/usr/bin/env bash
# Run on evo from the prepared work folder: copies harness/, scripts/ to
# evo2:~/work/p445.1-3539-vs-1ea475cd/ (without before/after/target/bin/results/
# logs) and runs scripts/submit_evo2.sh there.
set -euo pipefail
WORK="${WORK:-$PWD}"
REMOTE="${REMOTE:-evo2}"
RDIR='work/p445.1-3539-vs-1ea475cd'
ssh -o BatchMode=yes -o ConnectTimeout=10 "$REMOTE" "mkdir -p \"\$HOME/$RDIR/bin\" \"\$HOME/$RDIR/results\" \"\$HOME/$RDIR/logs\""
tar -C "$WORK" -cf - \
    --exclude='./target*' --exclude='./bin' --exclude='./results' --exclude='./logs' \
    --exclude='./before' --exclude='./after' --exclude='./.git' --exclude='./rehearsal-*' . \
    | ssh -o BatchMode=yes -o ConnectTimeout=10 "$REMOTE" "tar -xf - -C \"\$HOME/$RDIR\""
ssh -o BatchMode=yes -o ConnectTimeout=10 "$REMOTE" "cd \"\$HOME/$RDIR\" && bash scripts/submit_evo2.sh"
