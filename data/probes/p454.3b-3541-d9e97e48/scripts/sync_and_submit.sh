#!/usr/bin/env bash
# Run on evo from the local staging folder: copies the prepared work folder to
# evo2:~/work/p454.3b-3541-d9e97e48/ (without clone/target/bin/results/logs)
# and runs scripts/submit_evo2.sh there.
set -euo pipefail
WORK="${WORK:-$PWD}"
REMOTE="${REMOTE:-evo2}"
RDIR='work/p454.3b-3541-d9e97e48'
ssh -o BatchMode=yes -o ConnectTimeout=10 "$REMOTE" "mkdir -p \"\$HOME/$RDIR/bin\" \"\$HOME/$RDIR/results\" \"\$HOME/$RDIR/logs\""
tar -C "$WORK" -cf - \
    --exclude='./tenferro-rs-src' --exclude='./target*' --exclude='./bin' --exclude='./results' --exclude='./logs' \
    --exclude='./rehearsal-*' --exclude='./.git' . \
    | ssh -o BatchMode=yes -o ConnectTimeout=10 "$REMOTE" "tar -xf - -C \"\$HOME/$RDIR\""
ssh -o BatchMode=yes -o ConnectTimeout=10 "$REMOTE" "cd \"\$HOME/$RDIR\" && bash scripts/submit_evo2.sh"
