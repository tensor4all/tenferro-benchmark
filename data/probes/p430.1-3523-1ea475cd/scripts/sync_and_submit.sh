#!/usr/bin/env bash
# Run on evo (worker host) after the evo2 queue is clear. Copies the prepared
# work folder to evo2:~/work/p430.1-3523-1ea475cd/ (without local rehearsal
# target/bin/results/logs) and runs scripts/submit_evo2.sh there.
set -euo pipefail
WORK="$HOME/work/p430.1-3523-1ea475cd"
REMOTE="${REMOTE:-evo2}"
RDIR='work/p430.1-3523-1ea475cd'
ssh -o BatchMode=yes -o ConnectTimeout=10 "$REMOTE" "mkdir -p \"\$HOME/$RDIR/bin\" \"\$HOME/$RDIR/results\" \"\$HOME/$RDIR/logs\""
tar -C "$WORK" -cf - \
    --exclude='./target*' --exclude='./bin' --exclude='./results' --exclude='./logs' \
    --exclude='./src-mirror' --exclude='./rehearsal-*' . \
    | ssh -o BatchMode=yes -o ConnectTimeout=10 "$REMOTE" "tar -xf - -C \"\$HOME/$RDIR\""
ssh -o BatchMode=yes -o ConnectTimeout=10 "$REMOTE" "cd \"\$HOME/$RDIR\" && bash scripts/submit_evo2.sh"
