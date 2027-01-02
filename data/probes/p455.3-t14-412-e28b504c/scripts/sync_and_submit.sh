#!/usr/bin/env bash
# Run on evo (worker host): copy the prepared work folder to evo2 and submit.
set -euo pipefail
WORK="${WORK:-$PWD}"
REMOTE="${REMOTE:-192.168.100.22}"
KEY="${KEY:-$HOME/.ssh/id_ed25519_evo2bench}"
RDIR='work/p455.3-t14-412-e28b504c'
SSH=(ssh -i "$KEY" -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=no "$REMOTE")
"${SSH[@]}" "mkdir -p \"\$HOME/$RDIR/bin/before\" \"\$HOME/$RDIR/bin/after\" \"\$HOME/$RDIR/results\" \"\$HOME/$RDIR/logs\""
tar -C "$WORK" -cf - \
    --exclude='./target*' --exclude='./bin' --exclude='./results' --exclude='./logs' \
    --exclude='./rehearsal*' --exclude='./events.log' --exclude='./jobs.tsv' \
    --exclude='./harvested*' --exclude='./.git' . \
    | "${SSH[@]}" "tar -xf - -C \"\$HOME/$RDIR\""
"${SSH[@]}" "cd \"\$HOME/$RDIR\" && bash scripts/submit_evo2.sh"
