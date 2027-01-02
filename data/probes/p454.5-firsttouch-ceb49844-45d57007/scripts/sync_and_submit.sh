#!/usr/bin/env bash
# Run on the worker slot from stage/work: copy scripts, harness, source trees,
# rehearsal record and bin/ to evo2:~/work/p454.5-firsttouch-ceb49844-45d57007/
# and submit there.
set -euo pipefail
WORK="${WORK:-$PWD}"
REMOTE="${REMOTE:-evo2}"
RDIR='work/p454.5-firsttouch-ceb49844-45d57007'
SSH=(ssh -i "$HOME/.ssh/id_ed25519_evo2bench" -o BatchMode=yes -o ConnectTimeout=10 "$REMOTE")
"${SSH[@]}" "mkdir -p \"\$HOME/$RDIR\"/{bin,logs,results,rehearsal}"
tar -C "$WORK" -cf - \
    --exclude='./target' --exclude='./target-*' --exclude='./results/*' --exclude='./logs/*' \
    --exclude='./binaries_sha256.tsv' --exclude='./events.log' \
    scripts harness src rehearsal bin \
    | "${SSH[@]}" "tar -xf - -C \"\$HOME/$RDIR\""
"${SSH[@]}" "cd \"\$HOME/$RDIR\" && bash scripts/submit_evo2.sh"
