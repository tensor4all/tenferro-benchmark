#!/usr/bin/env bash
# Run on evo. Copies the clean prepared folder to evo2:~/work/p455.4-157-35bdd415/
# and runs dry-run (one sbatch --test-only) then submit.
set -euo pipefail
WORK="${WORK:-$HOME/projects/workers/evo-w13/p455.4-work}"
REMOTE="${REMOTE:-evo2}"
RDIR='work/p455.4-157-35bdd415'
ssh -o BatchMode=yes -o ConnectTimeout=10 "$REMOTE" "mkdir -p \"\$HOME/$RDIR\""
tar -C "$WORK" -cf - \
    --exclude='./rehearsal' --exclude='./target*' --exclude='./bin' \
    --exclude='./cells' --exclude='./logs' --exclude='./dry' \
    --exclude='./jobs.tsv' --exclude='./dry-runs.tsv' \
    --exclude='./rows.tsv' --exclude='./summary*' --exclude='./rounds.tsv' \
    --exclude='./vendor.err' --exclude='./vendor-config.toml' . \
    | ssh -o BatchMode=yes -o ConnectTimeout=10 "$REMOTE" "tar -xf - -C \"\$HOME/$RDIR\""
ssh -o BatchMode=yes -o ConnectTimeout=10 "$REMOTE" "cd \"\$HOME/$RDIR\" && python3 scripts/submit.py dry && python3 scripts/submit.py submit"
