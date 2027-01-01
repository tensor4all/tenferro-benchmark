#!/usr/bin/env bash
# Run ON evo2 from the work folder: submit a repeat/full-grid cell for one suite.
#   usage: scripts/submit_repeat.sh <ops|contraction> <repeat|full> [rounds] [time_limit] [nice]
# Gates on the build jobs recorded in jobs.tsv with afterok.
set -euo pipefail
cd "$HOME/work/p430.1-3523-1ea475cd"

SUITE="${1:?usage: submit_repeat.sh <ops|contraction> <repeat|full> [rounds] [time_limit] [nice]}"
LABEL="${2:?usage: submit_repeat.sh <ops|contraction> <repeat|full> [rounds] [time_limit] [nice]}"
ROUNDS="${3:-5}"
TLIMIT="${4:-00:15:00}"
NICE="${5:-11500}"
case "$SUITE" in ops|contraction) ;; *) echo "ERROR: suite must be ops|contraction" >&2; exit 2 ;; esac
case "$LABEL" in repeat|full) ;; *) echo "ERROR: label must be repeat|full" >&2; exit 2 ;; esac

bb=$(awk -F'\t' '$1=="build" && $2=="before" {print $3}' jobs.tsv | tail -n1)
ba=$(awk -F'\t' '$1=="build" && $2=="after" {print $3}' jobs.tsv | tail -n1)
[[ -n "$bb" && -n "$ba" ]] || { echo "ERROR: build job ids not found in jobs.tsv" >&2; exit 2; }

fsync_file() { sync -f "$1" 2>/dev/null || sync; }
jid=$(sbatch --parsable --dependency="afterok:$bb:$ba" --time="$TLIMIT" --nice="$NICE" \
    --job-name="A-p430.1-$SUITE-$LABEL" --output="logs/$SUITE-$LABEL.%j.log" \
    scripts/cell.sbatch "$SUITE" "$LABEL" "$ROUNDS")
jid=${jid%%;*}
printf 'cell\t%s-%s\t%s\tafterok:%s:%s\t%s\tPENDING\t\t%s\t\n' "$SUITE" "$LABEL" "$jid" "$bb" "$ba" "$TLIMIT" "$NICE" >>jobs.tsv
fsync_file jobs.tsv
echo "submitted $SUITE $LABEL job=$jid rounds=$ROUNDS time=$TLIMIT nice=$NICE"
