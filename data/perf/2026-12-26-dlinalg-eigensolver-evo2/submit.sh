#!/usr/bin/env bash
# Submit cells of the dlinalg-rs eigensolver measurement on evo2.
# Runs a dry run of every selected cell first, then submits one
# `sbatch --exclusive` job per cell, chained with --dependency=afterany.
#
# Usage (on evo2):
#   bash submit.sh --list
#   bash submit.sh --cells pilot
#   bash submit.sh --cells cell1,cell2 [--after JOBID]
set -euo pipefail

D="${DLINALG_CAMPAIGN_DIR:-$HOME/work/p296.1-dlinalg-eigensolver}"
REPO="${DLINALG_REPO_DIR:-$D/repo}"
DIR="data/perf/2026-12-26-dlinalg-eigensolver-evo2"
CELLS_FILE="${DLINALG_CELLS_FILE:-$REPO/$DIR/cells.tsv}"
JOB_SCRIPT="$REPO/$DIR/job.sbatch"
LOG_DIR="$D/logs"
MANIFEST="$D/jobs.tsv"

LIST=0
DRY_ONLY=0
CELLS=""
PREV=""
while (( $# > 0 )); do
    case "$1" in
        --list) LIST=1; shift ;;
        --dry-run) DRY_ONLY=1; shift ;;
        --cells) CELLS=$2; shift 2 ;;
        --after) PREV=$2; shift 2 ;;
        *) echo "ERROR: unknown argument $1" >&2; exit 2 ;;
    esac
done

if (( LIST )); then
    column -t -s $'\t' "$CELLS_FILE"
    exit 0
fi
[[ -n "$CELLS" ]] || { echo "ERROR: pass --cells a,b or --list" >&2; exit 2; }
[[ -f "$JOB_SCRIPT" ]] || { echo "ERROR: missing $JOB_SCRIPT" >&2; exit 2; }
mkdir -p "$LOG_DIR"
[[ -f "$MANIFEST" ]] || printf 'job_id\tcell\tprev\ttime_limit\tderivation\n' >"$MANIFEST"

IFS=',' read -r -a WANTED <<<"$CELLS"
for cell in "${WANTED[@]}"; do
    row=$(awk -F'\t' -v c="$cell" '$1 == c {print; found=1; exit} END {if (!found) exit 1}' "$CELLS_FILE") || {
        echo "ERROR: unknown cell '$cell' (see --list)" >&2; exit 2;
    }
    IFS=$'\t' read -r name n tile band grid threads repeats warmup stages chunk distributed verify limit derivation <<<"$row"
    args=(--cell "$name" --n "$n" --tile "$tile" --band "$band" --grid "$grid"
          --threads "$threads" --repeats "$repeats" --warmup "$warmup" --stages "$stages")
    [[ -n "$chunk" && "$chunk" != "-" ]] && args+=(--chunk "$chunk")
    [[ -n "$distributed" && "$distributed" != "-" ]] && args+=(--distributed "$distributed")
    [[ "$verify" == "1" ]] && args+=(--verify)
    echo "== dry run $name =="
    bash "$JOB_SCRIPT" --dry-run "${args[@]}"
    if (( DRY_ONLY )); then
        continue
    fi
    dep=()
    if [[ -n "$PREV" ]]; then
        dep=(--dependency="afterany:$PREV")
    fi
    jid=$(sbatch --parsable \
        --partition=perf \
        --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=29000M --exclusive \
        --time="$limit" \
        --job-name="dlinalg-$name" \
        --chdir="$REPO" \
        --output="$LOG_DIR/${name}.%j.log" \
        "${dep[@]}" \
        --export="ALL,DLINALG_CAMPAIGN_DIR=$D,DLINALG_REPO_DIR=$REPO" \
        "$JOB_SCRIPT" "${args[@]}")
    printf '%s\t%s\t%s\t%s\t%s\n' "$jid" "$name" "${PREV:-none}" "$limit" "$derivation" | tee -a "$MANIFEST"
    PREV="$jid"
done
