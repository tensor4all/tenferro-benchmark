#!/usr/bin/env bash
# Submit p284.4-tf3329 Slurm jobs on evo2:
#   - Runs --dry-run checks first (zero build, zero measurement)
#   - Submits one cell per `sbatch --exclusive` job
#   - Chains every job with `--dependency=afterany:<prev>` (never afterok)
#
# Usage (on evo2):
#   bash submit.sh [all|focus|grid] [initial_dep_job_id]
set -euo pipefail

D="$HOME/work/p284.4-tf3329"
DIR="data/perf/2026-12-26-3329-softmax-row-e580dbb04240388bb0cc46d3ec008ff973e802f0"
JOB_SCRIPT="$D/harness/$DIR/job.sbatch"
PHASE="${1:-all}"
PREV="${2:-}"

mkdir -p "$D/logs" "$D/results"

echo "== Dry-run checks (no build, no timing) =="
bash "$JOB_SCRIPT" --dry-run build
bash "$JOB_SCRIPT" --dry-run cell before 1 focus r1
bash "$JOB_SCRIPT" --dry-run cell after  1 focus r1
bash "$JOB_SCRIPT" --dry-run cell before 8 focus r1
bash "$JOB_SCRIPT" --dry-run cell after  8 focus r1
bash "$JOB_SCRIPT" --dry-run cell before 1 grid grid
bash "$JOB_SCRIPT" --dry-run cell after  8 grid grid

submit_one() {
    local name="$1"
    local wall="$2"
    shift 2
    local -a dep=()
    if [[ -n "$PREV" ]]; then
        dep=(--dependency="afterany:${PREV}")
    fi
    local jid
    jid=$(sbatch --parsable \
        --partition=perf \
        --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=29000M --exclusive \
        --time="$wall" \
        --job-name="$name" \
        --output="$D/logs/${name}.%j.log" \
        "${dep[@]}" \
        "$JOB_SCRIPT" "$@")
    printf '%s\t%s\t%s\t%s\n' "$jid" "$name" "${PREV:-none}" "$*" | tee -a "$D/jobs.tsv"
    PREV="$jid"
}

if [[ "$PHASE" == all || "$PHASE" == focus ]]; then
    submit_one "p2844-build" "00:30:00" build

    # 4 alternating rounds (ABBA-ABBA) at 1T: softmax f64 1024x1024 axis 0 forward
    submit_one "p2844-f-r1-bef-t1" "00:10:00" cell before 1 focus r1
    submit_one "p2844-f-r1-aft-t1" "00:10:00" cell after  1 focus r1
    submit_one "p2844-f-r2-aft-t1" "00:10:00" cell after  1 focus r2
    submit_one "p2844-f-r2-bef-t1" "00:10:00" cell before 1 focus r2
    submit_one "p2844-f-r3-bef-t1" "00:10:00" cell before 1 focus r3
    submit_one "p2844-f-r3-aft-t1" "00:10:00" cell after  1 focus r3
    submit_one "p2844-f-r4-aft-t1" "00:10:00" cell after  1 focus r4
    submit_one "p2844-f-r4-bef-t1" "00:10:00" cell before 1 focus r4

    # 4 alternating rounds (ABBA-ABBA) at 8T: log_softmax f32 1024x1024 axis 1 forward
    submit_one "p2844-f-r1-bef-t8" "00:10:00" cell before 8 focus r1
    submit_one "p2844-f-r1-aft-t8" "00:10:00" cell after  8 focus r1
    submit_one "p2844-f-r2-aft-t8" "00:10:00" cell after  8 focus r2
    submit_one "p2844-f-r2-bef-t8" "00:10:00" cell before 8 focus r2
    submit_one "p2844-f-r3-bef-t8" "00:10:00" cell before 8 focus r3
    submit_one "p2844-f-r3-aft-t8" "00:10:00" cell after  8 focus r3
    submit_one "p2844-f-r4-aft-t8" "00:10:00" cell after  8 focus r4
    submit_one "p2844-f-r4-bef-t8" "00:10:00" cell before 8 focus r4
fi

if [[ "$PHASE" == all || "$PHASE" == grid ]]; then
    # Full 96-case before/after grid at 1T and 8T
    submit_one "p2844-g-bef-t1" "00:30:00" cell before 1 grid grid
    submit_one "p2844-g-aft-t1" "00:30:00" cell after  1 grid grid
    submit_one "p2844-g-bef-t8" "00:30:00" cell before 8 grid grid
    submit_one "p2844-g-aft-t8" "00:30:00" cell after  8 grid grid
fi

echo "== Last submitted job: $PREV =="
