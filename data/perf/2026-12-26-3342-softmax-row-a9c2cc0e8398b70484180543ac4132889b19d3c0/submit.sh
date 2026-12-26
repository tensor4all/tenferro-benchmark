#!/usr/bin/env bash
# Submit p305.1 (tenferro-rs#3342) stage A Slurm jobs on evo2:
#   - Runs --dry-run checks first (zero build, zero measurement)
#   - sbatch --test-only for the dry-run job id
#   - Submits one cell per `sbatch --exclusive` job
#   - Chains every job with `--dependency=afterany:<prev>` (never afterok)
#
# Usage (on evo2):
#   bash submit.sh
set -euo pipefail

D="$HOME/work/3342"
DIR="data/perf/2026-12-26-3342-softmax-row-a9c2cc0e8398b70484180543ac4132889b19d3c0"
JOB_SCRIPT="$D/harness/$DIR/job.sbatch"
CELLS=(log masked masked-log)
PREV=""

mkdir -p "$D/logs" "$D/results"

echo "== Dry-run checks (no build, no timing) ==" | tee "$D/logs/dryrun.log"
bash "$JOB_SCRIPT" --dry-run build | tee -a "$D/logs/dryrun.log"
for cell in "${CELLS[@]}"; do
    bash "$JOB_SCRIPT" --dry-run cell "$cell" | tee -a "$D/logs/dryrun.log"
done
grep -q 'dry-run ok: kind=build' "$D/logs/dryrun.log"
for cell in "${CELLS[@]}"; do
    grep -q "dry-run ok: kind=cell cell=$cell" "$D/logs/dryrun.log"
done
echo "dry-run verdict: ok" | tee -a "$D/logs/dryrun.log"

echo "== sbatch --test-only dry run ==" | tee "$D/logs/test-only.log"
sbatch --test-only --partition=perf --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=29000M --exclusive \
    --time=00:30:00 --job-name="tf3342-test" "$JOB_SCRIPT" build 2>&1 | tee -a "$D/logs/test-only.log"

printf 'kind\tcell\tjob_id\tdependency\n' > "$D/jobs.tsv"
submit_one() {
    local kind="$1"
    local tag="$2"
    local name="$3"
    local wall="$4"
    shift 4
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
    printf '%s\t%s\t%s\t%s\n' "$kind" "$tag" "$jid" "${PREV:-none}" | tee -a "$D/jobs.tsv"
    PREV="$jid"
}

submit_one build "" "tf3342-build" "00:30:00" build
for cell in "${CELLS[@]}"; do
    submit_one cell "$cell" "tf3342-${cell}" "00:30:00" cell "$cell"
done

echo "== Last submitted job: $PREV =="
