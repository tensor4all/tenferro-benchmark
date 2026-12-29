#!/usr/bin/env bash
# Submit p305.1 (tenferro-rs#3342) stage B Slurm jobs on evo2:
#   - Runs --dry-run checks first (zero build, zero measurement)
#   - sbatch --test-only for the dry-run job id
#   - Builds both sides in one job, then one cell per `sbatch --exclusive` job
#   - Chains every job with `--dependency=afterany:<prev>` (never afterok)
#
# Usage (on evo2):
#   bash submit.sh [initial_dep_job_id]
set -euo pipefail

D="$HOME/work/p305.1-3342-stageB"
DIR="data/perf/2026-12-28-3342-softmax-row-stageB-1419c5f5-83a73842"
JOB_SCRIPT="$D/harness/$DIR/job.sbatch"
START_DEP="${1:-8592}"
CELLS=(
    "before log"
    "after log"
    "before masked"
    "after masked"
    "before masked-log"
    "after masked-log"
)

mkdir -p "$D/logs" "$D/results"

echo "== Dry-run checks (no build, no timing) ==" | tee "$D/logs/dryrun.log"
bash "$JOB_SCRIPT" --dry-run build | tee -a "$D/logs/dryrun.log"
for spec in "${CELLS[@]}"; do
    read -r side tag <<<"$spec"
    bash "$JOB_SCRIPT" --dry-run cell "$side" "$tag" | tee -a "$D/logs/dryrun.log"
done
grep -q 'dry-run ok: kind=build' "$D/logs/dryrun.log"
for spec in "${CELLS[@]}"; do
    read -r side tag <<<"$spec"
    grep -q "dry-run ok: kind=cell side=$side cell=$tag" "$D/logs/dryrun.log"
done
echo "dry-run verdict: ok" | tee -a "$D/logs/dryrun.log"

echo "== sbatch --test-only dry run ==" | tee "$D/logs/test-only.log"
sbatch --test-only --partition=perf --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=29000M --exclusive \
    --time=00:45:00 --job-name="tf3342b-test" "$JOB_SCRIPT" build 2>&1 | tee -a "$D/logs/test-only.log"

printf 'kind\tcell\tjob_id\tdependency\n' > "$D/jobs.tsv"
PREV="$START_DEP"
submit_one() {
    local kind="$1"
    local tag="$2"
    local name="$3"
    local wall="$4"
    shift 4
    local jid
    jid=$(sbatch --parsable \
        --partition=perf \
        --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=29000M --exclusive \
        --time="$wall" \
        --job-name="$name" \
        --output="$D/logs/${name}.%j.log" \
        --dependency="afterany:${PREV}" \
        "$JOB_SCRIPT" "$@")
    printf '%s\t%s\t%s\t%s\n' "$kind" "$tag" "$jid" "$PREV" | tee -a "$D/jobs.tsv"
    PREV="$jid"
}

submit_one build "" "tf3342b-build" "00:45:00" build
for spec in "${CELLS[@]}"; do
    read -r side tag <<<"$spec"
    submit_one cell "$side-$tag" "tf3342b-${side}-${tag}" "00:30:00" cell "$side" "$tag"
done

echo "== Last submitted job: $PREV =="
