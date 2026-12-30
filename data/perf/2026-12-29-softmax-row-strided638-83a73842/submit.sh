#!/usr/bin/env bash
# Submit the evo2 Slurm chain for step p369.1 (strided-rs#638 acceptance):
#   before = tenferro-rs 83a7384251d3dccba3f863c2c63f8d038e4fce92
#            + strided-rs main 6fed7949cf7d6cb5ecdf5ac0b67f596b2bbd062c (0.19.5)
#   after  = same tenferro-rs head
#            + strided-rs PR #638 head 832165aff6ba051faa392dbbbfae7af0f77d3de4
# 2 alternating rounds (ABBA) per form, one cell per `sbatch --exclusive`.
# Every cell is a child of the build job with afterok; cells chain with afterany.
set -euo pipefail

R="$HOME/projects/workers/evo-w8/p369.1-strided638"
D="$HOME/work/p369.1-strided638"
HARNESS="$R/harness"
DIR="data/perf/2026-12-29-softmax-row-strided638-83a73842"
JOB_SCRIPT="$HARNESS/$DIR/job.sbatch"

mkdir -p "$D/logs" "$D/results"

FORMS=(log masked masked-log)
ORDER=("before r1" "after r1" "after r2" "before r2")

echo "== squeue before submit ==" | tee "$D/logs/squeue-before.log"
squeue -o "%i %j %T %M %D %R" | tee -a "$D/logs/squeue-before.log"

echo "== Dry-run checks (no build, no timing) ==" | tee "$D/logs/dryrun.log"
bash "$JOB_SCRIPT" --dry-run build | tee -a "$D/logs/dryrun.log"
for form in "${FORMS[@]}"; do
    for spec in "${ORDER[@]}"; do
        read -r side round <<<"$spec"
        bash "$JOB_SCRIPT" --dry-run cell "$side" "$form" "$round" | tee -a "$D/logs/dryrun.log"
    done
done
grep -q 'dry-run ok: kind=build' "$D/logs/dryrun.log"
for form in "${FORMS[@]}"; do
    for spec in "${ORDER[@]}"; do
        read -r side round <<<"$spec"
        grep -q "dry-run ok: kind=cell side=$side cell=$form round=$round" "$D/logs/dryrun.log"
    done
done
echo "dry-run verdict: ok" | tee -a "$D/logs/dryrun.log"

echo "== sbatch --test-only dry run ==" | tee "$D/logs/test-only.log"
sbatch --test-only --partition=perf --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=29000M --exclusive \
    --time=00:30:00 --job-name="tf369-test" "$JOB_SCRIPT" build 2>&1 | tee -a "$D/logs/test-only.log"

printf 'kind\tcell\tjob_id\tdependency\n' > "$D/jobs.tsv"

BUILD_JID=$(sbatch --parsable \
    --partition=perf \
    --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=29000M --exclusive \
    --time=00:45:00 \
    --job-name="tf369-build" \
    --output="$D/logs/tf369-build.%j.log" \
    "$JOB_SCRIPT" build)
printf 'build\t\t%s\tnone\n' "$BUILD_JID" | tee -a "$D/jobs.tsv"

PREV=""
for form in "${FORMS[@]}"; do
    for spec in "${ORDER[@]}"; do
        read -r side round <<<"$spec"
        cell="${side}-${form}-${round}"
        name="tf369-${side}-${form}-${round}"
        if [[ -z "$PREV" ]]; then
            dep="afterok:${BUILD_JID}"
        else
            dep="afterok:${BUILD_JID},afterany:${PREV}"
        fi
        jid=$(sbatch --parsable \
            --partition=perf \
            --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=29000M --exclusive \
            --time=00:30:00 \
            --job-name="$name" \
            --output="$D/logs/${name}.%j.log" \
            --dependency="$dep" \
            "$JOB_SCRIPT" cell "$side" "$form" "$round")
        printf 'cell\t%s\t%s\t%s\n' "$cell" "$jid" "$dep" | tee -a "$D/jobs.tsv"
        PREV="$jid"
    done
done

echo "== build job: $BUILD_JID; last cell: $PREV =="
