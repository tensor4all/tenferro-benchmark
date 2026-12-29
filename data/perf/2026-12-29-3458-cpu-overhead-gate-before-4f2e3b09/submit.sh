#!/usr/bin/env bash
# Submit the evo2 Slurm chain for the before rows of tenferro-rs#3458 CPU
# overhead gate:
#   before = tenferro-rs 4f2e3b095ca06c7408da52cfaca85aa80f549a4e
# 2 cells (r1, r2), one cell per `sbatch --exclusive`.
# Every cell is a child of the build job with afterok; cells chain with afterany.
set -euo pipefail

D="$HOME/work/p350.1-3458-overhead"
DIR="data/perf/2026-12-29-3458-cpu-overhead-gate-before-4f2e3b09"
JOB_SCRIPT="$D/harness/$DIR/job.sbatch"

mkdir -p "$D/logs" "$D/results"

ROUNDS=(r1 r2)

echo "== Dry-run checks (no build, no timing) ==" | tee "$D/logs/dryrun.log"
bash "$JOB_SCRIPT" --dry-run build | tee -a "$D/logs/dryrun.log"
for round in "${ROUNDS[@]}"; do
    bash "$JOB_SCRIPT" --dry-run cell "$round" | tee -a "$D/logs/dryrun.log"
done
grep -q 'dry-run ok: kind=build' "$D/logs/dryrun.log"
for round in "${ROUNDS[@]}"; do
    grep -q "dry-run ok: kind=cell round=$round" "$D/logs/dryrun.log"
done
echo "dry-run verdict: ok" | tee -a "$D/logs/dryrun.log"

echo "== sbatch --test-only dry run ==" | tee "$D/logs/test-only.log"
sbatch --test-only --partition=perf --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=29000M --exclusive \
    --time=00:30:00 --job-name="tf3458-test" "$JOB_SCRIPT" cell r1 2>&1 | tee -a "$D/logs/test-only.log"

printf 'kind\tcell\tjob_id\tdependency\n' > "$D/jobs.tsv"

BUILD_JID=$(sbatch --parsable \
    --partition=perf \
    --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=29000M --exclusive \
    --time=00:45:00 \
    --job-name="tf3458-build" \
    --output="$D/logs/tf3458-build.%j.log" \
    "$JOB_SCRIPT" build)
printf 'build\t\t%s\tnone\n' "$BUILD_JID" | tee -a "$D/jobs.tsv"

PREV=""
for round in "${ROUNDS[@]}"; do
    cell="before-${round}"
    name="tf3458-${cell}"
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
        "$JOB_SCRIPT" cell "$round")
    printf 'cell\t%s\t%s\t%s\n' "$cell" "$jid" "$dep" | tee -a "$D/jobs.tsv"
    PREV="$jid"
done

echo "== build job: $BUILD_JID; last cell: $PREV =="
