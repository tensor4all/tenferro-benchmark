#!/usr/bin/env bash
# Submit the p395.1 tenferro-rs#3491 QR gauge chain on evo2.
# One build job gates both thread-count cell jobs with afterok; the second
# cell job also waits on the first with afterany. Every job id is held at once
# after submission; the lead releases them in order.
set -euo pipefail

WORK_ROOT="${P395_WORK_ROOT:-/home/shinaoka/work/p395.1-tenferro3491}"
JOB="$WORK_ROOT/job.sbatch"
CELLS="$WORK_ROOT/cells.tsv"
LOGS="$WORK_ROOT/logs"
mkdir -p "$LOGS" "$WORK_ROOT/results"

echo "== squeue before submit ==" | tee "$LOGS/squeue-before.log"
squeue -o "%i %u %j %T %M %l %R" | tee -a "$LOGS/squeue-before.log"

echo "== dry-run checks ==" | tee "$LOGS/dryrun.log"
bash "$JOB" --dry-run build | tee -a "$LOGS/dryrun.log"
grep -q 'dry-run ok: kind=build' "$LOGS/dryrun.log"
for t in 1 16; do
    bash "$JOB" --dry-run cell "$t" | tee -a "$LOGS/dryrun.log"
    grep -q "dry-run ok: kind=cell threads=$t " "$LOGS/dryrun.log"
done
echo "dry-run verdict: ok" | tee -a "$LOGS/dryrun.log"

echo "== sbatch --test-only ==" | tee "$LOGS/test-only.log"
sbatch --test-only --partition=perf --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=29000M --exclusive \
    --time=00:45:00 --job-name=p395-build --chdir="$WORK_ROOT" \
    --output="$LOGS/build.%j.log" "$JOB" build 2>&1 | tee -a "$LOGS/test-only.log"
for t in 1 16; do
    sbatch --test-only --partition=perf --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=29000M --exclusive \
        --time=01:00:00 --job-name="p395-t$t" --chdir="$WORK_ROOT" \
        --output="$LOGS/t$t.%j.log" "$JOB" cell "$t" 2>&1 | tee -a "$LOGS/test-only.log"
done

printf 'kind\tthreads\tjob_id\tdependency\ttime_limit\n' > "$WORK_ROOT/jobs.tsv"
BUILD_JID=$(sbatch --parsable \
    --partition=perf --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=29000M --exclusive \
    --time=00:45:00 --job-name=p395-build --chdir="$WORK_ROOT" \
    --output="$LOGS/build.%j.log" "$JOB" build)
printf 'build\t-\t%s\t-\t00:45:00\n' "$BUILD_JID" | tee -a "$WORK_ROOT/jobs.tsv"

CELL1_JID=$(sbatch --parsable \
    --partition=perf --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=29000M --exclusive \
    --time=01:00:00 --job-name=p395-t1 --chdir="$WORK_ROOT" \
    --output="$LOGS/t1.%j.log" \
    --dependency="afterok:${BUILD_JID}" "$JOB" cell 1)
printf 'cell\t1\t%s\tafterok:%s\t01:00:00\n' "$CELL1_JID" "$BUILD_JID" | tee -a "$WORK_ROOT/jobs.tsv"

CELL16_JID=$(sbatch --parsable \
    --partition=perf --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=29000M --exclusive \
    --time=01:00:00 --job-name=p395-t16 --chdir="$WORK_ROOT" \
    --output="$LOGS/t16.%j.log" \
    --dependency="afterok:${BUILD_JID},afterany:${CELL1_JID}" "$JOB" cell 16)
printf 'cell\t16\t%s\tafterok:%s,afterany:%s\t01:00:00\n' "$CELL16_JID" "$BUILD_JID" "$CELL1_JID" | tee -a "$WORK_ROOT/jobs.tsv"

# Hold every job id of the chain at once; the lead releases them in order.
scontrol hold "${BUILD_JID},${CELL1_JID},${CELL16_JID}"
echo "== held: build=$BUILD_JID cell1=$CELL1_JID cell16=$CELL16_JID =="
echo "== squeue after submit (one look) =="
squeue -u shinaoka -o "%i %u %j %T %M %l %R" | tee "$LOGS/squeue-after-submit.log"
