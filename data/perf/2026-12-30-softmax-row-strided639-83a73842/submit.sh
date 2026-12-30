#!/usr/bin/env bash
# Submit the evo2 Slurm chain for step p376.1 (strided-rs#639 acceptance):
#   before = strided-rs base 6fed7949cf7d6cb5ecdf5ac0b67f596b2bbd062c (0.19.5 main)
#   after  = strided-rs#639 head aada6c42ebe02eca44fb9db959770b222d4eb222
# both built against tenferro-rs 83a7384251d3dccba3f863c2c63f8d038e4fce92.
# One build job + ONE cell job for 1T (all 11 cases, before/after alternating
# ABBA, 4 rounds each, in the same job).
set -euo pipefail

R="$HOME/projects/workers/evo-w8/p376.1-strided639"
D="$HOME/work/p376.1-strided639"
HARNESS="$R/harness"
DIR="data/perf/2026-12-30-softmax-row-strided639-83a73842"
JOB_SCRIPT="$D/job.sbatch"

mkdir -p "$D/logs" "$D/results"

echo "== squeue before submit ==" | tee "$D/logs/squeue-before.log"
squeue -o "%i %u %j %T %M %D %R" | tee -a "$D/logs/squeue-before.log"

echo "== Dry-run checks (no build, no timing) ==" | tee "$D/logs/dryrun.log"
bash "$JOB_SCRIPT" --dry-run build | tee -a "$D/logs/dryrun.log"
bash "$JOB_SCRIPT" --dry-run cell 1 | tee -a "$D/logs/dryrun.log"
grep -q 'dry-run ok: kind=build' "$D/logs/dryrun.log"
grep -q 'dry-run ok: kind=cell threads=1' "$D/logs/dryrun.log"
echo "dry-run verdict: ok" | tee -a "$D/logs/dryrun.log"

echo "== sbatch --test-only dry run ==" | tee "$D/logs/test-only.log"
sbatch --test-only --partition=perf --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=29000M --exclusive \
    --time=00:30:00 --job-name="tf376-test" "$JOB_SCRIPT" cell 1 2>&1 | tee -a "$D/logs/test-only.log"

printf 'kind\tjob_id\tdependency\n' > "$D/jobs.tsv"

BUILD_JID=$(sbatch --parsable \
    --partition=perf \
    --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=29000M --exclusive \
    --time=00:30:00 \
    --job-name="tf376-build" \
    --output="$D/logs/tf376-build.%j.log" \
    "$JOB_SCRIPT" build)
printf 'build\t%s\tnone\n' "$BUILD_JID" | tee -a "$D/jobs.tsv"

CELL_JID=$(sbatch --parsable \
    --partition=perf \
    --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=29000M --exclusive \
    --time=01:00:00 \
    --job-name="tf376-cell-1t" \
    --output="$D/logs/tf376-cell-1t.%j.log" \
    --dependency="afterok:${BUILD_JID}" \
    "$JOB_SCRIPT" cell 1)
printf 'cell\t%s\tafterok:%s\n' "$CELL_JID" "$BUILD_JID" | tee -a "$D/jobs.tsv"

echo "== build job: $BUILD_JID; cell job: $CELL_JID =="
