#!/usr/bin/env bash
# Submit the p389.1 tenferro-rs#3486 SoftmaxRow VJP chain on evo2.
# BEFORE = 3ad34cdb6f4fb9ea16d710a921764c43fc4bea87 (merge base of PR #3486)
# AFTER  = ce5ea26abbb0d127b87583c53e5b64799a55a2e3 (PR #3486 head)
# Build job gates every cell job with afterok; cells are chained afterany.
# First job waits behind the last p398.2 chain job (10332 at hand-off).
set -euo pipefail

WORK_ROOT="${P389_WORK_ROOT:-/home/shinaoka/work/p389.1-tenferro3486}"
SLOT_ROOT="${P389_SLOT_ROOT:-/home/shinaoka/projects/workers/evo-w8/p389.1-3486}"
JOB="$WORK_ROOT/job.sbatch"
LOGS="$WORK_ROOT/logs"
BUILD_TIME="${P389_BUILD_TIME:-00:45:00}"
CELL_TIME="${P389_CELL_TIME:-00:45:00}"
mkdir -p "$LOGS" "$WORK_ROOT/results"

CELLS=(
    "1 softmax"
    "1 log_softmax"
    "1 masked_softmax"
    "1 masked_log_softmax"
    "8 softmax"
    "8 log_softmax"
    "8 masked_softmax"
    "8 masked_log_softmax"
)
cell_tag() {
    case "$1" in
        softmax) echo softmax ;;
        log_softmax) echo log ;;
        masked_softmax) echo masked ;;
        masked_log_softmax) echo masked-log ;;
    esac
}

echo "== squeue before submit (one look) ==" | tee "$LOGS/squeue-before.log"
squeue -u "$USER" -o "%i %u %j %T %M %l %R" | tee -a "$LOGS/squeue-before.log"

DEP="${P389_FIRST_DEP:-}"
if [[ -z "$DEP" ]]; then
    P3982_LAST=$(squeue -h -u "$USER" -o "%i %j" | awk '$2 ~ /^p398\.2-/ {print $1}' | sort -n | tail -1 || true)
    if [[ -n "$P3982_LAST" ]]; then
        DEP="$P3982_LAST"
        echo "dependency source: last p398.2 job $DEP"
    else
        DEP="10332"
        echo "dependency source: default 10332"
    fi
fi
FIRST_DEP="--dependency=afterany:$DEP"

echo "== Dry-run checks (no build, no timing) ==" | tee "$LOGS/dryrun.log"
SLURM_SUBMIT_DIR="$WORK_ROOT" P389_WORK_ROOT="$WORK_ROOT" P389_SLOT_ROOT="$SLOT_ROOT" \
    bash "$JOB" --dry-run build | tee -a "$LOGS/dryrun.log"
grep -q 'dry-run ok: kind=build' "$LOGS/dryrun.log"
for spec in "${CELLS[@]}"; do
    read -r threads form <<<"$spec"
    SLURM_SUBMIT_DIR="$WORK_ROOT" P389_WORK_ROOT="$WORK_ROOT" P389_SLOT_ROOT="$SLOT_ROOT" \
        bash "$JOB" --dry-run cell "$threads" "$form" | tee -a "$LOGS/dryrun.log"
    grep -q "dry-run ok: kind=cell threads=$threads form=$form " "$LOGS/dryrun.log"
done
echo "dry-run verdict: ok" | tee -a "$LOGS/dryrun.log"

echo "== sbatch --test-only ==" | tee "$LOGS/test-only.log"
sbatch --test-only --partition=perf --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=29000M --exclusive \
    --time="$BUILD_TIME" --job-name=p389.1-build --chdir="$WORK_ROOT" \
    --output="$LOGS/build.%j.log" $FIRST_DEP "$JOB" build 2>&1 | tee -a "$LOGS/test-only.log"
for spec in "${CELLS[@]}"; do
    read -r threads form <<<"$spec"
    tag="$(cell_tag "$form")"
    sbatch --test-only --partition=perf --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=29000M --exclusive \
        --time="$CELL_TIME" --job-name="p389.1-t${threads}-${tag}" --chdir="$WORK_ROOT" \
        --output="$LOGS/t${threads}-${tag}.%j.log" "$JOB" cell "$threads" "$form" 2>&1 | tee -a "$LOGS/test-only.log"
done

printf 'kind\tcell\tthreads\tform\tjob_id\tdependency\ttime_limit\n' > "$WORK_ROOT/jobs.tsv"
BUILD_JID=$(sbatch --parsable \
    --partition=perf --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=29000M --exclusive \
    --time="$BUILD_TIME" --job-name=p389.1-build --chdir="$WORK_ROOT" \
    --output="$LOGS/build.%j.log" $FIRST_DEP "$JOB" build)
printf 'build\t-\t-\t-\t%s\tafterany:%s\t%s\n' "$BUILD_JID" "$DEP" "$BUILD_TIME" | tee -a "$WORK_ROOT/jobs.tsv"

PREV_JID=""
for spec in "${CELLS[@]}"; do
    read -r threads form <<<"$spec"
    tag="$(cell_tag "$form")"
    cellname="t${threads}-${tag}"
    if [[ -z "$PREV_JID" ]]; then
        DEPARG="afterok:${BUILD_JID}"
        JID=$(sbatch --parsable \
            --partition=perf --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=29000M --exclusive \
            --time="$CELL_TIME" --job-name="p389.1-${cellname}" --chdir="$WORK_ROOT" \
            --output="$LOGS/${cellname}.%j.log" \
            --dependency="$DEPARG" "$JOB" cell "$threads" "$form")
    else
        DEPARG="afterok:${BUILD_JID},afterany:${PREV_JID}"
        JID=$(sbatch --parsable \
            --partition=perf --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=29000M --exclusive \
            --time="$CELL_TIME" --job-name="p389.1-${cellname}" --chdir="$WORK_ROOT" \
            --output="$LOGS/${cellname}.%j.log" \
            --dependency="$DEPARG" "$JOB" cell "$threads" "$form")
    fi
    printf 'cell\t%s\t%s\t%s\t%s\t%s\t%s\n' "$cellname" "$threads" "$form" "$JID" "$DEPARG" "$CELL_TIME" | tee -a "$WORK_ROOT/jobs.tsv"
    PREV_JID="$JID"
done

echo "== submitted: build=$BUILD_JID first_cell_dep=$DEP last_cell=$PREV_JID =="
echo "== squeue after submit (one look) =="
squeue -u "$USER" -o "%i %u %j %T %M %l %R" | tee "$LOGS/squeue-after-submit.log"
