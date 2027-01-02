#!/usr/bin/env bash
# Run ON evo2 from the work folder: submit the two class-A cell jobs (4T, 8T).
set -euo pipefail
cd "$HOME/work/p460.1-tlinalg179"

mkdir -p logs results bin/before bin/after
for p in harness/scripts/evo2/run.sbatch harness/scripts/idle_gate.sh harness/scripts/power_check.sh harness/scripts/benchmark_host_idle.sh scripts/cell.sbatch scripts/run_cell.py scripts/rows.csv scripts/instances_perf_issues.json scripts/instances_overhead_smoke.json bin/before/benchmark_cpu_public_api bin/after/benchmark_cpu_public_api; do
    [[ -e "$p" ]] || { echo "ERROR: work folder missing $p" >&2; exit 2; }
done

fsync_file() { sync -f "$1" 2>/dev/null || sync; }

sbatch --test-only --job-name=A-p460.1-tlinalg179-testonly --time=00:30:00 --nice=13000 \
    scripts/cell.sbatch 4t 3 >logs/test-only.log 2>&1 || {
    cat logs/test-only.log >&2
    exit 2
}

c4=$(sbatch --parsable --time=00:30:00 --nice=13000 \
    --job-name=A-p460.1-tlinalg179-t4 --output=logs/cell-t4.%j.log \
    scripts/cell.sbatch 4t 3)
c4=${c4%%;*}
c8=$(sbatch --parsable --dependency="afterany:$c4" --time=00:30:00 --nice=13000 \
    --job-name=A-p460.1-tlinalg179-t8 --output=logs/cell-t8.%j.log \
    scripts/cell.sbatch 8t 3)
c8=${c8%%;*}

{
    printf 'kind\tcell\tjob_id\tdependency\ttime_limit\tstate\texit\tnice\truntime\n'
    printf 'cell\t4t\t%s\t-\t00:30:00\tPENDING\t\t13000\t\n' "$c4"
    printf 'cell\t8t\t%s\tafterany:%s\t00:30:00\tPENDING\t\t13000\t\n' "$c8" "$c4"
} >jobs.tsv
fsync_file jobs.tsv

echo "test-only: $(cat logs/test-only.log)"
echo "cell_4t=$c4"
echo "cell_8t=$c8"
cat jobs.tsv
