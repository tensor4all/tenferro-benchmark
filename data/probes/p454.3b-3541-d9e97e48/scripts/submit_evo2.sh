#!/usr/bin/env bash
# Run ON evo2 from the work folder: validates the Slurm directives once, then
# submits the single build job (both revisions) and the cell job (afterok).
set -euo pipefail
cd "$HOME/work/p454.3b-3541-d9e97e48"

mkdir -p logs results bin
[[ -d before && -d after && -d harness ]] || { echo "ERROR: work folder incomplete" >&2; exit 2; }
[[ -f scripts/build.sbatch && -f scripts/cell.sbatch && -f scripts/run_cell.py ]] || { echo "ERROR: scripts missing" >&2; exit 2; }

fsync_file() { sync -f "$1" 2>/dev/null || sync; }

sbatch --test-only --job-name=A-p454.3b-testonly scripts/cell.sbatch 5 >logs/test-only.log 2>&1 || {
    cat logs/test-only.log >&2
    exit 2
}

b=$(sbatch --parsable --time=00:30:00 --nice=13000 --job-name=A-p454.3b-build --output=logs/build.%j.log scripts/build.sbatch)
b=${b%%;*}
c=$(sbatch --parsable --dependency="afterok:$b" --time=00:15:00 --nice=11500 --job-name=A-p454.3b-cell-1t --output=logs/cell-1t.%j.log scripts/cell.sbatch 5)
c=${c%%;*}

{
    printf 'kind\tcell\tjob_id\tdependency\ttime_limit\tstate\texit\tnice\truntime\n'
    printf 'build\tbefore+after\t%s\t-\t00:30:00\tPENDING\t\t13000\t\n' "$b"
    printf 'cell\t1t\t%s\tafterok:%s\t00:15:00\tPENDING\t\t11500\t\n' "$c" "$b"
} >jobs.tsv
fsync_file jobs.tsv

echo "test-only: $(cat logs/test-only.log)"
echo "build=$b"
echo "cell_1t=$c"
