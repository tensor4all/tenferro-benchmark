#!/usr/bin/env bash
# Run ON evo2 from the work folder: submits the two build jobs (one per head)
# and the two cell jobs (1T then 4T), cells afterok on both builds.
set -euo pipefail
cd "$HOME/work/p445.1-3539-681245b3"

mkdir -p logs results bin
[[ -d before && -d after && -d harness ]] || { echo "ERROR: work folder incomplete" >&2; exit 2; }
[[ -f scripts/build.sbatch && -f scripts/cell.sbatch && -f scripts/run_cell.py ]] || { echo "ERROR: scripts missing" >&2; exit 2; }

fsync_file() { sync -f "$1" 2>/dev/null || sync; }

# Validate the cell script's Slurm directives once without queueing it.
sbatch --test-only --job-name=A-p445.1-testonly scripts/cell.sbatch 1 3 >logs/test-only.log 2>&1 || {
    cat logs/test-only.log >&2
    exit 2
}

bb=$(sbatch --parsable --job-name=A-p445.1-build-before --output=logs/build-before.%j.log scripts/build.sbatch before)
bb=${bb%%;*}
ba=$(sbatch --parsable --job-name=A-p445.1-build-after --output=logs/build-after.%j.log scripts/build.sbatch after)
ba=${ba%%;*}
c1=$(sbatch --parsable --dependency="afterok:$bb:$ba" --job-name=A-p445.1-cell-1t --output=logs/cell-1t.%j.log scripts/cell.sbatch 1 3)
c1=${c1%%;*}
c4=$(sbatch --parsable --dependency="afterok:$bb:$ba,afterany:$c1" --job-name=A-p445.1-cell-4t --output=logs/cell-4t.%j.log scripts/cell.sbatch 4 3)
c4=${c4%%;*}

{
    printf 'kind\tcell\tjob_id\tdependency\ttime_limit\tstate\texit\tnice\truntime\n'
    printf 'build\tbefore\t%s\t-\t00:30:00\tPENDING\t\t13000\t\n' "$bb"
    printf 'build\tafter\t%s\t-\t00:30:00\tPENDING\t\t13000\t\n' "$ba"
    printf 'cell\t1t\t%s\tafterok:%s:%s\t00:15:00\tPENDING\t\t11500\t\n' "$c1" "$bb" "$ba"
    printf 'cell\t4t\t%s\tafterok:%s:%s,afterany:%s\t00:15:00\tPENDING\t\t11500\t\n' "$c4" "$bb" "$ba" "$c1"
} >jobs.tsv
fsync_file jobs.tsv

echo "test-only: $(cat logs/test-only.log)"
echo "build_before=$bb"
echo "build_after=$ba"
echo "cell_1t=$c1"
echo "cell_4t=$c4"
