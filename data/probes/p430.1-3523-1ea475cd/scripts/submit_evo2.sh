#!/usr/bin/env bash
# Run ON evo2 from the work folder: validates once with sbatch --test-only,
# then submits the two build jobs (one per head) and the two short gate cells.
set -euo pipefail
cd "$HOME/work/p430.1-3523-1ea475cd"

mkdir -p logs results bin
[[ -d before && -d after && -d harness ]] || { echo "ERROR: work folder incomplete" >&2; exit 2; }
[[ -f scripts/build.sbatch && -f scripts/cell.sbatch && -f scripts/run_cell.py ]] || { echo "ERROR: scripts missing" >&2; exit 2; }

fsync_file() { sync -f "$1" 2>/dev/null || sync; }

# One test-only submission to validate the cell script's Slurm directives.
sbatch --test-only --job-name=A-p430.1-testonly scripts/cell.sbatch ops short 3 >logs/test-only.log 2>&1 || {
    cat logs/test-only.log >&2
    exit 2
}

bb=$(sbatch --parsable --job-name=A-p430.1-build-before --output=logs/build-before.%j.log scripts/build.sbatch before)
bb=${bb%%;*}
ba=$(sbatch --parsable --job-name=A-p430.1-build-after --output=logs/build-after.%j.log scripts/build.sbatch after)
ba=${ba%%;*}
ops=$(sbatch --parsable --dependency="afterok:$bb:$ba" --job-name=A-p430.1-ops-short --output=logs/ops-short.%j.log scripts/cell.sbatch ops short 3)
ops=${ops%%;*}
con=$(sbatch --parsable --dependency="afterok:$bb:$ba,afterany:$ops" --job-name=A-p430.1-contraction-short --output=logs/contraction-short.%j.log scripts/cell.sbatch contraction short 3)
con=${con%%;*}

{
    printf 'kind\tcell\tjob_id\tdependency\ttime_limit\tstate\texit\tnice\truntime\n'
    printf 'build\tbefore\t%s\t-\t00:30:00\tPENDING\t\t13000\t\n' "$bb"
    printf 'build\tafter\t%s\t-\t00:30:00\tPENDING\t\t13000\t\n' "$ba"
    printf 'cell\tops-short\t%s\tafterok:%s:%s\t00:15:00\tPENDING\t\t11500\t\n' "$ops" "$bb" "$ba"
    printf 'cell\tcontraction-short\t%s\tafterok:%s:%s,afterany:%s\t00:15:00\tPENDING\t\t11500\t\n' "$con" "$bb" "$ba" "$ops"
} >jobs.tsv
fsync_file jobs.tsv

echo "test-only: $(cat logs/test-only.log)"
echo "build_before=$bb"
echo "build_after=$ba"
echo "ops_short=$ops"
echo "contraction_short=$con"
