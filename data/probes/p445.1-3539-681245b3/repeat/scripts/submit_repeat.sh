#!/usr/bin/env bash
# Run ON evo2 from the work folder: submits the 15-round repeat cell jobs
# (1T then 4T) for the p445.1 1-3 % cell (Reshape reshape n=262144).
set -euo pipefail
cd "$HOME/work/p445.1-3539-681245b3"

mkdir -p logs results repeat
[[ -d before && -d after && -d harness ]] || { echo "ERROR: work folder incomplete" >&2; exit 2; }
[[ -f repeat/scripts/cell-repeat.sbatch ]] || { echo "ERROR: repeat script missing" >&2; exit 2; }

fsync_file() { sync -f "$1" 2>/dev/null || sync; }

sbatch --test-only --job-name=A-p445.1-repeat-testonly repeat/scripts/cell-repeat.sbatch 1 15 >logs/repeat-test-only.log 2>&1 || {
    cat logs/repeat-test-only.log >&2
    exit 2
}

r1=$(sbatch --parsable --time=00:20:00 --nice=15000 --job-name=A-p445.1-repeat-1t --output=logs/repeat-1t.%j.log repeat/scripts/cell-repeat.sbatch 1 15)
r1=${r1%%;*}
r4=$(sbatch --parsable --dependency="afterany:$r1" --time=00:20:00 --nice=15000 --job-name=A-p445.1-repeat-4t --output=logs/repeat-4t.%j.log repeat/scripts/cell-repeat.sbatch 4 15)
r4=${r4%%;*}

{
    printf 'kind\tcell\tjob_id\tdependency\ttime_limit\tstate\texit\tnice\truntime\n'
    printf 'repeat\t1t\t%s\t-\t00:20:00\tPENDING\t\t15000\t\n' "$r1"
    printf 'repeat\t4t\t%s\tafterany:%s\t00:20:00\tPENDING\t\t15000\t\n' "$r4" "$r1"
} >repeat/jobs.tsv
fsync_file repeat/jobs.tsv

echo "test-only: $(cat logs/repeat-test-only.log)"
echo "repeat_1t=$r1"
echo "repeat_4t=$r4"
