#!/usr/bin/env bash
# Run ON evo2 from the work folder: submit 4 class-A jobs (2 builds, 2 cells).
set -euo pipefail
cd "$HOME/work/p455.3-t14-412-e28b504c"

mkdir -p logs results bin/before bin/after
for p in before after harness manifests scripts/build.sbatch scripts/cell.sbatch scripts/run_cell.py scripts/rows.csv; do
    [[ -e "$p" ]] || { echo "ERROR: work folder missing $p" >&2; exit 2; }
done

fsync_file() { sync -f "$1" 2>/dev/null || sync; }

# Syntax/directive check only; the real dry runs were rehearsals on evo.
sbatch --test-only --job-name=A-p455.3-t14-testonly --time=00:15:00 --nice=11500 \
    scripts/cell.sbatch 1t 5 >logs/test-only.log 2>&1 || {
    cat logs/test-only.log >&2
    exit 2
}

b1=$(sbatch --parsable --time=00:30:00 --nice=13000 \
    --job-name=A-p455.3-t14-build-before --output=logs/build-before.%j.log \
    scripts/build.sbatch before)
b1=${b1%%;*}
b2=$(sbatch --parsable --time=00:30:00 --nice=13000 \
    --job-name=A-p455.3-t14-build-after --output=logs/build-after.%j.log \
    scripts/build.sbatch after)
b2=${b2%%;*}

c1=$(sbatch --parsable --dependency="afterok:$b1:$b2" --time=00:20:00 --nice=12000 \
    --job-name=A-p455.3-t14-cell-1t --output=logs/cell-1t.%j.log \
    scripts/cell.sbatch 1t 5)
c1=${c1%%;*}
c2=$(sbatch --parsable --dependency="afterok:$b1:$b2,afterany:$c1" --time=00:50:00 --nice=15000 \
    --job-name=A-p455.3-t14-cell-threaded --output=logs/cell-threaded.%j.log \
    scripts/cell.sbatch threaded 5)
c2=${c2%%;*}

{
    printf 'kind\tcell\tjob_id\tdependency\ttime_limit\tstate\texit\tnice\truntime\n'
    printf 'build\tbefore\t%s\t-\t00:30:00\tPENDING\t\t13000\t\n' "$b1"
    printf 'build\tafter\t%s\t-\t00:30:00\tPENDING\t\t13000\t\n' "$b2"
    printf 'cell\t1t\t%s\tafterok:%s:%s\t00:20:00\tPENDING\t\t12000\t\n' "$c1" "$b1" "$b2"
    printf 'cell\tthreaded\t%s\tafterok:%s:%s,afterany:%s\t00:50:00\tPENDING\t\t15000\t\n' "$c2" "$b1" "$b2" "$c1"
} >jobs.tsv
fsync_file jobs.tsv

echo "test-only: $(cat logs/test-only.log)"
echo "build_before=$b1"
echo "build_after=$b2"
echo "cell_1t=$c1"
echo "cell_threaded=$c2"
cat jobs.tsv
