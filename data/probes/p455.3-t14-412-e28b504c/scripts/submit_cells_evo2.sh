#!/usr/bin/env bash
# Run ON evo2 from the work folder: resubmit ONLY the two class-A cell jobs
# using the existing binaries built by 11190/11191 (no rebuild, no build dep).
set -euo pipefail
cd "$HOME/work/p455.3-t14-412-e28b504c"

mkdir -p logs results
for p in harness/scripts/benchmark_host_idle.sh harness/scripts/idle_gate.sh scripts/cell.sbatch scripts/run_cell.py scripts/rows.csv; do
    [[ -e "$p" ]] || { echo "ERROR: work folder missing $p" >&2; exit 2; }
done
for side in before after; do
    for b in benchmark_cpu_public_api perf_issue_case publication_gate cpu-followup-mwe; do
        [[ -x "bin/$side/$b" && -f "bin/$side/$b.sha256" ]] || {
            echo "ERROR: missing bin/$side/$b or .sha256" >&2; exit 2;
        }
    done
done

fsync_file() { sync -f "$1" 2>/dev/null || sync; }

c1=$(sbatch --parsable --time=00:20:00 --nice=12000 \
    --job-name=A-p455.3-t14-cell-1t --output=logs/cell-1t.%j.log \
    scripts/cell.sbatch 1t 5)
c1=${c1%%;*}
c2=$(sbatch --parsable --dependency="afterany:$c1" --time=00:50:00 --nice=15000 \
    --job-name=A-p455.3-t14-cell-threaded --output=logs/cell-threaded.%j.log \
    scripts/cell.sbatch threaded 5)
c2=${c2%%;*}

{
    printf 'cell\t1t\t%s\t-\t00:20:00\tPENDING\t\t12000\t\n' "$c1"
    printf 'cell\tthreaded\t%s\tafterany:%s\t00:50:00\tPENDING\t\t15000\t\n' "$c2" "$c1"
} >>jobs.tsv
fsync_file jobs.tsv

echo "cell_1t=$c1"
echo "cell_threaded=$c2"
cat jobs.tsv
