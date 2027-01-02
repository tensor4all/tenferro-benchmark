#!/usr/bin/env bash
# Run ON evo2 from the work folder: submit the 4T/8T 5-round addition cells
# reusing the 11202 build binaries (no build job).
# Class A on partition perf, --exclusive -c 16, nice = 10000 + 100 * minutes.
set -euo pipefail
cd "$HOME/work/p454.5-firsttouch-ceb49844-45d57007"

mkdir -p logs results
[[ -f binaries_sha256.tsv && -x bin/bench_main_base && -x bin/bench_main_head && -x bin/bench_or_base && -x bin/bench_or_head ]] || {
    echo "ERROR: 11202 build binaries missing" >&2
    exit 2
}

sbatch --test-only --partition=perf --time=00:25:00 --nice=12500 --job-name=A-p454.5-testonly-48 scripts/cell.sbatch sweep_4t8t >logs/test-only-48.log 2>&1 || {
    cat logs/test-only-48.log >&2
    exit 2
}

DEP_ARG=()
DEP_LABEL="-"
if squeue -h -j 11208 2>/dev/null | grep -q .; then
    DEP_ARG=(--dependency=afterany:11208)
    DEP_LABEL="afterany:11208"
fi

s=$(sbatch --parsable "${DEP_ARG[@]}" --partition=perf --time=00:25:00 --nice=12500 --job-name=A-p454.5-sweep48 --output=logs/sweep_4t8t.%j.log scripts/cell.sbatch sweep_4t8t)
s=${s%%;*}
k=$(sbatch --parsable --dependency="afterany:$s" --partition=perf --time=00:15:00 --nice=11500 --job-name=A-p454.5-k6548 --output=logs/k65_4t8t.%j.log scripts/cell.sbatch k65_4t8t)
k=${k%%;*}
a=$(sbatch --parsable --dependency="afterany:$k" --partition=perf --time=00:15:00 --nice=11500 --job-name=A-p454.5-add48 --output=logs/add_4t8t.%j.log scripts/cell.sbatch add_4t8t)
a=${a%%;*}

{
    printf 'cell\tsweep_4t8t\tA-p454.5-sweep48\t%s\t%s\t00:25:00\t12500\tperf\tPENDING\t\t\n' "$s" "$DEP_LABEL"
    printf 'cell\tk65_4t8t\tA-p454.5-k6548\t%s\tafterany:%s\t00:15:00\t11500\tperf\tPENDING\t\t\n' "$k" "$s"
    printf 'cell\tadd_4t8t\tA-p454.5-add48\t%s\tafterany:%s\t00:15:00\t11500\tperf\tPENDING\t\t\n' "$a" "$k"
} >>jobs.tsv
sync -f jobs.tsv 2>/dev/null || true

echo "test-only: $(cat logs/test-only-48.log)"
echo "dep=$DEP_LABEL sweep_4t8t=$s k65_4t8t=$k add_4t8t=$a"
