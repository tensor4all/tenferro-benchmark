#!/usr/bin/env bash
set -euo pipefail
mkdir -p logs
# Verify the requested 40-minute perf allocation before creating any jobs.
sbatch --test-only --job-name=p458.2-build --time=40 --nice=14000 build.sbatch
set -o noclobber
exec 3>jobs.tsv
printf 'cell\tjob\tminutes\tnice\tdependency\n' >&3
build=$(sbatch --parsable --job-name=p458.2-build --time=40 --nice=14000 --output=logs/build-%j.log build.sbatch)
build=${build%%;*}
printf 'build\t%s\t40\t14000\t-\n' "$build" >&3
prev=
for kind in short large; do
    for width in 1 4 8; do
        cell=$kind-t$width
        dep=afterok:$build
        if [[ -n $prev ]]; then dep+=,afterany:$prev; fi
        prev=$(sbatch --parsable --job-name=p458.2-"$cell" --time=15 --nice=11500 \
            --kill-on-invalid-dep=yes --dependency="$dep" --output=logs/"$cell"-%j.log cell.sbatch "$kind" "$width")
        prev=${prev%%;*}
        printf '%s\t%s\t15\t11500\t%s\n' "$cell" "$prev" "$dep" >&3
    done
done
