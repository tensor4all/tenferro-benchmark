#!/usr/bin/env bash
# Run ON evo2 from the work folder: submit the build job (Class A, 40 min,
# nice 14000) and the four cell jobs gated on it (Class A, 15 min, nice 11500,
# partition perf, --exclusive).  Hero is first, controls follow.
set -euo pipefail
cd "$HOME/work/p454.5-firsttouch-ceb49844-45d57007"

mkdir -p logs results bin rehearsal
[[ -d harness && -d scripts ]] || { echo "ERROR: work folder incomplete" >&2; exit 2; }
[[ -f rehearsal/summary.txt && -f rehearsal/binaries_sha256.tsv ]] || {
    echo "ERROR: rehearsal record missing (dry run must pass before submission)" >&2
    exit 2
}

sbatch --test-only --job-name=A-p454.5-testonly scripts/cell.sbatch hero >logs/test-only.log 2>&1 || {
    cat logs/test-only.log >&2
    exit 2
}

b=$(sbatch --parsable --time=00:40:00 --nice=14000 --job-name=A-p454.5-build --output=logs/build.%j.log scripts/build.sbatch)
b=${b%%;*}
h=$(sbatch --parsable --dependency="afterok:$b" --time=00:15:00 --nice=11500 --job-name=A-p454.5-hero --output=logs/hero.%j.log scripts/cell.sbatch hero)
h=${h%%;*}
c=$(sbatch --parsable --dependency="afterok:$b,afterany:$h" --time=00:15:00 --nice=11500 --job-name=A-p454.5-controls --output=logs/controls.%j.log scripts/cell.sbatch controls)
c=${c%%;*}
s=$(sbatch --parsable --dependency="afterok:$b,afterany:$c" --time=00:15:00 --nice=11500 --job-name=A-p454.5-sweep --output=logs/sweep.%j.log scripts/cell.sbatch sweep)
s=${s%%;*}
t=$(sbatch --parsable --dependency="afterok:$b,afterany:$s" --time=00:15:00 --nice=11500 --job-name=A-p454.5-serial --output=logs/serial.%j.log scripts/cell.sbatch serial)
t=${t%%;*}

{
    printf 'kind\tcell\tname\tjob_id\tdependency\ttime_limit\tnice\tpartition\tstate\texit\truntime\n'
    printf 'build\tall\tA-p454.5-build\t%s\t-\t00:40:00\t14000\tperf\tPENDING\t\t\n' "$b"
    printf 'cell\thero\tA-p454.5-hero\t%s\tafterok:%s\t00:15:00\t11500\tperf\tPENDING\t\t\n' "$h" "$b"
    printf 'cell\tcontrols\tA-p454.5-controls\t%s\tafterok:%s,afterany:%s\t00:15:00\t11500\tperf\tPENDING\t\t\n' "$c" "$b" "$h"
    printf 'cell\tsweep\tA-p454.5-sweep\t%s\tafterok:%s,afterany:%s\t00:15:00\t11500\tperf\tPENDING\t\t\n' "$s" "$b" "$c"
    printf 'cell\tserial\tA-p454.5-serial\t%s\tafterok:%s,afterany:%s\t00:15:00\t11500\tperf\tPENDING\t\t\n' "$t" "$b" "$s"
} >jobs.tsv
sync -f jobs.tsv 2>/dev/null || true

echo "test-only: $(cat logs/test-only.log)"
echo "build=$b hero=$h controls=$c sweep=$s serial=$t"
