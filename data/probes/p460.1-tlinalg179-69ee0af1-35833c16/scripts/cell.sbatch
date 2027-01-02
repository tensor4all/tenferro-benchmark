#!/usr/bin/env bash
#SBATCH --partition=perf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=29000M
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --nice=13000
#SBATCH --job-name=A-p460.1-tlinalg179-cell
#SBATCH --output=logs/cell.%j.log
cd "${SLURM_SUBMIT_DIR:-$PWD}"
# One p460.1 cell job: one thread count, ABBA rounds (before/after/after/before),
# idle gate + power check + MHz sampler for the PR's six cpu/public_api rows.
#   usage: sbatch scripts/cell.sbatch 4t|8t [rounds]
#   rehearsal: REHEARSE=1 bash scripts/cell.sbatch 4t 1
set -euo pipefail

D="${SLURM_SUBMIT_DIR:-$PWD}"
HARNESS="$D/harness"
KIND="${1:?usage: cell.sbatch 4t|8t [rounds]}"
ROUNDS="${2:-3}"
REHEARSE="${REHEARSE:-0}"

case "$KIND" in
    4t) THREADS_LIST=(4) ;;
    8t) THREADS_LIST=(8) ;;
    *) echo "ERROR: unknown cell kind '$KIND' (expected 4t|8t)" >&2; exit 2 ;;
esac

BEFORE_REV=69ee0af189227e166d4b3cd72615d53b2ad32e18
AFTER_REV=35833c16f57775bd9e72321900488d13c0ff7de3
TENFERRO_REV=e28b504c99660ccd70c4de75fd2aa16b11958847

export PATH="$HOME/.cargo/bin:$PATH" RUSTUP_TOOLCHAIN=1.100.1 RUSTC_WRAPPER="" CARGO_BUILD_JOBS=4
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS
unset OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS BLIS_NUM_THREADS RAYON_NUM_THREADS NUMEXPR_NUM_THREADS

# shellcheck source=/dev/null
EVO2_SBATCH_SOURCE_ONLY=1 source "$HARNESS/scripts/evo2/run.sbatch"
if [[ "$REHEARSE" != 1 ]]; then
    verify_evo2_host
    verify_evo2_power_state
fi

for side in before after; do
    b=benchmark_cpu_public_api
    bin="$D/bin/$side/$b"
    [[ -x "$bin" && -f "$bin.sha256" ]] || {
        echo "ERROR: missing $bin or $bin.sha256 (build must run first)" >&2; exit 2;
    }
    actual=$(sha256sum "$bin" | awk '{print $1}')
    expected=$(cat "$bin.sha256")
    [[ "$actual" == "$expected" ]] || {
        echo "ERROR: $side $b binary sha $actual != $expected" >&2; exit 2;
    }
done

JOB_LABEL="${SLURM_JOB_ID:-rehearsal}"
OUT_ROOT="$D/results/cells-t${KIND}-${JOB_LABEL}"
mkdir -p "$OUT_ROOT" "$D/logs"
trap 'rc=$?; echo "job=$JOB_LABEL kind=cell-'"$KIND"' rc=$rc" >>"$D/events.log"; sync -f "$D/events.log" 2>/dev/null || true' EXIT

ALLOC_CPUS=$(awk -F':[\t ]*' '/^Cpus_allowed_list:/ {print $2}' /proc/self/status)
mapfile -t ALLOWED < <(expand_cpu_list "$ALLOC_CPUS")

pin_for() {
    local t="$1"
    if [[ "$REHEARSE" == 1 ]]; then
        local -a picked=("${ALLOWED[@]:0:$t}")
        if (( ${#picked[@]} < t )); then
            echo "ERROR: rehearsal needs $t allowed CPUs, only ${#ALLOWED[@]} available" >&2
            return 2
        fi
        python3 - "$t" "${ALLOWED[@]}" <<'PY'
import sys
t=int(sys.argv[1]); cpus=[int(x) for x in sys.argv[2:]][:t]
print(f"{cpus[0]}" if len(cpus)==1 else f"{cpus[0]}-{cpus[-1]}")
PY
    else
        case "$t" in
            1) echo "0" ;;
            4) echo "0-3" ;;
            8) echo "0-7" ;;
            *) echo "ERROR: no pin rule for threads=$t" >&2; return 2 ;;
        esac
    fi
}

observer_for() {
    local pin="$1"
    local -a measured=()
    mapfile -t measured < <(expand_cpu_list "$pin")
    local c m found=""
    for c in "${ALLOWED[@]}"; do
        local in_measured=0
        for m in "${measured[@]}"; do
            [[ "$c" == "$m" ]] && in_measured=1
        done
        if (( in_measured == 0 )); then
            found="$c"
            break
        fi
    done
    if [[ -z "$found" ]]; then
        if [[ "$REHEARSE" == 1 ]]; then
            found="${ALLOWED[0]}"
        else
            echo "ERROR: no observer CPU outside measured set $pin in $ALLOC_CPUS" >&2
            return 2
        fi
    fi
    echo "$found"
}

RUSTC_STR=$(rustc -V | tr '\n' ';')
CARGO_STR=$(cargo --version)
read_freq() { if [[ -r "$1" ]]; then tr -d '[:space:]' <"$1"; else echo n/a; fi; }
GOV=$(read_freq "/sys/devices/system/cpu/cpu${ALLOWED[0]}/cpufreq/scaling_governor")
BOOST=$(read_freq "/sys/devices/system/cpu/cpu${ALLOWED[0]}/cpufreq/boost")
MAXFREQ=$(read_freq "/sys/devices/system/cpu/cpu${ALLOWED[0]}/cpufreq/scaling_max_freq")

echo "CELL_START job=$JOB_LABEL kind=$KIND rounds=$ROUNDS host=$(hostname) nproc=$(nproc) nproc_all=$(nproc --all) cpus_allowed_list=$ALLOC_CPUS"
START_EPOCH=$(date +%s)
launch_idx=0
for ((r = 1; r <= ROUNDS; r++)); do
    for step in A1 B1 B2 A2; do
        case "$step" in
            A1) side=before; rev="$BEFORE_REV"; label="ABBA-A1" ;;
            B1) side=after;  rev="$AFTER_REV";  label="ABBA-B1" ;;
            B2) side=after;  rev="$AFTER_REV";  label="ABBA-B2" ;;
            A2) side=before; rev="$BEFORE_REV"; label="ABBA-A2" ;;
        esac
        launch_idx=$((launch_idx + 1))
        order="r${r}-${label}"
        for t in "${THREADS_LIST[@]}"; do
            pin="$(pin_for "$t")"
            obs="$(observer_for "$pin")"
            echo "launch idx=$launch_idx round=$r side=$side threads=$t pin=$pin observer_cpu=$obs order=$order start=$(date -u -Is)"
            args=(
                --bin-dir "$D/bin/$side"
                --side "$side"
                --revision "$rev"
                --threads "$t"
                --round "$launch_idx"
                --order "$order"
                --out-root "$OUT_ROOT"
                --rows "$D/scripts/rows.csv"
                --instances-perf "$D/scripts/instances_perf_issues.json"
                --instances-overhead "$D/scripts/instances_overhead_smoke.json"
                --harness "$HARNESS"
                --job "$JOB_LABEL"
                --host "$(hostname)"
                --nproc "$(nproc)"
                --nproc-all "$(nproc --all)"
                --cpus-allowed-list "$ALLOC_CPUS"
                --pin "$pin"
                --observer-cpu "$obs"
                --governor "$GOV"
                --boost "$BOOST"
                --scaling-max-freq "$MAXFREQ"
                --rustc "$RUSTC_STR"
                --cargo "$CARGO_STR"
            )
            if [[ "$REHEARSE" == 1 ]]; then
                args+=(--rehearse)
            fi
            python3 -I "$D/scripts/run_cell.py" "${args[@]}"
        done
    done
done

if [[ "$REHEARSE" != 1 ]]; then
    verify_evo2_power_state
fi
echo "CELL_JOB_OK job=$JOB_LABEL kind=$KIND rounds=$ROUNDS launches=$launch_idx wall_s=$(( $(date +%s) - START_EPOCH )) end=$(date -u -Is)"
