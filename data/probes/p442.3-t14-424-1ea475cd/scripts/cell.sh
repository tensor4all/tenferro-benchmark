#!/bin/bash
#SBATCH --job-name=B-p442.3-t14-cell
#SBATCH --partition=perf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --cpus-per-task=1
#SBATCH --mem=29000M
#SBATCH --time=00:10:00
#SBATCH --nice=21000
#SBATCH --output=logs/cell.%j.log

# One measurement cell job: run each named suite <launches> separate times.
#   usage: sbatch scripts/cell.sh <pin> <launches> <suite>...
# pin is 0 for the 1T fft/ops harnesses and 0-3 for threaded linalg/contraction.
# Each launch is preceded by the 3 s idle gate and recorded by record_meta.py;
# each row's MHz is sampled on an observer CPU outside the measured set.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
D="${SLURM_SUBMIT_DIR:-$(pwd)}"
SCRIPT_DIR="$D/scripts"
source "$SCRIPT_DIR/benchmark_host_idle.sh"
source "$SCRIPT_DIR/power_state.sh"

PIN="${1:?usage: cell.sh <pin> <launches> <suite>...}"
LAUNCHES="${2:?usage: cell.sh <pin> <launches> <suite>...}"
shift 2
SUITES=("$@")
if (( ${#SUITES[@]} == 0 )); then
  echo "ERROR: no suites given" >&2
  exit 2
fi

export PATH="$HOME/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
unset OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS BLIS_NUM_THREADS RAYON_NUM_THREADS NUMEXPR_NUM_THREADS
mkdir -p results logs results/meta results/launches

: "${SLURM_JOB_ID:?must run inside a Slurm job}"
trap 'rc=$?; echo "job=$SLURM_JOB_ID kind=cell pin='"$PIN"' suites='"${SUITES[*]}"' launches='"$LAUNCHES"' rc=$rc" >>"$D/events.log"; sync -f "$D/events.log" 2>/dev/null || true' EXIT

expand_cpu_list() {
  local list="$1" part lo hi cpu
  local IFS=','
  for part in $list; do
    part="${part//[[:space:]]/}"
    [[ -n "$part" ]] || continue
    if [[ "$part" == *-* ]]; then
      lo="${part%-*}"
      hi="${part#*-}"
      for ((cpu = lo; cpu <= hi; cpu++)); do printf '%s\n' "$cpu"; done
    else
      printf '%s\n' "$part"
    fi
  done
}

ALLOC_CPUS="$(awk -F':[\t ]*' '/^Cpus_allowed_list:/ {print $2}' /proc/self/status)"
mapfile -t ALLOWED < <(expand_cpu_list "$ALLOC_CPUS")
in_list() {
  local want="$1" c
  for c in "${ALLOWED[@]}"; do
    [[ "$c" == "$want" ]] && return 0
  done
  return 1
}
mapfile -t MEASURED < <(expand_cpu_list "$PIN")
for c in "${MEASURED[@]}"; do
  if ! in_list "$c"; then
    echo "ERROR: measured CPU $c not in Cpus_allowed_list $ALLOC_CPUS" >&2
    exit 2
  fi
done
OBS_CPU=""
for c in "${ALLOWED[@]}"; do
  local_measured=0
  for m in "${MEASURED[@]}"; do
    [[ "$c" == "$m" ]] && local_measured=1
  done
  if (( local_measured == 0 )); then
    OBS_CPU="$c"
    break
  fi
done
if [[ -z "$OBS_CPU" ]]; then
  echo "ERROR: no observer CPU outside measured set $PIN in Cpus_allowed_list $ALLOC_CPUS" >&2
  exit 2
fi

for suite in "${SUITES[@]}"; do
  case "$suite" in
    fft|ops|linalg|contraction) ;;
    *) echo "ERROR: unknown suite '$suite'" >&2; exit 2 ;;
  esac
  bin="$D/bin/${suite}_cpu_overhead_gate"
  if [[ ! -x "$bin" || ! -f "$bin.sha256" ]]; then
    echo "ERROR: missing binary or sha256 for $suite (build job must run first)" >&2
    exit 2
  fi
  actual_sha="$(sha256sum "$bin" | awk '{print $1}')"
  expected_sha="$(cat "$bin.sha256")"
  if [[ "$actual_sha" != "$expected_sha" ]]; then
    echo "ERROR: $suite binary sha256 $actual_sha != $expected_sha" >&2
    exit 2
  fi
done

POWER_BEFORE="$(verify_evo2_power_state)"
echo "CELL_START job=$SLURM_JOB_ID name=${SLURM_JOB_NAME:-UNSET} pin=$PIN launches=$LAUNCHES suites=${SUITES[*]} host=$(hostname) nproc=$(nproc) nproc_all=$(nproc --all) cpus_allowed_list=$ALLOC_CPUS observer_cpu=$OBS_CPU"
echo "POWER_BEFORE $POWER_BEFORE"

for suite in "${SUITES[@]}"; do
  bin="$D/bin/${suite}_cpu_overhead_gate"
  for ((i = 1; i <= LAUNCHES; i++)); do
    out="$D/results/launches/$suite/launch-$i"
    mkdir -p "$out"
    meta="$D/results/meta/$suite.launch-$i.meta.txt"
    if ! BENCHMARK_MEASURED_CPUS="$PIN" BENCHMARK_IDLE_WINDOW_SECONDS=3 BENCHMARK_IDLE_MAX_BUSY=0.05 \
        assert_benchmark_host_idle; then
      echo "ERROR: 3 s idle gate failed for $suite launch $i (pin $PIN)" >&2
      exit 75
    fi
    p_before="$(verify_evo2_power_state)"
    python3 "$SCRIPT_DIR/record_meta.py" --out "$meta" --label "$suite-launch-$i" \
      --pin "taskset -c $PIN" --idle-window 3 --idle-max-busy 0.05 --idle-result passed \
      --extra-var PATH -- taskset -c "$PIN" "$bin"
    {
      echo "revision=1ea475cd3ca248c08965080c89bb9b59553df6fe"
      echo "strided_patch_rev=05e1942ea5cf83d552a81499f5bfec75841e7a39"
      echo "suite=$suite"
      echo "launch=$i"
      echo "launches_total=$LAUNCHES"
      echo "measured_cpus=$PIN"
      echo "observer_cpu=$OBS_CPU"
      echo "power_before=$p_before"
      echo "start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    } >> "$meta"
    rc=0
    python3 "$SCRIPT_DIR/run_launch.py" \
      --binary "$bin" --suite "$suite" --out "$out" \
      --pin "$PIN" --observer-cpu "$OBS_CPU" --launch "$i" || rc=$?
    p_after="$(verify_evo2_power_state || true)"
    {
      echo "power_after=$p_after"
      echo "end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
      echo "rc=$rc"
    } >> "$meta"
    if (( rc != 0 )); then
      echo "ERROR: $suite launch $i exited $rc" >&2
      exit "$rc"
    fi
    echo "LAUNCH_OK suite=$suite launch=$i power_after=$p_after"
  done
  python3 "$SCRIPT_DIR/aggregate.py" --results "$D/results" --suite "$suite" --launches "$LAUNCHES"
  echo "SUITE_OK suite=$suite launches=$LAUNCHES"
done

POWER_AFTER="$(verify_evo2_power_state)"
echo "POWER_AFTER $POWER_AFTER"
echo "ALL_OK job=$SLURM_JOB_ID end=$(date -Is)"
