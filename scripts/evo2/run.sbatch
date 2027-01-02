#!/usr/bin/env bash
#SBATCH --partition=bench
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=29000M
#SBATCH --exclusive
#SBATCH --time=12:00:00
#SBATCH --job-name=tenferro-evo2-cpu
#SBATCH --output=tenferro-evo2-cpu.%j.log
#
# Slurm batch collector for tenferro-benchmark CPU suites on evo2
# (AMD Ryzen AI MAX+ 395, 16 physical cores; owner-configured with SMT off,
# boost off, and 3.0 GHz cap, profile `evo2-zen5-16c`).
#
# Modelled on colmat-benchmark's scripts/ohtaka-fat/run.sbatch:
#   - One job reserves the whole evo2 node exclusively on partition `bench`
#     (16 CPUs / 29000 MB) with Slurm cgroup CPU allocation. The header
#     directives below are the single-job fallback; `submit_cells.sh` overrides
#     `--partition`, `--time`, `--job-name` and `--output` on the sbatch
#     command line for each cell (a cell of at most 30 declared minutes goes to
#     `perf`).
#   - No worker or resident daemon runs on evo2. A worker on `evo` submits
#     the job and waits for completion via squeue/scontrol (sacct is absent on
#     evo2):
#
#       job_id=$(ssh -o BatchMode=yes -o ConnectTimeout=10 evo2 "sbatch --parsable --chdir=/path/to/tenferro-benchmark scripts/evo2/run.sbatch")
#       ssh -o BatchMode=yes -o ConnectTimeout=10 evo2 "until scontrol show job -o ${job_id} | grep -Eq 'JobState=(COMPLETED|FAILED|CANCELLED|TIMEOUT|OUT_OF_MEMORY|NODE_FAIL)'; do sleep 60; done; scontrol show job -o ${job_id}"
#
#   - All checkout sync and Cargo/Python/Julia builds run inside this Slurm
#     allocation, before the idle check and before any timing starts.
#   - Inside the job, power/frequency state (`boost=0`,
#     `scaling_max_freq=3000000`, `scaling_governor=performance`) and CPU
#     idleness (`pinned.sh`-equivalent retry loop, exit 75 if busy) are
#     verified before timing. Recording uses `PINNED_PLACEMENT=allocated`.
#   - `all`/`main` run exactly the suite set this file documents below
#     (einsum, cpu_ops, linalg_jvp_vjp, fft, small_work, session_matrix,
#     overhead_smoke) plus cpu/public_api, cpu/perf_issues and cpu/latency,
#     i.e. the weekly zen5 CPU set within the same 12 h budget. cpu/permutation stays opt-in
#     (`RUN_PERMUTATION_SUITE=1`).
#
# Modes (single-job fallback). Optional positional argument (default: `all`):
#   all | main | public_api | perf_issues | latency | permutation | fft |
#   session_matrix | small_work | overhead_smoke
#
# Per-cell mode (the weekly set split into one Slurm job per cell):
#   scripts/evo2/run.sbatch --cell <cell>
#   scripts/evo2/run.sbatch --list-cells
#
#   `scripts/evo2/submit_cells.sh` submits one job per cell of the cell table
#   below, and `scripts/evo2/wait_cells.sh` waits for them. A cell names the
#   runner (its `group`), the thread counts that runner gets, the run suites
#   the job must record, and a declared budget in minutes. The budget is what
#   routes a cell to the `perf` partition (<= 30 min) or to `bench`, so a cell
#   declaring more than 30 min is refused on `perf`; a `perf` allocation whose
#   `SLURM_JOB_TIME_LIMIT` is above 30 min is refused too, whatever the budget
#   says. The budget is collection wall time: the first cell submitted into a
#   fresh run dir also pays the cold in-allocation build inside its time limit
#   (`submit_cells.sh` adds `EVO2_BUILD_ALLOWANCE_MINUTES` to it). The budgets
#   are declared estimates; refine them from the elapsed times in a completed
#   run's manifest. `--cell` runs only that cell's runner and records only the
#   run directories it produced (raw only by default); with no mode argument
#   at all the single-job behaviour above still runs the whole set.
#
# Optional environment overrides:
#   EVO2_PERF_MAX_MINUTES      perf partition limit in minutes (default: 30)
#   EVO2_RUN_DIR               submit run dir; a cell writes the run
#                              directories it produced to
#                              $EVO2_RUN_DIR/cells/<cell>.runs for
#                              scripts/evo2/aggregate_cells.sh
#   EVO2_REPO_DIR              repo checkout root (default: $SLURM_SUBMIT_DIR)
#   EVO2_THREADS               space-separated thread counts (default: "1 4 8")
#   EVO2_PUBLIC_API_THREADS    thread counts for cpu/public_api (default: "4 8")
#   RUN_PERMUTATION_SUITE      1 to include cpu/permutation in `all` (default: 0)
#   TENFERRO_REF               override the harness build pin
#   PUBLICATION_GATE_PROFILE   full|quick (default: full)
#   BENCHMARK_RAW_ONLY         1 to stop after raw run records without
#                              publishing; default 1 for a cell (a page needs
#                              every cell's rows) and 0 for the single-job
#                              fallback
#   PINNED_IDLE_SECONDS        idle check window in seconds (default: 3)
#   PINNED_MAX_BUSY            max busy fraction per core (default: 0.05)
#   PINNED_RETRIES             idle check retry count (default: 3)
#   PINNED_WAIT                seconds between idle retries (default: 30)
#   EVO2_BUILD_TIMEOUT_SECONDS cap on `cargo build` wall time (default: the
#                              allocation's `SLURM_JOB_TIME_LIMIT` minus 5 min,
#                              so it fires before Slurm's TIMEOUT; 3600 when
#                              the limit is unknown)
#   EVO2_BENCH_RAM_ROOT        tmpfs root for raw cell output (default:
#                              /bench-ram); when writable in raw-only cell mode,
#                              output lands under a fresh
#                              $EVO2_BENCH_RAM_ROOT/$SLURM_JOB_ID.* tree via
#                              BENCHMARK_RESULTS_ROOT and the checkout stays
#                              clean: a pre-existing data/results/<profile> tree
#                              is left untouched and never overwritten. Set
#                              empty to disable.
set -euo pipefail

EVO2_PERF_MAX_MINUTES="${EVO2_PERF_MAX_MINUTES:-30}"

EXPECTED_CPU_PATTERN="${EVO2_EXPECTED_CPU_PATTERN:-Ryzen AI MAX\\+ 395}"
EXPECTED_SCALING_MAX_FREQ="${EVO2_EXPECTED_SCALING_MAX_FREQ:-3000000}"
EXPECTED_GOVERNOR="${EVO2_EXPECTED_GOVERNOR:-performance}"
EVO2_SYSFS_CPU="${EVO2_SYSFS_CPU:-/sys/devices/system/cpu}"
EVO2_PROC_CPUINFO="${EVO2_PROC_CPUINFO:-/proc/cpuinfo}"

read_cpus_allowed_list() {
    local proc_status="${BENCHMARK_PROC_STATUS:-/proc/self/status}"
    awk -F':[\t ]*' '/^Cpus_allowed_list:/ {print $2}' "$proc_status" 2>/dev/null || true
}

verify_evo2_host() {
    local model
    model="$(grep -m1 'model name' "$EVO2_PROC_CPUINFO" 2>/dev/null || true)"
    if [[ -z "$model" ]] || ! grep -Eqi "$EXPECTED_CPU_PATTERN" <<< "$model"; then
        echo "ERROR: refusing to run on unexpected host CPU: ${model:-unavailable} (expected $EXPECTED_CPU_PATTERN)" >&2
        return 2
    fi
    echo "host_cpu: $model"
}

expand_cpu_list() {
    local list="$1"
    local part lo hi cpu
    local IFS=','
    for part in $list; do
        part="${part//[[:space:]]/}"
        [[ -n "$part" ]] || continue
        if [[ "$part" == *-* ]]; then
            lo="${part%-*}"
            hi="${part#*-}"
            for (( cpu = lo; cpu <= hi; cpu++ )); do
                printf '%s\n' "$cpu"
            done
        else
            printf '%s\n' "$part"
        fi
    done
}

verify_evo2_power_state() {
    local sysfs="$EVO2_SYSFS_CPU"
    local -a online_cpus=()
    local cpu f val

    if [[ -r "$sysfs/online" ]]; then
        local online_raw
        online_raw="$(tr -d '[:space:]' < "$sysfs/online")"
        if [[ -n "$online_raw" ]]; then
            while IFS= read -r cpu; do
                if [[ -d "$sysfs/cpu$cpu" ]]; then
                    online_cpus+=("$cpu")
                fi
            done < <(expand_cpu_list "$online_raw")
        fi
    fi

    shopt -s nullglob
    if (( ${#online_cpus[@]} == 0 )); then
        for f in "$sysfs"/cpu[0-9]*/cpufreq; do
            cpu="${f#"$sysfs/cpu"}"
            cpu="${cpu%/cpufreq}"
            online_cpus+=("$cpu")
        done
    fi
    shopt -u nullglob

    if (( ${#online_cpus[@]} == 0 )); then
        echo "ERROR: no online CPUs found under $sysfs" >&2
        return 2
    fi

    # Per-CPU `cpuN/cpufreq/boost` is the primary source. On evo2 (amd-pstate-epp,
    # active) whole-host cpufreq/boost can read 1 while every online CPU reads 0,
    # so every online CPU that exposes its own file is checked and a per-CPU 1 is
    # fatal whatever the whole-host file says. Whole-host `cpufreq/boost` only
    # covers the CPUs that expose no file of their own (and is the only source
    # when no online CPU exposes one); a partial per-CPU set can therefore not
    # hide a boost-on CPU behind a whole-host 0, and an unreadable whole-host
    # file for those CPUs fails closed.
    local whole_boost=""
    if [[ -r "$sysfs/cpufreq/boost" ]]; then
        whole_boost="$(tr -d '[:space:]' < "$sysfs/cpufreq/boost")"
    fi

    local per_cpu_count=0 missing_per_cpu=0
    for cpu in "${online_cpus[@]}"; do
        f="$sysfs/cpu$cpu/cpufreq/boost"
        if [[ ! -r "$f" ]]; then
            missing_per_cpu=$((missing_per_cpu + 1))
            continue
        fi
        per_cpu_count=$((per_cpu_count + 1))
        val="$(tr -d '[:space:]' < "$f")"
        if [[ "$val" != "0" ]]; then
            echo "ERROR: $f is '$val', expected '0' (boost must be disabled on every online CPU)" >&2
            return 2
        fi
    done

    local boost_summary
    if (( per_cpu_count == 0 )); then
        local boost_file="$sysfs/cpufreq/boost"
        if [[ -z "$whole_boost" ]]; then
            echo "ERROR: unreadable $boost_file and no per-CPU boost files; cannot verify boost=0" >&2
            return 2
        fi
        if [[ "$whole_boost" != "0" ]]; then
            echo "ERROR: $boost_file is '$whole_boost', expected '0' (boost must be disabled)" >&2
            return 2
        fi
        boost_summary="boost=0 (whole-host)"
    elif (( missing_per_cpu == 0 )); then
        boost_summary="boost=0 (per-cpu, $per_cpu_count CPUs; whole_host=${whole_boost:-n/a})"
    else
        # The CPUs without their own switch are the only ones the whole-host
        # read speaks for; without it they are unverified, so fail closed.
        if [[ -z "$whole_boost" ]]; then
            echo "ERROR: $missing_per_cpu of ${#online_cpus[@]} online CPUs expose no cpuN/cpufreq/boost and $sysfs/cpufreq/boost is unreadable; cannot verify boost=0 for them" >&2
            return 2
        fi
        if [[ "$whole_boost" != "0" ]]; then
            echo "ERROR: $sysfs/cpufreq/boost is '$whole_boost', expected '0' (boost must be disabled; per-CPU files of $missing_per_cpu online CPUs are missing, so the whole-host switch covers them)" >&2
            return 2
        fi
        boost_summary="boost=0 (per-cpu, $per_cpu_count CPUs; whole_host=0 for the $missing_per_cpu CPUs without a per-CPU file)"
    fi

    for cpu in "${online_cpus[@]}"; do
        f="$sysfs/cpu$cpu/cpufreq/scaling_max_freq"
        if [[ ! -r "$f" ]]; then
            echo "ERROR: unreadable $f; cannot verify scaling_max_freq=$EXPECTED_SCALING_MAX_FREQ" >&2
            return 2
        fi
        val="$(tr -d '[:space:]' < "$f")"
        if [[ "$val" != "$EXPECTED_SCALING_MAX_FREQ" ]]; then
            echo "ERROR: $f is '$val', expected '$EXPECTED_SCALING_MAX_FREQ'" >&2
            return 2
        fi
    done

    for cpu in "${online_cpus[@]}"; do
        f="$sysfs/cpu$cpu/cpufreq/scaling_governor"
        if [[ ! -r "$f" ]]; then
            echo "ERROR: unreadable $f; cannot verify scaling_governor=$EXPECTED_GOVERNOR" >&2
            return 2
        fi
        val="$(tr -d '[:space:]' < "$f")"
        if [[ "$val" != "$EXPECTED_GOVERNOR" ]]; then
            echo "ERROR: $f is '$val', expected '$EXPECTED_GOVERNOR'" >&2
            return 2
        fi
    done

    echo "power: $boost_summary scaling_max_freq=$EXPECTED_SCALING_MAX_FREQ (${#online_cpus[@]} CPUs) governor=$EXPECTED_GOVERNOR (${#online_cpus[@]} CPUs)"
}

wait_for_idle_allocation() {
    local project_dir="$1"
    local cpus="$2"
    local seconds="${PINNED_IDLE_SECONDS:-3}"
    local max_busy="${PINNED_MAX_BUSY:-0.05}"
    local retries="${PINNED_RETRIES:-3}"
    local wait_secs="${PINNED_WAIT:-30}"

    if [[ "${BENCHMARK_ALLOW_BUSY_HOST:-0}" == "1" ]]; then
        echo "ERROR: BENCHMARK_ALLOW_BUSY_HOST=1 is forbidden in evo2 Slurm runs" >&2
        return 2
    fi

    # shellcheck source=scripts/benchmark_host_idle.sh
    source "$project_dir/scripts/benchmark_host_idle.sh"

    local attempt
    for attempt in $(seq 1 "$retries"); do
        if BENCHMARK_MEASURED_CPUS="$cpus" \
            BENCHMARK_IDLE_WINDOW_SECONDS="$seconds" \
            BENCHMARK_IDLE_MAX_BUSY="$max_busy" \
            assert_benchmark_host_idle; then
            echo "idle_gate: cpus=$cpus idle (attempt $attempt/$retries, window=${seconds}s, max_busy=$max_busy)"
            return 0
        fi
        if (( attempt < retries )); then
            echo "idle_gate: cpus=$cpus busy (attempt $attempt/$retries); waiting ${wait_secs}s" >&2
            sleep "$wait_secs"
        fi
    done

    echo "ERROR: idle_gate: no idle window on allocated cpus $cpus after $retries attempts (exit 75)" >&2
    return 75
}

# ---------------------------------------------------------------------------
# Cells: one Slurm job each.
#
# Tab-separated columns: id, group (the runner run_cell() invokes), thread
# counts that runner gets (space separated, empty when it takes none), the run
# suites the job must record (comma separated), and the cell's declared budget
# in minutes. The thread counts are the rows campaign_toolkit's
# `evo2-zen5-16c` profile declares (1T/4T/8T); the 16T row needs SMT off and is
# not part of the weekly set. `cpu/fft` uses 1T/4T only, which is what the
# single-job `all` mode passes to `run_cpu_fft.sh`; the other suites use the
# 1T/4T/8T rows. The suite set is the weekly zen5 CPU set, so the cells
# together collect exactly what the single-job `all` mode collects.
#
evo2_cells_tsv() {
    printf '%s\t%s\t%s\t%s\t%s\n' \
        "einsum-t1" "einsum" "1" "cpu/einsum" "45" \
        "einsum-t4" "einsum" "4" "cpu/einsum" "40" \
        "einsum-t8" "einsum" "8" "cpu/einsum" "40" \
        "fft" "fft" "1 4" "cpu/fft" "25" \
        "small_work" "small_work" "1 4 8" "cpu/small_work" "20" \
        "session_matrix" "session_matrix" "1 4 8" "cpu/session_matrix" "20" \
        "overhead_smoke" "overhead_smoke" "" "cpu/overhead_smoke" "10" \
        "public_api" "public_api" "4 8" "cpu/public_api" "35" \
        "perf_issues" "perf_issues" "1 4 8" "cpu/perf_issues" "35" \
        "latency" "latency" "1 8" "cpu/latency" "15"
}

evo2_cell_row() {   # <cell> -> that cell's table row; exits 1 when unknown
    evo2_cells_tsv | awk -F'\t' -v cell="$1" '
        $1 == cell { print; found = 1; exit }
        END { if (!found) exit 1 }'
}

time_limit_seconds() {   # <HH:MM:SS | MM:SS | MM | D-HH:MM:SS> -> seconds
    local value="$1" days=0 hours=0 minutes=0 seconds=0
    if [[ "$value" =~ ^([0-9]+)-([0-9]{1,2}):([0-9]{2}):([0-9]{2})$ ]]; then
        days=$((10#${BASH_REMATCH[1]})) hours=$((10#${BASH_REMATCH[2]}))
        minutes=$((10#${BASH_REMATCH[3]})) seconds=$((10#${BASH_REMATCH[4]}))
    elif [[ "$value" =~ ^([0-9]{1,3}):([0-9]{2}):([0-9]{2})$ ]]; then
        hours=$((10#${BASH_REMATCH[1]})) minutes=$((10#${BASH_REMATCH[2]})) seconds=$((10#${BASH_REMATCH[3]}))
    elif [[ "$value" =~ ^([0-9]{1,3}):([0-9]{2})$ ]]; then
        minutes=$((10#${BASH_REMATCH[1]})) seconds=$((10#${BASH_REMATCH[2]}))
    elif [[ "$value" =~ ^([0-9]+)$ ]]; then
        minutes=$((10#${BASH_REMATCH[1]}))
    else
        return 1
    fi
    printf '%s\n' "$(( days * 86400 + hours * 3600 + minutes * 60 + seconds ))"
}

assert_cell_partition() {   # <partition> <cell> <budget minutes>
    local partition="$1" cell="$2" budget="$3"
    if [[ ! "$budget" =~ ^[0-9]+$ ]] || (( budget <= 0 )); then
        echo "ERROR: cell '$cell' has no usable declared budget ('$budget'); refusing to pick a partition" >&2
        return 2
    fi
    if [[ "$partition" == "perf" ]] && (( budget > EVO2_PERF_MAX_MINUTES )); then
        echo "ERROR: cell '$cell' declares ${budget} min, above the ${EVO2_PERF_MAX_MINUTES}-min perf partition limit; submit it on bench" >&2
        return 2
    fi
    return 0
}

resolve_slurm_time_limit() {
    if [[ -n "${SLURM_JOB_TIME_LIMIT:-}" ]]; then
        printf '%s\n' "$SLURM_JOB_TIME_LIMIT"
        return 0
    fi
    if [[ -n "${SLURM_JOB_ID:-}" ]] && command -v scontrol >/dev/null 2>&1; then
        local sc_out token
        sc_out="$(scontrol show job -o "$SLURM_JOB_ID" 2>/dev/null || true)"
        for token in $sc_out; do
            if [[ "$token" == TimeLimit=* ]]; then
                local val="${token#TimeLimit=}"
                if [[ -n "$val" && "$val" != "UNLIMITED" ]]; then
                    printf '%s\n' "$val"
                    return 0
                fi
            fi
        done
    fi
    return 1
}

assert_perf_allocation_time() {   # <partition>
    local partition="$1" limit="" seconds
    [[ "$partition" == "perf" ]] || return 0
    limit="$(resolve_slurm_time_limit || true)"
    if [[ -z "$limit" ]]; then
        echo "ERROR: SLURM_JOB_TIME_LIMIT is unset on partition perf; cannot verify the ${EVO2_PERF_MAX_MINUTES}-minute ceiling" >&2
        return 2
    fi
    if ! seconds="$(time_limit_seconds "$limit")"; then
        echo "ERROR: cannot parse SLURM_JOB_TIME_LIMIT='$limit' on partition perf" >&2
        return 2
    fi
    if (( seconds > EVO2_PERF_MAX_MINUTES * 60 )); then
        echo "ERROR: perf allocation asks for $limit, above the ${EVO2_PERF_MAX_MINUTES}-minute ceiling; submit it on bench" >&2
        return 2
    fi
    return 0
}

filter_cell_runs() {   # <profile> <suite>... ; stdin: run directories
    local profile="$1"
    shift
    local -a wanted=("$@")
    local dir rel suite keep
    while IFS= read -r dir; do
        rel="${dir#*data/results/$profile/}"
        keep=0
        for suite in "${wanted[@]}"; do
            if [[ "$rel" == "$suite/"* ]]; then
                keep=1
                break
            fi
        done
        if (( keep )); then
            printf '%s\n' "$dir"
        fi
    done
    return 0
}

suite_requires_case_status() {   # <run dir> -> 0 writes case_status.json, 1 does not, 2 unknown
    # The producers come from the runner sources of the checkout being collected
    # (cwd), by the same scan the tests run; no suite is named here.
    local suite_dir="${1%/*}" producers
    producers="$(python3 -I scripts/evo2/case_status_producers.py)" || return 2
    grep -qxF -- "cpu/${suite_dir##*/}" <<< "$producers"
}

validate_recorded_run() {   # <run dir> -> 0 when required finalized metadata is present
    local run="$1"
    if [[ ! -s "$run/run.yaml" ]]; then
        echo "ERROR: incomplete run (missing run.yaml): $run" >&2
        return 2
    fi
    local producer_rc=0
    suite_requires_case_status "$run" || producer_rc=$?
    if (( producer_rc > 1 )); then
        echo "ERROR: cannot tell whether this suite writes case_status.json: $run" >&2
        return 2
    fi
    if (( producer_rc == 0 )) && [[ ! -s "$run/case_status.json" ]]; then
        echo "ERROR: incomplete run (missing case_status.json): $run" >&2
        return 2
    fi
    if [[ "$run" == */cpu/einsum/* ]] && ! compgen -G "$run/julia_omeinsum_t*.log" >/dev/null; then
        echo "ERROR: $run has no omeinsum-jl arm" >&2
        return 1
    fi
    return 0
}

run_perf_issues_checked() {   # <run-dir marker> [thread counts...]
    local marker="$1"
    shift
    local rc=0
    ./scripts/run_perf_issues.sh "$@" || rc=$?
    if (( rc != 0 )); then
        # Failed cases are a recorded result ("Complete: NO"), whereas an
        # unfinalized run (idle refusal or crash) must fail the job.
        local finalized="" results_root="${BENCHMARK_RESULTS_ROOT:-$PWD/data/results}"
        if [[ -d "$results_root/$BENCHMARK_TARGET_PROFILE/cpu/perf_issues" ]]; then
            finalized="$(find "$results_root/$BENCHMARK_TARGET_PROFILE/cpu/perf_issues" \
                -mindepth 2 -maxdepth 2 -name case_status.json -newer "$marker" -print -quit)"
        fi
        if [[ -z "$finalized" ]]; then
            echo "ERROR: perf_issues exited $rc without a finalized run record" >&2
            return "$rc"
        fi
        echo "WARNING: perf_issues exited $rc with failed cases recorded in $finalized; continuing" >&2
    fi
}

run_cell() {   # <cell> <group> <marker> [thread counts...]
    local cell="$1" group="$2" marker="$3"
    shift 3
    local -a thread_list=("$@")
    case "$group" in
        einsum)
            # run_all.sh's single-thread-count path leaves fft and public_api
            # off (RUN_FFT_SUITE/RUN_PUBLIC_API_SUITE default to 0 there) and
            # still runs small_work, session_matrix, perf_issues and
            # overhead_smoke afterwards; every one of those is a cell of its
            # own, so they are switched off here explicitly.
            RUN_FFT_SUITE=0 RUN_PUBLIC_API_SUITE=0 RUN_PERMUTATION_SUITE=0 \
            RUN_PERF_ISSUES_SUITE=0 RUN_SMALL_WORK_SUITE=0 RUN_OVERHEAD_SMOKE_SUITE=0 \
                ./scripts/run_all.sh "${thread_list[@]}"
            ;;
        fft) ./scripts/run_cpu_fft.sh "${thread_list[@]}" ;;
        small_work) ./scripts/run_small_work.sh "${thread_list[@]}" ;;
        session_matrix) ./scripts/run_cpu_session.sh "${thread_list[@]}" ;;
        overhead_smoke) ./scripts/run_overhead_smoke.sh ;;
        public_api) ./scripts/run_cpu_public_api.sh "${thread_list[@]}" ;;
        perf_issues) run_perf_issues_checked "$marker" "${thread_list[@]}" ;;
        latency) BENCH_RUN_DIR="$latency_run" ./scripts/run_cpu_latency.sh "${thread_list[@]}" ;;
        *)
            echo "ERROR: cell '$cell' names an unknown runner group '$group'" >&2
            return 2
            ;;
    esac
}

prepend_user_tool_bins() {
    # Non-login Slurm shells may omit user-local Rust/Julia/uv bin directories.
    local dir
    for dir in "$HOME/.cargo/bin" "$HOME/.juliaup/bin" "$HOME/.local/bin"; do
        if [[ -d "$dir" && ":$PATH:" != *":$dir:"* ]]; then
            export PATH="$dir:$PATH"
        fi
    done
}

julia_bin_dir() {
    # The directory a julia installation lives in: whatever PATH already
    # resolves, else the newest `$HOME/opt/julia-*/bin` tarball install. The
    # lookup only reads PATH and the filesystem and never starts julia, so
    # `--discover-tools` can exercise it offline without a Julia/Pkg compile.
    local -a opt_julias=()
    if command -v julia >/dev/null 2>&1; then
        dirname "$(command -v julia)"
        return 0
    fi
    shopt -s nullglob
    opt_julias=("$HOME"/opt/julia-*/bin)
    shopt -u nullglob
    (( ${#opt_julias[@]} > 0 )) || return 1
    printf '%s\n' "${opt_julias[@]}" | sort -V | tail -n 1
}

discover_julia_bin() {
    # Prepend `julia_bin_dir` when PATH does not reach julia yet, so the
    # required-tool check below and the build step agree on one julia, and
    # print the julia that is now on PATH. Never starts julia.
    local dir
    dir="$(julia_bin_dir || true)"
    [[ -n "$dir" ]] || return 1
    if [[ ":$PATH:" != *":$dir:"* ]]; then
        export PATH="$dir:$PATH"
    fi
    command -v julia
}

usage() {
    cat <<'EOF'
usage: scripts/evo2/run.sbatch [--cell <cell>] [--list-cells] [--discover-tools] [<mode>]

  --cell <cell>   run one cell of the weekly evo2-zen5-16c set (one Slurm job)
  --list-cells    print the cell table (id, group, threads, suites, budget
                  minutes) and exit; works outside Slurm
  --discover-tools
                  resolve the user tool directories and the julia installation
                  (`julia_bin=`, `julia=`), then exit; works outside Slurm and
                  never starts julia
  <mode>          the single-job fallback: all|main|public_api|perf_issues|
                  latency|permutation|fft|session_matrix|small_work|overhead_smoke
                  (default: all)

Refuses to run outside a Slurm job, on another CPU model, with
BENCHMARK_ALLOW_BUSY_HOST=1, with boost on, or with a cell whose declared
budget does not fit the partition it was submitted to.
EOF
}

main() {
    local cell="" mode="" arg
    local discover_tools=0
    local -a positional=()

    while (( $# > 0 )); do
        case "$1" in
            --cell)
                if [[ $# -lt 2 || -z "$2" ]]; then
                    echo "ERROR: --cell needs a cell name" >&2
                    exit 2
                fi
                cell="$2"
                shift 2
                ;;
            --cell=*) cell="${1#*=}"; shift ;;
            --list-cells) evo2_cells_tsv; return 0 ;;
            --discover-tools) discover_tools=1; shift ;;
            -h|--help) usage; return 0 ;;
            --) shift; positional+=("$@"); break ;;
            -*) echo "ERROR: unknown option '$1' (try --help)" >&2; exit 2 ;;
            *) positional+=("$1"); shift ;;
        esac
    done
    mode="${positional[0]:-}"
    if (( ${#positional[@]} > 1 )); then
        echo "ERROR: expected at most one mode argument, got: ${positional[*]}" >&2
        exit 2
    fi
    if [[ -n "$cell" && -n "$mode" ]]; then
        echo "ERROR: pass either --cell <cell> or a mode, not both" >&2
        exit 2
    fi
    if (( discover_tools )); then
        # Discovery only: report where the user tool directories and julia are
        # without a Slurm allocation, a build or a `julia` process. The offline
        # evo2 test drives the discovery through this path, so a julia that a
        # host happens to expose is never started (no Pkg instantiate or
        # precompile, no network).
        local found_julia_bin="" found_julia=""
        prepend_user_tool_bins
        found_julia_bin="$(julia_bin_dir || true)"
        found_julia="$(discover_julia_bin || true)"
        printf 'julia_bin=%s\n' "$found_julia_bin"
        printf 'julia=%s\n' "$found_julia"
        return 0
    fi

    # Resolve the cell before touching the host: an unknown name fails cheaply,
    # without needing a Slurm allocation or a benchmark machine.
    local cell_group="" cell_threads="" cell_suites="" cell_budget="" cell_row=""
    if [[ -n "$cell" ]]; then
        if ! cell_row="$(evo2_cell_row "$cell")"; then
            echo "ERROR: unknown cell '$cell' (known cells: $(evo2_cells_tsv | cut -f1 | paste -sd, -))" >&2
            exit 2
        fi
        cell_group="$(printf '%s' "$cell_row" | cut -f2)"
        cell_threads="$(printf '%s' "$cell_row" | cut -f3)"
        cell_suites="$(printf '%s' "$cell_row" | cut -f4)"
        cell_budget="$(printf '%s' "$cell_row" | cut -f5)"
        assert_cell_partition "${SLURM_JOB_PARTITION:-unknown}" "$cell" "$cell_budget" || exit 2
    else
        mode="${mode:-all}"
    fi

    if [[ -z "${SLURM_JOB_ID:-}" ]]; then
        echo "ERROR: scripts/evo2/run.sbatch must run inside a Slurm job (SLURM_JOB_ID is unset)" >&2
        exit 2
    fi
    if [[ "${BENCHMARK_ALLOW_BUSY_HOST:-0}" == "1" ]]; then
        echo "ERROR: BENCHMARK_ALLOW_BUSY_HOST=1 is forbidden in evo2 Slurm runs" >&2
        exit 2
    fi
    # A cell budget below 30 min is not enough if the allocation itself is
    # longer: `sbatch --partition=perf --time=02:00:00 run.sbatch --cell fft`
    # must fail, so the ceiling is checked against Slurm's own time limit too.
    assert_perf_allocation_time "${SLURM_JOB_PARTITION:-unknown}" || exit 2

    prepend_user_tool_bins
    discover_julia_bin >/dev/null || true

    local project_dir="${EVO2_REPO_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
    cd "$project_dir"
    if [[ ! -f "$project_dir/Cargo.toml" || ! -x "$project_dir/scripts/run_all.sh" ]]; then
        echo "ERROR: $project_dir does not look like a tenferro-benchmark checkout (pass --chdir=<repo> to sbatch)" >&2
        exit 2
    fi

    local cpus_allowed
    cpus_allowed="$(read_cpus_allowed_list)"
    if [[ -z "$cpus_allowed" ]]; then
        echo "ERROR: could not read Cpus_allowed_list from /proc/self/status" >&2
        exit 2
    fi

    echo "job=$SLURM_JOB_ID partition=${SLURM_JOB_PARTITION:-unknown} host=$(hostname) start=$(date -u -Is) cell=${cell:-none} mode=${mode:-none}"
    echo "allocation: cpus_per_task=${SLURM_CPUS_PER_TASK:-unknown} job_cpus_per_node=${SLURM_JOB_CPUS_PER_NODE:-unknown} nproc=$(nproc) cpus_allowed=$cpus_allowed"
    echo "repo: dir=$project_dir head=$(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l)"

    verify_evo2_host
    verify_evo2_power_state

    local tool
    for tool in cargo uv julia python3 git; do
        if ! command -v "$tool" >/dev/null 2>&1; then
            echo "ERROR: missing required tool '$tool' on PATH ($PATH)" >&2
            exit 2
        fi
    done

    # shellcheck source=scripts/tenferro_checkout.sh
    source "$project_dir/scripts/tenferro_checkout.sh"
    local tenferro_ref
    tenferro_ref="${TENFERRO_REF:-$(tenferro_build_pin "$project_dir")}"
    if [[ -z "$tenferro_ref" ]]; then
        echo "ERROR: could not resolve the tenferro-rs build pin" >&2
        exit 2
    fi

    # Build everything inside this Slurm allocation before idle checks and timing.
    export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-$(nproc)}"
    export RUSTC_WRAPPER=""
    # The cap must be able to fire before Slurm does: a cell allocation is
    # shorter than the old 7200 s default, so derive it from the allocation
    # (minus a 5-minute reserve) unless the caller set one explicitly.
    local build_timeout="${EVO2_BUILD_TIMEOUT_SECONDS:-}"
    if [[ -z "$build_timeout" ]]; then
        local resolved_limit="" allocation_seconds
        resolved_limit="$(resolve_slurm_time_limit || true)"
        if [[ -n "$resolved_limit" ]] && allocation_seconds="$(time_limit_seconds "$resolved_limit")" \
            && (( allocation_seconds > 300 )); then
            build_timeout=$(( allocation_seconds - 300 ))
        else
            build_timeout=3600
        fi
    fi
    echo "build: tenferro_ref=$tenferro_ref CARGO_BUILD_JOBS=$CARGO_BUILD_JOBS timeout=${build_timeout}s start=$(date -u -Is)"
    local tb
    tb="$(date +%s)"
    TENFERRO_UPDATE=1 TENFERRO_REF="$tenferro_ref" ./scripts/setup_extern_deps.sh
    if [[ "$(git -C extern/tenferro-rs rev-parse HEAD)" != "$tenferro_ref" ]]; then
        echo "ERROR: extern/tenferro-rs HEAD does not match $tenferro_ref" >&2
        exit 2
    fi
    if [[ -n "$(git -C extern/tenferro-rs status --short)" ]]; then
        echo "ERROR: extern/tenferro-rs working tree is dirty" >&2
        exit 2
    fi
    timeout "$build_timeout" cargo build --release --no-default-features --features native --bins
    if [[ "$mode" == "all" || "$mode" == "perf_issues" || "$cell_group" == "perf_issues" ]]; then
        timeout "$build_timeout" ./scripts/run_cpu_followup.sh --prepare-mwe
    fi
    uv sync --frozen || uv sync
    julia --project=. -e 'import Pkg; Pkg.instantiate(); using OMEinsum'
    echo "build: done wall=$(( $(date +%s) - tb ))s"

    # pinned.sh-equivalent idle check across the allocated CPUs before timing.
    wait_for_idle_allocation "$project_dir" "$cpus_allowed"

    export BENCHMARK_TARGET_PROFILE=evo2-zen5-16c
    export PINNED_PLACEMENT=allocated
    export TENFERRO_CPU_FEATURES=native
    export PUBLICATION_GATE_PROFILE="${PUBLICATION_GATE_PROFILE:-full}"
    export BENCHMARK_IDLE_WINDOW_SECONDS="${PINNED_IDLE_SECONDS:-3}"
    export BENCHMARK_IDLE_MAX_BUSY="${PINNED_MAX_BUSY:-0.05}"
    export SKIP_EXTERN_SETUP=1
    export TENFERRO_UPDATE=0

    local -a thread_list=() public_api_thread_list=() cell_suite_list=()
    if [[ -n "$cell" ]]; then
        if [[ -n "$cell_threads" ]]; then
            read -r -a thread_list <<< "$cell_threads"
        fi
        if [[ -n "$cell_suites" ]]; then
            IFS=, read -r -a cell_suite_list <<< "$cell_suites"
        fi
        echo "cell: id=$cell group=$cell_group threads=($cell_threads) suites=$cell_suites budget=${cell_budget}m partition=${SLURM_JOB_PARTITION:-unknown}"
    else
        read -r -a thread_list <<< "${EVO2_THREADS:-1 4 8}"
        read -r -a public_api_thread_list <<< "${EVO2_PUBLIC_API_THREADS:-4 8}"
    fi

    local raw_only_default=0
    [[ -n "$cell" ]] && raw_only_default=1
    local effective_raw_only="${BENCHMARK_RAW_ONLY:-$raw_only_default}"

    local marker
    marker="$(mktemp)"
    _EVO2_CLEANUP_MARKER="$marker"
    cleanup_evo2_job() {
        rm -f "${_EVO2_CLEANUP_MARKER:-}"
    }
    trap cleanup_evo2_job EXIT

    local work_root="${BENCH_WORK_ROOT:-$HOME/work}"
    work_root="${work_root/#\~\//$HOME/}"
    work_root="${work_root/#\$HOME\//$HOME/}"
    local latency_run=""
    if [[ "$cell_group" == latency || "$mode" == latency || "$mode" == main || "$mode" == all ]]; then
        latency_run="${BENCH_RUN_DIR:-$work_root/tenferro-latency/data/results/$BENCHMARK_TARGET_PROFILE/cpu/latency/$SLURM_JOB_ID}"
        latency_run="$(realpath -m -- "${latency_run/#\~\//$HOME/}")"
        if [[ "$latency_run" != */data/results/"$BENCHMARK_TARGET_PROFILE"/cpu/latency/* ]]; then
            echo "ERROR: evo2 latency destination must retain the data/results/<profile>/cpu/latency/<run> layout for aggregation" >&2
            exit 2
        fi
    fi
    local bench_ram_root="${EVO2_BENCH_RAM_ROOT-/bench-ram}"
    local bench_ram_job_dir=""
    if [[ -n "$cell" && "$cell_group" != latency && "$effective_raw_only" == "1" && -n "$bench_ram_root" && -d "$bench_ram_root" && -w "$bench_ram_root" ]]; then
        # A fresh per-job attempt root keeps a reused checkout (whose
        # data/results/<profile> may already hold results) and a requeued job
        # from colliding with or overwriting earlier output.
        bench_ram_job_dir="$(mktemp -d "$bench_ram_root/${SLURM_JOB_ID}.XXXXXX")"
        mkdir -p "$bench_ram_job_dir/data/results/$BENCHMARK_TARGET_PROFILE"
        export BENCHMARK_RESULTS_ROOT="$bench_ram_job_dir/data/results"
        echo "bench_ram: $bench_ram_job_dir/data/results/$BENCHMARK_TARGET_PROFILE"
    fi
    local results_root="${BENCHMARK_RESULTS_ROOT:-$project_dir/data/results}"

    local t0
    t0="$(date +%s)"
    echo "collect: profile=$BENCHMARK_TARGET_PROFILE placement=$PINNED_PLACEMENT cell=${cell:-none} mode=${mode:-none} threads=(${thread_list[*]}) public_api_threads=(${public_api_thread_list[*]}) start=$(date -u -Is)"

    if [[ -n "$cell" ]]; then
        run_cell "$cell" "$cell_group" "$marker" "${thread_list[@]}"
    else
        case "$mode" in
            all|main)
                # The suite set the docs and the weekly zen5 job collect,
                # spelled out instead of relying on run_all.sh's per-path
                # defaults (on the multi-thread-count path RUN_FFT_SUITE and
                # the other follow-up flags default to 1, on the single-count
                # path to 0): einsum/cpu_ops/linalg_jvp_vjp per row, then fft,
                # small_work + session_matrix, overhead_smoke and latency.
                # public_api and perf_issues run separately below (perf_issues tolerates
                # recorded failed cases, run_all would abort on them), and
                # permutation stays opt-in. Each follow-up is invoked here with
                # the same runner and thread set as its cell, so the fallback
                # and the per-cell path cannot measure different sets: in
                # particular cpu/fft runs 1T/4T, as run_all.sh's single-count
                # path does, not the 1T/4T/8T of its multi-count path.
                RUN_FFT_SUITE=0 RUN_PUBLIC_API_SUITE=0 RUN_PERMUTATION_SUITE=0 \
                RUN_PERF_ISSUES_SUITE=0 RUN_SMALL_WORK_SUITE=0 RUN_OVERHEAD_SMOKE_SUITE=0 \
                    ./scripts/run_all.sh "${thread_list[@]}"
                ./scripts/run_cpu_fft.sh 1 4
                ./scripts/run_small_work.sh "${thread_list[@]}"
                ./scripts/run_cpu_session.sh "${thread_list[@]}"
                ./scripts/run_overhead_smoke.sh
                BENCH_RUN_DIR="$latency_run" ./scripts/run_cpu_latency.sh 1 8
                if [[ "$mode" == "all" ]]; then
                    ./scripts/run_cpu_public_api.sh "${public_api_thread_list[@]}"
                    run_perf_issues_checked "$marker" "${thread_list[@]}"
                    if [[ "${RUN_PERMUTATION_SUITE:-0}" == "1" ]]; then
                        ./scripts/run_permutation.sh "${thread_list[@]}"
                    fi
                fi
                ;;
            public_api)
                ./scripts/run_cpu_public_api.sh "${public_api_thread_list[@]}"
                ;;
            perf_issues)
                run_perf_issues_checked "$marker" "${thread_list[@]}"
                ;;
            permutation)
                ./scripts/run_permutation.sh "${thread_list[@]}"
                ;;
            fft)
                ./scripts/run_cpu_fft.sh "${thread_list[@]}"
                ;;
            session_matrix)
                ./scripts/run_cpu_session.sh "${thread_list[@]}"
                ;;
            small_work)
                ./scripts/run_small_work.sh "${thread_list[@]}"
                ;;
            overhead_smoke)
                ./scripts/run_overhead_smoke.sh
                ;;
            latency)
                BENCH_RUN_DIR="$latency_run" ./scripts/run_cpu_latency.sh 1 8
                ;;
            *)
                echo "ERROR: unknown mode '$mode' (expected: all|main|public_api|perf_issues|latency|permutation|fft|session_matrix|small_work|overhead_smoke, or --cell <cell>)" >&2
                exit 2
                ;;
        esac
    fi

    # Re-verify power/frequency state after timing to confirm no drift occurred.
    verify_evo2_power_state

    local -a runs=()
    if [[ "$cell_group" != latency && -d "$results_root/$BENCHMARK_TARGET_PROFILE/cpu" ]]; then
        if (( ${#cell_suite_list[@]} > 0 )); then
            # A cell publishes only what it recorded, so a job cannot publish
            # another cell's run directories that happen to be newer than
            # this job's marker.
            mapfile -t runs < <(find "$results_root/$BENCHMARK_TARGET_PROFILE/cpu" \
                -mindepth 2 -maxdepth 2 -type d -newer "$marker" | sort |
                filter_cell_runs "$BENCHMARK_TARGET_PROFILE" "${cell_suite_list[@]}")
        else
            mapfile -t runs < <(find "$results_root/$BENCHMARK_TARGET_PROFILE/cpu" \
                -mindepth 2 -maxdepth 2 -type d -newer "$marker" | sort)
        fi
    fi
    if [[ -n "$latency_run" ]]; then
        [[ -s "$latency_run/run.yaml" && -s "$latency_run/samples.jsonl" ]] || {
            echo "ERROR: latency output is incomplete: $latency_run" >&2
            exit 1
        }
        runs+=("$latency_run")
    fi
    if (( ${#runs[@]} == 0 )); then
        echo "ERROR: collection produced no run directories under $results_root/$BENCHMARK_TARGET_PROFILE/cpu" >&2
        if (( ${#cell_suite_list[@]} > 0 )); then
            echo "ERROR: cell '$cell' must record a run of $cell_suites" >&2
        fi
        exit 1
    fi

    local run
    for run in "${runs[@]}"; do
        validate_recorded_run "$run" || exit $?
    done
    for run in "${runs[@]}"; do
        echo "recorded_run: $run"
    done

    if [[ -n "$cell" && -n "${EVO2_RUN_DIR:-}" ]]; then
        # The list aggregate_cells.sh publishes from, so the pages are rendered
        # from every cell's runs at once instead of one cell at a time.
        local cell_runs_file="$EVO2_RUN_DIR/cells/$cell.runs"
        local run_root="$project_dir"
        if mkdir -p "$EVO2_RUN_DIR/cells" 2>/dev/null && : > "$cell_runs_file"; then
            for run in "${runs[@]}"; do
                if [[ "$run" == /* ]]; then
                    printf '%s\n' "$run" >> "$cell_runs_file"
                else
                    printf '%s/%s\n' "$run_root" "$run" >> "$cell_runs_file"
                fi
            done
            echo "cell_runs: $cell_runs_file (${#runs[@]} run directories)"
        else
            echo "WARNING: could not write $cell_runs_file; aggregate_cells.sh will not see this cell" >&2
        fi
    fi

    # A cell records its runs for aggregate_cells.sh; publishing from one cell
    # would replace a page with that cell's rows only. Raw-only is therefore the
    # safe default for a cell, and BENCHMARK_RAW_ONLY=0 is the explicit opt-in
    # (only correct when the cell really is the whole suite).
    if [[ "$effective_raw_only" != "1" ]]; then
        uv run python scripts/publish_suite_runs.py "${runs[@]}"
    fi

    echo "done: job=$SLURM_JOB_ID profile=$BENCHMARK_TARGET_PROFILE placement=$PINNED_PLACEMENT cell=${cell:-none} tenferro_ref=$tenferro_ref runs=${#runs[@]} wall=$(( $(date +%s) - t0 ))s end=$(date -u -Is)"
}

if [[ "${EVO2_SBATCH_SOURCE_ONLY:-0}" != "1" ]]; then
    main "$@"
fi
