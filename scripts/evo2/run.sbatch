#!/usr/bin/env bash
#SBATCH --partition=bench
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --exclusive
#SBATCH --time=12:00:00
#SBATCH --job-name=tenferro-evo2-cpu
#SBATCH --output=tenferro-evo2-cpu.%j.log
#
# Slurm batch collector for tenferro-benchmark CPU suites on evo2
# (AMD Ryzen AI MAX+ 395, 16 physical / 32 logical threads, SMT2, profile
# `evo2-zen5-16c`).
#
# Modelled on colmat-benchmark's scripts/ohtaka-fat/run.sbatch:
#   - One job reserves the whole evo2 node exclusively on partition `bench`
#     with Slurm cgroup CPU allocation.
#   - No worker or resident daemon runs on evo2. A worker on `evo` submits
#     the job and waits for completion in two commands:
#
#       job_id=$(ssh evo2 "sbatch --parsable --chdir=/path/to/tenferro-benchmark scripts/evo2/run.sbatch")
#       ssh evo2 "until sacct -j ${job_id} -X -n -o State | grep -Eq 'COMPLETED|FAILED|CANCELLED|TIMEOUT|OUT_OF_MEMORY|NODE_FAIL'; do sleep 60; done; sacct -j ${job_id} --format=JobID,JobName,Partition,AllocCPUS,State,ExitCode,Elapsed -X"
#
#   - All checkout sync and Cargo/Python/Julia builds run inside this Slurm
#     allocation, before the idle check and before any timing starts.
#   - Inside the job, power/frequency state (`boost=0`,
#     `scaling_max_freq=3000000`, `scaling_governor=performance`) and CPU
#     idleness (`pinned.sh`-equivalent retry loop, exit 75 if busy) are
#     verified before timing. Recording uses `PINNED_PLACEMENT=allocated`.
#   - `all`/`main` run exactly the suite set this file documents below
#     (einsum, cpu_ops, linalg_jvp_vjp, fft, small_work, session_matrix,
#     overhead_smoke) plus cpu/public_api and cpu/perf_issues, i.e. the weekly
#     zen5 CPU set within the same 12 h budget. cpu/permutation stays opt-in
#     (`RUN_PERMUTATION_SUITE=1`).
#
# Optional positional argument (default: `all`):
#   all | main | public_api | perf_issues | permutation | fft |
#   session_matrix | small_work | overhead_smoke
#
# Optional environment overrides:
#   EVO2_REPO_DIR              repo checkout root (default: $SLURM_SUBMIT_DIR)
#   EVO2_THREADS               space-separated thread counts (default: "1 4 8")
#   EVO2_PUBLIC_API_THREADS    thread counts for cpu/public_api (default: "4 8")
#   RUN_PERMUTATION_SUITE      1 to include cpu/permutation in `all` (default: 0)
#   TENFERRO_REF               override pins/tenferro-rs.rev
#   PUBLICATION_GATE_PROFILE   full|quick (default: full)
#   BENCHMARK_RAW_ONLY         1 to stop after raw run records without publishing
#   PINNED_IDLE_SECONDS        idle check window in seconds (default: 3)
#   PINNED_MAX_BUSY            max busy fraction per core (default: 0.05)
#   PINNED_RETRIES             idle check retry count (default: 3)
#   PINNED_WAIT                seconds between idle retries (default: 30)
#   EVO2_BUILD_TIMEOUT_SECONDS cap on `cargo build` wall time (default: 7200)
set -euo pipefail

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
    if [[ -z "$model" ]] || ! grep -Eq "$EXPECTED_CPU_PATTERN" <<< "$model"; then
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

main() {
    local mode="${1:-all}"

    if [[ -z "${SLURM_JOB_ID:-}" ]]; then
        echo "ERROR: scripts/evo2/run.sbatch must run inside a Slurm job (SLURM_JOB_ID is unset)" >&2
        exit 2
    fi
    if [[ "${BENCHMARK_ALLOW_BUSY_HOST:-0}" == "1" ]]; then
        echo "ERROR: BENCHMARK_ALLOW_BUSY_HOST=1 is forbidden in evo2 Slurm runs" >&2
        exit 2
    fi

    # Non-login Slurm shells may omit user-local Rust/Julia/uv bin directories.
    local dir
    for dir in "$HOME/.cargo/bin" "$HOME/.juliaup/bin" "$HOME/.local/bin"; do
        if [[ -d "$dir" && ":$PATH:" != *":$dir:"* ]]; then
            export PATH="$dir:$PATH"
        fi
    done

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

    echo "job=$SLURM_JOB_ID partition=${SLURM_JOB_PARTITION:-unknown} host=$(hostname) start=$(date -u -Is) mode=$mode"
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

    local tenferro_ref
    tenferro_ref="${TENFERRO_REF:-$(grep -v '^#' pins/tenferro-rs.rev | grep -Em1 '^[0-9a-f]{40}')}"
    if [[ -z "$tenferro_ref" ]]; then
        echo "ERROR: could not resolve tenferro-rs revision from pins/tenferro-rs.rev" >&2
        exit 2
    fi

    # Build everything inside this Slurm allocation before idle checks and timing.
    export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-$(nproc)}"
    export RUSTC_WRAPPER=""
    local build_timeout="${EVO2_BUILD_TIMEOUT_SECONDS:-7200}"
    echo "build: tenferro_ref=$tenferro_ref CARGO_BUILD_JOBS=$CARGO_BUILD_JOBS start=$(date -u -Is)"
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
    if [[ "$mode" == "all" || "$mode" == "perf_issues" ]]; then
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

    local -a thread_list public_api_thread_list
    read -r -a thread_list <<< "${EVO2_THREADS:-1 4 8}"
    read -r -a public_api_thread_list <<< "${EVO2_PUBLIC_API_THREADS:-4 8}"

    local marker
    marker="$(mktemp)"
    trap 'rm -f "${marker:-}"' EXIT

    local t0
    t0="$(date +%s)"
    echo "collect: profile=$BENCHMARK_TARGET_PROFILE placement=$PINNED_PLACEMENT mode=$mode threads=(${thread_list[*]}) public_api_threads=(${public_api_thread_list[*]}) start=$(date -u -Is)"

    run_perf_issues_checked() {
        local rc=0
        ./scripts/run_perf_issues.sh "${thread_list[@]}" || rc=$?
        if (( rc != 0 )); then
            # Match benchmark-weekly-zen5-cpu.yml: failed cases are a recorded
            # result ("Complete: NO"), whereas an unfinalized run (idle refusal
            # or crash) must fail the job.
            local finalized=""
            if [[ -d "data/results/$BENCHMARK_TARGET_PROFILE/cpu/perf_issues" ]]; then
                finalized="$(find "data/results/$BENCHMARK_TARGET_PROFILE/cpu/perf_issues" \
                    -mindepth 2 -maxdepth 2 -name case_status.json -newer "$marker" -print -quit)"
            fi
            if [[ -z "$finalized" ]]; then
                echo "ERROR: perf_issues exited $rc without a finalized run record" >&2
                return "$rc"
            fi
            echo "WARNING: perf_issues exited $rc with failed cases recorded in $finalized; continuing" >&2
        fi
    }

    case "$mode" in
        all|main)
            # The suite set the docs and the weekly zen5 job collect, spelled out
            # instead of relying on run_all.sh's per-path defaults (on the
            # multi-thread-count path RUN_FFT_SUITE defaults to 1, on the
            # single-count path to 0): einsum/cpu_ops/linalg_jvp_vjp per row,
            # then fft, small_work + session_matrix and overhead_smoke.
            # public_api and perf_issues run separately below (perf_issues
            # tolerates recorded failed cases, run_all would abort on them), and
            # permutation stays opt-in.
            RUN_FFT_SUITE=1 RUN_PUBLIC_API_SUITE=0 RUN_PERMUTATION_SUITE=0 \
            RUN_PERF_ISSUES_SUITE=0 RUN_SMALL_WORK_SUITE=1 RUN_OVERHEAD_SMOKE_SUITE=1 \
                ./scripts/run_all.sh "${thread_list[@]}"
            if [[ "$mode" == "all" ]]; then
                ./scripts/run_cpu_public_api.sh "${public_api_thread_list[@]}"
                run_perf_issues_checked
                if [[ "${RUN_PERMUTATION_SUITE:-0}" == "1" ]]; then
                    ./scripts/run_permutation.sh "${thread_list[@]}"
                fi
            fi
            ;;
        public_api)
            ./scripts/run_cpu_public_api.sh "${public_api_thread_list[@]}"
            ;;
        perf_issues)
            run_perf_issues_checked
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
        *)
            echo "ERROR: unknown mode '$mode' (expected: all|main|public_api|perf_issues|permutation|fft|session_matrix|small_work|overhead_smoke)" >&2
            exit 2
            ;;
    esac

    # Re-verify power/frequency state after timing to confirm no drift occurred.
    verify_evo2_power_state

    local -a runs=()
    if [[ -d "data/results/$BENCHMARK_TARGET_PROFILE/cpu" ]]; then
        mapfile -t runs < <(find "data/results/$BENCHMARK_TARGET_PROFILE/cpu" \
            -mindepth 2 -maxdepth 2 -type d -newer "$marker" | sort)
    fi
    if (( ${#runs[@]} == 0 )); then
        echo "ERROR: collection produced no run directories under data/results/$BENCHMARK_TARGET_PROFILE/cpu" >&2
        exit 1
    fi

    local run
    for run in "${runs[@]}"; do
        echo "recorded_run: $run"
        if [[ "$run" == */cpu/einsum/* ]] && ! compgen -G "$run/julia_omeinsum_t*.log" >/dev/null; then
            echo "ERROR: $run has no omeinsum-jl arm" >&2
            exit 1
        fi
    done

    if [[ "${BENCHMARK_RAW_ONLY:-0}" != "1" ]]; then
        uv run python scripts/publish_suite_runs.py "${runs[@]}"
    fi

    echo "done: job=$SLURM_JOB_ID profile=$BENCHMARK_TARGET_PROFILE placement=$PINNED_PLACEMENT tenferro_ref=$tenferro_ref runs=${#runs[@]} wall=$(( $(date +%s) - t0 ))s end=$(date -u -Is)"
}

if [[ "${EVO2_SBATCH_SOURCE_ONLY:-0}" != "1" ]]; then
    main "$@"
fi
