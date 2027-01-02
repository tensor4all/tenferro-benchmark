#!/usr/bin/env bash
# Shared evo2 host/power/idle helpers for the p455.3 T14 campaign.
# Source with EVO2_SBATCH_SOURCE_ONLY=1.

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
        if [[ -z "$whole_boost" ]]; then
            echo "ERROR: unreadable $sysfs/cpufreq/boost and no per-CPU boost files; cannot verify boost=0" >&2
            return 2
        fi
        if [[ "$whole_boost" != "0" ]]; then
            echo "ERROR: $sysfs/cpufreq/boost is '$whole_boost', expected '0'" >&2
            return 2
        fi
        boost_summary="boost=0 (whole-host)"
    elif (( missing_per_cpu == 0 )); then
        boost_summary="boost=0 (per-cpu, $per_cpu_count CPUs; whole_host=${whole_boost:-n/a})"
    else
        if [[ -z "$whole_boost" ]]; then
            echo "ERROR: $missing_per_cpu of ${#online_cpus[@]} online CPUs expose no cpuN/cpufreq/boost and $sysfs/cpufreq/boost is unreadable; cannot verify boost=0 for them" >&2
            return 2
        fi
        if [[ "$whole_boost" != "0" ]]; then
            echo "ERROR: $sysfs/cpufreq/boost is '$whole_boost', expected '0'" >&2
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
