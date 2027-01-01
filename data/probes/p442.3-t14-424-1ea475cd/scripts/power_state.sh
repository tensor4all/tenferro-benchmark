#!/usr/bin/env bash
# Verify the fixed evo2 measurement profile on every online CPU:
# scaling_governor=performance, boost=0, scaling_max_freq=3000000.
# Prints one summary line; returns nonzero on any mismatch or unreadable value.
verify_evo2_power_state() {
    local sysfs="${EVO2_SYSFS_CPU:-/sys/devices/system/cpu}"
    local want_gov="${EVO2_EXPECTED_GOVERNOR:-performance}"
    local want_max="${EVO2_EXPECTED_SCALING_MAX_FREQ:-3000000}"
    local online_raw="" cpu part lo hi
    if [[ -r "$sysfs/online" ]]; then
        online_raw="$(tr -d '[:space:]' < "$sysfs/online")"
    fi
    local -a cpus=()
    if [[ -n "$online_raw" ]]; then
        local IFS=','
        for part in $online_raw; do
            if [[ "$part" == *-* ]]; then
                lo="${part%-*}"
                hi="${part#*-}"
                for ((cpu = lo; cpu <= hi; cpu++)); do cpus+=("$cpu"); done
            else
                cpus+=("$part")
            fi
        done
    else
        local d
        shopt -s nullglob
        for d in "$sysfs"/cpu[0-9]*/cpufreq; do
            cpu="${d#"$sysfs"/cpu}"
            cpu="${cpu%/cpufreq}"
            cpus+=("$cpu")
        done
        shopt -u nullglob
    fi
    if (( ${#cpus[@]} == 0 )); then
        echo "ERROR: no online CPUs found under $sysfs" >&2
        return 2
    fi

    local whole_boost=""
    if [[ -r "$sysfs/cpufreq/boost" ]]; then
        whole_boost="$(tr -d '[:space:]' < "$sysfs/cpufreq/boost")"
    fi

    local per_cpu=0 missing=0 val
    for cpu in "${cpus[@]}"; do
        local f="$sysfs/cpu$cpu/cpufreq/boost"
        if [[ ! -r "$f" ]]; then
            missing=$((missing + 1))
            continue
        fi
        per_cpu=$((per_cpu + 1))
        val="$(tr -d '[:space:]' < "$f")"
        if [[ "$val" != "0" ]]; then
            echo "ERROR: $f is '$val', expected '0' (boost must be disabled)" >&2
            return 2
        fi
    done
    local boost_summary
    if (( per_cpu == 0 )); then
        if [[ -z "$whole_boost" || "$whole_boost" != "0" ]]; then
            echo "ERROR: $sysfs/cpufreq/boost is '${whole_boost:-unreadable}', expected '0'" >&2
            return 2
        fi
        boost_summary="boost=0 (whole-host)"
    elif (( missing == 0 )); then
        boost_summary="boost=0 (per-cpu, $per_cpu CPUs; whole_host=${whole_boost:-n/a})"
    else
        if [[ -z "$whole_boost" || "$whole_boost" != "0" ]]; then
            echo "ERROR: $missing online CPUs lack per-CPU boost and whole-host boost is '${whole_boost:-unreadable}', expected '0'" >&2
            return 2
        fi
        boost_summary="boost=0 (per-cpu, $per_cpu CPUs; whole_host=0 for $missing CPUs)"
    fi

    for cpu in "${cpus[@]}"; do
        local fmax="$sysfs/cpu$cpu/cpufreq/scaling_max_freq"
        if [[ ! -r "$fmax" ]]; then
            echo "ERROR: unreadable $fmax" >&2
            return 2
        fi
        val="$(tr -d '[:space:]' < "$fmax")"
        if [[ "$val" != "$want_max" ]]; then
            echo "ERROR: $fmax is '$val', expected '$want_max'" >&2
            return 2
        fi
        local fgov="$sysfs/cpu$cpu/cpufreq/scaling_governor"
        if [[ ! -r "$fgov" ]]; then
            echo "ERROR: unreadable $fgov" >&2
            return 2
        fi
        val="$(tr -d '[:space:]' < "$fgov")"
        if [[ "$val" != "$want_gov" ]]; then
            echo "ERROR: $fgov is '$val', expected '$want_gov'" >&2
            return 2
        fi
    done
    echo "power: $boost_summary scaling_max_freq=$want_max (${#cpus[@]} CPUs) governor=$want_gov (${#cpus[@]} CPUs)"
}
