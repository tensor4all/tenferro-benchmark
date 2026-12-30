#!/usr/bin/env bash
# Host, power and idle guards shared by the build job and the cell jobs.
# Sourced, not executed. All paths used by job.sbatch are absolute paths of
# the submit folder, because Slurm runs a copy in /var/spool/slurmd/job<id>/.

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

read_cpus_allowed_list() {
    awk -F':[\t ]*' '/^Cpus_allowed_list:/ {print $2}' /proc/self/status 2>/dev/null || true
}

verify_evo2_host() {
    if [[ "${REHEARSAL:-0}" == "1" ]]; then
        echo "host_check: REHEARSAL skipped strict host check (host=$(hostname) nproc=$(nproc) nproc_all=$(nproc --all))"
        return 0
    fi
    local host nproc_all model
    host="$(hostname)"
    if [[ "$host" != "EVO-X2" ]]; then
        echo "ERROR: unexpected hostname '$host' (expected EVO-X2)" >&2
        exit 2
    fi
    nproc_all="$(nproc --all)"
    if [[ "$nproc_all" != "16" ]]; then
        echo "ERROR: unexpected nproc --all '$nproc_all' (expected 16)" >&2
        exit 2
    fi
    model="$(grep -m1 'model name' /proc/cpuinfo 2>/dev/null || true)"
    if ! grep -Eqi 'Ryzen AI MAX\+ 395' <<< "$model"; then
        echo "ERROR: unexpected CPU model '$model' (expected Ryzen AI MAX+ 395)" >&2
        exit 2
    fi
    echo "host_check: OK host=$host nproc=$(nproc) nproc_all=$nproc_all cpu=$model"
}

verify_evo2_power_state() {
    if [[ "${REHEARSAL:-0}" == "1" ]]; then
        echo "power_check: REHEARSAL skipped strict host/power check (host=$(hostname))"
        return 0
    fi
    local sysfs="/sys/devices/system/cpu"
    local -a online_cpus=()
    local cpu f val
    if [[ -r "$sysfs/online" ]]; then
        while IFS= read -r cpu; do
            [[ -d "$sysfs/cpu$cpu" ]] && online_cpus+=("$cpu")
        done < <(expand_cpu_list "$(tr -d '[:space:]' < "$sysfs/online")")
    fi
    if (( ${#online_cpus[@]} == 0 )); then
        for (( cpu = 0; cpu <= 15; cpu++ )); do
            [[ -d "$sysfs/cpu$cpu/cpufreq" ]] && online_cpus+=("$cpu")
        done
    fi
    (( ${#online_cpus[@]} > 0 )) || { echo "ERROR: no online CPUs found" >&2; return 2; }
    local whole_boost=""
    [[ -r "$sysfs/cpufreq/boost" ]] && whole_boost="$(tr -d '[:space:]' < "$sysfs/cpufreq/boost")"
    local per_cpu=0 missing=0
    for cpu in "${online_cpus[@]}"; do
        f="$sysfs/cpu$cpu/cpufreq/boost"
        if [[ ! -r "$f" ]]; then
            missing=$((missing + 1))
            continue
        fi
        per_cpu=$((per_cpu + 1))
        val="$(tr -d '[:space:]' < "$f")"
        if [[ "$val" != "0" ]]; then
            echo "ERROR: $f is '$val', expected 0" >&2
            return 2
        fi
    done
    if (( per_cpu == 0 )); then
        if [[ "$whole_boost" != "0" ]]; then
            echo "ERROR: boost is '$whole_boost', expected 0" >&2
            return 2
        fi
    elif (( missing > 0 )); then
        if [[ "$whole_boost" != "0" ]]; then
            echo "ERROR: whole-host boost '$whole_boost' covers $missing CPUs without per-CPU files, expected 0" >&2
            return 2
        fi
    fi
    for cpu in "${online_cpus[@]}"; do
        f="$sysfs/cpu$cpu/cpufreq/scaling_max_freq"
        if [[ ! -r "$f" ]]; then
            echo "ERROR: unreadable $f" >&2
            return 2
        fi
        val="$(tr -d '[:space:]' < "$f")"
        if [[ "$val" != "3000000" ]]; then
            echo "ERROR: $f is '$val', expected 3000000" >&2
            return 2
        fi
    done
    for cpu in "${online_cpus[@]}"; do
        f="$sysfs/cpu$cpu/cpufreq/scaling_governor"
        if [[ ! -r "$f" ]]; then
            echo "ERROR: unreadable $f" >&2
            return 2
        fi
        val="$(tr -d '[:space:]' < "$f")"
        if [[ "$val" != "performance" ]]; then
            echo "ERROR: $f is '$val', expected performance" >&2
            return 2
        fi
    done
    echo "power_check: OK governor=performance boost=0 max_freq=3000000 cpus=${#online_cpus[@]}"
}

idle_busy_fraction() {
    local cpus="$1" window="${2:-3}"
    local first second
    first="$(cat /proc/stat)"
    sleep "$window"
    second="$(cat /proc/stat)"
    awk -v cpus="$cpus" '
        function expand(list,   parts, n, i, range, lo, hi, c) {
            n = split(list, parts, ",")
            for (i = 1; i <= n; i++) {
                if (split(parts[i], range, "-") == 2) { lo = range[1]; hi = range[2] }
                else { lo = hi = parts[i] }
                for (c = lo; c <= hi; c++) want["cpu" c] = 1
            }
        }
        BEGIN { expand(cpus) }
        /^cpu[0-9]+ / {
            total = 0
            for (i = 2; i <= NF; i++) total += $i
            idle = $5 + $6
            if (FILENAME == ARGV[1]) { t0[$1] = total; i0[$1] = idle }
            else if (($1 in want) && ($1 in t0)) {
                dt = total - t0[$1]; di = idle - i0[$1]
                if (dt > 0) { busy += (dt - di) / dt }
                count++
            }
        }
        END { if (count > 0) printf "%.4f\n", busy / count; else print "0" }
    ' <(printf '%s\n' "$first") <(printf '%s\n' "$second")
}

check_idle() {
    local cpus="$1"
    if [[ "${REHEARSAL:-0}" == "1" ]]; then
        echo "idle_check: REHEARSAL skipped (host=$(hostname) cpus=$cpus)"
        return 0
    fi
    local attempt busy
    for attempt in 1 2 3; do
        busy="$(idle_busy_fraction "$cpus" "${PINNED_IDLE_SECONDS:-3}")"
        if awk -v b="$busy" -v m="${PINNED_MAX_BUSY:-0.05}" 'BEGIN { exit !(b > m) }'; then
            if (( attempt < 3 )); then
                echo "idle_check: cpus=$cpus busy=$busy attempt=$attempt/3; waiting" >&2
                sleep "${PINNED_WAIT:-30}"
                continue
            fi
            echo "ERROR: idle_check failed on cpus=$cpus busy=$busy" >&2
            return 75
        fi
        echo "idle_check: cpus=$cpus idle busy=$busy attempt=$attempt/3"
        return 0
    done
    return 75
}
