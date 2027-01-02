#!/usr/bin/env bash

# Refuse to start timing collection while another compiler, test run, or
# benchmark is already consuming the host. Set BENCHMARK_ALLOW_BUSY_HOST=1 only
# for intentional diagnostics whose numbers will not be published.
# Pinned profiles (zen5-cpu) also require the measured CPUs themselves to be idle.
# The process-name scan below only sees this PID namespace, so inside the
# devcontainer it cannot see a build or test running on the host; /proc/stat is
# host-wide, so a busy measured core is caught either way. The window and busy
# threshold are BENCHMARK_IDLE_WINDOW_SECONDS (default 1) and
# BENCHMARK_IDLE_MAX_BUSY (default 0.05 = 5% of a core, averaged over the set).
# Only active when the runner pinned the row (BENCHMARK_MEASURED_CPUS is set).
benchmark_measured_cpus_busy_fraction() {
    local cpus="$1" window="${2:-1}" stat="${BENCHMARK_PROC_STAT:-/proc/stat}"
    local first second
    first="$(cat "$stat")"
    sleep "$window"
    second="$(cat "$stat")"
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

assert_benchmark_host_idle() {
    if [[ "${BENCHMARK_ALLOW_BUSY_HOST:-0}" == "1" ]]; then
        return 0
    fi

    if [[ -n "${BENCHMARK_MEASURED_CPUS:-}" ]]; then
        local busy_fraction max_busy="${BENCHMARK_IDLE_MAX_BUSY:-0.05}"
        busy_fraction="$(benchmark_measured_cpus_busy_fraction "$BENCHMARK_MEASURED_CPUS" "${BENCHMARK_IDLE_WINDOW_SECONDS:-1}")"
        if awk -v b="$busy_fraction" -v m="$max_busy" 'BEGIN { exit !(b > m) }'; then
            echo "ERROR: refusing to collect benchmark timings: measured CPUs $BENCHMARK_MEASURED_CPUS were ${busy_fraction} busy (limit $max_busy)." >&2
            echo "Something else runs on the measured cores (this scan is host-wide, also from inside a container)." >&2
            echo "Wait for it to finish, or set BENCHMARK_ALLOW_BUSY_HOST=1 for non-publication diagnostics." >&2
            return 1
        fi
    fi

    local -A exclude_pids=()
    local cur="${BASHPID:-$$}"
    exclude_pids["$$"]=1
    if [[ -n "${BASHPID:-}" ]]; then
        exclude_pids["$BASHPID"]=1
    fi
    if [[ -n "${BENCHMARK_IDLE_EXCLUDE_PIDS:-}" ]]; then
        local _p _old_ifs="$IFS"
        IFS=','
        for _p in $BENCHMARK_IDLE_EXCLUDE_PIDS; do
            _p="${_p//[[:space:]]/}"
            if [[ "$_p" =~ ^[0-9]+$ ]] && (( _p > 1 )); then
                exclude_pids["$_p"]=1
            fi
        done
        IFS="$_old_ifs"
    fi
    local _guard=0 _ppid=""
    while [[ "$cur" =~ ^[0-9]+$ ]] && (( cur > 1 && _guard < 64 )); do
        exclude_pids["$cur"]=1
        if [[ -r "/proc/$cur/stat" ]]; then
            _ppid="$(awk '{ sub(/^.*\) /, ""); print $2 }' "/proc/$cur/stat" 2>/dev/null || true)"
        else
            _ppid="$(ps -o ppid= -p "$cur" 2>/dev/null | tr -d '[:space:]' || true)"
        fi
        [[ "$_ppid" =~ ^[0-9]+$ ]] || break
        (( _ppid == cur || _ppid <= 1 )) && break
        cur="$_ppid"
        _guard=$((_guard + 1))
    done

    local exclude_csv=""
    local _k
    for _k in "${!exclude_pids[@]}"; do
        exclude_csv+="${exclude_csv:+,}$_k"
    done

    local busy
    busy="$({
        ps -axo pid=,ppid=,command= 2>/dev/null || true
    } | awk -v self_pid="$$" -v sub_pid="${BASHPID:-$$}" -v exclude_csv="$exclude_csv" '
        BEGIN {
            n = split(exclude_csv, arr, ",")
            for (i = 1; i <= n; i++) {
                if (arr[i] ~ /^[0-9]+$/) excl[arr[i]] = 1
            }
            excl[self_pid] = 1
            excl[sub_pid] = 1
            pat = "(rustc |clippy-driver |cargo-clippy |cargo-nextest nextest|cargo (nextest|test|bench|clippy)( |$)|premerge_gate\\.sh|metamorphic_equivalence\\.sh|target/(release|debug)/benchmark_|python[^ ]* .*benchmark_.*\\.py)"
        }
        {
            pid = $1; ppid = $2
            sub(/^[ \t]*[0-9]+[ \t]+[0-9]+[ \t]+/, "")
            pids[++cnt] = pid
            ppid_of[pid] = ppid
            cmd_of[pid] = $0
        }
        function is_own_descendant(p,    c, g) {
            c = p
            for (g = 0; g < 64; g++) {
                if (c == self_pid || c == sub_pid) return 1
                if (!(c in ppid_of)) return 0
                c = ppid_of[c]
                if (c <= 1) return 0
            }
            return 0
        }
        END {
            shown = 0
            for (i = 1; i <= cnt; i++) {
                pid = pids[i]
                if (pid in excl) continue
                if (is_own_descendant(pid)) continue
                cmd = cmd_of[pid]
                if (cmd ~ pat) {
                    printf "%7s %s\n", pid, substr(cmd, 1, 232)
                    if (++shown >= 20) break
                }
            }
        }
    ' || true)"
    if [[ -n "$busy" ]]; then
        echo "ERROR: refusing to collect benchmark timings on a busy host." >&2
        echo "Competing compiler/test/benchmark processes:" >&2
        echo "$busy" >&2
        echo "Wait for them to finish, or set BENCHMARK_ALLOW_BUSY_HOST=1 for non-publication diagnostics." >&2
        return 1
    fi
}
