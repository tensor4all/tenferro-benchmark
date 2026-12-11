#!/usr/bin/env bash
# zen5-cpu and zen2-cpu pin each thread row under taskset and record the masks;
# other profiles are left unpinned. Needs no timing and no benchmark build.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT_DIR/scripts/cpu_pinning.sh"

fail() { echo "FAIL: $*" >&2; exit 1; }
expect() { [[ "$1" == "$2" ]] || fail "$3: expected '$2', got '$1'"; }

expect "$(cpu_pinning_measured_mask zen5-cpu 1)" "0" "1T measured"
expect "$(cpu_pinning_measured_mask zen5-cpu 4)" "0-3" "4T measured"
expect "$(cpu_pinning_measured_mask zen5-cpu 8)" "4-11" "8T measured"
expect "$(cpu_pinning_observer_mask zen5-cpu 1)" "4-11,16-23" "1T observer"
expect "$(cpu_pinning_observer_mask zen5-cpu 4)" "4-11,16-23" "4T observer"
expect "$(cpu_pinning_observer_mask zen5-cpu 8)" "0-3,12-15" "8T observer"
expect "$(cpu_pinning_measured_mask zen2-cpu 1)" "0" "zen2 1T measured"
expect "$(cpu_pinning_measured_mask zen2-cpu 4)" "0-3" "zen2 4T measured"
expect "$(cpu_pinning_measured_mask zen2-cpu 8)" "0-7" "zen2 8T measured"
expect "$(cpu_pinning_measured_mask zen2-cpu 64)" "0-63" "zen2 64T measured"
expect "$(cpu_pinning_observer_mask zen2-cpu 1)" "4-63,68-127" "zen2 1T observer"
expect "$(cpu_pinning_observer_mask zen2-cpu 4)" "4-63,68-127" "zen2 4T observer"
expect "$(cpu_pinning_observer_mask zen2-cpu 8)" "8-63,72-127" "zen2 8T observer"
expect "$(cpu_pinning_observer_mask zen2-cpu 64)" "" "zen2 64T observer"
expect "$(cpu_pinning_measured_mask ryzen-9955hx-cpu 1)" "0" "9955HX 1T measured"
expect "$(cpu_pinning_measured_mask ryzen-9955hx-cpu 4)" "0-3" "9955HX 4T measured"
expect "$(cpu_pinning_measured_mask ryzen-9955hx-cpu 8)" "0-7" "9955HX 8T measured"
for threads in 1 4 8; do
    expect "$(cpu_pinning_observer_mask ryzen-9955hx-cpu "$threads")" "8-15,24-31" "9955HX ${threads}T observer"
done
expect "$(cpu_pinning_measured_mask evo2-zen5-16c 1)" "0" "evo2 1T measured"
expect "$(cpu_pinning_measured_mask evo2-zen5-16c 4)" "0-3" "evo2 4T measured"
expect "$(cpu_pinning_measured_mask evo2-zen5-16c 8)" "0-7" "evo2 8T measured"
expect "$(cpu_pinning_measured_mask evo2-zen5-16c 16)" "0-15" "evo2 16T measured"
expect "$(cpu_pinning_observer_mask evo2-zen5-16c 1)" "1-15,17-31" "evo2 1T observer"
expect "$(cpu_pinning_observer_mask evo2-zen5-16c 4)" "4-15,20-31" "evo2 4T observer"
expect "$(cpu_pinning_observer_mask evo2-zen5-16c 8)" "8-15,24-31" "evo2 8T observer"
expect "$(cpu_pinning_observer_mask evo2-zen5-16c 16)" "" "evo2 16T observer"
expect "$(cpu_pinning_measured_mask amd-cpu 4)" "" "amd-cpu is unpinned"
expect "$(cpu_pinning_measured_mask mac-cpu 1)" "" "mac-cpu is unpinned"
status=0
cpu_pinning_measured_mask zen5-cpu 2 >/dev/null || status=$?
expect "$status" "2" "unknown zen5-cpu row"
status=0
cpu_pinning_measured_mask zen2-cpu 16 >/dev/null || status=$?
expect "$status" "2" "unknown zen2-cpu row"
status=0
cpu_pinning_measured_mask evo2-zen5-16c 2 >/dev/null || status=$?
expect "$status" "2" "unknown evo2-zen5-16c row"

# The mask set for a row is disjoint from its observer and never shares an SMT sibling.
disjoint() {
    uv run python - "$1" "$2" "$3" <<'PY'
import sys
def cpus(text):
    out = set()
    for part in filter(None, text.split(",")):
        lo, _, hi = part.partition("-")
        out.update(range(int(lo), int(hi or lo) + 1))
    return out
measured, observer, offset = cpus(sys.argv[1]), cpus(sys.argv[2]), int(sys.argv[3])
siblings = {c + offset if c < offset else c - offset for c in measured}  # SMT2
assert not (measured & observer), "measured and observer overlap"
assert not (siblings & observer), "observer sits on an SMT sibling of a measured core"
PY
}
for threads in 1 4 8; do
    disjoint "$(cpu_pinning_measured_mask zen5-cpu "$threads")" "$(cpu_pinning_observer_mask zen5-cpu "$threads")" 12 \
        || fail "$threads-thread masks overlap"
done
for threads in 1 4 8 64; do
    disjoint "$(cpu_pinning_measured_mask zen2-cpu "$threads")" "$(cpu_pinning_observer_mask zen2-cpu "$threads")" 64 \
        || fail "zen2 $threads-thread masks overlap"
done
for threads in 1 4 8 16; do
    disjoint "$(cpu_pinning_measured_mask evo2-zen5-16c "$threads")" "$(cpu_pinning_observer_mask evo2-zen5-16c "$threads")" 16 \
        || fail "evo2 $threads-thread masks overlap"
done

if command -v taskset >/dev/null 2>&1 && [[ "$(nproc --all)" -ge 12 ]]; then
    (
        export BENCHMARK_TARGET_PROFILE=zen5-cpu
        source "$ROOT_DIR/scripts/thread_env.sh"
        for threads in 1 4 8; do
            configure_cpu_thread_env "$threads"
            want="$(cpu_pinning_measured_mask zen5-cpu "$threads")"
            got="$(taskset -pc $$ | sed 's/.*: //')"
            expect "$got" "$want" "$threads-thread shell affinity"
            expect "$BENCHMARK_MEASURED_CPUS" "$want" "$threads-thread recorded mask"
            expect "$RAYON_NUM_THREADS" "$threads" "$threads-thread budget"
        done
        if configure_cpu_thread_env 2 2>/dev/null; then fail "2 threads must be refused on zen5-cpu"; fi
    )
    (
        export BENCHMARK_TARGET_PROFILE=amd-cpu
        source "$ROOT_DIR/scripts/thread_env.sh"
        before="$(taskset -pc $$ | sed 's/.*: //')"
        configure_cpu_thread_env 4
        expect "$(taskset -pc $$ | sed 's/.*: //')" "$before" "amd-cpu affinity must not change"
        expect "${BENCHMARK_MEASURED_CPUS:-}" "" "amd-cpu records no pinning"
    )
    (
        export BENCHMARK_TARGET_PROFILE=evo2-zen5-16c
        export PINNED_PLACEMENT=allocated
        unset SLURM_JOB_ID
        source "$ROOT_DIR/scripts/thread_env.sh"
        status=0
        configure_cpu_thread_env 4 2>/dev/null || status=$?
        expect "$status" "2" "PINNED_PLACEMENT=allocated refused outside Slurm"

        export SLURM_JOB_ID=999
        # The whole-node assert compares the allocation width with the node's CPU
        # count; this test process's own Cpus_allowed_list is the "allocation".
        own_allowed="$(awk -F':[\t ]*' '/^Cpus_allowed_list:/ {print $2}' /proc/self/status)"
        export BENCHMARK_ALLOCATED_MIN_CPUS="$(_cpu_pinning_cpu_count "$own_allowed")"
        before="$(taskset -pc $$ | sed 's/.*: //')"
        configure_cpu_thread_env 4
        expect "$(taskset -pc $$ | sed 's/.*: //')" "$before" "allocated placement does not call taskset"
        expect "$BENCHMARK_CPU_PINNING" "slurm" "allocated pinning kind"
        expect "$BENCHMARK_CPU_PLACEMENT" "allocated" "allocated placement label"
        expect "$BENCHMARK_OBSERVER_CPUS" "" "allocated observer is empty"
        # Observed, not declared: the recorded mask is this process's own
        # Cpus_allowed_list, never the row's declared mask.
        expect "${BENCHMARK_MEASURED_CPUS:-}" "$own_allowed" "allocated placement records the observed Cpus_allowed_list"
        expect "${BENCHMARK_REQUESTED_MEASURED_CPUS:-}" "$(cpu_pinning_measured_mask evo2-zen5-16c 4)" "allocated placement records the 4T row mask as requested"
    )
fi

# Allocated placement without the idle gate around it: a narrow allocation is
# refused (only a whole-node allocation may be recorded as `allocated`), and an
# unknown PINNED_PLACEMENT is an error rather than a silent fallback.
status_fixture_dir="$(mktemp -d)"
trap 'rm -rf "$status_fixture_dir"' EXIT
printf 'Name:\tbash\nCpus_allowed_list:\t0-7\n' > "$status_fixture_dir/whole_node"
printf 'Name:\tbash\nCpus_allowed_list:\t0-3\n' > "$status_fixture_dir/narrow"
allocated_fixture() {
    # allocated_fixture <proc-status> <min-cpus> <placement> <threads>
    (
        export BENCHMARK_TARGET_PROFILE=evo2-zen5-16c
        export PINNED_PLACEMENT="$3"
        export SLURM_JOB_ID=999
        export BENCHMARK_PROC_STATUS="$1"
        export BENCHMARK_ALLOCATED_MIN_CPUS="$2"
        unset BENCHMARK_MEASURED_CPUS BENCHMARK_REQUESTED_MEASURED_CPUS BENCHMARK_OBSERVER_CPUS
        source "$ROOT_DIR/scripts/thread_env.sh"
        configure_cpu_thread_env "$4"
    )
}
status=0
allocated_fixture "$status_fixture_dir/whole_node" 8 allocated 4 2>/dev/null || status=$?
expect "$status" "0" "whole-node allocation accepted"
status=0
allocated_fixture "$status_fixture_dir/narrow" 8 allocated 4 2>/dev/null || status=$?
expect "$status" "2" "narrow allocation refused without --exclusive"
status=0
allocated_fixture "$status_fixture_dir/whole_node" not-a-number allocated 4 2>/dev/null || status=$?
expect "$status" "2" "undeterminable node width refused"
status=0
allocated_fixture "$status_fixture_dir/whole_node" 8 bogus 4 2>/dev/null || status=$?
expect "$status" "2" "unknown PINNED_PLACEMENT refused"

# Online-CPU detection: SMT-off whole node (0-15) passes, narrow (0-7) fails,
# and SMT-on (0-31) still refuses 0-15.
mkdir -p "$status_fixture_dir/sysfs16" "$status_fixture_dir/sysfs32"
printf '0-15\n' > "$status_fixture_dir/sysfs16/online"
printf '0-31\n' > "$status_fixture_dir/sysfs32/online"
printf 'Name:\tbash\nCpus_allowed_list:\t0-15\n' > "$status_fixture_dir/alloc16"
printf 'Name:\tbash\nCpus_allowed_list:\t0-7\n' > "$status_fixture_dir/alloc8"
status=0
(
    export BENCHMARK_TARGET_PROFILE=evo2-zen5-16c PINNED_PLACEMENT=allocated SLURM_JOB_ID=999
    export BENCHMARK_PROC_STATUS="$status_fixture_dir/alloc16" BENCHMARK_SYSFS_CPU="$status_fixture_dir/sysfs16"
    unset BENCHMARK_ALLOCATED_MIN_CPUS
    source "$ROOT_DIR/scripts/thread_env.sh"
    configure_cpu_thread_env 4
) 2>/dev/null || status=$?
expect "$status" "0" "SMT-off whole-node 0-15 accepted"
status=0
(
    export BENCHMARK_TARGET_PROFILE=evo2-zen5-16c PINNED_PLACEMENT=allocated SLURM_JOB_ID=999
    export BENCHMARK_PROC_STATUS="$status_fixture_dir/alloc8" BENCHMARK_SYSFS_CPU="$status_fixture_dir/sysfs16"
    unset BENCHMARK_ALLOCATED_MIN_CPUS
    source "$ROOT_DIR/scripts/thread_env.sh"
    configure_cpu_thread_env 4
) 2>/dev/null || status=$?
expect "$status" "2" "narrow 0-7 refused on 16-online-CPU node"
status=0
(
    export BENCHMARK_TARGET_PROFILE=evo2-zen5-16c PINNED_PLACEMENT=allocated SLURM_JOB_ID=999
    export BENCHMARK_PROC_STATUS="$status_fixture_dir/alloc16" BENCHMARK_SYSFS_CPU="$status_fixture_dir/sysfs32"
    unset BENCHMARK_ALLOCATED_MIN_CPUS
    source "$ROOT_DIR/scripts/thread_env.sh"
    configure_cpu_thread_env 4
) 2>/dev/null || status=$?
expect "$status" "2" "half-node 0-15 refused on 32-online-CPU node"

# Run metadata records what the measured process actually had.
OUT="$(cd "$ROOT_DIR/scripts" && BENCHMARK_CPU_PINNING=taskset BENCHMARK_MEASURED_CPUS=4-11 \
    BENCHMARK_OBSERVER_CPUS=0-3,12-15 RAYON_NUM_THREADS=8 \
    uv run python -c 'import collect_run_metadata as c, json; print(json.dumps(c.collect_affinity()))')"
uv run python - "$OUT" <<'PY'
import json, sys
a = json.loads(sys.argv[1])
assert a["pinning"] == "taskset" and a["requested_measured_cpus"] == "4-11", a
assert a["observer_cpus"] == "0-3,12-15" and a["thread_budget"] == "8", a
for key in ("measured_cpus", "l3_domains", "cpu_boost", "scaling_governor"):
    assert key in a, key
PY
OUT_ALLOC="$(cd "$ROOT_DIR/scripts" && BENCHMARK_CPU_PINNING=slurm BENCHMARK_CPU_PLACEMENT=allocated \
    BENCHMARK_MEASURED_CPUS=0-31 BENCHMARK_REQUESTED_MEASURED_CPUS=0-7 BENCHMARK_OBSERVER_CPUS="" RAYON_NUM_THREADS=8 \
    uv run python -c 'import collect_run_metadata as c, json; print(json.dumps(c.collect_affinity()))')"
uv run python - "$OUT_ALLOC" <<'PY'
import json, sys
a = json.loads(sys.argv[1])
assert a["pinning"] == "slurm" and a["placement"] == "allocated", a
# The pinning row is what the record asks for; the allocation is what it saw.
assert a["requested_measured_cpus"] == "0-7" and a["thread_budget"] == "8", a
PY
echo "PASS: CPU pinning tables, per-row taskset, and affinity metadata"
