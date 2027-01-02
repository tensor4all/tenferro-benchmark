#!/usr/bin/env bash
# Confirm assert_benchmark_host_idle excludes its own process and ancestors by
# pid (never using BENCHMARK_ALLOW_BUSY_HOST), while still catching an
# unrelated competing process that matches the busy-process regex.
#
# Part 1 uses a stub `ps` so the result does not depend on other slots on the
# worker host; part 2 runs against the real `ps` and reports BUSY_SKIP when
# another slot's compiler/test is on the host.
#
# Usage: bash rehearsal/gate_exclusion_check.sh
set -euo pipefail
D="$(cd "$(dirname "$0")/.." && pwd)"
IDLE_SH="$D/harness/scripts/benchmark_host_idle.sh"
SELF="$D/rehearsal/gate_exclusion_check.sh"

if [[ "${1:-}" == "gate" ]]; then
    # shellcheck source=/dev/null
    source "$IDLE_SH"
    unset BENCHMARK_MEASURED_CPUS BENCHMARK_ALLOW_BUSY_HOST
    if ! assert_benchmark_host_idle; then
        echo "GATE_FAIL"
        exit 1
    fi
    echo "GATE_PASS"
    exit 0
fi

unset BENCHMARK_ALLOW_BUSY_HOST

STUB="$D/rehearsal/gate_stub_bin"
mkdir -p "$STUB"
cat >"$STUB/ps" <<'EOF'
#!/usr/bin/env bash
cat "$GATE_FAKE_PS"
EOF
chmod +x "$STUB/ps"
PIDFILE="$D/rehearsal/.gate_ancestor.pid"
FAKE="$D/rehearsal/.gate_fake_ps.txt"
trap 'rm -f "$PIDFILE" "$FAKE"' EXIT

run_with_ancestor() {   # <fake-extra-line-file>
    GATE_FAKE_PS="$FAKE" PATH="$STUB:$PATH" \
        python3 -c 'import os,subprocess,sys
open(sys.argv[2], "w").write(str(os.getpid()))
subprocess.run(["bash", sys.argv[1], "gate"], check=True)' \
        "$SELF" "$PIDFILE" "$D/rehearsal/benchmark_ancestor_dummy.py"
}

{
    echo "--- 1a) stub ps: ancestor matching the busy regex is excluded"
    : >"$FAKE"
    # Fill in the ancestor line after python writes its pid: pre-create a
    # placeholder and let the stub ps print the real ancestor pid + argv.
    cat >"$STUB/ps" <<'EOF'
#!/usr/bin/env bash
printf '%s python3 -c benchmark_ancestor_dummy.py\n' "$(cat "$GATE_ANCESTOR_PIDFILE")"
cat "$GATE_FAKE_PS"
EOF
    chmod +x "$STUB/ps"
    export GATE_ANCESTOR_PIDFILE="$PIDFILE"
    run_with_ancestor

    echo "--- 1b) stub ps: unrelated competing process is caught"
    printf '%s cargo test --release --manifest-path /x/Cargo.toml\n' 999999 >"$FAKE"
    if run_with_ancestor >/dev/null 2>&1; then
        echo "FAIL: idle gate missed an unrelated competing process" >&2
        exit 1
    fi
    echo "PASS: unrelated competing process caught"

    echo "--- 2) real ps: ancestor chain is excluded (unless host is busy)"
    if ps -axo pid=,command= 2>/dev/null | grep -E \
        '[r]ustc |[c]lippy-driver |cargo-clippy |cargo-nextest nextest|cargo (nextest|test|bench|clippy)( |$)|premerge_gate\.sh|metamorphic_equivalence\.sh|target/(release|debug)/benchmark_|python[^ ]* .*benchmark_.*\.py' \
        | grep -v ' grep -E ' | grep -q .; then
        echo "BUSY_SKIP: another slot's compiler/test is running on $(hostname)"
        ps -axo pid=,command= | grep -E \
            '[r]ustc |[c]lippy-driver |cargo-clippy |cargo-nextest nextest|cargo (nextest|test|bench|clippy)( |$)|premerge_gate\.sh|metamorphic_equivalence\.sh|target/(release|debug)/benchmark_|python[^ ]* .*benchmark_.*\.py' \
            | grep -v ' grep -E ' | head -5 | cut -c1-200
    else
        rm -f "$FAKE"
        python3 -c 'import os,subprocess,sys
open(sys.argv[2], "w").write(str(os.getpid()))
subprocess.run(["bash", sys.argv[1], "gate"], check=True)' \
            "$SELF" "$PIDFILE" "$D/rehearsal/benchmark_ancestor_dummy.py"
    fi
    rm -rf "$STUB"
    echo "GATE_EXCLUSION_CHECK_OK"
} >"$D/rehearsal/gate_exclusion_check.log" 2>&1
cat "$D/rehearsal/gate_exclusion_check.log"
