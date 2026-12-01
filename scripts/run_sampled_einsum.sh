#!/usr/bin/env bash
set -euo pipefail

# ---------------------------------------------------------------------------
# CPU sampled-einsum suite (cpu/sampled_einsum, tenferro-benchmark#551):
#   the 30-qubit, 14-cycle Sycamore circuit from Fanerst/sampled-einsum,
#   evaluated as one sampled einsum at a list of bitstrings. The fixture is the
#   exporter's own n30m14 export, vendored under
#   data/instances/sampled_einsum/n30m14/ with its SHA-256.
#
# Why a standalone suite: the workload is memory-bound (16 GiB of planned live
# temporaries) and one 10-bitstring run is ~40 s at 16 threads on the reference
# host, so it must not ride in run_all.sh's nightly budget. Opt in by running it
# explicitly; it is not wired into run_all.sh.
#
# Rows: n30m14_b10_c64 at every requested thread count (1 warmup + 3 runs) and
# n30m14_b100_c64 at 16 threads only (1 warmup + 1 run, ~7 min). 1000
# bitstrings, the upstream measurement point, is left out until
# tenferro-rs#2850 (the ported executor's ~48x gap) moves.
#
# Usage: ./scripts/run_sampled_einsum.sh [NUM_THREADS...]
#   e.g. ./scripts/run_sampled_einsum.sh 1 16
#        ./scripts/run_sampled_einsum.sh 16
#
# Each thread count runs as a fresh Rust process and the counts are looped over
# sequentially inside one run directory, per AGENTS.md timing discipline. One
# JSON per (case, thread count) plus the usual run metadata (run.yaml,
# run_t<N>.yaml) are written under
# data/results/<target_profile>/cpu/sampled_einsum/<timestamp>/; the formatter
# runs once at the end.
# ---------------------------------------------------------------------------

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
export BENCH_COMMAND_START_NS="$(python3 -c 'import time; print(time.monotonic_ns())')"

if [[ $# -gt 0 ]]; then
    THREAD_COUNTS=("$@")
else
    THREAD_COUNTS=(1 16)
fi

# shellcheck source=scripts/publish_run.sh
source "$SCRIPT_DIR/publish_run.sh"
# shellcheck source=scripts/host_os.sh
source "$SCRIPT_DIR/host_os.sh"

CARGO_FEATURES="native"

default_target_profile() {
    case "$(benchmark_host_os)" in
        Darwin) printf '%s\n' "mac-cpu" ;;
        *) printf '%s\n' "amd-cpu" ;;
    esac
}

BENCHMARK_TARGET_PROFILE="${BENCHMARK_TARGET_PROFILE:-$(default_target_profile)}"
case "$BENCHMARK_TARGET_PROFILE" in
    mac-cpu|amd-cpu)
        export BENCHMARK_TARGET_PROFILE
        ;;
    *)
        echo "ERROR: BENCHMARK_TARGET_PROFILE must be mac-cpu or amd-cpu for cpu/sampled_einsum." >&2
        exit 1
        ;;
esac

# shellcheck source=scripts/thread_env.sh
source "$SCRIPT_DIR/thread_env.sh"

if [[ "${SKIP_EXTERN_SETUP:-0}" != "1" ]]; then
    # shellcheck source=scripts/setup_extern_deps.sh
    source "$SCRIPT_DIR/setup_extern_deps.sh"
fi

RESULTS_ROOT="$PROJECT_DIR/data/results"
REPORTS_DIR="$PROJECT_DIR/result"
SUITE_ID="cpu/sampled_einsum"
SUITE_FILE="$PROJECT_DIR/benchmarks/cpu/sampled_einsum.yaml"
TIMESTAMP="${BENCHMARK_TIMESTAMP:-$(date +%Y%m%d_%H%M%S)}"
RUN_TIMESTAMP_RFC3339="$(python3 - <<'PY'
from datetime import datetime, timezone
print(datetime.now(timezone.utc).isoformat())
PY
)"

RUN_DIR="$RESULTS_ROOT/$BENCHMARK_TARGET_PROFILE/cpu/sampled_einsum/$TIMESTAMP"
RUN_YAML="$RUN_DIR/run.yaml"
LATEST_REPORT="$REPORTS_DIR/$BENCHMARK_TARGET_PROFILE/cpu/sampled_einsum.md"

mkdir -p "$RUN_DIR"

PYTHON=(python3)
if command -v uv >/dev/null 2>&1; then
    PYTHON=(uv run python)
fi

"${PYTHON[@]}" "$SCRIPT_DIR/validate_benchmark_suite.py" "$SUITE_FILE"

tenferro_dir="${TENFERRO_RS_DIR:-$PROJECT_DIR/extern/tenferro-rs}"
tenferro_commit=""
if [[ -d "$tenferro_dir/.git" ]] && command -v git >/dev/null 2>&1; then
    tenferro_commit="$(git -C "$tenferro_dir" rev-parse HEAD 2>/dev/null || true)"
fi

write_run_metadata() {
    local output="$1"
    local args=(
        --suite-id "$SUITE_ID"
        --target-profile "$BENCHMARK_TARGET_PROFILE"
        --suite-file "${SUITE_FILE#$PROJECT_DIR/}"
        --timestamp "$RUN_TIMESTAMP_RFC3339"
        --tenferro-dir "$tenferro_dir"
        --features "$CARGO_FEATURES"
        --output "$output"
    )
    [[ -n "$tenferro_commit" ]] && args+=(--tenferro-commit "$tenferro_commit")
    "${PYTHON[@]}" "$SCRIPT_DIR/collect_run_metadata.py" "${args[@]}"
}

write_run_metadata "$RUN_YAML"
"${PYTHON[@]}" "$SCRIPT_DIR/validate_benchmark_suite.py" --kind run "$RUN_YAML"

echo "============================================"
echo " CPU sampled-einsum benchmark suite"
echo "============================================"
echo "Suite:         $SUITE_ID"
echo "Target:        $BENCHMARK_TARGET_PROFILE"
echo "Thread counts: ${THREAD_COUNTS[*]}"
echo "Timestamp:     $TIMESTAMP"
echo "Run dir:       ${RUN_DIR#$PROJECT_DIR/}"
echo ""

echo "Building benchmark_cpu_sampled_einsum (features: $CARGO_FEATURES)..."
cargo build -j 16 --release --no-default-features --features "$CARGO_FEATURES" \
    --bin benchmark_cpu_sampled_einsum

BINARY="${CARGO_TARGET_DIR:-$PROJECT_DIR/target}/release/benchmark_cpu_sampled_einsum"
INPUTS=()

for NUM_THREADS in "${THREAD_COUNTS[@]}"; do
    echo ""
    echo "--- Thread count: $NUM_THREADS ---"

    configure_cpu_thread_env "$NUM_THREADS"
    print_cpu_thread_env

    RUN_T_YAML="$RUN_DIR/run_t${NUM_THREADS}.yaml"
    write_run_metadata "$RUN_T_YAML"
    "${PYTHON[@]}" "$SCRIPT_DIR/validate_benchmark_suite.py" --kind run "$RUN_T_YAML"

    # n30m14_b10_c64 at every thread count; n30m14_b100_c64 only on the widest
    # declared width (the suite declares it at 16 threads and it is ~7 min).
    cases=("n30m14_b10_c64:10:1:3")
    if [[ "$NUM_THREADS" == "16" ]]; then
        cases+=("n30m14_b100_c64:100:1:1")
    fi
    for entry in "${cases[@]}"; do
        IFS=: read -r case_id samples warmups runs <<<"$entry"
        OUT="$RUN_DIR/sampled_einsum_${case_id}_t${NUM_THREADS}_${TIMESTAMP}.json"
        echo "Running $case_id (samples=$samples, threads=$NUM_THREADS, runs=$runs)..."
        "$BINARY" --case "$case_id" --threads "$NUM_THREADS" \
            --params "{\"bitstrings\":$samples,\"dtype\":\"c64\",\"threads\":$NUM_THREADS,\"warmups\":$warmups,\"runs\":$runs}" \
            >"$OUT"
        INPUTS+=("$OUT")
    done
done

# ---------------------------------------------------------------------------
# cpu/sampled_einsum has no scripts/render_run.py renderer, so its page is
# formatted straight from the run directory and `regenerate_report_summaries.py
# --check` cannot re-derive it; like cpu/elementwise it is a standalone
# diagnostic, not a maintained profile page.
# ---------------------------------------------------------------------------
finalize_benchmark_run "$PROJECT_DIR" "$RUN_DIR"
if benchmark_raw_only; then
    echo "BENCHMARK_RAW_ONLY=1: the run record ends here; no report or result/ page is written." >&2
else
    echo ""
    echo "Formatting cpu/sampled_einsum results as markdown..."
    mkdir -p "$(dirname "$LATEST_REPORT")"
    "${PYTHON[@]}" "$SCRIPT_DIR/format_sampled_einsum_results.py" \
        "${INPUTS[@]}" \
        --run-metadata "$RUN_YAML" \
        --output "$LATEST_REPORT"
fi

echo ""
echo "CPU sampled-einsum suite complete: $SUITE_ID"
echo "Run YAML:  ${RUN_YAML#$PROJECT_DIR/}"
for path in "${INPUTS[@]}"; do
    echo "JSON:      ${path#$PROJECT_DIR/}"
done
echo "Report:    ${LATEST_REPORT#$PROJECT_DIR/}"
