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
# Rows: n30m14_b10_c64 (1 and 16 threads, 1 warmup + 3 runs), n30m14_b100_c64
# (16 threads, 1 warmup + 1 run, ~7 min). The 1000-bitstring row and the two
# gather-free rows are DECLARED in the suite (`status: declared`) and are not
# collected: 1000 bitstrings is hours per run at the ported v0 executor's rate
# (tenferro-rs#2850) and the gather-free v1 path has no public selector at the
# tenferro-rs pin. The suite file, not this script, says which rows run:
# `suite_cases` below reads the recorded rows out of
# benchmarks/cpu/sampled_einsum.yaml for the requested thread count.
#
# Usage: ./scripts/run_sampled_einsum.sh [NUM_THREADS...]
#   e.g. ./scripts/run_sampled_einsum.sh 1 16
#        ./scripts/run_sampled_einsum.sh 16
#
# Set BENCHMARK_SAMPLED_EINSUM_CASE=<case_id> to restrict the run to one
# recorded row (one Slurm cell on evo2 collects one row).
#
# A thread count the suite does not declare a recorded row at records nothing:
# `8` alone therefore exits 1 (no row at all, the same as any run that produced
# no record), while `1 8` records the t1 rows, warns that 8 has nothing to run
# and finishes. The declaration, not the command line, decides (see
# docs/sampled-einsum-suite.md, "Thread counts the suite does not declare").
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
    mac-cpu|amd-cpu|evo2-zen5-16c)
        export BENCHMARK_TARGET_PROFILE
        ;;
    *)
        echo "ERROR: BENCHMARK_TARGET_PROFILE must be mac-cpu, amd-cpu, or evo2-zen5-16c for cpu/sampled_einsum." >&2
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

# The suite is the source of truth for what runs: one `<case_id>\t<params json>`
# line per problem that is `recorded` (not `declared`) at this thread count, and
# one `skipped: ...` line on stderr for every declared row, so a declaration
# that is not collected is visible in the run log instead of silently absent.
# The case lines are written by the Python below into a temporary file that this
# function then reads: the caller iterates them with `while read`, so nothing
# else may reach its stdout — `uv run` prints its own setup lines on a first run
# in a fresh checkout, and those are not case lines. (The inline Python near the
# top of this script needs only the standard library and so calls python3
# directly; this one needs PyYAML from the uv venv.)
suite_cases() (
    # Command substitution `$(...)` strips `errexit` unless `inherit_errexit`
    # is set, so re-enable `set -euo pipefail` inside this subshell; mktemp,
    # Python, or cat failures then exit non-zero and still trigger the EXIT
    # trap to remove the temp file.
    set -euo pipefail
    local threads="$1"
    local cases=""
    trap '[[ -z "$cases" ]] || rm -f -- "$cases"' EXIT
    cases="$(mktemp "${TMPDIR:-/tmp}/sampled_einsum_cases.XXXXXX")"
    "${PYTHON[@]}" - "$SUITE_FILE" "$threads" "$cases" <<'PY'
import json
import os
import sys

import yaml

path, threads, cases_path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
wanted = {c for c in os.environ.get("BENCHMARK_SAMPLED_EINSUM_CASE", "").split(",") if c}
with open(path) as fh:
    suite = yaml.safe_load(fh)
with open(cases_path, "w") as cases:
    defaults = suite.get("defaults") or {}
    declared_thread_counts = set()
    emitted = 0
    for problem in suite.get("problems") or []:
        if wanted and problem["id"] not in wanted:
            continue
        block = problem.get("sampled_einsum") or {}
        status = block.get("status", "recorded")
        if status != "recorded":
            reason = " ".join(str(block.get("not_run_reason", "")).split())
            print(f"skipped: {problem['id']} ({status}): {reason}", file=sys.stderr)
            continue
        declared_threads = block.get("threads")
        declared_thread_counts.update(declared_threads or ())
        if declared_threads and threads not in declared_threads:
            continue
        run = problem.get("run") or defaults.get("run") or {}
        circuit = block.get("circuit") or {}
        params = {
            "fixture": block.get("fixture"),
            "bitstrings": block["samples"],
            "dtype": block.get("storage_dtype", "c64"),
            "execution": block.get("execution", "gather"),
            "qubits": circuit.get("qubits"),
            "cycles": circuit.get("cycles"),
            "threads": threads,
            "warmups": run.get("warmups", 1),
            "runs": run.get("runs", 1),
        }
        print(f"{problem['id']}\t{json.dumps(params, sort_keys=True)}", file=cases)
        emitted += 1
    if emitted == 0:
        # Deliberate, and the reason the caller then has nothing to do at this
        # width: the declaration decides, so an undeclared thread count records
        # no row rather than running an unmeasured one
        # (docs/sampled-einsum-suite.md, "Thread counts the suite does not declare").
        counts = " ".join(str(count) for count in sorted(declared_thread_counts)) or "none"
        print(
            f"declared: no recorded row in {path} declares {threads} threads "
            f"(recorded rows declare: {counts})",
            file=sys.stderr,
        )
PY
    cat "$cases"
)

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

    # n30m14_b10_c64 at every thread count it declares; n30m14_b100_c64 at 16
    # threads only (the suite declares it there and it is ~7 min).
    rows_before=${#INPUTS[@]}
    # Read the case list into a variable instead of `< <(...)` so a failure in
    # `suite_cases` (e.g. mktemp or Python) aborts with its real error instead
    # of being masked as "no recorded row is declared".
    suite_case_lines="$(suite_cases "$NUM_THREADS")"
    if [[ -n "$suite_case_lines" ]]; then
        while IFS=$'\t' read -r case_id params; do
            [[ -z "$case_id" ]] && continue
            OUT="$RUN_DIR/sampled_einsum_${case_id}_t${NUM_THREADS}_${TIMESTAMP}.json"
            echo "Running $case_id (threads=$NUM_THREADS)..."
            "$BINARY" --case "$case_id" --threads "$NUM_THREADS" --params "$params" >"$OUT"
            INPUTS+=("$OUT")
        done <<< "$suite_case_lines"
    fi
    if [[ ${#INPUTS[@]} -eq $rows_before ]]; then
        echo "No recorded row is declared at $NUM_THREADS threads; nothing to run." >&2
    fi
done

if [[ ${#INPUTS[@]} -eq 0 ]]; then
    echo "ERROR: $SUITE_ID declares no recorded row at ${THREAD_COUNTS[*]} threads." >&2
    exit 1
fi

# ---------------------------------------------------------------------------
# cpu/sampled_einsum has no scripts/render_run.py renderer, so its page is
# formatted straight from the run directory and `regenerate_report_summaries.py
# --check` cannot re-derive it. On the maintained evo2-zen5-16c profile the page
# is therefore listed in benchmarks/unverified-pages.txt until a renderer exists.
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
