#!/usr/bin/env bash
# cpu/latency: fixed f32 [2,2] exp eager per-op overhead case
# (tenferro-benchmark#614), measured against the LibTorch C++ CPU reference arm
# of #548. Both backends alternate inside one job at threads 1 and 8, >=3
# repeats each, and the per-op value is the slope across N = 10 and N = 100.
#
# Usage: scripts/run_cpu_latency.sh [threads...]     (default: "1 8")
#
# Environment:
#   LIBTORCH_CPU_ZIP    official libtorch CPU zip
#                       (default $HOME/libtorch/libtorch-cxx11-abi-shared-with-deps-${LIBTORCH_VERSION}+cpu.zip)
#   LIBTORCH_VERSION    expected version for the default zip name (default 2.7.0)
#   TENFERRO_BENCHMARK_LIBTORCH_TORCH_DIR
#                       pre-extracted Torch CMake dir (takes precedence over the zip)
#   BENCHMARK_LATENCY_ROUNDS  alternating rounds per arm/backend (default 3, min 3)
#   BENCHMARK_TARGET_PROFILE  target profile (default amd-cpu; evo2 uses evo2-zen5-16c)
#   BENCHMARK_RAW_ONLY=1      stop after finalizing the run record
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"
source "$SCRIPT_DIR/thread_env.sh"
source "$SCRIPT_DIR/benchmark_host_idle.sh"
# shellcheck source=scripts/publish_run.sh
source "$SCRIPT_DIR/publish_run.sh"
export BENCHMARK_TARGET_PROFILE="${BENCHMARK_TARGET_PROFILE:-amd-cpu}"
PYTHON="$PROJECT_DIR/.venv/bin/python"
[[ -x "$PYTHON" ]] || PYTHON=python3
TIMESTAMP="${BENCHMARK_TIMESTAMP:-$(date -u +%Y%m%d_%H%M%S)}"
WORK_ROOT="${BENCH_WORK_ROOT:-$HOME/work}"
WORK_ROOT="${WORK_ROOT/#\~\//$HOME/}"
WORK_ROOT="${WORK_ROOT/#\$HOME\//$HOME/}"
RUN_DIR="$($PYTHON -c 'from pathlib import Path; from scripts.benchmark_layout import latency_record_dir; import sys; print(latency_record_dir(Path(sys.argv[1]), Path.cwd()))' \
    "${BENCH_RUN_DIR:-$WORK_ROOT/tenferro-latency/$BENCHMARK_TARGET_PROFILE/$TIMESTAMP}")"
if [[ $# -gt 0 ]]; then
    THREAD_COUNTS=("$@")
else
    THREAD_COUNTS=(1 8)
fi
LIBTORCH_VERSION="${LIBTORCH_VERSION:-2.7.0}"
TORCH_DIR="${TENFERRO_BENCHMARK_LIBTORCH_TORCH_DIR:-}"
EXPECTED_LIBTORCH_CPU_ZIP_SHA256="${LIBTORCH_CPU_ZIP_SHA256:-}"
LIBTORCH_CPU_ZIP_SHA256=""
if [[ -z "$TORCH_DIR" ]]; then
    LIBTORCH_CPU_ZIP="${LIBTORCH_CPU_ZIP:-$HOME/libtorch/libtorch-cxx11-abi-shared-with-deps-${LIBTORCH_VERSION}+cpu.zip}"
    local_extract="$PROJECT_DIR/build/libtorch-cpu"
    marker="$local_extract/.zip-identity"
    if [[ ! -f "$LIBTORCH_CPU_ZIP" ]]; then
        echo "ERROR: no LibTorch CPU distribution: set LIBTORCH_CPU_ZIP to the official zip or TENFERRO_BENCHMARK_LIBTORCH_TORCH_DIR to an extracted Torch CMake dir (looked for $LIBTORCH_CPU_ZIP)" >&2
        exit 2
    fi
    if command -v sha256sum >/dev/null 2>&1; then
        zip_identity="$(sha256sum "$LIBTORCH_CPU_ZIP" | cut -d' ' -f1)"
    else
        zip_identity="$("$PYTHON" - "$LIBTORCH_CPU_ZIP" <<'PY'
import hashlib, pathlib, sys
digest = hashlib.sha256()
with pathlib.Path(sys.argv[1]).open("rb") as handle:
    for chunk in iter(lambda: handle.read(1 << 20), b""):
        digest.update(chunk)
print(digest.hexdigest())
PY
)"
    fi
    if [[ -n "$EXPECTED_LIBTORCH_CPU_ZIP_SHA256" && "$EXPECTED_LIBTORCH_CPU_ZIP_SHA256" != "$zip_identity" ]]; then
        echo "ERROR: LIBTORCH_CPU_ZIP_SHA256=$EXPECTED_LIBTORCH_CPU_ZIP_SHA256 does not match sha256($LIBTORCH_CPU_ZIP)=$zip_identity" >&2
        exit 2
    fi
    LIBTORCH_CPU_ZIP_SHA256="$zip_identity"
    if [[ ! -d "$local_extract/libtorch/share/cmake/Torch" || ! -f "$marker" || "$(cat "$marker")" != "$zip_identity" ]]; then
        command -v unzip >/dev/null 2>&1 || { echo "ERROR: unzip is required to extract $LIBTORCH_CPU_ZIP" >&2; exit 2; }
        rm -rf "$local_extract"
        mkdir -p "$local_extract"
        unzip -q -o "$LIBTORCH_CPU_ZIP" -d "$local_extract"
        printf '%s\n' "$zip_identity" > "$marker"
    fi
    TORCH_DIR="$local_extract/libtorch/share/cmake/Torch"
else
    # Pre-extracted TORCH_DIR: drop archive claims unless tied to this extraction.
    LIBTORCH_CPU_ZIP=""
    LIBTORCH_CPU_ZIP_SHA256=""
fi
export LIBTORCH_CPU_ZIP LIBTORCH_VERSION LIBTORCH_CPU_ZIP_SHA256
export TENFERRO_BENCHMARK_LIBTORCH_TORCH_DIR="$TORCH_DIR"
start_ns="$($PYTHON -c 'import time; print(time.monotonic_ns())')"
export BENCH_COMMAND_START_NS="$start_ns"
export BENCHMARK_COMMIT="${BENCHMARK_COMMIT:-$(git rev-parse HEAD)}"
if [[ "${SKIP_EXTERN_SETUP:-0}" != 1 ]]; then
    source "$SCRIPT_DIR/setup_extern_deps.sh"
fi
"$PYTHON" scripts/generate_cpu_latency_cases.py --check
"$PYTHON" scripts/validate_benchmark_suite.py benchmarks/cpu/latency.yaml
"$PYTHON" -c 'from scripts.benchmark_layout import safe_target_profile; import sys; safe_target_profile(sys.argv[1])' "$BENCHMARK_TARGET_PROFILE"
mkdir -p "$RUN_DIR"
"$PYTHON" "$SCRIPT_DIR/collect_cpu_info.py" --markdown > "$RUN_DIR/cpu_info.md"
export BENCH_COMMAND="${BENCH_COMMAND:-$(for v in BENCHMARK_TARGET_PROFILE BENCHMARK_LATENCY_ROUNDS LIBTORCH_VERSION LIBTORCH_CPU_ZIP; do if [[ -n "${!v:-}" ]]; then printf '%s=%q ' "$v" "${!v}"; fi; done)$(printf '%q ' "$0" "$@")}"
COLLECTION_JSON="$($PYTHON - "${THREAD_COUNTS[@]}" <<'PY'
import json, os, sys
threads = [int(value) for value in sys.argv[1:]]
zip_path = os.environ.get("LIBTORCH_CPU_ZIP") or None
zip_sha256 = os.environ.get("LIBTORCH_CPU_ZIP_SHA256") or None
version = os.environ.get("LIBTORCH_VERSION") or None
collection = {
    "libtorch": {
        "zip": zip_path,
        "zip_name": os.path.basename(zip_path) if zip_path else None,
        "zip_sha256": zip_sha256,
        "version": version,
        "build": "cpu",
        "torch_dir": os.environ.get("TENFERRO_BENCHMARK_LIBTORCH_TORCH_DIR"),
        "at_set_num_threads": threads,
    },
    "threads": threads,
    "tenferro_thread_budget": threads,
    "rounds": int(os.environ.get("BENCHMARK_LATENCY_ROUNDS", "3")),
    "timing_scope": "steady_state_host_api",
    "setup_policy": "inputs (including fresh tracked leaves), engines, thread pools and eager runtimes outside the timer; graph setup untimed only for the backward-only diagnostic; outputs retained until after the clock",
    "libtorch_reference_arm": "tenferro-benchmark#548",
    "case_issue": "tenferro-benchmark#614",
    "tenferro_issues": ["#2775", "#2874", "#3082"],
    "benchmark_commit": os.environ.get("BENCHMARK_COMMIT") or None,
}
if os.environ.get("BENCHMARK_TARGET_PROFILE") == "evo2-zen5-16c":
    scaling_min = set()
    for cpu in sorted(os.sched_getaffinity(0)):
        path = f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_min_freq"
        try:
            with open(path) as handle:
                scaling_min.add(int(handle.read().strip()))
        except OSError as error:
            raise SystemExit(f"ERROR: cannot read {path}: {error}")
    if len(scaling_min) != 1:
        raise SystemExit(
            f"ERROR: inconsistent scaling_min_freq across allocated CPUs: {sorted(scaling_min)}"
        )
    # evo2 measurement policy: active readings below 95% of the 3 GHz cap fail.
    collection["offline_frequency_check"] = {
        "threshold_khz": 2850000,
        "scaling_min_khz": scaling_min.pop(),
    }
print(json.dumps(collection, sort_keys=True))
PY
)"
for threads in "${THREAD_COUNTS[@]}"; do
    configure_cpu_thread_env "$threads"
    "$PYTHON" "$SCRIPT_DIR/collect_run_metadata.py" \
        --suite-id cpu/latency --target-profile "$BENCHMARK_TARGET_PROFILE" \
        --suite-file benchmarks/cpu/latency.yaml \
        --timestamp "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
        --tenferro-dir "$PROJECT_DIR/extern/tenferro-rs" --features native \
        --command "$BENCH_COMMAND" --collection-json "$COLLECTION_JSON" \
        --output "$RUN_DIR/run_t${threads}.yaml"
done
cp "$RUN_DIR/run_t${THREAD_COUNTS[0]}.yaml" "$RUN_DIR/run.yaml"
# Build everything before the idle gate and before timing (AGENTS.md).
CMAKE_BIN="$(command -v cmake || true)"
if [[ -z "$CMAKE_BIN" && -x "$PROJECT_DIR/.venv/bin/cmake" ]]; then
    CMAKE_BIN="$PROJECT_DIR/.venv/bin/cmake"
fi
if [[ -z "$CMAKE_BIN" ]]; then
    echo "ERROR: cmake is required for the LibTorch C++ reference arm" >&2
    exit 2
fi
PATH="$HOME/.cargo/bin:$PATH" cargo build --locked --offline --release \
    --no-default-features --features native --bin perf_issue_case
RUST_BINARY="${CARGO_TARGET_DIR:-$PROJECT_DIR/target}/release/perf_issue_case"
CPP_BUILD_DIR="$PROJECT_DIR/target/libtorch-reference"
"$CMAKE_BIN" -S cpp -B "$CPP_BUILD_DIR" \
    -DBUILD_LIBTORCH_REFERENCE_BENCHMARK=ON -DCMAKE_BUILD_TYPE=Release \
    -DTorch_DIR="$TORCH_DIR"
"$CMAKE_BIN" --build "$CPP_BUILD_DIR" --target benchmark_libtorch_reference
CPP_BINARY="$CPP_BUILD_DIR/benchmark_libtorch_reference"
assert_benchmark_host_idle
THREADS_ARG="$(IFS=,; echo "${THREAD_COUNTS[*]}")"
failed=0
"$PYTHON" "$SCRIPT_DIR/benchmark_libtorch_reference.py" \
    --suite cpu/latency --threads "$THREADS_ARG" \
    --rounds "${BENCHMARK_LATENCY_ROUNDS:-3}" \
    --warmups 5 --samples 9 --target-ms 10 \
    --torch-dir "$TORCH_DIR" --skip-build \
    --rust-binary "$RUST_BINARY" --cpp-binary "$CPP_BINARY" \
    --output-dir "$RUN_DIR" --require-libtorch || failed=1
finalize_benchmark_run "$PROJECT_DIR" "$RUN_DIR"
publish_cpu_runs "$PROJECT_DIR" "$RUN_DIR"
exit "$failed"
