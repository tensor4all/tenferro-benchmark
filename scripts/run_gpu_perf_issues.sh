#!/usr/bin/env bash
# gpu/perf_issues: CUDA workloads of open and resolved tenferro-rs performance issues
# (#2009 transfers, #1887 alloc_zero_output, #1885 small blocks / batched
# factorizations / live buffers / first-call layouts, #2078 raw-session entry,
# #2079 decode-sized eager ops, #2080 embedding gather, #2081 freed device
# memory, #2082 constant reshape, #2083 per-session cuBLAS handle, #1924
# vendor churn, #1839/#1849 SVD driver, #1846/#1852/#1923 batched eigh driver,
# #1898 Hadamard through dot_general, #1873/#1805 contraction-plan churn,
# #1949 owned vs borrowed dot_general destination), each with its reference
# arm (see scripts/generate_perf_issue_cases.py). A standalone entry point,
# like run_gpu_permutation.sh; run it sequentially, never next to another GPU
# benchmark. Coverage BENCH_COVERAGE=quick|full (versioned manifest
# benchmarks/gpu/manifests/perf_issues.yaml; full adds the first-call
# diagnostic), effort BENCH_EFFORT=scan|standard, optional
# BENCH_INSTANCE=id[,id...], PERF_ISSUES_CORRECTNESS_ONLY=1 for an
# execute-and-validate pass without timing.
#
# Usage: BENCHMARK_TARGET_PROFILE=nvidia-gpu ./scripts/run_gpu_perf_issues.sh
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"

# GPU measurement validity: a boundary-snapshot idle check. Every other process
# on the device would distort the numbers, so the list is recorded at the start,
# at measurement time and at the end, and either recorded snapshot being
# non-empty fails the run unless BENCHMARK_ALLOW_BUSY_GPU=1 marks it explicitly
# diagnostic. A process that starts and finishes between snapshots is not
# observable here.
DEVICE_ORDINAL="${GPU_BENCH_DEVICE:-0}"
PHYSICAL_DEVICE_ORDINAL="$DEVICE_ORDINAL"
if command -v nvidia-smi >/dev/null 2>&1; then
    CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$PHYSICAL_DEVICE_ORDINAL" --query-gpu=uuid --format=csv,noheader)"
    [[ "$CUDA_VISIBLE_DEVICES" == GPU-* && "$CUDA_VISIBLE_DEVICES" != *$'\n'* ]] || exit 1
    export CUDA_VISIBLE_DEVICES GPU_BENCH_PHYSICAL_DEVICE="$PHYSICAL_DEVICE_ORDINAL"
    DEVICE_ORDINAL=0
fi
gpu_compute_apps() {
    nvidia-smi -i "$PHYSICAL_DEVICE_ORDINAL" \
        --query-compute-apps=pid,process_name,used_memory --format=csv,noheader \
        2>/dev/null | tr -d ' \r' || true
}
# Filled by require_idle_gpu with the snapshot it judged, so the recorded list
# and the enforced list are the same reading.
REQUIRE_IDLE_SNAPSHOT=""
require_idle_gpu() {
    local phase="$1"
    command -v nvidia-smi >/dev/null 2>&1 || return 0
    echo "CUDA compute processes on physical device $PHYSICAL_DEVICE_ORDINAL $phase:"
    nvidia-smi -i "$PHYSICAL_DEVICE_ORDINAL" --query-compute-apps=pid,process_name,used_memory --format=csv
    REQUIRE_IDLE_SNAPSHOT="$(gpu_compute_apps)"
    if [[ -n "$REQUIRE_IDLE_SNAPSHOT" ]]; then
        if [[ "${BENCHMARK_ALLOW_BUSY_GPU:-0}" != "1" ]]; then
            echo "ERROR: another process is using the CUDA device $phase; stop it or set BENCHMARK_ALLOW_BUSY_GPU=1 for a diagnostic run." >&2
            exit 1
        fi
        echo "WARNING: BENCHMARK_ALLOW_BUSY_GPU=1; measuring with a busy device." >&2
    fi
}
require_idle_gpu "before the run"
export BENCHMARK_TARGET_PROFILE="${BENCHMARK_TARGET_PROFILE:-nvidia-gpu}"
export GPU_BENCH_CLOCK_RAMP_MS="${GPU_BENCH_CLOCK_RAMP_MS:-300}"
if [[ "$BENCHMARK_TARGET_PROFILE" != nvidia-gpu ]]; then
    echo "ERROR: gpu/perf_issues requires BENCHMARK_TARGET_PROFILE=nvidia-gpu." >&2
    exit 1
fi
# This suite carries explicit setup/lifecycle diagnostics (raw-session entry,
# vendor-handle lifetime, issue workflows), so run.yaml declares them.
export BENCH_INCLUDE_SETUP_DIAGNOSTICS="${BENCH_INCLUDE_SETUP_DIAGNOSTICS:-1}"
PYTHON="${UV_PROJECT_ENVIRONMENT:-$PROJECT_DIR/.venv}/bin/python"
[[ -x "$PYTHON" ]] || PYTHON=python3
"$PYTHON" "$SCRIPT_DIR/generate_perf_issue_cases.py" --check
"$PYTHON" "$SCRIPT_DIR/validate_benchmark_suite.py" benchmarks/gpu/perf_issues.yaml
# Local collection rebuilds. RunPod verifies a fresh hosted build against both
# source commits and its digest, matching run_gpu_suite.sh.
BINARY="${CARGO_TARGET_DIR:-$PROJECT_DIR/target}/release/benchmark_gpu_perf_issues"
if [[ "${GPU_BENCH_PREBUILT_RUST:-0}" == 1 ]]; then
    "$PYTHON" "$SCRIPT_DIR/ci/gpu_artifact.py" "$BINARY"
else
    if [[ -e extern/tenferro-rs/.git && "$(git -C extern/tenferro-rs branch --show-current)" == main ]]; then
        git -C extern/tenferro-rs -c 'url.https://github.com/.insteadOf=git@github.com:' pull --ff-only
    fi
    CUBECL_DEBUG_LOG=0 CUDA_PATH="${CUDA_HOME:-/usr/local/cuda}" \
        cargo build --release --features cuda --bin benchmark_gpu_perf_issues
fi
TIMESTAMP="${BENCHMARK_TIMESTAMP:-$(date -u +%Y%m%d_%H%M%S)}"
RUN_DIR="$PROJECT_DIR/data/results/$BENCHMARK_TARGET_PROFILE/gpu/perf_issues/$TIMESTAMP"
mkdir -p "$RUN_DIR"
# The build ran above, so re-check the device right before measuring; the
# snapshot it judged is the one recorded in run.yaml.
require_idle_gpu "at measurement time"
export BENCH_GPU_APPS_START="$REQUIRE_IDLE_SNAPSHOT"
"$PYTHON" "$SCRIPT_DIR/collect_gpu_info.py" --device-ordinal "$PHYSICAL_DEVICE_ORDINAL" --markdown > "$RUN_DIR/gpu_info.md" || true
export BENCHMARK_COMMIT="${BENCHMARK_COMMIT:-$(git rev-parse HEAD)}"
export BENCH_COMMAND="${BENCH_COMMAND:-$(for v in BENCHMARK_TARGET_PROFILE GPU_BENCH_DEVICE GPU_BENCH_CLOCK_RAMP_MS BENCH_COVERAGE BENCH_EFFORT BENCH_INSTANCE PERF_ISSUES_CORRECTNESS_ONLY BENCHMARK_ALLOW_BUSY_GPU; do if [[ -n "${!v:-}" ]]; then printf '%s=%q ' "$v" "${!v}"; fi; done)$(printf '%q ' "$0" "$@")}"
"$PYTHON" "$SCRIPT_DIR/collect_run_metadata.py" \
    --suite-id gpu/perf_issues --target-profile "$BENCHMARK_TARGET_PROFILE" \
    --suite-file benchmarks/gpu/perf_issues.yaml --timestamp "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    --tenferro-dir "$PROJECT_DIR/extern/tenferro-rs" --features cuda \
    --cuda-device-ordinal "$PHYSICAL_DEVICE_ORDINAL" --output "$RUN_DIR/run_t1.yaml"
"$PYTHON" - "$RUN_DIR/run_t1.yaml" <<'PY'
import json, os, sys, subprocess, yaml
from pathlib import Path
path = Path(sys.argv[1])
metadata = yaml.safe_load(path.read_text())
metadata['environment'].setdefault('env', {}).update({
    'BENCHMARK_COMMIT': os.environ['BENCHMARK_COMMIT'], 'BENCHMARK_BUILD_PROFILE': 'release',
    'RUSTC_VERSION': os.environ.get('BENCHMARK_RUSTC_VERSION') or subprocess.check_output(['rustc', '--version'], text=True).strip(),
    'GPU_BENCH_PREBUILT_RUST': os.environ.get('GPU_BENCH_PREBUILT_RUST', '0'),
    'BENCHMARK_EXECUTION_ENVIRONMENT': os.environ.get('BENCHMARK_EXECUTION_ENVIRONMENT'),
    'BENCH_INSTANCE': os.environ.get('BENCH_INSTANCE') or None,
    'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES'),
    'GPU_BENCH_PHYSICAL_DEVICE': os.environ.get('GPU_BENCH_PHYSICAL_DEVICE'),
    'BENCHMARK_ALLOW_BUSY_GPU': os.environ.get('BENCHMARK_ALLOW_BUSY_GPU') or None})
metadata['environment']['gpu_compute_apps_at_start'] = (
    os.environ.get('BENCH_GPU_APPS_START', '').strip().splitlines())
sys.path.insert(0, 'scripts')
import benchmark_perf_issues as suite
import layout_class
suite_document, _, manifest, coverage, expected, selected, raw = suite.plan('gpu')
source_cases = {row['id']: row for row in json.loads(Path(suite_document['problems']['source']).read_text())}
case_classes = {cid: source_cases[cid]['layout_class'] for cid in selected
                if source_cases.get(cid, {}).get('layout_class')}
pairing = layout_class.build_run_layout_pairing('gpu/perf_issues', case_classes=case_classes or None)
if pairing is not None:
    metadata['layout_pairing'] = pairing
metadata['collection'] = {
    'command': os.environ.get('BENCH_COMMAND', ''), 'coverage': coverage,
    'manifest_version': manifest['manifest_version'], 'selection_filter': raw,
    'expected_cases': len(expected), 'selected_cases': len(selected),
    'effort': os.environ.get('BENCH_EFFORT') or 'standard',
    'default_regime': (suite_document.get('defaults') or {}).get('regime') or 'throughput',
    'correctness_only': os.environ.get('PERF_ISSUES_CORRECTNESS_ONLY') == '1'}
path.write_text(yaml.safe_dump(metadata, sort_keys=False))
PY
cp "$RUN_DIR/run_t1.yaml" "$RUN_DIR/run.yaml"
EXTRA=()
if [[ "${PERF_ISSUES_CORRECTNESS_ONLY:-0}" == 1 ]]; then
    EXTRA+=(--correctness-only)
fi
failed=0
CUBECL_DEBUG_LOG=0 LD_LIBRARY_PATH="${CUDA_HOME:-/usr/local/cuda}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
    "$PYTHON" "$SCRIPT_DIR/benchmark_perf_issues.py" --suite gpu --device "$DEVICE_ORDINAL" \
    --binary "$BINARY" --threads 1 --output "$RUN_DIR/samples_t1.jsonl" "${EXTRA[@]+"${EXTRA[@]}"}" || failed=1
# Record the device state after the measurement and refuse to pass off a run
# that shared the device with another process. The recorded and the enforced
# list are the same reading, and the start snapshot is enforced too.
if command -v nvidia-smi >/dev/null 2>&1; then
    echo "CUDA compute processes on physical device $PHYSICAL_DEVICE_ORDINAL after the run:"
    nvidia-smi -i "$PHYSICAL_DEVICE_ORDINAL" --query-compute-apps=pid,process_name,used_memory --format=csv
    GPU_APPS_AT_END="$(gpu_compute_apps)"
    export BENCH_GPU_APPS_END="$GPU_APPS_AT_END"
    "$PYTHON" - "$RUN_DIR/run_t1.yaml" "$RUN_DIR/run.yaml" <<'PY'
import os
import sys
from pathlib import Path
import yaml

apps = os.environ.get('BENCH_GPU_APPS_END', '').strip().splitlines()
for argument in sys.argv[1:]:
    path = Path(argument)
    metadata = yaml.safe_load(path.read_text())
    metadata['environment']['gpu_compute_apps_at_end'] = apps
    path.write_text(yaml.safe_dump(metadata, sort_keys=False))
PY
    if [[ "${BENCHMARK_ALLOW_BUSY_GPU:-0}" != "1" ]]; then
        if [[ -n "$BENCH_GPU_APPS_START" || -n "$GPU_APPS_AT_END" ]]; then
            echo "ERROR: another process was on the CUDA device at the measurement-time or end snapshot; the report is not a clean measurement. (A process that starts and ends between the snapshots is not detected.)" >&2
            exit 1
        fi
    fi
fi
"$PYTHON" "$SCRIPT_DIR/benchmark_perf_issues.py" --suite gpu --report "$RUN_DIR" \
    --target-profile "$BENCHMARK_TARGET_PROFILE"
exit "$failed"
