#!/usr/bin/env bash
set -euo pipefail
HARNESS="${HARNESS:-$(cd "$(dirname "$0")/.." && pwd)}"
source "$HARNESS/scripts/benchmark_host_idle.sh"
assert_benchmark_host_idle
echo "idle_gate: cpus=${BENCHMARK_MEASURED_CPUS:-unset} idle window=${BENCHMARK_IDLE_WINDOW_SECONDS:-1}s max_busy=${BENCHMARK_IDLE_MAX_BUSY:-0.05}"
