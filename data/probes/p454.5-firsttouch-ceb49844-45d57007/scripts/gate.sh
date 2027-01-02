#!/usr/bin/env bash
# Verify evo2 host + fixed power profile and run the 3 s idle gate on the pin.
set -euo pipefail
D="$SLURM_SUBMIT_DIR"
PIN="$1"
LABEL="${2:-launch}"
# shellcheck source=/dev/null
EVO2_SBATCH_SOURCE_ONLY=1 source "$D/harness/scripts/evo2/run.sbatch"
verify_evo2_host
verify_evo2_power_state
BENCHMARK_MEASURED_CPUS="$PIN" \
BENCHMARK_IDLE_WINDOW_SECONDS=3 \
BENCHMARK_IDLE_MAX_BUSY=0.05 \
    wait_for_idle_allocation "$D/harness" "$PIN"
echo "gate_ok label=$LABEL pin=$PIN at=$(date -u -Is)"
