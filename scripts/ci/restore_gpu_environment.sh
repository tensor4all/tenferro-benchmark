#!/usr/bin/env bash
# Restore at the identical absolute prefix used by the hosted preparation job.
#
# The archive is either copied from the network volume (same GPU_RUNTIME_SHA256)
# or fetched from the hosted-runner artifacts; both paths end in the same
# identity + digest verification before anything is extracted.
set -euo pipefail

runtime_cache_entry_dir() {
  local mount
  mount=$(python3 scripts/ci/runtime_cache.py mount-path 2>/dev/null || true)
  printf '%s/runtime/%s\n' "${mount:-/opt/bench-cache}" "$GPU_RUNTIME_SHA256"
}

prepare_verified_runtime() {
  local cache_state entry_dir
  cache_state=$(python3 scripts/ci/runtime_cache.py lookup --sha256 "$GPU_RUNTIME_SHA256")
  echo "Prepared-runtime source: ${cache_state}"
  if [[ "$cache_state" != hit ]]; then
    if [[ ! -f _gpu_environment/runtime.parts.json ]]; then
      entry_dir=$(runtime_cache_entry_dir)
      echo "runtime cache: probe and restore disagreed (lookup returned ${cache_state}" \
        "and _gpu_environment/runtime.parts.json is absent); delete ${entry_dir} and re-run" >&2
      return 1
    fi
    python3 scripts/ci/gpu_environment.py assemble
  fi
  if ! python3 scripts/ci/gpu_environment.py verify --backends "$GPU_BENCH_RUNTIME_BACKENDS" --sha256 "$GPU_RUNTIME_SHA256"; then
    if [[ "$cache_state" == hit ]]; then
      entry_dir=$(runtime_cache_entry_dir)
      echo "runtime cache: the cached archive for $GPU_RUNTIME_SHA256 did not verify;" \
        "delete ${entry_dir} and re-run" >&2
    fi
    return 1
  fi
  if [[ "$cache_state" != hit ]]; then
    # Only a verified archive is written back. A read-only or full volume is not
    # a benchmark failure: the run continues and the next pod downloads again.
    python3 scripts/ci/runtime_cache.py store --sha256 "$GPU_RUNTIME_SHA256" || true
  fi
}

main() {
  local started=$SECONDS
  local runtime_root=/opt/tenferro-benchmark-ci
  source /etc/os-release
  [[ "$ID" == ubuntu && "$VERSION_ID" == 24.04 ]]
  [[ ! -e "$runtime_root" ]]
  prepare_verified_runtime
  zstd -dc _gpu_environment/runtime.tar.zst | python3 scripts/ci/gpu_environment.py check-tar
  zstd -dc _gpu_environment/runtime.tar.zst | tar -xf - -C /opt
  export UV_PROJECT_ENVIRONMENT="$runtime_root/venv"
  export UV_PYTHON_INSTALL_DIR="$runtime_root/python"
  export UV_NO_SYNC=1 UV_OFFLINE=1 UV_PYTHON_DOWNLOADS=never
  export PATH="$runtime_root/bin:$runtime_root/venv/bin:$PATH"
  export CUDA_HOME="$runtime_root/cuda" CUDA_PATH="$runtime_root/cuda"
  export TENFERRO_CUTENSOR_PATH="$runtime_root/cutensor/lib/libcutensor.so.2"
  export LD_LIBRARY_PATH="$runtime_root/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  uv run python - <<'PY'
import sys, torch, jax, yaml, jsonschema
assert sys.version_info[:3] == (3, 12, 12)
assert torch.__version__ == '2.11.0+cu128' and torch.version.cuda == '12.8'
print('Restored Python', sys.version, 'PyTorch', torch.__version__, 'JAX', jax.__version__)
PY
  local name
  for name in UV_PROJECT_ENVIRONMENT UV_PYTHON_INSTALL_DIR UV_NO_SYNC UV_OFFLINE UV_PYTHON_DOWNLOADS CUDA_HOME CUDA_PATH TENFERRO_CUTENSOR_PATH LD_LIBRARY_PATH; do
    printf '%s=%s\n' "$name" "${!name}" >> "$GITHUB_ENV"
  done
  printf '%s\n' "$runtime_root/bin" "$runtime_root/venv/bin" >> "$GITHUB_PATH"
  echo "Runtime verification/extraction seconds: $((SECONDS-started))"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  main "$@"
fi
