# CPU latency LibTorch C++ reference arm

`cpu/libtorch_reference` pairs the small public calls in tenferro-rs#2769 with the
matching LibTorch C++ ATen operator on the same host, thread count and input
values. It exists because the Python `torch` rows in `cpu/perf_issues` include
Python dispatch and interpreter overhead; a C++ row is the floor of what the
ATen call itself costs.

| tenferro-rs row | LibTorch C++ row | Pairing |
|---|---|---|
| `dot_general_read_into` | `at::mm_out` | caller-owned output, owned n x n operands |
| `add` | `at::add` | allocating result |
| `scale_real` | `at::mul(a, 2.0)` | allocating result, scalar rhs |
| `reduce_sum(None)` | `at::sum(a)` | allocating full reduction |

Each size `n = 2, 4, 8, 16` is a separate case in
`data/instances/libtorch_reference.json`. The tenferro side runs
`perf_issue_case` with the `umbrella_alloc_counter` fixtures that back the
`owned_*` rows; the C++ side runs `cpp/benchmark_libtorch_reference.cpp`.

## Contract

- One host, one thread (the runner rejects `--threads` other than 1).
- One process per case and arm. Inputs, output allocation for `_into` and
  validation are outside the clock.
- Warmup batches, calibration toward `--target-ms`, then the measured samples.
  An allocating batch keeps every result until the clock stops, matching
  `measure()` in `src/bin/perf_issue_case.rs`; the `_into` form reuses one
  caller-owned output.
- `at::set_num_threads(1)`, `at::set_num_interop_threads(1)` and
  `c10::InferenceMode`.
- Governor and boost state are **recorded, not changed**. On a host without a
  usable frequency-control path the run is still valid, but the page says which
  state it measured under.
- The report is a same-host ratio. It is not a cross-host comparison and it does
  not gate.

## Build

The C++ arm needs a LibTorch distribution with CMake metadata. The PyTorch CPU
wheel ships both headers and `share/cmake/Torch`, so it is enough:

```bash
uv pip install "torch==2.12.0" --index-url https://download.pytorch.org/whl/cpu
uv pip install cmake ninja
cmake -S cpp -B build/cpp-libtorch-reference \
  -DBUILD_LIBTORCH_REFERENCE_BENCHMARK=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DTorch_DIR="$PWD/.venv/lib/python3.12/site-packages/torch/share/cmake/Torch"
cmake --build build/cpp-libtorch-reference --target benchmark_libtorch_reference
```

The pinned `torch==2.12.0` CPU wheel is separate from the locked MKL /
`BENCHMARK_TORCH_WHEEL` Python environment used by the PyTorch Python arm. The
commands above install it into `.venv`, which replaces that environment's
`torch`: recreate `.venv` with `BENCHMARK_TORCH_WHEEL` before collecting any
PyTorch Python arm, and do not use this wheel for that arm.

The default CMake build stays torch-free; `BUILD_LIBTORCH_REFERENCE_BENCHMARK`
is off unless requested.

### Torch directory

The runner resolves the Torch CMake directory in this order: `--torch-dir`, then
the runner-scoped `TENFERRO_BENCHMARK_LIBTORCH_TORCH_DIR`, then the importable
`torch` package. A bare `Torch_DIR` environment variable is ignored, so a stray
shell setting cannot redirect the build.

## Run

```bash
.venv/bin/python scripts/benchmark_libtorch_reference.py \
  --cpu 0 --rounds 2 --samples 9 --target-ms 10
```

The script builds both arms unless `--skip-build` is given, runs the cases in
balanced forward/reverse rounds, and writes the raw per-process samples plus
`report.md`, `ratio.json`, `rows.jsonl` and `run.yaml` under
`data/results/libtorch-cpp-reference/<timestamp>/` by default. That directory is
deliberately outside the `result/<target_profile>/...` tree because it is an
ad-hoc same-host ratio, not a published target-profile result.

The table is `tenferro-rs ns/op / LibTorch C++ ns/op`; a value above 1 means
tenferro-rs is slower on this host.
