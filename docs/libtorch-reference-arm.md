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
| `add_read_into` | `at::add_out` | caller-owned output, owned n x n operands (the #2769 owned-add floor) |
| `scale_real` | `at::mul(a, 2.0)` | allocating result, scalar rhs |
| `exp` | `at::exp(a)` | allocating result |
| `reduce_sum(None)` | `at::sum(a)` | allocating full reduction |
| `reduce_sum(Some(&[1]))` | `at::sum(a, 1)` | allocating single-axis reduction |
| `transpose(&[1, 0])` | `at::transpose(0, 1).contiguous()` | allocating materialised transpose |
| — | `at::empty({n, n})` | allocation floor: no tenferro arm, no ratio |

`matmul_alloc` is the allocating counterpart of `dot_general_into`
(`Tensor::matmul` vs `at::mm`); the `_into`/`_out` pair stays caller-owned.
The two one-axis/transpose rows read the same flat f64 values as their
partner, but the two layouts differ: tenferro-rs is column-major and ATen is
row-major, so `sum(a, 1)` and `t().contiguous()` touch a different axis than
the tenferro-rs row. Each arm is checked against its own host loop; the compare
is of one public call, not of identical element order.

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
- The report is a same-host ratio. It is not a cross-host comparison. The only
  rows that name a threshold are the two tenferro-rs#2769 acceptance rows
  (`dot_general_into` n=4 and `add` n=4, 1.5x tenferro/libtorch), and they are
  **report-only**: the distance is printed and the run never fails. The owned-add
  counterpart `owned_add_into_f64_n4` is measured in the same table and is the
  exact #2769 owned-operand case. Promotion is explicit: set that row's
  `blocking: True` in `REPORT_ONLY_GATES`; `gate_rows` carries the flag and
  `main()` exits non-zero when a blocking row is above target or not measured.
  Both rows stay `blocking: False` until the upstream targets are met.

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
is off unless requested. The arm is therefore optional for every consumer:
the flag turns it on, and no other target depends on it.

### When LibTorch is absent

The runner does not fail. It writes the run directory with `omissions.json`
holding one declared row — `status: skipped`, a non-empty `reason`, the list of
unmeasured case ids, `counts_as_coverage: false` — prints the same to stderr and
exits 0. No sample is recorded and no ratio is estimated. That matches the
repository's convention for an unavailable runtime (`skipped`/`unsupported` rows
are neutral and are never coverage; see `scripts/case_status.py` and
`docs/results.md`). Pass `--require-libtorch` to turn the omission back into a
failure.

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
`report.md`, `ratio.json`, `gates.json`, `rows.jsonl` and `run.yaml` under
`data/results/libtorch-cpp-reference/<timestamp>/` by default. That directory is
deliberately outside the `result/<target_profile>/...` tree because it is an
ad-hoc same-host ratio, not a published target-profile result.

The table is `tenferro-rs ns/op / LibTorch C++ ns/op`; a value above 1 means
tenferro-rs is slower on this host.

## Recorded ratios (tenferro-rs#2769 baseline)

Same-host `tenferro-rs ns/op / LibTorch C++ ns/op`, f64, one thread, taskset CPU 2,
`--rounds 2 --samples 9 --target-ms 10` (18 samples per arm and case). A value above 1 means
tenferro-rs is slower. This is the pre-fix baseline for the 1.5x acceptance in #2769; no row gates.

| operation | n | tenferro-rs ns/op | LibTorch C++ ns/op | tenferro / LibTorch |
|---|---:|---:|---:|---:|
| `dot_general_read_into` vs `at::mm_out` | 2 | 1775.6 | 414.0 | 4.29x |
| `dot_general_read_into` vs `at::mm_out` | **4** | 1806.0 | 435.6 | **4.15x** |
| `dot_general_read_into` vs `at::mm_out` | 8 | 1871.1 | 557.5 | 3.36x |
| `dot_general_read_into` vs `at::mm_out` | 16 | 2173.4 | 1364.4 | 1.59x |
| `add` vs `at::add` | 2 | 1520.5 | 880.5 | 1.73x |
| `add` vs `at::add` | **4** | 1523.2 | 861.1 | **1.77x** |
| `add` vs `at::add` | 8 | 1600.6 | 1018.2 | 1.57x |
| `add` vs `at::add` | 16 | 1666.8 | 1582.0 | 1.05x |
| `scale_real` vs `at::mul(a, 2.0)` | 2 | 2621.1 | 1413.5 | 1.85x |
| `scale_real` vs `at::mul(a, 2.0)` | **4** | 2639.0 | 1385.5 | **1.90x** |
| `scale_real` vs `at::mul(a, 2.0)` | 8 | 2646.7 | 1505.4 | 1.76x |
| `scale_real` vs `at::mul(a, 2.0)` | 16 | 2753.8 | 2037.1 | 1.35x |
| `reduce_sum(None)` vs `at::sum` | 2 | 1825.8 | 1533.4 | 1.19x |
| `reduce_sum(None)` vs `at::sum` | **4** | 1868.4 | 1535.8 | **1.22x** |
| `reduce_sum(None)` vs `at::sum` | 8 | 1863.3 | 1532.9 | 1.22x |
| `reduce_sum(None)` vs `at::sum` | 16 | 1888.0 | 1553.2 | 1.22x |

Conditions of this run (2026-12-06):

- Host `shinaoka-EVO-X1Pro` (AMD Ryzen AI 9 HX 470, 24 logical CPUs), Linux 7.0.0-44.
- Governor `performance` (`amd-pstate-epp`), boost **disabled**, `cpuinfo_max_khz` 2000000. Recorded, not changed.
- Load average at the start of the measured run was 6.92 (7.02 / 3.55 over 5 / 15 min), partly from the
  `cargo build` that the runner performs immediately before measuring on the same host. The host was
  not otherwise quiesced, so absolute ns are inflated (about 2.4x the M2 numbers in #2769) and
  the run was not repeated. Read the ratios as indicative; the n = 4 `dot_general` gap (about 4x)
  matches the ~4x reported in #2769.
- tenferro-rs `d87a554ba64117525dd5c2415b373f8ebd09891c` (the `pins/tenferro-rs.rev` pin), not current
  tenferro-rs `main` (`a514c1da8`): `main` does not build against this checkout. It requires `dtype-*`
  features that `Cargo.toml` (`default-features = false`) does not enable, and after enabling them
  `tenferro-cpu` needs an `elem-simd-math` version that conflicts with the locked set.
- LibTorch `2.12.0+cpu` (C++ arm, `InferenceMode`, one thread); benchmark commit `a13e4a006bc0`.

## cpu/latency: fixed eager per-op overhead case (#614)

`cpu/latency` is a maintained fixed case built on the same LibTorch C++ reference
arm and report-only ratio gate mechanism. It is the f32 `[2,2]` `exp` chain of
tenferro-rs #2775/#2874/#3082: N forward calls (N = 10 and 100), at threads 1 and 8,
with four published arms plus the separate backward-only breakdown (10 ratio rows
total; direct and untracked are forward-only and have no backward pass):

| arm | tenferro-rs | LibTorch C++ |
|---|---|---|
| `forward_direct_vs_inference` | concrete `TensorAnalytic::exp_read` | `at::exp` under `c10::InferenceMode` |
| `forward_eager_untracked` | `EagerSession::exp` on a `constant_from` leaf | `at::exp` on a plain tensor |
| `forward_eager_tracked` | `EagerSession::exp` on a `variable_from` leaf | `at::exp` on a `requires_grad=true` tensor |
| `forward_backward_eager_tracked` | `EagerSession::exp` on a `variable_from` leaf, then `reduce_sum` and `backward` | `at::exp` on a `requires_grad=true` tensor, then `sum` and `backward` |

The raw `backward` record measures one `EagerSession::backward` or
`Tensor::backward` over the untimed N-exp graph. The public report shows it
as a separate backward-only breakdown note alongside `forward_eager_tracked` and
`forward_backward_eager_tracked`, including when re-rendering older raw runs.
The combined tracked arm directly times forward, scalar loss and backward
together, using fresh tracked leaves prepared before the clock starts.
The backward-only diagnostic is not added to any arm.

Inference mode skips view tracking and version-counter bumps, but still uses
allocating ATen eager dispatch; this is an API-path ratio, not compute parity.
Both backends use the same explicit `cpu_set` for each thread count; the
recorder uses `observer_cpu_set` outside the measured L3 domain. Each entry in
`samples.jsonl` records `observed_cpu_mhz_after` from `/proc/cpuinfo` for all
allocated CPUs after the subprocess exits, not during timing. Rendering and
publishing summarize those readings (min/median/max for the measured CPUs and
the observer CPUs) in the page and summary JSON; latency raw records stay under
`~/work/<campaign>/` rather than using `/bench-ram`. Publishing accepts those
external latency records without copying them into the checkout, while refusing
worker-slot paths, and labels them home-relatively instead of exposing an
absolute host path. Until those external raw records are imported into git, the
published latency page stays listed in `benchmarks/unverified-pages.txt` so
`--check` reports it as UNVERIFIED instead of failing on untracked sources.

Per-op microseconds are the slope across N = 10 -> 100 (`(t100 - t10) / 90`),
never one N. Inputs, engines, thread pools, eager runtimes and the backward
forward graph are created outside the timer; returned outputs are retained until
the clock stops. The backends alternate inside the same job for at least 3
rounds per case, thread count and N. `scripts/generate_cpu_latency_cases.py`
generates `benchmarks/cpu/latency.yaml` and `data/instances/cpu_latency.json`
(`--check` guards drift).

Every arm x thread row carries a report-only `<= 1.0` tenferro/LibTorch gate
from #2775; no row blocks. The run record (`run.yaml` `collection`) records the
LibTorch version, its CPU build settings, `at::set_num_threads`, the tenferro
thread budget and the tenferro commit pin. The evo2 cell is `latency` (partition
`perf`, 1 cell = 1 job) via `scripts/run_cpu_latency.sh`; the runner accepts the
official libtorch CPU zip through `LIBTORCH_CPU_ZIP`. The first recording is a
separate records PR on evo2.

The published page is `result/<profile>/cpu/latency.md` (suite page), rendered
by the dashboard as `_site/<profile>/cpu/latency.html`. Because the suite
declares `defaults.regime: latency`, the dashboard also publishes its cases on
the dedicated CPU latency family overview `_site/cpu/latency/index.html`
(`hosted/<profile>/latency/index.html` for hosted profiles), per AGENTS.md.
Both carry per-op µs per arm x threads and the tenferro/LibTorch ratio.
