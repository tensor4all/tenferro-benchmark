# CPU shared-session matrix results

Raw data and provenance: `data/results/ryzen-9955hx-cpu/cpu/session_matrix/20261210_060320`.

### run_t1

```yaml
timestamp: '2026-12-10T06:03:20Z'
tenferro_rs:
  path: extern/tenferro-rs
  commit: d87a554ba64117525dd5c2415b373f8ebd09891c
  dirty: false
  features:
  - native
  resolved_path: /workspaces/tenferro-benchmark-9955hx/extern/tenferro-rs
harness:
  path: /workspaces/tenferro-benchmark-9955hx
  commit: a7551dbe665d6e7e6d3749255da12d4827fdc55b
  dirty: false
collection:
  command: 'BENCH_COMMAND_BUDGET_SECONDS=600 BENCH_SESSION_BINARY=/workspaces/tenferro-benchmark-9955hx/target/release/benchmark_cpu_session
    BENCH_EFFORT=standard BENCH_COVERAGE=full BENCHMARK_TARGET_PROFILE=ryzen-9955hx-cpu
    ./scripts/run_cpu_session.sh 1 4 8 '
  effort: standard
  warmups: 3
  runs: 15
  coverage: full
  manifest_version: 5
  selection_filter: null
  expected_cases: 74
  selected_cases: 74
  hardware_profile_toolkit_commit: b9abf27542d06a117c58016ba8b331cc5fd39d98
  host_power_snapshots:
  - host_power_before.txt
  - host_power_after.txt
  host_power_command: LC_ALL=C cpupower -c 0-7 frequency-info
  observer_host_cpus: 8-15,24-31
```

### run_t4

```yaml
timestamp: '2026-12-10T06:03:39Z'
tenferro_rs:
  path: extern/tenferro-rs
  commit: d87a554ba64117525dd5c2415b373f8ebd09891c
  dirty: false
  features:
  - native
  resolved_path: /workspaces/tenferro-benchmark-9955hx/extern/tenferro-rs
harness:
  path: /workspaces/tenferro-benchmark-9955hx
  commit: a7551dbe665d6e7e6d3749255da12d4827fdc55b
  dirty: false
collection:
  command: 'BENCH_COMMAND_BUDGET_SECONDS=600 BENCH_SESSION_BINARY=/workspaces/tenferro-benchmark-9955hx/target/release/benchmark_cpu_session
    BENCH_EFFORT=standard BENCH_COVERAGE=full BENCHMARK_TARGET_PROFILE=ryzen-9955hx-cpu
    ./scripts/run_cpu_session.sh 1 4 8 '
  effort: standard
  warmups: 3
  runs: 15
  coverage: full
  manifest_version: 5
  selection_filter: null
  expected_cases: 74
  selected_cases: 74
  hardware_profile_toolkit_commit: b9abf27542d06a117c58016ba8b331cc5fd39d98
  host_power_snapshots:
  - host_power_before.txt
  - host_power_after.txt
  host_power_command: LC_ALL=C cpupower -c 0-7 frequency-info
  observer_host_cpus: 8-15,24-31
```

### run_t8

```yaml
timestamp: '2026-12-10T06:03:58Z'
tenferro_rs:
  path: extern/tenferro-rs
  commit: d87a554ba64117525dd5c2415b373f8ebd09891c
  dirty: false
  features:
  - native
  resolved_path: /workspaces/tenferro-benchmark-9955hx/extern/tenferro-rs
harness:
  path: /workspaces/tenferro-benchmark-9955hx
  commit: a7551dbe665d6e7e6d3749255da12d4827fdc55b
  dirty: false
collection:
  command: 'BENCH_COMMAND_BUDGET_SECONDS=600 BENCH_SESSION_BINARY=/workspaces/tenferro-benchmark-9955hx/target/release/benchmark_cpu_session
    BENCH_EFFORT=standard BENCH_COVERAGE=full BENCHMARK_TARGET_PROFILE=ryzen-9955hx-cpu
    ./scripts/run_cpu_session.sh 1 4 8 '
  effort: standard
  warmups: 3
  runs: 15
  coverage: full
  manifest_version: 5
  selection_filter: null
  expected_cases: 74
  selected_cases: 74
  hardware_profile_toolkit_commit: b9abf27542d06a117c58016ba8b331cc5fd39d98
  host_power_snapshots:
  - host_power_before.txt
  - host_power_after.txt
  host_power_command: LC_ALL=C cpupower -c 0-7 frequency-info
  observer_host_cpus: 8-15,24-31
```

## Case status

- Manifest: `cpu/session_matrix` version 5, coverage `full`, effort `standard`
- Expected 252, selected 252, executed 204, unsupported 48, failed 0, skipped 0, missing 0, noisy 13.
- Complete: **NO** — only executed cases count as covered; unsupported, skipped, failed, missing and unselected cases never do.

| expected | selected | executed | unsupported | failed | skipped | missing | noisy |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 252 | 252 | 204 | 48 | 0 | 0 | 0 | 13 |

- Unsupported: `bdot_f64_b1024_m4n4k4_direct_alloc_backend-outer-min-items-4096[faer]@t1`, `bdot_f64_b1024_m4n4k4_direct_into_backend-outer-min-items-4096[faer]@t1`, `bdot_f64_b1024_m4n4k4_direct_alloc_scoped-outer-min-items-4096[faer]@t1`, `bdot_f64_b1024_m4n4k4_direct_into_scoped-outer-min-items-4096[faer]@t1`, `bdot_f64_b1024_m4n4k4_direct_alloc_forced-sequential[faer]@t1`, `bdot_f64_b1024_m4n4k4_direct_into_forced-sequential[faer]@t1`, `bdot_f64_b1024_m4n4k4_direct_alloc_forced-outer-parallel[faer]@t1`, `bdot_f64_b1024_m4n4k4_direct_into_forced-outer-parallel[faer]@t1`, `bdot_f64_b1024_m4n4k4_direct_alloc_forced-provider-items[faer]@t1`, `bdot_f64_b1024_m4n4k4_direct_into_forced-provider-items[faer]@t1`, `bdot_f64_b1024_m4n4k4_direct_alloc_forced-whole-batch-vendor[faer]@t1`, `bdot_f64_b1024_m4n4k4_direct_into_forced-whole-batch-vendor[faer]@t1`, `bdot_f64_b64_m4n4k4_direct_alloc_backend-lane-min-work-0[faer]@t1`, `bdot_f64_b64_m4n4k4_direct_into_backend-lane-min-work-0[faer]@t1`, `bdot_f64_b64_m4n4k4_direct_alloc_scoped-lane-min-work-0[faer]@t1`, `bdot_f64_b64_m4n4k4_direct_into_scoped-lane-min-work-0[faer]@t1`, `bdot_f64_b1024_m4n4k4_direct_alloc_backend-outer-min-items-4096[faer]@t4`, `bdot_f64_b1024_m4n4k4_direct_into_backend-outer-min-items-4096[faer]@t4`, `bdot_f64_b1024_m4n4k4_direct_alloc_scoped-outer-min-items-4096[faer]@t4`, `bdot_f64_b1024_m4n4k4_direct_into_scoped-outer-min-items-4096[faer]@t4`, `bdot_f64_b1024_m4n4k4_direct_alloc_forced-sequential[faer]@t4`, `bdot_f64_b1024_m4n4k4_direct_into_forced-sequential[faer]@t4`, `bdot_f64_b1024_m4n4k4_direct_alloc_forced-outer-parallel[faer]@t4`, `bdot_f64_b1024_m4n4k4_direct_into_forced-outer-parallel[faer]@t4`, `bdot_f64_b1024_m4n4k4_direct_alloc_forced-provider-items[faer]@t4`, `bdot_f64_b1024_m4n4k4_direct_into_forced-provider-items[faer]@t4`, `bdot_f64_b1024_m4n4k4_direct_alloc_forced-whole-batch-vendor[faer]@t4`, `bdot_f64_b1024_m4n4k4_direct_into_forced-whole-batch-vendor[faer]@t4`, `bdot_f64_b64_m4n4k4_direct_alloc_backend-lane-min-work-0[faer]@t4`, `bdot_f64_b64_m4n4k4_direct_into_backend-lane-min-work-0[faer]@t4`, `bdot_f64_b64_m4n4k4_direct_alloc_scoped-lane-min-work-0[faer]@t4`, `bdot_f64_b64_m4n4k4_direct_into_scoped-lane-min-work-0[faer]@t4`, `bdot_f64_b1024_m4n4k4_direct_alloc_backend-outer-min-items-4096[faer]@t8`, `bdot_f64_b1024_m4n4k4_direct_into_backend-outer-min-items-4096[faer]@t8`, `bdot_f64_b1024_m4n4k4_direct_alloc_scoped-outer-min-items-4096[faer]@t8`, `bdot_f64_b1024_m4n4k4_direct_into_scoped-outer-min-items-4096[faer]@t8`, `bdot_f64_b1024_m4n4k4_direct_alloc_forced-sequential[faer]@t8`, `bdot_f64_b1024_m4n4k4_direct_into_forced-sequential[faer]@t8`, `bdot_f64_b1024_m4n4k4_direct_alloc_forced-outer-parallel[faer]@t8`, `bdot_f64_b1024_m4n4k4_direct_into_forced-outer-parallel[faer]@t8` (+8 more)
- Noisy: `matmul_n2_count1024[pytorch]@t1`, `matmul_n32_count1024[pytorch]@t4`, `bdot_f64_b1024_m4n4k4_direct_alloc_auto[faer]@t4`, `bdot_f64_b4096_m4n4k4_direct_into_auto[faer]@t4`, `hadamard_f64_m256n256_dot_alloc[faer]@t4`, `eager_stream_f64_fixed_len128_einsum3_alloc[faer]@t4`, `matmul_n2_count1024[pytorch]@t8`, `solve_n8_count1024[faer]@t8`, `beinsum_f64_b1024_m4n4k4_direct_into_auto[faer]@t8`, `bdot_f64_b64_m32n32k32_direct_into_auto[faer]@t8`, `hadamard_f64_m64n64_dot_alloc[faer]@t8`, `hadamard_f64_m256n256_dot_alloc[faer]@t8`, `eager_stream_f64_strides_len128_einsum3_alloc[faer]@t8`

## Loop of independent small calls

Each sample executes 1024 independent, distinct f64 matrix pairs; one wall-clock interval covers the whole loop. All inputs, output-container allocation, session entry, and initialization are outside timing. Outputs remain alive until timer stop. Every output is checked after timing (solve uses the residual).

tenferro enters exactly one backend session around all warmups and samples. Accelerate and faer use the same public operations and session scope. With tenferro-rs PR #1796 or later, managed BLAS and faer sessions both reuse the entered executor context. Earlier BLAS revisions included per-operation entry; consult the recorded tenferro commit. ProviderDefaultExclusive describes admission, not per-operation executor entry. The worker count is recorded in each Rust row; tenferro-rs #2004 no longer exposes an execution mode, so a row that records one is historical. 4-thread faer uses tenferro’s Rayon execution domain (inner kernel parallelism, not an outer parallel loop over matrices). PyTorch uses a Python loop over the same inputs, with its thread pools initialized before timing. Its Python dispatch cost is included. These are allocation-returning operations, not batched tensor APIs; the one-operation batched cases below are a different workload.

This independent-call loop lane uses concrete Tensor routes. Borrowed eager-session shape streams are reported separately below. Compiled trace still uses runtime-internal session entry and is not a borrowed-session route.

| Case ID | Operation | Matrix | Operations | Threads | Provider | Route | Execution mode | Median total ms | IQR total ms | Median ns/op | CoV | Check |
|---|---|---|---:|---:|---|---|---|---:|---:|---:|---:|---|
| matmul_n16_count1024 | matmul | n16 | 1024 | 1 | faer | shared-session | not applicable | 0.83 | 0.00 | 810.55 | 5.3% | passed |
| matmul_n16_count1024 | matmul | n16 | 1024 | 1 | pytorch | shared-session | not applicable | 1.13 | 0.04 | 1103.52 | 9.4% | passed |
| matmul_n16_count1024 | matmul | n16 | 1024 | 4 | faer | shared-session | not applicable | 0.99 | 0.00 | 966.80 | 0.4% | passed |
| matmul_n16_count1024 | matmul | n16 | 1024 | 4 | pytorch | shared-session | not applicable | 1.13 | 0.02 | 1103.52 | 6.1% | passed |
| matmul_n16_count1024 | matmul | n16 | 1024 | 8 | faer | shared-session | not applicable | 1.01 | 0.01 | 986.33 | 0.8% | passed |
| matmul_n16_count1024 | matmul | n16 | 1024 | 8 | pytorch | shared-session | not applicable | 1.12 | 0.04 | 1093.75 | 6.9% | passed |
| matmul_n2_count1024 | matmul | n2 | 1024 | 1 | faer | shared-session | not applicable | 0.69 | 0.01 | 673.83 | 1.0% | passed |
| matmul_n2_count1024 | matmul | n2 | 1024 | 1 | pytorch | shared-session | not applicable | 0.72 | 0.02 | 703.12 | 12.6% | passed |
| matmul_n2_count1024 | matmul | n2 | 1024 | 4 | faer | shared-session | not applicable | 0.84 | 0.00 | 820.31 | 0.4% | passed |
| matmul_n2_count1024 | matmul | n2 | 1024 | 4 | pytorch | shared-session | not applicable | 0.75 | 0.02 | 732.42 | 8.3% | passed |
| matmul_n2_count1024 | matmul | n2 | 1024 | 8 | faer | shared-session | not applicable | 0.86 | 0.00 | 839.84 | 0.6% | passed |
| matmul_n2_count1024 | matmul | n2 | 1024 | 8 | pytorch | shared-session | not applicable | 0.75 | 0.01 | 732.42 | 21.6% | passed |
| matmul_n32_count1024 | matmul | n32 | 1024 | 1 | faer | shared-session | not applicable | 1.78 | 0.05 | 1738.28 | 2.2% | passed |
| matmul_n32_count1024 | matmul | n32 | 1024 | 1 | pytorch | shared-session | not applicable | 3.96 | 0.48 | 3867.19 | 9.3% | passed |
| matmul_n32_count1024 | matmul | n32 | 1024 | 4 | faer | shared-session | not applicable | 3.12 | 0.05 | 3046.88 | 1.1% | passed |
| matmul_n32_count1024 | matmul | n32 | 1024 | 4 | pytorch | shared-session | not applicable | 3.46 | 0.13 | 3378.91 | 49.2% | passed |
| matmul_n32_count1024 | matmul | n32 | 1024 | 8 | faer | shared-session | not applicable | 3.24 | 0.06 | 3164.06 | 1.5% | passed |
| matmul_n32_count1024 | matmul | n32 | 1024 | 8 | pytorch | shared-session | not applicable | 3.43 | 0.22 | 3349.61 | 4.5% | passed |
| matmul_n4_count1024 | matmul | n4 | 1024 | 1 | faer | shared-session | not applicable | 0.69 | 0.00 | 673.83 | 1.1% | passed |
| matmul_n4_count1024 | matmul | n4 | 1024 | 1 | pytorch | shared-session | not applicable | 0.71 | 0.02 | 693.36 | 8.2% | passed |
| matmul_n4_count1024 | matmul | n4 | 1024 | 4 | faer | shared-session | not applicable | 0.87 | 0.00 | 849.61 | 0.4% | passed |
| matmul_n4_count1024 | matmul | n4 | 1024 | 4 | pytorch | shared-session | not applicable | 0.72 | 0.01 | 703.12 | 8.1% | passed |
| matmul_n4_count1024 | matmul | n4 | 1024 | 8 | faer | shared-session | not applicable | 0.88 | 0.00 | 859.38 | 0.4% | passed |
| matmul_n4_count1024 | matmul | n4 | 1024 | 8 | pytorch | shared-session | not applicable | 0.71 | 0.01 | 693.36 | 5.5% | passed |
| matmul_n8_count1024 | matmul | n8 | 1024 | 1 | faer | shared-session | not applicable | 0.76 | 0.01 | 742.19 | 6.4% | passed |
| matmul_n8_count1024 | matmul | n8 | 1024 | 1 | pytorch | shared-session | not applicable | 0.77 | 0.00 | 751.95 | 6.3% | passed |
| matmul_n8_count1024 | matmul | n8 | 1024 | 4 | faer | shared-session | not applicable | 0.92 | 0.00 | 898.44 | 0.4% | passed |
| matmul_n8_count1024 | matmul | n8 | 1024 | 4 | pytorch | shared-session | not applicable | 0.77 | 0.02 | 751.95 | 8.1% | passed |
| matmul_n8_count1024 | matmul | n8 | 1024 | 8 | faer | shared-session | not applicable | 0.94 | 0.01 | 917.97 | 0.5% | passed |
| matmul_n8_count1024 | matmul | n8 | 1024 | 8 | pytorch | shared-session | not applicable | 0.77 | 0.01 | 751.95 | 6.4% | passed |
| solve_n16_count1024 | solve | n16 | 1024 | 1 | faer | shared-session | not applicable | 1.93 | 0.00 | 1884.77 | 0.2% | passed |
| solve_n16_count1024 | solve | n16 | 1024 | 1 | pytorch | shared-session | not applicable | 8.26 | 0.03 | 8066.41 | 3.9% | passed |
| solve_n16_count1024 | solve | n16 | 1024 | 4 | faer | shared-session | not applicable | 2.15 | 0.01 | 2099.61 | 0.4% | passed |
| solve_n16_count1024 | solve | n16 | 1024 | 4 | pytorch | shared-session | not applicable | 7.81 | 0.31 | 7626.95 | 2.2% | passed |
| solve_n16_count1024 | solve | n16 | 1024 | 8 | faer | shared-session | not applicable | 2.17 | 0.01 | 2119.14 | 0.3% | passed |
| solve_n16_count1024 | solve | n16 | 1024 | 8 | pytorch | shared-session | not applicable | 7.78 | 0.30 | 7597.66 | 2.8% | passed |
| solve_n2_count1024 | solve | n2 | 1024 | 1 | faer | shared-session | not applicable | 0.79 | 0.01 | 771.48 | 3.1% | passed |
| solve_n2_count1024 | solve | n2 | 1024 | 1 | pytorch | shared-session | not applicable | 6.22 | 0.02 | 6074.22 | 1.0% | passed |
| solve_n2_count1024 | solve | n2 | 1024 | 4 | faer | shared-session | not applicable | 1.00 | 0.00 | 976.56 | 0.4% | passed |
| solve_n2_count1024 | solve | n2 | 1024 | 4 | pytorch | shared-session | not applicable | 6.35 | 0.05 | 6201.17 | 0.8% | passed |
| solve_n2_count1024 | solve | n2 | 1024 | 8 | faer | shared-session | not applicable | 1.02 | 0.00 | 996.09 | 0.4% | passed |
| solve_n2_count1024 | solve | n2 | 1024 | 8 | pytorch | shared-session | not applicable | 6.32 | 0.02 | 6171.88 | 0.9% | passed |
| solve_n32_count1024 | solve | n32 | 1024 | 1 | faer | shared-session | not applicable | 5.69 | 0.09 | 5556.64 | 1.2% | passed |
| solve_n32_count1024 | solve | n32 | 1024 | 1 | pytorch | shared-session | not applicable | 14.40 | 0.23 | 14062.50 | 2.4% | passed |
| solve_n32_count1024 | solve | n32 | 1024 | 4 | faer | shared-session | not applicable | 7.19 | 0.09 | 7021.48 | 0.9% | passed |
| solve_n32_count1024 | solve | n32 | 1024 | 4 | pytorch | shared-session | not applicable | 13.33 | 0.13 | 13017.58 | 1.3% | passed |
| solve_n32_count1024 | solve | n32 | 1024 | 8 | faer | shared-session | not applicable | 7.23 | 0.14 | 7060.55 | 1.3% | passed |
| solve_n32_count1024 | solve | n32 | 1024 | 8 | pytorch | shared-session | not applicable | 12.99 | 0.11 | 12685.55 | 1.7% | passed |
| solve_n4_count1024 | solve | n4 | 1024 | 1 | faer | shared-session | not applicable | 0.85 | 0.00 | 830.08 | 0.8% | passed |
| solve_n4_count1024 | solve | n4 | 1024 | 1 | pytorch | shared-session | not applicable | 6.33 | 0.03 | 6181.64 | 0.9% | passed |
| solve_n4_count1024 | solve | n4 | 1024 | 4 | faer | shared-session | not applicable | 1.04 | 0.01 | 1015.62 | 0.4% | passed |
| solve_n4_count1024 | solve | n4 | 1024 | 4 | pytorch | shared-session | not applicable | 6.43 | 0.12 | 6279.30 | 1.5% | passed |
| solve_n4_count1024 | solve | n4 | 1024 | 8 | faer | shared-session | not applicable | 1.11 | 0.00 | 1083.98 | 0.4% | passed |
| solve_n4_count1024 | solve | n4 | 1024 | 8 | pytorch | shared-session | not applicable | 6.24 | 0.11 | 6093.75 | 8.8% | passed |
| solve_n8_count1024 | solve | n8 | 1024 | 1 | faer | shared-session | not applicable | 1.14 | 0.01 | 1113.28 | 0.5% | passed |
| solve_n8_count1024 | solve | n8 | 1024 | 1 | pytorch | shared-session | not applicable | 6.79 | 0.02 | 6630.86 | 0.6% | passed |
| solve_n8_count1024 | solve | n8 | 1024 | 4 | faer | shared-session | not applicable | 1.35 | 0.01 | 1318.36 | 0.5% | passed |
| solve_n8_count1024 | solve | n8 | 1024 | 4 | pytorch | shared-session | not applicable | 6.69 | 0.02 | 6533.20 | 0.6% | passed |
| solve_n8_count1024 | solve | n8 | 1024 | 8 | faer | shared-session | not applicable | 1.40 | 0.02 | 1367.19 | 10.9% | passed |
| solve_n8_count1024 | solve | n8 | 1024 | 8 | pytorch | shared-session | not applicable | 6.67 | 0.04 | 6513.67 | 1.2% | passed |

## One-operation batched routes (tenferro-rs #1946 B2)

One public call per operation; many operations per wall-clock interval (calibrated toward the suite `min_runtime_ms`, bounded to 64 MiB of retained outputs); one entered backend session around warmup, calibration and all samples. tenferro-rs #2004 removed the batch-policy API, so cases whose manifest policy is an override report `unsupported` instead of being measured with the compiled backend default, and the batched and stream cases are declared for the faer provider, so a build without it reports them `unsupported` too. Allocating routes include their intrinsic output allocation; `_into` routes reuse one destination allocated outside timing. Inputs, views, the first validated call and all numerical checks are outside timing. Route columns come from the case manifest, never from timing. NOISY (CoV > 10%) is descriptive only.

| Case ID | Route (path / output / repr / layout) | Policy | Dtype | Batch×m×n×k | Threads | Workers | Ops/sample | Median ns/op | IQR ns/op | CoV | Status |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| bdot_c64_b1024_m4n4k4_direct_alloc_auto | concrete / allocating / owned / direct | auto | c64 | 1024×4×4×4 | 1 | 1 | 16 | 54917.81 | 111.78 | 0.3% | passed |
| bdot_c64_b1024_m4n4k4_direct_alloc_auto | concrete / allocating / owned / direct | auto | c64 | 1024×4×4×4 | 4 | 4 | 39 | 16119.31 | 155.56 | 0.8% | passed |
| bdot_c64_b1024_m4n4k4_direct_alloc_auto | concrete / allocating / owned / direct | auto | c64 | 1024×4×4×4 | 8 | 8 | 62 | 9694.39 | 66.65 | 9.3% | passed |
| bdot_c64_b1024_m4n4k4_direct_into_auto | concrete / reused / owned / direct | auto | c64 | 1024×4×4×4 | 1 | 1 | 23 | 39483.96 | 68.85 | 0.3% | passed |
| bdot_c64_b1024_m4n4k4_direct_into_auto | concrete / reused / owned / direct | auto | c64 | 1024×4×4×4 | 4 | 4 | 68 | 11491.50 | 51.20 | 0.5% | passed |
| bdot_c64_b1024_m4n4k4_direct_into_auto | concrete / reused / owned / direct | auto | c64 | 1024×4×4×4 | 8 | 8 | 76 | 7221.49 | 104.22 | 1.4% | passed |
| bdot_c64_b1024_m4n4k4_strided_alloc_auto | concrete / allocating / view / direct-strided | auto | c64 | 1024×4×4×4 | 1 | 1 | 16 | 54850.19 | 193.12 | 0.5% | passed |
| bdot_c64_b1024_m4n4k4_strided_alloc_auto | concrete / allocating / view / direct-strided | auto | c64 | 1024×4×4×4 | 4 | 4 | 46 | 16145.63 | 81.35 | 7.2% | passed |
| bdot_c64_b1024_m4n4k4_strided_alloc_auto | concrete / allocating / view / direct-strided | auto | c64 | 1024×4×4×4 | 8 | 8 | 64 | 9739.75 | 169.30 | 1.4% | passed |
| bdot_c64_b1024_m4n4k4_strided_into_auto | concrete / reused / view / direct-strided | auto | c64 | 1024×4×4×4 | 1 | 1 | 24 | 37936.88 | 150.69 | 0.3% | passed |
| bdot_c64_b1024_m4n4k4_strided_into_auto | concrete / reused / view / direct-strided | auto | c64 | 1024×4×4×4 | 4 | 4 | 68 | 11454.07 | 85.09 | 5.4% | passed |
| bdot_c64_b1024_m4n4k4_strided_into_auto | concrete / reused / view / direct-strided | auto | c64 | 1024×4×4×4 | 8 | 8 | 74 | 7156.99 | 200.80 | 7.7% | passed |
| bdot_f64_b1024_m4n4k4_canonical_alloc_auto | concrete / allocating / view / canonical-copy | auto | f64 | 1024×4×4×4 | 1 | 1 | 53 | 15139.45 | 71.17 | 0.5% | passed |
| bdot_f64_b1024_m4n4k4_canonical_alloc_auto | concrete / allocating / view / canonical-copy | auto | f64 | 1024×4×4×4 | 4 | 4 | 101 | 6132.34 | 96.17 | 7.1% | passed |
| bdot_f64_b1024_m4n4k4_canonical_alloc_auto | concrete / allocating / view / canonical-copy | auto | f64 | 1024×4×4×4 | 8 | 8 | 103 | 4442.93 | 50.44 | 1.2% | passed |
| bdot_f64_b1024_m4n4k4_canonical_into_auto | concrete / reused / view / canonical-copy | auto | f64 | 1024×4×4×4 | 1 | 1 | 54 | 15802.35 | 49.07 | 0.5% | passed |
| bdot_f64_b1024_m4n4k4_canonical_into_auto | concrete / reused / view / canonical-copy | auto | f64 | 1024×4×4×4 | 4 | 4 | 102 | 6120.06 | 19.55 | 0.6% | passed |
| bdot_f64_b1024_m4n4k4_canonical_into_auto | concrete / reused / view / canonical-copy | auto | f64 | 1024×4×4×4 | 8 | 8 | 110 | 4456.30 | 43.85 | 0.7% | passed |
| bdot_f64_b1024_m4n4k4_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 1024×4×4×4 | 1 | 1 | 58 | 10398.03 | 66.84 | 1.2% | passed |
| bdot_f64_b1024_m4n4k4_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 1024×4×4×4 | 4 | 4 | 80 | 4785.25 | 194.74 | 11.8% | passed (NOISY) |
| bdot_f64_b1024_m4n4k4_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 1024×4×4×4 | 8 | 8 | 72 | 3704.47 | 59.21 | 2.7% | passed |
| bdot_f64_b1024_m4n4k4_direct_alloc_backend-outer-min-items-4096 | concrete / allocating / owned / direct | auto+backend(outer_min_items=4096) | f64 | 1024×4×4×4 | 1 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b1024_m4n4k4_direct_alloc_backend-outer-min-items-4096 | concrete / allocating / owned / direct | auto+backend(outer_min_items=4096) | f64 | 1024×4×4×4 | 4 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b1024_m4n4k4_direct_alloc_backend-outer-min-items-4096 | concrete / allocating / owned / direct | auto+backend(outer_min_items=4096) | f64 | 1024×4×4×4 | 8 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b1024_m4n4k4_direct_alloc_forced-outer-parallel | concrete / allocating / owned / direct | forced:OuterParallel | f64 | 1024×4×4×4 | 1 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b1024_m4n4k4_direct_alloc_forced-outer-parallel | concrete / allocating / owned / direct | forced:OuterParallel | f64 | 1024×4×4×4 | 4 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b1024_m4n4k4_direct_alloc_forced-outer-parallel | concrete / allocating / owned / direct | forced:OuterParallel | f64 | 1024×4×4×4 | 8 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b1024_m4n4k4_direct_alloc_forced-provider-items | concrete / allocating / owned / direct | forced:ProviderItems | f64 | 1024×4×4×4 | 1 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b1024_m4n4k4_direct_alloc_forced-provider-items | concrete / allocating / owned / direct | forced:ProviderItems | f64 | 1024×4×4×4 | 4 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b1024_m4n4k4_direct_alloc_forced-provider-items | concrete / allocating / owned / direct | forced:ProviderItems | f64 | 1024×4×4×4 | 8 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b1024_m4n4k4_direct_alloc_forced-sequential | concrete / allocating / owned / direct | forced:Sequential | f64 | 1024×4×4×4 | 1 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b1024_m4n4k4_direct_alloc_forced-sequential | concrete / allocating / owned / direct | forced:Sequential | f64 | 1024×4×4×4 | 4 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b1024_m4n4k4_direct_alloc_forced-sequential | concrete / allocating / owned / direct | forced:Sequential | f64 | 1024×4×4×4 | 8 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b1024_m4n4k4_direct_alloc_forced-whole-batch-vendor | concrete / allocating / owned / direct | forced:WholeBatchVendor | f64 | 1024×4×4×4 | 1 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b1024_m4n4k4_direct_alloc_forced-whole-batch-vendor | concrete / allocating / owned / direct | forced:WholeBatchVendor | f64 | 1024×4×4×4 | 4 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b1024_m4n4k4_direct_alloc_forced-whole-batch-vendor | concrete / allocating / owned / direct | forced:WholeBatchVendor | f64 | 1024×4×4×4 | 8 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b1024_m4n4k4_direct_alloc_scoped-outer-min-items-4096 | concrete / allocating / owned / direct | auto+scoped(outer_min_items=4096) | f64 | 1024×4×4×4 | 1 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b1024_m4n4k4_direct_alloc_scoped-outer-min-items-4096 | concrete / allocating / owned / direct | auto+scoped(outer_min_items=4096) | f64 | 1024×4×4×4 | 4 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b1024_m4n4k4_direct_alloc_scoped-outer-min-items-4096 | concrete / allocating / owned / direct | auto+scoped(outer_min_items=4096) | f64 | 1024×4×4×4 | 8 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b1024_m4n4k4_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 1024×4×4×4 | 1 | 1 | 69 | 11033.25 | 34.49 | 0.3% | passed |
| bdot_f64_b1024_m4n4k4_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 1024×4×4×4 | 4 | 4 | 89 | 4717.09 | 23.19 | 0.4% | passed |
| bdot_f64_b1024_m4n4k4_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 1024×4×4×4 | 8 | 8 | 92 | 3731.59 | 34.24 | 1.6% | passed |
| bdot_f64_b1024_m4n4k4_direct_into_backend-outer-min-items-4096 | concrete / reused / owned / direct | auto+backend(outer_min_items=4096) | f64 | 1024×4×4×4 | 1 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b1024_m4n4k4_direct_into_backend-outer-min-items-4096 | concrete / reused / owned / direct | auto+backend(outer_min_items=4096) | f64 | 1024×4×4×4 | 4 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b1024_m4n4k4_direct_into_backend-outer-min-items-4096 | concrete / reused / owned / direct | auto+backend(outer_min_items=4096) | f64 | 1024×4×4×4 | 8 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b1024_m4n4k4_direct_into_forced-outer-parallel | concrete / reused / owned / direct | forced:OuterParallel | f64 | 1024×4×4×4 | 1 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b1024_m4n4k4_direct_into_forced-outer-parallel | concrete / reused / owned / direct | forced:OuterParallel | f64 | 1024×4×4×4 | 4 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b1024_m4n4k4_direct_into_forced-outer-parallel | concrete / reused / owned / direct | forced:OuterParallel | f64 | 1024×4×4×4 | 8 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b1024_m4n4k4_direct_into_forced-provider-items | concrete / reused / owned / direct | forced:ProviderItems | f64 | 1024×4×4×4 | 1 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b1024_m4n4k4_direct_into_forced-provider-items | concrete / reused / owned / direct | forced:ProviderItems | f64 | 1024×4×4×4 | 4 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b1024_m4n4k4_direct_into_forced-provider-items | concrete / reused / owned / direct | forced:ProviderItems | f64 | 1024×4×4×4 | 8 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b1024_m4n4k4_direct_into_forced-sequential | concrete / reused / owned / direct | forced:Sequential | f64 | 1024×4×4×4 | 1 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b1024_m4n4k4_direct_into_forced-sequential | concrete / reused / owned / direct | forced:Sequential | f64 | 1024×4×4×4 | 4 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b1024_m4n4k4_direct_into_forced-sequential | concrete / reused / owned / direct | forced:Sequential | f64 | 1024×4×4×4 | 8 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b1024_m4n4k4_direct_into_forced-whole-batch-vendor | concrete / reused / owned / direct | forced:WholeBatchVendor | f64 | 1024×4×4×4 | 1 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b1024_m4n4k4_direct_into_forced-whole-batch-vendor | concrete / reused / owned / direct | forced:WholeBatchVendor | f64 | 1024×4×4×4 | 4 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b1024_m4n4k4_direct_into_forced-whole-batch-vendor | concrete / reused / owned / direct | forced:WholeBatchVendor | f64 | 1024×4×4×4 | 8 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b1024_m4n4k4_direct_into_scoped-outer-min-items-4096 | concrete / reused / owned / direct | auto+scoped(outer_min_items=4096) | f64 | 1024×4×4×4 | 1 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b1024_m4n4k4_direct_into_scoped-outer-min-items-4096 | concrete / reused / owned / direct | auto+scoped(outer_min_items=4096) | f64 | 1024×4×4×4 | 4 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b1024_m4n4k4_direct_into_scoped-outer-min-items-4096 | concrete / reused / owned / direct | auto+scoped(outer_min_items=4096) | f64 | 1024×4×4×4 | 8 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b1024_m4n4k4_strided_alloc_auto | concrete / allocating / view / direct-strided | auto | f64 | 1024×4×4×4 | 1 | 1 | 54 | 14720.87 | 53.14 | 1.0% | passed |
| bdot_f64_b1024_m4n4k4_strided_alloc_auto | concrete / allocating / view / direct-strided | auto | f64 | 1024×4×4×4 | 4 | 4 | 94 | 5616.53 | 89.58 | 6.7% | passed |
| bdot_f64_b1024_m4n4k4_strided_alloc_auto | concrete / allocating / view / direct-strided | auto | f64 | 1024×4×4×4 | 8 | 8 | 109 | 4221.90 | 58.45 | 1.2% | passed |
| bdot_f64_b1024_m4n4k4_strided_into_auto | concrete / reused / view / direct-strided | auto | f64 | 1024×4×4×4 | 1 | 1 | 60 | 13524.13 | 37.32 | 0.5% | passed |
| bdot_f64_b1024_m4n4k4_strided_into_auto | concrete / reused / view / direct-strided | auto | f64 | 1024×4×4×4 | 4 | 4 | 96 | 5459.45 | 29.47 | 0.6% | passed |
| bdot_f64_b1024_m4n4k4_strided_into_auto | concrete / reused / view / direct-strided | auto | f64 | 1024×4×4×4 | 8 | 8 | 101 | 4098.71 | 30.31 | 0.7% | passed |
| bdot_f64_b16_m64n64k64_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 16×64×64×64 | 1 | 1 | 12 | 79321.83 | 319.79 | 0.7% | passed |
| bdot_f64_b16_m64n64k64_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 16×64×64×64 | 4 | 4 | 15 | 57038.73 | 1116.07 | 5.1% | passed |
| bdot_f64_b16_m64n64k64_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 16×64×64×64 | 8 | 8 | 16 | 49461.31 | 1072.66 | 1.8% | passed |
| bdot_f64_b16_m64n64k64_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 16×64×64×64 | 1 | 1 | 12 | 66189.67 | 8238.87 | 7.3% | passed |
| bdot_f64_b16_m64n64k64_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 16×64×64×64 | 4 | 4 | 16 | 58365.56 | 1073.91 | 3.6% | passed |
| bdot_f64_b16_m64n64k64_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 16×64×64×64 | 8 | 8 | 17 | 49621.06 | 597.88 | 1.7% | passed |
| bdot_f64_b256_m4n4k4_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 256×4×4×4 | 1 | 1 | 199 | 3096.63 | 18.27 | 0.4% | passed |
| bdot_f64_b256_m4n4k4_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 256×4×4×4 | 4 | 4 | 176 | 3692.52 | 29.83 | 0.8% | passed |
| bdot_f64_b256_m4n4k4_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 256×4×4×4 | 8 | 8 | 149 | 3243.96 | 14.73 | 0.7% | passed |
| bdot_f64_b256_m4n4k4_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 256×4×4×4 | 1 | 1 | 214 | 2977.85 | 14.18 | 1.9% | passed |
| bdot_f64_b256_m4n4k4_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 256×4×4×4 | 4 | 4 | 198 | 3358.49 | 13.57 | 6.6% | passed |
| bdot_f64_b256_m4n4k4_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 256×4×4×4 | 8 | 8 | 192 | 3319.80 | 29.41 | 9.0% | passed |
| bdot_f64_b320_m4n4k4_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 320×4×4×4 | 1 | 1 | 160 | 3622.13 | 29.40 | 1.2% | passed |
| bdot_f64_b320_m4n4k4_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 320×4×4×4 | 4 | 4 | 182 | 3773.59 | 25.32 | 0.5% | passed |
| bdot_f64_b320_m4n4k4_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 320×4×4×4 | 8 | 8 | 144 | 3932.54 | 20.77 | 0.6% | passed |
| bdot_f64_b320_m4n4k4_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 320×4×4×4 | 1 | 1 | 114 | 3791.18 | 14.02 | 1.0% | passed |
| bdot_f64_b320_m4n4k4_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 320×4×4×4 | 4 | 4 | 184 | 3719.23 | 18.11 | 0.4% | passed |
| bdot_f64_b320_m4n4k4_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 320×4×4×4 | 8 | 8 | 183 | 3863.89 | 25.98 | 1.6% | passed |
| bdot_f64_b4096_m4n4k4_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 4096×4×4×4 | 1 | 1 | 20 | 42745.00 | 186.12 | 0.6% | passed |
| bdot_f64_b4096_m4n4k4_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 4096×4×4×4 | 4 | 4 | 65 | 15521.85 | 418.95 | 4.8% | passed |
| bdot_f64_b4096_m4n4k4_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 4096×4×4×4 | 8 | 8 | 85 | 11906.54 | 193.36 | 5.3% | passed |
| bdot_f64_b4096_m4n4k4_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 4096×4×4×4 | 1 | 1 | 22 | 41205.36 | 97.68 | 0.8% | passed |
| bdot_f64_b4096_m4n4k4_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 4096×4×4×4 | 4 | 4 | 49 | 11885.86 | 142.20 | 17.5% | passed (NOISY) |
| bdot_f64_b4096_m4n4k4_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 4096×4×4×4 | 8 | 8 | 53 | 7684.28 | 57.47 | 0.7% | passed |
| bdot_f64_b64_m16n16k16_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 64×16×16×16 | 1 | 1 | 81 | 8541.77 | 51.65 | 0.8% | passed |
| bdot_f64_b64_m16n16k16_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 64×16×16×16 | 4 | 4 | 108 | 4222.58 | 23.84 | 0.3% | passed |
| bdot_f64_b64_m16n16k16_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 64×16×16×16 | 8 | 8 | 126 | 3524.10 | 49.02 | 1.0% | passed |
| bdot_f64_b64_m16n16k16_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 64×16×16×16 | 1 | 1 | 72 | 9915.89 | 37.50 | 0.8% | passed |
| bdot_f64_b64_m16n16k16_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 64×16×16×16 | 4 | 4 | 130 | 4582.94 | 26.01 | 0.7% | passed |
| bdot_f64_b64_m16n16k16_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 64×16×16×16 | 8 | 8 | 128 | 3653.84 | 32.17 | 1.2% | passed |
| bdot_f64_b64_m32n32k32_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 64×32×32×32 | 1 | 1 | 19 | 36060.53 | 1638.89 | 3.8% | passed |
| bdot_f64_b64_m32n32k32_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 64×32×32×32 | 4 | 4 | 17 | 48128.29 | 548.38 | 1.4% | passed |
| bdot_f64_b64_m32n32k32_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 64×32×32×32 | 8 | 8 | 16 | 49442.50 | 1196.28 | 8.0% | passed |
| bdot_f64_b64_m32n32k32_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 64×32×32×32 | 1 | 1 | 23 | 36127.61 | 246.98 | 7.0% | passed |
| bdot_f64_b64_m32n32k32_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 64×32×32×32 | 4 | 4 | 17 | 43381.71 | 4561.24 | 6.7% | passed |
| bdot_f64_b64_m32n32k32_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 64×32×32×32 | 8 | 8 | 17 | 46626.65 | 6335.74 | 10.6% | passed (NOISY) |
| bdot_f64_b64_m4n4k4_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 64×4×4×4 | 1 | 1 | 357 | 1356.08 | 10.81 | 0.8% | passed |
| bdot_f64_b64_m4n4k4_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 64×4×4×4 | 4 | 4 | 286 | 1514.32 | 10.18 | 0.4% | passed |
| bdot_f64_b64_m4n4k4_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 64×4×4×4 | 8 | 8 | 222 | 1543.49 | 16.47 | 0.8% | passed |
| bdot_f64_b64_m4n4k4_direct_alloc_backend-lane-min-work-0 | concrete / allocating / owned / direct | auto+backend(lane_min_work_ns=0) | f64 | 64×4×4×4 | 1 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b64_m4n4k4_direct_alloc_backend-lane-min-work-0 | concrete / allocating / owned / direct | auto+backend(lane_min_work_ns=0) | f64 | 64×4×4×4 | 4 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b64_m4n4k4_direct_alloc_backend-lane-min-work-0 | concrete / allocating / owned / direct | auto+backend(lane_min_work_ns=0) | f64 | 64×4×4×4 | 8 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b64_m4n4k4_direct_alloc_scoped-lane-min-work-0 | concrete / allocating / owned / direct | auto+scoped(lane_min_work_ns=0) | f64 | 64×4×4×4 | 1 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b64_m4n4k4_direct_alloc_scoped-lane-min-work-0 | concrete / allocating / owned / direct | auto+scoped(lane_min_work_ns=0) | f64 | 64×4×4×4 | 4 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b64_m4n4k4_direct_alloc_scoped-lane-min-work-0 | concrete / allocating / owned / direct | auto+scoped(lane_min_work_ns=0) | f64 | 64×4×4×4 | 8 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b64_m4n4k4_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 64×4×4×4 | 1 | 1 | 266 | 1425.13 | 7.85 | 1.3% | passed |
| bdot_f64_b64_m4n4k4_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 64×4×4×4 | 4 | 4 | 325 | 1526.97 | 6.04 | 7.2% | passed |
| bdot_f64_b64_m4n4k4_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 64×4×4×4 | 8 | 8 | 300 | 1558.50 | 8.57 | 2.2% | passed |
| bdot_f64_b64_m4n4k4_direct_into_backend-lane-min-work-0 | concrete / reused / owned / direct | auto+backend(lane_min_work_ns=0) | f64 | 64×4×4×4 | 1 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b64_m4n4k4_direct_into_backend-lane-min-work-0 | concrete / reused / owned / direct | auto+backend(lane_min_work_ns=0) | f64 | 64×4×4×4 | 4 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b64_m4n4k4_direct_into_backend-lane-min-work-0 | concrete / reused / owned / direct | auto+backend(lane_min_work_ns=0) | f64 | 64×4×4×4 | 8 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b64_m4n4k4_direct_into_scoped-lane-min-work-0 | concrete / reused / owned / direct | auto+scoped(lane_min_work_ns=0) | f64 | 64×4×4×4 | 1 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b64_m4n4k4_direct_into_scoped-lane-min-work-0 | concrete / reused / owned / direct | auto+scoped(lane_min_work_ns=0) | f64 | 64×4×4×4 | 4 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b64_m4n4k4_direct_into_scoped-lane-min-work-0 | concrete / reused / owned / direct | auto+scoped(lane_min_work_ns=0) | f64 | 64×4×4×4 | 8 | — | — | — | — | — | unsupported: the batch-policy API was removed in tenferro-rs #2004; only the compiled backend's default policy is |
| bdot_f64_b64_m64n1k64_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 64×64×1×64 | 1 | 1 | 35 | 25048.89 | 187.91 | 0.4% | passed |
| bdot_f64_b64_m64n1k64_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 64×64×1×64 | 4 | 4 | 98 | 6875.71 | 95.63 | 4.9% | passed |
| bdot_f64_b64_m64n1k64_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 64×64×1×64 | 8 | 8 | 130 | 4738.85 | 43.32 | 1.0% | passed |
| bdot_f64_b64_m64n1k64_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 64×64×1×64 | 1 | 1 | 26 | 36514.54 | 165.87 | 0.6% | passed |
| bdot_f64_b64_m64n1k64_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 64×64×1×64 | 4 | 4 | 90 | 8319.22 | 26.88 | 0.4% | passed |
| bdot_f64_b64_m64n1k64_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 64×64×1×64 | 8 | 8 | 95 | 6587.78 | 81.73 | 0.9% | passed |
| bdot_f64_b64_m8n8k8_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 64×8×8×8 | 1 | 1 | 125 | 4442.12 | 27.09 | 0.5% | passed |
| bdot_f64_b64_m8n8k8_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 64×8×8×8 | 4 | 4 | 118 | 3262.25 | 23.43 | 1.0% | passed |
| bdot_f64_b64_m8n8k8_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 64×8×8×8 | 8 | 8 | 76 | 3287.78 | 26.50 | 0.6% | passed |
| bdot_f64_b64_m8n8k8_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 64×8×8×8 | 1 | 1 | 173 | 3011.74 | 12.57 | 1.9% | passed |
| bdot_f64_b64_m8n8k8_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 64×8×8×8 | 4 | 4 | 194 | 2843.50 | 27.94 | 6.6% | passed |
| bdot_f64_b64_m8n8k8_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 64×8×8×8 | 8 | 8 | 181 | 2873.92 | 19.31 | 1.7% | passed |
| beinsum_f64_b1024_m4n4k4_direct_alloc_auto | concrete-einsum / allocating / owned / direct | auto | f64 | 1024×4×4×4 | 1 | 1 | 50 | 12843.20 | 138.95 | 0.9% | passed |
| beinsum_f64_b1024_m4n4k4_direct_alloc_auto | concrete-einsum / allocating / owned / direct | auto | f64 | 1024×4×4×4 | 4 | 4 | 72 | 5717.29 | 97.34 | 1.3% | passed |
| beinsum_f64_b1024_m4n4k4_direct_alloc_auto | concrete-einsum / allocating / owned / direct | auto | f64 | 1024×4×4×4 | 8 | 8 | 77 | 4642.77 | 42.48 | 1.4% | passed |
| beinsum_f64_b1024_m4n4k4_direct_into_auto | concrete-einsum / reused / owned / direct | auto | f64 | 1024×4×4×4 | 1 | 1 | 68 | 10514.22 | 40.00 | 0.7% | passed |
| beinsum_f64_b1024_m4n4k4_direct_into_auto | concrete-einsum / reused / owned / direct | auto | f64 | 1024×4×4×4 | 4 | 4 | 94 | 4894.43 | 25.58 | 0.5% | passed |
| beinsum_f64_b1024_m4n4k4_direct_into_auto | concrete-einsum / reused / owned / direct | auto | f64 | 1024×4×4×4 | 8 | 8 | 109 | 3903.41 | 156.54 | 10.1% | passed (NOISY) |
| beinsum_f64_b1024_m4n4k4_strided_alloc_auto | concrete-einsum / allocating / view / direct-strided | auto | f64 | 1024×4×4×4 | 1 | 1 | 48 | 14980.50 | 68.55 | 0.9% | passed |
| beinsum_f64_b1024_m4n4k4_strided_alloc_auto | concrete-einsum / allocating / view / direct-strided | auto | f64 | 1024×4×4×4 | 4 | 4 | 69 | 6653.84 | 47.70 | 0.5% | passed |
| beinsum_f64_b1024_m4n4k4_strided_alloc_auto | concrete-einsum / allocating / view / direct-strided | auto | f64 | 1024×4×4×4 | 8 | 8 | 66 | 5258.68 | 101.85 | 2.8% | passed |
| beinsum_f64_b1024_m4n4k4_strided_into_auto | concrete-einsum / reused / view / direct-strided | auto | f64 | 1024×4×4×4 | 1 | 1 | 53 | 13990.89 | 58.60 | 0.6% | passed |
| beinsum_f64_b1024_m4n4k4_strided_into_auto | concrete-einsum / reused / view / direct-strided | auto | f64 | 1024×4×4×4 | 4 | 4 | 88 | 5830.07 | 61.43 | 6.3% | passed |
| beinsum_f64_b1024_m4n4k4_strided_into_auto | concrete-einsum / reused / view / direct-strided | auto | f64 | 1024×4×4×4 | 8 | 8 | 96 | 4546.48 | 135.88 | 8.6% | passed |
| chain3_f64_n4_einsum_alloc | concrete-einsum / allocating / owned / direct | auto | f64 | 1×4×4×4 | 1 | 1 | 50 | 11907.82 | 84.95 | 2.0% | passed |
| chain3_f64_n4_einsum_alloc | concrete-einsum / allocating / owned / direct | auto | f64 | 1×4×4×4 | 4 | 4 | 49 | 12305.63 | 110.62 | 0.7% | passed |
| chain3_f64_n4_einsum_alloc | concrete-einsum / allocating / owned / direct | auto | f64 | 1×4×4×4 | 8 | 8 | 41 | 12360.37 | 67.21 | 0.6% | passed |
| chain3_f64_n64_einsum_alloc | concrete-einsum / allocating / owned / direct | auto | f64 | 1×64×64×64 | 1 | 1 | 23 | 22210.13 | 136.09 | 0.6% | passed |
| chain3_f64_n64_einsum_alloc | concrete-einsum / allocating / owned / direct | auto | f64 | 1×64×64×64 | 4 | 4 | 24 | 21361.46 | 131.29 | 8.5% | passed |
| chain3_f64_n64_einsum_alloc | concrete-einsum / allocating / owned / direct | auto | f64 | 1×64×64×64 | 8 | 8 | 18 | 20862.06 | 320.06 | 1.0% | passed |
| hadamard_f64_m256n256_dot_alloc | concrete / allocating / owned / direct | auto | f64 | 1×256×256×1 | 1 | 1 | 61 | 13932.30 | 276.02 | 7.1% | passed |
| hadamard_f64_m256n256_dot_alloc | concrete / allocating / owned / direct | auto | f64 | 1×256×256×1 | 4 | 4 | 86 | 10282.85 | 1208.56 | 11.6% | passed (NOISY) |
| hadamard_f64_m256n256_dot_alloc | concrete / allocating / owned / direct | auto | f64 | 1×256×256×1 | 8 | 8 | 92 | 9770.90 | 1255.90 | 14.6% | passed (NOISY) |
| hadamard_f64_m256n256_einsum_alloc | concrete-einsum / allocating / owned / direct | auto | f64 | 1×256×256×1 | 1 | 1 | 27 | 16188.26 | 165.52 | 1.1% | passed |
| hadamard_f64_m256n256_einsum_alloc | concrete-einsum / allocating / owned / direct | auto | f64 | 1×256×256×1 | 4 | 4 | 20 | 9321.55 | 309.10 | 2.3% | passed |
| hadamard_f64_m256n256_einsum_alloc | concrete-einsum / allocating / owned / direct | auto | f64 | 1×256×256×1 | 8 | 8 | 28 | 8448.75 | 69.59 | 2.1% | passed |
| hadamard_f64_m64n64_dot_alloc | concrete / allocating / owned / direct | auto | f64 | 1×64×64×1 | 1 | 1 | 328 | 1393.36 | 30.22 | 2.5% | passed |
| hadamard_f64_m64n64_dot_alloc | concrete / allocating / owned / direct | auto | f64 | 1×64×64×1 | 4 | 4 | 292 | 1511.20 | 25.39 | 1.7% | passed |
| hadamard_f64_m64n64_dot_alloc | concrete / allocating / owned / direct | auto | f64 | 1×64×64×1 | 8 | 8 | 215 | 1490.53 | 26.14 | 16.0% | passed (NOISY) |
| hadamard_f64_m64n64_einsum_alloc | concrete-einsum / allocating / owned / direct | auto | f64 | 1×64×64×1 | 1 | 1 | 120 | 5436.40 | 17.74 | 3.1% | passed |
| hadamard_f64_m64n64_einsum_alloc | concrete-einsum / allocating / owned / direct | auto | f64 | 1×64×64×1 | 4 | 4 | 113 | 5492.20 | 38.39 | 2.4% | passed |
| hadamard_f64_m64n64_einsum_alloc | concrete-einsum / allocating / owned / direct | auto | f64 | 1×64×64×1 | 8 | 8 | 114 | 5387.52 | 45.39 | 2.2% | passed |

## Whole shape-sequence public-call diagnostics

One sample is the entire ordered sequence, with required planning/cache lookup inside the clock. Inputs, views, wrapping, bindings and retention containers are prepared first; outputs survive clock stop. The initialization pass and warmups are separate. Exact keys and ordering for every pass are in the raw row. Cold mode clears only the declared eager extension caches outside each sequence; it does not bypass lookup or retention. Capacity thrash bounds that store to one entry with four revisited keys. Concrete and eager three-operand streams are distinct workloads.

| Case | Provider | Threads | Calls/sequence | Median sequence ms | IQR ms | p90 ms | Maximum ms | CoV | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| stream_f64_fixed_len32_einsum_alloc | faer | 1 | 32 | 0.05 | 0.00 | 0.046 | 0.047 | 0.5% | passed |
| stream_f64_mixed_len32_einsum_alloc | faer | 1 | 32 | 0.05 | 0.00 | 0.047 | 0.052 | 2.9% | passed |
| stream_f64_fresh_len32_einsum_alloc | faer | 1 | 32 | 0.09 | 0.00 | 0.098 | 0.104 | 3.4% | passed |
| stream_f64_strides_len32_einsum_alloc | faer | 1 | 32 | 0.08 | 0.00 | 0.081 | 0.084 | 1.4% | passed |
| eager_stream_f64_fixed_len128_einsum3_alloc | faer | 1 | 128 | 0.53 | 0.01 | 0.540 | 0.544 | 1.6% | passed |
| eager_stream_f64_mixed_len128_einsum3_alloc | faer | 1 | 128 | 0.51 | 0.02 | 0.529 | 0.533 | 1.7% | passed |
| eager_stream_f64_fresh_len128_einsum3_alloc | faer | 1 | 128 | 2.20 | 0.04 | 2.252 | 2.263 | 1.2% | passed |
| eager_stream_f64_strides_len128_einsum3_alloc | faer | 1 | 128 | 0.67 | 0.01 | 0.681 | 0.685 | 1.2% | passed |
| eager_stream_f64_thrash_len128_einsum3_alloc | faer | 1 | 128 | 2.02 | 0.01 | 2.028 | 2.036 | 0.4% | passed |
| eager_stream_f64_cold_len128_einsum3_alloc | faer | 1 | 128 | 0.52 | 0.01 | 0.524 | 0.528 | 1.0% | passed |
| stream_f64_fixed_len32_einsum_alloc | faer | 4 | 32 | 0.05 | 0.00 | 0.051 | 0.053 | 1.6% | passed |
| stream_f64_mixed_len32_einsum_alloc | faer | 4 | 32 | 0.05 | 0.00 | 0.051 | 0.051 | 0.6% | passed |
| stream_f64_fresh_len32_einsum_alloc | faer | 4 | 32 | 0.10 | 0.00 | 0.101 | 0.101 | 2.3% | passed |
| stream_f64_strides_len32_einsum_alloc | faer | 4 | 32 | 0.08 | 0.00 | 0.085 | 0.086 | 0.8% | passed |
| eager_stream_f64_fixed_len128_einsum3_alloc | faer | 4 | 128 | 0.61 | 0.03 | 0.861 | 1.090 | 23.9% | passed (NOISY; inconclusive) |
| eager_stream_f64_mixed_len128_einsum3_alloc | faer | 4 | 128 | 0.61 | 0.04 | 0.651 | 0.655 | 4.6% | passed |
| eager_stream_f64_fresh_len128_einsum3_alloc | faer | 4 | 128 | 2.31 | 0.03 | 2.394 | 3.150 | 9.2% | passed |
| eager_stream_f64_strides_len128_einsum3_alloc | faer | 4 | 128 | 0.73 | 0.02 | 0.757 | 0.763 | 2.4% | passed |
| eager_stream_f64_thrash_len128_einsum3_alloc | faer | 4 | 128 | 2.13 | 0.04 | 2.156 | 2.382 | 3.4% | passed |
| eager_stream_f64_cold_len128_einsum3_alloc | faer | 4 | 128 | 0.64 | 0.04 | 0.655 | 0.658 | 4.1% | passed |
| stream_f64_fixed_len32_einsum_alloc | faer | 8 | 32 | 0.05 | 0.00 | 0.052 | 0.054 | 1.4% | passed |
| stream_f64_mixed_len32_einsum_alloc | faer | 8 | 32 | 0.05 | 0.00 | 0.055 | 0.055 | 1.5% | passed |
| stream_f64_fresh_len32_einsum_alloc | faer | 8 | 32 | 0.10 | 0.00 | 0.105 | 0.106 | 1.8% | passed |
| stream_f64_strides_len32_einsum_alloc | faer | 8 | 32 | 0.09 | 0.00 | 0.090 | 0.092 | 1.0% | passed |
| eager_stream_f64_fixed_len128_einsum3_alloc | faer | 8 | 128 | 0.67 | 0.03 | 0.683 | 0.688 | 2.3% | passed |
| eager_stream_f64_mixed_len128_einsum3_alloc | faer | 8 | 128 | 0.65 | 0.01 | 0.658 | 0.667 | 1.8% | passed |
| eager_stream_f64_fresh_len128_einsum3_alloc | faer | 8 | 128 | 2.27 | 0.04 | 2.320 | 2.562 | 3.4% | passed |
| eager_stream_f64_strides_len128_einsum3_alloc | faer | 8 | 128 | 0.73 | 0.03 | 0.977 | 1.226 | 19.8% | passed (NOISY; inconclusive) |
| eager_stream_f64_thrash_len128_einsum3_alloc | faer | 8 | 128 | 2.15 | 0.02 | 2.164 | 2.169 | 0.6% | passed |
| eager_stream_f64_cold_len128_einsum3_alloc | faer | 8 | 128 | 0.62 | 0.04 | 0.655 | 0.658 | 4.4% | passed |

### Separate-process cache observations

Public EagerRuntime extension-store counters only. Provider GEMM-analysis/indexed-plan caches and runtime prepared caches are outside this scope. No public plan-build counter exists; lookup misses are not treated as builds. These processes collect no latency samples. Hits/misses/evictions are measured-pass deltas; retained bytes are a logical estimate, not process RSS.

| Case | Threads | Hits | Misses | Evictions | Final entries | Final retained bytes | Builds | Status |
|---|---:|---:|---:|---:|---:|---:|---|---|
| eager_stream_f64_fixed_len128_einsum3_alloc | 1 | 1920 | 0 | 0 | 1 | 1448 | unavailable | passed |
| eager_stream_f64_mixed_len128_einsum3_alloc | 1 | 1920 | 0 | 0 | 4 | 5792 | unavailable | passed |
| eager_stream_f64_fresh_len128_einsum3_alloc | 1 | 0 | 1920 | 1920 | 256 | 370688 | unavailable | passed |
| eager_stream_f64_strides_len128_einsum3_alloc | 1 | 1920 | 0 | 0 | 1 | 1448 | unavailable | passed |
| eager_stream_f64_thrash_len128_einsum3_alloc | 1 | 0 | 1920 | 1920 | 1 | 1448 | unavailable | passed |
| eager_stream_f64_cold_len128_einsum3_alloc | 1 | 1905 | 15 | 0 | 1 | 1448 | unavailable | passed |
| eager_stream_f64_fixed_len128_einsum3_alloc | 4 | 1920 | 0 | 0 | 1 | 1448 | unavailable | passed |
| eager_stream_f64_mixed_len128_einsum3_alloc | 4 | 1920 | 0 | 0 | 4 | 5792 | unavailable | passed |
| eager_stream_f64_fresh_len128_einsum3_alloc | 4 | 0 | 1920 | 1920 | 256 | 370688 | unavailable | passed |
| eager_stream_f64_strides_len128_einsum3_alloc | 4 | 1920 | 0 | 0 | 1 | 1448 | unavailable | passed |
| eager_stream_f64_thrash_len128_einsum3_alloc | 4 | 0 | 1920 | 1920 | 1 | 1448 | unavailable | passed |
| eager_stream_f64_cold_len128_einsum3_alloc | 4 | 1905 | 15 | 0 | 1 | 1448 | unavailable | passed |
| eager_stream_f64_fixed_len128_einsum3_alloc | 8 | 1920 | 0 | 0 | 1 | 1448 | unavailable | passed |
| eager_stream_f64_mixed_len128_einsum3_alloc | 8 | 1920 | 0 | 0 | 4 | 5792 | unavailable | passed |
| eager_stream_f64_fresh_len128_einsum3_alloc | 8 | 0 | 1920 | 1920 | 256 | 370688 | unavailable | passed |
| eager_stream_f64_strides_len128_einsum3_alloc | 8 | 1920 | 0 | 0 | 1 | 1448 | unavailable | passed |
| eager_stream_f64_thrash_len128_einsum3_alloc | 8 | 0 | 1920 | 1920 | 1 | 1448 | unavailable | passed |
| eager_stream_f64_cold_len128_einsum3_alloc | 8 | 1905 | 15 | 0 | 1 | 1448 | unavailable | passed |

Wall observations `wall_collection_t1.json`:
```json
{
  "latency_case_processes_seconds": 15.958240515999933,
  "separate_cache_diagnostics_seconds": 0.28219716499916103,
  "collection_total_seconds": 16.24043779100066
}
```

Wall observations `wall_collection_t4.json`:
```json
{
  "latency_case_processes_seconds": 15.312154112998542,
  "separate_cache_diagnostics_seconds": 0.3301164250005968,
  "collection_total_seconds": 15.642270677999477
}
```

Wall observations `wall_collection_t8.json`:
```json
{
  "latency_case_processes_seconds": 15.212397359000533,
  "separate_cache_diagnostics_seconds": 0.3177647350003099,
  "collection_total_seconds": 15.530162194001605
}
```

Wall observations `wall_command.json`:
```json
{
  "command_seconds_through_collection": 55.765025252,
  "scope": "command startup through collection; excludes report rendering and publication",
  "budget_seconds": 600.0,
  "budget_status": "within_budget"
}
```

Wall observations `wall_phases.json`:
```json
{
  "build_and_checkout_seconds": 0.006349408,
  "validation_metadata_and_collection_seconds": 55.726904428,
  "command_before_report_seconds": 55.733253836
}
```
