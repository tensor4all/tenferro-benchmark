# CPU shared-session matrix results

Raw data and provenance: `data/results/evo2-zen5-16c/cpu/session_matrix/20261221_003158`.

### run_t1

```yaml
timestamp: '2026-12-21T00:31:58Z'
tenferro_rs:
  path: extern/tenferro-rs
  commit: 4a9a7fdca885c1717fdf5a7c7c6246920e796dcd
  dirty: false
  features:
  - native
  resolved_path: /home/shinaoka/work/evo2-refresh-495-527-2026-12-21/checkout/extern/tenferro-rs
harness:
  path: /home/shinaoka/work/evo2-refresh-495-527-2026-12-21/checkout
  commit: 095725c5f9f4898ca9eab0a08d28fd04093d2093
  dirty: false
collection:
  command: 'BENCH_COMMAND_BUDGET_SECONDS=300 BENCHMARK_TARGET_PROFILE=evo2-zen5-16c
    ./scripts/run_cpu_session.sh 1 4 8 '
  effort: standard
  warmups: 3
  runs: 15
  coverage: quick
  manifest_version: 5
  selection_filter: null
  expected_cases: 33
  selected_cases: 33
```

### run_t4

```yaml
timestamp: '2026-12-21T00:32:32Z'
tenferro_rs:
  path: extern/tenferro-rs
  commit: 4a9a7fdca885c1717fdf5a7c7c6246920e796dcd
  dirty: false
  features:
  - native
  resolved_path: /home/shinaoka/work/evo2-refresh-495-527-2026-12-21/checkout/extern/tenferro-rs
harness:
  path: /home/shinaoka/work/evo2-refresh-495-527-2026-12-21/checkout
  commit: 095725c5f9f4898ca9eab0a08d28fd04093d2093
  dirty: false
collection:
  command: 'BENCH_COMMAND_BUDGET_SECONDS=300 BENCHMARK_TARGET_PROFILE=evo2-zen5-16c
    ./scripts/run_cpu_session.sh 1 4 8 '
  effort: standard
  warmups: 3
  runs: 15
  coverage: quick
  manifest_version: 5
  selection_filter: null
  expected_cases: 33
  selected_cases: 33
```

### run_t8

```yaml
timestamp: '2026-12-21T00:33:05Z'
tenferro_rs:
  path: extern/tenferro-rs
  commit: 4a9a7fdca885c1717fdf5a7c7c6246920e796dcd
  dirty: false
  features:
  - native
  resolved_path: /home/shinaoka/work/evo2-refresh-495-527-2026-12-21/checkout/extern/tenferro-rs
harness:
  path: /home/shinaoka/work/evo2-refresh-495-527-2026-12-21/checkout
  commit: 095725c5f9f4898ca9eab0a08d28fd04093d2093
  dirty: false
collection:
  command: 'BENCH_COMMAND_BUDGET_SECONDS=300 BENCHMARK_TARGET_PROFILE=evo2-zen5-16c
    ./scripts/run_cpu_session.sh 1 4 8 '
  effort: standard
  warmups: 3
  runs: 15
  coverage: quick
  manifest_version: 5
  selection_filter: null
  expected_cases: 33
  selected_cases: 33
```

## Case status

- Manifest: `cpu/session_matrix` version 5, coverage `quick`, effort `standard`
- Expected 129, selected 129, executed 129, unsupported 0, failed 0, skipped 0, missing 0, noisy 10.
- Complete: **yes** — only executed cases count as covered; unsupported, skipped, failed, missing and unselected cases never do.

| expected | selected | executed | unsupported | failed | skipped | missing | noisy |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 129 | 129 | 129 | 0 | 0 | 0 | 0 | 10 |

- Noisy: `beinsum_f64_b1024_m4n4k4_direct_alloc_auto[faer]@t1`, `hadamard_f64_m64n64_einsum_alloc[faer]@t1`, `stream_f64_fresh_len32_einsum_alloc[faer]@t1`, `eager_stream_f64_strides_len128_einsum3_alloc[faer]@t1`, `bdot_f64_b1024_m4n4k4_canonical_alloc_auto[faer]@t4`, `matmul_n32_count1024[pytorch]@t8`, `beinsum_f64_b1024_m4n4k4_direct_alloc_auto[faer]@t8`, `bdot_f64_b64_m4n4k4_direct_into_auto[faer]@t8`, `bdot_f64_b16_m64n64k64_direct_alloc_auto[faer]@t8`, `bdot_f64_b1024_m4n4k4_canonical_into_auto[faer]@t8`

## Loop of independent small calls

Each sample executes 1024 independent, distinct f64 matrix pairs; one wall-clock interval covers the whole loop. All inputs, output-container allocation, session entry, and initialization are outside timing. Outputs remain alive until timer stop. Every output is checked after timing (solve uses the residual).

tenferro enters exactly one backend session around all warmups and samples. Accelerate and faer use the same public operations and session scope. With tenferro-rs PR #1796 or later, managed BLAS and faer sessions both reuse the entered executor context. Earlier BLAS revisions included per-operation entry; consult the recorded tenferro commit. ProviderDefaultExclusive describes admission, not per-operation executor entry. The worker count is recorded in each Rust row; tenferro-rs #2004 no longer exposes an execution mode, so a row that records one is historical. 4-thread faer uses tenferro’s Rayon execution domain (inner kernel parallelism, not an outer parallel loop over matrices). PyTorch uses a Python loop over the same inputs, with its thread pools initialized before timing. Its Python dispatch cost is included. These are allocation-returning operations, not batched tensor APIs; the one-operation batched cases below are a different workload.

This independent-call loop lane uses concrete Tensor routes. Borrowed eager-session shape streams are reported separately below. Compiled trace still uses runtime-internal session entry and is not a borrowed-session route.

| Case ID | Operation | Matrix | Operations | Threads | Provider | Route | Execution mode | Median total ms | IQR total ms | Median ns/op | CoV | Check |
|---|---|---|---:|---:|---|---|---|---:|---:|---:|---:|---|
| matmul_n16_count1024 | matmul | n16 | 1024 | 1 | faer | shared-session | not applicable | 1.38 | 0.00 | 1347.66 | 0.2% | passed |
| matmul_n16_count1024 | matmul | n16 | 1024 | 1 | pytorch | shared-session | not applicable | 2.02 | 0.02 | 1972.66 | 4.8% | passed |
| matmul_n16_count1024 | matmul | n16 | 1024 | 4 | faer | shared-session | not applicable | 1.69 | 0.00 | 1650.39 | 0.2% | passed |
| matmul_n16_count1024 | matmul | n16 | 1024 | 4 | pytorch | shared-session | not applicable | 2.06 | 0.01 | 2011.72 | 0.9% | passed |
| matmul_n16_count1024 | matmul | n16 | 1024 | 8 | faer | shared-session | not applicable | 1.70 | 0.01 | 1660.16 | 0.6% | passed |
| matmul_n16_count1024 | matmul | n16 | 1024 | 8 | pytorch | shared-session | not applicable | 2.05 | 0.01 | 2001.95 | 3.9% | passed |
| matmul_n2_count1024 | matmul | n2 | 1024 | 1 | faer | shared-session | not applicable | 1.09 | 0.00 | 1064.45 | 0.3% | passed |
| matmul_n2_count1024 | matmul | n2 | 1024 | 1 | pytorch | shared-session | not applicable | 1.27 | 0.01 | 1240.23 | 1.7% | passed |
| matmul_n2_count1024 | matmul | n2 | 1024 | 4 | faer | shared-session | not applicable | 1.42 | 0.01 | 1386.72 | 1.2% | passed |
| matmul_n2_count1024 | matmul | n2 | 1024 | 4 | pytorch | shared-session | not applicable | 1.33 | 0.01 | 1298.83 | 0.4% | passed |
| matmul_n2_count1024 | matmul | n2 | 1024 | 8 | faer | shared-session | not applicable | 1.45 | 0.00 | 1416.02 | 0.9% | passed |
| matmul_n2_count1024 | matmul | n2 | 1024 | 8 | pytorch | shared-session | not applicable | 1.33 | 0.00 | 1298.83 | 0.3% | passed |
| matmul_n32_count1024 | matmul | n32 | 1024 | 1 | faer | shared-session | not applicable | 2.82 | 0.01 | 2753.91 | 0.6% | passed |
| matmul_n32_count1024 | matmul | n32 | 1024 | 1 | pytorch | shared-session | not applicable | 5.60 | 0.12 | 5468.75 | 2.6% | passed |
| matmul_n32_count1024 | matmul | n32 | 1024 | 4 | faer | shared-session | not applicable | 6.06 | 0.06 | 5917.97 | 0.9% | passed |
| matmul_n32_count1024 | matmul | n32 | 1024 | 4 | pytorch | shared-session | not applicable | 5.62 | 0.01 | 5488.28 | 0.4% | passed |
| matmul_n32_count1024 | matmul | n32 | 1024 | 8 | faer | shared-session | not applicable | 6.05 | 0.10 | 5908.20 | 0.9% | passed |
| matmul_n32_count1024 | matmul | n32 | 1024 | 8 | pytorch | shared-session | not applicable | 5.54 | 2.71 | 5410.16 | 31.6% | passed |
| matmul_n4_count1024 | matmul | n4 | 1024 | 1 | faer | shared-session | not applicable | 1.16 | 0.00 | 1132.81 | 0.3% | passed |
| matmul_n4_count1024 | matmul | n4 | 1024 | 1 | pytorch | shared-session | not applicable | 1.26 | 0.01 | 1230.47 | 0.4% | passed |
| matmul_n4_count1024 | matmul | n4 | 1024 | 4 | faer | shared-session | not applicable | 1.46 | 0.01 | 1425.78 | 1.0% | passed |
| matmul_n4_count1024 | matmul | n4 | 1024 | 4 | pytorch | shared-session | not applicable | 1.29 | 0.01 | 1259.77 | 0.6% | passed |
| matmul_n4_count1024 | matmul | n4 | 1024 | 8 | faer | shared-session | not applicable | 1.50 | 0.00 | 1464.84 | 0.9% | passed |
| matmul_n4_count1024 | matmul | n4 | 1024 | 8 | pytorch | shared-session | not applicable | 1.27 | 0.00 | 1240.23 | 0.6% | passed |
| matmul_n8_count1024 | matmul | n8 | 1024 | 1 | faer | shared-session | not applicable | 1.26 | 0.01 | 1230.47 | 5.9% | passed |
| matmul_n8_count1024 | matmul | n8 | 1024 | 1 | pytorch | shared-session | not applicable | 1.37 | 0.01 | 1337.89 | 0.8% | passed |
| matmul_n8_count1024 | matmul | n8 | 1024 | 4 | faer | shared-session | not applicable | 1.54 | 0.00 | 1503.91 | 0.1% | passed |
| matmul_n8_count1024 | matmul | n8 | 1024 | 4 | pytorch | shared-session | not applicable | 1.37 | 0.01 | 1337.89 | 3.0% | passed |
| matmul_n8_count1024 | matmul | n8 | 1024 | 8 | faer | shared-session | not applicable | 1.60 | 0.00 | 1562.50 | 0.8% | passed |
| matmul_n8_count1024 | matmul | n8 | 1024 | 8 | pytorch | shared-session | not applicable | 1.38 | 0.01 | 1347.66 | 0.7% | passed |
| solve_n16_count1024 | solve | n16 | 1024 | 1 | faer | shared-session | not applicable | 3.59 | 0.01 | 3505.86 | 0.2% | passed |
| solve_n16_count1024 | solve | n16 | 1024 | 1 | pytorch | shared-session | not applicable | 14.27 | 0.09 | 13935.55 | 0.6% | passed |
| solve_n16_count1024 | solve | n16 | 1024 | 4 | faer | shared-session | not applicable | 3.91 | 0.00 | 3818.36 | 0.1% | passed |
| solve_n16_count1024 | solve | n16 | 1024 | 4 | pytorch | shared-session | not applicable | 14.53 | 0.04 | 14189.45 | 0.3% | passed |
| solve_n16_count1024 | solve | n16 | 1024 | 8 | faer | shared-session | not applicable | 4.03 | 0.00 | 3935.55 | 0.3% | passed |
| solve_n16_count1024 | solve | n16 | 1024 | 8 | pytorch | shared-session | not applicable | 14.42 | 0.21 | 14082.03 | 0.9% | passed |
| solve_n2_count1024 | solve | n2 | 1024 | 1 | faer | shared-session | not applicable | 1.44 | 0.00 | 1406.25 | 0.3% | passed |
| solve_n2_count1024 | solve | n2 | 1024 | 1 | pytorch | shared-session | not applicable | 11.46 | 0.04 | 11191.41 | 0.3% | passed |
| solve_n2_count1024 | solve | n2 | 1024 | 4 | faer | shared-session | not applicable | 1.80 | 0.00 | 1757.81 | 2.5% | passed |
| solve_n2_count1024 | solve | n2 | 1024 | 4 | pytorch | shared-session | not applicable | 11.65 | 0.05 | 11376.95 | 0.6% | passed |
| solve_n2_count1024 | solve | n2 | 1024 | 8 | faer | shared-session | not applicable | 1.90 | 0.02 | 1855.47 | 0.8% | passed |
| solve_n2_count1024 | solve | n2 | 1024 | 8 | pytorch | shared-session | not applicable | 11.42 | 0.05 | 11152.34 | 0.4% | passed |
| solve_n32_count1024 | solve | n32 | 1024 | 1 | faer | shared-session | not applicable | 9.79 | 0.15 | 9560.55 | 1.3% | passed |
| solve_n32_count1024 | solve | n32 | 1024 | 1 | pytorch | shared-session | not applicable | 26.25 | 0.05 | 25634.77 | 0.2% | passed |
| solve_n32_count1024 | solve | n32 | 1024 | 4 | faer | shared-session | not applicable | 13.26 | 0.15 | 12949.22 | 0.8% | passed |
| solve_n32_count1024 | solve | n32 | 1024 | 4 | pytorch | shared-session | not applicable | 24.03 | 0.15 | 23466.80 | 0.7% | passed |
| solve_n32_count1024 | solve | n32 | 1024 | 8 | faer | shared-session | not applicable | 13.53 | 0.15 | 13212.89 | 0.7% | passed |
| solve_n32_count1024 | solve | n32 | 1024 | 8 | pytorch | shared-session | not applicable | 23.74 | 0.08 | 23183.59 | 0.7% | passed |
| solve_n4_count1024 | solve | n4 | 1024 | 1 | faer | shared-session | not applicable | 1.58 | 0.00 | 1542.97 | 0.3% | passed |
| solve_n4_count1024 | solve | n4 | 1024 | 1 | pytorch | shared-session | not applicable | 11.89 | 0.07 | 11611.33 | 0.4% | passed |
| solve_n4_count1024 | solve | n4 | 1024 | 4 | faer | shared-session | not applicable | 1.92 | 0.00 | 1875.00 | 0.2% | passed |
| solve_n4_count1024 | solve | n4 | 1024 | 4 | pytorch | shared-session | not applicable | 11.67 | 0.04 | 11396.48 | 0.3% | passed |
| solve_n4_count1024 | solve | n4 | 1024 | 8 | faer | shared-session | not applicable | 2.02 | 0.01 | 1972.66 | 0.5% | passed |
| solve_n4_count1024 | solve | n4 | 1024 | 8 | pytorch | shared-session | not applicable | 11.86 | 0.03 | 11582.03 | 0.2% | passed |
| solve_n8_count1024 | solve | n8 | 1024 | 1 | faer | shared-session | not applicable | 2.13 | 0.01 | 2080.08 | 0.9% | passed |
| solve_n8_count1024 | solve | n8 | 1024 | 1 | pytorch | shared-session | not applicable | 12.31 | 0.06 | 12021.48 | 0.4% | passed |
| solve_n8_count1024 | solve | n8 | 1024 | 4 | faer | shared-session | not applicable | 2.42 | 0.00 | 2363.28 | 0.4% | passed |
| solve_n8_count1024 | solve | n8 | 1024 | 4 | pytorch | shared-session | not applicable | 12.42 | 0.06 | 12128.91 | 0.3% | passed |
| solve_n8_count1024 | solve | n8 | 1024 | 8 | faer | shared-session | not applicable | 2.61 | 0.01 | 2548.83 | 0.3% | passed |
| solve_n8_count1024 | solve | n8 | 1024 | 8 | pytorch | shared-session | not applicable | 12.48 | 0.16 | 12187.50 | 0.7% | passed |

## One-operation batched routes (tenferro-rs #1946 B2)

One public call per operation; many operations per wall-clock interval (calibrated toward the suite `min_runtime_ms`, bounded to 64 MiB of retained outputs); one entered backend session around warmup, calibration and all samples. tenferro-rs #2004 removed the batch-policy API, so cases whose manifest policy is an override report `unsupported` instead of being measured with the compiled backend default, and the batched and stream cases are declared for the faer provider, so a build without it reports them `unsupported` too. Allocating routes include their intrinsic output allocation; `_into` routes reuse one destination allocated outside timing. Inputs, views, the first validated call and all numerical checks are outside timing. Route columns come from the case manifest, never from timing. NOISY (CoV > 10%) is descriptive only.

| Case ID | Route (path / output / repr / layout) | Policy | Dtype | Batch×m×n×k | Threads | Workers | Ops/sample | Median ns/op | IQR ns/op | CoV | Status |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| bdot_f64_b1024_m4n4k4_canonical_alloc_auto | concrete / allocating / view / canonical-copy | auto | f64 | 1024×4×4×4 | 1 | 1 | 28 | 26255.29 | 100.38 | 1.3% | passed |
| bdot_f64_b1024_m4n4k4_canonical_alloc_auto | concrete / allocating / view / canonical-copy | auto | f64 | 1024×4×4×4 | 4 | 4 | 55 | 11893.82 | 70.19 | 18.5% | passed (NOISY) |
| bdot_f64_b1024_m4n4k4_canonical_alloc_auto | concrete / allocating / view / canonical-copy | auto | f64 | 1024×4×4×4 | 8 | 8 | 66 | 8777.61 | 116.13 | 0.9% | passed |
| bdot_f64_b1024_m4n4k4_canonical_into_auto | concrete / reused / view / canonical-copy | auto | f64 | 1024×4×4×4 | 1 | 1 | 35 | 25434.37 | 102.59 | 1.5% | passed |
| bdot_f64_b1024_m4n4k4_canonical_into_auto | concrete / reused / view / canonical-copy | auto | f64 | 1024×4×4×4 | 4 | 4 | 63 | 11210.92 | 49.44 | 0.5% | passed |
| bdot_f64_b1024_m4n4k4_canonical_into_auto | concrete / reused / view / canonical-copy | auto | f64 | 1024×4×4×4 | 8 | 8 | 71 | 8401.72 | 127.24 | 11.4% | passed (NOISY) |
| bdot_f64_b1024_m4n4k4_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 1024×4×4×4 | 1 | 1 | 43 | 18181.53 | 46.51 | 0.3% | passed |
| bdot_f64_b1024_m4n4k4_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 1024×4×4×4 | 4 | 4 | 60 | 9490.38 | 83.17 | 0.5% | passed |
| bdot_f64_b1024_m4n4k4_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 1024×4×4×4 | 8 | 8 | 69 | 7563.68 | 60.65 | 6.4% | passed |
| bdot_f64_b1024_m4n4k4_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 1024×4×4×4 | 1 | 1 | 44 | 18418.52 | 35.00 | 0.3% | passed |
| bdot_f64_b1024_m4n4k4_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 1024×4×4×4 | 4 | 4 | 68 | 8882.07 | 71.69 | 0.5% | passed |
| bdot_f64_b1024_m4n4k4_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 1024×4×4×4 | 8 | 8 | 78 | 7126.45 | 84.99 | 1.3% | passed |
| bdot_f64_b16_m64n64k64_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 16×64×64×64 | 1 | 1 | 8 | 105045.50 | 233.06 | 0.2% | passed |
| bdot_f64_b16_m64n64k64_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 16×64×64×64 | 4 | 4 | 13 | 43401.77 | 451.15 | 0.7% | passed |
| bdot_f64_b16_m64n64k64_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 16×64×64×64 | 8 | 8 | 20 | 33808.95 | 529.00 | 11.0% | passed (NOISY) |
| bdot_f64_b16_m64n64k64_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 16×64×64×64 | 1 | 1 | 9 | 104049.00 | 184.39 | 0.2% | passed |
| bdot_f64_b16_m64n64k64_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 16×64×64×64 | 4 | 4 | 14 | 43232.21 | 273.50 | 0.5% | passed |
| bdot_f64_b16_m64n64k64_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 16×64×64×64 | 8 | 8 | 20 | 31845.55 | 170.97 | 0.9% | passed |
| bdot_f64_b64_m4n4k4_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 64×4×4×4 | 1 | 1 | 196 | 2336.56 | 27.12 | 3.3% | passed |
| bdot_f64_b64_m4n4k4_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 64×4×4×4 | 4 | 4 | 192 | 2549.09 | 18.64 | 0.4% | passed |
| bdot_f64_b64_m4n4k4_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 64×4×4×4 | 8 | 8 | 185 | 2592.25 | 8.57 | 2.8% | passed |
| bdot_f64_b64_m4n4k4_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 64×4×4×4 | 1 | 1 | 248 | 2015.71 | 25.34 | 3.2% | passed |
| bdot_f64_b64_m4n4k4_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 64×4×4×4 | 4 | 4 | 226 | 2390.63 | 27.06 | 1.3% | passed |
| bdot_f64_b64_m4n4k4_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 64×4×4×4 | 8 | 8 | 236 | 2336.03 | 14.68 | 12.1% | passed (NOISY) |
| bdot_f64_b64_m64n1k64_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 64×64×1×64 | 1 | 1 | 23 | 43552.13 | 101.30 | 1.4% | passed |
| bdot_f64_b64_m64n1k64_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 64×64×1×64 | 4 | 4 | 51 | 12922.92 | 156.46 | 0.8% | passed |
| bdot_f64_b64_m64n1k64_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 64×64×1×64 | 8 | 8 | 71 | 9268.59 | 52.05 | 0.6% | passed |
| bdot_f64_b64_m64n1k64_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 64×64×1×64 | 1 | 1 | 21 | 45716.19 | 286.21 | 1.5% | passed |
| bdot_f64_b64_m64n1k64_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 64×64×1×64 | 4 | 4 | 59 | 12701.14 | 31.61 | 0.4% | passed |
| bdot_f64_b64_m64n1k64_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 64×64×1×64 | 8 | 8 | 71 | 10605.45 | 94.64 | 0.6% | passed |
| beinsum_f64_b1024_m4n4k4_direct_alloc_auto | concrete-einsum / allocating / owned / direct | auto | f64 | 1024×4×4×4 | 1 | 1 | 34 | 20927.00 | 169.26 | 11.2% | passed (NOISY) |
| beinsum_f64_b1024_m4n4k4_direct_alloc_auto | concrete-einsum / allocating / owned / direct | auto | f64 | 1024×4×4×4 | 4 | 4 | 48 | 10889.04 | 83.11 | 0.6% | passed |
| beinsum_f64_b1024_m4n4k4_direct_alloc_auto | concrete-einsum / allocating / owned / direct | auto | f64 | 1024×4×4×4 | 8 | 8 | 51 | 9055.02 | 116.07 | 14.7% | passed (NOISY) |
| beinsum_f64_b1024_m4n4k4_direct_into_auto | concrete-einsum / reused / owned / direct | auto | f64 | 1024×4×4×4 | 1 | 1 | 40 | 19569.40 | 60.25 | 0.3% | passed |
| beinsum_f64_b1024_m4n4k4_direct_into_auto | concrete-einsum / reused / owned / direct | auto | f64 | 1024×4×4×4 | 4 | 4 | 59 | 9461.92 | 43.21 | 1.2% | passed |
| beinsum_f64_b1024_m4n4k4_direct_into_auto | concrete-einsum / reused / owned / direct | auto | f64 | 1024×4×4×4 | 8 | 8 | 67 | 7835.43 | 77.16 | 0.9% | passed |
| chain3_f64_n4_einsum_alloc | concrete-einsum / allocating / owned / direct | auto | f64 | 1×4×4×4 | 1 | 1 | 29 | 19755.62 | 349.64 | 5.7% | passed |
| chain3_f64_n4_einsum_alloc | concrete-einsum / allocating / owned / direct | auto | f64 | 1×4×4×4 | 4 | 4 | 31 | 19670.71 | 277.73 | 4.6% | passed |
| chain3_f64_n4_einsum_alloc | concrete-einsum / allocating / owned / direct | auto | f64 | 1×4×4×4 | 8 | 8 | 32 | 20002.50 | 191.56 | 4.3% | passed |
| hadamard_f64_m64n64_dot_alloc | concrete / allocating / owned / direct | auto | f64 | 1×64×64×1 | 1 | 1 | 196 | 2329.32 | 20.54 | 0.9% | passed |
| hadamard_f64_m64n64_dot_alloc | concrete / allocating / owned / direct | auto | f64 | 1×64×64×1 | 4 | 4 | 190 | 2569.61 | 25.71 | 0.9% | passed |
| hadamard_f64_m64n64_dot_alloc | concrete / allocating / owned / direct | auto | f64 | 1×64×64×1 | 8 | 8 | 209 | 2542.75 | 24.59 | 1.9% | passed |
| hadamard_f64_m64n64_einsum_alloc | concrete-einsum / allocating / owned / direct | auto | f64 | 1×64×64×1 | 1 | 1 | 70 | 8832.30 | 75.57 | 13.6% | passed (NOISY) |
| hadamard_f64_m64n64_einsum_alloc | concrete-einsum / allocating / owned / direct | auto | f64 | 1×64×64×1 | 4 | 4 | 67 | 8819.57 | 112.52 | 3.3% | passed |
| hadamard_f64_m64n64_einsum_alloc | concrete-einsum / allocating / owned / direct | auto | f64 | 1×64×64×1 | 8 | 8 | 69 | 8828.86 | 82.09 | 3.6% | passed |

## Whole shape-sequence public-call diagnostics

One sample is the entire ordered sequence, with required planning/cache lookup inside the clock. Inputs, views, wrapping, bindings and retention containers are prepared first; outputs survive clock stop. The initialization pass and warmups are separate. Exact keys and ordering for every pass are in the raw row. Cold mode clears only the declared eager extension caches outside each sequence; it does not bypass lookup or retention. Capacity thrash bounds that store to one entry with four revisited keys. Concrete and eager three-operand streams are distinct workloads.

| Case | Provider | Threads | Calls/sequence | Median sequence ms | IQR ms | p90 ms | Maximum ms | CoV | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| stream_f64_fixed_len32_einsum_alloc | faer | 1 | 32 | 0.08 | 0.00 | 0.078 | 0.079 | 1.0% | passed |
| stream_f64_mixed_len32_einsum_alloc | faer | 1 | 32 | 0.08 | 0.00 | 0.084 | 0.089 | 2.7% | passed |
| stream_f64_fresh_len32_einsum_alloc | faer | 1 | 32 | 0.17 | 0.00 | 0.196 | 0.250 | 13.0% | passed (NOISY; inconclusive) |
| stream_f64_strides_len32_einsum_alloc | faer | 1 | 32 | 0.14 | 0.00 | 0.147 | 0.158 | 2.9% | passed |
| eager_stream_f64_fixed_len128_einsum3_alloc | faer | 1 | 128 | 0.68 | 0.02 | 0.702 | 0.769 | 4.6% | passed |
| eager_stream_f64_mixed_len128_einsum3_alloc | faer | 1 | 128 | 0.87 | 0.07 | 0.879 | 0.937 | 7.9% | passed |
| eager_stream_f64_fresh_len128_einsum3_alloc | faer | 1 | 128 | 3.33 | 0.10 | 3.574 | 3.627 | 3.3% | passed |
| eager_stream_f64_strides_len128_einsum3_alloc | faer | 1 | 128 | 0.93 | 0.01 | 1.068 | 1.357 | 12.3% | passed (NOISY; inconclusive) |
| stream_f64_fixed_len32_einsum_alloc | faer | 4 | 32 | 0.09 | 0.00 | 0.090 | 0.090 | 1.6% | passed |
| stream_f64_mixed_len32_einsum_alloc | faer | 4 | 32 | 0.09 | 0.00 | 0.091 | 0.093 | 2.2% | passed |
| stream_f64_fresh_len32_einsum_alloc | faer | 4 | 32 | 0.18 | 0.01 | 0.192 | 0.218 | 7.4% | passed |
| stream_f64_strides_len32_einsum_alloc | faer | 4 | 32 | 0.16 | 0.00 | 0.159 | 0.163 | 1.5% | passed |
| eager_stream_f64_fixed_len128_einsum3_alloc | faer | 4 | 128 | 0.76 | 0.04 | 0.799 | 0.810 | 3.8% | passed |
| eager_stream_f64_mixed_len128_einsum3_alloc | faer | 4 | 128 | 0.79 | 0.05 | 0.847 | 0.855 | 4.7% | passed |
| eager_stream_f64_fresh_len128_einsum3_alloc | faer | 4 | 128 | 3.27 | 0.08 | 3.420 | 3.513 | 2.7% | passed |
| eager_stream_f64_strides_len128_einsum3_alloc | faer | 4 | 128 | 1.06 | 0.04 | 1.102 | 1.110 | 2.9% | passed |
| stream_f64_fixed_len32_einsum_alloc | faer | 8 | 32 | 0.09 | 0.00 | 0.090 | 0.091 | 1.6% | passed |
| stream_f64_mixed_len32_einsum_alloc | faer | 8 | 32 | 0.09 | 0.00 | 0.090 | 0.093 | 1.3% | passed |
| stream_f64_fresh_len32_einsum_alloc | faer | 8 | 32 | 0.17 | 0.00 | 0.180 | 0.187 | 2.9% | passed |
| stream_f64_strides_len32_einsum_alloc | faer | 8 | 32 | 0.15 | 0.00 | 0.155 | 0.159 | 1.0% | passed |
| eager_stream_f64_fixed_len128_einsum3_alloc | faer | 8 | 128 | 0.79 | 0.03 | 0.817 | 0.836 | 3.9% | passed |
| eager_stream_f64_mixed_len128_einsum3_alloc | faer | 8 | 128 | 0.80 | 0.05 | 0.837 | 0.896 | 5.0% | passed |
| eager_stream_f64_fresh_len128_einsum3_alloc | faer | 8 | 128 | 3.30 | 0.05 | 3.431 | 3.493 | 2.2% | passed |
| eager_stream_f64_strides_len128_einsum3_alloc | faer | 8 | 128 | 1.08 | 0.03 | 1.094 | 1.098 | 1.8% | passed |

### Separate-process cache observations

Public EagerRuntime extension-store counters only. Provider GEMM-analysis/indexed-plan caches and runtime prepared caches are outside this scope. No public plan-build counter exists; lookup misses are not treated as builds. These processes collect no latency samples. Hits/misses/evictions are measured-pass deltas; retained bytes are a logical estimate, not process RSS.

| Case | Threads | Hits | Misses | Evictions | Final entries | Final retained bytes | Builds | Status |
|---|---:|---:|---:|---:|---:|---:|---|---|
| eager_stream_f64_fixed_len128_einsum3_alloc | 1 | 1920 | 0 | 0 | 1 | 1448 | unavailable | passed |
| eager_stream_f64_mixed_len128_einsum3_alloc | 1 | 1920 | 0 | 0 | 4 | 5792 | unavailable | passed |
| eager_stream_f64_fresh_len128_einsum3_alloc | 1 | 0 | 1920 | 1920 | 256 | 370688 | unavailable | passed |
| eager_stream_f64_strides_len128_einsum3_alloc | 1 | 1920 | 0 | 0 | 1 | 1448 | unavailable | passed |
| eager_stream_f64_fixed_len128_einsum3_alloc | 4 | 1920 | 0 | 0 | 1 | 1448 | unavailable | passed |
| eager_stream_f64_mixed_len128_einsum3_alloc | 4 | 1920 | 0 | 0 | 4 | 5792 | unavailable | passed |
| eager_stream_f64_fresh_len128_einsum3_alloc | 4 | 0 | 1920 | 1920 | 256 | 370688 | unavailable | passed |
| eager_stream_f64_strides_len128_einsum3_alloc | 4 | 1920 | 0 | 0 | 1 | 1448 | unavailable | passed |
| eager_stream_f64_fixed_len128_einsum3_alloc | 8 | 1920 | 0 | 0 | 1 | 1448 | unavailable | passed |
| eager_stream_f64_mixed_len128_einsum3_alloc | 8 | 1920 | 0 | 0 | 4 | 5792 | unavailable | passed |
| eager_stream_f64_fresh_len128_einsum3_alloc | 8 | 0 | 1920 | 1920 | 256 | 370688 | unavailable | passed |
| eager_stream_f64_strides_len128_einsum3_alloc | 8 | 1920 | 0 | 0 | 1 | 1448 | unavailable | passed |

Wall observations `wall_collection_t1.json`:
```json
{
  "latency_case_processes_seconds": 27.96020465006586,
  "separate_cache_diagnostics_seconds": 0.1874733460135758,
  "collection_total_seconds": 28.14767815603409
}
```

Wall observations `wall_collection_t4.json`:
```json
{
  "latency_case_processes_seconds": 26.53461333492305,
  "separate_cache_diagnostics_seconds": 0.1885038249893114,
  "collection_total_seconds": 26.723117350018583
}
```

Wall observations `wall_collection_t8.json`:
```json
{
  "latency_case_processes_seconds": 26.529147007968277,
  "separate_cache_diagnostics_seconds": 0.19085221202112734,
  "collection_total_seconds": 26.719999389955774
}
```

Wall observations `wall_command.json`:
```json
{
  "command_seconds_through_collection": 99.448482782,
  "scope": "command startup through collection; excludes report rendering and publication",
  "budget_seconds": 300.0,
  "budget_status": "within_budget"
}
```

Wall observations `wall_phases.json`:
```json
{
  "build_and_checkout_seconds": 0.10493427,
  "validation_metadata_and_collection_seconds": 99.287994924,
  "command_before_report_seconds": 99.392929194
}
```
