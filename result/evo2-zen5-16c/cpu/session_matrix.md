# CPU shared-session matrix results

Raw data and provenance: `data/results/evo2-zen5-16c/cpu/session_matrix/20261225_214755`.

### run_t1

```yaml
timestamp: '2026-12-25T21:47:55Z'
tenferro_rs:
  path: extern/tenferro-rs
  commit: 4a9a7fdca885c1717fdf5a7c7c6246920e796dcd
  dirty: false
  features:
  - native
  resolved_path: /home/shinaoka/work/p178.2/checkout/extern/tenferro-rs
harness:
  path: /home/shinaoka/work/p178.2/checkout
  commit: 456473f66b52bbf86b20c409cffc29d907b219ba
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
timestamp: '2026-12-25T21:48:29Z'
tenferro_rs:
  path: extern/tenferro-rs
  commit: 4a9a7fdca885c1717fdf5a7c7c6246920e796dcd
  dirty: false
  features:
  - native
  resolved_path: /home/shinaoka/work/p178.2/checkout/extern/tenferro-rs
harness:
  path: /home/shinaoka/work/p178.2/checkout
  commit: 456473f66b52bbf86b20c409cffc29d907b219ba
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
timestamp: '2026-12-25T21:49:02Z'
tenferro_rs:
  path: extern/tenferro-rs
  commit: 4a9a7fdca885c1717fdf5a7c7c6246920e796dcd
  dirty: false
  features:
  - native
  resolved_path: /home/shinaoka/work/p178.2/checkout/extern/tenferro-rs
harness:
  path: /home/shinaoka/work/p178.2/checkout
  commit: 456473f66b52bbf86b20c409cffc29d907b219ba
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
- Expected 129, selected 129, executed 129, unsupported 0, failed 0, skipped 0, missing 0, noisy 7.
- Complete: **yes** — only executed cases count as covered; unsupported, skipped, failed, missing and unselected cases never do.

| expected | selected | executed | unsupported | failed | skipped | missing | noisy |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 129 | 129 | 129 | 0 | 0 | 0 | 0 | 7 |

- Noisy: `chain3_f64_n4_einsum_alloc[faer]@t1`, `stream_f64_fresh_len32_einsum_alloc[faer]@t1`, `bdot_f64_b1024_m4n4k4_canonical_alloc_auto[faer]@t4`, `stream_f64_fresh_len32_einsum_alloc[faer]@t4`, `matmul_n32_count1024[pytorch]@t8`, `bdot_f64_b1024_m4n4k4_direct_into_auto[faer]@t8`, `bdot_f64_b1024_m4n4k4_canonical_into_auto[faer]@t8`

## Loop of independent small calls

Each sample executes 1024 independent, distinct f64 matrix pairs; one wall-clock interval covers the whole loop. All inputs, output-container allocation, session entry, and initialization are outside timing. Outputs remain alive until timer stop. Every output is checked after timing (solve uses the residual).

tenferro enters exactly one backend session around all warmups and samples. Accelerate and faer use the same public operations and session scope. With tenferro-rs PR #1796 or later, managed BLAS and faer sessions both reuse the entered executor context. Earlier BLAS revisions included per-operation entry; consult the recorded tenferro commit. ProviderDefaultExclusive describes admission, not per-operation executor entry. The worker count is recorded in each Rust row; tenferro-rs #2004 no longer exposes an execution mode, so a row that records one is historical. 4-thread faer uses tenferro’s Rayon execution domain (inner kernel parallelism, not an outer parallel loop over matrices). PyTorch uses a Python loop over the same inputs, with its thread pools initialized before timing. Its Python dispatch cost is included. These are allocation-returning operations, not batched tensor APIs; the one-operation batched cases below are a different workload.

This independent-call loop lane uses concrete Tensor routes. Borrowed eager-session shape streams are reported separately below. Compiled trace still uses runtime-internal session entry and is not a borrowed-session route.

| Case ID | Operation | Matrix | Operations | Threads | Provider | Route | Execution mode | Median total ms | IQR total ms | Median ns/op | CoV | Check |
|---|---|---|---:|---:|---|---|---|---:|---:|---:|---:|---|
| matmul_n16_count1024 | matmul | n16 | 1024 | 1 | faer | shared-session | not applicable | 1.39 | 0.01 | 1357.42 | 1.1% | passed |
| matmul_n16_count1024 | matmul | n16 | 1024 | 1 | pytorch | shared-session | not applicable | 2.05 | 0.01 | 2001.95 | 1.3% | passed |
| matmul_n16_count1024 | matmul | n16 | 1024 | 4 | faer | shared-session | not applicable | 1.69 | 0.00 | 1650.39 | 0.1% | passed |
| matmul_n16_count1024 | matmul | n16 | 1024 | 4 | pytorch | shared-session | not applicable | 2.04 | 0.01 | 1992.19 | 2.7% | passed |
| matmul_n16_count1024 | matmul | n16 | 1024 | 8 | faer | shared-session | not applicable | 1.70 | 0.00 | 1660.16 | 0.1% | passed |
| matmul_n16_count1024 | matmul | n16 | 1024 | 8 | pytorch | shared-session | not applicable | 2.06 | 0.01 | 2011.72 | 1.6% | passed |
| matmul_n2_count1024 | matmul | n2 | 1024 | 1 | faer | shared-session | not applicable | 1.12 | 0.00 | 1093.75 | 0.2% | passed |
| matmul_n2_count1024 | matmul | n2 | 1024 | 1 | pytorch | shared-session | not applicable | 1.31 | 0.02 | 1279.30 | 1.5% | passed |
| matmul_n2_count1024 | matmul | n2 | 1024 | 4 | faer | shared-session | not applicable | 1.38 | 0.00 | 1347.66 | 0.8% | passed |
| matmul_n2_count1024 | matmul | n2 | 1024 | 4 | pytorch | shared-session | not applicable | 1.33 | 0.01 | 1298.83 | 0.6% | passed |
| matmul_n2_count1024 | matmul | n2 | 1024 | 8 | faer | shared-session | not applicable | 1.42 | 0.00 | 1386.72 | 0.9% | passed |
| matmul_n2_count1024 | matmul | n2 | 1024 | 8 | pytorch | shared-session | not applicable | 1.33 | 0.01 | 1298.83 | 0.4% | passed |
| matmul_n32_count1024 | matmul | n32 | 1024 | 1 | faer | shared-session | not applicable | 2.90 | 0.03 | 2832.03 | 1.2% | passed |
| matmul_n32_count1024 | matmul | n32 | 1024 | 1 | pytorch | shared-session | not applicable | 5.68 | 0.06 | 5546.88 | 2.6% | passed |
| matmul_n32_count1024 | matmul | n32 | 1024 | 4 | faer | shared-session | not applicable | 6.03 | 0.03 | 5888.67 | 0.8% | passed |
| matmul_n32_count1024 | matmul | n32 | 1024 | 4 | pytorch | shared-session | not applicable | 5.68 | 0.02 | 5546.88 | 0.3% | passed |
| matmul_n32_count1024 | matmul | n32 | 1024 | 8 | faer | shared-session | not applicable | 6.13 | 0.02 | 5986.33 | 0.5% | passed |
| matmul_n32_count1024 | matmul | n32 | 1024 | 8 | pytorch | shared-session | not applicable | 5.54 | 0.05 | 5410.16 | 12.6% | passed |
| matmul_n4_count1024 | matmul | n4 | 1024 | 1 | faer | shared-session | not applicable | 1.14 | 0.00 | 1113.28 | 0.3% | passed |
| matmul_n4_count1024 | matmul | n4 | 1024 | 1 | pytorch | shared-session | not applicable | 1.26 | 0.01 | 1230.47 | 0.4% | passed |
| matmul_n4_count1024 | matmul | n4 | 1024 | 4 | faer | shared-session | not applicable | 1.46 | 0.01 | 1425.78 | 1.0% | passed |
| matmul_n4_count1024 | matmul | n4 | 1024 | 4 | pytorch | shared-session | not applicable | 1.27 | 0.01 | 1240.23 | 1.0% | passed |
| matmul_n4_count1024 | matmul | n4 | 1024 | 8 | faer | shared-session | not applicable | 1.47 | 0.00 | 1435.55 | 1.0% | passed |
| matmul_n4_count1024 | matmul | n4 | 1024 | 8 | pytorch | shared-session | not applicable | 1.27 | 0.00 | 1240.23 | 0.2% | passed |
| matmul_n8_count1024 | matmul | n8 | 1024 | 1 | faer | shared-session | not applicable | 1.29 | 0.00 | 1259.77 | 0.2% | passed |
| matmul_n8_count1024 | matmul | n8 | 1024 | 1 | pytorch | shared-session | not applicable | 1.39 | 0.01 | 1357.42 | 1.5% | passed |
| matmul_n8_count1024 | matmul | n8 | 1024 | 4 | faer | shared-session | not applicable | 1.58 | 0.01 | 1542.97 | 0.7% | passed |
| matmul_n8_count1024 | matmul | n8 | 1024 | 4 | pytorch | shared-session | not applicable | 1.41 | 0.01 | 1376.95 | 1.0% | passed |
| matmul_n8_count1024 | matmul | n8 | 1024 | 8 | faer | shared-session | not applicable | 1.59 | 0.01 | 1552.73 | 1.1% | passed |
| matmul_n8_count1024 | matmul | n8 | 1024 | 8 | pytorch | shared-session | not applicable | 1.41 | 0.00 | 1376.95 | 1.3% | passed |
| solve_n16_count1024 | solve | n16 | 1024 | 1 | faer | shared-session | not applicable | 3.56 | 0.01 | 3476.56 | 0.3% | passed |
| solve_n16_count1024 | solve | n16 | 1024 | 1 | pytorch | shared-session | not applicable | 14.39 | 0.49 | 14052.73 | 1.8% | passed |
| solve_n16_count1024 | solve | n16 | 1024 | 4 | faer | shared-session | not applicable | 3.95 | 0.01 | 3857.42 | 0.2% | passed |
| solve_n16_count1024 | solve | n16 | 1024 | 4 | pytorch | shared-session | not applicable | 15.28 | 0.30 | 14921.88 | 1.6% | passed |
| solve_n16_count1024 | solve | n16 | 1024 | 8 | faer | shared-session | not applicable | 4.02 | 0.01 | 3925.78 | 0.2% | passed |
| solve_n16_count1024 | solve | n16 | 1024 | 8 | pytorch | shared-session | not applicable | 14.96 | 0.03 | 14609.38 | 0.8% | passed |
| solve_n2_count1024 | solve | n2 | 1024 | 1 | faer | shared-session | not applicable | 1.43 | 0.01 | 1396.48 | 1.0% | passed |
| solve_n2_count1024 | solve | n2 | 1024 | 1 | pytorch | shared-session | not applicable | 11.47 | 0.03 | 11201.17 | 0.2% | passed |
| solve_n2_count1024 | solve | n2 | 1024 | 4 | faer | shared-session | not applicable | 1.75 | 0.01 | 1708.98 | 0.7% | passed |
| solve_n2_count1024 | solve | n2 | 1024 | 4 | pytorch | shared-session | not applicable | 11.75 | 0.11 | 11474.61 | 6.0% | passed |
| solve_n2_count1024 | solve | n2 | 1024 | 8 | faer | shared-session | not applicable | 1.90 | 0.00 | 1855.47 | 0.3% | passed |
| solve_n2_count1024 | solve | n2 | 1024 | 8 | pytorch | shared-session | not applicable | 11.86 | 0.06 | 11582.03 | 0.3% | passed |
| solve_n32_count1024 | solve | n32 | 1024 | 1 | faer | shared-session | not applicable | 9.91 | 0.11 | 9677.73 | 0.9% | passed |
| solve_n32_count1024 | solve | n32 | 1024 | 1 | pytorch | shared-session | not applicable | 26.58 | 0.26 | 25957.03 | 0.7% | passed |
| solve_n32_count1024 | solve | n32 | 1024 | 4 | faer | shared-session | not applicable | 13.45 | 0.06 | 13134.77 | 0.4% | passed |
| solve_n32_count1024 | solve | n32 | 1024 | 4 | pytorch | shared-session | not applicable | 24.01 | 0.09 | 23447.27 | 0.3% | passed |
| solve_n32_count1024 | solve | n32 | 1024 | 8 | faer | shared-session | not applicable | 13.68 | 0.07 | 13359.38 | 0.5% | passed |
| solve_n32_count1024 | solve | n32 | 1024 | 8 | pytorch | shared-session | not applicable | 23.93 | 0.14 | 23369.14 | 0.6% | passed |
| solve_n4_count1024 | solve | n4 | 1024 | 1 | faer | shared-session | not applicable | 1.60 | 0.01 | 1562.50 | 0.6% | passed |
| solve_n4_count1024 | solve | n4 | 1024 | 1 | pytorch | shared-session | not applicable | 11.80 | 0.10 | 11523.44 | 0.7% | passed |
| solve_n4_count1024 | solve | n4 | 1024 | 4 | faer | shared-session | not applicable | 1.90 | 0.00 | 1855.47 | 0.2% | passed |
| solve_n4_count1024 | solve | n4 | 1024 | 4 | pytorch | shared-session | not applicable | 11.93 | 0.17 | 11650.39 | 0.9% | passed |
| solve_n4_count1024 | solve | n4 | 1024 | 8 | faer | shared-session | not applicable | 2.06 | 0.01 | 2011.72 | 0.8% | passed |
| solve_n4_count1024 | solve | n4 | 1024 | 8 | pytorch | shared-session | not applicable | 11.68 | 0.17 | 11406.25 | 0.9% | passed |
| solve_n8_count1024 | solve | n8 | 1024 | 1 | faer | shared-session | not applicable | 2.14 | 0.01 | 2089.84 | 4.2% | passed |
| solve_n8_count1024 | solve | n8 | 1024 | 1 | pytorch | shared-session | not applicable | 12.43 | 0.07 | 12138.67 | 0.5% | passed |
| solve_n8_count1024 | solve | n8 | 1024 | 4 | faer | shared-session | not applicable | 2.46 | 0.00 | 2402.34 | 0.2% | passed |
| solve_n8_count1024 | solve | n8 | 1024 | 4 | pytorch | shared-session | not applicable | 12.62 | 0.06 | 12324.22 | 0.4% | passed |
| solve_n8_count1024 | solve | n8 | 1024 | 8 | faer | shared-session | not applicable | 2.59 | 0.00 | 2529.30 | 0.5% | passed |
| solve_n8_count1024 | solve | n8 | 1024 | 8 | pytorch | shared-session | not applicable | 12.56 | 0.03 | 12265.62 | 0.2% | passed |

## One-operation batched routes (tenferro-rs #1946 B2)

One public call per operation; many operations per wall-clock interval (calibrated toward the suite `min_runtime_ms`, bounded to 64 MiB of retained outputs); one entered backend session around warmup, calibration and all samples. tenferro-rs #2004 removed the batch-policy API, so cases whose manifest policy is an override report `unsupported` instead of being measured with the compiled backend default, and the batched and stream cases are declared for the faer provider, so a build without it reports them `unsupported` too. Allocating routes include their intrinsic output allocation; `_into` routes reuse one destination allocated outside timing. Inputs, views, the first validated call and all numerical checks are outside timing. Route columns come from the case manifest, never from timing. NOISY (CoV > 10%) is descriptive only.

| Case ID | Route (path / output / repr / layout) | Policy | Dtype | Batch×m×n×k | Threads | Workers | Ops/sample | Median ns/op | IQR ns/op | CoV | Status |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| bdot_f64_b1024_m4n4k4_canonical_alloc_auto | concrete / allocating / view / canonical-copy | auto | f64 | 1024×4×4×4 | 1 | 1 | 28 | 31167.57 | 65.36 | 0.2% | passed |
| bdot_f64_b1024_m4n4k4_canonical_alloc_auto | concrete / allocating / view / canonical-copy | auto | f64 | 1024×4×4×4 | 4 | 4 | 53 | 11935.83 | 108.58 | 11.9% | passed (NOISY) |
| bdot_f64_b1024_m4n4k4_canonical_alloc_auto | concrete / allocating / view / canonical-copy | auto | f64 | 1024×4×4×4 | 8 | 8 | 64 | 8726.89 | 62.89 | 0.5% | passed |
| bdot_f64_b1024_m4n4k4_canonical_into_auto | concrete / reused / view / canonical-copy | auto | f64 | 1024×4×4×4 | 1 | 1 | 33 | 25824.64 | 62.59 | 0.4% | passed |
| bdot_f64_b1024_m4n4k4_canonical_into_auto | concrete / reused / view / canonical-copy | auto | f64 | 1024×4×4×4 | 4 | 4 | 57 | 11254.37 | 55.10 | 0.4% | passed |
| bdot_f64_b1024_m4n4k4_canonical_into_auto | concrete / reused / view / canonical-copy | auto | f64 | 1024×4×4×4 | 8 | 8 | 74 | 8271.47 | 67.03 | 12.5% | passed (NOISY) |
| bdot_f64_b1024_m4n4k4_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 1024×4×4×4 | 1 | 1 | 40 | 19706.10 | 71.39 | 1.7% | passed |
| bdot_f64_b1024_m4n4k4_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 1024×4×4×4 | 4 | 4 | 61 | 9440.34 | 49.84 | 0.4% | passed |
| bdot_f64_b1024_m4n4k4_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 1024×4×4×4 | 8 | 8 | 70 | 7653.73 | 60.37 | 5.7% | passed |
| bdot_f64_b1024_m4n4k4_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 1024×4×4×4 | 1 | 1 | 45 | 18290.09 | 90.22 | 2.5% | passed |
| bdot_f64_b1024_m4n4k4_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 1024×4×4×4 | 4 | 4 | 66 | 9097.44 | 49.92 | 0.3% | passed |
| bdot_f64_b1024_m4n4k4_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 1024×4×4×4 | 8 | 8 | 78 | 7447.05 | 143.85 | 13.7% | passed (NOISY) |
| bdot_f64_b16_m64n64k64_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 16×64×64×64 | 1 | 1 | 8 | 105771.62 | 420.62 | 0.4% | passed |
| bdot_f64_b16_m64n64k64_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 16×64×64×64 | 4 | 4 | 16 | 43749.25 | 410.66 | 0.8% | passed |
| bdot_f64_b16_m64n64k64_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 16×64×64×64 | 8 | 8 | 20 | 34387.35 | 384.75 | 0.9% | passed |
| bdot_f64_b16_m64n64k64_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 16×64×64×64 | 1 | 1 | 9 | 105597.78 | 203.83 | 0.4% | passed |
| bdot_f64_b16_m64n64k64_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 16×64×64×64 | 4 | 4 | 17 | 43771.53 | 345.82 | 0.5% | passed |
| bdot_f64_b16_m64n64k64_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 16×64×64×64 | 8 | 8 | 21 | 33144.62 | 254.98 | 0.8% | passed |
| bdot_f64_b64_m4n4k4_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 64×4×4×4 | 1 | 1 | 192 | 2280.45 | 11.95 | 3.3% | passed |
| bdot_f64_b64_m4n4k4_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 64×4×4×4 | 4 | 4 | 198 | 2525.27 | 26.26 | 2.0% | passed |
| bdot_f64_b64_m4n4k4_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 64×4×4×4 | 8 | 8 | 187 | 2598.20 | 20.00 | 2.3% | passed |
| bdot_f64_b64_m4n4k4_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 64×4×4×4 | 1 | 1 | 256 | 2130.05 | 7.75 | 0.4% | passed |
| bdot_f64_b64_m4n4k4_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 64×4×4×4 | 4 | 4 | 233 | 2297.61 | 38.00 | 2.0% | passed |
| bdot_f64_b64_m4n4k4_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 64×4×4×4 | 8 | 8 | 229 | 2330.18 | 18.80 | 2.6% | passed |
| bdot_f64_b64_m64n1k64_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 64×64×1×64 | 1 | 1 | 23 | 40969.13 | 163.43 | 4.0% | passed |
| bdot_f64_b64_m64n1k64_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 64×64×1×64 | 4 | 4 | 51 | 13202.92 | 94.30 | 0.7% | passed |
| bdot_f64_b64_m64n1k64_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 64×64×1×64 | 8 | 8 | 72 | 9292.75 | 68.12 | 0.7% | passed |
| bdot_f64_b64_m64n1k64_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 64×64×1×64 | 1 | 1 | 21 | 45844.71 | 331.83 | 2.0% | passed |
| bdot_f64_b64_m64n1k64_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 64×64×1×64 | 4 | 4 | 56 | 12856.20 | 161.51 | 0.8% | passed |
| bdot_f64_b64_m64n1k64_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 64×64×1×64 | 8 | 8 | 71 | 10541.18 | 45.56 | 0.7% | passed |
| beinsum_f64_b1024_m4n4k4_direct_alloc_auto | concrete-einsum / allocating / owned / direct | auto | f64 | 1024×4×4×4 | 1 | 1 | 35 | 20126.77 | 84.71 | 0.3% | passed |
| beinsum_f64_b1024_m4n4k4_direct_alloc_auto | concrete-einsum / allocating / owned / direct | auto | f64 | 1024×4×4×4 | 4 | 4 | 46 | 11373.54 | 79.13 | 1.3% | passed |
| beinsum_f64_b1024_m4n4k4_direct_alloc_auto | concrete-einsum / allocating / owned / direct | auto | f64 | 1024×4×4×4 | 8 | 8 | 52 | 9221.60 | 65.38 | 0.7% | passed |
| beinsum_f64_b1024_m4n4k4_direct_into_auto | concrete-einsum / reused / owned / direct | auto | f64 | 1024×4×4×4 | 1 | 1 | 40 | 20186.85 | 40.88 | 0.2% | passed |
| beinsum_f64_b1024_m4n4k4_direct_into_auto | concrete-einsum / reused / owned / direct | auto | f64 | 1024×4×4×4 | 4 | 4 | 59 | 9408.69 | 61.53 | 0.5% | passed |
| beinsum_f64_b1024_m4n4k4_direct_into_auto | concrete-einsum / reused / owned / direct | auto | f64 | 1024×4×4×4 | 8 | 8 | 67 | 7537.51 | 31.78 | 0.7% | passed |
| chain3_f64_n4_einsum_alloc | concrete-einsum / allocating / owned / direct | auto | f64 | 1×4×4×4 | 1 | 1 | 31 | 19847.74 | 174.52 | 10.6% | passed (NOISY) |
| chain3_f64_n4_einsum_alloc | concrete-einsum / allocating / owned / direct | auto | f64 | 1×4×4×4 | 4 | 4 | 32 | 19805.62 | 187.94 | 3.6% | passed |
| chain3_f64_n4_einsum_alloc | concrete-einsum / allocating / owned / direct | auto | f64 | 1×4×4×4 | 8 | 8 | 30 | 20125.00 | 289.82 | 4.7% | passed |
| hadamard_f64_m64n64_dot_alloc | concrete / allocating / owned / direct | auto | f64 | 1×64×64×1 | 1 | 1 | 200 | 2315.38 | 17.28 | 3.6% | passed |
| hadamard_f64_m64n64_dot_alloc | concrete / allocating / owned / direct | auto | f64 | 1×64×64×1 | 4 | 4 | 208 | 2536.36 | 20.72 | 0.7% | passed |
| hadamard_f64_m64n64_dot_alloc | concrete / allocating / owned / direct | auto | f64 | 1×64×64×1 | 8 | 8 | 206 | 2541.37 | 20.92 | 0.6% | passed |
| hadamard_f64_m64n64_einsum_alloc | concrete-einsum / allocating / owned / direct | auto | f64 | 1×64×64×1 | 1 | 1 | 71 | 8928.73 | 183.01 | 7.2% | passed |
| hadamard_f64_m64n64_einsum_alloc | concrete-einsum / allocating / owned / direct | auto | f64 | 1×64×64×1 | 4 | 4 | 63 | 8895.27 | 117.14 | 4.0% | passed |
| hadamard_f64_m64n64_einsum_alloc | concrete-einsum / allocating / owned / direct | auto | f64 | 1×64×64×1 | 8 | 8 | 66 | 9010.91 | 88.70 | 4.2% | passed |

## Whole shape-sequence public-call diagnostics

One sample is the entire ordered sequence, with required planning/cache lookup inside the clock. Inputs, views, wrapping, bindings and retention containers are prepared first; outputs survive clock stop. The initialization pass and warmups are separate. Exact keys and ordering for every pass are in the raw row. Cold mode clears only the declared eager extension caches outside each sequence; it does not bypass lookup or retention. Capacity thrash bounds that store to one entry with four revisited keys. Concrete and eager three-operand streams are distinct workloads.

| Case | Provider | Threads | Calls/sequence | Median sequence ms | IQR ms | p90 ms | Maximum ms | CoV | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| stream_f64_fixed_len32_einsum_alloc | faer | 1 | 32 | 0.08 | 0.00 | 0.080 | 0.083 | 1.7% | passed |
| stream_f64_mixed_len32_einsum_alloc | faer | 1 | 32 | 0.08 | 0.00 | 0.080 | 0.085 | 1.8% | passed |
| stream_f64_fresh_len32_einsum_alloc | faer | 1 | 32 | 0.17 | 0.01 | 0.178 | 0.244 | 11.9% | passed (NOISY; inconclusive) |
| stream_f64_strides_len32_einsum_alloc | faer | 1 | 32 | 0.14 | 0.00 | 0.142 | 0.144 | 1.2% | passed |
| eager_stream_f64_fixed_len128_einsum3_alloc | faer | 1 | 128 | 0.65 | 0.01 | 0.654 | 0.654 | 0.8% | passed |
| eager_stream_f64_mixed_len128_einsum3_alloc | faer | 1 | 128 | 0.74 | 0.05 | 0.782 | 0.832 | 4.9% | passed |
| eager_stream_f64_fresh_len128_einsum3_alloc | faer | 1 | 128 | 3.37 | 0.09 | 3.623 | 3.776 | 4.4% | passed |
| eager_stream_f64_strides_len128_einsum3_alloc | faer | 1 | 128 | 0.94 | 0.00 | 0.940 | 0.947 | 0.4% | passed |
| stream_f64_fixed_len32_einsum_alloc | faer | 4 | 32 | 0.09 | 0.00 | 0.092 | 0.093 | 2.0% | passed |
| stream_f64_mixed_len32_einsum_alloc | faer | 4 | 32 | 0.09 | 0.00 | 0.091 | 0.094 | 1.9% | passed |
| stream_f64_fresh_len32_einsum_alloc | faer | 4 | 32 | 0.17 | 0.00 | 0.193 | 0.248 | 11.7% | passed (NOISY; inconclusive) |
| stream_f64_strides_len32_einsum_alloc | faer | 4 | 32 | 0.15 | 0.00 | 0.156 | 0.165 | 1.9% | passed |
| eager_stream_f64_fixed_len128_einsum3_alloc | faer | 4 | 128 | 0.73 | 0.06 | 0.802 | 0.847 | 5.5% | passed |
| eager_stream_f64_mixed_len128_einsum3_alloc | faer | 4 | 128 | 0.83 | 0.06 | 0.878 | 0.882 | 5.2% | passed |
| eager_stream_f64_fresh_len128_einsum3_alloc | faer | 4 | 128 | 3.29 | 0.08 | 3.368 | 3.433 | 1.6% | passed |
| eager_stream_f64_strides_len128_einsum3_alloc | faer | 4 | 128 | 1.01 | 0.02 | 1.033 | 1.045 | 1.2% | passed |
| stream_f64_fixed_len32_einsum_alloc | faer | 8 | 32 | 0.09 | 0.00 | 0.089 | 0.091 | 1.5% | passed |
| stream_f64_mixed_len32_einsum_alloc | faer | 8 | 32 | 0.09 | 0.00 | 0.091 | 0.102 | 4.0% | passed |
| stream_f64_fresh_len32_einsum_alloc | faer | 8 | 32 | 0.17 | 0.01 | 0.177 | 0.190 | 3.4% | passed |
| stream_f64_strides_len32_einsum_alloc | faer | 8 | 32 | 0.15 | 0.00 | 0.155 | 0.157 | 1.0% | passed |
| eager_stream_f64_fixed_len128_einsum3_alloc | faer | 8 | 128 | 0.75 | 0.03 | 0.796 | 0.817 | 3.7% | passed |
| eager_stream_f64_mixed_len128_einsum3_alloc | faer | 8 | 128 | 0.82 | 0.05 | 0.857 | 0.868 | 4.2% | passed |
| eager_stream_f64_fresh_len128_einsum3_alloc | faer | 8 | 128 | 3.30 | 0.08 | 3.458 | 3.499 | 2.9% | passed |
| eager_stream_f64_strides_len128_einsum3_alloc | faer | 8 | 128 | 1.02 | 0.01 | 1.053 | 1.062 | 1.3% | passed |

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
  "latency_case_processes_seconds": 27.96985483309254,
  "separate_cache_diagnostics_seconds": 0.18172888294793665,
  "collection_total_seconds": 28.15158403594978
}
```

Wall observations `wall_collection_t4.json`:
```json
{
  "latency_case_processes_seconds": 26.760528886923566,
  "separate_cache_diagnostics_seconds": 0.19363438012078404,
  "collection_total_seconds": 26.954163586953655
}
```

Wall observations `wall_collection_t8.json`:
```json
{
  "latency_case_processes_seconds": 26.691537601174787,
  "separate_cache_diagnostics_seconds": 0.1892084600403905,
  "collection_total_seconds": 26.88074621115811
}
```

Wall observations `wall_command.json`:
```json
{
  "command_seconds_through_collection": 100.143832701,
  "scope": "command startup through collection; excludes report rendering and publication",
  "budget_seconds": 300.0,
  "budget_status": "within_budget"
}
```

Wall observations `wall_phases.json`:
```json
{
  "build_and_checkout_seconds": 0.113479934,
  "validation_metadata_and_collection_seconds": 99.971948301,
  "command_before_report_seconds": 100.085428235
}
```
