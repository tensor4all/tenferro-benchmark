# CPU shared-session matrix results

Raw data and provenance: `data/results/evo2-zen5-16c/cpu/session_matrix/20261228_203102`.

### run_t1

```yaml
timestamp: '2026-12-28T20:31:02Z'
tenferro_rs:
  path: extern/tenferro-rs
  commit: 99666418ed3522d8b4369101ccf3826fdb006a39
  dirty: false
  features:
  - native
  resolved_path: /home/shinaoka/work/evo2-weekly-2026-12-28/checkout/extern/tenferro-rs
harness:
  path: /home/shinaoka/work/evo2-weekly-2026-12-28/checkout
  commit: 47ca37719f06c673a46a8f43f6b7cfe4cd7f9f11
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
timestamp: '2026-12-28T20:31:36Z'
tenferro_rs:
  path: extern/tenferro-rs
  commit: 99666418ed3522d8b4369101ccf3826fdb006a39
  dirty: false
  features:
  - native
  resolved_path: /home/shinaoka/work/evo2-weekly-2026-12-28/checkout/extern/tenferro-rs
harness:
  path: /home/shinaoka/work/evo2-weekly-2026-12-28/checkout
  commit: 47ca37719f06c673a46a8f43f6b7cfe4cd7f9f11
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
timestamp: '2026-12-28T20:32:09Z'
tenferro_rs:
  path: extern/tenferro-rs
  commit: 99666418ed3522d8b4369101ccf3826fdb006a39
  dirty: false
  features:
  - native
  resolved_path: /home/shinaoka/work/evo2-weekly-2026-12-28/checkout/extern/tenferro-rs
harness:
  path: /home/shinaoka/work/evo2-weekly-2026-12-28/checkout
  commit: 47ca37719f06c673a46a8f43f6b7cfe4cd7f9f11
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
- Expected 129, selected 129, executed 129, unsupported 0, failed 0, skipped 0, missing 0, noisy 1.
- Complete: **yes** — only executed cases count as covered; unsupported, skipped, failed, missing and unselected cases never do.

| expected | selected | executed | unsupported | failed | skipped | missing | noisy |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 129 | 129 | 129 | 0 | 0 | 0 | 0 | 1 |

- Noisy: `stream_f64_mixed_len32_einsum_alloc[faer]@t4`

## Loop of independent small calls

Each sample executes 1024 independent, distinct f64 matrix pairs; one wall-clock interval covers the whole loop. All inputs, output-container allocation, session entry, and initialization are outside timing. Outputs remain alive until timer stop. Every output is checked after timing (solve uses the residual).

tenferro enters exactly one backend session around all warmups and samples. Accelerate and faer use the same public operations and session scope. With tenferro-rs PR #1796 or later, managed BLAS and faer sessions both reuse the entered executor context. Earlier BLAS revisions included per-operation entry; consult the recorded tenferro commit. ProviderDefaultExclusive describes admission, not per-operation executor entry. The worker count is recorded in each Rust row; tenferro-rs #2004 no longer exposes an execution mode, so a row that records one is historical. 4-thread faer uses tenferro’s Rayon execution domain (inner kernel parallelism, not an outer parallel loop over matrices). PyTorch uses a Python loop over the same inputs, with its thread pools initialized before timing. Its Python dispatch cost is included. These are allocation-returning operations, not batched tensor APIs; the one-operation batched cases below are a different workload.

This independent-call loop lane uses concrete Tensor routes. Borrowed eager-session shape streams are reported separately below. Compiled trace still uses runtime-internal session entry and is not a borrowed-session route.

| Case ID | Operation | Matrix | Operations | Threads | Provider | Route | Execution mode | Median total ms | IQR total ms | Median ns/op | CoV | Check |
|---|---|---|---:|---:|---|---|---|---:|---:|---:|---:|---|
| matmul_n16_count1024 | matmul | n16 | 1024 | 1 | faer | shared-session | not applicable | 1.71 | 0.00 | 1669.92 | 0.1% | passed |
| matmul_n16_count1024 | matmul | n16 | 1024 | 1 | pytorch | shared-session | not applicable | 2.06 | 0.01 | 2011.72 | 0.7% | passed |
| matmul_n16_count1024 | matmul | n16 | 1024 | 4 | faer | shared-session | not applicable | 1.76 | 0.00 | 1718.75 | 0.1% | passed |
| matmul_n16_count1024 | matmul | n16 | 1024 | 4 | pytorch | shared-session | not applicable | 2.11 | 0.02 | 2060.55 | 2.0% | passed |
| matmul_n16_count1024 | matmul | n16 | 1024 | 8 | faer | shared-session | not applicable | 1.81 | 0.01 | 1767.58 | 0.3% | passed |
| matmul_n16_count1024 | matmul | n16 | 1024 | 8 | pytorch | shared-session | not applicable | 2.14 | 0.01 | 2089.84 | 2.6% | passed |
| matmul_n2_count1024 | matmul | n2 | 1024 | 1 | faer | shared-session | not applicable | 1.41 | 0.01 | 1376.95 | 0.8% | passed |
| matmul_n2_count1024 | matmul | n2 | 1024 | 1 | pytorch | shared-session | not applicable | 1.38 | 0.02 | 1347.66 | 5.0% | passed |
| matmul_n2_count1024 | matmul | n2 | 1024 | 4 | faer | shared-session | not applicable | 1.47 | 0.01 | 1435.55 | 0.9% | passed |
| matmul_n2_count1024 | matmul | n2 | 1024 | 4 | pytorch | shared-session | not applicable | 1.37 | 0.01 | 1337.89 | 0.4% | passed |
| matmul_n2_count1024 | matmul | n2 | 1024 | 8 | faer | shared-session | not applicable | 1.49 | 0.01 | 1455.08 | 1.0% | passed |
| matmul_n2_count1024 | matmul | n2 | 1024 | 8 | pytorch | shared-session | not applicable | 1.38 | 0.01 | 1347.66 | 0.8% | passed |
| matmul_n32_count1024 | matmul | n32 | 1024 | 1 | faer | shared-session | not applicable | 3.19 | 0.04 | 3115.23 | 0.8% | passed |
| matmul_n32_count1024 | matmul | n32 | 1024 | 1 | pytorch | shared-session | not applicable | 5.74 | 0.08 | 5605.47 | 2.7% | passed |
| matmul_n32_count1024 | matmul | n32 | 1024 | 4 | faer | shared-session | not applicable | 6.38 | 0.13 | 6230.47 | 1.0% | passed |
| matmul_n32_count1024 | matmul | n32 | 1024 | 4 | pytorch | shared-session | not applicable | 5.71 | 0.02 | 5576.17 | 0.4% | passed |
| matmul_n32_count1024 | matmul | n32 | 1024 | 8 | faer | shared-session | not applicable | 6.45 | 0.05 | 6298.83 | 0.8% | passed |
| matmul_n32_count1024 | matmul | n32 | 1024 | 8 | pytorch | shared-session | not applicable | 5.69 | 0.06 | 5556.64 | 2.1% | passed |
| matmul_n4_count1024 | matmul | n4 | 1024 | 1 | faer | shared-session | not applicable | 1.45 | 0.01 | 1416.02 | 0.4% | passed |
| matmul_n4_count1024 | matmul | n4 | 1024 | 1 | pytorch | shared-session | not applicable | 1.30 | 0.01 | 1269.53 | 0.4% | passed |
| matmul_n4_count1024 | matmul | n4 | 1024 | 4 | faer | shared-session | not applicable | 1.49 | 0.01 | 1455.08 | 0.7% | passed |
| matmul_n4_count1024 | matmul | n4 | 1024 | 4 | pytorch | shared-session | not applicable | 1.34 | 0.01 | 1308.59 | 0.3% | passed |
| matmul_n4_count1024 | matmul | n4 | 1024 | 8 | faer | shared-session | not applicable | 1.54 | 0.01 | 1503.91 | 0.8% | passed |
| matmul_n4_count1024 | matmul | n4 | 1024 | 8 | pytorch | shared-session | not applicable | 1.32 | 0.01 | 1289.06 | 0.5% | passed |
| matmul_n8_count1024 | matmul | n8 | 1024 | 1 | faer | shared-session | not applicable | 1.60 | 0.01 | 1562.50 | 0.4% | passed |
| matmul_n8_count1024 | matmul | n8 | 1024 | 1 | pytorch | shared-session | not applicable | 1.42 | 0.01 | 1386.72 | 0.6% | passed |
| matmul_n8_count1024 | matmul | n8 | 1024 | 4 | faer | shared-session | not applicable | 1.67 | 0.00 | 1630.86 | 0.3% | passed |
| matmul_n8_count1024 | matmul | n8 | 1024 | 4 | pytorch | shared-session | not applicable | 1.43 | 0.01 | 1396.48 | 0.8% | passed |
| matmul_n8_count1024 | matmul | n8 | 1024 | 8 | faer | shared-session | not applicable | 1.69 | 0.01 | 1650.39 | 0.3% | passed |
| matmul_n8_count1024 | matmul | n8 | 1024 | 8 | pytorch | shared-session | not applicable | 1.43 | 0.02 | 1396.48 | 1.0% | passed |
| solve_n16_count1024 | solve | n16 | 1024 | 1 | faer | shared-session | not applicable | 4.39 | 0.01 | 4287.11 | 0.1% | passed |
| solve_n16_count1024 | solve | n16 | 1024 | 1 | pytorch | shared-session | not applicable | 14.45 | 0.13 | 14111.33 | 0.8% | passed |
| solve_n16_count1024 | solve | n16 | 1024 | 4 | faer | shared-session | not applicable | 4.52 | 0.00 | 4414.06 | 0.1% | passed |
| solve_n16_count1024 | solve | n16 | 1024 | 4 | pytorch | shared-session | not applicable | 14.55 | 0.11 | 14208.98 | 0.6% | passed |
| solve_n16_count1024 | solve | n16 | 1024 | 8 | faer | shared-session | not applicable | 4.59 | 0.01 | 4482.42 | 0.2% | passed |
| solve_n16_count1024 | solve | n16 | 1024 | 8 | pytorch | shared-session | not applicable | 15.10 | 0.08 | 14746.09 | 0.3% | passed |
| solve_n2_count1024 | solve | n2 | 1024 | 1 | faer | shared-session | not applicable | 2.14 | 0.00 | 2089.84 | 0.4% | passed |
| solve_n2_count1024 | solve | n2 | 1024 | 1 | pytorch | shared-session | not applicable | 11.76 | 0.07 | 11484.38 | 0.6% | passed |
| solve_n2_count1024 | solve | n2 | 1024 | 4 | faer | shared-session | not applicable | 2.31 | 0.00 | 2255.86 | 0.5% | passed |
| solve_n2_count1024 | solve | n2 | 1024 | 4 | pytorch | shared-session | not applicable | 11.80 | 0.09 | 11523.44 | 0.6% | passed |
| solve_n2_count1024 | solve | n2 | 1024 | 8 | faer | shared-session | not applicable | 2.43 | 0.01 | 2373.05 | 0.4% | passed |
| solve_n2_count1024 | solve | n2 | 1024 | 8 | pytorch | shared-session | not applicable | 11.72 | 0.05 | 11445.31 | 0.3% | passed |
| solve_n32_count1024 | solve | n32 | 1024 | 1 | faer | shared-session | not applicable | 10.71 | 0.14 | 10458.98 | 1.2% | passed |
| solve_n32_count1024 | solve | n32 | 1024 | 1 | pytorch | shared-session | not applicable | 26.35 | 0.12 | 25732.42 | 0.5% | passed |
| solve_n32_count1024 | solve | n32 | 1024 | 4 | faer | shared-session | not applicable | 14.28 | 0.12 | 13945.31 | 0.6% | passed |
| solve_n32_count1024 | solve | n32 | 1024 | 4 | pytorch | shared-session | not applicable | 24.38 | 0.12 | 23808.59 | 0.3% | passed |
| solve_n32_count1024 | solve | n32 | 1024 | 8 | faer | shared-session | not applicable | 14.47 | 0.10 | 14130.86 | 0.5% | passed |
| solve_n32_count1024 | solve | n32 | 1024 | 8 | pytorch | shared-session | not applicable | 23.74 | 0.22 | 23183.59 | 0.6% | passed |
| solve_n4_count1024 | solve | n4 | 1024 | 1 | faer | shared-session | not applicable | 2.24 | 0.01 | 2187.50 | 0.2% | passed |
| solve_n4_count1024 | solve | n4 | 1024 | 1 | pytorch | shared-session | not applicable | 12.18 | 0.07 | 11894.53 | 0.7% | passed |
| solve_n4_count1024 | solve | n4 | 1024 | 4 | faer | shared-session | not applicable | 2.41 | 0.01 | 2353.52 | 0.4% | passed |
| solve_n4_count1024 | solve | n4 | 1024 | 4 | pytorch | shared-session | not applicable | 12.01 | 0.17 | 11728.52 | 0.9% | passed |
| solve_n4_count1024 | solve | n4 | 1024 | 8 | faer | shared-session | not applicable | 2.54 | 0.02 | 2480.47 | 0.6% | passed |
| solve_n4_count1024 | solve | n4 | 1024 | 8 | pytorch | shared-session | not applicable | 12.09 | 0.07 | 11806.64 | 0.5% | passed |
| solve_n8_count1024 | solve | n8 | 1024 | 1 | faer | shared-session | not applicable | 2.81 | 0.01 | 2744.14 | 0.9% | passed |
| solve_n8_count1024 | solve | n8 | 1024 | 1 | pytorch | shared-session | not applicable | 12.59 | 0.07 | 12294.92 | 0.4% | passed |
| solve_n8_count1024 | solve | n8 | 1024 | 4 | faer | shared-session | not applicable | 2.98 | 0.01 | 2910.16 | 1.4% | passed |
| solve_n8_count1024 | solve | n8 | 1024 | 4 | pytorch | shared-session | not applicable | 12.46 | 0.10 | 12167.97 | 0.5% | passed |
| solve_n8_count1024 | solve | n8 | 1024 | 8 | faer | shared-session | not applicable | 3.07 | 0.01 | 2998.05 | 0.4% | passed |
| solve_n8_count1024 | solve | n8 | 1024 | 8 | pytorch | shared-session | not applicable | 12.46 | 0.10 | 12167.97 | 0.5% | passed |

## One-operation batched routes (tenferro-rs #1946 B2)

One public call per operation; many operations per wall-clock interval (calibrated toward the suite `min_runtime_ms`, bounded to 64 MiB of retained outputs); one entered backend session around warmup, calibration and all samples. tenferro-rs #2004 removed the batch-policy API, so cases whose manifest policy is an override report `unsupported` instead of being measured with the compiled backend default, and the batched and stream cases are declared for the faer provider, so a build without it reports them `unsupported` too. Allocating routes include their intrinsic output allocation; `_into` routes reuse one destination allocated outside timing. Inputs, views, the first validated call and all numerical checks are outside timing. Route columns come from the case manifest, never from timing. NOISY (CoV > 10%) is descriptive only.

| Case ID | Route (path / output / repr / layout) | Policy | Dtype | Batch×m×n×k | Threads | Workers | Ops/sample | Median ns/op | IQR ns/op | CoV | Status |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| bdot_f64_b1024_m4n4k4_canonical_alloc_auto | concrete / allocating / view / canonical-copy | auto | f64 | 1024×4×4×4 | 1 | 1 | 30 | 28785.83 | 92.35 | 0.4% | passed |
| bdot_f64_b1024_m4n4k4_canonical_alloc_auto | concrete / allocating / view / canonical-copy | auto | f64 | 1024×4×4×4 | 4 | 4 | 54 | 11639.46 | 60.93 | 0.6% | passed |
| bdot_f64_b1024_m4n4k4_canonical_alloc_auto | concrete / allocating / view / canonical-copy | auto | f64 | 1024×4×4×4 | 8 | 8 | 63 | 8806.25 | 67.13 | 0.6% | passed |
| bdot_f64_b1024_m4n4k4_canonical_into_auto | concrete / reused / view / canonical-copy | auto | f64 | 1024×4×4×4 | 1 | 1 | 32 | 26762.03 | 95.31 | 1.0% | passed |
| bdot_f64_b1024_m4n4k4_canonical_into_auto | concrete / reused / view / canonical-copy | auto | f64 | 1024×4×4×4 | 4 | 4 | 56 | 11206.64 | 93.03 | 1.5% | passed |
| bdot_f64_b1024_m4n4k4_canonical_into_auto | concrete / reused / view / canonical-copy | auto | f64 | 1024×4×4×4 | 8 | 8 | 68 | 8380.63 | 46.33 | 1.0% | passed |
| bdot_f64_b1024_m4n4k4_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 1024×4×4×4 | 1 | 1 | 42 | 19330.38 | 67.85 | 0.3% | passed |
| bdot_f64_b1024_m4n4k4_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 1024×4×4×4 | 4 | 4 | 58 | 9340.07 | 75.69 | 2.9% | passed |
| bdot_f64_b1024_m4n4k4_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 1024×4×4×4 | 8 | 8 | 68 | 7533.90 | 95.22 | 0.9% | passed |
| bdot_f64_b1024_m4n4k4_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 1024×4×4×4 | 1 | 1 | 45 | 17769.02 | 79.11 | 0.4% | passed |
| bdot_f64_b1024_m4n4k4_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 1024×4×4×4 | 4 | 4 | 66 | 9251.24 | 69.47 | 0.8% | passed |
| bdot_f64_b1024_m4n4k4_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 1024×4×4×4 | 8 | 8 | 69 | 7267.61 | 64.78 | 1.9% | passed |
| bdot_f64_b16_m64n64k64_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 16×64×64×64 | 1 | 1 | 8 | 105856.88 | 352.50 | 0.4% | passed |
| bdot_f64_b16_m64n64k64_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 16×64×64×64 | 4 | 4 | 16 | 44444.94 | 270.94 | 0.7% | passed |
| bdot_f64_b16_m64n64k64_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 16×64×64×64 | 8 | 8 | 14 | 49040.00 | 403.54 | 0.7% | passed |
| bdot_f64_b16_m64n64k64_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 16×64×64×64 | 1 | 1 | 9 | 106034.67 | 191.67 | 0.2% | passed |
| bdot_f64_b16_m64n64k64_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 16×64×64×64 | 4 | 4 | 17 | 43945.76 | 157.65 | 0.2% | passed |
| bdot_f64_b16_m64n64k64_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 16×64×64×64 | 8 | 8 | 15 | 47520.60 | 389.00 | 0.6% | passed |
| bdot_f64_b64_m4n4k4_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 64×4×4×4 | 1 | 1 | 207 | 2447.17 | 17.03 | 2.5% | passed |
| bdot_f64_b64_m4n4k4_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 64×4×4×4 | 4 | 4 | 205 | 2625.34 | 26.83 | 1.7% | passed |
| bdot_f64_b64_m4n4k4_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 64×4×4×4 | 8 | 8 | 210 | 2624.54 | 19.95 | 1.6% | passed |
| bdot_f64_b64_m4n4k4_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 64×4×4×4 | 1 | 1 | 246 | 2158.84 | 12.82 | 0.5% | passed |
| bdot_f64_b64_m4n4k4_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 64×4×4×4 | 4 | 4 | 245 | 2188.83 | 19.04 | 0.6% | passed |
| bdot_f64_b64_m4n4k4_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 64×4×4×4 | 8 | 8 | 234 | 2234.76 | 12.69 | 1.6% | passed |
| bdot_f64_b64_m64n1k64_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 64×64×1×64 | 1 | 1 | 22 | 44296.41 | 105.48 | 0.3% | passed |
| bdot_f64_b64_m64n1k64_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 64×64×1×64 | 4 | 4 | 51 | 13429.02 | 62.06 | 0.7% | passed |
| bdot_f64_b64_m64n1k64_direct_alloc_auto | concrete / allocating / owned / direct | auto | f64 | 64×64×1×64 | 8 | 8 | 64 | 9698.94 | 81.25 | 1.0% | passed |
| bdot_f64_b64_m64n1k64_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 64×64×1×64 | 1 | 1 | 21 | 45568.67 | 93.57 | 0.3% | passed |
| bdot_f64_b64_m64n1k64_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 64×64×1×64 | 4 | 4 | 40 | 13103.60 | 98.64 | 0.8% | passed |
| bdot_f64_b64_m64n1k64_direct_into_auto | concrete / reused / owned / direct | auto | f64 | 64×64×1×64 | 8 | 8 | 71 | 10408.44 | 75.91 | 1.0% | passed |
| beinsum_f64_b1024_m4n4k4_direct_alloc_auto | concrete-einsum / allocating / owned / direct | auto | f64 | 1024×4×4×4 | 1 | 1 | 33 | 22305.09 | 113.00 | 0.8% | passed |
| beinsum_f64_b1024_m4n4k4_direct_alloc_auto | concrete-einsum / allocating / owned / direct | auto | f64 | 1024×4×4×4 | 4 | 4 | 46 | 10889.02 | 150.53 | 2.1% | passed |
| beinsum_f64_b1024_m4n4k4_direct_alloc_auto | concrete-einsum / allocating / owned / direct | auto | f64 | 1024×4×4×4 | 8 | 8 | 51 | 9159.33 | 87.17 | 0.7% | passed |
| beinsum_f64_b1024_m4n4k4_direct_into_auto | concrete-einsum / reused / owned / direct | auto | f64 | 1024×4×4×4 | 1 | 1 | 40 | 18642.70 | 88.38 | 0.3% | passed |
| beinsum_f64_b1024_m4n4k4_direct_into_auto | concrete-einsum / reused / owned / direct | auto | f64 | 1024×4×4×4 | 4 | 4 | 58 | 9677.48 | 50.00 | 0.3% | passed |
| beinsum_f64_b1024_m4n4k4_direct_into_auto | concrete-einsum / reused / owned / direct | auto | f64 | 1024×4×4×4 | 8 | 8 | 63 | 7694.38 | 71.98 | 0.8% | passed |
| chain3_f64_n4_einsum_alloc | concrete-einsum / allocating / owned / direct | auto | f64 | 1×4×4×4 | 1 | 1 | 32 | 19788.81 | 120.00 | 0.6% | passed |
| chain3_f64_n4_einsum_alloc | concrete-einsum / allocating / owned / direct | auto | f64 | 1×4×4×4 | 4 | 4 | 31 | 19932.32 | 187.24 | 5.6% | passed |
| chain3_f64_n4_einsum_alloc | concrete-einsum / allocating / owned / direct | auto | f64 | 1×4×4×4 | 8 | 8 | 31 | 19824.90 | 96.94 | 0.5% | passed |
| hadamard_f64_m64n64_dot_alloc | concrete / allocating / owned / direct | auto | f64 | 1×64×64×1 | 1 | 1 | 209 | 2484.52 | 23.95 | 3.2% | passed |
| hadamard_f64_m64n64_dot_alloc | concrete / allocating / owned / direct | auto | f64 | 1×64×64×1 | 4 | 4 | 215 | 2560.72 | 15.60 | 1.7% | passed |
| hadamard_f64_m64n64_dot_alloc | concrete / allocating / owned / direct | auto | f64 | 1×64×64×1 | 8 | 8 | 232 | 2532.56 | 18.15 | 1.3% | passed |
| hadamard_f64_m64n64_einsum_alloc | concrete-einsum / allocating / owned / direct | auto | f64 | 1×64×64×1 | 1 | 1 | 69 | 9019.16 | 72.33 | 0.6% | passed |
| hadamard_f64_m64n64_einsum_alloc | concrete-einsum / allocating / owned / direct | auto | f64 | 1×64×64×1 | 4 | 4 | 64 | 9276.92 | 103.73 | 3.2% | passed |
| hadamard_f64_m64n64_einsum_alloc | concrete-einsum / allocating / owned / direct | auto | f64 | 1×64×64×1 | 8 | 8 | 66 | 8997.30 | 46.30 | 2.5% | passed |

## Whole shape-sequence public-call diagnostics

One sample is the entire ordered sequence, with required planning/cache lookup inside the clock. Inputs, views, wrapping, bindings and retention containers are prepared first; outputs survive clock stop. The initialization pass and warmups are separate. Exact keys and ordering for every pass are in the raw row. Cold mode clears only the declared eager extension caches outside each sequence; it does not bypass lookup or retention. Capacity thrash bounds that store to one entry with four revisited keys. Concrete and eager three-operand streams are distinct workloads.

| Case | Provider | Threads | Calls/sequence | Median sequence ms | IQR ms | p90 ms | Maximum ms | CoV | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| stream_f64_fixed_len32_einsum_alloc | faer | 1 | 32 | 0.08 | 0.00 | 0.077 | 0.079 | 0.8% | passed |
| stream_f64_mixed_len32_einsum_alloc | faer | 1 | 32 | 0.08 | 0.00 | 0.080 | 0.084 | 1.7% | passed |
| stream_f64_fresh_len32_einsum_alloc | faer | 1 | 32 | 0.16 | 0.01 | 0.169 | 0.184 | 4.5% | passed |
| stream_f64_strides_len32_einsum_alloc | faer | 1 | 32 | 0.14 | 0.00 | 0.146 | 0.147 | 1.2% | passed |
| eager_stream_f64_fixed_len128_einsum3_alloc | faer | 1 | 128 | 0.68 | 0.00 | 0.684 | 0.689 | 0.6% | passed |
| eager_stream_f64_mixed_len128_einsum3_alloc | faer | 1 | 128 | 0.68 | 0.00 | 0.685 | 0.690 | 0.6% | passed |
| eager_stream_f64_fresh_len128_einsum3_alloc | faer | 1 | 128 | 3.23 | 0.07 | 3.289 | 3.386 | 1.7% | passed |
| eager_stream_f64_strides_len128_einsum3_alloc | faer | 1 | 128 | 0.98 | 0.00 | 0.988 | 0.992 | 0.5% | passed |
| stream_f64_fixed_len32_einsum_alloc | faer | 4 | 32 | 0.08 | 0.00 | 0.083 | 0.084 | 0.7% | passed |
| stream_f64_mixed_len32_einsum_alloc | faer | 4 | 32 | 0.08 | 0.00 | 0.085 | 0.142 | 17.3% | passed (NOISY; inconclusive) |
| stream_f64_fresh_len32_einsum_alloc | faer | 4 | 32 | 0.16 | 0.00 | 0.171 | 0.223 | 9.5% | passed |
| stream_f64_strides_len32_einsum_alloc | faer | 4 | 32 | 0.14 | 0.00 | 0.145 | 0.146 | 1.0% | passed |
| eager_stream_f64_fixed_len128_einsum3_alloc | faer | 4 | 128 | 0.77 | 0.04 | 0.807 | 0.814 | 3.6% | passed |
| eager_stream_f64_mixed_len128_einsum3_alloc | faer | 4 | 128 | 0.77 | 0.05 | 0.802 | 0.843 | 4.2% | passed |
| eager_stream_f64_fresh_len128_einsum3_alloc | faer | 4 | 128 | 3.34 | 0.06 | 3.400 | 3.431 | 1.4% | passed |
| eager_stream_f64_strides_len128_einsum3_alloc | faer | 4 | 128 | 1.00 | 0.01 | 1.021 | 1.036 | 1.0% | passed |
| stream_f64_fixed_len32_einsum_alloc | faer | 8 | 32 | 0.08 | 0.00 | 0.081 | 0.082 | 0.8% | passed |
| stream_f64_mixed_len32_einsum_alloc | faer | 8 | 32 | 0.08 | 0.00 | 0.081 | 0.082 | 1.0% | passed |
| stream_f64_fresh_len32_einsum_alloc | faer | 8 | 32 | 0.17 | 0.00 | 0.171 | 0.184 | 3.6% | passed |
| stream_f64_strides_len32_einsum_alloc | faer | 8 | 32 | 0.14 | 0.00 | 0.146 | 0.147 | 0.9% | passed |
| eager_stream_f64_fixed_len128_einsum3_alloc | faer | 8 | 128 | 0.78 | 0.05 | 0.814 | 0.821 | 4.0% | passed |
| eager_stream_f64_mixed_len128_einsum3_alloc | faer | 8 | 128 | 0.78 | 0.04 | 0.807 | 0.816 | 3.7% | passed |
| eager_stream_f64_fresh_len128_einsum3_alloc | faer | 8 | 128 | 3.30 | 0.08 | 3.381 | 3.467 | 2.0% | passed |
| eager_stream_f64_strides_len128_einsum3_alloc | faer | 8 | 128 | 1.01 | 0.02 | 1.027 | 1.040 | 1.2% | passed |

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
  "latency_case_processes_seconds": 28.155764590017498,
  "separate_cache_diagnostics_seconds": 0.20640654489398003,
  "collection_total_seconds": 28.362171324901283
}
```

Wall observations `wall_collection_t4.json`:
```json
{
  "latency_case_processes_seconds": 26.8292717509903,
  "separate_cache_diagnostics_seconds": 0.20259401807561517,
  "collection_total_seconds": 27.031865949044004
}
```

Wall observations `wall_collection_t8.json`:
```json
{
  "latency_case_processes_seconds": 26.812750856857747,
  "separate_cache_diagnostics_seconds": 0.20202020113356411,
  "collection_total_seconds": 27.014771247981116
}
```

Wall observations `wall_command.json`:
```json
{
  "command_seconds_through_collection": 100.347947457,
  "scope": "command startup through collection; excludes report rendering and publication",
  "budget_seconds": 300.0,
  "budget_status": "within_budget"
}
```

Wall observations `wall_phases.json`:
```json
{
  "build_and_checkout_seconds": 0.111968388,
  "validation_metadata_and_collection_seconds": 100.181290778,
  "command_before_report_seconds": 100.293259166
}
```
