# CPU Performance-Issue Workloads

- Suite: `cpu/perf_issues`
- Raw run: `data/results/amd-cpu/cpu/perf_issues/20261224_193256`

## CPU Information

- Model: `AMD EPYC 7763 64-Core Processor`
- Vendor: `AuthenticAMD`
- Logical CPUs: `4`
- Sockets: `1`
- Cores per socket: `2`
- Threads per core: `2`
- NUMA nodes: `1`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-7.0.0-1024-azure-x86_64-with-glibc2.39`
- L3 domains (shared CPUs): `0-3`
- Container: `devcontainer`

## run_t1

Full metadata: `data/results/amd-cpu/cpu/perf_issues/20261224_193256/run_t1.yaml`

```yaml
timestamp: '2026-12-24T19:32:56Z'
tenferro_rs:
  path: /workspaces/tenferro-benchmark/extern/tenferro-rs
  commit: 4a9a7fdca885c1717fdf5a7c7c6246920e796dcd
  dirty: false
  features:
  - native
  resolved_path: /workspaces/tenferro-benchmark/extern/tenferro-rs
environment:
  container: devcontainer
  hostname: 762392d457f9
  os: Linux-7.0.0-1024-azure-x86_64-with-glibc2.39
  arch: x86_64
  cpu: x86_64
  affinity:
    pinning: none
    requested_measured_cpus: null
    observer_cpus: null
    override_of: null
    thread_budget: '1'
    measured_cpus: 0-3
    l3_domains:
    - 0-3
    cpu_boost: null
    scaling_governor: null
    scaling_driver: null
  env:
    OMP_NUM_THREADS: '1'
    OMP_THREAD_LIMIT: '1'
    OMP_DYNAMIC: 'FALSE'
    RAYON_NUM_THREADS: '1'
    BENCHMARK_TARGET_PROFILE: amd-cpu
    BENCHMARK_COMMIT: 6aeb4af3cbe6d1c282837e2c0b069c2caa56910d
    OPENBLAS_NUM_THREADS: '1'
    MATMUL_NUM_THREADS: '1'
    GOTO_NUM_THREADS: '1'
    MKL_NUM_THREADS: '1'
    MKL_DYNAMIC: 'FALSE'
    VECLIB_MAXIMUM_THREADS: '1'
    VECLIB_NUM_THREADS: '1'
    NUMEXPR_NUM_THREADS: '1'
    BLIS_NUM_THREADS: '1'
    PJRT_NPROC: '1'
    XLA_FLAGS: --xla_cpu_multi_thread_eigen=false --xla_cpu_experimental_ynn_fusion_type=
      intra_op_parallelism_threads=1
    JULIA_NUM_THREADS: '1'
    PUBLICATION_GATE_PROFILE: quick
    USE_CUDA: '0'
    BENCHMARK_BUILD_PROFILE: release
    RUSTC_VERSION: rustc 1.101.0 (4fe83d837 2026-12-22)
    BENCH_INSTANCE: null
```

## run_t4

Full metadata: `data/results/amd-cpu/cpu/perf_issues/20261224_193256/run_t4.yaml`

```yaml
timestamp: '2026-12-24T19:41:07Z'
tenferro_rs:
  path: /workspaces/tenferro-benchmark/extern/tenferro-rs
  commit: 4a9a7fdca885c1717fdf5a7c7c6246920e796dcd
  dirty: false
  features:
  - native
  resolved_path: /workspaces/tenferro-benchmark/extern/tenferro-rs
environment:
  container: devcontainer
  hostname: 762392d457f9
  os: Linux-7.0.0-1024-azure-x86_64-with-glibc2.39
  arch: x86_64
  cpu: x86_64
  affinity:
    pinning: none
    requested_measured_cpus: null
    observer_cpus: null
    override_of: null
    thread_budget: '4'
    measured_cpus: 0-3
    l3_domains:
    - 0-3
    cpu_boost: null
    scaling_governor: null
    scaling_driver: null
  env:
    OMP_NUM_THREADS: '4'
    OMP_THREAD_LIMIT: '4'
    OMP_DYNAMIC: 'FALSE'
    RAYON_NUM_THREADS: '4'
    BENCHMARK_TARGET_PROFILE: amd-cpu
    BENCHMARK_COMMIT: 6aeb4af3cbe6d1c282837e2c0b069c2caa56910d
    OPENBLAS_NUM_THREADS: '4'
    MATMUL_NUM_THREADS: '4'
    GOTO_NUM_THREADS: '4'
    MKL_NUM_THREADS: '4'
    MKL_DYNAMIC: 'FALSE'
    VECLIB_MAXIMUM_THREADS: '4'
    VECLIB_NUM_THREADS: '4'
    NUMEXPR_NUM_THREADS: '4'
    BLIS_NUM_THREADS: '4'
    PJRT_NPROC: '4'
    XLA_FLAGS: --xla_cpu_multi_thread_eigen=true --xla_cpu_experimental_ynn_fusion_type=
      intra_op_parallelism_threads=4
    JULIA_NUM_THREADS: '4'
    PUBLICATION_GATE_PROFILE: quick
    USE_CUDA: '0'
    BENCHMARK_BUILD_PROFILE: release
    RUSTC_VERSION: rustc 1.101.0 (4fe83d837 2026-12-22)
    BENCH_INSTANCE: null
```

## Case status

- Manifest: `cpu/perf_issues` version 33, coverage `quick`, effort `standard`
- Expected 880, selected 880, executed 864, unsupported 0, failed 0, skipped 16, missing 0, noisy 109.
- Complete: **NO** — only executed cases count as covered; unsupported, skipped, failed, missing and unselected cases never do.

| expected | selected | executed | unsupported | failed | skipped | missing | noisy |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 880 | 880 | 864 | 0 | 0 | 16 | 0 | 109 |

- Skipped: `followup_fft_irfft_direct-shared@t1`, `followup_fft_irfft_mkl-dfti@t1`, `followup_fft_rfft_direct-shared@t1`, `followup_fft_rfft_mkl-dfti@t1`, `followup_fft_fft_direct-shared@t1`, `followup_fft_fft_mkl-dfti@t1`, `followup_fft_ifft_direct-shared@t1`, `followup_fft_ifft_mkl-dfti@t1`, `followup_fft_irfft_direct-shared@t4`, `followup_fft_irfft_mkl-dfti@t4`, `followup_fft_rfft_direct-shared@t4`, `followup_fft_rfft_mkl-dfti@t4`, `followup_fft_fft_direct-shared@t4`, `followup_fft_fft_mkl-dfti@t4`, `followup_fft_ifft_direct-shared@t4`, `followup_fft_ifft_mkl-dfti@t4`
- Noisy: `conj_dot_c64_pytorch-vdot_len100@t1`, `layer_norm_f32_pytorch-fused_d1024_len8_b8@t1`, `metadata_transpose_view_f64_rank8_t1@t1`, `metadata_transpose_view_f64_rank8_t1_julia-base@t1`, `followup_index_gather_direct-shared@t1`, `followup_index_scatter_pytorch@t1`, `followup_metadata_slice_view_julia-base@t1`, `followup_metadata_reshape_view_julia-base@t1`, `eager_leaf_import_f32_variable_from_784x128@t1`, `erased_construct_f64_col_n8@t1`, `erased_construct_f64_row_n8@t1`, `eager_leaf_owned_f64_variable_from_2048x2048_t1@t1`, `eager_leaf_owned_f64_variable_from_2048x2048_pytorch_t1@t1`, `small_batched_matmul_c64_3x3_b4096_overwrite@t1`, `small_batched_matmul_c64_3x3_b4096_accumulate_direct-loop@t1`, `small_batched_matmul_c64_4x4_b256_overwrite@t1`, `small_batched_matmul_c64_4x4_b256_accumulate@t1`, `small_batched_matmul_c64_4x4_b256_accumulate_direct-loop@t1`, `transposed_block_view_c64_4x4_b4096@t1`, `two_operand_einsum_f64_2x2_string@t4`, `two_operand_einsum_f64_2x2_subscripts@t4`, `two_operand_einsum_f64_2x2_prepared@t4`, `two_operand_einsum_f64_2x2_dot-general@t4`, `two_operand_einsum_f64_16x16_subscripts@t4`, `two_operand_einsum_f64_16x16_prepared@t4`, `two_operand_einsum_f64_16x16_dot-general@t4`, `two_operand_einsum_c64_2x2_string@t4`, `two_operand_einsum_c64_2x2_subscripts@t4`, `two_operand_einsum_c64_2x2_prepared@t4`, `two_operand_einsum_c64_2x2_dot-general@t4`, `two_operand_einsum_c64_16x16_string@t4`, `two_operand_einsum_c64_16x16_subscripts@t4`, `two_operand_einsum_c64_16x16_prepared@t4`, `two_operand_einsum_c64_16x16_dot-general@t4`, `two_operand_einsum_f64_abc_cef_abef_string@t4`, `two_operand_einsum_f64_abc_cef_abef_subscripts@t4`, `two_operand_einsum_f64_abc_cef_abef_prepared@t4`, `decode_proj_f32_host-sgemm_in1024_out4096_len64@t4`, `conj_dot_f64_dot-general-rank1_len100@t4`, `conj_dot_f64_dot-general-rank1_len10000@t4` (+69 more)

Numerical checks: **864/880 recorded rows passed** (case × thread count).

## Steady-state operation rows

Each batch is one wall-clock interval over many operations; every output is retained until the clock stops. Median and inclusive IQR are per operation, in nanoseconds; CoV is sample standard deviation / mean (NOISY means CoV > 10%, a descriptive label only). Setup (inputs, backends, runtimes, session entry, tracing/compilation, preparation) is outside timing; Planning intrinsic to a one-shot public API stays inside that call and is named in its timer note; faer-direct and host-sgemm write into a preallocated output, the tenferro and PyTorch arms allocate their output. The thin_complex_gemm faer-direct arm instead allocates its output inside timing to match its product references. `reference_for` in the case file names the case each reference arm is compared with. GPU batches end with one device synchronize (a per-call synchronize where the transfer is the operation); the Threads column is the host thread setting.

### Compute- and bandwidth-bound operations

| Case ID | Layout class | Issues | Arm | Backend | Dtype | Workload | Threads | Ops/batch | Median ns/op | IQR ns | CoV | Status |
|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|---|
| eager_leaf_import_f32_variable_from_1024x1024 | — | #2771 | owned-import | tenferro-rs | f32 | rows=1024, cols=1024, op=variable_from | 1 | 128 | 696.1 | 42.2 | 9.4% | ok |
| eager_leaf_import_f32_variable_from_1024x1024_payload-build | — | #2771 | payload-build | tenferro-rs | f32 | rows=1024, cols=1024, op=variable_from | 1 | 4 | 1695422.5 | 43098.2 | 3.2% | ok |
| eager_leaf_owned_f64_constant_from_2048x2048_t1 | — | #2771 #2860 | eager-leaf-import | tenferro-rs | f64 | op=constant_from, shape=[2048, 2048] | 1 | 16 | 1094.6 | 106.5 | 6.7% | ok |
| eager_leaf_owned_f64_constant_from_2048x2048_pytorch_t1 | — | #2771 #2860 | pytorch-zero-copy | pytorch-cpu | f64 | op=constant_from, shape=[2048, 2048] | 1 | 4096 | 599.0 | 18.2 | 2.0% | ok |
| eager_leaf_owned_f64_constant_from_2048x2048_copy_control_t1 | — | #2771 #2860 | copy-control | rust-loop | f64 | op=constant_from, shape=[2048, 2048] | 1 | 1 | 16694497.0 | 274298.0 | 1.0% | ok |
| eager_leaf_owned_f64_variable_from_2048x2048_t1 | — | #2771 #2860 | eager-leaf-import | tenferro-rs | f64 | op=variable_from, shape=[2048, 2048] | 1 | 16 | 1219.1 | 141.5 | 10.1% | NOISY |
| eager_leaf_owned_f64_variable_from_2048x2048_pytorch_t1 | — | #2771 #2860 | pytorch-zero-copy | pytorch-cpu | f64 | op=variable_from, shape=[2048, 2048] | 1 | 4096 | 597.1 | 13.4 | 248.9% | NOISY |
| eager_leaf_owned_f64_variable_from_2048x2048_copy_control_t1 | — | #2771 #2860 | copy-control | rust-loop | f64 | op=variable_from, shape=[2048, 2048] | 1 | 1 | 16685901.0 | 86676.5 | 0.9% | ok |
| softmax_f64_pool_serial_1024x4096 | — | #2273 #2274 #2276 | serial | tenferro-rs | f64 | rows=1024, cols=4096, axis=0 | 1 | 1 | 17451213.0 | 50865.0 | 0.2% | ok |
| softmax_f64_pool_pytorch_t1_1024x4096 | — | #2273 #2274 #2276 | pytorch | pytorch-cpu | f64 | rows=1024, cols=4096, axis=0 | 1 | 1 | 24514428.0 | 102115.5 | 0.4% | ok |
| small_batched_matmul_c64_2x2_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=2, batch=32769, mode=overwrite | 1 | 16 | 133207.3 | 1592.6 | 0.9% | ok |
| small_batched_matmul_c64_2x2_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=2, batch=32769, mode=overwrite | 1 | 16 | 170137.7 | 798.7 | 0.5% | ok |
| small_batched_matmul_c64_2x2_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=2, batch=32769, mode=accumulate | 1 | 16 | 160439.5 | 1652.8 | 0.9% | ok |
| small_batched_matmul_c64_2x2_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=2, batch=32769, mode=accumulate | 1 | 16 | 205859.4 | 1211.6 | 1.0% | ok |
| small_batched_matmul_c64_3x3_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=3, batch=4096, mode=overwrite | 1 | 16 | 196446.2 | 10284.6 | 16.0% | NOISY |
| small_batched_matmul_c64_3x3_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=3, batch=4096, mode=overwrite | 1 | 32 | 68495.0 | 584.9 | 3.7% | ok |
| small_batched_matmul_c64_3x3_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=3, batch=4096, mode=accumulate | 1 | 16 | 121119.1 | 1667.2 | 2.1% | ok |
| small_batched_matmul_c64_3x3_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=3, batch=4096, mode=accumulate | 1 | 16 | 79881.9 | 1081.4 | 12.3% | NOISY |
| small_batched_matmul_c64_3x3_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=3, batch=32769, mode=overwrite | 1 | 2 | 1002926.0 | 6722.8 | 1.5% | ok |
| small_batched_matmul_c64_3x3_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=3, batch=32769, mode=overwrite | 1 | 4 | 547870.0 | 4934.4 | 0.6% | ok |
| small_batched_matmul_c64_3x3_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=3, batch=32769, mode=accumulate | 1 | 2 | 1106154.5 | 16851.5 | 0.9% | ok |
| small_batched_matmul_c64_3x3_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=3, batch=32769, mode=accumulate | 1 | 4 | 632107.5 | 3118.4 | 0.5% | ok |
| small_batched_matmul_c64_4x4_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=4, batch=4096, mode=overwrite | 1 | 8 | 284725.1 | 2250.4 | 3.3% | ok |
| small_batched_matmul_c64_4x4_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=4, batch=4096, mode=overwrite | 1 | 16 | 178027.4 | 1426.1 | 1.0% | ok |
| small_batched_matmul_c64_4x4_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=4, batch=4096, mode=accumulate | 1 | 8 | 283065.8 | 3449.6 | 1.2% | ok |
| small_batched_matmul_c64_4x4_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=4, batch=4096, mode=accumulate | 1 | 16 | 204923.4 | 792.1 | 0.3% | ok |
| small_batched_matmul_c64_4x4_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=4, batch=32769, mode=overwrite | 1 | 1 | 2299682.0 | 10349.5 | 0.3% | ok |
| small_batched_matmul_c64_4x4_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=4, batch=32769, mode=overwrite | 1 | 2 | 1451115.0 | 10419.8 | 1.4% | ok |
| small_batched_matmul_c64_4x4_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=4, batch=32769, mode=accumulate | 1 | 1 | 2241433.0 | 14732.5 | 0.8% | ok |
| small_batched_matmul_c64_4x4_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=4, batch=32769, mode=accumulate | 1 | 2 | 1655732.5 | 9858.2 | 0.9% | ok |
| small_batched_matmul_c64_5x5_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=5, batch=4096, mode=overwrite | 1 | 4 | 570374.8 | 2984.4 | 0.6% | ok |
| small_batched_matmul_c64_5x5_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=5, batch=4096, mode=overwrite | 1 | 8 | 419394.6 | 2418.2 | 0.4% | ok |
| small_batched_matmul_c64_5x5_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=5, batch=4096, mode=accumulate | 1 | 4 | 547616.8 | 4603.6 | 2.7% | ok |
| small_batched_matmul_c64_5x5_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=5, batch=4096, mode=accumulate | 1 | 8 | 447363.1 | 1839.7 | 0.5% | ok |
| small_batched_matmul_c64_5x5_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=5, batch=32769, mode=overwrite | 1 | 1 | 4412755.0 | 46748.0 | 0.8% | ok |
| small_batched_matmul_c64_5x5_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=5, batch=32769, mode=overwrite | 1 | 1 | 3360215.0 | 23183.5 | 0.9% | ok |
| small_batched_matmul_c64_5x5_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=5, batch=32769, mode=accumulate | 1 | 1 | 4471374.0 | 12859.5 | 0.7% | ok |
| small_batched_matmul_c64_5x5_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=5, batch=32769, mode=accumulate | 1 | 1 | 3603952.0 | 22798.0 | 0.5% | ok |
| small_batched_matmul_c64_8x8_b256_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=8, batch=256, mode=overwrite | 1 | 32 | 64362.2 | 943.8 | 1.0% | ok |
| small_batched_matmul_c64_8x8_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=8, batch=256, mode=overwrite | 1 | 32 | 88658.4 | 699.9 | 0.6% | ok |
| small_batched_matmul_c64_8x8_b256_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=8, batch=256, mode=accumulate | 1 | 32 | 62212.9 | 301.5 | 0.6% | ok |
| small_batched_matmul_c64_8x8_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=8, batch=256, mode=accumulate | 1 | 32 | 94576.0 | 821.2 | 1.7% | ok |
| small_batched_matmul_c64_8x8_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=8, batch=4096, mode=overwrite | 1 | 2 | 1007690.0 | 5011.8 | 0.3% | ok |
| small_batched_matmul_c64_8x8_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=8, batch=4096, mode=overwrite | 1 | 2 | 1404702.5 | 2762.8 | 0.2% | ok |
| small_batched_matmul_c64_8x8_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=8, batch=4096, mode=accumulate | 1 | 4 | 984591.8 | 4343.0 | 0.5% | ok |
| small_batched_matmul_c64_8x8_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=8, batch=4096, mode=accumulate | 1 | 2 | 1506212.5 | 10482.0 | 0.7% | ok |
| small_batched_matmul_c64_8x8_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=8, batch=32769, mode=overwrite | 1 | 1 | 8470896.0 | 49792.5 | 0.6% | ok |
| small_batched_matmul_c64_8x8_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=8, batch=32769, mode=overwrite | 1 | 1 | 11960905.0 | 72545.5 | 0.4% | ok |
| small_batched_matmul_c64_8x8_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=8, batch=32769, mode=accumulate | 1 | 1 | 8308042.0 | 62161.5 | 0.8% | ok |
| small_batched_matmul_c64_8x8_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=8, batch=32769, mode=accumulate | 1 | 1 | 12639915.0 | 28470.5 | 0.2% | ok |
| small_batched_matmul_f64_2x2_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=2, batch=32769, mode=overwrite | 1 | 64 | 50732.9 | 265.1 | 0.6% | ok |
| small_batched_matmul_f64_2x2_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=2, batch=32769, mode=overwrite | 1 | 64 | 58182.9 | 488.8 | 1.3% | ok |
| small_batched_matmul_f64_2x2_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=2, batch=32769, mode=accumulate | 1 | 64 | 58983.6 | 473.4 | 0.5% | ok |
| small_batched_matmul_f64_2x2_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=2, batch=32769, mode=accumulate | 1 | 32 | 74447.4 | 503.0 | 0.5% | ok |
| small_batched_matmul_f64_3x3_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=3, batch=4096, mode=overwrite | 1 | 128 | 21298.1 | 222.0 | 1.0% | ok |
| small_batched_matmul_f64_3x3_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=3, batch=4096, mode=overwrite | 1 | 128 | 19674.8 | 162.5 | 0.6% | ok |
| small_batched_matmul_f64_3x3_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=3, batch=4096, mode=accumulate | 1 | 128 | 25931.3 | 147.5 | 1.1% | ok |
| small_batched_matmul_f64_3x3_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=3, batch=4096, mode=accumulate | 1 | 128 | 24872.0 | 123.5 | 0.7% | ok |
| small_batched_matmul_f64_3x3_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=3, batch=32769, mode=overwrite | 1 | 16 | 164968.0 | 1375.7 | 0.5% | ok |
| small_batched_matmul_f64_3x3_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=3, batch=32769, mode=overwrite | 1 | 16 | 158760.8 | 900.5 | 0.7% | ok |
| small_batched_matmul_f64_3x3_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=3, batch=32769, mode=accumulate | 1 | 16 | 188701.8 | 574.2 | 0.3% | ok |
| small_batched_matmul_f64_3x3_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=3, batch=32769, mode=accumulate | 1 | 16 | 197974.2 | 1080.8 | 0.5% | ok |
| small_batched_matmul_f64_4x4_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=4, batch=4096, mode=overwrite | 1 | 32 | 109804.2 | 587.2 | 0.7% | ok |
| small_batched_matmul_f64_4x4_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=4, batch=4096, mode=overwrite | 1 | 64 | 46690.5 | 340.4 | 0.9% | ok |
| small_batched_matmul_f64_4x4_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=4, batch=4096, mode=accumulate | 1 | 32 | 107514.0 | 971.0 | 0.7% | ok |
| small_batched_matmul_f64_4x4_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=4, batch=4096, mode=accumulate | 1 | 64 | 57943.6 | 503.7 | 0.5% | ok |
| small_batched_matmul_f64_4x4_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=4, batch=32769, mode=overwrite | 1 | 4 | 767120.5 | 2102.9 | 0.5% | ok |
| small_batched_matmul_f64_4x4_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=4, batch=32769, mode=overwrite | 1 | 8 | 374812.6 | 1869.9 | 0.4% | ok |
| small_batched_matmul_f64_4x4_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=4, batch=32769, mode=accumulate | 1 | 4 | 820903.2 | 6519.6 | 1.4% | ok |
| small_batched_matmul_f64_4x4_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=4, batch=32769, mode=accumulate | 1 | 8 | 459981.9 | 4428.9 | 1.1% | ok |
| small_batched_matmul_f64_5x5_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=5, batch=4096, mode=overwrite | 1 | 16 | 162368.2 | 2245.1 | 1.0% | ok |
| small_batched_matmul_f64_5x5_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=5, batch=4096, mode=overwrite | 1 | 32 | 90022.2 | 382.1 | 0.5% | ok |
| small_batched_matmul_f64_5x5_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=5, batch=4096, mode=accumulate | 1 | 16 | 164509.1 | 747.0 | 0.4% | ok |
| small_batched_matmul_f64_5x5_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=5, batch=4096, mode=accumulate | 1 | 32 | 104454.8 | 712.1 | 1.5% | ok |
| small_batched_matmul_f64_5x5_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=5, batch=32769, mode=overwrite | 1 | 2 | 1030749.0 | 4573.2 | 0.6% | ok |
| small_batched_matmul_f64_5x5_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=5, batch=32769, mode=overwrite | 1 | 4 | 728836.0 | 5400.1 | 0.9% | ok |
| small_batched_matmul_f64_5x5_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=5, batch=32769, mode=accumulate | 1 | 2 | 1152025.0 | 10109.0 | 0.9% | ok |
| small_batched_matmul_f64_5x5_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=5, batch=32769, mode=accumulate | 1 | 4 | 846654.0 | 4756.4 | 0.5% | ok |
| small_batched_matmul_f64_8x8_b256_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=8, batch=256, mode=overwrite | 1 | 128 | 20450.8 | 113.7 | 0.6% | ok |
| small_batched_matmul_f64_8x8_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=8, batch=256, mode=overwrite | 1 | 128 | 24566.0 | 186.1 | 0.7% | ok |
| small_batched_matmul_f64_8x8_b256_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=8, batch=256, mode=accumulate | 1 | 128 | 20725.7 | 375.9 | 1.4% | ok |
| small_batched_matmul_f64_8x8_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=8, batch=256, mode=accumulate | 1 | 128 | 27284.5 | 238.0 | 0.9% | ok |
| small_batched_matmul_f64_8x8_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=8, batch=4096, mode=overwrite | 1 | 8 | 323709.5 | 1280.5 | 0.4% | ok |
| small_batched_matmul_f64_8x8_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=8, batch=4096, mode=overwrite | 1 | 8 | 391099.2 | 3263.6 | 0.5% | ok |
| small_batched_matmul_f64_8x8_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=8, batch=4096, mode=accumulate | 1 | 8 | 325829.6 | 2420.8 | 0.7% | ok |
| small_batched_matmul_f64_8x8_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=8, batch=4096, mode=accumulate | 1 | 8 | 442256.2 | 1949.9 | 0.4% | ok |
| small_batched_matmul_f64_8x8_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=8, batch=32769, mode=overwrite | 1 | 1 | 2652323.0 | 15393.5 | 0.5% | ok |
| small_batched_matmul_f64_8x8_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=8, batch=32769, mode=overwrite | 1 | 1 | 3190098.0 | 16295.5 | 0.4% | ok |
| small_batched_matmul_f64_8x8_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=8, batch=32769, mode=accumulate | 1 | 1 | 2677680.0 | 14501.5 | 0.5% | ok |
| small_batched_matmul_f64_8x8_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=8, batch=32769, mode=accumulate | 1 | 1 | 3596589.0 | 22903.5 | 0.5% | ok |
| transposed_block_view_c64_2x2_b4096 | — | #2752 | view | tenferro-rs | c64 | n=2, batch=4096 | 1 | 32 | 22401.3 | 1706.3 | 5.5% | ok |
| transposed_block_copy_c64_2x2_b4096 | — | #2752 | copy | tenferro-rs | c64 | n=2, batch=4096 | 1 | 32 | 34085.7 | 736.5 | 3.5% | ok |
| transposed_block_view_c64_4x4_b4096 | — | #2752 | view | tenferro-rs | c64 | n=4, batch=4096 | 1 | 8 | 91280.8 | 7466.6 | 10.5% | NOISY |
| transposed_block_copy_c64_4x4_b4096 | — | #2752 | copy | tenferro-rs | c64 | n=4, batch=4096 | 1 | 8 | 106927.6 | 3745.2 | 4.6% | ok |
| transposed_block_view_f64_2x2_b4096 | — | #2752 | view | tenferro-rs | f64 | n=2, batch=4096 | 1 | 64 | 15246.0 | 331.9 | 1.9% | ok |
| transposed_block_copy_f64_2x2_b4096 | — | #2752 | copy | tenferro-rs | f64 | n=2, batch=4096 | 1 | 64 | 19145.7 | 339.0 | 1.9% | ok |
| transposed_block_view_f64_4x4_b4096 | — | #2752 | view | tenferro-rs | f64 | n=4, batch=4096 | 1 | 16 | 69461.8 | 2697.2 | 5.3% | ok |
| transposed_block_copy_f64_4x4_b4096 | — | #2752 | copy | tenferro-rs | f64 | n=4, batch=4096 | 1 | 16 | 64068.0 | 1218.2 | 3.3% | ok |
| gemm_f32_mm256_t1 | — | #2764 #2979 #2964 #2922 | dot-general-into | tenferro-rs | f32 | n=256 | 1 | 8 | 346962.9 | 1744.5 | 0.4% | ok |
| gemm_f32_mm256_t1_pytorch | — | #2764 #2979 #2964 #2922 | pytorch | pytorch-cpu | f32 | n=256 | 1 | 8 | 365430.0 | 2955.5 | 0.6% | ok |
| gemm_c32_mm256_t1 | — | #2764 #2979 #2964 #2922 | dot-general-into | tenferro-rs | c32 | n=256 | 1 | 2 | 1391914.5 | 5207.2 | 0.3% | ok |
| gemm_c32_mm256_t1_pytorch | — | #2764 #2979 #2964 #2922 | pytorch | pytorch-cpu | c32 | n=256 | 1 | 2 | 1384671.0 | 8906.5 | 0.5% | ok |
| eager_sampled_einsum_at_f64_l24_r16_g32_b2048 | — | #637 | eager-at | tenferro-rs | f64 | l=24, r=16, g=32, b=2048 | 1 | 2 | 1417923.0 | 30892.5 | 1.5% | ok |
| eager_sampled_einsum_at_prepared_f64_l24_r16_g32_b2048 | — | #637 | prepared-plan | tenferro-rs | f64 | l=24, r=16, g=32, b=2048 | 1 | 2 | 1339055.0 | 10520.2 | 0.8% | ok |
| eager_sampled_einsum_at_f64_l24_r16_g32_b2048_pytorch | — | #637 | pytorch | pytorch-cpu | f64 | l=24, r=16, g=32, b=2048 | 1 | 1 | 13345259.0 | 75706.5 | 0.4% | ok |
| eager_leaf_owned_f64_constant_from_2048x2048_t4 | — | #2771 #2860 | eager-leaf-import | tenferro-rs | f64 | op=constant_from, shape=[2048, 2048] | 4 | 16 | 1152.8 | 122.4 | 6.7% | ok |
| eager_leaf_owned_f64_constant_from_2048x2048_pytorch_t4 | — | #2771 #2860 | pytorch-zero-copy | pytorch-cpu | f64 | op=constant_from, shape=[2048, 2048] | 4 | 4096 | 597.6 | 16.3 | 2.4% | ok |
| eager_leaf_owned_f64_constant_from_2048x2048_copy_control_t4 | — | #2771 #2860 | copy-control | rust-loop | f64 | op=constant_from, shape=[2048, 2048] | 4 | 1 | 16822295.0 | 84082.0 | 4.0% | ok |
| eager_leaf_owned_f64_variable_from_2048x2048_t4 | — | #2771 #2860 | eager-leaf-import | tenferro-rs | f64 | op=variable_from, shape=[2048, 2048] | 4 | 16 | 1205.4 | 159.0 | 7.9% | ok |
| eager_leaf_owned_f64_variable_from_2048x2048_pytorch_t4 | — | #2771 #2860 | pytorch-zero-copy | pytorch-cpu | f64 | op=variable_from, shape=[2048, 2048] | 4 | 4096 | 600.6 | 15.6 | 1.9% | ok |
| eager_leaf_owned_f64_variable_from_2048x2048_copy_control_t4 | — | #2771 #2860 | copy-control | rust-loop | f64 | op=variable_from, shape=[2048, 2048] | 4 | 1 | 16521928.0 | 339480.0 | 1.4% | ok |
| softmax_f64_pool_pool4_1024x4096 | — | #2273 #2274 #2276 | pool4 | tenferro-rs | f64 | rows=1024, cols=4096, axis=0 | 4 | 1 | 6595927.0 | 30302.0 | 3.6% | ok |
| softmax_f64_pool_pytorch_t4_1024x4096 | — | #2273 #2274 #2276 | pytorch | pytorch-cpu | f64 | rows=1024, cols=4096, axis=0 | 4 | 1 | 8839867.0 | 352975.5 | 2.5% | ok |
| gemm_f32_mm256_t4 | — | #2764 #2979 #2964 #2922 | dot-general-into | tenferro-rs | f32 | n=256 | 4 | 16 | 200021.2 | 913.2 | 0.4% | ok |
| gemm_f32_mm256_t4_pytorch | — | #2764 #2979 #2964 #2922 | pytorch | pytorch-cpu | f32 | n=256 | 4 | 8 | 253575.9 | 2487.2 | 2.6% | ok |
| gemm_c32_mm256_t4 | — | #2764 #2979 #2964 #2922 | dot-general-into | tenferro-rs | c32 | n=256 | 4 | 4 | 711326.5 | 4776.5 | 0.5% | ok |
| gemm_c32_mm256_t4_pytorch | — | #2764 #2979 #2964 #2922 | pytorch | pytorch-cpu | c32 | n=256 | 4 | 4 | 963491.0 | 2838.9 | 0.3% | ok |

### Latency and per-call overhead

These rows measure dispatch/operation latency; they do not measure compute throughput.

| Case ID | Layout class | Issues | Arm | Backend | Dtype | Workload | Threads | Ops/batch | Median ns/op | IQR ns | CoV | Status |
|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|---|
| two_operand_einsum_f64_2x2_string | — | #2325 #2324 | string | tenferro-rs | f64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 1024 | 2691.4 | 18.0 | 1.9% | ok |
| two_operand_einsum_f64_2x2_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | f64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 1024 | 1852.5 | 30.5 | 2.1% | ok |
| two_operand_einsum_f64_2x2_prepared | — | #2325 #2324 | prepared | tenferro-rs | f64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 2048 | 1496.6 | 22.2 | 2.8% | ok |
| two_operand_einsum_f64_2x2_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | f64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 2048 | 1222.3 | 6.3 | 3.2% | ok |
| two_operand_einsum_f64_2x2_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | f64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 256 | 12084.5 | 73.6 | 0.6% | ok |
| two_operand_einsum_f64_16x16_string | — | #2325 #2324 | string | tenferro-rs | f64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 1024 | 3117.1 | 21.1 | 1.5% | ok |
| two_operand_einsum_f64_16x16_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | f64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 1024 | 2248.5 | 15.1 | 1.8% | ok |
| two_operand_einsum_f64_16x16_prepared | — | #2325 #2324 | prepared | tenferro-rs | f64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 1024 | 1980.1 | 28.8 | 2.2% | ok |
| two_operand_einsum_f64_16x16_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | f64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 1024 | 1735.5 | 24.5 | 2.4% | ok |
| two_operand_einsum_f64_16x16_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | f64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 128 | 14092.9 | 196.9 | 1.3% | ok |
| two_operand_einsum_c64_2x2_string | — | #2325 #2324 | string | tenferro-rs | c64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 1024 | 2737.2 | 10.1 | 3.5% | ok |
| two_operand_einsum_c64_2x2_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | c64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 1024 | 1799.9 | 21.2 | 2.2% | ok |
| two_operand_einsum_c64_2x2_prepared | — | #2325 #2324 | prepared | tenferro-rs | c64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 2048 | 1498.2 | 3.6 | 2.4% | ok |
| two_operand_einsum_c64_2x2_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | c64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 2048 | 1256.2 | 4.4 | 2.7% | ok |
| two_operand_einsum_c64_2x2_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | c64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 256 | 12099.8 | 127.8 | 0.7% | ok |
| two_operand_einsum_c64_16x16_string | — | #2325 #2324 | string | tenferro-rs | c64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 512 | 3780.0 | 18.9 | 1.2% | ok |
| two_operand_einsum_c64_16x16_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | c64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 512 | 2908.1 | 21.1 | 2.0% | ok |
| two_operand_einsum_c64_16x16_prepared | — | #2325 #2324 | prepared | tenferro-rs | c64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 1024 | 2669.6 | 30.0 | 2.1% | ok |
| two_operand_einsum_c64_16x16_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | c64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 1024 | 2333.9 | 22.9 | 2.0% | ok |
| two_operand_einsum_c64_16x16_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | c64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 128 | 14151.9 | 315.2 | 3.8% | ok |
| two_operand_einsum_f64_abc_cef_abef_string | — | #2325 #2324 | string | tenferro-rs | f64 | m=8, k=2, n=16, format=abc,cef->abef | 1 | 1024 | 3230.8 | 26.9 | 1.5% | ok |
| two_operand_einsum_f64_abc_cef_abef_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | f64 | m=8, k=2, n=16, format=abc,cef->abef | 1 | 1024 | 2108.4 | 6.9 | 1.8% | ok |
| two_operand_einsum_f64_abc_cef_abef_prepared | — | #2325 #2324 | prepared | tenferro-rs | f64 | m=8, k=2, n=16, format=abc,cef->abef | 1 | 1024 | 1711.3 | 6.2 | 2.3% | ok |
| two_operand_einsum_f64_abc_cef_abef_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | f64 | m=8, k=2, n=16, format=abc,cef->abef | 1 | 1024 | 1535.8 | 11.6 | 2.4% | ok |
| two_operand_einsum_f64_abc_cef_abef_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | f64 | m=8, k=2, n=16, format=abc,cef->abef | 1 | 256 | 14706.3 | 121.1 | 7.5% | ok |
| thin_c64_gemm_1x141_141x282_t1 | — | #2524 #2416 #1099 | dot-general | tenferro-rs | c64 | m=1, k=141, n=282 | 1 | 128 | 18539.6 | 152.5 | 1.6% | ok |
| thin_c64_gemm_1x141_141x282_t1_faer-direct | — | #2524 #2416 #1099 | faer-direct | faer-direct | c64 | m=1, k=141, n=282 | 1 | 128 | 18431.9 | 309.6 | 1.1% | ok |
| thin_c64_gemm_1x141_141x282_t1_pytorch | — | #2524 #2416 #1099 | pytorch | pytorch-cpu | c64 | m=1, k=141, n=282 | 1 | 64 | 37077.9 | 463.5 | 0.8% | ok |
| thin_c64_gemm_2x141_141x282_t1 | — | #2524 #2416 #1099 | dot-general | tenferro-rs | c64 | m=2, k=141, n=282 | 1 | 64 | 29596.1 | 136.0 | 0.4% | ok |
| thin_c64_gemm_2x141_141x282_t1_faer-direct | — | #2524 #2416 #1099 | faer-direct | faer-direct | c64 | m=2, k=141, n=282 | 1 | 128 | 32323.5 | 201.4 | 0.4% | ok |
| thin_c64_gemm_2x141_141x282_t1_pytorch | — | #2524 #2416 #1099 | pytorch | pytorch-cpu | c64 | m=2, k=141, n=282 | 1 | 64 | 55663.6 | 555.7 | 1.3% | ok |
| thin_c64_gemm_8x141_141x282_t1 | — | #2524 #2416 #1099 | dot-general | tenferro-rs | c64 | m=8, k=141, n=282 | 1 | 32 | 69861.2 | 587.0 | 0.5% | ok |
| thin_c64_gemm_8x141_141x282_t1_faer-direct | — | #2524 #2416 #1099 | faer-direct | faer-direct | c64 | m=8, k=141, n=282 | 1 | 32 | 81936.6 | 2240.9 | 3.7% | ok |
| thin_c64_gemm_8x141_141x282_t1_pytorch | — | #2524 #2416 #1099 | pytorch | pytorch-cpu | c64 | m=8, k=141, n=282 | 1 | 32 | 80647.9 | 1111.0 | 1.0% | ok |
| decode_proj_f32_eager-shared_in1024_out1024_len8 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=1024, len=8 | 1 | 8 | 351032.4 | 1683.8 | 0.5% | ok |
| decode_proj_f32_faer-direct_in1024_out1024_len8 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=1024, len=8 | 1 | 8 | 348845.6 | 3750.8 | 3.6% | ok |
| decode_proj_f32_host-sgemm_in1024_out1024_len8 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=1024, len=8 | 1 | 8 | 483835.5 | 6076.4 | 1.3% | ok |
| decode_proj_f32_pytorch_in1024_out1024_len8 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=1024, len=8 | 1 | 8 | 445970.2 | 4876.6 | 1.1% | ok |
| decode_proj_f32_eager-shared_in1024_out1024_len64 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=1024, len=64 | 1 | 2 | 1396532.0 | 5708.0 | 0.6% | ok |
| decode_proj_f32_faer-direct_in1024_out1024_len64 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=1024, len=64 | 1 | 2 | 1406650.5 | 7769.5 | 0.5% | ok |
| decode_proj_f32_host-sgemm_in1024_out1024_len64 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=1024, len=64 | 1 | 2 | 1778165.5 | 6504.8 | 0.5% | ok |
| decode_proj_f32_pytorch_in1024_out1024_len64 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=1024, len=64 | 1 | 2 | 1678423.5 | 13385.2 | 0.9% | ok |
| decode_proj_f32_eager-shared_in1024_out1024_len512 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=1024, len=512 | 1 | 1 | 11828600.0 | 43702.0 | 1.0% | ok |
| decode_proj_f32_faer-direct_in1024_out1024_len512 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=1024, len=512 | 1 | 1 | 11864828.0 | 75641.5 | 2.4% | ok |
| decode_proj_f32_host-sgemm_in1024_out1024_len512 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=1024, len=512 | 1 | 1 | 12373369.0 | 41367.5 | 0.2% | ok |
| decode_proj_f32_pytorch_in1024_out1024_len512 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=1024, len=512 | 1 | 1 | 11278782.0 | 99000.0 | 0.9% | ok |
| decode_proj_f32_eager-shared_in1024_out4096_len8 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=4096, len=8 | 1 | 2 | 1423627.5 | 4929.2 | 0.6% | ok |
| decode_proj_f32_faer-direct_in1024_out4096_len8 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=4096, len=8 | 1 | 2 | 1450072.0 | 16042.8 | 1.3% | ok |
| decode_proj_f32_host-sgemm_in1024_out4096_len8 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=4096, len=8 | 1 | 2 | 1925826.5 | 19939.5 | 1.0% | ok |
| decode_proj_f32_pytorch_in1024_out4096_len8 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=4096, len=8 | 1 | 2 | 1857028.0 | 38985.5 | 1.6% | ok |
| decode_proj_f32_eager-shared_in1024_out4096_len64 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=4096, len=64 | 1 | 1 | 5526745.0 | 19942.0 | 0.3% | ok |
| decode_proj_f32_faer-direct_in1024_out4096_len64 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=4096, len=64 | 1 | 1 | 5581507.0 | 24571.5 | 0.5% | ok |
| decode_proj_f32_host-sgemm_in1024_out4096_len64 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=4096, len=64 | 1 | 1 | 7210544.0 | 95608.5 | 1.5% | ok |
| decode_proj_f32_pytorch_in1024_out4096_len64 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=4096, len=64 | 1 | 1 | 6799376.0 | 65668.5 | 1.5% | ok |
| decode_proj_f32_eager-shared_in1024_out4096_len512 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=4096, len=512 | 1 | 1 | 47720773.0 | 258804.5 | 0.4% | ok |
| decode_proj_f32_faer-direct_in1024_out4096_len512 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=4096, len=512 | 1 | 1 | 48273205.0 | 420861.5 | 0.7% | ok |
| decode_proj_f32_host-sgemm_in1024_out4096_len512 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=4096, len=512 | 1 | 1 | 49960630.0 | 179676.0 | 0.4% | ok |
| decode_proj_f32_pytorch_in1024_out4096_len512 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=4096, len=512 | 1 | 1 | 45232611.0 | 332647.0 | 0.7% | ok |
| decode_proj_view_operand_f32_prepared_in1024_out1024_len8_t1 | — | #2216 | prepared-view | tenferro-rs | f32 | in=1024, out=1024, len=8 | 1 | 8 | 438136.6 | 924.2 | 0.4% | ok |
| decode_proj_contiguous_operand_f32_prepared_in1024_out1024_len8_t1 | — | #2216 | prepared-contiguous | tenferro-rs | f32 | in=1024, out=1024, len=8 | 1 | 8 | 351917.9 | 2832.8 | 0.7% | ok |
| decode_proj_view_operand_f32_pytorch_in1024_out1024_len8_t1 | — | #2216 | pytorch | pytorch-cpu | f32 | in=1024, out=1024, len=8 | 1 | 8 | 446368.2 | 9171.5 | 1.8% | ok |
| gemm_c64_mm256_t1 | — | #1900 | dot-general-shared | tenferro-rs | c64 | n=256 | 1 | 1 | 2848374.0 | 22017.0 | 0.5% | ok |
| gemm_f64_mm256_t1 | — | #1900 | dot-general-shared | tenferro-rs | f64 | n=256 | 1 | 4 | 709724.2 | 1490.2 | 0.5% | ok |
| conj_dot_f64_dot-general-rank1_len100 | — | #1615 | dot-general-rank1 | tenferro-rs | f64 | len=100 | 1 | 2048 | 1309.7 | 16.5 | 2.9% | ok |
| conj_dot_f64_portable-loop_len100 | — | #1615 | portable-loop | rust-loop | f64 | len=100 | 1 | 32768 | 75.3 | 0.4 | 1.1% | ok |
| conj_dot_f64_pytorch-vdot_len100 | — | #1615 | pytorch-vdot | pytorch-cpu | f64 | len=100 | 1 | 2048 | 1299.6 | 5.5 | 0.8% | ok |
| conj_dot_f64_dot-general-rank1_len10000 | — | #1615 | dot-general-rank1 | tenferro-rs | f64 | len=10000 | 1 | 1024 | 3079.0 | 11.5 | 1.4% | ok |
| conj_dot_f64_portable-loop_len10000 | — | #1615 | portable-loop | rust-loop | f64 | len=10000 | 1 | 256 | 9336.0 | 57.9 | 0.4% | ok |
| conj_dot_f64_pytorch-vdot_len10000 | — | #1615 | pytorch-vdot | pytorch-cpu | f64 | len=10000 | 1 | 1024 | 3089.1 | 57.5 | 1.4% | ok |
| conj_dot_f64_dot-general-rank1_len1000000 | — | #1615 | dot-general-rank1 | tenferro-rs | f64 | len=1000000 | 1 | 8 | 211027.0 | 7646.7 | 7.0% | ok |
| conj_dot_f64_portable-loop_len1000000 | — | #1615 | portable-loop | rust-loop | f64 | len=1000000 | 1 | 4 | 937616.0 | 4008.9 | 0.3% | ok |
| conj_dot_f64_pytorch-vdot_len1000000 | — | #1615 | pytorch-vdot | pytorch-cpu | f64 | len=1000000 | 1 | 8 | 271447.6 | 4213.4 | 1.7% | ok |
| conj_dot_c64_dot-general-rank1_len100 | — | #1615 | dot-general-rank1 | tenferro-rs | c64 | len=100 | 1 | 2048 | 1396.6 | 8.0 | 2.6% | ok |
| conj_dot_c64_portable-loop_len100 | — | #1615 | portable-loop | rust-loop | c64 | len=100 | 1 | 32768 | 105.5 | 0.7 | 1.4% | ok |
| conj_dot_c64_pytorch-vdot_len100 | — | #1615 | pytorch-vdot | pytorch-cpu | c64 | len=100 | 1 | 2048 | 1232.9 | 21.6 | 238.6% | NOISY |
| conj_dot_c64_dot-general-rank1_len10000 | — | #1615 | dot-general-rank1 | tenferro-rs | c64 | len=10000 | 1 | 256 | 11178.7 | 138.8 | 0.8% | ok |
| conj_dot_c64_portable-loop_len10000 | — | #1615 | portable-loop | rust-loop | c64 | len=10000 | 1 | 256 | 9430.6 | 76.2 | 1.1% | ok |
| conj_dot_c64_pytorch-vdot_len10000 | — | #1615 | pytorch-vdot | pytorch-cpu | c64 | len=10000 | 1 | 512 | 7820.2 | 23.2 | 0.7% | ok |
| conj_dot_c64_dot-general-rank1_len1000000 | — | #1615 | dot-general-rank1 | tenferro-rs | c64 | len=1000000 | 1 | 2 | 1086667.0 | 23063.2 | 1.7% | ok |
| conj_dot_c64_portable-loop_len1000000 | — | #1615 | portable-loop | rust-loop | c64 | len=1000000 | 1 | 2 | 1077840.5 | 27368.8 | 1.7% | ok |
| conj_dot_c64_pytorch-vdot_len1000000 | — | #1615 | pytorch-vdot | pytorch-cpu | c64 | len=1000000 | 1 | 4 | 872977.8 | 41045.4 | 2.9% | ok |
| small_solve_f64_solve-loop_k16_b64 | — | #2007 #1878 | solve-loop | tenferro-rs | f64 | k=16, batch=64 | 1 | 8 | 281452.0 | 1613.6 | 1.2% | ok |
| small_solve_f64_triangular-solve-loop_k16_b64 | — | #2007 #1878 | triangular-solve-loop | tenferro-rs | f64 | k=16, batch=64 | 1 | 16 | 129566.3 | 1602.7 | 1.8% | ok |
| small_solve_f64_solve-batched_k16_b64 | — | #2007 #1878 | solve-batched | tenferro-rs | f64 | k=16, batch=64 | 1 | 16 | 173879.1 | 2194.7 | 1.9% | ok |
| small_solve_f64_pytorch-solve-batched_k16_b64 | — | #2007 #1878 | pytorch-solve-batched | pytorch-cpu | f64 | k=16, batch=64 | 1 | 16 | 187681.8 | 2366.9 | 2.7% | ok |
| small_solve_f64_pytorch-solve-triangular-batched_k16_b64 | — | #2007 #1878 | pytorch-solve-triangular-batched | pytorch-cpu | f64 | k=16, batch=64 | 1 | 32 | 70023.0 | 608.2 | 0.6% | ok |
| small_solve_f64_solve-loop_k64_b64 | — | #2007 #1878 | solve-loop | tenferro-rs | f64 | k=64, batch=64 | 1 | 1 | 3088288.0 | 46657.0 | 1.0% | ok |
| small_solve_f64_triangular-solve-loop_k64_b64 | — | #2007 #1878 | triangular-solve-loop | tenferro-rs | f64 | k=64, batch=64 | 1 | 2 | 1310793.0 | 5284.5 | 0.7% | ok |
| small_solve_f64_solve-batched_k64_b64 | — | #2007 #1878 | solve-batched | tenferro-rs | f64 | k=64, batch=64 | 1 | 1 | 2877914.0 | 31669.0 | 0.9% | ok |
| small_solve_f64_pytorch-solve-batched_k64_b64 | — | #2007 #1878 | pytorch-solve-batched | pytorch-cpu | f64 | k=64, batch=64 | 1 | 1 | 4790396.0 | 46035.5 | 2.0% | ok |
| small_solve_f64_pytorch-solve-triangular-batched_k64_b64 | — | #2007 #1878 | pytorch-solve-triangular-batched | pytorch-cpu | f64 | k=64, batch=64 | 1 | 2 | 1480310.0 | 3411.5 | 0.3% | ok |
| tanh_chain_f32_compiled-prepared_k10_1024x64 | — | #1990 | compiled-prepared | tenferro-rs | f32 | rows=1024, cols=64, chain=10 | 1 | 2 | 1737309.0 | 2767.8 | 0.1% | ok |
| tanh_chain_f32_eager-shared_k10_1024x64 | — | #1990 | eager-shared | tenferro-rs | f32 | rows=1024, cols=64, chain=10 | 1 | 2 | 1686690.0 | 4303.0 | 0.2% | ok |
| tanh_chain_f32_compiled-prepared_k100_1024x64 | — | #1990 | compiled-prepared | tenferro-rs | f32 | rows=1024, cols=64, chain=100 | 1 | 1 | 16978449.0 | 36843.5 | 0.3% | ok |
| tanh_chain_f32_eager-shared_k100_1024x64 | — | #1990 | eager-shared | tenferro-rs | f32 | rows=1024, cols=64, chain=100 | 1 | 1 | 16901014.0 | 21750.5 | 0.7% | ok |
| tanh_chain_f32_compiled-prepared_k200_1024x64 | — | #1990 | compiled-prepared | tenferro-rs | f32 | rows=1024, cols=64, chain=200 | 1 | 1 | 33994618.0 | 69419.5 | 0.2% | ok |
| tanh_chain_f32_eager-shared_k200_1024x64 | — | #1990 | eager-shared | tenferro-rs | f32 | rows=1024, cols=64, chain=200 | 1 | 1 | 33830892.0 | 129165.5 | 0.6% | ok |
| layer_norm_f32_eager-composed_d1024_len8_b1 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=layer_norm, d=1024, len=8, batch=1 | 1 | 64 | 34549.4 | 693.6 | 2.8% | ok |
| layer_norm_f32_pytorch-fused_d1024_len8_b1 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=layer_norm, d=1024, len=8, batch=1 | 1 | 512 | 6622.3 | 117.8 | 2.7% | ok |
| layer_norm_f32_eager-single-call_d1024_len8_b1 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=layer_norm, d=1024, len=8, batch=1 | 1 | 256 | 5386.6 | 63.2 | 1.0% | ok |
| layer_norm_f32_eager-composed_d1024_len8_b8 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=layer_norm, d=1024, len=8, batch=8 | 1 | 16 | 83103.5 | 3781.8 | 4.3% | ok |
| layer_norm_f32_pytorch-fused_d1024_len8_b8 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=layer_norm, d=1024, len=8, batch=8 | 1 | 64 | 26967.9 | 4069.2 | 13.5% | NOISY |
| layer_norm_f32_eager-single-call_d1024_len8_b8 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=layer_norm, d=1024, len=8, batch=8 | 1 | 32 | 29951.3 | 515.3 | 1.3% | ok |
| layer_norm_f32_eager-composed_d1024_len64_b1 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=layer_norm, d=1024, len=64, batch=1 | 1 | 16 | 81247.6 | 1340.9 | 2.8% | ok |
| layer_norm_f32_pytorch-fused_d1024_len64_b1 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=layer_norm, d=1024, len=64, batch=1 | 1 | 128 | 31016.3 | 420.8 | 1.9% | ok |
| layer_norm_f32_eager-single-call_d1024_len64_b1 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=layer_norm, d=1024, len=64, batch=1 | 1 | 32 | 29877.8 | 399.5 | 1.7% | ok |
| layer_norm_f32_eager-composed_d1024_len64_b8 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=layer_norm, d=1024, len=64, batch=8 | 1 | 4 | 448606.2 | 24197.5 | 3.8% | ok |
| layer_norm_f32_pytorch-fused_d1024_len64_b8 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=layer_norm, d=1024, len=64, batch=8 | 1 | 16 | 218374.0 | 7030.0 | 3.2% | ok |
| layer_norm_f32_eager-single-call_d1024_len64_b8 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=layer_norm, d=1024, len=64, batch=8 | 1 | 4 | 227287.2 | 2137.9 | 0.6% | ok |
| rms_norm_f32_eager-composed_d1024_len8_b1 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=rms_norm, d=1024, len=8, batch=1 | 1 | 128 | 17740.3 | 136.4 | 0.8% | ok |
| rms_norm_f32_pytorch-fused_d1024_len8_b1 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=rms_norm, d=1024, len=8, batch=1 | 1 | 128 | 18892.8 | 470.2 | 1.4% | ok |
| rms_norm_f32_eager-single-call_d1024_len8_b1 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=rms_norm, d=1024, len=8, batch=1 | 1 | 256 | 3558.1 | 50.0 | 1.1% | ok |
| rms_norm_f32_eager-composed_d1024_len8_b8 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=rms_norm, d=1024, len=8, batch=8 | 1 | 32 | 42739.0 | 1873.8 | 3.9% | ok |
| rms_norm_f32_pytorch-fused_d1024_len8_b8 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=rms_norm, d=1024, len=8, batch=8 | 1 | 64 | 47912.7 | 675.0 | 1.5% | ok |
| rms_norm_f32_eager-single-call_d1024_len8_b8 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=rms_norm, d=1024, len=8, batch=8 | 1 | 32 | 18180.9 | 446.3 | 3.2% | ok |
| rms_norm_f32_eager-composed_d1024_len64_b1 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=rms_norm, d=1024, len=64, batch=1 | 1 | 32 | 40459.7 | 1127.1 | 2.2% | ok |
| rms_norm_f32_pytorch-fused_d1024_len64_b1 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=rms_norm, d=1024, len=64, batch=1 | 1 | 64 | 47238.2 | 1087.7 | 1.9% | ok |
| rms_norm_f32_eager-single-call_d1024_len64_b1 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=rms_norm, d=1024, len=64, batch=1 | 1 | 32 | 18155.5 | 175.5 | 1.4% | ok |
| rms_norm_f32_eager-composed_d1024_len64_b8 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=rms_norm, d=1024, len=64, batch=8 | 1 | 4 | 211720.8 | 6211.6 | 2.9% | ok |
| rms_norm_f32_pytorch-fused_d1024_len64_b8 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=rms_norm, d=1024, len=64, batch=8 | 1 | 8 | 293651.6 | 4807.7 | 2.5% | ok |
| rms_norm_f32_eager-single-call_d1024_len64_b8 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=rms_norm, d=1024, len=64, batch=8 | 1 | 4 | 132482.8 | 3913.8 | 2.1% | ok |
| small_contraction_abcd-dbef-acef_f64_shared-session-default-pool_d4 | — | #1885 #1897 #1901 | shared-session-default-pool | tenferro-rs | f64 | extent=4 | 1 | 512 | 4214.5 | 54.9 | 1.3% | ok |
| activation_erf_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=erf, rows=1024, cols=64 | 1 | 8 | 317541.2 | 979.4 | 0.4% | ok |
| activation_erf_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=erf, rows=1024, cols=64 | 1 | 8 | 315313.4 | 1612.4 | 0.3% | ok |
| activation_erf_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=erf, rows=1024, cols=64 | 1 | 16 | 147118.7 | 1428.3 | 0.6% | ok |
| activation_sigmoid_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=sigmoid, rows=1024, cols=64 | 1 | 32 | 55006.6 | 253.8 | 1.6% | ok |
| activation_sigmoid_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=sigmoid, rows=1024, cols=64 | 1 | 32 | 53547.9 | 414.4 | 0.6% | ok |
| activation_sigmoid_f32_eager-composed_1024x64 | — | #1975 #2069 #2032 | eager-composed | tenferro-rs | f32 | op=sigmoid, rows=1024, cols=64 | 1 | 16 | 85269.4 | 2186.9 | 1.9% | ok |
| activation_sigmoid_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=sigmoid, rows=1024, cols=64 | 1 | 32 | 131601.0 | 1345.2 | 1.9% | ok |
| activation_silu_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=silu, rows=1024, cols=64 | 1 | 32 | 57217.9 | 672.7 | 0.7% | ok |
| activation_silu_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=silu, rows=1024, cols=64 | 1 | 32 | 55959.9 | 488.9 | 0.7% | ok |
| activation_silu_f32_eager-composed_1024x64 | — | #1975 #2069 #2032 | eager-composed | tenferro-rs | f32 | op=silu, rows=1024, cols=64 | 1 | 16 | 96532.3 | 7882.2 | 4.6% | ok |
| activation_silu_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=silu, rows=1024, cols=64 | 1 | 32 | 133766.2 | 1494.5 | 3.7% | ok |
| activation_softplus_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=softplus, rows=1024, cols=64 | 1 | 16 | 191669.5 | 325.3 | 0.2% | ok |
| activation_softplus_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=softplus, rows=1024, cols=64 | 1 | 16 | 190950.0 | 407.7 | 0.4% | ok |
| activation_softplus_f32_eager-composed_1024x64 | — | #1975 #2069 #2032 | eager-composed | tenferro-rs | f32 | op=softplus, rows=1024, cols=64 | 1 | 16 | 187213.1 | 5413.9 | 3.0% | ok |
| activation_softplus_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=softplus, rows=1024, cols=64 | 1 | 8 | 218910.4 | 704.3 | 0.5% | ok |
| activation_gelu_f32_eager-single-call_1024x64 | — | #1975 #2030 #2069 #2228 | eager-single-call | tenferro-rs | f32 | op=gelu, rows=1024, cols=64 | 1 | 16 | 78291.3 | 674.6 | 0.8% | ok |
| activation_gelu_f32_session-single-call_1024x64 | — | #1975 #2030 #2069 #2228 | session-single-call | tenferro-rs | f32 | op=gelu, rows=1024, cols=64 | 1 | 16 | 77955.7 | 702.6 | 0.9% | ok |
| activation_gelu_f32_pytorch_1024x64 | — | #1975 #2030 #2069 #2228 | pytorch | pytorch-cpu | f32 | op=gelu, rows=1024, cols=64 | 1 | 32 | 63241.9 | 248.1 | 0.3% | ok |
| activation_gelu_tanh_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=gelu_tanh, rows=1024, cols=64 | 1 | 8 | 196657.5 | 928.6 | 0.3% | ok |
| activation_gelu_tanh_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=gelu_tanh, rows=1024, cols=64 | 1 | 8 | 198946.8 | 1183.4 | 0.6% | ok |
| activation_gelu_tanh_f32_eager-composed_1024x64 | — | #1975 #2069 #2032 | eager-composed | tenferro-rs | f32 | op=gelu_tanh, rows=1024, cols=64 | 1 | 8 | 290621.9 | 2372.6 | 1.8% | ok |
| activation_gelu_tanh_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=gelu_tanh, rows=1024, cols=64 | 1 | 8 | 226215.4 | 496.6 | 0.3% | ok |
| softmax_f32_eager-single-call_len64_b8 | — | #1976 #2031 #2231 | eager-single-call | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 1 | 64 | 30970.9 | 110.4 | 0.6% | ok |
| softmax_f32_session-single-call_len64_b8 | — | #1976 #2031 #2231 | session-single-call | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 1 | 64 | 31672.0 | 197.8 | 0.8% | ok |
| softmax_f32_eager-composed_len64_b8 | — | #1976 #2031 #2231 | eager-composed | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 1 | 16 | 98172.9 | 877.3 | 1.2% | ok |
| softmax_f32_pytorch_len64_b8 | — | #1976 #2031 #2231 | pytorch | pytorch-cpu | f32 | op=softmax, len=64, batch=8, axis=0 | 1 | 64 | 38712.0 | 263.5 | 0.5% | ok |
| softmax_f32_eager-single-call_len512_b8 | — | #1976 #2231 | eager-single-call | tenferro-rs | f32 | op=softmax, len=512, batch=8, axis=0 | 1 | 2 | 2024589.5 | 24285.5 | 1.1% | ok |
| softmax_f32_session-single-call_len512_b8 | — | #1976 #2231 | session-single-call | tenferro-rs | f32 | op=softmax, len=512, batch=8, axis=0 | 1 | 1 | 2017191.0 | 19492.0 | 0.7% | ok |
| softmax_f32_eager-composed_len512_b8 | — | #1976 #2231 | eager-composed | tenferro-rs | f32 | op=softmax, len=512, batch=8, axis=0 | 1 | 1 | 3504721.0 | 144946.5 | 3.1% | ok |
| softmax_f32_pytorch_len512_b8 | — | #1976 #2231 | pytorch | pytorch-cpu | f32 | op=softmax, len=512, batch=8, axis=0 | 1 | 1 | 2205272.0 | 14843.0 | 0.5% | ok |
| log_softmax_f32_eager-single-call_len64_b8 | — | #1976 | eager-single-call | tenferro-rs | f32 | op=log_softmax, len=64, batch=8, axis=0 | 1 | 32 | 57467.4 | 44.2 | 0.4% | ok |
| log_softmax_f32_session-single-call_len64_b8 | — | #1976 | session-single-call | tenferro-rs | f32 | op=log_softmax, len=64, batch=8, axis=0 | 1 | 32 | 57626.2 | 170.8 | 3.7% | ok |
| log_softmax_f32_eager-composed_len64_b8 | — | #1976 | eager-composed | tenferro-rs | f32 | op=log_softmax, len=64, batch=8, axis=0 | 1 | 16 | 96698.9 | 1969.0 | 2.7% | ok |
| log_softmax_f32_pytorch_len64_b8 | — | #1976 | pytorch | pytorch-cpu | f32 | op=log_softmax, len=64, batch=8, axis=0 | 1 | 64 | 35998.1 | 238.2 | 1.3% | ok |
| log_softmax_f32_eager-single-call_len512_b8 | — | #1976 | eager-single-call | tenferro-rs | f32 | op=log_softmax, len=512, batch=8, axis=0 | 1 | 1 | 2551529.0 | 19335.5 | 0.8% | ok |
| log_softmax_f32_session-single-call_len512_b8 | — | #1976 | session-single-call | tenferro-rs | f32 | op=log_softmax, len=512, batch=8, axis=0 | 1 | 1 | 2572539.0 | 11130.5 | 0.4% | ok |
| log_softmax_f32_eager-composed_len512_b8 | — | #1976 | eager-composed | tenferro-rs | f32 | op=log_softmax, len=512, batch=8, axis=0 | 1 | 1 | 3183941.0 | 78938.5 | 2.9% | ok |
| log_softmax_f32_pytorch_len512_b8 | — | #1976 | pytorch | pytorch-cpu | f32 | op=log_softmax, len=512, batch=8, axis=0 | 1 | 1 | 2147445.0 | 28043.0 | 1.9% | ok |
| masked_softmax_f32_eager-single-call_len64_b8 | — | #1976 | eager-single-call | tenferro-rs | f32 | op=masked_softmax, len=64, batch=8, axis=0 | 1 | 16 | 112388.2 | 788.9 | 0.8% | ok |
| masked_softmax_f32_session-single-call_len64_b8 | — | #1976 | session-single-call | tenferro-rs | f32 | op=masked_softmax, len=64, batch=8, axis=0 | 1 | 16 | 111599.2 | 731.4 | 0.8% | ok |
| masked_softmax_f32_eager-composed_len64_b8 | — | #1976 | eager-composed | tenferro-rs | f32 | op=masked_softmax, len=64, batch=8, axis=0 | 1 | 16 | 112625.5 | 2703.5 | 1.7% | ok |
| masked_softmax_f32_pytorch_len64_b8 | — | #1976 | pytorch | pytorch-cpu | f32 | op=masked_softmax, len=64, batch=8, axis=0 | 1 | 32 | 86545.5 | 495.8 | 0.5% | ok |
| masked_softmax_f32_eager-single-call_len512_b8 | — | #1976 | eager-single-call | tenferro-rs | f32 | op=masked_softmax, len=512, batch=8, axis=0 | 1 | 1 | 6175854.0 | 21154.0 | 0.5% | ok |
| masked_softmax_f32_session-single-call_len512_b8 | — | #1976 | session-single-call | tenferro-rs | f32 | op=masked_softmax, len=512, batch=8, axis=0 | 1 | 1 | 6148653.0 | 42144.0 | 0.7% | ok |
| masked_softmax_f32_eager-composed_len512_b8 | — | #1976 | eager-composed | tenferro-rs | f32 | op=masked_softmax, len=512, batch=8, axis=0 | 1 | 1 | 4267617.0 | 208735.0 | 4.4% | ok |
| masked_softmax_f32_pytorch_len512_b8 | — | #1976 | pytorch | pytorch-cpu | f32 | op=masked_softmax, len=512, batch=8, axis=0 | 1 | 1 | 4880472.0 | 58520.0 | 1.0% | ok |
| softmax_f32_eager-single-call_len64_b8_t1 | — | #2233 #2235 | eager-single-call | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 1 | 64 | 31591.5 | 34.5 | 0.2% | ok |
| softmax_f32_eager-composed_len64_b8_t1 | — | #2233 #2235 | eager-composed | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 1 | 16 | 99179.1 | 559.5 | 0.7% | ok |
| softmax_f32_pytorch_len64_b8_t1 | — | #2233 #2235 | pytorch | pytorch-cpu | f32 | op=softmax, len=64, batch=8, axis=0 | 1 | 64 | 41147.1 | 169.4 | 0.5% | ok |
| reduce_mean_f32_eager-single-call_1024x64_axis0 | — | #1976 | eager-single-call | tenferro-rs | f32 | rows=1024, cols=64, axis=0 | 1 | 256 | 9759.9 | 225.1 | 1.6% | ok |
| reduce_mean_f32_session-single-call_1024x64_axis0 | — | #1976 | session-single-call | tenferro-rs | f32 | rows=1024, cols=64, axis=0 | 1 | 256 | 7763.1 | 102.7 | 0.9% | ok |
| reduce_mean_f32_eager-composed_1024x64_axis0 | — | #1976 | eager-composed | tenferro-rs | f32 | rows=1024, cols=64, axis=0 | 1 | 256 | 9116.7 | 190.7 | 1.7% | ok |
| reduce_mean_f32_pytorch_1024x64_axis0 | — | #1976 | pytorch | pytorch-cpu | f32 | rows=1024, cols=64, axis=0 | 1 | 256 | 8870.9 | 50.0 | 0.5% | ok |
| take_along_axis_rows_f64_eager-single-call_n64_b256 | — | #2008 | eager-single-call | tenferro-rs | f64 | n=64, batch=256, axis=0 | 1 | 1 | 8170052.0 | 44768.5 | 0.4% | ok |
| take_along_axis_rows_f64_session-single-call_n64_b256 | — | #2008 | session-single-call | tenferro-rs | f64 | n=64, batch=256, axis=0 | 1 | 1 | 8139064.0 | 38020.5 | 2.3% | ok |
| take_along_axis_rows_f64_eager-gather-prebuilt_n64_b256 | — | #2008 | eager-gather-prebuilt | tenferro-rs | f64 | n=64, batch=256, axis=0 | 1 | 1 | 8035630.0 | 45024.0 | 0.5% | ok |
| take_along_axis_rows_f64_pytorch_n64_b256 | — | #2008 | pytorch | pytorch-cpu | f64 | n=64, batch=256, axis=0 | 1 | 1 | 3236359.0 | 26931.0 | 1.1% | ok |
| lstsq_f64_eager-shared_m768_n384_rhs16 | — | #2027 | eager-shared | tenferro-rs | f64 | operation=lstsq | 1 | 1 | 15516985.0 | 63784.5 | 0.3% | ok |
| lstsq_f64_pytorch_m768_n384_rhs16 | — | #2027 | pytorch | pytorch-cpu | f64 | operation=lstsq | 1 | 1 | 9128022.0 | 70371.0 | 0.7% | ok |
| triangular_f64_concrete-shared_n4096_rhs64 | — | #2028 | concrete-shared | tenferro-rs | f64 | operation=triangular | 1 | 1 | 35944027.0 | 871935.0 | 1.3% | ok |
| triangular_f64_pytorch_n4096_rhs64 | — | #2028 | pytorch | pytorch-cpu | f64 | operation=triangular | 1 | 1 | 29803535.0 | 331495.0 | 0.7% | ok |
| reshape_f64_concrete-shared_n33554432_to8192x4096 | — | #2029 | concrete-shared | tenferro-rs | f64 | operation=reshape | 1 | 1 | 134671395.0 | 1655106.0 | 1.3% | ok |
| reshape_f64_pytorch_n33554432_to8192x4096 | — | #2029 | pytorch | pytorch-cpu | f64 | operation=reshape | 1 | 1 | 120749569.0 | 1658435.0 | 0.9% | ok |
| metadata_transpose_view_f64_rank8_t1 | — | #2180 | metadata-clone | tenferro-rs | f64 | shape=[2, 2, 2, 2, 2, 2, 2, 2] | 1 | 8192 | 60.0 | 1.1 | 81.7% | NOISY |
| metadata_transpose_view_f64_rank8_t1_julia-base | — | #2180 | julia-base | julia-base | f64 | shape=[2, 2, 2, 2, 2, 2, 2, 2] | 1 | 1048576 | 0.3 | 0.1 | 13.7% | NOISY |
| followup_structural_broadcast_in_dim_direct-shared | — | #2021 | direct-shared | tenferro-rs | f64 | case_id=structural.broadcast_in_dim, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8192, 1], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 113642853.0 | 1711176.0 | 1.0% | ok |
| followup_structural_broadcast_in_dim_pytorch | — | #2021 | pytorch | pytorch-cpu | f64 | case_id=structural.broadcast_in_dim, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8192, 1], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 108571105.0 | 756494.5 | 0.6% | ok |
| followup_real_tanh_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.tanh, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 51241662.0 | 53534.5 | 0.1% | ok |
| followup_real_tanh_jax | — | #2033 | jax | jax-cpu | f64 | case_id=real.tanh, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 38428083.0 | 284251.5 | 2.0% | ok |
| followup_real_log1p_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.log1p, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 13947466.0 | 57988.5 | 0.4% | ok |
| followup_real_log1p_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.log1p, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 33317860.0 | 97818.0 | 0.4% | ok |
| followup_real_cos_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.cos, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 28226950.0 | 67796.5 | 0.5% | ok |
| followup_real_cos_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.cos, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 56560140.0 | 249547.5 | 0.4% | ok |
| followup_real_sin_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.sin, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 24391290.0 | 55688.5 | 0.2% | ok |
| followup_real_sin_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.sin, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 59283592.0 | 185181.5 | 0.3% | ok |
| followup_real_exp_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.exp, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 20471652.0 | 30176.5 | 0.3% | ok |
| followup_real_exp_jax | — | #2033 | jax | jax-cpu | f64 | case_id=real.exp, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 41039915.0 | 227213.5 | 0.4% | ok |
| followup_real_expm1_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.expm1, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 20346019.0 | 34720.0 | 0.1% | ok |
| followup_real_expm1_jax | — | #2033 | jax | jax-cpu | f64 | case_id=real.expm1, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 27754722.0 | 133183.5 | 0.5% | ok |
| followup_real_pow_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.pow, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 57989259.0 | 90383.0 | 0.2% | ok |
| followup_real_pow_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.pow, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 63006286.0 | 120772.0 | 0.2% | ok |
| followup_complex_exp_direct-shared | — | #2033 | direct-shared | tenferro-rs | c64 | case_id=complex.exp, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [4194304], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 69889968.0 | 94256.0 | 0.1% | ok |
| followup_complex_exp_julia-base | — | #2033 | julia-base | julia-base | c64 | case_id=complex.exp, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [4194304], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 79529037.0 | 500270.5 | 0.6% | ok |
| followup_real_log_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.log, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 25157150.0 | 44057.5 | 0.2% | ok |
| followup_real_log_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.log, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 50064163.0 | 404631.0 | 0.6% | ok |
| followup_real_reduce_max_axis1_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_max_axis1, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 2421466.0 | 20533.0 | 1.0% | ok |
| followup_real_reduce_max_axis1_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_max_axis1, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 2 | 1429220.5 | 110777.0 | 6.8% | ok |
| followup_real_reduce_prod_strided_axis_direct-shared | strided_axis | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_prod_axis1, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'}, layout_class=strided_axis | 1 | 2 | 1150575.0 | 44153.0 | 2.9% | ok |
| followup_real_reduce_prod_strided_axis_pytorch | strided_axis | #2034 | pytorch | pytorch-cpu | f64 | case_id=real.reduce_prod_axis1, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'}, layout_class=strided_axis | 1 | 1 | 4367259.0 | 67696.0 | 1.1% | ok |
| followup_real_reduce_sum_strided_axis_direct-shared | strided_axis | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_sum_axis1, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'}, layout_class=strided_axis | 1 | 2 | 1374053.5 | 83994.5 | 3.6% | ok |
| followup_real_reduce_sum_strided_axis_pytorch | strided_axis | #2034 | pytorch | pytorch-cpu | f64 | case_id=real.reduce_sum_axis1, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'}, layout_class=strided_axis | 1 | 1 | 4296422.0 | 123175.0 | 3.1% | ok |
| followup_real_reduce_max_axis0_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_max_axis0, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 2 | 1859170.5 | 53061.2 | 2.9% | ok |
| followup_real_reduce_max_axis0_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_max_axis0, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 2 | 1244511.0 | 79598.5 | 8.7% | ok |
| followup_real_reduce_min_axis1_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_min_axis1, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [4096, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 10083998.0 | 96887.0 | 0.6% | ok |
| followup_real_reduce_min_axis1_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_min_axis1, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [4096, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 6433741.0 | 70512.0 | 1.9% | ok |
| followup_real_reduce_min_axis0_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_min_axis0, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 2 | 1889471.5 | 52367.8 | 2.3% | ok |
| followup_real_reduce_min_axis0_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_min_axis0, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 2 | 1278569.5 | 130857.0 | 8.4% | ok |
| followup_real_reduce_max_all_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_max_all, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [8192, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 16083278.0 | 191557.5 | 0.8% | ok |
| followup_real_reduce_max_all_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_max_all, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [8192, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 12554845.0 | 275324.0 | 1.6% | ok |
| followup_real_reduce_min_all_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_min_all, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [8192, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 16004583.0 | 273871.0 | 1.3% | ok |
| followup_real_reduce_min_all_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_min_all, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [8192, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 12708252.0 | 250357.0 | 1.1% | ok |
| followup_complex_norm_fro_direct-shared | — | #2035 | direct-shared | tenferro-rs | c64 | case_id=complex.norm_fro, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [2048, 1536], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 2223646.0 | 29946.0 | 1.5% | ok |
| followup_complex_norm_fro_jax | — | #2035 | jax | jax-cpu | c64 | case_id=complex.norm_fro, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [2048, 1536], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 3809790.0 | 202438.5 | 4.1% | ok |
| followup_index_gather_direct-shared | — | #2036 #1719 | direct-shared | tenferro-rs | f64 | case_id=index.gather, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [262144], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 4 | 398444.8 | 35359.8 | 10.2% | NOISY |
| followup_index_gather_jax | — | #2036 #1719 | jax | jax-cpu | f64 | case_id=index.gather, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [262144], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 4 | 410011.2 | 5144.5 | 1.6% | ok |
| followup_index_scatter_direct-shared | — | #2036 #1719 | direct-shared | tenferro-rs | f64 | case_id=index.scatter, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [262144], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 2 | 825938.5 | 5390.0 | 3.5% | ok |
| followup_index_scatter_pytorch | — | #2036 #1719 | pytorch | pytorch-cpu | f64 | case_id=index.scatter, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [262144], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 4 | 1186480.0 | 36310.4 | 15.9% | NOISY |
| followup_index_dynamic_update_slice_direct-shared | — | #2036 #1719 | direct-shared | tenferro-rs | f64 | case_id=index.dynamic_update_slice, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [2097152], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 2 | 1536572.0 | 102544.2 | 3.9% | ok |
| followup_index_dynamic_update_slice_jax | — | #2036 #1719 | jax | jax-cpu | f64 | case_id=index.dynamic_update_slice, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [2097152], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 2 | 7950975.5 | 320852.2 | 2.6% | ok |
| followup_perm_reverse_15d_3_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.reverse_15d_3, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 102197771.0 | 1496221.5 | 1.2% | ok |
| followup_perm_reverse_15d_3_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.reverse_15d_3, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 95534692.0 | 2264812.0 | 1.7% | ok |
| followup_structural_transpose_direct-shared | — | #2037 #2228 | direct-shared | tenferro-rs | f64 | case_id=structural.transpose, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4096, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 83653841.0 | 252852.5 | 0.4% | ok |
| followup_structural_transpose_pytorch | — | #2037 #2228 | pytorch | pytorch-cpu | f64 | case_id=structural.transpose, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4096, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 75639963.0 | 699442.5 | 1.3% | ok |
| followup_perm_reverse_23d_2_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.reverse_23d_2, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 31214421.0 | 224214.0 | 0.6% | ok |
| followup_perm_reverse_23d_2_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.reverse_23d_2, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 58353644.0 | 551455.5 | 0.6% | ok |
| followup_perm_transpose_3d_256_201_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.transpose_3d_256_201, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [256, 256, 256], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 83005018.0 | 1369394.5 | 1.5% | ok |
| followup_perm_transpose_3d_256_201_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.transpose_3d_256_201, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [256, 256, 256], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 81498804.0 | 1549877.5 | 1.2% | ok |
| followup_perm_cyclic_15d_3_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.cyclic_15d_3, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 65890197.0 | 798207.0 | 1.1% | ok |
| followup_perm_cyclic_15d_3_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.cyclic_15d_3, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 55539321.0 | 421112.0 | 0.9% | ok |
| followup_perm_transpose_3d_256_102_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.transpose_3d_256_102, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [256, 256, 256], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 79148162.0 | 1311694.0 | 1.2% | ok |
| followup_perm_transpose_3d_256_102_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.transpose_3d_256_102, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [256, 256, 256], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 80974972.0 | 1098280.5 | 1.1% | ok |
| followup_perm_tn_light_415_24d_scattered_to_colmajor_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.tn_light_415_24d_scattered_to_colmajor, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 69280081.0 | 727763.0 | 0.8% | ok |
| followup_perm_tn_light_415_24d_scattered_to_colmajor_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.tn_light_415_24d_scattered_to_colmajor, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 70399586.0 | 1966496.0 | 1.5% | ok |
| followup_perm_tn_light_415_24d_contiguous_same_perm_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.tn_light_415_24d_contiguous_same_perm, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 66231273.0 | 932073.0 | 0.9% | ok |
| followup_perm_tn_light_415_24d_contiguous_same_perm_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.tn_light_415_24d_contiguous_same_perm, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 67701389.0 | 650069.0 | 0.7% | ok |
| followup_perm_rotation_6d_32_32_32_32_16_16_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.rotation_6d_32_32_32_32_16_16, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [32, 32, 32, 32, 16, 16], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 1306260344.0 | 12474732.0 | 1.6% | ok |
| followup_perm_rotation_6d_32_32_32_32_16_16_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.rotation_6d_32_32_32_32_16_16, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [32, 32, 32, 32, 16, 16], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 1258335997.0 | 9495865.5 | 0.8% | ok |
| followup_structural_extract_diagonal_direct-shared | — | #2038 #2228 | direct-shared | tenferro-rs | f64 | case_id=structural.extract_diagonal, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 62194667.0 | 1305955.0 | 2.4% | ok |
| followup_structural_extract_diagonal_jax | — | #2038 #2228 | jax | jax-cpu | f64 | case_id=structural.extract_diagonal, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 68823885.0 | 436781.0 | 0.5% | ok |
| followup_fft_irfft_direct-shared | — | #2039 #2230 #2228 | direct-shared | tenferro-rs | c32 | case_id=fft.irfft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [524289], 'dtype': 'c32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_fft_irfft_mkl-dfti | — | #2039 #2230 #2228 | mkl-dfti | mkl-dfti | c32 | case_id=fft.irfft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [524289], 'dtype': 'c32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_fft_rfft_direct-shared | — | #2039 #2230 #2228 | direct-shared | tenferro-rs | f32 | case_id=fft.rfft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'f32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_fft_rfft_mkl-dfti | — | #2039 #2230 #2228 | mkl-dfti | mkl-dfti | f32 | case_id=fft.rfft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'f32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_fft_fft_direct-shared | — | #2039 #2228 | direct-shared | tenferro-rs | c64 | case_id=fft.fft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_fft_fft_mkl-dfti | — | #2039 #2228 | mkl-dfti | mkl-dfti | c64 | case_id=fft.fft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_fft_ifft_direct-shared | — | #2039 #2228 | direct-shared | tenferro-rs | c32 | case_id=fft.ifft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'c32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_fft_ifft_mkl-dfti | — | #2039 #2228 | mkl-dfti | mkl-dfti | c32 | case_id=fft.ifft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'c32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_metadata_transpose_view_metadata | — | #2040 #1719 | metadata | tenferro-rs | f64 | case_id=metadata.transpose_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 8192 | 307.8 | 6.9 | 2.0% | ok |
| followup_metadata_transpose_view_julia-base | — | #2040 #1719 | julia-base | julia-base | f64 | case_id=metadata.transpose_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 1864135 | 0.7 | 0.0 | 4.6% | ok |
| followup_metadata_transpose_view_metadata-host-dyn | — | #2040 #1719 | metadata-host-dyn | tenferro-rs | f64 | case_id=metadata.transpose_view, rust_path=metadata-host-dyn, reference_path=julia-base, fixture={'input_shape': [2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 8192 | 379.4 | 3.2 | 0.9% | ok |
| followup_metadata_transpose_view_metadata-host-static | — | #2040 #1719 | metadata-host-static | tenferro-rs | f64 | case_id=metadata.transpose_view, rust_path=metadata-host-static, reference_path=julia-base, fixture={'input_shape': [2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 8192 | 317.0 | 2.1 | 0.9% | ok |
| followup_metadata_slice_view_metadata | — | #2040 #1719 | metadata | tenferro-rs | f64 | case_id=metadata.slice_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 8192 | 413.3 | 2.3 | 1.7% | ok |
| followup_metadata_slice_view_julia-base | — | #2040 #1719 | julia-base | julia-base | f64 | case_id=metadata.slice_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 16256 | 3.2 | 0.4 | 26.0% | NOISY |
| followup_metadata_slice_view_metadata-host-dyn | — | #2040 #1719 | metadata-host-dyn | tenferro-rs | f64 | case_id=metadata.slice_view, rust_path=metadata-host-dyn, reference_path=julia-base, fixture={'input_shape': [4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 4096 | 485.5 | 7.0 | 6.8% | ok |
| followup_metadata_slice_view_metadata-host-static | — | #2040 #1719 | metadata-host-static | tenferro-rs | f64 | case_id=metadata.slice_view, rust_path=metadata-host-static, reference_path=julia-base, fixture={'input_shape': [4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 8192 | 399.1 | 4.2 | 0.6% | ok |
| followup_metadata_reshape_view_metadata | — | #2040 #1719 | metadata | tenferro-rs | f64 | case_id=metadata.reshape_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [1024], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 8192 | 445.3 | 3.1 | 0.6% | ok |
| followup_metadata_reshape_view_julia-base | — | #2040 #1719 | julia-base | julia-base | f64 | case_id=metadata.reshape_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [1024], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 63550 | 9.4 | 2.8 | 29.2% | NOISY |
| followup_metadata_reshape_view_metadata-host-dyn | — | #2040 #1719 | metadata-host-dyn | tenferro-rs | f64 | case_id=metadata.reshape_view, rust_path=metadata-host-dyn, reference_path=julia-base, fixture={'input_shape': [1024], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 8192 | 499.3 | 14.8 | 3.1% | ok |
| followup_metadata_reshape_view_metadata-host-static | — | #2040 #1719 | metadata-host-static | tenferro-rs | f64 | case_id=metadata.reshape_view, rust_path=metadata-host-static, reference_path=julia-base, fixture={'input_shape': [1024], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 8192 | 472.0 | 5.9 | 1.4% | ok |
| typed_elemwise_f64_add_held_len16 | — | #2139 | tenferro | tenferro-rs | f64 | n=16, route=held | 1 | 2048 | 1012.7 | 6.0 | 3.4% | ok |
| typed_elemwise_f64_add_held_len16_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=16, route=held | 1 | 2048 | 1465.7 | 10.2 | 1.3% | ok |
| typed_elemwise_f64_add_into_held_len16 | — | #2139 | tenferro | tenferro-rs | f64 | n=16, route=into_held | 1 | 4096 | 809.8 | 4.4 | 0.7% | ok |
| typed_elemwise_f64_add_into_held_len16_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=16, route=into_held | 1 | 2048 | 1363.9 | 3.9 | 0.2% | ok |
| typed_elemwise_f64_add_held_len256 | — | #2139 | tenferro | tenferro-rs | f64 | n=256, route=held | 1 | 2048 | 1059.2 | 8.4 | 4.1% | ok |
| typed_elemwise_f64_add_held_len256_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=256, route=held | 1 | 2048 | 1563.7 | 12.6 | 1.4% | ok |
| typed_elemwise_f64_add_into_held_len256 | — | #2139 | tenferro | tenferro-rs | f64 | n=256, route=into_held | 1 | 4096 | 860.4 | 2.6 | 0.2% | ok |
| typed_elemwise_f64_add_into_held_len256_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=256, route=into_held | 1 | 2048 | 1410.3 | 19.2 | 0.9% | ok |
| typed_elemwise_f64_add_held_len4096 | — | #2139 | tenferro | tenferro-rs | f64 | n=4096, route=held | 1 | 256 | 2218.8 | 68.3 | 1.9% | ok |
| typed_elemwise_f64_add_held_len4096_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=4096, route=held | 1 | 1024 | 3150.4 | 153.7 | 6.0% | ok |
| typed_elemwise_f64_add_into_held_len4096 | — | #2139 | tenferro | tenferro-rs | f64 | n=4096, route=into_held | 1 | 2048 | 1881.4 | 4.0 | 0.3% | ok |
| typed_elemwise_f64_add_into_held_len4096_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=4096, route=into_held | 1 | 1024 | 2549.9 | 10.7 | 0.5% | ok |
| tiny_matmul_2x2_typed_held | — | #2139 | tenferro | tenferro-rs | f64 | n=2 | 1 | 2048 | 1318.6 | 3.6 | 2.6% | ok |
| tiny_matmul_2x2_typed_held_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=2 | 1 | 2048 | 1598.8 | 10.3 | 0.7% | ok |
| analytic_neg_f64_sweep_8MiB_t1 | — | #2139 | tenferro | tenferro-rs | f64 | n=1048576 | 1 | 2 | 313987.0 | 10281.8 | 6.5% | ok |
| analytic_neg_f64_sweep_8MiB_t1_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=1048576 | 1 | 8 | 2368407.4 | 53270.2 | 3.6% | ok |
| analytic_neg_f64_sweep_32MiB_t1 | — | #2139 | tenferro | tenferro-rs | f64 | n=4194304 | 1 | 1 | 2112079.0 | 105256.5 | 3.1% | ok |
| analytic_neg_f64_sweep_32MiB_t1_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=4194304 | 1 | 1 | 14855548.0 | 133404.5 | 1.4% | ok |
| gemm_bound_f64_t1_t8_scaling | — | #2141 | tenferro | tenferro-rs | f64 | n=1536 | 1 | 1 | 164910679.0 | 915331.0 | 0.4% | ok |
| gemm_bound_f64_t1_t8_scaling_pytorch | — | #2141 | pytorch | pytorch-cpu | f64 | n=1536 | 1 | 1 | 154770695.0 | 475103.5 | 0.2% | ok |
| lu_batched_f64_factor_n8_b1024 | — | #2142 | tenferro | tenferro-rs | f64 | n=8, batch=1024, op=factor | 1 | 4 | 533860.0 | 3589.4 | 0.7% | ok |
| lu_batched_f64_factor_n8_b1024_host | — | #2142 | host | rust-loop | f64 | n=8, batch=1024, op=factor | 1 | 4 | 490887.2 | 3449.0 | 0.4% | ok |
| lu_batched_f64_solve_n8_b1024 | — | #2142 | tenferro | tenferro-rs | f64 | n=8, batch=1024, op=solve | 1 | 16 | 210946.1 | 1779.9 | 0.5% | ok |
| lu_batched_f64_solve_n8_b1024_pytorch | — | #2142 | pytorch | pytorch-cpu | f64 | n=8, batch=1024, op=solve | 1 | 16 | 167204.9 | 859.4 | 0.4% | ok |
| lu_batched_f64_factor_n16_b1024 | — | #2142 | tenferro | tenferro-rs | f64 | n=16, batch=1024, op=factor | 1 | 2 | 1455485.5 | 13182.0 | 1.1% | ok |
| lu_batched_f64_factor_n16_b1024_host | — | #2142 | host | rust-loop | f64 | n=16, batch=1024, op=factor | 1 | 2 | 2119566.5 | 17637.8 | 0.7% | ok |
| lu_batched_f64_solve_n16_b1024 | — | #2142 | tenferro | tenferro-rs | f64 | n=16, batch=1024, op=solve | 1 | 4 | 557041.0 | 3663.1 | 0.5% | ok |
| lu_batched_f64_solve_n16_b1024_pytorch | — | #2142 | pytorch | pytorch-cpu | f64 | n=16, batch=1024, op=solve | 1 | 8 | 371134.9 | 1333.1 | 0.3% | ok |
| axpby_accum_strided_dest_f64_block | — | #2143 | tenferro | tenferro-rs | f64 | n=64 | 1 | 512 | 5652.2 | 64.8 | 1.5% | ok |
| axpby_accum_strided_dest_f64_block_host | — | #2143 | host | rust-loop | f64 | n=64 | 1 | 512 | 6285.9 | 29.9 | 0.9% | ok |
| eager_leaf_import_f32_variable_from_784x128 | — | #2771 | owned-import | tenferro-rs | f32 | rows=784, cols=128, op=variable_from | 1 | 1337 | 503.5 | 77.9 | 13.0% | NOISY |
| eager_leaf_import_f32_variable_from_784x128_payload-build | — | #2771 | payload-build | tenferro-rs | f32 | rows=784, cols=128, op=variable_from | 1 | 16 | 168785.4 | 1754.5 | 1.2% | ok |
| runtime_run_input_list_f64_run_in1_n8 | — | #2791 | run | tenferro-rs | f64 | n=8, inputs=1 | 1 | 2048 | 1439.4 | 16.7 | 0.7% | ok |
| runtime_run_input_list_f64_run_cached_in1_n8 | — | #2791 | run_cached | tenferro-rs | f64 | n=8, inputs=1 | 1 | 2048 | 1127.9 | 23.6 | 1.1% | ok |
| runtime_run_input_list_f64_run_in4_n8 | — | #2791 | run | tenferro-rs | f64 | n=8, inputs=4 | 1 | 512 | 5780.5 | 25.0 | 0.5% | ok |
| runtime_run_input_list_f64_run_cached_in4_n8 | — | #2791 | run_cached | tenferro-rs | f64 | n=8, inputs=4 | 1 | 512 | 4605.5 | 27.7 | 0.6% | ok |
| runtime_node_cost_f64_single_node_run_cached | — | #2834 | single_node | tenferro-rs | f64 | n=4096, nodes=1 | 1 | 128 | 12996.9 | 140.7 | 0.8% | ok |
| runtime_node_cost_f64_sin_chain_nodes200_run_cached | — | #2834 | chain | tenferro-rs | f64 | n=4096, nodes=200 | 1 | 1 | 2507245.0 | 12162.0 | 1.3% | ok |
| small_grad_qr_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=qr, n=4 | 1 | 64 | 50831.0 | 983.6 | 1.1% | ok |
| small_grad_qr_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=qr, n=4 | 1 | 16 | 134612.8 | 1809.0 | 2.4% | ok |
| small_grad_qr_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=qr, n=16 | 1 | 32 | 65892.8 | 544.0 | 0.7% | ok |
| small_grad_qr_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=qr, n=16 | 1 | 16 | 149618.2 | 3667.8 | 1.8% | ok |
| small_grad_eigh_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=eigh, n=4 | 1 | 32 | 63827.9 | 1445.4 | 8.2% | ok |
| small_grad_eigh_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=eigh, n=4 | 1 | 16 | 141278.2 | 3287.7 | 1.5% | ok |
| small_grad_eigh_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=eigh, n=16 | 1 | 32 | 107702.3 | 2253.4 | 3.7% | ok |
| small_grad_eigh_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=eigh, n=16 | 1 | 16 | 163435.4 | 2803.1 | 1.9% | ok |
| small_grad_lu_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=lu, n=4 | 1 | 128 | 25934.1 | 265.6 | 0.9% | ok |
| small_grad_lu_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=lu, n=4 | 1 | 16 | 147748.6 | 2506.2 | 1.9% | ok |
| small_grad_lu_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=lu, n=16 | 1 | 64 | 36984.1 | 374.7 | 1.0% | ok |
| small_grad_lu_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=lu, n=16 | 1 | 16 | 156645.2 | 2584.5 | 1.2% | ok |
| small_grad_svd_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=svd, n=4 | 1 | 32 | 89180.4 | 632.4 | 1.1% | ok |
| small_grad_svd_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=svd, n=4 | 1 | 16 | 182288.8 | 1637.8 | 0.8% | ok |
| small_grad_svd_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=svd, n=16 | 1 | 16 | 159662.1 | 2107.7 | 1.1% | ok |
| small_grad_svd_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=svd, n=16 | 1 | 16 | 230185.4 | 3849.7 | 1.0% | ok |
| small_grad_solve_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=solve, n=4 | 1 | 128 | 20531.1 | 170.1 | 0.8% | ok |
| small_grad_solve_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=solve, n=4 | 1 | 32 | 116307.2 | 1106.3 | 1.0% | ok |
| small_grad_solve_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=solve, n=16 | 1 | 64 | 29894.3 | 373.8 | 1.3% | ok |
| small_grad_solve_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=solve, n=16 | 1 | 16 | 131837.5 | 2484.6 | 2.3% | ok |
| fft_contiguous_axis_c64_fft-executor_n128 | contiguous_axis | #1765 | fft-executor | tenferro-rs | c64 | n=128, layout_class=contiguous_axis, axis=0 | 1 | 1 | 6620788.0 | 19316.0 | 0.3% | ok |
| fft_contiguous_axis_c64_pytorch_n128 | contiguous_axis | #1765 | pytorch | pytorch-cpu | c64 | n=128, layout_class=contiguous_axis, axis=2 | 1 | 1 | 5998763.0 | 82915.5 | 1.0% | ok |
| fft_strided_axis_c64_fft-executor_n128 | strided_axis | #1765 | fft-executor | tenferro-rs | c64 | n=128, layout_class=strided_axis, axis=2 | 1 | 1 | 24596818.0 | 272746.0 | 1.0% | ok |
| fft_strided_axis_c64_pytorch_n128 | strided_axis | #1765 | pytorch | pytorch-cpu | c64 | n=128, layout_class=strided_axis, axis=0 | 1 | 1 | 10911325.0 | 81186.5 | 1.1% | ok |
| degenerate_dot_hadamard_f64_dot-general-shared_n1024 | — | #2111 | dot-general-shared | tenferro-rs | f64 | form=hadamard, n=1024 | 1 | 2 | 483028.5 | 22584.5 | 6.9% | ok |
| degenerate_dot_hadamard_f64_pytorch_n1024 | — | #2111 | pytorch | pytorch-cpu | f64 | form=hadamard, n=1024 | 1 | 4 | 593575.0 | 54703.5 | 5.2% | ok |
| degenerate_dot_outer_f64_dot-general-shared_n1024 | — | #2111 | dot-general-shared | tenferro-rs | f64 | form=outer, n=1024 | 1 | 2 | 383352.0 | 1936.0 | 1.6% | ok |
| degenerate_dot_outer_f64_pytorch_n1024 | — | #2111 | pytorch | pytorch-cpu | f64 | form=outer, n=1024 | 1 | 8 | 2238761.6 | 30417.6 | 0.7% | ok |
| degenerate_dot_rank0_f64_dot-general-shared_n1024 | — | #2111 | dot-general-shared | tenferro-rs | f64 | form=rank0, n=1024 | 1 | 2 | 1827101.5 | 32465.5 | 1.2% | ok |
| degenerate_dot_rank0_f64_pytorch_n1024 | — | #2111 | pytorch | pytorch-cpu | f64 | form=rank0, n=1024 | 1 | 4 | 391299.2 | 17774.9 | 9.5% | ok |
| erased_add_f64_session-add_n256 | — | #1766 | session-add | tenferro-rs | f64 | n=256 | 1 | 2048 | 777.6 | 7.1 | 4.8% | ok |
| erased_add_f64_pytorch_n256 | — | #1766 | pytorch | pytorch-cpu | f64 | n=256 | 1 | 2048 | 1555.6 | 6.0 | 1.5% | ok |
| erased_add_f64_session-add_n4096 | — | #1766 | session-add | tenferro-rs | f64 | n=4096 | 1 | 256 | 1909.0 | 117.4 | 8.4% | ok |
| erased_add_f64_pytorch_n4096 | — | #1766 | pytorch | pytorch-cpu | f64 | n=4096 | 1 | 1024 | 3112.3 | 96.4 | 7.6% | ok |
| erased_add_f64_session-add_n1048576 | — | #1766 | session-add | tenferro-rs | f64 | n=1048576 | 1 | 2 | 530392.0 | 35441.2 | 5.8% | ok |
| erased_add_f64_pytorch_n1048576 | — | #1766 | pytorch | pytorch-cpu | f64 | n=1048576 | 1 | 4 | 566341.8 | 42301.8 | 4.9% | ok |
| axpby_strided_source_f64_1024x1024_t1 | — | #2220 #2214 | strided-source | tenferro-rs | f64 | n=1024 | 1 | 2 | 1922846.0 | 187095.0 | 8.3% | ok |
| axpby_contiguous_source_f64_1024x1024_t1 | — | #2220 #2214 | contiguous-source | tenferro-rs | f64 | n=1024 | 1 | 4 | 520338.0 | 19545.4 | 3.9% | ok |
| axpby_strided_source_f64_1024x1024_host_t1 | — | #2220 #2214 | host | rust-loop | f64 | n=1024 | 1 | 2 | 1598183.5 | 56029.8 | 9.1% | ok |
| erased_construct_f64_col_n8 | — | #2177 | col-major | tenferro-rs | f64 | n=8, layout=col | 1 | 16384 | 98.7 | 1.3 | 29.1% | NOISY |
| erased_construct_f64_row_n8 | — | #2177 | row-major | tenferro-rs | f64 | n=8, layout=row | 1 | 8192 | 207.7 | 3.1 | 15.2% | NOISY |
| erased_construct_f64_col_n4096 | — | #2177 | col-major | tenferro-rs | f64 | n=4096, layout=col | 1 | 16384 | 236.0 | 3.1 | 1.0% | ok |
| erased_construct_f64_row_n4096 | — | #2177 | row-major | tenferro-rs | f64 | n=4096, layout=row | 1 | 128 | 17756.5 | 136.3 | 0.9% | ok |
| erased_construct_f64_col_n65536 | — | #2177 | col-major | tenferro-rs | f64 | n=65536, layout=col | 1 | 1024 | 99.6 | 0.7 | 0.5% | ok |
| erased_construct_f64_row_n65536 | — | #2177 | row-major | tenferro-rs | f64 | n=65536, layout=row | 1 | 8 | 302809.1 | 1641.8 | 2.0% | ok |
| eager_small_leaf_f64_eager-held-session | — | #1704 | eager-held-session | tenferro-rs | f64 | op=leaf | 1 | 4096 | 354.3 | 5.8 | 7.1% | ok |
| eager_small_add_f64_eager-held-session | — | #1667 | eager-held-session | tenferro-rs | f64 | op=add | 1 | 2048 | 780.7 | 12.9 | 2.5% | ok |
| eager_small_add_f64_pytorch | — | #1667 | pytorch | pytorch-cpu | f64 | op=add | 1 | 2048 | 1465.0 | 4.5 | 0.4% | ok |
| eager_small_gemm_f64_eager-held-session | — | #1904 | eager-held-session | tenferro-rs | f64 | op=gemm | 1 | 1024 | 1750.8 | 6.2 | 0.3% | ok |
| eager_small_gemm_f64_pytorch | — | #1904 | pytorch | pytorch-cpu | f64 | op=gemm | 1 | 2048 | 1676.3 | 25.9 | 0.9% | ok |
| trace_metadata_trace-fold_f32_1024x64_k50 | — | #2226 #2238 | trace-fold | tenferro-rs | f32 | rows=1024, cols=64, steps=50 | 1 | 1 | 4999614.0 | 36933.5 | 0.7% | ok |
| trace_metadata_trace-outputs_f32_1024x64_k50 | — | #2226 #2238 | trace-outputs | tenferro-rs | f32 | rows=1024, cols=64, steps=50 | 1 | 2 | 2228003.5 | 146076.0 | 5.8% | ok |
| trace_metadata_eager_f32_1024x64_k50 | — | #2226 #2238 | eager | tenferro-rs | f32 | rows=1024, cols=64, steps=50 | 1 | 1 | 5021286.0 | 9688.0 | 1.0% | ok |
| trace_metadata_pytorch_f32_1024x64_k50 | — | #2226 #2238 | pytorch | pytorch-cpu | f32 | rows=1024, cols=64, steps=50 | 1 | 1 | 2525756.0 | 10615.0 | 0.4% | ok |
| trace_metadata_fixed_neg_f32_8 | — | #2226 #2238 | trace-fold | tenferro-rs | f32 | rows=8, cols=1, steps=0 | 1 | 2048 | 1679.5 | 12.6 | 0.6% | ok |
| small_batched_matmul_c64_1x1_b256_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=1, batch=256, mode=overwrite | 1 | 2048 | 1286.9 | 5.3 | 0.5% | ok |
| small_batched_matmul_c64_1x1_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=1, batch=256, mode=overwrite | 1 | 16384 | 222.5 | 1.2 | 0.6% | ok |
| small_batched_matmul_c64_1x1_b256_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=1, batch=256, mode=accumulate | 1 | 2048 | 1383.8 | 9.3 | 0.6% | ok |
| small_batched_matmul_c64_1x1_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=1, batch=256, mode=accumulate | 1 | 8192 | 300.0 | 2.0 | 1.1% | ok |
| small_batched_matmul_c64_1x1_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=1, batch=4096, mode=overwrite | 1 | 1024 | 3195.9 | 29.7 | 5.0% | ok |
| small_batched_matmul_c64_1x1_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=1, batch=4096, mode=overwrite | 1 | 1024 | 3686.0 | 24.8 | 0.5% | ok |
| small_batched_matmul_c64_1x1_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=1, batch=4096, mode=accumulate | 1 | 512 | 5738.4 | 41.2 | 0.5% | ok |
| small_batched_matmul_c64_1x1_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=1, batch=4096, mode=accumulate | 1 | 512 | 4725.1 | 31.3 | 0.5% | ok |
| small_batched_matmul_c64_1x1_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=1, batch=32769, mode=overwrite | 1 | 64 | 22285.0 | 531.8 | 6.9% | ok |
| small_batched_matmul_c64_1x1_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=1, batch=32769, mode=overwrite | 1 | 128 | 27860.2 | 294.1 | 0.8% | ok |
| small_batched_matmul_c64_1x1_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=1, batch=32769, mode=accumulate | 1 | 64 | 39571.7 | 544.1 | 0.8% | ok |
| small_batched_matmul_c64_1x1_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=1, batch=32769, mode=accumulate | 1 | 64 | 36427.5 | 342.5 | 0.6% | ok |
| small_batched_matmul_c64_2x2_b256_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=2, batch=256, mode=overwrite | 1 | 1024 | 2009.4 | 12.4 | 0.4% | ok |
| small_batched_matmul_c64_2x2_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=2, batch=256, mode=overwrite | 1 | 2048 | 1329.0 | 11.9 | 1.5% | ok |
| small_batched_matmul_c64_2x2_b256_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=2, batch=256, mode=accumulate | 1 | 1024 | 2231.8 | 8.2 | 0.4% | ok |
| small_batched_matmul_c64_2x2_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=2, batch=256, mode=accumulate | 1 | 2048 | 1579.7 | 6.4 | 0.4% | ok |
| small_batched_matmul_c64_2x2_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=2, batch=4096, mode=overwrite | 1 | 128 | 18586.2 | 204.2 | 2.1% | ok |
| small_batched_matmul_c64_2x2_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=2, batch=4096, mode=overwrite | 1 | 128 | 21237.1 | 114.1 | 0.8% | ok |
| small_batched_matmul_c64_2x2_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=2, batch=4096, mode=accumulate | 1 | 128 | 22055.6 | 120.8 | 0.5% | ok |
| small_batched_matmul_c64_2x2_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=2, batch=4096, mode=accumulate | 1 | 128 | 25615.7 | 161.2 | 0.7% | ok |
| small_batched_matmul_c64_3x3_b256_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=3, batch=256, mode=overwrite | 1 | 256 | 9744.6 | 37.4 | 0.5% | ok |
| small_batched_matmul_c64_3x3_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=3, batch=256, mode=overwrite | 1 | 512 | 4447.0 | 73.7 | 0.9% | ok |
| small_batched_matmul_c64_3x3_b256_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=3, batch=256, mode=accumulate | 1 | 256 | 8713.0 | 94.9 | 0.8% | ok |
| small_batched_matmul_c64_3x3_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=3, batch=256, mode=accumulate | 1 | 512 | 4840.1 | 33.1 | 0.5% | ok |
| small_batched_matmul_c64_4x4_b256_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=4, batch=256, mode=overwrite | 1 | 64 | 18755.9 | 13720.4 | 29.0% | NOISY |
| small_batched_matmul_c64_4x4_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=4, batch=256, mode=overwrite | 1 | 256 | 10805.6 | 140.3 | 7.4% | ok |
| small_batched_matmul_c64_4x4_b256_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=4, batch=256, mode=accumulate | 1 | 64 | 18108.9 | 13577.8 | 29.9% | NOISY |
| small_batched_matmul_c64_4x4_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=4, batch=256, mode=accumulate | 1 | 128 | 12520.6 | 9302.9 | 30.6% | NOISY |
| small_batched_matmul_c64_5x5_b256_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=5, batch=256, mode=overwrite | 1 | 64 | 34966.2 | 91.3 | 0.3% | ok |
| small_batched_matmul_c64_5x5_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=5, batch=256, mode=overwrite | 1 | 128 | 25874.6 | 239.8 | 0.9% | ok |
| small_batched_matmul_c64_5x5_b256_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=5, batch=256, mode=accumulate | 1 | 64 | 34830.6 | 216.0 | 0.4% | ok |
| small_batched_matmul_c64_5x5_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=5, batch=256, mode=accumulate | 1 | 128 | 27888.1 | 192.7 | 4.7% | ok |
| small_batched_matmul_f64_1x1_b256_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=1, batch=256, mode=overwrite | 1 | 2048 | 1162.2 | 3.2 | 0.2% | ok |
| small_batched_matmul_f64_1x1_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=1, batch=256, mode=overwrite | 1 | 65536 | 58.2 | 0.1 | 0.3% | ok |
| small_batched_matmul_f64_1x1_b256_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=1, batch=256, mode=accumulate | 1 | 2048 | 1122.7 | 17.0 | 3.2% | ok |
| small_batched_matmul_f64_1x1_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=1, batch=256, mode=accumulate | 1 | 32768 | 86.9 | 1.1 | 1.6% | ok |
| small_batched_matmul_f64_1x1_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=1, batch=4096, mode=overwrite | 1 | 1024 | 2228.8 | 15.5 | 0.7% | ok |
| small_batched_matmul_f64_1x1_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=1, batch=4096, mode=overwrite | 1 | 2048 | 983.4 | 8.8 | 0.6% | ok |
| small_batched_matmul_f64_1x1_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=1, batch=4096, mode=accumulate | 1 | 1024 | 2129.0 | 18.6 | 0.6% | ok |
| small_batched_matmul_f64_1x1_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=1, batch=4096, mode=accumulate | 1 | 2048 | 1586.7 | 10.3 | 0.4% | ok |
| small_batched_matmul_f64_1x1_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=1, batch=32769, mode=overwrite | 1 | 256 | 11229.0 | 315.0 | 5.7% | ok |
| small_batched_matmul_f64_1x1_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=1, batch=32769, mode=overwrite | 1 | 256 | 9585.6 | 65.9 | 0.8% | ok |
| small_batched_matmul_f64_1x1_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=1, batch=32769, mode=accumulate | 1 | 256 | 11498.8 | 93.4 | 1.2% | ok |
| small_batched_matmul_f64_1x1_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=1, batch=32769, mode=accumulate | 1 | 256 | 12280.6 | 133.4 | 0.8% | ok |
| small_batched_matmul_f64_2x2_b256_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=2, batch=256, mode=overwrite | 1 | 2048 | 1378.5 | 14.9 | 0.7% | ok |
| small_batched_matmul_f64_2x2_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=2, batch=256, mode=overwrite | 1 | 8192 | 439.7 | 1.3 | 0.8% | ok |
| small_batched_matmul_f64_2x2_b256_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=2, batch=256, mode=accumulate | 1 | 2048 | 1462.8 | 1.3 | 0.1% | ok |
| small_batched_matmul_f64_2x2_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=2, batch=256, mode=accumulate | 1 | 4096 | 603.3 | 4.0 | 0.4% | ok |
| small_batched_matmul_f64_2x2_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=2, batch=4096, mode=overwrite | 1 | 512 | 7370.5 | 42.2 | 0.4% | ok |
| small_batched_matmul_f64_2x2_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=2, batch=4096, mode=overwrite | 1 | 512 | 7099.1 | 74.0 | 0.7% | ok |
| small_batched_matmul_f64_2x2_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=2, batch=4096, mode=accumulate | 1 | 256 | 8345.4 | 81.4 | 1.2% | ok |
| small_batched_matmul_f64_2x2_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=2, batch=4096, mode=accumulate | 1 | 256 | 9446.9 | 124.9 | 1.1% | ok |
| small_batched_matmul_f64_3x3_b256_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=3, batch=256, mode=overwrite | 1 | 1024 | 2237.2 | 20.0 | 0.6% | ok |
| small_batched_matmul_f64_3x3_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=3, batch=256, mode=overwrite | 1 | 2048 | 1219.1 | 5.2 | 0.5% | ok |
| small_batched_matmul_f64_3x3_b256_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=3, batch=256, mode=accumulate | 1 | 1024 | 2447.7 | 20.4 | 0.6% | ok |
| small_batched_matmul_f64_3x3_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=3, batch=256, mode=accumulate | 1 | 2048 | 1533.3 | 10.6 | 0.4% | ok |
| small_batched_matmul_f64_4x4_b256_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=4, batch=256, mode=overwrite | 1 | 512 | 7576.6 | 38.0 | 0.5% | ok |
| small_batched_matmul_f64_4x4_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=4, batch=256, mode=overwrite | 1 | 1024 | 2785.0 | 14.6 | 0.5% | ok |
| small_batched_matmul_f64_4x4_b256_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=4, batch=256, mode=accumulate | 1 | 256 | 7902.6 | 69.0 | 0.9% | ok |
| small_batched_matmul_f64_4x4_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=4, batch=256, mode=accumulate | 1 | 1024 | 3412.0 | 17.1 | 2.4% | ok |
| small_batched_matmul_f64_5x5_b256_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=5, batch=256, mode=overwrite | 1 | 256 | 9615.8 | 59.2 | 0.4% | ok |
| small_batched_matmul_f64_5x5_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=5, batch=256, mode=overwrite | 1 | 512 | 5441.6 | 31.1 | 0.4% | ok |
| small_batched_matmul_f64_5x5_b256_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=5, batch=256, mode=accumulate | 1 | 256 | 10878.0 | 74.7 | 0.6% | ok |
| small_batched_matmul_f64_5x5_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=5, batch=256, mode=accumulate | 1 | 512 | 6363.2 | 45.3 | 1.5% | ok |
| dot_general_l1_f32_mm16_t1 | — | #2764 #2979 #2964 #2922 | dot-general-into | tenferro-rs | f32 | n=16 | 1 | 8192 | 318.1 | 2.1 | 3.3% | ok |
| dot_general_l1_f32_mm16_t1_pytorch | — | #2764 #2979 #2964 #2922 | pytorch | pytorch-cpu | f32 | n=16 | 1 | 2048 | 1629.6 | 16.2 | 0.7% | ok |
| dot_general_l1_c32_mm16_t1 | — | #2764 #2979 #2964 #2922 | dot-general-into | tenferro-rs | c32 | n=16 | 1 | 4096 | 910.3 | 2.5 | 0.4% | ok |
| dot_general_l1_c32_mm16_t1_pytorch | — | #2764 #2979 #2964 #2922 | pytorch | pytorch-cpu | c32 | n=16 | 1 | 2048 | 1902.1 | 6.6 | 0.5% | ok |
| two_operand_einsum_f64_2x2_string | — | #2325 #2324 | string | tenferro-rs | f64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 512 | 3339.5 | 108.6 | 15.3% | NOISY |
| two_operand_einsum_f64_2x2_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | f64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 512 | 2405.4 | 43.1 | 19.8% | NOISY |
| two_operand_einsum_f64_2x2_prepared | — | #2325 #2324 | prepared | tenferro-rs | f64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 1024 | 2104.4 | 22.4 | 11.1% | NOISY |
| two_operand_einsum_f64_2x2_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | f64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 1024 | 1828.8 | 17.3 | 14.8% | NOISY |
| two_operand_einsum_f64_2x2_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | f64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 256 | 12403.6 | 240.3 | 1.1% | ok |
| two_operand_einsum_f64_16x16_string | — | #2325 #2324 | string | tenferro-rs | f64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 512 | 3899.7 | 27.3 | 9.2% | ok |
| two_operand_einsum_f64_16x16_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | f64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 512 | 2907.6 | 24.1 | 17.2% | NOISY |
| two_operand_einsum_f64_16x16_prepared | — | #2325 #2324 | prepared | tenferro-rs | f64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 512 | 2665.2 | 49.9 | 17.1% | NOISY |
| two_operand_einsum_f64_16x16_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | f64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 512 | 2318.1 | 51.5 | 19.7% | NOISY |
| two_operand_einsum_f64_16x16_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | f64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 128 | 13935.8 | 329.4 | 1.6% | ok |
| two_operand_einsum_c64_2x2_string | — | #2325 #2324 | string | tenferro-rs | c64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 512 | 3354.5 | 80.5 | 15.2% | NOISY |
| two_operand_einsum_c64_2x2_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | c64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 512 | 2426.8 | 69.4 | 20.3% | NOISY |
| two_operand_einsum_c64_2x2_prepared | — | #2325 #2324 | prepared | tenferro-rs | c64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 1024 | 2103.3 | 17.8 | 11.8% | NOISY |
| two_operand_einsum_c64_2x2_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | c64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 1024 | 1812.2 | 20.4 | 15.7% | NOISY |
| two_operand_einsum_c64_2x2_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | c64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 256 | 12429.9 | 191.8 | 1.2% | ok |
| two_operand_einsum_c64_16x16_string | — | #2325 #2324 | string | tenferro-rs | c64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 256 | 4494.7 | 80.6 | 18.1% | NOISY |
| two_operand_einsum_c64_16x16_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | c64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 512 | 3527.8 | 39.0 | 12.0% | NOISY |
| two_operand_einsum_c64_16x16_prepared | — | #2325 #2324 | prepared | tenferro-rs | c64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 512 | 3308.5 | 55.8 | 13.0% | NOISY |
| two_operand_einsum_c64_16x16_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | c64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 512 | 2936.3 | 44.9 | 14.6% | NOISY |
| two_operand_einsum_c64_16x16_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | c64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 128 | 14361.2 | 254.5 | 1.6% | ok |
| two_operand_einsum_f64_abc_cef_abef_string | — | #2325 #2324 | string | tenferro-rs | f64 | m=8, k=2, n=16, format=abc,cef->abef | 4 | 512 | 3837.7 | 31.3 | 11.8% | NOISY |
| two_operand_einsum_f64_abc_cef_abef_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | f64 | m=8, k=2, n=16, format=abc,cef->abef | 4 | 512 | 2736.7 | 67.7 | 19.1% | NOISY |
| two_operand_einsum_f64_abc_cef_abef_prepared | — | #2325 #2324 | prepared | tenferro-rs | f64 | m=8, k=2, n=16, format=abc,cef->abef | 4 | 512 | 2353.6 | 61.6 | 19.3% | NOISY |
| two_operand_einsum_f64_abc_cef_abef_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | f64 | m=8, k=2, n=16, format=abc,cef->abef | 4 | 1024 | 2127.4 | 14.9 | 8.0% | ok |
| two_operand_einsum_f64_abc_cef_abef_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | f64 | m=8, k=2, n=16, format=abc,cef->abef | 4 | 128 | 15122.8 | 148.4 | 2.1% | ok |
| thin_c64_gemm_8x141_141x282_t4 | — | #2524 #2416 #1099 | dot-general | tenferro-rs | c64 | m=8, k=141, n=282 | 4 | 32 | 94804.2 | 3430.9 | 2.6% | ok |
| thin_c64_gemm_8x141_141x282_t4_pytorch | — | #2524 #2416 #1099 | pytorch | pytorch-cpu | c64 | m=8, k=141, n=282 | 4 | 32 | 61217.7 | 2588.9 | 4.9% | ok |
| decode_proj_f32_eager-shared_in1024_out1024_len8 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=1024, len=8 | 4 | 16 | 150198.5 | 1578.9 | 0.7% | ok |
| decode_proj_f32_faer-direct_in1024_out1024_len8 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=1024, len=8 | 4 | 16 | 153881.0 | 1292.7 | 0.6% | ok |
| decode_proj_f32_host-sgemm_in1024_out1024_len8 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=1024, len=8 | 4 | 8 | 486853.4 | 8301.8 | 1.0% | ok |
| decode_proj_f32_pytorch_in1024_out1024_len8 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=1024, len=8 | 4 | 8 | 363862.0 | 16920.9 | 3.9% | ok |
| decode_proj_f32_eager-shared_in1024_out1024_len64 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=1024, len=64 | 4 | 4 | 790138.2 | 7888.6 | 8.4% | ok |
| decode_proj_f32_faer-direct_in1024_out1024_len64 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=1024, len=64 | 4 | 4 | 762967.5 | 5194.6 | 0.9% | ok |
| decode_proj_f32_host-sgemm_in1024_out1024_len64 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=1024, len=64 | 4 | 2 | 1139026.0 | 11914.5 | 1.1% | ok |
| decode_proj_f32_pytorch_in1024_out1024_len64 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=1024, len=64 | 4 | 2 | 1152411.5 | 13144.5 | 4.7% | ok |
| decode_proj_f32_eager-shared_in1024_out1024_len512 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=1024, len=512 | 4 | 1 | 5732195.0 | 43797.0 | 0.6% | ok |
| decode_proj_f32_faer-direct_in1024_out1024_len512 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=1024, len=512 | 4 | 1 | 5654549.0 | 30341.5 | 0.3% | ok |
| decode_proj_f32_host-sgemm_in1024_out1024_len512 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=1024, len=512 | 4 | 1 | 6628141.0 | 38902.0 | 0.5% | ok |
| decode_proj_f32_pytorch_in1024_out1024_len512 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=1024, len=512 | 4 | 1 | 8025305.0 | 44523.5 | 0.4% | ok |
| decode_proj_f32_eager-shared_in1024_out4096_len8 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=4096, len=8 | 4 | 4 | 536521.2 | 10473.4 | 1.2% | ok |
| decode_proj_f32_faer-direct_in1024_out4096_len8 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=4096, len=8 | 4 | 4 | 563008.5 | 4263.1 | 0.6% | ok |
| decode_proj_f32_host-sgemm_in1024_out4096_len8 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=4096, len=8 | 4 | 1 | 1972070.0 | 39058.0 | 1.1% | ok |
| decode_proj_f32_pytorch_in1024_out4096_len8 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=4096, len=8 | 4 | 2 | 1594227.5 | 51706.8 | 2.7% | ok |
| decode_proj_f32_eager-shared_in1024_out4096_len64 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=4096, len=64 | 4 | 1 | 2909122.0 | 9207.5 | 0.3% | ok |
| decode_proj_f32_faer-direct_in1024_out4096_len64 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=4096, len=64 | 4 | 1 | 2847408.0 | 14442.5 | 0.4% | ok |
| decode_proj_f32_host-sgemm_in1024_out4096_len64 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=4096, len=64 | 4 | 1 | 7347887.0 | 2557494.5 | 21.1% | NOISY |
| decode_proj_f32_pytorch_in1024_out4096_len64 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=4096, len=64 | 4 | 1 | 4644067.0 | 33022.0 | 0.6% | ok |
| decode_proj_f32_eager-shared_in1024_out4096_len512 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=4096, len=512 | 4 | 1 | 22306185.0 | 91686.0 | 0.6% | ok |
| decode_proj_f32_faer-direct_in1024_out4096_len512 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=4096, len=512 | 4 | 1 | 22420409.0 | 179102.0 | 2.1% | ok |
| decode_proj_f32_host-sgemm_in1024_out4096_len512 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=4096, len=512 | 4 | 1 | 26679316.0 | 130558.5 | 1.0% | ok |
| decode_proj_f32_pytorch_in1024_out4096_len512 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=4096, len=512 | 4 | 1 | 30397532.0 | 1107773.0 | 1.8% | ok |
| decode_proj_view_operand_f32_prepared_in1024_out1024_len8_t4 | — | #2216 | prepared-view | tenferro-rs | f32 | in=1024, out=1024, len=8 | 4 | 16 | 218248.9 | 1367.2 | 2.6% | ok |
| decode_proj_contiguous_operand_f32_prepared_in1024_out1024_len8_t4 | — | #2216 | prepared-contiguous | tenferro-rs | f32 | in=1024, out=1024, len=8 | 4 | 16 | 150345.6 | 4028.8 | 3.1% | ok |
| decode_proj_view_operand_f32_pytorch_in1024_out1024_len8_t4 | — | #2216 | pytorch | pytorch-cpu | f32 | in=1024, out=1024, len=8 | 4 | 8 | 363283.2 | 10518.4 | 2.1% | ok |
| gemm_c64_mm256_t1 | — | #1900 | dot-general-shared | tenferro-rs | c64 | n=256 | 4 | 1 | 2837518.0 | 13345.0 | 0.4% | ok |
| gemm_f64_mm256_t1 | — | #1900 | dot-general-shared | tenferro-rs | f64 | n=256 | 4 | 4 | 712082.0 | 10692.5 | 0.8% | ok |
| conj_dot_f64_dot-general-rank1_len100 | — | #1615 | dot-general-rank1 | tenferro-rs | f64 | len=100 | 4 | 1024 | 1825.2 | 14.0 | 14.9% | NOISY |
| conj_dot_f64_portable-loop_len100 | — | #1615 | portable-loop | rust-loop | f64 | len=100 | 4 | 32768 | 75.4 | 0.4 | 2.4% | ok |
| conj_dot_f64_pytorch-vdot_len100 | — | #1615 | pytorch-vdot | pytorch-cpu | f64 | len=100 | 4 | 2048 | 1326.6 | 8.4 | 1.1% | ok |
| conj_dot_f64_dot-general-rank1_len10000 | — | #1615 | dot-general-rank1 | tenferro-rs | f64 | len=10000 | 4 | 512 | 3742.8 | 28.8 | 10.7% | NOISY |
| conj_dot_f64_portable-loop_len10000 | — | #1615 | portable-loop | rust-loop | f64 | len=10000 | 4 | 256 | 9326.8 | 54.4 | 0.4% | ok |
| conj_dot_f64_pytorch-vdot_len10000 | — | #1615 | pytorch-vdot | pytorch-cpu | f64 | len=10000 | 4 | 512 | 4373.6 | 29.7 | 0.5% | ok |
| conj_dot_f64_dot-general-rank1_len1000000 | — | #1615 | dot-general-rank1 | tenferro-rs | f64 | len=1000000 | 4 | 8 | 134171.0 | 75144.8 | 37.6% | NOISY |
| conj_dot_f64_portable-loop_len1000000 | — | #1615 | portable-loop | rust-loop | f64 | len=1000000 | 4 | 4 | 938307.5 | 4826.8 | 0.3% | ok |
| conj_dot_f64_pytorch-vdot_len1000000 | — | #1615 | pytorch-vdot | pytorch-cpu | f64 | len=1000000 | 4 | 16 | 110000.1 | 14762.6 | 21.5% | NOISY |
| conj_dot_c64_dot-general-rank1_len100 | — | #1615 | dot-general-rank1 | tenferro-rs | c64 | len=100 | 4 | 1024 | 1915.3 | 12.7 | 14.3% | NOISY |
| conj_dot_c64_portable-loop_len100 | — | #1615 | portable-loop | rust-loop | c64 | len=100 | 4 | 32768 | 105.3 | 1.8 | 1.7% | ok |
| conj_dot_c64_pytorch-vdot_len100 | — | #1615 | pytorch-vdot | pytorch-cpu | c64 | len=100 | 4 | 2048 | 1230.0 | 20.2 | 237.7% | NOISY |
| conj_dot_c64_dot-general-rank1_len10000 | — | #1615 | dot-general-rank1 | tenferro-rs | c64 | len=10000 | 4 | 128 | 11673.9 | 306.9 | 16.4% | NOISY |
| conj_dot_c64_portable-loop_len10000 | — | #1615 | portable-loop | rust-loop | c64 | len=10000 | 4 | 256 | 9410.1 | 84.1 | 0.7% | ok |
| conj_dot_c64_pytorch-vdot_len10000 | — | #1615 | pytorch-vdot | pytorch-cpu | c64 | len=10000 | 4 | 512 | 6413.3 | 40.1 | 2.2% | ok |
| conj_dot_c64_dot-general-rank1_len1000000 | — | #1615 | dot-general-rank1 | tenferro-rs | c64 | len=1000000 | 4 | 4 | 529037.0 | 10442.1 | 1.2% | ok |
| conj_dot_c64_portable-loop_len1000000 | — | #1615 | portable-loop | rust-loop | c64 | len=1000000 | 4 | 2 | 1120231.0 | 29167.5 | 2.5% | ok |
| conj_dot_c64_pytorch-vdot_len1000000 | — | #1615 | pytorch-vdot | pytorch-cpu | c64 | len=1000000 | 4 | 8 | 376079.8 | 8610.4 | 3.2% | ok |
| small_solve_f64_solve-loop_k16_b64 | — | #2007 #1878 | solve-loop | tenferro-rs | f64 | k=16, batch=64 | 4 | 4 | 327397.5 | 5592.9 | 14.9% | NOISY |
| small_solve_f64_triangular-solve-loop_k16_b64 | — | #2007 #1878 | triangular-solve-loop | tenferro-rs | f64 | k=16, batch=64 | 4 | 8 | 169415.6 | 2113.4 | 14.7% | NOISY |
| small_solve_f64_solve-batched_k16_b64 | — | #2007 #1878 | solve-batched | tenferro-rs | f64 | k=16, batch=64 | 4 | 16 | 98850.5 | 1105.8 | 82.9% | NOISY |
| small_solve_f64_pytorch-solve-batched_k16_b64 | — | #2007 #1878 | pytorch-solve-batched | pytorch-cpu | f64 | k=16, batch=64 | 4 | 8 | 255246.1 | 1161.0 | 0.5% | ok |
| small_solve_f64_pytorch-solve-triangular-batched_k16_b64 | — | #2007 #1878 | pytorch-solve-triangular-batched | pytorch-cpu | f64 | k=16, batch=64 | 4 | 32 | 70218.5 | 1225.3 | 7.7% | ok |
| small_solve_f64_solve-loop_k64_b64 | — | #2007 #1878 | solve-loop | tenferro-rs | f64 | k=64, batch=64 | 4 | 1 | 3877042.0 | 20377.5 | 0.4% | ok |
| small_solve_f64_triangular-solve-loop_k64_b64 | — | #2007 #1878 | triangular-solve-loop | tenferro-rs | f64 | k=64, batch=64 | 4 | 2 | 1897445.0 | 8070.8 | 0.4% | ok |
| small_solve_f64_solve-batched_k64_b64 | — | #2007 #1878 | solve-batched | tenferro-rs | f64 | k=64, batch=64 | 4 | 2 | 1437639.5 | 8962.0 | 0.7% | ok |
| small_solve_f64_pytorch-solve-batched_k64_b64 | — | #2007 #1878 | pytorch-solve-batched | pytorch-cpu | f64 | k=64, batch=64 | 4 | 1 | 3408777.0 | 31298.0 | 0.7% | ok |
| small_solve_f64_pytorch-solve-triangular-batched_k64_b64 | — | #2007 #1878 | pytorch-solve-triangular-batched | pytorch-cpu | f64 | k=64, batch=64 | 4 | 4 | 905774.5 | 15780.8 | 1.1% | ok |
| tanh_chain_f32_compiled-prepared_k10_1024x64 | — | #1990 | compiled-prepared | tenferro-rs | f32 | rows=1024, cols=64, chain=10 | 4 | 4 | 683115.5 | 1917.2 | 0.4% | ok |
| tanh_chain_f32_eager-shared_k10_1024x64 | — | #1990 | eager-shared | tenferro-rs | f32 | rows=1024, cols=64, chain=10 | 4 | 2 | 966638.5 | 9645.5 | 1.0% | ok |
| tanh_chain_f32_compiled-prepared_k100_1024x64 | — | #1990 | compiled-prepared | tenferro-rs | f32 | rows=1024, cols=64, chain=100 | 4 | 1 | 6640544.0 | 18820.0 | 3.2% | ok |
| tanh_chain_f32_eager-shared_k100_1024x64 | — | #1990 | eager-shared | tenferro-rs | f32 | rows=1024, cols=64, chain=100 | 4 | 1 | 9679910.0 | 133816.0 | 0.7% | ok |
| tanh_chain_f32_compiled-prepared_k200_1024x64 | — | #1990 | compiled-prepared | tenferro-rs | f32 | rows=1024, cols=64, chain=200 | 4 | 1 | 13224211.0 | 40676.0 | 3.0% | ok |
| tanh_chain_f32_eager-shared_k200_1024x64 | — | #1990 | eager-shared | tenferro-rs | f32 | rows=1024, cols=64, chain=200 | 4 | 1 | 19157431.0 | 45364.5 | 7.4% | ok |
| layer_norm_f32_eager-composed_d1024_len8_b1 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=layer_norm, d=1024, len=8, batch=1 | 4 | 32 | 34756.9 | 1601.3 | 18.9% | NOISY |
| layer_norm_f32_pytorch-fused_d1024_len8_b1 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=layer_norm, d=1024, len=8, batch=1 | 4 | 256 | 8588.1 | 63.8 | 14.2% | NOISY |
| layer_norm_f32_eager-single-call_d1024_len8_b1 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=layer_norm, d=1024, len=8, batch=1 | 4 | 128 | 7439.1 | 1831.6 | 12.9% | NOISY |
| layer_norm_f32_eager-composed_d1024_len8_b8 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=layer_norm, d=1024, len=8, batch=8 | 4 | 8 | 210647.8 | 8563.5 | 4.0% | ok |
| layer_norm_f32_pytorch-fused_d1024_len8_b8 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=layer_norm, d=1024, len=8, batch=8 | 4 | 128 | 17804.1 | 156.9 | 1.3% | ok |
| layer_norm_f32_eager-single-call_d1024_len8_b8 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=layer_norm, d=1024, len=8, batch=8 | 4 | 32 | 37579.4 | 279.9 | 0.7% | ok |
| layer_norm_f32_eager-composed_d1024_len64_b1 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=layer_norm, d=1024, len=64, batch=1 | 4 | 8 | 205256.5 | 5318.0 | 1.9% | ok |
| layer_norm_f32_pytorch-fused_d1024_len64_b1 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=layer_norm, d=1024, len=64, batch=1 | 4 | 128 | 17566.6 | 318.1 | 2.6% | ok |
| layer_norm_f32_eager-single-call_d1024_len64_b1 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=layer_norm, d=1024, len=64, batch=1 | 4 | 32 | 37525.2 | 486.7 | 1.2% | ok |
| layer_norm_f32_eager-composed_d1024_len64_b8 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=layer_norm, d=1024, len=64, batch=8 | 4 | 2 | 557789.0 | 28428.2 | 4.8% | ok |
| layer_norm_f32_pytorch-fused_d1024_len64_b8 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=layer_norm, d=1024, len=64, batch=8 | 4 | 16 | 88223.8 | 3725.7 | 4.5% | ok |
| layer_norm_f32_eager-single-call_d1024_len64_b8 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=layer_norm, d=1024, len=64, batch=8 | 4 | 8 | 107279.4 | 855.9 | 2.3% | ok |
| rms_norm_f32_eager-composed_d1024_len8_b1 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=rms_norm, d=1024, len=8, batch=1 | 4 | 64 | 17975.0 | 360.5 | 18.4% | NOISY |
| rms_norm_f32_pytorch-fused_d1024_len8_b1 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=rms_norm, d=1024, len=8, batch=1 | 4 | 128 | 18608.3 | 323.4 | 2.1% | ok |
| rms_norm_f32_eager-single-call_d1024_len8_b1 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=rms_norm, d=1024, len=8, batch=1 | 4 | 256 | 4287.2 | 43.5 | 9.0% | ok |
| rms_norm_f32_eager-composed_d1024_len8_b8 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=rms_norm, d=1024, len=8, batch=8 | 4 | 16 | 102125.4 | 2784.3 | 2.4% | ok |
| rms_norm_f32_pytorch-fused_d1024_len8_b8 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=rms_norm, d=1024, len=8, batch=8 | 4 | 64 | 57819.3 | 963.0 | 1.3% | ok |
| rms_norm_f32_eager-single-call_d1024_len8_b8 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=rms_norm, d=1024, len=8, batch=8 | 4 | 32 | 27794.2 | 244.5 | 1.4% | ok |
| rms_norm_f32_eager-composed_d1024_len64_b1 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=rms_norm, d=1024, len=64, batch=1 | 4 | 16 | 99604.5 | 2245.4 | 1.6% | ok |
| rms_norm_f32_pytorch-fused_d1024_len64_b1 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=rms_norm, d=1024, len=64, batch=1 | 4 | 32 | 62599.9 | 1522.7 | 1.9% | ok |
| rms_norm_f32_eager-single-call_d1024_len64_b1 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=rms_norm, d=1024, len=64, batch=1 | 4 | 32 | 27387.8 | 251.2 | 1.4% | ok |
| rms_norm_f32_eager-composed_d1024_len64_b8 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=rms_norm, d=1024, len=64, batch=8 | 4 | 4 | 282435.8 | 20645.0 | 10.3% | NOISY |
| rms_norm_f32_pytorch-fused_d1024_len64_b8 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=rms_norm, d=1024, len=64, batch=8 | 4 | 16 | 532219.5 | 13378.5 | 6.1% | ok |
| rms_norm_f32_eager-single-call_d1024_len64_b8 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=rms_norm, d=1024, len=64, batch=8 | 4 | 16 | 72427.4 | 1603.2 | 25.8% | NOISY |
| small_contraction_abcd-dbef-acef_f64_shared-session-default-pool_d4 | — | #1885 #1897 #1901 | shared-session-default-pool | tenferro-rs | f64 | extent=4 | 4 | 256 | 4980.8 | 76.8 | 18.8% | NOISY |
| activation_erf_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=erf, rows=1024, cols=64 | 4 | 8 | 170323.6 | 2564.8 | 1.5% | ok |
| activation_erf_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=erf, rows=1024, cols=64 | 4 | 16 | 168681.2 | 992.2 | 1.8% | ok |
| activation_erf_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=erf, rows=1024, cols=64 | 4 | 8 | 52835.1 | 310266.1 | 201.6% | NOISY |
| activation_sigmoid_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=sigmoid, rows=1024, cols=64 | 4 | 64 | 36473.5 | 307.2 | 0.5% | ok |
| activation_sigmoid_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=sigmoid, rows=1024, cols=64 | 4 | 32 | 35819.2 | 449.4 | 0.7% | ok |
| activation_sigmoid_f32_eager-composed_1024x64 | — | #1975 #2069 #2032 | eager-composed | tenferro-rs | f32 | op=sigmoid, rows=1024, cols=64 | 4 | 16 | 102270.7 | 2371.0 | 7.0% | ok |
| activation_sigmoid_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=sigmoid, rows=1024, cols=64 | 4 | 1 | 55414.0 | 250.5 | 1.6% | ok |
| activation_silu_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=silu, rows=1024, cols=64 | 4 | 64 | 37495.9 | 200.1 | 0.8% | ok |
| activation_silu_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=silu, rows=1024, cols=64 | 4 | 32 | 36860.8 | 309.6 | 1.3% | ok |
| activation_silu_f32_eager-composed_1024x64 | — | #1975 #2069 #2032 | eager-composed | tenferro-rs | f32 | op=silu, rows=1024, cols=64 | 4 | 16 | 121822.8 | 1951.1 | 5.8% | ok |
| activation_silu_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=silu, rows=1024, cols=64 | 4 | 16 | 122975.0 | 186121.9 | 50.2% | NOISY |
| activation_softplus_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=softplus, rows=1024, cols=64 | 4 | 32 | 84918.8 | 402.6 | 0.3% | ok |
| activation_softplus_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=softplus, rows=1024, cols=64 | 4 | 32 | 84081.3 | 213.5 | 0.5% | ok |
| activation_softplus_f32_eager-composed_1024x64 | — | #1975 #2069 #2032 | eager-composed | tenferro-rs | f32 | op=softplus, rows=1024, cols=64 | 4 | 8 | 181218.9 | 4546.6 | 7.8% | ok |
| activation_softplus_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=softplus, rows=1024, cols=64 | 4 | 8 | 254377.0 | 372413.2 | 60.4% | NOISY |
| activation_gelu_f32_eager-single-call_1024x64 | — | #1975 #2030 #2069 #2228 | eager-single-call | tenferro-rs | f32 | op=gelu, rows=1024, cols=64 | 4 | 32 | 46703.3 | 362.7 | 0.5% | ok |
| activation_gelu_f32_session-single-call_1024x64 | — | #1975 #2030 #2069 #2228 | session-single-call | tenferro-rs | f32 | op=gelu, rows=1024, cols=64 | 4 | 32 | 46678.6 | 375.2 | 9.0% | ok |
| activation_gelu_f32_pytorch_1024x64 | — | #1975 #2030 #2069 #2228 | pytorch | pytorch-cpu | f32 | op=gelu, rows=1024, cols=64 | 4 | 64 | 40952.5 | 172.4 | 0.4% | ok |
| activation_gelu_tanh_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=gelu_tanh, rows=1024, cols=64 | 4 | 32 | 85699.9 | 531.8 | 2.1% | ok |
| activation_gelu_tanh_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=gelu_tanh, rows=1024, cols=64 | 4 | 32 | 85224.7 | 318.3 | 0.8% | ok |
| activation_gelu_tanh_f32_eager-composed_1024x64 | — | #1975 #2069 #2032 | eager-composed | tenferro-rs | f32 | op=gelu_tanh, rows=1024, cols=64 | 4 | 8 | 289461.4 | 3914.8 | 2.7% | ok |
| activation_gelu_tanh_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=gelu_tanh, rows=1024, cols=64 | 4 | 1 | 3994824.0 | 3915514.0 | 81.0% | NOISY |
| softmax_f32_eager-single-call_len64_b8 | — | #1976 #2031 #2231 | eager-single-call | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 4 | 64 | 30542.3 | 230.8 | 0.5% | ok |
| softmax_f32_session-single-call_len64_b8 | — | #1976 #2031 #2231 | session-single-call | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 4 | 64 | 30309.7 | 204.7 | 4.8% | ok |
| softmax_f32_eager-composed_len64_b8 | — | #1976 #2031 #2231 | eager-composed | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 4 | 16 | 99822.4 | 2908.9 | 14.6% | NOISY |
| softmax_f32_pytorch_len64_b8 | — | #1976 #2031 #2231 | pytorch | pytorch-cpu | f32 | op=softmax, len=64, batch=8, axis=0 | 4 | 128 | 19453.7 | 586.1 | 11.3% | NOISY |
| softmax_f32_eager-single-call_len512_b8 | — | #1976 #2231 | eager-single-call | tenferro-rs | f32 | op=softmax, len=512, batch=8, axis=0 | 4 | 2 | 889308.5 | 11634.2 | 14.8% | NOISY |
| softmax_f32_session-single-call_len512_b8 | — | #1976 #2231 | session-single-call | tenferro-rs | f32 | op=softmax, len=512, batch=8, axis=0 | 4 | 2 | 870263.0 | 6294.2 | 0.8% | ok |
| softmax_f32_eager-composed_len512_b8 | — | #1976 #2231 | eager-composed | tenferro-rs | f32 | op=softmax, len=512, batch=8, axis=0 | 4 | 2 | 2028169.0 | 85682.5 | 2.6% | ok |
| softmax_f32_pytorch_len512_b8 | — | #1976 #2231 | pytorch | pytorch-cpu | f32 | op=softmax, len=512, batch=8, axis=0 | 4 | 2 | 947061.5 | 2247.0 | 0.9% | ok |
| log_softmax_f32_eager-single-call_len64_b8 | — | #1976 | eager-single-call | tenferro-rs | f32 | op=log_softmax, len=64, batch=8, axis=0 | 4 | 16 | 42517.7 | 652.5 | 1.2% | ok |
| log_softmax_f32_session-single-call_len64_b8 | — | #1976 | session-single-call | tenferro-rs | f32 | op=log_softmax, len=64, batch=8, axis=0 | 4 | 64 | 42151.5 | 301.9 | 1.6% | ok |
| log_softmax_f32_eager-composed_len64_b8 | — | #1976 | eager-composed | tenferro-rs | f32 | op=log_softmax, len=64, batch=8, axis=0 | 4 | 16 | 98468.6 | 3026.6 | 14.6% | NOISY |
| log_softmax_f32_pytorch_len64_b8 | — | #1976 | pytorch | pytorch-cpu | f32 | op=log_softmax, len=64, batch=8, axis=0 | 4 | 128 | 20444.4 | 173.2 | 0.7% | ok |
| log_softmax_f32_eager-single-call_len512_b8 | — | #1976 | eager-single-call | tenferro-rs | f32 | op=log_softmax, len=512, batch=8, axis=0 | 4 | 2 | 1240065.0 | 11158.2 | 1.1% | ok |
| log_softmax_f32_session-single-call_len512_b8 | — | #1976 | session-single-call | tenferro-rs | f32 | op=log_softmax, len=512, batch=8, axis=0 | 4 | 2 | 1223544.0 | 5174.8 | 0.5% | ok |
| log_softmax_f32_eager-composed_len512_b8 | — | #1976 | eager-composed | tenferro-rs | f32 | op=log_softmax, len=512, batch=8, axis=0 | 4 | 1 | 1937074.0 | 70347.5 | 14.7% | NOISY |
| log_softmax_f32_pytorch_len512_b8 | — | #1976 | pytorch | pytorch-cpu | f32 | op=log_softmax, len=512, batch=8, axis=0 | 4 | 2 | 941185.5 | 16701.0 | 1.4% | ok |
| masked_softmax_f32_eager-single-call_len64_b8 | — | #1976 | eager-single-call | tenferro-rs | f32 | op=masked_softmax, len=64, batch=8, axis=0 | 4 | 32 | 70360.7 | 335.6 | 0.5% | ok |
| masked_softmax_f32_session-single-call_len64_b8 | — | #1976 | session-single-call | tenferro-rs | f32 | op=masked_softmax, len=64, batch=8, axis=0 | 4 | 32 | 70320.0 | 884.9 | 1.1% | ok |
| masked_softmax_f32_eager-composed_len64_b8 | — | #1976 | eager-composed | tenferro-rs | f32 | op=masked_softmax, len=64, batch=8, axis=0 | 4 | 16 | 112106.6 | 1186.9 | 9.9% | ok |
| masked_softmax_f32_pytorch_len64_b8 | — | #1976 | pytorch | pytorch-cpu | f32 | op=masked_softmax, len=64, batch=8, axis=0 | 4 | 32 | 93741.0 | 390.9 | 9.4% | ok |
| masked_softmax_f32_eager-single-call_len512_b8 | — | #1976 | eager-single-call | tenferro-rs | f32 | op=masked_softmax, len=512, batch=8, axis=0 | 4 | 1 | 2919592.0 | 67767.5 | 2.0% | ok |
| masked_softmax_f32_session-single-call_len512_b8 | — | #1976 | session-single-call | tenferro-rs | f32 | op=masked_softmax, len=512, batch=8, axis=0 | 4 | 1 | 2869338.0 | 96260.5 | 13.1% | NOISY |
| masked_softmax_f32_eager-composed_len512_b8 | — | #1976 | eager-composed | tenferro-rs | f32 | op=masked_softmax, len=512, batch=8, axis=0 | 4 | 1 | 2833861.0 | 134902.5 | 5.0% | ok |
| masked_softmax_f32_pytorch_len512_b8 | — | #1976 | pytorch | pytorch-cpu | f32 | op=masked_softmax, len=512, batch=8, axis=0 | 4 | 1 | 2237957.0 | 26474.5 | 1.1% | ok |
| softmax_f32_eager-single-call_len64_b8_t4 | — | #2233 #2235 | eager-single-call | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 4 | 16 | 30750.6 | 722.6 | 1.4% | ok |
| softmax_f32_eager-composed_len64_b8_t4 | — | #2233 #2235 | eager-composed | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 4 | 16 | 101005.8 | 2191.0 | 12.5% | NOISY |
| softmax_f32_pytorch_len64_b8_t4 | — | #2233 #2235 | pytorch | pytorch-cpu | f32 | op=softmax, len=64, batch=8, axis=0 | 4 | 128 | 19499.2 | 150.2 | 0.4% | ok |
| reduce_mean_f32_eager-single-call_1024x64_axis0 | — | #1976 | eager-single-call | tenferro-rs | f32 | rows=1024, cols=64, axis=0 | 4 | 64 | 25426.8 | 215.6 | 0.8% | ok |
| reduce_mean_f32_session-single-call_1024x64_axis0 | — | #1976 | session-single-call | tenferro-rs | f32 | rows=1024, cols=64, axis=0 | 4 | 128 | 22826.5 | 170.2 | 0.5% | ok |
| reduce_mean_f32_eager-composed_1024x64_axis0 | — | #1976 | eager-composed | tenferro-rs | f32 | rows=1024, cols=64, axis=0 | 4 | 128 | 24947.5 | 229.1 | 0.9% | ok |
| reduce_mean_f32_pytorch_1024x64_axis0 | — | #1976 | pytorch | pytorch-cpu | f32 | rows=1024, cols=64, axis=0 | 4 | 256 | 11955.8 | 155.8 | 8.5% | ok |
| take_along_axis_rows_f64_eager-single-call_n64_b256 | — | #2008 | eager-single-call | tenferro-rs | f64 | n=64, batch=256, axis=0 | 4 | 1 | 4727324.0 | 41578.5 | 3.8% | ok |
| take_along_axis_rows_f64_session-single-call_n64_b256 | — | #2008 | session-single-call | tenferro-rs | f64 | n=64, batch=256, axis=0 | 4 | 1 | 4672541.0 | 11567.0 | 0.2% | ok |
| take_along_axis_rows_f64_eager-gather-prebuilt_n64_b256 | — | #2008 | eager-gather-prebuilt | tenferro-rs | f64 | n=64, batch=256, axis=0 | 4 | 1 | 4522491.0 | 21094.5 | 0.6% | ok |
| take_along_axis_rows_f64_pytorch_n64_b256 | — | #2008 | pytorch | pytorch-cpu | f64 | n=64, batch=256, axis=0 | 4 | 2 | 1653328.0 | 23857.0 | 1.0% | ok |
| lstsq_f64_eager-shared_m768_n384_rhs16 | — | #2027 | eager-shared | tenferro-rs | f64 | operation=lstsq | 4 | 1 | 9922874.0 | 43065.5 | 0.5% | ok |
| lstsq_f64_pytorch_m768_n384_rhs16 | — | #2027 | pytorch | pytorch-cpu | f64 | operation=lstsq | 4 | 1 | 6300378.0 | 132278.0 | 3.6% | ok |
| triangular_f64_concrete-shared_n4096_rhs64 | — | #2028 | concrete-shared | tenferro-rs | f64 | operation=triangular | 4 | 1 | 18380127.0 | 64396.0 | 1.7% | ok |
| triangular_f64_pytorch_n4096_rhs64 | — | #2028 | pytorch | pytorch-cpu | f64 | operation=triangular | 4 | 1 | 44690850.0 | 17165319.0 | 28.6% | NOISY |
| reshape_f64_concrete-shared_n33554432_to8192x4096 | — | #2029 | concrete-shared | tenferro-rs | f64 | operation=reshape | 4 | 1 | 74221690.0 | 4290730.5 | 17.4% | NOISY |
| reshape_f64_pytorch_n33554432_to8192x4096 | — | #2029 | pytorch | pytorch-cpu | f64 | operation=reshape | 4 | 1 | 41537090.0 | 577881.0 | 9.4% | ok |
| metadata_transpose_view_f64_rank8_t4 | — | #2180 | metadata-clone | tenferro-rs | f64 | shape=[2, 2, 2, 2, 2, 2, 2, 2] | 4 | 8192 | 64.7 | 1.8 | 80.9% | NOISY |
| metadata_transpose_view_f64_rank8_t4_julia-base | — | #2180 | julia-base | julia-base | f64 | shape=[2, 2, 2, 2, 2, 2, 2, 2] | 4 | 1048576 | 0.3 | 0.0 | 8.5% | ok |
| followup_structural_broadcast_in_dim_direct-shared | — | #2021 | direct-shared | tenferro-rs | f64 | case_id=structural.broadcast_in_dim, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8192, 1], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 44425364.0 | 401070.5 | 5.8% | ok |
| followup_structural_broadcast_in_dim_pytorch | — | #2021 | pytorch | pytorch-cpu | f64 | case_id=structural.broadcast_in_dim, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8192, 1], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 36273873.0 | 1451906.0 | 8.9% | ok |
| followup_real_tanh_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.tanh, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 20410876.0 | 67697.0 | 0.6% | ok |
| followup_real_tanh_jax | — | #2033 | jax | jax-cpu | f64 | case_id=real.tanh, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 20001843.0 | 188664.5 | 0.8% | ok |
| followup_real_log1p_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.log1p, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 6014621.0 | 285737.0 | 4.9% | ok |
| followup_real_log1p_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.log1p, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 12043680.0 | 189005.5 | 0.9% | ok |
| followup_real_cos_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.cos, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 11914957.0 | 55056.0 | 1.7% | ok |
| followup_real_cos_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.cos, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 22404318.0 | 177918.0 | 12.9% | NOISY |
| followup_real_sin_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.sin, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 10207598.0 | 22212.5 | 1.9% | ok |
| followup_real_sin_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.sin, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 23001273.0 | 357765.5 | 2.4% | ok |
| followup_real_exp_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.exp, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 8415040.0 | 19631.5 | 2.2% | ok |
| followup_real_exp_jax | — | #2033 | jax | jax-cpu | f64 | case_id=real.exp, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 21383040.0 | 221715.5 | 0.8% | ok |
| followup_real_expm1_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.expm1, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 8088359.0 | 8521.5 | 0.9% | ok |
| followup_real_expm1_jax | — | #2033 | jax | jax-cpu | f64 | case_id=real.expm1, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 14361422.0 | 330079.5 | 2.7% | ok |
| followup_real_pow_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.pow, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 23560314.0 | 158024.5 | 12.7% | NOISY |
| followup_real_pow_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.pow, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 22388067.0 | 288742.5 | 1.2% | ok |
| followup_complex_exp_direct-shared | — | #2033 | direct-shared | tenferro-rs | c64 | case_id=complex.exp, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [4194304], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 30989587.0 | 135540.0 | 10.2% | NOISY |
| followup_complex_exp_julia-base | — | #2033 | julia-base | julia-base | c64 | case_id=complex.exp, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [4194304], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 78210688.0 | 502643.5 | 13.6% | NOISY |
| followup_real_log_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.log, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 10602084.0 | 23990.5 | 1.0% | ok |
| followup_real_log_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.log, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 19188011.0 | 132684.0 | 15.2% | NOISY |
| followup_real_reduce_max_axis1_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_max_axis1, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 2 | 1266422.5 | 29028.8 | 2.4% | ok |
| followup_real_reduce_max_axis1_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_max_axis1, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 2 | 1369262.5 | 117387.5 | 8.8% | ok |
| followup_real_reduce_prod_strided_axis_direct-shared | strided_axis | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_prod_axis1, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'}, layout_class=strided_axis | 4 | 4 | 601472.5 | 69417.9 | 79.4% | NOISY |
| followup_real_reduce_prod_strided_axis_pytorch | strided_axis | #2034 | pytorch | pytorch-cpu | f64 | case_id=real.reduce_prod_axis1, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'}, layout_class=strided_axis | 4 | 2 | 1581506.5 | 67915.5 | 10.2% | NOISY |
| followup_real_reduce_sum_strided_axis_direct-shared | strided_axis | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_sum_axis1, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'}, layout_class=strided_axis | 4 | 4 | 645215.2 | 22802.8 | 4.3% | ok |
| followup_real_reduce_sum_strided_axis_pytorch | strided_axis | #2034 | pytorch | pytorch-cpu | f64 | case_id=real.reduce_sum_axis1, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'}, layout_class=strided_axis | 4 | 2 | 1699864.0 | 110159.2 | 9.1% | ok |
| followup_real_reduce_max_axis0_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_max_axis0, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 4 | 788901.8 | 13783.4 | 1.6% | ok |
| followup_real_reduce_max_axis0_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_max_axis0, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 2 | 1259039.5 | 45282.8 | 7.9% | ok |
| followup_real_reduce_min_axis1_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_min_axis1, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [4096, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 5122062.0 | 188650.5 | 2.2% | ok |
| followup_real_reduce_min_axis1_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_min_axis1, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [4096, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 6584042.0 | 127239.0 | 1.2% | ok |
| followup_real_reduce_min_axis0_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_min_axis0, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 4 | 792896.5 | 9533.0 | 1.1% | ok |
| followup_real_reduce_min_axis0_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_min_axis0, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 2 | 1311293.0 | 82159.2 | 6.6% | ok |
| followup_real_reduce_max_all_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_max_all, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [8192, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 6408022.0 | 155807.5 | 1.8% | ok |
| followup_real_reduce_max_all_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_max_all, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [8192, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 12586767.0 | 288251.0 | 1.6% | ok |
| followup_real_reduce_min_all_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_min_all, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [8192, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 6642007.0 | 157616.5 | 4.1% | ok |
| followup_real_reduce_min_all_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_min_all, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [8192, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 12319666.0 | 204508.5 | 1.3% | ok |
| followup_complex_norm_fro_direct-shared | — | #2035 | direct-shared | tenferro-rs | c64 | case_id=complex.norm_fro, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [2048, 1536], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 4 | 823528.2 | 19656.9 | 2.3% | ok |
| followup_complex_norm_fro_jax | — | #2035 | jax | jax-cpu | c64 | case_id=complex.norm_fro, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [2048, 1536], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 2432856.0 | 210911.0 | 12.4% | NOISY |
| followup_index_gather_direct-shared | — | #2036 #1719 | direct-shared | tenferro-rs | f64 | case_id=index.gather, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [262144], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 4 | 342602.8 | 6361.9 | 5.7% | ok |
| followup_index_gather_jax | — | #2036 #1719 | jax | jax-cpu | f64 | case_id=index.gather, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [262144], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 4 | 284258.5 | 53535.4 | 14.2% | NOISY |
| followup_index_scatter_direct-shared | — | #2036 #1719 | direct-shared | tenferro-rs | f64 | case_id=index.scatter, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [262144], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 1214168.0 | 7534.0 | 0.9% | ok |
| followup_index_scatter_pytorch | — | #2036 #1719 | pytorch | pytorch-cpu | f64 | case_id=index.scatter, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [262144], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 667502.0 | 38567.0 | 126.7% | NOISY |
| followup_index_dynamic_update_slice_direct-shared | — | #2036 #1719 | direct-shared | tenferro-rs | f64 | case_id=index.dynamic_update_slice, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [2097152], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 2 | 748129.0 | 66887.5 | 6.8% | ok |
| followup_index_dynamic_update_slice_jax | — | #2036 #1719 | jax | jax-cpu | f64 | case_id=index.dynamic_update_slice, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [2097152], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 2 | 3360281.5 | 447671.0 | 7.8% | ok |
| followup_perm_reverse_15d_3_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.reverse_15d_3, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 58450417.0 | 616796.0 | 1.4% | ok |
| followup_perm_reverse_15d_3_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.reverse_15d_3, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 53594621.0 | 776641.0 | 1.1% | ok |
| followup_structural_transpose_direct-shared | — | #2037 #2228 | direct-shared | tenferro-rs | f64 | case_id=structural.transpose, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4096, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 30591807.0 | 408770.5 | 2.3% | ok |
| followup_structural_transpose_pytorch | — | #2037 #2228 | pytorch | pytorch-cpu | f64 | case_id=structural.transpose, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4096, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 76215144.0 | 461480.5 | 0.6% | ok |
| followup_perm_reverse_23d_2_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.reverse_23d_2, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 25929597.0 | 815748.0 | 3.3% | ok |
| followup_perm_reverse_23d_2_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.reverse_23d_2, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 43298813.0 | 451270.0 | 9.9% | ok |
| followup_perm_transpose_3d_256_201_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.transpose_3d_256_201, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [256, 256, 256], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 27925747.0 | 478381.5 | 4.4% | ok |
| followup_perm_transpose_3d_256_201_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.transpose_3d_256_201, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [256, 256, 256], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 27197499.0 | 427301.0 | 4.6% | ok |
| followup_perm_cyclic_15d_3_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.cyclic_15d_3, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 21517193.0 | 280541.0 | 1.6% | ok |
| followup_perm_cyclic_15d_3_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.cyclic_15d_3, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 19400231.0 | 1042355.0 | 5.8% | ok |
| followup_perm_transpose_3d_256_102_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.transpose_3d_256_102, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [256, 256, 256], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 28296609.0 | 369452.5 | 11.4% | NOISY |
| followup_perm_transpose_3d_256_102_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.transpose_3d_256_102, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [256, 256, 256], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 28241946.0 | 460222.5 | 1.2% | ok |
| followup_perm_tn_light_415_24d_scattered_to_colmajor_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.tn_light_415_24d_scattered_to_colmajor, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 25113419.0 | 258770.5 | 1.4% | ok |
| followup_perm_tn_light_415_24d_scattered_to_colmajor_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.tn_light_415_24d_scattered_to_colmajor, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 25196014.0 | 228697.5 | 0.7% | ok |
| followup_perm_tn_light_415_24d_contiguous_same_perm_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.tn_light_415_24d_contiguous_same_perm, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 22464304.0 | 276752.0 | 14.7% | NOISY |
| followup_perm_tn_light_415_24d_contiguous_same_perm_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.tn_light_415_24d_contiguous_same_perm, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 22352894.0 | 288616.0 | 3.4% | ok |
| followup_perm_rotation_6d_32_32_32_32_16_16_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.rotation_6d_32_32_32_32_16_16, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [32, 32, 32, 32, 16, 16], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 499384157.0 | 42214883.0 | 4.6% | ok |
| followup_perm_rotation_6d_32_32_32_32_16_16_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.rotation_6d_32_32_32_32_16_16, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [32, 32, 32, 32, 16, 16], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 494317294.0 | 40707226.5 | 4.7% | ok |
| followup_structural_extract_diagonal_direct-shared | — | #2038 #2228 | direct-shared | tenferro-rs | f64 | case_id=structural.extract_diagonal, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 20928765.0 | 543740.0 | 7.8% | ok |
| followup_structural_extract_diagonal_jax | — | #2038 #2228 | jax | jax-cpu | f64 | case_id=structural.extract_diagonal, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 35445760.0 | 333435.0 | 1.5% | ok |
| followup_fft_irfft_direct-shared | — | #2039 #2230 #2228 | direct-shared | tenferro-rs | c32 | case_id=fft.irfft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [524289], 'dtype': 'c32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_fft_irfft_mkl-dfti | — | #2039 #2230 #2228 | mkl-dfti | mkl-dfti | c32 | case_id=fft.irfft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [524289], 'dtype': 'c32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_fft_rfft_direct-shared | — | #2039 #2230 #2228 | direct-shared | tenferro-rs | f32 | case_id=fft.rfft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'f32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_fft_rfft_mkl-dfti | — | #2039 #2230 #2228 | mkl-dfti | mkl-dfti | f32 | case_id=fft.rfft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'f32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_fft_fft_direct-shared | — | #2039 #2228 | direct-shared | tenferro-rs | c64 | case_id=fft.fft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_fft_fft_mkl-dfti | — | #2039 #2228 | mkl-dfti | mkl-dfti | c64 | case_id=fft.fft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_fft_ifft_direct-shared | — | #2039 #2228 | direct-shared | tenferro-rs | c32 | case_id=fft.ifft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'c32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_fft_ifft_mkl-dfti | — | #2039 #2228 | mkl-dfti | mkl-dfti | c32 | case_id=fft.ifft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'c32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_metadata_transpose_view_metadata | — | #2040 #1719 | metadata | tenferro-rs | f64 | case_id=metadata.transpose_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 8192 | 305.2 | 5.3 | 1.0% | ok |
| followup_metadata_transpose_view_julia-base | — | #2040 #1719 | julia-base | julia-base | f64 | case_id=metadata.transpose_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 1864135 | 0.7 | 0.0 | 2.4% | ok |
| followup_metadata_transpose_view_metadata-host-dyn | — | #2040 #1719 | metadata-host-dyn | tenferro-rs | f64 | case_id=metadata.transpose_view, rust_path=metadata-host-dyn, reference_path=julia-base, fixture={'input_shape': [2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 8192 | 386.6 | 5.3 | 1.3% | ok |
| followup_metadata_transpose_view_metadata-host-static | — | #2040 #1719 | metadata-host-static | tenferro-rs | f64 | case_id=metadata.transpose_view, rust_path=metadata-host-static, reference_path=julia-base, fixture={'input_shape': [2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 8192 | 313.2 | 2.9 | 0.9% | ok |
| followup_metadata_slice_view_metadata | — | #2040 #1719 | metadata | tenferro-rs | f64 | case_id=metadata.slice_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 8192 | 424.4 | 4.3 | 0.7% | ok |
| followup_metadata_slice_view_julia-base | — | #2040 #1719 | julia-base | julia-base | f64 | case_id=metadata.slice_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 16256 | 3.8 | 0.4 | 14.6% | NOISY |
| followup_metadata_slice_view_metadata-host-dyn | — | #2040 #1719 | metadata-host-dyn | tenferro-rs | f64 | case_id=metadata.slice_view, rust_path=metadata-host-dyn, reference_path=julia-base, fixture={'input_shape': [4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 8192 | 472.4 | 7.8 | 1.2% | ok |
| followup_metadata_slice_view_metadata-host-static | — | #2040 #1719 | metadata-host-static | tenferro-rs | f64 | case_id=metadata.slice_view, rust_path=metadata-host-static, reference_path=julia-base, fixture={'input_shape': [4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 8192 | 392.3 | 19.4 | 2.8% | ok |
| followup_metadata_reshape_view_metadata | — | #2040 #1719 | metadata | tenferro-rs | f64 | case_id=metadata.reshape_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [1024], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 8192 | 455.0 | 2.7 | 0.6% | ok |
| followup_metadata_reshape_view_julia-base | — | #2040 #1719 | julia-base | julia-base | f64 | case_id=metadata.reshape_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [1024], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 63550 | 9.2 | 2.0 | 13.9% | NOISY |
| followup_metadata_reshape_view_metadata-host-dyn | — | #2040 #1719 | metadata-host-dyn | tenferro-rs | f64 | case_id=metadata.reshape_view, rust_path=metadata-host-dyn, reference_path=julia-base, fixture={'input_shape': [1024], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 8192 | 499.7 | 13.6 | 2.2% | ok |
| followup_metadata_reshape_view_metadata-host-static | — | #2040 #1719 | metadata-host-static | tenferro-rs | f64 | case_id=metadata.reshape_view, rust_path=metadata-host-static, reference_path=julia-base, fixture={'input_shape': [1024], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 8192 | 489.2 | 24.2 | 6.9% | ok |
| lu_batched_f64_factor_n8_b1024 | — | #2142 | tenferro | tenferro-rs | f64 | n=8, batch=1024, op=factor | 4 | 8 | 240314.8 | 2237.3 | 0.9% | ok |
| lu_batched_f64_factor_n8_b1024_host | — | #2142 | host | rust-loop | f64 | n=8, batch=1024, op=factor | 4 | 4 | 492138.8 | 4555.0 | 0.7% | ok |
| lu_batched_f64_solve_n8_b1024 | — | #2142 | tenferro | tenferro-rs | f64 | n=8, batch=1024, op=solve | 4 | 8 | 212383.9 | 1346.2 | 13.3% | NOISY |
| lu_batched_f64_solve_n8_b1024_pytorch | — | #2142 | pytorch | pytorch-cpu | f64 | n=8, batch=1024, op=solve | 4 | 16 | 168359.5 | 745.8 | 0.7% | ok |
| lu_batched_f64_factor_n16_b1024 | — | #2142 | tenferro | tenferro-rs | f64 | n=16, batch=1024, op=factor | 4 | 2 | 676055.5 | 7491.8 | 0.6% | ok |
| lu_batched_f64_factor_n16_b1024_host | — | #2142 | host | rust-loop | f64 | n=16, batch=1024, op=factor | 4 | 2 | 2098638.5 | 12964.5 | 0.4% | ok |
| lu_batched_f64_solve_n16_b1024 | — | #2142 | tenferro | tenferro-rs | f64 | n=16, batch=1024, op=solve | 4 | 8 | 326049.0 | 6819.6 | 59.4% | NOISY |
| lu_batched_f64_solve_n16_b1024_pytorch | — | #2142 | pytorch | pytorch-cpu | f64 | n=16, batch=1024, op=solve | 4 | 4 | 376687.5 | 14979.6 | 12.8% | NOISY |
| small_grad_qr_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=qr, n=4 | 4 | 32 | 57503.2 | 1032.2 | 9.5% | ok |
| small_grad_qr_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=qr, n=4 | 4 | 16 | 174296.2 | 2483.1 | 1.3% | ok |
| small_grad_qr_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=qr, n=16 | 4 | 32 | 74855.1 | 1064.2 | 2.5% | ok |
| small_grad_qr_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=qr, n=16 | 4 | 16 | 186823.4 | 1731.0 | 0.7% | ok |
| small_grad_eigh_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=eigh, n=4 | 4 | 32 | 73524.2 | 37971.6 | 48.1% | NOISY |
| small_grad_eigh_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=eigh, n=4 | 4 | 16 | 137394.1 | 2809.6 | 1.2% | ok |
| small_grad_eigh_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=eigh, n=16 | 4 | 16 | 113930.1 | 1281.8 | 8.0% | ok |
| small_grad_eigh_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=eigh, n=16 | 4 | 16 | 163900.6 | 1557.3 | 1.0% | ok |
| small_grad_lu_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=lu, n=4 | 4 | 64 | 32292.5 | 491.9 | 8.8% | ok |
| small_grad_lu_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=lu, n=4 | 4 | 16 | 194396.4 | 2410.2 | 2.9% | ok |
| small_grad_lu_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=lu, n=16 | 4 | 32 | 43527.1 | 874.4 | 13.2% | NOISY |
| small_grad_lu_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=lu, n=16 | 4 | 16 | 199421.4 | 1572.7 | 0.7% | ok |
| small_grad_svd_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=svd, n=4 | 4 | 16 | 96445.6 | 1202.8 | 12.6% | NOISY |
| small_grad_svd_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=svd, n=4 | 4 | 16 | 182817.2 | 3486.2 | 1.4% | ok |
| small_grad_svd_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=svd, n=16 | 4 | 8 | 168249.9 | 4468.4 | 11.4% | NOISY |
| small_grad_svd_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=svd, n=16 | 4 | 16 | 227626.1 | 1356.9 | 0.8% | ok |
| small_grad_solve_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=solve, n=4 | 4 | 64 | 24654.1 | 840.3 | 12.9% | NOISY |
| small_grad_solve_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=solve, n=4 | 4 | 32 | 115112.3 | 1720.4 | 2.8% | ok |
| small_grad_solve_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=solve, n=16 | 4 | 64 | 35496.3 | 9628.6 | 18.2% | NOISY |
| small_grad_solve_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=solve, n=16 | 4 | 16 | 129958.9 | 2160.9 | 1.5% | ok |
| fft_contiguous_axis_c64_fft-executor_n128 | contiguous_axis | #1765 | fft-executor | tenferro-rs | c64 | n=128, layout_class=contiguous_axis, axis=0 | 4 | 1 | 3433487.0 | 22146.0 | 0.6% | ok |
| fft_contiguous_axis_c64_pytorch_n128 | contiguous_axis | #1765 | pytorch | pytorch-cpu | c64 | n=128, layout_class=contiguous_axis, axis=2 | 4 | 1 | 8090935.0 | 104805.5 | 1.1% | ok |
| fft_strided_axis_c64_fft-executor_n128 | strided_axis | #1765 | fft-executor | tenferro-rs | c64 | n=128, layout_class=strided_axis, axis=2 | 4 | 1 | 10131554.0 | 565889.0 | 7.0% | ok |
| fft_strided_axis_c64_pytorch_n128 | strided_axis | #1765 | pytorch | pytorch-cpu | c64 | n=128, layout_class=strided_axis, axis=0 | 4 | 1 | 8922686.0 | 662912.0 | 12.4% | NOISY |
| degenerate_dot_hadamard_f64_dot-general-shared_n1024 | — | #2111 | dot-general-shared | tenferro-rs | f64 | form=hadamard, n=1024 | 4 | 4 | 296996.5 | 10852.8 | 14.5% | NOISY |
| degenerate_dot_hadamard_f64_pytorch_n1024 | — | #2111 | pytorch | pytorch-cpu | f64 | form=hadamard, n=1024 | 4 | 4 | 292706.2 | 25481.2 | 12.0% | NOISY |
| degenerate_dot_outer_f64_dot-general-shared_n1024 | — | #2111 | dot-general-shared | tenferro-rs | f64 | form=outer, n=1024 | 4 | 4 | 221583.5 | 6559.8 | 3.0% | ok |
| degenerate_dot_outer_f64_pytorch_n1024 | — | #2111 | pytorch | pytorch-cpu | f64 | form=outer, n=1024 | 4 | 4 | 127833.5 | 11785.8 | 15.2% | NOISY |
| degenerate_dot_rank0_f64_dot-general-shared_n1024 | — | #2111 | dot-general-shared | tenferro-rs | f64 | form=rank0, n=1024 | 4 | 1 | 7181659.0 | 162452.5 | 1.4% | ok |
| degenerate_dot_rank0_f64_pytorch_n1024 | — | #2111 | pytorch | pytorch-cpu | f64 | form=rank0, n=1024 | 4 | 8 | 899380.5 | 48119.8 | 3.8% | ok |
| erased_add_f64_session-add_n256 | — | #1766 | session-add | tenferro-rs | f64 | n=256 | 4 | 1024 | 772.6 | 311.3 | 22.5% | NOISY |
| erased_add_f64_pytorch_n256 | — | #1766 | pytorch | pytorch-cpu | f64 | n=256 | 4 | 2048 | 1565.4 | 7.6 | 2.6% | ok |
| erased_add_f64_session-add_n4096 | — | #1766 | session-add | tenferro-rs | f64 | n=4096 | 4 | 256 | 2203.6 | 403.9 | 10.2% | NOISY |
| erased_add_f64_pytorch_n4096 | — | #1766 | pytorch | pytorch-cpu | f64 | n=4096 | 4 | 1024 | 3252.3 | 325.1 | 6.2% | ok |
| erased_add_f64_session-add_n1048576 | — | #1766 | session-add | tenferro-rs | f64 | n=1048576 | 4 | 2 | 236451.5 | 51438.8 | 24.2% | NOISY |
| erased_add_f64_pytorch_n1048576 | — | #1766 | pytorch | pytorch-cpu | f64 | n=1048576 | 4 | 4 | 243939.0 | 30888.1 | 13.8% | NOISY |
| axpby_strided_source_f64_1024x1024_t4 | — | #2220 #2214 | strided-source | tenferro-rs | f64 | n=1024 | 4 | 4 | 1009965.8 | 121945.9 | 10.1% | NOISY |
| axpby_contiguous_source_f64_1024x1024_t4 | — | #2220 #2214 | contiguous-source | tenferro-rs | f64 | n=1024 | 4 | 8 | 356825.5 | 29699.4 | 5.5% | ok |
| axpby_strided_source_f64_1024x1024_host_t4 | — | #2220 #2214 | host | rust-loop | f64 | n=1024 | 4 | 2 | 1641823.5 | 80896.8 | 2.8% | ok |
| erased_construct_f64_col_n8 | — | #2177 | col-major | tenferro-rs | f64 | n=8, layout=col | 4 | 16384 | 98.0 | 1.0 | 29.1% | NOISY |
| erased_construct_f64_row_n8 | — | #2177 | row-major | tenferro-rs | f64 | n=8, layout=row | 4 | 8192 | 221.0 | 2.1 | 13.6% | NOISY |
| erased_construct_f64_col_n4096 | — | #2177 | col-major | tenferro-rs | f64 | n=4096, layout=col | 4 | 8192 | 229.8 | 0.9 | 0.4% | ok |
| erased_construct_f64_row_n4096 | — | #2177 | row-major | tenferro-rs | f64 | n=4096, layout=row | 4 | 128 | 17724.5 | 72.0 | 0.3% | ok |
| erased_construct_f64_col_n65536 | — | #2177 | col-major | tenferro-rs | f64 | n=65536, layout=col | 4 | 1024 | 99.8 | 0.7 | 1.7% | ok |
| erased_construct_f64_row_n65536 | — | #2177 | row-major | tenferro-rs | f64 | n=65536, layout=row | 4 | 8 | 303813.6 | 3161.4 | 0.6% | ok |
| eager_small_leaf_f64_eager-held-session | — | #1704 | eager-held-session | tenferro-rs | f64 | op=leaf | 4 | 4096 | 356.0 | 7.1 | 7.2% | ok |
| eager_small_add_f64_eager-held-session | — | #1667 | eager-held-session | tenferro-rs | f64 | op=add | 4 | 2048 | 773.7 | 7.8 | 16.3% | NOISY |
| eager_small_add_f64_pytorch | — | #1667 | pytorch | pytorch-cpu | f64 | op=add | 4 | 2048 | 1464.4 | 12.6 | 0.7% | ok |
| eager_small_gemm_f64_eager-held-session | — | #1904 | eager-held-session | tenferro-rs | f64 | op=gemm | 4 | 512 | 2363.9 | 40.0 | 19.6% | NOISY |
| eager_small_gemm_f64_pytorch | — | #1904 | pytorch | pytorch-cpu | f64 | op=gemm | 4 | 2048 | 1650.2 | 13.7 | 0.6% | ok |
| trace_metadata_trace-fold_f32_1024x64_k50 | — | #2226 #2238 | trace-fold | tenferro-rs | f32 | rows=1024, cols=64, steps=50 | 4 | 1 | 2349277.0 | 16170.5 | 0.6% | ok |
| trace_metadata_trace-outputs_f32_1024x64_k50 | — | #2226 #2238 | trace-outputs | tenferro-rs | f32 | rows=1024, cols=64, steps=50 | 4 | 1 | 2699885.0 | 42369.5 | 1.1% | ok |
| trace_metadata_eager_f32_1024x64_k50 | — | #2226 #2238 | eager | tenferro-rs | f32 | rows=1024, cols=64, steps=50 | 4 | 1 | 2408148.0 | 17733.0 | 0.4% | ok |
| trace_metadata_pytorch_f32_1024x64_k50 | — | #2226 #2238 | pytorch | pytorch-cpu | f32 | rows=1024, cols=64, steps=50 | 4 | 2 | 1626364.5 | 300422.0 | 52.4% | NOISY |
| trace_metadata_fixed_neg_f32_8 | — | #2226 #2238 | trace-fold | tenferro-rs | f32 | rows=8, cols=1, steps=0 | 4 | 1024 | 1671.7 | 11.3 | 15.5% | NOISY |
| dot_general_l1_f32_mm16_t4 | — | #2764 #2979 #2964 #2922 | dot-general-into | tenferro-rs | f32 | n=16 | 4 | 4096 | 323.0 | 5.0 | 18.6% | NOISY |
| dot_general_l1_f32_mm16_t4_pytorch | — | #2764 #2979 #2964 #2922 | pytorch | pytorch-cpu | f32 | n=16 | 4 | 2048 | 1648.9 | 25.2 | 31.2% | NOISY |
| dot_general_l1_c32_mm16_t4 | — | #2764 #2979 #2964 #2922 | dot-general-into | tenferro-rs | c32 | n=16 | 4 | 2048 | 948.9 | 15.5 | 8.4% | ok |
| dot_general_l1_c32_mm16_t4_pytorch | — | #2764 #2979 #2964 #2922 | pytorch | pytorch-cpu | c32 | n=16 | 4 | 2048 | 1909.1 | 7.4 | 0.5% | ok |


## Timing boundaries

- **activation / eager-composed** — inside: hand-written formula from pre-B1 eager primitives, intermediate and output allocation; outside: backend/runtime construction, input, constant, mask and index construction, eager session entry, correctness_check.
- **activation / eager-single-call** — inside: declared API call, intrinsic output allocation, native completion; outside: fixtures, runtime/backend/session creation, input wrappers/descriptors, graph construction/compilation/preparation, FFT plans/scratch priming, validation/signatures, output retention allocation, input restoration, output destruction.
- **activation / eager-single-call** — inside: one activation call, intermediate and output allocation; outside: backend/runtime construction, input, constant, mask and index construction, eager session entry, correctness_check.
- **activation / pytorch** — inside: API execution, intrinsic output allocation, native completion; outside: fixtures, conversion, JIT compilation, initialization, validation, retention allocation, output destruction.
- **activation / pytorch** — inside: torch gelu, output_allocation; outside: input_construction, torch.set_num_threads, correctness_check.
- **activation / session-single-call** — inside: one activation call, intermediate and output allocation; outside: backend/runtime construction, input, constant, mask and index construction, with_backend_session entry (CpuBackend::new()), correctness_check.
- **axpby_strided_source / contiguous-source** — inside: Engine::axpby_read_into_accum (contiguous owned source, compact owned destination); outside: backend/session construction, input_construction, strided/offset view construction (metadata only), per-sample destination allocation and seed restoration, correctness_check.
- **axpby_strided_source / host** — inside: sequential Rust strided axpby loop into a compact owned destination; outside: backend/session construction, input_construction, strided/offset view construction (metadata only), per-sample destination allocation and seed restoration, correctness_check.
- **axpby_strided_source / strided-source** — inside: Engine::axpby_read_into_accum (strided/offset source view, compact owned destination); outside: backend/session construction, input_construction, strided/offset view construction (metadata only), per-sample destination allocation and seed restoration, correctness_check.
- **binary_einsum_shortcut / dot-general** — inside: declared allocating product API, intrinsic output allocation; outside: inputs and scalar reference, engine and session, subscripts and ConcreteEinsumPlan preparation, explicit initialization and numerical validation, output destruction.
- **binary_einsum_shortcut / prepared** — inside: declared allocating product API, intrinsic output allocation; outside: inputs and scalar reference, engine and session, subscripts and ConcreteEinsumPlan preparation, explicit initialization and numerical validation, output destruction.
- **binary_einsum_shortcut / pytorch** — inside: declared allocating PyTorch product, output_allocation; outside: input_construction, torch.set_num_threads, correctness_check.
- **binary_einsum_shortcut / string** — inside: declared allocating product API, intrinsic output allocation; outside: inputs and scalar reference, engine and session, subscripts and ConcreteEinsumPlan preparation, explicit initialization and numerical validation, output destruction.
- **binary_einsum_shortcut / subscripts** — inside: declared allocating product API, intrinsic output allocation; outside: inputs and scalar reference, engine and session, subscripts and ConcreteEinsumPlan preparation, explicit initialization and numerical validation, output destruction.
- **composed_norm / eager-composed** — inside: eager composition (reduce_sum, scale_real, broadcast_in_dim, sub/add/mul, reduce_sum_squares, rsqrt), intermediate and output allocation; outside: eager_runtime_construction, input/weight/bias/eps construction, eager session entry, correctness_check.
- **composed_norm / eager-single-call** — inside: one EagerSession layer_norm / rms_norm call (composite), intermediate and output allocation; outside: eager_runtime_construction, input/weight/bias/eps construction, eager session entry, correctness_check.
- **composed_norm / pytorch-fused** — inside: torch.nn.functional.layer_norm (fused), output_allocation; outside: input_construction, torch.set_num_threads, correctness_check.
- **composed_norm / pytorch-fused** — inside: torch.nn.functional.rms_norm (fused), output_allocation; outside: input_construction, torch.set_num_threads, correctness_check.
- **cpu_followup_mwe / direct-shared** — inside: declared API call, intrinsic output allocation, native completion; outside: fixtures, runtime/backend/session creation, input wrappers/descriptors, graph construction/compilation/preparation, FFT plans/scratch priming, validation/signatures, output retention allocation, input restoration, output destruction.
- **cpu_followup_mwe / jax** — inside: API execution, intrinsic output allocation, native completion; outside: fixtures, conversion, JIT compilation, initialization, validation, retention allocation, output destruction.
- **cpu_followup_mwe / materialize** — inside: declared API call, intrinsic output allocation, native completion; outside: fixtures, runtime/backend/session creation, input wrappers/descriptors, graph construction/compilation/preparation, FFT plans/scratch priming, validation/signatures, output retention allocation, input restoration, output destruction.
- **cpu_followup_mwe / metadata** — inside: declared API call, intrinsic output allocation, native completion; outside: fixtures, runtime/backend/session creation, input wrappers/descriptors, graph construction/compilation/preparation, FFT plans/scratch priming, validation/signatures, output retention allocation, input restoration, output destruction.
- **cpu_followup_mwe / metadata-host-dyn** — inside: declared API call, intrinsic output allocation, native completion; outside: fixtures, runtime/backend/session creation, input wrappers/descriptors, graph construction/compilation/preparation, FFT plans/scratch priming, validation/signatures, output retention allocation, input restoration, output destruction.
- **cpu_followup_mwe / metadata-host-static** — inside: declared API call, intrinsic output allocation, native completion; outside: fixtures, runtime/backend/session creation, input wrappers/descriptors, graph construction/compilation/preparation, FFT plans/scratch priming, validation/signatures, output retention allocation, input restoration, output destruction.
- **cpu_followup_mwe / pytorch** — inside: API execution, intrinsic output allocation, native completion; outside: fixtures, conversion, JIT compilation, initialization, validation, retention allocation, output destruction.
- **cpu_followup_mwe / strided-rs** — inside: declared API call, intrinsic output allocation, native completion; outside: fixtures, runtime/backend/session creation, input wrappers/descriptors, graph construction/compilation/preparation, FFT plans/scratch priming, validation/signatures, output retention allocation, input restoration, output destruction.
- **cpu_gap_mwe / concrete-shared** — inside: reshape, intrinsic output allocation; outside: fixture construction, runtime/backend construction, session entry, FFT plans and scratch priming, correctness validation, retention vector allocation, output destruction.
- **cpu_gap_mwe / concrete-shared** — inside: triangular, intrinsic output allocation; outside: fixture construction, runtime/backend construction, session entry, FFT plans and scratch priming, correctness validation, retention vector allocation, output destruction.
- **cpu_gap_mwe / eager-shared** — inside: lstsq, intrinsic output allocation; outside: fixture construction, runtime/backend construction, session entry, FFT plans and scratch priming, correctness validation, retention vector allocation, output destruction.
- **cpu_gap_mwe / pytorch** — inside: lstsq, intrinsic output allocation, Python dispatch; outside: input_construction, torch.set_num_threads, correctness_check.
- **cpu_gap_mwe / pytorch** — inside: reshape, intrinsic output allocation, Python dispatch; outside: input_construction, torch.set_num_threads, correctness_check.
- **cpu_gap_mwe / pytorch** — inside: triangular, intrinsic output allocation, Python dispatch; outside: input_construction, torch.set_num_threads, correctness_check.
- **decode_projection / eager-shared** — inside: eager_dot_general, output_allocation; outside: backend_construction, input_construction, correctness_check, eager_session_entry_exit.
- **decode_projection / faer-direct** — inside: faer_matmul_into_preallocated_output; outside: backend_construction, input_construction, correctness_check, output_allocation.
- **decode_projection / host-sgemm** — inside: matrixmultiply_sgemm_into_preallocated_output; outside: backend_construction, input_construction, correctness_check, output_allocation.
- **decode_projection / pytorch** — inside: torch.nn.functional.linear, output_allocation; outside: input_construction, torch.set_num_threads, correctness_check.
- **decode_projection_view_operand / prepared-contiguous** — inside: Session::dot_general_read_cached (prepared cache slot) on the borrowed caller-held session, output_allocation; outside: backend/session construction, input_construction, weight view construction (metadata only), correctness_check.
- **decode_projection_view_operand / prepared-view** — inside: Session::dot_general_read_cached (prepared cache slot) on the borrowed caller-held session, output_allocation; outside: backend/session construction, input_construction, weight view construction (metadata only), correctness_check.
- **decode_projection_view_operand / pytorch** — inside: torch.matmul(x, W.T), output_allocation; outside: input_construction, torch.set_num_threads, correctness_check.
- **degenerate_dot_general / dot-general-shared** — inside: Session::dot_general_read on the borrowed caller-held session, output_allocation; outside: backend/session construction, input_construction, correctness_check.
- **degenerate_dot_general / pytorch** — inside: torch hadamard (degenerate dot), output_allocation; outside: input_construction, torch.set_num_threads, correctness_check.
- **degenerate_dot_general / pytorch** — inside: torch outer (degenerate dot), output_allocation; outside: input_construction, torch.set_num_threads, correctness_check.
- **degenerate_dot_general / pytorch** — inside: torch rank0 (degenerate dot), output_allocation; outside: input_construction, torch.set_num_threads, correctness_check.
- **eager_leaf_import / owned-import** — inside: EagerRuntime::variable_from on a prepared owned payload, the import's own payload handling (the copy #2860 removes); outside: eager runtime construction, fixture and payload construction (before each batch's clock), correctness_check.
- **eager_leaf_import / payload-build** — inside: Tensor::from_vec_col_major on a copied host slice, the payload build the issue compares the import against; outside: fixture construction, correctness_check.
- **eager_leaf_owned / copy-control** — inside: full-buffer f64 clone (copy-volume control), destination_allocation; outside: source construction, correctness_check.
- **eager_leaf_owned / eager-leaf-import** — inside: EagerSession::constant_from / variable_from on an owned compact host tensor, leaf registration; outside: runtime and engine construction, payload Tensor construction before each sample clock, eager session entry (held, outside the clock), correctness_check.
- **eager_leaf_owned / pytorch-zero-copy** — inside: torch.from_numpy (zero-copy host view), no payload copy; outside: input_construction, torch.set_num_threads, correctness_check.
- **eager_small_call / eager-held-session** — inside: EagerSession::add on two held 8-element leaves; outside: backend/runtime construction, eager session entry (held, outside the clock), leaf input construction, correctness_check.
- **eager_small_call / eager-held-session** — inside: EagerSession::constant_from on a prepared 8-element payload; outside: backend/runtime construction, eager session entry (held, outside the clock), leaf input construction, correctness_check.
- **eager_small_call / eager-held-session** — inside: EagerSession::dot_general on two held 4x4 leaves; outside: backend/runtime construction, eager session entry (held, outside the clock), leaf input construction, correctness_check.
- **eager_small_call / pytorch** — inside: torch.add (8 elements), output_allocation; outside: input_construction, torch.set_num_threads, correctness_check.
- **eager_small_call / pytorch** — inside: torch.matmul (4x4), output_allocation; outside: input_construction, torch.set_num_threads, correctness_check.
- **erased_binary_add / pytorch** — inside: torch.add, output_allocation; outside: input_construction, torch.set_num_threads, correctness_check.
- **erased_binary_add / session-add** — inside: erased Tensor::add on the borrowed caller-held session, output_allocation; outside: backend/session construction, input_construction, correctness_check.
- **erased_construct / col-major** — inside: erased Tensor::from_vec_* on a prepared payload Vec; outside: payload clone and restore, shape_check, allocation counting pass (separate).
- **erased_construct / row-major** — inside: erased Tensor::from_vec_* on a prepared payload Vec; outside: payload clone and restore, shape_check, allocation counting pass (separate).
- **fft_axis_c2c / fft-executor** — inside: FftExecutor::fft over axis 0 (contiguous_axis) on the borrowed caller-held session, output_allocation; outside: backend/session construction, input_construction, correctness_check.
- **fft_axis_c2c / fft-executor** — inside: FftExecutor::fft over axis 2 (strided_axis) on the borrowed caller-held session, output_allocation; outside: backend/session construction, input_construction, correctness_check.
- **fft_axis_c2c / pytorch** — inside: torch.fft.fft(dim=0), output_allocation; outside: input_construction, torch.set_num_threads, correctness_check.
- **fft_axis_c2c / pytorch** — inside: torch.fft.fft(dim=2), output_allocation; outside: input_construction, torch.set_num_threads, correctness_check.
- **gemm_l1_plan / dot-general-into** — inside: dot_general_read_into into a reused caller-owned output; outside: engine_construction (CpuEngine::with_threads), input_and_output_construction, session_entry_exit, plan_priming_and_correctness_check.
- **gemm_l1_plan / pytorch** — inside: torch.matmul(out=...) into a reused caller-owned output; outside: input_construction, torch.set_num_threads, correctness_check.
- **gemm_mm256 / dot-general-shared** — inside: dot_general_read, output_allocation; outside: backend_construction (CpuBackend::with_threads(1)), input_construction, session_entry_exit, correctness_check.
- **metadata_clone / julia-base** — inside: PermutedDimsArray metadata descriptor; outside: owner and transposed view creation, alias/layout checks, JIT compilation, output retention allocation and cleanup.
- **metadata_clone / metadata-clone** — inside: clone of prepared borrowed rank-8 transpose-view metadata; outside: owner allocation and values, transpose-view construction, alias and layout validation, output destruction.
- **rank1_dot / dot-general-rank1** — inside: dot_general_read (rank-1, rank-0 tensor output), output_allocation; outside: backend_construction, input_construction, operand_conjugation, session_entry_exit, correctness_check.
- **rank1_dot / portable-loop** — inside: sequential Rust loop over borrowed slices, scalar result; outside: input_construction, correctness_check.
- **rank1_dot / pytorch-vdot** — inside: torch.vdot (BLAS ddot/zdotc), scalar tensor allocation; outside: input_construction, torch.set_num_threads, correctness_check.
- **reduce_mean / eager-composed** — inside: reduce_sum + scale_real, intermediate and output allocation; outside: backend/runtime construction, input, constant, mask and index construction, eager session entry, correctness_check.
- **reduce_mean / eager-single-call** — inside: one reduce_mean call, intermediate and output allocation; outside: backend/runtime construction, input, constant, mask and index construction, eager session entry, correctness_check.
- **reduce_mean / pytorch** — inside: torch.mean, output_allocation; outside: input_construction, torch.set_num_threads, correctness_check.
- **reduce_mean / session-single-call** — inside: one reduce_mean call, intermediate and output allocation; outside: backend/runtime construction, input, constant, mask and index construction, with_backend_session entry (CpuBackend::new()), correctness_check.
- **runtime_node_allocations / chain** — inside: Runtime::run_cached of the prepared sin chain + reduce_sum, per-node dispatch, output_allocation; outside: backend/runtime construction, tracing, compilation, preparation, fixture construction, correctness_check.
- **runtime_node_allocations / single_node** — inside: Runtime::run_cached of one prepared sin node, per-call dispatch, the AD fragment loop's per-node entry, output_allocation; outside: backend/runtime construction, tracing, compilation, preparation, fixture construction, correctness_check.
- **runtime_run_input_list / run** — inside: Runtime::run of the prepared program on the caller-held engine, per-call input list and signature handling, output_allocation; outside: backend/runtime construction, tracing, compilation, preparation, fixture construction, correctness_check.
- **runtime_run_input_list / run_cached** — inside: Runtime::run_cached of the same prepared program, no per-call signature or input-list work, output_allocation; outside: backend/runtime construction, tracing, compilation, preparation, fixture construction, correctness_check.
- **sampled_einsum_at / eager-at** — inside: EagerEinsumOps::einsum_at on 1-thread CpuEngine::serial() (one-shot API, including its internal plan preparation), intrinsic output allocation; outside: fixture construction (X, A, samples), eager runtime and session entry, eager operand registration, prepared SampledEinsumPlan (prepared-plan arm), correctness_check.
- **sampled_einsum_at / prepared-plan** — inside: SampledEinsumPlan::execute_eager on 1-thread CpuEngine::serial(), intrinsic output allocation; outside: fixture construction (X, A, samples), eager runtime and session entry, eager operand registration, prepared SampledEinsumPlan (prepared-plan arm), correctness_check.
- **sampled_einsum_at / pytorch** — inside: torch.index_select on A[:, :, g] plus torch.einsum(lb,lrb->rb), output_allocation; outside: input_construction, torch.set_num_threads, correctness_check.
- **small_batched_matmul / direct-loop** — inside: naive fixed-size loop over the batch into the preallocated output, one thread; outside: backend/session construction, input_construction, correctness_check, output_restore.
- **small_batched_matmul / tenferro** — inside: Engine::dot_general_read_into_accum into the preallocated output on the borrowed caller-held session; outside: backend/session construction, input_construction, correctness_check, output_restore.
- **small_contraction_pool_hop / shared-session-default-pool** — inside: dot_general_read, output_allocation; outside: backend_construction, input_construction, correctness_check.
- **small_grad_trace / pytorch** — inside: torch.linalg.eigh + autograd.grad, output_allocation; outside: input_construction, torch.set_num_threads, correctness_check.
- **small_grad_trace / pytorch** — inside: torch.linalg.lu + autograd.grad, output_allocation; outside: input_construction, torch.set_num_threads, correctness_check.
- **small_grad_trace / pytorch** — inside: torch.linalg.qr + autograd.grad, output_allocation; outside: input_construction, torch.set_num_threads, correctness_check.
- **small_grad_trace / pytorch** — inside: torch.linalg.solve + autograd.grad, output_allocation; outside: input_construction, torch.set_num_threads, correctness_check.
- **small_grad_trace / pytorch** — inside: torch.linalg.svd + autograd.grad, output_allocation; outside: input_construction, torch.set_num_threads, correctness_check.
- **small_grad_trace / trace-prepared** — inside: Runtime::run of the prepared gradient program on the caller-held engine, output_allocation; outside: backend/runtime construction, trace, AD transform and compile, prepare, input_construction, finite-difference correctness check.
- **small_solves / pytorch-solve-batched** — inside: torch.linalg.solve on (batch, k, k), output_allocation; outside: input_construction, torch.set_num_threads, correctness_check.
- **small_solves / pytorch-solve-triangular-batched** — inside: torch.linalg.solve_triangular on (batch, k, k), output_allocation; outside: input_construction, torch.set_num_threads, correctness_check.
- **small_solves / solve-batched** — inside: one batched solve call ([k, k, batch]), output_allocation; outside: backend_construction, input_construction (items pre-sliced), session_entry_exit, correctness_check.
- **small_solves / solve-loop** — inside: batch x rank-2 solve calls, output_allocation per item; outside: backend_construction, input_construction (items pre-sliced), session_entry_exit, correctness_check.
- **small_solves / triangular-solve-loop** — inside: batch x rank-2 solve calls, output_allocation per item; outside: backend_construction, input_construction (items pre-sliced), session_entry_exit, correctness_check.
- **softmax / eager-composed** — inside: max-subtracted composition (reduce_max, broadcast_in_dim, sub, exp, reduce_sum, div/log; select when masked), intermediate and output allocation; outside: backend/runtime construction, input, constant, mask and index construction, eager session entry, correctness_check.
- **softmax / eager-single-call** — inside: one softmax-family call (composite, all-masked guard included), intermediate and output allocation; outside: backend/runtime construction, input, constant, mask and index construction, eager session entry, correctness_check.
- **softmax / pytorch** — inside: torch log_softmax, output_allocation; outside: input_construction, torch.set_num_threads, correctness_check.
- **softmax / pytorch** — inside: torch masked_softmax, output_allocation; outside: input_construction, torch.set_num_threads, correctness_check.
- **softmax / pytorch** — inside: torch softmax, output_allocation; outside: input_construction, torch.set_num_threads, correctness_check.
- **softmax / session-single-call** — inside: one softmax-family call (composite, all-masked guard included), intermediate and output allocation; outside: backend/runtime construction, input, constant, mask and index construction, with_backend_session entry (CpuBackend::new()), correctness_check.
- **softmax_pool / pool4** — inside: axis-0 softmax, output allocation; outside: input and engine construction, session entry, correctness check.
- **softmax_pool / pytorch** — inside: torch softmax, output_allocation; outside: input_construction, torch.set_num_threads, correctness_check.
- **softmax_pool / serial** — inside: axis-0 softmax, output allocation; outside: input and engine construction, session entry, correctness check.
- **take_along_axis / eager-gather-prebuilt** — inside: gather with prebuilt (row, batch) index tuples, intermediate and output allocation; outside: backend/runtime construction, input, constant, mask and index construction, eager session entry, correctness_check.
- **take_along_axis / eager-single-call** — inside: one take_along_axis call (index tuples built inside, then gather), intermediate and output allocation; outside: backend/runtime construction, input, constant, mask and index construction, eager session entry, correctness_check.
- **take_along_axis / pytorch** — inside: torch.take_along_dim, output_allocation; outside: input_construction, torch.set_num_threads, correctness_check.
- **take_along_axis / session-single-call** — inside: one take_along_axis call (index tuples built inside, then gather), intermediate and output allocation; outside: backend/runtime construction, input, constant, mask and index construction, with_backend_session entry (CpuBackend::new()), correctness_check.
- **tanh_chain / compiled-prepared** — inside: Runtime::run on the caller-held engine, fused region execution, output_allocation; outside: backend/runtime construction, trace and compile, prepare, input_construction, eager session entry (eager arm), correctness_check.
- **tanh_chain / eager-shared** — inside: chain of eager tanh ops, intermediate and output allocation; outside: backend/runtime construction, trace and compile, prepare, input_construction, eager session entry (eager arm), correctness_check.
- **thin_complex_gemm / dot-general** — inside: declared allocating product API, intrinsic output allocation; outside: inputs and scalar reference, engine and session, subscripts and ConcreteEinsumPlan preparation, explicit initialization and numerical validation, output destruction.
- **thin_complex_gemm / faer-direct** — inside: declared allocating product API, intrinsic output allocation; outside: inputs and scalar reference, engine and session, subscripts and ConcreteEinsumPlan preparation, explicit initialization and numerical validation, output destruction.
- **thin_complex_gemm / pytorch** — inside: declared allocating PyTorch product, output_allocation; outside: input_construction, torch.set_num_threads, correctness_check.
- **trace_metadata / eager** — inside: triu transpose chain and neg, output allocation; outside: fixture, engine, session, tracing, compilation and preparation, correctness check.
- **trace_metadata / pytorch** — inside: triu and transpose chain, neg, output allocation; outside: input_construction, torch.set_num_threads, correctness_check.
- **trace_metadata / trace-fold** — inside: triu transpose chain and neg, output allocation; outside: fixture, engine, session, tracing, compilation and preparation, correctness check.
- **trace_metadata / trace-outputs** — inside: triu transpose chain and neg, output allocation; outside: fixture, engine, session, tracing, compilation and preparation, correctness check.
- **transposed_block / copy** — inside: Runtime::run of the prepared transpose(b * 1) program, transposed read and materialising copy, output_allocation; outside: fixture construction, engine, runtime, tracing, compilation and preparation, correctness check.
- **transposed_block / view** — inside: Runtime::run of the prepared a - transpose(b) program, transposed borrowed read, output_allocation; outside: fixture construction, engine, runtime, tracing, compilation and preparation, correctness check.
- **umbrella_add / pytorch** — inside: torch.add allocating; no session concept; outside: input_construction, torch.set_num_threads, correctness_check.
- **umbrella_add / pytorch** — inside: torch.add out= caller output; no session concept; outside: input_construction, torch.set_num_threads, correctness_check.
- **umbrella_add / tenferro** — inside: add_read_into with typed reads and caller output; outside: backend/thread-pool initialization and explicit priming, input/output preparation and per-sample restoration, entered held session (except explicitly named entry diagnostics), validation, allocation counter queries, output destruction.
- **umbrella_add / tenferro** — inside: typed allocating add in held session; outside: backend/thread-pool initialization and explicit priming, input/output preparation and per-sample restoration, entered held session (except explicitly named entry diagnostics), validation, allocation counter queries, output destruction.
- **umbrella_axpby / host** — inside: strided alpha*x+beta*y, no staging; outside: backend/thread-pool initialization and explicit priming, input/output preparation and per-sample restoration, entered held session (except explicitly named entry diagnostics), validation, allocation counter queries, output destruction.
- **umbrella_axpby / tenferro** — inside: strided alpha*x+beta*y, no staging; outside: backend/thread-pool initialization and explicit priming, input/output preparation and per-sample restoration, entered held session (except explicitly named entry diagnostics), validation, allocation counter queries, output destruction.
- **umbrella_gemm / pytorch** — inside: torch.matmul allocating; equivalent prepared binary contraction; outside: input_construction, torch.set_num_threads, correctness_check.
- **umbrella_gemm / tenferro** — inside: prepared allocating einsum execution; outside: backend/thread-pool initialization and explicit priming, input/output preparation and per-sample restoration, entered held session (except explicitly named entry diagnostics), validation, allocation counter queries, output destruction.
- **umbrella_lu / host** — inside: independent scalar partial-pivot packed LU, pivots and parity; outside: backend/thread-pool initialization and explicit priming, input/output preparation and per-sample restoration, entered held session (except explicitly named entry diagnostics), validation, allocation counter queries, output destruction.
- **umbrella_lu / pytorch** — inside: torch.linalg.lu_solve only; factorization prepared outside timing; outside: input_construction, torch.set_num_threads, correctness_check.
- **umbrella_lu / tenferro** — inside: public LinalgBackend packed LU, pivots and parity; outside: backend/thread-pool initialization and explicit priming, input/output preparation and per-sample restoration, entered held session (except explicitly named entry diagnostics), validation, allocation counter queries, output destruction.
- **umbrella_lu / tenferro** — inside: public LinalgBackend prepared LU solve only; outside: backend/thread-pool initialization and explicit priming, input/output preparation and per-sample restoration, entered held session (except explicitly named entry diagnostics), validation, allocation counter queries, output destruction.
- **umbrella_matmul / pytorch** — inside: torch.matmul allocating; outside: input_construction, torch.set_num_threads, correctness_check.
- **umbrella_matmul / tenferro** — inside: typed allocating matmul in held session; outside: backend/thread-pool initialization and explicit priming, input/output preparation and per-sample restoration, entered held session (except explicitly named entry diagnostics), validation, allocation counter queries, output destruction.
- **umbrella_neg / pytorch** — inside: torch.neg allocating; outside: input_construction, torch.set_num_threads, correctness_check.
- **umbrella_neg / tenferro** — inside: typed allocating neg; outside: backend/thread-pool initialization and explicit priming, input/output preparation and per-sample restoration, entered held session (except explicitly named entry diagnostics), validation, allocation counter queries, output destruction.

### SKIPPED: followup_fft_irfft_direct-shared (1 threads)
```
oneMKL runtime not found: install oneMKL or set MKLROOT for the reference process; /opt/intel/oneapi/mkl/latest/lib/intel64/libmkl_rt.so: /opt/intel/oneapi/mkl/latest/lib/intel64/libmkl_rt.so: cannot open shared object file: No such file or directory; /usr/lib/x86_64-linux-gnu/libmkl_rt.so: /usr/lib/x86_64-linux-gnu/libmkl_rt.so: cannot open shared object file: No such file or directory
```

### SKIPPED: followup_fft_irfft_mkl-dfti (1 threads)
```
oneMKL runtime not found: install oneMKL or set MKLROOT for the reference process; /opt/intel/oneapi/mkl/latest/lib/intel64/libmkl_rt.so: /opt/intel/oneapi/mkl/latest/lib/intel64/libmkl_rt.so: cannot open shared object file: No such file or directory; /usr/lib/x86_64-linux-gnu/libmkl_rt.so: /usr/lib/x86_64-linux-gnu/libmkl_rt.so: cannot open shared object file: No such file or directory
```

### SKIPPED: followup_fft_rfft_direct-shared (1 threads)
```
oneMKL runtime not found: install oneMKL or set MKLROOT for the reference process; /opt/intel/oneapi/mkl/latest/lib/intel64/libmkl_rt.so: /opt/intel/oneapi/mkl/latest/lib/intel64/libmkl_rt.so: cannot open shared object file: No such file or directory; /usr/lib/x86_64-linux-gnu/libmkl_rt.so: /usr/lib/x86_64-linux-gnu/libmkl_rt.so: cannot open shared object file: No such file or directory
```

### SKIPPED: followup_fft_rfft_mkl-dfti (1 threads)
```
oneMKL runtime not found: install oneMKL or set MKLROOT for the reference process; /opt/intel/oneapi/mkl/latest/lib/intel64/libmkl_rt.so: /opt/intel/oneapi/mkl/latest/lib/intel64/libmkl_rt.so: cannot open shared object file: No such file or directory; /usr/lib/x86_64-linux-gnu/libmkl_rt.so: /usr/lib/x86_64-linux-gnu/libmkl_rt.so: cannot open shared object file: No such file or directory
```

### SKIPPED: followup_fft_fft_direct-shared (1 threads)
```
oneMKL runtime not found: install oneMKL or set MKLROOT for the reference process; /opt/intel/oneapi/mkl/latest/lib/intel64/libmkl_rt.so: /opt/intel/oneapi/mkl/latest/lib/intel64/libmkl_rt.so: cannot open shared object file: No such file or directory; /usr/lib/x86_64-linux-gnu/libmkl_rt.so: /usr/lib/x86_64-linux-gnu/libmkl_rt.so: cannot open shared object file: No such file or directory
```

### SKIPPED: followup_fft_fft_mkl-dfti (1 threads)
```
oneMKL runtime not found: install oneMKL or set MKLROOT for the reference process; /opt/intel/oneapi/mkl/latest/lib/intel64/libmkl_rt.so: /opt/intel/oneapi/mkl/latest/lib/intel64/libmkl_rt.so: cannot open shared object file: No such file or directory; /usr/lib/x86_64-linux-gnu/libmkl_rt.so: /usr/lib/x86_64-linux-gnu/libmkl_rt.so: cannot open shared object file: No such file or directory
```

### SKIPPED: followup_fft_ifft_direct-shared (1 threads)
```
oneMKL runtime not found: install oneMKL or set MKLROOT for the reference process; /opt/intel/oneapi/mkl/latest/lib/intel64/libmkl_rt.so: /opt/intel/oneapi/mkl/latest/lib/intel64/libmkl_rt.so: cannot open shared object file: No such file or directory; /usr/lib/x86_64-linux-gnu/libmkl_rt.so: /usr/lib/x86_64-linux-gnu/libmkl_rt.so: cannot open shared object file: No such file or directory
```

### SKIPPED: followup_fft_ifft_mkl-dfti (1 threads)
```
oneMKL runtime not found: install oneMKL or set MKLROOT for the reference process; /opt/intel/oneapi/mkl/latest/lib/intel64/libmkl_rt.so: /opt/intel/oneapi/mkl/latest/lib/intel64/libmkl_rt.so: cannot open shared object file: No such file or directory; /usr/lib/x86_64-linux-gnu/libmkl_rt.so: /usr/lib/x86_64-linux-gnu/libmkl_rt.so: cannot open shared object file: No such file or directory
```

### SKIPPED: followup_fft_irfft_direct-shared (4 threads)
```
oneMKL runtime not found: install oneMKL or set MKLROOT for the reference process; /opt/intel/oneapi/mkl/latest/lib/intel64/libmkl_rt.so: /opt/intel/oneapi/mkl/latest/lib/intel64/libmkl_rt.so: cannot open shared object file: No such file or directory; /usr/lib/x86_64-linux-gnu/libmkl_rt.so: /usr/lib/x86_64-linux-gnu/libmkl_rt.so: cannot open shared object file: No such file or directory
```

### SKIPPED: followup_fft_irfft_mkl-dfti (4 threads)
```
oneMKL runtime not found: install oneMKL or set MKLROOT for the reference process; /opt/intel/oneapi/mkl/latest/lib/intel64/libmkl_rt.so: /opt/intel/oneapi/mkl/latest/lib/intel64/libmkl_rt.so: cannot open shared object file: No such file or directory; /usr/lib/x86_64-linux-gnu/libmkl_rt.so: /usr/lib/x86_64-linux-gnu/libmkl_rt.so: cannot open shared object file: No such file or directory
```

### SKIPPED: followup_fft_rfft_direct-shared (4 threads)
```
oneMKL runtime not found: install oneMKL or set MKLROOT for the reference process; /opt/intel/oneapi/mkl/latest/lib/intel64/libmkl_rt.so: /opt/intel/oneapi/mkl/latest/lib/intel64/libmkl_rt.so: cannot open shared object file: No such file or directory; /usr/lib/x86_64-linux-gnu/libmkl_rt.so: /usr/lib/x86_64-linux-gnu/libmkl_rt.so: cannot open shared object file: No such file or directory
```

### SKIPPED: followup_fft_rfft_mkl-dfti (4 threads)
```
oneMKL runtime not found: install oneMKL or set MKLROOT for the reference process; /opt/intel/oneapi/mkl/latest/lib/intel64/libmkl_rt.so: /opt/intel/oneapi/mkl/latest/lib/intel64/libmkl_rt.so: cannot open shared object file: No such file or directory; /usr/lib/x86_64-linux-gnu/libmkl_rt.so: /usr/lib/x86_64-linux-gnu/libmkl_rt.so: cannot open shared object file: No such file or directory
```

### SKIPPED: followup_fft_fft_direct-shared (4 threads)
```
oneMKL runtime not found: install oneMKL or set MKLROOT for the reference process; /opt/intel/oneapi/mkl/latest/lib/intel64/libmkl_rt.so: /opt/intel/oneapi/mkl/latest/lib/intel64/libmkl_rt.so: cannot open shared object file: No such file or directory; /usr/lib/x86_64-linux-gnu/libmkl_rt.so: /usr/lib/x86_64-linux-gnu/libmkl_rt.so: cannot open shared object file: No such file or directory
```

### SKIPPED: followup_fft_fft_mkl-dfti (4 threads)
```
oneMKL runtime not found: install oneMKL or set MKLROOT for the reference process; /opt/intel/oneapi/mkl/latest/lib/intel64/libmkl_rt.so: /opt/intel/oneapi/mkl/latest/lib/intel64/libmkl_rt.so: cannot open shared object file: No such file or directory; /usr/lib/x86_64-linux-gnu/libmkl_rt.so: /usr/lib/x86_64-linux-gnu/libmkl_rt.so: cannot open shared object file: No such file or directory
```

### SKIPPED: followup_fft_ifft_direct-shared (4 threads)
```
oneMKL runtime not found: install oneMKL or set MKLROOT for the reference process; /opt/intel/oneapi/mkl/latest/lib/intel64/libmkl_rt.so: /opt/intel/oneapi/mkl/latest/lib/intel64/libmkl_rt.so: cannot open shared object file: No such file or directory; /usr/lib/x86_64-linux-gnu/libmkl_rt.so: /usr/lib/x86_64-linux-gnu/libmkl_rt.so: cannot open shared object file: No such file or directory
```

### SKIPPED: followup_fft_ifft_mkl-dfti (4 threads)
```
oneMKL runtime not found: install oneMKL or set MKLROOT for the reference process; /opt/intel/oneapi/mkl/latest/lib/intel64/libmkl_rt.so: /opt/intel/oneapi/mkl/latest/lib/intel64/libmkl_rt.so: cannot open shared object file: No such file or directory; /usr/lib/x86_64-linux-gnu/libmkl_rt.so: /usr/lib/x86_64-linux-gnu/libmkl_rt.so: cannot open shared object file: No such file or directory
```
