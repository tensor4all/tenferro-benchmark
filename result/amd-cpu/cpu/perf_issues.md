# CPU Performance-Issue Workloads

- Suite: `cpu/perf_issues`
- Raw run: `data/results/amd-cpu/cpu/perf_issues/20261227_193418`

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

Full metadata: `data/results/amd-cpu/cpu/perf_issues/20261227_193418/run_t1.yaml`

```yaml
timestamp: '2026-12-27T19:34:18Z'
tenferro_rs:
  path: /workspaces/tenferro-benchmark/extern/tenferro-rs
  commit: 4a9a7fdca885c1717fdf5a7c7c6246920e796dcd
  dirty: false
  features:
  - native
  resolved_path: /workspaces/tenferro-benchmark/extern/tenferro-rs
environment:
  container: devcontainer
  hostname: 0113e9824f5d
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
    BENCHMARK_COMMIT: b209ae155cfd415b2b0c69c17f67ece24b51fc35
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

Full metadata: `data/results/amd-cpu/cpu/perf_issues/20261227_193418/run_t4.yaml`

```yaml
timestamp: '2026-12-27T19:42:37Z'
tenferro_rs:
  path: /workspaces/tenferro-benchmark/extern/tenferro-rs
  commit: 4a9a7fdca885c1717fdf5a7c7c6246920e796dcd
  dirty: false
  features:
  - native
  resolved_path: /workspaces/tenferro-benchmark/extern/tenferro-rs
environment:
  container: devcontainer
  hostname: 0113e9824f5d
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
    BENCHMARK_COMMIT: b209ae155cfd415b2b0c69c17f67ece24b51fc35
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
- Expected 880, selected 880, executed 864, unsupported 0, failed 0, skipped 16, missing 0, noisy 108.
- Complete: **NO** — only executed cases count as covered; unsupported, skipped, failed, missing and unselected cases never do.

| expected | selected | executed | unsupported | failed | skipped | missing | noisy |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 880 | 880 | 864 | 0 | 0 | 16 | 0 | 108 |

- Skipped: `followup_fft_irfft_direct-shared@t1`, `followup_fft_irfft_mkl-dfti@t1`, `followup_fft_rfft_direct-shared@t1`, `followup_fft_rfft_mkl-dfti@t1`, `followup_fft_fft_direct-shared@t1`, `followup_fft_fft_mkl-dfti@t1`, `followup_fft_ifft_direct-shared@t1`, `followup_fft_ifft_mkl-dfti@t1`, `followup_fft_irfft_direct-shared@t4`, `followup_fft_irfft_mkl-dfti@t4`, `followup_fft_rfft_direct-shared@t4`, `followup_fft_rfft_mkl-dfti@t4`, `followup_fft_fft_direct-shared@t4`, `followup_fft_fft_mkl-dfti@t4`, `followup_fft_ifft_direct-shared@t4`, `followup_fft_ifft_mkl-dfti@t4`
- Noisy: `conj_dot_f64_dot-general-rank1_len1000000@t1`, `conj_dot_f64_pytorch-vdot_len1000000@t1`, `conj_dot_c64_pytorch-vdot_len100@t1`, `log_softmax_f32_pytorch_len64_b8@t1`, `metadata_transpose_view_f64_rank8_t1@t1`, `metadata_transpose_view_f64_rank8_t1_julia-base@t1`, `followup_metadata_slice_view_julia-base@t1`, `followup_metadata_reshape_view_julia-base@t1`, `analytic_neg_f64_sweep_8MiB_t1@t1`, `small_grad_lu_f64_trace-prepared_n16@t1`, `degenerate_dot_hadamard_f64_dot-general-shared_n1024@t1`, `degenerate_dot_rank0_f64_pytorch_n1024@t1`, `axpby_strided_source_f64_1024x1024_t1@t1`, `erased_construct_f64_col_n8@t1`, `erased_construct_f64_row_n8@t1`, `eager_leaf_owned_f64_variable_from_2048x2048_t1@t1`, `small_batched_matmul_c64_1x1_b32769_overwrite@t1`, `small_batched_matmul_f64_1x1_b32769_overwrite@t1`, `small_batched_matmul_f64_3x3_b32769_accumulate_direct-loop@t1`, `two_operand_einsum_f64_2x2_string@t4`, `two_operand_einsum_f64_2x2_subscripts@t4`, `two_operand_einsum_f64_2x2_prepared@t4`, `two_operand_einsum_f64_2x2_dot-general@t4`, `two_operand_einsum_f64_16x16_subscripts@t4`, `two_operand_einsum_f64_16x16_prepared@t4`, `two_operand_einsum_f64_16x16_dot-general@t4`, `two_operand_einsum_c64_2x2_string@t4`, `two_operand_einsum_c64_2x2_subscripts@t4`, `two_operand_einsum_c64_2x2_prepared@t4`, `two_operand_einsum_c64_2x2_dot-general@t4`, `two_operand_einsum_c64_16x16_string@t4`, `two_operand_einsum_c64_16x16_subscripts@t4`, `two_operand_einsum_c64_16x16_prepared@t4`, `two_operand_einsum_c64_16x16_dot-general@t4`, `two_operand_einsum_f64_abc_cef_abef_string@t4`, `two_operand_einsum_f64_abc_cef_abef_subscripts@t4`, `two_operand_einsum_f64_abc_cef_abef_prepared@t4`, `thin_c64_gemm_8x141_141x282_t4@t4`, `decode_proj_f32_pytorch_in1024_out1024_len512@t4`, `decode_proj_f32_faer-direct_in1024_out4096_len8@t4` (+68 more)

Numerical checks: **864/880 recorded rows passed** (case × thread count).

## Steady-state operation rows

Each batch is one wall-clock interval over many operations; every output is retained until the clock stops. Median and inclusive IQR are per operation, in nanoseconds; CoV is sample standard deviation / mean (NOISY means CoV > 10%, a descriptive label only). Setup (inputs, backends, runtimes, session entry, tracing/compilation, preparation) is outside timing; Planning intrinsic to a one-shot public API stays inside that call and is named in its timer note; faer-direct and host-sgemm write into a preallocated output, the tenferro and PyTorch arms allocate their output. The thin_complex_gemm faer-direct arm instead allocates its output inside timing to match its product references. `reference_for` in the case file names the case each reference arm is compared with. GPU batches end with one device synchronize (a per-call synchronize where the transfer is the operation); the Threads column is the host thread setting.

### Compute- and bandwidth-bound operations

| Case ID | Layout class | Issues | Arm | Backend | Dtype | Workload | Threads | Ops/batch | Median ns/op | IQR ns | CoV | Status |
|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|---|
| eager_leaf_import_f32_variable_from_1024x1024 | — | #2771 | owned-import | tenferro-rs | f32 | rows=1024, cols=1024, op=variable_from | 1 | 128 | 711.9 | 52.2 | 8.7% | ok |
| eager_leaf_import_f32_variable_from_1024x1024_payload-build | — | #2771 | payload-build | tenferro-rs | f32 | rows=1024, cols=1024, op=variable_from | 1 | 4 | 1664303.0 | 49295.0 | 2.4% | ok |
| eager_leaf_owned_f64_constant_from_2048x2048_t1 | — | #2771 #2860 | eager-leaf-import | tenferro-rs | f64 | op=constant_from, shape=[2048, 2048] | 1 | 16 | 1137.1 | 115.8 | 6.6% | ok |
| eager_leaf_owned_f64_constant_from_2048x2048_pytorch_t1 | — | #2771 #2860 | pytorch-zero-copy | pytorch-cpu | f64 | op=constant_from, shape=[2048, 2048] | 1 | 4096 | 631.7 | 15.2 | 1.8% | ok |
| eager_leaf_owned_f64_constant_from_2048x2048_copy_control_t1 | — | #2771 #2860 | copy-control | rust-loop | f64 | op=constant_from, shape=[2048, 2048] | 1 | 1 | 16871051.0 | 144475.5 | 0.7% | ok |
| eager_leaf_owned_f64_variable_from_2048x2048_t1 | — | #2771 #2860 | eager-leaf-import | tenferro-rs | f64 | op=variable_from, shape=[2048, 2048] | 1 | 16 | 1311.2 | 221.0 | 12.0% | NOISY |
| eager_leaf_owned_f64_variable_from_2048x2048_pytorch_t1 | — | #2771 #2860 | pytorch-zero-copy | pytorch-cpu | f64 | op=variable_from, shape=[2048, 2048] | 1 | 4096 | 629.7 | 19.5 | 2.1% | ok |
| eager_leaf_owned_f64_variable_from_2048x2048_copy_control_t1 | — | #2771 #2860 | copy-control | rust-loop | f64 | op=variable_from, shape=[2048, 2048] | 1 | 1 | 16871582.0 | 188186.5 | 0.8% | ok |
| softmax_f64_pool_serial_1024x4096 | — | #2273 #2274 #2276 | serial | tenferro-rs | f64 | rows=1024, cols=4096, axis=0 | 1 | 1 | 17569864.0 | 79979.0 | 0.4% | ok |
| softmax_f64_pool_pytorch_t1_1024x4096 | — | #2273 #2274 #2276 | pytorch | pytorch-cpu | f64 | rows=1024, cols=4096, axis=0 | 1 | 1 | 11286956.0 | 66279.5 | 0.4% | ok |
| small_batched_matmul_c64_2x2_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=2, batch=32769, mode=overwrite | 1 | 16 | 134703.1 | 2081.1 | 7.1% | ok |
| small_batched_matmul_c64_2x2_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=2, batch=32769, mode=overwrite | 1 | 16 | 168123.8 | 1330.9 | 0.6% | ok |
| small_batched_matmul_c64_2x2_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=2, batch=32769, mode=accumulate | 1 | 16 | 161144.5 | 1354.1 | 0.6% | ok |
| small_batched_matmul_c64_2x2_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=2, batch=32769, mode=accumulate | 1 | 16 | 206278.2 | 701.0 | 0.3% | ok |
| small_batched_matmul_c64_3x3_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=3, batch=4096, mode=overwrite | 1 | 32 | 114565.8 | 703.3 | 0.5% | ok |
| small_batched_matmul_c64_3x3_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=3, batch=4096, mode=overwrite | 1 | 32 | 67281.1 | 875.2 | 3.4% | ok |
| small_batched_matmul_c64_3x3_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=3, batch=4096, mode=accumulate | 1 | 32 | 122849.1 | 561.2 | 0.5% | ok |
| small_batched_matmul_c64_3x3_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=3, batch=4096, mode=accumulate | 1 | 32 | 79087.2 | 1602.2 | 1.4% | ok |
| small_batched_matmul_c64_3x3_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=3, batch=32769, mode=overwrite | 1 | 4 | 966692.5 | 5413.9 | 0.6% | ok |
| small_batched_matmul_c64_3x3_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=3, batch=32769, mode=overwrite | 1 | 4 | 549672.8 | 7555.4 | 1.1% | ok |
| small_batched_matmul_c64_3x3_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=3, batch=32769, mode=accumulate | 1 | 4 | 960999.5 | 3734.4 | 0.5% | ok |
| small_batched_matmul_c64_3x3_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=3, batch=32769, mode=accumulate | 1 | 4 | 643315.5 | 9358.8 | 1.2% | ok |
| small_batched_matmul_c64_4x4_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=4, batch=4096, mode=overwrite | 1 | 8 | 297915.9 | 1547.8 | 1.1% | ok |
| small_batched_matmul_c64_4x4_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=4, batch=4096, mode=overwrite | 1 | 16 | 180905.1 | 892.0 | 0.4% | ok |
| small_batched_matmul_c64_4x4_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=4, batch=4096, mode=accumulate | 1 | 8 | 289378.6 | 1778.3 | 0.8% | ok |
| small_batched_matmul_c64_4x4_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=4, batch=4096, mode=accumulate | 1 | 16 | 208603.8 | 1596.1 | 0.8% | ok |
| small_batched_matmul_c64_4x4_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=4, batch=32769, mode=overwrite | 1 | 1 | 2304789.0 | 13275.0 | 0.5% | ok |
| small_batched_matmul_c64_4x4_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=4, batch=32769, mode=overwrite | 1 | 2 | 1480984.0 | 11972.5 | 0.7% | ok |
| small_batched_matmul_c64_4x4_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=4, batch=32769, mode=accumulate | 1 | 1 | 2244207.0 | 11777.5 | 0.7% | ok |
| small_batched_matmul_c64_4x4_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=4, batch=32769, mode=accumulate | 1 | 2 | 1659643.5 | 12974.0 | 1.8% | ok |
| small_batched_matmul_c64_5x5_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=5, batch=4096, mode=overwrite | 1 | 4 | 556142.5 | 2358.1 | 0.7% | ok |
| small_batched_matmul_c64_5x5_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=5, batch=4096, mode=overwrite | 1 | 8 | 418341.0 | 1873.5 | 0.7% | ok |
| small_batched_matmul_c64_5x5_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=5, batch=4096, mode=accumulate | 1 | 4 | 549166.8 | 3360.1 | 0.7% | ok |
| small_batched_matmul_c64_5x5_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=5, batch=4096, mode=accumulate | 1 | 8 | 447159.9 | 3165.9 | 0.5% | ok |
| small_batched_matmul_c64_5x5_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=5, batch=32769, mode=overwrite | 1 | 1 | 4444431.0 | 31559.0 | 0.7% | ok |
| small_batched_matmul_c64_5x5_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=5, batch=32769, mode=overwrite | 1 | 1 | 3365403.0 | 27492.0 | 1.1% | ok |
| small_batched_matmul_c64_5x5_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=5, batch=32769, mode=accumulate | 1 | 1 | 4388907.0 | 20623.5 | 0.3% | ok |
| small_batched_matmul_c64_5x5_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=5, batch=32769, mode=accumulate | 1 | 1 | 3592227.0 | 14156.5 | 0.4% | ok |
| small_batched_matmul_c64_8x8_b256_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=8, batch=256, mode=overwrite | 1 | 32 | 64456.2 | 536.2 | 0.7% | ok |
| small_batched_matmul_c64_8x8_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=8, batch=256, mode=overwrite | 1 | 32 | 87761.0 | 803.2 | 1.0% | ok |
| small_batched_matmul_c64_8x8_b256_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=8, batch=256, mode=accumulate | 1 | 32 | 64445.5 | 811.8 | 0.8% | ok |
| small_batched_matmul_c64_8x8_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=8, batch=256, mode=accumulate | 1 | 32 | 93967.9 | 577.0 | 0.4% | ok |
| small_batched_matmul_c64_8x8_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=8, batch=4096, mode=overwrite | 1 | 2 | 1014913.0 | 2597.2 | 0.2% | ok |
| small_batched_matmul_c64_8x8_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=8, batch=4096, mode=overwrite | 1 | 2 | 1412972.5 | 4268.0 | 0.4% | ok |
| small_batched_matmul_c64_8x8_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=8, batch=4096, mode=accumulate | 1 | 2 | 996664.0 | 5665.5 | 0.7% | ok |
| small_batched_matmul_c64_8x8_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=8, batch=4096, mode=accumulate | 1 | 2 | 1507762.5 | 4886.8 | 1.2% | ok |
| small_batched_matmul_c64_8x8_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=8, batch=32769, mode=overwrite | 1 | 1 | 8485276.0 | 30151.0 | 0.4% | ok |
| small_batched_matmul_c64_8x8_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=8, batch=32769, mode=overwrite | 1 | 1 | 11914334.0 | 53394.5 | 0.4% | ok |
| small_batched_matmul_c64_8x8_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=8, batch=32769, mode=accumulate | 1 | 1 | 8169366.0 | 39673.5 | 0.9% | ok |
| small_batched_matmul_c64_8x8_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=8, batch=32769, mode=accumulate | 1 | 1 | 12752490.0 | 35826.5 | 0.4% | ok |
| small_batched_matmul_f64_2x2_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=2, batch=32769, mode=overwrite | 1 | 64 | 51452.7 | 556.3 | 1.1% | ok |
| small_batched_matmul_f64_2x2_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=2, batch=32769, mode=overwrite | 1 | 64 | 58513.9 | 404.6 | 0.5% | ok |
| small_batched_matmul_f64_2x2_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=2, batch=32769, mode=accumulate | 1 | 32 | 61848.4 | 643.2 | 0.8% | ok |
| small_batched_matmul_f64_2x2_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=2, batch=32769, mode=accumulate | 1 | 32 | 75098.1 | 636.5 | 1.0% | ok |
| small_batched_matmul_f64_3x3_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=3, batch=4096, mode=overwrite | 1 | 128 | 21314.4 | 214.2 | 0.7% | ok |
| small_batched_matmul_f64_3x3_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=3, batch=4096, mode=overwrite | 1 | 128 | 19827.5 | 104.8 | 0.7% | ok |
| small_batched_matmul_f64_3x3_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=3, batch=4096, mode=accumulate | 1 | 128 | 25715.9 | 203.6 | 1.1% | ok |
| small_batched_matmul_f64_3x3_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=3, batch=4096, mode=accumulate | 1 | 128 | 24783.7 | 160.3 | 0.6% | ok |
| small_batched_matmul_f64_3x3_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=3, batch=32769, mode=overwrite | 1 | 16 | 160289.6 | 950.8 | 0.5% | ok |
| small_batched_matmul_f64_3x3_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=3, batch=32769, mode=overwrite | 1 | 16 | 157903.1 | 1587.7 | 0.8% | ok |
| small_batched_matmul_f64_3x3_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=3, batch=32769, mode=accumulate | 1 | 16 | 197433.3 | 1029.7 | 0.6% | ok |
| small_batched_matmul_f64_3x3_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=3, batch=32769, mode=accumulate | 1 | 16 | 197815.3 | 23492.6 | 13.4% | NOISY |
| small_batched_matmul_f64_4x4_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=4, batch=4096, mode=overwrite | 1 | 32 | 93649.7 | 542.0 | 0.4% | ok |
| small_batched_matmul_f64_4x4_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=4, batch=4096, mode=overwrite | 1 | 64 | 47740.9 | 308.5 | 0.7% | ok |
| small_batched_matmul_f64_4x4_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=4, batch=4096, mode=accumulate | 1 | 32 | 115936.6 | 820.3 | 0.8% | ok |
| small_batched_matmul_f64_4x4_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=4, batch=4096, mode=accumulate | 1 | 64 | 57177.5 | 548.7 | 0.7% | ok |
| small_batched_matmul_f64_4x4_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=4, batch=32769, mode=overwrite | 1 | 4 | 765174.8 | 4429.5 | 0.4% | ok |
| small_batched_matmul_f64_4x4_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=4, batch=32769, mode=overwrite | 1 | 8 | 373523.0 | 2099.6 | 0.5% | ok |
| small_batched_matmul_f64_4x4_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=4, batch=32769, mode=accumulate | 1 | 4 | 841958.5 | 8448.2 | 0.8% | ok |
| small_batched_matmul_f64_4x4_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=4, batch=32769, mode=accumulate | 1 | 8 | 455285.8 | 4752.7 | 0.7% | ok |
| small_batched_matmul_f64_5x5_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=5, batch=4096, mode=overwrite | 1 | 16 | 130174.5 | 875.8 | 0.6% | ok |
| small_batched_matmul_f64_5x5_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=5, batch=4096, mode=overwrite | 1 | 32 | 89068.9 | 710.1 | 0.5% | ok |
| small_batched_matmul_f64_5x5_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=5, batch=4096, mode=accumulate | 1 | 16 | 159273.9 | 1549.4 | 1.2% | ok |
| small_batched_matmul_f64_5x5_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=5, batch=4096, mode=accumulate | 1 | 32 | 104232.3 | 524.1 | 0.6% | ok |
| small_batched_matmul_f64_5x5_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=5, batch=32769, mode=overwrite | 1 | 2 | 1093243.0 | 12601.5 | 0.8% | ok |
| small_batched_matmul_f64_5x5_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=5, batch=32769, mode=overwrite | 1 | 4 | 730602.8 | 4252.9 | 0.7% | ok |
| small_batched_matmul_f64_5x5_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=5, batch=32769, mode=accumulate | 1 | 2 | 1274416.5 | 11927.2 | 0.6% | ok |
| small_batched_matmul_f64_5x5_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=5, batch=32769, mode=accumulate | 1 | 4 | 839512.0 | 8577.2 | 0.8% | ok |
| small_batched_matmul_f64_8x8_b256_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=8, batch=256, mode=overwrite | 1 | 128 | 20299.4 | 194.7 | 0.7% | ok |
| small_batched_matmul_f64_8x8_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=8, batch=256, mode=overwrite | 1 | 128 | 24421.4 | 72.2 | 0.8% | ok |
| small_batched_matmul_f64_8x8_b256_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=8, batch=256, mode=accumulate | 1 | 128 | 20818.1 | 67.7 | 0.6% | ok |
| small_batched_matmul_f64_8x8_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=8, batch=256, mode=accumulate | 1 | 128 | 27154.9 | 242.0 | 0.6% | ok |
| small_batched_matmul_f64_8x8_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=8, batch=4096, mode=overwrite | 1 | 8 | 325141.6 | 2456.6 | 0.8% | ok |
| small_batched_matmul_f64_8x8_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=8, batch=4096, mode=overwrite | 1 | 8 | 393098.6 | 2144.6 | 0.7% | ok |
| small_batched_matmul_f64_8x8_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=8, batch=4096, mode=accumulate | 1 | 8 | 327096.5 | 2932.9 | 0.7% | ok |
| small_batched_matmul_f64_8x8_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=8, batch=4096, mode=accumulate | 1 | 8 | 444374.5 | 1103.4 | 0.3% | ok |
| small_batched_matmul_f64_8x8_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=8, batch=32769, mode=overwrite | 1 | 1 | 2946439.0 | 14922.5 | 0.4% | ok |
| small_batched_matmul_f64_8x8_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=8, batch=32769, mode=overwrite | 1 | 1 | 3215341.0 | 21299.5 | 0.7% | ok |
| small_batched_matmul_f64_8x8_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=8, batch=32769, mode=accumulate | 1 | 1 | 2770990.0 | 28629.0 | 1.1% | ok |
| small_batched_matmul_f64_8x8_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=8, batch=32769, mode=accumulate | 1 | 1 | 3608095.0 | 26459.0 | 0.9% | ok |
| transposed_block_view_c64_2x2_b4096 | — | #2752 | view | tenferro-rs | c64 | n=2, batch=4096 | 1 | 32 | 22886.9 | 839.8 | 6.3% | ok |
| transposed_block_copy_c64_2x2_b4096 | — | #2752 | copy | tenferro-rs | c64 | n=2, batch=4096 | 1 | 32 | 32972.6 | 969.8 | 2.5% | ok |
| transposed_block_view_c64_4x4_b4096 | — | #2752 | view | tenferro-rs | c64 | n=4, batch=4096 | 1 | 8 | 86173.5 | 4772.6 | 6.6% | ok |
| transposed_block_copy_c64_4x4_b4096 | — | #2752 | copy | tenferro-rs | c64 | n=4, batch=4096 | 1 | 8 | 106154.6 | 3458.4 | 5.2% | ok |
| transposed_block_view_f64_2x2_b4096 | — | #2752 | view | tenferro-rs | f64 | n=2, batch=4096 | 1 | 64 | 15490.4 | 112.7 | 1.3% | ok |
| transposed_block_copy_f64_2x2_b4096 | — | #2752 | copy | tenferro-rs | f64 | n=2, batch=4096 | 1 | 64 | 19388.4 | 545.5 | 1.6% | ok |
| transposed_block_view_f64_4x4_b4096 | — | #2752 | view | tenferro-rs | f64 | n=4, batch=4096 | 1 | 16 | 68850.6 | 1047.9 | 4.9% | ok |
| transposed_block_copy_f64_4x4_b4096 | — | #2752 | copy | tenferro-rs | f64 | n=4, batch=4096 | 1 | 16 | 60925.8 | 2964.0 | 4.5% | ok |
| gemm_f32_mm256_t1 | — | #2764 #2979 #2964 #2922 | dot-general-into | tenferro-rs | f32 | n=256 | 1 | 8 | 347345.6 | 1693.8 | 0.5% | ok |
| gemm_f32_mm256_t1_pytorch | — | #2764 #2979 #2964 #2922 | pytorch | pytorch-cpu | f32 | n=256 | 1 | 8 | 362932.2 | 3008.1 | 0.8% | ok |
| gemm_c32_mm256_t1 | — | #2764 #2979 #2964 #2922 | dot-general-into | tenferro-rs | c32 | n=256 | 1 | 2 | 1394156.5 | 2652.8 | 0.4% | ok |
| gemm_c32_mm256_t1_pytorch | — | #2764 #2979 #2964 #2922 | pytorch | pytorch-cpu | c32 | n=256 | 1 | 2 | 1383446.5 | 8929.5 | 1.9% | ok |
| eager_sampled_einsum_at_f64_l24_r16_g32_b2048 | — | #637 | eager-at | tenferro-rs | f64 | l=24, r=16, g=32, b=2048 | 1 | 2 | 1450962.5 | 22722.8 | 2.0% | ok |
| eager_sampled_einsum_at_prepared_f64_l24_r16_g32_b2048 | — | #637 | prepared-plan | tenferro-rs | f64 | l=24, r=16, g=32, b=2048 | 1 | 2 | 1297771.0 | 9726.0 | 0.6% | ok |
| eager_sampled_einsum_at_f64_l24_r16_g32_b2048_pytorch | — | #637 | pytorch | pytorch-cpu | f64 | l=24, r=16, g=32, b=2048 | 1 | 1 | 8977364.0 | 33422.0 | 0.3% | ok |
| eager_leaf_owned_f64_constant_from_2048x2048_t4 | — | #2771 #2860 | eager-leaf-import | tenferro-rs | f64 | op=constant_from, shape=[2048, 2048] | 4 | 16 | 1134.0 | 158.8 | 25.9% | NOISY |
| eager_leaf_owned_f64_constant_from_2048x2048_pytorch_t4 | — | #2771 #2860 | pytorch-zero-copy | pytorch-cpu | f64 | op=constant_from, shape=[2048, 2048] | 4 | 4096 | 625.9 | 21.5 | 2.0% | ok |
| eager_leaf_owned_f64_constant_from_2048x2048_copy_control_t4 | — | #2771 #2860 | copy-control | rust-loop | f64 | op=constant_from, shape=[2048, 2048] | 4 | 1 | 16851599.0 | 47858.5 | 0.4% | ok |
| eager_leaf_owned_f64_variable_from_2048x2048_t4 | — | #2771 #2860 | eager-leaf-import | tenferro-rs | f64 | op=variable_from, shape=[2048, 2048] | 4 | 16 | 1266.8 | 187.2 | 20.0% | NOISY |
| eager_leaf_owned_f64_variable_from_2048x2048_pytorch_t4 | — | #2771 #2860 | pytorch-zero-copy | pytorch-cpu | f64 | op=variable_from, shape=[2048, 2048] | 4 | 4096 | 624.7 | 18.2 | 2.1% | ok |
| eager_leaf_owned_f64_variable_from_2048x2048_copy_control_t4 | — | #2771 #2860 | copy-control | rust-loop | f64 | op=variable_from, shape=[2048, 2048] | 4 | 1 | 16820241.0 | 399772.0 | 1.5% | ok |
| softmax_f64_pool_pool4_1024x4096 | — | #2273 #2274 #2276 | pool4 | tenferro-rs | f64 | rows=1024, cols=4096, axis=0 | 4 | 1 | 6619680.0 | 71143.0 | 37.3% | NOISY |
| softmax_f64_pool_pytorch_t4_1024x4096 | — | #2273 #2274 #2276 | pytorch | pytorch-cpu | f64 | rows=1024, cols=4096, axis=0 | 4 | 1 | 9085027.0 | 215277.5 | 2.1% | ok |
| gemm_f32_mm256_t4 | — | #2764 #2979 #2964 #2922 | dot-general-into | tenferro-rs | f32 | n=256 | 4 | 16 | 200412.2 | 7327.1 | 3.8% | ok |
| gemm_f32_mm256_t4_pytorch | — | #2764 #2979 #2964 #2922 | pytorch | pytorch-cpu | f32 | n=256 | 4 | 8 | 256172.8 | 2814.6 | 0.6% | ok |
| gemm_c32_mm256_t4 | — | #2764 #2979 #2964 #2922 | dot-general-into | tenferro-rs | c32 | n=256 | 4 | 4 | 714711.2 | 7309.8 | 0.9% | ok |
| gemm_c32_mm256_t4_pytorch | — | #2764 #2979 #2964 #2922 | pytorch | pytorch-cpu | c32 | n=256 | 4 | 2 | 1002064.0 | 10164.0 | 11.3% | NOISY |

### Latency and per-call overhead

These rows measure dispatch/operation latency; they do not measure compute throughput.

| Case ID | Layout class | Issues | Arm | Backend | Dtype | Workload | Threads | Ops/batch | Median ns/op | IQR ns | CoV | Status |
|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|---|
| two_operand_einsum_f64_2x2_string | — | #2325 #2324 | string | tenferro-rs | f64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 1024 | 2654.4 | 21.1 | 1.6% | ok |
| two_operand_einsum_f64_2x2_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | f64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 1024 | 1853.0 | 19.1 | 2.2% | ok |
| two_operand_einsum_f64_2x2_prepared | — | #2325 #2324 | prepared | tenferro-rs | f64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 2048 | 1516.4 | 7.3 | 2.7% | ok |
| two_operand_einsum_f64_2x2_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | f64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 2048 | 1296.4 | 11.2 | 3.0% | ok |
| two_operand_einsum_f64_2x2_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | f64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 256 | 12625.7 | 179.1 | 1.4% | ok |
| two_operand_einsum_f64_16x16_string | — | #2325 #2324 | string | tenferro-rs | f64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 1024 | 3127.4 | 34.8 | 2.4% | ok |
| two_operand_einsum_f64_16x16_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | f64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 1024 | 2304.4 | 8.1 | 1.8% | ok |
| two_operand_einsum_f64_16x16_prepared | — | #2325 #2324 | prepared | tenferro-rs | f64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 1024 | 1970.6 | 22.9 | 2.3% | ok |
| two_operand_einsum_f64_16x16_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | f64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 1024 | 1765.1 | 19.2 | 2.8% | ok |
| two_operand_einsum_f64_16x16_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | f64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 128 | 14567.5 | 329.8 | 1.5% | ok |
| two_operand_einsum_c64_2x2_string | — | #2325 #2324 | string | tenferro-rs | c64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 1024 | 2688.3 | 9.3 | 1.8% | ok |
| two_operand_einsum_c64_2x2_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | c64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 1024 | 1874.6 | 25.3 | 2.5% | ok |
| two_operand_einsum_c64_2x2_prepared | — | #2325 #2324 | prepared | tenferro-rs | c64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 2048 | 1537.7 | 19.7 | 2.8% | ok |
| two_operand_einsum_c64_2x2_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | c64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 2048 | 1281.8 | 5.2 | 3.0% | ok |
| two_operand_einsum_c64_2x2_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | c64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 256 | 12700.8 | 280.4 | 1.5% | ok |
| two_operand_einsum_c64_16x16_string | — | #2325 #2324 | string | tenferro-rs | c64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 512 | 3856.5 | 26.5 | 1.6% | ok |
| two_operand_einsum_c64_16x16_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | c64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 512 | 2920.9 | 40.5 | 1.8% | ok |
| two_operand_einsum_c64_16x16_prepared | — | #2325 #2324 | prepared | tenferro-rs | c64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 1024 | 2609.0 | 103.5 | 8.4% | ok |
| two_operand_einsum_c64_16x16_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | c64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 1024 | 2350.6 | 14.0 | 2.9% | ok |
| two_operand_einsum_c64_16x16_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | c64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 128 | 14772.3 | 302.9 | 2.2% | ok |
| two_operand_einsum_f64_abc_cef_abef_string | — | #2325 #2324 | string | tenferro-rs | f64 | m=8, k=2, n=16, format=abc,cef->abef | 1 | 1024 | 3307.5 | 27.0 | 1.9% | ok |
| two_operand_einsum_f64_abc_cef_abef_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | f64 | m=8, k=2, n=16, format=abc,cef->abef | 1 | 1024 | 2144.4 | 30.7 | 2.5% | ok |
| two_operand_einsum_f64_abc_cef_abef_prepared | — | #2325 #2324 | prepared | tenferro-rs | f64 | m=8, k=2, n=16, format=abc,cef->abef | 1 | 1024 | 1731.5 | 8.9 | 2.8% | ok |
| two_operand_einsum_f64_abc_cef_abef_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | f64 | m=8, k=2, n=16, format=abc,cef->abef | 1 | 1024 | 1606.8 | 23.4 | 5.5% | ok |
| two_operand_einsum_f64_abc_cef_abef_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | f64 | m=8, k=2, n=16, format=abc,cef->abef | 1 | 128 | 15485.1 | 284.0 | 1.3% | ok |
| thin_c64_gemm_1x141_141x282_t1 | — | #2524 #2416 #1099 | dot-general | tenferro-rs | c64 | m=1, k=141, n=282 | 1 | 128 | 19315.9 | 241.8 | 2.0% | ok |
| thin_c64_gemm_1x141_141x282_t1_faer-direct | — | #2524 #2416 #1099 | faer-direct | faer-direct | c64 | m=1, k=141, n=282 | 1 | 128 | 18159.8 | 304.8 | 1.9% | ok |
| thin_c64_gemm_1x141_141x282_t1_pytorch | — | #2524 #2416 #1099 | pytorch | pytorch-cpu | c64 | m=1, k=141, n=282 | 1 | 64 | 37005.7 | 225.3 | 0.4% | ok |
| thin_c64_gemm_2x141_141x282_t1 | — | #2524 #2416 #1099 | dot-general | tenferro-rs | c64 | m=2, k=141, n=282 | 1 | 64 | 29642.0 | 319.4 | 0.8% | ok |
| thin_c64_gemm_2x141_141x282_t1_faer-direct | — | #2524 #2416 #1099 | faer-direct | faer-direct | c64 | m=2, k=141, n=282 | 1 | 128 | 31917.1 | 184.2 | 0.4% | ok |
| thin_c64_gemm_2x141_141x282_t1_pytorch | — | #2524 #2416 #1099 | pytorch | pytorch-cpu | c64 | m=2, k=141, n=282 | 1 | 64 | 56249.6 | 377.0 | 0.5% | ok |
| thin_c64_gemm_8x141_141x282_t1 | — | #2524 #2416 #1099 | dot-general | tenferro-rs | c64 | m=8, k=141, n=282 | 1 | 32 | 70080.9 | 267.9 | 0.3% | ok |
| thin_c64_gemm_8x141_141x282_t1_faer-direct | — | #2524 #2416 #1099 | faer-direct | faer-direct | c64 | m=8, k=141, n=282 | 1 | 32 | 82662.3 | 897.6 | 0.8% | ok |
| thin_c64_gemm_8x141_141x282_t1_pytorch | — | #2524 #2416 #1099 | pytorch | pytorch-cpu | c64 | m=8, k=141, n=282 | 1 | 32 | 78729.0 | 4332.3 | 4.7% | ok |
| decode_proj_f32_eager-shared_in1024_out1024_len8 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=1024, len=8 | 1 | 8 | 352312.1 | 1450.1 | 0.4% | ok |
| decode_proj_f32_faer-direct_in1024_out1024_len8 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=1024, len=8 | 1 | 8 | 351320.2 | 3664.9 | 1.2% | ok |
| decode_proj_f32_host-sgemm_in1024_out1024_len8 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=1024, len=8 | 1 | 8 | 480660.6 | 3264.9 | 0.7% | ok |
| decode_proj_f32_pytorch_in1024_out1024_len8 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=1024, len=8 | 1 | 8 | 450460.4 | 7274.2 | 2.5% | ok |
| decode_proj_f32_eager-shared_in1024_out1024_len64 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=1024, len=64 | 1 | 2 | 1397907.5 | 7521.8 | 0.4% | ok |
| decode_proj_f32_faer-direct_in1024_out1024_len64 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=1024, len=64 | 1 | 2 | 1406904.0 | 9563.0 | 0.4% | ok |
| decode_proj_f32_host-sgemm_in1024_out1024_len64 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=1024, len=64 | 1 | 2 | 1809611.5 | 12100.2 | 0.7% | ok |
| decode_proj_f32_pytorch_in1024_out1024_len64 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=1024, len=64 | 1 | 2 | 1698930.0 | 18141.0 | 0.7% | ok |
| decode_proj_f32_eager-shared_in1024_out1024_len512 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=1024, len=512 | 1 | 1 | 11982331.0 | 31018.0 | 0.5% | ok |
| decode_proj_f32_faer-direct_in1024_out1024_len512 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=1024, len=512 | 1 | 1 | 12082648.0 | 111298.0 | 1.0% | ok |
| decode_proj_f32_host-sgemm_in1024_out1024_len512 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=1024, len=512 | 1 | 1 | 12699220.0 | 218247.0 | 1.0% | ok |
| decode_proj_f32_pytorch_in1024_out1024_len512 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=1024, len=512 | 1 | 1 | 11485432.0 | 198786.5 | 1.0% | ok |
| decode_proj_f32_eager-shared_in1024_out4096_len8 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=4096, len=8 | 1 | 2 | 1472331.0 | 30006.2 | 1.2% | ok |
| decode_proj_f32_faer-direct_in1024_out4096_len8 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=4096, len=8 | 1 | 2 | 1468910.0 | 25079.0 | 1.0% | ok |
| decode_proj_f32_host-sgemm_in1024_out4096_len8 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=4096, len=8 | 1 | 1 | 2002201.0 | 27001.0 | 1.3% | ok |
| decode_proj_f32_pytorch_in1024_out4096_len8 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=4096, len=8 | 1 | 1 | 1941305.0 | 40596.0 | 1.9% | ok |
| decode_proj_f32_eager-shared_in1024_out4096_len64 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=4096, len=64 | 1 | 1 | 5812934.0 | 164489.5 | 2.1% | ok |
| decode_proj_f32_faer-direct_in1024_out4096_len64 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=4096, len=64 | 1 | 1 | 5825057.0 | 265029.0 | 2.6% | ok |
| decode_proj_f32_host-sgemm_in1024_out4096_len64 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=4096, len=64 | 1 | 1 | 7533184.0 | 173367.0 | 1.7% | ok |
| decode_proj_f32_pytorch_in1024_out4096_len64 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=4096, len=64 | 1 | 1 | 7063543.0 | 209532.5 | 1.8% | ok |
| decode_proj_f32_eager-shared_in1024_out4096_len512 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=4096, len=512 | 1 | 1 | 48863868.0 | 536934.5 | 0.7% | ok |
| decode_proj_f32_faer-direct_in1024_out4096_len512 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=4096, len=512 | 1 | 1 | 49311545.0 | 430921.0 | 0.7% | ok |
| decode_proj_f32_host-sgemm_in1024_out4096_len512 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=4096, len=512 | 1 | 1 | 50400550.0 | 284486.5 | 0.5% | ok |
| decode_proj_f32_pytorch_in1024_out4096_len512 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=4096, len=512 | 1 | 1 | 46213714.0 | 702919.5 | 1.2% | ok |
| decode_proj_view_operand_f32_prepared_in1024_out1024_len8_t1 | — | #2216 | prepared-view | tenferro-rs | f32 | in=1024, out=1024, len=8 | 1 | 8 | 434855.4 | 1187.9 | 0.5% | ok |
| decode_proj_contiguous_operand_f32_prepared_in1024_out1024_len8_t1 | — | #2216 | prepared-contiguous | tenferro-rs | f32 | in=1024, out=1024, len=8 | 1 | 8 | 350716.9 | 3684.4 | 0.6% | ok |
| decode_proj_view_operand_f32_pytorch_in1024_out1024_len8_t1 | — | #2216 | pytorch | pytorch-cpu | f32 | in=1024, out=1024, len=8 | 1 | 8 | 466121.2 | 53451.8 | 9.3% | ok |
| gemm_c64_mm256_t1 | — | #1900 | dot-general-shared | tenferro-rs | c64 | n=256 | 1 | 1 | 2822055.0 | 22947.5 | 0.7% | ok |
| gemm_f64_mm256_t1 | — | #1900 | dot-general-shared | tenferro-rs | f64 | n=256 | 1 | 4 | 718149.8 | 8009.9 | 0.7% | ok |
| conj_dot_f64_dot-general-rank1_len100 | — | #1615 | dot-general-rank1 | tenferro-rs | f64 | len=100 | 1 | 2048 | 1319.2 | 5.5 | 2.6% | ok |
| conj_dot_f64_portable-loop_len100 | — | #1615 | portable-loop | rust-loop | f64 | len=100 | 1 | 32768 | 75.2 | 0.3 | 0.9% | ok |
| conj_dot_f64_pytorch-vdot_len100 | — | #1615 | pytorch-vdot | pytorch-cpu | f64 | len=100 | 1 | 2048 | 1345.7 | 13.7 | 1.6% | ok |
| conj_dot_f64_dot-general-rank1_len10000 | — | #1615 | dot-general-rank1 | tenferro-rs | f64 | len=10000 | 1 | 1024 | 3096.1 | 12.4 | 1.2% | ok |
| conj_dot_f64_portable-loop_len10000 | — | #1615 | portable-loop | rust-loop | f64 | len=10000 | 1 | 256 | 9322.3 | 53.7 | 0.6% | ok |
| conj_dot_f64_pytorch-vdot_len10000 | — | #1615 | pytorch-vdot | pytorch-cpu | f64 | len=10000 | 1 | 1024 | 3244.4 | 31.3 | 0.6% | ok |
| conj_dot_f64_dot-general-rank1_len1000000 | — | #1615 | dot-general-rank1 | tenferro-rs | f64 | len=1000000 | 1 | 8 | 223037.1 | 21796.4 | 12.2% | NOISY |
| conj_dot_f64_portable-loop_len1000000 | — | #1615 | portable-loop | rust-loop | f64 | len=1000000 | 1 | 4 | 940353.8 | 4584.8 | 0.5% | ok |
| conj_dot_f64_pytorch-vdot_len1000000 | — | #1615 | pytorch-vdot | pytorch-cpu | f64 | len=1000000 | 1 | 8 | 221742.2 | 9855.9 | 13.8% | NOISY |
| conj_dot_c64_dot-general-rank1_len100 | — | #1615 | dot-general-rank1 | tenferro-rs | c64 | len=100 | 1 | 2048 | 1442.9 | 7.4 | 2.4% | ok |
| conj_dot_c64_portable-loop_len100 | — | #1615 | portable-loop | rust-loop | c64 | len=100 | 1 | 32768 | 105.1 | 1.2 | 1.5% | ok |
| conj_dot_c64_pytorch-vdot_len100 | — | #1615 | pytorch-vdot | pytorch-cpu | c64 | len=100 | 1 | 2048 | 1270.9 | 8.3 | 248.9% | NOISY |
| conj_dot_c64_dot-general-rank1_len10000 | — | #1615 | dot-general-rank1 | tenferro-rs | c64 | len=10000 | 1 | 256 | 11177.3 | 92.0 | 0.7% | ok |
| conj_dot_c64_portable-loop_len10000 | — | #1615 | portable-loop | rust-loop | c64 | len=10000 | 1 | 256 | 9396.5 | 43.0 | 0.5% | ok |
| conj_dot_c64_pytorch-vdot_len10000 | — | #1615 | pytorch-vdot | pytorch-cpu | c64 | len=10000 | 1 | 256 | 7836.4 | 114.2 | 2.0% | ok |
| conj_dot_c64_dot-general-rank1_len1000000 | — | #1615 | dot-general-rank1 | tenferro-rs | c64 | len=1000000 | 1 | 2 | 1108738.5 | 20115.0 | 1.6% | ok |
| conj_dot_c64_portable-loop_len1000000 | — | #1615 | portable-loop | rust-loop | c64 | len=1000000 | 1 | 2 | 1118191.0 | 19288.5 | 1.4% | ok |
| conj_dot_c64_pytorch-vdot_len1000000 | — | #1615 | pytorch-vdot | pytorch-cpu | c64 | len=1000000 | 1 | 4 | 934848.2 | 47205.8 | 3.3% | ok |
| small_solve_f64_solve-loop_k16_b64 | — | #2007 #1878 | solve-loop | tenferro-rs | f64 | k=16, batch=64 | 1 | 8 | 284393.1 | 2113.4 | 0.8% | ok |
| small_solve_f64_triangular-solve-loop_k16_b64 | — | #2007 #1878 | triangular-solve-loop | tenferro-rs | f64 | k=16, batch=64 | 1 | 16 | 128116.5 | 1016.9 | 0.6% | ok |
| small_solve_f64_solve-batched_k16_b64 | — | #2007 #1878 | solve-batched | tenferro-rs | f64 | k=16, batch=64 | 1 | 16 | 175042.3 | 600.8 | 0.3% | ok |
| small_solve_f64_pytorch-solve-batched_k16_b64 | — | #2007 #1878 | pytorch-solve-batched | pytorch-cpu | f64 | k=16, batch=64 | 1 | 16 | 189634.7 | 2231.7 | 1.9% | ok |
| small_solve_f64_pytorch-solve-triangular-batched_k16_b64 | — | #2007 #1878 | pytorch-solve-triangular-batched | pytorch-cpu | f64 | k=16, batch=64 | 1 | 32 | 70098.6 | 575.6 | 0.8% | ok |
| small_solve_f64_solve-loop_k64_b64 | — | #2007 #1878 | solve-loop | tenferro-rs | f64 | k=64, batch=64 | 1 | 1 | 3056757.0 | 25263.0 | 0.6% | ok |
| small_solve_f64_triangular-solve-loop_k64_b64 | — | #2007 #1878 | triangular-solve-loop | tenferro-rs | f64 | k=64, batch=64 | 1 | 2 | 1318526.0 | 5184.8 | 0.4% | ok |
| small_solve_f64_solve-batched_k64_b64 | — | #2007 #1878 | solve-batched | tenferro-rs | f64 | k=64, batch=64 | 1 | 1 | 2882531.0 | 12879.0 | 0.6% | ok |
| small_solve_f64_pytorch-solve-batched_k64_b64 | — | #2007 #1878 | pytorch-solve-batched | pytorch-cpu | f64 | k=64, batch=64 | 1 | 1 | 4922205.0 | 115385.5 | 1.5% | ok |
| small_solve_f64_pytorch-solve-triangular-batched_k64_b64 | — | #2007 #1878 | pytorch-solve-triangular-batched | pytorch-cpu | f64 | k=64, batch=64 | 1 | 2 | 1493448.0 | 7155.8 | 0.6% | ok |
| tanh_chain_f32_compiled-prepared_k10_1024x64 | — | #1990 | compiled-prepared | tenferro-rs | f32 | rows=1024, cols=64, chain=10 | 1 | 2 | 1706882.0 | 5510.2 | 0.3% | ok |
| tanh_chain_f32_eager-shared_k10_1024x64 | — | #1990 | eager-shared | tenferro-rs | f32 | rows=1024, cols=64, chain=10 | 1 | 2 | 1691338.0 | 6792.5 | 0.5% | ok |
| tanh_chain_f32_compiled-prepared_k100_1024x64 | — | #1990 | compiled-prepared | tenferro-rs | f32 | rows=1024, cols=64, chain=100 | 1 | 1 | 16958415.0 | 31559.0 | 0.3% | ok |
| tanh_chain_f32_eager-shared_k100_1024x64 | — | #1990 | eager-shared | tenferro-rs | f32 | rows=1024, cols=64, chain=100 | 1 | 1 | 16937146.0 | 28733.5 | 0.6% | ok |
| tanh_chain_f32_compiled-prepared_k200_1024x64 | — | #1990 | compiled-prepared | tenferro-rs | f32 | rows=1024, cols=64, chain=200 | 1 | 1 | 34027127.0 | 16515.5 | 0.1% | ok |
| tanh_chain_f32_eager-shared_k200_1024x64 | — | #1990 | eager-shared | tenferro-rs | f32 | rows=1024, cols=64, chain=200 | 1 | 1 | 33901232.0 | 53034.0 | 0.5% | ok |
| layer_norm_f32_eager-composed_d1024_len8_b1 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=layer_norm, d=1024, len=8, batch=1 | 1 | 64 | 36225.2 | 938.3 | 3.7% | ok |
| layer_norm_f32_pytorch-fused_d1024_len8_b1 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=layer_norm, d=1024, len=8, batch=1 | 1 | 512 | 6780.3 | 126.3 | 2.6% | ok |
| layer_norm_f32_eager-single-call_d1024_len8_b1 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=layer_norm, d=1024, len=8, batch=1 | 1 | 256 | 5384.0 | 60.0 | 2.2% | ok |
| layer_norm_f32_eager-composed_d1024_len8_b8 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=layer_norm, d=1024, len=8, batch=8 | 1 | 16 | 86243.8 | 4138.7 | 4.5% | ok |
| layer_norm_f32_pytorch-fused_d1024_len8_b8 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=layer_norm, d=1024, len=8, batch=8 | 1 | 128 | 36504.1 | 3866.1 | 5.9% | ok |
| layer_norm_f32_eager-single-call_d1024_len8_b8 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=layer_norm, d=1024, len=8, batch=8 | 1 | 32 | 30259.7 | 321.4 | 1.8% | ok |
| layer_norm_f32_eager-composed_d1024_len64_b1 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=layer_norm, d=1024, len=64, batch=1 | 1 | 16 | 81285.8 | 5896.3 | 5.3% | ok |
| layer_norm_f32_pytorch-fused_d1024_len64_b1 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=layer_norm, d=1024, len=64, batch=1 | 1 | 128 | 33722.0 | 3491.8 | 6.1% | ok |
| layer_norm_f32_eager-single-call_d1024_len64_b1 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=layer_norm, d=1024, len=64, batch=1 | 1 | 32 | 30094.7 | 131.3 | 0.7% | ok |
| layer_norm_f32_eager-composed_d1024_len64_b8 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=layer_norm, d=1024, len=64, batch=8 | 1 | 4 | 408594.2 | 23113.1 | 8.2% | ok |
| layer_norm_f32_pytorch-fused_d1024_len64_b8 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=layer_norm, d=1024, len=64, batch=8 | 1 | 16 | 1019239.9 | 9415.7 | 1.0% | ok |
| layer_norm_f32_eager-single-call_d1024_len64_b8 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=layer_norm, d=1024, len=64, batch=8 | 1 | 4 | 225015.8 | 1579.1 | 0.9% | ok |
| rms_norm_f32_eager-composed_d1024_len8_b1 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=rms_norm, d=1024, len=8, batch=1 | 1 | 128 | 18103.2 | 419.2 | 1.4% | ok |
| rms_norm_f32_pytorch-fused_d1024_len8_b1 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=rms_norm, d=1024, len=8, batch=1 | 1 | 128 | 20023.1 | 709.6 | 2.1% | ok |
| rms_norm_f32_eager-single-call_d1024_len8_b1 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=rms_norm, d=1024, len=8, batch=1 | 1 | 256 | 3584.8 | 72.8 | 3.3% | ok |
| rms_norm_f32_eager-composed_d1024_len8_b8 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=rms_norm, d=1024, len=8, batch=8 | 1 | 32 | 42861.4 | 2028.0 | 3.9% | ok |
| rms_norm_f32_pytorch-fused_d1024_len8_b8 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=rms_norm, d=1024, len=8, batch=8 | 1 | 32 | 44489.8 | 1200.0 | 3.8% | ok |
| rms_norm_f32_eager-single-call_d1024_len8_b8 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=rms_norm, d=1024, len=8, batch=8 | 1 | 32 | 18218.2 | 426.7 | 4.5% | ok |
| rms_norm_f32_eager-composed_d1024_len64_b1 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=rms_norm, d=1024, len=64, batch=1 | 1 | 32 | 39513.0 | 1411.5 | 3.8% | ok |
| rms_norm_f32_pytorch-fused_d1024_len64_b1 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=rms_norm, d=1024, len=64, batch=1 | 1 | 64 | 47302.4 | 2182.6 | 4.2% | ok |
| rms_norm_f32_eager-single-call_d1024_len64_b1 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=rms_norm, d=1024, len=64, batch=1 | 1 | 32 | 18264.8 | 513.0 | 4.8% | ok |
| rms_norm_f32_eager-composed_d1024_len64_b8 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=rms_norm, d=1024, len=64, batch=8 | 1 | 4 | 197990.2 | 5485.4 | 2.8% | ok |
| rms_norm_f32_pytorch-fused_d1024_len64_b8 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=rms_norm, d=1024, len=64, batch=8 | 1 | 8 | 1946749.5 | 39642.9 | 1.3% | ok |
| rms_norm_f32_eager-single-call_d1024_len64_b8 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=rms_norm, d=1024, len=64, batch=8 | 1 | 4 | 131761.5 | 3280.9 | 1.4% | ok |
| small_contraction_abcd-dbef-acef_f64_shared-session-default-pool_d4 | — | #1885 #1897 #1901 | shared-session-default-pool | tenferro-rs | f64 | extent=4 | 1 | 512 | 4250.2 | 33.3 | 1.6% | ok |
| activation_erf_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=erf, rows=1024, cols=64 | 1 | 8 | 316767.4 | 790.2 | 0.4% | ok |
| activation_erf_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=erf, rows=1024, cols=64 | 1 | 8 | 314701.1 | 1721.4 | 0.5% | ok |
| activation_erf_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=erf, rows=1024, cols=64 | 1 | 16 | 149140.8 | 1356.6 | 1.0% | ok |
| activation_sigmoid_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=sigmoid, rows=1024, cols=64 | 1 | 32 | 54692.9 | 417.5 | 1.3% | ok |
| activation_sigmoid_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=sigmoid, rows=1024, cols=64 | 1 | 32 | 53784.6 | 530.1 | 0.8% | ok |
| activation_sigmoid_f32_eager-composed_1024x64 | — | #1975 #2069 #2032 | eager-composed | tenferro-rs | f32 | op=sigmoid, rows=1024, cols=64 | 1 | 16 | 86998.3 | 2391.0 | 2.2% | ok |
| activation_sigmoid_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=sigmoid, rows=1024, cols=64 | 1 | 32 | 134541.6 | 1896.7 | 2.7% | ok |
| activation_silu_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=silu, rows=1024, cols=64 | 1 | 32 | 56637.7 | 237.8 | 1.0% | ok |
| activation_silu_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=silu, rows=1024, cols=64 | 1 | 32 | 55937.9 | 510.5 | 0.6% | ok |
| activation_silu_f32_eager-composed_1024x64 | — | #1975 #2069 #2032 | eager-composed | tenferro-rs | f32 | op=silu, rows=1024, cols=64 | 1 | 16 | 101006.8 | 16069.1 | 8.4% | ok |
| activation_silu_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=silu, rows=1024, cols=64 | 1 | 32 | 141171.0 | 2438.8 | 1.1% | ok |
| activation_softplus_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=softplus, rows=1024, cols=64 | 1 | 16 | 191952.7 | 743.3 | 0.4% | ok |
| activation_softplus_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=softplus, rows=1024, cols=64 | 1 | 16 | 190837.5 | 118.9 | 0.3% | ok |
| activation_softplus_f32_eager-composed_1024x64 | — | #1975 #2069 #2032 | eager-composed | tenferro-rs | f32 | op=softplus, rows=1024, cols=64 | 1 | 16 | 192533.8 | 5962.7 | 2.8% | ok |
| activation_softplus_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=softplus, rows=1024, cols=64 | 1 | 8 | 216622.9 | 656.8 | 0.4% | ok |
| activation_gelu_f32_eager-single-call_1024x64 | — | #1975 #2030 #2069 #2228 | eager-single-call | tenferro-rs | f32 | op=gelu, rows=1024, cols=64 | 1 | 16 | 78175.6 | 1010.3 | 0.8% | ok |
| activation_gelu_f32_session-single-call_1024x64 | — | #1975 #2030 #2069 #2228 | session-single-call | tenferro-rs | f32 | op=gelu, rows=1024, cols=64 | 1 | 16 | 78228.9 | 1159.3 | 0.8% | ok |
| activation_gelu_f32_pytorch_1024x64 | — | #1975 #2030 #2069 #2228 | pytorch | pytorch-cpu | f32 | op=gelu, rows=1024, cols=64 | 1 | 32 | 67561.7 | 1523.3 | 2.3% | ok |
| activation_gelu_tanh_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=gelu_tanh, rows=1024, cols=64 | 1 | 8 | 197023.6 | 1459.6 | 0.7% | ok |
| activation_gelu_tanh_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=gelu_tanh, rows=1024, cols=64 | 1 | 8 | 198286.0 | 1639.4 | 0.6% | ok |
| activation_gelu_tanh_f32_eager-composed_1024x64 | — | #1975 #2069 #2032 | eager-composed | tenferro-rs | f32 | op=gelu_tanh, rows=1024, cols=64 | 1 | 8 | 293233.6 | 9078.3 | 2.1% | ok |
| activation_gelu_tanh_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=gelu_tanh, rows=1024, cols=64 | 1 | 8 | 224811.9 | 1183.5 | 0.9% | ok |
| softmax_f32_eager-single-call_len64_b8 | — | #1976 #2031 #2231 | eager-single-call | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 1 | 64 | 30943.7 | 85.6 | 0.4% | ok |
| softmax_f32_session-single-call_len64_b8 | — | #1976 #2031 #2231 | session-single-call | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 1 | 64 | 31960.4 | 102.9 | 0.3% | ok |
| softmax_f32_eager-composed_len64_b8 | — | #1976 #2031 #2231 | eager-composed | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 1 | 16 | 98379.7 | 358.8 | 0.6% | ok |
| softmax_f32_pytorch_len64_b8 | — | #1976 #2031 #2231 | pytorch | pytorch-cpu | f32 | op=softmax, len=64, batch=8, axis=0 | 1 | 64 | 40707.1 | 2118.1 | 2.6% | ok |
| softmax_f32_eager-single-call_len512_b8 | — | #1976 #2231 | eager-single-call | tenferro-rs | f32 | op=softmax, len=512, batch=8, axis=0 | 1 | 1 | 2021553.0 | 35386.0 | 1.4% | ok |
| softmax_f32_session-single-call_len512_b8 | — | #1976 #2231 | session-single-call | tenferro-rs | f32 | op=softmax, len=512, batch=8, axis=0 | 1 | 1 | 2052861.0 | 64941.0 | 2.7% | ok |
| softmax_f32_eager-composed_len512_b8 | — | #1976 #2231 | eager-composed | tenferro-rs | f32 | op=softmax, len=512, batch=8, axis=0 | 1 | 1 | 3433344.0 | 137917.5 | 3.2% | ok |
| softmax_f32_pytorch_len512_b8 | — | #1976 #2231 | pytorch | pytorch-cpu | f32 | op=softmax, len=512, batch=8, axis=0 | 1 | 1 | 2222248.0 | 12312.5 | 0.7% | ok |
| log_softmax_f32_eager-single-call_len64_b8 | — | #1976 | eager-single-call | tenferro-rs | f32 | op=log_softmax, len=64, batch=8, axis=0 | 1 | 32 | 57915.2 | 100.1 | 0.2% | ok |
| log_softmax_f32_session-single-call_len64_b8 | — | #1976 | session-single-call | tenferro-rs | f32 | op=log_softmax, len=64, batch=8, axis=0 | 1 | 32 | 58078.7 | 922.2 | 1.3% | ok |
| log_softmax_f32_eager-composed_len64_b8 | — | #1976 | eager-composed | tenferro-rs | f32 | op=log_softmax, len=64, batch=8, axis=0 | 1 | 16 | 98145.5 | 3097.4 | 1.7% | ok |
| log_softmax_f32_pytorch_len64_b8 | — | #1976 | pytorch | pytorch-cpu | f32 | op=log_softmax, len=64, batch=8, axis=0 | 1 | 64 | 36407.0 | 6641.4 | 16.4% | NOISY |
| log_softmax_f32_eager-single-call_len512_b8 | — | #1976 | eager-single-call | tenferro-rs | f32 | op=log_softmax, len=512, batch=8, axis=0 | 1 | 1 | 2553939.0 | 14683.5 | 0.6% | ok |
| log_softmax_f32_session-single-call_len512_b8 | — | #1976 | session-single-call | tenferro-rs | f32 | op=log_softmax, len=512, batch=8, axis=0 | 1 | 1 | 2584986.0 | 11121.0 | 0.6% | ok |
| log_softmax_f32_eager-composed_len512_b8 | — | #1976 | eager-composed | tenferro-rs | f32 | op=log_softmax, len=512, batch=8, axis=0 | 1 | 1 | 3427203.0 | 138439.0 | 4.6% | ok |
| log_softmax_f32_pytorch_len512_b8 | — | #1976 | pytorch | pytorch-cpu | f32 | op=log_softmax, len=512, batch=8, axis=0 | 1 | 1 | 2295726.0 | 73041.5 | 3.3% | ok |
| masked_softmax_f32_eager-single-call_len64_b8 | — | #1976 | eager-single-call | tenferro-rs | f32 | op=masked_softmax, len=64, batch=8, axis=0 | 1 | 16 | 112091.0 | 396.1 | 0.6% | ok |
| masked_softmax_f32_session-single-call_len64_b8 | — | #1976 | session-single-call | tenferro-rs | f32 | op=masked_softmax, len=64, batch=8, axis=0 | 1 | 16 | 112239.4 | 1219.1 | 0.8% | ok |
| masked_softmax_f32_eager-composed_len64_b8 | — | #1976 | eager-composed | tenferro-rs | f32 | op=masked_softmax, len=64, batch=8, axis=0 | 1 | 16 | 111901.2 | 1629.9 | 1.1% | ok |
| masked_softmax_f32_pytorch_len64_b8 | — | #1976 | pytorch | pytorch-cpu | f32 | op=masked_softmax, len=64, batch=8, axis=0 | 1 | 32 | 90306.5 | 1220.9 | 0.9% | ok |
| masked_softmax_f32_eager-single-call_len512_b8 | — | #1976 | eager-single-call | tenferro-rs | f32 | op=masked_softmax, len=512, batch=8, axis=0 | 1 | 1 | 6243763.0 | 12277.5 | 4.7% | ok |
| masked_softmax_f32_session-single-call_len512_b8 | — | #1976 | session-single-call | tenferro-rs | f32 | op=masked_softmax, len=512, batch=8, axis=0 | 1 | 1 | 6169389.0 | 19757.0 | 0.5% | ok |
| masked_softmax_f32_eager-composed_len512_b8 | — | #1976 | eager-composed | tenferro-rs | f32 | op=masked_softmax, len=512, batch=8, axis=0 | 1 | 1 | 4428463.0 | 220001.0 | 2.4% | ok |
| masked_softmax_f32_pytorch_len512_b8 | — | #1976 | pytorch | pytorch-cpu | f32 | op=masked_softmax, len=512, batch=8, axis=0 | 1 | 1 | 4912268.0 | 94276.5 | 1.3% | ok |
| softmax_f32_eager-single-call_len64_b8_t1 | — | #2233 #2235 | eager-single-call | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 1 | 64 | 31787.0 | 101.3 | 0.5% | ok |
| softmax_f32_eager-composed_len64_b8_t1 | — | #2233 #2235 | eager-composed | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 1 | 16 | 98986.4 | 1665.6 | 1.4% | ok |
| softmax_f32_pytorch_len64_b8_t1 | — | #2233 #2235 | pytorch | pytorch-cpu | f32 | op=softmax, len=64, batch=8, axis=0 | 1 | 64 | 38793.8 | 150.6 | 0.6% | ok |
| reduce_mean_f32_eager-single-call_1024x64_axis0 | — | #1976 | eager-single-call | tenferro-rs | f32 | rows=1024, cols=64, axis=0 | 1 | 256 | 9801.1 | 196.9 | 2.3% | ok |
| reduce_mean_f32_session-single-call_1024x64_axis0 | — | #1976 | session-single-call | tenferro-rs | f32 | rows=1024, cols=64, axis=0 | 1 | 256 | 7662.7 | 130.2 | 1.0% | ok |
| reduce_mean_f32_eager-composed_1024x64_axis0 | — | #1976 | eager-composed | tenferro-rs | f32 | rows=1024, cols=64, axis=0 | 1 | 256 | 9035.9 | 113.6 | 0.8% | ok |
| reduce_mean_f32_pytorch_1024x64_axis0 | — | #1976 | pytorch | pytorch-cpu | f32 | rows=1024, cols=64, axis=0 | 1 | 256 | 9515.6 | 341.2 | 6.9% | ok |
| take_along_axis_rows_f64_eager-single-call_n64_b256 | — | #2008 | eager-single-call | tenferro-rs | f64 | n=64, batch=256, axis=0 | 1 | 1 | 8250421.0 | 58484.5 | 0.5% | ok |
| take_along_axis_rows_f64_session-single-call_n64_b256 | — | #2008 | session-single-call | tenferro-rs | f64 | n=64, batch=256, axis=0 | 1 | 1 | 8166124.0 | 76233.0 | 0.9% | ok |
| take_along_axis_rows_f64_eager-gather-prebuilt_n64_b256 | — | #2008 | eager-gather-prebuilt | tenferro-rs | f64 | n=64, batch=256, axis=0 | 1 | 1 | 8356350.0 | 32045.0 | 0.4% | ok |
| take_along_axis_rows_f64_pytorch_n64_b256 | — | #2008 | pytorch | pytorch-cpu | f64 | n=64, batch=256, axis=0 | 1 | 1 | 3326953.0 | 50153.5 | 1.3% | ok |
| lstsq_f64_eager-shared_m768_n384_rhs16 | — | #2027 | eager-shared | tenferro-rs | f64 | operation=lstsq | 1 | 1 | 15992883.0 | 108202.0 | 0.8% | ok |
| lstsq_f64_pytorch_m768_n384_rhs16 | — | #2027 | pytorch | pytorch-cpu | f64 | operation=lstsq | 1 | 1 | 9073180.0 | 71273.5 | 0.5% | ok |
| triangular_f64_concrete-shared_n4096_rhs64 | — | #2028 | concrete-shared | tenferro-rs | f64 | operation=triangular | 1 | 1 | 36783069.0 | 385957.5 | 0.6% | ok |
| triangular_f64_pytorch_n4096_rhs64 | — | #2028 | pytorch | pytorch-cpu | f64 | operation=triangular | 1 | 1 | 30655287.0 | 326877.0 | 0.9% | ok |
| reshape_f64_concrete-shared_n33554432_to8192x4096 | — | #2029 | concrete-shared | tenferro-rs | f64 | operation=reshape | 1 | 1 | 134639089.0 | 1317770.0 | 1.0% | ok |
| reshape_f64_pytorch_n33554432_to8192x4096 | — | #2029 | pytorch | pytorch-cpu | f64 | operation=reshape | 1 | 1 | 123718140.0 | 2422121.5 | 1.0% | ok |
| metadata_transpose_view_f64_rank8_t1 | — | #2180 | metadata-clone | tenferro-rs | f64 | shape=[2, 2, 2, 2, 2, 2, 2, 2] | 1 | 8192 | 60.0 | 2.3 | 83.0% | NOISY |
| metadata_transpose_view_f64_rank8_t1_julia-base | — | #2180 | julia-base | julia-base | f64 | shape=[2, 2, 2, 2, 2, 2, 2, 2] | 1 | 1048576 | 0.3 | 0.0 | 10.8% | NOISY |
| followup_structural_broadcast_in_dim_direct-shared | — | #2021 | direct-shared | tenferro-rs | f64 | case_id=structural.broadcast_in_dim, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8192, 1], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 113378304.0 | 2383607.0 | 1.3% | ok |
| followup_structural_broadcast_in_dim_pytorch | — | #2021 | pytorch | pytorch-cpu | f64 | case_id=structural.broadcast_in_dim, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8192, 1], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 108567941.0 | 2622369.5 | 1.3% | ok |
| followup_real_tanh_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.tanh, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 51317008.0 | 61128.5 | 0.1% | ok |
| followup_real_tanh_jax | — | #2033 | jax | jax-cpu | f64 | case_id=real.tanh, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 39338948.0 | 296694.0 | 0.6% | ok |
| followup_real_log1p_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.log1p, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 13885879.0 | 44593.5 | 0.6% | ok |
| followup_real_log1p_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.log1p, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 33451937.0 | 89838.5 | 0.2% | ok |
| followup_real_cos_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.cos, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 28350446.0 | 75597.0 | 0.3% | ok |
| followup_real_cos_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.cos, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 57057428.0 | 299341.0 | 0.4% | ok |
| followup_real_sin_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.sin, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 24480719.0 | 30868.0 | 0.2% | ok |
| followup_real_sin_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.sin, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 59088147.0 | 433881.5 | 0.5% | ok |
| followup_real_exp_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.exp, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 20566245.0 | 46131.5 | 0.3% | ok |
| followup_real_exp_jax | — | #2033 | jax | jax-cpu | f64 | case_id=real.exp, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 41471374.0 | 481562.5 | 0.7% | ok |
| followup_real_expm1_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.expm1, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 20414108.0 | 189951.0 | 0.8% | ok |
| followup_real_expm1_jax | — | #2033 | jax | jax-cpu | f64 | case_id=real.expm1, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 27759318.0 | 278516.0 | 0.7% | ok |
| followup_real_pow_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.pow, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 57933571.0 | 229675.5 | 1.1% | ok |
| followup_real_pow_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.pow, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 63358673.0 | 350245.5 | 0.3% | ok |
| followup_complex_exp_direct-shared | — | #2033 | direct-shared | tenferro-rs | c64 | case_id=complex.exp, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [4194304], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 70008956.0 | 195474.0 | 0.3% | ok |
| followup_complex_exp_julia-base | — | #2033 | julia-base | julia-base | c64 | case_id=complex.exp, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [4194304], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 78925577.0 | 1089100.5 | 0.9% | ok |
| followup_real_log_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.log, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 25167013.0 | 36242.5 | 0.2% | ok |
| followup_real_log_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.log, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 50791801.0 | 152317.5 | 0.4% | ok |
| followup_real_reduce_max_axis1_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_max_axis1, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 2423905.0 | 43957.0 | 1.2% | ok |
| followup_real_reduce_max_axis1_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_max_axis1, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 2 | 1541612.0 | 92688.5 | 5.0% | ok |
| followup_real_reduce_prod_strided_axis_direct-shared | strided_axis | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_prod_axis1, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'}, layout_class=strided_axis | 1 | 2 | 1333695.0 | 39273.0 | 2.5% | ok |
| followup_real_reduce_prod_strided_axis_pytorch | strided_axis | #2034 | pytorch | pytorch-cpu | f64 | case_id=real.reduce_prod_axis1, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'}, layout_class=strided_axis | 1 | 1 | 4580768.0 | 108157.0 | 1.5% | ok |
| followup_real_reduce_sum_strided_axis_direct-shared | strided_axis | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_sum_axis1, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'}, layout_class=strided_axis | 1 | 2 | 1283160.0 | 126228.8 | 6.7% | ok |
| followup_real_reduce_sum_strided_axis_pytorch | strided_axis | #2034 | pytorch | pytorch-cpu | f64 | case_id=real.reduce_sum_axis1, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'}, layout_class=strided_axis | 1 | 1 | 4418411.0 | 183493.0 | 2.3% | ok |
| followup_real_reduce_max_axis0_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_max_axis0, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 2 | 1908167.5 | 92745.8 | 3.3% | ok |
| followup_real_reduce_max_axis0_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_max_axis0, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 2 | 1644259.5 | 164672.5 | 6.2% | ok |
| followup_real_reduce_min_axis1_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_min_axis1, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [4096, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 10238421.0 | 202298.0 | 2.4% | ok |
| followup_real_reduce_min_axis1_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_min_axis1, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [4096, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 6757063.0 | 198671.5 | 2.2% | ok |
| followup_real_reduce_min_axis0_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_min_axis0, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 2 | 1859662.0 | 43952.0 | 2.4% | ok |
| followup_real_reduce_min_axis0_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_min_axis0, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 2 | 1388065.0 | 87764.0 | 7.8% | ok |
| followup_real_reduce_max_all_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_max_all, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [8192, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 16188056.0 | 219663.5 | 1.5% | ok |
| followup_real_reduce_max_all_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_max_all, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [8192, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 13343715.0 | 289265.5 | 1.4% | ok |
| followup_real_reduce_min_all_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_min_all, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [8192, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 16485013.0 | 497458.5 | 1.9% | ok |
| followup_real_reduce_min_all_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_min_all, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [8192, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 13477889.0 | 380706.5 | 2.1% | ok |
| followup_complex_norm_fro_direct-shared | — | #2035 | direct-shared | tenferro-rs | c64 | case_id=complex.norm_fro, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [2048, 1536], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 2271718.0 | 22036.5 | 2.3% | ok |
| followup_complex_norm_fro_jax | — | #2035 | jax | jax-cpu | c64 | case_id=complex.norm_fro, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [2048, 1536], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 3970955.0 | 349322.5 | 4.9% | ok |
| followup_index_gather_direct-shared | — | #2036 #1719 | direct-shared | tenferro-rs | f64 | case_id=index.gather, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [262144], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 4 | 407236.5 | 46653.5 | 7.8% | ok |
| followup_index_gather_jax | — | #2036 #1719 | jax | jax-cpu | f64 | case_id=index.gather, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [262144], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 4 | 436092.8 | 20037.2 | 5.5% | ok |
| followup_index_scatter_direct-shared | — | #2036 #1719 | direct-shared | tenferro-rs | f64 | case_id=index.scatter, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [262144], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 2 | 824731.5 | 11711.8 | 1.5% | ok |
| followup_index_scatter_pytorch | — | #2036 #1719 | pytorch | pytorch-cpu | f64 | case_id=index.scatter, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [262144], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 4 | 1252889.5 | 72488.0 | 4.0% | ok |
| followup_index_dynamic_update_slice_direct-shared | — | #2036 #1719 | direct-shared | tenferro-rs | f64 | case_id=index.dynamic_update_slice, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [2097152], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 2 | 1600647.0 | 57442.0 | 5.1% | ok |
| followup_index_dynamic_update_slice_jax | — | #2036 #1719 | jax | jax-cpu | f64 | case_id=index.dynamic_update_slice, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [2097152], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 2 | 7720687.5 | 192154.0 | 2.0% | ok |
| followup_perm_reverse_15d_3_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.reverse_15d_3, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 105642247.0 | 1865948.0 | 1.7% | ok |
| followup_perm_reverse_15d_3_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.reverse_15d_3, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 95343373.0 | 1743328.5 | 1.0% | ok |
| followup_structural_transpose_direct-shared | — | #2037 #2228 | direct-shared | tenferro-rs | f64 | case_id=structural.transpose, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4096, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 87711072.0 | 357720.0 | 0.9% | ok |
| followup_structural_transpose_pytorch | — | #2037 #2228 | pytorch | pytorch-cpu | f64 | case_id=structural.transpose, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4096, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 77644239.0 | 911093.5 | 1.0% | ok |
| followup_perm_reverse_23d_2_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.reverse_23d_2, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 31324665.0 | 326971.0 | 0.8% | ok |
| followup_perm_reverse_23d_2_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.reverse_23d_2, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 58527417.0 | 454484.0 | 0.7% | ok |
| followup_perm_transpose_3d_256_201_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.transpose_3d_256_201, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [256, 256, 256], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 85036331.0 | 1270740.5 | 1.0% | ok |
| followup_perm_transpose_3d_256_201_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.transpose_3d_256_201, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [256, 256, 256], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 82682167.0 | 1583490.0 | 1.1% | ok |
| followup_perm_cyclic_15d_3_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.cyclic_15d_3, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 66588096.0 | 443584.5 | 0.4% | ok |
| followup_perm_cyclic_15d_3_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.cyclic_15d_3, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 56689847.0 | 395183.5 | 0.8% | ok |
| followup_perm_transpose_3d_256_102_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.transpose_3d_256_102, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [256, 256, 256], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 81345043.0 | 847966.5 | 1.1% | ok |
| followup_perm_transpose_3d_256_102_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.transpose_3d_256_102, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [256, 256, 256], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 83149268.0 | 1339947.0 | 1.0% | ok |
| followup_perm_tn_light_415_24d_scattered_to_colmajor_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.tn_light_415_24d_scattered_to_colmajor, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 70375051.0 | 1195736.5 | 1.0% | ok |
| followup_perm_tn_light_415_24d_scattered_to_colmajor_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.tn_light_415_24d_scattered_to_colmajor, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 71672577.0 | 511033.5 | 0.7% | ok |
| followup_perm_tn_light_415_24d_contiguous_same_perm_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.tn_light_415_24d_contiguous_same_perm, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 65135757.0 | 1794977.0 | 1.5% | ok |
| followup_perm_tn_light_415_24d_contiguous_same_perm_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.tn_light_415_24d_contiguous_same_perm, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 66805929.0 | 1907867.5 | 1.6% | ok |
| followup_perm_rotation_6d_32_32_32_32_16_16_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.rotation_6d_32_32_32_32_16_16, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [32, 32, 32, 32, 16, 16], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 1311026445.0 | 19782110.0 | 1.1% | ok |
| followup_perm_rotation_6d_32_32_32_32_16_16_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.rotation_6d_32_32_32_32_16_16, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [32, 32, 32, 32, 16, 16], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 1270575389.0 | 12308924.5 | 1.1% | ok |
| followup_structural_extract_diagonal_direct-shared | — | #2038 #2228 | direct-shared | tenferro-rs | f64 | case_id=structural.extract_diagonal, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 61787174.0 | 567595.5 | 0.8% | ok |
| followup_structural_extract_diagonal_jax | — | #2038 #2228 | jax | jax-cpu | f64 | case_id=structural.extract_diagonal, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 69415616.0 | 2191827.5 | 1.6% | ok |
| followup_fft_irfft_direct-shared | — | #2039 #2230 #2228 | direct-shared | tenferro-rs | c32 | case_id=fft.irfft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [524289], 'dtype': 'c32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_fft_irfft_mkl-dfti | — | #2039 #2230 #2228 | mkl-dfti | mkl-dfti | c32 | case_id=fft.irfft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [524289], 'dtype': 'c32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_fft_rfft_direct-shared | — | #2039 #2230 #2228 | direct-shared | tenferro-rs | f32 | case_id=fft.rfft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'f32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_fft_rfft_mkl-dfti | — | #2039 #2230 #2228 | mkl-dfti | mkl-dfti | f32 | case_id=fft.rfft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'f32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_fft_fft_direct-shared | — | #2039 #2228 | direct-shared | tenferro-rs | c64 | case_id=fft.fft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_fft_fft_mkl-dfti | — | #2039 #2228 | mkl-dfti | mkl-dfti | c64 | case_id=fft.fft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_fft_ifft_direct-shared | — | #2039 #2228 | direct-shared | tenferro-rs | c32 | case_id=fft.ifft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'c32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_fft_ifft_mkl-dfti | — | #2039 #2228 | mkl-dfti | mkl-dfti | c32 | case_id=fft.ifft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'c32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_metadata_transpose_view_metadata | — | #2040 #1719 | metadata | tenferro-rs | f64 | case_id=metadata.transpose_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 8192 | 315.3 | 7.1 | 2.2% | ok |
| followup_metadata_transpose_view_julia-base | — | #2040 #1719 | julia-base | julia-base | f64 | case_id=metadata.transpose_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 1864135 | 0.7 | 0.0 | 3.7% | ok |
| followup_metadata_transpose_view_metadata-host-dyn | — | #2040 #1719 | metadata-host-dyn | tenferro-rs | f64 | case_id=metadata.transpose_view, rust_path=metadata-host-dyn, reference_path=julia-base, fixture={'input_shape': [2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 8192 | 383.1 | 3.6 | 1.9% | ok |
| followup_metadata_transpose_view_metadata-host-static | — | #2040 #1719 | metadata-host-static | tenferro-rs | f64 | case_id=metadata.transpose_view, rust_path=metadata-host-static, reference_path=julia-base, fixture={'input_shape': [2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 8192 | 317.7 | 2.4 | 1.2% | ok |
| followup_metadata_slice_view_metadata | — | #2040 #1719 | metadata | tenferro-rs | f64 | case_id=metadata.slice_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 8192 | 415.7 | 13.2 | 2.4% | ok |
| followup_metadata_slice_view_julia-base | — | #2040 #1719 | julia-base | julia-base | f64 | case_id=metadata.slice_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 16256 | 3.5 | 0.6 | 15.7% | NOISY |
| followup_metadata_slice_view_metadata-host-dyn | — | #2040 #1719 | metadata-host-dyn | tenferro-rs | f64 | case_id=metadata.slice_view, rust_path=metadata-host-dyn, reference_path=julia-base, fixture={'input_shape': [4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 4096 | 501.7 | 3.2 | 1.9% | ok |
| followup_metadata_slice_view_metadata-host-static | — | #2040 #1719 | metadata-host-static | tenferro-rs | f64 | case_id=metadata.slice_view, rust_path=metadata-host-static, reference_path=julia-base, fixture={'input_shape': [4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 8192 | 406.6 | 21.5 | 3.4% | ok |
| followup_metadata_reshape_view_metadata | — | #2040 #1719 | metadata | tenferro-rs | f64 | case_id=metadata.reshape_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [1024], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 8192 | 448.9 | 4.6 | 0.7% | ok |
| followup_metadata_reshape_view_julia-base | — | #2040 #1719 | julia-base | julia-base | f64 | case_id=metadata.reshape_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [1024], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 63550 | 8.8 | 1.5 | 32.8% | NOISY |
| followup_metadata_reshape_view_metadata-host-dyn | — | #2040 #1719 | metadata-host-dyn | tenferro-rs | f64 | case_id=metadata.reshape_view, rust_path=metadata-host-dyn, reference_path=julia-base, fixture={'input_shape': [1024], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 8192 | 500.9 | 6.8 | 1.5% | ok |
| followup_metadata_reshape_view_metadata-host-static | — | #2040 #1719 | metadata-host-static | tenferro-rs | f64 | case_id=metadata.reshape_view, rust_path=metadata-host-static, reference_path=julia-base, fixture={'input_shape': [1024], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 8192 | 469.3 | 3.7 | 0.7% | ok |
| typed_elemwise_f64_add_held_len16 | — | #2139 | tenferro | tenferro-rs | f64 | n=16, route=held | 1 | 2048 | 1017.8 | 18.3 | 3.7% | ok |
| typed_elemwise_f64_add_held_len16_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=16, route=held | 1 | 2048 | 1511.8 | 10.0 | 0.8% | ok |
| typed_elemwise_f64_add_into_held_len16 | — | #2139 | tenferro | tenferro-rs | f64 | n=16, route=into_held | 1 | 4096 | 840.9 | 6.6 | 1.2% | ok |
| typed_elemwise_f64_add_into_held_len16_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=16, route=into_held | 1 | 2048 | 1416.6 | 22.4 | 1.2% | ok |
| typed_elemwise_f64_add_held_len256 | — | #2139 | tenferro | tenferro-rs | f64 | n=256, route=held | 1 | 2048 | 1063.6 | 13.1 | 3.9% | ok |
| typed_elemwise_f64_add_held_len256_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=256, route=held | 1 | 2048 | 1610.4 | 22.7 | 2.0% | ok |
| typed_elemwise_f64_add_into_held_len256 | — | #2139 | tenferro | tenferro-rs | f64 | n=256, route=into_held | 1 | 4096 | 870.4 | 5.5 | 0.5% | ok |
| typed_elemwise_f64_add_into_held_len256_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=256, route=into_held | 1 | 2048 | 1472.5 | 4.2 | 1.0% | ok |
| typed_elemwise_f64_add_held_len4096 | — | #2139 | tenferro | tenferro-rs | f64 | n=4096, route=held | 1 | 256 | 2239.7 | 92.9 | 2.5% | ok |
| typed_elemwise_f64_add_held_len4096_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=4096, route=held | 1 | 1024 | 3583.5 | 149.9 | 4.4% | ok |
| typed_elemwise_f64_add_into_held_len4096 | — | #2139 | tenferro | tenferro-rs | f64 | n=4096, route=into_held | 1 | 2048 | 1903.3 | 7.3 | 0.4% | ok |
| typed_elemwise_f64_add_into_held_len4096_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=4096, route=into_held | 1 | 1024 | 2456.3 | 24.6 | 0.7% | ok |
| tiny_matmul_2x2_typed_held | — | #2139 | tenferro | tenferro-rs | f64 | n=2 | 1 | 2048 | 1331.3 | 5.3 | 2.5% | ok |
| tiny_matmul_2x2_typed_held_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=2 | 1 | 2048 | 1623.8 | 12.8 | 0.8% | ok |
| analytic_neg_f64_sweep_8MiB_t1 | — | #2139 | tenferro | tenferro-rs | f64 | n=1048576 | 1 | 2 | 356514.5 | 61655.5 | 14.8% | NOISY |
| analytic_neg_f64_sweep_8MiB_t1_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=1048576 | 1 | 8 | 2390453.5 | 26539.8 | 0.7% | ok |
| analytic_neg_f64_sweep_32MiB_t1 | — | #2139 | tenferro | tenferro-rs | f64 | n=4194304 | 1 | 1 | 2053646.0 | 46062.0 | 1.9% | ok |
| analytic_neg_f64_sweep_32MiB_t1_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=4194304 | 1 | 1 | 15401808.0 | 149770.0 | 0.8% | ok |
| gemm_bound_f64_t1_t8_scaling | — | #2141 | tenferro | tenferro-rs | f64 | n=1536 | 1 | 1 | 166890902.0 | 1567466.0 | 1.0% | ok |
| gemm_bound_f64_t1_t8_scaling_pytorch | — | #2141 | pytorch | pytorch-cpu | f64 | n=1536 | 1 | 1 | 157567492.0 | 878890.0 | 0.4% | ok |
| lu_batched_f64_factor_n8_b1024 | — | #2142 | tenferro | tenferro-rs | f64 | n=8, batch=1024, op=factor | 1 | 4 | 526352.8 | 3833.5 | 0.6% | ok |
| lu_batched_f64_factor_n8_b1024_host | — | #2142 | host | rust-loop | f64 | n=8, batch=1024, op=factor | 1 | 4 | 497641.8 | 3669.4 | 0.6% | ok |
| lu_batched_f64_solve_n8_b1024 | — | #2142 | tenferro | tenferro-rs | f64 | n=8, batch=1024, op=solve | 1 | 16 | 212822.1 | 2233.5 | 0.6% | ok |
| lu_batched_f64_solve_n8_b1024_pytorch | — | #2142 | pytorch | pytorch-cpu | f64 | n=8, batch=1024, op=solve | 1 | 16 | 168252.5 | 1512.5 | 2.7% | ok |
| lu_batched_f64_factor_n16_b1024 | — | #2142 | tenferro | tenferro-rs | f64 | n=16, batch=1024, op=factor | 1 | 2 | 1469295.5 | 15859.8 | 6.3% | ok |
| lu_batched_f64_factor_n16_b1024_host | — | #2142 | host | rust-loop | f64 | n=16, batch=1024, op=factor | 1 | 2 | 2091695.5 | 14327.0 | 0.5% | ok |
| lu_batched_f64_solve_n16_b1024 | — | #2142 | tenferro | tenferro-rs | f64 | n=16, batch=1024, op=solve | 1 | 4 | 561177.8 | 4978.0 | 1.4% | ok |
| lu_batched_f64_solve_n16_b1024_pytorch | — | #2142 | pytorch | pytorch-cpu | f64 | n=16, batch=1024, op=solve | 1 | 8 | 371459.2 | 3192.2 | 0.5% | ok |
| axpby_accum_strided_dest_f64_block | — | #2143 | tenferro | tenferro-rs | f64 | n=64 | 1 | 512 | 5716.3 | 69.6 | 1.0% | ok |
| axpby_accum_strided_dest_f64_block_host | — | #2143 | host | rust-loop | f64 | n=64 | 1 | 512 | 6285.0 | 40.0 | 0.6% | ok |
| eager_leaf_import_f32_variable_from_784x128 | — | #2771 | owned-import | tenferro-rs | f32 | rows=784, cols=128, op=variable_from | 1 | 1337 | 629.8 | 35.9 | 4.6% | ok |
| eager_leaf_import_f32_variable_from_784x128_payload-build | — | #2771 | payload-build | tenferro-rs | f32 | rows=784, cols=128, op=variable_from | 1 | 16 | 168270.9 | 2746.1 | 1.9% | ok |
| runtime_run_input_list_f64_run_in1_n8 | — | #2791 | run | tenferro-rs | f64 | n=8, inputs=1 | 1 | 2048 | 1577.5 | 7.6 | 0.5% | ok |
| runtime_run_input_list_f64_run_cached_in1_n8 | — | #2791 | run_cached | tenferro-rs | f64 | n=8, inputs=1 | 1 | 2048 | 1185.5 | 18.7 | 1.0% | ok |
| runtime_run_input_list_f64_run_in4_n8 | — | #2791 | run | tenferro-rs | f64 | n=8, inputs=4 | 1 | 512 | 5790.6 | 69.9 | 1.0% | ok |
| runtime_run_input_list_f64_run_cached_in4_n8 | — | #2791 | run_cached | tenferro-rs | f64 | n=8, inputs=4 | 1 | 512 | 4635.0 | 74.2 | 1.0% | ok |
| runtime_node_cost_f64_single_node_run_cached | — | #2834 | single_node | tenferro-rs | f64 | n=4096, nodes=1 | 1 | 128 | 12978.6 | 109.1 | 0.7% | ok |
| runtime_node_cost_f64_sin_chain_nodes200_run_cached | — | #2834 | chain | tenferro-rs | f64 | n=4096, nodes=200 | 1 | 1 | 2506704.0 | 8035.0 | 0.2% | ok |
| small_grad_qr_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=qr, n=4 | 1 | 64 | 52989.6 | 1074.5 | 1.1% | ok |
| small_grad_qr_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=qr, n=4 | 1 | 16 | 134606.9 | 1872.9 | 2.5% | ok |
| small_grad_qr_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=qr, n=16 | 1 | 32 | 68117.8 | 1065.1 | 2.4% | ok |
| small_grad_qr_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=qr, n=16 | 1 | 16 | 145762.2 | 3794.3 | 3.1% | ok |
| small_grad_eigh_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=eigh, n=4 | 1 | 32 | 64609.0 | 917.8 | 1.2% | ok |
| small_grad_eigh_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=eigh, n=4 | 1 | 16 | 140366.5 | 2811.2 | 2.1% | ok |
| small_grad_eigh_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=eigh, n=16 | 1 | 32 | 105817.6 | 614.1 | 1.4% | ok |
| small_grad_eigh_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=eigh, n=16 | 1 | 16 | 166156.8 | 2462.1 | 1.1% | ok |
| small_grad_lu_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=lu, n=4 | 1 | 128 | 25975.9 | 372.9 | 1.3% | ok |
| small_grad_lu_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=lu, n=4 | 1 | 16 | 145324.5 | 2146.5 | 1.9% | ok |
| small_grad_lu_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=lu, n=16 | 1 | 64 | 37511.0 | 850.8 | 14.4% | NOISY |
| small_grad_lu_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=lu, n=16 | 1 | 16 | 155799.8 | 3803.1 | 1.8% | ok |
| small_grad_svd_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=svd, n=4 | 1 | 32 | 90180.2 | 583.8 | 1.8% | ok |
| small_grad_svd_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=svd, n=4 | 1 | 16 | 183288.9 | 2312.2 | 1.3% | ok |
| small_grad_svd_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=svd, n=16 | 1 | 16 | 159551.9 | 1114.0 | 0.6% | ok |
| small_grad_svd_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=svd, n=16 | 1 | 16 | 232578.9 | 4662.2 | 1.3% | ok |
| small_grad_solve_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=solve, n=4 | 1 | 128 | 19912.8 | 260.7 | 1.4% | ok |
| small_grad_solve_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=solve, n=4 | 1 | 16 | 117880.6 | 3291.2 | 1.5% | ok |
| small_grad_solve_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=solve, n=16 | 1 | 64 | 30403.0 | 401.7 | 1.5% | ok |
| small_grad_solve_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=solve, n=16 | 1 | 16 | 131318.2 | 2190.0 | 1.4% | ok |
| fft_contiguous_axis_c64_fft-executor_n128 | contiguous_axis | #1765 | fft-executor | tenferro-rs | c64 | n=128, layout_class=contiguous_axis, axis=0 | 1 | 1 | 6643896.0 | 30728.0 | 0.9% | ok |
| fft_contiguous_axis_c64_pytorch_n128 | contiguous_axis | #1765 | pytorch | pytorch-cpu | c64 | n=128, layout_class=contiguous_axis, axis=2 | 1 | 1 | 21903337.0 | 105377.5 | 0.6% | ok |
| fft_strided_axis_c64_fft-executor_n128 | strided_axis | #1765 | fft-executor | tenferro-rs | c64 | n=128, layout_class=strided_axis, axis=2 | 1 | 1 | 24898109.0 | 343402.5 | 1.2% | ok |
| fft_strided_axis_c64_pytorch_n128 | strided_axis | #1765 | pytorch | pytorch-cpu | c64 | n=128, layout_class=strided_axis, axis=0 | 1 | 1 | 26920801.0 | 480162.5 | 1.6% | ok |
| degenerate_dot_hadamard_f64_dot-general-shared_n1024 | — | #2111 | dot-general-shared | tenferro-rs | f64 | form=hadamard, n=1024 | 1 | 2 | 510750.5 | 64618.2 | 10.3% | NOISY |
| degenerate_dot_hadamard_f64_pytorch_n1024 | — | #2111 | pytorch | pytorch-cpu | f64 | form=hadamard, n=1024 | 1 | 2 | 514908.0 | 39609.2 | 6.0% | ok |
| degenerate_dot_outer_f64_dot-general-shared_n1024 | — | #2111 | dot-general-shared | tenferro-rs | f64 | form=outer, n=1024 | 1 | 2 | 391577.5 | 4411.0 | 2.9% | ok |
| degenerate_dot_outer_f64_pytorch_n1024 | — | #2111 | pytorch | pytorch-cpu | f64 | form=outer, n=1024 | 1 | 8 | 2334500.1 | 42163.8 | 1.2% | ok |
| degenerate_dot_rank0_f64_dot-general-shared_n1024 | — | #2111 | dot-general-shared | tenferro-rs | f64 | form=rank0, n=1024 | 1 | 2 | 1822218.0 | 25417.2 | 1.1% | ok |
| degenerate_dot_rank0_f64_pytorch_n1024 | — | #2111 | pytorch | pytorch-cpu | f64 | form=rank0, n=1024 | 1 | 4 | 460153.5 | 68120.0 | 11.8% | NOISY |
| erased_add_f64_session-add_n256 | — | #1766 | session-add | tenferro-rs | f64 | n=256 | 1 | 2048 | 777.2 | 16.3 | 7.1% | ok |
| erased_add_f64_pytorch_n256 | — | #1766 | pytorch | pytorch-cpu | f64 | n=256 | 1 | 2048 | 1606.5 | 30.2 | 3.1% | ok |
| erased_add_f64_session-add_n4096 | — | #1766 | session-add | tenferro-rs | f64 | n=4096 | 1 | 256 | 1905.5 | 62.3 | 2.4% | ok |
| erased_add_f64_pytorch_n4096 | — | #1766 | pytorch | pytorch-cpu | f64 | n=4096 | 1 | 512 | 2696.3 | 35.6 | 4.3% | ok |
| erased_add_f64_session-add_n1048576 | — | #1766 | session-add | tenferro-rs | f64 | n=1048576 | 1 | 2 | 514567.5 | 56037.5 | 7.7% | ok |
| erased_add_f64_pytorch_n1048576 | — | #1766 | pytorch | pytorch-cpu | f64 | n=1048576 | 1 | 2 | 524952.0 | 25673.0 | 5.4% | ok |
| axpby_strided_source_f64_1024x1024_t1 | — | #2220 #2214 | strided-source | tenferro-rs | f64 | n=1024 | 1 | 2 | 2526302.0 | 370941.8 | 10.4% | NOISY |
| axpby_contiguous_source_f64_1024x1024_t1 | — | #2220 #2214 | contiguous-source | tenferro-rs | f64 | n=1024 | 1 | 4 | 558978.5 | 43131.9 | 7.0% | ok |
| axpby_strided_source_f64_1024x1024_host_t1 | — | #2220 #2214 | host | rust-loop | f64 | n=1024 | 1 | 2 | 1621949.5 | 95689.5 | 4.1% | ok |
| erased_construct_f64_col_n8 | — | #2177 | col-major | tenferro-rs | f64 | n=8, layout=col | 1 | 16384 | 98.1 | 0.9 | 30.1% | NOISY |
| erased_construct_f64_row_n8 | — | #2177 | row-major | tenferro-rs | f64 | n=8, layout=row | 1 | 8192 | 201.8 | 1.2 | 15.5% | NOISY |
| erased_construct_f64_col_n4096 | — | #2177 | col-major | tenferro-rs | f64 | n=4096, layout=col | 1 | 16384 | 233.2 | 3.8 | 1.6% | ok |
| erased_construct_f64_row_n4096 | — | #2177 | row-major | tenferro-rs | f64 | n=4096, layout=row | 1 | 128 | 17769.7 | 63.4 | 0.3% | ok |
| erased_construct_f64_col_n65536 | — | #2177 | col-major | tenferro-rs | f64 | n=65536, layout=col | 1 | 1024 | 99.4 | 0.6 | 6.8% | ok |
| erased_construct_f64_row_n65536 | — | #2177 | row-major | tenferro-rs | f64 | n=65536, layout=row | 1 | 8 | 302265.0 | 2387.6 | 0.6% | ok |
| eager_small_leaf_f64_eager-held-session | — | #1704 | eager-held-session | tenferro-rs | f64 | op=leaf | 1 | 4096 | 357.3 | 6.9 | 7.3% | ok |
| eager_small_add_f64_eager-held-session | — | #1667 | eager-held-session | tenferro-rs | f64 | op=add | 1 | 2048 | 797.4 | 15.4 | 2.6% | ok |
| eager_small_add_f64_pytorch | — | #1667 | pytorch | pytorch-cpu | f64 | op=add | 1 | 2048 | 1512.9 | 5.2 | 0.7% | ok |
| eager_small_gemm_f64_eager-held-session | — | #1904 | eager-held-session | tenferro-rs | f64 | op=gemm | 1 | 1024 | 1804.1 | 7.4 | 0.5% | ok |
| eager_small_gemm_f64_pytorch | — | #1904 | pytorch | pytorch-cpu | f64 | op=gemm | 1 | 2048 | 1710.4 | 16.6 | 1.7% | ok |
| trace_metadata_trace-fold_f32_1024x64_k50 | — | #2226 #2238 | trace-fold | tenferro-rs | f32 | rows=1024, cols=64, steps=50 | 1 | 1 | 5019335.0 | 29119.5 | 0.5% | ok |
| trace_metadata_trace-outputs_f32_1024x64_k50 | — | #2226 #2238 | trace-outputs | tenferro-rs | f32 | rows=1024, cols=64, steps=50 | 1 | 2 | 2679154.5 | 115074.5 | 5.2% | ok |
| trace_metadata_eager_f32_1024x64_k50 | — | #2226 #2238 | eager | tenferro-rs | f32 | rows=1024, cols=64, steps=50 | 1 | 1 | 5019015.0 | 18300.0 | 0.4% | ok |
| trace_metadata_pytorch_f32_1024x64_k50 | — | #2226 #2238 | pytorch | pytorch-cpu | f32 | rows=1024, cols=64, steps=50 | 1 | 1 | 2532255.0 | 23329.0 | 0.6% | ok |
| trace_metadata_fixed_neg_f32_8 | — | #2226 #2238 | trace-fold | tenferro-rs | f32 | rows=8, cols=1, steps=0 | 1 | 2048 | 1716.9 | 3.3 | 0.4% | ok |
| small_batched_matmul_c64_1x1_b256_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=1, batch=256, mode=overwrite | 1 | 2048 | 1283.4 | 4.5 | 0.9% | ok |
| small_batched_matmul_c64_1x1_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=1, batch=256, mode=overwrite | 1 | 16384 | 225.0 | 2.4 | 1.1% | ok |
| small_batched_matmul_c64_1x1_b256_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=1, batch=256, mode=accumulate | 1 | 2048 | 1397.8 | 1.8 | 0.2% | ok |
| small_batched_matmul_c64_1x1_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=1, batch=256, mode=accumulate | 1 | 8192 | 299.7 | 1.1 | 0.3% | ok |
| small_batched_matmul_c64_1x1_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=1, batch=4096, mode=overwrite | 1 | 1024 | 3354.9 | 16.5 | 0.3% | ok |
| small_batched_matmul_c64_1x1_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=1, batch=4096, mode=overwrite | 1 | 1024 | 3705.1 | 29.6 | 0.6% | ok |
| small_batched_matmul_c64_1x1_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=1, batch=4096, mode=accumulate | 1 | 512 | 5695.4 | 19.6 | 0.4% | ok |
| small_batched_matmul_c64_1x1_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=1, batch=4096, mode=accumulate | 1 | 512 | 4828.9 | 19.2 | 0.5% | ok |
| small_batched_matmul_c64_1x1_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=1, batch=32769, mode=overwrite | 1 | 64 | 23324.1 | 1552.7 | 11.5% | NOISY |
| small_batched_matmul_c64_1x1_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=1, batch=32769, mode=overwrite | 1 | 128 | 27465.0 | 216.1 | 0.8% | ok |
| small_batched_matmul_c64_1x1_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=1, batch=32769, mode=accumulate | 1 | 64 | 40440.8 | 261.4 | 0.7% | ok |
| small_batched_matmul_c64_1x1_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=1, batch=32769, mode=accumulate | 1 | 64 | 36695.2 | 383.9 | 2.9% | ok |
| small_batched_matmul_c64_2x2_b256_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=2, batch=256, mode=overwrite | 1 | 1024 | 2060.4 | 23.9 | 0.9% | ok |
| small_batched_matmul_c64_2x2_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=2, batch=256, mode=overwrite | 1 | 2048 | 1330.2 | 8.6 | 0.6% | ok |
| small_batched_matmul_c64_2x2_b256_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=2, batch=256, mode=accumulate | 1 | 1024 | 2266.6 | 8.9 | 0.6% | ok |
| small_batched_matmul_c64_2x2_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=2, batch=256, mode=accumulate | 1 | 2048 | 1612.9 | 15.8 | 4.7% | ok |
| small_batched_matmul_c64_2x2_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=2, batch=4096, mode=overwrite | 1 | 128 | 18797.3 | 287.3 | 1.6% | ok |
| small_batched_matmul_c64_2x2_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=2, batch=4096, mode=overwrite | 1 | 128 | 21121.3 | 255.9 | 0.8% | ok |
| small_batched_matmul_c64_2x2_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=2, batch=4096, mode=accumulate | 1 | 128 | 21559.7 | 152.7 | 0.7% | ok |
| small_batched_matmul_c64_2x2_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=2, batch=4096, mode=accumulate | 1 | 128 | 25535.9 | 227.7 | 0.6% | ok |
| small_batched_matmul_c64_3x3_b256_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=3, batch=256, mode=overwrite | 1 | 256 | 8182.1 | 51.0 | 0.6% | ok |
| small_batched_matmul_c64_3x3_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=3, batch=256, mode=overwrite | 1 | 512 | 4174.8 | 36.3 | 0.5% | ok |
| small_batched_matmul_c64_3x3_b256_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=3, batch=256, mode=accumulate | 1 | 256 | 8524.8 | 22.6 | 0.5% | ok |
| small_batched_matmul_c64_3x3_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=3, batch=256, mode=accumulate | 1 | 512 | 4775.1 | 33.9 | 0.6% | ok |
| small_batched_matmul_c64_4x4_b256_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=4, batch=256, mode=overwrite | 1 | 128 | 18368.3 | 119.3 | 0.6% | ok |
| small_batched_matmul_c64_4x4_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=4, batch=256, mode=overwrite | 1 | 256 | 10755.6 | 42.0 | 0.5% | ok |
| small_batched_matmul_c64_4x4_b256_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=4, batch=256, mode=accumulate | 1 | 128 | 18196.5 | 139.8 | 0.8% | ok |
| small_batched_matmul_c64_4x4_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=4, batch=256, mode=accumulate | 1 | 256 | 12503.5 | 102.0 | 0.5% | ok |
| small_batched_matmul_c64_5x5_b256_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=5, batch=256, mode=overwrite | 1 | 64 | 35066.4 | 121.2 | 0.6% | ok |
| small_batched_matmul_c64_5x5_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=5, batch=256, mode=overwrite | 1 | 128 | 26134.3 | 75.0 | 0.9% | ok |
| small_batched_matmul_c64_5x5_b256_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=5, batch=256, mode=accumulate | 1 | 64 | 34426.2 | 408.7 | 0.7% | ok |
| small_batched_matmul_c64_5x5_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=5, batch=256, mode=accumulate | 1 | 128 | 28139.0 | 299.7 | 0.7% | ok |
| small_batched_matmul_f64_1x1_b256_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=1, batch=256, mode=overwrite | 1 | 2048 | 1262.4 | 11.5 | 1.0% | ok |
| small_batched_matmul_f64_1x1_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=1, batch=256, mode=overwrite | 1 | 65536 | 58.6 | 0.5 | 0.6% | ok |
| small_batched_matmul_f64_1x1_b256_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=1, batch=256, mode=accumulate | 1 | 2048 | 1163.9 | 6.0 | 0.4% | ok |
| small_batched_matmul_f64_1x1_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=1, batch=256, mode=accumulate | 1 | 32768 | 77.2 | 0.4 | 0.7% | ok |
| small_batched_matmul_f64_1x1_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=1, batch=4096, mode=overwrite | 1 | 1024 | 2264.1 | 11.7 | 0.5% | ok |
| small_batched_matmul_f64_1x1_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=1, batch=4096, mode=overwrite | 1 | 2048 | 1150.0 | 3.3 | 0.7% | ok |
| small_batched_matmul_f64_1x1_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=1, batch=4096, mode=accumulate | 1 | 1024 | 2128.5 | 23.8 | 4.8% | ok |
| small_batched_matmul_f64_1x1_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=1, batch=4096, mode=accumulate | 1 | 2048 | 1278.9 | 13.7 | 0.7% | ok |
| small_batched_matmul_f64_1x1_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=1, batch=32769, mode=overwrite | 1 | 128 | 12234.0 | 1734.5 | 14.2% | NOISY |
| small_batched_matmul_f64_1x1_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=1, batch=32769, mode=overwrite | 1 | 256 | 9418.0 | 217.7 | 1.4% | ok |
| small_batched_matmul_f64_1x1_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=1, batch=32769, mode=accumulate | 1 | 256 | 11515.5 | 170.3 | 0.9% | ok |
| small_batched_matmul_f64_1x1_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=1, batch=32769, mode=accumulate | 1 | 256 | 10566.7 | 88.0 | 0.7% | ok |
| small_batched_matmul_f64_2x2_b256_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=2, batch=256, mode=overwrite | 1 | 2048 | 1420.4 | 9.5 | 1.0% | ok |
| small_batched_matmul_f64_2x2_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=2, batch=256, mode=overwrite | 1 | 8192 | 439.9 | 1.4 | 0.7% | ok |
| small_batched_matmul_f64_2x2_b256_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=2, batch=256, mode=accumulate | 1 | 2048 | 1530.0 | 7.7 | 0.6% | ok |
| small_batched_matmul_f64_2x2_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=2, batch=256, mode=accumulate | 1 | 4096 | 598.6 | 4.3 | 0.5% | ok |
| small_batched_matmul_f64_2x2_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=2, batch=4096, mode=overwrite | 1 | 512 | 7363.4 | 82.4 | 2.2% | ok |
| small_batched_matmul_f64_2x2_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=2, batch=4096, mode=overwrite | 1 | 512 | 7130.0 | 42.1 | 0.4% | ok |
| small_batched_matmul_f64_2x2_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=2, batch=4096, mode=accumulate | 1 | 256 | 8469.9 | 65.5 | 1.3% | ok |
| small_batched_matmul_f64_2x2_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=2, batch=4096, mode=accumulate | 1 | 256 | 9502.8 | 65.1 | 0.7% | ok |
| small_batched_matmul_f64_3x3_b256_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=3, batch=256, mode=overwrite | 1 | 1024 | 2275.8 | 13.0 | 0.5% | ok |
| small_batched_matmul_f64_3x3_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=3, batch=256, mode=overwrite | 1 | 2048 | 1222.7 | 4.1 | 4.1% | ok |
| small_batched_matmul_f64_3x3_b256_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=3, batch=256, mode=accumulate | 1 | 1024 | 2521.8 | 14.4 | 0.7% | ok |
| small_batched_matmul_f64_3x3_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=3, batch=256, mode=accumulate | 1 | 2048 | 1538.1 | 5.0 | 0.4% | ok |
| small_batched_matmul_f64_4x4_b256_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=4, batch=256, mode=overwrite | 1 | 512 | 6600.2 | 49.5 | 0.5% | ok |
| small_batched_matmul_f64_4x4_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=4, batch=256, mode=overwrite | 1 | 1024 | 2775.8 | 24.8 | 0.5% | ok |
| small_batched_matmul_f64_4x4_b256_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=4, batch=256, mode=accumulate | 1 | 512 | 7552.9 | 69.0 | 1.3% | ok |
| small_batched_matmul_f64_4x4_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=4, batch=256, mode=accumulate | 1 | 1024 | 3411.4 | 16.2 | 0.4% | ok |
| small_batched_matmul_f64_5x5_b256_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=5, batch=256, mode=overwrite | 1 | 256 | 9692.1 | 90.4 | 0.9% | ok |
| small_batched_matmul_f64_5x5_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=5, batch=256, mode=overwrite | 1 | 512 | 5407.3 | 22.9 | 3.7% | ok |
| small_batched_matmul_f64_5x5_b256_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=5, batch=256, mode=accumulate | 1 | 256 | 11538.0 | 111.6 | 0.6% | ok |
| small_batched_matmul_f64_5x5_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=5, batch=256, mode=accumulate | 1 | 512 | 6334.3 | 14.5 | 0.3% | ok |
| dot_general_l1_f32_mm16_t1 | — | #2764 #2979 #2964 #2922 | dot-general-into | tenferro-rs | f32 | n=16 | 1 | 8192 | 315.4 | 2.7 | 0.5% | ok |
| dot_general_l1_f32_mm16_t1_pytorch | — | #2764 #2979 #2964 #2922 | pytorch | pytorch-cpu | f32 | n=16 | 1 | 2048 | 1690.4 | 13.5 | 1.5% | ok |
| dot_general_l1_c32_mm16_t1 | — | #2764 #2979 #2964 #2922 | dot-general-into | tenferro-rs | c32 | n=16 | 1 | 4096 | 916.8 | 3.4 | 0.3% | ok |
| dot_general_l1_c32_mm16_t1_pytorch | — | #2764 #2979 #2964 #2922 | pytorch | pytorch-cpu | c32 | n=16 | 1 | 1024 | 1943.6 | 12.2 | 0.4% | ok |
| two_operand_einsum_f64_2x2_string | — | #2325 #2324 | string | tenferro-rs | f64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 512 | 3331.9 | 13.7 | 15.9% | NOISY |
| two_operand_einsum_f64_2x2_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | f64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 512 | 2454.4 | 120.6 | 20.0% | NOISY |
| two_operand_einsum_f64_2x2_prepared | — | #2325 #2324 | prepared | tenferro-rs | f64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 1024 | 2201.3 | 27.5 | 10.7% | NOISY |
| two_operand_einsum_f64_2x2_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | f64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 1024 | 1803.5 | 20.9 | 16.0% | NOISY |
| two_operand_einsum_f64_2x2_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | f64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 256 | 12577.2 | 215.4 | 1.2% | ok |
| two_operand_einsum_f64_16x16_string | — | #2325 #2324 | string | tenferro-rs | f64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 512 | 3973.4 | 33.9 | 9.8% | ok |
| two_operand_einsum_f64_16x16_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | f64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 512 | 2986.1 | 55.6 | 16.3% | NOISY |
| two_operand_einsum_f64_16x16_prepared | — | #2325 #2324 | prepared | tenferro-rs | f64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 512 | 2700.9 | 58.9 | 16.9% | NOISY |
| two_operand_einsum_f64_16x16_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | f64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 512 | 2389.0 | 101.6 | 19.6% | NOISY |
| two_operand_einsum_f64_16x16_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | f64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 128 | 14003.7 | 446.7 | 1.8% | ok |
| two_operand_einsum_c64_2x2_string | — | #2325 #2324 | string | tenferro-rs | c64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 512 | 3442.0 | 26.3 | 15.3% | NOISY |
| two_operand_einsum_c64_2x2_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | c64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 512 | 2508.2 | 51.6 | 20.0% | NOISY |
| two_operand_einsum_c64_2x2_prepared | — | #2325 #2324 | prepared | tenferro-rs | c64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 1024 | 2117.0 | 10.8 | 10.7% | NOISY |
| two_operand_einsum_c64_2x2_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | c64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 1024 | 1858.6 | 16.5 | 15.7% | NOISY |
| two_operand_einsum_c64_2x2_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | c64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 256 | 12431.6 | 119.5 | 0.8% | ok |
| two_operand_einsum_c64_16x16_string | — | #2325 #2324 | string | tenferro-rs | c64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 256 | 4522.9 | 124.1 | 17.8% | NOISY |
| two_operand_einsum_c64_16x16_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | c64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 512 | 3567.1 | 33.5 | 10.4% | NOISY |
| two_operand_einsum_c64_16x16_prepared | — | #2325 #2324 | prepared | tenferro-rs | c64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 512 | 3229.0 | 29.9 | 14.1% | NOISY |
| two_operand_einsum_c64_16x16_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | c64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 512 | 2982.1 | 52.4 | 14.5% | NOISY |
| two_operand_einsum_c64_16x16_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | c64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 128 | 14629.1 | 336.9 | 1.7% | ok |
| two_operand_einsum_f64_abc_cef_abef_string | — | #2325 #2324 | string | tenferro-rs | f64 | m=8, k=2, n=16, format=abc,cef->abef | 4 | 512 | 3983.1 | 39.3 | 10.2% | NOISY |
| two_operand_einsum_f64_abc_cef_abef_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | f64 | m=8, k=2, n=16, format=abc,cef->abef | 4 | 512 | 3767.1 | 1611.0 | 27.5% | NOISY |
| two_operand_einsum_f64_abc_cef_abef_prepared | — | #2325 #2324 | prepared | tenferro-rs | f64 | m=8, k=2, n=16, format=abc,cef->abef | 4 | 512 | 2443.7 | 71.6 | 18.4% | NOISY |
| two_operand_einsum_f64_abc_cef_abef_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | f64 | m=8, k=2, n=16, format=abc,cef->abef | 4 | 1024 | 2067.1 | 10.6 | 6.6% | ok |
| two_operand_einsum_f64_abc_cef_abef_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | f64 | m=8, k=2, n=16, format=abc,cef->abef | 4 | 256 | 15069.2 | 168.8 | 1.1% | ok |
| thin_c64_gemm_8x141_141x282_t4 | — | #2524 #2416 #1099 | dot-general | tenferro-rs | c64 | m=8, k=141, n=282 | 4 | 32 | 95883.7 | 5505.3 | 85.6% | NOISY |
| thin_c64_gemm_8x141_141x282_t4_pytorch | — | #2524 #2416 #1099 | pytorch | pytorch-cpu | c64 | m=8, k=141, n=282 | 4 | 32 | 61954.3 | 2584.0 | 3.1% | ok |
| decode_proj_f32_eager-shared_in1024_out1024_len8 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=1024, len=8 | 4 | 16 | 149800.1 | 1754.5 | 1.0% | ok |
| decode_proj_f32_faer-direct_in1024_out1024_len8 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=1024, len=8 | 4 | 16 | 154550.8 | 1071.4 | 2.0% | ok |
| decode_proj_f32_host-sgemm_in1024_out1024_len8 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=1024, len=8 | 4 | 8 | 498664.8 | 30348.6 | 3.2% | ok |
| decode_proj_f32_pytorch_in1024_out1024_len8 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=1024, len=8 | 4 | 8 | 369351.8 | 10875.9 | 2.6% | ok |
| decode_proj_f32_eager-shared_in1024_out1024_len64 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=1024, len=64 | 4 | 4 | 792389.0 | 4792.8 | 0.6% | ok |
| decode_proj_f32_faer-direct_in1024_out1024_len64 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=1024, len=64 | 4 | 4 | 765128.0 | 4022.5 | 0.7% | ok |
| decode_proj_f32_host-sgemm_in1024_out1024_len64 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=1024, len=64 | 4 | 2 | 1137812.5 | 16133.0 | 1.0% | ok |
| decode_proj_f32_pytorch_in1024_out1024_len64 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=1024, len=64 | 4 | 2 | 1284822.0 | 20570.8 | 1.6% | ok |
| decode_proj_f32_eager-shared_in1024_out1024_len512 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=1024, len=512 | 4 | 1 | 5695309.0 | 40485.0 | 1.0% | ok |
| decode_proj_f32_faer-direct_in1024_out1024_len512 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=1024, len=512 | 4 | 1 | 5690089.0 | 23588.5 | 0.4% | ok |
| decode_proj_f32_host-sgemm_in1024_out1024_len512 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=1024, len=512 | 4 | 1 | 6520050.0 | 73628.0 | 4.0% | ok |
| decode_proj_f32_pytorch_in1024_out1024_len512 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=1024, len=512 | 4 | 1 | 7994152.0 | 61775.5 | 18.5% | NOISY |
| decode_proj_f32_eager-shared_in1024_out4096_len8 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=4096, len=8 | 4 | 4 | 546160.8 | 7566.8 | 0.9% | ok |
| decode_proj_f32_faer-direct_in1024_out4096_len8 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=4096, len=8 | 4 | 4 | 572119.5 | 10042.6 | 13.2% | NOISY |
| decode_proj_f32_host-sgemm_in1024_out4096_len8 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=4096, len=8 | 4 | 1 | 2135772.0 | 125359.0 | 3.0% | ok |
| decode_proj_f32_pytorch_in1024_out4096_len8 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=4096, len=8 | 4 | 2 | 1607204.0 | 44543.5 | 2.3% | ok |
| decode_proj_f32_eager-shared_in1024_out4096_len64 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=4096, len=64 | 4 | 1 | 2903637.0 | 32605.5 | 0.7% | ok |
| decode_proj_f32_faer-direct_in1024_out4096_len64 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=4096, len=64 | 4 | 1 | 2849787.0 | 10039.0 | 0.4% | ok |
| decode_proj_f32_host-sgemm_in1024_out4096_len64 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=4096, len=64 | 4 | 1 | 4711527.0 | 200009.0 | 2.4% | ok |
| decode_proj_f32_pytorch_in1024_out4096_len64 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=4096, len=64 | 4 | 1 | 4713690.0 | 75306.0 | 1.1% | ok |
| decode_proj_f32_eager-shared_in1024_out4096_len512 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=4096, len=512 | 4 | 1 | 22367638.0 | 140137.0 | 5.3% | ok |
| decode_proj_f32_faer-direct_in1024_out4096_len512 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=4096, len=512 | 4 | 1 | 22452355.0 | 108934.5 | 1.3% | ok |
| decode_proj_f32_host-sgemm_in1024_out4096_len512 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=4096, len=512 | 4 | 1 | 26905059.0 | 482016.0 | 11.4% | NOISY |
| decode_proj_f32_pytorch_in1024_out4096_len512 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=4096, len=512 | 4 | 1 | 30572655.0 | 1064664.5 | 3.0% | ok |
| decode_proj_view_operand_f32_prepared_in1024_out1024_len8_t4 | — | #2216 | prepared-view | tenferro-rs | f32 | in=1024, out=1024, len=8 | 4 | 16 | 220010.0 | 3678.2 | 2.5% | ok |
| decode_proj_contiguous_operand_f32_prepared_in1024_out1024_len8_t4 | — | #2216 | prepared-contiguous | tenferro-rs | f32 | in=1024, out=1024, len=8 | 4 | 16 | 149522.0 | 2070.8 | 2.1% | ok |
| decode_proj_view_operand_f32_pytorch_in1024_out1024_len8_t4 | — | #2216 | pytorch | pytorch-cpu | f32 | in=1024, out=1024, len=8 | 4 | 8 | 366701.6 | 16400.6 | 2.6% | ok |
| gemm_c64_mm256_t1 | — | #1900 | dot-general-shared | tenferro-rs | c64 | n=256 | 4 | 1 | 2843495.0 | 15318.5 | 0.5% | ok |
| gemm_f64_mm256_t1 | — | #1900 | dot-general-shared | tenferro-rs | f64 | n=256 | 4 | 4 | 714483.0 | 3604.1 | 0.4% | ok |
| conj_dot_f64_dot-general-rank1_len100 | — | #1615 | dot-general-rank1 | tenferro-rs | f64 | len=100 | 4 | 1024 | 1949.2 | 12.5 | 13.9% | NOISY |
| conj_dot_f64_portable-loop_len100 | — | #1615 | portable-loop | rust-loop | f64 | len=100 | 4 | 32768 | 75.3 | 0.5 | 1.2% | ok |
| conj_dot_f64_pytorch-vdot_len100 | — | #1615 | pytorch-vdot | pytorch-cpu | f64 | len=100 | 4 | 2048 | 1348.5 | 3.8 | 0.9% | ok |
| conj_dot_f64_dot-general-rank1_len10000 | — | #1615 | dot-general-rank1 | tenferro-rs | f64 | len=10000 | 4 | 512 | 3776.2 | 40.8 | 10.9% | NOISY |
| conj_dot_f64_portable-loop_len10000 | — | #1615 | portable-loop | rust-loop | f64 | len=10000 | 4 | 256 | 9339.2 | 56.1 | 0.5% | ok |
| conj_dot_f64_pytorch-vdot_len10000 | — | #1615 | pytorch-vdot | pytorch-cpu | f64 | len=10000 | 4 | 512 | 4536.5 | 307.5 | 5.7% | ok |
| conj_dot_f64_dot-general-rank1_len1000000 | — | #1615 | dot-general-rank1 | tenferro-rs | f64 | len=1000000 | 4 | 8 | 167930.0 | 60868.1 | 31.1% | NOISY |
| conj_dot_f64_portable-loop_len1000000 | — | #1615 | portable-loop | rust-loop | f64 | len=1000000 | 4 | 4 | 942356.2 | 4831.6 | 0.3% | ok |
| conj_dot_f64_pytorch-vdot_len1000000 | — | #1615 | pytorch-vdot | pytorch-cpu | f64 | len=1000000 | 4 | 16 | 111153.0 | 10933.9 | 24.5% | NOISY |
| conj_dot_c64_dot-general-rank1_len100 | — | #1615 | dot-general-rank1 | tenferro-rs | c64 | len=100 | 4 | 1024 | 1948.6 | 24.3 | 13.5% | NOISY |
| conj_dot_c64_portable-loop_len100 | — | #1615 | portable-loop | rust-loop | c64 | len=100 | 4 | 32768 | 105.3 | 1.1 | 2.0% | ok |
| conj_dot_c64_pytorch-vdot_len100 | — | #1615 | pytorch-vdot | pytorch-cpu | c64 | len=100 | 4 | 2048 | 1267.3 | 7.5 | 245.9% | NOISY |
| conj_dot_c64_dot-general-rank1_len10000 | — | #1615 | dot-general-rank1 | tenferro-rs | c64 | len=10000 | 4 | 128 | 11841.8 | 425.5 | 16.3% | NOISY |
| conj_dot_c64_portable-loop_len10000 | — | #1615 | portable-loop | rust-loop | c64 | len=10000 | 4 | 256 | 9445.6 | 89.5 | 0.7% | ok |
| conj_dot_c64_pytorch-vdot_len10000 | — | #1615 | pytorch-vdot | pytorch-cpu | c64 | len=10000 | 4 | 512 | 6808.3 | 35.8 | 0.5% | ok |
| conj_dot_c64_dot-general-rank1_len1000000 | — | #1615 | dot-general-rank1 | tenferro-rs | c64 | len=1000000 | 4 | 4 | 533465.8 | 9006.9 | 3.8% | ok |
| conj_dot_c64_portable-loop_len1000000 | — | #1615 | portable-loop | rust-loop | c64 | len=1000000 | 4 | 2 | 1082936.5 | 22171.5 | 1.8% | ok |
| conj_dot_c64_pytorch-vdot_len1000000 | — | #1615 | pytorch-vdot | pytorch-cpu | c64 | len=1000000 | 4 | 8 | 368746.2 | 16740.7 | 5.6% | ok |
| small_solve_f64_solve-loop_k16_b64 | — | #2007 #1878 | solve-loop | tenferro-rs | f64 | k=16, batch=64 | 4 | 4 | 326280.5 | 2598.6 | 14.7% | NOISY |
| small_solve_f64_triangular-solve-loop_k16_b64 | — | #2007 #1878 | triangular-solve-loop | tenferro-rs | f64 | k=16, batch=64 | 4 | 8 | 171464.5 | 3419.6 | 14.1% | NOISY |
| small_solve_f64_solve-batched_k16_b64 | — | #2007 #1878 | solve-batched | tenferro-rs | f64 | k=16, batch=64 | 4 | 16 | 98520.6 | 787.4 | 0.7% | ok |
| small_solve_f64_pytorch-solve-batched_k16_b64 | — | #2007 #1878 | pytorch-solve-batched | pytorch-cpu | f64 | k=16, batch=64 | 4 | 8 | 260086.8 | 3087.6 | 3.9% | ok |
| small_solve_f64_pytorch-solve-triangular-batched_k16_b64 | — | #2007 #1878 | pytorch-solve-triangular-batched | pytorch-cpu | f64 | k=16, batch=64 | 4 | 32 | 71028.8 | 682.2 | 6.4% | ok |
| small_solve_f64_solve-loop_k64_b64 | — | #2007 #1878 | solve-loop | tenferro-rs | f64 | k=64, batch=64 | 4 | 1 | 3692960.0 | 44639.0 | 1.2% | ok |
| small_solve_f64_triangular-solve-loop_k64_b64 | — | #2007 #1878 | triangular-solve-loop | tenferro-rs | f64 | k=64, batch=64 | 4 | 2 | 1897420.5 | 11621.0 | 5.5% | ok |
| small_solve_f64_solve-batched_k64_b64 | — | #2007 #1878 | solve-batched | tenferro-rs | f64 | k=64, batch=64 | 4 | 2 | 1453289.5 | 17282.2 | 0.7% | ok |
| small_solve_f64_pytorch-solve-batched_k64_b64 | — | #2007 #1878 | pytorch-solve-batched | pytorch-cpu | f64 | k=64, batch=64 | 4 | 1 | 3267274.0 | 26815.5 | 0.7% | ok |
| small_solve_f64_pytorch-solve-triangular-batched_k64_b64 | — | #2007 #1878 | pytorch-solve-triangular-batched | pytorch-cpu | f64 | k=64, batch=64 | 4 | 4 | 924176.8 | 23938.6 | 1.5% | ok |
| tanh_chain_f32_compiled-prepared_k10_1024x64 | — | #1990 | compiled-prepared | tenferro-rs | f32 | rows=1024, cols=64, chain=10 | 4 | 4 | 684656.0 | 3726.9 | 3.6% | ok |
| tanh_chain_f32_eager-shared_k10_1024x64 | — | #1990 | eager-shared | tenferro-rs | f32 | rows=1024, cols=64, chain=10 | 4 | 2 | 977419.0 | 4177.8 | 0.4% | ok |
| tanh_chain_f32_compiled-prepared_k100_1024x64 | — | #1990 | compiled-prepared | tenferro-rs | f32 | rows=1024, cols=64, chain=100 | 4 | 1 | 6643761.0 | 19581.5 | 0.3% | ok |
| tanh_chain_f32_eager-shared_k100_1024x64 | — | #1990 | eager-shared | tenferro-rs | f32 | rows=1024, cols=64, chain=100 | 4 | 1 | 9626903.0 | 127052.0 | 0.7% | ok |
| tanh_chain_f32_compiled-prepared_k200_1024x64 | — | #1990 | compiled-prepared | tenferro-rs | f32 | rows=1024, cols=64, chain=200 | 4 | 1 | 13268568.0 | 63694.0 | 22.4% | NOISY |
| tanh_chain_f32_eager-shared_k200_1024x64 | — | #1990 | eager-shared | tenferro-rs | f32 | rows=1024, cols=64, chain=200 | 4 | 1 | 19274035.0 | 116067.5 | 1.0% | ok |
| layer_norm_f32_eager-composed_d1024_len8_b1 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=layer_norm, d=1024, len=8, batch=1 | 4 | 32 | 35753.2 | 1830.1 | 19.1% | NOISY |
| layer_norm_f32_pytorch-fused_d1024_len8_b1 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=layer_norm, d=1024, len=8, batch=1 | 4 | 256 | 8875.0 | 80.5 | 0.9% | ok |
| layer_norm_f32_eager-single-call_d1024_len8_b1 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=layer_norm, d=1024, len=8, batch=1 | 4 | 128 | 6113.6 | 1894.1 | 14.0% | NOISY |
| layer_norm_f32_eager-composed_d1024_len8_b8 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=layer_norm, d=1024, len=8, batch=8 | 4 | 8 | 209017.4 | 4999.3 | 2.4% | ok |
| layer_norm_f32_pytorch-fused_d1024_len8_b8 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=layer_norm, d=1024, len=8, batch=8 | 4 | 128 | 18158.8 | 685.7 | 5.9% | ok |
| layer_norm_f32_eager-single-call_d1024_len8_b8 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=layer_norm, d=1024, len=8, batch=8 | 4 | 32 | 38080.3 | 1153.1 | 2.1% | ok |
| layer_norm_f32_eager-composed_d1024_len64_b1 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=layer_norm, d=1024, len=64, batch=1 | 4 | 8 | 210569.0 | 3948.1 | 2.2% | ok |
| layer_norm_f32_pytorch-fused_d1024_len64_b1 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=layer_norm, d=1024, len=64, batch=1 | 4 | 128 | 17884.0 | 378.8 | 1.6% | ok |
| layer_norm_f32_eager-single-call_d1024_len64_b1 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=layer_norm, d=1024, len=64, batch=1 | 4 | 16 | 38415.1 | 1255.2 | 2.7% | ok |
| layer_norm_f32_eager-composed_d1024_len64_b8 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=layer_norm, d=1024, len=64, batch=8 | 4 | 2 | 548246.0 | 19985.2 | 5.1% | ok |
| layer_norm_f32_pytorch-fused_d1024_len64_b8 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=layer_norm, d=1024, len=64, batch=8 | 4 | 16 | 88022.2 | 2919.5 | 2.5% | ok |
| layer_norm_f32_eager-single-call_d1024_len64_b8 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=layer_norm, d=1024, len=64, batch=8 | 4 | 8 | 107395.9 | 1142.8 | 1.9% | ok |
| rms_norm_f32_eager-composed_d1024_len8_b1 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=rms_norm, d=1024, len=8, batch=1 | 4 | 64 | 17957.4 | 238.3 | 18.8% | NOISY |
| rms_norm_f32_pytorch-fused_d1024_len8_b1 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=rms_norm, d=1024, len=8, batch=1 | 4 | 128 | 19461.6 | 496.9 | 1.9% | ok |
| rms_norm_f32_eager-single-call_d1024_len8_b1 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=rms_norm, d=1024, len=8, batch=1 | 4 | 256 | 4182.0 | 62.2 | 10.6% | NOISY |
| rms_norm_f32_eager-composed_d1024_len8_b8 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=rms_norm, d=1024, len=8, batch=8 | 4 | 16 | 102738.5 | 3800.6 | 3.2% | ok |
| rms_norm_f32_pytorch-fused_d1024_len8_b8 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=rms_norm, d=1024, len=8, batch=8 | 4 | 64 | 58856.8 | 487.6 | 1.0% | ok |
| rms_norm_f32_eager-single-call_d1024_len8_b8 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=rms_norm, d=1024, len=8, batch=8 | 4 | 32 | 27904.4 | 213.7 | 1.5% | ok |
| rms_norm_f32_eager-composed_d1024_len64_b1 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=rms_norm, d=1024, len=64, batch=1 | 4 | 16 | 99189.3 | 3562.9 | 2.2% | ok |
| rms_norm_f32_pytorch-fused_d1024_len64_b1 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=rms_norm, d=1024, len=64, batch=1 | 4 | 64 | 58705.0 | 1239.6 | 3.1% | ok |
| rms_norm_f32_eager-single-call_d1024_len64_b1 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=rms_norm, d=1024, len=64, batch=1 | 4 | 32 | 28103.2 | 320.8 | 0.9% | ok |
| rms_norm_f32_eager-composed_d1024_len64_b8 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=rms_norm, d=1024, len=64, batch=8 | 4 | 4 | 273531.8 | 8272.9 | 7.0% | ok |
| rms_norm_f32_pytorch-fused_d1024_len64_b8 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=rms_norm, d=1024, len=64, batch=8 | 4 | 16 | 544155.1 | 29001.5 | 18.2% | NOISY |
| rms_norm_f32_eager-single-call_d1024_len64_b8 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=rms_norm, d=1024, len=64, batch=8 | 4 | 8 | 69134.2 | 1930.4 | 6.3% | ok |
| small_contraction_abcd-dbef-acef_f64_shared-session-default-pool_d4 | — | #1885 #1897 #1901 | shared-session-default-pool | tenferro-rs | f64 | extent=4 | 4 | 256 | 5014.1 | 105.1 | 19.1% | NOISY |
| activation_erf_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=erf, rows=1024, cols=64 | 4 | 16 | 170615.3 | 1014.7 | 0.6% | ok |
| activation_erf_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=erf, rows=1024, cols=64 | 4 | 16 | 168950.9 | 1150.3 | 1.7% | ok |
| activation_erf_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=erf, rows=1024, cols=64 | 4 | 1 | 51186.0 | 433962.0 | 188.1% | NOISY |
| activation_sigmoid_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=sigmoid, rows=1024, cols=64 | 4 | 64 | 36598.4 | 353.6 | 0.6% | ok |
| activation_sigmoid_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=sigmoid, rows=1024, cols=64 | 4 | 64 | 35943.8 | 229.7 | 0.4% | ok |
| activation_sigmoid_f32_eager-composed_1024x64 | — | #1975 #2069 #2032 | eager-composed | tenferro-rs | f32 | op=sigmoid, rows=1024, cols=64 | 4 | 16 | 104546.8 | 4979.7 | 6.6% | ok |
| activation_sigmoid_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=sigmoid, rows=1024, cols=64 | 4 | 32 | 110373.0 | 2473.8 | 85.9% | NOISY |
| activation_silu_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=silu, rows=1024, cols=64 | 4 | 64 | 37741.2 | 201.4 | 0.4% | ok |
| activation_silu_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=silu, rows=1024, cols=64 | 4 | 64 | 37034.4 | 229.3 | 4.4% | ok |
| activation_silu_f32_eager-composed_1024x64 | — | #1975 #2069 #2032 | eager-composed | tenferro-rs | f32 | op=silu, rows=1024, cols=64 | 4 | 16 | 123150.3 | 1160.9 | 8.2% | ok |
| activation_silu_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=silu, rows=1024, cols=64 | 4 | 1 | 56976.0 | 1277.5 | 203.4% | NOISY |
| activation_softplus_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=softplus, rows=1024, cols=64 | 4 | 32 | 84784.5 | 308.8 | 0.6% | ok |
| activation_softplus_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=softplus, rows=1024, cols=64 | 4 | 16 | 84909.4 | 647.8 | 20.8% | NOISY |
| activation_softplus_f32_eager-composed_1024x64 | — | #1975 #2069 #2032 | eager-composed | tenferro-rs | f32 | op=softplus, rows=1024, cols=64 | 4 | 8 | 182475.0 | 2677.5 | 7.2% | ok |
| activation_softplus_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=softplus, rows=1024, cols=64 | 4 | 8 | 166356.0 | 360613.0 | 198.7% | NOISY |
| activation_gelu_f32_eager-single-call_1024x64 | — | #1975 #2030 #2069 #2228 | eager-single-call | tenferro-rs | f32 | op=gelu, rows=1024, cols=64 | 4 | 32 | 46859.5 | 408.4 | 0.6% | ok |
| activation_gelu_f32_session-single-call_1024x64 | — | #1975 #2030 #2069 #2228 | session-single-call | tenferro-rs | f32 | op=gelu, rows=1024, cols=64 | 4 | 32 | 46867.7 | 339.4 | 0.6% | ok |
| activation_gelu_f32_pytorch_1024x64 | — | #1975 #2030 #2069 #2228 | pytorch | pytorch-cpu | f32 | op=gelu, rows=1024, cols=64 | 4 | 64 | 41696.6 | 397.2 | 1.0% | ok |
| activation_gelu_tanh_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=gelu_tanh, rows=1024, cols=64 | 4 | 32 | 86132.6 | 408.9 | 1.8% | ok |
| activation_gelu_tanh_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=gelu_tanh, rows=1024, cols=64 | 4 | 32 | 85585.6 | 469.3 | 1.0% | ok |
| activation_gelu_tanh_f32_eager-composed_1024x64 | — | #1975 #2069 #2032 | eager-composed | tenferro-rs | f32 | op=gelu_tanh, rows=1024, cols=64 | 4 | 8 | 297267.0 | 5278.7 | 1.7% | ok |
| activation_gelu_tanh_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=gelu_tanh, rows=1024, cols=64 | 4 | 8 | 323974.4 | 618811.8 | 82.1% | NOISY |
| softmax_f32_eager-single-call_len64_b8 | — | #1976 #2031 #2231 | eager-single-call | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 4 | 32 | 31145.1 | 319.3 | 2.2% | ok |
| softmax_f32_session-single-call_len64_b8 | — | #1976 #2031 #2231 | session-single-call | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 4 | 64 | 30908.7 | 425.3 | 0.9% | ok |
| softmax_f32_eager-composed_len64_b8 | — | #1976 #2031 #2231 | eager-composed | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 4 | 16 | 99455.3 | 2108.9 | 13.5% | NOISY |
| softmax_f32_pytorch_len64_b8 | — | #1976 #2031 #2231 | pytorch | pytorch-cpu | f32 | op=softmax, len=64, batch=8, axis=0 | 4 | 128 | 19633.6 | 89.7 | 0.4% | ok |
| softmax_f32_eager-single-call_len512_b8 | — | #1976 #2231 | eager-single-call | tenferro-rs | f32 | op=softmax, len=512, batch=8, axis=0 | 4 | 2 | 913623.0 | 53039.5 | 99.4% | NOISY |
| softmax_f32_session-single-call_len512_b8 | — | #1976 #2231 | session-single-call | tenferro-rs | f32 | op=softmax, len=512, batch=8, axis=0 | 4 | 2 | 879138.5 | 12926.5 | 2.0% | ok |
| softmax_f32_eager-composed_len512_b8 | — | #1976 #2231 | eager-composed | tenferro-rs | f32 | op=softmax, len=512, batch=8, axis=0 | 4 | 1 | 1983408.0 | 111157.5 | 4.4% | ok |
| softmax_f32_pytorch_len512_b8 | — | #1976 #2231 | pytorch | pytorch-cpu | f32 | op=softmax, len=512, batch=8, axis=0 | 4 | 2 | 951779.5 | 6534.8 | 15.2% | NOISY |
| log_softmax_f32_eager-single-call_len64_b8 | — | #1976 | eager-single-call | tenferro-rs | f32 | op=log_softmax, len=64, batch=8, axis=0 | 4 | 64 | 42096.2 | 344.2 | 0.8% | ok |
| log_softmax_f32_session-single-call_len64_b8 | — | #1976 | session-single-call | tenferro-rs | f32 | op=log_softmax, len=64, batch=8, axis=0 | 4 | 64 | 41975.0 | 225.1 | 0.7% | ok |
| log_softmax_f32_eager-composed_len64_b8 | — | #1976 | eager-composed | tenferro-rs | f32 | op=log_softmax, len=64, batch=8, axis=0 | 4 | 16 | 97812.2 | 2105.5 | 13.6% | NOISY |
| log_softmax_f32_pytorch_len64_b8 | — | #1976 | pytorch | pytorch-cpu | f32 | op=log_softmax, len=64, batch=8, axis=0 | 4 | 128 | 20650.2 | 170.3 | 3.8% | ok |
| log_softmax_f32_eager-single-call_len512_b8 | — | #1976 | eager-single-call | tenferro-rs | f32 | op=log_softmax, len=512, batch=8, axis=0 | 4 | 2 | 1242463.0 | 8618.5 | 0.8% | ok |
| log_softmax_f32_session-single-call_len512_b8 | — | #1976 | session-single-call | tenferro-rs | f32 | op=log_softmax, len=512, batch=8, axis=0 | 4 | 2 | 1218774.0 | 7351.0 | 0.6% | ok |
| log_softmax_f32_eager-composed_len512_b8 | — | #1976 | eager-composed | tenferro-rs | f32 | op=log_softmax, len=512, batch=8, axis=0 | 4 | 1 | 2055332.0 | 67361.0 | 2.7% | ok |
| log_softmax_f32_pytorch_len512_b8 | — | #1976 | pytorch | pytorch-cpu | f32 | op=log_softmax, len=512, batch=8, axis=0 | 4 | 2 | 950406.5 | 31501.0 | 2.1% | ok |
| masked_softmax_f32_eager-single-call_len64_b8 | — | #1976 | eager-single-call | tenferro-rs | f32 | op=masked_softmax, len=64, batch=8, axis=0 | 4 | 32 | 69994.0 | 604.4 | 0.6% | ok |
| masked_softmax_f32_session-single-call_len64_b8 | — | #1976 | session-single-call | tenferro-rs | f32 | op=masked_softmax, len=64, batch=8, axis=0 | 4 | 32 | 70221.0 | 871.5 | 5.3% | ok |
| masked_softmax_f32_eager-composed_len64_b8 | — | #1976 | eager-composed | tenferro-rs | f32 | op=masked_softmax, len=64, batch=8, axis=0 | 4 | 16 | 111931.8 | 3881.0 | 9.3% | ok |
| masked_softmax_f32_pytorch_len64_b8 | — | #1976 | pytorch | pytorch-cpu | f32 | op=masked_softmax, len=64, batch=8, axis=0 | 4 | 32 | 94492.9 | 18234.6 | 51.2% | NOISY |
| masked_softmax_f32_eager-single-call_len512_b8 | — | #1976 | eager-single-call | tenferro-rs | f32 | op=masked_softmax, len=512, batch=8, axis=0 | 4 | 1 | 2931050.0 | 101946.0 | 2.3% | ok |
| masked_softmax_f32_session-single-call_len512_b8 | — | #1976 | session-single-call | tenferro-rs | f32 | op=masked_softmax, len=512, batch=8, axis=0 | 4 | 1 | 2884012.0 | 110747.0 | 65.5% | NOISY |
| masked_softmax_f32_eager-composed_len512_b8 | — | #1976 | eager-composed | tenferro-rs | f32 | op=masked_softmax, len=512, batch=8, axis=0 | 4 | 1 | 2793151.0 | 104088.5 | 5.0% | ok |
| masked_softmax_f32_pytorch_len512_b8 | — | #1976 | pytorch | pytorch-cpu | f32 | op=masked_softmax, len=512, batch=8, axis=0 | 4 | 1 | 2253734.0 | 77399.5 | 12.0% | NOISY |
| softmax_f32_eager-single-call_len64_b8_t4 | — | #2233 #2235 | eager-single-call | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 4 | 64 | 30674.2 | 403.2 | 121.0% | NOISY |
| softmax_f32_eager-composed_len64_b8_t4 | — | #2233 #2235 | eager-composed | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 4 | 16 | 99943.1 | 2647.1 | 13.0% | NOISY |
| softmax_f32_pytorch_len64_b8_t4 | — | #2233 #2235 | pytorch | pytorch-cpu | f32 | op=softmax, len=64, batch=8, axis=0 | 4 | 128 | 19773.9 | 167.1 | 0.5% | ok |
| reduce_mean_f32_eager-single-call_1024x64_axis0 | — | #1976 | eager-single-call | tenferro-rs | f32 | rows=1024, cols=64, axis=0 | 4 | 128 | 26129.2 | 238.3 | 2.8% | ok |
| reduce_mean_f32_session-single-call_1024x64_axis0 | — | #1976 | session-single-call | tenferro-rs | f32 | rows=1024, cols=64, axis=0 | 4 | 128 | 22216.5 | 308.0 | 1.2% | ok |
| reduce_mean_f32_eager-composed_1024x64_axis0 | — | #1976 | eager-composed | tenferro-rs | f32 | rows=1024, cols=64, axis=0 | 4 | 128 | 24689.0 | 280.1 | 1.2% | ok |
| reduce_mean_f32_pytorch_1024x64_axis0 | — | #1976 | pytorch | pytorch-cpu | f32 | rows=1024, cols=64, axis=0 | 4 | 256 | 12216.5 | 74.2 | 0.6% | ok |
| take_along_axis_rows_f64_eager-single-call_n64_b256 | — | #2008 | eager-single-call | tenferro-rs | f64 | n=64, batch=256, axis=0 | 4 | 1 | 4728300.0 | 33487.5 | 0.4% | ok |
| take_along_axis_rows_f64_session-single-call_n64_b256 | — | #2008 | session-single-call | tenferro-rs | f64 | n=64, batch=256, axis=0 | 4 | 1 | 4673377.0 | 9834.0 | 2.0% | ok |
| take_along_axis_rows_f64_eager-gather-prebuilt_n64_b256 | — | #2008 | eager-gather-prebuilt | tenferro-rs | f64 | n=64, batch=256, axis=0 | 4 | 1 | 4517906.0 | 13018.5 | 0.7% | ok |
| take_along_axis_rows_f64_pytorch_n64_b256 | — | #2008 | pytorch | pytorch-cpu | f64 | n=64, batch=256, axis=0 | 4 | 2 | 1670077.0 | 21480.2 | 1.3% | ok |
| lstsq_f64_eager-shared_m768_n384_rhs16 | — | #2027 | eager-shared | tenferro-rs | f64 | operation=lstsq | 4 | 1 | 9975519.0 | 91760.5 | 0.7% | ok |
| lstsq_f64_pytorch_m768_n384_rhs16 | — | #2027 | pytorch | pytorch-cpu | f64 | operation=lstsq | 4 | 1 | 6079879.0 | 77439.5 | 1.9% | ok |
| triangular_f64_concrete-shared_n4096_rhs64 | — | #2028 | concrete-shared | tenferro-rs | f64 | operation=triangular | 4 | 1 | 18364648.0 | 146819.0 | 1.7% | ok |
| triangular_f64_pytorch_n4096_rhs64 | — | #2028 | pytorch | pytorch-cpu | f64 | operation=triangular | 4 | 1 | 48519350.0 | 10300795.5 | 23.1% | NOISY |
| reshape_f64_concrete-shared_n33554432_to8192x4096 | — | #2029 | concrete-shared | tenferro-rs | f64 | operation=reshape | 4 | 1 | 40740176.0 | 1112700.5 | 8.6% | ok |
| reshape_f64_pytorch_n33554432_to8192x4096 | — | #2029 | pytorch | pytorch-cpu | f64 | operation=reshape | 4 | 1 | 41599633.0 | 581122.0 | 9.1% | ok |
| metadata_transpose_view_f64_rank8_t4 | — | #2180 | metadata-clone | tenferro-rs | f64 | shape=[2, 2, 2, 2, 2, 2, 2, 2] | 4 | 8192 | 64.8 | 2.5 | 81.0% | NOISY |
| metadata_transpose_view_f64_rank8_t4_julia-base | — | #2180 | julia-base | julia-base | f64 | shape=[2, 2, 2, 2, 2, 2, 2, 2] | 4 | 1048576 | 0.3 | 0.1 | 17.0% | NOISY |
| followup_structural_broadcast_in_dim_direct-shared | — | #2021 | direct-shared | tenferro-rs | f64 | case_id=structural.broadcast_in_dim, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8192, 1], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 44895196.0 | 165760.5 | 0.4% | ok |
| followup_structural_broadcast_in_dim_pytorch | — | #2021 | pytorch | pytorch-cpu | f64 | case_id=structural.broadcast_in_dim, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8192, 1], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 36688761.0 | 754080.0 | 9.4% | ok |
| followup_real_tanh_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.tanh, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 20424358.0 | 50970.5 | 5.2% | ok |
| followup_real_tanh_jax | — | #2033 | jax | jax-cpu | f64 | case_id=real.tanh, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 20276822.0 | 155715.5 | 0.5% | ok |
| followup_real_log1p_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.log1p, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 5981664.0 | 40015.0 | 3.0% | ok |
| followup_real_log1p_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.log1p, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 12141820.0 | 203726.0 | 2.5% | ok |
| followup_real_cos_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.cos, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 11902563.0 | 24515.0 | 0.2% | ok |
| followup_real_cos_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.cos, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 22733011.0 | 241481.5 | 6.0% | ok |
| followup_real_sin_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.sin, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 10229136.0 | 19997.0 | 1.5% | ok |
| followup_real_sin_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.sin, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 40191988.0 | 11362723.5 | 21.9% | NOISY |
| followup_real_exp_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.exp, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 8433188.0 | 30878.0 | 0.4% | ok |
| followup_real_exp_jax | — | #2033 | jax | jax-cpu | f64 | case_id=real.exp, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 21543621.0 | 444829.5 | 1.5% | ok |
| followup_real_expm1_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.expm1, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 8118586.0 | 30080.5 | 25.6% | NOISY |
| followup_real_expm1_jax | — | #2033 | jax | jax-cpu | f64 | case_id=real.expm1, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 14351573.0 | 185066.0 | 0.9% | ok |
| followup_real_pow_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.pow, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 23654126.0 | 141479.5 | 12.4% | NOISY |
| followup_real_pow_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.pow, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 22577464.0 | 335091.5 | 3.7% | ok |
| followup_complex_exp_direct-shared | — | #2033 | direct-shared | tenferro-rs | c64 | case_id=complex.exp, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [4194304], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 31006300.0 | 108443.0 | 4.6% | ok |
| followup_complex_exp_julia-base | — | #2033 | julia-base | julia-base | c64 | case_id=complex.exp, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [4194304], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 79799995.0 | 955862.0 | 3.4% | ok |
| followup_real_log_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.log, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 10713401.0 | 39343.5 | 1.7% | ok |
| followup_real_log_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.log, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 20045412.0 | 250237.5 | 11.6% | NOISY |
| followup_real_reduce_max_axis1_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_max_axis1, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 2 | 1354297.0 | 29432.5 | 2.2% | ok |
| followup_real_reduce_max_axis1_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_max_axis1, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 2 | 1549852.0 | 87746.2 | 5.6% | ok |
| followup_real_reduce_prod_strided_axis_direct-shared | strided_axis | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_prod_axis1, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'}, layout_class=strided_axis | 4 | 4 | 672588.2 | 22944.1 | 11.6% | NOISY |
| followup_real_reduce_prod_strided_axis_pytorch | strided_axis | #2034 | pytorch | pytorch-cpu | f64 | case_id=real.reduce_prod_axis1, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'}, layout_class=strided_axis | 4 | 1 | 1658162.0 | 98799.5 | 6.8% | ok |
| followup_real_reduce_sum_strided_axis_direct-shared | strided_axis | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_sum_axis1, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'}, layout_class=strided_axis | 4 | 4 | 729940.8 | 43212.1 | 4.5% | ok |
| followup_real_reduce_sum_strided_axis_pytorch | strided_axis | #2034 | pytorch | pytorch-cpu | f64 | case_id=real.reduce_sum_axis1, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'}, layout_class=strided_axis | 4 | 2 | 1798053.0 | 215250.0 | 9.5% | ok |
| followup_real_reduce_max_axis0_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_max_axis0, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 4 | 783503.0 | 7304.9 | 0.9% | ok |
| followup_real_reduce_max_axis0_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_max_axis0, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 2 | 1431907.5 | 70143.5 | 4.8% | ok |
| followup_real_reduce_min_axis1_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_min_axis1, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [4096, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 5307635.0 | 245033.0 | 3.3% | ok |
| followup_real_reduce_min_axis1_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_min_axis1, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [4096, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 6937689.0 | 225592.5 | 2.1% | ok |
| followup_real_reduce_min_axis0_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_min_axis0, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 4 | 799291.8 | 9992.4 | 1.0% | ok |
| followup_real_reduce_min_axis0_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_min_axis0, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 2 | 1394127.0 | 69740.2 | 6.6% | ok |
| followup_real_reduce_max_all_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_max_all, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [8192, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 6994299.0 | 204210.5 | 3.7% | ok |
| followup_real_reduce_max_all_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_max_all, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [8192, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 13014351.0 | 297356.0 | 1.5% | ok |
| followup_real_reduce_min_all_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_min_all, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [8192, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 6730823.0 | 234869.5 | 2.1% | ok |
| followup_real_reduce_min_all_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_min_all, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [8192, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 13054602.0 | 259950.0 | 1.1% | ok |
| followup_complex_norm_fro_direct-shared | — | #2035 | direct-shared | tenferro-rs | c64 | case_id=complex.norm_fro, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [2048, 1536], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 4 | 833069.5 | 13130.8 | 2.2% | ok |
| followup_complex_norm_fro_jax | — | #2035 | jax | jax-cpu | c64 | case_id=complex.norm_fro, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [2048, 1536], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 2466911.0 | 224224.5 | 7.8% | ok |
| followup_index_gather_direct-shared | — | #2036 #1719 | direct-shared | tenferro-rs | f64 | case_id=index.gather, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [262144], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 4 | 346187.0 | 9574.1 | 6.2% | ok |
| followup_index_gather_jax | — | #2036 #1719 | jax | jax-cpu | f64 | case_id=index.gather, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [262144], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 4 | 282553.2 | 76415.5 | 16.4% | NOISY |
| followup_index_scatter_direct-shared | — | #2036 #1719 | direct-shared | tenferro-rs | f64 | case_id=index.scatter, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [262144], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 2 | 1224784.5 | 13520.5 | 0.7% | ok |
| followup_index_scatter_pytorch | — | #2036 #1719 | pytorch | pytorch-cpu | f64 | case_id=index.scatter, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [262144], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 828970.0 | 1403548.5 | 69.9% | NOISY |
| followup_index_dynamic_update_slice_direct-shared | — | #2036 #1719 | direct-shared | tenferro-rs | f64 | case_id=index.dynamic_update_slice, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [2097152], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 2 | 778700.5 | 38249.0 | 5.0% | ok |
| followup_index_dynamic_update_slice_jax | — | #2036 #1719 | jax | jax-cpu | f64 | case_id=index.dynamic_update_slice, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [2097152], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 2 | 3713922.0 | 363489.8 | 6.6% | ok |
| followup_perm_reverse_15d_3_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.reverse_15d_3, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 58571942.0 | 1015853.5 | 2.2% | ok |
| followup_perm_reverse_15d_3_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.reverse_15d_3, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 55344839.0 | 1549857.5 | 2.2% | ok |
| followup_structural_transpose_direct-shared | — | #2037 #2228 | direct-shared | tenferro-rs | f64 | case_id=structural.transpose, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4096, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 31212899.0 | 1032717.5 | 3.9% | ok |
| followup_structural_transpose_pytorch | — | #2037 #2228 | pytorch | pytorch-cpu | f64 | case_id=structural.transpose, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4096, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 77260944.0 | 608318.0 | 1.1% | ok |
| followup_perm_reverse_23d_2_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.reverse_23d_2, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 27797476.0 | 598704.0 | 1.7% | ok |
| followup_perm_reverse_23d_2_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.reverse_23d_2, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 43482276.0 | 446715.0 | 2.1% | ok |
| followup_perm_transpose_3d_256_201_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.transpose_3d_256_201, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [256, 256, 256], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 28586375.0 | 324702.0 | 1.0% | ok |
| followup_perm_transpose_3d_256_201_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.transpose_3d_256_201, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [256, 256, 256], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 27414515.0 | 723873.5 | 2.4% | ok |
| followup_perm_cyclic_15d_3_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.cyclic_15d_3, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 21955478.0 | 216008.5 | 7.9% | ok |
| followup_perm_cyclic_15d_3_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.cyclic_15d_3, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 19882052.0 | 228246.5 | 2.0% | ok |
| followup_perm_transpose_3d_256_102_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.transpose_3d_256_102, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [256, 256, 256], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 29481285.0 | 174152.0 | 1.4% | ok |
| followup_perm_transpose_3d_256_102_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.transpose_3d_256_102, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [256, 256, 256], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 28946121.0 | 487569.0 | 9.2% | ok |
| followup_perm_tn_light_415_24d_scattered_to_colmajor_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.tn_light_415_24d_scattered_to_colmajor, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 25566243.0 | 420446.0 | 11.8% | NOISY |
| followup_perm_tn_light_415_24d_scattered_to_colmajor_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.tn_light_415_24d_scattered_to_colmajor, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 24923992.0 | 375938.0 | 4.2% | ok |
| followup_perm_tn_light_415_24d_contiguous_same_perm_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.tn_light_415_24d_contiguous_same_perm, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 23273060.0 | 330248.0 | 0.9% | ok |
| followup_perm_tn_light_415_24d_contiguous_same_perm_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.tn_light_415_24d_contiguous_same_perm, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 22873441.0 | 558034.5 | 1.7% | ok |
| followup_perm_rotation_6d_32_32_32_32_16_16_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.rotation_6d_32_32_32_32_16_16, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [32, 32, 32, 32, 16, 16], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 502310922.0 | 32694024.5 | 3.9% | ok |
| followup_perm_rotation_6d_32_32_32_32_16_16_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.rotation_6d_32_32_32_32_16_16, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [32, 32, 32, 32, 16, 16], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 494275380.0 | 45786814.0 | 4.9% | ok |
| followup_structural_extract_diagonal_direct-shared | — | #2038 #2228 | direct-shared | tenferro-rs | f64 | case_id=structural.extract_diagonal, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 20801362.0 | 106770.0 | 1.7% | ok |
| followup_structural_extract_diagonal_jax | — | #2038 #2228 | jax | jax-cpu | f64 | case_id=structural.extract_diagonal, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 36029806.0 | 164757.5 | 0.9% | ok |
| followup_fft_irfft_direct-shared | — | #2039 #2230 #2228 | direct-shared | tenferro-rs | c32 | case_id=fft.irfft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [524289], 'dtype': 'c32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_fft_irfft_mkl-dfti | — | #2039 #2230 #2228 | mkl-dfti | mkl-dfti | c32 | case_id=fft.irfft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [524289], 'dtype': 'c32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_fft_rfft_direct-shared | — | #2039 #2230 #2228 | direct-shared | tenferro-rs | f32 | case_id=fft.rfft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'f32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_fft_rfft_mkl-dfti | — | #2039 #2230 #2228 | mkl-dfti | mkl-dfti | f32 | case_id=fft.rfft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'f32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_fft_fft_direct-shared | — | #2039 #2228 | direct-shared | tenferro-rs | c64 | case_id=fft.fft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_fft_fft_mkl-dfti | — | #2039 #2228 | mkl-dfti | mkl-dfti | c64 | case_id=fft.fft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_fft_ifft_direct-shared | — | #2039 #2228 | direct-shared | tenferro-rs | c32 | case_id=fft.ifft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'c32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_fft_ifft_mkl-dfti | — | #2039 #2228 | mkl-dfti | mkl-dfti | c32 | case_id=fft.ifft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'c32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_metadata_transpose_view_metadata | — | #2040 #1719 | metadata | tenferro-rs | f64 | case_id=metadata.transpose_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 8192 | 298.2 | 7.6 | 1.7% | ok |
| followup_metadata_transpose_view_julia-base | — | #2040 #1719 | julia-base | julia-base | f64 | case_id=metadata.transpose_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 1864135 | 0.7 | 0.0 | 6.8% | ok |
| followup_metadata_transpose_view_metadata-host-dyn | — | #2040 #1719 | metadata-host-dyn | tenferro-rs | f64 | case_id=metadata.transpose_view, rust_path=metadata-host-dyn, reference_path=julia-base, fixture={'input_shape': [2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 8192 | 386.7 | 10.8 | 1.8% | ok |
| followup_metadata_transpose_view_metadata-host-static | — | #2040 #1719 | metadata-host-static | tenferro-rs | f64 | case_id=metadata.transpose_view, rust_path=metadata-host-static, reference_path=julia-base, fixture={'input_shape': [2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 8192 | 321.4 | 10.4 | 1.7% | ok |
| followup_metadata_slice_view_metadata | — | #2040 #1719 | metadata | tenferro-rs | f64 | case_id=metadata.slice_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 8192 | 422.2 | 3.9 | 2.5% | ok |
| followup_metadata_slice_view_julia-base | — | #2040 #1719 | julia-base | julia-base | f64 | case_id=metadata.slice_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 16256 | 3.5 | 1.0 | 23.6% | NOISY |
| followup_metadata_slice_view_metadata-host-dyn | — | #2040 #1719 | metadata-host-dyn | tenferro-rs | f64 | case_id=metadata.slice_view, rust_path=metadata-host-dyn, reference_path=julia-base, fixture={'input_shape': [4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 8192 | 482.1 | 2.4 | 1.0% | ok |
| followup_metadata_slice_view_metadata-host-static | — | #2040 #1719 | metadata-host-static | tenferro-rs | f64 | case_id=metadata.slice_view, rust_path=metadata-host-static, reference_path=julia-base, fixture={'input_shape': [4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 8192 | 407.9 | 6.8 | 1.1% | ok |
| followup_metadata_reshape_view_metadata | — | #2040 #1719 | metadata | tenferro-rs | f64 | case_id=metadata.reshape_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [1024], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 8192 | 458.6 | 2.2 | 0.6% | ok |
| followup_metadata_reshape_view_julia-base | — | #2040 #1719 | julia-base | julia-base | f64 | case_id=metadata.reshape_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [1024], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 63550 | 9.0 | 1.0 | 17.3% | NOISY |
| followup_metadata_reshape_view_metadata-host-dyn | — | #2040 #1719 | metadata-host-dyn | tenferro-rs | f64 | case_id=metadata.reshape_view, rust_path=metadata-host-dyn, reference_path=julia-base, fixture={'input_shape': [1024], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 4096 | 483.5 | 6.1 | 1.9% | ok |
| followup_metadata_reshape_view_metadata-host-static | — | #2040 #1719 | metadata-host-static | tenferro-rs | f64 | case_id=metadata.reshape_view, rust_path=metadata-host-static, reference_path=julia-base, fixture={'input_shape': [1024], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 4096 | 465.5 | 6.2 | 1.5% | ok |
| lu_batched_f64_factor_n8_b1024 | — | #2142 | tenferro | tenferro-rs | f64 | n=8, batch=1024, op=factor | 4 | 8 | 235837.1 | 2063.2 | 1.0% | ok |
| lu_batched_f64_factor_n8_b1024_host | — | #2142 | host | rust-loop | f64 | n=8, batch=1024, op=factor | 4 | 4 | 495937.2 | 4983.4 | 0.7% | ok |
| lu_batched_f64_solve_n8_b1024 | — | #2142 | tenferro | tenferro-rs | f64 | n=8, batch=1024, op=solve | 4 | 8 | 212859.1 | 3614.2 | 13.3% | NOISY |
| lu_batched_f64_solve_n8_b1024_pytorch | — | #2142 | pytorch | pytorch-cpu | f64 | n=8, batch=1024, op=solve | 4 | 16 | 168706.6 | 2673.7 | 1.3% | ok |
| lu_batched_f64_factor_n16_b1024 | — | #2142 | tenferro | tenferro-rs | f64 | n=16, batch=1024, op=factor | 4 | 2 | 695460.0 | 9480.2 | 3.4% | ok |
| lu_batched_f64_factor_n16_b1024_host | — | #2142 | host | rust-loop | f64 | n=16, batch=1024, op=factor | 4 | 2 | 2103838.5 | 49427.2 | 1.7% | ok |
| lu_batched_f64_solve_n16_b1024 | — | #2142 | tenferro | tenferro-rs | f64 | n=16, batch=1024, op=solve | 4 | 8 | 333948.1 | 7626.8 | 32.2% | NOISY |
| lu_batched_f64_solve_n16_b1024_pytorch | — | #2142 | pytorch | pytorch-cpu | f64 | n=16, batch=1024, op=solve | 4 | 4 | 372829.5 | 4697.5 | 11.5% | NOISY |
| small_grad_qr_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=qr, n=4 | 4 | 32 | 59098.3 | 1203.3 | 7.1% | ok |
| small_grad_qr_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=qr, n=4 | 4 | 16 | 178091.7 | 1681.9 | 1.3% | ok |
| small_grad_qr_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=qr, n=16 | 4 | 32 | 73617.6 | 2364.1 | 2.0% | ok |
| small_grad_qr_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=qr, n=16 | 4 | 16 | 191835.5 | 3047.3 | 4.1% | ok |
| small_grad_eigh_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=eigh, n=4 | 4 | 32 | 72667.1 | 1065.0 | 3.9% | ok |
| small_grad_eigh_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=eigh, n=4 | 4 | 16 | 141993.6 | 4522.2 | 2.3% | ok |
| small_grad_eigh_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=eigh, n=16 | 4 | 16 | 116423.3 | 1969.3 | 5.7% | ok |
| small_grad_eigh_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=eigh, n=16 | 4 | 16 | 164710.4 | 3223.2 | 1.3% | ok |
| small_grad_lu_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=lu, n=4 | 4 | 64 | 31526.9 | 269.6 | 8.2% | ok |
| small_grad_lu_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=lu, n=4 | 4 | 16 | 195533.7 | 1325.2 | 0.5% | ok |
| small_grad_lu_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=lu, n=16 | 4 | 32 | 44350.4 | 1248.3 | 6.3% | ok |
| small_grad_lu_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=lu, n=16 | 4 | 16 | 208128.4 | 1752.0 | 1.0% | ok |
| small_grad_svd_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=svd, n=4 | 4 | 16 | 100484.8 | 1202.6 | 8.4% | ok |
| small_grad_svd_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=svd, n=4 | 4 | 16 | 184676.5 | 3952.7 | 2.8% | ok |
| small_grad_svd_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=svd, n=16 | 4 | 8 | 171967.8 | 6902.9 | 9.0% | ok |
| small_grad_svd_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=svd, n=16 | 4 | 16 | 231608.6 | 2199.1 | 0.8% | ok |
| small_grad_solve_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=solve, n=4 | 4 | 64 | 25424.7 | 1351.8 | 12.1% | NOISY |
| small_grad_solve_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=solve, n=4 | 4 | 32 | 118880.7 | 2695.2 | 3.1% | ok |
| small_grad_solve_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=solve, n=16 | 4 | 64 | 34365.5 | 732.6 | 2.9% | ok |
| small_grad_solve_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=solve, n=16 | 4 | 16 | 133149.5 | 2714.4 | 2.1% | ok |
| fft_contiguous_axis_c64_fft-executor_n128 | contiguous_axis | #1765 | fft-executor | tenferro-rs | c64 | n=128, layout_class=contiguous_axis, axis=0 | 4 | 1 | 3470087.0 | 37179.5 | 5.9% | ok |
| fft_contiguous_axis_c64_pytorch_n128 | contiguous_axis | #1765 | pytorch | pytorch-cpu | c64 | n=128, layout_class=contiguous_axis, axis=2 | 4 | 1 | 8194099.0 | 205238.5 | 1.8% | ok |
| fft_strided_axis_c64_fft-executor_n128 | strided_axis | #1765 | fft-executor | tenferro-rs | c64 | n=128, layout_class=strided_axis, axis=2 | 4 | 1 | 10309714.0 | 120655.0 | 3.1% | ok |
| fft_strided_axis_c64_pytorch_n128 | strided_axis | #1765 | pytorch | pytorch-cpu | c64 | n=128, layout_class=strided_axis, axis=0 | 4 | 1 | 9209584.0 | 207307.5 | 3.4% | ok |
| degenerate_dot_hadamard_f64_dot-general-shared_n1024 | — | #2111 | dot-general-shared | tenferro-rs | f64 | form=hadamard, n=1024 | 4 | 4 | 284058.8 | 30578.5 | 9.7% | ok |
| degenerate_dot_hadamard_f64_pytorch_n1024 | — | #2111 | pytorch | pytorch-cpu | f64 | form=hadamard, n=1024 | 4 | 4 | 274029.8 | 71363.8 | 13.8% | NOISY |
| degenerate_dot_outer_f64_dot-general-shared_n1024 | — | #2111 | dot-general-shared | tenferro-rs | f64 | form=outer, n=1024 | 4 | 2 | 202333.5 | 11166.0 | 10.9% | NOISY |
| degenerate_dot_outer_f64_pytorch_n1024 | — | #2111 | pytorch | pytorch-cpu | f64 | form=outer, n=1024 | 4 | 4 | 137136.5 | 13036.9 | 18.4% | NOISY |
| degenerate_dot_rank0_f64_dot-general-shared_n1024 | — | #2111 | dot-general-shared | tenferro-rs | f64 | form=rank0, n=1024 | 4 | 1 | 7504375.0 | 226618.5 | 36.0% | NOISY |
| degenerate_dot_rank0_f64_pytorch_n1024 | — | #2111 | pytorch | pytorch-cpu | f64 | form=rank0, n=1024 | 4 | 8 | 913752.8 | 19860.9 | 2.3% | ok |
| erased_add_f64_session-add_n256 | — | #1766 | session-add | tenferro-rs | f64 | n=256 | 4 | 1024 | 778.6 | 262.4 | 24.9% | NOISY |
| erased_add_f64_pytorch_n256 | — | #1766 | pytorch | pytorch-cpu | f64 | n=256 | 4 | 2048 | 1625.1 | 30.8 | 3.0% | ok |
| erased_add_f64_session-add_n4096 | — | #1766 | session-add | tenferro-rs | f64 | n=4096 | 4 | 256 | 1957.6 | 514.7 | 18.3% | NOISY |
| erased_add_f64_pytorch_n4096 | — | #1766 | pytorch | pytorch-cpu | f64 | n=4096 | 4 | 1024 | 3652.4 | 128.0 | 2.8% | ok |
| erased_add_f64_session-add_n1048576 | — | #1766 | session-add | tenferro-rs | f64 | n=1048576 | 4 | 4 | 296742.5 | 32632.4 | 10.5% | NOISY |
| erased_add_f64_pytorch_n1048576 | — | #1766 | pytorch | pytorch-cpu | f64 | n=1048576 | 4 | 4 | 271673.2 | 31513.9 | 12.2% | NOISY |
| axpby_strided_source_f64_1024x1024_t4 | — | #2220 #2214 | strided-source | tenferro-rs | f64 | n=1024 | 4 | 4 | 1138732.2 | 39984.9 | 3.5% | ok |
| axpby_contiguous_source_f64_1024x1024_t4 | — | #2220 #2214 | contiguous-source | tenferro-rs | f64 | n=1024 | 4 | 8 | 377751.4 | 11465.2 | 2.9% | ok |
| axpby_strided_source_f64_1024x1024_host_t4 | — | #2220 #2214 | host | rust-loop | f64 | n=1024 | 4 | 2 | 1683684.0 | 42414.0 | 2.0% | ok |
| erased_construct_f64_col_n8 | — | #2177 | col-major | tenferro-rs | f64 | n=8, layout=col | 4 | 16384 | 98.6 | 0.6 | 29.4% | NOISY |
| erased_construct_f64_row_n8 | — | #2177 | row-major | tenferro-rs | f64 | n=8, layout=row | 4 | 8192 | 207.1 | 2.3 | 15.7% | NOISY |
| erased_construct_f64_col_n4096 | — | #2177 | col-major | tenferro-rs | f64 | n=4096, layout=col | 4 | 16384 | 226.7 | 1.6 | 1.1% | ok |
| erased_construct_f64_row_n4096 | — | #2177 | row-major | tenferro-rs | f64 | n=4096, layout=row | 4 | 128 | 17800.1 | 112.9 | 0.6% | ok |
| erased_construct_f64_col_n65536 | — | #2177 | col-major | tenferro-rs | f64 | n=65536, layout=col | 4 | 1024 | 105.8 | 1.5 | 3.3% | ok |
| erased_construct_f64_row_n65536 | — | #2177 | row-major | tenferro-rs | f64 | n=65536, layout=row | 4 | 8 | 300703.4 | 1335.1 | 0.6% | ok |
| eager_small_leaf_f64_eager-held-session | — | #1704 | eager-held-session | tenferro-rs | f64 | op=leaf | 4 | 4096 | 356.3 | 8.2 | 6.5% | ok |
| eager_small_add_f64_eager-held-session | — | #1667 | eager-held-session | tenferro-rs | f64 | op=add | 4 | 2048 | 792.1 | 11.3 | 17.2% | NOISY |
| eager_small_add_f64_pytorch | — | #1667 | pytorch | pytorch-cpu | f64 | op=add | 4 | 2048 | 1530.1 | 38.3 | 4.4% | ok |
| eager_small_gemm_f64_eager-held-session | — | #1904 | eager-held-session | tenferro-rs | f64 | op=gemm | 4 | 512 | 2465.0 | 62.7 | 17.6% | NOISY |
| eager_small_gemm_f64_pytorch | — | #1904 | pytorch | pytorch-cpu | f64 | op=gemm | 4 | 2048 | 1710.5 | 17.7 | 1.3% | ok |
| trace_metadata_trace-fold_f32_1024x64_k50 | — | #2226 #2238 | trace-fold | tenferro-rs | f32 | rows=1024, cols=64, steps=50 | 4 | 1 | 2390928.0 | 11621.0 | 0.6% | ok |
| trace_metadata_trace-outputs_f32_1024x64_k50 | — | #2226 #2238 | trace-outputs | tenferro-rs | f32 | rows=1024, cols=64, steps=50 | 4 | 1 | 2977343.0 | 201802.0 | 5.2% | ok |
| trace_metadata_eager_f32_1024x64_k50 | — | #2226 #2238 | eager | tenferro-rs | f32 | rows=1024, cols=64, steps=50 | 4 | 1 | 2413811.0 | 12237.5 | 0.6% | ok |
| trace_metadata_pytorch_f32_1024x64_k50 | — | #2226 #2238 | pytorch | pytorch-cpu | f32 | rows=1024, cols=64, steps=50 | 4 | 2 | 1749960.0 | 12070.0 | 4.9% | ok |
| trace_metadata_fixed_neg_f32_8 | — | #2226 #2238 | trace-fold | tenferro-rs | f32 | rows=8, cols=1, steps=0 | 4 | 1024 | 1736.9 | 7.7 | 15.6% | NOISY |
| dot_general_l1_f32_mm16_t4 | — | #2764 #2979 #2964 #2922 | dot-general-into | tenferro-rs | f32 | n=16 | 4 | 4096 | 324.4 | 11.3 | 18.5% | NOISY |
| dot_general_l1_f32_mm16_t4_pytorch | — | #2764 #2979 #2964 #2922 | pytorch | pytorch-cpu | f32 | n=16 | 4 | 2048 | 1675.6 | 11.6 | 0.6% | ok |
| dot_general_l1_c32_mm16_t4 | — | #2764 #2979 #2964 #2922 | dot-general-into | tenferro-rs | c32 | n=16 | 4 | 2048 | 912.5 | 4.5 | 10.1% | NOISY |
| dot_general_l1_c32_mm16_t4_pytorch | — | #2764 #2979 #2964 #2922 | pytorch | pytorch-cpu | c32 | n=16 | 4 | 1024 | 1954.8 | 16.9 | 1.0% | ok |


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
