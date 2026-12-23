# CPU Performance-Issue Workloads

- Suite: `cpu/perf_issues`
- Raw run: `data/results/amd-cpu/cpu/perf_issues/20261223_190543`

## CPU Information

- Model: `Intel(R) Xeon(R) 6975P-C`
- Vendor: `GenuineIntel`
- Logical CPUs: `4`
- Sockets: `1`
- Cores per socket: `2`
- Threads per core: `2`
- NUMA nodes: `1`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-7.0.0-1021-aws-x86_64-with-glibc2.39`
- L3 domains (shared CPUs): `0-3`
- Container: `devcontainer`

## run_t1

Full metadata: `data/results/amd-cpu/cpu/perf_issues/20261223_190543/run_t1.yaml`

```yaml
timestamp: '2026-12-23T19:05:43Z'
tenferro_rs:
  path: /workspaces/tenferro-benchmark/extern/tenferro-rs
  commit: 4a9a7fdca885c1717fdf5a7c7c6246920e796dcd
  dirty: false
  features:
  - native
  resolved_path: /workspaces/tenferro-benchmark/extern/tenferro-rs
environment:
  container: devcontainer
  hostname: d4f7fca147d4
  os: Linux-7.0.0-1021-aws-x86_64-with-glibc2.39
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
    BENCHMARK_COMMIT: 9fa5e94365a4586c77fe8f49c567832a84e57972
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
    RUSTC_VERSION: rustc 1.100.1 (20ddd0171 2026-11-25)
    BENCH_INSTANCE: null
```

## run_t4

Full metadata: `data/results/amd-cpu/cpu/perf_issues/20261223_190543/run_t4.yaml`

```yaml
timestamp: '2026-12-23T19:11:49Z'
tenferro_rs:
  path: /workspaces/tenferro-benchmark/extern/tenferro-rs
  commit: 4a9a7fdca885c1717fdf5a7c7c6246920e796dcd
  dirty: false
  features:
  - native
  resolved_path: /workspaces/tenferro-benchmark/extern/tenferro-rs
environment:
  container: devcontainer
  hostname: d4f7fca147d4
  os: Linux-7.0.0-1021-aws-x86_64-with-glibc2.39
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
    BENCHMARK_COMMIT: 9fa5e94365a4586c77fe8f49c567832a84e57972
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
    RUSTC_VERSION: rustc 1.100.1 (20ddd0171 2026-11-25)
    BENCH_INSTANCE: null
```

## Case status

- Manifest: `cpu/perf_issues` version 33, coverage `quick`, effort `standard`
- Expected 880, selected 880, executed 864, unsupported 0, failed 0, skipped 16, missing 0, noisy 55.
- Complete: **NO** — only executed cases count as covered; unsupported, skipped, failed, missing and unselected cases never do.

| expected | selected | executed | unsupported | failed | skipped | missing | noisy |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 880 | 880 | 864 | 0 | 0 | 16 | 0 | 55 |

- Skipped: `followup_fft_irfft_direct-shared@t1`, `followup_fft_irfft_mkl-dfti@t1`, `followup_fft_rfft_direct-shared@t1`, `followup_fft_rfft_mkl-dfti@t1`, `followup_fft_fft_direct-shared@t1`, `followup_fft_fft_mkl-dfti@t1`, `followup_fft_ifft_direct-shared@t1`, `followup_fft_ifft_mkl-dfti@t1`, `followup_fft_irfft_direct-shared@t4`, `followup_fft_irfft_mkl-dfti@t4`, `followup_fft_rfft_direct-shared@t4`, `followup_fft_rfft_mkl-dfti@t4`, `followup_fft_fft_direct-shared@t4`, `followup_fft_fft_mkl-dfti@t4`, `followup_fft_ifft_direct-shared@t4`, `followup_fft_ifft_mkl-dfti@t4`
- Noisy: `conj_dot_f64_pytorch-vdot_len100@t1`, `rms_norm_f32_eager-single-call_d1024_len8_b8@t1`, `rms_norm_f32_eager-single-call_d1024_len64_b1@t1`, `metadata_transpose_view_f64_rank8_t1@t1`, `metadata_transpose_view_f64_rank8_t1_julia-base@t1`, `followup_real_expm1_direct-shared@t1`, `followup_real_reduce_max_axis1_julia-base@t1`, `followup_real_reduce_max_axis0_julia-base@t1`, `followup_real_reduce_min_axis0_julia-base@t1`, `followup_metadata_slice_view_julia-base@t1`, `followup_metadata_reshape_view_julia-base@t1`, `tiny_matmul_2x2_typed_held_pytorch@t1`, `eager_leaf_import_f32_variable_from_1024x1024@t1`, `axpby_strided_source_f64_1024x1024_t1@t1`, `erased_construct_f64_col_n8@t1`, `erased_construct_f64_row_n8@t1`, `eager_leaf_owned_f64_constant_from_2048x2048_t1@t1`, `eager_leaf_owned_f64_constant_from_2048x2048_pytorch_t1@t1`, `eager_leaf_owned_f64_variable_from_2048x2048_t1@t1`, `eager_leaf_owned_f64_variable_from_2048x2048_pytorch_t1@t1`, `conj_dot_f64_pytorch-vdot_len100@t4`, `conj_dot_f64_pytorch-vdot_len10000@t4`, `small_solve_f64_pytorch-solve-batched_k16_b64@t4`, `tanh_chain_f32_compiled-prepared_k200_1024x64@t4`, `rms_norm_f32_pytorch-fused_d1024_len8_b8@t4`, `rms_norm_f32_pytorch-fused_d1024_len64_b1@t4`, `activation_erf_f32_pytorch_1024x64@t4`, `activation_sigmoid_f32_pytorch_1024x64@t4`, `activation_silu_f32_pytorch_1024x64@t4`, `activation_softplus_f32_eager-single-call_1024x64@t4`, `activation_softplus_f32_pytorch_1024x64@t4`, `activation_gelu_tanh_f32_eager-single-call_1024x64@t4`, `activation_gelu_tanh_f32_pytorch_1024x64@t4`, `metadata_transpose_view_f64_rank8_t4@t4`, `metadata_transpose_view_f64_rank8_t4_julia-base@t4`, `followup_real_tanh_direct-shared@t4`, `followup_real_exp_direct-shared@t4`, `followup_real_log_pytorch@t4`, `followup_real_reduce_max_axis1_julia-base@t4`, `followup_real_reduce_prod_strided_axis_direct-shared@t4` (+15 more)

Numerical checks: **864/880 recorded rows passed** (case × thread count).

## Steady-state operation rows

Each batch is one wall-clock interval over many operations; every output is retained until the clock stops. Median and inclusive IQR are per operation, in nanoseconds; CoV is sample standard deviation / mean (NOISY means CoV > 10%, a descriptive label only). Setup (inputs, backends, runtimes, session entry, tracing/compilation, preparation) is outside timing; Planning intrinsic to a one-shot public API stays inside that call and is named in its timer note; faer-direct and host-sgemm write into a preallocated output, the tenferro and PyTorch arms allocate their output. The thin_complex_gemm faer-direct arm instead allocates its output inside timing to match its product references. `reference_for` in the case file names the case each reference arm is compared with. GPU batches end with one device synchronize (a per-call synchronize where the transfer is the operation); the Threads column is the host thread setting.

### Compute- and bandwidth-bound operations

| Case ID | Layout class | Issues | Arm | Backend | Dtype | Workload | Threads | Ops/batch | Median ns/op | IQR ns | CoV | Status |
|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|---|
| eager_leaf_import_f32_variable_from_1024x1024 | — | #2771 | owned-import | tenferro-rs | f32 | rows=1024, cols=1024, op=variable_from | 1 | 128 | 605.0 | 109.7 | 15.0% | NOISY |
| eager_leaf_import_f32_variable_from_1024x1024_payload-build | — | #2771 | payload-build | tenferro-rs | f32 | rows=1024, cols=1024, op=variable_from | 1 | 4 | 1219111.0 | 41792.2 | 3.9% | ok |
| eager_leaf_owned_f64_constant_from_2048x2048_t1 | — | #2771 #2860 | eager-leaf-import | tenferro-rs | f64 | op=constant_from, shape=[2048, 2048] | 1 | 16 | 1060.9 | 244.5 | 12.6% | NOISY |
| eager_leaf_owned_f64_constant_from_2048x2048_pytorch_t1 | — | #2771 #2860 | pytorch-zero-copy | pytorch-cpu | f64 | op=constant_from, shape=[2048, 2048] | 1 | 8192 | 359.3 | 13.2 | 215.0% | NOISY |
| eager_leaf_owned_f64_constant_from_2048x2048_copy_control_t1 | — | #2771 #2860 | copy-control | rust-loop | f64 | op=constant_from, shape=[2048, 2048] | 1 | 1 | 12450589.0 | 127636.0 | 1.1% | ok |
| eager_leaf_owned_f64_variable_from_2048x2048_t1 | — | #2771 #2860 | eager-leaf-import | tenferro-rs | f64 | op=variable_from, shape=[2048, 2048] | 1 | 16 | 1193.6 | 217.9 | 12.3% | NOISY |
| eager_leaf_owned_f64_variable_from_2048x2048_pytorch_t1 | — | #2771 #2860 | pytorch-zero-copy | pytorch-cpu | f64 | op=variable_from, shape=[2048, 2048] | 1 | 8192 | 357.8 | 17.7 | 221.5% | NOISY |
| eager_leaf_owned_f64_variable_from_2048x2048_copy_control_t1 | — | #2771 #2860 | copy-control | rust-loop | f64 | op=variable_from, shape=[2048, 2048] | 1 | 1 | 11428231.0 | 268292.5 | 2.4% | ok |
| softmax_f64_pool_serial_1024x4096 | — | #2273 #2274 #2276 | serial | tenferro-rs | f64 | rows=1024, cols=4096, axis=0 | 1 | 1 | 10029490.0 | 126057.0 | 0.9% | ok |
| softmax_f64_pool_pytorch_t1_1024x4096 | — | #2273 #2274 #2276 | pytorch | pytorch-cpu | f64 | rows=1024, cols=4096, axis=0 | 1 | 1 | 15890185.0 | 386144.0 | 2.9% | ok |
| small_batched_matmul_c64_2x2_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=2, batch=32769, mode=overwrite | 1 | 16 | 228186.6 | 722.9 | 0.3% | ok |
| small_batched_matmul_c64_2x2_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=2, batch=32769, mode=overwrite | 1 | 16 | 222404.4 | 1740.7 | 0.6% | ok |
| small_batched_matmul_c64_2x2_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=2, batch=32769, mode=accumulate | 1 | 16 | 220519.9 | 2289.4 | 0.7% | ok |
| small_batched_matmul_c64_2x2_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=2, batch=32769, mode=accumulate | 1 | 16 | 239467.4 | 1487.2 | 1.1% | ok |
| small_batched_matmul_c64_3x3_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=3, batch=4096, mode=overwrite | 1 | 32 | 86110.1 | 747.8 | 1.0% | ok |
| small_batched_matmul_c64_3x3_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=3, batch=4096, mode=overwrite | 1 | 64 | 54812.0 | 510.8 | 0.6% | ok |
| small_batched_matmul_c64_3x3_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=3, batch=4096, mode=accumulate | 1 | 32 | 98113.1 | 5165.3 | 3.1% | ok |
| small_batched_matmul_c64_3x3_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=3, batch=4096, mode=accumulate | 1 | 64 | 60164.0 | 364.7 | 0.5% | ok |
| small_batched_matmul_c64_3x3_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=3, batch=32769, mode=overwrite | 1 | 4 | 871786.8 | 6606.1 | 0.5% | ok |
| small_batched_matmul_c64_3x3_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=3, batch=32769, mode=overwrite | 1 | 4 | 521249.8 | 4424.0 | 0.5% | ok |
| small_batched_matmul_c64_3x3_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=3, batch=32769, mode=accumulate | 1 | 4 | 744814.2 | 3946.8 | 0.8% | ok |
| small_batched_matmul_c64_3x3_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=3, batch=32769, mode=accumulate | 1 | 4 | 562387.0 | 3008.5 | 0.5% | ok |
| small_batched_matmul_c64_4x4_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=4, batch=4096, mode=overwrite | 1 | 16 | 225962.7 | 2653.1 | 1.1% | ok |
| small_batched_matmul_c64_4x4_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=4, batch=4096, mode=overwrite | 1 | 16 | 181850.9 | 899.1 | 0.6% | ok |
| small_batched_matmul_c64_4x4_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=4, batch=4096, mode=accumulate | 1 | 16 | 213765.2 | 2886.9 | 1.1% | ok |
| small_batched_matmul_c64_4x4_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=4, batch=4096, mode=accumulate | 1 | 16 | 195816.1 | 1856.3 | 0.9% | ok |
| small_batched_matmul_c64_4x4_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=4, batch=32769, mode=overwrite | 1 | 2 | 1780057.5 | 16862.8 | 0.6% | ok |
| small_batched_matmul_c64_4x4_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=4, batch=32769, mode=overwrite | 1 | 2 | 1466360.5 | 11007.0 | 0.7% | ok |
| small_batched_matmul_c64_4x4_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=4, batch=32769, mode=accumulate | 1 | 2 | 1701713.0 | 12919.0 | 1.9% | ok |
| small_batched_matmul_c64_4x4_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=4, batch=32769, mode=accumulate | 1 | 2 | 1554070.0 | 5236.5 | 0.3% | ok |
| small_batched_matmul_c64_5x5_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=5, batch=4096, mode=overwrite | 1 | 8 | 357830.1 | 6694.6 | 1.3% | ok |
| small_batched_matmul_c64_5x5_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=5, batch=4096, mode=overwrite | 1 | 8 | 388032.9 | 3786.2 | 0.6% | ok |
| small_batched_matmul_c64_5x5_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=5, batch=4096, mode=accumulate | 1 | 8 | 353846.2 | 9704.2 | 1.9% | ok |
| small_batched_matmul_c64_5x5_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=5, batch=4096, mode=accumulate | 1 | 8 | 394471.4 | 2481.9 | 0.5% | ok |
| small_batched_matmul_c64_5x5_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=5, batch=32769, mode=overwrite | 1 | 1 | 2902465.0 | 29076.0 | 0.7% | ok |
| small_batched_matmul_c64_5x5_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=5, batch=32769, mode=overwrite | 1 | 1 | 3108180.0 | 5213.0 | 0.4% | ok |
| small_batched_matmul_c64_5x5_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=5, batch=32769, mode=accumulate | 1 | 1 | 2796400.0 | 28726.0 | 3.7% | ok |
| small_batched_matmul_c64_5x5_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=5, batch=32769, mode=accumulate | 1 | 1 | 3179704.0 | 16147.0 | 0.5% | ok |
| small_batched_matmul_c64_8x8_b256_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=8, batch=256, mode=overwrite | 1 | 64 | 41430.9 | 475.4 | 0.8% | ok |
| small_batched_matmul_c64_8x8_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=8, batch=256, mode=overwrite | 1 | 32 | 72486.5 | 542.2 | 0.8% | ok |
| small_batched_matmul_c64_8x8_b256_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=8, batch=256, mode=accumulate | 1 | 64 | 40464.0 | 498.5 | 2.2% | ok |
| small_batched_matmul_c64_8x8_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=8, batch=256, mode=accumulate | 1 | 32 | 76667.3 | 382.5 | 0.5% | ok |
| small_batched_matmul_c64_8x8_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=8, batch=4096, mode=overwrite | 1 | 4 | 782494.5 | 6637.6 | 0.7% | ok |
| small_batched_matmul_c64_8x8_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=8, batch=4096, mode=overwrite | 1 | 2 | 1223595.0 | 12037.0 | 0.8% | ok |
| small_batched_matmul_c64_8x8_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=8, batch=4096, mode=accumulate | 1 | 4 | 755428.8 | 5193.9 | 0.6% | ok |
| small_batched_matmul_c64_8x8_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=8, batch=4096, mode=accumulate | 1 | 2 | 1303387.0 | 11169.0 | 1.0% | ok |
| small_batched_matmul_c64_8x8_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=8, batch=32769, mode=overwrite | 1 | 1 | 7247470.0 | 166489.5 | 1.6% | ok |
| small_batched_matmul_c64_8x8_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=8, batch=32769, mode=overwrite | 1 | 1 | 10199113.0 | 86273.5 | 0.8% | ok |
| small_batched_matmul_c64_8x8_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=8, batch=32769, mode=accumulate | 1 | 1 | 8107980.0 | 398983.0 | 3.3% | ok |
| small_batched_matmul_c64_8x8_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=8, batch=32769, mode=accumulate | 1 | 1 | 11899365.0 | 98538.5 | 0.7% | ok |
| small_batched_matmul_f64_2x2_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=2, batch=32769, mode=overwrite | 1 | 32 | 89324.0 | 448.6 | 0.9% | ok |
| small_batched_matmul_f64_2x2_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=2, batch=32769, mode=overwrite | 1 | 32 | 107369.8 | 692.7 | 0.4% | ok |
| small_batched_matmul_f64_2x2_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=2, batch=32769, mode=accumulate | 1 | 32 | 105734.1 | 522.7 | 0.4% | ok |
| small_batched_matmul_f64_2x2_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=2, batch=32769, mode=accumulate | 1 | 32 | 100423.3 | 703.2 | 0.4% | ok |
| small_batched_matmul_f64_3x3_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=3, batch=4096, mode=overwrite | 1 | 128 | 15697.3 | 85.2 | 1.0% | ok |
| small_batched_matmul_f64_3x3_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=3, batch=4096, mode=overwrite | 1 | 128 | 16613.2 | 105.1 | 0.8% | ok |
| small_batched_matmul_f64_3x3_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=3, batch=4096, mode=accumulate | 1 | 128 | 20642.1 | 133.3 | 0.6% | ok |
| small_batched_matmul_f64_3x3_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=3, batch=4096, mode=accumulate | 1 | 128 | 20357.5 | 207.1 | 0.8% | ok |
| small_batched_matmul_f64_3x3_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=3, batch=32769, mode=overwrite | 1 | 16 | 246110.6 | 724.5 | 0.3% | ok |
| small_batched_matmul_f64_3x3_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=3, batch=32769, mode=overwrite | 1 | 8 | 251282.4 | 991.3 | 0.3% | ok |
| small_batched_matmul_f64_3x3_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=3, batch=32769, mode=accumulate | 1 | 16 | 244160.3 | 635.7 | 0.2% | ok |
| small_batched_matmul_f64_3x3_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=3, batch=32769, mode=accumulate | 1 | 16 | 240732.1 | 967.3 | 0.3% | ok |
| small_batched_matmul_f64_4x4_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=4, batch=4096, mode=overwrite | 1 | 32 | 84020.0 | 749.4 | 0.9% | ok |
| small_batched_matmul_f64_4x4_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=4, batch=4096, mode=overwrite | 1 | 64 | 39872.4 | 311.9 | 0.6% | ok |
| small_batched_matmul_f64_4x4_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=4, batch=4096, mode=accumulate | 1 | 32 | 92853.5 | 940.0 | 0.7% | ok |
| small_batched_matmul_f64_4x4_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=4, batch=4096, mode=accumulate | 1 | 64 | 43909.6 | 1135.3 | 3.4% | ok |
| small_batched_matmul_f64_4x4_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=4, batch=32769, mode=overwrite | 1 | 4 | 727588.5 | 10602.1 | 1.0% | ok |
| small_batched_matmul_f64_4x4_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=4, batch=32769, mode=overwrite | 1 | 8 | 454530.8 | 1531.4 | 0.5% | ok |
| small_batched_matmul_f64_4x4_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=4, batch=32769, mode=accumulate | 1 | 4 | 746157.0 | 5815.8 | 0.5% | ok |
| small_batched_matmul_f64_4x4_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=4, batch=32769, mode=accumulate | 1 | 8 | 451808.1 | 3533.4 | 0.5% | ok |
| small_batched_matmul_f64_5x5_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=5, batch=4096, mode=overwrite | 1 | 32 | 119365.4 | 1059.5 | 2.0% | ok |
| small_batched_matmul_f64_5x5_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=5, batch=4096, mode=overwrite | 1 | 32 | 70519.5 | 343.2 | 0.7% | ok |
| small_batched_matmul_f64_5x5_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=5, batch=4096, mode=accumulate | 1 | 32 | 121892.8 | 1026.2 | 6.7% | ok |
| small_batched_matmul_f64_5x5_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=5, batch=4096, mode=accumulate | 1 | 32 | 75707.0 | 756.3 | 8.3% | ok |
| small_batched_matmul_f64_5x5_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=5, batch=32769, mode=overwrite | 1 | 2 | 1007979.0 | 12751.5 | 0.9% | ok |
| small_batched_matmul_f64_5x5_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=5, batch=32769, mode=overwrite | 1 | 4 | 680210.0 | 4347.5 | 0.4% | ok |
| small_batched_matmul_f64_5x5_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=5, batch=32769, mode=accumulate | 1 | 2 | 1018886.5 | 16530.2 | 1.0% | ok |
| small_batched_matmul_f64_5x5_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=5, batch=32769, mode=accumulate | 1 | 4 | 679703.8 | 4125.1 | 0.6% | ok |
| small_batched_matmul_f64_8x8_b256_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=8, batch=256, mode=overwrite | 1 | 256 | 14178.7 | 214.3 | 1.0% | ok |
| small_batched_matmul_f64_8x8_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=8, batch=256, mode=overwrite | 1 | 128 | 20730.2 | 334.7 | 1.1% | ok |
| small_batched_matmul_f64_8x8_b256_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=8, batch=256, mode=accumulate | 1 | 256 | 14050.8 | 265.4 | 1.7% | ok |
| small_batched_matmul_f64_8x8_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=8, batch=256, mode=accumulate | 1 | 128 | 22769.3 | 297.5 | 0.8% | ok |
| small_batched_matmul_f64_8x8_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=8, batch=4096, mode=overwrite | 1 | 8 | 267929.8 | 3161.3 | 0.8% | ok |
| small_batched_matmul_f64_8x8_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=8, batch=4096, mode=overwrite | 1 | 8 | 335364.5 | 4087.9 | 1.1% | ok |
| small_batched_matmul_f64_8x8_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=8, batch=4096, mode=accumulate | 1 | 8 | 274928.6 | 7098.6 | 1.5% | ok |
| small_batched_matmul_f64_8x8_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=8, batch=4096, mode=accumulate | 1 | 8 | 368966.4 | 3545.1 | 0.8% | ok |
| small_batched_matmul_f64_8x8_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=8, batch=32769, mode=overwrite | 1 | 1 | 2094711.0 | 18651.0 | 1.0% | ok |
| small_batched_matmul_f64_8x8_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=8, batch=32769, mode=overwrite | 1 | 1 | 2760529.0 | 25436.5 | 0.7% | ok |
| small_batched_matmul_f64_8x8_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=8, batch=32769, mode=accumulate | 1 | 1 | 2402589.0 | 39587.0 | 0.9% | ok |
| small_batched_matmul_f64_8x8_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=8, batch=32769, mode=accumulate | 1 | 1 | 2973792.0 | 45656.0 | 1.5% | ok |
| transposed_block_view_c64_2x2_b4096 | — | #2752 | view | tenferro-rs | c64 | n=2, batch=4096 | 1 | 64 | 18046.7 | 533.6 | 2.1% | ok |
| transposed_block_copy_c64_2x2_b4096 | — | #2752 | copy | tenferro-rs | c64 | n=2, batch=4096 | 1 | 32 | 28893.3 | 548.1 | 4.0% | ok |
| transposed_block_view_c64_4x4_b4096 | — | #2752 | view | tenferro-rs | c64 | n=4, batch=4096 | 1 | 8 | 146783.8 | 2604.2 | 3.3% | ok |
| transposed_block_copy_c64_4x4_b4096 | — | #2752 | copy | tenferro-rs | c64 | n=4, batch=4096 | 1 | 8 | 167828.8 | 4122.1 | 1.6% | ok |
| transposed_block_view_f64_2x2_b4096 | — | #2752 | view | tenferro-rs | f64 | n=2, batch=4096 | 1 | 64 | 12259.5 | 384.9 | 5.4% | ok |
| transposed_block_copy_f64_2x2_b4096 | — | #2752 | copy | tenferro-rs | f64 | n=2, batch=4096 | 1 | 64 | 15283.6 | 237.7 | 4.2% | ok |
| transposed_block_view_f64_4x4_b4096 | — | #2752 | view | tenferro-rs | f64 | n=4, batch=4096 | 1 | 16 | 62633.9 | 719.7 | 3.7% | ok |
| transposed_block_copy_f64_4x4_b4096 | — | #2752 | copy | tenferro-rs | f64 | n=4, batch=4096 | 1 | 16 | 66820.4 | 1458.4 | 4.0% | ok |
| gemm_f32_mm256_t1 | — | #2764 #2979 #2964 #2922 | dot-general-into | tenferro-rs | f32 | n=256 | 1 | 16 | 171688.9 | 3018.5 | 2.1% | ok |
| gemm_f32_mm256_t1_pytorch | — | #2764 #2979 #2964 #2922 | pytorch | pytorch-cpu | f32 | n=256 | 1 | 16 | 163330.1 | 2690.8 | 1.7% | ok |
| gemm_c32_mm256_t1 | — | #2764 #2979 #2964 #2922 | dot-general-into | tenferro-rs | c32 | n=256 | 1 | 4 | 685161.2 | 6450.0 | 1.1% | ok |
| gemm_c32_mm256_t1_pytorch | — | #2764 #2979 #2964 #2922 | pytorch | pytorch-cpu | c32 | n=256 | 1 | 4 | 644101.8 | 12581.5 | 1.5% | ok |
| eager_sampled_einsum_at_f64_l24_r16_g32_b2048 | — | #637 | eager-at | tenferro-rs | f64 | l=24, r=16, g=32, b=2048 | 1 | 2 | 958370.0 | 15254.0 | 1.1% | ok |
| eager_sampled_einsum_at_prepared_f64_l24_r16_g32_b2048 | — | #637 | prepared-plan | tenferro-rs | f64 | l=24, r=16, g=32, b=2048 | 1 | 4 | 871677.0 | 9231.8 | 0.7% | ok |
| eager_sampled_einsum_at_f64_l24_r16_g32_b2048_pytorch | — | #637 | pytorch | pytorch-cpu | f64 | l=24, r=16, g=32, b=2048 | 1 | 1 | 8441260.0 | 47614.0 | 0.4% | ok |
| eager_leaf_owned_f64_constant_from_2048x2048_t4 | — | #2771 #2860 | eager-leaf-import | tenferro-rs | f64 | op=constant_from, shape=[2048, 2048] | 4 | 16 | 1041.4 | 119.5 | 10.7% | NOISY |
| eager_leaf_owned_f64_constant_from_2048x2048_pytorch_t4 | — | #2771 #2860 | pytorch-zero-copy | pytorch-cpu | f64 | op=constant_from, shape=[2048, 2048] | 4 | 8192 | 377.4 | 22.3 | 209.6% | NOISY |
| eager_leaf_owned_f64_constant_from_2048x2048_copy_control_t4 | — | #2771 #2860 | copy-control | rust-loop | f64 | op=constant_from, shape=[2048, 2048] | 4 | 1 | 10301050.0 | 1537107.0 | 9.1% | ok |
| eager_leaf_owned_f64_variable_from_2048x2048_t4 | — | #2771 #2860 | eager-leaf-import | tenferro-rs | f64 | op=variable_from, shape=[2048, 2048] | 4 | 16 | 1179.5 | 92.9 | 5.2% | ok |
| eager_leaf_owned_f64_variable_from_2048x2048_pytorch_t4 | — | #2771 #2860 | pytorch-zero-copy | pytorch-cpu | f64 | op=variable_from, shape=[2048, 2048] | 4 | 8192 | 376.5 | 8.7 | 207.8% | NOISY |
| eager_leaf_owned_f64_variable_from_2048x2048_copy_control_t4 | — | #2771 #2860 | copy-control | rust-loop | f64 | op=variable_from, shape=[2048, 2048] | 4 | 1 | 10008470.0 | 457450.0 | 3.7% | ok |
| softmax_f64_pool_pool4_1024x4096 | — | #2273 #2274 #2276 | pool4 | tenferro-rs | f64 | rows=1024, cols=4096, axis=0 | 4 | 1 | 4241727.0 | 14183.0 | 0.3% | ok |
| softmax_f64_pool_pytorch_t4_1024x4096 | — | #2273 #2274 #2276 | pytorch | pytorch-cpu | f64 | rows=1024, cols=4096, axis=0 | 4 | 1 | 5803255.0 | 230387.5 | 12.4% | NOISY |
| gemm_f32_mm256_t4 | — | #2764 #2979 #2964 #2922 | dot-general-into | tenferro-rs | f32 | n=256 | 4 | 32 | 93380.8 | 5615.4 | 4.6% | ok |
| gemm_f32_mm256_t4_pytorch | — | #2764 #2979 #2964 #2922 | pytorch | pytorch-cpu | f32 | n=256 | 4 | 32 | 91423.3 | 1127.6 | 1.6% | ok |
| gemm_c32_mm256_t4 | — | #2764 #2979 #2964 #2922 | dot-general-into | tenferro-rs | c32 | n=256 | 4 | 8 | 349620.4 | 2931.7 | 1.2% | ok |
| gemm_c32_mm256_t4_pytorch | — | #2764 #2979 #2964 #2922 | pytorch | pytorch-cpu | c32 | n=256 | 4 | 8 | 342463.6 | 6772.1 | 6.3% | ok |

### Latency and per-call overhead

These rows measure dispatch/operation latency; they do not measure compute throughput.

| Case ID | Layout class | Issues | Arm | Backend | Dtype | Workload | Threads | Ops/batch | Median ns/op | IQR ns | CoV | Status |
|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|---|
| two_operand_einsum_f64_2x2_string | — | #2325 #2324 | string | tenferro-rs | f64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 2048 | 1642.3 | 14.7 | 1.6% | ok |
| two_operand_einsum_f64_2x2_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | f64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 2048 | 1083.1 | 11.6 | 1.9% | ok |
| two_operand_einsum_f64_2x2_prepared | — | #2325 #2324 | prepared | tenferro-rs | f64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 4096 | 889.7 | 9.6 | 2.1% | ok |
| two_operand_einsum_f64_2x2_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | f64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 4096 | 759.0 | 9.1 | 3.0% | ok |
| two_operand_einsum_f64_2x2_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | f64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 256 | 7669.9 | 106.3 | 1.7% | ok |
| two_operand_einsum_f64_16x16_string | — | #2325 #2324 | string | tenferro-rs | f64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 1024 | 1894.7 | 19.3 | 1.2% | ok |
| two_operand_einsum_f64_16x16_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | f64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 2048 | 1344.3 | 20.0 | 2.2% | ok |
| two_operand_einsum_f64_16x16_prepared | — | #2325 #2324 | prepared | tenferro-rs | f64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 2048 | 1125.4 | 20.8 | 2.0% | ok |
| two_operand_einsum_f64_16x16_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | f64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 2048 | 1023.9 | 10.2 | 2.4% | ok |
| two_operand_einsum_f64_16x16_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | f64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 256 | 8254.6 | 51.4 | 1.3% | ok |
| two_operand_einsum_c64_2x2_string | — | #2325 #2324 | string | tenferro-rs | c64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 2048 | 1651.7 | 18.2 | 1.7% | ok |
| two_operand_einsum_c64_2x2_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | c64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 2048 | 1093.2 | 10.9 | 2.7% | ok |
| two_operand_einsum_c64_2x2_prepared | — | #2325 #2324 | prepared | tenferro-rs | c64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 2048 | 914.1 | 12.6 | 2.0% | ok |
| two_operand_einsum_c64_2x2_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | c64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 4096 | 754.5 | 10.5 | 2.3% | ok |
| two_operand_einsum_c64_2x2_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | c64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 512 | 7698.4 | 71.1 | 1.0% | ok |
| two_operand_einsum_c64_16x16_string | — | #2325 #2324 | string | tenferro-rs | c64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 1024 | 2316.1 | 13.7 | 1.8% | ok |
| two_operand_einsum_c64_16x16_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | c64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 1024 | 1742.4 | 20.3 | 1.7% | ok |
| two_operand_einsum_c64_16x16_prepared | — | #2325 #2324 | prepared | tenferro-rs | c64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 1024 | 1501.5 | 30.2 | 2.3% | ok |
| two_operand_einsum_c64_16x16_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | c64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 1024 | 1372.5 | 21.6 | 2.4% | ok |
| two_operand_einsum_c64_16x16_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | c64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 256 | 8984.1 | 203.9 | 1.4% | ok |
| two_operand_einsum_f64_abc_cef_abef_string | — | #2325 #2324 | string | tenferro-rs | f64 | m=8, k=2, n=16, format=abc,cef->abef | 1 | 1024 | 2091.2 | 48.5 | 1.7% | ok |
| two_operand_einsum_f64_abc_cef_abef_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | f64 | m=8, k=2, n=16, format=abc,cef->abef | 1 | 2048 | 1253.7 | 23.2 | 2.5% | ok |
| two_operand_einsum_f64_abc_cef_abef_prepared | — | #2325 #2324 | prepared | tenferro-rs | f64 | m=8, k=2, n=16, format=abc,cef->abef | 1 | 2048 | 1036.1 | 17.7 | 2.8% | ok |
| two_operand_einsum_f64_abc_cef_abef_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | f64 | m=8, k=2, n=16, format=abc,cef->abef | 1 | 2048 | 919.5 | 9.2 | 2.4% | ok |
| two_operand_einsum_f64_abc_cef_abef_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | f64 | m=8, k=2, n=16, format=abc,cef->abef | 1 | 256 | 9360.0 | 127.7 | 1.1% | ok |
| thin_c64_gemm_1x141_141x282_t1 | — | #2524 #2416 #1099 | dot-general | tenferro-rs | c64 | m=1, k=141, n=282 | 1 | 256 | 11893.1 | 132.7 | 1.2% | ok |
| thin_c64_gemm_1x141_141x282_t1_faer-direct | — | #2524 #2416 #1099 | faer-direct | faer-direct | c64 | m=1, k=141, n=282 | 1 | 256 | 11817.6 | 243.7 | 1.5% | ok |
| thin_c64_gemm_1x141_141x282_t1_pytorch | — | #2524 #2416 #1099 | pytorch | pytorch-cpu | c64 | m=1, k=141, n=282 | 1 | 256 | 10677.1 | 134.7 | 1.2% | ok |
| thin_c64_gemm_2x141_141x282_t1 | — | #2524 #2416 #1099 | dot-general | tenferro-rs | c64 | m=2, k=141, n=282 | 1 | 128 | 22492.6 | 268.0 | 1.0% | ok |
| thin_c64_gemm_2x141_141x282_t1_faer-direct | — | #2524 #2416 #1099 | faer-direct | faer-direct | c64 | m=2, k=141, n=282 | 1 | 128 | 24322.4 | 265.6 | 0.8% | ok |
| thin_c64_gemm_2x141_141x282_t1_pytorch | — | #2524 #2416 #1099 | pytorch | pytorch-cpu | c64 | m=2, k=141, n=282 | 1 | 128 | 17225.3 | 240.5 | 1.4% | ok |
| thin_c64_gemm_8x141_141x282_t1 | — | #2524 #2416 #1099 | dot-general | tenferro-rs | c64 | m=8, k=141, n=282 | 1 | 64 | 28636.8 | 429.2 | 1.5% | ok |
| thin_c64_gemm_8x141_141x282_t1_faer-direct | — | #2524 #2416 #1099 | faer-direct | faer-direct | c64 | m=8, k=141, n=282 | 1 | 64 | 37807.8 | 2191.5 | 3.5% | ok |
| thin_c64_gemm_8x141_141x282_t1_pytorch | — | #2524 #2416 #1099 | pytorch | pytorch-cpu | c64 | m=8, k=141, n=282 | 1 | 64 | 39284.4 | 1204.7 | 2.2% | ok |
| decode_proj_f32_eager-shared_in1024_out1024_len8 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=1024, len=8 | 1 | 8 | 338010.1 | 2551.0 | 0.7% | ok |
| decode_proj_f32_faer-direct_in1024_out1024_len8 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=1024, len=8 | 1 | 8 | 328356.0 | 4126.9 | 0.9% | ok |
| decode_proj_f32_host-sgemm_in1024_out1024_len8 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=1024, len=8 | 1 | 4 | 536768.2 | 7582.2 | 1.0% | ok |
| decode_proj_f32_pytorch_in1024_out1024_len8 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=1024, len=8 | 1 | 8 | 431618.0 | 1857.5 | 0.5% | ok |
| decode_proj_f32_eager-shared_in1024_out1024_len64 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=1024, len=64 | 1 | 4 | 719242.0 | 10061.4 | 2.0% | ok |
| decode_proj_f32_faer-direct_in1024_out1024_len64 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=1024, len=64 | 1 | 4 | 731297.5 | 15346.8 | 1.4% | ok |
| decode_proj_f32_host-sgemm_in1024_out1024_len64 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=1024, len=64 | 1 | 2 | 1052164.5 | 26340.5 | 1.3% | ok |
| decode_proj_f32_pytorch_in1024_out1024_len64 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=1024, len=64 | 1 | 4 | 892235.2 | 20316.6 | 2.0% | ok |
| decode_proj_f32_eager-shared_in1024_out1024_len512 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=1024, len=512 | 1 | 1 | 5578190.0 | 89786.5 | 1.2% | ok |
| decode_proj_f32_faer-direct_in1024_out1024_len512 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=1024, len=512 | 1 | 1 | 5494722.0 | 84339.0 | 0.9% | ok |
| decode_proj_f32_host-sgemm_in1024_out1024_len512 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=1024, len=512 | 1 | 1 | 6542097.0 | 44589.5 | 0.5% | ok |
| decode_proj_f32_pytorch_in1024_out1024_len512 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=1024, len=512 | 1 | 1 | 5223917.0 | 63589.5 | 0.7% | ok |
| decode_proj_f32_eager-shared_in1024_out4096_len8 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=4096, len=8 | 1 | 2 | 1360268.5 | 21958.8 | 0.9% | ok |
| decode_proj_f32_faer-direct_in1024_out4096_len8 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=4096, len=8 | 1 | 2 | 1354767.5 | 11730.2 | 0.7% | ok |
| decode_proj_f32_host-sgemm_in1024_out4096_len8 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=4096, len=8 | 1 | 1 | 2092472.0 | 45342.5 | 1.4% | ok |
| decode_proj_f32_pytorch_in1024_out4096_len8 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=4096, len=8 | 1 | 2 | 1740625.5 | 7352.5 | 0.3% | ok |
| decode_proj_f32_eager-shared_in1024_out4096_len64 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=4096, len=64 | 1 | 1 | 2856570.0 | 41799.5 | 1.3% | ok |
| decode_proj_f32_faer-direct_in1024_out4096_len64 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=4096, len=64 | 1 | 1 | 2866715.0 | 47389.5 | 1.5% | ok |
| decode_proj_f32_host-sgemm_in1024_out4096_len64 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=4096, len=64 | 1 | 1 | 4230570.0 | 36750.0 | 0.6% | ok |
| decode_proj_f32_pytorch_in1024_out4096_len64 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=4096, len=64 | 1 | 1 | 3511125.0 | 154893.5 | 2.4% | ok |
| decode_proj_f32_eager-shared_in1024_out4096_len512 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=4096, len=512 | 1 | 1 | 21580499.0 | 107953.0 | 0.3% | ok |
| decode_proj_f32_faer-direct_in1024_out4096_len512 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=4096, len=512 | 1 | 1 | 21661799.0 | 97072.0 | 0.4% | ok |
| decode_proj_f32_host-sgemm_in1024_out4096_len512 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=4096, len=512 | 1 | 1 | 26140098.0 | 130225.0 | 0.6% | ok |
| decode_proj_f32_pytorch_in1024_out4096_len512 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=4096, len=512 | 1 | 1 | 20379923.0 | 103394.5 | 0.3% | ok |
| decode_proj_view_operand_f32_prepared_in1024_out1024_len8_t1 | — | #2216 | prepared-view | tenferro-rs | f32 | in=1024, out=1024, len=8 | 1 | 8 | 490584.4 | 11812.4 | 4.9% | ok |
| decode_proj_contiguous_operand_f32_prepared_in1024_out1024_len8_t1 | — | #2216 | prepared-contiguous | tenferro-rs | f32 | in=1024, out=1024, len=8 | 1 | 8 | 341291.2 | 5368.5 | 1.4% | ok |
| decode_proj_view_operand_f32_pytorch_in1024_out1024_len8_t1 | — | #2216 | pytorch | pytorch-cpu | f32 | in=1024, out=1024, len=8 | 1 | 8 | 438183.0 | 2513.8 | 0.4% | ok |
| gemm_c64_mm256_t1 | — | #1900 | dot-general-shared | tenferro-rs | c64 | n=256 | 1 | 2 | 1401969.0 | 8551.5 | 0.9% | ok |
| gemm_f64_mm256_t1 | — | #1900 | dot-general-shared | tenferro-rs | f64 | n=256 | 1 | 8 | 360660.2 | 6236.4 | 2.2% | ok |
| conj_dot_f64_dot-general-rank1_len100 | — | #1615 | dot-general-rank1 | tenferro-rs | f64 | len=100 | 1 | 4096 | 754.2 | 7.6 | 3.0% | ok |
| conj_dot_f64_portable-loop_len100 | — | #1615 | portable-loop | rust-loop | f64 | len=100 | 1 | 65536 | 36.6 | 1.5 | 2.5% | ok |
| conj_dot_f64_pytorch-vdot_len100 | — | #1615 | pytorch-vdot | pytorch-cpu | f64 | len=100 | 1 | 4096 | 762.5 | 15.8 | 198.3% | NOISY |
| conj_dot_f64_dot-general-rank1_len10000 | — | #1615 | dot-general-rank1 | tenferro-rs | f64 | len=10000 | 1 | 1024 | 2592.4 | 22.9 | 1.4% | ok |
| conj_dot_f64_portable-loop_len10000 | — | #1615 | portable-loop | rust-loop | f64 | len=10000 | 1 | 512 | 5178.1 | 71.6 | 0.9% | ok |
| conj_dot_f64_pytorch-vdot_len10000 | — | #1615 | pytorch-vdot | pytorch-cpu | f64 | len=10000 | 1 | 2048 | 1714.0 | 10.0 | 1.2% | ok |
| conj_dot_f64_dot-general-rank1_len1000000 | — | #1615 | dot-general-rank1 | tenferro-rs | f64 | len=1000000 | 1 | 4 | 547508.0 | 3642.1 | 0.5% | ok |
| conj_dot_f64_portable-loop_len1000000 | — | #1615 | portable-loop | rust-loop | f64 | len=1000000 | 1 | 4 | 550263.0 | 2753.2 | 0.6% | ok |
| conj_dot_f64_pytorch-vdot_len1000000 | — | #1615 | pytorch-vdot | pytorch-cpu | f64 | len=1000000 | 1 | 4 | 552867.0 | 2365.6 | 0.4% | ok |
| conj_dot_c64_dot-general-rank1_len100 | — | #1615 | dot-general-rank1 | tenferro-rs | c64 | len=100 | 1 | 4096 | 856.0 | 4.2 | 2.1% | ok |
| conj_dot_c64_portable-loop_len100 | — | #1615 | portable-loop | rust-loop | c64 | len=100 | 1 | 32768 | 90.7 | 0.3 | 1.0% | ok |
| conj_dot_c64_pytorch-vdot_len100 | — | #1615 | pytorch-vdot | pytorch-cpu | c64 | len=100 | 1 | 4096 | 665.8 | 13.1 | 1.3% | ok |
| conj_dot_c64_dot-general-rank1_len10000 | — | #1615 | dot-general-rank1 | tenferro-rs | c64 | len=10000 | 1 | 256 | 11220.9 | 166.2 | 0.8% | ok |
| conj_dot_c64_portable-loop_len10000 | — | #1615 | portable-loop | rust-loop | c64 | len=10000 | 1 | 256 | 8508.1 | 37.5 | 0.8% | ok |
| conj_dot_c64_pytorch-vdot_len10000 | — | #1615 | pytorch-vdot | pytorch-cpu | c64 | len=10000 | 1 | 1024 | 2583.7 | 49.0 | 1.3% | ok |
| conj_dot_c64_dot-general-rank1_len1000000 | — | #1615 | dot-general-rank1 | tenferro-rs | c64 | len=1000000 | 1 | 2 | 1183896.0 | 19713.8 | 1.0% | ok |
| conj_dot_c64_portable-loop_len1000000 | — | #1615 | portable-loop | rust-loop | c64 | len=1000000 | 1 | 2 | 1224907.5 | 6869.2 | 0.7% | ok |
| conj_dot_c64_pytorch-vdot_len1000000 | — | #1615 | pytorch-vdot | pytorch-cpu | c64 | len=1000000 | 1 | 2 | 1096264.0 | 6505.5 | 0.4% | ok |
| small_solve_f64_solve-loop_k16_b64 | — | #2007 #1878 | solve-loop | tenferro-rs | f64 | k=16, batch=64 | 1 | 16 | 190957.1 | 6056.8 | 2.0% | ok |
| small_solve_f64_triangular-solve-loop_k16_b64 | — | #2007 #1878 | triangular-solve-loop | tenferro-rs | f64 | k=16, batch=64 | 1 | 16 | 100748.6 | 851.8 | 1.0% | ok |
| small_solve_f64_solve-batched_k16_b64 | — | #2007 #1878 | solve-batched | tenferro-rs | f64 | k=16, batch=64 | 1 | 16 | 110994.6 | 1560.9 | 1.2% | ok |
| small_solve_f64_pytorch-solve-batched_k16_b64 | — | #2007 #1878 | pytorch-solve-batched | pytorch-cpu | f64 | k=16, batch=64 | 1 | 16 | 134687.3 | 1759.8 | 0.9% | ok |
| small_solve_f64_pytorch-solve-triangular-batched_k16_b64 | — | #2007 #1878 | pytorch-solve-triangular-batched | pytorch-cpu | f64 | k=16, batch=64 | 1 | 64 | 28640.5 | 701.6 | 2.5% | ok |
| small_solve_f64_solve-loop_k64_b64 | — | #2007 #1878 | solve-loop | tenferro-rs | f64 | k=64, batch=64 | 1 | 2 | 1950100.5 | 29819.0 | 1.7% | ok |
| small_solve_f64_triangular-solve-loop_k64_b64 | — | #2007 #1878 | triangular-solve-loop | tenferro-rs | f64 | k=64, batch=64 | 1 | 2 | 1015858.0 | 10184.2 | 0.8% | ok |
| small_solve_f64_solve-batched_k64_b64 | — | #2007 #1878 | solve-batched | tenferro-rs | f64 | k=64, batch=64 | 1 | 2 | 1846910.5 | 53281.0 | 1.7% | ok |
| small_solve_f64_pytorch-solve-batched_k64_b64 | — | #2007 #1878 | pytorch-solve-batched | pytorch-cpu | f64 | k=64, batch=64 | 1 | 1 | 2110682.0 | 31031.0 | 2.1% | ok |
| small_solve_f64_pytorch-solve-triangular-batched_k64_b64 | — | #2007 #1878 | pytorch-solve-triangular-batched | pytorch-cpu | f64 | k=64, batch=64 | 1 | 4 | 576152.8 | 6496.5 | 0.9% | ok |
| tanh_chain_f32_compiled-prepared_k10_1024x64 | — | #1990 | compiled-prepared | tenferro-rs | f32 | rows=1024, cols=64, chain=10 | 1 | 2 | 946368.5 | 6920.8 | 0.7% | ok |
| tanh_chain_f32_eager-shared_k10_1024x64 | — | #1990 | eager-shared | tenferro-rs | f32 | rows=1024, cols=64, chain=10 | 1 | 2 | 955224.5 | 10835.2 | 1.0% | ok |
| tanh_chain_f32_compiled-prepared_k100_1024x64 | — | #1990 | compiled-prepared | tenferro-rs | f32 | rows=1024, cols=64, chain=100 | 1 | 1 | 9423835.0 | 30243.5 | 0.3% | ok |
| tanh_chain_f32_eager-shared_k100_1024x64 | — | #1990 | eager-shared | tenferro-rs | f32 | rows=1024, cols=64, chain=100 | 1 | 1 | 9327075.0 | 60889.5 | 0.6% | ok |
| tanh_chain_f32_compiled-prepared_k200_1024x64 | — | #1990 | compiled-prepared | tenferro-rs | f32 | rows=1024, cols=64, chain=200 | 1 | 1 | 18937929.0 | 56503.0 | 0.2% | ok |
| tanh_chain_f32_eager-shared_k200_1024x64 | — | #1990 | eager-shared | tenferro-rs | f32 | rows=1024, cols=64, chain=200 | 1 | 1 | 18897102.0 | 58685.0 | 0.4% | ok |
| layer_norm_f32_eager-composed_d1024_len8_b1 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=layer_norm, d=1024, len=8, batch=1 | 1 | 128 | 21814.1 | 595.6 | 1.7% | ok |
| layer_norm_f32_pytorch-fused_d1024_len8_b1 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=layer_norm, d=1024, len=8, batch=1 | 1 | 512 | 4561.3 | 53.5 | 3.9% | ok |
| layer_norm_f32_eager-single-call_d1024_len8_b1 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=layer_norm, d=1024, len=8, batch=1 | 1 | 256 | 4047.9 | 102.4 | 3.5% | ok |
| layer_norm_f32_eager-composed_d1024_len8_b8 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=layer_norm, d=1024, len=8, batch=8 | 1 | 32 | 61836.8 | 2852.4 | 3.0% | ok |
| layer_norm_f32_pytorch-fused_d1024_len8_b8 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=layer_norm, d=1024, len=8, batch=8 | 1 | 128 | 18816.3 | 343.7 | 6.6% | ok |
| layer_norm_f32_eager-single-call_d1024_len8_b8 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=layer_norm, d=1024, len=8, batch=8 | 1 | 64 | 21710.8 | 166.7 | 5.6% | ok |
| layer_norm_f32_eager-composed_d1024_len64_b1 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=layer_norm, d=1024, len=64, batch=1 | 1 | 32 | 60662.7 | 2854.5 | 3.0% | ok |
| layer_norm_f32_pytorch-fused_d1024_len64_b1 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=layer_norm, d=1024, len=64, batch=1 | 1 | 128 | 18978.8 | 217.4 | 7.6% | ok |
| layer_norm_f32_eager-single-call_d1024_len64_b1 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=layer_norm, d=1024, len=64, batch=1 | 1 | 32 | 21749.5 | 984.1 | 6.2% | ok |
| layer_norm_f32_eager-composed_d1024_len64_b8 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=layer_norm, d=1024, len=64, batch=8 | 1 | 2 | 753854.5 | 10222.2 | 1.7% | ok |
| layer_norm_f32_pytorch-fused_d1024_len64_b8 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=layer_norm, d=1024, len=64, batch=8 | 1 | 16 | 159118.4 | 2915.6 | 5.7% | ok |
| layer_norm_f32_eager-single-call_d1024_len64_b8 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=layer_norm, d=1024, len=64, batch=8 | 1 | 4 | 212039.5 | 2936.4 | 3.6% | ok |
| rms_norm_f32_eager-composed_d1024_len8_b1 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=rms_norm, d=1024, len=8, batch=1 | 1 | 128 | 11709.4 | 327.5 | 2.3% | ok |
| rms_norm_f32_pytorch-fused_d1024_len8_b1 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=rms_norm, d=1024, len=8, batch=1 | 1 | 256 | 11494.6 | 138.1 | 3.5% | ok |
| rms_norm_f32_eager-single-call_d1024_len8_b1 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=rms_norm, d=1024, len=8, batch=1 | 1 | 256 | 2823.2 | 156.6 | 7.5% | ok |
| rms_norm_f32_eager-composed_d1024_len8_b8 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=rms_norm, d=1024, len=8, batch=8 | 1 | 32 | 29716.0 | 608.9 | 7.4% | ok |
| rms_norm_f32_pytorch-fused_d1024_len8_b8 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=rms_norm, d=1024, len=8, batch=8 | 1 | 64 | 30575.8 | 319.6 | 4.0% | ok |
| rms_norm_f32_eager-single-call_d1024_len8_b8 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=rms_norm, d=1024, len=8, batch=8 | 1 | 64 | 14005.3 | 686.7 | 14.1% | NOISY |
| rms_norm_f32_eager-composed_d1024_len64_b1 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=rms_norm, d=1024, len=64, batch=1 | 1 | 64 | 31604.5 | 1307.3 | 4.4% | ok |
| rms_norm_f32_pytorch-fused_d1024_len64_b1 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=rms_norm, d=1024, len=64, batch=1 | 1 | 64 | 30607.8 | 564.3 | 5.5% | ok |
| rms_norm_f32_eager-single-call_d1024_len64_b1 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=rms_norm, d=1024, len=64, batch=1 | 1 | 64 | 13424.4 | 520.3 | 14.2% | NOISY |
| rms_norm_f32_eager-composed_d1024_len64_b8 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=rms_norm, d=1024, len=64, batch=8 | 1 | 4 | 380376.2 | 5422.8 | 1.8% | ok |
| rms_norm_f32_pytorch-fused_d1024_len64_b8 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=rms_norm, d=1024, len=64, batch=8 | 1 | 4 | 524867.8 | 8438.2 | 1.1% | ok |
| rms_norm_f32_eager-single-call_d1024_len64_b8 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=rms_norm, d=1024, len=64, batch=8 | 1 | 8 | 158906.8 | 2522.5 | 3.9% | ok |
| small_contraction_abcd-dbef-acef_f64_shared-session-default-pool_d4 | — | #1885 #1897 #1901 | shared-session-default-pool | tenferro-rs | f64 | extent=4 | 1 | 1024 | 2504.1 | 91.1 | 2.6% | ok |
| activation_erf_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=erf, rows=1024, cols=64 | 1 | 16 | 149522.8 | 2411.0 | 1.0% | ok |
| activation_erf_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=erf, rows=1024, cols=64 | 1 | 16 | 150584.8 | 3082.3 | 2.2% | ok |
| activation_erf_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=erf, rows=1024, cols=64 | 1 | 32 | 75062.8 | 1243.1 | 4.4% | ok |
| activation_sigmoid_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=sigmoid, rows=1024, cols=64 | 1 | 32 | 23869.8 | 318.3 | 1.5% | ok |
| activation_sigmoid_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=sigmoid, rows=1024, cols=64 | 1 | 64 | 23363.7 | 404.6 | 1.4% | ok |
| activation_sigmoid_f32_eager-composed_1024x64 | — | #1975 #2069 #2032 | eager-composed | tenferro-rs | f32 | op=sigmoid, rows=1024, cols=64 | 1 | 32 | 48542.1 | 2907.6 | 4.5% | ok |
| activation_sigmoid_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=sigmoid, rows=1024, cols=64 | 1 | 32 | 62735.1 | 759.2 | 5.5% | ok |
| activation_silu_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=silu, rows=1024, cols=64 | 1 | 64 | 24826.6 | 510.4 | 1.4% | ok |
| activation_silu_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=silu, rows=1024, cols=64 | 1 | 64 | 25108.8 | 733.1 | 2.4% | ok |
| activation_silu_f32_eager-composed_1024x64 | — | #1975 #2069 #2032 | eager-composed | tenferro-rs | f32 | op=silu, rows=1024, cols=64 | 1 | 32 | 60465.3 | 1555.1 | 1.9% | ok |
| activation_silu_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=silu, rows=1024, cols=64 | 1 | 32 | 63617.2 | 879.7 | 5.5% | ok |
| activation_softplus_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=softplus, rows=1024, cols=64 | 1 | 32 | 80983.4 | 803.3 | 0.7% | ok |
| activation_softplus_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=softplus, rows=1024, cols=64 | 1 | 32 | 78892.1 | 4398.7 | 3.2% | ok |
| activation_softplus_f32_eager-composed_1024x64 | — | #1975 #2069 #2032 | eager-composed | tenferro-rs | f32 | op=softplus, rows=1024, cols=64 | 1 | 16 | 106171.9 | 4733.5 | 3.5% | ok |
| activation_softplus_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=softplus, rows=1024, cols=64 | 1 | 32 | 126223.3 | 1965.1 | 2.4% | ok |
| activation_gelu_f32_eager-single-call_1024x64 | — | #1975 #2030 #2069 #2228 | eager-single-call | tenferro-rs | f32 | op=gelu, rows=1024, cols=64 | 1 | 32 | 33510.5 | 633.0 | 1.3% | ok |
| activation_gelu_f32_session-single-call_1024x64 | — | #1975 #2030 #2069 #2228 | session-single-call | tenferro-rs | f32 | op=gelu, rows=1024, cols=64 | 1 | 32 | 33267.4 | 720.2 | 1.2% | ok |
| activation_gelu_f32_pytorch_1024x64 | — | #1975 #2030 #2069 #2228 | pytorch | pytorch-cpu | f32 | op=gelu, rows=1024, cols=64 | 1 | 128 | 23049.8 | 413.4 | 5.2% | ok |
| activation_gelu_tanh_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=gelu_tanh, rows=1024, cols=64 | 1 | 16 | 103473.4 | 1546.2 | 1.6% | ok |
| activation_gelu_tanh_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=gelu_tanh, rows=1024, cols=64 | 1 | 16 | 105035.4 | 2204.2 | 2.2% | ok |
| activation_gelu_tanh_f32_eager-composed_1024x64 | — | #1975 #2069 #2032 | eager-composed | tenferro-rs | f32 | op=gelu_tanh, rows=1024, cols=64 | 1 | 8 | 218276.4 | 3775.2 | 1.5% | ok |
| activation_gelu_tanh_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=gelu_tanh, rows=1024, cols=64 | 1 | 16 | 131818.6 | 4909.3 | 2.5% | ok |
| softmax_f32_eager-single-call_len64_b8 | — | #1976 #2031 #2231 | eager-single-call | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 1 | 64 | 19758.7 | 449.0 | 1.7% | ok |
| softmax_f32_session-single-call_len64_b8 | — | #1976 #2031 #2231 | session-single-call | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 1 | 64 | 20439.9 | 341.1 | 1.4% | ok |
| softmax_f32_eager-composed_len64_b8 | — | #1976 #2031 #2231 | eager-composed | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 1 | 32 | 90554.0 | 1070.4 | 1.1% | ok |
| softmax_f32_pytorch_len64_b8 | — | #1976 #2031 #2231 | pytorch | pytorch-cpu | f32 | op=softmax, len=64, batch=8, axis=0 | 1 | 128 | 20767.5 | 233.5 | 0.8% | ok |
| softmax_f32_eager-single-call_len512_b8 | — | #1976 #2231 | eager-single-call | tenferro-rs | f32 | op=softmax, len=512, batch=8, axis=0 | 1 | 2 | 1217342.5 | 10183.8 | 1.3% | ok |
| softmax_f32_session-single-call_len512_b8 | — | #1976 #2231 | session-single-call | tenferro-rs | f32 | op=softmax, len=512, batch=8, axis=0 | 1 | 2 | 1300354.5 | 8961.8 | 1.1% | ok |
| softmax_f32_eager-composed_len512_b8 | — | #1976 #2231 | eager-composed | tenferro-rs | f32 | op=softmax, len=512, batch=8, axis=0 | 1 | 1 | 2834404.0 | 16129.5 | 0.8% | ok |
| softmax_f32_pytorch_len512_b8 | — | #1976 #2231 | pytorch | pytorch-cpu | f32 | op=softmax, len=512, batch=8, axis=0 | 1 | 2 | 1036462.0 | 17001.5 | 2.3% | ok |
| log_softmax_f32_eager-single-call_len64_b8 | — | #1976 | eager-single-call | tenferro-rs | f32 | op=log_softmax, len=64, batch=8, axis=0 | 1 | 32 | 43102.4 | 897.7 | 3.2% | ok |
| log_softmax_f32_session-single-call_len64_b8 | — | #1976 | session-single-call | tenferro-rs | f32 | op=log_softmax, len=64, batch=8, axis=0 | 1 | 32 | 43505.4 | 532.6 | 1.3% | ok |
| log_softmax_f32_eager-composed_len64_b8 | — | #1976 | eager-composed | tenferro-rs | f32 | op=log_softmax, len=64, batch=8, axis=0 | 1 | 32 | 86997.7 | 1053.2 | 1.0% | ok |
| log_softmax_f32_pytorch_len64_b8 | — | #1976 | pytorch | pytorch-cpu | f32 | op=log_softmax, len=64, batch=8, axis=0 | 1 | 128 | 19061.3 | 216.2 | 3.6% | ok |
| log_softmax_f32_eager-single-call_len512_b8 | — | #1976 | eager-single-call | tenferro-rs | f32 | op=log_softmax, len=512, batch=8, axis=0 | 1 | 2 | 1730121.5 | 25403.0 | 1.6% | ok |
| log_softmax_f32_session-single-call_len512_b8 | — | #1976 | session-single-call | tenferro-rs | f32 | op=log_softmax, len=512, batch=8, axis=0 | 1 | 2 | 1744689.0 | 19440.5 | 1.0% | ok |
| log_softmax_f32_eager-composed_len512_b8 | — | #1976 | eager-composed | tenferro-rs | f32 | op=log_softmax, len=512, batch=8, axis=0 | 1 | 1 | 2820025.0 | 21519.5 | 0.7% | ok |
| log_softmax_f32_pytorch_len512_b8 | — | #1976 | pytorch | pytorch-cpu | f32 | op=log_softmax, len=512, batch=8, axis=0 | 1 | 2 | 1168542.0 | 30596.2 | 1.5% | ok |
| masked_softmax_f32_eager-single-call_len64_b8 | — | #1976 | eager-single-call | tenferro-rs | f32 | op=masked_softmax, len=64, batch=8, axis=0 | 1 | 32 | 81330.8 | 556.4 | 0.7% | ok |
| masked_softmax_f32_session-single-call_len64_b8 | — | #1976 | session-single-call | tenferro-rs | f32 | op=masked_softmax, len=64, batch=8, axis=0 | 1 | 32 | 81232.0 | 1000.6 | 1.5% | ok |
| masked_softmax_f32_eager-composed_len64_b8 | — | #1976 | eager-composed | tenferro-rs | f32 | op=masked_softmax, len=64, batch=8, axis=0 | 1 | 32 | 97359.4 | 1585.2 | 1.4% | ok |
| masked_softmax_f32_pytorch_len64_b8 | — | #1976 | pytorch | pytorch-cpu | f32 | op=masked_softmax, len=64, batch=8, axis=0 | 1 | 64 | 51031.6 | 555.7 | 1.0% | ok |
| masked_softmax_f32_eager-single-call_len512_b8 | — | #1976 | eager-single-call | tenferro-rs | f32 | op=masked_softmax, len=512, batch=8, axis=0 | 1 | 1 | 4287970.0 | 39482.5 | 0.6% | ok |
| masked_softmax_f32_session-single-call_len512_b8 | — | #1976 | session-single-call | tenferro-rs | f32 | op=masked_softmax, len=512, batch=8, axis=0 | 1 | 1 | 4274102.0 | 33918.5 | 0.9% | ok |
| masked_softmax_f32_eager-composed_len512_b8 | — | #1976 | eager-composed | tenferro-rs | f32 | op=masked_softmax, len=512, batch=8, axis=0 | 1 | 1 | 4178401.0 | 60162.5 | 1.1% | ok |
| masked_softmax_f32_pytorch_len512_b8 | — | #1976 | pytorch | pytorch-cpu | f32 | op=masked_softmax, len=512, batch=8, axis=0 | 1 | 1 | 2621515.0 | 18691.5 | 0.9% | ok |
| softmax_f32_eager-single-call_len64_b8_t1 | — | #2233 #2235 | eager-single-call | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 1 | 64 | 20024.3 | 438.0 | 2.5% | ok |
| softmax_f32_eager-composed_len64_b8_t1 | — | #2233 #2235 | eager-composed | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 1 | 32 | 92895.5 | 658.3 | 0.8% | ok |
| softmax_f32_pytorch_len64_b8_t1 | — | #2233 #2235 | pytorch | pytorch-cpu | f32 | op=softmax, len=64, batch=8, axis=0 | 1 | 128 | 20431.8 | 417.0 | 1.5% | ok |
| reduce_mean_f32_eager-single-call_1024x64_axis0 | — | #1976 | eager-single-call | tenferro-rs | f32 | rows=1024, cols=64, axis=0 | 1 | 512 | 6549.6 | 57.2 | 1.0% | ok |
| reduce_mean_f32_session-single-call_1024x64_axis0 | — | #1976 | session-single-call | tenferro-rs | f32 | rows=1024, cols=64, axis=0 | 1 | 512 | 4567.0 | 99.5 | 1.4% | ok |
| reduce_mean_f32_eager-composed_1024x64_axis0 | — | #1976 | eager-composed | tenferro-rs | f32 | rows=1024, cols=64, axis=0 | 1 | 512 | 6362.1 | 87.0 | 0.9% | ok |
| reduce_mean_f32_pytorch_1024x64_axis0 | — | #1976 | pytorch | pytorch-cpu | f32 | rows=1024, cols=64, axis=0 | 1 | 512 | 4815.6 | 35.6 | 0.6% | ok |
| take_along_axis_rows_f64_eager-single-call_n64_b256 | — | #2008 | eager-single-call | tenferro-rs | f64 | n=64, batch=256, axis=0 | 1 | 1 | 5614736.0 | 57496.5 | 1.0% | ok |
| take_along_axis_rows_f64_session-single-call_n64_b256 | — | #2008 | session-single-call | tenferro-rs | f64 | n=64, batch=256, axis=0 | 1 | 1 | 5614327.0 | 62141.5 | 0.9% | ok |
| take_along_axis_rows_f64_eager-gather-prebuilt_n64_b256 | — | #2008 | eager-gather-prebuilt | tenferro-rs | f64 | n=64, batch=256, axis=0 | 1 | 1 | 5527207.0 | 109104.5 | 2.4% | ok |
| take_along_axis_rows_f64_pytorch_n64_b256 | — | #2008 | pytorch | pytorch-cpu | f64 | n=64, batch=256, axis=0 | 1 | 1 | 3845149.0 | 8681.0 | 0.3% | ok |
| lstsq_f64_eager-shared_m768_n384_rhs16 | — | #2027 | eager-shared | tenferro-rs | f64 | operation=lstsq | 1 | 1 | 9176844.0 | 78327.5 | 0.6% | ok |
| lstsq_f64_pytorch_m768_n384_rhs16 | — | #2027 | pytorch | pytorch-cpu | f64 | operation=lstsq | 1 | 1 | 4379215.0 | 58502.5 | 0.8% | ok |
| triangular_f64_concrete-shared_n4096_rhs64 | — | #2028 | concrete-shared | tenferro-rs | f64 | operation=triangular | 1 | 1 | 19815537.0 | 355254.5 | 1.6% | ok |
| triangular_f64_pytorch_n4096_rhs64 | — | #2028 | pytorch | pytorch-cpu | f64 | operation=triangular | 1 | 1 | 15036559.0 | 476367.0 | 2.1% | ok |
| reshape_f64_concrete-shared_n33554432_to8192x4096 | — | #2029 | concrete-shared | tenferro-rs | f64 | operation=reshape | 1 | 1 | 140789551.0 | 164933.5 | 0.1% | ok |
| reshape_f64_pytorch_n33554432_to8192x4096 | — | #2029 | pytorch | pytorch-cpu | f64 | operation=reshape | 1 | 1 | 88258915.0 | 1238939.5 | 0.9% | ok |
| metadata_transpose_view_f64_rank8_t1 | — | #2180 | metadata-clone | tenferro-rs | f64 | shape=[2, 2, 2, 2, 2, 2, 2, 2] | 1 | 16384 | 51.9 | 0.9 | 65.5% | NOISY |
| metadata_transpose_view_f64_rank8_t1_julia-base | — | #2180 | julia-base | julia-base | f64 | shape=[2, 2, 2, 2, 2, 2, 2, 2] | 1 | 1048576 | 0.3 | 0.3 | 35.2% | NOISY |
| followup_structural_broadcast_in_dim_direct-shared | — | #2021 | direct-shared | tenferro-rs | f64 | case_id=structural.broadcast_in_dim, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8192, 1], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 75939672.0 | 918996.0 | 0.8% | ok |
| followup_structural_broadcast_in_dim_pytorch | — | #2021 | pytorch | pytorch-cpu | f64 | case_id=structural.broadcast_in_dim, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8192, 1], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 75091440.0 | 479607.5 | 0.6% | ok |
| followup_real_tanh_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.tanh, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 49687544.0 | 841309.5 | 1.3% | ok |
| followup_real_tanh_jax | — | #2033 | jax | jax-cpu | f64 | case_id=real.tanh, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 30261898.0 | 736490.0 | 2.0% | ok |
| followup_real_log1p_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.log1p, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 20384598.0 | 1137757.5 | 3.7% | ok |
| followup_real_log1p_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.log1p, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 16179983.0 | 355669.5 | 1.4% | ok |
| followup_real_cos_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.cos, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 15681814.0 | 388817.0 | 2.8% | ok |
| followup_real_cos_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.cos, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 26577773.0 | 245410.0 | 0.6% | ok |
| followup_real_sin_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.sin, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 15695864.0 | 545542.0 | 3.7% | ok |
| followup_real_sin_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.sin, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 27302790.0 | 640656.5 | 1.6% | ok |
| followup_real_exp_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.exp, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 13283933.0 | 587861.0 | 2.5% | ok |
| followup_real_exp_jax | — | #2033 | jax | jax-cpu | f64 | case_id=real.exp, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 37410255.0 | 494296.0 | 1.5% | ok |
| followup_real_expm1_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.expm1, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 9671792.0 | 176892.0 | 13.2% | NOISY |
| followup_real_expm1_jax | — | #2033 | jax | jax-cpu | f64 | case_id=real.expm1, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 16023998.0 | 511093.0 | 7.5% | ok |
| followup_real_pow_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.pow, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 52348915.0 | 129527.5 | 0.2% | ok |
| followup_real_pow_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.pow, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 28999974.0 | 176830.5 | 0.5% | ok |
| followup_complex_exp_direct-shared | — | #2033 | direct-shared | tenferro-rs | c64 | case_id=complex.exp, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [4194304], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 40785900.0 | 164032.0 | 0.3% | ok |
| followup_complex_exp_julia-base | — | #2033 | julia-base | julia-base | c64 | case_id=complex.exp, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [4194304], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 58023594.0 | 477908.5 | 0.6% | ok |
| followup_real_log_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.log, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 44950366.0 | 1503387.5 | 2.1% | ok |
| followup_real_log_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.log, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 26767269.0 | 323909.5 | 0.7% | ok |
| followup_real_reduce_max_axis1_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_max_axis1, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 2 | 1323207.0 | 7763.2 | 0.4% | ok |
| followup_real_reduce_max_axis1_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_max_axis1, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 1359725.0 | 82922.0 | 20.7% | NOISY |
| followup_real_reduce_prod_strided_axis_direct-shared | strided_axis | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_prod_axis1, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'}, layout_class=strided_axis | 1 | 2 | 1181230.0 | 8395.5 | 0.6% | ok |
| followup_real_reduce_prod_strided_axis_pytorch | strided_axis | #2034 | pytorch | pytorch-cpu | f64 | case_id=real.reduce_prod_axis1, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'}, layout_class=strided_axis | 1 | 2 | 1786792.5 | 8101.0 | 0.8% | ok |
| followup_real_reduce_sum_strided_axis_direct-shared | strided_axis | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_sum_axis1, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'}, layout_class=strided_axis | 1 | 2 | 1167660.5 | 9358.8 | 0.6% | ok |
| followup_real_reduce_sum_strided_axis_pytorch | strided_axis | #2034 | pytorch | pytorch-cpu | f64 | case_id=real.reduce_sum_axis1, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'}, layout_class=strided_axis | 1 | 2 | 1787191.5 | 8934.0 | 0.3% | ok |
| followup_real_reduce_max_axis0_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_max_axis0, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 2 | 1730235.0 | 22337.2 | 1.6% | ok |
| followup_real_reduce_max_axis0_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_max_axis0, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 1349321.0 | 19289.5 | 48.5% | NOISY |
| followup_real_reduce_min_axis1_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_min_axis1, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [4096, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 10815208.0 | 217171.0 | 1.5% | ok |
| followup_real_reduce_min_axis1_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_min_axis1, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [4096, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 8419545.0 | 746903.0 | 6.1% | ok |
| followup_real_reduce_min_axis0_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_min_axis0, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 2 | 1730498.5 | 14407.5 | 0.7% | ok |
| followup_real_reduce_min_axis0_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_min_axis0, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 1528628.0 | 29721.0 | 33.2% | NOISY |
| followup_real_reduce_max_all_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_max_all, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [8192, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 26809407.0 | 886500.0 | 2.5% | ok |
| followup_real_reduce_max_all_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_max_all, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [8192, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 27707306.0 | 363128.0 | 0.9% | ok |
| followup_real_reduce_min_all_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_min_all, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [8192, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 28796569.0 | 938249.5 | 2.9% | ok |
| followup_real_reduce_min_all_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_min_all, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [8192, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 23652697.0 | 1514132.0 | 4.7% | ok |
| followup_complex_norm_fro_direct-shared | — | #2035 | direct-shared | tenferro-rs | c64 | case_id=complex.norm_fro, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [2048, 1536], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 1951255.0 | 22967.5 | 0.7% | ok |
| followup_complex_norm_fro_jax | — | #2035 | jax | jax-cpu | c64 | case_id=complex.norm_fro, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [2048, 1536], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 4596302.0 | 110592.5 | 2.8% | ok |
| followup_index_gather_direct-shared | — | #2036 #1719 | direct-shared | tenferro-rs | f64 | case_id=index.gather, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [262144], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 4 | 457289.8 | 21021.9 | 3.3% | ok |
| followup_index_gather_jax | — | #2036 #1719 | jax | jax-cpu | f64 | case_id=index.gather, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [262144], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 4 | 339285.2 | 10162.6 | 2.5% | ok |
| followup_index_scatter_direct-shared | — | #2036 #1719 | direct-shared | tenferro-rs | f64 | case_id=index.scatter, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [262144], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 2 | 768384.5 | 11243.8 | 1.6% | ok |
| followup_index_scatter_pytorch | — | #2036 #1719 | pytorch | pytorch-cpu | f64 | case_id=index.scatter, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [262144], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 4 | 866317.5 | 4497.4 | 0.8% | ok |
| followup_index_dynamic_update_slice_direct-shared | — | #2036 #1719 | direct-shared | tenferro-rs | f64 | case_id=index.dynamic_update_slice, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [2097152], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 2 | 1710207.0 | 13193.5 | 1.2% | ok |
| followup_index_dynamic_update_slice_jax | — | #2036 #1719 | jax | jax-cpu | f64 | case_id=index.dynamic_update_slice, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [2097152], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 2 | 6547021.5 | 161792.5 | 1.5% | ok |
| followup_perm_reverse_15d_3_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.reverse_15d_3, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 71420642.0 | 1232994.5 | 2.3% | ok |
| followup_perm_reverse_15d_3_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.reverse_15d_3, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 67187592.0 | 1410735.0 | 1.5% | ok |
| followup_structural_transpose_direct-shared | — | #2037 #2228 | direct-shared | tenferro-rs | f64 | case_id=structural.transpose, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4096, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 78178872.0 | 794810.5 | 0.7% | ok |
| followup_structural_transpose_pytorch | — | #2037 #2228 | pytorch | pytorch-cpu | f64 | case_id=structural.transpose, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4096, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 65144876.0 | 780641.5 | 1.3% | ok |
| followup_perm_reverse_23d_2_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.reverse_23d_2, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 20926752.0 | 742785.5 | 3.4% | ok |
| followup_perm_reverse_23d_2_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.reverse_23d_2, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 39759602.0 | 856632.5 | 1.9% | ok |
| followup_perm_transpose_3d_256_201_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.transpose_3d_256_201, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [256, 256, 256], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 69877912.0 | 2253308.0 | 2.3% | ok |
| followup_perm_transpose_3d_256_201_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.transpose_3d_256_201, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [256, 256, 256], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 73831673.0 | 2618098.0 | 2.8% | ok |
| followup_perm_cyclic_15d_3_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.cyclic_15d_3, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 46842280.0 | 273424.0 | 1.4% | ok |
| followup_perm_cyclic_15d_3_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.cyclic_15d_3, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 42785225.0 | 213261.0 | 0.6% | ok |
| followup_perm_transpose_3d_256_102_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.transpose_3d_256_102, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [256, 256, 256], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 52548423.0 | 2109489.0 | 2.2% | ok |
| followup_perm_transpose_3d_256_102_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.transpose_3d_256_102, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [256, 256, 256], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 50811350.0 | 329378.5 | 0.4% | ok |
| followup_perm_tn_light_415_24d_scattered_to_colmajor_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.tn_light_415_24d_scattered_to_colmajor, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 44675114.0 | 370500.5 | 0.7% | ok |
| followup_perm_tn_light_415_24d_scattered_to_colmajor_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.tn_light_415_24d_scattered_to_colmajor, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 44478936.0 | 258888.5 | 0.4% | ok |
| followup_perm_tn_light_415_24d_contiguous_same_perm_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.tn_light_415_24d_contiguous_same_perm, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 43852363.0 | 578877.5 | 0.9% | ok |
| followup_perm_tn_light_415_24d_contiguous_same_perm_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.tn_light_415_24d_contiguous_same_perm, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 43722252.0 | 244644.5 | 0.4% | ok |
| followup_perm_rotation_6d_32_32_32_32_16_16_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.rotation_6d_32_32_32_32_16_16, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [32, 32, 32, 32, 16, 16], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 793172929.0 | 10414439.5 | 1.2% | ok |
| followup_perm_rotation_6d_32_32_32_32_16_16_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.rotation_6d_32_32_32_32_16_16, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [32, 32, 32, 32, 16, 16], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 863321346.0 | 10899682.5 | 0.8% | ok |
| followup_structural_extract_diagonal_direct-shared | — | #2038 #2228 | direct-shared | tenferro-rs | f64 | case_id=structural.extract_diagonal, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 43122021.0 | 495545.5 | 0.8% | ok |
| followup_structural_extract_diagonal_jax | — | #2038 #2228 | jax | jax-cpu | f64 | case_id=structural.extract_diagonal, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 48500396.0 | 564657.5 | 0.9% | ok |
| followup_fft_irfft_direct-shared | — | #2039 #2230 #2228 | direct-shared | tenferro-rs | c32 | case_id=fft.irfft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [524289], 'dtype': 'c32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_fft_irfft_mkl-dfti | — | #2039 #2230 #2228 | mkl-dfti | mkl-dfti | c32 | case_id=fft.irfft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [524289], 'dtype': 'c32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_fft_rfft_direct-shared | — | #2039 #2230 #2228 | direct-shared | tenferro-rs | f32 | case_id=fft.rfft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'f32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_fft_rfft_mkl-dfti | — | #2039 #2230 #2228 | mkl-dfti | mkl-dfti | f32 | case_id=fft.rfft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'f32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_fft_fft_direct-shared | — | #2039 #2228 | direct-shared | tenferro-rs | c64 | case_id=fft.fft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_fft_fft_mkl-dfti | — | #2039 #2228 | mkl-dfti | mkl-dfti | c64 | case_id=fft.fft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_fft_ifft_direct-shared | — | #2039 #2228 | direct-shared | tenferro-rs | c32 | case_id=fft.ifft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'c32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_fft_ifft_mkl-dfti | — | #2039 #2228 | mkl-dfti | mkl-dfti | c32 | case_id=fft.ifft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'c32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_metadata_transpose_view_metadata | — | #2040 #1719 | metadata | tenferro-rs | f64 | case_id=metadata.transpose_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 16384 | 188.3 | 3.2 | 2.1% | ok |
| followup_metadata_transpose_view_julia-base | — | #2040 #1719 | julia-base | julia-base | f64 | case_id=metadata.transpose_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 1864135 | 1.0 | 0.0 | 3.3% | ok |
| followup_metadata_transpose_view_metadata-host-dyn | — | #2040 #1719 | metadata-host-dyn | tenferro-rs | f64 | case_id=metadata.transpose_view, rust_path=metadata-host-dyn, reference_path=julia-base, fixture={'input_shape': [2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 8192 | 222.8 | 2.6 | 3.3% | ok |
| followup_metadata_transpose_view_metadata-host-static | — | #2040 #1719 | metadata-host-static | tenferro-rs | f64 | case_id=metadata.transpose_view, rust_path=metadata-host-static, reference_path=julia-base, fixture={'input_shape': [2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 8192 | 189.5 | 3.5 | 3.7% | ok |
| followup_metadata_slice_view_metadata | — | #2040 #1719 | metadata | tenferro-rs | f64 | case_id=metadata.slice_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 8192 | 276.1 | 2.5 | 3.2% | ok |
| followup_metadata_slice_view_julia-base | — | #2040 #1719 | julia-base | julia-base | f64 | case_id=metadata.slice_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 16256 | 4.3 | 1.6 | 19.9% | NOISY |
| followup_metadata_slice_view_metadata-host-dyn | — | #2040 #1719 | metadata-host-dyn | tenferro-rs | f64 | case_id=metadata.slice_view, rust_path=metadata-host-dyn, reference_path=julia-base, fixture={'input_shape': [4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 8192 | 323.0 | 26.7 | 5.2% | ok |
| followup_metadata_slice_view_metadata-host-static | — | #2040 #1719 | metadata-host-static | tenferro-rs | f64 | case_id=metadata.slice_view, rust_path=metadata-host-static, reference_path=julia-base, fixture={'input_shape': [4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 8192 | 257.1 | 24.1 | 6.1% | ok |
| followup_metadata_reshape_view_metadata | — | #2040 #1719 | metadata | tenferro-rs | f64 | case_id=metadata.reshape_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [1024], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 8192 | 289.2 | 4.4 | 1.5% | ok |
| followup_metadata_reshape_view_julia-base | — | #2040 #1719 | julia-base | julia-base | f64 | case_id=metadata.reshape_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [1024], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 63550 | 10.2 | 2.1 | 25.4% | NOISY |
| followup_metadata_reshape_view_metadata-host-dyn | — | #2040 #1719 | metadata-host-dyn | tenferro-rs | f64 | case_id=metadata.reshape_view, rust_path=metadata-host-dyn, reference_path=julia-base, fixture={'input_shape': [1024], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 8192 | 321.3 | 9.0 | 4.9% | ok |
| followup_metadata_reshape_view_metadata-host-static | — | #2040 #1719 | metadata-host-static | tenferro-rs | f64 | case_id=metadata.reshape_view, rust_path=metadata-host-static, reference_path=julia-base, fixture={'input_shape': [1024], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 8192 | 328.6 | 23.6 | 4.2% | ok |
| typed_elemwise_f64_add_held_len16 | — | #2139 | tenferro | tenferro-rs | f64 | n=16, route=held | 1 | 4096 | 684.3 | 3.2 | 2.5% | ok |
| typed_elemwise_f64_add_held_len16_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=16, route=held | 1 | 4096 | 850.5 | 9.0 | 0.9% | ok |
| typed_elemwise_f64_add_into_held_len16 | — | #2139 | tenferro | tenferro-rs | f64 | n=16, route=into_held | 1 | 4096 | 518.0 | 3.2 | 0.7% | ok |
| typed_elemwise_f64_add_into_held_len16_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=16, route=into_held | 1 | 4096 | 799.8 | 6.4 | 0.6% | ok |
| typed_elemwise_f64_add_held_len256 | — | #2139 | tenferro | tenferro-rs | f64 | n=256, route=held | 1 | 2048 | 767.6 | 12.2 | 3.1% | ok |
| typed_elemwise_f64_add_held_len256_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=256, route=held | 1 | 2048 | 896.1 | 19.2 | 1.7% | ok |
| typed_elemwise_f64_add_into_held_len256 | — | #2139 | tenferro | tenferro-rs | f64 | n=256, route=into_held | 1 | 4096 | 551.2 | 4.8 | 1.0% | ok |
| typed_elemwise_f64_add_into_held_len256_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=256, route=into_held | 1 | 4096 | 834.8 | 8.1 | 0.9% | ok |
| typed_elemwise_f64_add_held_len4096 | — | #2139 | tenferro | tenferro-rs | f64 | n=4096, route=held | 1 | 512 | 2264.3 | 48.6 | 7.8% | ok |
| typed_elemwise_f64_add_held_len4096_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=4096, route=held | 1 | 512 | 2303.8 | 105.9 | 8.9% | ok |
| typed_elemwise_f64_add_into_held_len4096 | — | #2139 | tenferro | tenferro-rs | f64 | n=4096, route=into_held | 1 | 2048 | 1578.6 | 3.6 | 0.4% | ok |
| typed_elemwise_f64_add_into_held_len4096_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=4096, route=into_held | 1 | 2048 | 1559.8 | 9.4 | 0.5% | ok |
| tiny_matmul_2x2_typed_held | — | #2139 | tenferro | tenferro-rs | f64 | n=2 | 1 | 4096 | 794.6 | 6.3 | 2.5% | ok |
| tiny_matmul_2x2_typed_held_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=2 | 1 | 4096 | 923.0 | 16.6 | 208.4% | NOISY |
| analytic_neg_f64_sweep_8MiB_t1 | — | #2139 | tenferro | tenferro-rs | f64 | n=1048576 | 1 | 2 | 577876.5 | 8759.0 | 3.0% | ok |
| analytic_neg_f64_sweep_8MiB_t1_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=1048576 | 1 | 4 | 621259.8 | 5302.1 | 1.7% | ok |
| analytic_neg_f64_sweep_32MiB_t1 | — | #2139 | tenferro | tenferro-rs | f64 | n=4194304 | 1 | 1 | 2284864.0 | 17759.0 | 0.8% | ok |
| analytic_neg_f64_sweep_32MiB_t1_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=4194304 | 1 | 1 | 9130247.0 | 254043.0 | 1.5% | ok |
| gemm_bound_f64_t1_t8_scaling | — | #2141 | tenferro | tenferro-rs | f64 | n=1536 | 1 | 1 | 80416451.0 | 1266856.5 | 1.2% | ok |
| gemm_bound_f64_t1_t8_scaling_pytorch | — | #2141 | pytorch | pytorch-cpu | f64 | n=1536 | 1 | 1 | 67238710.0 | 190397.5 | 0.3% | ok |
| lu_batched_f64_factor_n8_b1024 | — | #2142 | tenferro | tenferro-rs | f64 | n=8, batch=1024, op=factor | 1 | 8 | 310560.9 | 4939.4 | 1.2% | ok |
| lu_batched_f64_factor_n8_b1024_host | — | #2142 | host | rust-loop | f64 | n=8, batch=1024, op=factor | 1 | 8 | 376353.4 | 7536.8 | 1.5% | ok |
| lu_batched_f64_solve_n8_b1024 | — | #2142 | tenferro | tenferro-rs | f64 | n=8, batch=1024, op=solve | 1 | 16 | 149728.3 | 2485.1 | 1.2% | ok |
| lu_batched_f64_solve_n8_b1024_pytorch | — | #2142 | pytorch | pytorch-cpu | f64 | n=8, batch=1024, op=solve | 1 | 16 | 220780.9 | 2466.4 | 0.7% | ok |
| lu_batched_f64_factor_n16_b1024 | — | #2142 | tenferro | tenferro-rs | f64 | n=16, batch=1024, op=factor | 1 | 2 | 999818.5 | 10768.5 | 1.1% | ok |
| lu_batched_f64_factor_n16_b1024_host | — | #2142 | host | rust-loop | f64 | n=16, batch=1024, op=factor | 1 | 2 | 1700390.5 | 15478.8 | 0.8% | ok |
| lu_batched_f64_solve_n16_b1024 | — | #2142 | tenferro | tenferro-rs | f64 | n=16, batch=1024, op=solve | 1 | 8 | 435841.1 | 7212.9 | 2.0% | ok |
| lu_batched_f64_solve_n16_b1024_pytorch | — | #2142 | pytorch | pytorch-cpu | f64 | n=16, batch=1024, op=solve | 1 | 8 | 444858.9 | 6500.4 | 2.3% | ok |
| axpby_accum_strided_dest_f64_block | — | #2143 | tenferro | tenferro-rs | f64 | n=64 | 1 | 512 | 4054.1 | 125.6 | 5.7% | ok |
| axpby_accum_strided_dest_f64_block_host | — | #2143 | host | rust-loop | f64 | n=64 | 1 | 512 | 4273.7 | 65.6 | 3.0% | ok |
| eager_leaf_import_f32_variable_from_784x128 | — | #2771 | owned-import | tenferro-rs | f32 | rows=784, cols=128, op=variable_from | 1 | 1337 | 443.7 | 49.9 | 7.9% | ok |
| eager_leaf_import_f32_variable_from_784x128_payload-build | — | #2771 | payload-build | tenferro-rs | f32 | rows=784, cols=128, op=variable_from | 1 | 16 | 103583.7 | 3455.4 | 4.9% | ok |
| runtime_run_input_list_f64_run_in1_n8 | — | #2791 | run | tenferro-rs | f64 | n=8, inputs=1 | 1 | 2048 | 970.1 | 7.8 | 0.9% | ok |
| runtime_run_input_list_f64_run_cached_in1_n8 | — | #2791 | run_cached | tenferro-rs | f64 | n=8, inputs=1 | 1 | 4096 | 808.4 | 8.6 | 0.8% | ok |
| runtime_run_input_list_f64_run_in4_n8 | — | #2791 | run | tenferro-rs | f64 | n=8, inputs=4 | 1 | 1024 | 3693.0 | 22.8 | 1.0% | ok |
| runtime_run_input_list_f64_run_cached_in4_n8 | — | #2791 | run_cached | tenferro-rs | f64 | n=8, inputs=4 | 1 | 1024 | 3126.1 | 32.4 | 0.9% | ok |
| runtime_node_cost_f64_single_node_run_cached | — | #2834 | single_node | tenferro-rs | f64 | n=4096, nodes=1 | 1 | 256 | 5350.9 | 89.4 | 1.2% | ok |
| runtime_node_cost_f64_sin_chain_nodes200_run_cached | — | #2834 | chain | tenferro-rs | f64 | n=4096, nodes=200 | 1 | 4 | 998128.5 | 13030.5 | 0.8% | ok |
| small_grad_qr_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=qr, n=4 | 1 | 128 | 22468.9 | 271.8 | 1.1% | ok |
| small_grad_qr_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=qr, n=4 | 1 | 64 | 47046.8 | 554.0 | 0.9% | ok |
| small_grad_qr_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=qr, n=16 | 1 | 64 | 33189.1 | 829.3 | 1.8% | ok |
| small_grad_qr_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=qr, n=16 | 1 | 64 | 52041.2 | 750.0 | 0.9% | ok |
| small_grad_eigh_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=eigh, n=4 | 1 | 128 | 29967.8 | 231.1 | 0.6% | ok |
| small_grad_eigh_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=eigh, n=4 | 1 | 64 | 48075.0 | 555.9 | 1.4% | ok |
| small_grad_eigh_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=eigh, n=16 | 1 | 64 | 60749.2 | 602.5 | 1.7% | ok |
| small_grad_eigh_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=eigh, n=16 | 1 | 64 | 61273.2 | 685.0 | 0.8% | ok |
| small_grad_lu_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=lu, n=4 | 1 | 128 | 15432.9 | 161.3 | 0.8% | ok |
| small_grad_lu_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=lu, n=4 | 1 | 64 | 51824.4 | 660.1 | 0.9% | ok |
| small_grad_lu_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=lu, n=16 | 1 | 128 | 22387.5 | 326.2 | 1.0% | ok |
| small_grad_lu_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=lu, n=16 | 1 | 64 | 55691.9 | 950.2 | 1.5% | ok |
| small_grad_svd_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=svd, n=4 | 1 | 64 | 47320.8 | 222.8 | 0.4% | ok |
| small_grad_svd_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=svd, n=4 | 1 | 32 | 70643.4 | 823.3 | 1.5% | ok |
| small_grad_svd_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=svd, n=16 | 1 | 32 | 98224.2 | 669.6 | 0.8% | ok |
| small_grad_svd_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=svd, n=16 | 1 | 32 | 95881.7 | 988.3 | 0.9% | ok |
| small_grad_solve_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=solve, n=4 | 1 | 256 | 11043.8 | 26.5 | 0.6% | ok |
| small_grad_solve_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=solve, n=4 | 1 | 64 | 38924.4 | 469.3 | 1.1% | ok |
| small_grad_solve_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=solve, n=16 | 1 | 128 | 15788.6 | 124.7 | 0.9% | ok |
| small_grad_solve_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=solve, n=16 | 1 | 64 | 43817.4 | 820.2 | 1.4% | ok |
| fft_contiguous_axis_c64_fft-executor_n128 | contiguous_axis | #1765 | fft-executor | tenferro-rs | c64 | n=128, layout_class=contiguous_axis, axis=0 | 1 | 1 | 6341483.0 | 93808.5 | 2.1% | ok |
| fft_contiguous_axis_c64_pytorch_n128 | contiguous_axis | #1765 | pytorch | pytorch-cpu | c64 | n=128, layout_class=contiguous_axis, axis=2 | 1 | 1 | 11128886.0 | 337136.0 | 2.3% | ok |
| fft_strided_axis_c64_fft-executor_n128 | strided_axis | #1765 | fft-executor | tenferro-rs | c64 | n=128, layout_class=strided_axis, axis=2 | 1 | 1 | 20365698.0 | 920885.5 | 3.0% | ok |
| fft_strided_axis_c64_pytorch_n128 | strided_axis | #1765 | pytorch | pytorch-cpu | c64 | n=128, layout_class=strided_axis, axis=0 | 1 | 1 | 14346308.0 | 213479.0 | 1.4% | ok |
| degenerate_dot_hadamard_f64_dot-general-shared_n1024 | — | #2111 | dot-general-shared | tenferro-rs | f64 | form=hadamard, n=1024 | 1 | 2 | 867933.5 | 8163.8 | 1.4% | ok |
| degenerate_dot_hadamard_f64_pytorch_n1024 | — | #2111 | pytorch | pytorch-cpu | f64 | form=hadamard, n=1024 | 1 | 2 | 874394.5 | 8976.0 | 1.6% | ok |
| degenerate_dot_outer_f64_dot-general-shared_n1024 | — | #2111 | dot-general-shared | tenferro-rs | f64 | form=outer, n=1024 | 1 | 2 | 341998.5 | 9484.0 | 4.8% | ok |
| degenerate_dot_outer_f64_pytorch_n1024 | — | #2111 | pytorch | pytorch-cpu | f64 | form=outer, n=1024 | 1 | 8 | 1545691.1 | 29095.4 | 2.8% | ok |
| degenerate_dot_rank0_f64_dot-general-shared_n1024 | — | #2111 | dot-general-shared | tenferro-rs | f64 | form=rank0, n=1024 | 1 | 1 | 2011807.0 | 23060.0 | 2.9% | ok |
| degenerate_dot_rank0_f64_pytorch_n1024 | — | #2111 | pytorch | pytorch-cpu | f64 | form=rank0, n=1024 | 1 | 4 | 583730.2 | 3317.8 | 0.8% | ok |
| erased_add_f64_session-add_n256 | — | #1766 | session-add | tenferro-rs | f64 | n=256 | 1 | 4096 | 581.0 | 11.8 | 6.1% | ok |
| erased_add_f64_pytorch_n256 | — | #1766 | pytorch | pytorch-cpu | f64 | n=256 | 1 | 4096 | 901.2 | 23.3 | 2.0% | ok |
| erased_add_f64_session-add_n4096 | — | #1766 | session-add | tenferro-rs | f64 | n=4096 | 1 | 512 | 2000.8 | 34.2 | 7.5% | ok |
| erased_add_f64_pytorch_n4096 | — | #1766 | pytorch | pytorch-cpu | f64 | n=4096 | 1 | 1024 | 2220.9 | 74.7 | 8.4% | ok |
| erased_add_f64_session-add_n1048576 | — | #1766 | session-add | tenferro-rs | f64 | n=1048576 | 1 | 2 | 859328.5 | 5707.0 | 1.2% | ok |
| erased_add_f64_pytorch_n1048576 | — | #1766 | pytorch | pytorch-cpu | f64 | n=1048576 | 1 | 4 | 868873.2 | 4154.5 | 0.8% | ok |
| axpby_strided_source_f64_1024x1024_t1 | — | #2220 #2214 | strided-source | tenferro-rs | f64 | n=1024 | 1 | 2 | 1698359.5 | 98822.0 | 23.2% | NOISY |
| axpby_contiguous_source_f64_1024x1024_t1 | — | #2220 #2214 | contiguous-source | tenferro-rs | f64 | n=1024 | 1 | 4 | 632427.5 | 20640.4 | 2.4% | ok |
| axpby_strided_source_f64_1024x1024_host_t1 | — | #2220 #2214 | host | rust-loop | f64 | n=1024 | 1 | 1 | 1806352.0 | 29474.5 | 3.8% | ok |
| erased_construct_f64_col_n8 | — | #2177 | col-major | tenferro-rs | f64 | n=8, layout=col | 1 | 16384 | 70.4 | 1.6 | 25.5% | NOISY |
| erased_construct_f64_row_n8 | — | #2177 | row-major | tenferro-rs | f64 | n=8, layout=row | 1 | 16384 | 152.6 | 2.1 | 10.7% | NOISY |
| erased_construct_f64_col_n4096 | — | #2177 | col-major | tenferro-rs | f64 | n=4096, layout=col | 1 | 16384 | 163.2 | 6.1 | 2.2% | ok |
| erased_construct_f64_row_n4096 | — | #2177 | row-major | tenferro-rs | f64 | n=4096, layout=row | 1 | 128 | 19284.0 | 413.4 | 1.7% | ok |
| erased_construct_f64_col_n65536 | — | #2177 | col-major | tenferro-rs | f64 | n=65536, layout=col | 1 | 1024 | 71.2 | 1.6 | 1.4% | ok |
| erased_construct_f64_row_n65536 | — | #2177 | row-major | tenferro-rs | f64 | n=65536, layout=row | 1 | 8 | 314472.8 | 6496.4 | 1.2% | ok |
| eager_small_leaf_f64_eager-held-session | — | #1704 | eager-held-session | tenferro-rs | f64 | op=leaf | 1 | 4096 | 331.7 | 5.4 | 5.0% | ok |
| eager_small_add_f64_eager-held-session | — | #1667 | eager-held-session | tenferro-rs | f64 | op=add | 1 | 4096 | 551.0 | 12.9 | 2.3% | ok |
| eager_small_add_f64_pytorch | — | #1667 | pytorch | pytorch-cpu | f64 | op=add | 1 | 4096 | 849.9 | 9.9 | 1.1% | ok |
| eager_small_gemm_f64_eager-held-session | — | #1904 | eager-held-session | tenferro-rs | f64 | op=gemm | 1 | 2048 | 1056.6 | 12.8 | 1.5% | ok |
| eager_small_gemm_f64_pytorch | — | #1904 | pytorch | pytorch-cpu | f64 | op=gemm | 1 | 4096 | 935.9 | 21.8 | 2.4% | ok |
| trace_metadata_trace-fold_f32_1024x64_k50 | — | #2226 #2238 | trace-fold | tenferro-rs | f32 | rows=1024, cols=64, steps=50 | 1 | 2 | 1434102.0 | 10050.2 | 0.9% | ok |
| trace_metadata_trace-outputs_f32_1024x64_k50 | — | #2226 #2238 | trace-outputs | tenferro-rs | f32 | rows=1024, cols=64, steps=50 | 1 | 2 | 1943996.0 | 32472.0 | 2.8% | ok |
| trace_metadata_eager_f32_1024x64_k50 | — | #2226 #2238 | eager | tenferro-rs | f32 | rows=1024, cols=64, steps=50 | 1 | 2 | 1454503.0 | 17972.0 | 0.8% | ok |
| trace_metadata_pytorch_f32_1024x64_k50 | — | #2226 #2238 | pytorch | pytorch-cpu | f32 | rows=1024, cols=64, steps=50 | 1 | 1 | 2393312.0 | 20723.0 | 2.1% | ok |
| trace_metadata_fixed_neg_f32_8 | — | #2226 #2238 | trace-fold | tenferro-rs | f32 | rows=8, cols=1, steps=0 | 1 | 2048 | 1146.7 | 12.6 | 1.1% | ok |
| small_batched_matmul_c64_1x1_b256_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=1, batch=256, mode=overwrite | 1 | 4096 | 726.0 | 10.9 | 1.0% | ok |
| small_batched_matmul_c64_1x1_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=1, batch=256, mode=overwrite | 1 | 16384 | 205.9 | 1.4 | 0.6% | ok |
| small_batched_matmul_c64_1x1_b256_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=1, batch=256, mode=accumulate | 1 | 4096 | 731.8 | 9.7 | 0.9% | ok |
| small_batched_matmul_c64_1x1_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=1, batch=256, mode=accumulate | 1 | 8192 | 267.4 | 1.8 | 0.8% | ok |
| small_batched_matmul_c64_1x1_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=1, batch=4096, mode=overwrite | 1 | 1024 | 2711.9 | 24.0 | 0.6% | ok |
| small_batched_matmul_c64_1x1_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=1, batch=4096, mode=overwrite | 1 | 1024 | 3233.6 | 24.1 | 3.4% | ok |
| small_batched_matmul_c64_1x1_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=1, batch=4096, mode=accumulate | 1 | 1024 | 2859.9 | 23.7 | 0.6% | ok |
| small_batched_matmul_c64_1x1_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=1, batch=4096, mode=accumulate | 1 | 512 | 4279.1 | 12.6 | 0.5% | ok |
| small_batched_matmul_c64_1x1_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=1, batch=32769, mode=overwrite | 1 | 128 | 17457.5 | 105.6 | 0.8% | ok |
| small_batched_matmul_c64_1x1_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=1, batch=32769, mode=overwrite | 1 | 128 | 26957.0 | 346.8 | 0.8% | ok |
| small_batched_matmul_c64_1x1_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=1, batch=32769, mode=accumulate | 1 | 128 | 21805.0 | 293.8 | 1.4% | ok |
| small_batched_matmul_c64_1x1_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=1, batch=32769, mode=accumulate | 1 | 64 | 35474.7 | 133.9 | 0.6% | ok |
| small_batched_matmul_c64_2x2_b256_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=2, batch=256, mode=overwrite | 1 | 2048 | 1603.0 | 16.0 | 0.8% | ok |
| small_batched_matmul_c64_2x2_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=2, batch=256, mode=overwrite | 1 | 2048 | 1271.7 | 13.7 | 0.7% | ok |
| small_batched_matmul_c64_2x2_b256_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=2, batch=256, mode=accumulate | 1 | 2048 | 1730.0 | 18.1 | 0.6% | ok |
| small_batched_matmul_c64_2x2_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=2, batch=256, mode=accumulate | 1 | 2048 | 1626.4 | 8.0 | 0.5% | ok |
| small_batched_matmul_c64_2x2_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=2, batch=4096, mode=overwrite | 1 | 256 | 14221.8 | 169.2 | 0.8% | ok |
| small_batched_matmul_c64_2x2_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=2, batch=4096, mode=overwrite | 1 | 128 | 19964.8 | 103.0 | 0.6% | ok |
| small_batched_matmul_c64_2x2_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=2, batch=4096, mode=accumulate | 1 | 128 | 17931.2 | 157.5 | 0.9% | ok |
| small_batched_matmul_c64_2x2_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=2, batch=4096, mode=accumulate | 1 | 128 | 23438.7 | 201.8 | 0.8% | ok |
| small_batched_matmul_c64_3x3_b256_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=3, batch=256, mode=overwrite | 1 | 512 | 5720.2 | 48.0 | 0.5% | ok |
| small_batched_matmul_c64_3x3_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=3, batch=256, mode=overwrite | 1 | 1024 | 3325.1 | 11.8 | 0.5% | ok |
| small_batched_matmul_c64_3x3_b256_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=3, batch=256, mode=accumulate | 1 | 512 | 6891.7 | 33.9 | 0.5% | ok |
| small_batched_matmul_c64_3x3_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=3, batch=256, mode=accumulate | 1 | 1024 | 3721.0 | 19.8 | 0.5% | ok |
| small_batched_matmul_c64_4x4_b256_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=4, batch=256, mode=overwrite | 1 | 256 | 13515.3 | 198.2 | 0.9% | ok |
| small_batched_matmul_c64_4x4_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=4, batch=256, mode=overwrite | 1 | 256 | 11134.7 | 90.9 | 0.7% | ok |
| small_batched_matmul_c64_4x4_b256_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=4, batch=256, mode=accumulate | 1 | 256 | 13183.2 | 118.7 | 1.3% | ok |
| small_batched_matmul_c64_4x4_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=4, batch=256, mode=accumulate | 1 | 256 | 11998.1 | 57.0 | 0.5% | ok |
| small_batched_matmul_c64_5x5_b256_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=5, batch=256, mode=overwrite | 1 | 128 | 22738.2 | 747.4 | 1.9% | ok |
| small_batched_matmul_c64_5x5_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=5, batch=256, mode=overwrite | 1 | 128 | 23860.9 | 117.2 | 0.4% | ok |
| small_batched_matmul_c64_5x5_b256_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=5, batch=256, mode=accumulate | 1 | 128 | 21993.0 | 711.5 | 2.0% | ok |
| small_batched_matmul_c64_5x5_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=5, batch=256, mode=accumulate | 1 | 128 | 24318.3 | 248.8 | 2.4% | ok |
| small_batched_matmul_f64_1x1_b256_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=1, batch=256, mode=overwrite | 1 | 4096 | 698.0 | 10.1 | 5.1% | ok |
| small_batched_matmul_f64_1x1_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=1, batch=256, mode=overwrite | 1 | 65536 | 46.5 | 1.0 | 1.3% | ok |
| small_batched_matmul_f64_1x1_b256_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=1, batch=256, mode=accumulate | 1 | 4096 | 661.5 | 7.3 | 0.7% | ok |
| small_batched_matmul_f64_1x1_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=1, batch=256, mode=accumulate | 1 | 65536 | 56.6 | 0.6 | 0.8% | ok |
| small_batched_matmul_f64_1x1_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=1, batch=4096, mode=overwrite | 1 | 2048 | 1564.5 | 20.8 | 0.8% | ok |
| small_batched_matmul_f64_1x1_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=1, batch=4096, mode=overwrite | 1 | 4096 | 811.6 | 7.1 | 0.6% | ok |
| small_batched_matmul_f64_1x1_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=1, batch=4096, mode=accumulate | 1 | 2048 | 1562.5 | 21.2 | 0.8% | ok |
| small_batched_matmul_f64_1x1_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=1, batch=4096, mode=accumulate | 1 | 2048 | 1124.5 | 10.9 | 0.8% | ok |
| small_batched_matmul_f64_1x1_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=1, batch=32769, mode=overwrite | 1 | 256 | 8479.2 | 95.8 | 1.2% | ok |
| small_batched_matmul_f64_1x1_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=1, batch=32769, mode=overwrite | 1 | 512 | 6498.8 | 79.9 | 0.7% | ok |
| small_batched_matmul_f64_1x1_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=1, batch=32769, mode=accumulate | 1 | 256 | 8783.5 | 69.4 | 0.6% | ok |
| small_batched_matmul_f64_1x1_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=1, batch=32769, mode=accumulate | 1 | 256 | 9070.6 | 98.6 | 0.8% | ok |
| small_batched_matmul_f64_2x2_b256_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=2, batch=256, mode=overwrite | 1 | 2048 | 1018.7 | 6.3 | 0.6% | ok |
| small_batched_matmul_f64_2x2_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=2, batch=256, mode=overwrite | 1 | 8192 | 404.9 | 4.8 | 0.8% | ok |
| small_batched_matmul_f64_2x2_b256_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=2, batch=256, mode=accumulate | 1 | 2048 | 1142.4 | 22.3 | 1.1% | ok |
| small_batched_matmul_f64_2x2_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=2, batch=256, mode=accumulate | 1 | 4096 | 537.0 | 3.9 | 0.8% | ok |
| small_batched_matmul_f64_2x2_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=2, batch=4096, mode=overwrite | 1 | 512 | 7056.5 | 78.1 | 0.6% | ok |
| small_batched_matmul_f64_2x2_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=2, batch=4096, mode=overwrite | 1 | 512 | 6425.9 | 46.3 | 0.7% | ok |
| small_batched_matmul_f64_2x2_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=2, batch=4096, mode=accumulate | 1 | 256 | 9264.9 | 148.5 | 0.9% | ok |
| small_batched_matmul_f64_2x2_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=2, batch=4096, mode=accumulate | 1 | 256 | 8551.6 | 160.4 | 2.8% | ok |
| small_batched_matmul_f64_3x3_b256_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=3, batch=256, mode=overwrite | 1 | 2048 | 1580.3 | 16.6 | 0.7% | ok |
| small_batched_matmul_f64_3x3_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=3, batch=256, mode=overwrite | 1 | 2048 | 1040.1 | 7.6 | 0.6% | ok |
| small_batched_matmul_f64_3x3_b256_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=3, batch=256, mode=accumulate | 1 | 1024 | 1905.1 | 24.5 | 0.8% | ok |
| small_batched_matmul_f64_3x3_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=3, batch=256, mode=accumulate | 1 | 2048 | 1285.2 | 19.2 | 0.9% | ok |
| small_batched_matmul_f64_4x4_b256_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=4, batch=256, mode=overwrite | 1 | 512 | 5362.6 | 70.9 | 0.8% | ok |
| small_batched_matmul_f64_4x4_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=4, batch=256, mode=overwrite | 1 | 1024 | 2457.1 | 23.6 | 0.7% | ok |
| small_batched_matmul_f64_4x4_b256_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=4, batch=256, mode=accumulate | 1 | 512 | 6764.4 | 101.5 | 2.0% | ok |
| small_batched_matmul_f64_4x4_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=4, batch=256, mode=accumulate | 1 | 1024 | 2613.5 | 22.9 | 0.7% | ok |
| small_batched_matmul_f64_5x5_b256_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=5, batch=256, mode=overwrite | 1 | 512 | 7124.4 | 71.6 | 0.9% | ok |
| small_batched_matmul_f64_5x5_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=5, batch=256, mode=overwrite | 1 | 512 | 3987.5 | 39.7 | 0.8% | ok |
| small_batched_matmul_f64_5x5_b256_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=5, batch=256, mode=accumulate | 1 | 512 | 7483.2 | 52.7 | 0.6% | ok |
| small_batched_matmul_f64_5x5_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=5, batch=256, mode=accumulate | 1 | 512 | 4392.2 | 40.0 | 0.7% | ok |
| dot_general_l1_f32_mm16_t1 | — | #2764 #2979 #2964 #2922 | dot-general-into | tenferro-rs | f32 | n=16 | 1 | 16384 | 177.5 | 1.3 | 0.6% | ok |
| dot_general_l1_f32_mm16_t1_pytorch | — | #2764 #2979 #2964 #2922 | pytorch | pytorch-cpu | f32 | n=16 | 1 | 4096 | 912.7 | 8.5 | 0.8% | ok |
| dot_general_l1_c32_mm16_t1 | — | #2764 #2979 #2964 #2922 | dot-general-into | tenferro-rs | c32 | n=16 | 1 | 4096 | 588.4 | 6.3 | 0.8% | ok |
| dot_general_l1_c32_mm16_t1_pytorch | — | #2764 #2979 #2964 #2922 | pytorch | pytorch-cpu | c32 | n=16 | 1 | 2048 | 1134.3 | 16.0 | 1.1% | ok |
| two_operand_einsum_f64_2x2_string | — | #2325 #2324 | string | tenferro-rs | f64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 1024 | 1931.5 | 28.2 | 1.4% | ok |
| two_operand_einsum_f64_2x2_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | f64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 2048 | 1334.1 | 18.3 | 1.9% | ok |
| two_operand_einsum_f64_2x2_prepared | — | #2325 #2324 | prepared | tenferro-rs | f64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 2048 | 1125.0 | 23.1 | 2.2% | ok |
| two_operand_einsum_f64_2x2_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | f64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 2048 | 1015.3 | 22.5 | 2.2% | ok |
| two_operand_einsum_f64_2x2_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | f64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 256 | 7714.9 | 79.1 | 0.9% | ok |
| two_operand_einsum_f64_16x16_string | — | #2325 #2324 | string | tenferro-rs | f64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 1024 | 2184.2 | 58.2 | 2.2% | ok |
| two_operand_einsum_f64_16x16_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | f64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 1024 | 1607.9 | 37.1 | 2.0% | ok |
| two_operand_einsum_f64_16x16_prepared | — | #2325 #2324 | prepared | tenferro-rs | f64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 1024 | 1396.1 | 22.4 | 4.0% | ok |
| two_operand_einsum_f64_16x16_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | f64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 1024 | 1267.1 | 30.3 | 5.5% | ok |
| two_operand_einsum_f64_16x16_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | f64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 256 | 8447.4 | 138.0 | 1.1% | ok |
| two_operand_einsum_c64_2x2_string | — | #2325 #2324 | string | tenferro-rs | c64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 1024 | 1962.6 | 20.5 | 4.3% | ok |
| two_operand_einsum_c64_2x2_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | c64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 2048 | 1388.6 | 16.7 | 1.8% | ok |
| two_operand_einsum_c64_2x2_prepared | — | #2325 #2324 | prepared | tenferro-rs | c64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 2048 | 1182.1 | 19.4 | 2.0% | ok |
| two_operand_einsum_c64_2x2_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | c64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 2048 | 1001.7 | 17.4 | 2.2% | ok |
| two_operand_einsum_c64_2x2_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | c64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 256 | 7815.5 | 80.5 | 1.1% | ok |
| two_operand_einsum_c64_16x16_string | — | #2325 #2324 | string | tenferro-rs | c64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 512 | 2677.9 | 124.2 | 9.4% | ok |
| two_operand_einsum_c64_16x16_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | c64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 1024 | 2011.4 | 16.6 | 2.2% | ok |
| two_operand_einsum_c64_16x16_prepared | — | #2325 #2324 | prepared | tenferro-rs | c64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 1024 | 1793.3 | 27.3 | 1.3% | ok |
| two_operand_einsum_c64_16x16_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | c64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 1024 | 1635.7 | 31.6 | 1.8% | ok |
| two_operand_einsum_c64_16x16_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | c64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 256 | 9141.6 | 228.7 | 2.2% | ok |
| two_operand_einsum_f64_abc_cef_abef_string | — | #2325 #2324 | string | tenferro-rs | f64 | m=8, k=2, n=16, format=abc,cef->abef | 4 | 1024 | 2410.9 | 38.2 | 1.4% | ok |
| two_operand_einsum_f64_abc_cef_abef_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | f64 | m=8, k=2, n=16, format=abc,cef->abef | 4 | 1024 | 1492.0 | 22.4 | 3.2% | ok |
| two_operand_einsum_f64_abc_cef_abef_prepared | — | #2325 #2324 | prepared | tenferro-rs | f64 | m=8, k=2, n=16, format=abc,cef->abef | 4 | 2048 | 1269.0 | 13.7 | 1.9% | ok |
| two_operand_einsum_f64_abc_cef_abef_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | f64 | m=8, k=2, n=16, format=abc,cef->abef | 4 | 2048 | 1185.6 | 24.3 | 2.3% | ok |
| two_operand_einsum_f64_abc_cef_abef_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | f64 | m=8, k=2, n=16, format=abc,cef->abef | 4 | 256 | 9471.2 | 127.8 | 0.9% | ok |
| thin_c64_gemm_8x141_141x282_t4 | — | #2524 #2416 #1099 | dot-general | tenferro-rs | c64 | m=8, k=141, n=282 | 4 | 64 | 49906.1 | 512.7 | 8.4% | ok |
| thin_c64_gemm_8x141_141x282_t4_pytorch | — | #2524 #2416 #1099 | pytorch | pytorch-cpu | c64 | m=8, k=141, n=282 | 4 | 128 | 29300.1 | 469.8 | 1.6% | ok |
| decode_proj_f32_eager-shared_in1024_out1024_len8 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=1024, len=8 | 4 | 16 | 145935.6 | 2247.4 | 9.6% | ok |
| decode_proj_f32_faer-direct_in1024_out1024_len8 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=1024, len=8 | 4 | 16 | 166786.4 | 2742.6 | 1.3% | ok |
| decode_proj_f32_host-sgemm_in1024_out1024_len8 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=1024, len=8 | 4 | 4 | 787957.8 | 132925.9 | 9.2% | ok |
| decode_proj_f32_pytorch_in1024_out1024_len8 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=1024, len=8 | 4 | 32 | 112656.7 | 1773.0 | 1.0% | ok |
| decode_proj_f32_eager-shared_in1024_out1024_len64 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=1024, len=64 | 4 | 8 | 396763.2 | 4707.9 | 1.8% | ok |
| decode_proj_f32_faer-direct_in1024_out1024_len64 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=1024, len=64 | 4 | 8 | 432185.1 | 4433.7 | 1.3% | ok |
| decode_proj_f32_host-sgemm_in1024_out1024_len64 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=1024, len=64 | 4 | 4 | 1117898.0 | 163668.5 | 8.1% | ok |
| decode_proj_f32_pytorch_in1024_out1024_len64 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=1024, len=64 | 4 | 4 | 771835.0 | 18128.1 | 3.2% | ok |
| decode_proj_f32_eager-shared_in1024_out1024_len512 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=1024, len=512 | 4 | 1 | 2952153.0 | 72485.5 | 7.1% | ok |
| decode_proj_f32_faer-direct_in1024_out1024_len512 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=1024, len=512 | 4 | 1 | 2944098.0 | 22747.5 | 1.1% | ok |
| decode_proj_f32_host-sgemm_in1024_out1024_len512 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=1024, len=512 | 4 | 1 | 4144484.0 | 94388.5 | 4.2% | ok |
| decode_proj_f32_pytorch_in1024_out1024_len512 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=1024, len=512 | 4 | 1 | 2837991.0 | 52872.5 | 1.6% | ok |
| decode_proj_f32_eager-shared_in1024_out4096_len8 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=4096, len=8 | 4 | 4 | 586186.8 | 12039.6 | 1.7% | ok |
| decode_proj_f32_faer-direct_in1024_out4096_len8 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=4096, len=8 | 4 | 4 | 596061.0 | 12038.4 | 1.7% | ok |
| decode_proj_f32_host-sgemm_in1024_out4096_len8 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=4096, len=8 | 4 | 1 | 3216179.0 | 528243.0 | 8.7% | ok |
| decode_proj_f32_pytorch_in1024_out4096_len8 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=4096, len=8 | 4 | 4 | 891409.8 | 5768.6 | 1.0% | ok |
| decode_proj_f32_eager-shared_in1024_out4096_len64 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=4096, len=64 | 4 | 2 | 1468364.0 | 18897.0 | 1.2% | ok |
| decode_proj_f32_faer-direct_in1024_out4096_len64 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=4096, len=64 | 4 | 2 | 1512295.0 | 30876.0 | 1.3% | ok |
| decode_proj_f32_host-sgemm_in1024_out4096_len64 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=4096, len=64 | 4 | 1 | 4009508.0 | 68964.0 | 2.1% | ok |
| decode_proj_f32_pytorch_in1024_out4096_len64 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=4096, len=64 | 4 | 1 | 3016229.0 | 38328.5 | 2.6% | ok |
| decode_proj_f32_eager-shared_in1024_out4096_len512 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=4096, len=512 | 4 | 1 | 11146505.0 | 96099.5 | 0.6% | ok |
| decode_proj_f32_faer-direct_in1024_out4096_len512 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=4096, len=512 | 4 | 1 | 11188178.0 | 117131.0 | 0.8% | ok |
| decode_proj_f32_host-sgemm_in1024_out4096_len512 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=4096, len=512 | 4 | 1 | 16561804.0 | 308306.0 | 1.1% | ok |
| decode_proj_f32_pytorch_in1024_out4096_len512 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=4096, len=512 | 4 | 1 | 11046025.0 | 173665.0 | 1.5% | ok |
| decode_proj_view_operand_f32_prepared_in1024_out1024_len8_t4 | — | #2216 | prepared-view | tenferro-rs | f32 | in=1024, out=1024, len=8 | 4 | 16 | 237053.9 | 1418.4 | 0.9% | ok |
| decode_proj_contiguous_operand_f32_prepared_in1024_out1024_len8_t4 | — | #2216 | prepared-contiguous | tenferro-rs | f32 | in=1024, out=1024, len=8 | 4 | 16 | 142052.2 | 2778.7 | 1.7% | ok |
| decode_proj_view_operand_f32_pytorch_in1024_out1024_len8_t4 | — | #2216 | pytorch | pytorch-cpu | f32 | in=1024, out=1024, len=8 | 4 | 32 | 119856.9 | 393.2 | 1.0% | ok |
| gemm_c64_mm256_t1 | — | #1900 | dot-general-shared | tenferro-rs | c64 | n=256 | 4 | 2 | 1402317.0 | 9972.8 | 0.6% | ok |
| gemm_f64_mm256_t1 | — | #1900 | dot-general-shared | tenferro-rs | f64 | n=256 | 4 | 8 | 354959.9 | 7972.9 | 1.3% | ok |
| conj_dot_f64_dot-general-rank1_len100 | — | #1615 | dot-general-rank1 | tenferro-rs | f64 | len=100 | 4 | 2048 | 1031.0 | 19.7 | 1.7% | ok |
| conj_dot_f64_portable-loop_len100 | — | #1615 | portable-loop | rust-loop | f64 | len=100 | 4 | 65536 | 36.8 | 0.8 | 1.4% | ok |
| conj_dot_f64_pytorch-vdot_len100 | — | #1615 | pytorch-vdot | pytorch-cpu | f64 | len=100 | 4 | 4096 | 747.2 | 16.5 | 215.3% | NOISY |
| conj_dot_f64_dot-general-rank1_len10000 | — | #1615 | dot-general-rank1 | tenferro-rs | f64 | len=10000 | 4 | 1024 | 2910.9 | 31.6 | 0.9% | ok |
| conj_dot_f64_portable-loop_len10000 | — | #1615 | portable-loop | rust-loop | f64 | len=10000 | 4 | 512 | 5172.4 | 20.8 | 0.3% | ok |
| conj_dot_f64_pytorch-vdot_len10000 | — | #1615 | pytorch-vdot | pytorch-cpu | f64 | len=10000 | 4 | 1024 | 3358.5 | 109.4 | 31.9% | NOISY |
| conj_dot_f64_dot-general-rank1_len1000000 | — | #1615 | dot-general-rank1 | tenferro-rs | f64 | len=1000000 | 4 | 8 | 290676.4 | 1865.4 | 0.7% | ok |
| conj_dot_f64_portable-loop_len1000000 | — | #1615 | portable-loop | rust-loop | f64 | len=1000000 | 4 | 4 | 556850.5 | 2962.4 | 0.5% | ok |
| conj_dot_f64_pytorch-vdot_len1000000 | — | #1615 | pytorch-vdot | pytorch-cpu | f64 | len=1000000 | 4 | 8 | 285957.0 | 4039.2 | 1.7% | ok |
| conj_dot_c64_dot-general-rank1_len100 | — | #1615 | dot-general-rank1 | tenferro-rs | c64 | len=100 | 4 | 2048 | 1103.1 | 17.0 | 1.7% | ok |
| conj_dot_c64_portable-loop_len100 | — | #1615 | portable-loop | rust-loop | c64 | len=100 | 4 | 32768 | 90.7 | 0.8 | 1.6% | ok |
| conj_dot_c64_pytorch-vdot_len100 | — | #1615 | pytorch-vdot | pytorch-cpu | c64 | len=100 | 4 | 4096 | 651.5 | 6.7 | 1.6% | ok |
| conj_dot_c64_dot-general-rank1_len10000 | — | #1615 | dot-general-rank1 | tenferro-rs | c64 | len=10000 | 4 | 256 | 11627.7 | 189.8 | 0.9% | ok |
| conj_dot_c64_portable-loop_len10000 | — | #1615 | portable-loop | rust-loop | c64 | len=10000 | 4 | 256 | 8584.7 | 60.9 | 1.1% | ok |
| conj_dot_c64_pytorch-vdot_len10000 | — | #1615 | pytorch-vdot | pytorch-cpu | c64 | len=10000 | 4 | 1024 | 3669.0 | 32.3 | 1.9% | ok |
| conj_dot_c64_dot-general-rank1_len1000000 | — | #1615 | dot-general-rank1 | tenferro-rs | c64 | len=1000000 | 4 | 4 | 569246.0 | 5721.0 | 0.6% | ok |
| conj_dot_c64_portable-loop_len1000000 | — | #1615 | portable-loop | rust-loop | c64 | len=1000000 | 4 | 2 | 1220003.5 | 10125.5 | 0.6% | ok |
| conj_dot_c64_pytorch-vdot_len1000000 | — | #1615 | pytorch-vdot | pytorch-cpu | c64 | len=1000000 | 4 | 4 | 562181.8 | 5799.5 | 0.7% | ok |
| small_solve_f64_solve-loop_k16_b64 | — | #2007 #1878 | solve-loop | tenferro-rs | f64 | k=16, batch=64 | 4 | 8 | 207616.8 | 10740.3 | 2.8% | ok |
| small_solve_f64_triangular-solve-loop_k16_b64 | — | #2007 #1878 | triangular-solve-loop | tenferro-rs | f64 | k=16, batch=64 | 4 | 16 | 118368.9 | 2450.0 | 1.2% | ok |
| small_solve_f64_solve-batched_k16_b64 | — | #2007 #1878 | solve-batched | tenferro-rs | f64 | k=16, batch=64 | 4 | 32 | 61939.2 | 606.0 | 1.0% | ok |
| small_solve_f64_pytorch-solve-batched_k16_b64 | — | #2007 #1878 | pytorch-solve-batched | pytorch-cpu | f64 | k=16, batch=64 | 4 | 32 | 117463.6 | 2729.7 | 33.6% | NOISY |
| small_solve_f64_pytorch-solve-triangular-batched_k16_b64 | — | #2007 #1878 | pytorch-solve-triangular-batched | pytorch-cpu | f64 | k=16, batch=64 | 4 | 64 | 28677.6 | 260.1 | 2.4% | ok |
| small_solve_f64_solve-loop_k64_b64 | — | #2007 #1878 | solve-loop | tenferro-rs | f64 | k=64, batch=64 | 4 | 1 | 3744238.0 | 32422.5 | 0.7% | ok |
| small_solve_f64_triangular-solve-loop_k64_b64 | — | #2007 #1878 | triangular-solve-loop | tenferro-rs | f64 | k=64, batch=64 | 4 | 2 | 1501797.5 | 6356.2 | 0.4% | ok |
| small_solve_f64_solve-batched_k64_b64 | — | #2007 #1878 | solve-batched | tenferro-rs | f64 | k=64, batch=64 | 4 | 2 | 1017269.5 | 10593.0 | 1.9% | ok |
| small_solve_f64_pytorch-solve-batched_k64_b64 | — | #2007 #1878 | pytorch-solve-batched | pytorch-cpu | f64 | k=64, batch=64 | 4 | 2 | 1541371.0 | 49768.8 | 2.3% | ok |
| small_solve_f64_pytorch-solve-triangular-batched_k64_b64 | — | #2007 #1878 | pytorch-solve-triangular-batched | pytorch-cpu | f64 | k=64, batch=64 | 4 | 8 | 484918.8 | 6713.8 | 6.8% | ok |
| tanh_chain_f32_compiled-prepared_k10_1024x64 | — | #1990 | compiled-prepared | tenferro-rs | f32 | rows=1024, cols=64, chain=10 | 4 | 8 | 415123.0 | 3494.3 | 1.1% | ok |
| tanh_chain_f32_eager-shared_k10_1024x64 | — | #1990 | eager-shared | tenferro-rs | f32 | rows=1024, cols=64, chain=10 | 4 | 4 | 473706.0 | 11785.0 | 3.0% | ok |
| tanh_chain_f32_compiled-prepared_k100_1024x64 | — | #1990 | compiled-prepared | tenferro-rs | f32 | rows=1024, cols=64, chain=100 | 4 | 1 | 4004995.0 | 32896.5 | 0.5% | ok |
| tanh_chain_f32_eager-shared_k100_1024x64 | — | #1990 | eager-shared | tenferro-rs | f32 | rows=1024, cols=64, chain=100 | 4 | 1 | 4697979.0 | 65810.5 | 1.6% | ok |
| tanh_chain_f32_compiled-prepared_k200_1024x64 | — | #1990 | compiled-prepared | tenferro-rs | f32 | rows=1024, cols=64, chain=200 | 4 | 1 | 8154795.0 | 63608.5 | 13.5% | NOISY |
| tanh_chain_f32_eager-shared_k200_1024x64 | — | #1990 | eager-shared | tenferro-rs | f32 | rows=1024, cols=64, chain=200 | 4 | 1 | 9403939.0 | 82922.5 | 3.1% | ok |
| layer_norm_f32_eager-composed_d1024_len8_b1 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=layer_norm, d=1024, len=8, batch=1 | 4 | 64 | 21916.4 | 592.4 | 3.9% | ok |
| layer_norm_f32_pytorch-fused_d1024_len8_b1 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=layer_norm, d=1024, len=8, batch=1 | 4 | 512 | 6022.9 | 94.8 | 5.6% | ok |
| layer_norm_f32_eager-single-call_d1024_len8_b1 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=layer_norm, d=1024, len=8, batch=1 | 4 | 256 | 4388.7 | 96.6 | 3.7% | ok |
| layer_norm_f32_eager-composed_d1024_len8_b8 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=layer_norm, d=1024, len=8, batch=8 | 4 | 16 | 102017.6 | 1635.4 | 1.7% | ok |
| layer_norm_f32_pytorch-fused_d1024_len8_b8 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=layer_norm, d=1024, len=8, batch=8 | 4 | 128 | 12783.6 | 357.3 | 4.6% | ok |
| layer_norm_f32_eager-single-call_d1024_len8_b8 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=layer_norm, d=1024, len=8, batch=8 | 4 | 64 | 16273.9 | 322.4 | 2.3% | ok |
| layer_norm_f32_eager-composed_d1024_len64_b1 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=layer_norm, d=1024, len=64, batch=1 | 4 | 16 | 102686.3 | 1918.4 | 2.0% | ok |
| layer_norm_f32_pytorch-fused_d1024_len64_b1 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=layer_norm, d=1024, len=64, batch=1 | 4 | 128 | 12357.6 | 283.1 | 5.4% | ok |
| layer_norm_f32_eager-single-call_d1024_len64_b1 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=layer_norm, d=1024, len=64, batch=1 | 4 | 64 | 16063.9 | 355.2 | 2.2% | ok |
| layer_norm_f32_eager-composed_d1024_len64_b8 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=layer_norm, d=1024, len=64, batch=8 | 4 | 4 | 607580.5 | 13745.5 | 2.7% | ok |
| layer_norm_f32_pytorch-fused_d1024_len64_b8 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=layer_norm, d=1024, len=64, batch=8 | 4 | 16 | 76771.2 | 1342.9 | 5.3% | ok |
| layer_norm_f32_eager-single-call_d1024_len64_b8 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=layer_norm, d=1024, len=64, batch=8 | 4 | 16 | 93257.9 | 1483.7 | 3.0% | ok |
| rms_norm_f32_eager-composed_d1024_len8_b1 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=rms_norm, d=1024, len=8, batch=1 | 4 | 128 | 11723.9 | 268.9 | 1.8% | ok |
| rms_norm_f32_pytorch-fused_d1024_len8_b1 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=rms_norm, d=1024, len=8, batch=1 | 4 | 256 | 11603.8 | 125.3 | 3.2% | ok |
| rms_norm_f32_eager-single-call_d1024_len8_b1 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=rms_norm, d=1024, len=8, batch=1 | 4 | 256 | 3063.0 | 72.4 | 6.8% | ok |
| rms_norm_f32_eager-composed_d1024_len8_b8 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=rms_norm, d=1024, len=8, batch=8 | 4 | 32 | 44964.0 | 1519.2 | 2.7% | ok |
| rms_norm_f32_pytorch-fused_d1024_len8_b8 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=rms_norm, d=1024, len=8, batch=8 | 4 | 64 | 36732.5 | 1502.2 | 79.7% | NOISY |
| rms_norm_f32_eager-single-call_d1024_len8_b8 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=rms_norm, d=1024, len=8, batch=8 | 4 | 128 | 11880.5 | 372.8 | 5.8% | ok |
| rms_norm_f32_eager-composed_d1024_len64_b1 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=rms_norm, d=1024, len=64, batch=1 | 4 | 32 | 45026.4 | 1208.5 | 2.7% | ok |
| rms_norm_f32_pytorch-fused_d1024_len64_b1 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=rms_norm, d=1024, len=64, batch=1 | 4 | 64 | 36297.2 | 1122.8 | 10.3% | NOISY |
| rms_norm_f32_eager-single-call_d1024_len64_b1 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=rms_norm, d=1024, len=64, batch=1 | 4 | 128 | 11939.1 | 308.9 | 6.1% | ok |
| rms_norm_f32_eager-composed_d1024_len64_b8 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=rms_norm, d=1024, len=64, batch=8 | 4 | 4 | 298588.5 | 5616.9 | 2.1% | ok |
| rms_norm_f32_pytorch-fused_d1024_len64_b8 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=rms_norm, d=1024, len=64, batch=8 | 4 | 16 | 194838.4 | 8966.2 | 3.7% | ok |
| rms_norm_f32_eager-single-call_d1024_len64_b8 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=rms_norm, d=1024, len=64, batch=8 | 4 | 16 | 64267.6 | 1288.9 | 4.5% | ok |
| small_contraction_abcd-dbef-acef_f64_shared-session-default-pool_d4 | — | #1885 #1897 #1901 | shared-session-default-pool | tenferro-rs | f64 | extent=4 | 4 | 512 | 2831.2 | 76.0 | 7.2% | ok |
| activation_erf_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=erf, rows=1024, cols=64 | 4 | 32 | 63616.3 | 932.3 | 2.2% | ok |
| activation_erf_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=erf, rows=1024, cols=64 | 4 | 32 | 63406.9 | 1048.1 | 1.9% | ok |
| activation_erf_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=erf, rows=1024, cols=64 | 4 | 16 | 36737.6 | 1800.8 | 128.7% | NOISY |
| activation_sigmoid_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=sigmoid, rows=1024, cols=64 | 4 | 64 | 15995.8 | 181.7 | 1.0% | ok |
| activation_sigmoid_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=sigmoid, rows=1024, cols=64 | 4 | 64 | 16136.1 | 715.5 | 5.7% | ok |
| activation_sigmoid_f32_eager-composed_1024x64 | — | #1975 #2069 #2032 | eager-composed | tenferro-rs | f32 | op=sigmoid, rows=1024, cols=64 | 4 | 32 | 50650.1 | 1433.0 | 4.4% | ok |
| activation_sigmoid_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=sigmoid, rows=1024, cols=64 | 4 | 8 | 23705.9 | 1878.5 | 196.8% | NOISY |
| activation_silu_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=silu, rows=1024, cols=64 | 4 | 64 | 16562.7 | 281.8 | 1.6% | ok |
| activation_silu_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=silu, rows=1024, cols=64 | 4 | 64 | 16540.1 | 357.7 | 1.8% | ok |
| activation_silu_f32_eager-composed_1024x64 | — | #1975 #2069 #2032 | eager-composed | tenferro-rs | f32 | op=silu, rows=1024, cols=64 | 4 | 32 | 60311.3 | 1169.6 | 3.4% | ok |
| activation_silu_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=silu, rows=1024, cols=64 | 4 | 8 | 24947.1 | 659.6 | 193.7% | NOISY |
| activation_softplus_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=softplus, rows=1024, cols=64 | 4 | 64 | 38078.5 | 1728.2 | 46.9% | NOISY |
| activation_softplus_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=softplus, rows=1024, cols=64 | 4 | 64 | 38048.1 | 332.8 | 0.9% | ok |
| activation_softplus_f32_eager-composed_1024x64 | — | #1975 #2069 #2032 | eager-composed | tenferro-rs | f32 | op=softplus, rows=1024, cols=64 | 4 | 32 | 85299.4 | 3194.5 | 3.0% | ok |
| activation_softplus_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=softplus, rows=1024, cols=64 | 4 | 4 | 73704.2 | 3256.6 | 175.0% | NOISY |
| activation_gelu_f32_eager-single-call_1024x64 | — | #1975 #2030 #2069 #2228 | eager-single-call | tenferro-rs | f32 | op=gelu, rows=1024, cols=64 | 4 | 64 | 20270.2 | 376.2 | 9.8% | ok |
| activation_gelu_f32_session-single-call_1024x64 | — | #1975 #2030 #2069 #2228 | session-single-call | tenferro-rs | f32 | op=gelu, rows=1024, cols=64 | 4 | 64 | 19761.1 | 355.6 | 1.8% | ok |
| activation_gelu_f32_pytorch_1024x64 | — | #1975 #2030 #2069 #2228 | pytorch | pytorch-cpu | f32 | op=gelu, rows=1024, cols=64 | 4 | 128 | 18204.0 | 663.6 | 3.0% | ok |
| activation_gelu_tanh_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=gelu_tanh, rows=1024, cols=64 | 4 | 64 | 48166.7 | 1188.3 | 18.8% | NOISY |
| activation_gelu_tanh_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=gelu_tanh, rows=1024, cols=64 | 4 | 32 | 47413.9 | 1010.3 | 2.4% | ok |
| activation_gelu_tanh_f32_eager-composed_1024x64 | — | #1975 #2069 #2032 | eager-composed | tenferro-rs | f32 | op=gelu_tanh, rows=1024, cols=64 | 4 | 16 | 144271.8 | 4293.4 | 4.9% | ok |
| activation_gelu_tanh_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=gelu_tanh, rows=1024, cols=64 | 4 | 16 | 62995.6 | 1999.7 | 174.0% | NOISY |
| softmax_f32_eager-single-call_len64_b8 | — | #1976 #2031 #2231 | eager-single-call | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 4 | 64 | 23537.9 | 643.5 | 2.7% | ok |
| softmax_f32_session-single-call_len64_b8 | — | #1976 #2031 #2231 | session-single-call | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 4 | 128 | 23055.1 | 673.9 | 2.3% | ok |
| softmax_f32_eager-composed_len64_b8 | — | #1976 #2031 #2231 | eager-composed | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 4 | 32 | 76338.5 | 1505.0 | 2.5% | ok |
| softmax_f32_pytorch_len64_b8 | — | #1976 #2031 #2231 | pytorch | pytorch-cpu | f32 | op=softmax, len=64, batch=8, axis=0 | 4 | 256 | 11501.5 | 389.5 | 3.0% | ok |
| softmax_f32_eager-single-call_len512_b8 | — | #1976 #2231 | eager-single-call | tenferro-rs | f32 | op=softmax, len=512, batch=8, axis=0 | 4 | 2 | 579147.0 | 12849.5 | 1.6% | ok |
| softmax_f32_session-single-call_len512_b8 | — | #1976 #2231 | session-single-call | tenferro-rs | f32 | op=softmax, len=512, batch=8, axis=0 | 4 | 4 | 553544.8 | 9606.4 | 1.3% | ok |
| softmax_f32_eager-composed_len512_b8 | — | #1976 #2231 | eager-composed | tenferro-rs | f32 | op=softmax, len=512, batch=8, axis=0 | 4 | 2 | 1750504.5 | 25218.0 | 1.7% | ok |
| softmax_f32_pytorch_len512_b8 | — | #1976 #2231 | pytorch | pytorch-cpu | f32 | op=softmax, len=512, batch=8, axis=0 | 4 | 4 | 502009.5 | 7603.4 | 3.6% | ok |
| log_softmax_f32_eager-single-call_len64_b8 | — | #1976 | eager-single-call | tenferro-rs | f32 | op=log_softmax, len=64, batch=8, axis=0 | 4 | 64 | 29701.9 | 643.7 | 1.5% | ok |
| log_softmax_f32_session-single-call_len64_b8 | — | #1976 | session-single-call | tenferro-rs | f32 | op=log_softmax, len=64, batch=8, axis=0 | 4 | 64 | 30126.0 | 475.6 | 3.4% | ok |
| log_softmax_f32_eager-composed_len64_b8 | — | #1976 | eager-composed | tenferro-rs | f32 | op=log_softmax, len=64, batch=8, axis=0 | 4 | 32 | 74129.3 | 882.5 | 2.3% | ok |
| log_softmax_f32_pytorch_len64_b8 | — | #1976 | pytorch | pytorch-cpu | f32 | op=log_softmax, len=64, batch=8, axis=0 | 4 | 128 | 12564.4 | 710.7 | 5.0% | ok |
| log_softmax_f32_eager-single-call_len512_b8 | — | #1976 | eager-single-call | tenferro-rs | f32 | op=log_softmax, len=512, batch=8, axis=0 | 4 | 2 | 831721.0 | 10801.2 | 1.9% | ok |
| log_softmax_f32_session-single-call_len512_b8 | — | #1976 | session-single-call | tenferro-rs | f32 | op=log_softmax, len=512, batch=8, axis=0 | 4 | 2 | 822649.0 | 14929.2 | 1.5% | ok |
| log_softmax_f32_eager-composed_len512_b8 | — | #1976 | eager-composed | tenferro-rs | f32 | op=log_softmax, len=512, batch=8, axis=0 | 4 | 2 | 1665522.0 | 14605.5 | 2.2% | ok |
| log_softmax_f32_pytorch_len512_b8 | — | #1976 | pytorch | pytorch-cpu | f32 | op=log_softmax, len=512, batch=8, axis=0 | 4 | 2 | 602079.5 | 17072.0 | 3.2% | ok |
| masked_softmax_f32_eager-single-call_len64_b8 | — | #1976 | eager-single-call | tenferro-rs | f32 | op=masked_softmax, len=64, batch=8, axis=0 | 4 | 64 | 49246.5 | 428.0 | 1.4% | ok |
| masked_softmax_f32_session-single-call_len64_b8 | — | #1976 | session-single-call | tenferro-rs | f32 | op=masked_softmax, len=64, batch=8, axis=0 | 4 | 64 | 49247.7 | 254.8 | 1.3% | ok |
| masked_softmax_f32_eager-composed_len64_b8 | — | #1976 | eager-composed | tenferro-rs | f32 | op=masked_softmax, len=64, batch=8, axis=0 | 4 | 32 | 97655.9 | 3104.4 | 4.2% | ok |
| masked_softmax_f32_pytorch_len64_b8 | — | #1976 | pytorch | pytorch-cpu | f32 | op=masked_softmax, len=64, batch=8, axis=0 | 4 | 64 | 55883.2 | 566.7 | 0.7% | ok |
| masked_softmax_f32_eager-single-call_len512_b8 | — | #1976 | eager-single-call | tenferro-rs | f32 | op=masked_softmax, len=512, batch=8, axis=0 | 4 | 1 | 2046896.0 | 40255.5 | 1.2% | ok |
| masked_softmax_f32_session-single-call_len512_b8 | — | #1976 | session-single-call | tenferro-rs | f32 | op=masked_softmax, len=512, batch=8, axis=0 | 4 | 1 | 2065034.0 | 46973.5 | 1.5% | ok |
| masked_softmax_f32_eager-composed_len512_b8 | — | #1976 | eager-composed | tenferro-rs | f32 | op=masked_softmax, len=512, batch=8, axis=0 | 4 | 1 | 2370277.0 | 35078.0 | 1.0% | ok |
| masked_softmax_f32_pytorch_len512_b8 | — | #1976 | pytorch | pytorch-cpu | f32 | op=masked_softmax, len=512, batch=8, axis=0 | 4 | 2 | 1298899.0 | 12586.0 | 1.2% | ok |
| softmax_f32_eager-single-call_len64_b8_t4 | — | #2233 #2235 | eager-single-call | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 4 | 64 | 23244.0 | 743.9 | 3.9% | ok |
| softmax_f32_eager-composed_len64_b8_t4 | — | #2233 #2235 | eager-composed | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 4 | 32 | 75166.5 | 1332.3 | 1.4% | ok |
| softmax_f32_pytorch_len64_b8_t4 | — | #2233 #2235 | pytorch | pytorch-cpu | f32 | op=softmax, len=64, batch=8, axis=0 | 4 | 256 | 11422.1 | 329.9 | 3.0% | ok |
| reduce_mean_f32_eager-single-call_1024x64_axis0 | — | #1976 | eager-single-call | tenferro-rs | f32 | rows=1024, cols=64, axis=0 | 4 | 256 | 10905.8 | 216.9 | 1.8% | ok |
| reduce_mean_f32_session-single-call_1024x64_axis0 | — | #1976 | session-single-call | tenferro-rs | f32 | rows=1024, cols=64, axis=0 | 4 | 256 | 9089.0 | 150.6 | 1.9% | ok |
| reduce_mean_f32_eager-composed_1024x64_axis0 | — | #1976 | eager-composed | tenferro-rs | f32 | rows=1024, cols=64, axis=0 | 4 | 256 | 10376.3 | 159.4 | 1.5% | ok |
| reduce_mean_f32_pytorch_1024x64_axis0 | — | #1976 | pytorch | pytorch-cpu | f32 | rows=1024, cols=64, axis=0 | 4 | 512 | 7705.8 | 66.9 | 1.9% | ok |
| take_along_axis_rows_f64_eager-single-call_n64_b256 | — | #2008 | eager-single-call | tenferro-rs | f64 | n=64, batch=256, axis=0 | 4 | 1 | 3524697.0 | 41555.0 | 1.0% | ok |
| take_along_axis_rows_f64_session-single-call_n64_b256 | — | #2008 | session-single-call | tenferro-rs | f64 | n=64, batch=256, axis=0 | 4 | 1 | 3531591.0 | 58161.0 | 1.6% | ok |
| take_along_axis_rows_f64_eager-gather-prebuilt_n64_b256 | — | #2008 | eager-gather-prebuilt | tenferro-rs | f64 | n=64, batch=256, axis=0 | 4 | 1 | 3386426.0 | 32245.5 | 1.1% | ok |
| take_along_axis_rows_f64_pytorch_n64_b256 | — | #2008 | pytorch | pytorch-cpu | f64 | n=64, batch=256, axis=0 | 4 | 2 | 1872913.0 | 17190.8 | 0.5% | ok |
| lstsq_f64_eager-shared_m768_n384_rhs16 | — | #2027 | eager-shared | tenferro-rs | f64 | operation=lstsq | 4 | 1 | 6109994.0 | 70378.5 | 3.9% | ok |
| lstsq_f64_pytorch_m768_n384_rhs16 | — | #2027 | pytorch | pytorch-cpu | f64 | operation=lstsq | 4 | 1 | 2932799.0 | 31834.0 | 0.7% | ok |
| triangular_f64_concrete-shared_n4096_rhs64 | — | #2028 | concrete-shared | tenferro-rs | f64 | operation=triangular | 4 | 1 | 14154979.0 | 438699.5 | 2.2% | ok |
| triangular_f64_pytorch_n4096_rhs64 | — | #2028 | pytorch | pytorch-cpu | f64 | operation=triangular | 4 | 1 | 7815698.0 | 171229.0 | 3.5% | ok |
| reshape_f64_concrete-shared_n33554432_to8192x4096 | — | #2029 | concrete-shared | tenferro-rs | f64 | operation=reshape | 4 | 1 | 33008167.0 | 547776.0 | 5.5% | ok |
| reshape_f64_pytorch_n33554432_to8192x4096 | — | #2029 | pytorch | pytorch-cpu | f64 | operation=reshape | 4 | 1 | 34336669.0 | 265060.5 | 5.8% | ok |
| metadata_transpose_view_f64_rank8_t4 | — | #2180 | metadata-clone | tenferro-rs | f64 | shape=[2, 2, 2, 2, 2, 2, 2, 2] | 4 | 16384 | 51.5 | 0.6 | 66.1% | NOISY |
| metadata_transpose_view_f64_rank8_t4_julia-base | — | #2180 | julia-base | julia-base | f64 | shape=[2, 2, 2, 2, 2, 2, 2, 2] | 4 | 1048576 | 0.3 | 0.3 | 36.0% | NOISY |
| followup_structural_broadcast_in_dim_direct-shared | — | #2021 | direct-shared | tenferro-rs | f64 | case_id=structural.broadcast_in_dim, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8192, 1], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 34641338.0 | 465420.5 | 1.4% | ok |
| followup_structural_broadcast_in_dim_pytorch | — | #2021 | pytorch | pytorch-cpu | f64 | case_id=structural.broadcast_in_dim, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8192, 1], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 27378699.0 | 179112.5 | 0.5% | ok |
| followup_real_tanh_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.tanh, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 12162658.0 | 315460.5 | 14.8% | NOISY |
| followup_real_tanh_jax | — | #2033 | jax | jax-cpu | f64 | case_id=real.tanh, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 17138095.0 | 511056.0 | 2.9% | ok |
| followup_real_log1p_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.log1p, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 2757109.0 | 38768.5 | 3.2% | ok |
| followup_real_log1p_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.log1p, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 6856926.0 | 215897.5 | 2.3% | ok |
| followup_real_cos_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.cos, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 5695837.0 | 72709.5 | 1.0% | ok |
| followup_real_cos_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.cos, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 9603749.0 | 160376.0 | 1.3% | ok |
| followup_real_sin_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.sin, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 4853242.0 | 89831.0 | 1.2% | ok |
| followup_real_sin_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.sin, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 10302778.0 | 132500.5 | 1.4% | ok |
| followup_real_exp_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.exp, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 3891938.0 | 254093.0 | 43.8% | NOISY |
| followup_real_exp_jax | — | #2033 | jax | jax-cpu | f64 | case_id=real.exp, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 22691173.0 | 936608.5 | 3.7% | ok |
| followup_real_expm1_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.expm1, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 4855160.0 | 767173.0 | 9.7% | ok |
| followup_real_expm1_jax | — | #2033 | jax | jax-cpu | f64 | case_id=real.expm1, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 14117675.0 | 192747.0 | 1.1% | ok |
| followup_real_pow_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.pow, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 25124138.0 | 543098.0 | 3.4% | ok |
| followup_real_pow_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.pow, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 11075741.0 | 200336.5 | 1.4% | ok |
| followup_complex_exp_direct-shared | — | #2033 | direct-shared | tenferro-rs | c64 | case_id=complex.exp, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [4194304], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 20088008.0 | 328682.5 | 1.0% | ok |
| followup_complex_exp_julia-base | — | #2033 | julia-base | julia-base | c64 | case_id=complex.exp, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [4194304], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 59182686.0 | 900655.5 | 1.1% | ok |
| followup_real_log_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.log, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 6228073.0 | 84428.5 | 1.1% | ok |
| followup_real_log_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.log, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 10106875.0 | 177848.0 | 12.3% | NOISY |
| followup_real_reduce_max_axis1_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_max_axis1, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 4 | 687579.0 | 3931.9 | 0.7% | ok |
| followup_real_reduce_max_axis1_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_max_axis1, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 1356582.0 | 30409.5 | 23.8% | NOISY |
| followup_real_reduce_prod_strided_axis_direct-shared | strided_axis | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_prod_axis1, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'}, layout_class=strided_axis | 4 | 4 | 656453.5 | 51140.5 | 62.1% | NOISY |
| followup_real_reduce_prod_strided_axis_pytorch | strided_axis | #2034 | pytorch | pytorch-cpu | f64 | case_id=real.reduce_prod_axis1, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'}, layout_class=strided_axis | 4 | 4 | 861728.0 | 4798.8 | 0.4% | ok |
| followup_real_reduce_sum_strided_axis_direct-shared | strided_axis | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_sum_axis1, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'}, layout_class=strided_axis | 4 | 4 | 650683.2 | 6273.0 | 0.9% | ok |
| followup_real_reduce_sum_strided_axis_pytorch | strided_axis | #2034 | pytorch | pytorch-cpu | f64 | case_id=real.reduce_sum_axis1, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'}, layout_class=strided_axis | 4 | 4 | 866491.2 | 3164.9 | 0.4% | ok |
| followup_real_reduce_max_axis0_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_max_axis0, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 4 | 761702.2 | 7164.0 | 1.0% | ok |
| followup_real_reduce_max_axis0_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_max_axis0, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 1346024.0 | 30081.0 | 44.3% | NOISY |
| followup_real_reduce_min_axis1_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_min_axis1, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [4096, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 3112437.0 | 118055.5 | 3.3% | ok |
| followup_real_reduce_min_axis1_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_min_axis1, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [4096, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 8429195.0 | 109399.5 | 4.3% | ok |
| followup_real_reduce_min_axis0_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_min_axis0, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 4 | 766363.0 | 8116.0 | 0.6% | ok |
| followup_real_reduce_min_axis0_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_min_axis0, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 1527711.0 | 35951.0 | 32.9% | NOISY |
| followup_real_reduce_max_all_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_max_all, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [8192, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 7332543.0 | 107203.0 | 0.9% | ok |
| followup_real_reduce_max_all_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_max_all, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [8192, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 28815430.0 | 1894249.0 | 3.7% | ok |
| followup_real_reduce_min_all_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_min_all, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [8192, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 7426015.0 | 53260.0 | 2.6% | ok |
| followup_real_reduce_min_all_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_min_all, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [8192, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 25546727.0 | 1149113.0 | 4.2% | ok |
| followup_complex_norm_fro_direct-shared | — | #2035 | direct-shared | tenferro-rs | c64 | case_id=complex.norm_fro, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [2048, 1536], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 4 | 878659.2 | 3864.9 | 0.3% | ok |
| followup_complex_norm_fro_jax | — | #2035 | jax | jax-cpu | c64 | case_id=complex.norm_fro, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [2048, 1536], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 2216770.0 | 43278.0 | 2.4% | ok |
| followup_index_gather_direct-shared | — | #2036 #1719 | direct-shared | tenferro-rs | f64 | case_id=index.gather, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [262144], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 8 | 385255.9 | 2012.6 | 0.8% | ok |
| followup_index_gather_jax | — | #2036 #1719 | jax | jax-cpu | f64 | case_id=index.gather, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [262144], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 4 | 247529.5 | 10261.9 | 15.8% | NOISY |
| followup_index_scatter_direct-shared | — | #2036 #1719 | direct-shared | tenferro-rs | f64 | case_id=index.scatter, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [262144], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 2 | 924774.0 | 7667.2 | 0.8% | ok |
| followup_index_scatter_pytorch | — | #2036 #1719 | pytorch | pytorch-cpu | f64 | case_id=index.scatter, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [262144], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 4 | 968982.0 | 15101.4 | 1.4% | ok |
| followup_index_dynamic_update_slice_direct-shared | — | #2036 #1719 | direct-shared | tenferro-rs | f64 | case_id=index.dynamic_update_slice, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [2097152], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 2 | 884122.0 | 11603.5 | 4.0% | ok |
| followup_index_dynamic_update_slice_jax | — | #2036 #1719 | jax | jax-cpu | f64 | case_id=index.dynamic_update_slice, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [2097152], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 2 | 3507102.5 | 304134.2 | 7.3% | ok |
| followup_perm_reverse_15d_3_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.reverse_15d_3, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 45183052.0 | 1064990.0 | 2.0% | ok |
| followup_perm_reverse_15d_3_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.reverse_15d_3, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 43353980.0 | 1071254.5 | 1.8% | ok |
| followup_structural_transpose_direct-shared | — | #2037 #2228 | direct-shared | tenferro-rs | f64 | case_id=structural.transpose, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4096, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 33868562.0 | 891747.5 | 4.0% | ok |
| followup_structural_transpose_pytorch | — | #2037 #2228 | pytorch | pytorch-cpu | f64 | case_id=structural.transpose, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4096, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 61902125.0 | 663922.0 | 1.1% | ok |
| followup_perm_reverse_23d_2_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.reverse_23d_2, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 8525200.0 | 169597.0 | 1.4% | ok |
| followup_perm_reverse_23d_2_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.reverse_23d_2, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 29672229.0 | 470966.0 | 1.2% | ok |
| followup_perm_transpose_3d_256_201_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.transpose_3d_256_201, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [256, 256, 256], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 22156950.0 | 442877.5 | 3.4% | ok |
| followup_perm_transpose_3d_256_201_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.transpose_3d_256_201, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [256, 256, 256], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 22798253.0 | 747555.0 | 2.6% | ok |
| followup_perm_cyclic_15d_3_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.cyclic_15d_3, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 17264806.0 | 184557.5 | 0.8% | ok |
| followup_perm_cyclic_15d_3_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.cyclic_15d_3, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 15952566.0 | 421368.0 | 4.9% | ok |
| followup_perm_transpose_3d_256_102_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.transpose_3d_256_102, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [256, 256, 256], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 20534095.0 | 313742.0 | 7.5% | ok |
| followup_perm_transpose_3d_256_102_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.transpose_3d_256_102, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [256, 256, 256], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 20719346.0 | 141650.0 | 0.6% | ok |
| followup_perm_tn_light_415_24d_scattered_to_colmajor_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.tn_light_415_24d_scattered_to_colmajor, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 17543037.0 | 179425.5 | 1.0% | ok |
| followup_perm_tn_light_415_24d_scattered_to_colmajor_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.tn_light_415_24d_scattered_to_colmajor, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 17876705.0 | 234230.0 | 6.1% | ok |
| followup_perm_tn_light_415_24d_contiguous_same_perm_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.tn_light_415_24d_contiguous_same_perm, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 16692081.0 | 189219.5 | 0.9% | ok |
| followup_perm_tn_light_415_24d_contiguous_same_perm_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.tn_light_415_24d_contiguous_same_perm, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 16731899.0 | 149881.0 | 1.4% | ok |
| followup_perm_rotation_6d_32_32_32_32_16_16_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.rotation_6d_32_32_32_32_16_16, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [32, 32, 32, 32, 16, 16], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 317987617.0 | 14225574.5 | 4.0% | ok |
| followup_perm_rotation_6d_32_32_32_32_16_16_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.rotation_6d_32_32_32_32_16_16, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [32, 32, 32, 32, 16, 16], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 358813583.0 | 19865087.0 | 3.1% | ok |
| followup_structural_extract_diagonal_direct-shared | — | #2038 #2228 | direct-shared | tenferro-rs | f64 | case_id=structural.extract_diagonal, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 16054091.0 | 241609.0 | 10.1% | NOISY |
| followup_structural_extract_diagonal_jax | — | #2038 #2228 | jax | jax-cpu | f64 | case_id=structural.extract_diagonal, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 27139628.0 | 476692.5 | 1.0% | ok |
| followup_fft_irfft_direct-shared | — | #2039 #2230 #2228 | direct-shared | tenferro-rs | c32 | case_id=fft.irfft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [524289], 'dtype': 'c32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_fft_irfft_mkl-dfti | — | #2039 #2230 #2228 | mkl-dfti | mkl-dfti | c32 | case_id=fft.irfft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [524289], 'dtype': 'c32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_fft_rfft_direct-shared | — | #2039 #2230 #2228 | direct-shared | tenferro-rs | f32 | case_id=fft.rfft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'f32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_fft_rfft_mkl-dfti | — | #2039 #2230 #2228 | mkl-dfti | mkl-dfti | f32 | case_id=fft.rfft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'f32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_fft_fft_direct-shared | — | #2039 #2228 | direct-shared | tenferro-rs | c64 | case_id=fft.fft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_fft_fft_mkl-dfti | — | #2039 #2228 | mkl-dfti | mkl-dfti | c64 | case_id=fft.fft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_fft_ifft_direct-shared | — | #2039 #2228 | direct-shared | tenferro-rs | c32 | case_id=fft.ifft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'c32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_fft_ifft_mkl-dfti | — | #2039 #2228 | mkl-dfti | mkl-dfti | c32 | case_id=fft.ifft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'c32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_metadata_transpose_view_metadata | — | #2040 #1719 | metadata | tenferro-rs | f64 | case_id=metadata.transpose_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 16384 | 186.3 | 2.6 | 1.7% | ok |
| followup_metadata_transpose_view_julia-base | — | #2040 #1719 | julia-base | julia-base | f64 | case_id=metadata.transpose_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 1864135 | 0.9 | 0.0 | 8.4% | ok |
| followup_metadata_transpose_view_metadata-host-dyn | — | #2040 #1719 | metadata-host-dyn | tenferro-rs | f64 | case_id=metadata.transpose_view, rust_path=metadata-host-dyn, reference_path=julia-base, fixture={'input_shape': [2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 8192 | 232.3 | 2.5 | 4.3% | ok |
| followup_metadata_transpose_view_metadata-host-static | — | #2040 #1719 | metadata-host-static | tenferro-rs | f64 | case_id=metadata.transpose_view, rust_path=metadata-host-static, reference_path=julia-base, fixture={'input_shape': [2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 8192 | 181.7 | 3.1 | 4.4% | ok |
| followup_metadata_slice_view_metadata | — | #2040 #1719 | metadata | tenferro-rs | f64 | case_id=metadata.slice_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 8192 | 282.2 | 11.1 | 4.8% | ok |
| followup_metadata_slice_view_julia-base | — | #2040 #1719 | julia-base | julia-base | f64 | case_id=metadata.slice_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 16256 | 4.8 | 2.3 | 24.9% | NOISY |
| followup_metadata_slice_view_metadata-host-dyn | — | #2040 #1719 | metadata-host-dyn | tenferro-rs | f64 | case_id=metadata.slice_view, rust_path=metadata-host-dyn, reference_path=julia-base, fixture={'input_shape': [4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 8192 | 357.7 | 17.0 | 4.4% | ok |
| followup_metadata_slice_view_metadata-host-static | — | #2040 #1719 | metadata-host-static | tenferro-rs | f64 | case_id=metadata.slice_view, rust_path=metadata-host-static, reference_path=julia-base, fixture={'input_shape': [4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 8192 | 267.9 | 18.6 | 4.1% | ok |
| followup_metadata_reshape_view_metadata | — | #2040 #1719 | metadata | tenferro-rs | f64 | case_id=metadata.reshape_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [1024], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 8192 | 282.1 | 3.8 | 1.5% | ok |
| followup_metadata_reshape_view_julia-base | — | #2040 #1719 | julia-base | julia-base | f64 | case_id=metadata.reshape_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [1024], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 63550 | 10.1 | 2.2 | 17.7% | NOISY |
| followup_metadata_reshape_view_metadata-host-dyn | — | #2040 #1719 | metadata-host-dyn | tenferro-rs | f64 | case_id=metadata.reshape_view, rust_path=metadata-host-dyn, reference_path=julia-base, fixture={'input_shape': [1024], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 8192 | 292.5 | 8.6 | 3.4% | ok |
| followup_metadata_reshape_view_metadata-host-static | — | #2040 #1719 | metadata-host-static | tenferro-rs | f64 | case_id=metadata.reshape_view, rust_path=metadata-host-static, reference_path=julia-base, fixture={'input_shape': [1024], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 8192 | 292.0 | 4.7 | 3.8% | ok |
| lu_batched_f64_factor_n8_b1024 | — | #2142 | tenferro | tenferro-rs | f64 | n=8, batch=1024, op=factor | 4 | 8 | 162798.6 | 4473.9 | 2.0% | ok |
| lu_batched_f64_factor_n8_b1024_host | — | #2142 | host | rust-loop | f64 | n=8, batch=1024, op=factor | 4 | 8 | 376949.2 | 3961.7 | 1.6% | ok |
| lu_batched_f64_solve_n8_b1024 | — | #2142 | tenferro | tenferro-rs | f64 | n=8, batch=1024, op=solve | 4 | 32 | 85743.1 | 740.9 | 1.8% | ok |
| lu_batched_f64_solve_n8_b1024_pytorch | — | #2142 | pytorch | pytorch-cpu | f64 | n=8, batch=1024, op=solve | 4 | 16 | 221709.4 | 1009.6 | 0.4% | ok |
| lu_batched_f64_factor_n16_b1024 | — | #2142 | tenferro | tenferro-rs | f64 | n=16, batch=1024, op=factor | 4 | 4 | 533704.8 | 3481.6 | 3.3% | ok |
| lu_batched_f64_factor_n16_b1024_host | — | #2142 | host | rust-loop | f64 | n=16, batch=1024, op=factor | 4 | 2 | 1663683.0 | 6714.2 | 0.5% | ok |
| lu_batched_f64_solve_n16_b1024 | — | #2142 | tenferro | tenferro-rs | f64 | n=16, batch=1024, op=solve | 4 | 16 | 221747.4 | 1565.8 | 0.7% | ok |
| lu_batched_f64_solve_n16_b1024_pytorch | — | #2142 | pytorch | pytorch-cpu | f64 | n=16, batch=1024, op=solve | 4 | 8 | 436425.9 | 4276.4 | 0.5% | ok |
| small_grad_qr_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=qr, n=4 | 4 | 128 | 24480.5 | 118.4 | 0.4% | ok |
| small_grad_qr_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=qr, n=4 | 4 | 64 | 62248.0 | 381.6 | 1.2% | ok |
| small_grad_qr_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=qr, n=16 | 4 | 64 | 35446.3 | 576.1 | 1.5% | ok |
| small_grad_qr_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=qr, n=16 | 4 | 32 | 71184.9 | 1385.6 | 8.1% | ok |
| small_grad_eigh_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=eigh, n=4 | 4 | 64 | 32770.2 | 371.1 | 1.0% | ok |
| small_grad_eigh_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=eigh, n=4 | 4 | 64 | 48360.8 | 713.6 | 4.5% | ok |
| small_grad_eigh_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=eigh, n=16 | 4 | 32 | 63523.3 | 1354.4 | 1.3% | ok |
| small_grad_eigh_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=eigh, n=16 | 4 | 64 | 61721.7 | 446.1 | 0.6% | ok |
| small_grad_lu_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=lu, n=4 | 4 | 128 | 18103.9 | 68.4 | 0.7% | ok |
| small_grad_lu_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=lu, n=4 | 4 | 32 | 71100.2 | 1207.3 | 1.0% | ok |
| small_grad_lu_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=lu, n=16 | 4 | 64 | 24136.0 | 392.5 | 2.6% | ok |
| small_grad_lu_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=lu, n=16 | 4 | 32 | 74652.8 | 796.7 | 1.8% | ok |
| small_grad_svd_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=svd, n=4 | 4 | 64 | 49709.0 | 131.3 | 0.4% | ok |
| small_grad_svd_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=svd, n=4 | 4 | 32 | 70841.2 | 1966.0 | 1.7% | ok |
| small_grad_svd_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=svd, n=16 | 4 | 32 | 101222.6 | 1058.0 | 0.8% | ok |
| small_grad_svd_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=svd, n=16 | 4 | 32 | 95086.1 | 881.9 | 0.8% | ok |
| small_grad_solve_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=solve, n=4 | 4 | 128 | 12598.2 | 195.4 | 1.1% | ok |
| small_grad_solve_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=solve, n=4 | 4 | 64 | 39337.5 | 508.0 | 0.9% | ok |
| small_grad_solve_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=solve, n=16 | 4 | 128 | 17435.2 | 148.1 | 0.8% | ok |
| small_grad_solve_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=solve, n=16 | 4 | 64 | 43936.1 | 499.6 | 0.8% | ok |
| fft_contiguous_axis_c64_fft-executor_n128 | contiguous_axis | #1765 | fft-executor | tenferro-rs | c64 | n=128, layout_class=contiguous_axis, axis=0 | 4 | 1 | 3771666.0 | 35215.5 | 0.7% | ok |
| fft_contiguous_axis_c64_pytorch_n128 | contiguous_axis | #1765 | pytorch | pytorch-cpu | c64 | n=128, layout_class=contiguous_axis, axis=2 | 4 | 1 | 4213268.0 | 120935.5 | 2.0% | ok |
| fft_strided_axis_c64_fft-executor_n128 | strided_axis | #1765 | fft-executor | tenferro-rs | c64 | n=128, layout_class=strided_axis, axis=2 | 4 | 1 | 5772920.0 | 176973.5 | 2.9% | ok |
| fft_strided_axis_c64_pytorch_n128 | strided_axis | #1765 | pytorch | pytorch-cpu | c64 | n=128, layout_class=strided_axis, axis=0 | 4 | 1 | 4863897.0 | 127033.0 | 2.4% | ok |
| degenerate_dot_hadamard_f64_dot-general-shared_n1024 | — | #2111 | dot-general-shared | tenferro-rs | f64 | form=hadamard, n=1024 | 4 | 4 | 446962.0 | 3844.6 | 0.6% | ok |
| degenerate_dot_hadamard_f64_pytorch_n1024 | — | #2111 | pytorch | pytorch-cpu | f64 | form=hadamard, n=1024 | 4 | 4 | 446107.0 | 6503.9 | 1.0% | ok |
| degenerate_dot_outer_f64_dot-general-shared_n1024 | — | #2111 | dot-general-shared | tenferro-rs | f64 | form=outer, n=1024 | 4 | 4 | 205429.5 | 4485.5 | 3.8% | ok |
| degenerate_dot_outer_f64_pytorch_n1024 | — | #2111 | pytorch | pytorch-cpu | f64 | form=outer, n=1024 | 4 | 8 | 650985.2 | 29838.8 | 4.8% | ok |
| degenerate_dot_rank0_f64_dot-general-shared_n1024 | — | #2111 | dot-general-shared | tenferro-rs | f64 | form=rank0, n=1024 | 4 | 1 | 5933992.0 | 356759.0 | 3.8% | ok |
| degenerate_dot_rank0_f64_pytorch_n1024 | — | #2111 | pytorch | pytorch-cpu | f64 | form=rank0, n=1024 | 4 | 4 | 301530.8 | 5997.8 | 69.5% | NOISY |
| erased_add_f64_session-add_n256 | — | #1766 | session-add | tenferro-rs | f64 | n=256 | 4 | 2048 | 567.9 | 9.3 | 7.0% | ok |
| erased_add_f64_pytorch_n256 | — | #1766 | pytorch | pytorch-cpu | f64 | n=256 | 4 | 2048 | 885.4 | 11.0 | 1.0% | ok |
| erased_add_f64_session-add_n4096 | — | #1766 | session-add | tenferro-rs | f64 | n=4096 | 4 | 512 | 2011.5 | 55.1 | 9.2% | ok |
| erased_add_f64_pytorch_n4096 | — | #1766 | pytorch | pytorch-cpu | f64 | n=4096 | 4 | 1024 | 2230.4 | 23.6 | 9.7% | ok |
| erased_add_f64_session-add_n1048576 | — | #1766 | session-add | tenferro-rs | f64 | n=1048576 | 4 | 4 | 447635.0 | 3085.2 | 2.0% | ok |
| erased_add_f64_pytorch_n1048576 | — | #1766 | pytorch | pytorch-cpu | f64 | n=1048576 | 4 | 4 | 449581.0 | 6301.6 | 1.1% | ok |
| axpby_strided_source_f64_1024x1024_t4 | — | #2220 #2214 | strided-source | tenferro-rs | f64 | n=1024 | 4 | 2 | 934359.0 | 113996.0 | 8.7% | ok |
| axpby_contiguous_source_f64_1024x1024_t4 | — | #2220 #2214 | contiguous-source | tenferro-rs | f64 | n=1024 | 4 | 8 | 327430.0 | 13895.2 | 13.5% | NOISY |
| axpby_strided_source_f64_1024x1024_host_t4 | — | #2220 #2214 | host | rust-loop | f64 | n=1024 | 4 | 2 | 1718184.5 | 9850.2 | 0.4% | ok |
| erased_construct_f64_col_n8 | — | #2177 | col-major | tenferro-rs | f64 | n=8, layout=col | 4 | 16384 | 68.5 | 0.9 | 25.1% | NOISY |
| erased_construct_f64_row_n8 | — | #2177 | row-major | tenferro-rs | f64 | n=8, layout=row | 4 | 16384 | 150.6 | 0.9 | 12.8% | NOISY |
| erased_construct_f64_col_n4096 | — | #2177 | col-major | tenferro-rs | f64 | n=4096, layout=col | 4 | 16384 | 174.8 | 3.7 | 1.9% | ok |
| erased_construct_f64_row_n4096 | — | #2177 | row-major | tenferro-rs | f64 | n=4096, layout=row | 4 | 128 | 19143.0 | 335.6 | 8.1% | ok |
| erased_construct_f64_col_n65536 | — | #2177 | col-major | tenferro-rs | f64 | n=65536, layout=col | 4 | 1024 | 72.8 | 0.5 | 6.4% | ok |
| erased_construct_f64_row_n65536 | — | #2177 | row-major | tenferro-rs | f64 | n=65536, layout=row | 4 | 8 | 316192.6 | 7395.6 | 1.3% | ok |
| eager_small_leaf_f64_eager-held-session | — | #1704 | eager-held-session | tenferro-rs | f64 | op=leaf | 4 | 4096 | 337.3 | 7.0 | 5.6% | ok |
| eager_small_add_f64_eager-held-session | — | #1667 | eager-held-session | tenferro-rs | f64 | op=add | 4 | 4096 | 570.1 | 12.3 | 2.2% | ok |
| eager_small_add_f64_pytorch | — | #1667 | pytorch | pytorch-cpu | f64 | op=add | 4 | 4096 | 853.6 | 16.2 | 1.2% | ok |
| eager_small_gemm_f64_eager-held-session | — | #1904 | eager-held-session | tenferro-rs | f64 | op=gemm | 4 | 2048 | 1342.6 | 9.6 | 1.0% | ok |
| eager_small_gemm_f64_pytorch | — | #1904 | pytorch | pytorch-cpu | f64 | op=gemm | 4 | 4096 | 982.8 | 24.8 | 180.7% | NOISY |
| trace_metadata_trace-fold_f32_1024x64_k50 | — | #2226 #2238 | trace-fold | tenferro-rs | f32 | rows=1024, cols=64, steps=50 | 4 | 2 | 1232224.0 | 17747.8 | 0.9% | ok |
| trace_metadata_trace-outputs_f32_1024x64_k50 | — | #2226 #2238 | trace-outputs | tenferro-rs | f32 | rows=1024, cols=64, steps=50 | 4 | 1 | 2046832.0 | 19027.0 | 0.8% | ok |
| trace_metadata_eager_f32_1024x64_k50 | — | #2226 #2238 | eager | tenferro-rs | f32 | rows=1024, cols=64, steps=50 | 4 | 2 | 1260677.0 | 6496.2 | 0.6% | ok |
| trace_metadata_pytorch_f32_1024x64_k50 | — | #2226 #2238 | pytorch | pytorch-cpu | f32 | rows=1024, cols=64, steps=50 | 4 | 2 | 1207760.0 | 13994.8 | 1.2% | ok |
| trace_metadata_fixed_neg_f32_8 | — | #2226 #2238 | trace-fold | tenferro-rs | f32 | rows=8, cols=1, steps=0 | 4 | 2048 | 1151.7 | 6.9 | 0.5% | ok |
| dot_general_l1_f32_mm16_t4 | — | #2764 #2979 #2964 #2922 | dot-general-into | tenferro-rs | f32 | n=16 | 4 | 16384 | 172.3 | 3.1 | 1.0% | ok |
| dot_general_l1_f32_mm16_t4_pytorch | — | #2764 #2979 #2964 #2922 | pytorch | pytorch-cpu | f32 | n=16 | 4 | 4096 | 886.4 | 6.5 | 0.8% | ok |
| dot_general_l1_c32_mm16_t4 | — | #2764 #2979 #2964 #2922 | dot-general-into | tenferro-rs | c32 | n=16 | 4 | 4096 | 580.3 | 3.0 | 0.4% | ok |
| dot_general_l1_c32_mm16_t4_pytorch | — | #2764 #2979 #2964 #2922 | pytorch | pytorch-cpu | c32 | n=16 | 4 | 2048 | 1127.9 | 7.8 | 0.6% | ok |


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
