# CPU Performance-Issue Workloads

- Suite: `cpu/perf_issues`
- Raw run: `data/results/amd-cpu/cpu/perf_issues/20261219_191017`

## CPU Information

- Model: `INTEL(R) XEON(R) PLATINUM 8573C`
- Vendor: `GenuineIntel`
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

Full metadata: `data/results/amd-cpu/cpu/perf_issues/20261219_191017/run_t1.yaml`

```yaml
timestamp: '2026-12-19T19:10:17Z'
tenferro_rs:
  path: /workspaces/tenferro-benchmark/extern/tenferro-rs
  commit: 52861eea99e507c87c6e1d780b6b3b1df8e39ab2
  dirty: false
  features:
  - native
  resolved_path: /workspaces/tenferro-benchmark/extern/tenferro-rs
environment:
  container: devcontainer
  hostname: 0047b81068e2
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
    scaling_governor: schedutil
    scaling_driver: intel_cpufreq
  env:
    OMP_NUM_THREADS: '1'
    OMP_THREAD_LIMIT: '1'
    OMP_DYNAMIC: 'FALSE'
    RAYON_NUM_THREADS: '1'
    BENCHMARK_TARGET_PROFILE: amd-cpu
    BENCHMARK_COMMIT: c219e6ad406a2768040067223aa7f25ec1c83a2c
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

Full metadata: `data/results/amd-cpu/cpu/perf_issues/20261219_191017/run_t4.yaml`

```yaml
timestamp: '2026-12-19T19:16:44Z'
tenferro_rs:
  path: /workspaces/tenferro-benchmark/extern/tenferro-rs
  commit: 52861eea99e507c87c6e1d780b6b3b1df8e39ab2
  dirty: false
  features:
  - native
  resolved_path: /workspaces/tenferro-benchmark/extern/tenferro-rs
environment:
  container: devcontainer
  hostname: 0047b81068e2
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
    scaling_governor: schedutil
    scaling_driver: intel_cpufreq
  env:
    OMP_NUM_THREADS: '4'
    OMP_THREAD_LIMIT: '4'
    OMP_DYNAMIC: 'FALSE'
    RAYON_NUM_THREADS: '4'
    BENCHMARK_TARGET_PROFILE: amd-cpu
    BENCHMARK_COMMIT: c219e6ad406a2768040067223aa7f25ec1c83a2c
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
- Expected 880, selected 880, executed 864, unsupported 0, failed 0, skipped 16, missing 0, noisy 80.
- Complete: **NO** — only executed cases count as covered; unsupported, skipped, failed, missing and unselected cases never do.

| expected | selected | executed | unsupported | failed | skipped | missing | noisy |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 880 | 880 | 864 | 0 | 0 | 16 | 0 | 80 |

- Skipped: `followup_fft_irfft_direct-shared@t1`, `followup_fft_irfft_mkl-dfti@t1`, `followup_fft_rfft_direct-shared@t1`, `followup_fft_rfft_mkl-dfti@t1`, `followup_fft_fft_direct-shared@t1`, `followup_fft_fft_mkl-dfti@t1`, `followup_fft_ifft_direct-shared@t1`, `followup_fft_ifft_mkl-dfti@t1`, `followup_fft_irfft_direct-shared@t4`, `followup_fft_irfft_mkl-dfti@t4`, `followup_fft_rfft_direct-shared@t4`, `followup_fft_rfft_mkl-dfti@t4`, `followup_fft_fft_direct-shared@t4`, `followup_fft_fft_mkl-dfti@t4`, `followup_fft_ifft_direct-shared@t4`, `followup_fft_ifft_mkl-dfti@t4`
- Noisy: `conj_dot_f64_pytorch-vdot_len100@t1`, `layer_norm_f32_eager-composed_d1024_len8_b1@t1`, `rms_norm_f32_eager-composed_d1024_len8_b8@t1`, `rms_norm_f32_eager-single-call_d1024_len8_b8@t1`, `rms_norm_f32_eager-composed_d1024_len64_b1@t1`, `rms_norm_f32_eager-single-call_d1024_len64_b1@t1`, `metadata_transpose_view_f64_rank8_t1@t1`, `metadata_transpose_view_f64_rank8_t1_julia-base@t1`, `followup_real_reduce_min_axis1_julia-base@t1`, `followup_perm_transpose_3d_256_201_strided-rs@t1`, `followup_metadata_slice_view_julia-base@t1`, `typed_elemwise_f64_add_held_len4096@t1`, `typed_elemwise_f64_add_held_len4096_pytorch@t1`, `analytic_neg_f64_sweep_8MiB_t1@t1`, `eager_leaf_import_f32_variable_from_1024x1024@t1`, `runtime_run_input_list_f64_run_in1_n8@t1`, `runtime_run_input_list_f64_run_cached_in1_n8@t1`, `runtime_run_input_list_f64_run_in4_n8@t1`, `small_grad_qr_f64_pytorch_n4@t1`, `small_grad_lu_f64_pytorch_n4@t1`, `degenerate_dot_outer_f64_dot-general-shared_n1024@t1`, `erased_add_f64_session-add_n256@t1`, `erased_add_f64_session-add_n4096@t1`, `erased_add_f64_pytorch_n4096@t1`, `erased_construct_f64_col_n8@t1`, `erased_construct_f64_row_n8@t1`, `eager_small_add_f64_pytorch@t1`, `eager_leaf_owned_f64_constant_from_2048x2048_t1@t1`, `eager_leaf_owned_f64_variable_from_2048x2048_t1@t1`, `eager_leaf_owned_f64_variable_from_2048x2048_pytorch_t1@t1`, `trace_metadata_fixed_neg_f32_8@t1`, `small_batched_matmul_c64_4x4_b256_accumulate_direct-loop@t1`, `small_batched_matmul_f64_3x3_b256_accumulate@t1`, `small_batched_matmul_f64_3x3_b4096_accumulate@t1`, `transposed_block_copy_c64_2x2_b4096@t1`, `transposed_block_copy_f64_2x2_b4096@t1`, `two_operand_einsum_c64_2x2_subscripts@t4`, `conj_dot_f64_pytorch-vdot_len100@t4`, `layer_norm_f32_eager-composed_d1024_len8_b1@t4`, `layer_norm_f32_pytorch-fused_d1024_len8_b8@t4` (+40 more)

Numerical checks: **864/880 recorded rows passed** (case × thread count).

## Steady-state operation rows

Each batch is one wall-clock interval over many operations; every output is retained until the clock stops. Median and inclusive IQR are per operation, in nanoseconds; CoV is sample standard deviation / mean (NOISY means CoV > 10%, a descriptive label only). Setup (inputs, backends, runtimes, session entry, tracing/compilation, preparation) is outside timing; Planning intrinsic to a one-shot public API stays inside that call and is named in its timer note; faer-direct and host-sgemm write into a preallocated output, the tenferro and PyTorch arms allocate their output. The thin_complex_gemm faer-direct arm instead allocates its output inside timing to match its product references. `reference_for` in the case file names the case each reference arm is compared with. GPU batches end with one device synchronize (a per-call synchronize where the transfer is the operation); the Threads column is the host thread setting.

### Compute- and bandwidth-bound operations

| Case ID | Layout class | Issues | Arm | Backend | Dtype | Workload | Threads | Ops/batch | Median ns/op | IQR ns | CoV | Status |
|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|---|
| eager_leaf_import_f32_variable_from_1024x1024 | — | #2771 | owned-import | tenferro-rs | f32 | rows=1024, cols=1024, op=variable_from | 1 | 128 | 798.8 | 78.5 | 11.8% | NOISY |
| eager_leaf_import_f32_variable_from_1024x1024_payload-build | — | #2771 | payload-build | tenferro-rs | f32 | rows=1024, cols=1024, op=variable_from | 1 | 2 | 269739.5 | 9062.0 | 4.8% | ok |
| eager_leaf_owned_f64_constant_from_2048x2048_t1 | — | #2771 #2860 | eager-leaf-import | tenferro-rs | f64 | op=constant_from, shape=[2048, 2048] | 1 | 16 | 1162.8 | 188.0 | 20.9% | NOISY |
| eager_leaf_owned_f64_constant_from_2048x2048_pytorch_t1 | — | #2771 #2860 | pytorch-zero-copy | pytorch-cpu | f64 | op=constant_from, shape=[2048, 2048] | 1 | 4096 | 396.7 | 10.0 | 2.2% | ok |
| eager_leaf_owned_f64_constant_from_2048x2048_copy_control_t1 | — | #2771 #2860 | copy-control | rust-loop | f64 | op=constant_from, shape=[2048, 2048] | 1 | 1 | 10150492.0 | 1172284.0 | 7.5% | ok |
| eager_leaf_owned_f64_variable_from_2048x2048_t1 | — | #2771 #2860 | eager-leaf-import | tenferro-rs | f64 | op=variable_from, shape=[2048, 2048] | 1 | 16 | 1315.6 | 301.5 | 12.4% | NOISY |
| eager_leaf_owned_f64_variable_from_2048x2048_pytorch_t1 | — | #2771 #2860 | pytorch-zero-copy | pytorch-cpu | f64 | op=variable_from, shape=[2048, 2048] | 1 | 8192 | 418.8 | 10.7 | 187.9% | NOISY |
| eager_leaf_owned_f64_variable_from_2048x2048_copy_control_t1 | — | #2771 #2860 | copy-control | rust-loop | f64 | op=variable_from, shape=[2048, 2048] | 1 | 1 | 9890113.0 | 70988.5 | 0.7% | ok |
| softmax_f64_pool_serial_1024x4096 | — | #2273 #2274 #2276 | serial | tenferro-rs | f64 | rows=1024, cols=4096, axis=0 | 1 | 1 | 9795473.0 | 160206.5 | 0.9% | ok |
| softmax_f64_pool_pytorch_t1_1024x4096 | — | #2273 #2274 #2276 | pytorch | pytorch-cpu | f64 | rows=1024, cols=4096, axis=0 | 1 | 1 | 13473241.0 | 418492.0 | 1.7% | ok |
| small_batched_matmul_c64_2x2_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=2, batch=32769, mode=overwrite | 1 | 16 | 203827.4 | 729.0 | 0.3% | ok |
| small_batched_matmul_c64_2x2_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=2, batch=32769, mode=overwrite | 1 | 16 | 188989.1 | 562.4 | 0.5% | ok |
| small_batched_matmul_c64_2x2_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=2, batch=32769, mode=accumulate | 1 | 16 | 192264.1 | 974.5 | 1.9% | ok |
| small_batched_matmul_c64_2x2_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=2, batch=32769, mode=accumulate | 1 | 16 | 209651.5 | 1230.2 | 0.5% | ok |
| small_batched_matmul_c64_3x3_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=3, batch=4096, mode=overwrite | 1 | 32 | 113319.8 | 183.8 | 0.4% | ok |
| small_batched_matmul_c64_3x3_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=3, batch=4096, mode=overwrite | 1 | 64 | 57118.6 | 515.9 | 1.1% | ok |
| small_batched_matmul_c64_3x3_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=3, batch=4096, mode=accumulate | 1 | 32 | 117230.9 | 1005.5 | 0.8% | ok |
| small_batched_matmul_c64_3x3_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=3, batch=4096, mode=accumulate | 1 | 32 | 64175.9 | 273.7 | 0.7% | ok |
| small_batched_matmul_c64_3x3_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=3, batch=32769, mode=overwrite | 1 | 4 | 961208.8 | 3714.9 | 0.4% | ok |
| small_batched_matmul_c64_3x3_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=3, batch=32769, mode=overwrite | 1 | 8 | 484735.2 | 4253.7 | 0.5% | ok |
| small_batched_matmul_c64_3x3_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=3, batch=32769, mode=accumulate | 1 | 4 | 814224.0 | 43630.0 | 4.0% | ok |
| small_batched_matmul_c64_3x3_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=3, batch=32769, mode=accumulate | 1 | 4 | 516820.2 | 2655.0 | 2.0% | ok |
| small_batched_matmul_c64_4x4_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=4, batch=4096, mode=overwrite | 1 | 8 | 245680.4 | 8017.8 | 2.5% | ok |
| small_batched_matmul_c64_4x4_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=4, batch=4096, mode=overwrite | 1 | 16 | 200067.8 | 4849.9 | 1.6% | ok |
| small_batched_matmul_c64_4x4_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=4, batch=4096, mode=accumulate | 1 | 16 | 224240.8 | 1924.5 | 0.8% | ok |
| small_batched_matmul_c64_4x4_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=4, batch=4096, mode=accumulate | 1 | 16 | 208845.9 | 1255.7 | 0.6% | ok |
| small_batched_matmul_c64_4x4_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=4, batch=32769, mode=overwrite | 1 | 2 | 1914585.0 | 15297.2 | 0.7% | ok |
| small_batched_matmul_c64_4x4_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=4, batch=32769, mode=overwrite | 1 | 2 | 1569220.0 | 4031.8 | 0.2% | ok |
| small_batched_matmul_c64_4x4_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=4, batch=32769, mode=accumulate | 1 | 2 | 1804811.5 | 18838.8 | 0.9% | ok |
| small_batched_matmul_c64_4x4_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=4, batch=32769, mode=accumulate | 1 | 2 | 1675388.0 | 6738.0 | 0.4% | ok |
| small_batched_matmul_c64_5x5_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=5, batch=4096, mode=overwrite | 1 | 8 | 379560.8 | 3310.6 | 0.6% | ok |
| small_batched_matmul_c64_5x5_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=5, batch=4096, mode=overwrite | 1 | 8 | 409039.2 | 1424.3 | 0.3% | ok |
| small_batched_matmul_c64_5x5_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=5, batch=4096, mode=accumulate | 1 | 8 | 365402.9 | 1632.6 | 1.0% | ok |
| small_batched_matmul_c64_5x5_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=5, batch=4096, mode=accumulate | 1 | 8 | 421032.6 | 2505.2 | 0.5% | ok |
| small_batched_matmul_c64_5x5_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=5, batch=32769, mode=overwrite | 1 | 1 | 3017893.0 | 27795.5 | 0.7% | ok |
| small_batched_matmul_c64_5x5_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=5, batch=32769, mode=overwrite | 1 | 1 | 3284318.0 | 16422.5 | 0.8% | ok |
| small_batched_matmul_c64_5x5_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=5, batch=32769, mode=accumulate | 1 | 1 | 2894559.0 | 8798.0 | 0.3% | ok |
| small_batched_matmul_c64_5x5_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=5, batch=32769, mode=accumulate | 1 | 1 | 3355767.0 | 8970.0 | 0.4% | ok |
| small_batched_matmul_c64_8x8_b256_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=8, batch=256, mode=overwrite | 1 | 64 | 44262.5 | 348.4 | 1.8% | ok |
| small_batched_matmul_c64_8x8_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=8, batch=256, mode=overwrite | 1 | 32 | 79243.7 | 460.0 | 0.6% | ok |
| small_batched_matmul_c64_8x8_b256_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=8, batch=256, mode=accumulate | 1 | 64 | 42137.9 | 161.1 | 0.5% | ok |
| small_batched_matmul_c64_8x8_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=8, batch=256, mode=accumulate | 1 | 32 | 83518.7 | 211.5 | 0.3% | ok |
| small_batched_matmul_c64_8x8_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=8, batch=4096, mode=overwrite | 1 | 4 | 818543.8 | 24302.6 | 4.9% | ok |
| small_batched_matmul_c64_8x8_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=8, batch=4096, mode=overwrite | 1 | 2 | 1315352.5 | 15394.8 | 7.6% | ok |
| small_batched_matmul_c64_8x8_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=8, batch=4096, mode=accumulate | 1 | 4 | 737604.2 | 2681.6 | 0.6% | ok |
| small_batched_matmul_c64_8x8_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=8, batch=4096, mode=accumulate | 1 | 2 | 1379535.0 | 5874.2 | 0.5% | ok |
| small_batched_matmul_c64_8x8_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=8, batch=32769, mode=overwrite | 1 | 1 | 6365604.0 | 28371.5 | 0.3% | ok |
| small_batched_matmul_c64_8x8_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=8, batch=32769, mode=overwrite | 1 | 1 | 10445964.0 | 23420.5 | 0.3% | ok |
| small_batched_matmul_c64_8x8_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=8, batch=32769, mode=accumulate | 1 | 1 | 5998766.0 | 60930.0 | 1.1% | ok |
| small_batched_matmul_c64_8x8_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=8, batch=32769, mode=accumulate | 1 | 1 | 11059672.0 | 29686.5 | 0.3% | ok |
| small_batched_matmul_f64_2x2_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=2, batch=32769, mode=overwrite | 1 | 16 | 109515.4 | 18198.5 | 9.5% | ok |
| small_batched_matmul_f64_2x2_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=2, batch=32769, mode=overwrite | 1 | 32 | 94759.4 | 3313.2 | 3.8% | ok |
| small_batched_matmul_f64_2x2_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=2, batch=32769, mode=accumulate | 1 | 32 | 88359.0 | 1633.7 | 1.1% | ok |
| small_batched_matmul_f64_2x2_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=2, batch=32769, mode=accumulate | 1 | 32 | 90921.3 | 1265.4 | 2.8% | ok |
| small_batched_matmul_f64_3x3_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=3, batch=4096, mode=overwrite | 1 | 128 | 21210.5 | 105.9 | 0.4% | ok |
| small_batched_matmul_f64_3x3_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=3, batch=4096, mode=overwrite | 1 | 128 | 18487.8 | 268.1 | 1.1% | ok |
| small_batched_matmul_f64_3x3_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=3, batch=4096, mode=accumulate | 1 | 64 | 22609.4 | 521.5 | 24.1% | NOISY |
| small_batched_matmul_f64_3x3_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=3, batch=4096, mode=accumulate | 1 | 64 | 39806.6 | 1448.9 | 2.4% | ok |
| small_batched_matmul_f64_3x3_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=3, batch=32769, mode=overwrite | 1 | 8 | 265078.0 | 9388.3 | 2.5% | ok |
| small_batched_matmul_f64_3x3_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=3, batch=32769, mode=overwrite | 1 | 16 | 215820.6 | 1402.9 | 1.1% | ok |
| small_batched_matmul_f64_3x3_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=3, batch=32769, mode=accumulate | 1 | 16 | 225933.6 | 7059.1 | 2.1% | ok |
| small_batched_matmul_f64_3x3_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=3, batch=32769, mode=accumulate | 1 | 16 | 214303.8 | 1645.5 | 0.4% | ok |
| small_batched_matmul_f64_4x4_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=4, batch=4096, mode=overwrite | 1 | 32 | 107457.2 | 863.8 | 0.6% | ok |
| small_batched_matmul_f64_4x4_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=4, batch=4096, mode=overwrite | 1 | 64 | 43487.5 | 875.7 | 1.2% | ok |
| small_batched_matmul_f64_4x4_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=4, batch=4096, mode=accumulate | 1 | 32 | 85246.1 | 533.5 | 0.6% | ok |
| small_batched_matmul_f64_4x4_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=4, batch=4096, mode=accumulate | 1 | 64 | 46241.4 | 584.8 | 0.7% | ok |
| small_batched_matmul_f64_4x4_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=4, batch=32769, mode=overwrite | 1 | 4 | 948676.5 | 2143.1 | 0.4% | ok |
| small_batched_matmul_f64_4x4_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=4, batch=32769, mode=overwrite | 1 | 8 | 414965.5 | 2087.2 | 0.4% | ok |
| small_batched_matmul_f64_4x4_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=4, batch=32769, mode=accumulate | 1 | 4 | 700323.0 | 2241.6 | 0.8% | ok |
| small_batched_matmul_f64_4x4_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=4, batch=32769, mode=accumulate | 1 | 8 | 381266.9 | 1050.9 | 3.1% | ok |
| small_batched_matmul_f64_5x5_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=5, batch=4096, mode=overwrite | 1 | 16 | 157140.9 | 536.6 | 0.7% | ok |
| small_batched_matmul_f64_5x5_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=5, batch=4096, mode=overwrite | 1 | 32 | 74324.0 | 1712.1 | 2.5% | ok |
| small_batched_matmul_f64_5x5_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=5, batch=4096, mode=accumulate | 1 | 16 | 130908.7 | 1075.8 | 1.3% | ok |
| small_batched_matmul_f64_5x5_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=5, batch=4096, mode=accumulate | 1 | 32 | 86554.6 | 4425.7 | 3.1% | ok |
| small_batched_matmul_f64_5x5_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=5, batch=32769, mode=overwrite | 1 | 2 | 1275484.0 | 20789.0 | 1.3% | ok |
| small_batched_matmul_f64_5x5_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=5, batch=32769, mode=overwrite | 1 | 4 | 610119.2 | 5534.0 | 0.8% | ok |
| small_batched_matmul_f64_5x5_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=5, batch=32769, mode=accumulate | 1 | 2 | 1134152.0 | 6564.0 | 0.4% | ok |
| small_batched_matmul_f64_5x5_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=5, batch=32769, mode=accumulate | 1 | 4 | 621484.5 | 3369.1 | 0.5% | ok |
| small_batched_matmul_f64_8x8_b256_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=8, batch=256, mode=overwrite | 1 | 128 | 15648.2 | 219.4 | 1.0% | ok |
| small_batched_matmul_f64_8x8_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=8, batch=256, mode=overwrite | 1 | 128 | 22160.9 | 85.4 | 0.6% | ok |
| small_batched_matmul_f64_8x8_b256_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=8, batch=256, mode=accumulate | 1 | 256 | 14630.1 | 144.5 | 0.7% | ok |
| small_batched_matmul_f64_8x8_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=8, batch=256, mode=accumulate | 1 | 128 | 24343.1 | 171.0 | 0.6% | ok |
| small_batched_matmul_f64_8x8_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=8, batch=4096, mode=overwrite | 1 | 8 | 303496.4 | 3659.4 | 1.6% | ok |
| small_batched_matmul_f64_8x8_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=8, batch=4096, mode=overwrite | 1 | 8 | 359183.8 | 5570.6 | 1.0% | ok |
| small_batched_matmul_f64_8x8_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=8, batch=4096, mode=accumulate | 1 | 8 | 264509.0 | 6542.1 | 2.1% | ok |
| small_batched_matmul_f64_8x8_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=8, batch=4096, mode=accumulate | 1 | 8 | 388561.2 | 2451.6 | 0.6% | ok |
| small_batched_matmul_f64_8x8_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=8, batch=32769, mode=overwrite | 1 | 1 | 2409532.0 | 14529.5 | 2.9% | ok |
| small_batched_matmul_f64_8x8_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=8, batch=32769, mode=overwrite | 1 | 1 | 2868883.0 | 5836.5 | 0.3% | ok |
| small_batched_matmul_f64_8x8_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=8, batch=32769, mode=accumulate | 1 | 2 | 2006934.5 | 27967.0 | 1.1% | ok |
| small_batched_matmul_f64_8x8_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=8, batch=32769, mode=accumulate | 1 | 1 | 3101418.0 | 11521.0 | 0.3% | ok |
| transposed_block_view_c64_2x2_b4096 | — | #2752 | view | tenferro-rs | c64 | n=2, batch=4096 | 1 | 64 | 18525.5 | 546.0 | 2.3% | ok |
| transposed_block_copy_c64_2x2_b4096 | — | #2752 | copy | tenferro-rs | c64 | n=2, batch=4096 | 1 | 32 | 31730.8 | 1306.1 | 15.8% | NOISY |
| transposed_block_view_c64_4x4_b4096 | — | #2752 | view | tenferro-rs | c64 | n=4, batch=4096 | 1 | 8 | 153387.2 | 3564.4 | 1.8% | ok |
| transposed_block_copy_c64_4x4_b4096 | — | #2752 | copy | tenferro-rs | c64 | n=4, batch=4096 | 1 | 4 | 192047.8 | 8049.1 | 7.2% | ok |
| transposed_block_view_f64_2x2_b4096 | — | #2752 | view | tenferro-rs | f64 | n=2, batch=4096 | 1 | 128 | 12528.3 | 238.7 | 9.6% | ok |
| transposed_block_copy_f64_2x2_b4096 | — | #2752 | copy | tenferro-rs | f64 | n=2, batch=4096 | 1 | 64 | 16202.2 | 941.8 | 10.7% | NOISY |
| transposed_block_view_f64_4x4_b4096 | — | #2752 | view | tenferro-rs | f64 | n=4, batch=4096 | 1 | 32 | 66596.3 | 988.8 | 3.0% | ok |
| transposed_block_copy_f64_4x4_b4096 | — | #2752 | copy | tenferro-rs | f64 | n=4, batch=4096 | 1 | 32 | 66552.7 | 1618.2 | 1.6% | ok |
| gemm_f32_mm256_t1 | — | #2764 #2979 #2964 #2922 | dot-general-into | tenferro-rs | f32 | n=256 | 1 | 16 | 155565.9 | 1924.9 | 1.6% | ok |
| gemm_f32_mm256_t1_pytorch | — | #2764 #2979 #2964 #2922 | pytorch | pytorch-cpu | f32 | n=256 | 1 | 16 | 162968.2 | 636.9 | 0.6% | ok |
| gemm_c32_mm256_t1 | — | #2764 #2979 #2964 #2922 | dot-general-into | tenferro-rs | c32 | n=256 | 1 | 4 | 705346.0 | 1226.0 | 0.3% | ok |
| gemm_c32_mm256_t1_pytorch | — | #2764 #2979 #2964 #2922 | pytorch | pytorch-cpu | c32 | n=256 | 1 | 4 | 640720.8 | 2468.4 | 0.4% | ok |
| eager_sampled_einsum_at_f64_l24_r16_g32_b2048 | — | #637 | eager-at | tenferro-rs | f64 | l=24, r=16, g=32, b=2048 | 1 | 2 | 966146.5 | 9847.5 | 1.0% | ok |
| eager_sampled_einsum_at_prepared_f64_l24_r16_g32_b2048 | — | #637 | prepared-plan | tenferro-rs | f64 | l=24, r=16, g=32, b=2048 | 1 | 4 | 885144.5 | 8838.5 | 1.1% | ok |
| eager_sampled_einsum_at_f64_l24_r16_g32_b2048_pytorch | — | #637 | pytorch | pytorch-cpu | f64 | l=24, r=16, g=32, b=2048 | 1 | 1 | 4901983.0 | 42751.5 | 1.0% | ok |
| eager_leaf_owned_f64_constant_from_2048x2048_t4 | — | #2771 #2860 | eager-leaf-import | tenferro-rs | f64 | op=constant_from, shape=[2048, 2048] | 4 | 16 | 1263.8 | 221.8 | 14.6% | NOISY |
| eager_leaf_owned_f64_constant_from_2048x2048_pytorch_t4 | — | #2771 #2860 | pytorch-zero-copy | pytorch-cpu | f64 | op=constant_from, shape=[2048, 2048] | 4 | 8192 | 426.6 | 18.5 | 188.7% | NOISY |
| eager_leaf_owned_f64_constant_from_2048x2048_copy_control_t4 | — | #2771 #2860 | copy-control | rust-loop | f64 | op=constant_from, shape=[2048, 2048] | 4 | 1 | 9956706.0 | 67412.0 | 0.9% | ok |
| eager_leaf_owned_f64_variable_from_2048x2048_t4 | — | #2771 #2860 | eager-leaf-import | tenferro-rs | f64 | op=variable_from, shape=[2048, 2048] | 4 | 16 | 1227.2 | 183.1 | 11.2% | NOISY |
| eager_leaf_owned_f64_variable_from_2048x2048_pytorch_t4 | — | #2771 #2860 | pytorch-zero-copy | pytorch-cpu | f64 | op=variable_from, shape=[2048, 2048] | 4 | 8192 | 431.9 | 11.0 | 185.9% | NOISY |
| eager_leaf_owned_f64_variable_from_2048x2048_copy_control_t4 | — | #2771 #2860 | copy-control | rust-loop | f64 | op=variable_from, shape=[2048, 2048] | 4 | 1 | 9894087.0 | 82042.0 | 0.6% | ok |
| softmax_f64_pool_pool4_1024x4096 | — | #2273 #2274 #2276 | pool4 | tenferro-rs | f64 | rows=1024, cols=4096, axis=0 | 4 | 1 | 4371172.0 | 13184.0 | 0.3% | ok |
| softmax_f64_pool_pytorch_t4_1024x4096 | — | #2273 #2274 #2276 | pytorch | pytorch-cpu | f64 | rows=1024, cols=4096, axis=0 | 4 | 1 | 6146981.0 | 78574.5 | 2.8% | ok |
| gemm_f32_mm256_t4 | — | #2764 #2979 #2964 #2922 | dot-general-into | tenferro-rs | f32 | n=256 | 4 | 32 | 88749.7 | 493.1 | 0.6% | ok |
| gemm_f32_mm256_t4_pytorch | — | #2764 #2979 #2964 #2922 | pytorch | pytorch-cpu | f32 | n=256 | 4 | 32 | 90850.2 | 225.8 | 0.2% | ok |
| gemm_c32_mm256_t4 | — | #2764 #2979 #2964 #2922 | dot-general-into | tenferro-rs | c32 | n=256 | 4 | 8 | 350872.6 | 1158.8 | 2.4% | ok |
| gemm_c32_mm256_t4_pytorch | — | #2764 #2979 #2964 #2922 | pytorch | pytorch-cpu | c32 | n=256 | 4 | 8 | 333033.4 | 1472.6 | 7.9% | ok |

### Latency and per-call overhead

These rows measure dispatch/operation latency; they do not measure compute throughput.

| Case ID | Layout class | Issues | Arm | Backend | Dtype | Workload | Threads | Ops/batch | Median ns/op | IQR ns | CoV | Status |
|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|---|
| two_operand_einsum_f64_2x2_string | — | #2325 #2324 | string | tenferro-rs | f64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 1024 | 1936.0 | 14.8 | 1.5% | ok |
| two_operand_einsum_f64_2x2_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | f64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 2048 | 1299.5 | 29.5 | 2.7% | ok |
| two_operand_einsum_f64_2x2_prepared | — | #2325 #2324 | prepared | tenferro-rs | f64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 2048 | 1099.5 | 14.3 | 2.3% | ok |
| two_operand_einsum_f64_2x2_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | f64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 2048 | 885.8 | 3.9 | 2.9% | ok |
| two_operand_einsum_f64_2x2_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | f64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 256 | 8570.9 | 141.0 | 1.1% | ok |
| two_operand_einsum_f64_16x16_string | — | #2325 #2324 | string | tenferro-rs | f64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 1024 | 2269.3 | 46.0 | 2.6% | ok |
| two_operand_einsum_f64_16x16_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | f64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 1024 | 1558.7 | 28.3 | 2.8% | ok |
| two_operand_einsum_f64_16x16_prepared | — | #2325 #2324 | prepared | tenferro-rs | f64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 2048 | 1317.5 | 13.5 | 4.7% | ok |
| two_operand_einsum_f64_16x16_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | f64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 2048 | 1157.2 | 52.9 | 5.0% | ok |
| two_operand_einsum_f64_16x16_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | f64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 256 | 9062.1 | 248.3 | 3.9% | ok |
| two_operand_einsum_c64_2x2_string | — | #2325 #2324 | string | tenferro-rs | c64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 1024 | 1981.0 | 44.0 | 2.1% | ok |
| two_operand_einsum_c64_2x2_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | c64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 2048 | 1347.9 | 15.8 | 2.0% | ok |
| two_operand_einsum_c64_2x2_prepared | — | #2325 #2324 | prepared | tenferro-rs | c64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 2048 | 1078.1 | 11.5 | 2.2% | ok |
| two_operand_einsum_c64_2x2_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | c64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 2048 | 941.6 | 12.0 | 2.7% | ok |
| two_operand_einsum_c64_2x2_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | c64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 256 | 8582.6 | 84.5 | 1.0% | ok |
| two_operand_einsum_c64_16x16_string | — | #2325 #2324 | string | tenferro-rs | c64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 1024 | 2618.4 | 18.3 | 2.3% | ok |
| two_operand_einsum_c64_16x16_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | c64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 1024 | 1992.9 | 15.4 | 1.6% | ok |
| two_operand_einsum_c64_16x16_prepared | — | #2325 #2324 | prepared | tenferro-rs | c64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 1024 | 1696.3 | 17.0 | 4.5% | ok |
| two_operand_einsum_c64_16x16_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | c64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 1024 | 1537.6 | 15.2 | 2.3% | ok |
| two_operand_einsum_c64_16x16_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | c64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 256 | 9651.5 | 111.1 | 0.9% | ok |
| two_operand_einsum_f64_abc_cef_abef_string | — | #2325 #2324 | string | tenferro-rs | f64 | m=8, k=2, n=16, format=abc,cef->abef | 1 | 1024 | 2404.4 | 26.3 | 1.5% | ok |
| two_operand_einsum_f64_abc_cef_abef_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | f64 | m=8, k=2, n=16, format=abc,cef->abef | 1 | 2048 | 1522.3 | 12.7 | 2.1% | ok |
| two_operand_einsum_f64_abc_cef_abef_prepared | — | #2325 #2324 | prepared | tenferro-rs | f64 | m=8, k=2, n=16, format=abc,cef->abef | 1 | 2048 | 1312.7 | 17.6 | 3.3% | ok |
| two_operand_einsum_f64_abc_cef_abef_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | f64 | m=8, k=2, n=16, format=abc,cef->abef | 1 | 2048 | 1083.4 | 8.1 | 3.9% | ok |
| two_operand_einsum_f64_abc_cef_abef_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | f64 | m=8, k=2, n=16, format=abc,cef->abef | 1 | 256 | 10548.4 | 139.9 | 0.9% | ok |
| thin_c64_gemm_1x141_141x282_t1 | — | #2524 #2416 #1099 | dot-general | tenferro-rs | c64 | m=1, k=141, n=282 | 1 | 256 | 11616.3 | 35.8 | 0.5% | ok |
| thin_c64_gemm_1x141_141x282_t1_faer-direct | — | #2524 #2416 #1099 | faer-direct | faer-direct | c64 | m=1, k=141, n=282 | 1 | 256 | 11402.6 | 70.7 | 0.6% | ok |
| thin_c64_gemm_1x141_141x282_t1_pytorch | — | #2524 #2416 #1099 | pytorch | pytorch-cpu | c64 | m=1, k=141, n=282 | 1 | 256 | 10848.7 | 118.3 | 1.1% | ok |
| thin_c64_gemm_2x141_141x282_t1 | — | #2524 #2416 #1099 | dot-general | tenferro-rs | c64 | m=2, k=141, n=282 | 1 | 128 | 24391.2 | 66.0 | 0.5% | ok |
| thin_c64_gemm_2x141_141x282_t1_faer-direct | — | #2524 #2416 #1099 | faer-direct | faer-direct | c64 | m=2, k=141, n=282 | 1 | 128 | 25426.5 | 130.4 | 0.5% | ok |
| thin_c64_gemm_2x141_141x282_t1_pytorch | — | #2524 #2416 #1099 | pytorch | pytorch-cpu | c64 | m=2, k=141, n=282 | 1 | 128 | 18190.9 | 81.4 | 0.8% | ok |
| thin_c64_gemm_8x141_141x282_t1 | — | #2524 #2416 #1099 | dot-general | tenferro-rs | c64 | m=8, k=141, n=282 | 1 | 64 | 29368.1 | 281.4 | 0.6% | ok |
| thin_c64_gemm_8x141_141x282_t1_faer-direct | — | #2524 #2416 #1099 | faer-direct | faer-direct | c64 | m=8, k=141, n=282 | 1 | 64 | 38343.7 | 428.7 | 1.2% | ok |
| thin_c64_gemm_8x141_141x282_t1_pytorch | — | #2524 #2416 #1099 | pytorch | pytorch-cpu | c64 | m=8, k=141, n=282 | 1 | 64 | 39293.4 | 273.2 | 0.5% | ok |
| decode_proj_f32_eager-shared_in1024_out1024_len8 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=1024, len=8 | 1 | 8 | 337661.5 | 1223.6 | 0.3% | ok |
| decode_proj_f32_faer-direct_in1024_out1024_len8 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=1024, len=8 | 1 | 8 | 327972.6 | 1878.5 | 0.4% | ok |
| decode_proj_f32_host-sgemm_in1024_out1024_len8 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=1024, len=8 | 1 | 8 | 494654.5 | 2421.1 | 0.6% | ok |
| decode_proj_f32_pytorch_in1024_out1024_len8 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=1024, len=8 | 1 | 8 | 395962.5 | 774.9 | 0.9% | ok |
| decode_proj_f32_eager-shared_in1024_out1024_len64 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=1024, len=64 | 1 | 4 | 702052.0 | 3965.1 | 0.6% | ok |
| decode_proj_f32_faer-direct_in1024_out1024_len64 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=1024, len=64 | 1 | 4 | 678792.2 | 11193.5 | 0.9% | ok |
| decode_proj_f32_host-sgemm_in1024_out1024_len64 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=1024, len=64 | 1 | 2 | 999320.5 | 8893.5 | 0.7% | ok |
| decode_proj_f32_pytorch_in1024_out1024_len64 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=1024, len=64 | 1 | 4 | 889299.5 | 5597.4 | 0.3% | ok |
| decode_proj_f32_eager-shared_in1024_out1024_len512 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=1024, len=512 | 1 | 1 | 5178313.0 | 25277.0 | 0.3% | ok |
| decode_proj_f32_faer-direct_in1024_out1024_len512 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=1024, len=512 | 1 | 1 | 5155370.0 | 36177.0 | 0.4% | ok |
| decode_proj_f32_host-sgemm_in1024_out1024_len512 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=1024, len=512 | 1 | 1 | 6102050.0 | 56295.5 | 0.5% | ok |
| decode_proj_f32_pytorch_in1024_out1024_len512 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=1024, len=512 | 1 | 1 | 5235969.0 | 26157.5 | 1.1% | ok |
| decode_proj_f32_eager-shared_in1024_out4096_len8 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=4096, len=8 | 1 | 2 | 1388513.5 | 3260.2 | 0.2% | ok |
| decode_proj_f32_faer-direct_in1024_out4096_len8 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=4096, len=8 | 1 | 2 | 1348987.0 | 3732.0 | 0.5% | ok |
| decode_proj_f32_host-sgemm_in1024_out4096_len8 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=4096, len=8 | 1 | 2 | 1971643.5 | 3843.0 | 0.2% | ok |
| decode_proj_f32_pytorch_in1024_out4096_len8 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=4096, len=8 | 1 | 2 | 1575131.5 | 2755.2 | 0.1% | ok |
| decode_proj_f32_eager-shared_in1024_out4096_len64 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=4096, len=64 | 1 | 1 | 2722858.0 | 5666.5 | 0.5% | ok |
| decode_proj_f32_faer-direct_in1024_out4096_len64 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=4096, len=64 | 1 | 1 | 2704319.0 | 7251.5 | 0.6% | ok |
| decode_proj_f32_host-sgemm_in1024_out4096_len64 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=4096, len=64 | 1 | 1 | 4035300.0 | 41754.5 | 1.0% | ok |
| decode_proj_f32_pytorch_in1024_out4096_len64 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=4096, len=64 | 1 | 1 | 3483632.0 | 12444.0 | 0.2% | ok |
| decode_proj_f32_eager-shared_in1024_out4096_len512 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=4096, len=512 | 1 | 1 | 22518676.0 | 71580.5 | 0.5% | ok |
| decode_proj_f32_faer-direct_in1024_out4096_len512 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=4096, len=512 | 1 | 1 | 20082943.0 | 52048.0 | 0.5% | ok |
| decode_proj_f32_host-sgemm_in1024_out4096_len512 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=4096, len=512 | 1 | 1 | 24645193.0 | 55731.5 | 0.3% | ok |
| decode_proj_f32_pytorch_in1024_out4096_len512 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=4096, len=512 | 1 | 1 | 20447676.0 | 25515.5 | 0.2% | ok |
| decode_proj_view_operand_f32_prepared_in1024_out1024_len8_t1 | — | #2216 | prepared-view | tenferro-rs | f32 | in=1024, out=1024, len=8 | 1 | 4 | 541310.8 | 1501.1 | 1.3% | ok |
| decode_proj_contiguous_operand_f32_prepared_in1024_out1024_len8_t1 | — | #2216 | prepared-contiguous | tenferro-rs | f32 | in=1024, out=1024, len=8 | 1 | 8 | 334273.0 | 3111.2 | 0.7% | ok |
| decode_proj_view_operand_f32_pytorch_in1024_out1024_len8_t1 | — | #2216 | pytorch | pytorch-cpu | f32 | in=1024, out=1024, len=8 | 1 | 8 | 387894.0 | 1918.9 | 0.8% | ok |
| gemm_c64_mm256_t1 | — | #1900 | dot-general-shared | tenferro-rs | c64 | n=256 | 1 | 2 | 1490052.5 | 10731.8 | 0.6% | ok |
| gemm_f64_mm256_t1 | — | #1900 | dot-general-shared | tenferro-rs | f64 | n=256 | 1 | 8 | 340871.5 | 1986.7 | 1.3% | ok |
| conj_dot_f64_dot-general-rank1_len100 | — | #1615 | dot-general-rank1 | tenferro-rs | f64 | len=100 | 1 | 2048 | 934.5 | 16.4 | 2.3% | ok |
| conj_dot_f64_portable-loop_len100 | — | #1615 | portable-loop | rust-loop | f64 | len=100 | 1 | 65536 | 37.9 | 0.4 | 1.2% | ok |
| conj_dot_f64_pytorch-vdot_len100 | — | #1615 | pytorch-vdot | pytorch-cpu | f64 | len=100 | 1 | 4096 | 867.3 | 25.2 | 182.1% | NOISY |
| conj_dot_f64_dot-general-rank1_len10000 | — | #1615 | dot-general-rank1 | tenferro-rs | f64 | len=10000 | 1 | 1024 | 2952.2 | 10.4 | 0.7% | ok |
| conj_dot_f64_portable-loop_len10000 | — | #1615 | portable-loop | rust-loop | f64 | len=10000 | 1 | 512 | 5581.4 | 13.5 | 0.2% | ok |
| conj_dot_f64_pytorch-vdot_len10000 | — | #1615 | pytorch-vdot | pytorch-cpu | f64 | len=10000 | 1 | 2048 | 1874.9 | 13.2 | 1.6% | ok |
| conj_dot_f64_dot-general-rank1_len1000000 | — | #1615 | dot-general-rank1 | tenferro-rs | f64 | len=1000000 | 1 | 8 | 489418.2 | 605.1 | 0.2% | ok |
| conj_dot_f64_portable-loop_len1000000 | — | #1615 | portable-loop | rust-loop | f64 | len=1000000 | 1 | 4 | 562978.5 | 3223.2 | 0.3% | ok |
| conj_dot_f64_pytorch-vdot_len1000000 | — | #1615 | pytorch-vdot | pytorch-cpu | f64 | len=1000000 | 1 | 8 | 498017.1 | 2613.1 | 0.5% | ok |
| conj_dot_c64_dot-general-rank1_len100 | — | #1615 | dot-general-rank1 | tenferro-rs | c64 | len=100 | 1 | 2048 | 1062.7 | 4.7 | 2.0% | ok |
| conj_dot_c64_portable-loop_len100 | — | #1615 | portable-loop | rust-loop | c64 | len=100 | 1 | 32768 | 94.4 | 0.5 | 1.2% | ok |
| conj_dot_c64_pytorch-vdot_len100 | — | #1615 | pytorch-vdot | pytorch-cpu | c64 | len=100 | 1 | 4096 | 753.9 | 19.4 | 1.8% | ok |
| conj_dot_c64_dot-general-rank1_len10000 | — | #1615 | dot-general-rank1 | tenferro-rs | c64 | len=10000 | 1 | 256 | 12302.4 | 35.5 | 0.2% | ok |
| conj_dot_c64_portable-loop_len10000 | — | #1615 | portable-loop | rust-loop | c64 | len=10000 | 1 | 256 | 9435.0 | 127.9 | 0.7% | ok |
| conj_dot_c64_pytorch-vdot_len10000 | — | #1615 | pytorch-vdot | pytorch-cpu | c64 | len=10000 | 1 | 1024 | 2753.7 | 17.1 | 0.5% | ok |
| conj_dot_c64_dot-general-rank1_len1000000 | — | #1615 | dot-general-rank1 | tenferro-rs | c64 | len=1000000 | 1 | 2 | 1163222.5 | 10946.8 | 0.5% | ok |
| conj_dot_c64_portable-loop_len1000000 | — | #1615 | portable-loop | rust-loop | c64 | len=1000000 | 1 | 2 | 1083547.0 | 2425.5 | 0.4% | ok |
| conj_dot_c64_pytorch-vdot_len1000000 | — | #1615 | pytorch-vdot | pytorch-cpu | c64 | len=1000000 | 1 | 4 | 993084.2 | 1979.1 | 0.4% | ok |
| small_solve_f64_solve-loop_k16_b64 | — | #2007 #1878 | solve-loop | tenferro-rs | f64 | k=16, batch=64 | 1 | 8 | 208565.2 | 6524.8 | 3.9% | ok |
| small_solve_f64_triangular-solve-loop_k16_b64 | — | #2007 #1878 | triangular-solve-loop | tenferro-rs | f64 | k=16, batch=64 | 1 | 16 | 110751.5 | 1379.4 | 1.0% | ok |
| small_solve_f64_solve-batched_k16_b64 | — | #2007 #1878 | solve-batched | tenferro-rs | f64 | k=16, batch=64 | 1 | 16 | 123747.4 | 1635.1 | 1.0% | ok |
| small_solve_f64_pytorch-solve-batched_k16_b64 | — | #2007 #1878 | pytorch-solve-batched | pytorch-cpu | f64 | k=16, batch=64 | 1 | 16 | 143802.1 | 1341.7 | 1.7% | ok |
| small_solve_f64_pytorch-solve-triangular-batched_k16_b64 | — | #2007 #1878 | pytorch-solve-triangular-batched | pytorch-cpu | f64 | k=16, batch=64 | 1 | 64 | 31429.2 | 514.8 | 3.7% | ok |
| small_solve_f64_solve-loop_k64_b64 | — | #2007 #1878 | solve-loop | tenferro-rs | f64 | k=64, batch=64 | 1 | 2 | 1986110.5 | 47876.5 | 8.9% | ok |
| small_solve_f64_triangular-solve-loop_k64_b64 | — | #2007 #1878 | triangular-solve-loop | tenferro-rs | f64 | k=64, batch=64 | 1 | 2 | 1079678.5 | 30770.2 | 1.7% | ok |
| small_solve_f64_solve-batched_k64_b64 | — | #2007 #1878 | solve-batched | tenferro-rs | f64 | k=64, batch=64 | 1 | 2 | 1868288.0 | 7843.8 | 0.3% | ok |
| small_solve_f64_pytorch-solve-batched_k64_b64 | — | #2007 #1878 | pytorch-solve-batched | pytorch-cpu | f64 | k=64, batch=64 | 1 | 1 | 2082569.0 | 22339.5 | 1.1% | ok |
| small_solve_f64_pytorch-solve-triangular-batched_k64_b64 | — | #2007 #1878 | pytorch-solve-triangular-batched | pytorch-cpu | f64 | k=64, batch=64 | 1 | 4 | 531802.2 | 3895.8 | 1.6% | ok |
| tanh_chain_f32_compiled-prepared_k10_1024x64 | — | #1990 | compiled-prepared | tenferro-rs | f32 | rows=1024, cols=64, chain=10 | 1 | 2 | 1020085.0 | 15571.0 | 0.8% | ok |
| tanh_chain_f32_eager-shared_k10_1024x64 | — | #1990 | eager-shared | tenferro-rs | f32 | rows=1024, cols=64, chain=10 | 1 | 2 | 1010603.0 | 4560.8 | 1.0% | ok |
| tanh_chain_f32_compiled-prepared_k100_1024x64 | — | #1990 | compiled-prepared | tenferro-rs | f32 | rows=1024, cols=64, chain=100 | 1 | 1 | 10117531.0 | 34715.0 | 0.8% | ok |
| tanh_chain_f32_eager-shared_k100_1024x64 | — | #1990 | eager-shared | tenferro-rs | f32 | rows=1024, cols=64, chain=100 | 1 | 1 | 10103218.0 | 26155.0 | 4.9% | ok |
| tanh_chain_f32_compiled-prepared_k200_1024x64 | — | #1990 | compiled-prepared | tenferro-rs | f32 | rows=1024, cols=64, chain=200 | 1 | 1 | 20237662.0 | 22311.0 | 0.1% | ok |
| tanh_chain_f32_eager-shared_k200_1024x64 | — | #1990 | eager-shared | tenferro-rs | f32 | rows=1024, cols=64, chain=200 | 1 | 1 | 20230515.0 | 28986.0 | 0.6% | ok |
| layer_norm_f32_eager-composed_d1024_len8_b1 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=layer_norm, d=1024, len=8, batch=1 | 1 | 64 | 24618.2 | 1029.9 | 11.7% | NOISY |
| layer_norm_f32_pytorch-fused_d1024_len8_b1 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=layer_norm, d=1024, len=8, batch=1 | 1 | 512 | 4969.9 | 71.8 | 6.9% | ok |
| layer_norm_f32_eager-single-call_d1024_len8_b1 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=layer_norm, d=1024, len=8, batch=1 | 1 | 64 | 26899.8 | 337.0 | 1.4% | ok |
| layer_norm_f32_eager-composed_d1024_len8_b8 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=layer_norm, d=1024, len=8, batch=8 | 1 | 32 | 63977.5 | 3088.8 | 7.5% | ok |
| layer_norm_f32_pytorch-fused_d1024_len8_b8 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=layer_norm, d=1024, len=8, batch=8 | 1 | 128 | 20111.0 | 821.5 | 9.2% | ok |
| layer_norm_f32_eager-single-call_d1024_len8_b8 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=layer_norm, d=1024, len=8, batch=8 | 1 | 32 | 62620.0 | 2209.2 | 3.1% | ok |
| layer_norm_f32_eager-composed_d1024_len64_b1 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=layer_norm, d=1024, len=64, batch=1 | 1 | 32 | 62024.1 | 936.7 | 6.2% | ok |
| layer_norm_f32_pytorch-fused_d1024_len64_b1 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=layer_norm, d=1024, len=64, batch=1 | 1 | 128 | 20052.0 | 177.4 | 4.6% | ok |
| layer_norm_f32_eager-single-call_d1024_len64_b1 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=layer_norm, d=1024, len=64, batch=1 | 1 | 32 | 62131.1 | 2245.8 | 5.6% | ok |
| layer_norm_f32_eager-composed_d1024_len64_b8 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=layer_norm, d=1024, len=64, batch=8 | 1 | 2 | 710152.5 | 9123.2 | 3.0% | ok |
| layer_norm_f32_pytorch-fused_d1024_len64_b8 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=layer_norm, d=1024, len=64, batch=8 | 1 | 16 | 163398.4 | 1755.0 | 5.2% | ok |
| layer_norm_f32_eager-single-call_d1024_len64_b8 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=layer_norm, d=1024, len=64, batch=8 | 1 | 2 | 706633.0 | 8201.8 | 0.7% | ok |
| rms_norm_f32_eager-composed_d1024_len8_b1 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=rms_norm, d=1024, len=8, batch=1 | 1 | 128 | 12851.3 | 129.3 | 1.4% | ok |
| rms_norm_f32_pytorch-fused_d1024_len8_b1 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=rms_norm, d=1024, len=8, batch=1 | 1 | 256 | 12468.3 | 106.3 | 2.6% | ok |
| rms_norm_f32_eager-single-call_d1024_len8_b1 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=rms_norm, d=1024, len=8, batch=1 | 1 | 128 | 15724.9 | 194.2 | 0.9% | ok |
| rms_norm_f32_eager-composed_d1024_len8_b8 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=rms_norm, d=1024, len=8, batch=8 | 1 | 32 | 30816.4 | 1912.7 | 12.5% | NOISY |
| rms_norm_f32_pytorch-fused_d1024_len8_b8 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=rms_norm, d=1024, len=8, batch=8 | 1 | 64 | 32636.7 | 808.0 | 4.5% | ok |
| rms_norm_f32_eager-single-call_d1024_len8_b8 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=rms_norm, d=1024, len=8, batch=8 | 1 | 32 | 34588.5 | 3412.0 | 12.2% | NOISY |
| rms_norm_f32_eager-composed_d1024_len64_b1 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=rms_norm, d=1024, len=64, batch=1 | 1 | 32 | 30812.4 | 1343.9 | 10.4% | NOISY |
| rms_norm_f32_pytorch-fused_d1024_len64_b1 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=rms_norm, d=1024, len=64, batch=1 | 1 | 64 | 32467.3 | 244.3 | 3.6% | ok |
| rms_norm_f32_eager-single-call_d1024_len64_b1 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=rms_norm, d=1024, len=64, batch=1 | 1 | 32 | 34374.5 | 964.9 | 10.3% | NOISY |
| rms_norm_f32_eager-composed_d1024_len64_b8 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=rms_norm, d=1024, len=64, batch=8 | 1 | 4 | 352121.0 | 3510.0 | 5.4% | ok |
| rms_norm_f32_pytorch-fused_d1024_len64_b8 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=rms_norm, d=1024, len=64, batch=8 | 1 | 4 | 486144.0 | 7620.1 | 1.6% | ok |
| rms_norm_f32_eager-single-call_d1024_len64_b8 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=rms_norm, d=1024, len=64, batch=8 | 1 | 4 | 366007.5 | 7789.1 | 3.5% | ok |
| small_contraction_abcd-dbef-acef_f64_shared-session-default-pool_d4 | — | #1885 #1897 #1901 | shared-session-default-pool | tenferro-rs | f64 | extent=4 | 1 | 1024 | 2776.0 | 53.3 | 1.6% | ok |
| activation_erf_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=erf, rows=1024, cols=64 | 1 | 16 | 159598.0 | 1241.8 | 0.8% | ok |
| activation_erf_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=erf, rows=1024, cols=64 | 1 | 16 | 153798.7 | 2899.1 | 1.4% | ok |
| activation_erf_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=erf, rows=1024, cols=64 | 1 | 32 | 77559.8 | 1309.7 | 5.5% | ok |
| activation_sigmoid_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=sigmoid, rows=1024, cols=64 | 1 | 32 | 25652.7 | 298.8 | 2.9% | ok |
| activation_sigmoid_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=sigmoid, rows=1024, cols=64 | 1 | 64 | 25148.0 | 158.0 | 1.2% | ok |
| activation_sigmoid_f32_eager-composed_1024x64 | — | #1975 #2069 #2032 | eager-composed | tenferro-rs | f32 | op=sigmoid, rows=1024, cols=64 | 1 | 32 | 51141.1 | 1839.0 | 5.9% | ok |
| activation_sigmoid_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=sigmoid, rows=1024, cols=64 | 1 | 32 | 68396.4 | 1259.4 | 6.5% | ok |
| activation_silu_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=silu, rows=1024, cols=64 | 1 | 32 | 26717.7 | 368.2 | 1.5% | ok |
| activation_silu_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=silu, rows=1024, cols=64 | 1 | 32 | 26819.8 | 417.4 | 2.2% | ok |
| activation_silu_f32_eager-composed_1024x64 | — | #1975 #2069 #2032 | eager-composed | tenferro-rs | f32 | op=silu, rows=1024, cols=64 | 1 | 32 | 61533.8 | 566.7 | 3.5% | ok |
| activation_silu_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=silu, rows=1024, cols=64 | 1 | 32 | 70629.4 | 1312.1 | 6.3% | ok |
| activation_softplus_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=softplus, rows=1024, cols=64 | 1 | 16 | 80542.4 | 1485.7 | 1.4% | ok |
| activation_softplus_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=softplus, rows=1024, cols=64 | 1 | 16 | 80593.6 | 1489.4 | 1.5% | ok |
| activation_softplus_f32_eager-composed_1024x64 | — | #1975 #2069 #2032 | eager-composed | tenferro-rs | f32 | op=softplus, rows=1024, cols=64 | 1 | 16 | 112623.6 | 6971.2 | 3.8% | ok |
| activation_softplus_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=softplus, rows=1024, cols=64 | 1 | 16 | 124891.3 | 2021.5 | 2.6% | ok |
| activation_gelu_f32_eager-single-call_1024x64 | — | #1975 #2030 #2069 #2228 | eager-single-call | tenferro-rs | f32 | op=gelu, rows=1024, cols=64 | 1 | 32 | 33675.3 | 510.9 | 1.1% | ok |
| activation_gelu_f32_session-single-call_1024x64 | — | #1975 #2030 #2069 #2228 | session-single-call | tenferro-rs | f32 | op=gelu, rows=1024, cols=64 | 1 | 32 | 33067.2 | 203.2 | 1.1% | ok |
| activation_gelu_f32_pytorch_1024x64 | — | #1975 #2030 #2069 #2228 | pytorch | pytorch-cpu | f32 | op=gelu, rows=1024, cols=64 | 1 | 128 | 22406.0 | 130.2 | 4.1% | ok |
| activation_gelu_tanh_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=gelu_tanh, rows=1024, cols=64 | 1 | 16 | 111320.8 | 2099.2 | 1.5% | ok |
| activation_gelu_tanh_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=gelu_tanh, rows=1024, cols=64 | 1 | 16 | 109773.2 | 1207.1 | 0.8% | ok |
| activation_gelu_tanh_f32_eager-composed_1024x64 | — | #1975 #2069 #2032 | eager-composed | tenferro-rs | f32 | op=gelu_tanh, rows=1024, cols=64 | 1 | 8 | 222917.0 | 3041.1 | 3.3% | ok |
| activation_gelu_tanh_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=gelu_tanh, rows=1024, cols=64 | 1 | 16 | 142633.7 | 3937.1 | 2.5% | ok |
| softmax_f32_eager-single-call_len64_b8 | — | #1976 #2031 #2231 | eager-single-call | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 1 | 64 | 20690.6 | 244.8 | 1.1% | ok |
| softmax_f32_session-single-call_len64_b8 | — | #1976 #2031 #2231 | session-single-call | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 1 | 64 | 21602.0 | 225.2 | 0.7% | ok |
| softmax_f32_eager-composed_len64_b8 | — | #1976 #2031 #2231 | eager-composed | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 1 | 32 | 91790.9 | 253.5 | 0.3% | ok |
| softmax_f32_pytorch_len64_b8 | — | #1976 #2031 #2231 | pytorch | pytorch-cpu | f32 | op=softmax, len=64, batch=8, axis=0 | 1 | 128 | 22327.4 | 532.3 | 1.3% | ok |
| softmax_f32_eager-single-call_len512_b8 | — | #1976 #2231 | eager-single-call | tenferro-rs | f32 | op=softmax, len=512, batch=8, axis=0 | 1 | 2 | 1262305.0 | 31466.5 | 2.2% | ok |
| softmax_f32_session-single-call_len512_b8 | — | #1976 #2231 | session-single-call | tenferro-rs | f32 | op=softmax, len=512, batch=8, axis=0 | 1 | 2 | 1317129.5 | 5193.2 | 1.5% | ok |
| softmax_f32_eager-composed_len512_b8 | — | #1976 #2231 | eager-composed | tenferro-rs | f32 | op=softmax, len=512, batch=8, axis=0 | 1 | 1 | 2745492.0 | 64176.0 | 1.3% | ok |
| softmax_f32_pytorch_len512_b8 | — | #1976 #2231 | pytorch | pytorch-cpu | f32 | op=softmax, len=512, batch=8, axis=0 | 1 | 2 | 1012924.0 | 4093.0 | 0.3% | ok |
| log_softmax_f32_eager-single-call_len64_b8 | — | #1976 | eager-single-call | tenferro-rs | f32 | op=log_softmax, len=64, batch=8, axis=0 | 1 | 32 | 90815.2 | 1223.0 | 1.8% | ok |
| log_softmax_f32_session-single-call_len64_b8 | — | #1976 | session-single-call | tenferro-rs | f32 | op=log_softmax, len=64, batch=8, axis=0 | 1 | 32 | 86040.4 | 1230.5 | 1.5% | ok |
| log_softmax_f32_eager-composed_len64_b8 | — | #1976 | eager-composed | tenferro-rs | f32 | op=log_softmax, len=64, batch=8, axis=0 | 1 | 32 | 81301.1 | 851.9 | 1.2% | ok |
| log_softmax_f32_pytorch_len64_b8 | — | #1976 | pytorch | pytorch-cpu | f32 | op=log_softmax, len=64, batch=8, axis=0 | 1 | 128 | 19831.5 | 226.7 | 7.0% | ok |
| log_softmax_f32_eager-single-call_len512_b8 | — | #1976 | eager-single-call | tenferro-rs | f32 | op=log_softmax, len=512, batch=8, axis=0 | 1 | 1 | 2739716.0 | 21521.5 | 0.6% | ok |
| log_softmax_f32_session-single-call_len512_b8 | — | #1976 | session-single-call | tenferro-rs | f32 | op=log_softmax, len=512, batch=8, axis=0 | 1 | 1 | 2747709.0 | 74608.0 | 1.7% | ok |
| log_softmax_f32_eager-composed_len512_b8 | — | #1976 | eager-composed | tenferro-rs | f32 | op=log_softmax, len=512, batch=8, axis=0 | 1 | 1 | 2681640.0 | 52642.0 | 1.4% | ok |
| log_softmax_f32_pytorch_len512_b8 | — | #1976 | pytorch | pytorch-cpu | f32 | op=log_softmax, len=512, batch=8, axis=0 | 1 | 2 | 1160414.5 | 12629.5 | 1.3% | ok |
| masked_softmax_f32_eager-single-call_len64_b8 | — | #1976 | eager-single-call | tenferro-rs | f32 | op=masked_softmax, len=64, batch=8, axis=0 | 1 | 16 | 109348.4 | 913.1 | 1.1% | ok |
| masked_softmax_f32_session-single-call_len64_b8 | — | #1976 | session-single-call | tenferro-rs | f32 | op=masked_softmax, len=64, batch=8, axis=0 | 1 | 16 | 105949.4 | 2589.8 | 1.6% | ok |
| masked_softmax_f32_eager-composed_len64_b8 | — | #1976 | eager-composed | tenferro-rs | f32 | op=masked_softmax, len=64, batch=8, axis=0 | 1 | 32 | 96322.8 | 549.0 | 1.0% | ok |
| masked_softmax_f32_pytorch_len64_b8 | — | #1976 | pytorch | pytorch-cpu | f32 | op=masked_softmax, len=64, batch=8, axis=0 | 1 | 64 | 52694.0 | 1206.0 | 1.4% | ok |
| masked_softmax_f32_eager-single-call_len512_b8 | — | #1976 | eager-single-call | tenferro-rs | f32 | op=masked_softmax, len=512, batch=8, axis=0 | 1 | 1 | 3447477.0 | 63737.5 | 1.4% | ok |
| masked_softmax_f32_session-single-call_len512_b8 | — | #1976 | session-single-call | tenferro-rs | f32 | op=masked_softmax, len=512, batch=8, axis=0 | 1 | 1 | 3547053.0 | 20639.0 | 0.5% | ok |
| masked_softmax_f32_eager-composed_len512_b8 | — | #1976 | eager-composed | tenferro-rs | f32 | op=masked_softmax, len=512, batch=8, axis=0 | 1 | 1 | 3718829.0 | 40399.5 | 0.8% | ok |
| masked_softmax_f32_pytorch_len512_b8 | — | #1976 | pytorch | pytorch-cpu | f32 | op=masked_softmax, len=512, batch=8, axis=0 | 1 | 1 | 3009882.0 | 16714.0 | 0.5% | ok |
| softmax_f32_eager-single-call_len64_b8_t1 | — | #2233 #2235 | eager-single-call | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 1 | 64 | 21869.3 | 246.8 | 2.5% | ok |
| softmax_f32_eager-composed_len64_b8_t1 | — | #2233 #2235 | eager-composed | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 1 | 32 | 92800.8 | 777.6 | 0.8% | ok |
| softmax_f32_pytorch_len64_b8_t1 | — | #2233 #2235 | pytorch | pytorch-cpu | f32 | op=softmax, len=64, batch=8, axis=0 | 1 | 128 | 21902.3 | 176.4 | 0.7% | ok |
| reduce_mean_f32_eager-single-call_1024x64_axis0 | — | #1976 | eager-single-call | tenferro-rs | f32 | rows=1024, cols=64, axis=0 | 1 | 512 | 7377.0 | 91.6 | 0.8% | ok |
| reduce_mean_f32_session-single-call_1024x64_axis0 | — | #1976 | session-single-call | tenferro-rs | f32 | rows=1024, cols=64, axis=0 | 1 | 512 | 4892.9 | 19.2 | 0.7% | ok |
| reduce_mean_f32_eager-composed_1024x64_axis0 | — | #1976 | eager-composed | tenferro-rs | f32 | rows=1024, cols=64, axis=0 | 1 | 512 | 7229.7 | 70.2 | 1.1% | ok |
| reduce_mean_f32_pytorch_1024x64_axis0 | — | #1976 | pytorch | pytorch-cpu | f32 | rows=1024, cols=64, axis=0 | 1 | 512 | 5420.0 | 44.1 | 1.2% | ok |
| take_along_axis_rows_f64_eager-single-call_n64_b256 | — | #2008 | eager-single-call | tenferro-rs | f64 | n=64, batch=256, axis=0 | 1 | 1 | 6040776.0 | 82966.5 | 1.1% | ok |
| take_along_axis_rows_f64_session-single-call_n64_b256 | — | #2008 | session-single-call | tenferro-rs | f64 | n=64, batch=256, axis=0 | 1 | 1 | 6022936.0 | 59501.0 | 0.7% | ok |
| take_along_axis_rows_f64_eager-gather-prebuilt_n64_b256 | — | #2008 | eager-gather-prebuilt | tenferro-rs | f64 | n=64, batch=256, axis=0 | 1 | 1 | 5893367.0 | 63404.0 | 1.2% | ok |
| take_along_axis_rows_f64_pytorch_n64_b256 | — | #2008 | pytorch | pytorch-cpu | f64 | n=64, batch=256, axis=0 | 1 | 1 | 4079525.0 | 8277.5 | 0.2% | ok |
| lstsq_f64_eager-shared_m768_n384_rhs16 | — | #2027 | eager-shared | tenferro-rs | f64 | operation=lstsq | 1 | 1 | 9037450.0 | 128315.5 | 1.0% | ok |
| lstsq_f64_pytorch_m768_n384_rhs16 | — | #2027 | pytorch | pytorch-cpu | f64 | operation=lstsq | 1 | 1 | 4251462.0 | 17506.5 | 0.8% | ok |
| triangular_f64_concrete-shared_n4096_rhs64 | — | #2028 | concrete-shared | tenferro-rs | f64 | operation=triangular | 1 | 1 | 17246625.0 | 179890.5 | 1.3% | ok |
| triangular_f64_pytorch_n4096_rhs64 | — | #2028 | pytorch | pytorch-cpu | f64 | operation=triangular | 1 | 1 | 14159463.0 | 331798.5 | 1.5% | ok |
| reshape_f64_concrete-shared_n33554432_to8192x4096 | — | #2029 | concrete-shared | tenferro-rs | f64 | operation=reshape | 1 | 1 | 131456699.0 | 254200.0 | 0.1% | ok |
| reshape_f64_pytorch_n33554432_to8192x4096 | — | #2029 | pytorch | pytorch-cpu | f64 | operation=reshape | 1 | 1 | 102096101.0 | 387659.5 | 0.3% | ok |
| metadata_transpose_view_f64_rank8_t1 | — | #2180 | metadata-clone | tenferro-rs | f64 | shape=[2, 2, 2, 2, 2, 2, 2, 2] | 1 | 8192 | 60.4 | 3.0 | 61.6% | NOISY |
| metadata_transpose_view_f64_rank8_t1_julia-base | — | #2180 | julia-base | julia-base | f64 | shape=[2, 2, 2, 2, 2, 2, 2, 2] | 1 | 1048576 | 0.4 | 0.5 | 46.0% | NOISY |
| followup_structural_broadcast_in_dim_direct-shared | — | #2021 | direct-shared | tenferro-rs | f64 | case_id=structural.broadcast_in_dim, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8192, 1], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 89579597.0 | 295246.0 | 0.3% | ok |
| followup_structural_broadcast_in_dim_pytorch | — | #2021 | pytorch | pytorch-cpu | f64 | case_id=structural.broadcast_in_dim, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8192, 1], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 87264770.0 | 572833.0 | 0.5% | ok |
| followup_real_tanh_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.tanh, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 27134538.0 | 129504.0 | 0.4% | ok |
| followup_real_tanh_jax | — | #2033 | jax | jax-cpu | f64 | case_id=real.tanh, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 25188732.0 | 1645340.0 | 3.9% | ok |
| followup_real_log1p_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.log1p, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 6103139.0 | 39576.5 | 1.2% | ok |
| followup_real_log1p_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.log1p, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 15496058.0 | 141084.5 | 2.1% | ok |
| followup_real_cos_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.cos, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 11768947.0 | 127341.5 | 1.9% | ok |
| followup_real_cos_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.cos, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 22836407.0 | 1370993.0 | 6.0% | ok |
| followup_real_sin_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.sin, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 9934374.0 | 242586.0 | 1.5% | ok |
| followup_real_sin_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.sin, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 25035096.0 | 1781734.5 | 4.7% | ok |
| followup_real_exp_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.exp, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 7396576.0 | 83099.0 | 1.3% | ok |
| followup_real_exp_jax | — | #2033 | jax | jax-cpu | f64 | case_id=real.exp, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 26379884.0 | 1464416.5 | 3.4% | ok |
| followup_real_expm1_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.expm1, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 10217263.0 | 20529.0 | 0.6% | ok |
| followup_real_expm1_jax | — | #2033 | jax | jax-cpu | f64 | case_id=real.expm1, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 14911721.0 | 212291.0 | 2.1% | ok |
| followup_real_pow_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.pow, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 57298026.0 | 247114.5 | 0.4% | ok |
| followup_real_pow_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.pow, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 29229444.0 | 370388.5 | 1.4% | ok |
| followup_complex_exp_direct-shared | — | #2033 | direct-shared | tenferro-rs | c64 | case_id=complex.exp, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [4194304], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 44815586.0 | 672318.5 | 1.1% | ok |
| followup_complex_exp_julia-base | — | #2033 | julia-base | julia-base | c64 | case_id=complex.exp, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [4194304], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 57701980.0 | 456593.5 | 1.0% | ok |
| followup_real_log_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.log, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 12844571.0 | 140578.5 | 0.9% | ok |
| followup_real_log_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.log, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 24185941.0 | 1354634.5 | 6.2% | ok |
| followup_real_reduce_max_axis1_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_max_axis1, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 2 | 1026444.5 | 18178.8 | 1.1% | ok |
| followup_real_reduce_max_axis1_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_max_axis1, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 2 | 1062844.5 | 9911.2 | 1.8% | ok |
| followup_real_reduce_prod_strided_axis_direct-shared | strided_axis | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_prod_axis1, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'}, layout_class=strided_axis | 1 | 2 | 1083658.5 | 5036.8 | 0.6% | ok |
| followup_real_reduce_prod_strided_axis_pytorch | strided_axis | #2034 | pytorch | pytorch-cpu | f64 | case_id=real.reduce_prod_axis1, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'}, layout_class=strided_axis | 1 | 2 | 1966142.5 | 4281.2 | 0.3% | ok |
| followup_real_reduce_sum_strided_axis_direct-shared | strided_axis | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_sum_axis1, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'}, layout_class=strided_axis | 1 | 2 | 1080598.5 | 6742.5 | 0.4% | ok |
| followup_real_reduce_sum_strided_axis_pytorch | strided_axis | #2034 | pytorch | pytorch-cpu | f64 | case_id=real.reduce_sum_axis1, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'}, layout_class=strided_axis | 1 | 2 | 1966997.0 | 7947.2 | 0.6% | ok |
| followup_real_reduce_max_axis0_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_max_axis0, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 2 | 1786103.5 | 7960.5 | 0.3% | ok |
| followup_real_reduce_max_axis0_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_max_axis0, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 2 | 1269838.5 | 21597.8 | 6.5% | ok |
| followup_real_reduce_min_axis1_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_min_axis1, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [4096, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 4937946.0 | 39595.0 | 0.6% | ok |
| followup_real_reduce_min_axis1_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_min_axis1, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [4096, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 5343701.0 | 470712.5 | 26.0% | NOISY |
| followup_real_reduce_min_axis0_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_min_axis0, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 2 | 1789354.5 | 7942.0 | 0.3% | ok |
| followup_real_reduce_min_axis0_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_min_axis0, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 2 | 1426512.0 | 6154.5 | 2.5% | ok |
| followup_real_reduce_max_all_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_max_all, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [8192, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 31962844.0 | 1253979.5 | 2.8% | ok |
| followup_real_reduce_max_all_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_max_all, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [8192, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 26075089.0 | 1395846.0 | 4.6% | ok |
| followup_real_reduce_min_all_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_min_all, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [8192, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 31608232.0 | 608131.5 | 2.1% | ok |
| followup_real_reduce_min_all_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_min_all, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [8192, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 24628618.0 | 758846.0 | 5.7% | ok |
| followup_complex_norm_fro_direct-shared | — | #2035 | direct-shared | tenferro-rs | c64 | case_id=complex.norm_fro, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [2048, 1536], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 2 | 1640247.5 | 5261.0 | 0.2% | ok |
| followup_complex_norm_fro_jax | — | #2035 | jax | jax-cpu | c64 | case_id=complex.norm_fro, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [2048, 1536], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 4100216.0 | 15597.5 | 0.6% | ok |
| followup_index_gather_direct-shared | — | #2036 #1719 | direct-shared | tenferro-rs | f64 | case_id=index.gather, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [262144], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 4 | 482983.8 | 7827.5 | 1.7% | ok |
| followup_index_gather_jax | — | #2036 #1719 | jax | jax-cpu | f64 | case_id=index.gather, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [262144], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 4 | 373517.2 | 8013.8 | 2.5% | ok |
| followup_index_scatter_direct-shared | — | #2036 #1719 | direct-shared | tenferro-rs | f64 | case_id=index.scatter, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [262144], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 2 | 728202.0 | 13799.8 | 1.2% | ok |
| followup_index_scatter_pytorch | — | #2036 #1719 | pytorch | pytorch-cpu | f64 | case_id=index.scatter, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [262144], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 4 | 978132.2 | 3203.4 | 0.8% | ok |
| followup_index_dynamic_update_slice_direct-shared | — | #2036 #1719 | direct-shared | tenferro-rs | f64 | case_id=index.dynamic_update_slice, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [2097152], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 2 | 1586738.0 | 10417.0 | 4.4% | ok |
| followup_index_dynamic_update_slice_jax | — | #2036 #1719 | jax | jax-cpu | f64 | case_id=index.dynamic_update_slice, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [2097152], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 2 | 7433858.5 | 115790.5 | 1.4% | ok |
| followup_perm_reverse_15d_3_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.reverse_15d_3, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 83646042.0 | 4125786.5 | 3.1% | ok |
| followup_perm_reverse_15d_3_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.reverse_15d_3, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 80496343.0 | 1170191.0 | 1.8% | ok |
| followup_structural_transpose_direct-shared | — | #2037 #2228 | direct-shared | tenferro-rs | f64 | case_id=structural.transpose, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4096, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 79102521.0 | 3016587.5 | 3.1% | ok |
| followup_structural_transpose_pytorch | — | #2037 #2228 | pytorch | pytorch-cpu | f64 | case_id=structural.transpose, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4096, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 64702613.0 | 2135603.5 | 2.1% | ok |
| followup_perm_reverse_23d_2_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.reverse_23d_2, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 17408933.0 | 732849.5 | 2.9% | ok |
| followup_perm_reverse_23d_2_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.reverse_23d_2, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 32548789.0 | 1293636.5 | 3.4% | ok |
| followup_perm_transpose_3d_256_201_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.transpose_3d_256_201, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [256, 256, 256], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 133783623.0 | 12210371.5 | 6.8% | ok |
| followup_perm_transpose_3d_256_201_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.transpose_3d_256_201, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [256, 256, 256], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 113624661.0 | 29693779.5 | 18.1% | NOISY |
| followup_perm_cyclic_15d_3_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.cyclic_15d_3, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 48644442.0 | 913025.0 | 1.4% | ok |
| followup_perm_cyclic_15d_3_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.cyclic_15d_3, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 45390581.0 | 941338.5 | 1.7% | ok |
| followup_perm_transpose_3d_256_102_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.transpose_3d_256_102, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [256, 256, 256], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 56942507.0 | 1292225.0 | 2.2% | ok |
| followup_perm_transpose_3d_256_102_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.transpose_3d_256_102, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [256, 256, 256], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 60065216.0 | 783420.5 | 0.9% | ok |
| followup_perm_tn_light_415_24d_scattered_to_colmajor_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.tn_light_415_24d_scattered_to_colmajor, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 50499215.0 | 517103.5 | 1.0% | ok |
| followup_perm_tn_light_415_24d_scattered_to_colmajor_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.tn_light_415_24d_scattered_to_colmajor, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 53370769.0 | 1454847.5 | 2.2% | ok |
| followup_perm_tn_light_415_24d_contiguous_same_perm_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.tn_light_415_24d_contiguous_same_perm, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 50132345.0 | 719058.0 | 0.9% | ok |
| followup_perm_tn_light_415_24d_contiguous_same_perm_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.tn_light_415_24d_contiguous_same_perm, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 50056011.0 | 1172954.5 | 1.8% | ok |
| followup_perm_rotation_6d_32_32_32_32_16_16_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.rotation_6d_32_32_32_32_16_16, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [32, 32, 32, 32, 16, 16], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 946123697.0 | 2976422.5 | 0.4% | ok |
| followup_perm_rotation_6d_32_32_32_32_16_16_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.rotation_6d_32_32_32_32_16_16, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [32, 32, 32, 32, 16, 16], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 965897684.0 | 4471543.0 | 0.4% | ok |
| followup_structural_extract_diagonal_direct-shared | — | #2038 #2228 | direct-shared | tenferro-rs | f64 | case_id=structural.extract_diagonal, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 48292184.0 | 705958.0 | 0.7% | ok |
| followup_structural_extract_diagonal_jax | — | #2038 #2228 | jax | jax-cpu | f64 | case_id=structural.extract_diagonal, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | 1 | 54078348.0 | 642008.0 | 1.7% | ok |
| followup_fft_irfft_direct-shared | — | #2039 #2230 #2228 | direct-shared | tenferro-rs | c32 | case_id=fft.irfft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [524289], 'dtype': 'c32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_fft_irfft_mkl-dfti | — | #2039 #2230 #2228 | mkl-dfti | mkl-dfti | c32 | case_id=fft.irfft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [524289], 'dtype': 'c32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_fft_rfft_direct-shared | — | #2039 #2230 #2228 | direct-shared | tenferro-rs | f32 | case_id=fft.rfft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'f32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_fft_rfft_mkl-dfti | — | #2039 #2230 #2228 | mkl-dfti | mkl-dfti | f32 | case_id=fft.rfft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'f32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_fft_fft_direct-shared | — | #2039 #2228 | direct-shared | tenferro-rs | c64 | case_id=fft.fft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_fft_fft_mkl-dfti | — | #2039 #2228 | mkl-dfti | mkl-dfti | c64 | case_id=fft.fft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_fft_ifft_direct-shared | — | #2039 #2228 | direct-shared | tenferro-rs | c32 | case_id=fft.ifft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'c32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_fft_ifft_mkl-dfti | — | #2039 #2228 | mkl-dfti | mkl-dfti | c32 | case_id=fft.ifft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'c32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_metadata_transpose_view_metadata | — | #2040 #1719 | metadata | tenferro-rs | f64 | case_id=metadata.transpose_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 8192 | 200.6 | 1.5 | 0.8% | ok |
| followup_metadata_transpose_view_julia-base | — | #2040 #1719 | julia-base | julia-base | f64 | case_id=metadata.transpose_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 1864135 | 1.3 | 0.0 | 1.2% | ok |
| followup_metadata_transpose_view_metadata-host-dyn | — | #2040 #1719 | metadata-host-dyn | tenferro-rs | f64 | case_id=metadata.transpose_view, rust_path=metadata-host-dyn, reference_path=julia-base, fixture={'input_shape': [2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 8192 | 249.6 | 0.6 | 5.0% | ok |
| followup_metadata_transpose_view_metadata-host-static | — | #2040 #1719 | metadata-host-static | tenferro-rs | f64 | case_id=metadata.transpose_view, rust_path=metadata-host-static, reference_path=julia-base, fixture={'input_shape': [2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 8192 | 202.2 | 4.3 | 2.8% | ok |
| followup_metadata_slice_view_metadata | — | #2040 #1719 | metadata | tenferro-rs | f64 | case_id=metadata.slice_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 8192 | 315.3 | 9.7 | 2.2% | ok |
| followup_metadata_slice_view_julia-base | — | #2040 #1719 | julia-base | julia-base | f64 | case_id=metadata.slice_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 16256 | 6.1 | 1.3 | 12.8% | NOISY |
| followup_metadata_slice_view_metadata-host-dyn | — | #2040 #1719 | metadata-host-dyn | tenferro-rs | f64 | case_id=metadata.slice_view, rust_path=metadata-host-dyn, reference_path=julia-base, fixture={'input_shape': [4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 8192 | 355.3 | 31.6 | 5.1% | ok |
| followup_metadata_slice_view_metadata-host-static | — | #2040 #1719 | metadata-host-static | tenferro-rs | f64 | case_id=metadata.slice_view, rust_path=metadata-host-static, reference_path=julia-base, fixture={'input_shape': [4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 8192 | 285.7 | 13.5 | 4.4% | ok |
| followup_metadata_reshape_view_metadata | — | #2040 #1719 | metadata | tenferro-rs | f64 | case_id=metadata.reshape_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [1024], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 8192 | 292.4 | 7.0 | 2.0% | ok |
| followup_metadata_reshape_view_julia-base | — | #2040 #1719 | julia-base | julia-base | f64 | case_id=metadata.reshape_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [1024], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 63550 | 6.9 | 0.9 | 9.5% | ok |
| followup_metadata_reshape_view_metadata-host-dyn | — | #2040 #1719 | metadata-host-dyn | tenferro-rs | f64 | case_id=metadata.reshape_view, rust_path=metadata-host-dyn, reference_path=julia-base, fixture={'input_shape': [1024], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 8192 | 316.6 | 5.1 | 2.8% | ok |
| followup_metadata_reshape_view_metadata-host-static | — | #2040 #1719 | metadata-host-static | tenferro-rs | f64 | case_id=metadata.reshape_view, rust_path=metadata-host-static, reference_path=julia-base, fixture={'input_shape': [1024], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | 8192 | 303.5 | 12.5 | 4.4% | ok |
| typed_elemwise_f64_add_held_len16 | — | #2139 | tenferro | tenferro-rs | f64 | n=16, route=held | 1 | 4096 | 781.1 | 6.9 | 3.0% | ok |
| typed_elemwise_f64_add_held_len16_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=16, route=held | 1 | 2048 | 976.2 | 8.0 | 1.2% | ok |
| typed_elemwise_f64_add_into_held_len16 | — | #2139 | tenferro | tenferro-rs | f64 | n=16, route=into_held | 1 | 4096 | 615.2 | 1.2 | 0.2% | ok |
| typed_elemwise_f64_add_into_held_len16_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=16, route=into_held | 1 | 4096 | 904.8 | 4.8 | 4.1% | ok |
| typed_elemwise_f64_add_held_len256 | — | #2139 | tenferro | tenferro-rs | f64 | n=256, route=held | 1 | 2048 | 863.3 | 17.9 | 7.6% | ok |
| typed_elemwise_f64_add_held_len256_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=256, route=held | 1 | 2048 | 1034.8 | 55.7 | 9.7% | ok |
| typed_elemwise_f64_add_into_held_len256 | — | #2139 | tenferro | tenferro-rs | f64 | n=256, route=into_held | 1 | 4096 | 624.2 | 4.6 | 2.0% | ok |
| typed_elemwise_f64_add_into_held_len256_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=256, route=into_held | 1 | 4096 | 929.3 | 2.3 | 0.5% | ok |
| typed_elemwise_f64_add_held_len4096 | — | #2139 | tenferro | tenferro-rs | f64 | n=4096, route=held | 1 | 256 | 2421.7 | 194.7 | 16.3% | NOISY |
| typed_elemwise_f64_add_held_len4096_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=4096, route=held | 1 | 512 | 2631.1 | 269.2 | 21.5% | NOISY |
| typed_elemwise_f64_add_into_held_len4096 | — | #2139 | tenferro | tenferro-rs | f64 | n=4096, route=into_held | 1 | 2048 | 1672.7 | 5.5 | 0.4% | ok |
| typed_elemwise_f64_add_into_held_len4096_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=4096, route=into_held | 1 | 2048 | 1732.0 | 11.6 | 0.8% | ok |
| tiny_matmul_2x2_typed_held | — | #2139 | tenferro | tenferro-rs | f64 | n=2 | 1 | 2048 | 946.9 | 8.9 | 1.8% | ok |
| tiny_matmul_2x2_typed_held_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=2 | 1 | 2048 | 1105.4 | 23.4 | 1.9% | ok |
| analytic_neg_f64_sweep_8MiB_t1 | — | #2139 | tenferro | tenferro-rs | f64 | n=1048576 | 1 | 2 | 541479.5 | 6473.5 | 10.6% | NOISY |
| analytic_neg_f64_sweep_8MiB_t1_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=1048576 | 1 | 4 | 539127.8 | 3390.8 | 4.9% | ok |
| analytic_neg_f64_sweep_32MiB_t1 | — | #2139 | tenferro | tenferro-rs | f64 | n=4194304 | 1 | 1 | 2162806.0 | 10076.5 | 1.7% | ok |
| analytic_neg_f64_sweep_32MiB_t1_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=4194304 | 1 | 1 | 8167291.0 | 23985.0 | 0.7% | ok |
| gemm_bound_f64_t1_t8_scaling | — | #2141 | tenferro | tenferro-rs | f64 | n=1536 | 1 | 1 | 73190027.0 | 332546.0 | 0.6% | ok |
| gemm_bound_f64_t1_t8_scaling_pytorch | — | #2141 | pytorch | pytorch-cpu | f64 | n=1536 | 1 | 1 | 66573383.0 | 119310.0 | 0.3% | ok |
| lu_batched_f64_factor_n8_b1024 | — | #2142 | tenferro | tenferro-rs | f64 | n=8, batch=1024, op=factor | 1 | 8 | 332032.1 | 3161.9 | 1.1% | ok |
| lu_batched_f64_factor_n8_b1024_host | — | #2142 | host | rust-loop | f64 | n=8, batch=1024, op=factor | 1 | 8 | 412835.6 | 2131.2 | 1.1% | ok |
| lu_batched_f64_solve_n8_b1024 | — | #2142 | tenferro | tenferro-rs | f64 | n=8, batch=1024, op=solve | 1 | 16 | 163437.4 | 2517.0 | 1.4% | ok |
| lu_batched_f64_solve_n8_b1024_pytorch | — | #2142 | pytorch | pytorch-cpu | f64 | n=8, batch=1024, op=solve | 1 | 16 | 232495.3 | 1451.8 | 1.0% | ok |
| lu_batched_f64_factor_n16_b1024 | — | #2142 | tenferro | tenferro-rs | f64 | n=16, batch=1024, op=factor | 1 | 2 | 1038989.0 | 11008.8 | 0.7% | ok |
| lu_batched_f64_factor_n16_b1024_host | — | #2142 | host | rust-loop | f64 | n=16, batch=1024, op=factor | 1 | 2 | 1781297.5 | 14460.8 | 0.6% | ok |
| lu_batched_f64_solve_n16_b1024 | — | #2142 | tenferro | tenferro-rs | f64 | n=16, batch=1024, op=solve | 1 | 8 | 456951.1 | 5548.9 | 0.9% | ok |
| lu_batched_f64_solve_n16_b1024_pytorch | — | #2142 | pytorch | pytorch-cpu | f64 | n=16, batch=1024, op=solve | 1 | 8 | 455340.5 | 2335.6 | 0.5% | ok |
| axpby_accum_strided_dest_f64_block | — | #2143 | tenferro | tenferro-rs | f64 | n=64 | 1 | 512 | 4048.0 | 49.9 | 2.6% | ok |
| axpby_accum_strided_dest_f64_block_host | — | #2143 | host | rust-loop | f64 | n=64 | 1 | 512 | 3679.2 | 31.5 | 0.9% | ok |
| eager_leaf_import_f32_variable_from_784x128 | — | #2771 | owned-import | tenferro-rs | f32 | rows=784, cols=128, op=variable_from | 1 | 1337 | 484.6 | 29.1 | 8.9% | ok |
| eager_leaf_import_f32_variable_from_784x128_payload-build | — | #2771 | payload-build | tenferro-rs | f32 | rows=784, cols=128, op=variable_from | 1 | 16 | 113386.6 | 7445.6 | 7.9% | ok |
| runtime_run_input_list_f64_run_in1_n8 | — | #2791 | run | tenferro-rs | f64 | n=8, inputs=1 | 1 | 2048 | 1158.0 | 153.6 | 14.9% | NOISY |
| runtime_run_input_list_f64_run_cached_in1_n8 | — | #2791 | run_cached | tenferro-rs | f64 | n=8, inputs=1 | 1 | 2048 | 1272.7 | 310.6 | 14.0% | NOISY |
| runtime_run_input_list_f64_run_in4_n8 | — | #2791 | run | tenferro-rs | f64 | n=8, inputs=4 | 1 | 512 | 4269.0 | 923.7 | 18.0% | NOISY |
| runtime_run_input_list_f64_run_cached_in4_n8 | — | #2791 | run_cached | tenferro-rs | f64 | n=8, inputs=4 | 1 | 1024 | 3450.3 | 10.8 | 0.8% | ok |
| runtime_node_cost_f64_single_node_run_cached | — | #2834 | single_node | tenferro-rs | f64 | n=4096, nodes=1 | 1 | 256 | 5713.9 | 125.0 | 1.9% | ok |
| runtime_node_cost_f64_sin_chain_nodes200_run_cached | — | #2834 | chain | tenferro-rs | f64 | n=4096, nodes=200 | 1 | 2 | 1071044.5 | 25452.2 | 3.0% | ok |
| small_grad_qr_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=qr, n=4 | 1 | 128 | 25556.3 | 206.9 | 0.5% | ok |
| small_grad_qr_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=qr, n=4 | 1 | 32 | 54721.2 | 25383.3 | 20.2% | NOISY |
| small_grad_qr_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=qr, n=16 | 1 | 64 | 37842.8 | 960.9 | 6.9% | ok |
| small_grad_qr_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=qr, n=16 | 1 | 64 | 59716.1 | 931.2 | 1.3% | ok |
| small_grad_eigh_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=eigh, n=4 | 1 | 64 | 34032.4 | 417.0 | 8.7% | ok |
| small_grad_eigh_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=eigh, n=4 | 1 | 64 | 54981.7 | 622.3 | 1.8% | ok |
| small_grad_eigh_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=eigh, n=16 | 1 | 32 | 67953.9 | 1272.3 | 1.4% | ok |
| small_grad_eigh_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=eigh, n=16 | 1 | 32 | 69240.8 | 1178.3 | 1.2% | ok |
| small_grad_lu_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=lu, n=4 | 1 | 128 | 18290.1 | 93.1 | 0.5% | ok |
| small_grad_lu_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=lu, n=4 | 1 | 32 | 76823.7 | 25000.2 | 16.2% | NOISY |
| small_grad_lu_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=lu, n=16 | 1 | 128 | 25382.5 | 524.9 | 1.2% | ok |
| small_grad_lu_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=lu, n=16 | 1 | 32 | 62849.8 | 967.7 | 1.3% | ok |
| small_grad_svd_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=svd, n=4 | 1 | 64 | 54411.3 | 267.9 | 2.1% | ok |
| small_grad_svd_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=svd, n=4 | 1 | 32 | 80482.3 | 739.1 | 0.9% | ok |
| small_grad_svd_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=svd, n=16 | 1 | 32 | 110683.8 | 627.0 | 0.4% | ok |
| small_grad_svd_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=svd, n=16 | 1 | 32 | 106535.8 | 2154.1 | 1.5% | ok |
| small_grad_solve_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=solve, n=4 | 1 | 256 | 12622.7 | 30.6 | 1.3% | ok |
| small_grad_solve_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=solve, n=4 | 1 | 64 | 44754.7 | 533.7 | 1.3% | ok |
| small_grad_solve_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=solve, n=16 | 1 | 128 | 17886.9 | 294.3 | 1.5% | ok |
| small_grad_solve_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=solve, n=16 | 1 | 64 | 49510.8 | 868.6 | 2.8% | ok |
| fft_contiguous_axis_c64_fft-executor_n128 | contiguous_axis | #1765 | fft-executor | tenferro-rs | c64 | n=128, layout_class=contiguous_axis, axis=0 | 1 | 1 | 6003275.0 | 48357.5 | 0.5% | ok |
| fft_contiguous_axis_c64_pytorch_n128 | contiguous_axis | #1765 | pytorch | pytorch-cpu | c64 | n=128, layout_class=contiguous_axis, axis=2 | 1 | 1 | 9189505.0 | 73829.0 | 0.5% | ok |
| fft_strided_axis_c64_fft-executor_n128 | strided_axis | #1765 | fft-executor | tenferro-rs | c64 | n=128, layout_class=strided_axis, axis=2 | 1 | 1 | 12716266.0 | 49711.0 | 0.4% | ok |
| fft_strided_axis_c64_pytorch_n128 | strided_axis | #1765 | pytorch | pytorch-cpu | c64 | n=128, layout_class=strided_axis, axis=0 | 1 | 1 | 10679529.0 | 141726.5 | 1.8% | ok |
| degenerate_dot_hadamard_f64_dot-general-shared_n1024 | — | #2111 | dot-general-shared | tenferro-rs | f64 | form=hadamard, n=1024 | 1 | 2 | 816213.5 | 6868.8 | 6.9% | ok |
| degenerate_dot_hadamard_f64_pytorch_n1024 | — | #2111 | pytorch | pytorch-cpu | f64 | form=hadamard, n=1024 | 1 | 2 | 800496.0 | 9078.2 | 1.9% | ok |
| degenerate_dot_outer_f64_dot-general-shared_n1024 | — | #2111 | dot-general-shared | tenferro-rs | f64 | form=outer, n=1024 | 1 | 2 | 369752.5 | 2363.2 | 12.6% | NOISY |
| degenerate_dot_outer_f64_pytorch_n1024 | — | #2111 | pytorch | pytorch-cpu | f64 | form=outer, n=1024 | 1 | 8 | 1372259.6 | 14818.9 | 8.7% | ok |
| degenerate_dot_rank0_f64_dot-general-shared_n1024 | — | #2111 | dot-general-shared | tenferro-rs | f64 | form=rank0, n=1024 | 1 | 1 | 2008763.0 | 5714.0 | 0.8% | ok |
| degenerate_dot_rank0_f64_pytorch_n1024 | — | #2111 | pytorch | pytorch-cpu | f64 | form=rank0, n=1024 | 1 | 4 | 544401.5 | 6072.1 | 8.4% | ok |
| erased_add_f64_session-add_n256 | — | #1766 | session-add | tenferro-rs | f64 | n=256 | 1 | 2048 | 627.0 | 13.3 | 10.9% | NOISY |
| erased_add_f64_pytorch_n256 | — | #1766 | pytorch | pytorch-cpu | f64 | n=256 | 1 | 2048 | 1029.9 | 20.9 | 5.4% | ok |
| erased_add_f64_session-add_n4096 | — | #1766 | session-add | tenferro-rs | f64 | n=4096 | 1 | 512 | 2186.7 | 98.0 | 14.4% | NOISY |
| erased_add_f64_pytorch_n4096 | — | #1766 | pytorch | pytorch-cpu | f64 | n=4096 | 1 | 512 | 2456.1 | 64.9 | 15.6% | NOISY |
| erased_add_f64_session-add_n1048576 | — | #1766 | session-add | tenferro-rs | f64 | n=1048576 | 1 | 2 | 816339.5 | 5000.0 | 6.5% | ok |
| erased_add_f64_pytorch_n1048576 | — | #1766 | pytorch | pytorch-cpu | f64 | n=1048576 | 1 | 2 | 814123.5 | 7948.8 | 1.2% | ok |
| axpby_strided_source_f64_1024x1024_t1 | — | #2220 #2214 | strided-source | tenferro-rs | f64 | n=1024 | 1 | 2 | 1596996.5 | 8191.0 | 2.9% | ok |
| axpby_contiguous_source_f64_1024x1024_t1 | — | #2220 #2214 | contiguous-source | tenferro-rs | f64 | n=1024 | 1 | 4 | 536962.0 | 2524.1 | 1.2% | ok |
| axpby_strided_source_f64_1024x1024_host_t1 | — | #2220 #2214 | host | rust-loop | f64 | n=1024 | 1 | 2 | 1737265.5 | 14772.5 | 2.6% | ok |
| erased_construct_f64_col_n8 | — | #2177 | col-major | tenferro-rs | f64 | n=8, layout=col | 1 | 16384 | 78.3 | 1.3 | 25.5% | NOISY |
| erased_construct_f64_row_n8 | — | #2177 | row-major | tenferro-rs | f64 | n=8, layout=row | 1 | 16384 | 150.1 | 0.8 | 12.4% | NOISY |
| erased_construct_f64_col_n4096 | — | #2177 | col-major | tenferro-rs | f64 | n=4096, layout=col | 1 | 16384 | 173.7 | 3.0 | 1.8% | ok |
| erased_construct_f64_row_n4096 | — | #2177 | row-major | tenferro-rs | f64 | n=4096, layout=row | 1 | 128 | 15194.7 | 342.2 | 1.7% | ok |
| erased_construct_f64_col_n65536 | — | #2177 | col-major | tenferro-rs | f64 | n=65536, layout=col | 1 | 1024 | 96.9 | 8.9 | 9.6% | ok |
| erased_construct_f64_row_n65536 | — | #2177 | row-major | tenferro-rs | f64 | n=65536, layout=row | 1 | 8 | 256152.8 | 7185.4 | 2.0% | ok |
| eager_small_leaf_f64_eager-held-session | — | #1704 | eager-held-session | tenferro-rs | f64 | op=leaf | 1 | 4096 | 407.2 | 5.8 | 6.7% | ok |
| eager_small_add_f64_eager-held-session | — | #1667 | eager-held-session | tenferro-rs | f64 | op=add | 1 | 4096 | 653.3 | 14.8 | 2.4% | ok |
| eager_small_add_f64_pytorch | — | #1667 | pytorch | pytorch-cpu | f64 | op=add | 1 | 4096 | 992.9 | 22.9 | 188.9% | NOISY |
| eager_small_gemm_f64_eager-held-session | — | #1904 | eager-held-session | tenferro-rs | f64 | op=gemm | 1 | 2048 | 1304.3 | 6.9 | 2.1% | ok |
| eager_small_gemm_f64_pytorch | — | #1904 | pytorch | pytorch-cpu | f64 | op=gemm | 1 | 2048 | 1130.5 | 13.8 | 1.6% | ok |
| trace_metadata_trace-fold_f32_1024x64_k50 | — | #2226 #2238 | trace-fold | tenferro-rs | f32 | rows=1024, cols=64, steps=50 | 1 | 2 | 1572661.5 | 1910.0 | 0.2% | ok |
| trace_metadata_trace-outputs_f32_1024x64_k50 | — | #2226 #2238 | trace-outputs | tenferro-rs | f32 | rows=1024, cols=64, steps=50 | 1 | 2 | 1951742.5 | 6814.2 | 5.3% | ok |
| trace_metadata_eager_f32_1024x64_k50 | — | #2226 #2238 | eager | tenferro-rs | f32 | rows=1024, cols=64, steps=50 | 1 | 2 | 1599407.0 | 1832.5 | 0.3% | ok |
| trace_metadata_pytorch_f32_1024x64_k50 | — | #2226 #2238 | pytorch | pytorch-cpu | f32 | rows=1024, cols=64, steps=50 | 1 | 1 | 2666739.0 | 5960.0 | 0.7% | ok |
| trace_metadata_fixed_neg_f32_8 | — | #2226 #2238 | trace-fold | tenferro-rs | f32 | rows=8, cols=1, steps=0 | 1 | 2048 | 1369.4 | 15.4 | 10.2% | NOISY |
| small_batched_matmul_c64_1x1_b256_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=1, batch=256, mode=overwrite | 1 | 4096 | 864.3 | 5.8 | 0.6% | ok |
| small_batched_matmul_c64_1x1_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=1, batch=256, mode=overwrite | 1 | 16384 | 215.0 | 0.4 | 0.3% | ok |
| small_batched_matmul_c64_1x1_b256_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=1, batch=256, mode=accumulate | 1 | 4096 | 857.7 | 8.5 | 3.5% | ok |
| small_batched_matmul_c64_1x1_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=1, batch=256, mode=accumulate | 1 | 8192 | 287.9 | 0.6 | 0.4% | ok |
| small_batched_matmul_c64_1x1_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=1, batch=4096, mode=overwrite | 1 | 1024 | 2808.9 | 17.3 | 0.7% | ok |
| small_batched_matmul_c64_1x1_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=1, batch=4096, mode=overwrite | 1 | 1024 | 3462.1 | 10.9 | 0.3% | ok |
| small_batched_matmul_c64_1x1_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=1, batch=4096, mode=accumulate | 1 | 1024 | 3215.1 | 18.5 | 0.8% | ok |
| small_batched_matmul_c64_1x1_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=1, batch=4096, mode=accumulate | 1 | 512 | 4623.9 | 16.1 | 0.2% | ok |
| small_batched_matmul_c64_1x1_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=1, batch=32769, mode=overwrite | 1 | 128 | 18011.6 | 124.1 | 1.0% | ok |
| small_batched_matmul_c64_1x1_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=1, batch=32769, mode=overwrite | 1 | 64 | 31353.2 | 208.9 | 0.6% | ok |
| small_batched_matmul_c64_1x1_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=1, batch=32769, mode=accumulate | 1 | 128 | 22426.1 | 190.9 | 1.8% | ok |
| small_batched_matmul_c64_1x1_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=1, batch=32769, mode=accumulate | 1 | 64 | 37021.5 | 158.7 | 0.5% | ok |
| small_batched_matmul_c64_2x2_b256_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=2, batch=256, mode=overwrite | 1 | 1024 | 1993.8 | 16.5 | 0.8% | ok |
| small_batched_matmul_c64_2x2_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=2, batch=256, mode=overwrite | 1 | 2048 | 1391.3 | 13.3 | 1.7% | ok |
| small_batched_matmul_c64_2x2_b256_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=2, batch=256, mode=accumulate | 1 | 1024 | 1981.7 | 6.9 | 0.4% | ok |
| small_batched_matmul_c64_2x2_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=2, batch=256, mode=accumulate | 1 | 2048 | 1588.2 | 6.3 | 0.4% | ok |
| small_batched_matmul_c64_2x2_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=2, batch=4096, mode=overwrite | 1 | 128 | 15685.2 | 87.4 | 1.3% | ok |
| small_batched_matmul_c64_2x2_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=2, batch=4096, mode=overwrite | 1 | 128 | 22175.3 | 197.5 | 0.6% | ok |
| small_batched_matmul_c64_2x2_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=2, batch=4096, mode=accumulate | 1 | 128 | 19349.5 | 76.5 | 0.5% | ok |
| small_batched_matmul_c64_2x2_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=2, batch=4096, mode=accumulate | 1 | 128 | 25257.0 | 236.0 | 0.5% | ok |
| small_batched_matmul_c64_3x3_b256_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=3, batch=256, mode=overwrite | 1 | 512 | 7463.8 | 26.9 | 0.5% | ok |
| small_batched_matmul_c64_3x3_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=3, batch=256, mode=overwrite | 1 | 1024 | 3615.5 | 10.9 | 0.7% | ok |
| small_batched_matmul_c64_3x3_b256_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=3, batch=256, mode=accumulate | 1 | 512 | 6637.5 | 27.9 | 0.6% | ok |
| small_batched_matmul_c64_3x3_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=3, batch=256, mode=accumulate | 1 | 512 | 3992.8 | 25.8 | 0.6% | ok |
| small_batched_matmul_c64_4x4_b256_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=4, batch=256, mode=overwrite | 1 | 256 | 14129.0 | 215.8 | 1.5% | ok |
| small_batched_matmul_c64_4x4_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=4, batch=256, mode=overwrite | 1 | 256 | 12183.9 | 65.0 | 0.8% | ok |
| small_batched_matmul_c64_4x4_b256_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=4, batch=256, mode=accumulate | 1 | 256 | 14056.2 | 164.5 | 0.8% | ok |
| small_batched_matmul_c64_4x4_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=4, batch=256, mode=accumulate | 1 | 256 | 12992.2 | 139.8 | 17.1% | NOISY |
| small_batched_matmul_c64_5x5_b256_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=5, batch=256, mode=overwrite | 1 | 128 | 23550.5 | 219.6 | 0.8% | ok |
| small_batched_matmul_c64_5x5_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=5, batch=256, mode=overwrite | 1 | 128 | 25450.7 | 130.0 | 0.5% | ok |
| small_batched_matmul_c64_5x5_b256_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=5, batch=256, mode=accumulate | 1 | 128 | 22930.2 | 234.9 | 0.9% | ok |
| small_batched_matmul_c64_5x5_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=5, batch=256, mode=accumulate | 1 | 128 | 26100.1 | 165.2 | 0.6% | ok |
| small_batched_matmul_f64_1x1_b256_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=1, batch=256, mode=overwrite | 1 | 4096 | 789.9 | 15.7 | 1.3% | ok |
| small_batched_matmul_f64_1x1_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=1, batch=256, mode=overwrite | 1 | 65536 | 44.4 | 3.6 | 5.4% | ok |
| small_batched_matmul_f64_1x1_b256_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=1, batch=256, mode=accumulate | 1 | 4096 | 769.3 | 6.8 | 1.0% | ok |
| small_batched_matmul_f64_1x1_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=1, batch=256, mode=accumulate | 1 | 65536 | 56.0 | 0.1 | 0.6% | ok |
| small_batched_matmul_f64_1x1_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=1, batch=4096, mode=overwrite | 1 | 2048 | 1806.0 | 5.4 | 0.6% | ok |
| small_batched_matmul_f64_1x1_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=1, batch=4096, mode=overwrite | 1 | 4096 | 867.7 | 14.9 | 7.3% | ok |
| small_batched_matmul_f64_1x1_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=1, batch=4096, mode=accumulate | 1 | 2048 | 1776.7 | 23.5 | 0.8% | ok |
| small_batched_matmul_f64_1x1_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=1, batch=4096, mode=accumulate | 1 | 2048 | 1204.7 | 5.8 | 0.5% | ok |
| small_batched_matmul_f64_1x1_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=1, batch=32769, mode=overwrite | 1 | 256 | 8167.4 | 97.9 | 0.9% | ok |
| small_batched_matmul_f64_1x1_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=1, batch=32769, mode=overwrite | 1 | 512 | 7015.3 | 52.9 | 0.7% | ok |
| small_batched_matmul_f64_1x1_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=1, batch=32769, mode=accumulate | 1 | 256 | 10344.2 | 118.1 | 0.7% | ok |
| small_batched_matmul_f64_1x1_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=1, batch=32769, mode=accumulate | 1 | 256 | 9740.9 | 115.9 | 0.7% | ok |
| small_batched_matmul_f64_2x2_b256_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=2, batch=256, mode=overwrite | 1 | 2048 | 1131.9 | 12.3 | 0.7% | ok |
| small_batched_matmul_f64_2x2_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=2, batch=256, mode=overwrite | 1 | 8192 | 430.0 | 0.9 | 0.2% | ok |
| small_batched_matmul_f64_2x2_b256_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=2, batch=256, mode=accumulate | 1 | 2048 | 1305.3 | 16.3 | 0.9% | ok |
| small_batched_matmul_f64_2x2_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=2, batch=256, mode=accumulate | 1 | 4096 | 579.4 | 4.7 | 1.0% | ok |
| small_batched_matmul_f64_2x2_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=2, batch=4096, mode=overwrite | 1 | 512 | 7761.5 | 60.6 | 0.8% | ok |
| small_batched_matmul_f64_2x2_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=2, batch=4096, mode=overwrite | 1 | 512 | 6911.2 | 33.7 | 0.4% | ok |
| small_batched_matmul_f64_2x2_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=2, batch=4096, mode=accumulate | 1 | 256 | 10023.0 | 66.8 | 0.9% | ok |
| small_batched_matmul_f64_2x2_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=2, batch=4096, mode=accumulate | 1 | 256 | 9198.6 | 47.4 | 0.5% | ok |
| small_batched_matmul_f64_3x3_b256_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=3, batch=256, mode=overwrite | 1 | 1024 | 1993.5 | 180.1 | 9.1% | ok |
| small_batched_matmul_f64_3x3_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=3, batch=256, mode=overwrite | 1 | 2048 | 1119.5 | 4.5 | 2.8% | ok |
| small_batched_matmul_f64_3x3_b256_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=3, batch=256, mode=accumulate | 1 | 1024 | 2134.6 | 14.7 | 20.6% | NOISY |
| small_batched_matmul_f64_3x3_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=3, batch=256, mode=accumulate | 1 | 2048 | 1436.8 | 14.1 | 0.8% | ok |
| small_batched_matmul_f64_4x4_b256_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=4, batch=256, mode=overwrite | 1 | 512 | 5945.6 | 60.9 | 0.8% | ok |
| small_batched_matmul_f64_4x4_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=4, batch=256, mode=overwrite | 1 | 1024 | 2675.7 | 22.6 | 0.6% | ok |
| small_batched_matmul_f64_4x4_b256_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=4, batch=256, mode=accumulate | 1 | 512 | 5882.4 | 92.9 | 1.0% | ok |
| small_batched_matmul_f64_4x4_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=4, batch=256, mode=accumulate | 1 | 1024 | 2840.3 | 10.4 | 0.5% | ok |
| small_batched_matmul_f64_5x5_b256_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=5, batch=256, mode=overwrite | 1 | 256 | 8565.8 | 35.7 | 0.3% | ok |
| small_batched_matmul_f64_5x5_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=5, batch=256, mode=overwrite | 1 | 512 | 4297.0 | 27.0 | 0.5% | ok |
| small_batched_matmul_f64_5x5_b256_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=5, batch=256, mode=accumulate | 1 | 256 | 8416.8 | 38.1 | 1.1% | ok |
| small_batched_matmul_f64_5x5_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=5, batch=256, mode=accumulate | 1 | 512 | 4729.4 | 54.0 | 0.8% | ok |
| dot_general_l1_f32_mm16_t1 | — | #2764 #2979 #2964 #2922 | dot-general-into | tenferro-rs | f32 | n=16 | 1 | 16384 | 189.2 | 0.5 | 0.4% | ok |
| dot_general_l1_f32_mm16_t1_pytorch | — | #2764 #2979 #2964 #2922 | pytorch | pytorch-cpu | f32 | n=16 | 1 | 2048 | 998.3 | 11.8 | 6.7% | ok |
| dot_general_l1_c32_mm16_t1 | — | #2764 #2979 #2964 #2922 | dot-general-into | tenferro-rs | c32 | n=16 | 1 | 4096 | 635.5 | 5.1 | 0.5% | ok |
| dot_general_l1_c32_mm16_t1_pytorch | — | #2764 #2979 #2964 #2922 | pytorch | pytorch-cpu | c32 | n=16 | 1 | 2048 | 1214.7 | 7.8 | 0.4% | ok |
| two_operand_einsum_f64_2x2_string | — | #2325 #2324 | string | tenferro-rs | f64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 1024 | 2247.4 | 23.4 | 1.7% | ok |
| two_operand_einsum_f64_2x2_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | f64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 1024 | 1617.1 | 26.3 | 7.9% | ok |
| two_operand_einsum_f64_2x2_prepared | — | #2325 #2324 | prepared | tenferro-rs | f64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 2048 | 1393.2 | 2.6 | 2.7% | ok |
| two_operand_einsum_f64_2x2_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | f64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 2048 | 1203.0 | 6.7 | 2.1% | ok |
| two_operand_einsum_f64_2x2_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | f64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 256 | 8607.2 | 157.7 | 2.1% | ok |
| two_operand_einsum_f64_16x16_string | — | #2325 #2324 | string | tenferro-rs | f64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 1024 | 2553.8 | 63.2 | 2.7% | ok |
| two_operand_einsum_f64_16x16_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | f64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 1024 | 1828.1 | 37.3 | 3.0% | ok |
| two_operand_einsum_f64_16x16_prepared | — | #2325 #2324 | prepared | tenferro-rs | f64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 1024 | 1634.1 | 40.5 | 5.3% | ok |
| two_operand_einsum_f64_16x16_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | f64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 1024 | 1467.8 | 12.5 | 6.1% | ok |
| two_operand_einsum_f64_16x16_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | f64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 256 | 9241.9 | 97.5 | 1.1% | ok |
| two_operand_einsum_c64_2x2_string | — | #2325 #2324 | string | tenferro-rs | c64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 1024 | 2276.8 | 8.4 | 1.6% | ok |
| two_operand_einsum_c64_2x2_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | c64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 1024 | 1619.9 | 8.7 | 10.2% | NOISY |
| two_operand_einsum_c64_2x2_prepared | — | #2325 #2324 | prepared | tenferro-rs | c64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 2048 | 1417.0 | 7.6 | 1.7% | ok |
| two_operand_einsum_c64_2x2_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | c64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 2048 | 1241.0 | 11.9 | 2.1% | ok |
| two_operand_einsum_c64_2x2_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | c64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 256 | 8682.2 | 72.0 | 1.1% | ok |
| two_operand_einsum_c64_16x16_string | — | #2325 #2324 | string | tenferro-rs | c64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 512 | 2943.3 | 47.5 | 5.6% | ok |
| two_operand_einsum_c64_16x16_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | c64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 1024 | 2232.8 | 45.7 | 2.5% | ok |
| two_operand_einsum_c64_16x16_prepared | — | #2325 #2324 | prepared | tenferro-rs | c64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 1024 | 2011.4 | 43.1 | 1.9% | ok |
| two_operand_einsum_c64_16x16_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | c64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 1024 | 1826.7 | 18.0 | 1.9% | ok |
| two_operand_einsum_c64_16x16_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | c64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 256 | 9844.1 | 97.6 | 0.8% | ok |
| two_operand_einsum_f64_abc_cef_abef_string | — | #2325 #2324 | string | tenferro-rs | f64 | m=8, k=2, n=16, format=abc,cef->abef | 4 | 1024 | 2737.1 | 22.4 | 1.2% | ok |
| two_operand_einsum_f64_abc_cef_abef_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | f64 | m=8, k=2, n=16, format=abc,cef->abef | 4 | 1024 | 1802.3 | 27.8 | 4.5% | ok |
| two_operand_einsum_f64_abc_cef_abef_prepared | — | #2325 #2324 | prepared | tenferro-rs | f64 | m=8, k=2, n=16, format=abc,cef->abef | 4 | 1024 | 1537.2 | 18.0 | 5.1% | ok |
| two_operand_einsum_f64_abc_cef_abef_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | f64 | m=8, k=2, n=16, format=abc,cef->abef | 4 | 1024 | 1447.8 | 25.9 | 6.0% | ok |
| two_operand_einsum_f64_abc_cef_abef_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | f64 | m=8, k=2, n=16, format=abc,cef->abef | 4 | 256 | 10535.6 | 151.9 | 1.1% | ok |
| thin_c64_gemm_8x141_141x282_t4 | — | #2524 #2416 #1099 | dot-general | tenferro-rs | c64 | m=8, k=141, n=282 | 4 | 32 | 76553.3 | 973.6 | 1.3% | ok |
| thin_c64_gemm_8x141_141x282_t4_pytorch | — | #2524 #2416 #1099 | pytorch | pytorch-cpu | c64 | m=8, k=141, n=282 | 4 | 128 | 29054.7 | 613.4 | 6.1% | ok |
| decode_proj_f32_eager-shared_in1024_out1024_len8 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=1024, len=8 | 4 | 16 | 146172.7 | 2895.7 | 2.3% | ok |
| decode_proj_f32_faer-direct_in1024_out1024_len8 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=1024, len=8 | 4 | 16 | 158793.8 | 1706.5 | 0.8% | ok |
| decode_proj_f32_host-sgemm_in1024_out1024_len8 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=1024, len=8 | 4 | 4 | 541826.0 | 3738.9 | 0.4% | ok |
| decode_proj_f32_pytorch_in1024_out1024_len8 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=1024, len=8 | 4 | 32 | 105819.3 | 534.6 | 0.5% | ok |
| decode_proj_f32_eager-shared_in1024_out1024_len64 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=1024, len=64 | 4 | 8 | 370164.2 | 2591.1 | 3.9% | ok |
| decode_proj_f32_faer-direct_in1024_out1024_len64 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=1024, len=64 | 4 | 8 | 413914.2 | 2010.3 | 0.6% | ok |
| decode_proj_f32_host-sgemm_in1024_out1024_len64 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=1024, len=64 | 4 | 2 | 1084607.5 | 5505.2 | 0.3% | ok |
| decode_proj_f32_pytorch_in1024_out1024_len64 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=1024, len=64 | 4 | 4 | 766509.8 | 3060.1 | 0.7% | ok |
| decode_proj_f32_eager-shared_in1024_out1024_len512 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=1024, len=512 | 4 | 1 | 2841535.0 | 8521.0 | 0.4% | ok |
| decode_proj_f32_faer-direct_in1024_out1024_len512 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=1024, len=512 | 4 | 1 | 2870973.0 | 22579.5 | 0.6% | ok |
| decode_proj_f32_host-sgemm_in1024_out1024_len512 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=1024, len=512 | 4 | 1 | 3861276.0 | 14167.0 | 0.3% | ok |
| decode_proj_f32_pytorch_in1024_out1024_len512 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=1024, len=512 | 4 | 1 | 2807148.0 | 8671.0 | 0.2% | ok |
| decode_proj_f32_eager-shared_in1024_out4096_len8 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=4096, len=8 | 4 | 4 | 565708.0 | 4412.9 | 3.0% | ok |
| decode_proj_f32_faer-direct_in1024_out4096_len8 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=4096, len=8 | 4 | 4 | 562318.0 | 4988.5 | 0.7% | ok |
| decode_proj_f32_host-sgemm_in1024_out4096_len8 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=4096, len=8 | 4 | 1 | 2184175.0 | 26831.5 | 2.1% | ok |
| decode_proj_f32_pytorch_in1024_out4096_len8 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=4096, len=8 | 4 | 4 | 799803.0 | 4856.4 | 1.6% | ok |
| decode_proj_f32_eager-shared_in1024_out4096_len64 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=4096, len=64 | 4 | 2 | 1370671.0 | 9205.8 | 0.5% | ok |
| decode_proj_f32_faer-direct_in1024_out4096_len64 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=4096, len=64 | 4 | 2 | 1410426.0 | 7927.2 | 0.6% | ok |
| decode_proj_f32_host-sgemm_in1024_out4096_len64 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=4096, len=64 | 4 | 1 | 3206839.0 | 32429.0 | 1.7% | ok |
| decode_proj_f32_pytorch_in1024_out4096_len64 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=4096, len=64 | 4 | 1 | 3084336.0 | 21989.0 | 2.6% | ok |
| decode_proj_f32_eager-shared_in1024_out4096_len512 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=4096, len=512 | 4 | 1 | 10559117.0 | 26018.0 | 0.2% | ok |
| decode_proj_f32_faer-direct_in1024_out4096_len512 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=4096, len=512 | 4 | 1 | 10630173.0 | 49402.0 | 0.3% | ok |
| decode_proj_f32_host-sgemm_in1024_out4096_len512 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=4096, len=512 | 4 | 1 | 15059267.0 | 46864.5 | 1.8% | ok |
| decode_proj_f32_pytorch_in1024_out4096_len512 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=4096, len=512 | 4 | 1 | 10900551.0 | 26277.0 | 0.7% | ok |
| decode_proj_view_operand_f32_prepared_in1024_out1024_len8_t4 | — | #2216 | prepared-view | tenferro-rs | f32 | in=1024, out=1024, len=8 | 4 | 8 | 252771.2 | 3242.8 | 0.8% | ok |
| decode_proj_contiguous_operand_f32_prepared_in1024_out1024_len8_t4 | — | #2216 | prepared-contiguous | tenferro-rs | f32 | in=1024, out=1024, len=8 | 4 | 16 | 141750.4 | 1505.7 | 2.4% | ok |
| decode_proj_view_operand_f32_pytorch_in1024_out1024_len8_t4 | — | #2216 | pytorch | pytorch-cpu | f32 | in=1024, out=1024, len=8 | 4 | 32 | 105966.7 | 646.8 | 0.6% | ok |
| gemm_c64_mm256_t1 | — | #1900 | dot-general-shared | tenferro-rs | c64 | n=256 | 4 | 2 | 1429056.5 | 2999.2 | 0.3% | ok |
| gemm_f64_mm256_t1 | — | #1900 | dot-general-shared | tenferro-rs | f64 | n=256 | 4 | 8 | 338971.9 | 4262.4 | 1.2% | ok |
| conj_dot_f64_dot-general-rank1_len100 | — | #1615 | dot-general-rank1 | tenferro-rs | f64 | len=100 | 4 | 2048 | 1258.0 | 5.2 | 2.0% | ok |
| conj_dot_f64_portable-loop_len100 | — | #1615 | portable-loop | rust-loop | f64 | len=100 | 4 | 65536 | 37.7 | 0.3 | 1.3% | ok |
| conj_dot_f64_pytorch-vdot_len100 | — | #1615 | pytorch-vdot | pytorch-cpu | f64 | len=100 | 4 | 4096 | 886.4 | 29.0 | 182.6% | NOISY |
| conj_dot_f64_dot-general-rank1_len10000 | — | #1615 | dot-general-rank1 | tenferro-rs | f64 | len=10000 | 4 | 1024 | 3320.4 | 13.5 | 0.7% | ok |
| conj_dot_f64_portable-loop_len10000 | — | #1615 | portable-loop | rust-loop | f64 | len=10000 | 4 | 512 | 5578.2 | 12.3 | 0.3% | ok |
| conj_dot_f64_pytorch-vdot_len10000 | — | #1615 | pytorch-vdot | pytorch-cpu | f64 | len=10000 | 4 | 1024 | 3521.9 | 14.7 | 0.5% | ok |
| conj_dot_f64_dot-general-rank1_len1000000 | — | #1615 | dot-general-rank1 | tenferro-rs | f64 | len=1000000 | 4 | 8 | 263950.8 | 591.8 | 0.2% | ok |
| conj_dot_f64_portable-loop_len1000000 | — | #1615 | portable-loop | rust-loop | f64 | len=1000000 | 4 | 4 | 564315.0 | 4200.2 | 1.0% | ok |
| conj_dot_f64_pytorch-vdot_len1000000 | — | #1615 | pytorch-vdot | pytorch-cpu | f64 | len=1000000 | 4 | 8 | 255145.0 | 6430.6 | 2.0% | ok |
| conj_dot_c64_dot-general-rank1_len100 | — | #1615 | dot-general-rank1 | tenferro-rs | c64 | len=100 | 4 | 2048 | 1381.6 | 7.7 | 1.3% | ok |
| conj_dot_c64_portable-loop_len100 | — | #1615 | portable-loop | rust-loop | c64 | len=100 | 4 | 32768 | 94.3 | 0.3 | 1.2% | ok |
| conj_dot_c64_pytorch-vdot_len100 | — | #1615 | pytorch-vdot | pytorch-cpu | c64 | len=100 | 4 | 4096 | 770.3 | 15.2 | 1.2% | ok |
| conj_dot_c64_dot-general-rank1_len10000 | — | #1615 | dot-general-rank1 | tenferro-rs | c64 | len=10000 | 4 | 256 | 12643.5 | 25.5 | 0.7% | ok |
| conj_dot_c64_portable-loop_len10000 | — | #1615 | portable-loop | rust-loop | c64 | len=10000 | 4 | 256 | 9425.9 | 31.4 | 1.0% | ok |
| conj_dot_c64_pytorch-vdot_len10000 | — | #1615 | pytorch-vdot | pytorch-cpu | c64 | len=10000 | 4 | 1024 | 3839.0 | 164.0 | 5.7% | ok |
| conj_dot_c64_dot-general-rank1_len1000000 | — | #1615 | dot-general-rank1 | tenferro-rs | c64 | len=1000000 | 4 | 4 | 586274.2 | 2008.8 | 0.4% | ok |
| conj_dot_c64_portable-loop_len1000000 | — | #1615 | portable-loop | rust-loop | c64 | len=1000000 | 4 | 2 | 1140052.5 | 5547.5 | 0.3% | ok |
| conj_dot_c64_pytorch-vdot_len1000000 | — | #1615 | pytorch-vdot | pytorch-cpu | c64 | len=1000000 | 4 | 4 | 502283.5 | 1371.2 | 2.4% | ok |
| small_solve_f64_solve-loop_k16_b64 | — | #2007 #1878 | solve-loop | tenferro-rs | f64 | k=16, batch=64 | 4 | 8 | 230167.6 | 3593.1 | 1.3% | ok |
| small_solve_f64_triangular-solve-loop_k16_b64 | — | #2007 #1878 | triangular-solve-loop | tenferro-rs | f64 | k=16, batch=64 | 4 | 16 | 131961.5 | 1334.9 | 0.7% | ok |
| small_solve_f64_solve-batched_k16_b64 | — | #2007 #1878 | solve-batched | tenferro-rs | f64 | k=16, batch=64 | 4 | 32 | 72366.1 | 307.7 | 0.3% | ok |
| small_solve_f64_pytorch-solve-batched_k16_b64 | — | #2007 #1878 | pytorch-solve-batched | pytorch-cpu | f64 | k=16, batch=64 | 4 | 16 | 140765.6 | 1771.4 | 1.0% | ok |
| small_solve_f64_pytorch-solve-triangular-batched_k16_b64 | — | #2007 #1878 | pytorch-solve-triangular-batched | pytorch-cpu | f64 | k=16, batch=64 | 4 | 64 | 31812.5 | 550.6 | 4.1% | ok |
| small_solve_f64_solve-loop_k64_b64 | — | #2007 #1878 | solve-loop | tenferro-rs | f64 | k=64, batch=64 | 4 | 1 | 3935545.0 | 54670.0 | 1.5% | ok |
| small_solve_f64_triangular-solve-loop_k64_b64 | — | #2007 #1878 | triangular-solve-loop | tenferro-rs | f64 | k=64, batch=64 | 4 | 2 | 1634616.0 | 22566.0 | 1.1% | ok |
| small_solve_f64_solve-batched_k64_b64 | — | #2007 #1878 | solve-batched | tenferro-rs | f64 | k=64, batch=64 | 4 | 2 | 1038258.5 | 15767.8 | 1.1% | ok |
| small_solve_f64_pytorch-solve-batched_k64_b64 | — | #2007 #1878 | pytorch-solve-batched | pytorch-cpu | f64 | k=64, batch=64 | 4 | 2 | 1518329.0 | 7481.0 | 0.6% | ok |
| small_solve_f64_pytorch-solve-triangular-batched_k64_b64 | — | #2007 #1878 | pytorch-solve-triangular-batched | pytorch-cpu | f64 | k=64, batch=64 | 4 | 8 | 467691.2 | 6396.4 | 0.8% | ok |
| tanh_chain_f32_compiled-prepared_k10_1024x64 | — | #1990 | compiled-prepared | tenferro-rs | f32 | rows=1024, cols=64, chain=10 | 4 | 8 | 444908.1 | 1334.0 | 0.9% | ok |
| tanh_chain_f32_eager-shared_k10_1024x64 | — | #1990 | eager-shared | tenferro-rs | f32 | rows=1024, cols=64, chain=10 | 4 | 4 | 508880.0 | 4018.4 | 0.7% | ok |
| tanh_chain_f32_compiled-prepared_k100_1024x64 | — | #1990 | compiled-prepared | tenferro-rs | f32 | rows=1024, cols=64, chain=100 | 4 | 1 | 4321120.0 | 7431.5 | 0.3% | ok |
| tanh_chain_f32_eager-shared_k100_1024x64 | — | #1990 | eager-shared | tenferro-rs | f32 | rows=1024, cols=64, chain=100 | 4 | 1 | 5048631.0 | 32153.0 | 0.5% | ok |
| tanh_chain_f32_compiled-prepared_k200_1024x64 | — | #1990 | compiled-prepared | tenferro-rs | f32 | rows=1024, cols=64, chain=200 | 4 | 1 | 8647710.0 | 32758.0 | 0.7% | ok |
| tanh_chain_f32_eager-shared_k200_1024x64 | — | #1990 | eager-shared | tenferro-rs | f32 | rows=1024, cols=64, chain=200 | 4 | 1 | 10185382.0 | 120284.5 | 2.4% | ok |
| layer_norm_f32_eager-composed_d1024_len8_b1 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=layer_norm, d=1024, len=8, batch=1 | 4 | 64 | 24225.9 | 461.9 | 11.6% | NOISY |
| layer_norm_f32_pytorch-fused_d1024_len8_b1 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=layer_norm, d=1024, len=8, batch=1 | 4 | 256 | 7185.0 | 317.5 | 3.9% | ok |
| layer_norm_f32_eager-single-call_d1024_len8_b1 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=layer_norm, d=1024, len=8, batch=1 | 4 | 64 | 26915.1 | 177.0 | 2.6% | ok |
| layer_norm_f32_eager-composed_d1024_len8_b8 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=layer_norm, d=1024, len=8, batch=8 | 4 | 16 | 138355.8 | 1557.4 | 1.3% | ok |
| layer_norm_f32_pytorch-fused_d1024_len8_b8 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=layer_norm, d=1024, len=8, batch=8 | 4 | 128 | 13832.4 | 573.5 | 14.0% | NOISY |
| layer_norm_f32_eager-single-call_d1024_len8_b8 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=layer_norm, d=1024, len=8, batch=8 | 4 | 16 | 140076.1 | 5338.3 | 2.2% | ok |
| layer_norm_f32_eager-composed_d1024_len64_b1 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=layer_norm, d=1024, len=64, batch=1 | 4 | 16 | 136676.2 | 1317.4 | 0.8% | ok |
| layer_norm_f32_pytorch-fused_d1024_len64_b1 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=layer_norm, d=1024, len=64, batch=1 | 4 | 128 | 13748.6 | 295.0 | 6.0% | ok |
| layer_norm_f32_eager-single-call_d1024_len64_b1 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=layer_norm, d=1024, len=64, batch=1 | 4 | 16 | 140320.0 | 3995.9 | 1.7% | ok |
| layer_norm_f32_eager-composed_d1024_len64_b8 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=layer_norm, d=1024, len=64, batch=8 | 4 | 2 | 736683.5 | 14207.0 | 2.4% | ok |
| layer_norm_f32_pytorch-fused_d1024_len64_b8 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=layer_norm, d=1024, len=64, batch=8 | 4 | 16 | 73028.6 | 2007.4 | 5.1% | ok |
| layer_norm_f32_eager-single-call_d1024_len64_b8 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=layer_norm, d=1024, len=64, batch=8 | 4 | 4 | 717127.8 | 29887.1 | 2.1% | ok |
| rms_norm_f32_eager-composed_d1024_len8_b1 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=rms_norm, d=1024, len=8, batch=1 | 4 | 128 | 12670.5 | 303.8 | 3.4% | ok |
| rms_norm_f32_pytorch-fused_d1024_len8_b1 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=rms_norm, d=1024, len=8, batch=1 | 4 | 256 | 12654.2 | 146.6 | 3.3% | ok |
| rms_norm_f32_eager-single-call_d1024_len8_b1 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=rms_norm, d=1024, len=8, batch=1 | 4 | 128 | 15635.4 | 550.8 | 3.4% | ok |
| rms_norm_f32_eager-composed_d1024_len8_b8 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=rms_norm, d=1024, len=8, batch=8 | 4 | 32 | 70446.6 | 8089.6 | 6.7% | ok |
| rms_norm_f32_pytorch-fused_d1024_len8_b8 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=rms_norm, d=1024, len=8, batch=8 | 4 | 64 | 38872.8 | 577.8 | 1.5% | ok |
| rms_norm_f32_eager-single-call_d1024_len8_b8 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=rms_norm, d=1024, len=8, batch=8 | 4 | 32 | 66755.6 | 1693.8 | 2.5% | ok |
| rms_norm_f32_eager-composed_d1024_len64_b1 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=rms_norm, d=1024, len=64, batch=1 | 4 | 32 | 70878.9 | 8600.4 | 6.2% | ok |
| rms_norm_f32_pytorch-fused_d1024_len64_b1 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=rms_norm, d=1024, len=64, batch=1 | 4 | 64 | 38415.8 | 511.6 | 2.0% | ok |
| rms_norm_f32_eager-single-call_d1024_len64_b1 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=rms_norm, d=1024, len=64, batch=1 | 4 | 8 | 68584.2 | 5259.1 | 127.9% | NOISY |
| rms_norm_f32_eager-composed_d1024_len64_b8 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=rms_norm, d=1024, len=64, batch=8 | 4 | 4 | 366702.5 | 3638.4 | 3.0% | ok |
| rms_norm_f32_pytorch-fused_d1024_len64_b8 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=rms_norm, d=1024, len=64, batch=8 | 4 | 16 | 199220.0 | 5409.3 | 8.6% | ok |
| rms_norm_f32_eager-single-call_d1024_len64_b8 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=rms_norm, d=1024, len=64, batch=8 | 4 | 4 | 364512.8 | 6639.4 | 3.6% | ok |
| small_contraction_abcd-dbef-acef_f64_shared-session-default-pool_d4 | — | #1885 #1897 #1901 | shared-session-default-pool | tenferro-rs | f64 | extent=4 | 4 | 512 | 3158.5 | 85.8 | 3.9% | ok |
| activation_erf_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=erf, rows=1024, cols=64 | 4 | 32 | 68484.4 | 924.1 | 0.9% | ok |
| activation_erf_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=erf, rows=1024, cols=64 | 4 | 32 | 67347.8 | 1504.0 | 1.5% | ok |
| activation_erf_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=erf, rows=1024, cols=64 | 4 | 16 | 40185.2 | 8535.1 | 138.1% | NOISY |
| activation_sigmoid_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=sigmoid, rows=1024, cols=64 | 4 | 64 | 17564.2 | 1086.1 | 4.6% | ok |
| activation_sigmoid_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=sigmoid, rows=1024, cols=64 | 4 | 64 | 17773.2 | 246.2 | 1.0% | ok |
| activation_sigmoid_f32_eager-composed_1024x64 | — | #1975 #2069 #2032 | eager-composed | tenferro-rs | f32 | op=sigmoid, rows=1024, cols=64 | 4 | 32 | 53373.9 | 295.8 | 1.0% | ok |
| activation_sigmoid_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=sigmoid, rows=1024, cols=64 | 4 | 32 | 66638.7 | 1554.8 | 49.4% | NOISY |
| activation_silu_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=silu, rows=1024, cols=64 | 4 | 64 | 18434.2 | 540.7 | 10.3% | NOISY |
| activation_silu_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=silu, rows=1024, cols=64 | 4 | 64 | 18000.5 | 214.2 | 1.0% | ok |
| activation_silu_f32_eager-composed_1024x64 | — | #1975 #2069 #2032 | eager-composed | tenferro-rs | f32 | op=silu, rows=1024, cols=64 | 4 | 32 | 64244.2 | 1227.5 | 49.2% | NOISY |
| activation_silu_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=silu, rows=1024, cols=64 | 4 | 2 | 27636.0 | 138.0 | 3.0% | ok |
| activation_softplus_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=softplus, rows=1024, cols=64 | 4 | 64 | 41018.3 | 445.6 | 1.2% | ok |
| activation_softplus_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=softplus, rows=1024, cols=64 | 4 | 64 | 41765.5 | 568.5 | 1.0% | ok |
| activation_softplus_f32_eager-composed_1024x64 | — | #1975 #2069 #2032 | eager-composed | tenferro-rs | f32 | op=softplus, rows=1024, cols=64 | 4 | 32 | 91227.3 | 1275.8 | 1.3% | ok |
| activation_softplus_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=softplus, rows=1024, cols=64 | 4 | 8 | 80207.0 | 2238.9 | 124.1% | NOISY |
| activation_gelu_f32_eager-single-call_1024x64 | — | #1975 #2030 #2069 #2228 | eager-single-call | tenferro-rs | f32 | op=gelu, rows=1024, cols=64 | 4 | 64 | 21915.8 | 392.1 | 3.3% | ok |
| activation_gelu_f32_session-single-call_1024x64 | — | #1975 #2030 #2069 #2228 | session-single-call | tenferro-rs | f32 | op=gelu, rows=1024, cols=64 | 4 | 64 | 21477.3 | 268.4 | 1.9% | ok |
| activation_gelu_f32_pytorch_1024x64 | — | #1975 #2030 #2069 #2228 | pytorch | pytorch-cpu | f32 | op=gelu, rows=1024, cols=64 | 4 | 128 | 18250.7 | 794.3 | 6.4% | ok |
| activation_gelu_tanh_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=gelu_tanh, rows=1024, cols=64 | 4 | 32 | 52286.7 | 805.2 | 1.1% | ok |
| activation_gelu_tanh_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=gelu_tanh, rows=1024, cols=64 | 4 | 32 | 51527.3 | 335.2 | 0.8% | ok |
| activation_gelu_tanh_f32_eager-composed_1024x64 | — | #1975 #2069 #2032 | eager-composed | tenferro-rs | f32 | op=gelu_tanh, rows=1024, cols=64 | 4 | 16 | 156907.2 | 3748.2 | 1.8% | ok |
| activation_gelu_tanh_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=gelu_tanh, rows=1024, cols=64 | 4 | 1 | 55828.0 | 7156.0 | 247.9% | NOISY |
| softmax_f32_eager-single-call_len64_b8 | — | #1976 #2031 #2231 | eager-single-call | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 4 | 64 | 25039.1 | 212.8 | 1.2% | ok |
| softmax_f32_session-single-call_len64_b8 | — | #1976 #2031 #2231 | session-single-call | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 4 | 64 | 24968.4 | 352.9 | 0.9% | ok |
| softmax_f32_eager-composed_len64_b8 | — | #1976 #2031 #2231 | eager-composed | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 4 | 32 | 92156.5 | 1520.1 | 55.0% | NOISY |
| softmax_f32_pytorch_len64_b8 | — | #1976 #2031 #2231 | pytorch | pytorch-cpu | f32 | op=softmax, len=64, batch=8, axis=0 | 4 | 256 | 12233.3 | 430.0 | 7.3% | ok |
| softmax_f32_eager-single-call_len512_b8 | — | #1976 #2231 | eager-single-call | tenferro-rs | f32 | op=softmax, len=512, batch=8, axis=0 | 4 | 2 | 566334.0 | 10225.5 | 1.3% | ok |
| softmax_f32_session-single-call_len512_b8 | — | #1976 #2231 | session-single-call | tenferro-rs | f32 | op=softmax, len=512, batch=8, axis=0 | 4 | 2 | 570960.0 | 9027.8 | 1.6% | ok |
| softmax_f32_eager-composed_len512_b8 | — | #1976 #2231 | eager-composed | tenferro-rs | f32 | op=softmax, len=512, batch=8, axis=0 | 4 | 2 | 1626185.0 | 140163.0 | 9.7% | ok |
| softmax_f32_pytorch_len512_b8 | — | #1976 #2231 | pytorch | pytorch-cpu | f32 | op=softmax, len=512, batch=8, axis=0 | 4 | 4 | 1399366.8 | 47196.9 | 2.8% | ok |
| log_softmax_f32_eager-single-call_len64_b8 | — | #1976 | eager-single-call | tenferro-rs | f32 | op=log_softmax, len=64, batch=8, axis=0 | 4 | 32 | 96853.4 | 983.9 | 0.9% | ok |
| log_softmax_f32_session-single-call_len64_b8 | — | #1976 | session-single-call | tenferro-rs | f32 | op=log_softmax, len=64, batch=8, axis=0 | 4 | 32 | 92363.2 | 1502.2 | 2.0% | ok |
| log_softmax_f32_eager-composed_len64_b8 | — | #1976 | eager-composed | tenferro-rs | f32 | op=log_softmax, len=64, batch=8, axis=0 | 4 | 32 | 87515.7 | 1726.8 | 62.8% | NOISY |
| log_softmax_f32_pytorch_len64_b8 | — | #1976 | pytorch | pytorch-cpu | f32 | op=log_softmax, len=64, batch=8, axis=0 | 4 | 128 | 13138.8 | 754.1 | 12.0% | NOISY |
| log_softmax_f32_eager-single-call_len512_b8 | — | #1976 | eager-single-call | tenferro-rs | f32 | op=log_softmax, len=512, batch=8, axis=0 | 4 | 2 | 1530285.0 | 24762.2 | 3.0% | ok |
| log_softmax_f32_session-single-call_len512_b8 | — | #1976 | session-single-call | tenferro-rs | f32 | op=log_softmax, len=512, batch=8, axis=0 | 4 | 2 | 1562489.0 | 27523.2 | 2.4% | ok |
| log_softmax_f32_eager-composed_len512_b8 | — | #1976 | eager-composed | tenferro-rs | f32 | op=log_softmax, len=512, batch=8, axis=0 | 4 | 2 | 1529374.5 | 34714.5 | 1.7% | ok |
| log_softmax_f32_pytorch_len512_b8 | — | #1976 | pytorch | pytorch-cpu | f32 | op=log_softmax, len=512, batch=8, axis=0 | 4 | 4 | 1442053.0 | 37285.2 | 3.3% | ok |
| masked_softmax_f32_eager-single-call_len64_b8 | — | #1976 | eager-single-call | tenferro-rs | f32 | op=masked_softmax, len=64, batch=8, axis=0 | 4 | 16 | 134234.9 | 1120.4 | 1.0% | ok |
| masked_softmax_f32_session-single-call_len64_b8 | — | #1976 | session-single-call | tenferro-rs | f32 | op=masked_softmax, len=64, batch=8, axis=0 | 4 | 16 | 145739.6 | 15154.2 | 43.7% | NOISY |
| masked_softmax_f32_eager-composed_len64_b8 | — | #1976 | eager-composed | tenferro-rs | f32 | op=masked_softmax, len=64, batch=8, axis=0 | 4 | 32 | 111373.4 | 1298.8 | 6.0% | ok |
| masked_softmax_f32_pytorch_len64_b8 | — | #1976 | pytorch | pytorch-cpu | f32 | op=masked_softmax, len=64, batch=8, axis=0 | 4 | 32 | 69033.1 | 489.2 | 0.5% | ok |
| masked_softmax_f32_eager-single-call_len512_b8 | — | #1976 | eager-single-call | tenferro-rs | f32 | op=masked_softmax, len=512, batch=8, axis=0 | 4 | 2 | 1948407.0 | 9234.8 | 0.7% | ok |
| masked_softmax_f32_session-single-call_len512_b8 | — | #1976 | session-single-call | tenferro-rs | f32 | op=masked_softmax, len=512, batch=8, axis=0 | 4 | 1 | 2155965.0 | 13502.0 | 5.5% | ok |
| masked_softmax_f32_eager-composed_len512_b8 | — | #1976 | eager-composed | tenferro-rs | f32 | op=masked_softmax, len=512, batch=8, axis=0 | 4 | 1 | 2186601.0 | 20808.5 | 0.8% | ok |
| masked_softmax_f32_pytorch_len512_b8 | — | #1976 | pytorch | pytorch-cpu | f32 | op=masked_softmax, len=512, batch=8, axis=0 | 4 | 2 | 3312753.5 | 44846.8 | 1.1% | ok |
| softmax_f32_eager-single-call_len64_b8_t4 | — | #2233 #2235 | eager-single-call | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 4 | 64 | 25443.7 | 305.7 | 66.3% | NOISY |
| softmax_f32_eager-composed_len64_b8_t4 | — | #2233 #2235 | eager-composed | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 4 | 32 | 91741.5 | 1176.3 | 8.5% | ok |
| softmax_f32_pytorch_len64_b8_t4 | — | #2233 #2235 | pytorch | pytorch-cpu | f32 | op=softmax, len=64, batch=8, axis=0 | 4 | 256 | 12427.9 | 245.6 | 3.0% | ok |
| reduce_mean_f32_eager-single-call_1024x64_axis0 | — | #1976 | eager-single-call | tenferro-rs | f32 | rows=1024, cols=64, axis=0 | 4 | 256 | 12291.9 | 203.0 | 2.8% | ok |
| reduce_mean_f32_session-single-call_1024x64_axis0 | — | #1976 | session-single-call | tenferro-rs | f32 | rows=1024, cols=64, axis=0 | 4 | 256 | 10545.8 | 223.4 | 1.7% | ok |
| reduce_mean_f32_eager-composed_1024x64_axis0 | — | #1976 | eager-composed | tenferro-rs | f32 | rows=1024, cols=64, axis=0 | 4 | 256 | 12113.2 | 53.5 | 2.3% | ok |
| reduce_mean_f32_pytorch_1024x64_axis0 | — | #1976 | pytorch | pytorch-cpu | f32 | rows=1024, cols=64, axis=0 | 4 | 256 | 9127.2 | 435.6 | 10.4% | NOISY |
| take_along_axis_rows_f64_eager-single-call_n64_b256 | — | #2008 | eager-single-call | tenferro-rs | f64 | n=64, batch=256, axis=0 | 4 | 1 | 3769738.0 | 50138.0 | 1.2% | ok |
| take_along_axis_rows_f64_session-single-call_n64_b256 | — | #2008 | session-single-call | tenferro-rs | f64 | n=64, batch=256, axis=0 | 4 | 1 | 3818949.0 | 24809.5 | 0.9% | ok |
| take_along_axis_rows_f64_eager-gather-prebuilt_n64_b256 | — | #2008 | eager-gather-prebuilt | tenferro-rs | f64 | n=64, batch=256, axis=0 | 4 | 1 | 3620040.0 | 26937.5 | 0.7% | ok |
| take_along_axis_rows_f64_pytorch_n64_b256 | — | #2008 | pytorch | pytorch-cpu | f64 | n=64, batch=256, axis=0 | 4 | 1 | 2015010.0 | 5628.0 | 0.4% | ok |
| lstsq_f64_eager-shared_m768_n384_rhs16 | — | #2027 | eager-shared | tenferro-rs | f64 | operation=lstsq | 4 | 1 | 6012808.0 | 37835.5 | 23.7% | NOISY |
| lstsq_f64_pytorch_m768_n384_rhs16 | — | #2027 | pytorch | pytorch-cpu | f64 | operation=lstsq | 4 | 1 | 2792725.0 | 14569.5 | 0.7% | ok |
| triangular_f64_concrete-shared_n4096_rhs64 | — | #2028 | concrete-shared | tenferro-rs | f64 | operation=triangular | 4 | 1 | 11608589.0 | 32107.5 | 1.6% | ok |
| triangular_f64_pytorch_n4096_rhs64 | — | #2028 | pytorch | pytorch-cpu | f64 | operation=triangular | 4 | 1 | 7521961.0 | 30313.5 | 0.8% | ok |
| reshape_f64_concrete-shared_n33554432_to8192x4096 | — | #2029 | concrete-shared | tenferro-rs | f64 | operation=reshape | 4 | 1 | 36272922.0 | 623110.0 | 2.0% | ok |
| reshape_f64_pytorch_n33554432_to8192x4096 | — | #2029 | pytorch | pytorch-cpu | f64 | operation=reshape | 4 | 1 | 35918131.0 | 466480.5 | 0.8% | ok |
| metadata_transpose_view_f64_rank8_t4 | — | #2180 | metadata-clone | tenferro-rs | f64 | shape=[2, 2, 2, 2, 2, 2, 2, 2] | 4 | 16384 | 55.9 | 1.9 | 66.2% | NOISY |
| metadata_transpose_view_f64_rank8_t4_julia-base | — | #2180 | julia-base | julia-base | f64 | shape=[2, 2, 2, 2, 2, 2, 2, 2] | 4 | 1048576 | 0.3 | 0.4 | 53.4% | NOISY |
| followup_structural_broadcast_in_dim_direct-shared | — | #2021 | direct-shared | tenferro-rs | f64 | case_id=structural.broadcast_in_dim, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8192, 1], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 37802790.0 | 754687.5 | 1.4% | ok |
| followup_structural_broadcast_in_dim_pytorch | — | #2021 | pytorch | pytorch-cpu | f64 | case_id=structural.broadcast_in_dim, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8192, 1], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 29594790.0 | 898019.0 | 3.6% | ok |
| followup_real_tanh_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.tanh, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 11873386.0 | 62818.5 | 0.5% | ok |
| followup_real_tanh_jax | — | #2033 | jax | jax-cpu | f64 | case_id=real.tanh, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 14236130.0 | 332603.0 | 1.9% | ok |
| followup_real_log1p_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.log1p, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 2910367.0 | 7596.0 | 0.5% | ok |
| followup_real_log1p_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.log1p, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 7365701.0 | 1877272.0 | 29.2% | NOISY |
| followup_real_cos_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.cos, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 5501607.0 | 17666.5 | 0.5% | ok |
| followup_real_cos_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.cos, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 10516325.0 | 208127.0 | 1.6% | ok |
| followup_real_sin_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.sin, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 4540221.0 | 14118.5 | 0.3% | ok |
| followup_real_sin_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.sin, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 10176220.0 | 191166.0 | 1.7% | ok |
| followup_real_exp_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.exp, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 3528598.0 | 23041.0 | 5.6% | ok |
| followup_real_exp_jax | — | #2033 | jax | jax-cpu | f64 | case_id=real.exp, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 15831614.0 | 287484.0 | 1.4% | ok |
| followup_real_expm1_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.expm1, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 4536763.0 | 19614.0 | 0.6% | ok |
| followup_real_expm1_jax | — | #2033 | jax | jax-cpu | f64 | case_id=real.expm1, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 9864703.0 | 260226.5 | 2.0% | ok |
| followup_real_pow_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.pow, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 24169026.0 | 30920.5 | 0.3% | ok |
| followup_real_pow_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.pow, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 12164230.0 | 578434.0 | 13.4% | NOISY |
| followup_complex_exp_direct-shared | — | #2033 | direct-shared | tenferro-rs | c64 | case_id=complex.exp, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [4194304], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 20879545.0 | 92024.5 | 0.3% | ok |
| followup_complex_exp_julia-base | — | #2033 | julia-base | julia-base | c64 | case_id=complex.exp, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [4194304], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 57955283.0 | 906619.5 | 1.2% | ok |
| followup_real_log_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.log, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 5932661.0 | 28057.0 | 0.5% | ok |
| followup_real_log_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.log, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 9755712.0 | 499099.0 | 19.0% | NOISY |
| followup_real_reduce_max_axis1_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_max_axis1, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 4 | 537071.5 | 3987.5 | 0.8% | ok |
| followup_real_reduce_max_axis1_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_max_axis1, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 2 | 1135584.5 | 10468.0 | 1.9% | ok |
| followup_real_reduce_prod_strided_axis_direct-shared | strided_axis | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_prod_axis1, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'}, layout_class=strided_axis | 4 | 4 | 510439.2 | 2625.8 | 0.4% | ok |
| followup_real_reduce_prod_strided_axis_pytorch | strided_axis | #2034 | pytorch | pytorch-cpu | f64 | case_id=real.reduce_prod_axis1, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'}, layout_class=strided_axis | 4 | 4 | 990423.0 | 2282.9 | 0.2% | ok |
| followup_real_reduce_sum_strided_axis_direct-shared | strided_axis | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_sum_axis1, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'}, layout_class=strided_axis | 4 | 4 | 521958.0 | 3927.0 | 2.4% | ok |
| followup_real_reduce_sum_strided_axis_pytorch | strided_axis | #2034 | pytorch | pytorch-cpu | f64 | case_id=real.reduce_sum_axis1, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'}, layout_class=strided_axis | 4 | 2 | 1021382.0 | 958.0 | 0.1% | ok |
| followup_real_reduce_max_axis0_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_max_axis0, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 4 | 783394.2 | 7668.2 | 0.6% | ok |
| followup_real_reduce_max_axis0_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_max_axis0, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 2 | 1277719.5 | 10027.0 | 1.6% | ok |
| followup_real_reduce_min_axis1_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_min_axis1, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [4096, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 2033545.0 | 15987.0 | 1.2% | ok |
| followup_real_reduce_min_axis1_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_min_axis1, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [4096, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 4885176.0 | 297110.0 | 28.7% | NOISY |
| followup_real_reduce_min_axis0_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_min_axis0, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 4 | 778895.2 | 3788.4 | 1.4% | ok |
| followup_real_reduce_min_axis0_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_min_axis0, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 2 | 1439323.0 | 13307.0 | 1.8% | ok |
| followup_real_reduce_max_all_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_max_all, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [8192, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 8460120.0 | 388265.0 | 2.8% | ok |
| followup_real_reduce_max_all_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_max_all, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [8192, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 27987960.0 | 2230170.5 | 5.3% | ok |
| followup_real_reduce_min_all_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_min_all, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [8192, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 8363366.0 | 352144.5 | 3.6% | ok |
| followup_real_reduce_min_all_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_min_all, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [8192, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 26581186.0 | 3135231.5 | 7.5% | ok |
| followup_complex_norm_fro_direct-shared | — | #2035 | direct-shared | tenferro-rs | c64 | case_id=complex.norm_fro, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [2048, 1536], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 4 | 727830.5 | 4890.1 | 0.6% | ok |
| followup_complex_norm_fro_jax | — | #2035 | jax | jax-cpu | c64 | case_id=complex.norm_fro, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [2048, 1536], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 2289849.0 | 690944.0 | 19.7% | NOISY |
| followup_index_gather_direct-shared | — | #2036 #1719 | direct-shared | tenferro-rs | f64 | case_id=index.gather, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [262144], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 8 | 346756.6 | 1304.9 | 0.4% | ok |
| followup_index_gather_jax | — | #2036 #1719 | jax | jax-cpu | f64 | case_id=index.gather, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [262144], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 8 | 607191.2 | 8704.9 | 1.2% | ok |
| followup_index_scatter_direct-shared | — | #2036 #1719 | direct-shared | tenferro-rs | f64 | case_id=index.scatter, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [262144], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 2 | 902605.5 | 5937.2 | 2.2% | ok |
| followup_index_scatter_pytorch | — | #2036 #1719 | pytorch | pytorch-cpu | f64 | case_id=index.scatter, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [262144], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 4 | 972206.8 | 12686.0 | 1.4% | ok |
| followup_index_dynamic_update_slice_direct-shared | — | #2036 #1719 | direct-shared | tenferro-rs | f64 | case_id=index.dynamic_update_slice, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [2097152], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 2 | 834561.5 | 5379.5 | 4.5% | ok |
| followup_index_dynamic_update_slice_jax | — | #2036 #1719 | jax | jax-cpu | f64 | case_id=index.dynamic_update_slice, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [2097152], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 2 | 3580251.0 | 72742.0 | 8.0% | ok |
| followup_perm_reverse_15d_3_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.reverse_15d_3, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 50386158.0 | 470872.5 | 2.4% | ok |
| followup_perm_reverse_15d_3_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.reverse_15d_3, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 47941272.0 | 1828689.5 | 2.4% | ok |
| followup_structural_transpose_direct-shared | — | #2037 #2228 | direct-shared | tenferro-rs | f64 | case_id=structural.transpose, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4096, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 28112811.0 | 818358.0 | 3.7% | ok |
| followup_structural_transpose_pytorch | — | #2037 #2228 | pytorch | pytorch-cpu | f64 | case_id=structural.transpose, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4096, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 63056752.0 | 1540774.0 | 1.4% | ok |
| followup_perm_reverse_23d_2_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.reverse_23d_2, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 14475884.0 | 157125.5 | 1.0% | ok |
| followup_perm_reverse_23d_2_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.reverse_23d_2, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 32031264.0 | 602572.0 | 1.8% | ok |
| followup_perm_transpose_3d_256_201_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.transpose_3d_256_201, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [256, 256, 256], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 22187026.0 | 665996.0 | 1.9% | ok |
| followup_perm_transpose_3d_256_201_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.transpose_3d_256_201, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [256, 256, 256], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 22476011.0 | 448525.0 | 3.7% | ok |
| followup_perm_cyclic_15d_3_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.cyclic_15d_3, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 18326282.0 | 461221.5 | 2.3% | ok |
| followup_perm_cyclic_15d_3_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.cyclic_15d_3, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 17389462.0 | 258961.0 | 1.4% | ok |
| followup_perm_transpose_3d_256_102_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.transpose_3d_256_102, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [256, 256, 256], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 25001176.0 | 664606.0 | 31.3% | NOISY |
| followup_perm_transpose_3d_256_102_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.transpose_3d_256_102, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [256, 256, 256], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 23746023.0 | 1491752.0 | 3.4% | ok |
| followup_perm_tn_light_415_24d_scattered_to_colmajor_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.tn_light_415_24d_scattered_to_colmajor, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 19051277.0 | 278537.5 | 3.4% | ok |
| followup_perm_tn_light_415_24d_scattered_to_colmajor_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.tn_light_415_24d_scattered_to_colmajor, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 18865964.0 | 513488.5 | 6.0% | ok |
| followup_perm_tn_light_415_24d_contiguous_same_perm_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.tn_light_415_24d_contiguous_same_perm, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 18224080.0 | 368667.5 | 9.2% | ok |
| followup_perm_tn_light_415_24d_contiguous_same_perm_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.tn_light_415_24d_contiguous_same_perm, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 18274892.0 | 220611.0 | 4.9% | ok |
| followup_perm_rotation_6d_32_32_32_32_16_16_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.rotation_6d_32_32_32_32_16_16, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [32, 32, 32, 32, 16, 16], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 366913402.0 | 18088552.0 | 3.4% | ok |
| followup_perm_rotation_6d_32_32_32_32_16_16_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.rotation_6d_32_32_32_32_16_16, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [32, 32, 32, 32, 16, 16], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 375676419.0 | 10611083.0 | 2.8% | ok |
| followup_structural_extract_diagonal_direct-shared | — | #2038 #2228 | direct-shared | tenferro-rs | f64 | case_id=structural.extract_diagonal, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 17527163.0 | 182405.5 | 9.6% | ok |
| followup_structural_extract_diagonal_jax | — | #2038 #2228 | jax | jax-cpu | f64 | case_id=structural.extract_diagonal, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | 1 | 29650181.0 | 625610.5 | 1.6% | ok |
| followup_fft_irfft_direct-shared | — | #2039 #2230 #2228 | direct-shared | tenferro-rs | c32 | case_id=fft.irfft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [524289], 'dtype': 'c32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_fft_irfft_mkl-dfti | — | #2039 #2230 #2228 | mkl-dfti | mkl-dfti | c32 | case_id=fft.irfft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [524289], 'dtype': 'c32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_fft_rfft_direct-shared | — | #2039 #2230 #2228 | direct-shared | tenferro-rs | f32 | case_id=fft.rfft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'f32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_fft_rfft_mkl-dfti | — | #2039 #2230 #2228 | mkl-dfti | mkl-dfti | f32 | case_id=fft.rfft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'f32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_fft_fft_direct-shared | — | #2039 #2228 | direct-shared | tenferro-rs | c64 | case_id=fft.fft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_fft_fft_mkl-dfti | — | #2039 #2228 | mkl-dfti | mkl-dfti | c64 | case_id=fft.fft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_fft_ifft_direct-shared | — | #2039 #2228 | direct-shared | tenferro-rs | c32 | case_id=fft.ifft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'c32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_fft_ifft_mkl-dfti | — | #2039 #2228 | mkl-dfti | mkl-dfti | c32 | case_id=fft.ifft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'c32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_metadata_transpose_view_metadata | — | #2040 #1719 | metadata | tenferro-rs | f64 | case_id=metadata.transpose_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 8192 | 198.2 | 2.6 | 1.8% | ok |
| followup_metadata_transpose_view_julia-base | — | #2040 #1719 | julia-base | julia-base | f64 | case_id=metadata.transpose_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 1864135 | 1.3 | 0.1 | 3.5% | ok |
| followup_metadata_transpose_view_metadata-host-dyn | — | #2040 #1719 | metadata-host-dyn | tenferro-rs | f64 | case_id=metadata.transpose_view, rust_path=metadata-host-dyn, reference_path=julia-base, fixture={'input_shape': [2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 8192 | 251.9 | 1.7 | 5.2% | ok |
| followup_metadata_transpose_view_metadata-host-static | — | #2040 #1719 | metadata-host-static | tenferro-rs | f64 | case_id=metadata.transpose_view, rust_path=metadata-host-static, reference_path=julia-base, fixture={'input_shape': [2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 8192 | 207.0 | 7.4 | 4.1% | ok |
| followup_metadata_slice_view_metadata | — | #2040 #1719 | metadata | tenferro-rs | f64 | case_id=metadata.slice_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 8192 | 312.6 | 8.7 | 1.9% | ok |
| followup_metadata_slice_view_julia-base | — | #2040 #1719 | julia-base | julia-base | f64 | case_id=metadata.slice_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 16256 | 5.3 | 0.6 | 14.8% | NOISY |
| followup_metadata_slice_view_metadata-host-dyn | — | #2040 #1719 | metadata-host-dyn | tenferro-rs | f64 | case_id=metadata.slice_view, rust_path=metadata-host-dyn, reference_path=julia-base, fixture={'input_shape': [4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 8192 | 347.4 | 13.8 | 4.7% | ok |
| followup_metadata_slice_view_metadata-host-static | — | #2040 #1719 | metadata-host-static | tenferro-rs | f64 | case_id=metadata.slice_view, rust_path=metadata-host-static, reference_path=julia-base, fixture={'input_shape': [4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 8192 | 263.4 | 12.8 | 3.6% | ok |
| followup_metadata_reshape_view_metadata | — | #2040 #1719 | metadata | tenferro-rs | f64 | case_id=metadata.reshape_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [1024], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 8192 | 287.0 | 7.5 | 3.2% | ok |
| followup_metadata_reshape_view_julia-base | — | #2040 #1719 | julia-base | julia-base | f64 | case_id=metadata.reshape_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [1024], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 63550 | 8.2 | 1.4 | 11.0% | NOISY |
| followup_metadata_reshape_view_metadata-host-dyn | — | #2040 #1719 | metadata-host-dyn | tenferro-rs | f64 | case_id=metadata.reshape_view, rust_path=metadata-host-dyn, reference_path=julia-base, fixture={'input_shape': [1024], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 8192 | 307.6 | 4.4 | 2.9% | ok |
| followup_metadata_reshape_view_metadata-host-static | — | #2040 #1719 | metadata-host-static | tenferro-rs | f64 | case_id=metadata.reshape_view, rust_path=metadata-host-static, reference_path=julia-base, fixture={'input_shape': [1024], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | 8192 | 290.8 | 17.2 | 5.1% | ok |
| lu_batched_f64_factor_n8_b1024 | — | #2142 | tenferro | tenferro-rs | f64 | n=8, batch=1024, op=factor | 4 | 8 | 157459.2 | 2772.4 | 2.0% | ok |
| lu_batched_f64_factor_n8_b1024_host | — | #2142 | host | rust-loop | f64 | n=8, batch=1024, op=factor | 4 | 8 | 414126.9 | 4112.7 | 0.9% | ok |
| lu_batched_f64_solve_n8_b1024 | — | #2142 | tenferro | tenferro-rs | f64 | n=8, batch=1024, op=solve | 4 | 32 | 106233.8 | 2965.1 | 17.4% | NOISY |
| lu_batched_f64_solve_n8_b1024_pytorch | — | #2142 | pytorch | pytorch-cpu | f64 | n=8, batch=1024, op=solve | 4 | 8 | 233343.8 | 1175.1 | 1.0% | ok |
| lu_batched_f64_factor_n16_b1024 | — | #2142 | tenferro | tenferro-rs | f64 | n=16, batch=1024, op=factor | 4 | 4 | 566165.5 | 10504.2 | 27.0% | NOISY |
| lu_batched_f64_factor_n16_b1024_host | — | #2142 | host | rust-loop | f64 | n=16, batch=1024, op=factor | 4 | 2 | 1804718.0 | 21087.2 | 1.1% | ok |
| lu_batched_f64_solve_n16_b1024 | — | #2142 | tenferro | tenferro-rs | f64 | n=16, batch=1024, op=solve | 4 | 8 | 247592.2 | 2501.2 | 0.8% | ok |
| lu_batched_f64_solve_n16_b1024_pytorch | — | #2142 | pytorch | pytorch-cpu | f64 | n=16, batch=1024, op=solve | 4 | 8 | 461295.1 | 1600.4 | 0.7% | ok |
| small_grad_qr_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=qr, n=4 | 4 | 64 | 27908.6 | 244.6 | 1.0% | ok |
| small_grad_qr_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=qr, n=4 | 4 | 32 | 75346.0 | 1093.9 | 2.0% | ok |
| small_grad_qr_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=qr, n=16 | 4 | 64 | 39813.1 | 718.3 | 1.3% | ok |
| small_grad_qr_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=qr, n=16 | 4 | 32 | 85464.7 | 1392.9 | 1.0% | ok |
| small_grad_eigh_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=eigh, n=4 | 4 | 64 | 37491.8 | 485.9 | 0.8% | ok |
| small_grad_eigh_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=eigh, n=4 | 4 | 64 | 54753.6 | 866.0 | 2.1% | ok |
| small_grad_eigh_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=eigh, n=16 | 4 | 32 | 71112.5 | 635.0 | 0.8% | ok |
| small_grad_eigh_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=eigh, n=16 | 4 | 32 | 68413.8 | 1704.1 | 1.9% | ok |
| small_grad_lu_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=lu, n=4 | 4 | 128 | 21068.2 | 226.2 | 0.6% | ok |
| small_grad_lu_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=lu, n=4 | 4 | 32 | 85369.4 | 762.4 | 0.9% | ok |
| small_grad_lu_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=lu, n=16 | 4 | 64 | 27484.3 | 585.9 | 4.3% | ok |
| small_grad_lu_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=lu, n=16 | 4 | 32 | 89327.4 | 910.1 | 53.8% | NOISY |
| small_grad_svd_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=svd, n=4 | 4 | 32 | 57670.2 | 616.1 | 6.1% | ok |
| small_grad_svd_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=svd, n=4 | 4 | 32 | 81869.1 | 2273.5 | 1.6% | ok |
| small_grad_svd_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=svd, n=16 | 4 | 16 | 113443.4 | 1052.2 | 2.2% | ok |
| small_grad_svd_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=svd, n=16 | 4 | 32 | 108651.0 | 1084.5 | 1.0% | ok |
| small_grad_solve_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=solve, n=4 | 4 | 128 | 14103.2 | 60.7 | 2.1% | ok |
| small_grad_solve_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=solve, n=4 | 4 | 64 | 44124.9 | 460.7 | 0.7% | ok |
| small_grad_solve_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=solve, n=16 | 4 | 128 | 19837.0 | 231.2 | 0.8% | ok |
| small_grad_solve_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=solve, n=16 | 4 | 64 | 49330.1 | 420.0 | 1.1% | ok |
| fft_contiguous_axis_c64_fft-executor_n128 | contiguous_axis | #1765 | fft-executor | tenferro-rs | c64 | n=128, layout_class=contiguous_axis, axis=0 | 4 | 1 | 2966083.0 | 22220.0 | 0.7% | ok |
| fft_contiguous_axis_c64_pytorch_n128 | contiguous_axis | #1765 | pytorch | pytorch-cpu | c64 | n=128, layout_class=contiguous_axis, axis=2 | 4 | 1 | 4806365.0 | 196700.5 | 2.8% | ok |
| fft_strided_axis_c64_fft-executor_n128 | strided_axis | #1765 | fft-executor | tenferro-rs | c64 | n=128, layout_class=strided_axis, axis=2 | 4 | 1 | 4981702.0 | 17510.0 | 0.4% | ok |
| fft_strided_axis_c64_pytorch_n128 | strided_axis | #1765 | pytorch | pytorch-cpu | c64 | n=128, layout_class=strided_axis, axis=0 | 4 | 1 | 5435715.0 | 140633.0 | 1.5% | ok |
| degenerate_dot_hadamard_f64_dot-general-shared_n1024 | — | #2111 | dot-general-shared | tenferro-rs | f64 | form=hadamard, n=1024 | 4 | 4 | 423308.2 | 2819.0 | 3.4% | ok |
| degenerate_dot_hadamard_f64_pytorch_n1024 | — | #2111 | pytorch | pytorch-cpu | f64 | form=hadamard, n=1024 | 4 | 4 | 415105.2 | 26817.1 | 51.7% | NOISY |
| degenerate_dot_outer_f64_dot-general-shared_n1024 | — | #2111 | dot-general-shared | tenferro-rs | f64 | form=outer, n=1024 | 4 | 4 | 155134.8 | 5314.8 | 11.7% | NOISY |
| degenerate_dot_outer_f64_pytorch_n1024 | — | #2111 | pytorch | pytorch-cpu | f64 | form=outer, n=1024 | 4 | 8 | 714079.6 | 28694.5 | 4.6% | ok |
| degenerate_dot_rank0_f64_dot-general-shared_n1024 | — | #2111 | dot-general-shared | tenferro-rs | f64 | form=rank0, n=1024 | 4 | 1 | 5953120.0 | 293633.5 | 3.7% | ok |
| degenerate_dot_rank0_f64_pytorch_n1024 | — | #2111 | pytorch | pytorch-cpu | f64 | form=rank0, n=1024 | 4 | 4 | 283071.8 | 7171.5 | 10.0% | NOISY |
| erased_add_f64_session-add_n256 | — | #1766 | session-add | tenferro-rs | f64 | n=256 | 4 | 2048 | 626.8 | 34.7 | 11.8% | NOISY |
| erased_add_f64_pytorch_n256 | — | #1766 | pytorch | pytorch-cpu | f64 | n=256 | 4 | 2048 | 1043.9 | 21.9 | 5.4% | ok |
| erased_add_f64_session-add_n4096 | — | #1766 | session-add | tenferro-rs | f64 | n=4096 | 4 | 256 | 2143.7 | 130.6 | 10.8% | NOISY |
| erased_add_f64_pytorch_n4096 | — | #1766 | pytorch | pytorch-cpu | f64 | n=4096 | 4 | 1024 | 2509.1 | 49.1 | 7.9% | ok |
| erased_add_f64_session-add_n1048576 | — | #1766 | session-add | tenferro-rs | f64 | n=1048576 | 4 | 4 | 437164.8 | 12987.5 | 4.6% | ok |
| erased_add_f64_pytorch_n1048576 | — | #1766 | pytorch | pytorch-cpu | f64 | n=1048576 | 4 | 4 | 414062.5 | 1769.4 | 11.5% | NOISY |
| axpby_strided_source_f64_1024x1024_t4 | — | #2220 #2214 | strided-source | tenferro-rs | f64 | n=1024 | 4 | 2 | 771833.0 | 59110.8 | 8.8% | ok |
| axpby_contiguous_source_f64_1024x1024_t4 | — | #2220 #2214 | contiguous-source | tenferro-rs | f64 | n=1024 | 4 | 8 | 300445.8 | 17838.5 | 4.3% | ok |
| axpby_strided_source_f64_1024x1024_host_t4 | — | #2220 #2214 | host | rust-loop | f64 | n=1024 | 4 | 2 | 1746103.5 | 6949.2 | 0.9% | ok |
| erased_construct_f64_col_n8 | — | #2177 | col-major | tenferro-rs | f64 | n=8, layout=col | 4 | 16384 | 77.4 | 2.9 | 25.1% | NOISY |
| erased_construct_f64_row_n8 | — | #2177 | row-major | tenferro-rs | f64 | n=8, layout=row | 4 | 16384 | 150.9 | 2.8 | 12.6% | NOISY |
| erased_construct_f64_col_n4096 | — | #2177 | col-major | tenferro-rs | f64 | n=4096, layout=col | 4 | 16384 | 174.5 | 3.9 | 1.1% | ok |
| erased_construct_f64_row_n4096 | — | #2177 | row-major | tenferro-rs | f64 | n=4096, layout=row | 4 | 128 | 15317.5 | 367.1 | 1.5% | ok |
| erased_construct_f64_col_n65536 | — | #2177 | col-major | tenferro-rs | f64 | n=65536, layout=col | 4 | 1024 | 96.7 | 1.8 | 4.6% | ok |
| erased_construct_f64_row_n65536 | — | #2177 | row-major | tenferro-rs | f64 | n=65536, layout=row | 4 | 8 | 254617.8 | 9293.4 | 10.5% | NOISY |
| eager_small_leaf_f64_eager-held-session | — | #1704 | eager-held-session | tenferro-rs | f64 | op=leaf | 4 | 4096 | 425.7 | 9.5 | 8.0% | ok |
| eager_small_add_f64_eager-held-session | — | #1667 | eager-held-session | tenferro-rs | f64 | op=add | 4 | 4096 | 659.8 | 13.9 | 2.5% | ok |
| eager_small_add_f64_pytorch | — | #1667 | pytorch | pytorch-cpu | f64 | op=add | 4 | 2048 | 986.6 | 4.6 | 0.5% | ok |
| eager_small_gemm_f64_eager-held-session | — | #1904 | eager-held-session | tenferro-rs | f64 | op=gemm | 4 | 1024 | 1593.3 | 5.8 | 2.9% | ok |
| eager_small_gemm_f64_pytorch | — | #1904 | pytorch | pytorch-cpu | f64 | op=gemm | 4 | 2048 | 1119.8 | 10.6 | 0.8% | ok |
| trace_metadata_trace-fold_f32_1024x64_k50 | — | #2226 #2238 | trace-fold | tenferro-rs | f32 | rows=1024, cols=64, steps=50 | 4 | 2 | 1336268.0 | 4496.2 | 0.5% | ok |
| trace_metadata_trace-outputs_f32_1024x64_k50 | — | #2226 #2238 | trace-outputs | tenferro-rs | f32 | rows=1024, cols=64, steps=50 | 4 | 1 | 2306275.0 | 40892.5 | 1.3% | ok |
| trace_metadata_eager_f32_1024x64_k50 | — | #2226 #2238 | eager | tenferro-rs | f32 | rows=1024, cols=64, steps=50 | 4 | 2 | 1302713.5 | 5758.5 | 0.8% | ok |
| trace_metadata_pytorch_f32_1024x64_k50 | — | #2226 #2238 | pytorch | pytorch-cpu | f32 | rows=1024, cols=64, steps=50 | 4 | 2 | 1324615.0 | 3087.2 | 0.3% | ok |
| trace_metadata_fixed_neg_f32_8 | — | #2226 #2238 | trace-fold | tenferro-rs | f32 | rows=8, cols=1, steps=0 | 4 | 2048 | 1365.7 | 4.9 | 0.7% | ok |
| dot_general_l1_f32_mm16_t4 | — | #2764 #2979 #2964 #2922 | dot-general-into | tenferro-rs | f32 | n=16 | 4 | 8192 | 191.1 | 0.6 | 0.5% | ok |
| dot_general_l1_f32_mm16_t4_pytorch | — | #2764 #2979 #2964 #2922 | pytorch | pytorch-cpu | f32 | n=16 | 4 | 2048 | 1016.2 | 11.3 | 4.9% | ok |
| dot_general_l1_c32_mm16_t4 | — | #2764 #2979 #2964 #2922 | dot-general-into | tenferro-rs | c32 | n=16 | 4 | 4096 | 631.4 | 1.9 | 0.2% | ok |
| dot_general_l1_c32_mm16_t4_pytorch | — | #2764 #2979 #2964 #2922 | pytorch | pytorch-cpu | c32 | n=16 | 4 | 2048 | 1288.7 | 15.8 | 0.8% | ok |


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
