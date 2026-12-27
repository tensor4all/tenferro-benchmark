# CPU Performance-Issue Workloads

- Suite: `cpu/perf_issues`
- Raw run: `data/results/mac-cpu/cpu/perf_issues/20261227_185141`

## CPU Information

- Model: `Apple M1 (Virtual)`
- Vendor: `Apple`
- Logical CPUs: `3`
- Physical CPUs: `3`
- Sockets: `1`
- Cores per socket: `3`
- Threads per core: `1`
- NUMA nodes: `1`
- Performance levels: `Standard: 3 physical / 3 logical (L1i 192 KiB, L1d 128 KiB, L2 12 MiB, 3 CPUs/L2)`
- Python platform: `macOS-26.7.3-arm64-arm-64bit-Mach-O`
- Container: `none`

## run_t1

Full metadata: `data/results/mac-cpu/cpu/perf_issues/20261227_185141/run_t1.yaml`

```yaml
timestamp: '2026-12-27T18:51:41Z'
tenferro_rs:
  path: /Users/runner/work/tenferro-benchmark/tenferro-benchmark/extern/tenferro-rs
  commit: 4a9a7fdca885c1717fdf5a7c7c6246920e796dcd
  dirty: false
  features:
  - native
  resolved_path: /Users/runner/work/tenferro-benchmark/tenferro-benchmark/extern/tenferro-rs
environment:
  container: none
  hostname: iad20-fj919-ec1e827e-fa76-4f0d-bd11-301e5031deeb-02CCEC0E65F8.local
  os: macOS-26.7.3-arm64-arm-64bit-Mach-O
  arch: arm64
  cpu: arm
  affinity:
    pinning: none
    requested_measured_cpus: null
    observer_cpus: null
    override_of: null
    thread_budget: '1'
    measured_cpus: null
    l3_domains: null
    cpu_boost: null
    scaling_governor: null
    scaling_driver: null
  env:
    OMP_NUM_THREADS: '1'
    OMP_THREAD_LIMIT: '1'
    OMP_DYNAMIC: 'FALSE'
    RAYON_NUM_THREADS: '1'
    BENCHMARK_TARGET_PROFILE: mac-cpu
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
    BENCHMARK_BUILD_PROFILE: release
    RUSTC_VERSION: rustc 1.101.0 (4fe83d837 2026-12-22)
    BENCH_INSTANCE: null
```

## run_t4

Full metadata: `data/results/mac-cpu/cpu/perf_issues/20261227_185141/run_t4.yaml`

```yaml
timestamp: '2026-12-27T18:53:03Z'
tenferro_rs:
  path: /Users/runner/work/tenferro-benchmark/tenferro-benchmark/extern/tenferro-rs
  commit: 4a9a7fdca885c1717fdf5a7c7c6246920e796dcd
  dirty: false
  features:
  - native
  resolved_path: /Users/runner/work/tenferro-benchmark/tenferro-benchmark/extern/tenferro-rs
environment:
  container: none
  hostname: iad20-fj919-ec1e827e-fa76-4f0d-bd11-301e5031deeb-02CCEC0E65F8.local
  os: macOS-26.7.3-arm64-arm-64bit-Mach-O
  arch: arm64
  cpu: arm
  affinity:
    pinning: none
    requested_measured_cpus: null
    observer_cpus: null
    override_of: null
    thread_budget: '4'
    measured_cpus: null
    l3_domains: null
    cpu_boost: null
    scaling_governor: null
    scaling_driver: null
  env:
    OMP_NUM_THREADS: '4'
    OMP_THREAD_LIMIT: '4'
    OMP_DYNAMIC: 'FALSE'
    RAYON_NUM_THREADS: '4'
    BENCHMARK_TARGET_PROFILE: mac-cpu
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
    BENCHMARK_BUILD_PROFILE: release
    RUSTC_VERSION: rustc 1.101.0 (4fe83d837 2026-12-22)
    BENCH_INSTANCE: null
```

## Case status

- Manifest: `cpu/perf_issues` version 33, coverage `quick`, effort `standard`
- Expected 880, selected 880, executed 692, unsupported 0, failed 0, skipped 188, missing 0, noisy 404.
- Complete: **NO** — only executed cases count as covered; unsupported, skipped, failed, missing and unselected cases never do.

| expected | selected | executed | unsupported | failed | skipped | missing | noisy |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 880 | 880 | 692 | 0 | 0 | 188 | 0 | 404 |

- Skipped: `activation_erf_f32_eager-single-call_1024x64@t1`, `activation_erf_f32_pytorch_1024x64@t1`, `activation_sigmoid_f32_eager-single-call_1024x64@t1`, `activation_sigmoid_f32_pytorch_1024x64@t1`, `activation_silu_f32_eager-single-call_1024x64@t1`, `activation_silu_f32_pytorch_1024x64@t1`, `activation_softplus_f32_eager-single-call_1024x64@t1`, `activation_softplus_f32_pytorch_1024x64@t1`, `activation_gelu_tanh_f32_eager-single-call_1024x64@t1`, `activation_gelu_tanh_f32_pytorch_1024x64@t1`, `followup_structural_broadcast_in_dim_direct-shared@t1`, `followup_structural_broadcast_in_dim_pytorch@t1`, `followup_real_tanh_direct-shared@t1`, `followup_real_tanh_jax@t1`, `followup_real_log1p_direct-shared@t1`, `followup_real_log1p_pytorch@t1`, `followup_real_cos_direct-shared@t1`, `followup_real_cos_pytorch@t1`, `followup_real_sin_direct-shared@t1`, `followup_real_sin_pytorch@t1`, `followup_real_exp_direct-shared@t1`, `followup_real_exp_jax@t1`, `followup_real_expm1_direct-shared@t1`, `followup_real_expm1_jax@t1`, `followup_real_pow_direct-shared@t1`, `followup_real_pow_pytorch@t1`, `followup_complex_exp_direct-shared@t1`, `followup_complex_exp_julia-base@t1`, `followup_real_log_direct-shared@t1`, `followup_real_log_pytorch@t1`, `followup_real_reduce_max_axis1_direct-shared@t1`, `followup_real_reduce_max_axis1_julia-base@t1`, `followup_real_reduce_prod_strided_axis_direct-shared@t1`, `followup_real_reduce_prod_strided_axis_pytorch@t1`, `followup_real_reduce_sum_strided_axis_direct-shared@t1`, `followup_real_reduce_sum_strided_axis_pytorch@t1`, `followup_real_reduce_max_axis0_direct-shared@t1`, `followup_real_reduce_max_axis0_julia-base@t1`, `followup_real_reduce_min_axis1_direct-shared@t1`, `followup_real_reduce_min_axis1_julia-base@t1` (+148 more)
- Noisy: `two_operand_einsum_f64_2x2_string@t1`, `two_operand_einsum_f64_2x2_subscripts@t1`, `two_operand_einsum_f64_2x2_prepared@t1`, `two_operand_einsum_f64_2x2_dot-general@t1`, `two_operand_einsum_f64_2x2_pytorch@t1`, `two_operand_einsum_f64_16x16_string@t1`, `two_operand_einsum_c64_2x2_pytorch@t1`, `two_operand_einsum_c64_16x16_string@t1`, `two_operand_einsum_f64_abc_cef_abef_string@t1`, `two_operand_einsum_f64_abc_cef_abef_subscripts@t1`, `two_operand_einsum_f64_abc_cef_abef_prepared@t1`, `two_operand_einsum_f64_abc_cef_abef_dot-general@t1`, `two_operand_einsum_f64_abc_cef_abef_pytorch@t1`, `decode_proj_f32_faer-direct_in1024_out1024_len8@t1`, `decode_proj_f32_faer-direct_in1024_out4096_len8@t1`, `decode_proj_f32_host-sgemm_in1024_out4096_len8@t1`, `decode_proj_f32_eager-shared_in1024_out4096_len64@t1`, `decode_proj_f32_faer-direct_in1024_out4096_len64@t1`, `decode_proj_f32_host-sgemm_in1024_out4096_len64@t1`, `decode_proj_f32_faer-direct_in1024_out4096_len512@t1`, `decode_proj_f32_host-sgemm_in1024_out4096_len512@t1`, `decode_proj_f32_pytorch_in1024_out4096_len512@t1`, `decode_proj_contiguous_operand_f32_prepared_in1024_out1024_len8_t1@t1`, `gemm_c64_mm256_t1@t1`, `gemm_f64_mm256_t1@t1`, `conj_dot_f64_dot-general-rank1_len100@t1`, `conj_dot_f64_portable-loop_len100@t1`, `conj_dot_f64_pytorch-vdot_len100@t1`, `conj_dot_f64_portable-loop_len10000@t1`, `conj_dot_f64_pytorch-vdot_len10000@t1`, `conj_dot_f64_dot-general-rank1_len1000000@t1`, `conj_dot_f64_portable-loop_len1000000@t1`, `conj_dot_f64_pytorch-vdot_len1000000@t1`, `conj_dot_c64_dot-general-rank1_len100@t1`, `conj_dot_c64_pytorch-vdot_len100@t1`, `conj_dot_c64_portable-loop_len10000@t1`, `conj_dot_c64_pytorch-vdot_len10000@t1`, `conj_dot_c64_dot-general-rank1_len1000000@t1`, `conj_dot_c64_portable-loop_len1000000@t1`, `small_solve_f64_pytorch-solve-batched_k16_b64@t1` (+364 more)

Numerical checks: **692/880 recorded rows passed** (case × thread count).

## Steady-state operation rows

Each batch is one wall-clock interval over many operations; every output is retained until the clock stops. Median and inclusive IQR are per operation, in nanoseconds; CoV is sample standard deviation / mean (NOISY means CoV > 10%, a descriptive label only). Setup (inputs, backends, runtimes, session entry, tracing/compilation, preparation) is outside timing; Planning intrinsic to a one-shot public API stays inside that call and is named in its timer note; faer-direct and host-sgemm write into a preallocated output, the tenferro and PyTorch arms allocate their output. The thin_complex_gemm faer-direct arm instead allocates its output inside timing to match its product references. `reference_for` in the case file names the case each reference arm is compared with. GPU batches end with one device synchronize (a per-call synchronize where the transfer is the operation); the Threads column is the host thread setting.

### Compute- and bandwidth-bound operations

| Case ID | Layout class | Issues | Arm | Backend | Dtype | Workload | Threads | Ops/batch | Median ns/op | IQR ns | CoV | Status |
|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|---|
| eager_leaf_import_f32_variable_from_1024x1024 | — | #2771 | owned-import | tenferro-rs | f32 | rows=1024, cols=1024, op=variable_from | 1 | 128 | 461.6 | 335.0 | 52.7% | NOISY |
| eager_leaf_import_f32_variable_from_1024x1024_payload-build | — | #2771 | payload-build | tenferro-rs | f32 | rows=1024, cols=1024, op=variable_from | 1 | 8 | 185171.9 | 97000.0 | 25.9% | NOISY |
| eager_leaf_owned_f64_constant_from_2048x2048_t1 | — | #2771 #2860 | eager-leaf-import | tenferro-rs | f64 | op=constant_from, shape=[2048, 2048] | 1 | 16 | 942.7 | 147.1 | 28.0% | NOISY |
| eager_leaf_owned_f64_constant_from_2048x2048_pytorch_t1 | — | #2771 #2860 | pytorch-zero-copy | pytorch-cpu | f64 | op=constant_from, shape=[2048, 2048] | 1 | 8192 | 385.6 | 110.6 | 24.5% | NOISY |
| eager_leaf_owned_f64_constant_from_2048x2048_copy_control_t1 | — | #2771 #2860 | copy-control | rust-loop | f64 | op=constant_from, shape=[2048, 2048] | 1 | 2 | 1645437.5 | 397385.2 | 12.6% | NOISY |
| eager_leaf_owned_f64_variable_from_2048x2048_t1 | — | #2771 #2860 | eager-leaf-import | tenferro-rs | f64 | op=variable_from, shape=[2048, 2048] | 1 | 16 | 1083.4 | 506.5 | 50.8% | NOISY |
| eager_leaf_owned_f64_variable_from_2048x2048_pytorch_t1 | — | #2771 #2860 | pytorch-zero-copy | pytorch-cpu | f64 | op=variable_from, shape=[2048, 2048] | 1 | 4096 | 410.6 | 46.4 | 6.7% | ok |
| eager_leaf_owned_f64_variable_from_2048x2048_copy_control_t1 | — | #2771 #2860 | copy-control | rust-loop | f64 | op=variable_from, shape=[2048, 2048] | 1 | 2 | 1374812.5 | 66187.8 | 6.7% | ok |
| softmax_f64_pool_serial_1024x4096 | — | #2273 #2274 #2276 | serial | tenferro-rs | f64 | rows=1024, cols=4096, axis=0 | 1 | 1 | 15814834.0 | 762500.0 | 11.0% | NOISY |
| softmax_f64_pool_pytorch_t1_1024x4096 | — | #2273 #2274 #2276 | pytorch | pytorch-cpu | f64 | rows=1024, cols=4096, axis=0 | 1 | 1 | 19128042.0 | 1413687.5 | 9.1% | ok |
| small_batched_matmul_c64_2x2_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=2, batch=32769, mode=overwrite | 1 | 16 | 185234.4 | 18440.1 | 35.4% | NOISY |
| small_batched_matmul_c64_2x2_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=2, batch=32769, mode=overwrite | 1 | 16 | 140333.3 | 6105.4 | 3.6% | ok |
| small_batched_matmul_c64_2x2_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=2, batch=32769, mode=accumulate | 1 | 16 | 234864.6 | 17451.8 | 6.2% | ok |
| small_batched_matmul_c64_2x2_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=2, batch=32769, mode=accumulate | 1 | 16 | 173195.3 | 37623.7 | 33.5% | NOISY |
| small_batched_matmul_c64_3x3_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=3, batch=4096, mode=overwrite | 1 | 32 | 87800.8 | 8517.6 | 19.0% | NOISY |
| small_batched_matmul_c64_3x3_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=3, batch=4096, mode=overwrite | 1 | 32 | 85269.5 | 15837.2 | 10.6% | NOISY |
| small_batched_matmul_c64_3x3_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=3, batch=4096, mode=accumulate | 1 | 16 | 94903.7 | 45187.5 | 47.6% | NOISY |
| small_batched_matmul_c64_3x3_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=3, batch=4096, mode=accumulate | 1 | 32 | 116294.3 | 56836.6 | 34.4% | NOISY |
| small_batched_matmul_c64_3x3_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=3, batch=32769, mode=overwrite | 1 | 4 | 726416.8 | 44322.8 | 11.6% | NOISY |
| small_batched_matmul_c64_3x3_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=3, batch=32769, mode=overwrite | 1 | 4 | 755604.2 | 158521.0 | 38.3% | NOISY |
| small_batched_matmul_c64_3x3_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=3, batch=32769, mode=accumulate | 1 | 1 | 1407791.0 | 558978.5 | 38.5% | NOISY |
| small_batched_matmul_c64_3x3_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=3, batch=32769, mode=accumulate | 1 | 4 | 558489.5 | 46208.5 | 4.9% | ok |
| small_batched_matmul_c64_4x4_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=4, batch=4096, mode=overwrite | 1 | 16 | 162869.8 | 83850.2 | 43.9% | NOISY |
| small_batched_matmul_c64_4x4_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=4, batch=4096, mode=overwrite | 1 | 16 | 140372.4 | 15931.0 | 53.6% | NOISY |
| small_batched_matmul_c64_4x4_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=4, batch=4096, mode=accumulate | 1 | 16 | 155442.7 | 8358.1 | 3.3% | ok |
| small_batched_matmul_c64_4x4_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=4, batch=4096, mode=accumulate | 1 | 16 | 138432.3 | 2647.1 | 2.6% | ok |
| small_batched_matmul_c64_4x4_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=4, batch=32769, mode=overwrite | 1 | 2 | 1195083.5 | 74031.5 | 4.7% | ok |
| small_batched_matmul_c64_4x4_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=4, batch=32769, mode=overwrite | 1 | 2 | 1213646.0 | 173750.0 | 12.9% | NOISY |
| small_batched_matmul_c64_4x4_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=4, batch=32769, mode=accumulate | 1 | 2 | 1253604.0 | 37073.2 | 2.9% | ok |
| small_batched_matmul_c64_4x4_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=4, batch=32769, mode=accumulate | 1 | 1 | 1194125.0 | 95062.0 | 5.9% | ok |
| small_batched_matmul_c64_5x5_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=5, batch=4096, mode=overwrite | 1 | 8 | 481755.2 | 333578.1 | 39.0% | NOISY |
| small_batched_matmul_c64_5x5_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=5, batch=4096, mode=overwrite | 1 | 8 | 349489.6 | 69572.9 | 11.5% | NOISY |
| small_batched_matmul_c64_5x5_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=5, batch=4096, mode=accumulate | 1 | 8 | 301828.1 | 39265.6 | 11.9% | NOISY |
| small_batched_matmul_c64_5x5_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=5, batch=4096, mode=accumulate | 1 | 8 | 368171.9 | 30812.5 | 8.3% | ok |
| small_batched_matmul_c64_5x5_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=5, batch=32769, mode=overwrite | 1 | 1 | 2133250.0 | 140124.5 | 4.5% | ok |
| small_batched_matmul_c64_5x5_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=5, batch=32769, mode=overwrite | 1 | 1 | 2707000.0 | 124958.5 | 4.9% | ok |
| small_batched_matmul_c64_5x5_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=5, batch=32769, mode=accumulate | 1 | 1 | 2366667.0 | 103895.5 | 3.4% | ok |
| small_batched_matmul_c64_5x5_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=5, batch=32769, mode=accumulate | 1 | 1 | 2651083.0 | 157875.5 | 14.5% | NOISY |
| small_batched_matmul_c64_8x8_b256_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=8, batch=256, mode=overwrite | 1 | 64 | 46335.9 | 3803.4 | 14.9% | NOISY |
| small_batched_matmul_c64_8x8_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=8, batch=256, mode=overwrite | 1 | 32 | 77682.3 | 5768.2 | 5.9% | ok |
| small_batched_matmul_c64_8x8_b256_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=8, batch=256, mode=accumulate | 1 | 64 | 43130.9 | 2651.0 | 5.6% | ok |
| small_batched_matmul_c64_8x8_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=8, batch=256, mode=accumulate | 1 | 32 | 81532.6 | 4791.0 | 7.2% | ok |
| small_batched_matmul_c64_8x8_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=8, batch=4096, mode=overwrite | 1 | 4 | 767614.5 | 36635.4 | 2.9% | ok |
| small_batched_matmul_c64_8x8_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=8, batch=4096, mode=overwrite | 1 | 2 | 1243625.0 | 76374.8 | 4.3% | ok |
| small_batched_matmul_c64_8x8_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=8, batch=4096, mode=accumulate | 1 | 4 | 724708.2 | 104927.1 | 9.4% | ok |
| small_batched_matmul_c64_8x8_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=8, batch=4096, mode=accumulate | 1 | 2 | 1203250.0 | 84666.8 | 6.7% | ok |
| small_batched_matmul_c64_8x8_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=8, batch=32769, mode=overwrite | 1 | 1 | 5424625.0 | 286500.5 | 4.9% | ok |
| small_batched_matmul_c64_8x8_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=8, batch=32769, mode=overwrite | 1 | 1 | 9257792.0 | 305146.0 | 3.0% | ok |
| small_batched_matmul_c64_8x8_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=8, batch=32769, mode=accumulate | 1 | 1 | 6145792.0 | 2800145.0 | 28.4% | NOISY |
| small_batched_matmul_c64_8x8_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=8, batch=32769, mode=accumulate | 1 | 1 | 13583791.0 | 4241167.0 | 30.6% | NOISY |
| small_batched_matmul_f64_2x2_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=2, batch=32769, mode=overwrite | 1 | 32 | 85362.0 | 17735.7 | 31.1% | NOISY |
| small_batched_matmul_f64_2x2_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=2, batch=32769, mode=overwrite | 1 | 64 | 69301.4 | 21948.6 | 26.7% | NOISY |
| small_batched_matmul_f64_2x2_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=2, batch=32769, mode=accumulate | 1 | 32 | 101475.2 | 23186.2 | 36.9% | NOISY |
| small_batched_matmul_f64_2x2_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=2, batch=32769, mode=accumulate | 1 | 32 | 78793.0 | 5031.9 | 5.9% | ok |
| small_batched_matmul_f64_3x3_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=3, batch=4096, mode=overwrite | 1 | 128 | 23722.0 | 8816.2 | 17.8% | NOISY |
| small_batched_matmul_f64_3x3_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=3, batch=4096, mode=overwrite | 1 | 128 | 20920.2 | 1545.6 | 7.1% | ok |
| small_batched_matmul_f64_3x3_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=3, batch=4096, mode=accumulate | 1 | 128 | 29139.3 | 1261.4 | 3.8% | ok |
| small_batched_matmul_f64_3x3_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=3, batch=4096, mode=accumulate | 1 | 256 | 17545.6 | 4075.3 | 21.9% | NOISY |
| small_batched_matmul_f64_3x3_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=3, batch=32769, mode=overwrite | 1 | 16 | 195700.5 | 6585.9 | 3.5% | ok |
| small_batched_matmul_f64_3x3_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=3, batch=32769, mode=overwrite | 1 | 16 | 185539.1 | 6760.4 | 3.2% | ok |
| small_batched_matmul_f64_3x3_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=3, batch=32769, mode=accumulate | 1 | 8 | 260968.8 | 17046.9 | 4.5% | ok |
| small_batched_matmul_f64_3x3_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=3, batch=32769, mode=accumulate | 1 | 16 | 157453.1 | 9701.8 | 4.7% | ok |
| small_batched_matmul_f64_4x4_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=4, batch=4096, mode=overwrite | 1 | 64 | 47044.3 | 2664.1 | 4.5% | ok |
| small_batched_matmul_f64_4x4_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=4, batch=4096, mode=overwrite | 1 | 128 | 26283.5 | 1279.5 | 3.1% | ok |
| small_batched_matmul_f64_4x4_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=4, batch=4096, mode=accumulate | 1 | 32 | 66104.2 | 4513.7 | 4.3% | ok |
| small_batched_matmul_f64_4x4_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=4, batch=4096, mode=accumulate | 1 | 128 | 29823.2 | 1894.5 | 5.0% | ok |
| small_batched_matmul_f64_4x4_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=4, batch=32769, mode=overwrite | 1 | 8 | 444890.6 | 43893.2 | 6.6% | ok |
| small_batched_matmul_f64_4x4_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=4, batch=32769, mode=overwrite | 1 | 16 | 223375.0 | 4915.4 | 2.1% | ok |
| small_batched_matmul_f64_4x4_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=4, batch=32769, mode=accumulate | 1 | 4 | 527573.0 | 12921.9 | 2.4% | ok |
| small_batched_matmul_f64_4x4_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=4, batch=32769, mode=accumulate | 1 | 8 | 260630.1 | 24005.3 | 7.2% | ok |
| small_batched_matmul_f64_5x5_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=5, batch=4096, mode=overwrite | 1 | 16 | 163776.0 | 6793.0 | 16.6% | NOISY |
| small_batched_matmul_f64_5x5_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=5, batch=4096, mode=overwrite | 1 | 64 | 55507.8 | 4824.9 | 4.8% | ok |
| small_batched_matmul_f64_5x5_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=5, batch=4096, mode=accumulate | 1 | 16 | 189039.1 | 2597.7 | 1.0% | ok |
| small_batched_matmul_f64_5x5_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=5, batch=4096, mode=accumulate | 1 | 64 | 60828.8 | 3650.1 | 4.4% | ok |
| small_batched_matmul_f64_5x5_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=5, batch=32769, mode=overwrite | 1 | 2 | 1234395.5 | 15229.0 | 5.4% | ok |
| small_batched_matmul_f64_5x5_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=5, batch=32769, mode=overwrite | 1 | 8 | 451020.9 | 27567.8 | 4.7% | ok |
| small_batched_matmul_f64_5x5_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=5, batch=32769, mode=accumulate | 1 | 2 | 1562604.0 | 177145.8 | 10.4% | NOISY |
| small_batched_matmul_f64_5x5_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=5, batch=32769, mode=accumulate | 1 | 8 | 507052.1 | 28364.6 | 3.4% | ok |
| small_batched_matmul_f64_8x8_b256_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=8, batch=256, mode=overwrite | 1 | 128 | 20569.3 | 1661.0 | 5.4% | ok |
| small_batched_matmul_f64_8x8_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=8, batch=256, mode=overwrite | 1 | 256 | 15857.3 | 530.8 | 2.7% | ok |
| small_batched_matmul_f64_8x8_b256_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=8, batch=256, mode=accumulate | 1 | 128 | 19457.4 | 655.3 | 3.4% | ok |
| small_batched_matmul_f64_8x8_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=8, batch=256, mode=accumulate | 1 | 128 | 17347.7 | 805.3 | 4.4% | ok |
| small_batched_matmul_f64_8x8_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=8, batch=4096, mode=overwrite | 1 | 8 | 311546.9 | 14140.6 | 3.9% | ok |
| small_batched_matmul_f64_8x8_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=8, batch=4096, mode=overwrite | 1 | 8 | 270229.1 | 15895.8 | 5.5% | ok |
| small_batched_matmul_f64_8x8_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=8, batch=4096, mode=accumulate | 1 | 8 | 302198.0 | 22013.0 | 4.5% | ok |
| small_batched_matmul_f64_8x8_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=8, batch=4096, mode=accumulate | 1 | 8 | 287697.9 | 10895.8 | 3.8% | ok |
| small_batched_matmul_f64_8x8_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=8, batch=32769, mode=overwrite | 1 | 1 | 2514333.0 | 322396.0 | 6.9% | ok |
| small_batched_matmul_f64_8x8_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=8, batch=32769, mode=overwrite | 1 | 1 | 2140041.0 | 212041.5 | 9.2% | ok |
| small_batched_matmul_f64_8x8_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=8, batch=32769, mode=accumulate | 1 | 1 | 2457209.0 | 106250.0 | 6.5% | ok |
| small_batched_matmul_f64_8x8_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=8, batch=32769, mode=accumulate | 1 | 1 | 2473417.0 | 169396.0 | 4.8% | ok |
| transposed_block_view_c64_2x2_b4096 | — | #2752 | view | tenferro-rs | c64 | n=2, batch=4096 | 1 | 64 | 18550.8 | 2243.5 | 7.4% | ok |
| transposed_block_copy_c64_2x2_b4096 | — | #2752 | copy | tenferro-rs | c64 | n=2, batch=4096 | 1 | 64 | 25286.5 | 2992.9 | 17.4% | NOISY |
| transposed_block_view_c64_4x4_b4096 | — | #2752 | view | tenferro-rs | c64 | n=4, batch=4096 | 1 | 16 | 79528.7 | 6087.2 | 10.9% | NOISY |
| transposed_block_copy_c64_4x4_b4096 | — | #2752 | copy | tenferro-rs | c64 | n=4, batch=4096 | 1 | 16 | 94208.4 | 3561.2 | 4.2% | ok |
| transposed_block_view_f64_2x2_b4096 | — | #2752 | view | tenferro-rs | f64 | n=2, batch=4096 | 1 | 64 | 11457.0 | 1091.5 | 7.3% | ok |
| transposed_block_copy_f64_2x2_b4096 | — | #2752 | copy | tenferro-rs | f64 | n=2, batch=4096 | 1 | 64 | 16791.7 | 1944.0 | 9.9% | ok |
| transposed_block_view_f64_4x4_b4096 | — | #2752 | view | tenferro-rs | f64 | n=4, batch=4096 | 1 | 32 | 47035.2 | 3471.3 | 7.7% | ok |
| transposed_block_copy_f64_4x4_b4096 | — | #2752 | copy | tenferro-rs | f64 | n=4, batch=4096 | 1 | 32 | 47910.2 | 1224.0 | 5.2% | ok |
| gemm_f32_mm256_t1 | — | #2764 #2979 #2964 #2922 | dot-general-into | tenferro-rs | f32 | n=256 | 1 | 8 | 392645.8 | 6747.4 | 1.8% | ok |
| gemm_f32_mm256_t1_pytorch | — | #2764 #2979 #2964 #2922 | pytorch | pytorch-cpu | f32 | n=256 | 1 | 64 | 36329.4 | 3391.6 | 6.0% | ok |
| gemm_c32_mm256_t1 | — | #2764 #2979 #2964 #2922 | dot-general-into | tenferro-rs | c32 | n=256 | 1 | 1 | 2515916.0 | 44417.0 | 2.8% | ok |
| gemm_c32_mm256_t1_pytorch | — | #2764 #2979 #2964 #2922 | pytorch | pytorch-cpu | c32 | n=256 | 1 | 8 | 231349.0 | 7192.7 | 3.8% | ok |
| eager_sampled_einsum_at_f64_l24_r16_g32_b2048 | — | #637 | eager-at | tenferro-rs | f64 | l=24, r=16, g=32, b=2048 | 1 | 2 | 989896.0 | 23958.2 | 1.6% | ok |
| eager_sampled_einsum_at_prepared_f64_l24_r16_g32_b2048 | — | #637 | prepared-plan | tenferro-rs | f64 | l=24, r=16, g=32, b=2048 | 1 | 4 | 1064448.0 | 103906.1 | 28.7% | NOISY |
| eager_sampled_einsum_at_f64_l24_r16_g32_b2048_pytorch | — | #637 | pytorch | pytorch-cpu | f64 | l=24, r=16, g=32, b=2048 | 1 | 1 | 10411375.0 | 594230.0 | 8.9% | ok |
| eager_leaf_owned_f64_constant_from_2048x2048_t4 | — | #2771 #2860 | eager-leaf-import | tenferro-rs | f64 | op=constant_from, shape=[2048, 2048] | 4 | 16 | 528.7 | 296.8 | 31.2% | NOISY |
| eager_leaf_owned_f64_constant_from_2048x2048_pytorch_t4 | — | #2771 #2860 | pytorch-zero-copy | pytorch-cpu | f64 | op=constant_from, shape=[2048, 2048] | 4 | 8192 | 382.5 | 22.2 | 4.9% | ok |
| eager_leaf_owned_f64_constant_from_2048x2048_copy_control_t4 | — | #2771 #2860 | copy-control | rust-loop | f64 | op=constant_from, shape=[2048, 2048] | 4 | 2 | 1429854.5 | 74729.5 | 6.5% | ok |
| eager_leaf_owned_f64_variable_from_2048x2048_t4 | — | #2771 #2860 | eager-leaf-import | tenferro-rs | f64 | op=variable_from, shape=[2048, 2048] | 4 | 16 | 927.1 | 221.4 | 26.1% | NOISY |
| eager_leaf_owned_f64_variable_from_2048x2048_pytorch_t4 | — | #2771 #2860 | pytorch-zero-copy | pytorch-cpu | f64 | op=variable_from, shape=[2048, 2048] | 4 | 8192 | 383.3 | 48.8 | 217.7% | NOISY |
| eager_leaf_owned_f64_variable_from_2048x2048_copy_control_t4 | — | #2771 #2860 | copy-control | rust-loop | f64 | op=variable_from, shape=[2048, 2048] | 4 | 2 | 1339354.5 | 50708.5 | 9.5% | ok |
| softmax_f64_pool_pool4_1024x4096 | — | #2273 #2274 #2276 | pool4 | tenferro-rs | f64 | rows=1024, cols=4096, axis=0 | 4 | 1 | 10017042.0 | 1472395.5 | 11.6% | NOISY |
| softmax_f64_pool_pytorch_t4_1024x4096 | — | #2273 #2274 #2276 | pytorch | pytorch-cpu | f64 | rows=1024, cols=4096, axis=0 | 4 | 1 | 11702292.0 | 3143103.0 | 21.3% | NOISY |
| gemm_f32_mm256_t4 | — | #2764 #2979 #2964 #2922 | dot-general-into | tenferro-rs | f32 | n=256 | 4 | 8 | 365838.6 | 162747.4 | 24.8% | NOISY |
| gemm_f32_mm256_t4_pytorch | — | #2764 #2979 #2964 #2922 | pytorch | pytorch-cpu | f32 | n=256 | 4 | 64 | 35968.8 | 1521.5 | 3.1% | ok |
| gemm_c32_mm256_t4 | — | #2764 #2979 #2964 #2922 | dot-general-into | tenferro-rs | c32 | n=256 | 4 | 2 | 1949354.0 | 825146.0 | 27.5% | NOISY |
| gemm_c32_mm256_t4_pytorch | — | #2764 #2979 #2964 #2922 | pytorch | pytorch-cpu | c32 | n=256 | 4 | 4 | 320781.2 | 90161.5 | 26.8% | NOISY |

### Latency and per-call overhead

These rows measure dispatch/operation latency; they do not measure compute throughput.

| Case ID | Layout class | Issues | Arm | Backend | Dtype | Workload | Threads | Ops/batch | Median ns/op | IQR ns | CoV | Status |
|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|---|
| two_operand_einsum_f64_2x2_string | — | #2325 #2324 | string | tenferro-rs | f64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 1024 | 3291.7 | 2045.1 | 34.1% | NOISY |
| two_operand_einsum_f64_2x2_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | f64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 2048 | 2274.6 | 1549.7 | 35.9% | NOISY |
| two_operand_einsum_f64_2x2_prepared | — | #2325 #2324 | prepared | tenferro-rs | f64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 2048 | 1015.0 | 644.2 | 46.5% | NOISY |
| two_operand_einsum_f64_2x2_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | f64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 4096 | 1542.8 | 1029.4 | 37.7% | NOISY |
| two_operand_einsum_f64_2x2_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | f64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 256 | 7403.6 | 212.4 | 45.4% | NOISY |
| two_operand_einsum_f64_16x16_string | — | #2325 #2324 | string | tenferro-rs | f64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 256 | 2717.8 | 342.9 | 48.9% | NOISY |
| two_operand_einsum_f64_16x16_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | f64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 1024 | 1739.7 | 93.4 | 3.7% | ok |
| two_operand_einsum_f64_16x16_prepared | — | #2325 #2324 | prepared | tenferro-rs | f64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 1024 | 1412.2 | 18.3 | 1.0% | ok |
| two_operand_einsum_f64_16x16_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | f64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 2048 | 1234.9 | 10.6 | 0.6% | ok |
| two_operand_einsum_f64_16x16_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | f64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 256 | 9944.5 | 206.9 | 3.1% | ok |
| two_operand_einsum_c64_2x2_string | — | #2325 #2324 | string | tenferro-rs | c64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 1024 | 1986.2 | 116.2 | 4.7% | ok |
| two_operand_einsum_c64_2x2_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | c64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 2048 | 1199.8 | 125.1 | 7.6% | ok |
| two_operand_einsum_c64_2x2_prepared | — | #2325 #2324 | prepared | tenferro-rs | c64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 2048 | 887.0 | 15.2 | 1.4% | ok |
| two_operand_einsum_c64_2x2_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | c64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 4096 | 789.6 | 31.4 | 2.9% | ok |
| two_operand_einsum_c64_2x2_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | c64 | m=2, k=2, n=2, format=ij,jk->ik | 1 | 256 | 7602.2 | 834.4 | 10.9% | NOISY |
| two_operand_einsum_c64_16x16_string | — | #2325 #2324 | string | tenferro-rs | c64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 512 | 4522.8 | 1603.0 | 21.9% | NOISY |
| two_operand_einsum_c64_16x16_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | c64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 512 | 2622.6 | 110.7 | 5.9% | ok |
| two_operand_einsum_c64_16x16_prepared | — | #2325 #2324 | prepared | tenferro-rs | c64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 1024 | 2149.7 | 161.2 | 7.7% | ok |
| two_operand_einsum_c64_16x16_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | c64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 1024 | 2031.0 | 57.3 | 2.5% | ok |
| two_operand_einsum_c64_16x16_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | c64 | m=16, k=16, n=16, format=ij,jk->ik | 1 | 256 | 11486.3 | 50.2 | 0.7% | ok |
| two_operand_einsum_f64_abc_cef_abef_string | — | #2325 #2324 | string | tenferro-rs | f64 | m=8, k=2, n=16, format=abc,cef->abef | 1 | 1024 | 2586.4 | 465.9 | 39.7% | NOISY |
| two_operand_einsum_f64_abc_cef_abef_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | f64 | m=8, k=2, n=16, format=abc,cef->abef | 1 | 2048 | 1439.4 | 273.1 | 33.5% | NOISY |
| two_operand_einsum_f64_abc_cef_abef_prepared | — | #2325 #2324 | prepared | tenferro-rs | f64 | m=8, k=2, n=16, format=abc,cef->abef | 1 | 512 | 1744.6 | 1020.9 | 47.1% | NOISY |
| two_operand_einsum_f64_abc_cef_abef_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | f64 | m=8, k=2, n=16, format=abc,cef->abef | 1 | 512 | 906.6 | 149.2 | 29.4% | NOISY |
| two_operand_einsum_f64_abc_cef_abef_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | f64 | m=8, k=2, n=16, format=abc,cef->abef | 1 | 256 | 8335.9 | 138.4 | 36.7% | NOISY |
| thin_c64_gemm_1x141_141x282_t1 | — | #2524 #2416 #1099 | dot-general | tenferro-rs | c64 | m=1, k=141, n=282 | 1 | 128 | 24789.1 | 501.6 | 7.2% | ok |
| thin_c64_gemm_1x141_141x282_t1_faer-direct | — | #2524 #2416 #1099 | faer-direct | faer-direct | c64 | m=1, k=141, n=282 | 1 | 128 | 23854.8 | 630.4 | 7.5% | ok |
| thin_c64_gemm_1x141_141x282_t1_pytorch | — | #2524 #2416 #1099 | pytorch | pytorch-cpu | c64 | m=1, k=141, n=282 | 1 | 64 | 48501.3 | 1111.3 | 2.5% | ok |
| thin_c64_gemm_2x141_141x282_t1 | — | #2524 #2416 #1099 | dot-general | tenferro-rs | c64 | m=2, k=141, n=282 | 1 | 64 | 28877.6 | 361.0 | 0.9% | ok |
| thin_c64_gemm_2x141_141x282_t1_faer-direct | — | #2524 #2416 #1099 | faer-direct | faer-direct | c64 | m=2, k=141, n=282 | 1 | 128 | 28660.2 | 1972.7 | 4.8% | ok |
| thin_c64_gemm_2x141_141x282_t1_pytorch | — | #2524 #2416 #1099 | pytorch | pytorch-cpu | c64 | m=2, k=141, n=282 | 1 | 64 | 40900.4 | 4432.9 | 7.4% | ok |
| thin_c64_gemm_8x141_141x282_t1 | — | #2524 #2416 #1099 | dot-general | tenferro-rs | c64 | m=8, k=141, n=282 | 1 | 32 | 103993.5 | 1278.7 | 1.1% | ok |
| thin_c64_gemm_8x141_141x282_t1_faer-direct | — | #2524 #2416 #1099 | faer-direct | faer-direct | c64 | m=8, k=141, n=282 | 1 | 32 | 102908.9 | 1382.2 | 1.4% | ok |
| thin_c64_gemm_8x141_141x282_t1_pytorch | — | #2524 #2416 #1099 | pytorch | pytorch-cpu | c64 | m=8, k=141, n=282 | 1 | 64 | 44281.2 | 671.9 | 1.3% | ok |
| decode_proj_f32_eager-shared_in1024_out1024_len8 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=1024, len=8 | 1 | 8 | 433703.1 | 44690.1 | 6.9% | ok |
| decode_proj_f32_faer-direct_in1024_out1024_len8 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=1024, len=8 | 1 | 8 | 398890.6 | 29398.5 | 11.4% | NOISY |
| decode_proj_f32_host-sgemm_in1024_out1024_len8 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=1024, len=8 | 1 | 8 | 440276.1 | 37645.9 | 8.1% | ok |
| decode_proj_f32_pytorch_in1024_out1024_len8 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=1024, len=8 | 1 | 16 | 154247.4 | 9194.0 | 4.5% | ok |
| decode_proj_f32_eager-shared_in1024_out1024_len64 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=1024, len=64 | 1 | 1 | 2137500.0 | 69542.0 | 2.5% | ok |
| decode_proj_f32_faer-direct_in1024_out1024_len64 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=1024, len=64 | 1 | 2 | 1781354.0 | 73812.5 | 3.4% | ok |
| decode_proj_f32_host-sgemm_in1024_out1024_len64 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=1024, len=64 | 1 | 2 | 1820645.5 | 75625.2 | 5.4% | ok |
| decode_proj_f32_pytorch_in1024_out1024_len64 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=1024, len=64 | 1 | 16 | 193359.4 | 12701.8 | 8.1% | ok |
| decode_proj_f32_eager-shared_in1024_out1024_len512 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=1024, len=512 | 1 | 1 | 12989209.0 | 479895.5 | 4.5% | ok |
| decode_proj_f32_faer-direct_in1024_out1024_len512 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=1024, len=512 | 1 | 1 | 13112834.0 | 538708.5 | 2.9% | ok |
| decode_proj_f32_host-sgemm_in1024_out1024_len512 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=1024, len=512 | 1 | 1 | 13645333.0 | 494083.5 | 2.5% | ok |
| decode_proj_f32_pytorch_in1024_out1024_len512 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=1024, len=512 | 1 | 2 | 1239833.5 | 62521.0 | 9.0% | ok |
| decode_proj_f32_eager-shared_in1024_out4096_len8 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=4096, len=8 | 1 | 1 | 2055292.0 | 225500.5 | 7.4% | ok |
| decode_proj_f32_faer-direct_in1024_out4096_len8 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=4096, len=8 | 1 | 1 | 2112625.0 | 486937.5 | 15.2% | NOISY |
| decode_proj_f32_host-sgemm_in1024_out4096_len8 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=4096, len=8 | 1 | 1 | 2468250.0 | 208958.5 | 21.9% | NOISY |
| decode_proj_f32_pytorch_in1024_out4096_len8 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=4096, len=8 | 1 | 4 | 1035104.0 | 81651.1 | 9.7% | ok |
| decode_proj_f32_eager-shared_in1024_out4096_len64 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=4096, len=64 | 1 | 1 | 11253625.0 | 3420416.5 | 31.3% | NOISY |
| decode_proj_f32_faer-direct_in1024_out4096_len64 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=4096, len=64 | 1 | 1 | 9700000.0 | 2823438.0 | 29.9% | NOISY |
| decode_proj_f32_host-sgemm_in1024_out4096_len64 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=4096, len=64 | 1 | 1 | 8044667.0 | 926021.0 | 30.1% | NOISY |
| decode_proj_f32_pytorch_in1024_out4096_len64 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=4096, len=64 | 1 | 2 | 1388000.0 | 164458.2 | 8.2% | ok |
| decode_proj_f32_eager-shared_in1024_out4096_len512 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=4096, len=512 | 1 | 1 | 54023125.0 | 3845666.5 | 6.2% | ok |
| decode_proj_f32_faer-direct_in1024_out4096_len512 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=4096, len=512 | 1 | 1 | 61627542.0 | 7938667.0 | 12.5% | NOISY |
| decode_proj_f32_host-sgemm_in1024_out4096_len512 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=4096, len=512 | 1 | 1 | 57168833.0 | 11632979.5 | 22.0% | NOISY |
| decode_proj_f32_pytorch_in1024_out4096_len512 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=4096, len=512 | 1 | 1 | 6346625.0 | 785729.5 | 17.7% | NOISY |
| decode_proj_view_operand_f32_prepared_in1024_out1024_len8_t1 | — | #2216 | prepared-view | tenferro-rs | f32 | in=1024, out=1024, len=8 | 1 | 4 | 566656.2 | 62755.4 | 9.4% | ok |
| decode_proj_contiguous_operand_f32_prepared_in1024_out1024_len8_t1 | — | #2216 | prepared-contiguous | tenferro-rs | f32 | in=1024, out=1024, len=8 | 1 | 8 | 445114.6 | 88205.8 | 15.2% | NOISY |
| decode_proj_view_operand_f32_pytorch_in1024_out1024_len8_t1 | — | #2216 | pytorch | pytorch-cpu | f32 | in=1024, out=1024, len=8 | 1 | 16 | 149692.7 | 8782.6 | 6.6% | ok |
| gemm_c64_mm256_t1 | — | #1900 | dot-general-shared | tenferro-rs | c64 | n=256 | 1 | 1 | 4677166.0 | 432458.5 | 23.9% | NOISY |
| gemm_f64_mm256_t1 | — | #1900 | dot-general-shared | tenferro-rs | f64 | n=256 | 1 | 4 | 904437.5 | 536583.5 | 33.2% | NOISY |
| conj_dot_f64_dot-general-rank1_len100 | — | #1615 | dot-general-rank1 | tenferro-rs | f64 | len=100 | 1 | 2048 | 906.4 | 331.8 | 39.8% | NOISY |
| conj_dot_f64_portable-loop_len100 | — | #1615 | portable-loop | rust-loop | f64 | len=100 | 1 | 65536 | 60.4 | 4.8 | 22.4% | NOISY |
| conj_dot_f64_pytorch-vdot_len100 | — | #1615 | pytorch-vdot | pytorch-cpu | f64 | len=100 | 1 | 4096 | 716.1 | 250.7 | 60.1% | NOISY |
| conj_dot_f64_dot-general-rank1_len10000 | — | #1615 | dot-general-rank1 | tenferro-rs | f64 | len=10000 | 1 | 512 | 3571.9 | 151.7 | 3.8% | ok |
| conj_dot_f64_portable-loop_len10000 | — | #1615 | portable-loop | rust-loop | f64 | len=10000 | 1 | 256 | 10894.2 | 1203.9 | 14.1% | NOISY |
| conj_dot_f64_pytorch-vdot_len10000 | — | #1615 | pytorch-vdot | pytorch-cpu | f64 | len=10000 | 1 | 1024 | 3323.9 | 370.2 | 41.2% | NOISY |
| conj_dot_f64_dot-general-rank1_len1000000 | — | #1615 | dot-general-rank1 | tenferro-rs | f64 | len=1000000 | 1 | 8 | 383677.1 | 32286.4 | 16.2% | NOISY |
| conj_dot_f64_portable-loop_len1000000 | — | #1615 | portable-loop | rust-loop | f64 | len=1000000 | 1 | 2 | 1084458.0 | 75635.5 | 15.0% | NOISY |
| conj_dot_f64_pytorch-vdot_len1000000 | — | #1615 | pytorch-vdot | pytorch-cpu | f64 | len=1000000 | 1 | 8 | 405953.1 | 159283.9 | 23.7% | NOISY |
| conj_dot_c64_dot-general-rank1_len100 | — | #1615 | dot-general-rank1 | tenferro-rs | c64 | len=100 | 1 | 2048 | 927.6 | 173.4 | 39.4% | NOISY |
| conj_dot_c64_portable-loop_len100 | — | #1615 | portable-loop | rust-loop | c64 | len=100 | 1 | 32768 | 102.6 | 11.4 | 9.0% | ok |
| conj_dot_c64_pytorch-vdot_len100 | — | #1615 | pytorch-vdot | pytorch-cpu | c64 | len=100 | 1 | 2048 | 667.6 | 934.1 | 55.1% | NOISY |
| conj_dot_c64_dot-general-rank1_len10000 | — | #1615 | dot-general-rank1 | tenferro-rs | c64 | len=10000 | 1 | 256 | 7751.6 | 654.2 | 8.4% | ok |
| conj_dot_c64_portable-loop_len10000 | — | #1615 | portable-loop | rust-loop | c64 | len=10000 | 1 | 256 | 10986.8 | 961.5 | 25.8% | NOISY |
| conj_dot_c64_pytorch-vdot_len10000 | — | #1615 | pytorch-vdot | pytorch-cpu | c64 | len=10000 | 1 | 512 | 5599.0 | 1962.9 | 31.9% | NOISY |
| conj_dot_c64_dot-general-rank1_len1000000 | — | #1615 | dot-general-rank1 | tenferro-rs | c64 | len=1000000 | 1 | 1 | 853417.0 | 131041.0 | 45.3% | NOISY |
| conj_dot_c64_portable-loop_len1000000 | — | #1615 | portable-loop | rust-loop | c64 | len=1000000 | 1 | 2 | 1250146.0 | 618343.5 | 29.4% | NOISY |
| conj_dot_c64_pytorch-vdot_len1000000 | — | #1615 | pytorch-vdot | pytorch-cpu | c64 | len=1000000 | 1 | 4 | 760791.8 | 39624.9 | 8.9% | ok |
| small_solve_f64_solve-loop_k16_b64 | — | #2007 #1878 | solve-loop | tenferro-rs | f64 | k=16, batch=64 | 1 | 8 | 176401.0 | 5695.3 | 4.1% | ok |
| small_solve_f64_triangular-solve-loop_k16_b64 | — | #2007 #1878 | triangular-solve-loop | tenferro-rs | f64 | k=16, batch=64 | 1 | 32 | 83981.8 | 5921.9 | 9.3% | ok |
| small_solve_f64_solve-batched_k16_b64 | — | #2007 #1878 | solve-batched | tenferro-rs | f64 | k=16, batch=64 | 1 | 16 | 120226.6 | 7580.8 | 7.2% | ok |
| small_solve_f64_pytorch-solve-batched_k16_b64 | — | #2007 #1878 | pytorch-solve-batched | pytorch-cpu | f64 | k=16, batch=64 | 1 | 16 | 130309.9 | 27781.2 | 15.2% | NOISY |
| small_solve_f64_pytorch-solve-triangular-batched_k16_b64 | — | #2007 #1878 | pytorch-solve-triangular-batched | pytorch-cpu | f64 | k=16, batch=64 | 1 | 32 | 26079.4 | 2636.7 | 5.5% | ok |
| small_solve_f64_solve-loop_k64_b64 | — | #2007 #1878 | solve-loop | tenferro-rs | f64 | k=64, batch=64 | 1 | 1 | 3169250.0 | 247208.0 | 9.2% | ok |
| small_solve_f64_triangular-solve-loop_k64_b64 | — | #2007 #1878 | triangular-solve-loop | tenferro-rs | f64 | k=64, batch=64 | 1 | 2 | 1087250.0 | 74354.2 | 4.6% | ok |
| small_solve_f64_solve-batched_k64_b64 | — | #2007 #1878 | solve-batched | tenferro-rs | f64 | k=64, batch=64 | 1 | 1 | 2779167.0 | 139854.0 | 5.0% | ok |
| small_solve_f64_pytorch-solve-batched_k64_b64 | — | #2007 #1878 | pytorch-solve-batched | pytorch-cpu | f64 | k=64, batch=64 | 1 | 1 | 1805375.0 | 613500.5 | 27.9% | NOISY |
| small_solve_f64_pytorch-solve-triangular-batched_k64_b64 | — | #2007 #1878 | pytorch-solve-triangular-batched | pytorch-cpu | f64 | k=64, batch=64 | 1 | 8 | 431692.8 | 23682.2 | 22.4% | NOISY |
| tanh_chain_f32_compiled-prepared_k10_1024x64 | — | #1990 | compiled-prepared | tenferro-rs | f32 | rows=1024, cols=64, chain=10 | 1 | 1 | 2357125.0 | 146854.0 | 4.2% | ok |
| tanh_chain_f32_eager-shared_k10_1024x64 | — | #1990 | eager-shared | tenferro-rs | f32 | rows=1024, cols=64, chain=10 | 1 | 1 | 2449916.0 | 213041.5 | 5.3% | ok |
| tanh_chain_f32_compiled-prepared_k100_1024x64 | — | #1990 | compiled-prepared | tenferro-rs | f32 | rows=1024, cols=64, chain=100 | 1 | 1 | 24513833.0 | 1726228.5 | 4.7% | ok |
| tanh_chain_f32_eager-shared_k100_1024x64 | — | #1990 | eager-shared | tenferro-rs | f32 | rows=1024, cols=64, chain=100 | 1 | 1 | 26535667.0 | 3257667.0 | 15.1% | NOISY |
| tanh_chain_f32_compiled-prepared_k200_1024x64 | — | #1990 | compiled-prepared | tenferro-rs | f32 | rows=1024, cols=64, chain=200 | 1 | 1 | 49345459.0 | 4082270.5 | 14.8% | NOISY |
| tanh_chain_f32_eager-shared_k200_1024x64 | — | #1990 | eager-shared | tenferro-rs | f32 | rows=1024, cols=64, chain=200 | 1 | 1 | 75113291.0 | 22883041.5 | 29.5% | NOISY |
| layer_norm_f32_eager-composed_d1024_len8_b1 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=layer_norm, d=1024, len=8, batch=1 | 1 | 64 | 26003.9 | 19519.2 | 55.3% | NOISY |
| layer_norm_f32_pytorch-fused_d1024_len8_b1 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=layer_norm, d=1024, len=8, batch=1 | 1 | 256 | 6141.3 | 1169.4 | 50.3% | NOISY |
| layer_norm_f32_eager-single-call_d1024_len8_b1 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=layer_norm, d=1024, len=8, batch=1 | 1 | 32 | 13184.9 | 6763.7 | 37.5% | NOISY |
| layer_norm_f32_eager-composed_d1024_len8_b8 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=layer_norm, d=1024, len=8, batch=8 | 1 | 16 | 60919.2 | 6130.2 | 50.5% | NOISY |
| layer_norm_f32_pytorch-fused_d1024_len8_b8 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=layer_norm, d=1024, len=8, batch=8 | 1 | 32 | 33718.8 | 7464.8 | 57.3% | NOISY |
| layer_norm_f32_eager-single-call_d1024_len8_b8 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=layer_norm, d=1024, len=8, batch=8 | 1 | 8 | 33687.5 | 14575.4 | 33.0% | NOISY |
| layer_norm_f32_eager-composed_d1024_len64_b1 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=layer_norm, d=1024, len=64, batch=1 | 1 | 16 | 69125.0 | 105071.6 | 49.7% | NOISY |
| layer_norm_f32_pytorch-fused_d1024_len64_b1 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=layer_norm, d=1024, len=64, batch=1 | 1 | 64 | 50106.1 | 36568.0 | 37.8% | NOISY |
| layer_norm_f32_eager-single-call_d1024_len64_b1 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=layer_norm, d=1024, len=64, batch=1 | 1 | 16 | 77768.2 | 13395.8 | 14.0% | NOISY |
| layer_norm_f32_eager-composed_d1024_len64_b8 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=layer_norm, d=1024, len=64, batch=8 | 1 | 2 | 541145.5 | 87416.8 | 13.9% | NOISY |
| layer_norm_f32_pytorch-fused_d1024_len64_b8 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=layer_norm, d=1024, len=64, batch=8 | 1 | 8 | 380651.1 | 273281.2 | 40.3% | NOISY |
| layer_norm_f32_eager-single-call_d1024_len64_b8 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=layer_norm, d=1024, len=64, batch=8 | 1 | 4 | 314708.2 | 188333.4 | 38.8% | NOISY |
| rms_norm_f32_eager-composed_d1024_len8_b1 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=rms_norm, d=1024, len=8, batch=1 | 1 | 64 | 15334.6 | 12476.9 | 57.5% | NOISY |
| rms_norm_f32_pytorch-fused_d1024_len8_b1 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=rms_norm, d=1024, len=8, batch=1 | 1 | 128 | 12811.8 | 1359.4 | 12.5% | NOISY |
| rms_norm_f32_eager-single-call_d1024_len8_b1 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=rms_norm, d=1024, len=8, batch=1 | 1 | 256 | 4594.1 | 399.7 | 19.5% | NOISY |
| rms_norm_f32_eager-composed_d1024_len8_b8 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=rms_norm, d=1024, len=8, batch=8 | 1 | 16 | 45875.0 | 43872.4 | 38.6% | NOISY |
| rms_norm_f32_pytorch-fused_d1024_len8_b8 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=rms_norm, d=1024, len=8, batch=8 | 1 | 64 | 36384.1 | 9564.5 | 24.6% | NOISY |
| rms_norm_f32_eager-single-call_d1024_len8_b8 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=rms_norm, d=1024, len=8, batch=8 | 1 | 32 | 21856.8 | 1072.9 | 4.8% | ok |
| rms_norm_f32_eager-composed_d1024_len64_b1 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=rms_norm, d=1024, len=64, batch=1 | 1 | 32 | 38274.7 | 20559.9 | 41.9% | NOISY |
| rms_norm_f32_pytorch-fused_d1024_len64_b1 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=rms_norm, d=1024, len=64, batch=1 | 1 | 64 | 58296.9 | 40762.0 | 35.9% | NOISY |
| rms_norm_f32_eager-single-call_d1024_len64_b1 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=rms_norm, d=1024, len=64, batch=1 | 1 | 32 | 34101.6 | 14795.6 | 35.4% | NOISY |
| rms_norm_f32_eager-composed_d1024_len64_b8 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=rms_norm, d=1024, len=64, batch=8 | 1 | 4 | 213364.8 | 9390.6 | 7.5% | ok |
| rms_norm_f32_pytorch-fused_d1024_len64_b8 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=rms_norm, d=1024, len=64, batch=8 | 1 | 8 | 202349.0 | 17481.8 | 6.7% | ok |
| rms_norm_f32_eager-single-call_d1024_len64_b8 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=rms_norm, d=1024, len=64, batch=8 | 1 | 4 | 185927.2 | 22197.9 | 12.1% | NOISY |
| small_contraction_abcd-dbef-acef_f64_shared-session-default-pool_d4 | — | #1885 #1897 #1901 | shared-session-default-pool | tenferro-rs | f64 | extent=4 | 1 | 1024 | 3543.5 | 256.6 | 5.1% | ok |
| activation_erf_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=erf, rows=1024, cols=64 | 1 | — | — | — | — | SKIPPED |
| activation_erf_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=erf, rows=1024, cols=64 | 1 | 4 | 523906.2 | 51307.4 | 6.9% | ok |
| activation_erf_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=erf, rows=1024, cols=64 | 1 | — | — | — | — | SKIPPED |
| activation_sigmoid_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=sigmoid, rows=1024, cols=64 | 1 | — | — | — | — | SKIPPED |
| activation_sigmoid_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=sigmoid, rows=1024, cols=64 | 1 | 32 | 61145.8 | 13233.7 | 32.2% | NOISY |
| activation_sigmoid_f32_eager-composed_1024x64 | — | #1975 #2069 #2032 | eager-composed | tenferro-rs | f32 | op=sigmoid, rows=1024, cols=64 | 1 | 16 | 75583.3 | 6281.2 | 6.5% | ok |
| activation_sigmoid_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=sigmoid, rows=1024, cols=64 | 1 | — | — | — | — | SKIPPED |
| activation_silu_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=silu, rows=1024, cols=64 | 1 | — | — | — | — | SKIPPED |
| activation_silu_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=silu, rows=1024, cols=64 | 1 | 32 | 60953.1 | 3361.3 | 4.0% | ok |
| activation_silu_f32_eager-composed_1024x64 | — | #1975 #2069 #2032 | eager-composed | tenferro-rs | f32 | op=silu, rows=1024, cols=64 | 1 | 16 | 97908.8 | 27619.8 | 20.4% | NOISY |
| activation_silu_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=silu, rows=1024, cols=64 | 1 | — | — | — | — | SKIPPED |
| activation_softplus_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=softplus, rows=1024, cols=64 | 1 | — | — | — | — | SKIPPED |
| activation_softplus_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=softplus, rows=1024, cols=64 | 1 | 2 | 319541.5 | 54823.0 | 11.4% | NOISY |
| activation_softplus_f32_eager-composed_1024x64 | — | #1975 #2069 #2032 | eager-composed | tenferro-rs | f32 | op=softplus, rows=1024, cols=64 | 1 | 8 | 315510.4 | 159895.9 | 28.6% | NOISY |
| activation_softplus_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=softplus, rows=1024, cols=64 | 1 | — | — | — | — | SKIPPED |
| activation_gelu_f32_eager-single-call_1024x64 | — | #1975 #2030 #2069 #2228 | eager-single-call | tenferro-rs | f32 | op=gelu, rows=1024, cols=64 | 1 | 8 | 96739.6 | 22817.7 | 29.4% | NOISY |
| activation_gelu_f32_session-single-call_1024x64 | — | #1975 #2030 #2069 #2228 | session-single-call | tenferro-rs | f32 | op=gelu, rows=1024, cols=64 | 1 | 16 | 96322.9 | 8897.2 | 9.9% | ok |
| activation_gelu_f32_pytorch_1024x64 | — | #1975 #2030 #2069 #2228 | pytorch | pytorch-cpu | f32 | op=gelu, rows=1024, cols=64 | 1 | 16 | 113474.0 | 45421.9 | 21.1% | NOISY |
| activation_gelu_tanh_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=gelu_tanh, rows=1024, cols=64 | 1 | — | — | — | — | SKIPPED |
| activation_gelu_tanh_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=gelu_tanh, rows=1024, cols=64 | 1 | 8 | 323562.5 | 90947.9 | 18.4% | NOISY |
| activation_gelu_tanh_f32_eager-composed_1024x64 | — | #1975 #2069 #2032 | eager-composed | tenferro-rs | f32 | op=gelu_tanh, rows=1024, cols=64 | 1 | 8 | 353583.2 | 46875.1 | 8.9% | ok |
| activation_gelu_tanh_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=gelu_tanh, rows=1024, cols=64 | 1 | — | — | — | — | SKIPPED |
| softmax_f32_eager-single-call_len64_b8 | — | #1976 #2031 #2231 | eager-single-call | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 1 | 32 | 38503.9 | 5602.2 | 19.5% | NOISY |
| softmax_f32_session-single-call_len64_b8 | — | #1976 #2031 #2231 | session-single-call | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 1 | 32 | 51675.8 | 37062.5 | 44.4% | NOISY |
| softmax_f32_eager-composed_len64_b8 | — | #1976 #2031 #2231 | eager-composed | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 1 | 8 | 80145.9 | 18291.8 | 34.2% | NOISY |
| softmax_f32_pytorch_len64_b8 | — | #1976 #2031 #2231 | pytorch | pytorch-cpu | f32 | op=softmax, len=64, batch=8, axis=0 | 1 | 32 | 64876.3 | 5200.5 | 6.2% | ok |
| softmax_f32_eager-single-call_len512_b8 | — | #1976 #2231 | eager-single-call | tenferro-rs | f32 | op=softmax, len=512, batch=8, axis=0 | 1 | 1 | 3277334.0 | 298374.5 | 9.7% | ok |
| softmax_f32_session-single-call_len512_b8 | — | #1976 #2231 | session-single-call | tenferro-rs | f32 | op=softmax, len=512, batch=8, axis=0 | 1 | 1 | 3150375.0 | 282730.0 | 5.2% | ok |
| softmax_f32_eager-composed_len512_b8 | — | #1976 #2231 | eager-composed | tenferro-rs | f32 | op=softmax, len=512, batch=8, axis=0 | 1 | 1 | 3073875.0 | 217084.0 | 6.5% | ok |
| softmax_f32_pytorch_len512_b8 | — | #1976 #2231 | pytorch | pytorch-cpu | f32 | op=softmax, len=512, batch=8, axis=0 | 1 | 1 | 3650208.0 | 1601812.0 | 41.8% | NOISY |
| log_softmax_f32_eager-single-call_len64_b8 | — | #1976 | eager-single-call | tenferro-rs | f32 | op=log_softmax, len=64, batch=8, axis=0 | 1 | 16 | 45742.2 | 6925.8 | 31.1% | NOISY |
| log_softmax_f32_session-single-call_len64_b8 | — | #1976 | session-single-call | tenferro-rs | f32 | op=log_softmax, len=64, batch=8, axis=0 | 1 | 32 | 41196.6 | 2350.9 | 7.3% | ok |
| log_softmax_f32_eager-composed_len64_b8 | — | #1976 | eager-composed | tenferro-rs | f32 | op=log_softmax, len=64, batch=8, axis=0 | 1 | 32 | 77237.0 | 10347.0 | 18.6% | NOISY |
| log_softmax_f32_pytorch_len64_b8 | — | #1976 | pytorch | pytorch-cpu | f32 | op=log_softmax, len=64, batch=8, axis=0 | 1 | 64 | 50485.7 | 5254.5 | 6.8% | ok |
| log_softmax_f32_eager-single-call_len512_b8 | — | #1976 | eager-single-call | tenferro-rs | f32 | op=log_softmax, len=512, batch=8, axis=0 | 1 | 1 | 2537166.0 | 435896.0 | 9.6% | ok |
| log_softmax_f32_session-single-call_len512_b8 | — | #1976 | session-single-call | tenferro-rs | f32 | op=log_softmax, len=512, batch=8, axis=0 | 1 | 1 | 2754333.0 | 200499.5 | 5.4% | ok |
| log_softmax_f32_eager-composed_len512_b8 | — | #1976 | eager-composed | tenferro-rs | f32 | op=log_softmax, len=512, batch=8, axis=0 | 1 | 1 | 3222292.0 | 214021.0 | 6.3% | ok |
| log_softmax_f32_pytorch_len512_b8 | — | #1976 | pytorch | pytorch-cpu | f32 | op=log_softmax, len=512, batch=8, axis=0 | 1 | 1 | 3803084.0 | 1045354.0 | 28.7% | NOISY |
| masked_softmax_f32_eager-single-call_len64_b8 | — | #1976 | eager-single-call | tenferro-rs | f32 | op=masked_softmax, len=64, batch=8, axis=0 | 1 | 32 | 99117.2 | 12826.8 | 19.9% | NOISY |
| masked_softmax_f32_session-single-call_len64_b8 | — | #1976 | session-single-call | tenferro-rs | f32 | op=masked_softmax, len=64, batch=8, axis=0 | 1 | 16 | 91236.9 | 12445.3 | 22.3% | NOISY |
| masked_softmax_f32_eager-composed_len64_b8 | — | #1976 | eager-composed | tenferro-rs | f32 | op=masked_softmax, len=64, batch=8, axis=0 | 1 | 32 | 97372.4 | 28128.2 | 22.7% | NOISY |
| masked_softmax_f32_pytorch_len64_b8 | — | #1976 | pytorch | pytorch-cpu | f32 | op=masked_softmax, len=64, batch=8, axis=0 | 1 | 32 | 83621.1 | 17418.6 | 23.4% | NOISY |
| masked_softmax_f32_eager-single-call_len512_b8 | — | #1976 | eager-single-call | tenferro-rs | f32 | op=masked_softmax, len=512, batch=8, axis=0 | 1 | 1 | 4673542.0 | 262458.5 | 5.6% | ok |
| masked_softmax_f32_session-single-call_len512_b8 | — | #1976 | session-single-call | tenferro-rs | f32 | op=masked_softmax, len=512, batch=8, axis=0 | 1 | 1 | 5196584.0 | 358353.5 | 8.4% | ok |
| masked_softmax_f32_eager-composed_len512_b8 | — | #1976 | eager-composed | tenferro-rs | f32 | op=masked_softmax, len=512, batch=8, axis=0 | 1 | 1 | 4267584.0 | 1972249.5 | 31.5% | NOISY |
| masked_softmax_f32_pytorch_len512_b8 | — | #1976 | pytorch | pytorch-cpu | f32 | op=masked_softmax, len=512, batch=8, axis=0 | 1 | 1 | 6616625.0 | 3648583.5 | 32.8% | NOISY |
| softmax_f32_eager-single-call_len64_b8_t1 | — | #2233 #2235 | eager-single-call | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 1 | 32 | 37651.0 | 4041.0 | 63.1% | NOISY |
| softmax_f32_eager-composed_len64_b8_t1 | — | #2233 #2235 | eager-composed | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 1 | 16 | 73416.6 | 71002.6 | 53.7% | NOISY |
| softmax_f32_pytorch_len64_b8_t1 | — | #2233 #2235 | pytorch | pytorch-cpu | f32 | op=softmax, len=64, batch=8, axis=0 | 1 | 16 | 74020.8 | 47972.7 | 54.4% | NOISY |
| reduce_mean_f32_eager-single-call_1024x64_axis0 | — | #1976 | eager-single-call | tenferro-rs | f32 | rows=1024, cols=64, axis=0 | 1 | 256 | 9197.3 | 497.5 | 5.9% | ok |
| reduce_mean_f32_session-single-call_1024x64_axis0 | — | #1976 | session-single-call | tenferro-rs | f32 | rows=1024, cols=64, axis=0 | 1 | 128 | 7458.3 | 2232.9 | 47.9% | NOISY |
| reduce_mean_f32_eager-composed_1024x64_axis0 | — | #1976 | eager-composed | tenferro-rs | f32 | rows=1024, cols=64, axis=0 | 1 | 256 | 8435.4 | 1190.8 | 42.6% | NOISY |
| reduce_mean_f32_pytorch_1024x64_axis0 | — | #1976 | pytorch | pytorch-cpu | f32 | rows=1024, cols=64, axis=0 | 1 | 512 | 6649.9 | 2580.7 | 33.1% | NOISY |
| take_along_axis_rows_f64_eager-single-call_n64_b256 | — | #2008 | eager-single-call | tenferro-rs | f64 | n=64, batch=256, axis=0 | 1 | 1 | 7035833.0 | 1059062.5 | 18.4% | NOISY |
| take_along_axis_rows_f64_session-single-call_n64_b256 | — | #2008 | session-single-call | tenferro-rs | f64 | n=64, batch=256, axis=0 | 1 | 1 | 6699875.0 | 1740916.5 | 22.6% | NOISY |
| take_along_axis_rows_f64_eager-gather-prebuilt_n64_b256 | — | #2008 | eager-gather-prebuilt | tenferro-rs | f64 | n=64, batch=256, axis=0 | 1 | 1 | 7416250.0 | 1644396.0 | 18.7% | NOISY |
| take_along_axis_rows_f64_pytorch_n64_b256 | — | #2008 | pytorch | pytorch-cpu | f64 | n=64, batch=256, axis=0 | 1 | 1 | 2708417.0 | 276687.5 | 23.7% | NOISY |
| lstsq_f64_eager-shared_m768_n384_rhs16 | — | #2027 | eager-shared | tenferro-rs | f64 | operation=lstsq | 1 | 1 | 21523333.0 | 4363103.5 | 12.0% | NOISY |
| lstsq_f64_pytorch_m768_n384_rhs16 | — | #2027 | pytorch | pytorch-cpu | f64 | operation=lstsq | 1 | 1 | 5695708.0 | 1080166.0 | 23.4% | NOISY |
| triangular_f64_concrete-shared_n4096_rhs64 | — | #2028 | concrete-shared | tenferro-rs | f64 | operation=triangular | 1 | 1 | 46386417.0 | 14804166.5 | 23.9% | NOISY |
| triangular_f64_pytorch_n4096_rhs64 | — | #2028 | pytorch | pytorch-cpu | f64 | operation=triangular | 1 | 1 | 14067625.0 | 1686708.5 | 19.6% | NOISY |
| reshape_f64_concrete-shared_n33554432_to8192x4096 | — | #2029 | concrete-shared | tenferro-rs | f64 | operation=reshape | 1 | 1 | 13793709.0 | 1891458.5 | 12.9% | NOISY |
| reshape_f64_pytorch_n33554432_to8192x4096 | — | #2029 | pytorch | pytorch-cpu | f64 | operation=reshape | 1 | 1 | 13380417.0 | 3648292.0 | 14.9% | NOISY |
| metadata_transpose_view_f64_rank8_t1 | — | #2180 | metadata-clone | tenferro-rs | f64 | shape=[2, 2, 2, 2, 2, 2, 2, 2] | 1 | 32768 | 55.8 | 2.6 | 36.1% | NOISY |
| metadata_transpose_view_f64_rank8_t1_julia-base | — | #2180 | julia-base | julia-base | f64 | shape=[2, 2, 2, 2, 2, 2, 2, 2] | 1 | 1048576 | 0.4 | 0.0 | 8.1% | ok |
| followup_structural_broadcast_in_dim_direct-shared | — | #2021 | direct-shared | tenferro-rs | f64 | case_id=structural.broadcast_in_dim, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8192, 1], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_structural_broadcast_in_dim_pytorch | — | #2021 | pytorch | pytorch-cpu | f64 | case_id=structural.broadcast_in_dim, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8192, 1], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_real_tanh_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.tanh, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_real_tanh_jax | — | #2033 | jax | jax-cpu | f64 | case_id=real.tanh, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_real_log1p_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.log1p, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_real_log1p_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.log1p, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_real_cos_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.cos, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_real_cos_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.cos, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_real_sin_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.sin, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_real_sin_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.sin, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_real_exp_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.exp, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_real_exp_jax | — | #2033 | jax | jax-cpu | f64 | case_id=real.exp, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_real_expm1_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.expm1, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_real_expm1_jax | — | #2033 | jax | jax-cpu | f64 | case_id=real.expm1, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_real_pow_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.pow, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_real_pow_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.pow, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_complex_exp_direct-shared | — | #2033 | direct-shared | tenferro-rs | c64 | case_id=complex.exp, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [4194304], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_complex_exp_julia-base | — | #2033 | julia-base | julia-base | c64 | case_id=complex.exp, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [4194304], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_real_log_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.log, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_real_log_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.log, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_real_reduce_max_axis1_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_max_axis1, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_real_reduce_max_axis1_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_max_axis1, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_real_reduce_prod_strided_axis_direct-shared | strided_axis | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_prod_axis1, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'}, layout_class=strided_axis | 1 | — | — | — | — | SKIPPED |
| followup_real_reduce_prod_strided_axis_pytorch | strided_axis | #2034 | pytorch | pytorch-cpu | f64 | case_id=real.reduce_prod_axis1, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'}, layout_class=strided_axis | 1 | — | — | — | — | SKIPPED |
| followup_real_reduce_sum_strided_axis_direct-shared | strided_axis | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_sum_axis1, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'}, layout_class=strided_axis | 1 | — | — | — | — | SKIPPED |
| followup_real_reduce_sum_strided_axis_pytorch | strided_axis | #2034 | pytorch | pytorch-cpu | f64 | case_id=real.reduce_sum_axis1, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'}, layout_class=strided_axis | 1 | — | — | — | — | SKIPPED |
| followup_real_reduce_max_axis0_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_max_axis0, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_real_reduce_max_axis0_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_max_axis0, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_real_reduce_min_axis1_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_min_axis1, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [4096, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_real_reduce_min_axis1_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_min_axis1, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [4096, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_real_reduce_min_axis0_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_min_axis0, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_real_reduce_min_axis0_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_min_axis0, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_real_reduce_max_all_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_max_all, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [8192, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_real_reduce_max_all_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_max_all, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [8192, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_real_reduce_min_all_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_min_all, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [8192, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_real_reduce_min_all_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_min_all, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [8192, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_complex_norm_fro_direct-shared | — | #2035 | direct-shared | tenferro-rs | c64 | case_id=complex.norm_fro, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [2048, 1536], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_complex_norm_fro_jax | — | #2035 | jax | jax-cpu | c64 | case_id=complex.norm_fro, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [2048, 1536], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_index_gather_direct-shared | — | #2036 #1719 | direct-shared | tenferro-rs | f64 | case_id=index.gather, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [262144], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_index_gather_jax | — | #2036 #1719 | jax | jax-cpu | f64 | case_id=index.gather, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [262144], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_index_scatter_direct-shared | — | #2036 #1719 | direct-shared | tenferro-rs | f64 | case_id=index.scatter, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [262144], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_index_scatter_pytorch | — | #2036 #1719 | pytorch | pytorch-cpu | f64 | case_id=index.scatter, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [262144], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_index_dynamic_update_slice_direct-shared | — | #2036 #1719 | direct-shared | tenferro-rs | f64 | case_id=index.dynamic_update_slice, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [2097152], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_index_dynamic_update_slice_jax | — | #2036 #1719 | jax | jax-cpu | f64 | case_id=index.dynamic_update_slice, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [2097152], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_perm_reverse_15d_3_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.reverse_15d_3, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_perm_reverse_15d_3_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.reverse_15d_3, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_structural_transpose_direct-shared | — | #2037 #2228 | direct-shared | tenferro-rs | f64 | case_id=structural.transpose, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4096, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_structural_transpose_pytorch | — | #2037 #2228 | pytorch | pytorch-cpu | f64 | case_id=structural.transpose, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4096, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_perm_reverse_23d_2_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.reverse_23d_2, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_perm_reverse_23d_2_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.reverse_23d_2, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_perm_transpose_3d_256_201_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.transpose_3d_256_201, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [256, 256, 256], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_perm_transpose_3d_256_201_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.transpose_3d_256_201, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [256, 256, 256], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_perm_cyclic_15d_3_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.cyclic_15d_3, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_perm_cyclic_15d_3_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.cyclic_15d_3, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_perm_transpose_3d_256_102_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.transpose_3d_256_102, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [256, 256, 256], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_perm_transpose_3d_256_102_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.transpose_3d_256_102, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [256, 256, 256], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_perm_tn_light_415_24d_scattered_to_colmajor_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.tn_light_415_24d_scattered_to_colmajor, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_perm_tn_light_415_24d_scattered_to_colmajor_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.tn_light_415_24d_scattered_to_colmajor, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_perm_tn_light_415_24d_contiguous_same_perm_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.tn_light_415_24d_contiguous_same_perm, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_perm_tn_light_415_24d_contiguous_same_perm_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.tn_light_415_24d_contiguous_same_perm, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_perm_rotation_6d_32_32_32_32_16_16_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.rotation_6d_32_32_32_32_16_16, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [32, 32, 32, 32, 16, 16], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_perm_rotation_6d_32_32_32_32_16_16_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.rotation_6d_32_32_32_32_16_16, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [32, 32, 32, 32, 16, 16], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_structural_extract_diagonal_direct-shared | — | #2038 #2228 | direct-shared | tenferro-rs | f64 | case_id=structural.extract_diagonal, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_structural_extract_diagonal_jax | — | #2038 #2228 | jax | jax-cpu | f64 | case_id=structural.extract_diagonal, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_fft_irfft_direct-shared | — | #2039 #2230 #2228 | direct-shared | tenferro-rs | c32 | case_id=fft.irfft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [524289], 'dtype': 'c32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_fft_irfft_mkl-dfti | — | #2039 #2230 #2228 | mkl-dfti | mkl-dfti | c32 | case_id=fft.irfft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [524289], 'dtype': 'c32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_fft_rfft_direct-shared | — | #2039 #2230 #2228 | direct-shared | tenferro-rs | f32 | case_id=fft.rfft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'f32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_fft_rfft_mkl-dfti | — | #2039 #2230 #2228 | mkl-dfti | mkl-dfti | f32 | case_id=fft.rfft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'f32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_fft_fft_direct-shared | — | #2039 #2228 | direct-shared | tenferro-rs | c64 | case_id=fft.fft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_fft_fft_mkl-dfti | — | #2039 #2228 | mkl-dfti | mkl-dfti | c64 | case_id=fft.fft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_fft_ifft_direct-shared | — | #2039 #2228 | direct-shared | tenferro-rs | c32 | case_id=fft.ifft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'c32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_fft_ifft_mkl-dfti | — | #2039 #2228 | mkl-dfti | mkl-dfti | c32 | case_id=fft.ifft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'c32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 1 | — | — | — | — | SKIPPED |
| followup_metadata_transpose_view_metadata | — | #2040 #1719 | metadata | tenferro-rs | f64 | case_id=metadata.transpose_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | — | — | — | — | SKIPPED |
| followup_metadata_transpose_view_julia-base | — | #2040 #1719 | julia-base | julia-base | f64 | case_id=metadata.transpose_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | — | — | — | — | SKIPPED |
| followup_metadata_transpose_view_metadata-host-dyn | — | #2040 #1719 | metadata-host-dyn | tenferro-rs | f64 | case_id=metadata.transpose_view, rust_path=metadata-host-dyn, reference_path=julia-base, fixture={'input_shape': [2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | — | — | — | — | SKIPPED |
| followup_metadata_transpose_view_metadata-host-static | — | #2040 #1719 | metadata-host-static | tenferro-rs | f64 | case_id=metadata.transpose_view, rust_path=metadata-host-static, reference_path=julia-base, fixture={'input_shape': [2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | — | — | — | — | SKIPPED |
| followup_metadata_slice_view_metadata | — | #2040 #1719 | metadata | tenferro-rs | f64 | case_id=metadata.slice_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | — | — | — | — | SKIPPED |
| followup_metadata_slice_view_julia-base | — | #2040 #1719 | julia-base | julia-base | f64 | case_id=metadata.slice_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | — | — | — | — | SKIPPED |
| followup_metadata_slice_view_metadata-host-dyn | — | #2040 #1719 | metadata-host-dyn | tenferro-rs | f64 | case_id=metadata.slice_view, rust_path=metadata-host-dyn, reference_path=julia-base, fixture={'input_shape': [4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | — | — | — | — | SKIPPED |
| followup_metadata_slice_view_metadata-host-static | — | #2040 #1719 | metadata-host-static | tenferro-rs | f64 | case_id=metadata.slice_view, rust_path=metadata-host-static, reference_path=julia-base, fixture={'input_shape': [4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | — | — | — | — | SKIPPED |
| followup_metadata_reshape_view_metadata | — | #2040 #1719 | metadata | tenferro-rs | f64 | case_id=metadata.reshape_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [1024], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | — | — | — | — | SKIPPED |
| followup_metadata_reshape_view_julia-base | — | #2040 #1719 | julia-base | julia-base | f64 | case_id=metadata.reshape_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [1024], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | — | — | — | — | SKIPPED |
| followup_metadata_reshape_view_metadata-host-dyn | — | #2040 #1719 | metadata-host-dyn | tenferro-rs | f64 | case_id=metadata.reshape_view, rust_path=metadata-host-dyn, reference_path=julia-base, fixture={'input_shape': [1024], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | — | — | — | — | SKIPPED |
| followup_metadata_reshape_view_metadata-host-static | — | #2040 #1719 | metadata-host-static | tenferro-rs | f64 | case_id=metadata.reshape_view, rust_path=metadata-host-static, reference_path=julia-base, fixture={'input_shape': [1024], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 1 | — | — | — | — | SKIPPED |
| typed_elemwise_f64_add_held_len16 | — | #2139 | tenferro | tenferro-rs | f64 | n=16, route=held | 1 | 4096 | 871.3 | 267.2 | 25.8% | NOISY |
| typed_elemwise_f64_add_held_len16_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=16, route=held | 1 | 2048 | 784.2 | 367.0 | 28.2% | NOISY |
| typed_elemwise_f64_add_into_held_len16 | — | #2139 | tenferro | tenferro-rs | f64 | n=16, route=into_held | 1 | 4096 | 587.9 | 180.2 | 19.9% | NOISY |
| typed_elemwise_f64_add_into_held_len16_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=16, route=into_held | 1 | 4096 | 1042.7 | 371.1 | 21.6% | NOISY |
| typed_elemwise_f64_add_held_len256 | — | #2139 | tenferro | tenferro-rs | f64 | n=256, route=held | 1 | 2048 | 774.4 | 170.2 | 19.1% | NOISY |
| typed_elemwise_f64_add_held_len256_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=256, route=held | 1 | 512 | 734.6 | 67.1 | 21.0% | NOISY |
| typed_elemwise_f64_add_into_held_len256 | — | #2139 | tenferro | tenferro-rs | f64 | n=256, route=into_held | 1 | 4096 | 643.6 | 149.7 | 22.7% | NOISY |
| typed_elemwise_f64_add_into_held_len256_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=256, route=into_held | 1 | 4096 | 825.3 | 152.9 | 18.9% | NOISY |
| typed_elemwise_f64_add_held_len4096 | — | #2139 | tenferro | tenferro-rs | f64 | n=4096, route=held | 1 | 512 | 1904.1 | 720.5 | 41.8% | NOISY |
| typed_elemwise_f64_add_held_len4096_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=4096, route=held | 1 | 256 | 1876.1 | 291.6 | 13.0% | NOISY |
| typed_elemwise_f64_add_into_held_len4096 | — | #2139 | tenferro | tenferro-rs | f64 | n=4096, route=into_held | 1 | 2048 | 1150.7 | 159.0 | 13.4% | NOISY |
| typed_elemwise_f64_add_into_held_len4096_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=4096, route=into_held | 1 | 2048 | 1795.0 | 552.4 | 21.9% | NOISY |
| tiny_matmul_2x2_typed_held | — | #2139 | tenferro | tenferro-rs | f64 | n=2 | 1 | 2048 | 848.1 | 162.1 | 16.3% | NOISY |
| tiny_matmul_2x2_typed_held_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=2 | 1 | 4096 | 802.2 | 92.9 | 281.7% | NOISY |
| analytic_neg_f64_sweep_8MiB_t1 | — | #2139 | tenferro | tenferro-rs | f64 | n=1048576 | 1 | 4 | 301406.2 | 32135.5 | 16.0% | NOISY |
| analytic_neg_f64_sweep_8MiB_t1_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=1048576 | 1 | 8 | 300875.0 | 27046.8 | 9.2% | ok |
| analytic_neg_f64_sweep_32MiB_t1 | — | #2139 | tenferro | tenferro-rs | f64 | n=4194304 | 1 | 2 | 1717646.0 | 174885.2 | 28.0% | NOISY |
| analytic_neg_f64_sweep_32MiB_t1_pytorch | — | #2139 | pytorch | pytorch-cpu | f64 | n=4194304 | 1 | 2 | 1668333.5 | 250749.8 | 9.1% | ok |
| gemm_bound_f64_t1_t8_scaling | — | #2141 | tenferro | tenferro-rs | f64 | n=1536 | 1 | 1 | 209138791.0 | 39501771.0 | 14.4% | NOISY |
| gemm_bound_f64_t1_t8_scaling_pytorch | — | #2141 | pytorch | pytorch-cpu | f64 | n=1536 | 1 | 1 | 48989125.0 | 17830063.0 | 22.7% | NOISY |
| lu_batched_f64_factor_n8_b1024 | — | #2142 | tenferro | tenferro-rs | f64 | n=8, batch=1024, op=factor | 1 | 8 | 262609.4 | 17078.1 | 5.3% | ok |
| lu_batched_f64_factor_n8_b1024_host | — | #2142 | host | rust-loop | f64 | n=8, batch=1024, op=factor | 1 | 4 | 404729.0 | 407109.2 | 46.6% | NOISY |
| lu_batched_f64_solve_n8_b1024 | — | #2142 | tenferro | tenferro-rs | f64 | n=8, batch=1024, op=solve | 1 | 16 | 167630.2 | 128037.8 | 39.0% | NOISY |
| lu_batched_f64_solve_n8_b1024_pytorch | — | #2142 | pytorch | pytorch-cpu | f64 | n=8, batch=1024, op=solve | 1 | 8 | 84802.1 | 10124.9 | 24.8% | NOISY |
| lu_batched_f64_factor_n16_b1024 | — | #2142 | tenferro | tenferro-rs | f64 | n=16, batch=1024, op=factor | 1 | 1 | 875375.0 | 42958.0 | 6.9% | ok |
| lu_batched_f64_factor_n16_b1024_host | — | #2142 | host | rust-loop | f64 | n=16, batch=1024, op=factor | 1 | 2 | 1514562.5 | 1268458.5 | 43.8% | NOISY |
| lu_batched_f64_solve_n16_b1024 | — | #2142 | tenferro | tenferro-rs | f64 | n=16, batch=1024, op=solve | 1 | 4 | 536020.8 | 353552.0 | 39.4% | NOISY |
| lu_batched_f64_solve_n16_b1024_pytorch | — | #2142 | pytorch | pytorch-cpu | f64 | n=16, batch=1024, op=solve | 1 | 16 | 208585.9 | 13084.7 | 23.8% | NOISY |
| axpby_accum_strided_dest_f64_block | — | #2143 | tenferro | tenferro-rs | f64 | n=64 | 1 | 256 | 5088.7 | 646.2 | 30.2% | NOISY |
| axpby_accum_strided_dest_f64_block_host | — | #2143 | host | rust-loop | f64 | n=64 | 1 | 512 | 4846.8 | 297.2 | 33.9% | NOISY |
| eager_leaf_import_f32_variable_from_784x128 | — | #2771 | owned-import | tenferro-rs | f32 | rows=784, cols=128, op=variable_from | 1 | 1337 | 395.5 | 209.3 | 43.9% | NOISY |
| eager_leaf_import_f32_variable_from_784x128_payload-build | — | #2771 | payload-build | tenferro-rs | f32 | rows=784, cols=128, op=variable_from | 1 | 64 | 8905.0 | 1593.4 | 13.9% | NOISY |
| runtime_run_input_list_f64_run_in1_n8 | — | #2791 | run | tenferro-rs | f64 | n=8, inputs=1 | 1 | 4096 | 961.4 | 152.7 | 17.6% | NOISY |
| runtime_run_input_list_f64_run_cached_in1_n8 | — | #2791 | run_cached | tenferro-rs | f64 | n=8, inputs=1 | 1 | 2048 | 848.8 | 579.5 | 36.3% | NOISY |
| runtime_run_input_list_f64_run_in4_n8 | — | #2791 | run | tenferro-rs | f64 | n=8, inputs=4 | 1 | 1024 | 3630.2 | 414.3 | 37.2% | NOISY |
| runtime_run_input_list_f64_run_cached_in4_n8 | — | #2791 | run_cached | tenferro-rs | f64 | n=8, inputs=4 | 1 | 1024 | 3304.2 | 1558.1 | 34.3% | NOISY |
| runtime_node_cost_f64_single_node_run_cached | — | #2834 | single_node | tenferro-rs | f64 | n=4096, nodes=1 | 1 | 128 | 14074.5 | 1334.8 | 6.4% | ok |
| runtime_node_cost_f64_sin_chain_nodes200_run_cached | — | #2834 | chain | tenferro-rs | f64 | n=4096, nodes=200 | 1 | 1 | 3832167.0 | 2118395.5 | 46.8% | NOISY |
| small_grad_qr_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=qr, n=4 | 1 | 64 | 29901.7 | 17925.1 | 42.2% | NOISY |
| small_grad_qr_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=qr, n=4 | 1 | 32 | 54684.9 | 24868.5 | 47.9% | NOISY |
| small_grad_qr_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=qr, n=16 | 1 | 64 | 35996.7 | 2784.2 | 13.3% | NOISY |
| small_grad_qr_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=qr, n=16 | 1 | 64 | 58737.6 | 9303.1 | 26.5% | NOISY |
| small_grad_eigh_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=eigh, n=4 | 1 | 32 | 34069.0 | 3781.9 | 21.1% | NOISY |
| small_grad_eigh_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=eigh, n=4 | 1 | 64 | 42599.0 | 844.4 | 3.4% | ok |
| small_grad_eigh_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=eigh, n=16 | 1 | 32 | 64962.2 | 5801.4 | 8.1% | ok |
| small_grad_eigh_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=eigh, n=16 | 1 | 32 | 68622.4 | 7853.5 | 12.0% | NOISY |
| small_grad_lu_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=lu, n=4 | 1 | 128 | 17806.0 | 1792.5 | 6.3% | ok |
| small_grad_lu_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=lu, n=4 | 1 | 64 | 46040.4 | 2630.9 | 4.4% | ok |
| small_grad_lu_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=lu, n=16 | 1 | 128 | 24735.0 | 3052.9 | 9.6% | ok |
| small_grad_lu_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=lu, n=16 | 1 | 8 | 103052.1 | 56106.8 | 41.0% | NOISY |
| small_grad_svd_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=svd, n=4 | 1 | 64 | 81436.2 | 69131.8 | 42.4% | NOISY |
| small_grad_svd_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=svd, n=4 | 1 | 32 | 72101.6 | 25795.6 | 39.0% | NOISY |
| small_grad_svd_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=svd, n=16 | 1 | 32 | 116397.2 | 24123.0 | 45.5% | NOISY |
| small_grad_svd_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=svd, n=16 | 1 | 8 | 108703.1 | 4958.4 | 39.3% | NOISY |
| small_grad_solve_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=solve, n=4 | 1 | 256 | 11478.5 | 925.7 | 4.2% | ok |
| small_grad_solve_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=solve, n=4 | 1 | 64 | 37564.5 | 3541.3 | 5.6% | ok |
| small_grad_solve_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=solve, n=16 | 1 | 128 | 15667.6 | 515.0 | 4.2% | ok |
| small_grad_solve_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=solve, n=16 | 1 | 32 | 43509.1 | 529.3 | 3.9% | ok |
| fft_contiguous_axis_c64_fft-executor_n128 | contiguous_axis | #1765 | fft-executor | tenferro-rs | c64 | n=128, layout_class=contiguous_axis, axis=0 | 1 | 1 | 8253708.0 | 1072500.5 | 10.1% | NOISY |
| fft_contiguous_axis_c64_pytorch_n128 | contiguous_axis | #1765 | pytorch | pytorch-cpu | c64 | n=128, layout_class=contiguous_axis, axis=2 | 1 | 1 | 5136167.0 | 55979.5 | 1.7% | ok |
| fft_strided_axis_c64_fft-executor_n128 | strided_axis | #1765 | fft-executor | tenferro-rs | c64 | n=128, layout_class=strided_axis, axis=2 | 1 | 1 | 36959625.0 | 3097146.0 | 14.1% | NOISY |
| fft_strided_axis_c64_pytorch_n128 | strided_axis | #1765 | pytorch | pytorch-cpu | c64 | n=128, layout_class=strided_axis, axis=0 | 1 | 1 | 22362875.0 | 3623791.5 | 13.4% | NOISY |
| degenerate_dot_hadamard_f64_dot-general-shared_n1024 | — | #2111 | dot-general-shared | tenferro-rs | f64 | form=hadamard, n=1024 | 1 | 2 | 710583.5 | 239146.0 | 28.3% | NOISY |
| degenerate_dot_hadamard_f64_pytorch_n1024 | — | #2111 | pytorch | pytorch-cpu | f64 | form=hadamard, n=1024 | 1 | 2 | 606646.0 | 30489.5 | 3.9% | ok |
| degenerate_dot_outer_f64_dot-general-shared_n1024 | — | #2111 | dot-general-shared | tenferro-rs | f64 | form=outer, n=1024 | 1 | 2 | 552021.0 | 318552.0 | 30.0% | NOISY |
| degenerate_dot_outer_f64_pytorch_n1024 | — | #2111 | pytorch | pytorch-cpu | f64 | form=outer, n=1024 | 1 | 2 | 267812.5 | 275302.0 | 64.4% | NOISY |
| degenerate_dot_rank0_f64_dot-general-shared_n1024 | — | #2111 | dot-general-shared | tenferro-rs | f64 | form=rank0, n=1024 | 1 | 2 | 1562812.5 | 365500.0 | 23.0% | NOISY |
| degenerate_dot_rank0_f64_pytorch_n1024 | — | #2111 | pytorch | pytorch-cpu | f64 | form=rank0, n=1024 | 1 | 4 | 316989.5 | 90359.6 | 48.9% | NOISY |
| erased_add_f64_session-add_n256 | — | #1766 | session-add | tenferro-rs | f64 | n=256 | 1 | 2048 | 528.5 | 23.6 | 32.3% | NOISY |
| erased_add_f64_pytorch_n256 | — | #1766 | pytorch | pytorch-cpu | f64 | n=256 | 1 | 1024 | 984.5 | 755.4 | 42.0% | NOISY |
| erased_add_f64_session-add_n4096 | — | #1766 | session-add | tenferro-rs | f64 | n=4096 | 1 | 512 | 1457.4 | 184.0 | 17.4% | NOISY |
| erased_add_f64_pytorch_n4096 | — | #1766 | pytorch | pytorch-cpu | f64 | n=4096 | 1 | 128 | 1647.1 | 447.1 | 89.4% | NOISY |
| erased_add_f64_session-add_n1048576 | — | #1766 | session-add | tenferro-rs | f64 | n=1048576 | 1 | 2 | 793167.0 | 239125.0 | 24.9% | NOISY |
| erased_add_f64_pytorch_n1048576 | — | #1766 | pytorch | pytorch-cpu | f64 | n=1048576 | 1 | 2 | 804083.0 | 310635.8 | 22.4% | NOISY |
| axpby_strided_source_f64_1024x1024_t1 | — | #2220 #2214 | strided-source | tenferro-rs | f64 | n=1024 | 1 | 1 | 2050666.0 | 317104.5 | 10.8% | NOISY |
| axpby_contiguous_source_f64_1024x1024_t1 | — | #2220 #2214 | contiguous-source | tenferro-rs | f64 | n=1024 | 1 | 4 | 504656.2 | 15963.5 | 2.4% | ok |
| axpby_strided_source_f64_1024x1024_host_t1 | — | #2220 #2214 | host | rust-loop | f64 | n=1024 | 1 | 2 | 1675187.5 | 129374.8 | 6.3% | ok |
| erased_construct_f64_col_n8 | — | #2177 | col-major | tenferro-rs | f64 | n=8, layout=col | 1 | 16384 | 62.7 | 2.8 | 6.6% | ok |
| erased_construct_f64_row_n8 | — | #2177 | row-major | tenferro-rs | f64 | n=8, layout=row | 1 | 8192 | 166.0 | 9.1 | 4.9% | ok |
| erased_construct_f64_col_n4096 | — | #2177 | col-major | tenferro-rs | f64 | n=4096, layout=col | 1 | 16384 | 67.7 | 11.0 | 33.3% | NOISY |
| erased_construct_f64_row_n4096 | — | #2177 | row-major | tenferro-rs | f64 | n=4096, layout=row | 1 | 128 | 14939.1 | 592.0 | 18.6% | NOISY |
| erased_construct_f64_col_n65536 | — | #2177 | col-major | tenferro-rs | f64 | n=65536, layout=col | 1 | 1024 | 95.4 | 7.8 | 38.8% | NOISY |
| erased_construct_f64_row_n65536 | — | #2177 | row-major | tenferro-rs | f64 | n=65536, layout=row | 1 | 16 | 237007.8 | 28652.3 | 29.2% | NOISY |
| eager_small_leaf_f64_eager-held-session | — | #1704 | eager-held-session | tenferro-rs | f64 | op=leaf | 1 | 8192 | 343.2 | 210.1 | 39.0% | NOISY |
| eager_small_add_f64_eager-held-session | — | #1667 | eager-held-session | tenferro-rs | f64 | op=add | 1 | 4096 | 504.4 | 58.8 | 42.1% | NOISY |
| eager_small_add_f64_pytorch | — | #1667 | pytorch | pytorch-cpu | f64 | op=add | 1 | 2048 | 713.8 | 92.0 | 21.0% | NOISY |
| eager_small_gemm_f64_eager-held-session | — | #1904 | eager-held-session | tenferro-rs | f64 | op=gemm | 1 | 2048 | 1119.1 | 79.0 | 7.0% | ok |
| eager_small_gemm_f64_pytorch | — | #1904 | pytorch | pytorch-cpu | f64 | op=gemm | 1 | 4096 | 808.8 | 341.6 | 39.8% | NOISY |
| trace_metadata_trace-fold_f32_1024x64_k50 | — | #2226 #2238 | trace-fold | tenferro-rs | f32 | rows=1024, cols=64, steps=50 | 1 | 2 | 1800333.0 | 78562.5 | 10.3% | NOISY |
| trace_metadata_trace-outputs_f32_1024x64_k50 | — | #2226 #2238 | trace-outputs | tenferro-rs | f32 | rows=1024, cols=64, steps=50 | 1 | 1 | 2054209.0 | 185958.5 | 17.8% | NOISY |
| trace_metadata_eager_f32_1024x64_k50 | — | #2226 #2238 | eager | tenferro-rs | f32 | rows=1024, cols=64, steps=50 | 1 | 2 | 1832416.5 | 176333.5 | 11.6% | NOISY |
| trace_metadata_pytorch_f32_1024x64_k50 | — | #2226 #2238 | pytorch | pytorch-cpu | f32 | rows=1024, cols=64, steps=50 | 1 | 2 | 1570875.0 | 144260.5 | 5.6% | ok |
| trace_metadata_fixed_neg_f32_8 | — | #2226 #2238 | trace-fold | tenferro-rs | f32 | rows=8, cols=1, steps=0 | 1 | 2048 | 1131.9 | 378.7 | 23.7% | NOISY |
| small_batched_matmul_c64_1x1_b256_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=1, batch=256, mode=overwrite | 1 | 4096 | 789.8 | 80.8 | 6.5% | ok |
| small_batched_matmul_c64_1x1_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=1, batch=256, mode=overwrite | 1 | 16384 | 192.1 | 19.5 | 8.7% | ok |
| small_batched_matmul_c64_1x1_b256_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=1, batch=256, mode=accumulate | 1 | 4096 | 916.7 | 221.4 | 29.5% | NOISY |
| small_batched_matmul_c64_1x1_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=1, batch=256, mode=accumulate | 1 | 16384 | 310.5 | 129.9 | 27.3% | NOISY |
| small_batched_matmul_c64_1x1_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=1, batch=4096, mode=overwrite | 1 | 512 | 3709.6 | 972.2 | 34.6% | NOISY |
| small_batched_matmul_c64_1x1_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=1, batch=4096, mode=overwrite | 1 | 1024 | 3216.3 | 276.1 | 7.7% | ok |
| small_batched_matmul_c64_1x1_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=1, batch=4096, mode=accumulate | 1 | 512 | 8255.7 | 4067.5 | 30.5% | NOISY |
| small_batched_matmul_c64_1x1_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=1, batch=4096, mode=accumulate | 1 | 512 | 4479.1 | 326.8 | 6.7% | ok |
| small_batched_matmul_c64_1x1_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=1, batch=32769, mode=overwrite | 1 | 128 | 21379.6 | 3830.2 | 16.0% | NOISY |
| small_batched_matmul_c64_1x1_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=1, batch=32769, mode=overwrite | 1 | 128 | 24282.6 | 5445.5 | 13.3% | NOISY |
| small_batched_matmul_c64_1x1_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=1, batch=32769, mode=accumulate | 1 | 128 | 32276.7 | 4789.2 | 39.3% | NOISY |
| small_batched_matmul_c64_1x1_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=1, batch=32769, mode=accumulate | 1 | 64 | 30308.6 | 2734.7 | 7.3% | ok |
| small_batched_matmul_c64_2x2_b256_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=2, batch=256, mode=overwrite | 1 | 1024 | 2136.1 | 196.3 | 6.0% | ok |
| small_batched_matmul_c64_2x2_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=2, batch=256, mode=overwrite | 1 | 2048 | 1073.6 | 384.1 | 33.9% | NOISY |
| small_batched_matmul_c64_2x2_b256_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=2, batch=256, mode=accumulate | 1 | 1024 | 2308.8 | 114.2 | 45.9% | NOISY |
| small_batched_matmul_c64_2x2_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=2, batch=256, mode=accumulate | 1 | 2048 | 1211.5 | 58.1 | 5.7% | ok |
| small_batched_matmul_c64_2x2_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=2, batch=4096, mode=overwrite | 1 | 128 | 23746.4 | 1044.3 | 5.3% | ok |
| small_batched_matmul_c64_2x2_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=2, batch=4096, mode=overwrite | 1 | 128 | 17266.0 | 1161.3 | 11.7% | NOISY |
| small_batched_matmul_c64_2x2_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=2, batch=4096, mode=accumulate | 1 | 128 | 31140.0 | 1540.2 | 24.8% | NOISY |
| small_batched_matmul_c64_2x2_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=2, batch=4096, mode=accumulate | 1 | 128 | 20202.1 | 2118.7 | 38.5% | NOISY |
| small_batched_matmul_c64_3x3_b256_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=3, batch=256, mode=overwrite | 1 | 512 | 5990.3 | 793.7 | 54.8% | NOISY |
| small_batched_matmul_c64_3x3_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=3, batch=256, mode=overwrite | 1 | 512 | 5211.1 | 807.0 | 20.4% | NOISY |
| small_batched_matmul_c64_3x3_b256_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=3, batch=256, mode=accumulate | 1 | 512 | 6886.4 | 739.3 | 41.0% | NOISY |
| small_batched_matmul_c64_3x3_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=3, batch=256, mode=accumulate | 1 | 512 | 5154.3 | 2385.3 | 41.0% | NOISY |
| small_batched_matmul_c64_4x4_b256_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=4, batch=256, mode=overwrite | 1 | 256 | 13680.2 | 737.5 | 3.2% | ok |
| small_batched_matmul_c64_4x4_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=4, batch=256, mode=overwrite | 1 | 256 | 8682.5 | 280.3 | 5.3% | ok |
| small_batched_matmul_c64_4x4_b256_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=4, batch=256, mode=accumulate | 1 | 256 | 10409.0 | 436.7 | 5.0% | ok |
| small_batched_matmul_c64_4x4_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=4, batch=256, mode=accumulate | 1 | 256 | 8967.0 | 675.4 | 18.2% | NOISY |
| small_batched_matmul_c64_5x5_b256_overwrite | — | #2745 | tenferro | tenferro-rs | c64 | n=5, batch=256, mode=overwrite | 1 | 128 | 17134.1 | 1880.0 | 26.2% | NOISY |
| small_batched_matmul_c64_5x5_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=5, batch=256, mode=overwrite | 1 | 128 | 21059.2 | 1625.7 | 29.6% | NOISY |
| small_batched_matmul_c64_5x5_b256_accumulate | — | #2745 | tenferro | tenferro-rs | c64 | n=5, batch=256, mode=accumulate | 1 | 128 | 22916.3 | 5929.7 | 37.4% | NOISY |
| small_batched_matmul_c64_5x5_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | c64 | n=5, batch=256, mode=accumulate | 1 | 128 | 21371.4 | 9808.1 | 29.8% | NOISY |
| small_batched_matmul_f64_1x1_b256_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=1, batch=256, mode=overwrite | 1 | 4096 | 744.5 | 144.1 | 22.7% | NOISY |
| small_batched_matmul_f64_1x1_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=1, batch=256, mode=overwrite | 1 | 65536 | 48.0 | 3.1 | 22.8% | NOISY |
| small_batched_matmul_f64_1x1_b256_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=1, batch=256, mode=accumulate | 1 | 4096 | 772.0 | 139.5 | 29.4% | NOISY |
| small_batched_matmul_f64_1x1_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=1, batch=256, mode=accumulate | 1 | 65536 | 63.0 | 19.6 | 26.2% | NOISY |
| small_batched_matmul_f64_1x1_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=1, batch=4096, mode=overwrite | 1 | 2048 | 1455.0 | 180.3 | 22.1% | NOISY |
| small_batched_matmul_f64_1x1_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=1, batch=4096, mode=overwrite | 1 | 4096 | 639.9 | 69.8 | 6.1% | ok |
| small_batched_matmul_f64_1x1_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=1, batch=4096, mode=accumulate | 1 | 1024 | 1746.5 | 1247.1 | 50.1% | NOISY |
| small_batched_matmul_f64_1x1_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=1, batch=4096, mode=accumulate | 1 | 4096 | 966.6 | 402.1 | 55.9% | NOISY |
| small_batched_matmul_f64_1x1_b32769_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=1, batch=32769, mode=overwrite | 1 | 256 | 11221.0 | 5750.2 | 36.5% | NOISY |
| small_batched_matmul_f64_1x1_b32769_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=1, batch=32769, mode=overwrite | 1 | 256 | 7836.1 | 937.4 | 20.5% | NOISY |
| small_batched_matmul_f64_1x1_b32769_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=1, batch=32769, mode=accumulate | 1 | 256 | 13363.8 | 4564.0 | 17.8% | NOISY |
| small_batched_matmul_f64_1x1_b32769_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=1, batch=32769, mode=accumulate | 1 | 256 | 13995.4 | 10407.3 | 37.2% | NOISY |
| small_batched_matmul_f64_2x2_b256_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=2, batch=256, mode=overwrite | 1 | 2048 | 1140.9 | 95.1 | 9.6% | ok |
| small_batched_matmul_f64_2x2_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=2, batch=256, mode=overwrite | 1 | 4096 | 511.7 | 27.2 | 5.5% | ok |
| small_batched_matmul_f64_2x2_b256_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=2, batch=256, mode=accumulate | 1 | 2048 | 1374.6 | 91.1 | 6.0% | ok |
| small_batched_matmul_f64_2x2_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=2, batch=256, mode=accumulate | 1 | 4096 | 634.9 | 60.3 | 21.4% | NOISY |
| small_batched_matmul_f64_2x2_b4096_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=2, batch=4096, mode=overwrite | 1 | 256 | 10009.4 | 2308.7 | 29.1% | NOISY |
| small_batched_matmul_f64_2x2_b4096_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=2, batch=4096, mode=overwrite | 1 | 256 | 7872.4 | 4547.4 | 53.5% | NOISY |
| small_batched_matmul_f64_2x2_b4096_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=2, batch=4096, mode=accumulate | 1 | 256 | 12594.9 | 1096.7 | 7.2% | ok |
| small_batched_matmul_f64_2x2_b4096_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=2, batch=4096, mode=accumulate | 1 | 256 | 10553.1 | 862.7 | 15.2% | NOISY |
| small_batched_matmul_f64_3x3_b256_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=3, batch=256, mode=overwrite | 1 | 1024 | 1890.8 | 144.7 | 12.1% | NOISY |
| small_batched_matmul_f64_3x3_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=3, batch=256, mode=overwrite | 1 | 2048 | 1232.4 | 89.6 | 7.8% | ok |
| small_batched_matmul_f64_3x3_b256_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=3, batch=256, mode=accumulate | 1 | 1024 | 2404.1 | 157.8 | 4.7% | ok |
| small_batched_matmul_f64_3x3_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=3, batch=256, mode=accumulate | 1 | 2048 | 1065.8 | 143.8 | 15.5% | NOISY |
| small_batched_matmul_f64_4x4_b256_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=4, batch=256, mode=overwrite | 1 | 1024 | 3823.5 | 88.9 | 6.4% | ok |
| small_batched_matmul_f64_4x4_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=4, batch=256, mode=overwrite | 1 | 2048 | 1571.2 | 140.8 | 6.9% | ok |
| small_batched_matmul_f64_4x4_b256_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=4, batch=256, mode=accumulate | 1 | 512 | 4408.1 | 303.9 | 8.3% | ok |
| small_batched_matmul_f64_4x4_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=4, batch=256, mode=accumulate | 1 | 2048 | 1715.4 | 103.3 | 6.4% | ok |
| small_batched_matmul_f64_5x5_b256_overwrite | — | #2745 | tenferro | tenferro-rs | f64 | n=5, batch=256, mode=overwrite | 1 | 256 | 13249.7 | 3072.9 | 14.9% | NOISY |
| small_batched_matmul_f64_5x5_b256_overwrite_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=5, batch=256, mode=overwrite | 1 | 512 | 4170.5 | 645.2 | 31.1% | NOISY |
| small_batched_matmul_f64_5x5_b256_accumulate | — | #2745 | tenferro | tenferro-rs | f64 | n=5, batch=256, mode=accumulate | 1 | 128 | 15340.5 | 4746.4 | 19.8% | NOISY |
| small_batched_matmul_f64_5x5_b256_accumulate_direct-loop | — | #2745 | direct-loop | rust-loop | f64 | n=5, batch=256, mode=accumulate | 1 | 256 | 3987.3 | 264.2 | 6.0% | ok |
| dot_general_l1_f32_mm16_t1 | — | #2764 #2979 #2964 #2922 | dot-general-into | tenferro-rs | f32 | n=16 | 1 | 4096 | 319.6 | 48.6 | 19.3% | NOISY |
| dot_general_l1_f32_mm16_t1_pytorch | — | #2764 #2979 #2964 #2922 | pytorch | pytorch-cpu | f32 | n=16 | 1 | 2048 | 1036.8 | 4.8 | 0.5% | ok |
| dot_general_l1_c32_mm16_t1 | — | #2764 #2979 #2964 #2922 | dot-general-into | tenferro-rs | c32 | n=16 | 1 | 4096 | 897.4 | 59.4 | 30.6% | NOISY |
| dot_general_l1_c32_mm16_t1_pytorch | — | #2764 #2979 #2964 #2922 | pytorch | pytorch-cpu | c32 | n=16 | 1 | 1024 | 2429.2 | 184.2 | 9.6% | ok |
| two_operand_einsum_f64_2x2_string | — | #2325 #2324 | string | tenferro-rs | f64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 1024 | 2142.5 | 178.1 | 61.8% | NOISY |
| two_operand_einsum_f64_2x2_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | f64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 1024 | 1553.2 | 589.6 | 38.0% | NOISY |
| two_operand_einsum_f64_2x2_prepared | — | #2325 #2324 | prepared | tenferro-rs | f64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 2048 | 1295.7 | 1109.7 | 42.3% | NOISY |
| two_operand_einsum_f64_2x2_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | f64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 2048 | 917.0 | 375.3 | 50.8% | NOISY |
| two_operand_einsum_f64_2x2_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | f64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 512 | 7259.7 | 919.2 | 8.4% | ok |
| two_operand_einsum_f64_16x16_string | — | #2325 #2324 | string | tenferro-rs | f64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 1024 | 2532.0 | 652.6 | 16.5% | NOISY |
| two_operand_einsum_f64_16x16_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | f64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 512 | 1788.4 | 119.2 | 10.9% | NOISY |
| two_operand_einsum_f64_16x16_prepared | — | #2325 #2324 | prepared | tenferro-rs | f64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 1024 | 1358.5 | 13.2 | 1.9% | ok |
| two_operand_einsum_f64_16x16_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | f64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 2048 | 1370.1 | 277.2 | 12.7% | NOISY |
| two_operand_einsum_f64_16x16_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | f64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 256 | 9494.1 | 586.9 | 5.2% | ok |
| two_operand_einsum_c64_2x2_string | — | #2325 #2324 | string | tenferro-rs | c64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 1024 | 2123.0 | 161.7 | 7.8% | ok |
| two_operand_einsum_c64_2x2_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | c64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 1024 | 1442.4 | 168.5 | 10.8% | NOISY |
| two_operand_einsum_c64_2x2_prepared | — | #2325 #2324 | prepared | tenferro-rs | c64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 2048 | 1119.5 | 428.0 | 47.0% | NOISY |
| two_operand_einsum_c64_2x2_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | c64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 1024 | 810.5 | 45.8 | 6.3% | ok |
| two_operand_einsum_c64_2x2_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | c64 | m=2, k=2, n=2, format=ij,jk->ik | 4 | 256 | 6916.5 | 1255.6 | 23.0% | NOISY |
| two_operand_einsum_c64_16x16_string | — | #2325 #2324 | string | tenferro-rs | c64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 512 | 3188.2 | 145.8 | 16.3% | NOISY |
| two_operand_einsum_c64_16x16_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | c64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 1024 | 3011.9 | 521.3 | 14.4% | NOISY |
| two_operand_einsum_c64_16x16_prepared | — | #2325 #2324 | prepared | tenferro-rs | c64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 1024 | 2188.3 | 295.0 | 8.0% | ok |
| two_operand_einsum_c64_16x16_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | c64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 1024 | 1933.7 | 24.2 | 0.9% | ok |
| two_operand_einsum_c64_16x16_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | c64 | m=16, k=16, n=16, format=ij,jk->ik | 4 | 256 | 10901.7 | 702.4 | 17.7% | NOISY |
| two_operand_einsum_f64_abc_cef_abef_string | — | #2325 #2324 | string | tenferro-rs | f64 | m=8, k=2, n=16, format=abc,cef->abef | 4 | 512 | 3155.2 | 427.1 | 17.5% | NOISY |
| two_operand_einsum_f64_abc_cef_abef_subscripts | — | #2325 #2324 | subscripts | tenferro-rs | f64 | m=8, k=2, n=16, format=abc,cef->abef | 4 | 1024 | 1992.6 | 313.0 | 14.1% | NOISY |
| two_operand_einsum_f64_abc_cef_abef_prepared | — | #2325 #2324 | prepared | tenferro-rs | f64 | m=8, k=2, n=16, format=abc,cef->abef | 4 | 2048 | 1260.9 | 38.8 | 7.9% | ok |
| two_operand_einsum_f64_abc_cef_abef_dot-general | — | #2325 #2324 | dot-general | tenferro-rs | f64 | m=8, k=2, n=16, format=abc,cef->abef | 4 | 2048 | 984.4 | 44.6 | 7.8% | ok |
| two_operand_einsum_f64_abc_cef_abef_pytorch | — | #2325 #2324 | pytorch | pytorch-cpu | f64 | m=8, k=2, n=16, format=abc,cef->abef | 4 | 256 | 7880.4 | 299.6 | 4.2% | ok |
| thin_c64_gemm_8x141_141x282_t4 | — | #2524 #2416 #1099 | dot-general | tenferro-rs | c64 | m=8, k=141, n=282 | 4 | 16 | 133559.9 | 14726.6 | 13.3% | NOISY |
| thin_c64_gemm_8x141_141x282_t4_pytorch | — | #2524 #2416 #1099 | pytorch | pytorch-cpu | c64 | m=8, k=141, n=282 | 4 | 64 | 42215.5 | 341.5 | 1.3% | ok |
| decode_proj_f32_eager-shared_in1024_out1024_len8 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=1024, len=8 | 4 | 8 | 285734.4 | 35908.8 | 13.1% | NOISY |
| decode_proj_f32_faer-direct_in1024_out1024_len8 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=1024, len=8 | 4 | 8 | 285812.5 | 70221.3 | 21.9% | NOISY |
| decode_proj_f32_host-sgemm_in1024_out1024_len8 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=1024, len=8 | 4 | 4 | 651989.5 | 33619.6 | 12.8% | NOISY |
| decode_proj_f32_pytorch_in1024_out1024_len8 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=1024, len=8 | 4 | 8 | 237312.5 | 85658.9 | 35.9% | NOISY |
| decode_proj_f32_eager-shared_in1024_out1024_len64 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=1024, len=64 | 4 | 4 | 898593.8 | 9859.5 | 1.6% | ok |
| decode_proj_f32_faer-direct_in1024_out1024_len64 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=1024, len=64 | 4 | 4 | 1294739.8 | 688812.5 | 27.0% | NOISY |
| decode_proj_f32_host-sgemm_in1024_out1024_len64 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=1024, len=64 | 4 | 2 | 1032229.0 | 39499.8 | 5.9% | ok |
| decode_proj_f32_pytorch_in1024_out1024_len64 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=1024, len=64 | 4 | 16 | 185458.3 | 9035.2 | 3.6% | ok |
| decode_proj_f32_eager-shared_in1024_out1024_len512 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=1024, len=512 | 4 | 1 | 6538708.0 | 1073687.5 | 17.1% | NOISY |
| decode_proj_f32_faer-direct_in1024_out1024_len512 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=1024, len=512 | 4 | 1 | 7282834.0 | 2365708.0 | 29.4% | NOISY |
| decode_proj_f32_host-sgemm_in1024_out1024_len512 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=1024, len=512 | 4 | 1 | 10106417.0 | 2206520.5 | 23.0% | NOISY |
| decode_proj_f32_pytorch_in1024_out1024_len512 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=1024, len=512 | 4 | 1 | 1723833.0 | 176124.5 | 8.1% | ok |
| decode_proj_f32_eager-shared_in1024_out4096_len8 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=4096, len=8 | 4 | 2 | 982979.0 | 337812.8 | 18.9% | NOISY |
| decode_proj_f32_faer-direct_in1024_out4096_len8 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=4096, len=8 | 4 | 4 | 766625.0 | 33255.1 | 7.7% | ok |
| decode_proj_f32_host-sgemm_in1024_out4096_len8 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=4096, len=8 | 4 | 1 | 3113250.0 | 195354.0 | 16.8% | NOISY |
| decode_proj_f32_pytorch_in1024_out4096_len8 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=4096, len=8 | 4 | 2 | 950167.0 | 196937.5 | 11.9% | NOISY |
| decode_proj_f32_eager-shared_in1024_out4096_len64 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=4096, len=64 | 4 | 1 | 3939959.0 | 261583.5 | 14.0% | NOISY |
| decode_proj_f32_faer-direct_in1024_out4096_len64 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=4096, len=64 | 4 | 1 | 5730792.0 | 2238437.5 | 30.8% | NOISY |
| decode_proj_f32_host-sgemm_in1024_out4096_len64 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=4096, len=64 | 4 | 1 | 11693250.0 | 1074208.5 | 8.8% | ok |
| decode_proj_f32_pytorch_in1024_out4096_len64 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=4096, len=64 | 4 | 2 | 1494500.0 | 1627562.5 | 52.6% | NOISY |
| decode_proj_f32_eager-shared_in1024_out4096_len512 | — | #1992 #2003 #1995 #2229 | eager-shared | tenferro-rs | f32 | in=1024, out=4096, len=512 | 4 | 1 | 30014834.0 | 6924980.0 | 16.6% | NOISY |
| decode_proj_f32_faer-direct_in1024_out4096_len512 | — | #1992 #2003 #1995 #2229 | faer-direct | faer-direct | f32 | in=1024, out=4096, len=512 | 4 | 1 | 32448791.0 | 10135292.0 | 22.8% | NOISY |
| decode_proj_f32_host-sgemm_in1024_out4096_len512 | — | #1992 #2003 #1995 #2229 | host-sgemm | matrixmultiply-sgemm | f32 | in=1024, out=4096, len=512 | 4 | 1 | 46663459.0 | 10427520.5 | 28.0% | NOISY |
| decode_proj_f32_pytorch_in1024_out4096_len512 | — | #1992 #2003 #1995 #2229 | pytorch | pytorch-cpu | f32 | in=1024, out=4096, len=512 | 4 | 1 | 12444417.0 | 5251563.0 | 31.9% | NOISY |
| decode_proj_view_operand_f32_prepared_in1024_out1024_len8_t4 | — | #2216 | prepared-view | tenferro-rs | f32 | in=1024, out=1024, len=8 | 4 | 4 | 947625.0 | 525323.1 | 33.9% | NOISY |
| decode_proj_contiguous_operand_f32_prepared_in1024_out1024_len8_t4 | — | #2216 | prepared-contiguous | tenferro-rs | f32 | in=1024, out=1024, len=8 | 4 | 8 | 278567.8 | 106445.4 | 28.0% | NOISY |
| decode_proj_view_operand_f32_pytorch_in1024_out1024_len8_t4 | — | #2216 | pytorch | pytorch-cpu | f32 | in=1024, out=1024, len=8 | 4 | 2 | 188812.5 | 219687.5 | 105.6% | NOISY |
| gemm_c64_mm256_t1 | — | #1900 | dot-general-shared | tenferro-rs | c64 | n=256 | 4 | 1 | 5055459.0 | 1400020.5 | 25.4% | NOISY |
| gemm_f64_mm256_t1 | — | #1900 | dot-general-shared | tenferro-rs | f64 | n=256 | 4 | 2 | 1035354.0 | 214052.2 | 40.6% | NOISY |
| conj_dot_f64_dot-general-rank1_len100 | — | #1615 | dot-general-rank1 | tenferro-rs | f64 | len=100 | 4 | 2048 | 975.1 | 122.3 | 8.2% | ok |
| conj_dot_f64_portable-loop_len100 | — | #1615 | portable-loop | rust-loop | f64 | len=100 | 4 | 65536 | 60.1 | 1.9 | 6.4% | ok |
| conj_dot_f64_pytorch-vdot_len100 | — | #1615 | pytorch-vdot | pytorch-cpu | f64 | len=100 | 4 | 4096 | 704.8 | 61.1 | 50.1% | NOISY |
| conj_dot_f64_dot-general-rank1_len10000 | — | #1615 | dot-general-rank1 | tenferro-rs | f64 | len=10000 | 4 | 1024 | 3840.5 | 418.9 | 8.2% | ok |
| conj_dot_f64_portable-loop_len10000 | — | #1615 | portable-loop | rust-loop | f64 | len=10000 | 4 | 256 | 11373.9 | 1650.6 | 8.3% | ok |
| conj_dot_f64_pytorch-vdot_len10000 | — | #1615 | pytorch-vdot | pytorch-cpu | f64 | len=10000 | 4 | 1024 | 4293.0 | 2197.7 | 58.8% | NOISY |
| conj_dot_f64_dot-general-rank1_len1000000 | — | #1615 | dot-general-rank1 | tenferro-rs | f64 | len=1000000 | 4 | 4 | 418750.0 | 82724.0 | 13.4% | NOISY |
| conj_dot_f64_portable-loop_len1000000 | — | #1615 | portable-loop | rust-loop | f64 | len=1000000 | 4 | 2 | 1129833.5 | 85114.5 | 9.4% | ok |
| conj_dot_f64_pytorch-vdot_len1000000 | — | #1615 | pytorch-vdot | pytorch-cpu | f64 | len=1000000 | 4 | 8 | 364510.4 | 24330.7 | 5.4% | ok |
| conj_dot_c64_dot-general-rank1_len100 | — | #1615 | dot-general-rank1 | tenferro-rs | c64 | len=100 | 4 | 2048 | 1003.0 | 48.2 | 4.7% | ok |
| conj_dot_c64_portable-loop_len100 | — | #1615 | portable-loop | rust-loop | c64 | len=100 | 4 | 32768 | 101.8 | 8.8 | 12.2% | NOISY |
| conj_dot_c64_pytorch-vdot_len100 | — | #1615 | pytorch-vdot | pytorch-cpu | c64 | len=100 | 4 | 2048 | 776.8 | 262.4 | 24.8% | NOISY |
| conj_dot_c64_dot-general-rank1_len10000 | — | #1615 | dot-general-rank1 | tenferro-rs | c64 | len=10000 | 4 | 512 | 7157.7 | 351.1 | 18.1% | NOISY |
| conj_dot_c64_portable-loop_len10000 | — | #1615 | portable-loop | rust-loop | c64 | len=10000 | 4 | 256 | 11054.7 | 1638.1 | 10.9% | NOISY |
| conj_dot_c64_pytorch-vdot_len10000 | — | #1615 | pytorch-vdot | pytorch-cpu | c64 | len=10000 | 4 | 512 | 8203.6 | 4905.2 | 41.7% | NOISY |
| conj_dot_c64_dot-general-rank1_len1000000 | — | #1615 | dot-general-rank1 | tenferro-rs | c64 | len=1000000 | 4 | 4 | 787916.5 | 38843.9 | 5.3% | ok |
| conj_dot_c64_portable-loop_len1000000 | — | #1615 | portable-loop | rust-loop | c64 | len=1000000 | 4 | 2 | 1259333.5 | 448396.0 | 30.2% | NOISY |
| conj_dot_c64_pytorch-vdot_len1000000 | — | #1615 | pytorch-vdot | pytorch-cpu | c64 | len=1000000 | 4 | 4 | 782979.0 | 50182.2 | 6.3% | ok |
| small_solve_f64_solve-loop_k16_b64 | — | #2007 #1878 | solve-loop | tenferro-rs | f64 | k=16, batch=64 | 4 | 8 | 238630.2 | 103476.6 | 38.0% | NOISY |
| small_solve_f64_triangular-solve-loop_k16_b64 | — | #2007 #1878 | triangular-solve-loop | tenferro-rs | f64 | k=16, batch=64 | 4 | 16 | 96343.8 | 13358.1 | 12.6% | NOISY |
| small_solve_f64_solve-batched_k16_b64 | — | #2007 #1878 | solve-batched | tenferro-rs | f64 | k=16, batch=64 | 4 | 16 | 189335.9 | 56368.5 | 19.2% | NOISY |
| small_solve_f64_pytorch-solve-batched_k16_b64 | — | #2007 #1878 | pytorch-solve-batched | pytorch-cpu | f64 | k=16, batch=64 | 4 | 16 | 179299.5 | 6248.7 | 6.4% | ok |
| small_solve_f64_pytorch-solve-triangular-batched_k16_b64 | — | #2007 #1878 | pytorch-solve-triangular-batched | pytorch-cpu | f64 | k=16, batch=64 | 4 | 64 | 23432.9 | 673.8 | 12.8% | NOISY |
| small_solve_f64_solve-loop_k64_b64 | — | #2007 #1878 | solve-loop | tenferro-rs | f64 | k=64, batch=64 | 4 | 1 | 2803958.0 | 79438.0 | 2.6% | ok |
| small_solve_f64_triangular-solve-loop_k64_b64 | — | #2007 #1878 | triangular-solve-loop | tenferro-rs | f64 | k=64, batch=64 | 4 | 2 | 1083104.5 | 75208.5 | 5.5% | ok |
| small_solve_f64_solve-batched_k64_b64 | — | #2007 #1878 | solve-batched | tenferro-rs | f64 | k=64, batch=64 | 4 | 2 | 1899687.5 | 165864.8 | 6.2% | ok |
| small_solve_f64_pytorch-solve-batched_k64_b64 | — | #2007 #1878 | pytorch-solve-batched | pytorch-cpu | f64 | k=64, batch=64 | 4 | 2 | 1630854.0 | 394083.2 | 19.1% | NOISY |
| small_solve_f64_pytorch-solve-triangular-batched_k64_b64 | — | #2007 #1878 | pytorch-solve-triangular-batched | pytorch-cpu | f64 | k=64, batch=64 | 4 | 8 | 462531.2 | 59690.1 | 7.8% | ok |
| tanh_chain_f32_compiled-prepared_k10_1024x64 | — | #1990 | compiled-prepared | tenferro-rs | f32 | rows=1024, cols=64, chain=10 | 4 | 2 | 1545354.5 | 151292.0 | 8.6% | ok |
| tanh_chain_f32_eager-shared_k10_1024x64 | — | #1990 | eager-shared | tenferro-rs | f32 | rows=1024, cols=64, chain=10 | 4 | 1 | 2400792.0 | 159687.0 | 5.5% | ok |
| tanh_chain_f32_compiled-prepared_k100_1024x64 | — | #1990 | compiled-prepared | tenferro-rs | f32 | rows=1024, cols=64, chain=100 | 4 | 1 | 14409084.0 | 1475291.5 | 20.8% | NOISY |
| tanh_chain_f32_eager-shared_k100_1024x64 | — | #1990 | eager-shared | tenferro-rs | f32 | rows=1024, cols=64, chain=100 | 4 | 1 | 27182458.0 | 4301979.5 | 13.7% | NOISY |
| tanh_chain_f32_compiled-prepared_k200_1024x64 | — | #1990 | compiled-prepared | tenferro-rs | f32 | rows=1024, cols=64, chain=200 | 4 | 1 | 24629000.0 | 2730166.5 | 20.4% | NOISY |
| tanh_chain_f32_eager-shared_k200_1024x64 | — | #1990 | eager-shared | tenferro-rs | f32 | rows=1024, cols=64, chain=200 | 4 | 1 | 55849333.0 | 20684104.0 | 25.1% | NOISY |
| layer_norm_f32_eager-composed_d1024_len8_b1 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=layer_norm, d=1024, len=8, batch=1 | 4 | 64 | 24962.9 | 4740.9 | 16.7% | NOISY |
| layer_norm_f32_pytorch-fused_d1024_len8_b1 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=layer_norm, d=1024, len=8, batch=1 | 4 | 32 | 56208.3 | 17304.0 | 30.6% | NOISY |
| layer_norm_f32_eager-single-call_d1024_len8_b1 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=layer_norm, d=1024, len=8, batch=1 | 4 | 256 | 5886.4 | 3209.6 | 27.4% | NOISY |
| layer_norm_f32_eager-composed_d1024_len8_b8 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=layer_norm, d=1024, len=8, batch=8 | 4 | 16 | 77161.5 | 13473.9 | 21.3% | NOISY |
| layer_norm_f32_pytorch-fused_d1024_len8_b8 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=layer_norm, d=1024, len=8, batch=8 | 4 | 16 | 92127.6 | 12484.4 | 10.0% | NOISY |
| layer_norm_f32_eager-single-call_d1024_len8_b8 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=layer_norm, d=1024, len=8, batch=8 | 4 | 32 | 33813.8 | 1971.4 | 7.4% | ok |
| layer_norm_f32_eager-composed_d1024_len64_b1 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=layer_norm, d=1024, len=64, batch=1 | 4 | 8 | 72838.6 | 40638.0 | 52.3% | NOISY |
| layer_norm_f32_pytorch-fused_d1024_len64_b1 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=layer_norm, d=1024, len=64, batch=1 | 4 | 32 | 102049.5 | 8077.5 | 6.4% | ok |
| layer_norm_f32_eager-single-call_d1024_len64_b1 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=layer_norm, d=1024, len=64, batch=1 | 4 | 32 | 36072.9 | 16845.7 | 36.3% | NOISY |
| layer_norm_f32_eager-composed_d1024_len64_b8 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=layer_norm, d=1024, len=64, batch=8 | 4 | 2 | 1101000.0 | 570531.2 | 39.6% | NOISY |
| layer_norm_f32_pytorch-fused_d1024_len64_b8 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=layer_norm, d=1024, len=64, batch=8 | 4 | 8 | 240390.6 | 9435.0 | 9.2% | ok |
| layer_norm_f32_eager-single-call_d1024_len64_b8 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=layer_norm, d=1024, len=64, batch=8 | 4 | 4 | 190052.0 | 24536.6 | 11.4% | NOISY |
| rms_norm_f32_eager-composed_d1024_len8_b1 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=rms_norm, d=1024, len=8, batch=1 | 4 | 128 | 12621.4 | 496.6 | 3.9% | ok |
| rms_norm_f32_pytorch-fused_d1024_len8_b1 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=rms_norm, d=1024, len=8, batch=1 | 4 | 128 | 10950.5 | 675.6 | 7.5% | ok |
| rms_norm_f32_eager-single-call_d1024_len8_b1 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=rms_norm, d=1024, len=8, batch=1 | 4 | 256 | 4016.9 | 385.0 | 9.5% | ok |
| rms_norm_f32_eager-composed_d1024_len8_b8 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=rms_norm, d=1024, len=8, batch=8 | 4 | 32 | 33769.5 | 3209.6 | 10.4% | NOISY |
| rms_norm_f32_pytorch-fused_d1024_len8_b8 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=rms_norm, d=1024, len=8, batch=8 | 4 | 16 | 232601.6 | 22264.3 | 11.0% | NOISY |
| rms_norm_f32_eager-single-call_d1024_len8_b8 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=rms_norm, d=1024, len=8, batch=8 | 4 | 32 | 20221.3 | 830.1 | 5.8% | ok |
| rms_norm_f32_eager-composed_d1024_len64_b1 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=rms_norm, d=1024, len=64, batch=1 | 4 | 32 | 34158.8 | 6340.5 | 30.9% | NOISY |
| rms_norm_f32_pytorch-fused_d1024_len64_b1 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=rms_norm, d=1024, len=64, batch=1 | 4 | 16 | 190111.9 | 7936.2 | 6.0% | ok |
| rms_norm_f32_eager-single-call_d1024_len64_b1 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=rms_norm, d=1024, len=64, batch=1 | 4 | 32 | 24277.3 | 2213.5 | 10.2% | NOISY |
| rms_norm_f32_eager-composed_d1024_len64_b8 | — | #2006 | eager-composed | tenferro-rs | f32 | norm=rms_norm, d=1024, len=64, batch=8 | 4 | 4 | 464698.0 | 70661.5 | 10.8% | NOISY |
| rms_norm_f32_pytorch-fused_d1024_len64_b8 | — | #2006 | pytorch-fused | pytorch-cpu | f32 | norm=rms_norm, d=1024, len=64, batch=8 | 4 | 8 | 428072.9 | 53867.1 | 8.8% | ok |
| rms_norm_f32_eager-single-call_d1024_len64_b8 | — | #2006 | eager-single-call | tenferro-rs | f32 | norm=rms_norm, d=1024, len=64, batch=8 | 4 | 4 | 156697.8 | 15250.0 | 10.7% | NOISY |
| small_contraction_abcd-dbef-acef_f64_shared-session-default-pool_d4 | — | #1885 #1897 #1901 | shared-session-default-pool | tenferro-rs | f64 | extent=4 | 4 | 128 | 4254.2 | 1600.4 | 26.3% | NOISY |
| activation_erf_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=erf, rows=1024, cols=64 | 4 | — | — | — | — | SKIPPED |
| activation_erf_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=erf, rows=1024, cols=64 | 4 | 4 | 452781.2 | 8833.1 | 2.7% | ok |
| activation_erf_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=erf, rows=1024, cols=64 | 4 | — | — | — | — | SKIPPED |
| activation_sigmoid_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=sigmoid, rows=1024, cols=64 | 4 | — | — | — | — | SKIPPED |
| activation_sigmoid_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=sigmoid, rows=1024, cols=64 | 4 | 32 | 80757.8 | 35960.9 | 30.9% | NOISY |
| activation_sigmoid_f32_eager-composed_1024x64 | — | #1975 #2069 #2032 | eager-composed | tenferro-rs | f32 | op=sigmoid, rows=1024, cols=64 | 4 | 16 | 69737.0 | 4505.2 | 8.5% | ok |
| activation_sigmoid_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=sigmoid, rows=1024, cols=64 | 4 | — | — | — | — | SKIPPED |
| activation_silu_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=silu, rows=1024, cols=64 | 4 | — | — | — | — | SKIPPED |
| activation_silu_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=silu, rows=1024, cols=64 | 4 | 16 | 76979.1 | 25345.0 | 21.9% | NOISY |
| activation_silu_f32_eager-composed_1024x64 | — | #1975 #2069 #2032 | eager-composed | tenferro-rs | f32 | op=silu, rows=1024, cols=64 | 4 | 16 | 84838.5 | 4539.1 | 5.7% | ok |
| activation_silu_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=silu, rows=1024, cols=64 | 4 | — | — | — | — | SKIPPED |
| activation_softplus_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=softplus, rows=1024, cols=64 | 4 | — | — | — | — | SKIPPED |
| activation_softplus_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=softplus, rows=1024, cols=64 | 4 | 8 | 255859.4 | 7729.2 | 1.9% | ok |
| activation_softplus_f32_eager-composed_1024x64 | — | #1975 #2069 #2032 | eager-composed | tenferro-rs | f32 | op=softplus, rows=1024, cols=64 | 4 | 8 | 184609.4 | 16974.0 | 7.5% | ok |
| activation_softplus_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=softplus, rows=1024, cols=64 | 4 | — | — | — | — | SKIPPED |
| activation_gelu_f32_eager-single-call_1024x64 | — | #1975 #2030 #2069 #2228 | eager-single-call | tenferro-rs | f32 | op=gelu, rows=1024, cols=64 | 4 | 16 | 119552.1 | 7196.6 | 9.1% | ok |
| activation_gelu_f32_session-single-call_1024x64 | — | #1975 #2030 #2069 #2228 | session-single-call | tenferro-rs | f32 | op=gelu, rows=1024, cols=64 | 4 | 16 | 135643.2 | 67563.8 | 22.4% | NOISY |
| activation_gelu_f32_pytorch_1024x64 | — | #1975 #2030 #2069 #2228 | pytorch | pytorch-cpu | f32 | op=gelu, rows=1024, cols=64 | 4 | 16 | 214026.1 | 9243.5 | 14.6% | NOISY |
| activation_gelu_tanh_f32_eager-single-call_1024x64 | — | #1975 #2069 #2032 | eager-single-call | tenferro-rs | f32 | op=gelu_tanh, rows=1024, cols=64 | 4 | — | — | — | — | SKIPPED |
| activation_gelu_tanh_f32_session-single-call_1024x64 | — | #1975 #2069 #2032 | session-single-call | tenferro-rs | f32 | op=gelu_tanh, rows=1024, cols=64 | 4 | 8 | 259197.9 | 14593.7 | 17.8% | NOISY |
| activation_gelu_tanh_f32_eager-composed_1024x64 | — | #1975 #2069 #2032 | eager-composed | tenferro-rs | f32 | op=gelu_tanh, rows=1024, cols=64 | 4 | 8 | 338656.2 | 29434.9 | 43.1% | NOISY |
| activation_gelu_tanh_f32_pytorch_1024x64 | — | #1975 #2069 #2032 | pytorch | pytorch-cpu | f32 | op=gelu_tanh, rows=1024, cols=64 | 4 | — | — | — | — | SKIPPED |
| softmax_f32_eager-single-call_len64_b8 | — | #1976 #2031 #2231 | eager-single-call | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 4 | 32 | 42481.8 | 12994.1 | 14.8% | NOISY |
| softmax_f32_session-single-call_len64_b8 | — | #1976 #2031 #2231 | session-single-call | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 4 | 32 | 40920.6 | 4737.0 | 14.9% | NOISY |
| softmax_f32_eager-composed_len64_b8 | — | #1976 #2031 #2231 | eager-composed | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 4 | 32 | 72395.8 | 15216.2 | 44.2% | NOISY |
| softmax_f32_pytorch_len64_b8 | — | #1976 #2031 #2231 | pytorch | pytorch-cpu | f32 | op=softmax, len=64, batch=8, axis=0 | 4 | 16 | 103851.6 | 23716.2 | 19.1% | NOISY |
| softmax_f32_eager-single-call_len512_b8 | — | #1976 #2231 | eager-single-call | tenferro-rs | f32 | op=softmax, len=512, batch=8, axis=0 | 4 | 1 | 2282541.0 | 416312.5 | 23.3% | NOISY |
| softmax_f32_session-single-call_len512_b8 | — | #1976 #2231 | session-single-call | tenferro-rs | f32 | op=softmax, len=512, batch=8, axis=0 | 4 | 1 | 3316833.0 | 1570479.5 | 51.1% | NOISY |
| softmax_f32_eager-composed_len512_b8 | — | #1976 #2231 | eager-composed | tenferro-rs | f32 | op=softmax, len=512, batch=8, axis=0 | 4 | 1 | 4744375.0 | 1043479.5 | 15.1% | NOISY |
| softmax_f32_pytorch_len512_b8 | — | #1976 #2231 | pytorch | pytorch-cpu | f32 | op=softmax, len=512, batch=8, axis=0 | 4 | 1 | 3322125.0 | 523374.5 | 14.2% | NOISY |
| log_softmax_f32_eager-single-call_len64_b8 | — | #1976 | eager-single-call | tenferro-rs | f32 | op=log_softmax, len=64, batch=8, axis=0 | 4 | 16 | 74799.4 | 30070.3 | 27.6% | NOISY |
| log_softmax_f32_session-single-call_len64_b8 | — | #1976 | session-single-call | tenferro-rs | f32 | op=log_softmax, len=64, batch=8, axis=0 | 4 | 32 | 51415.4 | 26334.7 | 40.5% | NOISY |
| log_softmax_f32_eager-composed_len64_b8 | — | #1976 | eager-composed | tenferro-rs | f32 | op=log_softmax, len=64, batch=8, axis=0 | 4 | 32 | 78377.6 | 11822.3 | 38.2% | NOISY |
| log_softmax_f32_pytorch_len64_b8 | — | #1976 | pytorch | pytorch-cpu | f32 | op=log_softmax, len=64, batch=8, axis=0 | 4 | 16 | 99010.4 | 36272.2 | 28.4% | NOISY |
| log_softmax_f32_eager-single-call_len512_b8 | — | #1976 | eager-single-call | tenferro-rs | f32 | op=log_softmax, len=512, batch=8, axis=0 | 4 | 1 | 1937666.0 | 486708.0 | 20.9% | NOISY |
| log_softmax_f32_session-single-call_len512_b8 | — | #1976 | session-single-call | tenferro-rs | f32 | op=log_softmax, len=512, batch=8, axis=0 | 4 | 1 | 1703583.0 | 526958.5 | 23.2% | NOISY |
| log_softmax_f32_eager-composed_len512_b8 | — | #1976 | eager-composed | tenferro-rs | f32 | op=log_softmax, len=512, batch=8, axis=0 | 4 | 1 | 5370834.0 | 2571041.0 | 25.1% | NOISY |
| log_softmax_f32_pytorch_len512_b8 | — | #1976 | pytorch | pytorch-cpu | f32 | op=log_softmax, len=512, batch=8, axis=0 | 4 | 1 | 2272792.0 | 450021.0 | 13.4% | NOISY |
| masked_softmax_f32_eager-single-call_len64_b8 | — | #1976 | eager-single-call | tenferro-rs | f32 | op=masked_softmax, len=64, batch=8, axis=0 | 4 | 32 | 104221.3 | 10103.5 | 15.1% | NOISY |
| masked_softmax_f32_session-single-call_len64_b8 | — | #1976 | session-single-call | tenferro-rs | f32 | op=masked_softmax, len=64, batch=8, axis=0 | 4 | 32 | 99891.9 | 11162.1 | 13.0% | NOISY |
| masked_softmax_f32_eager-composed_len64_b8 | — | #1976 | eager-composed | tenferro-rs | f32 | op=masked_softmax, len=64, batch=8, axis=0 | 4 | 32 | 81391.9 | 4339.8 | 4.0% | ok |
| masked_softmax_f32_pytorch_len64_b8 | — | #1976 | pytorch | pytorch-cpu | f32 | op=masked_softmax, len=64, batch=8, axis=0 | 4 | 16 | 143679.7 | 3954.4 | 4.1% | ok |
| masked_softmax_f32_eager-single-call_len512_b8 | — | #1976 | eager-single-call | tenferro-rs | f32 | op=masked_softmax, len=512, batch=8, axis=0 | 4 | 1 | 3193166.0 | 382625.5 | 18.2% | NOISY |
| masked_softmax_f32_session-single-call_len512_b8 | — | #1976 | session-single-call | tenferro-rs | f32 | op=masked_softmax, len=512, batch=8, axis=0 | 4 | 1 | 3158500.0 | 179271.0 | 8.7% | ok |
| masked_softmax_f32_eager-composed_len512_b8 | — | #1976 | eager-composed | tenferro-rs | f32 | op=masked_softmax, len=512, batch=8, axis=0 | 4 | 1 | 4048375.0 | 522147.0 | 10.1% | NOISY |
| masked_softmax_f32_pytorch_len512_b8 | — | #1976 | pytorch | pytorch-cpu | f32 | op=masked_softmax, len=512, batch=8, axis=0 | 4 | 1 | 3547167.0 | 592791.5 | 10.5% | NOISY |
| softmax_f32_eager-single-call_len64_b8_t4 | — | #2233 #2235 | eager-single-call | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 4 | 32 | 46858.1 | 14008.5 | 30.7% | NOISY |
| softmax_f32_eager-composed_len64_b8_t4 | — | #2233 #2235 | eager-composed | tenferro-rs | f32 | op=softmax, len=64, batch=8, axis=0 | 4 | 32 | 71623.7 | 4460.9 | 4.0% | ok |
| softmax_f32_pytorch_len64_b8_t4 | — | #2233 #2235 | pytorch | pytorch-cpu | f32 | op=softmax, len=64, batch=8, axis=0 | 4 | 32 | 106705.7 | 5153.0 | 4.6% | ok |
| reduce_mean_f32_eager-single-call_1024x64_axis0 | — | #1976 | eager-single-call | tenferro-rs | f32 | rows=1024, cols=64, axis=0 | 4 | 256 | 9375.7 | 374.4 | 5.0% | ok |
| reduce_mean_f32_session-single-call_1024x64_axis0 | — | #1976 | session-single-call | tenferro-rs | f32 | rows=1024, cols=64, axis=0 | 4 | 256 | 8133.3 | 405.4 | 5.9% | ok |
| reduce_mean_f32_eager-composed_1024x64_axis0 | — | #1976 | eager-composed | tenferro-rs | f32 | rows=1024, cols=64, axis=0 | 4 | 256 | 8919.4 | 523.4 | 5.2% | ok |
| reduce_mean_f32_pytorch_1024x64_axis0 | — | #1976 | pytorch | pytorch-cpu | f32 | rows=1024, cols=64, axis=0 | 4 | 64 | 59671.2 | 11095.7 | 13.8% | NOISY |
| take_along_axis_rows_f64_eager-single-call_n64_b256 | — | #2008 | eager-single-call | tenferro-rs | f64 | n=64, batch=256, axis=0 | 4 | 1 | 4979125.0 | 859146.5 | 12.9% | NOISY |
| take_along_axis_rows_f64_session-single-call_n64_b256 | — | #2008 | session-single-call | tenferro-rs | f64 | n=64, batch=256, axis=0 | 4 | 1 | 4817500.0 | 200854.5 | 6.4% | ok |
| take_along_axis_rows_f64_eager-gather-prebuilt_n64_b256 | — | #2008 | eager-gather-prebuilt | tenferro-rs | f64 | n=64, batch=256, axis=0 | 4 | 1 | 4628416.0 | 548125.0 | 9.6% | ok |
| take_along_axis_rows_f64_pytorch_n64_b256 | — | #2008 | pytorch | pytorch-cpu | f64 | n=64, batch=256, axis=0 | 4 | 1 | 1896500.0 | 141812.5 | 8.5% | ok |
| lstsq_f64_eager-shared_m768_n384_rhs16 | — | #2027 | eager-shared | tenferro-rs | f64 | operation=lstsq | 4 | 1 | 17022625.0 | 393417.0 | 2.1% | ok |
| lstsq_f64_pytorch_m768_n384_rhs16 | — | #2027 | pytorch | pytorch-cpu | f64 | operation=lstsq | 4 | 1 | 5960875.0 | 407395.5 | 16.1% | NOISY |
| triangular_f64_concrete-shared_n4096_rhs64 | — | #2028 | concrete-shared | tenferro-rs | f64 | operation=triangular | 4 | 1 | 31174500.0 | 2458958.0 | 6.6% | ok |
| triangular_f64_pytorch_n4096_rhs64 | — | #2028 | pytorch | pytorch-cpu | f64 | operation=triangular | 4 | 1 | 14209667.0 | 1102708.0 | 14.7% | NOISY |
| reshape_f64_concrete-shared_n33554432_to8192x4096 | — | #2029 | concrete-shared | tenferro-rs | f64 | operation=reshape | 4 | 1 | 13592000.0 | 921917.0 | 6.4% | ok |
| reshape_f64_pytorch_n33554432_to8192x4096 | — | #2029 | pytorch | pytorch-cpu | f64 | operation=reshape | 4 | 1 | 13347750.0 | 1436791.5 | 7.4% | ok |
| metadata_transpose_view_f64_rank8_t4 | — | #2180 | metadata-clone | tenferro-rs | f64 | shape=[2, 2, 2, 2, 2, 2, 2, 2] | 4 | 16384 | 55.8 | 2.9 | 3.8% | ok |
| metadata_transpose_view_f64_rank8_t4_julia-base | — | #2180 | julia-base | julia-base | f64 | shape=[2, 2, 2, 2, 2, 2, 2, 2] | 4 | 1048576 | 0.4 | 0.0 | 5.8% | ok |
| followup_structural_broadcast_in_dim_direct-shared | — | #2021 | direct-shared | tenferro-rs | f64 | case_id=structural.broadcast_in_dim, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8192, 1], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_structural_broadcast_in_dim_pytorch | — | #2021 | pytorch | pytorch-cpu | f64 | case_id=structural.broadcast_in_dim, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8192, 1], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_real_tanh_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.tanh, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_real_tanh_jax | — | #2033 | jax | jax-cpu | f64 | case_id=real.tanh, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_real_log1p_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.log1p, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_real_log1p_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.log1p, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_real_cos_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.cos, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_real_cos_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.cos, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_real_sin_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.sin, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_real_sin_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.sin, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_real_exp_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.exp, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_real_exp_jax | — | #2033 | jax | jax-cpu | f64 | case_id=real.exp, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_real_expm1_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.expm1, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_real_expm1_jax | — | #2033 | jax | jax-cpu | f64 | case_id=real.expm1, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_real_pow_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.pow, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_real_pow_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.pow, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4194304], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_complex_exp_direct-shared | — | #2033 | direct-shared | tenferro-rs | c64 | case_id=complex.exp, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [4194304], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_complex_exp_julia-base | — | #2033 | julia-base | julia-base | c64 | case_id=complex.exp, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [4194304], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_real_log_direct-shared | — | #2033 | direct-shared | tenferro-rs | f64 | case_id=real.log, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_real_log_pytorch | — | #2033 | pytorch | pytorch-cpu | f64 | case_id=real.log, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [8388608], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_real_reduce_max_axis1_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_max_axis1, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_real_reduce_max_axis1_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_max_axis1, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_real_reduce_prod_strided_axis_direct-shared | strided_axis | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_prod_axis1, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'}, layout_class=strided_axis | 4 | — | — | — | — | SKIPPED |
| followup_real_reduce_prod_strided_axis_pytorch | strided_axis | #2034 | pytorch | pytorch-cpu | f64 | case_id=real.reduce_prod_axis1, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'}, layout_class=strided_axis | 4 | — | — | — | — | SKIPPED |
| followup_real_reduce_sum_strided_axis_direct-shared | strided_axis | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_sum_axis1, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'}, layout_class=strided_axis | 4 | — | — | — | — | SKIPPED |
| followup_real_reduce_sum_strided_axis_pytorch | strided_axis | #2034 | pytorch | pytorch-cpu | f64 | case_id=real.reduce_sum_axis1, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'}, layout_class=strided_axis | 4 | — | — | — | — | SKIPPED |
| followup_real_reduce_max_axis0_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_max_axis0, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_real_reduce_max_axis0_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_max_axis0, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_real_reduce_min_axis1_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_min_axis1, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [4096, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_real_reduce_min_axis1_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_min_axis1, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [4096, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_real_reduce_min_axis0_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_min_axis0, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_real_reduce_min_axis0_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_min_axis0, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [2048, 2048], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_real_reduce_max_all_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_max_all, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [8192, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_real_reduce_max_all_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_max_all, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [8192, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_real_reduce_min_all_direct-shared | — | #2034 | direct-shared | tenferro-rs | f64 | case_id=real.reduce_min_all, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [8192, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_real_reduce_min_all_julia-base | — | #2034 | julia-base | julia-base | f64 | case_id=real.reduce_min_all, rust_path=direct-shared, reference_path=julia-base, fixture={'input_shape': [8192, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_complex_norm_fro_direct-shared | — | #2035 | direct-shared | tenferro-rs | c64 | case_id=complex.norm_fro, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [2048, 1536], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_complex_norm_fro_jax | — | #2035 | jax | jax-cpu | c64 | case_id=complex.norm_fro, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [2048, 1536], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_index_gather_direct-shared | — | #2036 #1719 | direct-shared | tenferro-rs | f64 | case_id=index.gather, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [262144], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_index_gather_jax | — | #2036 #1719 | jax | jax-cpu | f64 | case_id=index.gather, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [262144], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_index_scatter_direct-shared | — | #2036 #1719 | direct-shared | tenferro-rs | f64 | case_id=index.scatter, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [262144], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_index_scatter_pytorch | — | #2036 #1719 | pytorch | pytorch-cpu | f64 | case_id=index.scatter, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [262144], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_index_dynamic_update_slice_direct-shared | — | #2036 #1719 | direct-shared | tenferro-rs | f64 | case_id=index.dynamic_update_slice, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [2097152], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_index_dynamic_update_slice_jax | — | #2036 #1719 | jax | jax-cpu | f64 | case_id=index.dynamic_update_slice, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [2097152], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_perm_reverse_15d_3_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.reverse_15d_3, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_perm_reverse_15d_3_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.reverse_15d_3, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_structural_transpose_direct-shared | — | #2037 #2228 | direct-shared | tenferro-rs | f64 | case_id=structural.transpose, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4096, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_structural_transpose_pytorch | — | #2037 #2228 | pytorch | pytorch-cpu | f64 | case_id=structural.transpose, rust_path=direct-shared, reference_path=pytorch, fixture={'input_shape': [4096, 4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_perm_reverse_23d_2_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.reverse_23d_2, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_perm_reverse_23d_2_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.reverse_23d_2, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_perm_transpose_3d_256_201_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.transpose_3d_256_201, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [256, 256, 256], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_perm_transpose_3d_256_201_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.transpose_3d_256_201, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [256, 256, 256], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_perm_cyclic_15d_3_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.cyclic_15d_3, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_perm_cyclic_15d_3_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.cyclic_15d_3, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_perm_transpose_3d_256_102_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.transpose_3d_256_102, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [256, 256, 256], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_perm_transpose_3d_256_102_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.transpose_3d_256_102, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [256, 256, 256], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_perm_tn_light_415_24d_scattered_to_colmajor_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.tn_light_415_24d_scattered_to_colmajor, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_perm_tn_light_415_24d_scattered_to_colmajor_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.tn_light_415_24d_scattered_to_colmajor, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_perm_tn_light_415_24d_contiguous_same_perm_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.tn_light_415_24d_contiguous_same_perm, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_perm_tn_light_415_24d_contiguous_same_perm_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.tn_light_415_24d_contiguous_same_perm, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_perm_rotation_6d_32_32_32_32_16_16_materialize | — | #2037 #2228 | materialize | tenferro-rs | f64 | case_id=perm.rotation_6d_32_32_32_32_16_16, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [32, 32, 32, 32, 16, 16], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_perm_rotation_6d_32_32_32_32_16_16_strided-rs | — | #2037 #2228 | strided-rs | strided-rs | f64 | case_id=perm.rotation_6d_32_32_32_32_16_16, rust_path=materialize, reference_path=strided-rs, fixture={'input_shape': [32, 32, 32, 32, 16, 16], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_structural_extract_diagonal_direct-shared | — | #2038 #2228 | direct-shared | tenferro-rs | f64 | case_id=structural.extract_diagonal, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_structural_extract_diagonal_jax | — | #2038 #2228 | jax | jax-cpu | f64 | case_id=structural.extract_diagonal, rust_path=direct-shared, reference_path=jax, fixture={'input_shape': [8388608, 2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_fft_irfft_direct-shared | — | #2039 #2230 #2228 | direct-shared | tenferro-rs | c32 | case_id=fft.irfft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [524289], 'dtype': 'c32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_fft_irfft_mkl-dfti | — | #2039 #2230 #2228 | mkl-dfti | mkl-dfti | c32 | case_id=fft.irfft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [524289], 'dtype': 'c32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_fft_rfft_direct-shared | — | #2039 #2230 #2228 | direct-shared | tenferro-rs | f32 | case_id=fft.rfft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'f32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_fft_rfft_mkl-dfti | — | #2039 #2230 #2228 | mkl-dfti | mkl-dfti | f32 | case_id=fft.rfft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'f32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_fft_fft_direct-shared | — | #2039 #2228 | direct-shared | tenferro-rs | c64 | case_id=fft.fft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_fft_fft_mkl-dfti | — | #2039 #2228 | mkl-dfti | mkl-dfti | c64 | case_id=fft.fft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'c64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_fft_ifft_direct-shared | — | #2039 #2228 | direct-shared | tenferro-rs | c32 | case_id=fft.ifft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'c32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_fft_ifft_mkl-dfti | — | #2039 #2228 | mkl-dfti | mkl-dfti | c32 | case_id=fft.ifft, rust_path=direct-shared, reference_path=mkl-dfti, fixture={'input_shape': [1048576], 'dtype': 'c32', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout'} | 4 | — | — | — | — | SKIPPED |
| followup_metadata_transpose_view_metadata | — | #2040 #1719 | metadata | tenferro-rs | f64 | case_id=metadata.transpose_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | — | — | — | — | SKIPPED |
| followup_metadata_transpose_view_julia-base | — | #2040 #1719 | julia-base | julia-base | f64 | case_id=metadata.transpose_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | — | — | — | — | SKIPPED |
| followup_metadata_transpose_view_metadata-host-dyn | — | #2040 #1719 | metadata-host-dyn | tenferro-rs | f64 | case_id=metadata.transpose_view, rust_path=metadata-host-dyn, reference_path=julia-base, fixture={'input_shape': [2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | — | — | — | — | SKIPPED |
| followup_metadata_transpose_view_metadata-host-static | — | #2040 #1719 | metadata-host-static | tenferro-rs | f64 | case_id=metadata.transpose_view, rust_path=metadata-host-static, reference_path=julia-base, fixture={'input_shape': [2, 2], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | — | — | — | — | SKIPPED |
| followup_metadata_slice_view_metadata | — | #2040 #1719 | metadata | tenferro-rs | f64 | case_id=metadata.slice_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | — | — | — | — | SKIPPED |
| followup_metadata_slice_view_julia-base | — | #2040 #1719 | julia-base | julia-base | f64 | case_id=metadata.slice_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | — | — | — | — | SKIPPED |
| followup_metadata_slice_view_metadata-host-dyn | — | #2040 #1719 | metadata-host-dyn | tenferro-rs | f64 | case_id=metadata.slice_view, rust_path=metadata-host-dyn, reference_path=julia-base, fixture={'input_shape': [4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | — | — | — | — | SKIPPED |
| followup_metadata_slice_view_metadata-host-static | — | #2040 #1719 | metadata-host-static | tenferro-rs | f64 | case_id=metadata.slice_view, rust_path=metadata-host-static, reference_path=julia-base, fixture={'input_shape': [4096], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | — | — | — | — | SKIPPED |
| followup_metadata_reshape_view_metadata | — | #2040 #1719 | metadata | tenferro-rs | f64 | case_id=metadata.reshape_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [1024], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | — | — | — | — | SKIPPED |
| followup_metadata_reshape_view_julia-base | — | #2040 #1719 | julia-base | julia-base | f64 | case_id=metadata.reshape_view, rust_path=metadata, reference_path=julia-base, fixture={'input_shape': [1024], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | — | — | — | — | SKIPPED |
| followup_metadata_reshape_view_metadata-host-dyn | — | #2040 #1719 | metadata-host-dyn | tenferro-rs | f64 | case_id=metadata.reshape_view, rust_path=metadata-host-dyn, reference_path=julia-base, fixture={'input_shape': [1024], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | — | — | — | — | SKIPPED |
| followup_metadata_reshape_view_metadata-host-static | — | #2040 #1719 | metadata-host-static | tenferro-rs | f64 | case_id=metadata.reshape_view, rust_path=metadata-host-static, reference_path=julia-base, fixture={'input_shape': [1024], 'dtype': 'f64', 'layout': 'native column-major for Rust/Julia; equivalent logical values in Python native layout', 'extent_policy': 'smaller pure-metadata repro; does not confirm original large-input timings'} | 4 | — | — | — | — | SKIPPED |
| lu_batched_f64_factor_n8_b1024 | — | #2142 | tenferro | tenferro-rs | f64 | n=8, batch=1024, op=factor | 4 | 8 | 281328.1 | 19875.0 | 5.8% | ok |
| lu_batched_f64_factor_n8_b1024_host | — | #2142 | host | rust-loop | f64 | n=8, batch=1024, op=factor | 4 | 8 | 273750.0 | 20406.2 | 6.9% | ok |
| lu_batched_f64_solve_n8_b1024 | — | #2142 | tenferro | tenferro-rs | f64 | n=8, batch=1024, op=solve | 4 | 16 | 159200.6 | 41498.7 | 39.5% | NOISY |
| lu_batched_f64_solve_n8_b1024_pytorch | — | #2142 | pytorch | pytorch-cpu | f64 | n=8, batch=1024, op=solve | 4 | 32 | 94325.5 | 9438.8 | 17.7% | NOISY |
| lu_batched_f64_factor_n16_b1024 | — | #2142 | tenferro | tenferro-rs | f64 | n=16, batch=1024, op=factor | 4 | 4 | 822343.8 | 327489.5 | 22.9% | NOISY |
| lu_batched_f64_factor_n16_b1024_host | — | #2142 | host | rust-loop | f64 | n=16, batch=1024, op=factor | 4 | 2 | 1240271.0 | 276989.5 | 22.7% | NOISY |
| lu_batched_f64_solve_n16_b1024 | — | #2142 | tenferro | tenferro-rs | f64 | n=16, batch=1024, op=solve | 4 | 4 | 410781.2 | 69104.1 | 29.1% | NOISY |
| lu_batched_f64_solve_n16_b1024_pytorch | — | #2142 | pytorch | pytorch-cpu | f64 | n=16, batch=1024, op=solve | 4 | 8 | 228307.2 | 28570.3 | 20.9% | NOISY |
| small_grad_qr_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=qr, n=4 | 4 | 64 | 29602.9 | 2689.8 | 8.0% | ok |
| small_grad_qr_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=qr, n=4 | 4 | 8 | 120750.0 | 172557.3 | 58.3% | NOISY |
| small_grad_qr_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=qr, n=16 | 4 | 32 | 37826.8 | 8566.4 | 19.2% | NOISY |
| small_grad_qr_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=qr, n=16 | 4 | 32 | 147106.8 | 62490.2 | 32.0% | NOISY |
| small_grad_eigh_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=eigh, n=4 | 4 | 64 | 35849.0 | 1979.5 | 10.3% | NOISY |
| small_grad_eigh_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=eigh, n=4 | 4 | 64 | 46545.6 | 6280.9 | 16.3% | NOISY |
| small_grad_eigh_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=eigh, n=16 | 4 | 32 | 66666.7 | 6509.8 | 37.5% | NOISY |
| small_grad_eigh_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=eigh, n=16 | 4 | 16 | 75390.6 | 19253.9 | 32.4% | NOISY |
| small_grad_lu_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=lu, n=4 | 4 | 128 | 17788.1 | 649.9 | 3.4% | ok |
| small_grad_lu_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=lu, n=4 | 4 | 16 | 245518.2 | 116237.0 | 28.8% | NOISY |
| small_grad_lu_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=lu, n=16 | 4 | 64 | 25724.6 | 1850.3 | 8.7% | ok |
| small_grad_lu_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=lu, n=16 | 4 | 16 | 246184.9 | 30931.0 | 13.6% | NOISY |
| small_grad_svd_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=svd, n=4 | 4 | 16 | 56570.3 | 54346.4 | 48.5% | NOISY |
| small_grad_svd_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=svd, n=4 | 4 | 16 | 62674.4 | 4677.1 | 34.0% | NOISY |
| small_grad_svd_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=svd, n=16 | 4 | 32 | 108023.4 | 7911.5 | 11.3% | NOISY |
| small_grad_svd_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=svd, n=16 | 4 | 16 | 115453.1 | 2707.0 | 3.4% | ok |
| small_grad_solve_f64_trace-prepared_n4 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=solve, n=4 | 4 | 256 | 12407.7 | 1298.5 | 43.3% | NOISY |
| small_grad_solve_f64_pytorch_n4 | — | #2186 | pytorch | pytorch-cpu | f64 | op=solve, n=4 | 4 | 32 | 47408.9 | 6061.9 | 36.3% | NOISY |
| small_grad_solve_f64_trace-prepared_n16 | — | #2186 | trace-prepared | tenferro-rs | f64 | op=solve, n=16 | 4 | 128 | 18019.2 | 1893.2 | 11.5% | NOISY |
| small_grad_solve_f64_pytorch_n16 | — | #2186 | pytorch | pytorch-cpu | f64 | op=solve, n=16 | 4 | 64 | 55276.7 | 42523.4 | 35.7% | NOISY |
| fft_contiguous_axis_c64_fft-executor_n128 | contiguous_axis | #1765 | fft-executor | tenferro-rs | c64 | n=128, layout_class=contiguous_axis, axis=0 | 4 | 1 | 5597917.0 | 1310416.0 | 14.9% | NOISY |
| fft_contiguous_axis_c64_pytorch_n128 | contiguous_axis | #1765 | pytorch | pytorch-cpu | c64 | n=128, layout_class=contiguous_axis, axis=2 | 4 | 1 | 5678459.0 | 2022125.0 | 34.3% | NOISY |
| fft_strided_axis_c64_fft-executor_n128 | strided_axis | #1765 | fft-executor | tenferro-rs | c64 | n=128, layout_class=strided_axis, axis=2 | 4 | 1 | 23437833.0 | 4185771.0 | 9.3% | ok |
| fft_strided_axis_c64_pytorch_n128 | strided_axis | #1765 | pytorch | pytorch-cpu | c64 | n=128, layout_class=strided_axis, axis=0 | 4 | 1 | 21095125.0 | 308041.5 | 8.1% | ok |
| degenerate_dot_hadamard_f64_dot-general-shared_n1024 | — | #2111 | dot-general-shared | tenferro-rs | f64 | form=hadamard, n=1024 | 4 | 4 | 615312.5 | 35177.2 | 5.1% | ok |
| degenerate_dot_hadamard_f64_pytorch_n1024 | — | #2111 | pytorch | pytorch-cpu | f64 | form=hadamard, n=1024 | 4 | 2 | 637000.0 | 111073.0 | 12.2% | NOISY |
| degenerate_dot_outer_f64_dot-general-shared_n1024 | — | #2111 | dot-general-shared | tenferro-rs | f64 | form=outer, n=1024 | 4 | 2 | 397729.5 | 56551.8 | 8.7% | ok |
| degenerate_dot_outer_f64_pytorch_n1024 | — | #2111 | pytorch | pytorch-cpu | f64 | form=outer, n=1024 | 4 | 4 | 262145.8 | 25276.0 | 6.7% | ok |
| degenerate_dot_rank0_f64_dot-general-shared_n1024 | — | #2111 | dot-general-shared | tenferro-rs | f64 | form=rank0, n=1024 | 4 | 1 | 5698417.0 | 110854.5 | 9.7% | ok |
| degenerate_dot_rank0_f64_pytorch_n1024 | — | #2111 | pytorch | pytorch-cpu | f64 | form=rank0, n=1024 | 4 | 4 | 328875.0 | 24906.2 | 6.4% | ok |
| erased_add_f64_session-add_n256 | — | #1766 | session-add | tenferro-rs | f64 | n=256 | 4 | 4096 | 534.6 | 46.7 | 49.9% | NOISY |
| erased_add_f64_pytorch_n256 | — | #1766 | pytorch | pytorch-cpu | f64 | n=256 | 4 | 2048 | 816.7 | 183.0 | 39.8% | NOISY |
| erased_add_f64_session-add_n4096 | — | #1766 | session-add | tenferro-rs | f64 | n=4096 | 4 | 1024 | 1579.3 | 69.8 | 8.7% | ok |
| erased_add_f64_pytorch_n4096 | — | #1766 | pytorch | pytorch-cpu | f64 | n=4096 | 4 | 256 | 1606.8 | 186.3 | 8.2% | ok |
| erased_add_f64_session-add_n1048576 | — | #1766 | session-add | tenferro-rs | f64 | n=1048576 | 4 | 4 | 584666.8 | 32489.8 | 7.9% | ok |
| erased_add_f64_pytorch_n1048576 | — | #1766 | pytorch | pytorch-cpu | f64 | n=1048576 | 4 | 2 | 608875.0 | 93343.8 | 12.2% | NOISY |
| axpby_strided_source_f64_1024x1024_t4 | — | #2220 #2214 | strided-source | tenferro-rs | f64 | n=1024 | 4 | 2 | 1519250.0 | 143270.8 | 9.0% | ok |
| axpby_contiguous_source_f64_1024x1024_t4 | — | #2220 #2214 | contiguous-source | tenferro-rs | f64 | n=1024 | 4 | 4 | 502812.5 | 26526.1 | 5.8% | ok |
| axpby_strided_source_f64_1024x1024_host_t4 | — | #2220 #2214 | host | rust-loop | f64 | n=1024 | 4 | 2 | 1807208.0 | 172104.2 | 15.0% | NOISY |
| erased_construct_f64_col_n8 | — | #2177 | col-major | tenferro-rs | f64 | n=8, layout=col | 4 | 32768 | 65.6 | 3.4 | 33.3% | NOISY |
| erased_construct_f64_row_n8 | — | #2177 | row-major | tenferro-rs | f64 | n=8, layout=row | 4 | 16384 | 160.7 | 7.2 | 3.2% | ok |
| erased_construct_f64_col_n4096 | — | #2177 | col-major | tenferro-rs | f64 | n=4096, layout=col | 4 | 16384 | 66.7 | 3.5 | 9.4% | ok |
| erased_construct_f64_row_n4096 | — | #2177 | row-major | tenferro-rs | f64 | n=4096, layout=row | 4 | 128 | 15413.4 | 891.4 | 4.3% | ok |
| erased_construct_f64_col_n65536 | — | #2177 | col-major | tenferro-rs | f64 | n=65536, layout=col | 4 | 1024 | 95.9 | 12.1 | 14.3% | NOISY |
| erased_construct_f64_row_n65536 | — | #2177 | row-major | tenferro-rs | f64 | n=65536, layout=row | 4 | 16 | 237250.0 | 9328.1 | 27.6% | NOISY |
| eager_small_leaf_f64_eager-held-session | — | #1704 | eager-held-session | tenferro-rs | f64 | op=leaf | 4 | 8192 | 370.2 | 44.7 | 7.9% | ok |
| eager_small_add_f64_eager-held-session | — | #1667 | eager-held-session | tenferro-rs | f64 | op=add | 4 | 4096 | 531.8 | 43.8 | 8.7% | ok |
| eager_small_add_f64_pytorch | — | #1667 | pytorch | pytorch-cpu | f64 | op=add | 4 | 4096 | 721.9 | 29.4 | 297.3% | NOISY |
| eager_small_gemm_f64_eager-held-session | — | #1904 | eager-held-session | tenferro-rs | f64 | op=gemm | 4 | 2048 | 1186.0 | 56.1 | 3.7% | ok |
| eager_small_gemm_f64_pytorch | — | #1904 | pytorch | pytorch-cpu | f64 | op=gemm | 4 | 4096 | 801.7 | 27.3 | 3.7% | ok |
| trace_metadata_trace-fold_f32_1024x64_k50 | — | #2226 #2238 | trace-fold | tenferro-rs | f32 | rows=1024, cols=64, steps=50 | 4 | 2 | 1798312.5 | 103760.5 | 11.9% | NOISY |
| trace_metadata_trace-outputs_f32_1024x64_k50 | — | #2226 #2238 | trace-outputs | tenferro-rs | f32 | rows=1024, cols=64, steps=50 | 4 | 2 | 2081000.0 | 87531.2 | 3.0% | ok |
| trace_metadata_eager_f32_1024x64_k50 | — | #2226 #2238 | eager | tenferro-rs | f32 | rows=1024, cols=64, steps=50 | 4 | 2 | 1817375.0 | 128844.0 | 12.0% | NOISY |
| trace_metadata_pytorch_f32_1024x64_k50 | — | #2226 #2238 | pytorch | pytorch-cpu | f32 | rows=1024, cols=64, steps=50 | 4 | 1 | 4082042.0 | 454146.0 | 7.8% | ok |
| trace_metadata_fixed_neg_f32_8 | — | #2226 #2238 | trace-fold | tenferro-rs | f32 | rows=8, cols=1, steps=0 | 4 | 2048 | 1259.6 | 186.5 | 14.3% | NOISY |
| dot_general_l1_f32_mm16_t4 | — | #2764 #2979 #2964 #2922 | dot-general-into | tenferro-rs | f32 | n=16 | 4 | 4096 | 356.0 | 68.1 | 28.6% | NOISY |
| dot_general_l1_f32_mm16_t4_pytorch | — | #2764 #2979 #2964 #2922 | pytorch | pytorch-cpu | f32 | n=16 | 4 | 2048 | 1111.9 | 43.5 | 6.4% | ok |
| dot_general_l1_c32_mm16_t4 | — | #2764 #2979 #2964 #2922 | dot-general-into | tenferro-rs | c32 | n=16 | 4 | 4096 | 970.5 | 226.8 | 18.0% | NOISY |
| dot_general_l1_c32_mm16_t4_pytorch | — | #2764 #2979 #2964 #2922 | pytorch | pytorch-cpu | c32 | n=16 | 4 | 1024 | 2500.7 | 72.1 | 1.9% | ok |


## Timing boundaries

- **activation / eager-composed** — inside: hand-written formula from pre-B1 eager primitives, intermediate and output allocation; outside: backend/runtime construction, input, constant, mask and index construction, eager session entry, correctness_check.
- **activation / eager-single-call** — inside: one activation call, intermediate and output allocation; outside: backend/runtime construction, input, constant, mask and index construction, eager session entry, correctness_check.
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

### SKIPPED: activation_erf_f32_eager-single-call_1024x64 (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: activation_erf_f32_pytorch_1024x64 (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: activation_sigmoid_f32_eager-single-call_1024x64 (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: activation_sigmoid_f32_pytorch_1024x64 (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: activation_silu_f32_eager-single-call_1024x64 (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: activation_silu_f32_pytorch_1024x64 (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: activation_softplus_f32_eager-single-call_1024x64 (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: activation_softplus_f32_pytorch_1024x64 (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: activation_gelu_tanh_f32_eager-single-call_1024x64 (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: activation_gelu_tanh_f32_pytorch_1024x64 (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_structural_broadcast_in_dim_direct-shared (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_structural_broadcast_in_dim_pytorch (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_tanh_direct-shared (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_tanh_jax (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_log1p_direct-shared (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_log1p_pytorch (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_cos_direct-shared (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_cos_pytorch (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_sin_direct-shared (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_sin_pytorch (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_exp_direct-shared (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_exp_jax (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_expm1_direct-shared (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_expm1_jax (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_pow_direct-shared (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_pow_pytorch (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_complex_exp_direct-shared (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_complex_exp_julia-base (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_log_direct-shared (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_log_pytorch (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_reduce_max_axis1_direct-shared (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_reduce_max_axis1_julia-base (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_reduce_prod_strided_axis_direct-shared (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_reduce_prod_strided_axis_pytorch (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_reduce_sum_strided_axis_direct-shared (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_reduce_sum_strided_axis_pytorch (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_reduce_max_axis0_direct-shared (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_reduce_max_axis0_julia-base (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_reduce_min_axis1_direct-shared (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_reduce_min_axis1_julia-base (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_reduce_min_axis0_direct-shared (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_reduce_min_axis0_julia-base (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_reduce_max_all_direct-shared (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_reduce_max_all_julia-base (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_reduce_min_all_direct-shared (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_reduce_min_all_julia-base (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_complex_norm_fro_direct-shared (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_complex_norm_fro_jax (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_index_gather_direct-shared (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_index_gather_jax (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_index_scatter_direct-shared (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_index_scatter_pytorch (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_index_dynamic_update_slice_direct-shared (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_index_dynamic_update_slice_jax (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_perm_reverse_15d_3_materialize (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_perm_reverse_15d_3_strided-rs (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_structural_transpose_direct-shared (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_structural_transpose_pytorch (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_perm_reverse_23d_2_materialize (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_perm_reverse_23d_2_strided-rs (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_perm_transpose_3d_256_201_materialize (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_perm_transpose_3d_256_201_strided-rs (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_perm_cyclic_15d_3_materialize (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_perm_cyclic_15d_3_strided-rs (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_perm_transpose_3d_256_102_materialize (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_perm_transpose_3d_256_102_strided-rs (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_perm_tn_light_415_24d_scattered_to_colmajor_materialize (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_perm_tn_light_415_24d_scattered_to_colmajor_strided-rs (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_perm_tn_light_415_24d_contiguous_same_perm_materialize (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_perm_tn_light_415_24d_contiguous_same_perm_strided-rs (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_perm_rotation_6d_32_32_32_32_16_16_materialize (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_perm_rotation_6d_32_32_32_32_16_16_strided-rs (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_structural_extract_diagonal_direct-shared (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_structural_extract_diagonal_jax (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_fft_irfft_direct-shared (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_fft_irfft_mkl-dfti (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_fft_rfft_direct-shared (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_fft_rfft_mkl-dfti (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_fft_fft_direct-shared (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_fft_fft_mkl-dfti (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_fft_ifft_direct-shared (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_fft_ifft_mkl-dfti (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_metadata_transpose_view_metadata (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_metadata_transpose_view_julia-base (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_metadata_transpose_view_metadata-host-dyn (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_metadata_transpose_view_metadata-host-static (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_metadata_slice_view_metadata (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_metadata_slice_view_julia-base (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_metadata_slice_view_metadata-host-dyn (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_metadata_slice_view_metadata-host-static (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_metadata_reshape_view_metadata (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_metadata_reshape_view_julia-base (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_metadata_reshape_view_metadata-host-dyn (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_metadata_reshape_view_metadata-host-static (1 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: activation_erf_f32_eager-single-call_1024x64 (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: activation_erf_f32_pytorch_1024x64 (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: activation_sigmoid_f32_eager-single-call_1024x64 (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: activation_sigmoid_f32_pytorch_1024x64 (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: activation_silu_f32_eager-single-call_1024x64 (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: activation_silu_f32_pytorch_1024x64 (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: activation_softplus_f32_eager-single-call_1024x64 (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: activation_softplus_f32_pytorch_1024x64 (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: activation_gelu_tanh_f32_eager-single-call_1024x64 (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: activation_gelu_tanh_f32_pytorch_1024x64 (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_structural_broadcast_in_dim_direct-shared (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_structural_broadcast_in_dim_pytorch (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_tanh_direct-shared (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_tanh_jax (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_log1p_direct-shared (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_log1p_pytorch (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_cos_direct-shared (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_cos_pytorch (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_sin_direct-shared (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_sin_pytorch (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_exp_direct-shared (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_exp_jax (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_expm1_direct-shared (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_expm1_jax (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_pow_direct-shared (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_pow_pytorch (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_complex_exp_direct-shared (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_complex_exp_julia-base (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_log_direct-shared (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_log_pytorch (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_reduce_max_axis1_direct-shared (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_reduce_max_axis1_julia-base (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_reduce_prod_strided_axis_direct-shared (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_reduce_prod_strided_axis_pytorch (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_reduce_sum_strided_axis_direct-shared (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_reduce_sum_strided_axis_pytorch (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_reduce_max_axis0_direct-shared (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_reduce_max_axis0_julia-base (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_reduce_min_axis1_direct-shared (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_reduce_min_axis1_julia-base (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_reduce_min_axis0_direct-shared (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_reduce_min_axis0_julia-base (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_reduce_max_all_direct-shared (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_reduce_max_all_julia-base (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_reduce_min_all_direct-shared (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_real_reduce_min_all_julia-base (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_complex_norm_fro_direct-shared (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_complex_norm_fro_jax (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_index_gather_direct-shared (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_index_gather_jax (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_index_scatter_direct-shared (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_index_scatter_pytorch (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_index_dynamic_update_slice_direct-shared (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_index_dynamic_update_slice_jax (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_perm_reverse_15d_3_materialize (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_perm_reverse_15d_3_strided-rs (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_structural_transpose_direct-shared (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_structural_transpose_pytorch (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_perm_reverse_23d_2_materialize (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_perm_reverse_23d_2_strided-rs (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_perm_transpose_3d_256_201_materialize (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_perm_transpose_3d_256_201_strided-rs (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_perm_cyclic_15d_3_materialize (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_perm_cyclic_15d_3_strided-rs (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_perm_transpose_3d_256_102_materialize (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_perm_transpose_3d_256_102_strided-rs (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_perm_tn_light_415_24d_scattered_to_colmajor_materialize (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_perm_tn_light_415_24d_scattered_to_colmajor_strided-rs (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_perm_tn_light_415_24d_contiguous_same_perm_materialize (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_perm_tn_light_415_24d_contiguous_same_perm_strided-rs (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_perm_rotation_6d_32_32_32_32_16_16_materialize (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_perm_rotation_6d_32_32_32_32_16_16_strided-rs (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_structural_extract_diagonal_direct-shared (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_structural_extract_diagonal_jax (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_fft_irfft_direct-shared (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_fft_irfft_mkl-dfti (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_fft_rfft_direct-shared (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_fft_rfft_mkl-dfti (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_fft_fft_direct-shared (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_fft_fft_mkl-dfti (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_fft_ifft_direct-shared (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_fft_ifft_mkl-dfti (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_metadata_transpose_view_metadata (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_metadata_transpose_view_julia-base (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_metadata_transpose_view_metadata-host-dyn (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_metadata_transpose_view_metadata-host-static (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_metadata_slice_view_metadata (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_metadata_slice_view_julia-base (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_metadata_slice_view_metadata-host-dyn (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_metadata_slice_view_metadata-host-static (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_metadata_reshape_view_metadata (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_metadata_reshape_view_julia-base (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_metadata_reshape_view_metadata-host-dyn (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```

### SKIPPED: followup_metadata_reshape_view_metadata-host-static (4 threads)
```
cpu_followup MWE needs the Linux system-MKL build; skipped on darwin
```
