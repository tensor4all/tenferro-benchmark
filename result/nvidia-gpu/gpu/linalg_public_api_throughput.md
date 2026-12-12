# gpu/linalg_public_api_throughput: CUDA public API benchmark

Measured cells: **58**. Unsupported cells: **6**, including **0** numerically verified but timing-excluded cells. Unsupported cells do not count as measured coverage.

Logical traffic: this run measured a plain device copy of 67108864 bytes at **1455.2 GB/s** on this device. Every record carries the logical bytes the case must move per operation and the ratio of the case's implied rate to that copy rate, in the sampling table below. Logical bytes are the declared array sizes, not device DRAM traffic: a case whose operands stay in cache moves less DRAM than its arrays suggest, so a ratio above 1 is recorded, not rejected.

Raw run: `data/results/nvidia-gpu/gpu/linalg_public_api_throughput/20261212_082447/`.

Large-shape view of the CUDA public linalg API surface: the 82 cases whose largest matrix dimension is at least 256. `large` is a shape class, not a measured classification: no row is asserted to be compute- or bandwidth-bound, and a memory-bound row takes the same time here as at a small shape (`householder_r_default_f32` measured 34.698 µs at 512x256 and 35.223 µs at 64x32). These rows are never comparable with, or averaged together with, the per-call overhead rows of `gpu/linalg_public_api_latency` (tenferro-rs #2087). Rows here are not lower than on pages published before this harness change for any timing reason: the sample clock starts inside `measure`, so engine construction was never part of a case median. What changed is repeated **untimed setup** work, which was removed: the CUDA engine is opened once per arm and held for the whole run instead of once per case, which shortens the untimed wall clock around the cases and moves no operation median on this page. The same problems, protocol and backends are split by shape class between the two suites. Issue 155.

This run compiled **1 NVRTC modules** in 1 of its arms, because the CUDA artifact cache started cold. The untimed wall of the cases that compiled is **2.6 s** of its 31.0 s of recorded case wall clock, and that wall also holds their fixture read, transfers and verification, so it is not a compile time.

Values are median (IQR) **µs per operation**. Samples time batches of declared operations plus device synchronization; retained output memory is limited to 256 MiB. Batch counts and raw durations are preserved in JSONL.

Cases marked † (**4** of 16) were sampled with a different number of operations per sample on different arms (see Ops/sample in the sampling table). Each value is still per operation, but the arms amortise launch and synchronization over different batch sizes, so a ratio between their columns is approximate and is not presented as a like-for-like comparison.

Setup, input transfers, library/plan initialization, JIT compilation, validation downloads and output destruction are outside timing. Intrinsic output allocation is inside timing; output-reuse rows instead use preallocated destinations across samples. Accumulating destinations are restored from prepared GPU seeds and synchronized before every batch clock, including initialization and calibration. Direct and eager each use one entered session across samples; direct FFT uses cached `FftExecutor`. JAX eager and compiled JIT are separate arms.

All measured output elements are checked against independently generated NumPy/SciPy reference results before and after sampling. Unsupported rows include unavailable APIs and APIs whose internal setup cannot be excluded; these are not performance measurements. Short batches limited by output memory remain identifiable in the sampling table.

| Case | tenferro-cuda-direct | pytorch-cuda | jax-cuda |
| --- | ---: | ---: | ---: |
| cholesky_f64_512x512 | 319.139 (1.293) | 318.809 (1.424) | 305.859 (4.399) |
| svdvals_f64_512x512 | 78009.995 (38.210) | 85042.538 (61.651) | 78288.930 (44.471) |
| eigvalsh_f64_512x512 | 5586.350 (13.380) | 5602.591 (13.585) | 6139.489 (87.702) |
| pinv_f64_512x512 | 78392.372 (38.232) | 85200.582 (52.811) | 78595.555 (33.400) |
| inv_f64_512x512 | 1896.925 (5.823) | 1776.989 (5.273) | 1862.705 (12.120) |
| det_f64_512x512 | 1560.715 (4.883) | 1304.671 (5.395) | 1368.977 (11.015) |
| norm_f64_512x512 † | 17.229 (0.029) | 9.640 (0.015) | 64.579 (1.230) |
| triangular_solve_f64_512x512 † | 193.151 (0.266) | 305.740 (0.251) | 215.030 (2.060) |
| svd_full_tall_f64_512x256 | 19638.626 (21.651) | 19986.691 (18.419) | 19809.079 (28.680) |
| slogdet_positive_f64_256x256 | 636.025 (2.001) | 564.137 (1.600) | 551.657 (9.413) |
| householder_qr_tall_f64_512x256 | 1328.916 (2.525) | 1331.216 (3.625) | 1399.658 (23.608) |
| householder_from_factors_default_f64_512x256 | 1463.539 (7.666) | unsupported | unsupported |
| householder_append_default_f64_512x256 | 759.075 (1.894) | unsupported | unsupported |
| householder_r_default_f64_512x256 † | 14.849 (0.015) | 4.740 (0.012) | 39.267 (9.108) |
| householder_q_columns_prefix_f64_512x256 † | 155.861 (0.219) | 41.784 (0.123) | 93.027 (6.060) |
| lu_tall_f64_s256 | 784.985 (2.303) | unsupported | unsupported |

## API-inclusive eager results

These values include eager dispatch through the `EagerTensor` API and any AD bookkeeping or output wrapping performed by the call.

| Case | tenferro-cuda-eager |
| --- | ---: |
| cholesky_f64_512x512 | 327.867 (1.907) |
| svdvals_f64_512x512 | 78179.768 (25.516) |
| eigvalsh_f64_512x512 | 5493.999 (16.150) |
| pinv_f64_512x512 | 78474.333 (51.250) |
| inv_f64_512x512 | 1925.525 (3.685) |
| det_f64_512x512 | 1574.655 (4.625) |
| norm_f64_512x512 † | 17.117 (0.024) |
| triangular_solve_f64_512x512 † | 210.838 (0.431) |
| svd_full_tall_f64_512x256 | 19685.137 (25.851) |
| slogdet_positive_f64_256x256 | 640.313 (2.500) |
| householder_qr_tall_f64_512x256 | 1360.421 (4.523) |
| householder_from_factors_default_f64_512x256 | 1477.944 (12.195) |
| householder_append_default_f64_512x256 | 791.588 (2.808) |
| householder_r_default_f64_512x256 † | 15.456 (0.119) |
| householder_q_columns_prefix_f64_512x256 † | 156.887 (0.194) |
| lu_tall_f64_s256 | 788.497 (1.319) |

## Sampling

| Case | Backend | Ops/sample | Samples | Median batch ms | Bytes/op | Copy ratio | Verification error/tolerance |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cholesky_f64_512x512 | jax-cuda | 8 | 15 | 2.447 | 4194304 | 0.009 | 4.418e-07 |
| cholesky_f64_512x512 | pytorch-cuda | 8 | 15 | 2.550 | 4194304 | 0.009 | 4.418e-07 |
| cholesky_f64_512x512 | tenferro-cuda-direct | 8 | 15 | 2.553 | 4194304 | 0.009 | 4.418e-07 |
| cholesky_f64_512x512 | tenferro-cuda-eager | 8 | 15 | 2.623 | 4194304 | 0.009 | 4.418e-07 |
| det_f64_512x512 | jax-cuda | 2 | 15 | 2.738 | 2097160 | 0.001 | 1.426e-05 |
| det_f64_512x512 | pytorch-cuda | 2 | 15 | 2.609 | 2097160 | 0.001 | 1.369e-05 |
| det_f64_512x512 | tenferro-cuda-direct | 2 | 15 | 3.121 | 2097160 | 0.001 | 1.426e-05 |
| det_f64_512x512 | tenferro-cuda-eager | 2 | 15 | 3.149 | 2097160 | 0.001 | 1.426e-05 |
| eigvalsh_f64_512x512 | jax-cuda | 1 | 15 | 6.139 | 2101248 | 0.000 | 1.767e-06 |
| eigvalsh_f64_512x512 | pytorch-cuda | 1 | 15 | 5.603 | 2101248 | 0.000 | 1.767e-06 |
| eigvalsh_f64_512x512 | tenferro-cuda-direct | 1 | 15 | 5.586 | 2101248 | 0.000 | 1.767e-06 |
| eigvalsh_f64_512x512 | tenferro-cuda-eager | 1 | 15 | 5.494 | 2101248 | 0.000 | 1.767e-06 |
| householder_append_default_f64_512x256 | jax-cuda | — | — | — | 3147776 | unavailable | No verified single public QR state initialization/update counterpart; factor multiplication or full refactorization is not substituted. |
| householder_append_default_f64_512x256 | pytorch-cuda | — | — | — | 3147776 | unavailable | No verified single public QR state initialization/update counterpart; factor multiplication or full refactorization is not substituted. |
| householder_append_default_f64_512x256 | tenferro-cuda-direct | 4 | 15 | 3.036 | 3147776 | 0.003 | 9.992e-07 |
| householder_append_default_f64_512x256 | tenferro-cuda-eager | 4 | 15 | 3.166 | 3147776 | 0.003 | 9.992e-07 |
| householder_from_factors_default_f64_512x256 | jax-cuda | — | — | — | 3672064 | unavailable | No verified single public QR state initialization/update counterpart; factor multiplication or full refactorization is not substituted. |
| householder_from_factors_default_f64_512x256 | pytorch-cuda | — | — | — | 3672064 | unavailable | No verified single public QR state initialization/update counterpart; factor multiplication or full refactorization is not substituted. |
| householder_from_factors_default_f64_512x256 | tenferro-cuda-direct | 2 | 15 | 2.927 | 3672064 | 0.002 | 8.882e-07 |
| householder_from_factors_default_f64_512x256 | tenferro-cuda-eager | 2 | 15 | 2.956 | 3672064 | 0.002 | 8.882e-07 |
| householder_q_columns_prefix_f64_512x256 | jax-cuda | 32 | 15 | 2.977 | 1081344 | 0.008 | 1.136e-07 |
| householder_q_columns_prefix_f64_512x256 | pytorch-cuda | 64 | 15 | 2.674 | 1081344 | 0.018 | 1.136e-07 |
| householder_q_columns_prefix_f64_512x256 | tenferro-cuda-direct | 16 | 15 | 2.494 | 1081344 | 0.005 | 1.136e-07 |
| householder_q_columns_prefix_f64_512x256 | tenferro-cuda-eager | 16 | 15 | 2.510 | 1081344 | 0.005 | 1.136e-07 |
| householder_qr_tall_f64_512x256 | jax-cuda | 2 | 15 | 2.799 | 2099200 | 0.001 | 1.887e-06 |
| householder_qr_tall_f64_512x256 | pytorch-cuda | 2 | 15 | 2.662 | 2099200 | 0.001 | 1.887e-06 |
| householder_qr_tall_f64_512x256 | tenferro-cuda-direct | 2 | 15 | 2.658 | 2099200 | 0.001 | 9.992e-07 |
| householder_qr_tall_f64_512x256 | tenferro-cuda-eager | 2 | 15 | 2.721 | 2099200 | 0.001 | 9.992e-07 |
| householder_r_default_f64_512x256 | jax-cuda | 64 | 15 | 2.513 | 1572864 | 0.028 | 9.976e-07 |
| householder_r_default_f64_512x256 | pytorch-cuda | 128 | 15 | 0.607 | 1572864 | 0.228 | 9.976e-07 |
| householder_r_default_f64_512x256 | tenferro-cuda-direct | 256 | 15 | 3.801 | 1572864 | 0.073 | 9.976e-07 |
| householder_r_default_f64_512x256 | tenferro-cuda-eager | 128 | 15 | 1.978 | 1572864 | 0.070 | 9.976e-07 |
| inv_f64_512x512 | jax-cuda | 2 | 15 | 3.725 | 4194304 | 0.002 | 1.85e-06 |
| inv_f64_512x512 | pytorch-cuda | 2 | 15 | 3.554 | 4194304 | 0.002 | 1.85e-06 |
| inv_f64_512x512 | tenferro-cuda-direct | 2 | 15 | 3.794 | 4194304 | 0.002 | 1.85e-06 |
| inv_f64_512x512 | tenferro-cuda-eager | 2 | 15 | 3.851 | 4194304 | 0.001 | 1.85e-06 |
| lu_tall_f64_s256 | jax-cuda | — | — | — | 4718600 | unavailable | No verified single public API returns the matching P/L/U/parity contract; three-output LU plus parity computation is a different operation. |
| lu_tall_f64_s256 | pytorch-cuda | — | — | — | 4718600 | unavailable | No verified single public API returns the matching P/L/U/parity contract; three-output LU plus parity computation is a different operation. |
| lu_tall_f64_s256 | tenferro-cuda-direct | 4 | 15 | 3.140 | 4718600 | 0.004 | 1.104e-06 |
| lu_tall_f64_s256 | tenferro-cuda-eager | 4 | 15 | 3.154 | 4718600 | 0.004 | 1.104e-06 |
| norm_f64_512x512 | jax-cuda | 32 | 15 | 2.067 | 2097160 | 0.022 | 1.909e-07 |
| norm_f64_512x512 | pytorch-cuda | 256 | 15 | 2.468 | 2097160 | 0.149 | 1.909e-07 |
| norm_f64_512x512 | tenferro-cuda-direct | 128 | 15 | 2.205 | 2097160 | 0.084 | 0 |
| norm_f64_512x512 | tenferro-cuda-eager | 128 | 15 | 2.191 | 2097160 | 0.084 | 0 |
| pinv_f64_512x512 | jax-cuda | 1 | 15 | 78.596 | 4194320 | 0.000 | 9.031e-06 |
| pinv_f64_512x512 | pytorch-cuda | 1 | 15 | 85.201 | 4194320 | 0.000 | 8.691e-06 |
| pinv_f64_512x512 | tenferro-cuda-direct | 1 | 15 | 78.392 | 4194320 | 0.000 | 9.031e-06 |
| pinv_f64_512x512 | tenferro-cuda-eager | 1 | 15 | 78.474 | 4194320 | 0.000 | 9.031e-06 |
| slogdet_positive_f64_256x256 | jax-cuda | 4 | 15 | 2.207 | 524304 | 0.001 | 1.243e-06 |
| slogdet_positive_f64_256x256 | pytorch-cuda | 4 | 15 | 2.257 | 524304 | 0.001 | 1.087e-06 |
| slogdet_positive_f64_256x256 | tenferro-cuda-direct | 4 | 15 | 2.544 | 524304 | 0.001 | 1.243e-06 |
| slogdet_positive_f64_256x256 | tenferro-cuda-eager | 4 | 15 | 2.561 | 524304 | 0.001 | 1.243e-06 |
| svd_full_tall_f64_512x256 | jax-cuda | 1 | 15 | 19.809 | 3672064 | 0.000 | 7.76e-05 |
| svd_full_tall_f64_512x256 | pytorch-cuda | 1 | 15 | 19.987 | 3672064 | 0.000 | 7.76e-05 |
| svd_full_tall_f64_512x256 | tenferro-cuda-direct | 1 | 15 | 19.639 | 3672064 | 0.000 | 7.76e-05 |
| svd_full_tall_f64_512x256 | tenferro-cuda-eager | 1 | 15 | 19.685 | 3672064 | 0.000 | 7.76e-05 |
| svdvals_f64_512x512 | jax-cuda | 1 | 15 | 78.289 | 2101248 | 0.000 | 0.0002061 |
| svdvals_f64_512x512 | pytorch-cuda | 1 | 15 | 85.043 | 2101248 | 0.000 | 0.0002065 |
| svdvals_f64_512x512 | tenferro-cuda-direct | 1 | 15 | 78.010 | 2101248 | 0.000 | 0.0002061 |
| svdvals_f64_512x512 | tenferro-cuda-eager | 1 | 15 | 78.180 | 2101248 | 0.000 | 0.0002061 |
| triangular_solve_f64_512x512 | jax-cuda | 16 | 15 | 3.440 | 2162688 | 0.007 | 1.157e-06 |
| triangular_solve_f64_512x512 | pytorch-cuda | 8 | 15 | 2.446 | 2162688 | 0.005 | 9.176e-07 |
| triangular_solve_f64_512x512 | tenferro-cuda-direct | 16 | 15 | 3.090 | 2162688 | 0.008 | 1.157e-06 |
| triangular_solve_f64_512x512 | tenferro-cuda-eager | 16 | 15 | 3.373 | 2162688 | 0.007 | 1.157e-06 |

## Run metadata

```yaml
schema_version: 1
target_profile: nvidia-gpu
suite_id: gpu/linalg_public_api_throughput
suite_file: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/data/results/nvidia-gpu/gpu/routine_selection/20261212_082447/gpu_linalg_public_api_throughput.yaml
timestamp: '2026-12-12T08:24:47+00:00'
tenferro_rs:
  path: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/extern/tenferro-rs
  commit: d87a554ba64117525dd5c2415b373f8ebd09891c
  dirty: false
  features:
  - cuda
  resolved_path: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/extern/tenferro-rs
harness:
  path: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark
  commit: 28607cc2770db1f0a48a5a739e9d03b74038b08e
  dirty: false
resolved_deps:
  strided-perm:
  - 0.8.0
  - 0.17.0
  strided-view:
  - 0.7.1
  - 0.17.0
  threadteam:
  - 0.1.0
  - 0.6.1
host:
  cpu: AMD EPYC 9454 48-Core Processor
  logical_cpus: 192
  power:
    cpufreq_boost: '1'
    governor: schedutil
    scaling_max_freq_khz: '2750000'
    smt:
      active: '1'
      control: 'on'
  numa:
    nodes: 2
    cpulists:
      '0': 0-47,96-143
      '1': 48-95,144-191
  smt_siblings:
  - 0,96
  - 1,97
  - 2,98
  - 3,99
  - 4,100
  - 5,101
  - 6,102
  - 7,103
  - 8,104
  - 9,105
  - 10,106
  - 11,107
  - 12,108
  - 13,109
  - 14,110
  - 15,111
  - 16,112
  - 17,113
  - 18,114
  - 19,115
  - 20,116
  - 21,117
  - 22,118
  - 23,119
  - 24,120
  - 25,121
  - 26,122
  - 27,123
  - 28,124
  - 29,125
  - 30,126
  - 31,127
  - 32,128
  - 33,129
  - 34,130
  - 35,131
  - 36,132
  - 37,133
  - 38,134
  - 39,135
  - 40,136
  - 41,137
  - 42,138
  - 43,139
  - 44,140
  - 45,141
  - 46,142
  - 47,143
  - 48,144
  - 49,145
  - 50,146
  - 51,147
  - 52,148
  - 53,149
  - 54,150
  - 55,151
  - 56,152
  - 57,153
  - 58,154
  - 59,155
  - 60,156
  - 61,157
  - 62,158
  - 63,159
  - 64,160
  - 65,161
  - 66,162
  - 67,163
  - 68,164
  - 69,165
  - 70,166
  - 71,167
  - 72,168
  - 73,169
  - 74,170
  - 75,171
  - 76,172
  - 77,173
  - 78,174
  - 79,175
  - 80,176
  - 81,177
  - 82,178
  - 83,179
  - 84,180
  - 85,181
  - 86,182
  - 87,183
  - 88,184
  - 89,185
  - 90,186
  - 91,187
  - 92,188
  - 93,189
  - 94,190
  - 95,191
  l3_domains:
  - 0-5,96-101
  - 6-11,102-107
  - 12-17,108-113
  - 18-23,114-119
  - 24-29,120-125
  - 30-35,126-131
  - 36-41,132-137
  - 42-47,138-143
  - 48-53,144-149
  - 54-59,150-155
  - 60-65,156-161
  - 66-71,162-167
  - 72-77,168-173
  - 78-83,174-179
  - 84-89,180-185
  - 90-95,186-191
build:
  toolchain:
    rustc: null
    rustc_release: null
    rustflags: null
    target_cpu: null
environment:
  container: devcontainer
  hostname: 0f5bbb0879dd
  os: Linux-6.8.0-149-generic-x86_64-with-glibc2.39
  arch: x86_64
  cpu: x86_64
  affinity:
    pinning: none
    requested_measured_cpus: null
    observer_cpus: null
    override_of: null
    thread_budget: '1'
    measured_cpus: 0-191
    l3_domains:
    - 0-5,96-101
    - 6-11,102-107
    - 12-17,108-113
    - 18-23,114-119
    - 24-29,120-125
    - 30-35,126-131
    - 36-41,132-137
    - 42-47,138-143
    - 48-53,144-149
    - 54-59,150-155
    - 60-65,156-161
    - 66-71,162-167
    - 72-77,168-173
    - 78-83,174-179
    - 84-89,180-185
    - 90-95,186-191
    cpu_boost: enabled
    scaling_governor: schedutil
    scaling_driver: acpi-cpufreq
  env:
    OMP_NUM_THREADS: '1'
    RAYON_NUM_THREADS: '1'
    BENCHMARK_TARGET_PROFILE: nvidia-gpu
    OPENBLAS_NUM_THREADS: '1'
    MATMUL_NUM_THREADS: '1'
    CUDA_HOME: /opt/tenferro-benchmark-ci/cuda
    CUDA_PATH: /opt/tenferro-benchmark-ci/cuda
    TENFERRO_CUTENSOR_PATH: /opt/tenferro-benchmark-ci/cutensor/lib/libcutensor.so.2
    GPU_RUNTIME_SHA256: a076d20e449693ab3f256ae66b33fd0ef6f7a2acf903b9e678dc696e5701707e
    UV_PROJECT_ENVIRONMENT: /opt/tenferro-benchmark-ci/venv
    BENCH_RUNS: '15'
    BENCH_WARMUPS: '3'
timing_policy:
  version: 2
  scope: operation execution and completion synchronization
  setup: fixtures, H2D, runtime/session/handles, plans and compilation outside every
    timer
  cleanup: returned outputs retained until after timer stops
  minimum_untimed_priming_runs: 1
  short_operation_sampling: adaptive batches target 2 ms, at most 4096 operations
    and 256 MiB retained output; output-reuse destinations prepared before timing
  trace_execution: 'tenferro trace excluded: this suite compares immediate per-op
    calls, while trace executes a prepared graph in one caller-held session (run_prepared_in);
    JAX JIT compilation outside timing'
  setup_diagnostics: false
python_backends:
  pytorch:
    available: true
    version: 2.11.0+cu128
    file: /opt/tenferro-benchmark-ci/venv/lib/python3.12/site-packages/torch/__init__.py
    provider: mkl
    blas_info: mkl
    lapack_info: mkl
    config: "PyTorch built with:\n  - GCC 13.3\n  - C++ Version: 201703\n  - Intel(R)\
      \ oneAPI Math Kernel Library Version 2024.2-Product Build 20240605 for Intel(R)\
      \ 64 architecture applications\n  - Intel(R) MKL-DNN v3.10.2 (Git Hash f1d471933dc852f956fd05389f9313c7148783d5)\n\
      \  - OpenMP 201511 (a.k.a. OpenMP 4.5)\n  - LAPACK is enabled (usually provided\
      \ by MKL)\n  - NNPACK is enabled\n  - CPU capability usage: AVX512\n  - CUDA\
      \ Runtime 12.8\n  - NVCC architecture flags: -gencode;arch=compute_75,code=sm_75;-gencode;arch=compute_80,code=sm_80;-gencode;arch=compute_86,code=sm_86;-gencode;arch=compute_90,code=sm_90;-gencode;arch=compute_100,code=sm_100;-gencode;arch=compute_120,code=sm_120\n\
      \  - CuDNN 91.9  (built against CUDA 12.9)\n  - Magma 2.6.1\n  - Build settings:\
      \ BLAS_INFO=mkl, BUILD_TYPE=Release, COMMIT_SHA=70d99e998b4955e0049d13a98d77ae1b14db1f45,\
      \ CUDA_VERSION=12.8, CUDNN_VERSION=9.19.0, CXX_COMPILER=/opt/rh/gcc-toolset-13/root/usr/bin/c++,\
      \ CXX_FLAGS= -fvisibility-inlines-hidden -DUSE_PTHREADPOOL -DNDEBUG -DUSE_KINETO\
      \ -DLIBKINETO_NOROCTRACER -DLIBKINETO_NOXPUPTI=ON -DUSE_FBGEMM -DUSE_MSLK -DUSE_PYTORCH_QNNPACK\
      \ -DUSE_XNNPACK -DSYMBOLICATE_MOBILE_DEBUG_HANDLE -O2 -fPIC -DC10_NODEPRECATED\
      \ -Wall -Wextra -Werror=return-type -Werror=non-virtual-dtor -Werror=range-loop-construct\
      \ -Werror=bool-operation -Wnarrowing -Wno-missing-field-initializers -Wno-unknown-pragmas\
      \ -Wno-unused-parameter -Wno-strict-overflow -Wno-strict-aliasing -Wno-stringop-overflow\
      \ -Wsuggest-override -Wno-psabi -Wno-error=old-style-cast -faligned-new -Wno-maybe-uninitialized\
      \ -fno-math-errno -fno-trapping-math -Werror=format -Wno-dangling-reference\
      \ -Wno-error=dangling-reference -Wno-stringop-overflow, LAPACK_INFO=mkl, PERF_WITH_AVX=1,\
      \ PERF_WITH_AVX2=1, TORCH_VERSION=2.11.0, USE_CUDA=ON, USE_CUDNN=ON, USE_CUSPARSELT=1,\
      \ USE_GFLAGS=OFF, USE_GLOG=OFF, USE_GLOO=ON, USE_MKL=ON, USE_MKLDNN=ON, USE_MPI=OFF,\
      \ USE_NCCL=1, USE_NNPACK=ON, USE_OPENMP=ON, USE_ROCM=OFF, USE_ROCM_KERNEL_ASSERT=OFF,\
      \ USE_XCCL=OFF, USE_XPU=OFF, \n"
    library: /opt/tenferro-benchmark-ci/venv/lib/python3.12/site-packages/torch/lib/libtorch_cpu.so
    linked_libraries:
    - /opt/tenferro-benchmark-ci/venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1
  jax:
    available: true
    version: 0.10.1
    jaxlib_version: 0.10.1
    backend: gpu
    file: /opt/tenferro-benchmark-ci/venv/lib/python3.12/site-packages/jaxlib/__init__.py
    provider: xla_gpu
    dot_backend: xla_gpu
    lapack_provider: none_detected
    library: /opt/tenferro-benchmark-ci/venv/lib/python3.12/site-packages/jaxlib/_ifrt_proxy.so
    linked_libraries: []
julia:
  available: false
  reason: julia not found on PATH
cuda:
  device_ordinal: 0
  device_name: NVIDIA A100 80GB PCIe
  device_uuid: GPU-6cfa2eb8-9f83-18aa-19dd-6183af19eaf7
  device_memory_bytes: 85899345920
  driver_version: 595.112.13
  runtime_version: '12.8'
  cuda_version: '13.2'
  toolkit_version: null
  toolkit_root: /opt/tenferro-benchmark-ci/cuda
  cutensor_version: 2.2.0
  cusolver_version: 11.7.3
  cudnn_version: '91900'
  artifact_cache:
    path: /root/.cache/tenferro-benchmark/cuda-artifacts/12.8.93/sm_80
    regime: warm
gpu_memory_calibration:
  kind: device_copy
  method: torch.Tensor.copy_ between two contiguous device buffers, one copy per sample,
    device synchronized before and after the clock
  device_ordinal: 0
  device_name: NVIDIA A100 80GB PCIe
  buffer_bytes: 67108864
  traffic_bytes_per_copy: 134217728
  traffic_model: one read plus one write of buffer_bytes per copy
  warmups: 3
  sample_ms:
  - 0.092431
  - 0.091991
  - 0.092432
  - 0.091741
  - 0.092282
  - 0.092801
  - 0.091812
  - 0.092511
  - 0.092232
  - 0.091781
  - 0.092702
  - 0.091271
  - 0.093732
  - 0.092151
  - 0.091542
  median_ms: 0.092232
  bytes_per_second: 1455218665972.7644
  torch_version: 2.11.0+cu128
  cuda_version: '12.8'
  timestamp: '2026-12-12T08:33:27.826524+00:00'
gpu_assignment:
  role: benchmark
  physical_device_index: 0
  device_uuid: GPU-6cfa2eb8-9f83-18aa-19dd-6183af19eaf7
  cuda_visible_devices: GPU-6cfa2eb8-9f83-18aa-19dd-6183af19eaf7
  process_device_ordinal: 0
  verification_only: false
collection:
  command: BENCHMARK_TARGET_PROFILE=nvidia-gpu GPU_BENCH_DEVICE=0 BENCH_RUNS=15 BENCH_WARMUPS=3
    ./scripts/run_gpu_public_api.sh linalg_public_api_throughput
  devcontainer_config: .devcontainer/cuda/devcontainer.json
  expected_cases: 16
  selected_cases: 16
  sha256:
    .devcontainer/cuda/devcontainer.json: 402f3763533ea1531d0e400193395302213fd1b151a42baaeaebeafca3acabcd
    .devcontainer/cuda/Dockerfile: 6eff822595fa44f53a6fd9eebe0f4e3cc9e28362d9cfa8cac977a21b10a823f2
    src/bin/benchmark_gpu_public_api.rs: f807adb35a2c03383fde11227a47dffbf0ec5cc08c45ce298f7d9aa6341bbb67
    src/bin/benchmark_gpu_public_api/lifetime.rs: 34be366f56aac88f5f3b86ade8018a15dad2bca85cea74f56cb2fe121917d0a9
    src/bin/benchmark_gpu_public_api/linalg.rs: e8121a793ab45e565d150633b7e9a473b4d4f2c457ae36baed344f2c809fcad5
    src/bin/benchmark_gpu_public_api/multi.rs: 950cb1b3c1a7cca37665b58e3de074bd906dafb8c84b17a51c27ce797a73afa8
    src/bin/benchmark_gpu_public_api/plan.rs: 108edbad472e42b1a734552826d6d233085b581a3484cc4444471435160a6fd8
    src/bin/benchmark_gpu_public_api/read_layout.rs: f51757a34c90ce68e6fae0994df74169ed0438022031465349c7379c7b2c85e0
    src/bin/benchmark_gpu_public_api/reuse.rs: 53bee3baaeba93f4e1ee57d0d1b9553c189edd51d1940ea630ad0dbaa05b11eb
    src/bin/benchmark_gpu_public_api/runtime_ops.rs: 88038508963fbc13303fb54b3898808e4303131321cabedb9f38255941ead438
    src/bin/benchmark_gpu_public_api/state.rs: e1cc2781ce7392154f32cc19372c9fc41ae29765aedc544c7ae7bf02f873c12b
    src/bin/benchmark_gpu_public_api/structural.rs: 09b3cbf0dc0579978344c1aa738f6367112a0c25236924441f690a59de3fb80e
    /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/scripts/benchmark_gpu_public_api.py: d1ff68f86496d991bcbc730138fe6e3076001b3f23cc1a94c44b96f6857cb8ed
    /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/scripts/gpu_public_api_ops.py: e88823db3f4a1fe43dc13c4743c9d78ece6af76a968724091af318dd8d7f2528
    scripts/run_gpu_public_api.sh: 7995bcf409258185e07210969a738896f64860b67df251fcd1100d11128a5431
    data/results/nvidia-gpu/gpu/linalg_public_api_throughput/20261212_082447/fixtures/manifest.json: 8a74129fa252ab33835079b24a6ac6f6ab5b3b4e7796933304a8b929baf2626e
    target/release/benchmark_gpu_public_api: 93d2fb1f80fdbb50937da7db3dfb1697fb26fb61749b5c467b4bc964743d543a
  reference_numpy_version: 2.4.2
  measurement_cpu:
    policy: 'disabled (GPU_BENCH_CPU_SELECT unset): arms run on the allocation unpinned'
    arms:
      jax-cuda:
        arm: jax-cuda
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-12T08:34:06Z'
      pytorch-cuda:
        arm: pytorch-cuda
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-12T08:33:57Z'
      tenferro-cuda-direct:
        arm: tenferro-cuda-direct
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-12T08:33:40Z'
      tenferro-cuda-eager:
        arm: tenferro-cuda-eager
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-12T08:33:49Z'
  compile:
    case_wall_seconds: 31.017
    compiling_processes: 1
    modules_compiled: 1
    compile_time_ms: null
    compile_time_scope: 'not measured: no compile interval was recorded; `compile_modules`
      counts the NVRTC modules and the untimed wall is the case wall'
    untimed_wall_seconds: 2.643
```

## Untimed work over the recorded budget

Each row records the wall clock it spent outside its timed region. These cases spent more than the recorded budget ratio (0.2) there. The threshold has no measured basis, so this is a recorded warning: it does not change a cell, its acceptance or the exit status of the run.

| Case | Backend | Warning |
| --- | --- | --- |
| cholesky_f64_512x512 | tenferro-cuda-direct | cholesky_f64_512x512 untimed 158.9 ms is 415% of the 38.3 ms timed region (budget 20%) |
| svdvals_f64_512x512 | tenferro-cuda-direct | svdvals_f64_512x512 untimed 549.7 ms is 47% of the 1170.7 ms timed region (budget 20%) |
| eigvalsh_f64_512x512 | tenferro-cuda-direct | eigvalsh_f64_512x512 untimed 54.0 ms is 64% of the 83.8 ms timed region (budget 20%) |
| pinv_f64_512x512 | tenferro-cuda-direct | pinv_f64_512x512 untimed 2642.8 ms is 224% of the 1177.9 ms timed region (budget 20%) |
| inv_f64_512x512 | tenferro-cuda-direct | inv_f64_512x512 untimed 39.2 ms is 67% of the 58.8 ms timed region (budget 20%) |
| det_f64_512x512 | tenferro-cuda-direct | det_f64_512x512 untimed 15.6 ms is 33% of the 46.9 ms timed region (budget 20%) |
| norm_f64_512x512 | tenferro-cuda-direct | norm_f64_512x512 untimed 6.7 ms is 20% of the 33.1 ms timed region (budget 20%) |
| svd_full_tall_f64_512x256 | tenferro-cuda-direct | svd_full_tall_f64_512x256 untimed 639.3 ms is 217% of the 294.6 ms timed region (budget 20%) |
| slogdet_positive_f64_256x256 | tenferro-cuda-direct | slogdet_positive_f64_256x256 untimed 9.2 ms is 24% of the 38.1 ms timed region (budget 20%) |
| householder_qr_tall_f64_512x256 | tenferro-cuda-direct | householder_qr_tall_f64_512x256 untimed 388.1 ms is 973% of the 39.9 ms timed region (budget 20%) |
| householder_from_factors_default_f64_512x256 | tenferro-cuda-direct | householder_from_factors_default_f64_512x256 untimed 391.1 ms is 893% of the 43.8 ms timed region (budget 20%) |
| householder_append_default_f64_512x256 | tenferro-cuda-direct | householder_append_default_f64_512x256 untimed 387.4 ms is 842% of the 46.0 ms timed region (budget 20%) |
| householder_r_default_f64_512x256 | tenferro-cuda-direct | householder_r_default_f64_512x256 untimed 13.1 ms is 23% of the 57.0 ms timed region (budget 20%) |
| householder_q_columns_prefix_f64_512x256 | tenferro-cuda-direct | householder_q_columns_prefix_f64_512x256 untimed 12.0 ms is 32% of the 37.4 ms timed region (budget 20%) |
| lu_tall_f64_s256 | tenferro-cuda-direct | lu_tall_f64_s256 untimed 22.6 ms is 48% of the 47.1 ms timed region (budget 20%) |
| cholesky_f64_512x512 | tenferro-cuda-eager | cholesky_f64_512x512 untimed 164.2 ms is 417% of the 39.3 ms timed region (budget 20%) |
| svdvals_f64_512x512 | tenferro-cuda-eager | svdvals_f64_512x512 untimed 550.8 ms is 47% of the 1175.1 ms timed region (budget 20%) |
| eigvalsh_f64_512x512 | tenferro-cuda-eager | eigvalsh_f64_512x512 untimed 52.5 ms is 64% of the 82.5 ms timed region (budget 20%) |
| pinv_f64_512x512 | tenferro-cuda-eager | pinv_f64_512x512 untimed 2661.4 ms is 226% of the 1177.1 ms timed region (budget 20%) |
| inv_f64_512x512 | tenferro-cuda-eager | inv_f64_512x512 untimed 34.7 ms is 60% of the 57.8 ms timed region (budget 20%) |
| det_f64_512x512 | tenferro-cuda-eager | det_f64_512x512 untimed 15.7 ms is 33% of the 47.2 ms timed region (budget 20%) |
| norm_f64_512x512 | tenferro-cuda-eager | norm_f64_512x512 untimed 6.9 ms is 21% of the 32.9 ms timed region (budget 20%) |
| svd_full_tall_f64_512x256 | tenferro-cuda-eager | svd_full_tall_f64_512x256 untimed 644.4 ms is 218% of the 295.3 ms timed region (budget 20%) |
| slogdet_positive_f64_256x256 | tenferro-cuda-eager | slogdet_positive_f64_256x256 untimed 9.8 ms is 26% of the 38.4 ms timed region (budget 20%) |
| householder_qr_tall_f64_512x256 | tenferro-cuda-eager | householder_qr_tall_f64_512x256 untimed 394.1 ms is 966% of the 40.8 ms timed region (budget 20%) |
| householder_from_factors_default_f64_512x256 | tenferro-cuda-eager | householder_from_factors_default_f64_512x256 untimed 389.0 ms is 878% of the 44.3 ms timed region (budget 20%) |
| householder_append_default_f64_512x256 | tenferro-cuda-eager | householder_append_default_f64_512x256 untimed 387.2 ms is 814% of the 47.6 ms timed region (budget 20%) |
| householder_r_default_f64_512x256 | tenferro-cuda-eager | householder_r_default_f64_512x256 untimed 9.2 ms is 31% of the 29.9 ms timed region (budget 20%) |
| householder_q_columns_prefix_f64_512x256 | tenferro-cuda-eager | householder_q_columns_prefix_f64_512x256 untimed 12.6 ms is 33% of the 37.7 ms timed region (budget 20%) |
| lu_tall_f64_s256 | tenferro-cuda-eager | lu_tall_f64_s256 untimed 23.0 ms is 49% of the 47.3 ms timed region (budget 20%) |
| cholesky_f64_512x512 | pytorch-cuda | cholesky_f64_512x512 untimed 159.3 ms is 416% of the 38.2 ms timed region (budget 20%) |
| svdvals_f64_512x512 | pytorch-cuda | svdvals_f64_512x512 untimed 604.2 ms is 47% of the 1277.3 ms timed region (budget 20%) |
| eigvalsh_f64_512x512 | pytorch-cuda | eigvalsh_f64_512x512 untimed 55.1 ms is 66% of the 84.1 ms timed region (budget 20%) |
| pinv_f64_512x512 | pytorch-cuda | pinv_f64_512x512 untimed 702.9 ms is 55% of the 1278.5 ms timed region (budget 20%) |
| inv_f64_512x512 | pytorch-cuda | inv_f64_512x512 untimed 58.1 ms is 109% of the 53.3 ms timed region (budget 20%) |
| det_f64_512x512 | pytorch-cuda | det_f64_512x512 untimed 455.0 ms is 1162% of the 39.2 ms timed region (budget 20%) |
| norm_f64_512x512 | pytorch-cuda | norm_f64_512x512 untimed 33.7 ms is 91% of the 37.0 ms timed region (budget 20%) |
| triangular_solve_f64_512x512 | pytorch-cuda | triangular_solve_f64_512x512 untimed 12.8 ms is 35% of the 36.7 ms timed region (budget 20%) |
| svd_full_tall_f64_512x256 | pytorch-cuda | svd_full_tall_f64_512x256 untimed 198.6 ms is 66% of the 300.3 ms timed region (budget 20%) |
| slogdet_positive_f64_256x256 | pytorch-cuda | slogdet_positive_f64_256x256 untimed 22.8 ms is 67% of the 33.9 ms timed region (budget 20%) |
| householder_qr_tall_f64_512x256 | pytorch-cuda | householder_qr_tall_f64_512x256 untimed 196.0 ms is 491% of the 39.9 ms timed region (budget 20%) |
| householder_r_default_f64_512x256 | pytorch-cuda | householder_r_default_f64_512x256 untimed 12.8 ms is 141% of the 9.1 ms timed region (budget 20%) |
| householder_q_columns_prefix_f64_512x256 | pytorch-cuda | householder_q_columns_prefix_f64_512x256 untimed 14.6 ms is 36% of the 40.1 ms timed region (budget 20%) |
| cholesky_f64_512x512 | jax-cuda | cholesky_f64_512x512 untimed 423.2 ms is 1149% of the 36.8 ms timed region (budget 20%) |
| svdvals_f64_512x512 | jax-cuda | svdvals_f64_512x512 untimed 669.7 ms is 57% of the 1174.3 ms timed region (budget 20%) |
| eigvalsh_f64_512x512 | jax-cuda | eigvalsh_f64_512x512 untimed 173.6 ms is 188% of the 92.1 ms timed region (budget 20%) |
| pinv_f64_512x512 | jax-cuda | pinv_f64_512x512 untimed 1020.4 ms is 87% of the 1178.9 ms timed region (budget 20%) |
| inv_f64_512x512 | jax-cuda | inv_f64_512x512 untimed 421.5 ms is 754% of the 55.9 ms timed region (budget 20%) |
| det_f64_512x512 | jax-cuda | det_f64_512x512 untimed 248.4 ms is 606% of the 41.0 ms timed region (budget 20%) |
| norm_f64_512x512 | jax-cuda | norm_f64_512x512 untimed 198.8 ms is 643% of the 30.9 ms timed region (budget 20%) |
| triangular_solve_f64_512x512 | jax-cuda | triangular_solve_f64_512x512 untimed 174.0 ms is 338% of the 51.6 ms timed region (budget 20%) |
| svd_full_tall_f64_512x256 | jax-cuda | svd_full_tall_f64_512x256 untimed 372.2 ms is 125% of the 297.1 ms timed region (budget 20%) |
| slogdet_positive_f64_256x256 | jax-cuda | slogdet_positive_f64_256x256 untimed 182.8 ms is 549% of the 33.3 ms timed region (budget 20%) |
| householder_qr_tall_f64_512x256 | jax-cuda | householder_qr_tall_f64_512x256 untimed 587.6 ms is 1401% of the 41.9 ms timed region (budget 20%) |
| householder_r_default_f64_512x256 | jax-cuda | householder_r_default_f64_512x256 untimed 201.0 ms is 495% of the 40.6 ms timed region (budget 20%) |
| householder_q_columns_prefix_f64_512x256 | jax-cuda | householder_q_columns_prefix_f64_512x256 untimed 223.7 ms is 497% of the 45.0 ms timed region (budget 20%) |
