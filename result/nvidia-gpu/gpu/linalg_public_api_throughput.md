# gpu/linalg_public_api_throughput: CUDA public API benchmark

Measured cells: **58**. Unsupported cells: **6**, including **0** numerically verified but timing-excluded cells. Unsupported cells do not count as measured coverage.

Logical traffic: this run measured a plain device copy of 67108864 bytes at **1424.5 GB/s** on this device. Every record carries the logical bytes the case must move per operation and the ratio of the case's implied rate to that copy rate, in the sampling table below. Logical bytes are the declared array sizes, not device DRAM traffic: a case whose operands stay in cache moves less DRAM than its arrays suggest, so a ratio above 1 is recorded, not rejected.

Raw run: `data/results/nvidia-gpu/gpu/linalg_public_api_throughput/20270102_082518/`.

Large-shape view of the CUDA public linalg API surface: the 82 cases whose largest matrix dimension is at least 256. `large` is a shape class, not a measured classification: no row is asserted to be compute- or bandwidth-bound, and a memory-bound row takes the same time here as at a small shape (`householder_r_default_f32` measured 34.698 µs at 512x256 and 35.223 µs at 64x32). These rows are never comparable with, or averaged together with, the per-call overhead rows of `gpu/linalg_public_api_latency` (tenferro-rs #2087). Rows here are not lower than on pages published before this harness change for any timing reason: the sample clock starts inside `measure`, so engine construction was never part of a case median. What changed is repeated **untimed setup** work, which was removed: the CUDA engine is opened once per arm and held for the whole run instead of once per case, which shortens the untimed wall clock around the cases and moves no operation median on this page. The same problems, protocol and backends are split by shape class between the two suites. Issue 155.

This run compiled **2 NVRTC modules** in 1 of its arms, because the CUDA artifact cache started cold. The untimed wall of the cases that compiled is **9.7 s** of its 43.3 s of recorded case wall clock, and that wall also holds their fixture read, transfers and verification, so it is not a compile time.

Values are median (IQR) **µs per operation**. Samples time batches of declared operations plus device synchronization; retained output memory is limited to 256 MiB. Batch counts and raw durations are preserved in JSONL.

Cases marked † (**5** of 16) were sampled with a different number of operations per sample on different arms (see Ops/sample in the sampling table). Each value is still per operation, but the arms amortise launch and synchronization over different batch sizes, so a ratio between their columns is approximate and is not presented as a like-for-like comparison.

Setup, input transfers, library/plan initialization, JIT compilation, validation downloads and output destruction are outside timing. Intrinsic output allocation is inside timing; output-reuse rows instead use preallocated destinations across samples. Accumulating destinations are restored from prepared GPU seeds and synchronized before every batch clock, including initialization and calibration. Direct and eager each use one entered session across samples; direct FFT uses cached `FftExecutor`. JAX eager and compiled JIT are separate arms.

All measured output elements are checked against independently generated NumPy/SciPy reference results before and after sampling. Unsupported rows include unavailable APIs and APIs whose internal setup cannot be excluded; these are not performance measurements. Short batches limited by output memory remain identifiable in the sampling table.

| Case | tenferro-cuda-direct | tenferro-cuda-direct launches/op | pytorch-cuda | jax-cuda |
| --- | ---: | ---: | ---: | ---: |
| cholesky_f64_512x512 | 331.539 (3.558) | 1 | 341.137 (7.799) | 324.293 (12.430) |
| svdvals_f64_512x512 | 78356.351 (41.069) | 0 | 85185.493 (158.970) | 78507.551 (127.020) |
| eigvalsh_f64_512x512 | 5601.074 (10.529) | 0 | 5625.882 (18.885) | 6352.411 (70.987) |
| pinv_f64_512x512 | 78626.836 (50.681) | 20 | 85386.243 (254.817) | 79054.980 (124.232) |
| inv_f64_512x512 † | 1915.052 (5.731) | 5 | 1795.834 (3.804) | 2035.223 (78.472) |
| det_f64_512x512 | 1586.761 (7.613) | 13 | 1308.333 (4.044) | 1480.787 (93.337) |
| norm_f64_512x512 † | 17.470 (0.341) | 3 | 12.876 (0.119) | 128.685 (0.993) |
| triangular_solve_f64_512x512 † | 195.988 (0.430) | 0 | 308.440 (0.175) | 220.964 (0.845) |
| svd_full_tall_f64_512x256 | 19831.498 (21.726) | — | 20122.816 (39.216) | 19963.283 (86.290) |
| slogdet_positive_f64_256x256 | 661.990 (8.538) | — | 571.265 (1.090) | 581.501 (25.976) |
| householder_qr_tall_f64_512x256 | 1374.092 (3.334) | — | 1337.785 (5.114) | 1525.627 (72.060) |
| householder_from_factors_default_f64_512x256 | 1521.766 (10.375) | — | unsupported | unsupported |
| householder_append_default_f64_512x256 | 801.118 (6.321) | — | unsupported | unsupported |
| householder_r_default_f64_512x256 † | 9.108 (0.365) | — | 6.584 (0.559) | 94.896 (16.033) |
| householder_q_columns_prefix_f64_512x256 † | 75.941 (2.858) | — | 69.966 (1.091) | 284.742 (5.038) |
| lu_tall_f64_s256 | 804.775 (1.644) | — | unsupported | unsupported |

## API-inclusive eager results

These values include eager dispatch through the `EagerTensor` API and any AD bookkeeping or output wrapping performed by the call.

| Case | tenferro-cuda-eager | tenferro-cuda-eager launches/op |
| --- | ---: | ---: |
| cholesky_f64_512x512 | 351.362 (4.692) | 2 |
| svdvals_f64_512x512 | 78597.991 (159.100) | 1 |
| eigvalsh_f64_512x512 | 5619.825 (15.899) | 1 |
| pinv_f64_512x512 | 79185.399 (57.513) | 17 |
| inv_f64_512x512 † | 1985.612 (14.467) | 6 |
| det_f64_512x512 | 1620.205 (10.026) | 14 |
| norm_f64_512x512 † | 20.325 (1.231) | 3 |
| triangular_solve_f64_512x512 † | 214.150 (2.878) | 2 |
| svd_full_tall_f64_512x256 | 19975.281 (34.866) | — |
| slogdet_positive_f64_256x256 | 711.433 (16.413) | — |
| householder_qr_tall_f64_512x256 | 1394.465 (5.028) | — |
| householder_from_factors_default_f64_512x256 | 1583.780 (20.161) | — |
| householder_append_default_f64_512x256 | 851.320 (15.720) | — |
| householder_r_default_f64_512x256 † | 17.671 (0.809) | — |
| householder_q_columns_prefix_f64_512x256 † | 92.983 (4.195) | — |
| lu_tall_f64_s256 | 821.423 (3.634) | — |

## Sampling

| Case | Backend | Ops/sample | Samples | Median batch ms | Bytes/op | Copy ratio | Verification error/tolerance |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cholesky_f64_512x512 | jax-cuda | 8 | 15 | 2.594 | 4194304 | 0.009 | 4.418e-07 |
| cholesky_f64_512x512 | pytorch-cuda | 8 | 15 | 2.729 | 4194304 | 0.009 | 4.418e-07 |
| cholesky_f64_512x512 | tenferro-cuda-direct | 8 | 15 | 2.652 | 4194304 | 0.009 | 4.418e-07 |
| cholesky_f64_512x512 | tenferro-cuda-eager | 8 | 15 | 2.811 | 4194304 | 0.008 | 4.418e-07 |
| det_f64_512x512 | jax-cuda | 2 | 15 | 2.962 | 2097160 | 0.001 | 1.426e-05 |
| det_f64_512x512 | pytorch-cuda | 2 | 15 | 2.617 | 2097160 | 0.001 | 1.369e-05 |
| det_f64_512x512 | tenferro-cuda-direct | 2 | 15 | 3.174 | 2097160 | 0.001 | 1.426e-05 |
| det_f64_512x512 | tenferro-cuda-eager | 2 | 15 | 3.240 | 2097160 | 0.001 | 1.426e-05 |
| eigvalsh_f64_512x512 | jax-cuda | 1 | 15 | 6.352 | 2101248 | 0.000 | 1.767e-06 |
| eigvalsh_f64_512x512 | pytorch-cuda | 1 | 15 | 5.626 | 2101248 | 0.000 | 1.767e-06 |
| eigvalsh_f64_512x512 | tenferro-cuda-direct | 1 | 15 | 5.601 | 2101248 | 0.000 | 1.767e-06 |
| eigvalsh_f64_512x512 | tenferro-cuda-eager | 1 | 15 | 5.620 | 2101248 | 0.000 | 1.767e-06 |
| householder_append_default_f64_512x256 | jax-cuda | — | — | — | 3147776 | unavailable | No verified single public QR state initialization/update counterpart; factor multiplication or full refactorization is not substituted. |
| householder_append_default_f64_512x256 | pytorch-cuda | — | — | — | 3147776 | unavailable | No verified single public QR state initialization/update counterpart; factor multiplication or full refactorization is not substituted. |
| householder_append_default_f64_512x256 | tenferro-cuda-direct | 4 | 15 | 3.204 | 3147776 | 0.003 | 9.992e-07 |
| householder_append_default_f64_512x256 | tenferro-cuda-eager | 4 | 15 | 3.405 | 3147776 | 0.003 | 9.992e-07 |
| householder_from_factors_default_f64_512x256 | jax-cuda | — | — | — | 3672064 | unavailable | No verified single public QR state initialization/update counterpart; factor multiplication or full refactorization is not substituted. |
| householder_from_factors_default_f64_512x256 | pytorch-cuda | — | — | — | 3672064 | unavailable | No verified single public QR state initialization/update counterpart; factor multiplication or full refactorization is not substituted. |
| householder_from_factors_default_f64_512x256 | tenferro-cuda-direct | 2 | 15 | 3.044 | 3672064 | 0.002 | 8.882e-07 |
| householder_from_factors_default_f64_512x256 | tenferro-cuda-eager | 2 | 15 | 3.168 | 3672064 | 0.002 | 8.882e-07 |
| householder_q_columns_prefix_f64_512x256 | jax-cuda | 8 | 15 | 2.278 | 1081344 | 0.003 | 1.136e-07 |
| householder_q_columns_prefix_f64_512x256 | pytorch-cuda | 32 | 15 | 2.239 | 1081344 | 0.011 | 1.136e-07 |
| householder_q_columns_prefix_f64_512x256 | tenferro-cuda-direct | 32 | 15 | 2.430 | 1081344 | 0.010 | 1.136e-07 |
| householder_q_columns_prefix_f64_512x256 | tenferro-cuda-eager | 32 | 15 | 2.975 | 1081344 | 0.008 | 1.136e-07 |
| householder_qr_tall_f64_512x256 | jax-cuda | 2 | 15 | 3.051 | 2099200 | 0.001 | 1.887e-06 |
| householder_qr_tall_f64_512x256 | pytorch-cuda | 2 | 15 | 2.676 | 2099200 | 0.001 | 1.887e-06 |
| householder_qr_tall_f64_512x256 | tenferro-cuda-direct | 2 | 15 | 2.748 | 2099200 | 0.001 | 9.992e-07 |
| householder_qr_tall_f64_512x256 | tenferro-cuda-eager | 2 | 15 | 2.789 | 2099200 | 0.001 | 9.992e-07 |
| householder_r_default_f64_512x256 | jax-cuda | 32 | 15 | 3.037 | 1572864 | 0.012 | 9.976e-07 |
| householder_r_default_f64_512x256 | pytorch-cuda | 128 | 15 | 0.843 | 1572864 | 0.168 | 9.976e-07 |
| householder_r_default_f64_512x256 | tenferro-cuda-direct | 128 | 15 | 1.166 | 1572864 | 0.121 | 9.976e-07 |
| householder_r_default_f64_512x256 | tenferro-cuda-eager | 64 | 15 | 1.131 | 1572864 | 0.062 | 9.976e-07 |
| inv_f64_512x512 | jax-cuda | 1 | 15 | 2.035 | 4194304 | 0.001 | 1.85e-06 |
| inv_f64_512x512 | pytorch-cuda | 2 | 15 | 3.592 | 4194304 | 0.002 | 1.85e-06 |
| inv_f64_512x512 | tenferro-cuda-direct | 2 | 15 | 3.830 | 4194304 | 0.002 | 1.85e-06 |
| inv_f64_512x512 | tenferro-cuda-eager | 1 | 15 | 1.986 | 4194304 | 0.001 | 1.85e-06 |
| lu_tall_f64_s256 | jax-cuda | — | — | — | 4718600 | unavailable | No verified single public API returns the matching P/L/U/parity contract; three-output LU plus parity computation is a different operation. |
| lu_tall_f64_s256 | pytorch-cuda | — | — | — | 4718600 | unavailable | No verified single public API returns the matching P/L/U/parity contract; three-output LU plus parity computation is a different operation. |
| lu_tall_f64_s256 | tenferro-cuda-direct | 4 | 15 | 3.219 | 4718600 | 0.004 | 1.104e-06 |
| lu_tall_f64_s256 | tenferro-cuda-eager | 4 | 15 | 3.286 | 4718600 | 0.004 | 1.104e-06 |
| norm_f64_512x512 | jax-cuda | 16 | 15 | 2.059 | 2097160 | 0.011 | 1.909e-07 |
| norm_f64_512x512 | pytorch-cuda | 256 | 15 | 3.296 | 2097160 | 0.114 | 1.909e-07 |
| norm_f64_512x512 | tenferro-cuda-direct | 128 | 15 | 2.236 | 2097160 | 0.084 | 0 |
| norm_f64_512x512 | tenferro-cuda-eager | 128 | 15 | 2.602 | 2097160 | 0.072 | 0 |
| pinv_f64_512x512 | jax-cuda | 1 | 15 | 79.055 | 4194320 | 0.000 | 9.031e-06 |
| pinv_f64_512x512 | pytorch-cuda | 1 | 15 | 85.386 | 4194320 | 0.000 | 8.691e-06 |
| pinv_f64_512x512 | tenferro-cuda-direct | 1 | 15 | 78.627 | 4194320 | 0.000 | 9.031e-06 |
| pinv_f64_512x512 | tenferro-cuda-eager | 1 | 15 | 79.185 | 4194320 | 0.000 | 9.031e-06 |
| slogdet_positive_f64_256x256 | jax-cuda | 4 | 15 | 2.326 | 524304 | 0.001 | 1.243e-06 |
| slogdet_positive_f64_256x256 | pytorch-cuda | 4 | 15 | 2.285 | 524304 | 0.001 | 1.087e-06 |
| slogdet_positive_f64_256x256 | tenferro-cuda-direct | 4 | 15 | 2.648 | 524304 | 0.001 | 1.243e-06 |
| slogdet_positive_f64_256x256 | tenferro-cuda-eager | 4 | 15 | 2.846 | 524304 | 0.001 | 1.243e-06 |
| svd_full_tall_f64_512x256 | jax-cuda | 1 | 15 | 19.963 | 3672064 | 0.000 | 7.76e-05 |
| svd_full_tall_f64_512x256 | pytorch-cuda | 1 | 15 | 20.123 | 3672064 | 0.000 | 7.76e-05 |
| svd_full_tall_f64_512x256 | tenferro-cuda-direct | 1 | 15 | 19.831 | 3672064 | 0.000 | 7.76e-05 |
| svd_full_tall_f64_512x256 | tenferro-cuda-eager | 1 | 15 | 19.975 | 3672064 | 0.000 | 7.76e-05 |
| svdvals_f64_512x512 | jax-cuda | 1 | 15 | 78.508 | 2101248 | 0.000 | 0.0002061 |
| svdvals_f64_512x512 | pytorch-cuda | 1 | 15 | 85.185 | 2101248 | 0.000 | 0.0002065 |
| svdvals_f64_512x512 | tenferro-cuda-direct | 1 | 15 | 78.356 | 2101248 | 0.000 | 0.0002061 |
| svdvals_f64_512x512 | tenferro-cuda-eager | 1 | 15 | 78.598 | 2101248 | 0.000 | 0.0002061 |
| triangular_solve_f64_512x512 | jax-cuda | 16 | 15 | 3.535 | 2162688 | 0.007 | 1.157e-06 |
| triangular_solve_f64_512x512 | pytorch-cuda | 8 | 15 | 2.468 | 2162688 | 0.005 | 9.176e-07 |
| triangular_solve_f64_512x512 | tenferro-cuda-direct | 16 | 15 | 3.136 | 2162688 | 0.008 | 1.157e-06 |
| triangular_solve_f64_512x512 | tenferro-cuda-eager | 16 | 15 | 3.426 | 2162688 | 0.007 | 1.157e-06 |

## Run metadata

```yaml
schema_version: 1
target_profile: nvidia-gpu
suite_id: gpu/linalg_public_api_throughput
suite_file: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/data/results/nvidia-gpu/gpu/routine_selection/20270102_082518/gpu_linalg_public_api_throughput.yaml
timestamp: '2027-01-02T08:25:18+00:00'
tenferro_rs:
  path: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/extern/tenferro-rs
  commit: 99666418ed3522d8b4369101ccf3826fdb006a39
  dirty: false
  features:
  - cuda
  resolved_path: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/extern/tenferro-rs
harness:
  path: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark
  commit: fa67cfe09a6f39d8a4b49622fd8144759d4870e0
  dirty: false
resolved_deps:
  strided-perm:
  - 0.8.0
  - 0.19.3
  strided-view:
  - 0.7.1
  - 0.19.3
  threadteam:
  - 0.1.0
  - 0.7.5
host:
  cpu: Intel(R) Xeon(R) Gold 6240R CPU @ 2.40GHz
  logical_cpus: 96
  power:
    intel_no_turbo: '0'
    governor: schedutil
    scaling_max_freq_khz: '4000000'
    smt:
      active: '1'
      control: 'on'
  numa:
    nodes: 2
    cpulists:
      '0': 0-23,48-71
      '1': 24-47,72-95
  smt_siblings:
  - 0,48
  - 1,49
  - 2,50
  - 3,51
  - 4,52
  - 5,53
  - 6,54
  - 7,55
  - 8,56
  - 9,57
  - 10,58
  - 11,59
  - 12,60
  - 13,61
  - 14,62
  - 15,63
  - 16,64
  - 17,65
  - 18,66
  - 19,67
  - 20,68
  - 21,69
  - 22,70
  - 23,71
  - 24,72
  - 25,73
  - 26,74
  - 27,75
  - 28,76
  - 29,77
  - 30,78
  - 31,79
  - 32,80
  - 33,81
  - 34,82
  - 35,83
  - 36,84
  - 37,85
  - 38,86
  - 39,87
  - 40,88
  - 41,89
  - 42,90
  - 43,91
  - 44,92
  - 45,93
  - 46,94
  - 47,95
  l3_domains:
  - 0-23,48-71
  - 24-47,72-95
build:
  toolchain:
    rustc: null
    rustc_release: null
    rustflags: null
    target_cpu: null
environment:
  container: devcontainer
  hostname: e16b50fb5664
  os: Linux-6.8.0-149-generic-x86_64-with-glibc2.39
  arch: x86_64
  cpu: x86_64
  affinity:
    pinning: none
    requested_measured_cpus: null
    observer_cpus: null
    override_of: null
    thread_budget: '1'
    measured_cpus: 0-95
    l3_domains:
    - 0-23,48-71
    - 24-47,72-95
    cpu_boost: null
    scaling_governor: schedutil
    scaling_driver: intel_cpufreq
  env:
    OMP_NUM_THREADS: '1'
    RAYON_NUM_THREADS: '1'
    BENCHMARK_TARGET_PROFILE: nvidia-gpu
    OPENBLAS_NUM_THREADS: '1'
    MATMUL_NUM_THREADS: '1'
    CUDA_HOME: /opt/tenferro-benchmark-ci/cuda
    CUDA_PATH: /opt/tenferro-benchmark-ci/cuda
    TENFERRO_CUTENSOR_PATH: /opt/tenferro-benchmark-ci/cutensor/lib/libcutensor.so.2
    GPU_RUNTIME_SHA256: c8fe254d6f1f287d8410f63fc6a48c27fe354273720b630dc630a28ac5d26b11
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
  device_uuid: GPU-2f32ebac-c886-c5af-af82-3b822d285b0b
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
  - 0.095154
  - 0.092795
  - 0.093841
  - 0.094957
  - 0.093944
  - 0.094558
  - 0.094154
  - 0.095423
  - 0.09452
  - 0.093441
  - 0.094219
  - 0.094571
  - 0.093958
  - 0.094269
  - 0.093833
  median_ms: 0.094219
  bytes_per_second: 1424529319988.5374
  torch_version: 2.11.0+cu128
  cuda_version: '12.8'
  timestamp: '2027-01-02T08:38:27.835504+00:00'
gpu_assignment:
  role: benchmark
  physical_device_index: 0
  device_uuid: GPU-2f32ebac-c886-c5af-af82-3b822d285b0b
  cuda_visible_devices: GPU-2f32ebac-c886-c5af-af82-3b822d285b0b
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
    src/bin/benchmark_gpu_public_api.rs: 7a82803fba2d7a2e23ae674e93e098d29a5a4d7ddde472ac0fa712e8ed3de06e
    src/bin/benchmark_gpu_public_api/lifetime.rs: 9876702fe296608572b5b3015b07fb1b388291e9a7189b1fbb1d2696755809c3
    src/bin/benchmark_gpu_public_api/linalg.rs: e8121a793ab45e565d150633b7e9a473b4d4f2c457ae36baed344f2c809fcad5
    src/bin/benchmark_gpu_public_api/multi.rs: 950cb1b3c1a7cca37665b58e3de074bd906dafb8c84b17a51c27ce797a73afa8
    src/bin/benchmark_gpu_public_api/plan.rs: 108edbad472e42b1a734552826d6d233085b581a3484cc4444471435160a6fd8
    src/bin/benchmark_gpu_public_api/read_layout.rs: e5503f307eb736cd32fa665178d9e1e503be19cc1a88327b3a8e7d78e17f7987
    src/bin/benchmark_gpu_public_api/reuse.rs: 517e531a005db3743b7f6e4db7d8a2576aacc7c14689a622244c5d20f174c46a
    src/bin/benchmark_gpu_public_api/runtime_ops.rs: fc7dd87bb471dd7a2d849351c50968ce506fa0617757ffdda1c43b72a0c4451f
    src/bin/benchmark_gpu_public_api/state.rs: e1cc2781ce7392154f32cc19372c9fc41ae29765aedc544c7ae7bf02f873c12b
    src/bin/benchmark_gpu_public_api/structural.rs: e5f14a4878d35bbef57988877288f7352a37d257f4b29c4b8ac2598a1eeda29f
    /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/scripts/benchmark_gpu_public_api.py: cc2ff6a800ce0a232d944dcbafedf2f9c4e42f1c8638657bbb8d4100ca67480d
    /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/scripts/gpu_public_api_ops.py: b6f23e5407b1305bbf6bc5ec651dadc0106c99d6bd7adb59399ab638b61ce36e
    scripts/run_gpu_public_api.sh: b6e863eb405813766614d960a06b65d7469886a3c047519654ba8a27f66b3662
    data/results/nvidia-gpu/gpu/linalg_public_api_throughput/20270102_082518/fixtures/manifest.json: 8a74129fa252ab33835079b24a6ac6f6ab5b3b4e7796933304a8b929baf2626e
    target/release/benchmark_gpu_public_api: beb48bf45ca097b63c07aa41d22eb55693aca49b87942a97264d2eef2932377c
  reference_numpy_version: 2.4.2
  measurement_cpu:
    policy: 'disabled (GPU_BENCH_CPU_SELECT unset): arms run on the allocation unpinned'
    arms:
      jax-cuda:
        arm: jax-cuda
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2027-01-02T08:39:19Z'
      pytorch-cuda:
        arm: pytorch-cuda
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2027-01-02T08:39:08Z'
      tenferro-cuda-direct:
        arm: tenferro-cuda-direct
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2027-01-02T08:38:47Z'
      tenferro-cuda-eager:
        arm: tenferro-cuda-eager
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2027-01-02T08:38:58Z'
  compile:
    case_wall_seconds: 43.337
    compiling_processes: 1
    modules_compiled: 2
    compile_time_ms: null
    compile_time_scope: 'not measured: no compile interval was recorded; `compile_modules`
      counts the NVRTC modules and the untimed wall is the case wall'
    untimed_wall_seconds: 9.724
```

## Untimed work over the recorded budget

Each row records the wall clock it spent outside its timed region. These cases spent more than the recorded budget ratio (0.2) there. The threshold has no measured basis, so this is a recorded warning: it does not change a cell, its acceptance or the exit status of the run.

| Case | Backend | Warning |
| --- | --- | --- |
| cholesky_f64_512x512 | tenferro-cuda-direct | cholesky_f64_512x512 untimed 207.7 ms is 521% of the 39.9 ms timed region (budget 20%) |
| svdvals_f64_512x512 | tenferro-cuda-direct | svdvals_f64_512x512 untimed 553.1 ms is 47% of the 1176.3 ms timed region (budget 20%) |
| eigvalsh_f64_512x512 | tenferro-cuda-direct | eigvalsh_f64_512x512 untimed 60.7 ms is 72% of the 84.1 ms timed region (budget 20%) |
| pinv_f64_512x512 | tenferro-cuda-direct | pinv_f64_512x512 untimed 2921.1 ms is 247% of the 1180.3 ms timed region (budget 20%) |
| inv_f64_512x512 | tenferro-cuda-direct | inv_f64_512x512 untimed 44.0 ms is 76% of the 57.5 ms timed region (budget 20%) |
| det_f64_512x512 | tenferro-cuda-direct | det_f64_512x512 untimed 17.1 ms is 36% of the 47.6 ms timed region (budget 20%) |
| norm_f64_512x512 | tenferro-cuda-direct | norm_f64_512x512 untimed 8.3 ms is 25% of the 33.6 ms timed region (budget 20%) |
| svd_full_tall_f64_512x256 | tenferro-cuda-direct | svd_full_tall_f64_512x256 untimed 1164.0 ms is 391% of the 297.5 ms timed region (budget 20%) |
| slogdet_positive_f64_256x256 | tenferro-cuda-direct | slogdet_positive_f64_256x256 untimed 9.8 ms is 24% of the 40.2 ms timed region (budget 20%) |
| householder_qr_tall_f64_512x256 | tenferro-cuda-direct | householder_qr_tall_f64_512x256 untimed 6803.2 ms is 16517% of the 41.2 ms timed region (budget 20%) |
| householder_from_factors_default_f64_512x256 | tenferro-cuda-direct | householder_from_factors_default_f64_512x256 untimed 693.9 ms is 1519% of the 45.7 ms timed region (budget 20%) |
| householder_append_default_f64_512x256 | tenferro-cuda-direct | householder_append_default_f64_512x256 untimed 701.9 ms is 1460% of the 48.1 ms timed region (budget 20%) |
| householder_r_default_f64_512x256 | tenferro-cuda-direct | householder_r_default_f64_512x256 untimed 11.8 ms is 66% of the 17.8 ms timed region (budget 20%) |
| householder_q_columns_prefix_f64_512x256 | tenferro-cuda-direct | householder_q_columns_prefix_f64_512x256 untimed 13.4 ms is 37% of the 36.4 ms timed region (budget 20%) |
| lu_tall_f64_s256 | tenferro-cuda-direct | lu_tall_f64_s256 untimed 24.4 ms is 50% of the 48.4 ms timed region (budget 20%) |
| cholesky_f64_512x512 | tenferro-cuda-eager | cholesky_f64_512x512 untimed 193.3 ms is 457% of the 42.3 ms timed region (budget 20%) |
| svdvals_f64_512x512 | tenferro-cuda-eager | svdvals_f64_512x512 untimed 555.5 ms is 47% of the 1181.4 ms timed region (budget 20%) |
| eigvalsh_f64_512x512 | tenferro-cuda-eager | eigvalsh_f64_512x512 untimed 59.0 ms is 70% of the 84.4 ms timed region (budget 20%) |
| pinv_f64_512x512 | tenferro-cuda-eager | pinv_f64_512x512 untimed 2928.1 ms is 245% of the 1196.3 ms timed region (budget 20%) |
| inv_f64_512x512 | tenferro-cuda-eager | inv_f64_512x512 untimed 46.0 ms is 154% of the 29.8 ms timed region (budget 20%) |
| det_f64_512x512 | tenferro-cuda-eager | det_f64_512x512 untimed 20.2 ms is 42% of the 48.5 ms timed region (budget 20%) |
| norm_f64_512x512 | tenferro-cuda-eager | norm_f64_512x512 untimed 10.2 ms is 26% of the 39.5 ms timed region (budget 20%) |
| triangular_solve_f64_512x512 | tenferro-cuda-eager | triangular_solve_f64_512x512 untimed 11.9 ms is 23% of the 51.6 ms timed region (budget 20%) |
| svd_full_tall_f64_512x256 | tenferro-cuda-eager | svd_full_tall_f64_512x256 untimed 1319.9 ms is 440% of the 299.6 ms timed region (budget 20%) |
| slogdet_positive_f64_256x256 | tenferro-cuda-eager | slogdet_positive_f64_256x256 untimed 11.3 ms is 27% of the 42.7 ms timed region (budget 20%) |
| householder_qr_tall_f64_512x256 | tenferro-cuda-eager | householder_qr_tall_f64_512x256 untimed 785.4 ms is 1879% of the 41.8 ms timed region (budget 20%) |
| householder_from_factors_default_f64_512x256 | tenferro-cuda-eager | householder_from_factors_default_f64_512x256 untimed 803.4 ms is 1691% of the 47.5 ms timed region (budget 20%) |
| householder_append_default_f64_512x256 | tenferro-cuda-eager | householder_append_default_f64_512x256 untimed 770.9 ms is 1500% of the 51.4 ms timed region (budget 20%) |
| householder_r_default_f64_512x256 | tenferro-cuda-eager | householder_r_default_f64_512x256 untimed 11.1 ms is 66% of the 16.8 ms timed region (budget 20%) |
| householder_q_columns_prefix_f64_512x256 | tenferro-cuda-eager | householder_q_columns_prefix_f64_512x256 untimed 17.2 ms is 39% of the 44.5 ms timed region (budget 20%) |
| lu_tall_f64_s256 | tenferro-cuda-eager | lu_tall_f64_s256 untimed 32.5 ms is 66% of the 49.3 ms timed region (budget 20%) |
| cholesky_f64_512x512 | pytorch-cuda | cholesky_f64_512x512 untimed 215.7 ms is 529% of the 40.7 ms timed region (budget 20%) |
| svdvals_f64_512x512 | pytorch-cuda | svdvals_f64_512x512 untimed 608.9 ms is 47% of the 1284.0 ms timed region (budget 20%) |
| eigvalsh_f64_512x512 | pytorch-cuda | eigvalsh_f64_512x512 untimed 60.7 ms is 72% of the 84.4 ms timed region (budget 20%) |
| pinv_f64_512x512 | pytorch-cuda | pinv_f64_512x512 untimed 725.0 ms is 56% of the 1284.0 ms timed region (budget 20%) |
| inv_f64_512x512 | pytorch-cuda | inv_f64_512x512 untimed 71.8 ms is 133% of the 53.9 ms timed region (budget 20%) |
| det_f64_512x512 | pytorch-cuda | det_f64_512x512 untimed 661.5 ms is 1684% of the 39.3 ms timed region (budget 20%) |
| norm_f64_512x512 | pytorch-cuda | norm_f64_512x512 untimed 44.2 ms is 88% of the 50.0 ms timed region (budget 20%) |
| triangular_solve_f64_512x512 | pytorch-cuda | triangular_solve_f64_512x512 untimed 14.0 ms is 38% of the 37.0 ms timed region (budget 20%) |
| svd_full_tall_f64_512x256 | pytorch-cuda | svd_full_tall_f64_512x256 untimed 220.4 ms is 73% of the 303.1 ms timed region (budget 20%) |
| slogdet_positive_f64_256x256 | pytorch-cuda | slogdet_positive_f64_256x256 untimed 31.2 ms is 91% of the 34.3 ms timed region (budget 20%) |
| householder_qr_tall_f64_512x256 | pytorch-cuda | householder_qr_tall_f64_512x256 untimed 394.5 ms is 984% of the 40.1 ms timed region (budget 20%) |
| householder_r_default_f64_512x256 | pytorch-cuda | householder_r_default_f64_512x256 untimed 14.9 ms is 114% of the 13.1 ms timed region (budget 20%) |
| householder_q_columns_prefix_f64_512x256 | pytorch-cuda | householder_q_columns_prefix_f64_512x256 untimed 16.3 ms is 48% of the 34.0 ms timed region (budget 20%) |
| cholesky_f64_512x512 | jax-cuda | cholesky_f64_512x512 untimed 645.2 ms is 1663% of the 38.8 ms timed region (budget 20%) |
| svdvals_f64_512x512 | jax-cuda | svdvals_f64_512x512 untimed 762.1 ms is 65% of the 1180.4 ms timed region (budget 20%) |
| eigvalsh_f64_512x512 | jax-cuda | eigvalsh_f64_512x512 untimed 263.0 ms is 276% of the 95.2 ms timed region (budget 20%) |
| pinv_f64_512x512 | jax-cuda | pinv_f64_512x512 untimed 1497.8 ms is 126% of the 1186.5 ms timed region (budget 20%) |
| inv_f64_512x512 | jax-cuda | inv_f64_512x512 untimed 313.5 ms is 1029% of the 30.5 ms timed region (budget 20%) |
| det_f64_512x512 | jax-cuda | det_f64_512x512 untimed 364.2 ms is 814% of the 44.7 ms timed region (budget 20%) |
| norm_f64_512x512 | jax-cuda | norm_f64_512x512 untimed 261.6 ms is 844% of the 31.0 ms timed region (budget 20%) |
| triangular_solve_f64_512x512 | jax-cuda | triangular_solve_f64_512x512 untimed 335.6 ms is 632% of the 53.1 ms timed region (budget 20%) |
| svd_full_tall_f64_512x256 | jax-cuda | svd_full_tall_f64_512x256 untimed 486.5 ms is 162% of the 299.4 ms timed region (budget 20%) |
| slogdet_positive_f64_256x256 | jax-cuda | slogdet_positive_f64_256x256 untimed 355.3 ms is 1013% of the 35.1 ms timed region (budget 20%) |
| householder_qr_tall_f64_512x256 | jax-cuda | householder_qr_tall_f64_512x256 untimed 544.5 ms is 1177% of the 46.3 ms timed region (budget 20%) |
| householder_r_default_f64_512x256 | jax-cuda | householder_r_default_f64_512x256 untimed 304.3 ms is 663% of the 45.9 ms timed region (budget 20%) |
| householder_q_columns_prefix_f64_512x256 | jax-cuda | householder_q_columns_prefix_f64_512x256 untimed 376.8 ms is 1103% of the 34.2 ms timed region (budget 20%) |
