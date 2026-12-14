# gpu/nn: CUDA public API benchmark

Measured cells: **41**. Unsupported cells: **3**, including **0** numerically verified but timing-excluded cells. Unsupported cells do not count as measured coverage.

Logical traffic: this run measured a plain device copy of 67108864 bytes at **1454.0 GB/s** on this device. Every record carries the logical bytes the case must move per operation and the ratio of the case's implied rate to that copy rate, in the sampling table below. Logical bytes are the declared array sizes, not device DRAM traffic: a case whose operands stay in cache moves less DRAM than its arrays suggest, so a ratio above 1 is recorded, not rejected.

Raw run: `data/results/nvidia-gpu/gpu/nn/20261212_082447/`.

Isolated public APIs and explicit unsupported timing contracts. Issue 155.

This run compiled **1 NVRTC modules** in 1 of its arms, because the CUDA artifact cache started cold. The untimed wall of the cases that compiled is **0.1 s** of its 7.7 s of recorded case wall clock, and that wall also holds their fixture read, transfers and verification, so it is not a compile time.

Values are median (IQR) **µs per operation**. Samples time batches of declared operations plus device synchronization; retained output memory is limited to 256 MiB. Batch counts and raw durations are preserved in JSONL.

Cases marked † (**5** of 11) were sampled with a different number of operations per sample on different arms (see Ops/sample in the sampling table). Each value is still per operation, but the arms amortise launch and synchronization over different batch sizes, so a ratio between their columns is approximate and is not presented as a like-for-like comparison.

Setup, input transfers, library/plan initialization, JIT compilation, validation downloads and output destruction are outside timing. Intrinsic output allocation is inside timing; output-reuse rows instead use preallocated destinations across samples. Accumulating destinations are restored from prepared GPU seeds and synchronized before every batch clock, including initialization and calibration. Direct and eager each use one entered session across samples; direct FFT uses cached `FftExecutor`. JAX eager and compiled JIT are separate arms.

All measured output elements are checked against independently generated NumPy/SciPy reference results before and after sampling. Unsupported rows include unavailable APIs and APIs whose internal setup cannot be excluded; these are not performance measurements. Short batches limited by output memory remain identifiable in the sampling table.

| Case | tenferro-cuda-direct | pytorch-cuda | jax-cuda |
| --- | ---: | ---: | ---: |
| sigmoid_f64_n1048576 † | 91.246 (0.107) | 10.839 (0.080) | 40.248 (1.373) |
| silu_f64_n1048576 | 101.255 (0.088) | 11.257 (0.060) | 39.421 (1.268) |
| softplus_f64_n1048576 | 28.475 (0.052) | 25.791 (0.057) | 37.800 (1.406) |
| gelu_f64_n1048576 † | 74.111 (0.098) | 15.087 (0.043) | 479.052 (12.661) |
| gelu_tanh_f64_n1048576 † | 114.352 (0.108) | 9.516 (0.039) | 677.516 (14.589) |
| softmax_f64_n1048576 † | 90.839 (0.071) (superseded) | 16.503 (0.034) (superseded) | 308.466 (8.197) (superseded) |
| log_softmax_f64_n1048576 | 92.765 (0.097) (superseded) | 12.878 (0.025) (superseded) | 38.714 (1.147) (superseded) |
| masked_softmax_f64_n1048576 † | 116.282 (0.123) (superseded) | unsupported | 530.866 (11.516) (superseded) |
| masked_log_softmax_f64_n1048576 | 114.346 (0.149) (superseded) | unsupported | 39.287 (1.342) (superseded) |
| layer_norm_f64_n1048576 | 87.836 (0.101) (superseded) | 30.616 (0.047) (superseded) | 103.348 (4.837) (superseded) |
| rms_norm_f64_n1048576 | 48.772 (0.076) (superseded) | 30.500 (0.063) (superseded) | unsupported |

## API-inclusive eager results

These values include eager dispatch through the `EagerTensor` API and any AD bookkeeping or output wrapping performed by the call.

| Case | tenferro-cuda-eager |
| --- | ---: |
| sigmoid_f64_n1048576 † | 91.240 (0.148) |
| silu_f64_n1048576 | 100.402 (0.174) |
| softplus_f64_n1048576 | 28.358 (0.034) |
| gelu_f64_n1048576 † | 74.156 (0.054) |
| gelu_tanh_f64_n1048576 † | 113.875 (0.198) |
| softmax_f64_n1048576 † | 90.999 (0.090) (superseded) |
| log_softmax_f64_n1048576 | 92.682 (0.106) (superseded) |
| masked_softmax_f64_n1048576 † | 116.732 (0.137) (superseded) |
| masked_log_softmax_f64_n1048576 | 114.632 (0.096) (superseded) |
| layer_norm_f64_n1048576 | 87.597 (0.173) (superseded) |
| rms_norm_f64_n1048576 | 48.623 (0.117) (superseded) |

## Sampling

| Case | Backend | Ops/sample | Samples | Median batch ms | Bytes/op | Copy ratio | Verification error/tolerance |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| gelu_f64_n1048576 | jax-cuda | 8 | 15 | 3.832 | 16777216 | 0.024 | 4.81e-08 |
| gelu_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.483 | 16777216 | 0.765 | 4.899e-08 |
| gelu_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 2.372 | 16777216 | 0.156 | 4.899e-08 |
| gelu_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 2.373 | 16777216 | 0.156 | 4.899e-08 |
| gelu_tanh_f64_n1048576 | jax-cuda | 4 | 15 | 2.710 | 16777216 | 0.017 | 4.349e-08 |
| gelu_tanh_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.305 | 16777216 | 1.213 | 4.349e-08 |
| gelu_tanh_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 3.659 | 16777216 | 0.101 | 4.349e-08 |
| gelu_tanh_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 3.644 | 16777216 | 0.101 | 4.349e-08 |
| layer_norm_f64_n1048576 | jax-cuda | 32 | 15 | 3.307 | 16777216 | 0.112 | 3.398e-07 |
| layer_norm_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.980 | 16777216 | 0.377 | 3.138e-07 |
| layer_norm_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 2.811 | 16777216 | 0.131 | 3.251e-07 |
| layer_norm_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 2.803 | 16777216 | 0.132 | 3.251e-07 |
| log_softmax_f64_n1048576 | jax-cuda | 32 | 15 | 1.239 | 16777216 | 0.298 | 2.377e-07 |
| log_softmax_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.412 | 16777216 | 0.896 | 2.377e-07 |
| log_softmax_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 2.968 | 16777216 | 0.124 | 2.377e-07 |
| log_softmax_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 2.966 | 16777216 | 0.125 | 2.377e-07 |
| masked_log_softmax_f64_n1048576 | jax-cuda | 32 | 15 | 1.257 | 17825792 | 0.312 | 2.489e-07 |
| masked_log_softmax_f64_n1048576 | pytorch-cuda | — | — | — | 17825792 | unavailable | No equivalent stable single PyTorch public masked-softmax operation; masked_fill plus softmax would change the operation contract. |
| masked_log_softmax_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 3.659 | 17825792 | 0.107 | 2.489e-07 |
| masked_log_softmax_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 3.668 | 17825792 | 0.107 | 2.489e-07 |
| masked_softmax_f64_n1048576 | jax-cuda | 4 | 15 | 2.123 | 17825792 | 0.023 | 8.658e-10 |
| masked_softmax_f64_n1048576 | pytorch-cuda | — | — | — | 17825792 | unavailable | No equivalent stable single PyTorch public masked-softmax operation; masked_fill plus softmax would change the operation contract. |
| masked_softmax_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 3.721 | 17825792 | 0.105 | 1.299e-09 |
| masked_softmax_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 3.735 | 17825792 | 0.105 | 1.299e-09 |
| rms_norm_f64_n1048576 | jax-cuda | — | — | — | 16777216 | unavailable | No equivalent single public JAX RMS-normalization operation; a composition is not timed as the missing API. |
| rms_norm_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.976 | 16777216 | 0.378 | 2.654e-07 |
| rms_norm_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 1.561 | 16777216 | 0.237 | 2.71e-07 |
| rms_norm_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 1.556 | 16777216 | 0.237 | 2.71e-07 |
| sigmoid_f64_n1048576 | jax-cuda | 32 | 15 | 1.288 | 16777216 | 0.287 | 7.964e-08 |
| sigmoid_f64_n1048576 | pytorch-cuda | 8 | 15 | 0.087 | 16777216 | 1.065 | 7.964e-08 |
| sigmoid_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 2.920 | 16777216 | 0.126 | 8.044e-08 |
| sigmoid_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 2.920 | 16777216 | 0.126 | 8.044e-08 |
| silu_f64_n1048576 | jax-cuda | 32 | 15 | 1.261 | 16777216 | 0.293 | 4.848e-08 |
| silu_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.360 | 16777216 | 1.025 | 4.848e-08 |
| silu_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 3.240 | 16777216 | 0.114 | 4.912e-08 |
| silu_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 3.213 | 16777216 | 0.115 | 4.912e-08 |
| softmax_f64_n1048576 | jax-cuda | 8 | 15 | 2.468 | 16777216 | 0.037 | 8.661e-10 |
| softmax_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.528 | 16777216 | 0.699 | 8.661e-10 |
| softmax_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 2.907 | 16777216 | 0.127 | 1.083e-09 |
| softmax_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 2.912 | 16777216 | 0.127 | 1.083e-09 |
| softplus_f64_n1048576 | jax-cuda | 32 | 15 | 1.210 | 16777216 | 0.305 | 1.467e-07 |
| softplus_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.825 | 16777216 | 0.447 | 1.467e-07 |
| softplus_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.911 | 16777216 | 0.405 | 1.467e-07 |
| softplus_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.907 | 16777216 | 0.407 | 1.467e-07 |


## Superseded rows

The following legacy axis-specific rows are preserved with their original recorded values for historical traceability, marked `superseded` (`benchmarks/superseded-rows.yaml`). Do not read ratios across backends from these rows; use the `contiguous_axis` and `strided_axis` replacement rows instead.

- `layer_norm_f64_n1048576` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `layer_norm_contiguous_axis_f64_n1048576`, `layer_norm_strided_axis_f64_n1048576`.
- `log_softmax_f64_n1048576` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `log_softmax_contiguous_axis_f64_n1048576`, `log_softmax_strided_axis_f64_n1048576`.
- `masked_log_softmax_f64_n1048576` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `masked_log_softmax_contiguous_axis_f64_n1048576`, `masked_log_softmax_strided_axis_f64_n1048576`.
- `masked_softmax_f64_n1048576` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `masked_softmax_contiguous_axis_f64_n1048576`, `masked_softmax_strided_axis_f64_n1048576`.
- `rms_norm_f64_n1048576` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `rms_norm_contiguous_axis_f64_n1048576`, `rms_norm_strided_axis_f64_n1048576`.
- `softmax_f64_n1048576` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `softmax_contiguous_axis_f64_n1048576`, `softmax_strided_axis_f64_n1048576`.

## Run metadata

```yaml
schema_version: 1
target_profile: nvidia-gpu
suite_id: gpu/nn
suite_file: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/data/results/nvidia-gpu/gpu/routine_selection/20261212_082447/gpu_nn.yaml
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
  - 0.091531
  - 0.091922
  - 0.092341
  - 0.092692
  - 0.092632
  - 0.092312
  - 0.091961
  - 0.092182
  - 0.093431
  - 0.090982
  - 0.092481
  - 0.091562
  - 0.092521
  - 0.092972
  - 0.092001
  median_ms: 0.092312
  bytes_per_second: 1453957535315.0186
  torch_version: 2.11.0+cu128
  cuda_version: '12.8'
  timestamp: '2026-12-12T08:34:32.878118+00:00'
gpu_assignment:
  role: benchmark
  physical_device_index: 0
  device_uuid: GPU-6cfa2eb8-9f83-18aa-19dd-6183af19eaf7
  cuda_visible_devices: GPU-6cfa2eb8-9f83-18aa-19dd-6183af19eaf7
  process_device_ordinal: 0
  verification_only: false
collection:
  command: BENCHMARK_TARGET_PROFILE=nvidia-gpu GPU_BENCH_DEVICE=0 BENCH_RUNS=15 BENCH_WARMUPS=3
    ./scripts/run_gpu_public_api.sh nn
  devcontainer_config: .devcontainer/cuda/devcontainer.json
  expected_cases: 11
  selected_cases: 11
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
    data/results/nvidia-gpu/gpu/nn/20261212_082447/fixtures/manifest.json: 06ffcecd4fd9ca2058834e8c222d97a2dc8d86d5506100cc2b091e779e957bbf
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
        finished_at: '2026-12-12T08:34:46Z'
      pytorch-cuda:
        arm: pytorch-cuda
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-12T08:34:41Z'
      tenferro-cuda-direct:
        arm: tenferro-cuda-direct
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-12T08:34:36Z'
      tenferro-cuda-eager:
        arm: tenferro-cuda-eager
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-12T08:34:38Z'
  compile:
    case_wall_seconds: 7.719
    compiling_processes: 1
    modules_compiled: 1
    compile_time_ms: null
    compile_time_scope: 'not measured: no compile interval was recorded; `compile_modules`
      counts the NVRTC modules and the untimed wall is the case wall'
    untimed_wall_seconds: 0.118
```

## Untimed work over the recorded budget

Each row records the wall clock it spent outside its timed region. These cases spent more than the recorded budget ratio (0.2) there. The threshold has no measured basis, so this is a recorded warning: it does not change a cell, its acceptance or the exit status of the run.

| Case | Backend | Warning |
| --- | --- | --- |
| sigmoid_f64_n1048576 | tenferro-cuda-direct | sigmoid_f64_n1048576 untimed 129.6 ms is 296% of the 43.8 ms timed region (budget 20%) |
| silu_f64_n1048576 | tenferro-cuda-direct | silu_f64_n1048576 untimed 69.2 ms is 142% of the 48.6 ms timed region (budget 20%) |
| softplus_f64_n1048576 | tenferro-cuda-direct | softplus_f64_n1048576 untimed 118.5 ms is 867% of the 13.7 ms timed region (budget 20%) |
| gelu_f64_n1048576 | tenferro-cuda-direct | gelu_f64_n1048576 untimed 75.2 ms is 211% of the 35.6 ms timed region (budget 20%) |
| gelu_tanh_f64_n1048576 | tenferro-cuda-direct | gelu_tanh_f64_n1048576 untimed 62.7 ms is 114% of the 54.9 ms timed region (budget 20%) |
| softmax_f64_n1048576 | tenferro-cuda-direct | softmax_f64_n1048576 untimed 93.6 ms is 215% of the 43.6 ms timed region (budget 20%) |
| log_softmax_f64_n1048576 | tenferro-cuda-direct | log_softmax_f64_n1048576 untimed 75.4 ms is 169% of the 44.5 ms timed region (budget 20%) |
| masked_softmax_f64_n1048576 | tenferro-cuda-direct | masked_softmax_f64_n1048576 untimed 75.9 ms is 136% of the 55.8 ms timed region (budget 20%) |
| masked_log_softmax_f64_n1048576 | tenferro-cuda-direct | masked_log_softmax_f64_n1048576 untimed 53.1 ms is 97% of the 54.9 ms timed region (budget 20%) |
| layer_norm_f64_n1048576 | tenferro-cuda-direct | layer_norm_f64_n1048576 untimed 81.1 ms is 192% of the 42.2 ms timed region (budget 20%) |
| rms_norm_f64_n1048576 | tenferro-cuda-direct | rms_norm_f64_n1048576 untimed 77.7 ms is 332% of the 23.4 ms timed region (budget 20%) |
| sigmoid_f64_n1048576 | tenferro-cuda-eager | sigmoid_f64_n1048576 untimed 126.3 ms is 288% of the 43.8 ms timed region (budget 20%) |
| silu_f64_n1048576 | tenferro-cuda-eager | silu_f64_n1048576 untimed 70.7 ms is 147% of the 48.2 ms timed region (budget 20%) |
| softplus_f64_n1048576 | tenferro-cuda-eager | softplus_f64_n1048576 untimed 68.8 ms is 505% of the 13.6 ms timed region (budget 20%) |
| gelu_f64_n1048576 | tenferro-cuda-eager | gelu_f64_n1048576 untimed 74.1 ms is 208% of the 35.6 ms timed region (budget 20%) |
| gelu_tanh_f64_n1048576 | tenferro-cuda-eager | gelu_tanh_f64_n1048576 untimed 67.2 ms is 123% of the 54.7 ms timed region (budget 20%) |
| softmax_f64_n1048576 | tenferro-cuda-eager | softmax_f64_n1048576 untimed 89.3 ms is 204% of the 43.7 ms timed region (budget 20%) |
| log_softmax_f64_n1048576 | tenferro-cuda-eager | log_softmax_f64_n1048576 untimed 76.8 ms is 173% of the 44.5 ms timed region (budget 20%) |
| masked_softmax_f64_n1048576 | tenferro-cuda-eager | masked_softmax_f64_n1048576 untimed 76.1 ms is 136% of the 56.1 ms timed region (budget 20%) |
| masked_log_softmax_f64_n1048576 | tenferro-cuda-eager | masked_log_softmax_f64_n1048576 untimed 53.1 ms is 96% of the 55.0 ms timed region (budget 20%) |
| layer_norm_f64_n1048576 | tenferro-cuda-eager | layer_norm_f64_n1048576 untimed 81.1 ms is 193% of the 42.1 ms timed region (budget 20%) |
| rms_norm_f64_n1048576 | tenferro-cuda-eager | rms_norm_f64_n1048576 untimed 77.5 ms is 332% of the 23.4 ms timed region (budget 20%) |
| sigmoid_f64_n1048576 | pytorch-cuda | sigmoid_f64_n1048576 untimed 204.5 ms is 15671% of the 1.3 ms timed region (budget 20%) |
| silu_f64_n1048576 | pytorch-cuda | silu_f64_n1048576 untimed 107.7 ms is 1987% of the 5.4 ms timed region (budget 20%) |
| softplus_f64_n1048576 | pytorch-cuda | softplus_f64_n1048576 untimed 105.9 ms is 855% of the 12.4 ms timed region (budget 20%) |
| gelu_f64_n1048576 | pytorch-cuda | gelu_f64_n1048576 untimed 110.4 ms is 1523% of the 7.2 ms timed region (budget 20%) |
| gelu_tanh_f64_n1048576 | pytorch-cuda | gelu_tanh_f64_n1048576 untimed 105.1 ms is 2300% of the 4.6 ms timed region (budget 20%) |
| softmax_f64_n1048576 | pytorch-cuda | softmax_f64_n1048576 untimed 119.9 ms is 1514% of the 7.9 ms timed region (budget 20%) |
| log_softmax_f64_n1048576 | pytorch-cuda | log_softmax_f64_n1048576 untimed 106.0 ms is 1714% of the 6.2 ms timed region (budget 20%) |
| layer_norm_f64_n1048576 | pytorch-cuda | layer_norm_f64_n1048576 untimed 111.5 ms is 759% of the 14.7 ms timed region (budget 20%) |
| rms_norm_f64_n1048576 | pytorch-cuda | rms_norm_f64_n1048576 untimed 101.6 ms is 694% of the 14.6 ms timed region (budget 20%) |
| sigmoid_f64_n1048576 | jax-cuda | sigmoid_f64_n1048576 untimed 406.8 ms is 2102% of the 19.4 ms timed region (budget 20%) |
| silu_f64_n1048576 | jax-cuda | silu_f64_n1048576 untimed 188.0 ms is 990% of the 19.0 ms timed region (budget 20%) |
| softplus_f64_n1048576 | jax-cuda | softplus_f64_n1048576 untimed 212.6 ms is 1180% of the 18.0 ms timed region (budget 20%) |
| gelu_f64_n1048576 | jax-cuda | gelu_f64_n1048576 untimed 451.2 ms is 783% of the 57.6 ms timed region (budget 20%) |
| gelu_tanh_f64_n1048576 | jax-cuda | gelu_tanh_f64_n1048576 untimed 313.4 ms is 769% of the 40.8 ms timed region (budget 20%) |
| softmax_f64_n1048576 | jax-cuda | softmax_f64_n1048576 untimed 721.8 ms is 1928% of the 37.4 ms timed region (budget 20%) |
| log_softmax_f64_n1048576 | jax-cuda | log_softmax_f64_n1048576 untimed 220.6 ms is 1187% of the 18.6 ms timed region (budget 20%) |
| masked_softmax_f64_n1048576 | jax-cuda | masked_softmax_f64_n1048576 untimed 583.0 ms is 1815% of the 32.1 ms timed region (budget 20%) |
| masked_log_softmax_f64_n1048576 | jax-cuda | masked_log_softmax_f64_n1048576 untimed 252.3 ms is 1333% of the 18.9 ms timed region (budget 20%) |
| layer_norm_f64_n1048576 | jax-cuda | layer_norm_f64_n1048576 untimed 215.3 ms is 429% of the 50.2 ms timed region (budget 20%) |
