# gpu/nn: CUDA public API benchmark

Measured cells: **41**. Unsupported cells: **3**, including **0** numerically verified but timing-excluded cells. Unsupported cells do not count as measured coverage.

Logical traffic: this run measured a plain device copy of 67108864 bytes at **1484.9 GB/s** on this device. Every record carries the logical bytes the case must move per operation and the ratio of the case's implied rate to that copy rate, in the sampling table below. Logical bytes are the declared array sizes, not device DRAM traffic: a case whose operands stay in cache moves less DRAM than its arrays suggest, so a ratio above 1 is recorded, not rejected.

Raw run: `data/results/nvidia-gpu/gpu/nn/20261205_082855/`.

Isolated public APIs and explicit unsupported timing contracts. Issue 155.

This run compiled **1 NVRTC modules** in 1 of its arms, because the CUDA artifact cache started cold. The untimed wall of the cases that compiled is **0.1 s** of its 15.1 s of recorded case wall clock, and that wall also holds their fixture read, transfers and verification, so it is not a compile time.

Values are median (IQR) **µs per operation**. Samples time batches of declared operations plus device synchronization; retained output memory is limited to 256 MiB. Batch counts and raw durations are preserved in JSONL.

Cases marked † (**5** of 11) were sampled with a different number of operations per sample on different arms (see Ops/sample in the sampling table). Each value is still per operation, but the arms amortise launch and synchronization over different batch sizes, so a ratio between their columns is approximate and is not presented as a like-for-like comparison.

Setup, input transfers, library/plan initialization, JIT compilation, validation downloads and output destruction are outside timing. Intrinsic output allocation is inside timing; output-reuse rows instead use preallocated destinations across samples. Accumulating destinations are restored from prepared GPU seeds and synchronized before every batch clock, including initialization and calibration. Direct and eager each use one entered session across samples; direct FFT uses cached `FftExecutor`. JAX eager and compiled JIT are separate arms.

All measured output elements are checked against independently generated NumPy/SciPy reference results before and after sampling. Unsupported rows include unavailable APIs and APIs whose internal setup cannot be excluded; these are not performance measurements. Short batches limited by output memory remain identifiable in the sampling table.

| Case | tenferro-cuda-direct | pytorch-cuda | jax-cuda |
| --- | ---: | ---: | ---: |
| sigmoid_f64_n1048576 † | 90.103 (0.116) | 10.518 (0.175) | 39.765 (1.514) |
| silu_f64_n1048576 | 100.270 (0.069) | 11.059 (0.037) | 35.139 (6.631) |
| softplus_f64_n1048576 | 28.316 (0.094) | 25.629 (0.045) | 30.451 (6.459) |
| gelu_f64_n1048576 † | 73.308 (0.078) | 14.883 (0.043) | 510.409 (40.529) |
| gelu_tanh_f64_n1048576 † | 113.038 (0.119) | 9.420 (0.044) | 663.792 (17.575) |
| softmax_f64_n1048576 † | 89.802 (0.091) | 16.327 (0.031) | 303.976 (4.190) |
| log_softmax_f64_n1048576 | 91.817 (0.059) | 12.716 (0.035) | 37.461 (2.712) |
| masked_softmax_f64_n1048576 † | 115.285 (0.134) | unsupported | 604.117 (43.826) |
| masked_log_softmax_f64_n1048576 | 113.373 (0.100) | unsupported | 44.622 (3.322) |
| layer_norm_f64_n1048576 | 86.749 (0.098) | 30.397 (0.041) | 111.227 (1.742) |
| rms_norm_f64_n1048576 | 48.072 (0.046) | 30.199 (0.037) | unsupported |

## API-inclusive eager results

These values include eager dispatch through the `EagerTensor` API and any AD bookkeeping or output wrapping performed by the call.

| Case | tenferro-cuda-eager |
| --- | ---: |
| sigmoid_f64_n1048576 † | 90.134 (0.060) |
| silu_f64_n1048576 | 99.298 (0.123) |
| softplus_f64_n1048576 | 28.226 (0.040) |
| gelu_f64_n1048576 † | 73.470 (0.227) |
| gelu_tanh_f64_n1048576 † | 112.569 (0.081) |
| softmax_f64_n1048576 † | 90.014 (0.054) |
| log_softmax_f64_n1048576 | 91.534 (0.122) |
| masked_softmax_f64_n1048576 † | 115.960 (0.154) |
| masked_log_softmax_f64_n1048576 | 113.781 (0.135) |
| layer_norm_f64_n1048576 | 86.322 (0.123) |
| rms_norm_f64_n1048576 | 47.913 (0.158) |

## Sampling

| Case | Backend | Ops/sample | Samples | Median batch ms | Bytes/op | Copy ratio | Verification error/tolerance |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| gelu_f64_n1048576 | jax-cuda | 8 | 15 | 4.083 | 16777216 | 0.022 | 4.81e-08 |
| gelu_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.476 | 16777216 | 0.759 | 4.899e-08 |
| gelu_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 2.346 | 16777216 | 0.154 | 4.899e-08 |
| gelu_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 2.351 | 16777216 | 0.154 | 4.899e-08 |
| gelu_tanh_f64_n1048576 | jax-cuda | 4 | 15 | 2.655 | 16777216 | 0.017 | 4.349e-08 |
| gelu_tanh_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.301 | 16777216 | 1.199 | 4.349e-08 |
| gelu_tanh_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 3.617 | 16777216 | 0.100 | 4.349e-08 |
| gelu_tanh_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 3.602 | 16777216 | 0.100 | 4.349e-08 |
| layer_norm_f64_n1048576 | jax-cuda | 32 | 15 | 3.559 | 16777216 | 0.102 | 3.398e-07 |
| layer_norm_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.973 | 16777216 | 0.372 | 3.138e-07 |
| layer_norm_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 2.776 | 16777216 | 0.130 | 3.251e-07 |
| layer_norm_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 2.762 | 16777216 | 0.131 | 3.251e-07 |
| log_softmax_f64_n1048576 | jax-cuda | 32 | 15 | 1.199 | 16777216 | 0.302 | 2.377e-07 |
| log_softmax_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.407 | 16777216 | 0.888 | 2.377e-07 |
| log_softmax_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 2.938 | 16777216 | 0.123 | 2.377e-07 |
| log_softmax_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 2.929 | 16777216 | 0.123 | 2.377e-07 |
| masked_log_softmax_f64_n1048576 | jax-cuda | 32 | 15 | 1.428 | 17825792 | 0.269 | 2.489e-07 |
| masked_log_softmax_f64_n1048576 | pytorch-cuda | — | — | — | 17825792 | unavailable | No equivalent stable single PyTorch public masked-softmax operation; masked_fill plus softmax would change the operation contract. |
| masked_log_softmax_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 3.628 | 17825792 | 0.106 | 2.489e-07 |
| masked_log_softmax_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 3.641 | 17825792 | 0.106 | 2.489e-07 |
| masked_softmax_f64_n1048576 | jax-cuda | 4 | 15 | 2.416 | 17825792 | 0.020 | 8.658e-10 |
| masked_softmax_f64_n1048576 | pytorch-cuda | — | — | — | 17825792 | unavailable | No equivalent stable single PyTorch public masked-softmax operation; masked_fill plus softmax would change the operation contract. |
| masked_softmax_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 3.689 | 17825792 | 0.104 | 1.299e-09 |
| masked_softmax_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 3.711 | 17825792 | 0.104 | 1.299e-09 |
| rms_norm_f64_n1048576 | jax-cuda | — | — | — | 16777216 | unavailable | No equivalent single public JAX RMS-normalization operation; a composition is not timed as the missing API. |
| rms_norm_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.966 | 16777216 | 0.374 | 2.654e-07 |
| rms_norm_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 1.538 | 16777216 | 0.235 | 2.71e-07 |
| rms_norm_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 1.533 | 16777216 | 0.236 | 2.71e-07 |
| sigmoid_f64_n1048576 | jax-cuda | 16 | 15 | 0.636 | 16777216 | 0.284 | 7.964e-08 |
| sigmoid_f64_n1048576 | pytorch-cuda | 8 | 15 | 0.084 | 16777216 | 1.074 | 7.964e-08 |
| sigmoid_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 2.883 | 16777216 | 0.125 | 8.044e-08 |
| sigmoid_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 2.884 | 16777216 | 0.125 | 8.044e-08 |
| silu_f64_n1048576 | jax-cuda | 32 | 15 | 1.124 | 16777216 | 0.322 | 4.848e-08 |
| silu_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.354 | 16777216 | 1.022 | 4.848e-08 |
| silu_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 3.209 | 16777216 | 0.113 | 4.912e-08 |
| silu_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 3.178 | 16777216 | 0.114 | 4.912e-08 |
| softmax_f64_n1048576 | jax-cuda | 8 | 15 | 2.432 | 16777216 | 0.037 | 8.661e-10 |
| softmax_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.522 | 16777216 | 0.692 | 8.661e-10 |
| softmax_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 2.874 | 16777216 | 0.126 | 1.083e-09 |
| softmax_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 2.880 | 16777216 | 0.126 | 1.083e-09 |
| softplus_f64_n1048576 | jax-cuda | 32 | 15 | 0.974 | 16777216 | 0.371 | 1.467e-07 |
| softplus_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.820 | 16777216 | 0.441 | 1.467e-07 |
| softplus_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.906 | 16777216 | 0.399 | 1.467e-07 |
| softplus_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.903 | 16777216 | 0.400 | 1.467e-07 |

## Run metadata

```yaml
schema_version: 1
target_profile: nvidia-gpu
suite_id: gpu/nn
suite_file: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/data/results/nvidia-gpu/gpu/routine_selection/20261205_082855/gpu_nn.yaml
timestamp: '2026-12-05T08:28:55+00:00'
tenferro_rs:
  path: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/extern/tenferro-rs
  commit: d87a554ba64117525dd5c2415b373f8ebd09891c
  dirty: false
  features:
  - cuda
  resolved_path: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/extern/tenferro-rs
harness:
  path: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark
  commit: a06aae31dd2072902dd4f8fa6c110acbec87b6ae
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
  cpu: AMD EPYC 9374F 32-Core Processor
  logical_cpus: 128
  power:
    cpufreq_boost: '1'
    governor: schedutil
    scaling_max_freq_khz: '3850000'
    smt:
      active: '1'
      control: 'on'
  numa:
    nodes: 2
    cpulists:
      '0': 0-31,64-95
      '1': 32-63,96-127
  smt_siblings:
  - 0,64
  - 1,65
  - 2,66
  - 3,67
  - 4,68
  - 5,69
  - 6,70
  - 7,71
  - 8,72
  - 9,73
  - 10,74
  - 11,75
  - 12,76
  - 13,77
  - 14,78
  - 15,79
  - 16,80
  - 17,81
  - 18,82
  - 19,83
  - 20,84
  - 21,85
  - 22,86
  - 23,87
  - 24,88
  - 25,89
  - 26,90
  - 27,91
  - 28,92
  - 29,93
  - 30,94
  - 31,95
  - 32,96
  - 33,97
  - 34,98
  - 35,99
  - 36,100
  - 37,101
  - 38,102
  - 39,103
  - 40,104
  - 41,105
  - 42,106
  - 43,107
  - 44,108
  - 45,109
  - 46,110
  - 47,111
  - 48,112
  - 49,113
  - 50,114
  - 51,115
  - 52,116
  - 53,117
  - 54,118
  - 55,119
  - 56,120
  - 57,121
  - 58,122
  - 59,123
  - 60,124
  - 61,125
  - 62,126
  - 63,127
  l3_domains:
  - 0-3,64-67
  - 4-7,68-71
  - 8-11,72-75
  - 12-15,76-79
  - 16-19,80-83
  - 20-23,84-87
  - 24-27,88-91
  - 28-31,92-95
  - 32-35,96-99
  - 36-39,100-103
  - 40-43,104-107
  - 44-47,108-111
  - 48-51,112-115
  - 52-55,116-119
  - 56-59,120-123
  - 60-63,124-127
build:
  toolchain:
    rustc: null
    rustc_release: null
    rustflags: null
    target_cpu: null
environment:
  container: devcontainer
  hostname: 6249bcc348aa
  os: Linux-6.8.0-138-generic-x86_64-with-glibc2.39
  arch: x86_64
  cpu: x86_64
  affinity:
    pinning: none
    requested_measured_cpus: null
    observer_cpus: null
    override_of: null
    thread_budget: '1'
    measured_cpus: 0-127
    l3_domains:
    - 0-3,64-67
    - 4-7,68-71
    - 8-11,72-75
    - 12-15,76-79
    - 16-19,80-83
    - 20-23,84-87
    - 24-27,88-91
    - 28-31,92-95
    - 32-35,96-99
    - 36-39,100-103
    - 40-43,104-107
    - 44-47,108-111
    - 48-51,112-115
    - 52-55,116-119
    - 56-59,120-123
    - 60-63,124-127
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
    GPU_RUNTIME_SHA256: b55777dcb9412c9001364a87494a1beeb7eb5ffba8244152a467d6fcdbfa729b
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
  device_uuid: GPU-16a255f1-c6ae-432a-2cc4-39eaba54dda4
  device_memory_bytes: 85899345920
  driver_version: 595.112.07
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
  - 0.090627
  - 0.090387
  - 0.090577
  - 0.088965
  - 0.091178
  - 0.089476
  - 0.091098
  - 0.090927
  - 0.089766
  - 0.090317
  - 0.091278
  - 0.090337
  - 0.090266
  - 0.090728
  - 0.090026
  median_ms: 0.090387
  bytes_per_second: 1484922920331.4636
  torch_version: 2.11.0+cu128
  cuda_version: '12.8'
  timestamp: '2026-12-05T08:38:53.701543+00:00'
gpu_assignment:
  role: benchmark
  physical_device_index: 0
  device_uuid: GPU-16a255f1-c6ae-432a-2cc4-39eaba54dda4
  cuda_visible_devices: GPU-16a255f1-c6ae-432a-2cc4-39eaba54dda4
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
    data/results/nvidia-gpu/gpu/nn/20261205_082855/fixtures/manifest.json: 06ffcecd4fd9ca2058834e8c222d97a2dc8d86d5506100cc2b091e779e957bbf
    target/release/benchmark_gpu_public_api: 4cf015533d68708ba7f0928eb49a6d8968875a5e9e2f7cea1e5ee3a50840fca2
  reference_numpy_version: 2.4.2
  measurement_cpu:
    policy: 'disabled (GPU_BENCH_CPU_SELECT unset): arms run on the allocation unpinned'
    arms:
      jax-cuda:
        arm: jax-cuda
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-05T08:39:14Z'
      pytorch-cuda:
        arm: pytorch-cuda
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-05T08:39:04Z'
      tenferro-cuda-direct:
        arm: tenferro-cuda-direct
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-05T08:38:57Z'
      tenferro-cuda-eager:
        arm: tenferro-cuda-eager
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-05T08:38:58Z'
  compile:
    case_wall_seconds: 15.112
    compiling_processes: 1
    modules_compiled: 1
    compile_time_ms: null
    compile_time_scope: 'not measured: no compile interval was recorded; `compile_modules`
      counts the NVRTC modules and the untimed wall is the case wall'
    untimed_wall_seconds: 0.109
```

## Untimed work over the recorded budget

Each row records the wall clock it spent outside its timed region. These cases spent more than the recorded budget ratio (0.2) there. The threshold has no measured basis, so this is a recorded warning: it does not change a cell, its acceptance or the exit status of the run.

| Case | Backend | Warning |
| --- | --- | --- |
| sigmoid_f64_n1048576 | tenferro-cuda-direct | sigmoid_f64_n1048576 untimed 120.4 ms is 279% of the 43.2 ms timed region (budget 20%) |
| silu_f64_n1048576 | tenferro-cuda-direct | silu_f64_n1048576 untimed 71.7 ms is 149% of the 48.1 ms timed region (budget 20%) |
| softplus_f64_n1048576 | tenferro-cuda-direct | softplus_f64_n1048576 untimed 108.7 ms is 800% of the 13.6 ms timed region (budget 20%) |
| gelu_f64_n1048576 | tenferro-cuda-direct | gelu_f64_n1048576 untimed 72.4 ms is 206% of the 35.2 ms timed region (budget 20%) |
| gelu_tanh_f64_n1048576 | tenferro-cuda-direct | gelu_tanh_f64_n1048576 untimed 64.1 ms is 118% of the 54.3 ms timed region (budget 20%) |
| softmax_f64_n1048576 | tenferro-cuda-direct | softmax_f64_n1048576 untimed 93.7 ms is 217% of the 43.1 ms timed region (budget 20%) |
| log_softmax_f64_n1048576 | tenferro-cuda-direct | log_softmax_f64_n1048576 untimed 69.5 ms is 158% of the 44.1 ms timed region (budget 20%) |
| masked_softmax_f64_n1048576 | tenferro-cuda-direct | masked_softmax_f64_n1048576 untimed 75.8 ms is 137% of the 55.3 ms timed region (budget 20%) |
| masked_log_softmax_f64_n1048576 | tenferro-cuda-direct | masked_log_softmax_f64_n1048576 untimed 55.3 ms is 102% of the 54.4 ms timed region (budget 20%) |
| layer_norm_f64_n1048576 | tenferro-cuda-direct | layer_norm_f64_n1048576 untimed 79.9 ms is 192% of the 41.6 ms timed region (budget 20%) |
| rms_norm_f64_n1048576 | tenferro-cuda-direct | rms_norm_f64_n1048576 untimed 76.7 ms is 333% of the 23.1 ms timed region (budget 20%) |
| sigmoid_f64_n1048576 | tenferro-cuda-eager | sigmoid_f64_n1048576 untimed 133.9 ms is 309% of the 43.3 ms timed region (budget 20%) |
| silu_f64_n1048576 | tenferro-cuda-eager | silu_f64_n1048576 untimed 72.9 ms is 153% of the 47.7 ms timed region (budget 20%) |
| softplus_f64_n1048576 | tenferro-cuda-eager | softplus_f64_n1048576 untimed 70.0 ms is 517% of the 13.5 ms timed region (budget 20%) |
| gelu_f64_n1048576 | tenferro-cuda-eager | gelu_f64_n1048576 untimed 73.6 ms is 209% of the 35.3 ms timed region (budget 20%) |
| gelu_tanh_f64_n1048576 | tenferro-cuda-eager | gelu_tanh_f64_n1048576 untimed 69.9 ms is 129% of the 54.0 ms timed region (budget 20%) |
| softmax_f64_n1048576 | tenferro-cuda-eager | softmax_f64_n1048576 untimed 79.0 ms is 183% of the 43.2 ms timed region (budget 20%) |
| log_softmax_f64_n1048576 | tenferro-cuda-eager | log_softmax_f64_n1048576 untimed 69.5 ms is 158% of the 43.9 ms timed region (budget 20%) |
| masked_softmax_f64_n1048576 | tenferro-cuda-eager | masked_softmax_f64_n1048576 untimed 78.6 ms is 141% of the 55.7 ms timed region (budget 20%) |
| masked_log_softmax_f64_n1048576 | tenferro-cuda-eager | masked_log_softmax_f64_n1048576 untimed 57.4 ms is 105% of the 54.6 ms timed region (budget 20%) |
| layer_norm_f64_n1048576 | tenferro-cuda-eager | layer_norm_f64_n1048576 untimed 82.9 ms is 200% of the 41.5 ms timed region (budget 20%) |
| rms_norm_f64_n1048576 | tenferro-cuda-eager | rms_norm_f64_n1048576 untimed 79.5 ms is 346% of the 23.0 ms timed region (budget 20%) |
| sigmoid_f64_n1048576 | pytorch-cuda | sigmoid_f64_n1048576 untimed 953.1 ms is 73839% of the 1.3 ms timed region (budget 20%) |
| silu_f64_n1048576 | pytorch-cuda | silu_f64_n1048576 untimed 754.1 ms is 14189% of the 5.3 ms timed region (budget 20%) |
| softplus_f64_n1048576 | pytorch-cuda | softplus_f64_n1048576 untimed 702.2 ms is 5709% of the 12.3 ms timed region (budget 20%) |
| gelu_f64_n1048576 | pytorch-cuda | gelu_f64_n1048576 untimed 647.9 ms is 9067% of the 7.1 ms timed region (budget 20%) |
| gelu_tanh_f64_n1048576 | pytorch-cuda | gelu_tanh_f64_n1048576 untimed 226.9 ms is 5020% of the 4.5 ms timed region (budget 20%) |
| softmax_f64_n1048576 | pytorch-cuda | softmax_f64_n1048576 untimed 103.0 ms is 1314% of the 7.8 ms timed region (budget 20%) |
| log_softmax_f64_n1048576 | pytorch-cuda | log_softmax_f64_n1048576 untimed 94.8 ms is 1553% of the 6.1 ms timed region (budget 20%) |
| layer_norm_f64_n1048576 | pytorch-cuda | layer_norm_f64_n1048576 untimed 100.8 ms is 691% of the 14.6 ms timed region (budget 20%) |
| rms_norm_f64_n1048576 | pytorch-cuda | rms_norm_f64_n1048576 untimed 92.9 ms is 641% of the 14.5 ms timed region (budget 20%) |
| sigmoid_f64_n1048576 | jax-cuda | sigmoid_f64_n1048576 untimed 954.4 ms is 9890% of the 9.7 ms timed region (budget 20%) |
| silu_f64_n1048576 | jax-cuda | silu_f64_n1048576 untimed 886.7 ms is 4567% of the 19.4 ms timed region (budget 20%) |
| softplus_f64_n1048576 | jax-cuda | softplus_f64_n1048576 untimed 843.8 ms is 4654% of the 18.1 ms timed region (budget 20%) |
| gelu_f64_n1048576 | jax-cuda | gelu_f64_n1048576 untimed 1087.6 ms is 1780% of the 61.1 ms timed region (budget 20%) |
| gelu_tanh_f64_n1048576 | jax-cuda | gelu_tanh_f64_n1048576 untimed 842.7 ms is 2111% of the 39.9 ms timed region (budget 20%) |
| softmax_f64_n1048576 | jax-cuda | softmax_f64_n1048576 untimed 1317.3 ms is 3604% of the 36.6 ms timed region (budget 20%) |
| log_softmax_f64_n1048576 | jax-cuda | log_softmax_f64_n1048576 untimed 598.1 ms is 3197% of the 18.7 ms timed region (budget 20%) |
| masked_softmax_f64_n1048576 | jax-cuda | masked_softmax_f64_n1048576 untimed 861.0 ms is 2359% of the 36.5 ms timed region (budget 20%) |
| masked_log_softmax_f64_n1048576 | jax-cuda | masked_log_softmax_f64_n1048576 untimed 386.5 ms is 1795% of the 21.5 ms timed region (budget 20%) |
| layer_norm_f64_n1048576 | jax-cuda | layer_norm_f64_n1048576 untimed 602.3 ms is 1125% of the 53.5 ms timed region (budget 20%) |
