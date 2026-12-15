# gpu/structural: CUDA public API benchmark

Measured cells: **60**. Unsupported cells: **4**, including **0** numerically verified but timing-excluded cells. Unsupported cells do not count as measured coverage.

Logical traffic: this run measured a plain device copy of 67108864 bytes at **1461.6 GB/s** on this device. Every record carries the logical bytes the case must move per operation and the ratio of the case's implied rate to that copy rate, in the sampling table below. Logical bytes are the declared array sizes, not device DRAM traffic: a case whose operands stay in cache moves less DRAM than its arrays suggest, so a ratio above 1 is recorded, not rejected.

Raw run: `data/results/nvidia-gpu/gpu/structural/20261212_082447/`.

Isolated public APIs and explicit unsupported timing contracts. Issue 155.

This run compiled **1 NVRTC modules** in 1 of its arms, because the CUDA artifact cache started cold. The untimed wall of the cases that compiled is **32.4 s** of its 39.0 s of recorded case wall clock, and that wall also holds their fixture read, transfers and verification, so it is not a compile time.

Values are median (IQR) **µs per operation**. Samples time batches of declared operations plus device synchronization; retained output memory is limited to 256 MiB. Batch counts and raw durations are preserved in JSONL.

Cases marked † (**4** of 16) were sampled with a different number of operations per sample on different arms (see Ops/sample in the sampling table). Each value is still per operation, but the arms amortise launch and synchronization over different batch sizes, so a ratio between their columns is approximate and is not presented as a like-for-like comparison.

Setup, input transfers, library/plan initialization, JIT compilation, validation downloads and output destruction are outside timing. Intrinsic output allocation is inside timing; output-reuse rows instead use preallocated destinations across samples. Accumulating destinations are restored from prepared GPU seeds and synchronized before every batch clock, including initialization and calibration. Direct and eager each use one entered session across samples; direct FFT uses cached `FftExecutor`. JAX eager and compiled JIT are separate arms.

All measured output elements are checked against independently generated NumPy/SciPy reference results before and after sampling. Unsupported rows include unavailable APIs and APIs whose internal setup cannot be excluded; these are not performance measurements. Short batches limited by output memory remain identifiable in the sampling table.

Reshape-copy cases add a leading singleton dimension and materialize the full output. Direct Tensor.reshape and EagerSession.reshape copy device data; PyTorch calls public view_copy. Direct/PyTorch initial/final allocation-pointer checks are untimed and reject input aliasing. Eager reshape copies its input before returning a descriptor view; original CUDA placement/shape/dtype are checked and a public inspection copy is made outside timing. JAX reshape has no established matching owned-output guarantee and remains unsupported; reshape-plus-copy composition is not substituted.

Stack selects actual public Tensor.stack/EagerSession.stack with two distinct inputs and axis 0 or 2. Their intrinsic intermediate allocations are part of this public stack operation. PyTorch/JAX use native stack; final outputs are fully verified. Direct Rust initial/final pointer checks reject aliasing either input outside timing; eager original descriptors are checked before any untimed inspection copy.

| Case | tenferro-cuda-direct | pytorch-cuda | jax-cuda |
| --- | ---: | ---: | ---: |
| pad_default_f64_n1048576 † | 28.844 (0.076) | 16.215 (0.133) | 66.296 (5.583) |
| slice_default_f64_n1048576 | 12.746 (0.020) | 6.357 (0.124) | 39.605 (1.139) |
| reverse_default_f64_n1048576 | 10.822 (0.037) | 10.606 (0.080) | 28.964 (1.601) |
| concatenate_default_f64_n1048576 | 36.772 (0.116) (superseded) | 24.374 (0.203) (superseded) | 57.874 (2.272) (superseded) |
| extract_diag_default_f64_n1048576 † | 6.352 (0.013) | 5.321 (0.021) | 29.598 (0.568) |
| embed_diag_default_f64_n1024 | 11.091 (0.034) | 10.438 (0.063) | 29.960 (1.252) |
| tril_default_f64_n1048576 | 15.885 (0.065) | 10.865 (0.030) | 27.012 (1.318) |
| triu_default_f64_n1048576 | 15.817 (0.040) | 11.048 (0.019) | 26.357 (0.725) |
| take_along_axis_broadcast_indices_f64_n1048576 | 36.004 (0.052) (superseded) | 15.641 (0.032) (superseded) | 28.708 (0.951) (superseded) |
| scatter_default_f64_n1048576 † | 52.069 (0.173) | 22.833 (0.070) | 76.438 (4.329) |
| cast_default_f64_n1048576 | 12.706 (0.034) | 9.083 (0.015) | 50.193 (1.869) |
| broadcast_in_dim_f64_n1048576 | 23.233 (0.028) | 7.539 (0.042) | 38.930 (2.315) |
| dynamic_slice_in_bounds_f64_n1048576 † | 9.933 (0.019) | unsupported | 57.251 (1.621) |
| gather_axis0_f64_n1048576 | 29.818 (0.019) (superseded) | 6.759 (0.126) (superseded) | 45.126 (1.238) (superseded) |
| reshape_copy_f64_n1048576 | 14.926 (0.022) | 8.762 (0.046) | unsupported |
| stack_axis0_f64_n1048576 | 75.019 (0.185) (superseded) | 24.025 (0.237) (superseded) | 59.461 (1.637) (superseded) |

## API-inclusive eager results

These values include eager dispatch through the `EagerTensor` API and any AD bookkeeping or output wrapping performed by the call.

| Case | tenferro-cuda-eager |
| --- | ---: |
| pad_default_f64_n1048576 † | 28.863 (0.056) |
| slice_default_f64_n1048576 | unsupported |
| reverse_default_f64_n1048576 | 10.896 (0.047) |
| concatenate_default_f64_n1048576 | 36.951 (0.156) (superseded) |
| extract_diag_default_f64_n1048576 † | 6.695 (0.063) |
| embed_diag_default_f64_n1024 | 11.145 (0.052) |
| tril_default_f64_n1048576 | 15.928 (0.046) |
| triu_default_f64_n1048576 | 15.877 (0.046) |
| take_along_axis_broadcast_indices_f64_n1048576 | 34.829 (0.078) (superseded) |
| scatter_default_f64_n1048576 † | 52.422 (0.148) |
| cast_default_f64_n1048576 | 22.663 (0.021) |
| broadcast_in_dim_f64_n1048576 | unsupported |
| dynamic_slice_in_bounds_f64_n1048576 † | 9.955 (0.021) |
| gather_axis0_f64_n1048576 | 29.888 (0.021) (superseded) |
| reshape_copy_f64_n1048576 | 10.074 (0.060) |
| stack_axis0_f64_n1048576 | 68.763 (0.382) (superseded) |

## Sampling

| Case | Backend | Ops/sample | Samples | Median batch ms | Bytes/op | Copy ratio | Verification error/tolerance |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| broadcast_in_dim_f64_n1048576 | jax-cuda | 32 | 15 | 1.246 | 8396800 | 0.148 | 0 |
| broadcast_in_dim_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.241 | 8396800 | 0.762 | 0 |
| broadcast_in_dim_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.743 | 8396800 | 0.247 | 0 |
| broadcast_in_dim_f64_n1048576 | tenferro-cuda-eager | — | — | — | 8396800 | unavailable | Eager broadcast returns a lazy broadcast view, not the materialized full output required by this case. |
| cast_default_f64_n1048576 | jax-cuda | 64 | 15 | 3.212 | 12582912 | 0.172 | 0 |
| cast_default_f64_n1048576 | pytorch-cuda | 64 | 15 | 0.581 | 12582912 | 0.948 | 0 |
| cast_default_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 0.813 | 12582912 | 0.678 | 0 |
| cast_default_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 1.450 | 12582912 | 0.380 | 0 |
| concatenate_default_f64_n1048576 | jax-cuda | 16 | 15 | 0.926 | 33554432 | 0.397 | 0 |
| concatenate_default_f64_n1048576 | pytorch-cuda | 16 | 15 | 0.390 | 33554432 | 0.942 | 0 |
| concatenate_default_f64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.588 | 33554432 | 0.624 | 0 |
| concatenate_default_f64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.591 | 33554432 | 0.621 | 0 |
| dynamic_slice_in_bounds_f64_n1048576 | jax-cuda | 64 | 15 | 3.664 | 10485776 | 0.125 | 0 |
| dynamic_slice_in_bounds_f64_n1048576 | pytorch-cuda | — | — | — | 10485776 | unavailable | No matched single materializing multidimensional slice API with CUDA-resident start indices and clamping; index construction/composed slicing is not substituted. |
| dynamic_slice_in_bounds_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 1.271 | 10485776 | 0.722 | 0 |
| dynamic_slice_in_bounds_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 1.274 | 10485776 | 0.721 | 0 |
| embed_diag_default_f64_n1024 | jax-cuda | 32 | 15 | 0.959 | 8396800 | 0.192 | 0 |
| embed_diag_default_f64_n1024 | pytorch-cuda | 32 | 15 | 0.334 | 8396800 | 0.550 | 0 |
| embed_diag_default_f64_n1024 | tenferro-cuda-direct | 32 | 15 | 0.355 | 8396800 | 0.518 | 0 |
| embed_diag_default_f64_n1024 | tenferro-cuda-eager | 32 | 15 | 0.357 | 8396800 | 0.515 | 0 |
| extract_diag_default_f64_n1048576 | jax-cuda | 64 | 15 | 1.894 | 8396800 | 0.194 | 0 |
| extract_diag_default_f64_n1048576 | pytorch-cuda | 512 | 15 | 2.725 | 8396800 | 1.080 | 0 |
| extract_diag_default_f64_n1048576 | tenferro-cuda-direct | 512 | 15 | 3.252 | 8396800 | 0.904 | 0 |
| extract_diag_default_f64_n1048576 | tenferro-cuda-eager | 512 | 15 | 3.428 | 8396800 | 0.858 | 0 |
| gather_axis0_f64_n1048576 | jax-cuda | 64 | 15 | 2.888 | 12587008 | 0.191 | 0 |
| gather_axis0_f64_n1048576 | pytorch-cuda | 64 | 15 | 0.433 | 12587008 | 1.274 | 0 |
| gather_axis0_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 1.908 | 12587008 | 0.289 | 0 |
| gather_axis0_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 1.913 | 12587008 | 0.288 | 0 |
| pad_default_f64_n1048576 | jax-cuda | 2 | 15 | 0.133 | 16908288 | 0.174 | 0 |
| pad_default_f64_n1048576 | pytorch-cuda | 8 | 15 | 0.130 | 16908288 | 0.713 | 0 |
| pad_default_f64_n1048576 | tenferro-cuda-direct | 31 | 15 | 0.894 | 16908288 | 0.401 | 0 |
| pad_default_f64_n1048576 | tenferro-cuda-eager | 31 | 15 | 0.895 | 16908288 | 0.401 | 0 |
| reshape_copy_f64_n1048576 | jax-cuda | — | — | — | 16777216 | unavailable | No established single-call JAX reshape API that guarantees owned output materialization; native reshape may alias input. Reshape plus copy is a different composed contract. |
| reshape_copy_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.280 | 16777216 | 1.310 | 0 |
| reshape_copy_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.478 | 16777216 | 0.769 | 0 |
| reshape_copy_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.322 | 16777216 | 1.140 | 0 |
| reverse_default_f64_n1048576 | jax-cuda | 32 | 15 | 0.927 | 16777216 | 0.396 | 0 |
| reverse_default_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.339 | 16777216 | 1.082 | 0 |
| reverse_default_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.346 | 16777216 | 1.061 | 0 |
| reverse_default_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.349 | 16777216 | 1.053 | 0 |
| scatter_default_f64_n1048576 | jax-cuda | 8 | 15 | 0.612 | 25165824 | 0.225 | 0 |
| scatter_default_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.731 | 25165824 | 0.754 | 0 |
| scatter_default_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 1.666 | 25165824 | 0.331 | 0 |
| scatter_default_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 1.678 | 25165824 | 0.328 | 0 |
| slice_default_f64_n1048576 | jax-cuda | 64 | 15 | 2.535 | 12582912 | 0.217 | 0 |
| slice_default_f64_n1048576 | pytorch-cuda | 64 | 15 | 0.407 | 12582912 | 1.354 | 0 |
| slice_default_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 0.816 | 12582912 | 0.675 | 0 |
| slice_default_f64_n1048576 | tenferro-cuda-eager | — | — | — | 12582912 | unavailable | EagerSession::slice returns a lazy metadata view; it is not equivalent to the materializing direct slice / torch.slice_copy / JAX slice contract. No copy is added inside its timer. |
| stack_axis0_f64_n1048576 | jax-cuda | 16 | 15 | 0.951 | 33554432 | 0.386 | 0 |
| stack_axis0_f64_n1048576 | pytorch-cuda | 16 | 15 | 0.384 | 33554432 | 0.956 | 0 |
| stack_axis0_f64_n1048576 | tenferro-cuda-direct | 16 | 15 | 1.200 | 33554432 | 0.306 | 0 |
| stack_axis0_f64_n1048576 | tenferro-cuda-eager | 16 | 15 | 1.100 | 33554432 | 0.334 | 0 |
| take_along_axis_broadcast_indices_f64_n1048576 | jax-cuda | 64 | 15 | 1.837 | 12587008 | 0.300 | 0 |
| take_along_axis_broadcast_indices_f64_n1048576 | pytorch-cuda | 64 | 15 | 1.001 | 12587008 | 0.551 | 0 |
| take_along_axis_broadcast_indices_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 2.304 | 12587008 | 0.239 | 0 |
| take_along_axis_broadcast_indices_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 2.229 | 12587008 | 0.247 | 0 |
| tril_default_f64_n1048576 | jax-cuda | 32 | 15 | 0.864 | 16777216 | 0.425 | 0 |
| tril_default_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.348 | 16777216 | 1.056 | 0 |
| tril_default_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.508 | 16777216 | 0.723 | 0 |
| tril_default_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.510 | 16777216 | 0.721 | 0 |
| triu_default_f64_n1048576 | jax-cuda | 32 | 15 | 0.843 | 16777216 | 0.436 | 0 |
| triu_default_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.354 | 16777216 | 1.039 | 0 |
| triu_default_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.506 | 16777216 | 0.726 | 0 |
| triu_default_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.508 | 16777216 | 0.723 | 0 |


## Superseded rows

The following legacy axis-specific rows are preserved with their original recorded values for historical traceability, marked `superseded` (`benchmarks/superseded-rows.yaml`). Do not read ratios across backends from these rows; use the `contiguous_axis` and `strided_axis` replacement rows instead.

- `concatenate_default_f64_n1048576` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `concatenate_contiguous_axis_f64_n1048576`, `concatenate_strided_axis_f64_n1048576`.
- `gather_axis0_f64_n1048576` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `gather_contiguous_axis_f64_n1048576`, `gather_strided_axis_f64_n1048576`.
- `stack_axis0_f64_n1048576` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `stack_contiguous_axis_f64_n1048576`, `stack_strided_axis_f64_n1048576`.
- `take_along_axis_broadcast_indices_f64_n1048576` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576`, `take_along_axis_broadcast_indices_strided_axis_f64_n1048576`.

## Run metadata

```yaml
schema_version: 1
target_profile: nvidia-gpu
suite_id: gpu/structural
suite_file: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/data/results/nvidia-gpu/gpu/routine_selection/20261212_082447/gpu_structural.yaml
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
  - 0.091652
  - 0.092691
  - 0.092482
  - 0.091951
  - 0.092162
  - 0.091671
  - 0.091052
  - 0.091811
  - 0.092062
  - 0.090791
  - 0.090802
  - 0.091831
  - 0.091632
  - 0.092151
  - 0.091881
  median_ms: 0.091831
  bytes_per_second: 1461573194237.2402
  torch_version: 2.11.0+cu128
  cuda_version: '12.8'
  timestamp: '2026-12-12T08:34:55.666321+00:00'
gpu_assignment:
  role: benchmark
  physical_device_index: 0
  device_uuid: GPU-6cfa2eb8-9f83-18aa-19dd-6183af19eaf7
  cuda_visible_devices: GPU-6cfa2eb8-9f83-18aa-19dd-6183af19eaf7
  process_device_ordinal: 0
  verification_only: false
collection:
  command: BENCHMARK_TARGET_PROFILE=nvidia-gpu GPU_BENCH_DEVICE=0 BENCH_RUNS=15 BENCH_WARMUPS=3
    ./scripts/run_gpu_public_api.sh structural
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
    data/results/nvidia-gpu/gpu/structural/20261212_082447/fixtures/manifest.json: a320918ec2ed38973c5dcd570dd59f21d7fabb60d8cfb2d95483f723ae9fa443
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
        finished_at: '2026-12-12T08:35:40Z'
      pytorch-cuda:
        arm: pytorch-cuda
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-12T08:35:36Z'
      tenferro-cuda-direct:
        arm: tenferro-cuda-direct
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-12T08:35:31Z'
      tenferro-cuda-eager:
        arm: tenferro-cuda-eager
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-12T08:35:32Z'
  compile:
    case_wall_seconds: 38.964
    compiling_processes: 1
    modules_compiled: 1
    compile_time_ms: null
    compile_time_scope: 'not measured: no compile interval was recorded; `compile_modules`
      counts the NVRTC modules and the untimed wall is the case wall'
    untimed_wall_seconds: 32.415
```

## Untimed work over the recorded budget

Each row records the wall clock it spent outside its timed region. These cases spent more than the recorded budget ratio (0.2) there. The threshold has no measured basis, so this is a recorded warning: it does not change a cell, its acceptance or the exit status of the run.

| Case | Backend | Warning |
| --- | --- | --- |
| pad_default_f64_n1048576 | tenferro-cuda-direct | pad_default_f64_n1048576 untimed 120.8 ms is 900% of the 13.4 ms timed region (budget 20%) |
| slice_default_f64_n1048576 | tenferro-cuda-direct | slice_default_f64_n1048576 untimed 25.8 ms is 211% of the 12.2 ms timed region (budget 20%) |
| reverse_default_f64_n1048576 | tenferro-cuda-direct | reverse_default_f64_n1048576 untimed 61.4 ms is 1181% of the 5.2 ms timed region (budget 20%) |
| concatenate_default_f64_n1048576 | tenferro-cuda-direct | concatenate_default_f64_n1048576 untimed 129.0 ms is 1461% of the 8.8 ms timed region (budget 20%) |
| extract_diag_default_f64_n1048576 | tenferro-cuda-direct | extract_diag_default_f64_n1048576 untimed 13.6 ms is 28% of the 48.8 ms timed region (budget 20%) |
| embed_diag_default_f64_n1024 | tenferro-cuda-direct | embed_diag_default_f64_n1024 untimed 52.3 ms is 982% of the 5.3 ms timed region (budget 20%) |
| tril_default_f64_n1048576 | tenferro-cuda-direct | tril_default_f64_n1048576 untimed 60.6 ms is 795% of the 7.6 ms timed region (budget 20%) |
| triu_default_f64_n1048576 | tenferro-cuda-direct | triu_default_f64_n1048576 untimed 57.7 ms is 760% of the 7.6 ms timed region (budget 20%) |
| take_along_axis_broadcast_indices_f64_n1048576 | tenferro-cuda-direct | take_along_axis_broadcast_indices_f64_n1048576 untimed 32415.4 ms is 93729% of the 34.6 ms timed region (budget 20%) |
| scatter_default_f64_n1048576 | tenferro-cuda-direct | scatter_default_f64_n1048576 untimed 40.3 ms is 161% of the 25.0 ms timed region (budget 20%) |
| cast_default_f64_n1048576 | tenferro-cuda-direct | cast_default_f64_n1048576 untimed 22.5 ms is 184% of the 12.2 ms timed region (budget 20%) |
| broadcast_in_dim_f64_n1048576 | tenferro-cuda-direct | broadcast_in_dim_f64_n1048576 untimed 22.9 ms is 205% of the 11.2 ms timed region (budget 20%) |
| dynamic_slice_in_bounds_f64_n1048576 | tenferro-cuda-direct | dynamic_slice_in_bounds_f64_n1048576 untimed 12.3 ms is 65% of the 19.1 ms timed region (budget 20%) |
| gather_axis0_f64_n1048576 | tenferro-cuda-direct | gather_axis0_f64_n1048576 untimed 16.4 ms is 57% of the 28.6 ms timed region (budget 20%) |
| reshape_copy_f64_n1048576 | tenferro-cuda-direct | reshape_copy_f64_n1048576 untimed 22.9 ms is 319% of the 7.2 ms timed region (budget 20%) |
| stack_axis0_f64_n1048576 | tenferro-cuda-direct | stack_axis0_f64_n1048576 untimed 49.4 ms is 274% of the 18.0 ms timed region (budget 20%) |
| pad_default_f64_n1048576 | tenferro-cuda-eager | pad_default_f64_n1048576 untimed 125.0 ms is 931% of the 13.4 ms timed region (budget 20%) |
| reverse_default_f64_n1048576 | tenferro-cuda-eager | reverse_default_f64_n1048576 untimed 62.9 ms is 1204% of the 5.2 ms timed region (budget 20%) |
| concatenate_default_f64_n1048576 | tenferro-cuda-eager | concatenate_default_f64_n1048576 untimed 127.4 ms is 1435% of the 8.9 ms timed region (budget 20%) |
| extract_diag_default_f64_n1048576 | tenferro-cuda-eager | extract_diag_default_f64_n1048576 untimed 14.8 ms is 29% of the 51.6 ms timed region (budget 20%) |
| embed_diag_default_f64_n1024 | tenferro-cuda-eager | embed_diag_default_f64_n1024 untimed 50.8 ms is 949% of the 5.4 ms timed region (budget 20%) |
| tril_default_f64_n1048576 | tenferro-cuda-eager | tril_default_f64_n1048576 untimed 58.5 ms is 766% of the 7.6 ms timed region (budget 20%) |
| triu_default_f64_n1048576 | tenferro-cuda-eager | triu_default_f64_n1048576 untimed 55.7 ms is 730% of the 7.6 ms timed region (budget 20%) |
| take_along_axis_broadcast_indices_f64_n1048576 | tenferro-cuda-eager | take_along_axis_broadcast_indices_f64_n1048576 untimed 28.3 ms is 85% of the 33.4 ms timed region (budget 20%) |
| scatter_default_f64_n1048576 | tenferro-cuda-eager | scatter_default_f64_n1048576 untimed 61.1 ms is 243% of the 25.2 ms timed region (budget 20%) |
| cast_default_f64_n1048576 | tenferro-cuda-eager | cast_default_f64_n1048576 untimed 44.5 ms is 186% of the 23.9 ms timed region (budget 20%) |
| dynamic_slice_in_bounds_f64_n1048576 | tenferro-cuda-eager | dynamic_slice_in_bounds_f64_n1048576 untimed 17.6 ms is 92% of the 19.1 ms timed region (budget 20%) |
| gather_axis0_f64_n1048576 | tenferro-cuda-eager | gather_axis0_f64_n1048576 untimed 23.1 ms is 80% of the 28.7 ms timed region (budget 20%) |
| reshape_copy_f64_n1048576 | tenferro-cuda-eager | reshape_copy_f64_n1048576 untimed 53.5 ms is 1105% of the 4.8 ms timed region (budget 20%) |
| stack_axis0_f64_n1048576 | tenferro-cuda-eager | stack_axis0_f64_n1048576 untimed 116.8 ms is 708% of the 16.5 ms timed region (budget 20%) |
| pad_default_f64_n1048576 | pytorch-cuda | pad_default_f64_n1048576 untimed 210.5 ms is 10712% of the 2.0 ms timed region (budget 20%) |
| slice_default_f64_n1048576 | pytorch-cuda | slice_default_f64_n1048576 untimed 53.2 ms is 870% of the 6.1 ms timed region (budget 20%) |
| reverse_default_f64_n1048576 | pytorch-cuda | reverse_default_f64_n1048576 untimed 115.6 ms is 2274% of the 5.1 ms timed region (budget 20%) |
| concatenate_default_f64_n1048576 | pytorch-cuda | concatenate_default_f64_n1048576 untimed 236.5 ms is 4040% of the 5.9 ms timed region (budget 20%) |
| extract_diag_default_f64_n1048576 | pytorch-cuda | extract_diag_default_f64_n1048576 untimed 20.6 ms is 50% of the 40.9 ms timed region (budget 20%) |
| embed_diag_default_f64_n1024 | pytorch-cuda | embed_diag_default_f64_n1024 untimed 96.4 ms is 1917% of the 5.0 ms timed region (budget 20%) |
| tril_default_f64_n1048576 | pytorch-cuda | tril_default_f64_n1048576 untimed 105.7 ms is 2027% of the 5.2 ms timed region (budget 20%) |
| triu_default_f64_n1048576 | pytorch-cuda | triu_default_f64_n1048576 untimed 112.3 ms is 2116% of the 5.3 ms timed region (budget 20%) |
| take_along_axis_broadcast_indices_f64_n1048576 | pytorch-cuda | take_along_axis_broadcast_indices_f64_n1048576 untimed 73.5 ms is 489% of the 15.0 ms timed region (budget 20%) |
| scatter_default_f64_n1048576 | pytorch-cuda | scatter_default_f64_n1048576 untimed 53.6 ms is 489% of the 11.0 ms timed region (budget 20%) |
| cast_default_f64_n1048576 | pytorch-cuda | cast_default_f64_n1048576 untimed 32.7 ms is 376% of the 8.7 ms timed region (budget 20%) |
| broadcast_in_dim_f64_n1048576 | pytorch-cuda | broadcast_in_dim_f64_n1048576 untimed 103.0 ms is 2846% of the 3.6 ms timed region (budget 20%) |
| gather_axis0_f64_n1048576 | pytorch-cuda | gather_axis0_f64_n1048576 untimed 50.6 ms is 782% of the 6.5 ms timed region (budget 20%) |
| reshape_copy_f64_n1048576 | pytorch-cuda | reshape_copy_f64_n1048576 untimed 106.4 ms is 2531% of the 4.2 ms timed region (budget 20%) |
| stack_axis0_f64_n1048576 | pytorch-cuda | stack_axis0_f64_n1048576 untimed 277.0 ms is 4794% of the 5.8 ms timed region (budget 20%) |
| pad_default_f64_n1048576 | jax-cuda | pad_default_f64_n1048576 untimed 362.6 ms is 18063% of the 2.0 ms timed region (budget 20%) |
| slice_default_f64_n1048576 | jax-cuda | slice_default_f64_n1048576 untimed 98.6 ms is 257% of the 38.3 ms timed region (budget 20%) |
| reverse_default_f64_n1048576 | jax-cuda | reverse_default_f64_n1048576 untimed 152.5 ms is 1071% of the 14.2 ms timed region (budget 20%) |
| concatenate_default_f64_n1048576 | jax-cuda | concatenate_default_f64_n1048576 untimed 260.6 ms is 1875% of the 13.9 ms timed region (budget 20%) |
| extract_diag_default_f64_n1048576 | jax-cuda | extract_diag_default_f64_n1048576 untimed 61.9 ms is 218% of the 28.4 ms timed region (budget 20%) |
| embed_diag_default_f64_n1024 | jax-cuda | embed_diag_default_f64_n1024 untimed 151.6 ms is 1055% of the 14.4 ms timed region (budget 20%) |
| tril_default_f64_n1048576 | jax-cuda | tril_default_f64_n1048576 untimed 146.4 ms is 1142% of the 12.8 ms timed region (budget 20%) |
| triu_default_f64_n1048576 | jax-cuda | triu_default_f64_n1048576 untimed 158.0 ms is 1256% of the 12.6 ms timed region (budget 20%) |
| take_along_axis_broadcast_indices_f64_n1048576 | jax-cuda | take_along_axis_broadcast_indices_f64_n1048576 untimed 110.6 ms is 399% of the 27.7 ms timed region (budget 20%) |
| scatter_default_f64_n1048576 | jax-cuda | scatter_default_f64_n1048576 untimed 107.0 ms is 1156% of the 9.3 ms timed region (budget 20%) |
| cast_default_f64_n1048576 | jax-cuda | cast_default_f64_n1048576 untimed 81.3 ms is 168% of the 48.5 ms timed region (budget 20%) |
| broadcast_in_dim_f64_n1048576 | jax-cuda | broadcast_in_dim_f64_n1048576 untimed 151.3 ms is 807% of the 18.8 ms timed region (budget 20%) |
| dynamic_slice_in_bounds_f64_n1048576 | jax-cuda | dynamic_slice_in_bounds_f64_n1048576 untimed 113.8 ms is 207% of the 55.0 ms timed region (budget 20%) |
| gather_axis0_f64_n1048576 | jax-cuda | gather_axis0_f64_n1048576 untimed 98.2 ms is 227% of the 43.2 ms timed region (budget 20%) |
| stack_axis0_f64_n1048576 | jax-cuda | stack_axis0_f64_n1048576 untimed 298.8 ms is 2097% of the 14.2 ms timed region (budget 20%) |
