# gpu/nn: CUDA public API benchmark

Measured cells: **79**. Unsupported cells: **6**, including **0** numerically verified but timing-excluded cells. Historical cells: **24** (status `superseded`, excluded from the current counts above and listed under Superseded rows). Unsupported and historical cells do not count as measured coverage.

Logical traffic: this run measured a plain device copy of 67108864 bytes at **1426.9 GB/s** on this device. Every record carries the logical bytes the case must move per operation and the ratio of the case's implied rate to that copy rate, in the sampling table below. Logical bytes are the declared array sizes, not device DRAM traffic: a case whose operands stay in cache moves less DRAM than its arrays suggest, so a ratio above 1 is recorded, not rejected.

Raw run: `data/results/nvidia-gpu/gpu/nn/20270102_082518/`.

Isolated public APIs and explicit unsupported timing contracts. Issue 155.

This run compiled **5 NVRTC modules** in 1 of its arms, because the CUDA artifact cache started cold. The untimed wall of the cases that compiled is **0.8 s** of its 23.4 s of recorded case wall clock, and that wall also holds their fixture read, transfers and verification, so it is not a compile time.

Values are median (IQR) **µs per operation**. Samples time batches of declared operations plus device synchronization; retained output memory is limited to 256 MiB. Batch counts and raw durations are preserved in JSONL.

Cases marked † (**14** of 17) were sampled with a different number of operations per sample on different arms (see Ops/sample in the sampling table). Each value is still per operation, but the arms amortise launch and synchronization over different batch sizes, so a ratio between their columns is approximate and is not presented as a like-for-like comparison.

Setup, input transfers, library/plan initialization, JIT compilation, validation downloads and output destruction are outside timing. Intrinsic output allocation is inside timing; output-reuse rows instead use preallocated destinations across samples. Accumulating destinations are restored from prepared GPU seeds and synchronized before every batch clock, including initialization and calibration. Direct and eager each use one entered session across samples; direct FFT uses cached `FftExecutor`. JAX eager and compiled JIT are separate arms.

All measured output elements are checked against independently generated NumPy/SciPy reference results before and after sampling. Unsupported rows include unavailable APIs and APIs whose internal setup cannot be excluded; these are not performance measurements. Short batches limited by output memory remain identifiable in the sampling table.

The `tenferro-cuda-trace` arm traces, compiles, and prepares each operation graph once outside timing and times repeated steady-state execution on the caller-held CUDA engine; per-op CUDA kernel launch counts (`launches/op`) are measured on an untimed steady-state pass.

Axis-specific cases declare a `layout_class` (`contiguous_axis` or `strided_axis`) in both the case id and the Layout class column (`tenferro-benchmark#626`). Backends are paired by physical memory access pattern in their native layout (column-major `tenferro-*` vs row-major `pytorch-*`/`jax-*`), and both classes are reported as separate rows.

| Case | Layout class | tenferro-cuda-direct | tenferro-cuda-direct launches/op | tenferro-cuda-trace | tenferro-cuda-trace launches/op | pytorch-cuda | jax-cuda |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sigmoid_f64_n1048576 † | — | 16.859 (0.043) | 1 | 31.011 (0.352) | 1 | 11.159 (0.207) | 47.712 (2.278) |
| silu_f64_n1048576 | — | 17.046 (0.027) | 1 | 32.924 (1.528) | 1 | 11.495 (0.103) | 46.882 (1.390) |
| softplus_f64_n1048576 | — | 28.263 (0.056) | 1 | 42.490 (0.210) | 1 | 26.016 (0.038) | 45.464 (2.299) |
| gelu_f64_n1048576 † | — | 20.929 (0.047) | 1 | 35.170 (0.199) | 1 | 15.230 (0.049) | 689.102 (16.828) |
| gelu_tanh_f64_n1048576 † | — | 15.728 (0.127) | 1 | 29.810 (0.187) | 1 | 12.805 (0.809) | 915.106 (38.268) |
| softmax_f64_n1048576 † | — | 90.839 (0.071) (superseded) | — | — | — | 16.503 (0.034) (superseded) | 308.466 (8.197) (superseded) |
| softmax_contiguous_axis_f64_n1048576 † | contiguous_axis | 88.981 (0.176) | 9 | 109.514 (0.626) | 9 | 16.837 (0.187) | 451.655 (8.904) |
| softmax_strided_axis_f64_n1048576 † | strided_axis | 87.469 (0.379) | 9 | 109.592 (0.664) | 9 | 1454.236 (14.730) | 650.532 (78.588) |
| log_softmax_f64_n1048576 | — | 92.765 (0.097) (superseded) | — | — | — | 12.878 (0.025) (superseded) | 38.714 (1.147) (superseded) |
| log_softmax_contiguous_axis_f64_n1048576 † | contiguous_axis | 90.802 (0.213) | 10 | 110.409 (0.210) | 10 | 12.963 (0.032) | 52.983 (0.759) |
| log_softmax_strided_axis_f64_n1048576 † | strided_axis | 95.092 (5.066) | 10 | 112.023 (0.633) | 10 | 932.082 (7.372) | 44.714 (1.040) |
| masked_softmax_f64_n1048576 † | — | 116.282 (0.123) (superseded) | — | — | — | unsupported (superseded) | 530.866 (11.516) (superseded) |
| masked_softmax_contiguous_axis_f64_n1048576 † | contiguous_axis | 143.859 (0.283) | 11 | 165.291 (0.692) | 11 | unsupported | 782.296 (39.126) |
| masked_softmax_strided_axis_f64_n1048576 † | strided_axis | 141.148 (0.194) | 11 | 161.799 (0.625) | 11 | unsupported | 903.933 (16.251) |
| masked_log_softmax_f64_n1048576 | — | 114.346 (0.149) (superseded) | — | — | — | unsupported (superseded) | 39.287 (1.342) (superseded) |
| masked_log_softmax_contiguous_axis_f64_n1048576 † | contiguous_axis | 141.483 (0.280) | 12 | 161.807 (0.618) | 12 | unsupported | 78.082 (2.167) |
| masked_log_softmax_strided_axis_f64_n1048576 † | strided_axis | 138.519 (0.178) | 12 | 159.252 (0.470) | 12 | unsupported | 86.429 (6.595) |
| layer_norm_f64_n1048576 | — | 87.836 (0.101) (superseded) | — | — | — | 30.616 (0.047) (superseded) | 103.348 (4.837) (superseded) |
| layer_norm_contiguous_axis_f64_n1048576 † | contiguous_axis | 82.660 (1.101) | 10 | 128.753 (1.277) | 12 | 33.383 (2.575) | 149.091 (2.948) |
| layer_norm_strided_axis_f64_n1048576 † | strided_axis | 89.149 (0.788) | 10 | 131.300 (1.096) | 12 | 48.530 (0.063) | 177.033 (7.707) |
| rms_norm_f64_n1048576 | — | 48.772 (0.076) (superseded) | — | — | — | 30.500 (0.063) (superseded) | unsupported (superseded) |
| rms_norm_contiguous_axis_f64_n1048576 | contiguous_axis | 50.994 (0.499) | 6 | 85.591 (0.456) | 7 | 30.839 (0.062) | unsupported |
| rms_norm_strided_axis_f64_n1048576 † | strided_axis | 53.101 (0.484) | 6 | 124.136 (36.772) | 7 | 48.402 (0.150) | unsupported |

## API-inclusive eager results

These values include eager dispatch through the `EagerTensor` API and any AD bookkeeping or output wrapping performed by the call.

| Case | Layout class | tenferro-cuda-eager | tenferro-cuda-eager launches/op |
| --- | --- | ---: | ---: |
| sigmoid_f64_n1048576 † | — | 17.113 (0.052) | 1 |
| silu_f64_n1048576 | — | 16.969 (0.031) | 1 |
| softplus_f64_n1048576 | — | 28.128 (0.027) | 1 |
| gelu_f64_n1048576 † | — | 21.245 (0.563) | 1 |
| gelu_tanh_f64_n1048576 † | — | 15.523 (0.063) | 1 |
| softmax_f64_n1048576 † | — | 90.999 (0.090) (superseded) | — |
| softmax_contiguous_axis_f64_n1048576 † | contiguous_axis | 88.668 (4.088) | 9 |
| softmax_strided_axis_f64_n1048576 † | strided_axis | 86.523 (0.246) | 9 |
| log_softmax_f64_n1048576 | — | 92.682 (0.106) (superseded) | — |
| log_softmax_contiguous_axis_f64_n1048576 † | contiguous_axis | 91.126 (1.545) | 10 |
| log_softmax_strided_axis_f64_n1048576 † | strided_axis | 88.397 (0.207) | 10 |
| masked_softmax_f64_n1048576 † | — | 116.732 (0.137) (superseded) | — |
| masked_softmax_contiguous_axis_f64_n1048576 † | contiguous_axis | 143.150 (0.430) | 11 |
| masked_softmax_strided_axis_f64_n1048576 † | strided_axis | 140.550 (0.226) | 11 |
| masked_log_softmax_f64_n1048576 | — | 114.632 (0.096) (superseded) | — |
| masked_log_softmax_contiguous_axis_f64_n1048576 † | contiguous_axis | 140.514 (0.437) | 12 |
| masked_log_softmax_strided_axis_f64_n1048576 † | strided_axis | 137.972 (0.597) | 12 |
| layer_norm_f64_n1048576 | — | 87.597 (0.173) (superseded) | — |
| layer_norm_contiguous_axis_f64_n1048576 † | contiguous_axis | 166.991 (2.106) | 10 |
| layer_norm_strided_axis_f64_n1048576 † | strided_axis | 120.897 (2.695) | 10 |
| rms_norm_f64_n1048576 | — | 48.623 (0.117) (superseded) | — |
| rms_norm_contiguous_axis_f64_n1048576 | contiguous_axis | 69.846 (1.514) | 6 |
| rms_norm_strided_axis_f64_n1048576 † | strided_axis | 74.450 (0.790) | 6 |

## Trace launch counts

Per-operation CUDA kernel launches (`CudaRuntime::stats().retirement.launches`) and prepared trace plan counters recorded on a steady-state untimed pass.

| Case | Backend | Launches/op | Planned commands | Submissions/op | Planned regions (ops) | Fused/op | Fallback/op |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sigmoid_f64_n1048576 | tenferro-cuda-trace | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| silu_f64_n1048576 | tenferro-cuda-trace | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| softplus_f64_n1048576 | tenferro-cuda-trace | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| gelu_f64_n1048576 | tenferro-cuda-trace | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| gelu_tanh_f64_n1048576 | tenferro-cuda-trace | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 9 | 1 | 1 | 0 (0) | 0 | 0 |
| softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | 9 | 1 | 1 | 0 (0) | 0 | 0 |
| log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 10 | 1 | 1 | 0 (0) | 0 | 0 |
| log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | 10 | 1 | 1 | 0 (0) | 0 | 0 |
| masked_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 11 | 1 | 1 | 0 (0) | 0 | 0 |
| masked_softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | 11 | 1 | 1 | 0 (0) | 0 | 0 |
| masked_log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 12 | 1 | 1 | 0 (0) | 0 | 0 |
| masked_log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | 12 | 1 | 1 | 0 (0) | 0 | 0 |
| layer_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 12 | 1 | 1 | 0 (0) | 0 | 0 |
| layer_norm_strided_axis_f64_n1048576 | tenferro-cuda-trace | 12 | 1 | 1 | 0 (0) | 0 | 0 |
| rms_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 7 | 1 | 1 | 0 (0) | 0 | 0 |
| rms_norm_strided_axis_f64_n1048576 | tenferro-cuda-trace | 7 | 1 | 1 | 0 (0) | 0 | 0 |

## Sampling

| Case | Backend | Ops/sample | Samples | Median batch ms | Bytes/op | Copy ratio | Verification error/tolerance |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| gelu_f64_n1048576 | jax-cuda | 4 | 15 | 2.756 | 16777216 | 0.017 | 4.81e-08 |
| gelu_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.487 | 16777216 | 0.772 | 4.899e-08 |
| gelu_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.670 | 16777216 | 0.562 | 4.899e-08 |
| gelu_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.680 | 16777216 | 0.553 | 4.899e-08 |
| gelu_f64_n1048576 | tenferro-cuda-trace | 32 | 15 | 1.125 | 16777216 | 0.334 | 4.899e-08 |
| gelu_tanh_f64_n1048576 | jax-cuda | 4 | 15 | 3.660 | 16777216 | 0.013 | 4.349e-08 |
| gelu_tanh_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.410 | 16777216 | 0.918 | 4.349e-08 |
| gelu_tanh_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.503 | 16777216 | 0.748 | 4.349e-08 |
| gelu_tanh_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.497 | 16777216 | 0.757 | 4.349e-08 |
| gelu_tanh_f64_n1048576 | tenferro-cuda-trace | 32 | 15 | 0.954 | 16777216 | 0.394 | 4.349e-08 |
| layer_norm_contiguous_axis_f64_n1048576 | jax-cuda | 16 | 15 | 2.385 | 16777216 | 0.079 | 3.398e-07 |
| layer_norm_contiguous_axis_f64_n1048576 | pytorch-cuda | 32 | 15 | 1.068 | 16777216 | 0.352 | 3.138e-07 |
| layer_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 2.645 | 16777216 | 0.142 | 2.598e-07 |
| layer_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 16 | 15 | 2.672 | 16777216 | 0.070 | 2.598e-07 |
| layer_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 16 | 15 | 2.060 | 16777216 | 0.091 | 2.598e-07 |
| layer_norm_strided_axis_f64_n1048576 | jax-cuda | 16 | 15 | 2.833 | 16777216 | 0.066 | 9.901e-07 |
| layer_norm_strided_axis_f64_n1048576 | pytorch-cuda | 32 | 15 | 1.553 | 16777216 | 0.242 | 9.901e-07 |
| layer_norm_strided_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 2.853 | 16777216 | 0.132 | 9.901e-07 |
| layer_norm_strided_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 3.869 | 16777216 | 0.097 | 9.901e-07 |
| layer_norm_strided_axis_f64_n1048576 | tenferro-cuda-trace | 16 | 15 | 2.101 | 16777216 | 0.090 | 9.901e-07 |
| log_softmax_contiguous_axis_f64_n1048576 | jax-cuda | 32 | 15 | 1.695 | 16777216 | 0.222 | 2.377e-07 |
| log_softmax_contiguous_axis_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.415 | 16777216 | 0.907 | 2.377e-07 |
| log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 2.906 | 16777216 | 0.129 | 2.376e-07 |
| log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 16 | 15 | 1.458 | 16777216 | 0.129 | 2.376e-07 |
| log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 32 | 15 | 3.533 | 16777216 | 0.106 | 2.376e-07 |
| log_softmax_strided_axis_f64_n1048576 | jax-cuda | 32 | 15 | 1.431 | 16777216 | 0.263 | 2.377e-07 |
| log_softmax_strided_axis_f64_n1048576 | pytorch-cuda | 4 | 15 | 3.728 | 16777216 | 0.013 | 0 |
| log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 3.043 | 16777216 | 0.124 | 2.377e-07 |
| log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-eager | 16 | 15 | 1.414 | 16777216 | 0.133 | 2.377e-07 |
| log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | 32 | 15 | 3.585 | 16777216 | 0.105 | 2.377e-07 |
| masked_log_softmax_contiguous_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.499 | 17825792 | 0.160 | 2.489e-07 |
| masked_log_softmax_contiguous_axis_f64_n1048576 | pytorch-cuda | — | — | — | 17825792 | unavailable | No equivalent stable single PyTorch public masked-softmax operation; masked_fill plus softmax would change the operation contract. |
| masked_log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 16 | 15 | 2.264 | 17825792 | 0.088 | 2.489e-07 |
| masked_log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 16 | 15 | 2.248 | 17825792 | 0.089 | 2.489e-07 |
| masked_log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 16 | 15 | 2.589 | 17825792 | 0.077 | 2.489e-07 |
| masked_log_softmax_strided_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.766 | 17825792 | 0.145 | 2.49e-07 |
| masked_log_softmax_strided_axis_f64_n1048576 | pytorch-cuda | — | — | — | 17825792 | unavailable | No equivalent stable single PyTorch public masked-softmax operation; masked_fill plus softmax would change the operation contract. |
| masked_log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-direct | 16 | 15 | 2.216 | 17825792 | 0.090 | 4.959e-07 |
| masked_log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-eager | 16 | 15 | 2.208 | 17825792 | 0.091 | 4.959e-07 |
| masked_log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | 16 | 15 | 2.548 | 17825792 | 0.078 | 4.959e-07 |
| masked_softmax_contiguous_axis_f64_n1048576 | jax-cuda | 4 | 15 | 3.129 | 17825792 | 0.016 | 8.658e-10 |
| masked_softmax_contiguous_axis_f64_n1048576 | pytorch-cuda | — | — | — | 17825792 | unavailable | No equivalent stable single PyTorch public masked-softmax operation; masked_fill plus softmax would change the operation contract. |
| masked_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 16 | 15 | 2.302 | 17825792 | 0.087 | 8.659e-10 |
| masked_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 16 | 15 | 2.290 | 17825792 | 0.087 | 8.659e-10 |
| masked_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 16 | 15 | 2.645 | 17825792 | 0.076 | 8.659e-10 |
| masked_softmax_strided_axis_f64_n1048576 | jax-cuda | 4 | 15 | 3.616 | 17825792 | 0.014 | 3.895e-09 |
| masked_softmax_strided_axis_f64_n1048576 | pytorch-cuda | — | — | — | 17825792 | unavailable | No equivalent stable single PyTorch public masked-softmax operation; masked_fill plus softmax would change the operation contract. |
| masked_softmax_strided_axis_f64_n1048576 | tenferro-cuda-direct | 16 | 15 | 2.258 | 17825792 | 0.089 | 4.328e-09 |
| masked_softmax_strided_axis_f64_n1048576 | tenferro-cuda-eager | 16 | 15 | 2.249 | 17825792 | 0.089 | 4.328e-09 |
| masked_softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | 16 | 15 | 2.589 | 17825792 | 0.077 | 4.328e-09 |
| rms_norm_contiguous_axis_f64_n1048576 | jax-cuda | — | — | — | 16777216 | unavailable | No equivalent single public JAX RMS-normalization operation; a composition is not timed as the missing API. |
| rms_norm_contiguous_axis_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.987 | 16777216 | 0.381 | 2.654e-07 |
| rms_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 1.632 | 16777216 | 0.231 | 2.64e-07 |
| rms_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 2.235 | 16777216 | 0.168 | 2.64e-07 |
| rms_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 32 | 15 | 2.739 | 16777216 | 0.137 | 2.64e-07 |
| rms_norm_strided_axis_f64_n1048576 | jax-cuda | — | — | — | 16777216 | unavailable | No equivalent single public JAX RMS-normalization operation; a composition is not timed as the missing API. |
| rms_norm_strided_axis_f64_n1048576 | pytorch-cuda | 32 | 15 | 1.549 | 16777216 | 0.243 | 1.022e-06 |
| rms_norm_strided_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 1.699 | 16777216 | 0.221 | 1.097e-06 |
| rms_norm_strided_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 2.382 | 16777216 | 0.158 | 1.097e-06 |
| rms_norm_strided_axis_f64_n1048576 | tenferro-cuda-trace | 16 | 15 | 1.986 | 16777216 | 0.095 | 1.097e-06 |
| sigmoid_f64_n1048576 | jax-cuda | 32 | 15 | 1.527 | 16777216 | 0.246 | 7.964e-08 |
| sigmoid_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.357 | 16777216 | 1.054 | 7.964e-08 |
| sigmoid_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.539 | 16777216 | 0.697 | 8.044e-08 |
| sigmoid_f64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.274 | 16777216 | 0.687 | 8.044e-08 |
| sigmoid_f64_n1048576 | tenferro-cuda-trace | 32 | 15 | 0.992 | 16777216 | 0.379 | 8.044e-08 |
| silu_f64_n1048576 | jax-cuda | 32 | 15 | 1.500 | 16777216 | 0.251 | 4.848e-08 |
| silu_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.368 | 16777216 | 1.023 | 4.848e-08 |
| silu_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.545 | 16777216 | 0.690 | 4.912e-08 |
| silu_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.543 | 16777216 | 0.693 | 4.912e-08 |
| silu_f64_n1048576 | tenferro-cuda-trace | 32 | 15 | 1.054 | 16777216 | 0.357 | 4.912e-08 |
| softmax_contiguous_axis_f64_n1048576 | jax-cuda | 4 | 15 | 1.807 | 16777216 | 0.026 | 8.661e-10 |
| softmax_contiguous_axis_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.539 | 16777216 | 0.698 | 8.661e-10 |
| softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 2.847 | 16777216 | 0.132 | 8.661e-10 |
| softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 2.837 | 16777216 | 0.133 | 8.661e-10 |
| softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 32 | 15 | 3.504 | 16777216 | 0.107 | 8.661e-10 |
| softmax_strided_axis_f64_n1048576 | jax-cuda | 4 | 15 | 2.602 | 16777216 | 0.018 | 2.598e-09 |
| softmax_strided_axis_f64_n1048576 | pytorch-cuda | 2 | 15 | 2.908 | 16777216 | 0.008 | 6.499e-10 |
| softmax_strided_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 2.799 | 16777216 | 0.134 | 3.032e-09 |
| softmax_strided_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 2.769 | 16777216 | 0.136 | 3.032e-09 |
| softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | 32 | 15 | 3.507 | 16777216 | 0.107 | 3.032e-09 |
| softplus_f64_n1048576 | jax-cuda | 32 | 15 | 1.455 | 16777216 | 0.259 | 1.467e-07 |
| softplus_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.833 | 16777216 | 0.452 | 1.467e-07 |
| softplus_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.904 | 16777216 | 0.416 | 1.467e-07 |
| softplus_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.900 | 16777216 | 0.418 | 1.467e-07 |
| softplus_f64_n1048576 | tenferro-cuda-trace | 32 | 15 | 1.360 | 16777216 | 0.277 | 1.467e-07 |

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
suite_file: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/data/results/nvidia-gpu/gpu/routine_selection/20270102_082518/gpu_nn.yaml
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
layout_pairing:
  policy: memory_access_pattern
  classes:
  - contiguous_axis
  - strided_axis
  native_layouts:
    col_major:
    - tenferro-rs
    - julia
    row_major:
    - pytorch
    - jax
  case_classes:
    layer_norm_contiguous_axis_f64_n1048576: contiguous_axis
    layer_norm_strided_axis_f64_n1048576: strided_axis
    log_softmax_contiguous_axis_f64_n1048576: contiguous_axis
    log_softmax_strided_axis_f64_n1048576: strided_axis
    masked_log_softmax_contiguous_axis_f64_n1048576: contiguous_axis
    masked_log_softmax_strided_axis_f64_n1048576: strided_axis
    masked_softmax_contiguous_axis_f64_n1048576: contiguous_axis
    masked_softmax_strided_axis_f64_n1048576: strided_axis
    rms_norm_contiguous_axis_f64_n1048576: contiguous_axis
    rms_norm_strided_axis_f64_n1048576: strided_axis
    softmax_contiguous_axis_f64_n1048576: contiguous_axis
    softmax_strided_axis_f64_n1048576: strided_axis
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
  - 0.093723
  - 0.094883
  - 0.093806
  - 0.093823
  - 0.094276
  - 0.094021
  - 0.093263
  - 0.105515
  - 0.095705
  - 0.093665
  - 0.094061
  - 0.094575
  - 0.09471
  - 0.095022
  - 0.093247
  median_ms: 0.094061
  bytes_per_second: 1426922188792.3794
  torch_version: 2.11.0+cu128
  cuda_version: '12.8'
  timestamp: '2027-01-02T08:39:56.840379+00:00'
gpu_assignment:
  role: benchmark
  physical_device_index: 0
  device_uuid: GPU-2f32ebac-c886-c5af-af82-3b822d285b0b
  cuda_visible_devices: GPU-2f32ebac-c886-c5af-af82-3b822d285b0b
  process_device_ordinal: 0
  verification_only: false
collection:
  command: BENCHMARK_TARGET_PROFILE=nvidia-gpu GPU_BENCH_DEVICE=0 BENCH_RUNS=15 BENCH_WARMUPS=3
    ./scripts/run_gpu_public_api.sh nn
  devcontainer_config: .devcontainer/cuda/devcontainer.json
  expected_cases: 17
  selected_cases: 17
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
    data/results/nvidia-gpu/gpu/nn/20270102_082518/fixtures/manifest.json: 70696ce1f22a68ab2a1c3667be396f9dd0c5a934208926d77ed850a2927d321a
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
        finished_at: '2027-01-02T08:40:30Z'
      pytorch-cuda:
        arm: pytorch-cuda
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2027-01-02T08:40:18Z'
      tenferro-cuda-direct:
        arm: tenferro-cuda-direct
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2027-01-02T08:40:04Z'
      tenferro-cuda-eager:
        arm: tenferro-cuda-eager
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2027-01-02T08:40:08Z'
      tenferro-cuda-trace:
        arm: tenferro-cuda-trace
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2027-01-02T08:40:12Z'
  compile:
    case_wall_seconds: 23.432
    compiling_processes: 1
    modules_compiled: 5
    compile_time_ms: null
    compile_time_scope: 'not measured: no compile interval was recorded; `compile_modules`
      counts the NVRTC modules and the untimed wall is the case wall'
    untimed_wall_seconds: 0.776
```

## Untimed work over the recorded budget

Each row records the wall clock it spent outside its timed region. These cases spent more than the recorded budget ratio (0.2) there. The threshold has no measured basis, so this is a recorded warning: it does not change a cell, its acceptance or the exit status of the run.

| Case | Backend | Warning |
| --- | --- | --- |
| sigmoid_f64_n1048576 | tenferro-cuda-direct | sigmoid_f64_n1048576 untimed 209.4 ms is 2583% of the 8.1 ms timed region (budget 20%) |
| silu_f64_n1048576 | tenferro-cuda-direct | silu_f64_n1048576 untimed 144.6 ms is 1767% of the 8.2 ms timed region (budget 20%) |
| softplus_f64_n1048576 | tenferro-cuda-direct | softplus_f64_n1048576 untimed 152.2 ms is 1122% of the 13.6 ms timed region (budget 20%) |
| gelu_f64_n1048576 | tenferro-cuda-direct | gelu_f64_n1048576 untimed 132.0 ms is 1314% of the 10.0 ms timed region (budget 20%) |
| gelu_tanh_f64_n1048576 | tenferro-cuda-direct | gelu_tanh_f64_n1048576 untimed 137.5 ms is 1820% of the 7.6 ms timed region (budget 20%) |
| softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | softmax_contiguous_axis_f64_n1048576 untimed 205.0 ms is 480% of the 42.7 ms timed region (budget 20%) |
| softmax_strided_axis_f64_n1048576 | tenferro-cuda-direct | softmax_strided_axis_f64_n1048576 untimed 195.2 ms is 465% of the 42.0 ms timed region (budget 20%) |
| log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | log_softmax_contiguous_axis_f64_n1048576 untimed 174.7 ms is 401% of the 43.6 ms timed region (budget 20%) |
| log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-direct | log_softmax_strided_axis_f64_n1048576 untimed 185.7 ms is 415% of the 44.7 ms timed region (budget 20%) |
| masked_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | masked_softmax_contiguous_axis_f64_n1048576 untimed 197.2 ms is 571% of the 34.5 ms timed region (budget 20%) |
| masked_softmax_strided_axis_f64_n1048576 | tenferro-cuda-direct | masked_softmax_strided_axis_f64_n1048576 untimed 198.9 ms is 587% of the 33.9 ms timed region (budget 20%) |
| masked_log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | masked_log_softmax_contiguous_axis_f64_n1048576 untimed 132.4 ms is 390% of the 34.0 ms timed region (budget 20%) |
| masked_log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-direct | masked_log_softmax_strided_axis_f64_n1048576 untimed 139.2 ms is 418% of the 33.3 ms timed region (budget 20%) |
| layer_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | layer_norm_contiguous_axis_f64_n1048576 untimed 193.9 ms is 484% of the 40.1 ms timed region (budget 20%) |
| layer_norm_strided_axis_f64_n1048576 | tenferro-cuda-direct | layer_norm_strided_axis_f64_n1048576 untimed 195.3 ms is 455% of the 42.9 ms timed region (budget 20%) |
| rms_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | rms_norm_contiguous_axis_f64_n1048576 untimed 187.5 ms is 766% of the 24.5 ms timed region (budget 20%) |
| rms_norm_strided_axis_f64_n1048576 | tenferro-cuda-direct | rms_norm_strided_axis_f64_n1048576 untimed 191.9 ms is 750% of the 25.6 ms timed region (budget 20%) |
| sigmoid_f64_n1048576 | tenferro-cuda-eager | sigmoid_f64_n1048576 untimed 149.8 ms is 3648% of the 4.1 ms timed region (budget 20%) |
| silu_f64_n1048576 | tenferro-cuda-eager | silu_f64_n1048576 untimed 115.8 ms is 1421% of the 8.2 ms timed region (budget 20%) |
| softplus_f64_n1048576 | tenferro-cuda-eager | softplus_f64_n1048576 untimed 120.1 ms is 889% of the 13.5 ms timed region (budget 20%) |
| gelu_f64_n1048576 | tenferro-cuda-eager | gelu_f64_n1048576 untimed 115.2 ms is 1134% of the 10.2 ms timed region (budget 20%) |
| gelu_tanh_f64_n1048576 | tenferro-cuda-eager | gelu_tanh_f64_n1048576 untimed 107.4 ms is 1441% of the 7.5 ms timed region (budget 20%) |
| softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | softmax_contiguous_axis_f64_n1048576 untimed 250.2 ms is 536% of the 46.7 ms timed region (budget 20%) |
| softmax_strided_axis_f64_n1048576 | tenferro-cuda-eager | softmax_strided_axis_f64_n1048576 untimed 208.5 ms is 483% of the 43.1 ms timed region (budget 20%) |
| log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | log_softmax_contiguous_axis_f64_n1048576 untimed 188.1 ms is 816% of the 23.0 ms timed region (budget 20%) |
| log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-eager | log_softmax_strided_axis_f64_n1048576 untimed 196.0 ms is 902% of the 21.7 ms timed region (budget 20%) |
| masked_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | masked_softmax_contiguous_axis_f64_n1048576 untimed 210.2 ms is 597% of the 35.2 ms timed region (budget 20%) |
| masked_softmax_strided_axis_f64_n1048576 | tenferro-cuda-eager | masked_softmax_strided_axis_f64_n1048576 untimed 213.5 ms is 620% of the 34.4 ms timed region (budget 20%) |
| masked_log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | masked_log_softmax_contiguous_axis_f64_n1048576 untimed 153.0 ms is 439% of the 34.8 ms timed region (budget 20%) |
| masked_log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-eager | masked_log_softmax_strided_axis_f64_n1048576 untimed 179.6 ms is 515% of the 34.9 ms timed region (budget 20%) |
| layer_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | layer_norm_contiguous_axis_f64_n1048576 untimed 264.3 ms is 658% of the 40.2 ms timed region (budget 20%) |
| layer_norm_strided_axis_f64_n1048576 | tenferro-cuda-eager | layer_norm_strided_axis_f64_n1048576 untimed 255.0 ms is 435% of the 58.6 ms timed region (budget 20%) |
| rms_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | rms_norm_contiguous_axis_f64_n1048576 untimed 234.7 ms is 692% of the 33.9 ms timed region (budget 20%) |
| rms_norm_strided_axis_f64_n1048576 | tenferro-cuda-eager | rms_norm_strided_axis_f64_n1048576 untimed 279.3 ms is 779% of the 35.8 ms timed region (budget 20%) |
| sigmoid_f64_n1048576 | tenferro-cuda-trace | sigmoid_f64_n1048576 untimed 150.2 ms is 1007% of the 14.9 ms timed region (budget 20%) |
| silu_f64_n1048576 | tenferro-cuda-trace | silu_f64_n1048576 untimed 118.9 ms is 755% of the 15.7 ms timed region (budget 20%) |
| softplus_f64_n1048576 | tenferro-cuda-trace | softplus_f64_n1048576 untimed 105.1 ms is 515% of the 20.4 ms timed region (budget 20%) |
| gelu_f64_n1048576 | tenferro-cuda-trace | gelu_f64_n1048576 untimed 105.0 ms is 621% of the 16.9 ms timed region (budget 20%) |
| gelu_tanh_f64_n1048576 | tenferro-cuda-trace | gelu_tanh_f64_n1048576 untimed 91.6 ms is 639% of the 14.3 ms timed region (budget 20%) |
| softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | softmax_contiguous_axis_f64_n1048576 untimed 216.1 ms is 406% of the 53.3 ms timed region (budget 20%) |
| softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | softmax_strided_axis_f64_n1048576 untimed 219.7 ms is 418% of the 52.6 ms timed region (budget 20%) |
| log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | log_softmax_contiguous_axis_f64_n1048576 untimed 199.0 ms is 374% of the 53.2 ms timed region (budget 20%) |
| log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | log_softmax_strided_axis_f64_n1048576 untimed 205.7 ms is 372% of the 55.3 ms timed region (budget 20%) |
| masked_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | masked_softmax_contiguous_axis_f64_n1048576 untimed 226.4 ms is 568% of the 39.9 ms timed region (budget 20%) |
| masked_softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | masked_softmax_strided_axis_f64_n1048576 untimed 217.7 ms is 560% of the 38.9 ms timed region (budget 20%) |
| masked_log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | masked_log_softmax_contiguous_axis_f64_n1048576 untimed 142.2 ms is 366% of the 38.9 ms timed region (budget 20%) |
| masked_log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | masked_log_softmax_strided_axis_f64_n1048576 untimed 155.6 ms is 407% of the 38.3 ms timed region (budget 20%) |
| layer_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | layer_norm_contiguous_axis_f64_n1048576 untimed 216.1 ms is 673% of the 32.1 ms timed region (budget 20%) |
| layer_norm_strided_axis_f64_n1048576 | tenferro-cuda-trace | layer_norm_strided_axis_f64_n1048576 untimed 210.9 ms is 668% of the 31.6 ms timed region (budget 20%) |
| rms_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | rms_norm_contiguous_axis_f64_n1048576 untimed 203.7 ms is 495% of the 41.2 ms timed region (budget 20%) |
| rms_norm_strided_axis_f64_n1048576 | tenferro-cuda-trace | rms_norm_strided_axis_f64_n1048576 untimed 226.3 ms is 858% of the 26.4 ms timed region (budget 20%) |
| sigmoid_f64_n1048576 | pytorch-cuda | sigmoid_f64_n1048576 untimed 285.7 ms is 5304% of the 5.4 ms timed region (budget 20%) |
| silu_f64_n1048576 | pytorch-cuda | silu_f64_n1048576 untimed 173.5 ms is 3142% of the 5.5 ms timed region (budget 20%) |
| softplus_f64_n1048576 | pytorch-cuda | softplus_f64_n1048576 untimed 179.8 ms is 1440% of the 12.5 ms timed region (budget 20%) |
| gelu_f64_n1048576 | pytorch-cuda | gelu_f64_n1048576 untimed 184.0 ms is 2514% of the 7.3 ms timed region (budget 20%) |
| gelu_tanh_f64_n1048576 | pytorch-cuda | gelu_tanh_f64_n1048576 untimed 191.6 ms is 3041% of the 6.3 ms timed region (budget 20%) |
| softmax_contiguous_axis_f64_n1048576 | pytorch-cuda | softmax_contiguous_axis_f64_n1048576 untimed 217.9 ms is 2695% of the 8.1 ms timed region (budget 20%) |
| softmax_strided_axis_f64_n1048576 | pytorch-cuda | softmax_strided_axis_f64_n1048576 untimed 206.2 ms is 473% of the 43.6 ms timed region (budget 20%) |
| log_softmax_contiguous_axis_f64_n1048576 | pytorch-cuda | log_softmax_contiguous_axis_f64_n1048576 untimed 187.5 ms is 3010% of the 6.2 ms timed region (budget 20%) |
| log_softmax_strided_axis_f64_n1048576 | pytorch-cuda | log_softmax_strided_axis_f64_n1048576 untimed 193.9 ms is 347% of the 55.9 ms timed region (budget 20%) |
| layer_norm_contiguous_axis_f64_n1048576 | pytorch-cuda | layer_norm_contiguous_axis_f64_n1048576 untimed 206.3 ms is 1288% of the 16.0 ms timed region (budget 20%) |
| layer_norm_strided_axis_f64_n1048576 | pytorch-cuda | layer_norm_strided_axis_f64_n1048576 untimed 172.0 ms is 738% of the 23.3 ms timed region (budget 20%) |
| rms_norm_contiguous_axis_f64_n1048576 | pytorch-cuda | rms_norm_contiguous_axis_f64_n1048576 untimed 235.4 ms is 1589% of the 14.8 ms timed region (budget 20%) |
| rms_norm_strided_axis_f64_n1048576 | pytorch-cuda | rms_norm_strided_axis_f64_n1048576 untimed 158.4 ms is 681% of the 23.2 ms timed region (budget 20%) |
| sigmoid_f64_n1048576 | jax-cuda | sigmoid_f64_n1048576 untimed 509.1 ms is 2218% of the 22.9 ms timed region (budget 20%) |
| silu_f64_n1048576 | jax-cuda | silu_f64_n1048576 untimed 284.3 ms is 1249% of the 22.8 ms timed region (budget 20%) |
| softplus_f64_n1048576 | jax-cuda | softplus_f64_n1048576 untimed 339.2 ms is 1542% of the 22.0 ms timed region (budget 20%) |
| gelu_f64_n1048576 | jax-cuda | gelu_f64_n1048576 untimed 670.5 ms is 1608% of the 41.7 ms timed region (budget 20%) |
| gelu_tanh_f64_n1048576 | jax-cuda | gelu_tanh_f64_n1048576 untimed 566.1 ms is 1024% of the 55.3 ms timed region (budget 20%) |
| softmax_contiguous_axis_f64_n1048576 | jax-cuda | softmax_contiguous_axis_f64_n1048576 untimed 1096.8 ms is 3973% of the 27.6 ms timed region (budget 20%) |
| softmax_strided_axis_f64_n1048576 | jax-cuda | softmax_strided_axis_f64_n1048576 untimed 1028.2 ms is 2640% of the 39.0 ms timed region (budget 20%) |
| log_softmax_contiguous_axis_f64_n1048576 | jax-cuda | log_softmax_contiguous_axis_f64_n1048576 untimed 455.0 ms is 1793% of the 25.4 ms timed region (budget 20%) |
| log_softmax_strided_axis_f64_n1048576 | jax-cuda | log_softmax_strided_axis_f64_n1048576 untimed 777.6 ms is 3625% of the 21.4 ms timed region (budget 20%) |
| masked_softmax_contiguous_axis_f64_n1048576 | jax-cuda | masked_softmax_contiguous_axis_f64_n1048576 untimed 994.1 ms is 2102% of the 47.3 ms timed region (budget 20%) |
| masked_softmax_strided_axis_f64_n1048576 | jax-cuda | masked_softmax_strided_axis_f64_n1048576 untimed 565.1 ms is 1043% of the 54.2 ms timed region (budget 20%) |
| masked_log_softmax_contiguous_axis_f64_n1048576 | jax-cuda | masked_log_softmax_contiguous_axis_f64_n1048576 untimed 476.0 ms is 1193% of the 39.9 ms timed region (budget 20%) |
| masked_log_softmax_strided_axis_f64_n1048576 | jax-cuda | masked_log_softmax_strided_axis_f64_n1048576 untimed 543.1 ms is 1258% of the 43.2 ms timed region (budget 20%) |
| layer_norm_contiguous_axis_f64_n1048576 | jax-cuda | layer_norm_contiguous_axis_f64_n1048576 untimed 397.4 ms is 1108% of the 35.9 ms timed region (budget 20%) |
| layer_norm_strided_axis_f64_n1048576 | jax-cuda | layer_norm_strided_axis_f64_n1048576 untimed 584.9 ms is 1344% of the 43.5 ms timed region (budget 20%) |
