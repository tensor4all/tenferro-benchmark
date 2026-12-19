# gpu/nn: CUDA public API benchmark

Measured cells: **79**. Unsupported cells: **6**, including **0** numerically verified but timing-excluded cells. Historical cells: **24** (status `superseded`, excluded from the current counts above and listed under Superseded rows). Unsupported and historical cells do not count as measured coverage.

Logical traffic: this run measured a plain device copy of 67108864 bytes at **1448.8 GB/s** on this device. Every record carries the logical bytes the case must move per operation and the ratio of the case's implied rate to that copy rate, in the sampling table below. Logical bytes are the declared array sizes, not device DRAM traffic: a case whose operands stay in cache moves less DRAM than its arrays suggest, so a ratio above 1 is recorded, not rejected.

Raw run: `data/results/nvidia-gpu/gpu/nn/20261219_082511/`.

Isolated public APIs and explicit unsupported timing contracts. Issue 155.

This run compiled **5 NVRTC modules** in 1 of its arms, because the CUDA artifact cache started cold. The untimed wall of the cases that compiled is **0.8 s** of its 17.2 s of recorded case wall clock, and that wall also holds their fixture read, transfers and verification, so it is not a compile time.

Values are median (IQR) **µs per operation**. Samples time batches of declared operations plus device synchronization; retained output memory is limited to 256 MiB. Batch counts and raw durations are preserved in JSONL.

Cases marked † (**15** of 17) were sampled with a different number of operations per sample on different arms (see Ops/sample in the sampling table). Each value is still per operation, but the arms amortise launch and synchronization over different batch sizes, so a ratio between their columns is approximate and is not presented as a like-for-like comparison.

Setup, input transfers, library/plan initialization, JIT compilation, validation downloads and output destruction are outside timing. Intrinsic output allocation is inside timing; output-reuse rows instead use preallocated destinations across samples. Accumulating destinations are restored from prepared GPU seeds and synchronized before every batch clock, including initialization and calibration. Direct and eager each use one entered session across samples; direct FFT uses cached `FftExecutor`. JAX eager and compiled JIT are separate arms.

All measured output elements are checked against independently generated NumPy/SciPy reference results before and after sampling. Unsupported rows include unavailable APIs and APIs whose internal setup cannot be excluded; these are not performance measurements. Short batches limited by output memory remain identifiable in the sampling table.

The `tenferro-cuda-trace` arm traces, compiles, and prepares each operation graph once outside timing and times repeated steady-state execution on the caller-held CUDA engine; per-op CUDA kernel launch counts (`launches/op`) are measured on an untimed steady-state pass.

Axis-specific cases declare a `layout_class` (`contiguous_axis` or `strided_axis`) in both the case id and the Layout class column (`tenferro-benchmark#626`). Backends are paired by physical memory access pattern in their native layout (column-major `tenferro-*` vs row-major `pytorch-*`/`jax-*`), and both classes are reported as separate rows.

| Case | Layout class | tenferro-cuda-direct | tenferro-cuda-direct launches/op | tenferro-cuda-trace | tenferro-cuda-trace launches/op | pytorch-cuda | jax-cuda |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sigmoid_f64_n1048576 † | — | 16.848 (0.049) | 1 | 27.030 (1.753) | 1 | 10.001 (0.059) | 54.635 (1.892) |
| silu_f64_n1048576 | — | 17.066 (0.051) | 1 | 27.917 (0.174) | 1 | 11.196 (0.076) | 58.747 (3.040) |
| softplus_f64_n1048576 | — | 28.209 (0.028) | 1 | 38.864 (0.253) | 1 | 25.719 (0.067) | 50.560 (1.658) |
| gelu_f64_n1048576 † | — | 20.851 (0.033) | 1 | 31.627 (0.250) | 1 | 15.070 (0.038) | 616.581 (108.316) |
| gelu_tanh_f64_n1048576 † | — | 15.654 (0.032) | 1 | 26.185 (0.314) | 1 | 9.485 (0.037) | 943.443 (23.851) |
| softmax_f64_n1048576 † | — | 90.839 (0.071) (superseded) | — | — | — | 16.503 (0.034) (superseded) | 308.466 (8.197) (superseded) |
| softmax_contiguous_axis_f64_n1048576 † | contiguous_axis | 88.199 (0.227) | 9 | 267.871 (0.966) | 13 | 16.469 (0.031) | 441.295 (14.691) |
| softmax_strided_axis_f64_n1048576 † | strided_axis | 85.727 (0.062) | 9 | 259.463 (0.614) | 13 | 1429.406 (1.045) | 459.157 (41.825) |
| log_softmax_f64_n1048576 | — | 92.765 (0.097) (superseded) | — | — | — | 12.878 (0.025) (superseded) | 38.714 (1.147) (superseded) |
| log_softmax_contiguous_axis_f64_n1048576 † | contiguous_axis | 89.855 (0.111) | 10 | 271.157 (0.966) | 14 | 12.871 (0.074) | 51.664 (1.264) |
| log_softmax_strided_axis_f64_n1048576 † | strided_axis | 87.153 (0.113) | 10 | 264.070 (1.018) | 14 | 917.023 (0.504) | 59.904 (1.804) |
| masked_softmax_f64_n1048576 † | — | 116.282 (0.123) (superseded) | — | — | — | unsupported (superseded) | 530.866 (11.516) (superseded) |
| masked_softmax_contiguous_axis_f64_n1048576 † | contiguous_axis | 116.220 (0.135) | 10 | 326.129 (0.869) | 15 | unsupported | 767.128 (34.198) |
| masked_softmax_strided_axis_f64_n1048576 † | strided_axis | 113.078 (0.084) | 10 | 316.787 (0.928) | 15 | unsupported | 736.001 (94.200) |
| masked_log_softmax_f64_n1048576 | — | 114.346 (0.149) (superseded) | — | — | — | unsupported (superseded) | 39.287 (1.342) (superseded) |
| masked_log_softmax_contiguous_axis_f64_n1048576 † | contiguous_axis | 114.409 (0.153) | 11 | 326.704 (0.732) | 16 | unsupported | 53.038 (0.825) |
| masked_log_softmax_strided_axis_f64_n1048576 † | strided_axis | 111.261 (0.109) | 11 | 316.686 (0.825) | 16 | unsupported | 70.783 (1.673) |
| layer_norm_f64_n1048576 | — | 87.836 (0.101) (superseded) | — | — | — | 30.616 (0.047) (superseded) | 103.348 (4.837) (superseded) |
| layer_norm_contiguous_axis_f64_n1048576 † | contiguous_axis | 80.746 (0.101) | 10 | 270.415 (0.449) | 15 | 30.765 (0.092) | 147.130 (11.171) |
| layer_norm_strided_axis_f64_n1048576 † | strided_axis | 80.493 (0.108) | 10 | 262.253 (0.861) | 15 | 48.243 (0.070) | 132.493 (2.708) |
| rms_norm_f64_n1048576 | — | 48.772 (0.076) (superseded) | — | — | — | 30.500 (0.063) (superseded) | unsupported (superseded) |
| rms_norm_contiguous_axis_f64_n1048576 † | contiguous_axis | 42.896 (0.093) | 6 | 150.210 (1.167) | 9 | 30.600 (0.066) | unsupported |
| rms_norm_strided_axis_f64_n1048576 † | strided_axis | 43.931 (0.047) | 6 | 149.032 (1.012) | 9 | 48.053 (0.085) | unsupported |

## API-inclusive eager results

These values include eager dispatch through the `EagerTensor` API and any AD bookkeeping or output wrapping performed by the call.

| Case | Layout class | tenferro-cuda-eager | tenferro-cuda-eager launches/op |
| --- | --- | ---: | ---: |
| sigmoid_f64_n1048576 † | — | 16.739 (0.042) | 1 |
| silu_f64_n1048576 | — | 16.942 (0.058) | 1 |
| softplus_f64_n1048576 | — | 28.054 (0.034) | 1 |
| gelu_f64_n1048576 † | — | 20.805 (0.052) | 1 |
| gelu_tanh_f64_n1048576 † | — | 15.508 (0.061) | 1 |
| softmax_f64_n1048576 † | — | 90.999 (0.090) (superseded) | — |
| softmax_contiguous_axis_f64_n1048576 † | contiguous_axis | 87.899 (0.243) | 9 |
| softmax_strided_axis_f64_n1048576 † | strided_axis | 84.810 (0.144) | 9 |
| log_softmax_f64_n1048576 | — | 92.682 (0.106) (superseded) | — |
| log_softmax_contiguous_axis_f64_n1048576 † | contiguous_axis | 90.034 (0.227) | 10 |
| log_softmax_strided_axis_f64_n1048576 † | strided_axis | 86.991 (0.098) | 10 |
| masked_softmax_f64_n1048576 † | — | 116.732 (0.137) (superseded) | — |
| masked_softmax_contiguous_axis_f64_n1048576 † | contiguous_axis | 116.250 (0.215) | 10 |
| masked_softmax_strided_axis_f64_n1048576 † | strided_axis | 113.737 (0.120) | 10 |
| masked_log_softmax_f64_n1048576 | — | 114.632 (0.096) (superseded) | — |
| masked_log_softmax_contiguous_axis_f64_n1048576 † | contiguous_axis | 113.634 (0.152) | 11 |
| masked_log_softmax_strided_axis_f64_n1048576 † | strided_axis | 110.523 (0.060) | 11 |
| layer_norm_f64_n1048576 | — | 87.597 (0.173) (superseded) | — |
| layer_norm_contiguous_axis_f64_n1048576 † | contiguous_axis | 79.848 (0.153) | 10 |
| layer_norm_strided_axis_f64_n1048576 † | strided_axis | 80.274 (0.127) | 10 |
| rms_norm_f64_n1048576 | — | 48.623 (0.117) (superseded) | — |
| rms_norm_contiguous_axis_f64_n1048576 † | contiguous_axis | 42.615 (0.160) | 6 |
| rms_norm_strided_axis_f64_n1048576 † | strided_axis | 43.894 (0.245) | 6 |

## Trace launch counts

Per-operation CUDA kernel launches (`CudaRuntime::stats().retirement.launches`) and prepared trace plan counters recorded on a steady-state untimed pass.

| Case | Backend | Launches/op | Planned commands | Submissions/op | Planned regions (ops) | Fused/op | Fallback/op |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sigmoid_f64_n1048576 | tenferro-cuda-trace | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| silu_f64_n1048576 | tenferro-cuda-trace | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| softplus_f64_n1048576 | tenferro-cuda-trace | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| gelu_f64_n1048576 | tenferro-cuda-trace | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| gelu_tanh_f64_n1048576 | tenferro-cuda-trace | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 13 | 13 | 13 | 0 (0) | 0 | 0 |
| softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | 13 | 13 | 13 | 0 (0) | 0 | 0 |
| log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 14 | 14 | 14 | 0 (0) | 0 | 0 |
| log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | 14 | 14 | 14 | 0 (0) | 0 | 0 |
| masked_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 15 | 16 | 16 | 0 (0) | 0 | 0 |
| masked_softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | 15 | 16 | 16 | 0 (0) | 0 | 0 |
| masked_log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 16 | 17 | 17 | 0 (0) | 0 | 0 |
| masked_log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | 16 | 17 | 17 | 0 (0) | 0 | 0 |
| layer_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 15 | 15 | 15 | 1 (2) | 0 | 1 |
| layer_norm_strided_axis_f64_n1048576 | tenferro-cuda-trace | 15 | 15 | 15 | 1 (2) | 0 | 1 |
| rms_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 9 | 9 | 9 | 1 (2) | 0 | 1 |
| rms_norm_strided_axis_f64_n1048576 | tenferro-cuda-trace | 9 | 9 | 9 | 1 (2) | 0 | 1 |

## Sampling

| Case | Backend | Ops/sample | Samples | Median batch ms | Bytes/op | Copy ratio | Verification error/tolerance |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| gelu_f64_n1048576 | jax-cuda | 4 | 15 | 2.466 | 16777216 | 0.019 | 4.81e-08 |
| gelu_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.482 | 16777216 | 0.768 | 4.899e-08 |
| gelu_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.667 | 16777216 | 0.555 | 4.899e-08 |
| gelu_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.666 | 16777216 | 0.557 | 4.899e-08 |
| gelu_f64_n1048576 | tenferro-cuda-trace | 32 | 15 | 1.012 | 16777216 | 0.366 | 4.899e-08 |
| gelu_tanh_f64_n1048576 | jax-cuda | 4 | 15 | 3.774 | 16777216 | 0.012 | 4.349e-08 |
| gelu_tanh_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.304 | 16777216 | 1.221 | 4.349e-08 |
| gelu_tanh_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.501 | 16777216 | 0.740 | 4.349e-08 |
| gelu_tanh_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.496 | 16777216 | 0.747 | 4.349e-08 |
| gelu_tanh_f64_n1048576 | tenferro-cuda-trace | 32 | 15 | 0.838 | 16777216 | 0.442 | 4.349e-08 |
| layer_norm_contiguous_axis_f64_n1048576 | jax-cuda | 16 | 15 | 2.354 | 16777216 | 0.079 | 3.398e-07 |
| layer_norm_contiguous_axis_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.984 | 16777216 | 0.376 | 3.138e-07 |
| layer_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 2.584 | 16777216 | 0.143 | 2.598e-07 |
| layer_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 2.555 | 16777216 | 0.145 | 2.598e-07 |
| layer_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 8 | 15 | 2.163 | 16777216 | 0.043 | 2.598e-07 |
| layer_norm_strided_axis_f64_n1048576 | jax-cuda | 16 | 15 | 2.120 | 16777216 | 0.087 | 9.901e-07 |
| layer_norm_strided_axis_f64_n1048576 | pytorch-cuda | 32 | 15 | 1.544 | 16777216 | 0.240 | 9.901e-07 |
| layer_norm_strided_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 2.576 | 16777216 | 0.144 | 9.901e-07 |
| layer_norm_strided_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 2.569 | 16777216 | 0.144 | 9.901e-07 |
| layer_norm_strided_axis_f64_n1048576 | tenferro-cuda-trace | 8 | 15 | 2.098 | 16777216 | 0.044 | 9.901e-07 |
| log_softmax_contiguous_axis_f64_n1048576 | jax-cuda | 32 | 15 | 1.653 | 16777216 | 0.224 | 2.377e-07 |
| log_softmax_contiguous_axis_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.412 | 16777216 | 0.900 | 2.377e-07 |
| log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 2.875 | 16777216 | 0.129 | 2.376e-07 |
| log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 2.881 | 16777216 | 0.129 | 2.376e-07 |
| log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 8 | 15 | 2.169 | 16777216 | 0.043 | 2.376e-07 |
| log_softmax_strided_axis_f64_n1048576 | jax-cuda | 32 | 15 | 1.917 | 16777216 | 0.193 | 2.377e-07 |
| log_softmax_strided_axis_f64_n1048576 | pytorch-cuda | 4 | 15 | 3.668 | 16777216 | 0.013 | 0 |
| log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 2.789 | 16777216 | 0.133 | 2.377e-07 |
| log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 2.784 | 16777216 | 0.133 | 2.377e-07 |
| log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | 8 | 15 | 2.113 | 16777216 | 0.044 | 2.377e-07 |
| masked_log_softmax_contiguous_axis_f64_n1048576 | jax-cuda | 32 | 15 | 1.697 | 17825792 | 0.232 | 2.489e-07 |
| masked_log_softmax_contiguous_axis_f64_n1048576 | pytorch-cuda | — | — | — | 17825792 | unavailable | No equivalent stable single PyTorch public masked-softmax operation; masked_fill plus softmax would change the operation contract. |
| masked_log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 3.661 | 17825792 | 0.108 | 2.489e-07 |
| masked_log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 3.636 | 17825792 | 0.108 | 2.489e-07 |
| masked_log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 8 | 15 | 2.614 | 17825792 | 0.038 | 2.489e-07 |
| masked_log_softmax_strided_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.265 | 17825792 | 0.174 | 2.49e-07 |
| masked_log_softmax_strided_axis_f64_n1048576 | pytorch-cuda | — | — | — | 17825792 | unavailable | No equivalent stable single PyTorch public masked-softmax operation; masked_fill plus softmax would change the operation contract. |
| masked_log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 3.560 | 17825792 | 0.111 | 4.959e-07 |
| masked_log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 3.537 | 17825792 | 0.111 | 4.959e-07 |
| masked_log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | 8 | 15 | 2.533 | 17825792 | 0.039 | 4.959e-07 |
| masked_softmax_contiguous_axis_f64_n1048576 | jax-cuda | 4 | 15 | 3.069 | 17825792 | 0.016 | 8.659e-10 |
| masked_softmax_contiguous_axis_f64_n1048576 | pytorch-cuda | — | — | — | 17825792 | unavailable | No equivalent stable single PyTorch public masked-softmax operation; masked_fill plus softmax would change the operation contract. |
| masked_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 3.719 | 17825792 | 0.106 | 8.659e-10 |
| masked_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 3.720 | 17825792 | 0.106 | 8.659e-10 |
| masked_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 8 | 15 | 2.609 | 17825792 | 0.038 | 8.659e-10 |
| masked_softmax_strided_axis_f64_n1048576 | jax-cuda | 4 | 15 | 2.944 | 17825792 | 0.017 | 3.895e-09 |
| masked_softmax_strided_axis_f64_n1048576 | pytorch-cuda | — | — | — | 17825792 | unavailable | No equivalent stable single PyTorch public masked-softmax operation; masked_fill plus softmax would change the operation contract. |
| masked_softmax_strided_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 3.619 | 17825792 | 0.109 | 4.328e-09 |
| masked_softmax_strided_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 3.640 | 17825792 | 0.108 | 4.328e-09 |
| masked_softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | 8 | 15 | 2.534 | 17825792 | 0.039 | 4.328e-09 |
| rms_norm_contiguous_axis_f64_n1048576 | jax-cuda | — | — | — | 16777216 | unavailable | No equivalent single public JAX RMS-normalization operation; a composition is not timed as the missing API. |
| rms_norm_contiguous_axis_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.979 | 16777216 | 0.378 | 2.654e-07 |
| rms_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 1.373 | 16777216 | 0.270 | 2.64e-07 |
| rms_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 1.364 | 16777216 | 0.272 | 2.64e-07 |
| rms_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 16 | 15 | 2.403 | 16777216 | 0.077 | 2.64e-07 |
| rms_norm_strided_axis_f64_n1048576 | jax-cuda | — | — | — | 16777216 | unavailable | No equivalent single public JAX RMS-normalization operation; a composition is not timed as the missing API. |
| rms_norm_strided_axis_f64_n1048576 | pytorch-cuda | 32 | 15 | 1.538 | 16777216 | 0.241 | 1.022e-06 |
| rms_norm_strided_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 1.406 | 16777216 | 0.264 | 1.097e-06 |
| rms_norm_strided_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 1.405 | 16777216 | 0.264 | 1.097e-06 |
| rms_norm_strided_axis_f64_n1048576 | tenferro-cuda-trace | 16 | 15 | 2.385 | 16777216 | 0.078 | 1.097e-06 |
| sigmoid_f64_n1048576 | jax-cuda | 32 | 15 | 1.748 | 16777216 | 0.212 | 7.964e-08 |
| sigmoid_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.320 | 16777216 | 1.158 | 7.964e-08 |
| sigmoid_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.539 | 16777216 | 0.687 | 8.044e-08 |
| sigmoid_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.536 | 16777216 | 0.692 | 8.044e-08 |
| sigmoid_f64_n1048576 | tenferro-cuda-trace | 2 | 15 | 0.054 | 16777216 | 0.428 | 8.044e-08 |
| silu_f64_n1048576 | jax-cuda | 32 | 15 | 1.880 | 16777216 | 0.197 | 4.848e-08 |
| silu_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.358 | 16777216 | 1.034 | 4.848e-08 |
| silu_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.546 | 16777216 | 0.679 | 4.912e-08 |
| silu_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.542 | 16777216 | 0.684 | 4.912e-08 |
| silu_f64_n1048576 | tenferro-cuda-trace | 32 | 15 | 0.893 | 16777216 | 0.415 | 4.912e-08 |
| softmax_contiguous_axis_f64_n1048576 | jax-cuda | 8 | 15 | 3.530 | 16777216 | 0.026 | 6.499e-10 |
| softmax_contiguous_axis_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.527 | 16777216 | 0.703 | 8.661e-10 |
| softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 2.822 | 16777216 | 0.131 | 8.661e-10 |
| softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 2.813 | 16777216 | 0.132 | 8.661e-10 |
| softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 8 | 15 | 2.143 | 16777216 | 0.043 | 8.661e-10 |
| softmax_strided_axis_f64_n1048576 | jax-cuda | 8 | 15 | 3.673 | 16777216 | 0.025 | 2.598e-09 |
| softmax_strided_axis_f64_n1048576 | pytorch-cuda | 2 | 15 | 2.859 | 16777216 | 0.008 | 4.333e-10 |
| softmax_strided_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 2.743 | 16777216 | 0.135 | 3.032e-09 |
| softmax_strided_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 2.714 | 16777216 | 0.137 | 3.032e-09 |
| softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | 8 | 15 | 2.076 | 16777216 | 0.045 | 3.032e-09 |
| softplus_f64_n1048576 | jax-cuda | 32 | 15 | 1.618 | 16777216 | 0.229 | 1.467e-07 |
| softplus_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.823 | 16777216 | 0.450 | 1.467e-07 |
| softplus_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.903 | 16777216 | 0.411 | 1.467e-07 |
| softplus_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.898 | 16777216 | 0.413 | 1.467e-07 |
| softplus_f64_n1048576 | tenferro-cuda-trace | 32 | 15 | 1.244 | 16777216 | 0.298 | 1.467e-07 |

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
suite_file: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/data/results/nvidia-gpu/gpu/routine_selection/20261219_082511/gpu_nn.yaml
timestamp: '2026-12-19T08:25:11+00:00'
tenferro_rs:
  path: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/extern/tenferro-rs
  commit: 52861eea99e507c87c6e1d780b6b3b1df8e39ab2
  dirty: false
  features:
  - cuda
  resolved_path: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/extern/tenferro-rs
harness:
  path: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark
  commit: 77af770a4a1ae9ed48b6629a5ccb59e012cb226a
  dirty: false
resolved_deps:
  strided-perm:
  - 0.8.0
  - 0.18.0
  strided-view:
  - 0.7.1
  - 0.18.0
  threadteam:
  - 0.1.0
  - 0.6.1
host:
  cpu: AMD EPYC 7543 32-Core Processor
  logical_cpus: 128
  power:
    cpufreq_boost: '1'
    governor: schedutil
    scaling_max_freq_khz: '2800000'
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
  hostname: ca2800b35361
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
    GPU_RUNTIME_SHA256: b0331f31934ce89c720414f333c5ec6437c2cffcaaaad76681634cd24998ab87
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
      \ by MKL)\n  - NNPACK is enabled\n  - CPU capability usage: AVX2\n  - CUDA Runtime\
      \ 12.8\n  - NVCC architecture flags: -gencode;arch=compute_75,code=sm_75;-gencode;arch=compute_80,code=sm_80;-gencode;arch=compute_86,code=sm_86;-gencode;arch=compute_90,code=sm_90;-gencode;arch=compute_100,code=sm_100;-gencode;arch=compute_120,code=sm_120\n\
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
  device_uuid: GPU-643dbc5c-49fa-dc70-e47b-0592120716c4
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
  - 0.09344
  - 0.093321
  - 0.09354
  - 0.09264
  - 0.09155
  - 0.0924
  - 0.0927
  - 0.09327
  - 0.09354
  - 0.09197
  - 0.0931
  - 0.09167
  - 0.09215
  - 0.092611
  - 0.09157
  median_ms: 0.09264
  bytes_per_second: 1448809671848.014
  torch_version: 2.11.0+cu128
  cuda_version: '12.8'
  timestamp: '2026-12-19T08:37:08.811202+00:00'
gpu_assignment:
  role: benchmark
  physical_device_index: 0
  device_uuid: GPU-643dbc5c-49fa-dc70-e47b-0592120716c4
  cuda_visible_devices: GPU-643dbc5c-49fa-dc70-e47b-0592120716c4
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
    data/results/nvidia-gpu/gpu/nn/20261219_082511/fixtures/manifest.json: 70696ce1f22a68ab2a1c3667be396f9dd0c5a934208926d77ed850a2927d321a
    target/release/benchmark_gpu_public_api: afe9d24f54727ad95acd7a348a04e93374e31e5ea096c4e8539b957403dd4bc2
  reference_numpy_version: 2.4.2
  measurement_cpu:
    policy: 'disabled (GPU_BENCH_CPU_SELECT unset): arms run on the allocation unpinned'
    arms:
      jax-cuda:
        arm: jax-cuda
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-19T08:37:33Z'
      pytorch-cuda:
        arm: pytorch-cuda
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-19T08:37:24Z'
      tenferro-cuda-direct:
        arm: tenferro-cuda-direct
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-19T08:37:14Z'
      tenferro-cuda-eager:
        arm: tenferro-cuda-eager
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-19T08:37:17Z'
      tenferro-cuda-trace:
        arm: tenferro-cuda-trace
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-19T08:37:20Z'
  compile:
    case_wall_seconds: 17.169
    compiling_processes: 1
    modules_compiled: 5
    compile_time_ms: null
    compile_time_scope: 'not measured: no compile interval was recorded; `compile_modules`
      counts the NVRTC modules and the untimed wall is the case wall'
    untimed_wall_seconds: 0.785
```

## Untimed work over the recorded budget

Each row records the wall clock it spent outside its timed region. These cases spent more than the recorded budget ratio (0.2) there. The threshold has no measured basis, so this is a recorded warning: it does not change a cell, its acceptance or the exit status of the run.

| Case | Backend | Warning |
| --- | --- | --- |
| sigmoid_f64_n1048576 | tenferro-cuda-direct | sigmoid_f64_n1048576 untimed 223.6 ms is 2763% of the 8.1 ms timed region (budget 20%) |
| silu_f64_n1048576 | tenferro-cuda-direct | silu_f64_n1048576 untimed 146.6 ms is 1789% of the 8.2 ms timed region (budget 20%) |
| softplus_f64_n1048576 | tenferro-cuda-direct | softplus_f64_n1048576 untimed 152.3 ms is 1125% of the 13.5 ms timed region (budget 20%) |
| gelu_f64_n1048576 | tenferro-cuda-direct | gelu_f64_n1048576 untimed 124.1 ms is 1240% of the 10.0 ms timed region (budget 20%) |
| gelu_tanh_f64_n1048576 | tenferro-cuda-direct | gelu_tanh_f64_n1048576 untimed 137.9 ms is 1835% of the 7.5 ms timed region (budget 20%) |
| softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | softmax_contiguous_axis_f64_n1048576 untimed 143.0 ms is 336% of the 42.6 ms timed region (budget 20%) |
| softmax_strided_axis_f64_n1048576 | tenferro-cuda-direct | softmax_strided_axis_f64_n1048576 untimed 136.6 ms is 331% of the 41.3 ms timed region (budget 20%) |
| log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | log_softmax_contiguous_axis_f64_n1048576 untimed 113.1 ms is 262% of the 43.1 ms timed region (budget 20%) |
| log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-direct | log_softmax_strided_axis_f64_n1048576 untimed 123.6 ms is 295% of the 41.8 ms timed region (budget 20%) |
| masked_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | masked_softmax_contiguous_axis_f64_n1048576 untimed 128.3 ms is 229% of the 55.9 ms timed region (budget 20%) |
| masked_softmax_strided_axis_f64_n1048576 | tenferro-cuda-direct | masked_softmax_strided_axis_f64_n1048576 untimed 134.7 ms is 247% of the 54.5 ms timed region (budget 20%) |
| masked_log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | masked_log_softmax_contiguous_axis_f64_n1048576 untimed 91.9 ms is 167% of the 54.9 ms timed region (budget 20%) |
| masked_log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-direct | masked_log_softmax_strided_axis_f64_n1048576 untimed 105.3 ms is 197% of the 53.4 ms timed region (budget 20%) |
| layer_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | layer_norm_contiguous_axis_f64_n1048576 untimed 134.8 ms is 348% of the 38.8 ms timed region (budget 20%) |
| layer_norm_strided_axis_f64_n1048576 | tenferro-cuda-direct | layer_norm_strided_axis_f64_n1048576 untimed 134.2 ms is 347% of the 38.6 ms timed region (budget 20%) |
| rms_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | rms_norm_contiguous_axis_f64_n1048576 untimed 125.6 ms is 610% of the 20.6 ms timed region (budget 20%) |
| rms_norm_strided_axis_f64_n1048576 | tenferro-cuda-direct | rms_norm_strided_axis_f64_n1048576 untimed 129.8 ms is 615% of the 21.1 ms timed region (budget 20%) |
| sigmoid_f64_n1048576 | tenferro-cuda-eager | sigmoid_f64_n1048576 untimed 163.0 ms is 2030% of the 8.0 ms timed region (budget 20%) |
| silu_f64_n1048576 | tenferro-cuda-eager | silu_f64_n1048576 untimed 93.6 ms is 1152% of the 8.1 ms timed region (budget 20%) |
| softplus_f64_n1048576 | tenferro-cuda-eager | softplus_f64_n1048576 untimed 91.3 ms is 678% of the 13.5 ms timed region (budget 20%) |
| gelu_f64_n1048576 | tenferro-cuda-eager | gelu_f64_n1048576 untimed 88.9 ms is 891% of the 10.0 ms timed region (budget 20%) |
| gelu_tanh_f64_n1048576 | tenferro-cuda-eager | gelu_tanh_f64_n1048576 untimed 79.9 ms is 1074% of the 7.4 ms timed region (budget 20%) |
| softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | softmax_contiguous_axis_f64_n1048576 untimed 156.4 ms is 368% of the 42.5 ms timed region (budget 20%) |
| softmax_strided_axis_f64_n1048576 | tenferro-cuda-eager | softmax_strided_axis_f64_n1048576 untimed 142.6 ms is 349% of the 40.9 ms timed region (budget 20%) |
| log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | log_softmax_contiguous_axis_f64_n1048576 untimed 114.4 ms is 265% of the 43.2 ms timed region (budget 20%) |
| log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-eager | log_softmax_strided_axis_f64_n1048576 untimed 123.4 ms is 295% of the 41.8 ms timed region (budget 20%) |
| masked_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | masked_softmax_contiguous_axis_f64_n1048576 untimed 139.8 ms is 251% of the 55.8 ms timed region (budget 20%) |
| masked_softmax_strided_axis_f64_n1048576 | tenferro-cuda-eager | masked_softmax_strided_axis_f64_n1048576 untimed 136.5 ms is 248% of the 55.1 ms timed region (budget 20%) |
| masked_log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | masked_log_softmax_contiguous_axis_f64_n1048576 untimed 92.7 ms is 170% of the 54.6 ms timed region (budget 20%) |
| masked_log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-eager | masked_log_softmax_strided_axis_f64_n1048576 untimed 103.0 ms is 194% of the 53.1 ms timed region (budget 20%) |
| layer_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | layer_norm_contiguous_axis_f64_n1048576 untimed 134.2 ms is 350% of the 38.3 ms timed region (budget 20%) |
| layer_norm_strided_axis_f64_n1048576 | tenferro-cuda-eager | layer_norm_strided_axis_f64_n1048576 untimed 134.5 ms is 349% of the 38.5 ms timed region (budget 20%) |
| rms_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | rms_norm_contiguous_axis_f64_n1048576 untimed 126.8 ms is 619% of the 20.5 ms timed region (budget 20%) |
| rms_norm_strided_axis_f64_n1048576 | tenferro-cuda-eager | rms_norm_strided_axis_f64_n1048576 untimed 124.5 ms is 588% of the 21.2 ms timed region (budget 20%) |
| sigmoid_f64_n1048576 | tenferro-cuda-trace | sigmoid_f64_n1048576 untimed 156.9 ms is 19952% of the 0.8 ms timed region (budget 20%) |
| silu_f64_n1048576 | tenferro-cuda-trace | silu_f64_n1048576 untimed 106.0 ms is 790% of the 13.4 ms timed region (budget 20%) |
| softplus_f64_n1048576 | tenferro-cuda-trace | softplus_f64_n1048576 untimed 98.7 ms is 529% of the 18.7 ms timed region (budget 20%) |
| gelu_f64_n1048576 | tenferro-cuda-trace | gelu_f64_n1048576 untimed 94.0 ms is 620% of the 15.2 ms timed region (budget 20%) |
| gelu_tanh_f64_n1048576 | tenferro-cuda-trace | gelu_tanh_f64_n1048576 untimed 88.5 ms is 703% of the 12.6 ms timed region (budget 20%) |
| softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | softmax_contiguous_axis_f64_n1048576 untimed 139.4 ms is 431% of the 32.4 ms timed region (budget 20%) |
| softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | softmax_strided_axis_f64_n1048576 untimed 133.4 ms is 428% of the 31.1 ms timed region (budget 20%) |
| log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | log_softmax_contiguous_axis_f64_n1048576 untimed 109.5 ms is 336% of the 32.6 ms timed region (budget 20%) |
| log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | log_softmax_strided_axis_f64_n1048576 untimed 120.1 ms is 379% of the 31.7 ms timed region (budget 20%) |
| masked_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | masked_softmax_contiguous_axis_f64_n1048576 untimed 128.7 ms is 327% of the 39.3 ms timed region (budget 20%) |
| masked_softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | masked_softmax_strided_axis_f64_n1048576 untimed 130.0 ms is 341% of the 38.1 ms timed region (budget 20%) |
| masked_log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | masked_log_softmax_contiguous_axis_f64_n1048576 untimed 89.9 ms is 229% of the 39.2 ms timed region (budget 20%) |
| masked_log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | masked_log_softmax_strided_axis_f64_n1048576 untimed 101.2 ms is 266% of the 38.0 ms timed region (budget 20%) |
| layer_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | layer_norm_contiguous_axis_f64_n1048576 untimed 127.1 ms is 390% of the 32.6 ms timed region (budget 20%) |
| layer_norm_strided_axis_f64_n1048576 | tenferro-cuda-trace | layer_norm_strided_axis_f64_n1048576 untimed 127.6 ms is 403% of the 31.6 ms timed region (budget 20%) |
| rms_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | rms_norm_contiguous_axis_f64_n1048576 untimed 125.5 ms is 346% of the 36.3 ms timed region (budget 20%) |
| rms_norm_strided_axis_f64_n1048576 | tenferro-cuda-trace | rms_norm_strided_axis_f64_n1048576 untimed 130.4 ms is 363% of the 35.9 ms timed region (budget 20%) |
| sigmoid_f64_n1048576 | pytorch-cuda | sigmoid_f64_n1048576 untimed 239.8 ms is 4991% of the 4.8 ms timed region (budget 20%) |
| silu_f64_n1048576 | pytorch-cuda | silu_f64_n1048576 untimed 139.7 ms is 2598% of the 5.4 ms timed region (budget 20%) |
| softplus_f64_n1048576 | pytorch-cuda | softplus_f64_n1048576 untimed 137.9 ms is 1116% of the 12.4 ms timed region (budget 20%) |
| gelu_f64_n1048576 | pytorch-cuda | gelu_f64_n1048576 untimed 142.7 ms is 1972% of the 7.2 ms timed region (budget 20%) |
| gelu_tanh_f64_n1048576 | pytorch-cuda | gelu_tanh_f64_n1048576 untimed 141.2 ms is 3103% of the 4.6 ms timed region (budget 20%) |
| softmax_contiguous_axis_f64_n1048576 | pytorch-cuda | softmax_contiguous_axis_f64_n1048576 untimed 154.9 ms is 1958% of the 7.9 ms timed region (budget 20%) |
| softmax_strided_axis_f64_n1048576 | pytorch-cuda | softmax_strided_axis_f64_n1048576 untimed 152.0 ms is 355% of the 42.9 ms timed region (budget 20%) |
| log_softmax_contiguous_axis_f64_n1048576 | pytorch-cuda | log_softmax_contiguous_axis_f64_n1048576 untimed 134.3 ms is 2167% of the 6.2 ms timed region (budget 20%) |
| log_softmax_strided_axis_f64_n1048576 | pytorch-cuda | log_softmax_strided_axis_f64_n1048576 untimed 159.2 ms is 289% of the 55.0 ms timed region (budget 20%) |
| layer_norm_contiguous_axis_f64_n1048576 | pytorch-cuda | layer_norm_contiguous_axis_f64_n1048576 untimed 154.4 ms is 1046% of the 14.8 ms timed region (budget 20%) |
| layer_norm_strided_axis_f64_n1048576 | pytorch-cuda | layer_norm_strided_axis_f64_n1048576 untimed 86.4 ms is 373% of the 23.2 ms timed region (budget 20%) |
| rms_norm_contiguous_axis_f64_n1048576 | pytorch-cuda | rms_norm_contiguous_axis_f64_n1048576 untimed 143.8 ms is 979% of the 14.7 ms timed region (budget 20%) |
| rms_norm_strided_axis_f64_n1048576 | pytorch-cuda | rms_norm_strided_axis_f64_n1048576 untimed 77.0 ms is 334% of the 23.1 ms timed region (budget 20%) |
| sigmoid_f64_n1048576 | jax-cuda | sigmoid_f64_n1048576 untimed 482.7 ms is 1783% of the 27.1 ms timed region (budget 20%) |
| silu_f64_n1048576 | jax-cuda | silu_f64_n1048576 untimed 224.3 ms is 780% of the 28.8 ms timed region (budget 20%) |
| softplus_f64_n1048576 | jax-cuda | softplus_f64_n1048576 untimed 261.4 ms is 1067% of the 24.5 ms timed region (budget 20%) |
| gelu_f64_n1048576 | jax-cuda | gelu_f64_n1048576 untimed 506.7 ms is 1289% of the 39.3 ms timed region (budget 20%) |
| gelu_tanh_f64_n1048576 | jax-cuda | gelu_tanh_f64_n1048576 untimed 409.2 ms is 622% of the 65.8 ms timed region (budget 20%) |
| softmax_contiguous_axis_f64_n1048576 | jax-cuda | softmax_contiguous_axis_f64_n1048576 untimed 831.0 ms is 1568% of the 53.0 ms timed region (budget 20%) |
| softmax_strided_axis_f64_n1048576 | jax-cuda | softmax_strided_axis_f64_n1048576 untimed 677.3 ms is 1228% of the 55.2 ms timed region (budget 20%) |
| log_softmax_contiguous_axis_f64_n1048576 | jax-cuda | log_softmax_contiguous_axis_f64_n1048576 untimed 288.1 ms is 1152% of the 25.0 ms timed region (budget 20%) |
| log_softmax_strided_axis_f64_n1048576 | jax-cuda | log_softmax_strided_axis_f64_n1048576 untimed 558.6 ms is 1929% of the 29.0 ms timed region (budget 20%) |
| masked_softmax_contiguous_axis_f64_n1048576 | jax-cuda | masked_softmax_contiguous_axis_f64_n1048576 untimed 657.5 ms is 1441% of the 45.6 ms timed region (budget 20%) |
| masked_softmax_strided_axis_f64_n1048576 | jax-cuda | masked_softmax_strided_axis_f64_n1048576 untimed 371.4 ms is 810% of the 45.8 ms timed region (budget 20%) |
| masked_log_softmax_contiguous_axis_f64_n1048576 | jax-cuda | masked_log_softmax_contiguous_axis_f64_n1048576 untimed 309.7 ms is 1213% of the 25.5 ms timed region (budget 20%) |
| masked_log_softmax_strided_axis_f64_n1048576 | jax-cuda | masked_log_softmax_strided_axis_f64_n1048576 untimed 370.2 ms is 1086% of the 34.1 ms timed region (budget 20%) |
| layer_norm_contiguous_axis_f64_n1048576 | jax-cuda | layer_norm_contiguous_axis_f64_n1048576 untimed 263.4 ms is 744% of the 35.4 ms timed region (budget 20%) |
| layer_norm_strided_axis_f64_n1048576 | jax-cuda | layer_norm_strided_axis_f64_n1048576 untimed 381.6 ms is 1189% of the 32.1 ms timed region (budget 20%) |
