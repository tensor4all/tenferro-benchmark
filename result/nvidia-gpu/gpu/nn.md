# gpu/nn: CUDA public API benchmark

Measured cells: **79**. Unsupported cells: **6**, including **0** numerically verified but timing-excluded cells. Historical cells: **24** (status `superseded`, excluded from the current counts above and listed under Superseded rows). Unsupported and historical cells do not count as measured coverage.

Logical traffic: this run measured a plain device copy of 67108864 bytes at **1384.5 GB/s** on this device. Every record carries the logical bytes the case must move per operation and the ratio of the case's implied rate to that copy rate, in the sampling table below. Logical bytes are the declared array sizes, not device DRAM traffic: a case whose operands stay in cache moves less DRAM than its arrays suggest, so a ratio above 1 is recorded, not rejected.

Raw run: `data/results/nvidia-gpu/gpu/nn/20261227_013009/`.

Isolated public APIs and explicit unsupported timing contracts. Issue 155.

This run compiled **5 NVRTC modules** in 1 of its arms, because the CUDA artifact cache started cold. The untimed wall of the cases that compiled is **0.7 s** of its 16.0 s of recorded case wall clock, and that wall also holds their fixture read, transfers and verification, so it is not a compile time.

Values are median (IQR) **µs per operation**. Samples time batches of declared operations plus device synchronization; retained output memory is limited to 256 MiB. Batch counts and raw durations are preserved in JSONL.

Cases marked † (**15** of 17) were sampled with a different number of operations per sample on different arms (see Ops/sample in the sampling table). Each value is still per operation, but the arms amortise launch and synchronization over different batch sizes, so a ratio between their columns is approximate and is not presented as a like-for-like comparison.

Setup, input transfers, library/plan initialization, JIT compilation, validation downloads and output destruction are outside timing. Intrinsic output allocation is inside timing; output-reuse rows instead use preallocated destinations across samples. Accumulating destinations are restored from prepared GPU seeds and synchronized before every batch clock, including initialization and calibration. Direct and eager each use one entered session across samples; direct FFT uses cached `FftExecutor`. JAX eager and compiled JIT are separate arms.

All measured output elements are checked against independently generated NumPy/SciPy reference results before and after sampling. Unsupported rows include unavailable APIs and APIs whose internal setup cannot be excluded; these are not performance measurements. Short batches limited by output memory remain identifiable in the sampling table.

The `tenferro-cuda-trace` arm traces, compiles, and prepares each operation graph once outside timing and times repeated steady-state execution on the caller-held CUDA engine; per-op CUDA kernel launch counts (`launches/op`) are measured on an untimed steady-state pass.

Axis-specific cases declare a `layout_class` (`contiguous_axis` or `strided_axis`) in both the case id and the Layout class column (`tenferro-benchmark#626`). Backends are paired by physical memory access pattern in their native layout (column-major `tenferro-*` vs row-major `pytorch-*`/`jax-*`), and both classes are reported as separate rows.

| Case | Layout class | tenferro-cuda-direct | tenferro-cuda-direct launches/op | tenferro-cuda-trace | tenferro-cuda-trace launches/op | pytorch-cuda | jax-cuda |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sigmoid_f64_n1048576 † | — | 16.900 (0.086) | 1 | 27.296 (0.465) | 1 | 10.129 (0.090) | 53.470 (4.579) |
| silu_f64_n1048576 | — | 17.164 (0.046) | 1 | 27.692 (0.238) | 1 | 11.272 (0.056) | 50.080 (2.791) |
| softplus_f64_n1048576 | — | 28.382 (0.047) | 1 | 39.025 (0.253) | 1 | 25.851 (0.047) | 45.394 (1.622) |
| gelu_f64_n1048576 † | — | 20.927 (0.055) | 1 | 31.997 (0.207) | 1 | 15.146 (0.014) | 538.585 (10.910) |
| gelu_tanh_f64_n1048576 † | — | 15.725 (0.054) | 1 | 26.557 (0.240) | 1 | 9.513 (0.045) | 750.044 (55.004) |
| softmax_f64_n1048576 † | — | 90.839 (0.071) (superseded) | — | — | — | 16.503 (0.034) (superseded) | 308.466 (8.197) (superseded) |
| softmax_contiguous_axis_f64_n1048576 † | contiguous_axis | 88.549 (0.089) | 9 | 270.516 (0.764) | 13 | 16.645 (0.049) | 367.222 (11.823) |
| softmax_strided_axis_f64_n1048576 † | strided_axis | 85.854 (0.098) | 9 | 262.270 (12.862) | 13 | 1424.697 (1.550) | 369.961 (4.928) |
| log_softmax_f64_n1048576 | — | 92.765 (0.097) (superseded) | — | — | — | 12.878 (0.025) (superseded) | 38.714 (1.147) (superseded) |
| log_softmax_contiguous_axis_f64_n1048576 † | contiguous_axis | 90.447 (0.142) | 10 | 274.688 (1.419) | 14 | 13.385 (0.037) | 47.693 (0.855) |
| log_softmax_strided_axis_f64_n1048576 † | strided_axis | 87.490 (0.163) | 10 | 266.091 (2.305) | 14 | 916.361 (0.625) | 56.790 (3.975) |
| masked_softmax_f64_n1048576 † | — | 116.282 (0.123) (superseded) | — | — | — | unsupported (superseded) | 530.866 (11.516) (superseded) |
| masked_softmax_contiguous_axis_f64_n1048576 † | contiguous_axis | 143.723 (0.266) | 11 | 389.096 (1.408) | 17 | unsupported | 600.108 (35.069) |
| masked_softmax_strided_axis_f64_n1048576 † | strided_axis | 140.477 (0.362) | 11 | 378.718 (1.306) | 17 | unsupported | 618.620 (18.377) |
| masked_log_softmax_f64_n1048576 | — | 114.346 (0.149) (superseded) | — | — | — | unsupported (superseded) | 39.287 (1.342) (superseded) |
| masked_log_softmax_contiguous_axis_f64_n1048576 † | contiguous_axis | 141.231 (0.164) | 12 | 390.457 (1.721) | 18 | unsupported | 49.650 (1.608) |
| masked_log_softmax_strided_axis_f64_n1048576 † | strided_axis | 137.226 (0.338) | 12 | 381.355 (1.098) | 18 | unsupported | 56.137 (2.052) |
| layer_norm_f64_n1048576 | — | 87.836 (0.101) (superseded) | — | — | — | 30.616 (0.047) (superseded) | 103.348 (4.837) (superseded) |
| layer_norm_contiguous_axis_f64_n1048576 † | contiguous_axis | 80.957 (0.137) | 10 | 273.664 (0.852) | 15 | 30.427 (0.079) | 109.755 (3.670) |
| layer_norm_strided_axis_f64_n1048576 † | strided_axis | 81.152 (0.097) | 10 | 266.127 (1.291) | 15 | 49.193 (0.244) | 111.501 (1.935) |
| rms_norm_f64_n1048576 | — | 48.772 (0.076) (superseded) | — | — | — | 30.500 (0.063) (superseded) | unsupported (superseded) |
| rms_norm_contiguous_axis_f64_n1048576 † | contiguous_axis | 43.249 (0.281) | 6 | 152.038 (0.321) | 9 | 30.177 (0.195) | unsupported |
| rms_norm_strided_axis_f64_n1048576 † | strided_axis | 44.051 (0.150) | 6 | 150.423 (1.178) | 9 | 48.527 (0.055) | unsupported |

## API-inclusive eager results

These values include eager dispatch through the `EagerTensor` API and any AD bookkeeping or output wrapping performed by the call.

| Case | Layout class | tenferro-cuda-eager | tenferro-cuda-eager launches/op |
| --- | --- | ---: | ---: |
| sigmoid_f64_n1048576 † | — | 17.154 (0.207) | 1 |
| silu_f64_n1048576 | — | 17.236 (0.055) | 1 |
| softplus_f64_n1048576 | — | 28.434 (0.021) | 1 |
| gelu_f64_n1048576 † | — | 21.028 (0.089) | 1 |
| gelu_tanh_f64_n1048576 † | — | 15.758 (0.047) | 1 |
| softmax_f64_n1048576 † | — | 90.999 (0.090) (superseded) | — |
| softmax_contiguous_axis_f64_n1048576 † | contiguous_axis | 88.542 (3.137) | 9 |
| softmax_strided_axis_f64_n1048576 † | strided_axis | 85.978 (0.123) | 9 |
| log_softmax_f64_n1048576 | — | 92.682 (0.106) (superseded) | — |
| log_softmax_contiguous_axis_f64_n1048576 † | contiguous_axis | 90.600 (0.138) | 10 |
| log_softmax_strided_axis_f64_n1048576 † | strided_axis | 88.079 (0.109) | 10 |
| masked_softmax_f64_n1048576 † | — | 116.732 (0.137) (superseded) | — |
| masked_softmax_contiguous_axis_f64_n1048576 † | contiguous_axis | 143.896 (1.386) | 11 |
| masked_softmax_strided_axis_f64_n1048576 † | strided_axis | 141.339 (22.206) | 11 |
| masked_log_softmax_f64_n1048576 | — | 114.632 (0.096) (superseded) | — |
| masked_log_softmax_contiguous_axis_f64_n1048576 † | contiguous_axis | 141.400 (0.164) | 12 |
| masked_log_softmax_strided_axis_f64_n1048576 † | strided_axis | 137.577 (0.173) | 12 |
| layer_norm_f64_n1048576 | — | 87.597 (0.173) (superseded) | — |
| layer_norm_contiguous_axis_f64_n1048576 † | contiguous_axis | 80.750 (0.190) | 10 |
| layer_norm_strided_axis_f64_n1048576 † | strided_axis | 81.261 (0.093) | 10 |
| rms_norm_f64_n1048576 | — | 48.623 (0.117) (superseded) | — |
| rms_norm_contiguous_axis_f64_n1048576 † | contiguous_axis | 43.620 (0.258) | 6 |
| rms_norm_strided_axis_f64_n1048576 † | strided_axis | 44.398 (0.183) | 6 |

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
| masked_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 17 | 19 | 19 | 0 (0) | 0 | 0 |
| masked_softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | 17 | 19 | 19 | 0 (0) | 0 | 0 |
| masked_log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 18 | 20 | 20 | 0 (0) | 0 | 0 |
| masked_log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | 18 | 20 | 20 | 0 (0) | 0 | 0 |
| layer_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 15 | 15 | 15 | 1 (2) | 0 | 1 |
| layer_norm_strided_axis_f64_n1048576 | tenferro-cuda-trace | 15 | 15 | 15 | 1 (2) | 0 | 1 |
| rms_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 9 | 9 | 9 | 1 (2) | 0 | 1 |
| rms_norm_strided_axis_f64_n1048576 | tenferro-cuda-trace | 9 | 9 | 9 | 1 (2) | 0 | 1 |

## Sampling

| Case | Backend | Ops/sample | Samples | Median batch ms | Bytes/op | Copy ratio | Verification error/tolerance |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| gelu_f64_n1048576 | jax-cuda | 4 | 15 | 2.154 | 16777216 | 0.022 | 4.81e-08 |
| gelu_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.485 | 16777216 | 0.800 | 4.899e-08 |
| gelu_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.670 | 16777216 | 0.579 | 4.899e-08 |
| gelu_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.673 | 16777216 | 0.576 | 4.899e-08 |
| gelu_f64_n1048576 | tenferro-cuda-trace | 32 | 15 | 1.024 | 16777216 | 0.379 | 4.899e-08 |
| gelu_tanh_f64_n1048576 | jax-cuda | 4 | 15 | 3.000 | 16777216 | 0.016 | 4.349e-08 |
| gelu_tanh_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.304 | 16777216 | 1.274 | 4.349e-08 |
| gelu_tanh_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.503 | 16777216 | 0.771 | 4.349e-08 |
| gelu_tanh_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.504 | 16777216 | 0.769 | 4.349e-08 |
| gelu_tanh_f64_n1048576 | tenferro-cuda-trace | 32 | 15 | 0.850 | 16777216 | 0.456 | 4.349e-08 |
| layer_norm_contiguous_axis_f64_n1048576 | jax-cuda | 32 | 15 | 3.512 | 16777216 | 0.110 | 3.398e-07 |
| layer_norm_contiguous_axis_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.974 | 16777216 | 0.398 | 3.138e-07 |
| layer_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 2.591 | 16777216 | 0.150 | 2.598e-07 |
| layer_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 2.584 | 16777216 | 0.150 | 2.598e-07 |
| layer_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 8 | 15 | 2.189 | 16777216 | 0.044 | 2.598e-07 |
| layer_norm_strided_axis_f64_n1048576 | jax-cuda | 32 | 15 | 3.568 | 16777216 | 0.109 | 9.901e-07 |
| layer_norm_strided_axis_f64_n1048576 | pytorch-cuda | 32 | 15 | 1.574 | 16777216 | 0.246 | 9.901e-07 |
| layer_norm_strided_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 2.597 | 16777216 | 0.149 | 9.901e-07 |
| layer_norm_strided_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 2.600 | 16777216 | 0.149 | 9.901e-07 |
| layer_norm_strided_axis_f64_n1048576 | tenferro-cuda-trace | 8 | 15 | 2.129 | 16777216 | 0.046 | 9.901e-07 |
| log_softmax_contiguous_axis_f64_n1048576 | jax-cuda | 32 | 15 | 1.526 | 16777216 | 0.254 | 2.377e-07 |
| log_softmax_contiguous_axis_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.428 | 16777216 | 0.905 | 2.377e-07 |
| log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 2.894 | 16777216 | 0.134 | 2.376e-07 |
| log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 2.899 | 16777216 | 0.134 | 2.376e-07 |
| log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 8 | 15 | 2.197 | 16777216 | 0.044 | 2.376e-07 |
| log_softmax_strided_axis_f64_n1048576 | jax-cuda | 32 | 15 | 1.817 | 16777216 | 0.213 | 2.377e-07 |
| log_softmax_strided_axis_f64_n1048576 | pytorch-cuda | 4 | 15 | 3.665 | 16777216 | 0.013 | 0 |
| log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 2.800 | 16777216 | 0.139 | 2.377e-07 |
| log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 2.819 | 16777216 | 0.138 | 2.377e-07 |
| log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | 8 | 15 | 2.129 | 16777216 | 0.046 | 2.377e-07 |
| masked_log_softmax_contiguous_axis_f64_n1048576 | jax-cuda | 32 | 15 | 1.589 | 17825792 | 0.259 | 2.489e-07 |
| masked_log_softmax_contiguous_axis_f64_n1048576 | pytorch-cuda | — | — | — | 17825792 | unavailable | No equivalent stable single PyTorch public masked-softmax operation; masked_fill plus softmax would change the operation contract. |
| masked_log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 16 | 15 | 2.260 | 17825792 | 0.091 | 2.489e-07 |
| masked_log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 16 | 15 | 2.262 | 17825792 | 0.091 | 2.489e-07 |
| masked_log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 8 | 15 | 3.124 | 17825792 | 0.033 | 2.489e-07 |
| masked_log_softmax_strided_axis_f64_n1048576 | jax-cuda | 32 | 15 | 1.796 | 17825792 | 0.229 | 2.49e-07 |
| masked_log_softmax_strided_axis_f64_n1048576 | pytorch-cuda | — | — | — | 17825792 | unavailable | No equivalent stable single PyTorch public masked-softmax operation; masked_fill plus softmax would change the operation contract. |
| masked_log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-direct | 16 | 15 | 2.196 | 17825792 | 0.094 | 4.959e-07 |
| masked_log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-eager | 16 | 15 | 2.201 | 17825792 | 0.094 | 4.959e-07 |
| masked_log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | 8 | 15 | 3.051 | 17825792 | 0.034 | 4.959e-07 |
| masked_softmax_contiguous_axis_f64_n1048576 | jax-cuda | 4 | 15 | 2.400 | 17825792 | 0.021 | 8.659e-10 |
| masked_softmax_contiguous_axis_f64_n1048576 | pytorch-cuda | — | — | — | 17825792 | unavailable | No equivalent stable single PyTorch public masked-softmax operation; masked_fill plus softmax would change the operation contract. |
| masked_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 16 | 15 | 2.300 | 17825792 | 0.090 | 8.659e-10 |
| masked_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 16 | 15 | 2.302 | 17825792 | 0.089 | 8.659e-10 |
| masked_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 8 | 15 | 3.113 | 17825792 | 0.033 | 8.659e-10 |
| masked_softmax_strided_axis_f64_n1048576 | jax-cuda | 4 | 15 | 2.474 | 17825792 | 0.021 | 3.895e-09 |
| masked_softmax_strided_axis_f64_n1048576 | pytorch-cuda | — | — | — | 17825792 | unavailable | No equivalent stable single PyTorch public masked-softmax operation; masked_fill plus softmax would change the operation contract. |
| masked_softmax_strided_axis_f64_n1048576 | tenferro-cuda-direct | 16 | 15 | 2.248 | 17825792 | 0.092 | 4.328e-09 |
| masked_softmax_strided_axis_f64_n1048576 | tenferro-cuda-eager | 16 | 15 | 2.261 | 17825792 | 0.091 | 4.328e-09 |
| masked_softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | 8 | 15 | 3.030 | 17825792 | 0.034 | 4.328e-09 |
| rms_norm_contiguous_axis_f64_n1048576 | jax-cuda | — | — | — | 16777216 | unavailable | No equivalent single public JAX RMS-normalization operation; a composition is not timed as the missing API. |
| rms_norm_contiguous_axis_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.966 | 16777216 | 0.402 | 2.654e-07 |
| rms_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 1.384 | 16777216 | 0.280 | 2.64e-07 |
| rms_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 1.396 | 16777216 | 0.278 | 2.64e-07 |
| rms_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 16 | 15 | 2.433 | 16777216 | 0.080 | 2.64e-07 |
| rms_norm_strided_axis_f64_n1048576 | jax-cuda | — | — | — | 16777216 | unavailable | No equivalent single public JAX RMS-normalization operation; a composition is not timed as the missing API. |
| rms_norm_strided_axis_f64_n1048576 | pytorch-cuda | 32 | 15 | 1.553 | 16777216 | 0.250 | 1.022e-06 |
| rms_norm_strided_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 1.410 | 16777216 | 0.275 | 1.097e-06 |
| rms_norm_strided_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 1.421 | 16777216 | 0.273 | 1.097e-06 |
| rms_norm_strided_axis_f64_n1048576 | tenferro-cuda-trace | 16 | 15 | 2.407 | 16777216 | 0.081 | 1.097e-06 |
| sigmoid_f64_n1048576 | jax-cuda | 32 | 15 | 1.711 | 16777216 | 0.227 | 7.964e-08 |
| sigmoid_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.324 | 16777216 | 1.196 | 7.964e-08 |
| sigmoid_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.541 | 16777216 | 0.717 | 8.044e-08 |
| sigmoid_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.549 | 16777216 | 0.706 | 8.044e-08 |
| sigmoid_f64_n1048576 | tenferro-cuda-trace | 2 | 15 | 0.055 | 16777216 | 0.444 | 8.044e-08 |
| silu_f64_n1048576 | jax-cuda | 32 | 15 | 1.603 | 16777216 | 0.242 | 4.848e-08 |
| silu_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.361 | 16777216 | 1.075 | 4.848e-08 |
| silu_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.549 | 16777216 | 0.706 | 4.912e-08 |
| silu_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.552 | 16777216 | 0.703 | 4.912e-08 |
| silu_f64_n1048576 | tenferro-cuda-trace | 32 | 15 | 0.886 | 16777216 | 0.438 | 4.912e-08 |
| softmax_contiguous_axis_f64_n1048576 | jax-cuda | 8 | 15 | 2.938 | 16777216 | 0.033 | 6.499e-10 |
| softmax_contiguous_axis_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.533 | 16777216 | 0.728 | 8.661e-10 |
| softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 2.834 | 16777216 | 0.137 | 8.661e-10 |
| softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 2.833 | 16777216 | 0.137 | 8.661e-10 |
| softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 8 | 15 | 2.164 | 16777216 | 0.045 | 8.661e-10 |
| softmax_strided_axis_f64_n1048576 | jax-cuda | 8 | 15 | 2.960 | 16777216 | 0.033 | 2.598e-09 |
| softmax_strided_axis_f64_n1048576 | pytorch-cuda | 2 | 15 | 2.849 | 16777216 | 0.009 | 4.333e-10 |
| softmax_strided_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 2.747 | 16777216 | 0.141 | 3.032e-09 |
| softmax_strided_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 2.751 | 16777216 | 0.141 | 3.032e-09 |
| softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | 8 | 15 | 2.098 | 16777216 | 0.046 | 3.032e-09 |
| softplus_f64_n1048576 | jax-cuda | 32 | 15 | 1.453 | 16777216 | 0.267 | 1.467e-07 |
| softplus_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.827 | 16777216 | 0.469 | 1.467e-07 |
| softplus_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.908 | 16777216 | 0.427 | 1.467e-07 |
| softplus_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.910 | 16777216 | 0.426 | 1.467e-07 |
| softplus_f64_n1048576 | tenferro-cuda-trace | 32 | 15 | 1.249 | 16777216 | 0.311 | 1.467e-07 |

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
suite_file: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/data/results/nvidia-gpu/gpu/routine_selection/20261227_013009/gpu_nn.yaml
timestamp: '2026-12-27T01:30:09+00:00'
tenferro_rs:
  path: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/extern/tenferro-rs
  commit: 4a9a7fdca885c1717fdf5a7c7c6246920e796dcd
  dirty: false
  features:
  - cuda
  resolved_path: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/extern/tenferro-rs
harness:
  path: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark
  commit: 0c8169e7625e9095ebaf50d602a8ab9ef00953db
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
  hostname: b1208dcd2193
  os: Linux-6.8.0-149-generic-x86_64-with-glibc2.39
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
    GPU_RUNTIME_SHA256: 6c570aee61e5c65ff784270426de74a90ea9e1222dd17345d99b1792c8aed6b7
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
  device_uuid: GPU-ffe68940-7635-62ad-804a-c6d9eb6979b9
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
  - 0.096251
  - 0.097901
  - 0.097751
  - 0.096201
  - 0.093471
  - 0.101201
  - 0.096941
  - 0.093151
  - 0.09572
  - 0.097881
  - 0.097451
  - 0.094681
  - 0.096661
  - 0.098501
  - 0.097401
  median_ms: 0.096941
  bytes_per_second: 1384530054362.963
  torch_version: 2.11.0+cu128
  cuda_version: '12.8'
  timestamp: '2026-12-27T01:41:55.671720+00:00'
gpu_assignment:
  role: benchmark
  physical_device_index: 0
  device_uuid: GPU-ffe68940-7635-62ad-804a-c6d9eb6979b9
  cuda_visible_devices: GPU-ffe68940-7635-62ad-804a-c6d9eb6979b9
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
    data/results/nvidia-gpu/gpu/nn/20261227_013009/fixtures/manifest.json: 70696ce1f22a68ab2a1c3667be396f9dd0c5a934208926d77ed850a2927d321a
    target/release/benchmark_gpu_public_api: b84e28778d330dd29ff609300472218c6d809c6104b15cce2aa393749cd380bb
  reference_numpy_version: 2.4.2
  measurement_cpu:
    policy: 'disabled (GPU_BENCH_CPU_SELECT unset): arms run on the allocation unpinned'
    arms:
      jax-cuda:
        arm: jax-cuda
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-27T01:42:19Z'
      pytorch-cuda:
        arm: pytorch-cuda
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-27T01:42:11Z'
      tenferro-cuda-direct:
        arm: tenferro-cuda-direct
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-27T01:42:00Z'
      tenferro-cuda-eager:
        arm: tenferro-cuda-eager
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-27T01:42:04Z'
      tenferro-cuda-trace:
        arm: tenferro-cuda-trace
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-27T01:42:07Z'
  compile:
    case_wall_seconds: 15.993
    compiling_processes: 1
    modules_compiled: 5
    compile_time_ms: null
    compile_time_scope: 'not measured: no compile interval was recorded; `compile_modules`
      counts the NVRTC modules and the untimed wall is the case wall'
    untimed_wall_seconds: 0.683
```

## Untimed work over the recorded budget

Each row records the wall clock it spent outside its timed region. These cases spent more than the recorded budget ratio (0.2) there. The threshold has no measured basis, so this is a recorded warning: it does not change a cell, its acceptance or the exit status of the run.

| Case | Backend | Warning |
| --- | --- | --- |
| sigmoid_f64_n1048576 | tenferro-cuda-direct | sigmoid_f64_n1048576 untimed 186.2 ms is 2249% of the 8.3 ms timed region (budget 20%) |
| silu_f64_n1048576 | tenferro-cuda-direct | silu_f64_n1048576 untimed 125.1 ms is 1518% of the 8.2 ms timed region (budget 20%) |
| softplus_f64_n1048576 | tenferro-cuda-direct | softplus_f64_n1048576 untimed 134.1 ms is 984% of the 13.6 ms timed region (budget 20%) |
| gelu_f64_n1048576 | tenferro-cuda-direct | gelu_f64_n1048576 untimed 113.1 ms is 1125% of the 10.1 ms timed region (budget 20%) |
| gelu_tanh_f64_n1048576 | tenferro-cuda-direct | gelu_tanh_f64_n1048576 untimed 124.1 ms is 1644% of the 7.6 ms timed region (budget 20%) |
| softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | softmax_contiguous_axis_f64_n1048576 untimed 138.5 ms is 326% of the 42.5 ms timed region (budget 20%) |
| softmax_strided_axis_f64_n1048576 | tenferro-cuda-direct | softmax_strided_axis_f64_n1048576 untimed 123.1 ms is 299% of the 41.2 ms timed region (budget 20%) |
| log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | log_softmax_contiguous_axis_f64_n1048576 untimed 101.6 ms is 234% of the 43.4 ms timed region (budget 20%) |
| log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-direct | log_softmax_strided_axis_f64_n1048576 untimed 110.7 ms is 264% of the 42.0 ms timed region (budget 20%) |
| masked_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | masked_softmax_contiguous_axis_f64_n1048576 untimed 118.6 ms is 344% of the 34.5 ms timed region (budget 20%) |
| masked_softmax_strided_axis_f64_n1048576 | tenferro-cuda-direct | masked_softmax_strided_axis_f64_n1048576 untimed 117.7 ms is 344% of the 34.2 ms timed region (budget 20%) |
| masked_log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | masked_log_softmax_contiguous_axis_f64_n1048576 untimed 79.4 ms is 234% of the 33.9 ms timed region (budget 20%) |
| masked_log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-direct | masked_log_softmax_strided_axis_f64_n1048576 untimed 91.2 ms is 272% of the 33.5 ms timed region (budget 20%) |
| layer_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | layer_norm_contiguous_axis_f64_n1048576 untimed 118.4 ms is 302% of the 39.2 ms timed region (budget 20%) |
| layer_norm_strided_axis_f64_n1048576 | tenferro-cuda-direct | layer_norm_strided_axis_f64_n1048576 untimed 124.1 ms is 319% of the 39.0 ms timed region (budget 20%) |
| rms_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | rms_norm_contiguous_axis_f64_n1048576 untimed 115.9 ms is 556% of the 20.8 ms timed region (budget 20%) |
| rms_norm_strided_axis_f64_n1048576 | tenferro-cuda-direct | rms_norm_strided_axis_f64_n1048576 untimed 120.0 ms is 567% of the 21.2 ms timed region (budget 20%) |
| sigmoid_f64_n1048576 | tenferro-cuda-eager | sigmoid_f64_n1048576 untimed 172.4 ms is 2093% of the 8.2 ms timed region (budget 20%) |
| silu_f64_n1048576 | tenferro-cuda-eager | silu_f64_n1048576 untimed 88.6 ms is 1072% of the 8.3 ms timed region (budget 20%) |
| softplus_f64_n1048576 | tenferro-cuda-eager | softplus_f64_n1048576 untimed 85.8 ms is 629% of the 13.7 ms timed region (budget 20%) |
| gelu_f64_n1048576 | tenferro-cuda-eager | gelu_f64_n1048576 untimed 91.5 ms is 815% of the 11.2 ms timed region (budget 20%) |
| gelu_tanh_f64_n1048576 | tenferro-cuda-eager | gelu_tanh_f64_n1048576 untimed 84.6 ms is 1117% of the 7.6 ms timed region (budget 20%) |
| softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | softmax_contiguous_axis_f64_n1048576 untimed 169.5 ms is 370% of the 45.8 ms timed region (budget 20%) |
| softmax_strided_axis_f64_n1048576 | tenferro-cuda-eager | softmax_strided_axis_f64_n1048576 untimed 156.5 ms is 378% of the 41.4 ms timed region (budget 20%) |
| log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | log_softmax_contiguous_axis_f64_n1048576 untimed 115.2 ms is 265% of the 43.5 ms timed region (budget 20%) |
| log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-eager | log_softmax_strided_axis_f64_n1048576 untimed 127.5 ms is 301% of the 42.4 ms timed region (budget 20%) |
| masked_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | masked_softmax_contiguous_axis_f64_n1048576 untimed 141.9 ms is 401% of the 35.4 ms timed region (budget 20%) |
| masked_softmax_strided_axis_f64_n1048576 | tenferro-cuda-eager | masked_softmax_strided_axis_f64_n1048576 untimed 126.1 ms is 345% of the 36.5 ms timed region (budget 20%) |
| masked_log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | masked_log_softmax_contiguous_axis_f64_n1048576 untimed 92.1 ms is 271% of the 33.9 ms timed region (budget 20%) |
| masked_log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-eager | masked_log_softmax_strided_axis_f64_n1048576 untimed 103.5 ms is 306% of the 33.8 ms timed region (budget 20%) |
| layer_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | layer_norm_contiguous_axis_f64_n1048576 untimed 130.9 ms is 337% of the 38.9 ms timed region (budget 20%) |
| layer_norm_strided_axis_f64_n1048576 | tenferro-cuda-eager | layer_norm_strided_axis_f64_n1048576 untimed 136.0 ms is 344% of the 39.5 ms timed region (budget 20%) |
| rms_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | rms_norm_contiguous_axis_f64_n1048576 untimed 126.2 ms is 602% of the 21.0 ms timed region (budget 20%) |
| rms_norm_strided_axis_f64_n1048576 | tenferro-cuda-eager | rms_norm_strided_axis_f64_n1048576 untimed 126.5 ms is 585% of the 21.6 ms timed region (budget 20%) |
| sigmoid_f64_n1048576 | tenferro-cuda-trace | sigmoid_f64_n1048576 untimed 152.9 ms is 19170% of the 0.8 ms timed region (budget 20%) |
| silu_f64_n1048576 | tenferro-cuda-trace | silu_f64_n1048576 untimed 91.4 ms is 676% of the 13.5 ms timed region (budget 20%) |
| softplus_f64_n1048576 | tenferro-cuda-trace | softplus_f64_n1048576 untimed 87.5 ms is 468% of the 18.7 ms timed region (budget 20%) |
| gelu_f64_n1048576 | tenferro-cuda-trace | gelu_f64_n1048576 untimed 86.5 ms is 563% of the 15.4 ms timed region (budget 20%) |
| gelu_tanh_f64_n1048576 | tenferro-cuda-trace | gelu_tanh_f64_n1048576 untimed 80.5 ms is 632% of the 12.7 ms timed region (budget 20%) |
| softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | softmax_contiguous_axis_f64_n1048576 untimed 131.7 ms is 400% of the 32.9 ms timed region (budget 20%) |
| softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | softmax_strided_axis_f64_n1048576 untimed 140.0 ms is 436% of the 32.1 ms timed region (budget 20%) |
| log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | log_softmax_contiguous_axis_f64_n1048576 untimed 103.7 ms is 314% of the 33.0 ms timed region (budget 20%) |
| log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | log_softmax_strided_axis_f64_n1048576 untimed 113.2 ms is 353% of the 32.1 ms timed region (budget 20%) |
| masked_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | masked_softmax_contiguous_axis_f64_n1048576 untimed 113.2 ms is 242% of the 46.8 ms timed region (budget 20%) |
| masked_softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | masked_softmax_strided_axis_f64_n1048576 untimed 122.2 ms is 268% of the 45.5 ms timed region (budget 20%) |
| masked_log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | masked_log_softmax_contiguous_axis_f64_n1048576 untimed 82.9 ms is 175% of the 47.3 ms timed region (budget 20%) |
| masked_log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | masked_log_softmax_strided_axis_f64_n1048576 untimed 95.8 ms is 209% of the 45.8 ms timed region (budget 20%) |
| layer_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | layer_norm_contiguous_axis_f64_n1048576 untimed 119.2 ms is 363% of the 32.8 ms timed region (budget 20%) |
| layer_norm_strided_axis_f64_n1048576 | tenferro-cuda-trace | layer_norm_strided_axis_f64_n1048576 untimed 122.2 ms is 383% of the 31.9 ms timed region (budget 20%) |
| rms_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | rms_norm_contiguous_axis_f64_n1048576 untimed 116.7 ms is 320% of the 36.5 ms timed region (budget 20%) |
| rms_norm_strided_axis_f64_n1048576 | tenferro-cuda-trace | rms_norm_strided_axis_f64_n1048576 untimed 123.1 ms is 341% of the 36.1 ms timed region (budget 20%) |
| sigmoid_f64_n1048576 | pytorch-cuda | sigmoid_f64_n1048576 untimed 247.6 ms is 4942% of the 5.0 ms timed region (budget 20%) |
| silu_f64_n1048576 | pytorch-cuda | silu_f64_n1048576 untimed 129.1 ms is 2383% of the 5.4 ms timed region (budget 20%) |
| softplus_f64_n1048576 | pytorch-cuda | softplus_f64_n1048576 untimed 126.7 ms is 1021% of the 12.4 ms timed region (budget 20%) |
| gelu_f64_n1048576 | pytorch-cuda | gelu_f64_n1048576 untimed 137.4 ms is 1890% of the 7.3 ms timed region (budget 20%) |
| gelu_tanh_f64_n1048576 | pytorch-cuda | gelu_tanh_f64_n1048576 untimed 132.9 ms is 2908% of the 4.6 ms timed region (budget 20%) |
| softmax_contiguous_axis_f64_n1048576 | pytorch-cuda | softmax_contiguous_axis_f64_n1048576 untimed 148.9 ms is 1863% of the 8.0 ms timed region (budget 20%) |
| softmax_strided_axis_f64_n1048576 | pytorch-cuda | softmax_strided_axis_f64_n1048576 untimed 141.3 ms is 331% of the 42.7 ms timed region (budget 20%) |
| log_softmax_contiguous_axis_f64_n1048576 | pytorch-cuda | log_softmax_contiguous_axis_f64_n1048576 untimed 125.9 ms is 1958% of the 6.4 ms timed region (budget 20%) |
| log_softmax_strided_axis_f64_n1048576 | pytorch-cuda | log_softmax_strided_axis_f64_n1048576 untimed 153.7 ms is 280% of the 55.0 ms timed region (budget 20%) |
| layer_norm_contiguous_axis_f64_n1048576 | pytorch-cuda | layer_norm_contiguous_axis_f64_n1048576 untimed 149.6 ms is 1023% of the 14.6 ms timed region (budget 20%) |
| layer_norm_strided_axis_f64_n1048576 | pytorch-cuda | layer_norm_strided_axis_f64_n1048576 untimed 86.9 ms is 360% of the 24.1 ms timed region (budget 20%) |
| rms_norm_contiguous_axis_f64_n1048576 | pytorch-cuda | rms_norm_contiguous_axis_f64_n1048576 untimed 141.9 ms is 979% of the 14.5 ms timed region (budget 20%) |
| rms_norm_strided_axis_f64_n1048576 | pytorch-cuda | rms_norm_strided_axis_f64_n1048576 untimed 75.1 ms is 322% of the 23.3 ms timed region (budget 20%) |
| sigmoid_f64_n1048576 | jax-cuda | sigmoid_f64_n1048576 untimed 420.5 ms is 1573% of the 26.7 ms timed region (budget 20%) |
| silu_f64_n1048576 | jax-cuda | silu_f64_n1048576 untimed 216.1 ms is 839% of the 25.8 ms timed region (budget 20%) |
| softplus_f64_n1048576 | jax-cuda | softplus_f64_n1048576 untimed 249.2 ms is 1118% of the 22.3 ms timed region (budget 20%) |
| gelu_f64_n1048576 | jax-cuda | gelu_f64_n1048576 untimed 461.5 ms is 1419% of the 32.5 ms timed region (budget 20%) |
| gelu_tanh_f64_n1048576 | jax-cuda | gelu_tanh_f64_n1048576 untimed 335.6 ms is 726% of the 46.2 ms timed region (budget 20%) |
| softmax_contiguous_axis_f64_n1048576 | jax-cuda | softmax_contiguous_axis_f64_n1048576 untimed 682.3 ms is 1524% of the 44.8 ms timed region (budget 20%) |
| softmax_strided_axis_f64_n1048576 | jax-cuda | softmax_strided_axis_f64_n1048576 untimed 600.5 ms is 1355% of the 44.3 ms timed region (budget 20%) |
| log_softmax_contiguous_axis_f64_n1048576 | jax-cuda | log_softmax_contiguous_axis_f64_n1048576 untimed 278.1 ms is 1197% of the 23.2 ms timed region (budget 20%) |
| log_softmax_strided_axis_f64_n1048576 | jax-cuda | log_softmax_strided_axis_f64_n1048576 untimed 525.8 ms is 1906% of the 27.6 ms timed region (budget 20%) |
| masked_softmax_contiguous_axis_f64_n1048576 | jax-cuda | masked_softmax_contiguous_axis_f64_n1048576 untimed 623.6 ms is 1718% of the 36.3 ms timed region (budget 20%) |
| masked_softmax_strided_axis_f64_n1048576 | jax-cuda | masked_softmax_strided_axis_f64_n1048576 untimed 340.6 ms is 911% of the 37.4 ms timed region (budget 20%) |
| masked_log_softmax_contiguous_axis_f64_n1048576 | jax-cuda | masked_log_softmax_contiguous_axis_f64_n1048576 untimed 289.8 ms is 1212% of the 23.9 ms timed region (budget 20%) |
| masked_log_softmax_strided_axis_f64_n1048576 | jax-cuda | masked_log_softmax_strided_axis_f64_n1048576 untimed 340.1 ms is 1239% of the 27.4 ms timed region (budget 20%) |
| layer_norm_contiguous_axis_f64_n1048576 | jax-cuda | layer_norm_contiguous_axis_f64_n1048576 untimed 260.3 ms is 495% of the 52.6 ms timed region (budget 20%) |
| layer_norm_strided_axis_f64_n1048576 | jax-cuda | layer_norm_strided_axis_f64_n1048576 untimed 354.4 ms is 658% of the 53.9 ms timed region (budget 20%) |
