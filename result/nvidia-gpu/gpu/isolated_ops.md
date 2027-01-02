# gpu/isolated_ops: CUDA public API benchmark

Measured cells: **152**. Unsupported cells: **4**, including **0** numerically verified but timing-excluded cells. Historical cells: **24** (status `superseded`, excluded from the current counts above and listed under Superseded rows). Unsupported and historical cells do not count as measured coverage.

Logical traffic: this run measured a plain device copy of 67108864 bytes at **1416.8 GB/s** on this device. Every record carries the logical bytes the case must move per operation and the ratio of the case's implied rate to that copy rate, in the sampling table below. Logical bytes are the declared array sizes, not device DRAM traffic: a case whose operands stay in cache moves less DRAM than its arrays suggest, so a ratio above 1 is recorded, not rejected.

Raw run: `data/results/nvidia-gpu/gpu/isolated_ops/20270102_082518/`.

Isolated public APIs and explicit unsupported timing contracts. Issue 155.

This run did not compile: no NVRTC module was built in any of its arms. That describes this run only, and does not show that the CUDA artifact cache was warm.

Values are median (IQR) **µs per operation**. Samples time batches of declared operations plus device synchronization; retained output memory is limited to 256 MiB. Batch counts and raw durations are preserved in JSONL.

Cases marked † (**15** of 39) were sampled with a different number of operations per sample on different arms (see Ops/sample in the sampling table). Each value is still per operation, but the arms amortise launch and synchronization over different batch sizes, so a ratio between their columns is approximate and is not presented as a like-for-like comparison.

Setup, input transfers, library/plan initialization, JIT compilation, validation downloads and output destruction are outside timing. Intrinsic output allocation is inside timing; output-reuse rows instead use preallocated destinations across samples. Accumulating destinations are restored from prepared GPU seeds and synchronized before every batch clock, including initialization and calibration. Direct and eager each use one entered session across samples; direct FFT uses cached `FftExecutor`. JAX eager and compiled JIT are separate arms.

All measured output elements are checked against independently generated NumPy/SciPy reference results before and after sampling. Unsupported rows include unavailable APIs and APIs whose internal setup cannot be excluded; these are not performance measurements. Short batches limited by output memory remain identifiable in the sampling table.

Axis-specific cases declare a `layout_class` (`contiguous_axis` or `strided_axis`) in both the case id and the Layout class column (`tenferro-benchmark#626`). Backends are paired by physical memory access pattern in their native layout (column-major `tenferro-*` vs row-major `pytorch-*`/`jax-*`), and both classes are reported as separate rows.

| Case | Layout class | tenferro-cuda-direct | tenferro-cuda-direct launches/op | pytorch-cuda | jax-cuda |
| --- | --- | ---: | ---: | ---: | ---: |
| add_f64_n1048576 † | — | 13.101 (0.581) | 1 | 12.253 (0.119) | 55.386 (2.692) |
| sub_f64_n1048576 | — | 13.305 (0.814) | 1 | 12.465 (0.201) | 54.723 (1.406) |
| mul_f64_n1048576 | — | 12.927 (0.216) | 1 | 12.332 (0.214) | 55.155 (3.636) |
| div_f64_n1048576 | — | 12.931 (0.204) | 1 | 13.479 (0.128) | 50.909 (3.228) |
| rem_f64_n1048576 | — | 12.447 (0.036) | 1 | 12.487 (0.171) | 52.986 (1.598) |
| pow_f64_n1048576 | — | 25.719 (0.042) | 1 | 29.319 (0.075) | 70.833 (3.294) |
| maximum_f64_n1048576 | — | 12.388 (0.047) | 1 | 12.438 (0.108) | 53.791 (1.473) |
| minimum_f64_n1048576 | — | 12.396 (0.044) | 1 | 12.497 (0.209) | 55.334 (2.305) |
| neg_f64_n1048576 | — | 8.702 (0.031) | 1 | 7.876 (0.097) | 53.163 (4.431) |
| abs_f64_n1048576 | — | 8.746 (0.038) | 1 | 8.587 (1.006) | 47.018 (3.930) |
| sign_f64_n1048576 | — | 8.906 (0.054) | 1 | 7.827 (0.047) | 48.992 (2.112) |
| conj_c64_n1048576 | — | 23.902 (0.177) | 1 | 24.132 (0.101) | 47.072 (2.717) |
| exp_f64_n1048576 | — | 9.395 (0.041) | 1 | 8.321 (0.211) | 49.040 (1.010) |
| expm1_f64_n1048576 | — | 10.264 (0.043) | 1 | 9.861 (0.269) | 47.830 (0.721) |
| log_f64_n1048576 | — | 12.114 (0.031) | 1 | 12.590 (0.210) | 49.115 (0.921) |
| log1p_f64_n1048576 † | — | 12.094 (0.017) | 1 | 13.167 (0.120) | 53.381 (1.545) |
| erf_f64_n1048576 | — | 14.069 (0.023) | 1 | 14.436 (0.042) | 67.110 (2.275) |
| sin_f64_n1048576 | — | 10.732 (0.025) | 1 | 11.232 (0.148) | 51.816 (1.819) |
| cos_f64_n1048576 | — | 10.879 (0.067) | 1 | 11.255 (0.221) | 50.727 (2.900) |
| tanh_f64_n1048576 | — | 9.384 (0.039) | 1 | 8.297 (0.050) | 50.942 (0.943) |
| sqrt_f64_n1048576 | — | 9.150 (0.035) | 1 | 7.909 (0.043) | 46.778 (0.956) |
| rsqrt_f64_n1048576 | — | 9.040 (0.024) | 1 | 7.966 (0.043) | 65.914 (1.421) |
| compare_f64_n1048576 † | — | 7.542 (0.022) | 1 | 7.075 (0.052) | 48.101 (0.832) |
| where_select_f64_n1048576 | — | 13.614 (0.069) | 1 | 14.093 (0.136) | 53.363 (1.433) |
| clamp_f64_n1048576 | — | 30.174 (0.074) | 3 | 10.358 (0.085) | 49.952 (2.820) |
| reduce_sum_f64_n1048576 † | — | 14.705 (0.010) (superseded) | — | 7.092 (0.003) (superseded) | 75.960 (1.141) (superseded) |
| reduce_sum_contiguous_axis_f64_n1048576 † | contiguous_axis | 12.785 (0.423) | 2 | 8.713 (0.265) | 91.806 (1.374) |
| reduce_sum_strided_axis_f64_n1048576 † | strided_axis | 14.102 (3.978) | 2 | 13.227 (0.079) | 70.049 (1.239) |
| reduce_prod_f64_n1048576 † | — | 14.675 (0.021) (superseded) | — | 7.173 (0.015) (superseded) | 43.792 (0.837) (superseded) |
| reduce_prod_contiguous_axis_f64_n1048576 † | contiguous_axis | 13.246 (0.195) | 2 | 8.436 (0.198) | 142.089 (24.500) |
| reduce_prod_strided_axis_f64_n1048576 † | strided_axis | 14.080 (0.064) | 2 | 13.409 (0.025) | 130.605 (1.134) |
| reduce_max_f64_n1048576 † | — | 15.630 (0.017) (superseded) | — | 7.301 (0.010) (superseded) | 72.734 (2.290) (superseded) |
| reduce_max_contiguous_axis_f64_n1048576 † | contiguous_axis | 13.538 (0.033) | 2 | 8.758 (0.100) | 131.481 (1.711) |
| reduce_max_strided_axis_f64_n1048576 † | strided_axis | 15.000 (0.011) | 2 | 13.431 (0.042) | 127.014 (2.646) |
| reduce_min_f64_n1048576 † | — | 15.681 (0.019) (superseded) | — | 7.218 (0.015) (superseded) | 76.168 (4.853) (superseded) |
| reduce_min_contiguous_axis_f64_n1048576 † | contiguous_axis | 13.546 (0.023) | 2 | 8.776 (0.083) | 63.235 (1.994) |
| reduce_min_strided_axis_f64_n1048576 † | strided_axis | 15.118 (0.021) | 2 | 13.426 (0.029) | 86.077 (3.335) |
| reduce_sum_squares_f64_n1048576 | — | 14.691 (0.006) (superseded) | — | unsupported (superseded) | unsupported (superseded) |
| reduce_sum_squares_contiguous_axis_f64_n1048576 † | contiguous_axis | 12.850 (0.061) | 2 | unsupported | unsupported |
| reduce_sum_squares_strided_axis_f64_n1048576 † | strided_axis | 14.063 (0.025) | 2 | unsupported | unsupported |
| reduce_mean_f64_n1048576 † | — | 20.595 (0.011) (superseded) | — | 7.080 (0.019) (superseded) | 76.979 (14.570) (superseded) |
| reduce_mean_contiguous_axis_f64_n1048576 † | contiguous_axis | 21.942 (0.258) | 3 | 8.842 (0.058) | 143.134 (2.774) |
| reduce_mean_strided_axis_f64_n1048576 † | strided_axis | 23.773 (0.171) | 3 | 13.266 (0.064) | 77.826 (2.820) |
| scale_real_f64_n1048576 | — | 13.111 (0.021) | 1 | 9.528 (0.077) | 68.544 (1.091) |
| scale_complex_c64_n1048576 | — | 25.820 (0.239) | 1 | 24.579 (0.102) | 67.109 (4.457) |

## API-inclusive eager results

These values include eager dispatch through the `EagerTensor` API and any AD bookkeeping or output wrapping performed by the call.

| Case | Layout class | tenferro-cuda-eager | tenferro-cuda-eager launches/op |
| --- | --- | ---: | ---: |
| add_f64_n1048576 † | — | 16.194 (0.157) | 1 |
| sub_f64_n1048576 | — | 13.313 (0.561) | 1 |
| mul_f64_n1048576 | — | 12.938 (0.285) | 1 |
| div_f64_n1048576 | — | 12.963 (0.537) | 1 |
| rem_f64_n1048576 | — | 12.533 (0.054) | 1 |
| pow_f64_n1048576 | — | 25.815 (0.029) | 1 |
| maximum_f64_n1048576 | — | 12.433 (0.051) | 1 |
| minimum_f64_n1048576 | — | 12.456 (0.050) | 1 |
| neg_f64_n1048576 | — | 8.770 (0.044) | 1 |
| abs_f64_n1048576 | — | 8.811 (0.025) | 1 |
| sign_f64_n1048576 | — | 8.958 (0.026) | 1 |
| conj_c64_n1048576 | — | 23.946 (0.198) | 1 |
| exp_f64_n1048576 | — | 9.446 (0.038) | 1 |
| expm1_f64_n1048576 | — | 10.315 (0.034) | 1 |
| log_f64_n1048576 | — | 12.167 (0.026) | 1 |
| log1p_f64_n1048576 † | — | 13.326 (0.075) | 1 |
| erf_f64_n1048576 | — | 14.133 (0.027) | 1 |
| sin_f64_n1048576 | — | 10.769 (0.036) | 1 |
| cos_f64_n1048576 | — | 10.905 (0.038) | 1 |
| tanh_f64_n1048576 | — | 9.437 (0.023) | 1 |
| sqrt_f64_n1048576 | — | 9.177 (0.046) | 1 |
| rsqrt_f64_n1048576 | — | 9.081 (0.066) | 1 |
| compare_f64_n1048576 † | — | 7.500 (0.012) | 1 |
| where_select_f64_n1048576 | — | 13.707 (0.035) | 1 |
| clamp_f64_n1048576 | — | 44.415 (0.102) | 4 |
| reduce_sum_f64_n1048576 † | — | 14.916 (0.022) (superseded) | — |
| reduce_sum_contiguous_axis_f64_n1048576 † | contiguous_axis | 12.843 (0.025) | 2 |
| reduce_sum_strided_axis_f64_n1048576 † | strided_axis | 14.761 (0.766) | 2 |
| reduce_prod_f64_n1048576 † | — | 14.833 (0.010) (superseded) | — |
| reduce_prod_contiguous_axis_f64_n1048576 † | contiguous_axis | 13.467 (0.163) | 2 |
| reduce_prod_strided_axis_f64_n1048576 † | strided_axis | 14.320 (0.141) | 2 |
| reduce_max_f64_n1048576 † | — | 15.780 (0.023) (superseded) | — |
| reduce_max_contiguous_axis_f64_n1048576 † | contiguous_axis | 15.959 (1.304) | 2 |
| reduce_max_strided_axis_f64_n1048576 † | strided_axis | 20.904 (0.155) | 2 |
| reduce_min_f64_n1048576 † | — | 15.809 (0.017) (superseded) | — |
| reduce_min_contiguous_axis_f64_n1048576 † | contiguous_axis | 17.803 (0.090) | 2 |
| reduce_min_strided_axis_f64_n1048576 † | strided_axis | 21.084 (0.228) | 2 |
| reduce_sum_squares_f64_n1048576 | — | 14.897 (0.014) (superseded) | — |
| reduce_sum_squares_contiguous_axis_f64_n1048576 † | contiguous_axis | 17.781 (0.215) | 2 |
| reduce_sum_squares_strided_axis_f64_n1048576 † | strided_axis | 20.885 (0.130) | 2 |
| reduce_mean_f64_n1048576 † | — | 20.689 (0.017) (superseded) | — |
| reduce_mean_contiguous_axis_f64_n1048576 † | contiguous_axis | 33.687 (0.716) | 3 |
| reduce_mean_strided_axis_f64_n1048576 † | strided_axis | 37.996 (1.292) | 3 |
| scale_real_f64_n1048576 | — | 15.077 (0.425) | 1 |
| scale_complex_c64_n1048576 | — | 26.054 (0.128) | 1 |

## Sampling

| Case | Backend | Ops/sample | Samples | Median batch ms | Bytes/op | Copy ratio | Verification error/tolerance |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| abs_f64_n1048576 | jax-cuda | 32 | 15 | 1.505 | 16777216 | 0.252 | 0 |
| abs_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.275 | 16777216 | 1.379 | 0 |
| abs_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.280 | 16777216 | 1.354 | 0 |
| abs_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.282 | 16777216 | 1.344 | 0 |
| add_f64_n1048576 | jax-cuda | 32 | 15 | 1.772 | 25165824 | 0.321 | 0 |
| add_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.392 | 25165824 | 1.450 | 0 |
| add_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.419 | 25165824 | 1.356 | 0 |
| add_f64_n1048576 | tenferro-cuda-eager | 4 | 15 | 0.065 | 25165824 | 1.097 | 0 |
| clamp_f64_n1048576 | jax-cuda | 32 | 15 | 1.598 | 16777232 | 0.237 | 0 |
| clamp_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.331 | 16777232 | 1.143 | 0 |
| clamp_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.966 | 16777232 | 0.392 | 0 |
| clamp_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 1.421 | 16777232 | 0.267 | 0 |
| compare_f64_n1048576 | jax-cuda | 64 | 15 | 3.078 | 17825792 | 0.262 | 0 |
| compare_f64_n1048576 | pytorch-cuda | 64 | 15 | 0.453 | 17825792 | 1.778 | 0 |
| compare_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 0.483 | 17825792 | 1.668 | 0 |
| compare_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 0.960 | 17825792 | 1.677 | 0 |
| conj_c64_n1048576 | jax-cuda | 16 | 15 | 0.753 | 33554432 | 0.503 | 0 |
| conj_c64_n1048576 | pytorch-cuda | 16 | 15 | 0.386 | 33554432 | 0.981 | 0 |
| conj_c64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.382 | 33554432 | 0.991 | 0 |
| conj_c64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.383 | 33554432 | 0.989 | 0 |
| cos_f64_n1048576 | jax-cuda | 32 | 15 | 1.623 | 16777216 | 0.233 | 5.905e-08 |
| cos_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.360 | 16777216 | 1.052 | 5.905e-08 |
| cos_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.348 | 16777216 | 1.088 | 5.905e-08 |
| cos_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.349 | 16777216 | 1.086 | 5.905e-08 |
| div_f64_n1048576 | jax-cuda | 32 | 15 | 1.629 | 25165824 | 0.349 | 0 |
| div_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.431 | 25165824 | 1.318 | 0 |
| div_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.414 | 25165824 | 1.374 | 0 |
| div_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.415 | 25165824 | 1.370 | 0 |
| erf_f64_n1048576 | jax-cuda | 32 | 15 | 2.148 | 16777216 | 0.176 | 8.536e-08 |
| erf_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.462 | 16777216 | 0.820 | 8.536e-08 |
| erf_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.450 | 16777216 | 0.842 | 8.536e-08 |
| erf_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.452 | 16777216 | 0.838 | 8.536e-08 |
| exp_f64_n1048576 | jax-cuda | 32 | 15 | 1.569 | 16777216 | 0.241 | 1.093e-07 |
| exp_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.266 | 16777216 | 1.423 | 1.093e-07 |
| exp_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.301 | 16777216 | 1.260 | 1.093e-07 |
| exp_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.302 | 16777216 | 1.254 | 1.093e-07 |
| expm1_f64_n1048576 | jax-cuda | 32 | 15 | 1.531 | 16777216 | 0.248 | 7.39e-08 |
| expm1_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.316 | 16777216 | 1.201 | 7.39e-08 |
| expm1_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.328 | 16777216 | 1.154 | 7.39e-08 |
| expm1_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.330 | 16777216 | 1.148 | 7.39e-08 |
| log1p_f64_n1048576 | jax-cuda | 32 | 15 | 1.708 | 16777216 | 0.222 | 1.106e-07 |
| log1p_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.421 | 16777216 | 0.899 | 1.106e-07 |
| log1p_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.387 | 16777216 | 0.979 | 1.106e-07 |
| log1p_f64_n1048576 | tenferro-cuda-eager | 8 | 15 | 0.107 | 16777216 | 0.889 | 1.106e-07 |
| log_f64_n1048576 | jax-cuda | 32 | 15 | 1.572 | 16777216 | 0.241 | 4.308e-08 |
| log_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.403 | 16777216 | 0.941 | 4.308e-08 |
| log_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.388 | 16777216 | 0.978 | 4.308e-08 |
| log_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.389 | 16777216 | 0.973 | 4.308e-08 |
| maximum_f64_n1048576 | jax-cuda | 32 | 15 | 1.721 | 25165824 | 0.330 | 0 |
| maximum_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.398 | 25165824 | 1.428 | 0 |
| maximum_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.396 | 25165824 | 1.434 | 0 |
| maximum_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.398 | 25165824 | 1.429 | 0 |
| minimum_f64_n1048576 | jax-cuda | 32 | 15 | 1.771 | 25165824 | 0.321 | 0 |
| minimum_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.400 | 25165824 | 1.421 | 0 |
| minimum_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.397 | 25165824 | 1.433 | 0 |
| minimum_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.399 | 25165824 | 1.426 | 0 |
| mul_f64_n1048576 | jax-cuda | 32 | 15 | 1.765 | 25165824 | 0.322 | 0 |
| mul_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.395 | 25165824 | 1.440 | 0 |
| mul_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.414 | 25165824 | 1.374 | 0 |
| mul_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.414 | 25165824 | 1.373 | 0 |
| neg_f64_n1048576 | jax-cuda | 32 | 15 | 1.701 | 16777216 | 0.223 | 0 |
| neg_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.252 | 16777216 | 1.503 | 0 |
| neg_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.278 | 16777216 | 1.361 | 0 |
| neg_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.281 | 16777216 | 1.350 | 0 |
| pow_f64_n1048576 | jax-cuda | 32 | 15 | 2.267 | 25165824 | 0.251 | 1.48e-07 |
| pow_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.938 | 25165824 | 0.606 | 1.48e-07 |
| pow_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.823 | 25165824 | 0.691 | 1.48e-07 |
| pow_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.826 | 25165824 | 0.688 | 1.48e-07 |
| reduce_max_contiguous_axis_f64_n1048576 | jax-cuda | 16 | 15 | 2.104 | 8396800 | 0.045 | 0 |
| reduce_max_contiguous_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 2.242 | 8396800 | 0.677 | 0 |
| reduce_max_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.466 | 8396800 | 0.438 | 0 |
| reduce_max_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 4.085 | 8396800 | 0.371 | 0 |
| reduce_max_strided_axis_f64_n1048576 | jax-cuda | 16 | 15 | 2.032 | 8396800 | 0.047 | 0 |
| reduce_max_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.438 | 8396800 | 0.441 | 0 |
| reduce_max_strided_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.840 | 8396800 | 0.395 | 0 |
| reduce_max_strided_axis_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 2.676 | 8396800 | 0.284 | 0 |
| reduce_mean_contiguous_axis_f64_n1048576 | jax-cuda | 16 | 15 | 2.290 | 8396800 | 0.041 | 6.5e-09 |
| reduce_mean_contiguous_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 2.264 | 8396800 | 0.670 | 3.9e-09 |
| reduce_mean_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 2.809 | 8396800 | 0.270 | 4.759e-09 |
| reduce_mean_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 2.156 | 8396800 | 0.176 | 4.759e-09 |
| reduce_mean_strided_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.490 | 8396800 | 0.076 | 5.847e-09 |
| reduce_mean_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.396 | 8396800 | 0.447 | 8.878e-09 |
| reduce_mean_strided_axis_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 3.043 | 8396800 | 0.249 | 7.425e-09 |
| reduce_mean_strided_axis_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 2.432 | 8396800 | 0.156 | 7.425e-09 |
| reduce_min_contiguous_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.024 | 8396800 | 0.094 | 0 |
| reduce_min_contiguous_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 2.247 | 8396800 | 0.675 | 0 |
| reduce_min_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.468 | 8396800 | 0.437 | 0 |
| reduce_min_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 2.279 | 8396800 | 0.333 | 0 |
| reduce_min_strided_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.754 | 8396800 | 0.069 | 0 |
| reduce_min_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.437 | 8396800 | 0.441 | 0 |
| reduce_min_strided_axis_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 1.935 | 8396800 | 0.392 | 0 |
| reduce_min_strided_axis_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 2.699 | 8396800 | 0.281 | 0 |
| reduce_prod_contiguous_axis_f64_n1048576 | jax-cuda | 16 | 15 | 2.273 | 8396800 | 0.042 | 4.436e-06 |
| reduce_prod_contiguous_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 2.160 | 8396800 | 0.703 | 4.216e-06 |
| reduce_prod_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 1.696 | 8396800 | 0.447 | 3.55e-06 |
| reduce_prod_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.448 | 8396800 | 0.440 | 3.55e-06 |
| reduce_prod_strided_axis_f64_n1048576 | jax-cuda | 16 | 15 | 2.090 | 8396800 | 0.045 | 3.611e-06 |
| reduce_prod_strided_axis_f64_n1048576 | pytorch-cuda | 64 | 15 | 0.858 | 8396800 | 0.442 | 4.721e-06 |
| reduce_prod_strided_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.605 | 8396800 | 0.421 | 4.326e-06 |
| reduce_prod_strided_axis_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 1.833 | 8396800 | 0.414 | 4.326e-06 |
| reduce_sum_contiguous_axis_f64_n1048576 | jax-cuda | 16 | 15 | 1.469 | 8396800 | 0.065 | 4.449e-06 |
| reduce_sum_contiguous_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 2.230 | 8396800 | 0.680 | 2.961e-06 |
| reduce_sum_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.273 | 8396800 | 0.464 | 3.92e-06 |
| reduce_sum_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.288 | 8396800 | 0.461 | 3.92e-06 |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | jax-cuda | — | — | — | 8396800 | unavailable | No equivalent single axis-wise sum-of-squares API; multiplying then reducing is not used as a synthetic reference arm. |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | pytorch-cuda | — | — | — | 8396800 | unavailable | No equivalent single axis-wise sum-of-squares API; multiplying then reducing is not used as a synthetic reference arm. |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.290 | 8396800 | 0.461 | 3.293e-07 |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 2.276 | 8396800 | 0.333 | 3.293e-07 |
| reduce_sum_squares_strided_axis_f64_n1048576 | jax-cuda | — | — | — | 8396800 | unavailable | No equivalent single axis-wise sum-of-squares API; multiplying then reducing is not used as a synthetic reference arm. |
| reduce_sum_squares_strided_axis_f64_n1048576 | pytorch-cuda | — | — | — | 8396800 | unavailable | No equivalent single axis-wise sum-of-squares API; multiplying then reducing is not used as a synthetic reference arm. |
| reduce_sum_squares_strided_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.600 | 8396800 | 0.421 | 3.123e-06 |
| reduce_sum_squares_strided_axis_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 2.673 | 8396800 | 0.284 | 3.123e-06 |
| reduce_sum_strided_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.242 | 8396800 | 0.085 | 4.807e-06 |
| reduce_sum_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.386 | 8396800 | 0.448 | 7.036e-06 |
| reduce_sum_strided_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.610 | 8396800 | 0.420 | 6.393e-06 |
| reduce_sum_strided_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.779 | 8396800 | 0.402 | 6.393e-06 |
| rem_f64_n1048576 | jax-cuda | 32 | 15 | 1.696 | 25165824 | 0.335 | 0 |
| rem_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.400 | 25165824 | 1.422 | 0 |
| rem_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.398 | 25165824 | 1.427 | 0 |
| rem_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.401 | 25165824 | 1.417 | 0 |
| rsqrt_f64_n1048576 | jax-cuda | 32 | 15 | 2.109 | 16777216 | 0.180 | 6.504e-08 |
| rsqrt_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.255 | 16777216 | 1.487 | 6.504e-08 |
| rsqrt_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.289 | 16777216 | 1.310 | 6.504e-08 |
| rsqrt_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.291 | 16777216 | 1.304 | 6.504e-08 |
| scale_complex_c64_n1048576 | jax-cuda | 16 | 15 | 1.074 | 33554448 | 0.353 | 4.129e-08 |
| scale_complex_c64_n1048576 | pytorch-cuda | 16 | 15 | 0.393 | 33554448 | 0.964 | 0 |
| scale_complex_c64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.413 | 33554448 | 0.917 | 4.129e-08 |
| scale_complex_c64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.417 | 33554448 | 0.909 | 4.129e-08 |
| scale_real_f64_n1048576 | jax-cuda | 32 | 15 | 2.193 | 16777224 | 0.173 | 0 |
| scale_real_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.305 | 16777224 | 1.243 | 0 |
| scale_real_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.420 | 16777224 | 0.903 | 0 |
| scale_real_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.482 | 16777224 | 0.785 | 0 |
| sign_f64_n1048576 | jax-cuda | 32 | 15 | 1.568 | 16777216 | 0.242 | 0 |
| sign_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.250 | 16777216 | 1.513 | 0 |
| sign_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.285 | 16777216 | 1.330 | 0 |
| sign_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.287 | 16777216 | 1.322 | 0 |
| sin_f64_n1048576 | jax-cuda | 32 | 15 | 1.658 | 16777216 | 0.229 | 4.153e-08 |
| sin_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.359 | 16777216 | 1.054 | 4.153e-08 |
| sin_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.343 | 16777216 | 1.103 | 4.153e-08 |
| sin_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.345 | 16777216 | 1.100 | 4.153e-08 |
| sqrt_f64_n1048576 | jax-cuda | 32 | 15 | 1.497 | 16777216 | 0.253 | 0 |
| sqrt_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.253 | 16777216 | 1.497 | 0 |
| sqrt_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.293 | 16777216 | 1.294 | 0 |
| sqrt_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.294 | 16777216 | 1.290 | 0 |
| sub_f64_n1048576 | jax-cuda | 32 | 15 | 1.751 | 25165824 | 0.325 | 0 |
| sub_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.399 | 25165824 | 1.425 | 0 |
| sub_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.426 | 25165824 | 1.335 | 0 |
| sub_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.426 | 25165824 | 1.334 | 0 |
| tanh_f64_n1048576 | jax-cuda | 32 | 15 | 1.630 | 16777216 | 0.232 | 4.437e-08 |
| tanh_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.266 | 16777216 | 1.427 | 4.437e-08 |
| tanh_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.300 | 16777216 | 1.262 | 4.437e-08 |
| tanh_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.302 | 16777216 | 1.255 | 4.437e-08 |
| where_select_f64_n1048576 | jax-cuda | 32 | 15 | 1.708 | 26214400 | 0.347 | 0 |
| where_select_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.451 | 26214400 | 1.313 | 0 |
| where_select_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.436 | 26214400 | 1.359 | 0 |
| where_select_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.439 | 26214400 | 1.350 | 0 |

## Superseded rows

The following legacy axis-specific rows are preserved with their original recorded values for historical traceability, marked `superseded` (`benchmarks/superseded-rows.yaml`). Do not read ratios across backends from these rows; use the `contiguous_axis` and `strided_axis` replacement rows instead.

- `reduce_max_f64_n1048576` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `reduce_max_contiguous_axis_f64_n1048576`, `reduce_max_strided_axis_f64_n1048576`.
- `reduce_mean_f64_n1048576` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `reduce_mean_contiguous_axis_f64_n1048576`, `reduce_mean_strided_axis_f64_n1048576`.
- `reduce_min_f64_n1048576` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `reduce_min_contiguous_axis_f64_n1048576`, `reduce_min_strided_axis_f64_n1048576`.
- `reduce_prod_f64_n1048576` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `reduce_prod_contiguous_axis_f64_n1048576`, `reduce_prod_strided_axis_f64_n1048576`.
- `reduce_sum_f64_n1048576` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `reduce_sum_contiguous_axis_f64_n1048576`, `reduce_sum_strided_axis_f64_n1048576`.
- `reduce_sum_squares_f64_n1048576` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `reduce_sum_squares_contiguous_axis_f64_n1048576`, `reduce_sum_squares_strided_axis_f64_n1048576`.

## Run metadata

```yaml
schema_version: 1
target_profile: nvidia-gpu
suite_id: gpu/isolated_ops
suite_file: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/data/results/nvidia-gpu/gpu/routine_selection/20270102_082518/gpu_isolated_ops.yaml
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
    reduce_max_contiguous_axis_f64_n1048576: contiguous_axis
    reduce_max_strided_axis_f64_n1048576: strided_axis
    reduce_mean_contiguous_axis_f64_n1048576: contiguous_axis
    reduce_mean_strided_axis_f64_n1048576: strided_axis
    reduce_min_contiguous_axis_f64_n1048576: contiguous_axis
    reduce_min_strided_axis_f64_n1048576: strided_axis
    reduce_prod_contiguous_axis_f64_n1048576: contiguous_axis
    reduce_prod_strided_axis_f64_n1048576: strided_axis
    reduce_sum_contiguous_axis_f64_n1048576: contiguous_axis
    reduce_sum_squares_contiguous_axis_f64_n1048576: contiguous_axis
    reduce_sum_squares_strided_axis_f64_n1048576: strided_axis
    reduce_sum_strided_axis_f64_n1048576: strided_axis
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
  - 0.094668
  - 0.094739
  - 0.094876
  - 0.094581
  - 0.094578
  - 0.094642
  - 0.094134
  - 0.095295
  - 0.0956
  - 0.094663
  - 0.095358
  - 0.094623
  - 0.095354
  - 0.095249
  - 0.09473
  median_ms: 0.09473
  bytes_per_second: 1416845012139.7656
  torch_version: 2.11.0+cu128
  cuda_version: '12.8'
  timestamp: '2027-01-02T08:41:32.075131+00:00'
gpu_assignment:
  role: benchmark
  physical_device_index: 0
  device_uuid: GPU-2f32ebac-c886-c5af-af82-3b822d285b0b
  cuda_visible_devices: GPU-2f32ebac-c886-c5af-af82-3b822d285b0b
  process_device_ordinal: 0
  verification_only: false
collection:
  command: BENCHMARK_TARGET_PROFILE=nvidia-gpu GPU_BENCH_DEVICE=0 BENCH_RUNS=15 BENCH_WARMUPS=3
    ./scripts/run_gpu_public_api.sh isolated_ops
  devcontainer_config: .devcontainer/cuda/devcontainer.json
  expected_cases: 39
  selected_cases: 39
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
    data/results/nvidia-gpu/gpu/isolated_ops/20270102_082518/fixtures/manifest.json: eb59c5ecac3a5e0aa330c15d684ff9227f43c48c88f4626844be7f1f32d9f74f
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
        finished_at: '2027-01-02T08:42:04Z'
      pytorch-cuda:
        arm: pytorch-cuda
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2027-01-02T08:41:53Z'
      tenferro-cuda-direct:
        arm: tenferro-cuda-direct
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2027-01-02T08:41:40Z'
      tenferro-cuda-eager:
        arm: tenferro-cuda-eager
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2027-01-02T08:41:45Z'
  compile:
    case_wall_seconds: 22.681
    compiling_processes: 0
    modules_compiled: 0
    compile_time_ms: null
    compile_time_scope: 'not measured: no compile interval was recorded; `compile_modules`
      counts the NVRTC modules and the untimed wall is the case wall'
    untimed_wall_seconds: 0.0
```

## Untimed work over the recorded budget

Each row records the wall clock it spent outside its timed region. These cases spent more than the recorded budget ratio (0.2) there. The threshold has no measured basis, so this is a recorded warning: it does not change a cell, its acceptance or the exit status of the run.

| Case | Backend | Warning |
| --- | --- | --- |
| add_f64_n1048576 | tenferro-cuda-direct | add_f64_n1048576 untimed 144.7 ms is 2285% of the 6.3 ms timed region (budget 20%) |
| sub_f64_n1048576 | tenferro-cuda-direct | sub_f64_n1048576 untimed 88.3 ms is 1377% of the 6.4 ms timed region (budget 20%) |
| mul_f64_n1048576 | tenferro-cuda-direct | mul_f64_n1048576 untimed 97.3 ms is 1568% of the 6.2 ms timed region (budget 20%) |
| div_f64_n1048576 | tenferro-cuda-direct | div_f64_n1048576 untimed 98.1 ms is 1575% of the 6.2 ms timed region (budget 20%) |
| rem_f64_n1048576 | tenferro-cuda-direct | rem_f64_n1048576 untimed 104.7 ms is 1751% of the 6.0 ms timed region (budget 20%) |
| pow_f64_n1048576 | tenferro-cuda-direct | pow_f64_n1048576 untimed 93.3 ms is 756% of the 12.3 ms timed region (budget 20%) |
| maximum_f64_n1048576 | tenferro-cuda-direct | maximum_f64_n1048576 untimed 116.7 ms is 1963% of the 5.9 ms timed region (budget 20%) |
| minimum_f64_n1048576 | tenferro-cuda-direct | minimum_f64_n1048576 untimed 105.2 ms is 1768% of the 6.0 ms timed region (budget 20%) |
| neg_f64_n1048576 | tenferro-cuda-direct | neg_f64_n1048576 untimed 98.1 ms is 2343% of the 4.2 ms timed region (budget 20%) |
| abs_f64_n1048576 | tenferro-cuda-direct | abs_f64_n1048576 untimed 84.8 ms is 2021% of the 4.2 ms timed region (budget 20%) |
| sign_f64_n1048576 | tenferro-cuda-direct | sign_f64_n1048576 untimed 82.6 ms is 1932% of the 4.3 ms timed region (budget 20%) |
| conj_c64_n1048576 | tenferro-cuda-direct | conj_c64_n1048576 untimed 132.0 ms is 2299% of the 5.7 ms timed region (budget 20%) |
| exp_f64_n1048576 | tenferro-cuda-direct | exp_f64_n1048576 untimed 93.3 ms is 2067% of the 4.5 ms timed region (budget 20%) |
| expm1_f64_n1048576 | tenferro-cuda-direct | expm1_f64_n1048576 untimed 83.6 ms is 1699% of the 4.9 ms timed region (budget 20%) |
| log_f64_n1048576 | tenferro-cuda-direct | log_f64_n1048576 untimed 81.0 ms is 1387% of the 5.8 ms timed region (budget 20%) |
| log1p_f64_n1048576 | tenferro-cuda-direct | log1p_f64_n1048576 untimed 87.8 ms is 1508% of the 5.8 ms timed region (budget 20%) |
| erf_f64_n1048576 | tenferro-cuda-direct | erf_f64_n1048576 untimed 100.3 ms is 1485% of the 6.8 ms timed region (budget 20%) |
| sin_f64_n1048576 | tenferro-cuda-direct | sin_f64_n1048576 untimed 82.9 ms is 1609% of the 5.2 ms timed region (budget 20%) |
| cos_f64_n1048576 | tenferro-cuda-direct | cos_f64_n1048576 untimed 83.9 ms is 1595% of the 5.3 ms timed region (budget 20%) |
| tanh_f64_n1048576 | tenferro-cuda-direct | tanh_f64_n1048576 untimed 87.3 ms is 1938% of the 4.5 ms timed region (budget 20%) |
| sqrt_f64_n1048576 | tenferro-cuda-direct | sqrt_f64_n1048576 untimed 81.2 ms is 1850% of the 4.4 ms timed region (budget 20%) |
| rsqrt_f64_n1048576 | tenferro-cuda-direct | rsqrt_f64_n1048576 untimed 95.9 ms is 2209% of the 4.3 ms timed region (budget 20%) |
| compare_f64_n1048576 | tenferro-cuda-direct | compare_f64_n1048576 untimed 60.5 ms is 836% of the 7.2 ms timed region (budget 20%) |
| where_select_f64_n1048576 | tenferro-cuda-direct | where_select_f64_n1048576 untimed 99.7 ms is 1524% of the 6.5 ms timed region (budget 20%) |
| clamp_f64_n1048576 | tenferro-cuda-direct | clamp_f64_n1048576 untimed 104.2 ms is 719% of the 14.5 ms timed region (budget 20%) |
| reduce_sum_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_sum_contiguous_axis_f64_n1048576 untimed 37.7 ms is 76% of the 49.5 ms timed region (budget 20%) |
| reduce_sum_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_sum_strided_axis_f64_n1048576 untimed 37.1 ms is 62% of the 59.8 ms timed region (budget 20%) |
| reduce_prod_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_prod_contiguous_axis_f64_n1048576 untimed 32.3 ms is 121% of the 26.7 ms timed region (budget 20%) |
| reduce_prod_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_prod_strided_axis_f64_n1048576 untimed 38.2 ms is 68% of the 56.5 ms timed region (budget 20%) |
| reduce_max_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_max_contiguous_axis_f64_n1048576 untimed 39.3 ms is 76% of the 52.0 ms timed region (budget 20%) |
| reduce_max_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_max_strided_axis_f64_n1048576 untimed 37.3 ms is 65% of the 57.7 ms timed region (budget 20%) |
| reduce_min_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_min_contiguous_axis_f64_n1048576 untimed 35.3 ms is 68% of the 52.1 ms timed region (budget 20%) |
| reduce_min_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_min_strided_axis_f64_n1048576 untimed 29.7 ms is 102% of the 29.0 ms timed region (budget 20%) |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_sum_squares_contiguous_axis_f64_n1048576 untimed 33.8 ms is 68% of the 49.6 ms timed region (budget 20%) |
| reduce_sum_squares_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_sum_squares_strided_axis_f64_n1048576 untimed 38.8 ms is 71% of the 54.4 ms timed region (budget 20%) |
| reduce_mean_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_mean_contiguous_axis_f64_n1048576 untimed 35.0 ms is 82% of the 42.5 ms timed region (budget 20%) |
| reduce_mean_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_mean_strided_axis_f64_n1048576 untimed 31.5 ms is 68% of the 46.0 ms timed region (budget 20%) |
| scale_real_f64_n1048576 | tenferro-cuda-direct | scale_real_f64_n1048576 untimed 84.4 ms is 1341% of the 6.3 ms timed region (budget 20%) |
| scale_complex_c64_n1048576 | tenferro-cuda-direct | scale_complex_c64_n1048576 untimed 150.7 ms is 2430% of the 6.2 ms timed region (budget 20%) |
| add_f64_n1048576 | tenferro-cuda-eager | add_f64_n1048576 untimed 187.4 ms is 19129% of the 1.0 ms timed region (budget 20%) |
| sub_f64_n1048576 | tenferro-cuda-eager | sub_f64_n1048576 untimed 110.4 ms is 1720% of the 6.4 ms timed region (budget 20%) |
| mul_f64_n1048576 | tenferro-cuda-eager | mul_f64_n1048576 untimed 102.5 ms is 1629% of the 6.3 ms timed region (budget 20%) |
| div_f64_n1048576 | tenferro-cuda-eager | div_f64_n1048576 untimed 118.5 ms is 1884% of the 6.3 ms timed region (budget 20%) |
| rem_f64_n1048576 | tenferro-cuda-eager | rem_f64_n1048576 untimed 118.9 ms is 1974% of the 6.0 ms timed region (budget 20%) |
| pow_f64_n1048576 | tenferro-cuda-eager | pow_f64_n1048576 untimed 104.3 ms is 842% of the 12.4 ms timed region (budget 20%) |
| maximum_f64_n1048576 | tenferro-cuda-eager | maximum_f64_n1048576 untimed 109.4 ms is 1831% of the 6.0 ms timed region (budget 20%) |
| minimum_f64_n1048576 | tenferro-cuda-eager | minimum_f64_n1048576 untimed 108.9 ms is 1821% of the 6.0 ms timed region (budget 20%) |
| neg_f64_n1048576 | tenferro-cuda-eager | neg_f64_n1048576 untimed 99.9 ms is 2365% of the 4.2 ms timed region (budget 20%) |
| abs_f64_n1048576 | tenferro-cuda-eager | abs_f64_n1048576 untimed 84.5 ms is 1997% of the 4.2 ms timed region (budget 20%) |
| sign_f64_n1048576 | tenferro-cuda-eager | sign_f64_n1048576 untimed 83.9 ms is 1953% of the 4.3 ms timed region (budget 20%) |
| conj_c64_n1048576 | tenferro-cuda-eager | conj_c64_n1048576 untimed 139.3 ms is 2420% of the 5.8 ms timed region (budget 20%) |
| exp_f64_n1048576 | tenferro-cuda-eager | exp_f64_n1048576 untimed 96.7 ms is 2124% of the 4.6 ms timed region (budget 20%) |
| expm1_f64_n1048576 | tenferro-cuda-eager | expm1_f64_n1048576 untimed 89.8 ms is 1813% of the 5.0 ms timed region (budget 20%) |
| log_f64_n1048576 | tenferro-cuda-eager | log_f64_n1048576 untimed 86.7 ms is 1482% of the 5.9 ms timed region (budget 20%) |
| log1p_f64_n1048576 | tenferro-cuda-eager | log1p_f64_n1048576 untimed 99.0 ms is 6022% of the 1.6 ms timed region (budget 20%) |
| erf_f64_n1048576 | tenferro-cuda-eager | erf_f64_n1048576 untimed 112.4 ms is 1534% of the 7.3 ms timed region (budget 20%) |
| sin_f64_n1048576 | tenferro-cuda-eager | sin_f64_n1048576 untimed 83.9 ms is 1623% of the 5.2 ms timed region (budget 20%) |
| cos_f64_n1048576 | tenferro-cuda-eager | cos_f64_n1048576 untimed 85.3 ms is 1628% of the 5.2 ms timed region (budget 20%) |
| tanh_f64_n1048576 | tenferro-cuda-eager | tanh_f64_n1048576 untimed 90.5 ms is 1999% of the 4.5 ms timed region (budget 20%) |
| sqrt_f64_n1048576 | tenferro-cuda-eager | sqrt_f64_n1048576 untimed 83.1 ms is 1886% of the 4.4 ms timed region (budget 20%) |
| rsqrt_f64_n1048576 | tenferro-cuda-eager | rsqrt_f64_n1048576 untimed 95.0 ms is 2179% of the 4.4 ms timed region (budget 20%) |
| compare_f64_n1048576 | tenferro-cuda-eager | compare_f64_n1048576 untimed 65.9 ms is 457% of the 14.4 ms timed region (budget 20%) |
| where_select_f64_n1048576 | tenferro-cuda-eager | where_select_f64_n1048576 untimed 105.5 ms is 1602% of the 6.6 ms timed region (budget 20%) |
| clamp_f64_n1048576 | tenferro-cuda-eager | clamp_f64_n1048576 untimed 108.6 ms is 509% of the 21.3 ms timed region (budget 20%) |
| reduce_sum_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_sum_contiguous_axis_f64_n1048576 untimed 48.0 ms is 97% of the 49.5 ms timed region (budget 20%) |
| reduce_sum_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_sum_strided_axis_f64_n1048576 untimed 50.2 ms is 88% of the 56.9 ms timed region (budget 20%) |
| reduce_prod_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_prod_contiguous_axis_f64_n1048576 untimed 45.5 ms is 88% of the 51.9 ms timed region (budget 20%) |
| reduce_prod_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_prod_strided_axis_f64_n1048576 untimed 42.6 ms is 154% of the 27.7 ms timed region (budget 20%) |
| reduce_max_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_max_contiguous_axis_f64_n1048576 untimed 54.3 ms is 88% of the 62.0 ms timed region (budget 20%) |
| reduce_max_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_max_strided_axis_f64_n1048576 untimed 43.9 ms is 108% of the 40.6 ms timed region (budget 20%) |
| reduce_min_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_min_contiguous_axis_f64_n1048576 untimed 40.3 ms is 116% of the 34.6 ms timed region (budget 20%) |
| reduce_min_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_min_strided_axis_f64_n1048576 untimed 46.0 ms is 113% of the 40.7 ms timed region (budget 20%) |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_sum_squares_contiguous_axis_f64_n1048576 untimed 46.9 ms is 136% of the 34.4 ms timed region (budget 20%) |
| reduce_sum_squares_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_sum_squares_strided_axis_f64_n1048576 untimed 45.9 ms is 113% of the 40.7 ms timed region (budget 20%) |
| reduce_mean_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_mean_contiguous_axis_f64_n1048576 untimed 39.5 ms is 120% of the 32.8 ms timed region (budget 20%) |
| reduce_mean_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_mean_strided_axis_f64_n1048576 untimed 47.5 ms is 129% of the 36.8 ms timed region (budget 20%) |
| scale_real_f64_n1048576 | tenferro-cuda-eager | scale_real_f64_n1048576 untimed 100.2 ms is 1382% of the 7.3 ms timed region (budget 20%) |
| scale_complex_c64_n1048576 | tenferro-cuda-eager | scale_complex_c64_n1048576 untimed 151.9 ms is 2430% of the 6.2 ms timed region (budget 20%) |
| add_f64_n1048576 | pytorch-cuda | add_f64_n1048576 untimed 258.7 ms is 4403% of the 5.9 ms timed region (budget 20%) |
| sub_f64_n1048576 | pytorch-cuda | sub_f64_n1048576 untimed 134.4 ms is 2232% of the 6.0 ms timed region (budget 20%) |
| mul_f64_n1048576 | pytorch-cuda | mul_f64_n1048576 untimed 132.5 ms is 2239% of the 5.9 ms timed region (budget 20%) |
| div_f64_n1048576 | pytorch-cuda | div_f64_n1048576 untimed 130.7 ms is 2020% of the 6.5 ms timed region (budget 20%) |
| rem_f64_n1048576 | pytorch-cuda | rem_f64_n1048576 untimed 142.8 ms is 2387% of the 6.0 ms timed region (budget 20%) |
| pow_f64_n1048576 | pytorch-cuda | pow_f64_n1048576 untimed 150.4 ms is 1067% of the 14.1 ms timed region (budget 20%) |
| maximum_f64_n1048576 | pytorch-cuda | maximum_f64_n1048576 untimed 141.4 ms is 2374% of the 6.0 ms timed region (budget 20%) |
| minimum_f64_n1048576 | pytorch-cuda | minimum_f64_n1048576 untimed 117.4 ms is 1938% of the 6.1 ms timed region (budget 20%) |
| neg_f64_n1048576 | pytorch-cuda | neg_f64_n1048576 untimed 125.0 ms is 3262% of the 3.8 ms timed region (budget 20%) |
| abs_f64_n1048576 | pytorch-cuda | abs_f64_n1048576 untimed 118.9 ms is 2752% of the 4.3 ms timed region (budget 20%) |
| sign_f64_n1048576 | pytorch-cuda | sign_f64_n1048576 untimed 129.7 ms is 3443% of the 3.8 ms timed region (budget 20%) |
| conj_c64_n1048576 | pytorch-cuda | conj_c64_n1048576 untimed 167.3 ms is 2887% of the 5.8 ms timed region (budget 20%) |
| exp_f64_n1048576 | pytorch-cuda | exp_f64_n1048576 untimed 134.9 ms is 3284% of the 4.1 ms timed region (budget 20%) |
| expm1_f64_n1048576 | pytorch-cuda | expm1_f64_n1048576 untimed 116.3 ms is 2433% of the 4.8 ms timed region (budget 20%) |
| log_f64_n1048576 | pytorch-cuda | log_f64_n1048576 untimed 118.6 ms is 1950% of the 6.1 ms timed region (budget 20%) |
| log1p_f64_n1048576 | pytorch-cuda | log1p_f64_n1048576 untimed 122.6 ms is 1934% of the 6.3 ms timed region (budget 20%) |
| erf_f64_n1048576 | pytorch-cuda | erf_f64_n1048576 untimed 125.0 ms is 1190% of the 10.5 ms timed region (budget 20%) |
| sin_f64_n1048576 | pytorch-cuda | sin_f64_n1048576 untimed 119.9 ms is 2211% of the 5.4 ms timed region (budget 20%) |
| cos_f64_n1048576 | pytorch-cuda | cos_f64_n1048576 untimed 122.4 ms is 2252% of the 5.4 ms timed region (budget 20%) |
| tanh_f64_n1048576 | pytorch-cuda | tanh_f64_n1048576 untimed 121.1 ms is 3040% of the 4.0 ms timed region (budget 20%) |
| sqrt_f64_n1048576 | pytorch-cuda | sqrt_f64_n1048576 untimed 116.0 ms is 3054% of the 3.8 ms timed region (budget 20%) |
| rsqrt_f64_n1048576 | pytorch-cuda | rsqrt_f64_n1048576 untimed 112.6 ms is 2947% of the 3.8 ms timed region (budget 20%) |
| compare_f64_n1048576 | pytorch-cuda | compare_f64_n1048576 untimed 117.1 ms is 1716% of the 6.8 ms timed region (budget 20%) |
| where_select_f64_n1048576 | pytorch-cuda | where_select_f64_n1048576 untimed 146.2 ms is 2161% of the 6.8 ms timed region (budget 20%) |
| clamp_f64_n1048576 | pytorch-cuda | clamp_f64_n1048576 untimed 114.9 ms is 2303% of the 5.0 ms timed region (budget 20%) |
| reduce_sum_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_sum_contiguous_axis_f64_n1048576 untimed 32.0 ms is 95% of the 33.8 ms timed region (budget 20%) |
| reduce_sum_strided_axis_f64_n1048576 | pytorch-cuda | reduce_sum_strided_axis_f64_n1048576 untimed 21.2 ms is 42% of the 51.0 ms timed region (budget 20%) |
| reduce_prod_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_prod_contiguous_axis_f64_n1048576 untimed 19.0 ms is 58% of the 32.8 ms timed region (budget 20%) |
| reduce_prod_strided_axis_f64_n1048576 | pytorch-cuda | reduce_prod_strided_axis_f64_n1048576 untimed 931.5 ms is 7227% of the 12.9 ms timed region (budget 20%) |
| reduce_max_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_max_contiguous_axis_f64_n1048576 untimed 21.6 ms is 64% of the 33.7 ms timed region (budget 20%) |
| reduce_max_strided_axis_f64_n1048576 | pytorch-cuda | reduce_max_strided_axis_f64_n1048576 untimed 18.9 ms is 36% of the 52.2 ms timed region (budget 20%) |
| reduce_min_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_min_contiguous_axis_f64_n1048576 untimed 19.3 ms is 57% of the 33.8 ms timed region (budget 20%) |
| reduce_min_strided_axis_f64_n1048576 | pytorch-cuda | reduce_min_strided_axis_f64_n1048576 untimed 20.7 ms is 40% of the 51.7 ms timed region (budget 20%) |
| reduce_mean_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_mean_contiguous_axis_f64_n1048576 untimed 18.4 ms is 54% of the 34.0 ms timed region (budget 20%) |
| reduce_mean_strided_axis_f64_n1048576 | pytorch-cuda | reduce_mean_strided_axis_f64_n1048576 untimed 20.2 ms is 40% of the 51.0 ms timed region (budget 20%) |
| scale_real_f64_n1048576 | pytorch-cuda | scale_real_f64_n1048576 untimed 129.3 ms is 2824% of the 4.6 ms timed region (budget 20%) |
| scale_complex_c64_n1048576 | pytorch-cuda | scale_complex_c64_n1048576 untimed 184.6 ms is 3131% of the 5.9 ms timed region (budget 20%) |
| add_f64_n1048576 | jax-cuda | add_f64_n1048576 untimed 434.1 ms is 1636% of the 26.5 ms timed region (budget 20%) |
| sub_f64_n1048576 | jax-cuda | sub_f64_n1048576 untimed 192.9 ms is 733% of the 26.3 ms timed region (budget 20%) |
| mul_f64_n1048576 | jax-cuda | mul_f64_n1048576 untimed 159.9 ms is 597% of the 26.8 ms timed region (budget 20%) |
| div_f64_n1048576 | jax-cuda | div_f64_n1048576 untimed 208.9 ms is 859% of the 24.3 ms timed region (budget 20%) |
| rem_f64_n1048576 | jax-cuda | rem_f64_n1048576 untimed 283.1 ms is 1110% of the 25.5 ms timed region (budget 20%) |
| pow_f64_n1048576 | jax-cuda | pow_f64_n1048576 untimed 247.4 ms is 740% of the 33.4 ms timed region (budget 20%) |
| maximum_f64_n1048576 | jax-cuda | maximum_f64_n1048576 untimed 195.4 ms is 752% of the 26.0 ms timed region (budget 20%) |
| minimum_f64_n1048576 | jax-cuda | minimum_f64_n1048576 untimed 171.6 ms is 646% of the 26.6 ms timed region (budget 20%) |
| neg_f64_n1048576 | jax-cuda | neg_f64_n1048576 untimed 180.0 ms is 701% of the 25.7 ms timed region (budget 20%) |
| abs_f64_n1048576 | jax-cuda | abs_f64_n1048576 untimed 187.8 ms is 799% of the 23.5 ms timed region (budget 20%) |
| sign_f64_n1048576 | jax-cuda | sign_f64_n1048576 untimed 193.6 ms is 818% of the 23.7 ms timed region (budget 20%) |
| conj_c64_n1048576 | jax-cuda | conj_c64_n1048576 untimed 245.8 ms is 2170% of the 11.3 ms timed region (budget 20%) |
| exp_f64_n1048576 | jax-cuda | exp_f64_n1048576 untimed 205.3 ms is 872% of the 23.5 ms timed region (budget 20%) |
| expm1_f64_n1048576 | jax-cuda | expm1_f64_n1048576 untimed 209.2 ms is 913% of the 22.9 ms timed region (budget 20%) |
| log_f64_n1048576 | jax-cuda | log_f64_n1048576 untimed 229.2 ms is 966% of the 23.7 ms timed region (budget 20%) |
| log1p_f64_n1048576 | jax-cuda | log1p_f64_n1048576 untimed 251.8 ms is 982% of the 25.7 ms timed region (budget 20%) |
| erf_f64_n1048576 | jax-cuda | erf_f64_n1048576 untimed 218.2 ms is 670% of the 32.5 ms timed region (budget 20%) |
| sin_f64_n1048576 | jax-cuda | sin_f64_n1048576 untimed 275.7 ms is 1102% of the 25.0 ms timed region (budget 20%) |
| cos_f64_n1048576 | jax-cuda | cos_f64_n1048576 untimed 251.1 ms is 952% of the 26.4 ms timed region (budget 20%) |
| tanh_f64_n1048576 | jax-cuda | tanh_f64_n1048576 untimed 205.4 ms is 843% of the 24.4 ms timed region (budget 20%) |
| sqrt_f64_n1048576 | jax-cuda | sqrt_f64_n1048576 untimed 208.3 ms is 920% of the 22.6 ms timed region (budget 20%) |
| rsqrt_f64_n1048576 | jax-cuda | rsqrt_f64_n1048576 untimed 186.6 ms is 587% of the 31.8 ms timed region (budget 20%) |
| compare_f64_n1048576 | jax-cuda | compare_f64_n1048576 untimed 149.8 ms is 319% of the 47.0 ms timed region (budget 20%) |
| where_select_f64_n1048576 | jax-cuda | where_select_f64_n1048576 untimed 192.7 ms is 748% of the 25.8 ms timed region (budget 20%) |
| clamp_f64_n1048576 | jax-cuda | clamp_f64_n1048576 untimed 197.7 ms is 814% of the 24.3 ms timed region (budget 20%) |
| reduce_sum_contiguous_axis_f64_n1048576 | jax-cuda | reduce_sum_contiguous_axis_f64_n1048576 untimed 305.9 ms is 1380% of the 22.2 ms timed region (budget 20%) |
| reduce_sum_strided_axis_f64_n1048576 | jax-cuda | reduce_sum_strided_axis_f64_n1048576 untimed 256.3 ms is 751% of the 34.1 ms timed region (budget 20%) |
| reduce_prod_contiguous_axis_f64_n1048576 | jax-cuda | reduce_prod_contiguous_axis_f64_n1048576 untimed 296.1 ms is 845% of the 35.0 ms timed region (budget 20%) |
| reduce_prod_strided_axis_f64_n1048576 | jax-cuda | reduce_prod_strided_axis_f64_n1048576 untimed 224.6 ms is 710% of the 31.6 ms timed region (budget 20%) |
| reduce_max_contiguous_axis_f64_n1048576 | jax-cuda | reduce_max_contiguous_axis_f64_n1048576 untimed 370.3 ms is 1174% of the 31.6 ms timed region (budget 20%) |
| reduce_max_strided_axis_f64_n1048576 | jax-cuda | reduce_max_strided_axis_f64_n1048576 untimed 367.5 ms is 1200% of the 30.6 ms timed region (budget 20%) |
| reduce_min_contiguous_axis_f64_n1048576 | jax-cuda | reduce_min_contiguous_axis_f64_n1048576 untimed 153.0 ms is 501% of the 30.5 ms timed region (budget 20%) |
| reduce_min_strided_axis_f64_n1048576 | jax-cuda | reduce_min_strided_axis_f64_n1048576 untimed 169.5 ms is 408% of the 41.5 ms timed region (budget 20%) |
| reduce_mean_contiguous_axis_f64_n1048576 | jax-cuda | reduce_mean_contiguous_axis_f64_n1048576 untimed 135.2 ms is 397% of the 34.1 ms timed region (budget 20%) |
| reduce_mean_strided_axis_f64_n1048576 | jax-cuda | reduce_mean_strided_axis_f64_n1048576 untimed 183.2 ms is 497% of the 36.8 ms timed region (budget 20%) |
| scale_real_f64_n1048576 | jax-cuda | scale_real_f64_n1048576 untimed 232.5 ms is 663% of the 35.0 ms timed region (budget 20%) |
| scale_complex_c64_n1048576 | jax-cuda | scale_complex_c64_n1048576 untimed 308.3 ms is 1877% of the 16.4 ms timed region (budget 20%) |
