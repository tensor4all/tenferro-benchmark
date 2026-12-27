# gpu/isolated_ops: CUDA public API benchmark

Measured cells: **152**. Unsupported cells: **4**, including **0** numerically verified but timing-excluded cells. Historical cells: **24** (status `superseded`, excluded from the current counts above and listed under Superseded rows). Unsupported and historical cells do not count as measured coverage.

Logical traffic: this run measured a plain device copy of 67108864 bytes at **1380.1 GB/s** on this device. Every record carries the logical bytes the case must move per operation and the ratio of the case's implied rate to that copy rate, in the sampling table below. Logical bytes are the declared array sizes, not device DRAM traffic: a case whose operands stay in cache moves less DRAM than its arrays suggest, so a ratio above 1 is recorded, not rejected.

Raw run: `data/results/nvidia-gpu/gpu/isolated_ops/20261227_081951/`.

Isolated public APIs and explicit unsupported timing contracts. Issue 155.

This run did not compile: no NVRTC module was built in any of its arms. That describes this run only, and does not show that the CUDA artifact cache was warm.

Values are median (IQR) **µs per operation**. Samples time batches of declared operations plus device synchronization; retained output memory is limited to 256 MiB. Batch counts and raw durations are preserved in JSONL.

Cases marked † (**14** of 39) were sampled with a different number of operations per sample on different arms (see Ops/sample in the sampling table). Each value is still per operation, but the arms amortise launch and synchronization over different batch sizes, so a ratio between their columns is approximate and is not presented as a like-for-like comparison.

Setup, input transfers, library/plan initialization, JIT compilation, validation downloads and output destruction are outside timing. Intrinsic output allocation is inside timing; output-reuse rows instead use preallocated destinations across samples. Accumulating destinations are restored from prepared GPU seeds and synchronized before every batch clock, including initialization and calibration. Direct and eager each use one entered session across samples; direct FFT uses cached `FftExecutor`. JAX eager and compiled JIT are separate arms.

All measured output elements are checked against independently generated NumPy/SciPy reference results before and after sampling. Unsupported rows include unavailable APIs and APIs whose internal setup cannot be excluded; these are not performance measurements. Short batches limited by output memory remain identifiable in the sampling table.

Axis-specific cases declare a `layout_class` (`contiguous_axis` or `strided_axis`) in both the case id and the Layout class column (`tenferro-benchmark#626`). Backends are paired by physical memory access pattern in their native layout (column-major `tenferro-*` vs row-major `pytorch-*`/`jax-*`), and both classes are reported as separate rows.

| Case | Layout class | tenferro-cuda-direct | tenferro-cuda-direct launches/op | pytorch-cuda | jax-cuda |
| --- | --- | ---: | ---: | ---: | ---: |
| add_f64_n1048576 † | — | 12.611 (0.056) | 1 | 14.349 (0.618) | 78.470 (2.485) |
| sub_f64_n1048576 † | — | 12.644 (0.189) | 1 | 12.052 (0.187) | 85.798 (5.324) |
| mul_f64_n1048576 | — | 12.625 (0.108) | 1 | 12.295 (0.147) | 78.072 (1.917) |
| div_f64_n1048576 | — | 12.600 (0.144) | 1 | 12.994 (0.141) | 81.396 (6.504) |
| rem_f64_n1048576 | — | 12.194 (0.051) | 1 | 12.229 (0.183) | 71.491 (3.575) |
| pow_f64_n1048576 | — | 25.710 (0.040) | 1 | 29.326 (0.076) | 78.253 (2.926) |
| maximum_f64_n1048576 | — | 12.084 (0.042) | 1 | 12.158 (0.135) | 80.752 (9.518) |
| minimum_f64_n1048576 | — | 12.114 (0.029) | 1 | 12.150 (0.182) | 78.609 (1.506) |
| neg_f64_n1048576 | — | 8.665 (0.047) | 1 | 7.884 (0.091) | 75.894 (2.769) |
| abs_f64_n1048576 | — | 8.753 (0.033) | 1 | 7.945 (0.039) | 71.847 (2.927) |
| sign_f64_n1048576 | — | 8.892 (0.049) | 1 | 7.913 (0.058) | 91.137 (1.771) |
| conj_c64_n1048576 | — | 23.819 (0.115) | 1 | 24.063 (0.413) | 80.879 (4.752) |
| exp_f64_n1048576 | — | 9.361 (0.020) | 1 | 8.330 (0.115) | 92.824 (13.189) |
| expm1_f64_n1048576 | — | 10.276 (0.034) | 1 | 9.893 (0.102) | 97.070 (3.717) |
| log_f64_n1048576 | — | 12.101 (0.045) | 1 | 12.656 (0.109) | 92.850 (6.515) |
| log1p_f64_n1048576 † | — | 12.082 (0.045) | 1 | 13.441 (0.204) | 81.253 (3.627) |
| erf_f64_n1048576 | — | 14.058 (0.025) | 1 | 14.487 (0.087) | 101.008 (1.543) |
| sin_f64_n1048576 | — | 10.696 (0.027) | 1 | 11.243 (0.101) | 74.945 (22.872) |
| cos_f64_n1048576 | — | 10.818 (0.036) | 1 | 11.332 (0.095) | 67.933 (2.440) |
| tanh_f64_n1048576 | — | 9.376 (0.034) | 1 | 8.283 (0.371) | 68.155 (1.176) |
| sqrt_f64_n1048576 | — | 9.125 (0.041) | 1 | 7.977 (0.074) | 68.634 (1.998) |
| rsqrt_f64_n1048576 | — | 9.041 (0.049) | 1 | 7.948 (0.258) | 99.564 (2.246) |
| compare_f64_n1048576 † | — | 8.040 (0.043) | 1 | 7.036 (0.922) | 73.604 (8.960) |
| where_select_f64_n1048576 | — | 13.228 (0.056) | 1 | 13.954 (0.178) | 81.518 (2.831) |
| clamp_f64_n1048576 | — | 30.125 (0.116) | 3 | 10.340 (0.114) | 68.803 (1.978) |
| reduce_sum_f64_n1048576 † | — | 14.705 (0.010) (superseded) | — | 7.092 (0.003) (superseded) | 75.960 (1.141) (superseded) |
| reduce_sum_contiguous_axis_f64_n1048576 † | contiguous_axis | 13.032 (0.033) | 2 | 8.312 (0.191) | 71.008 (1.939) |
| reduce_sum_strided_axis_f64_n1048576 † | strided_axis | 14.166 (0.009) | 2 | 13.296 (0.244) | 69.864 (1.766) |
| reduce_prod_f64_n1048576 † | — | 14.675 (0.021) (superseded) | — | 7.173 (0.015) (superseded) | 43.792 (0.837) (superseded) |
| reduce_prod_contiguous_axis_f64_n1048576 † | contiguous_axis | 13.240 (0.012) | 2 | 8.174 (0.751) | 83.688 (1.245) |
| reduce_prod_strided_axis_f64_n1048576 † | strided_axis | 14.107 (0.013) | 2 | 14.489 (0.557) | 73.585 (2.224) |
| reduce_max_f64_n1048576 † | — | 15.630 (0.017) (superseded) | — | 7.301 (0.010) (superseded) | 72.734 (2.290) (superseded) |
| reduce_max_contiguous_axis_f64_n1048576 † | contiguous_axis | 13.547 (0.008) | 2 | 8.193 (0.464) | 76.756 (2.298) |
| reduce_max_strided_axis_f64_n1048576 † | strided_axis | 15.017 (0.007) | 2 | 13.373 (0.378) | 67.527 (0.692) |
| reduce_min_f64_n1048576 † | — | 15.681 (0.019) (superseded) | — | 7.218 (0.015) (superseded) | 76.168 (4.853) (superseded) |
| reduce_min_contiguous_axis_f64_n1048576 † | contiguous_axis | 13.542 (0.009) | 2 | 8.005 (0.261) | 70.870 (7.562) |
| reduce_min_strided_axis_f64_n1048576 † | strided_axis | 15.003 (0.012) | 2 | 13.352 (1.007) | 64.534 (2.994) |
| reduce_sum_squares_f64_n1048576 | — | 14.691 (0.006) (superseded) | — | unsupported (superseded) | unsupported (superseded) |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | contiguous_axis | 12.365 (0.024) | 2 | unsupported | unsupported |
| reduce_sum_squares_strided_axis_f64_n1048576 | strided_axis | 14.149 (0.011) | 2 | unsupported | unsupported |
| reduce_mean_f64_n1048576 † | — | 20.595 (0.011) (superseded) | — | 7.080 (0.019) (superseded) | 76.979 (14.570) (superseded) |
| reduce_mean_contiguous_axis_f64_n1048576 † | contiguous_axis | 19.977 (0.186) | 3 | 8.117 (0.293) | 75.947 (3.440) |
| reduce_mean_strided_axis_f64_n1048576 † | strided_axis | 22.421 (0.136) | 3 | 13.247 (0.849) | 77.507 (8.888) |
| scale_real_f64_n1048576 | — | 13.183 (0.043) | 1 | 9.576 (0.345) | 94.138 (8.055) |
| scale_complex_c64_n1048576 | — | 25.861 (0.215) | 1 | 24.730 (0.251) | 109.544 (8.079) |

## API-inclusive eager results

These values include eager dispatch through the `EagerTensor` API and any AD bookkeeping or output wrapping performed by the call.

| Case | Layout class | tenferro-cuda-eager | tenferro-cuda-eager launches/op |
| --- | --- | ---: | ---: |
| add_f64_n1048576 † | — | 15.121 (0.338) | 1 |
| sub_f64_n1048576 † | — | 13.954 (0.258) | 1 |
| mul_f64_n1048576 | — | 12.667 (0.144) | 1 |
| div_f64_n1048576 | — | 12.574 (0.156) | 1 |
| rem_f64_n1048576 | — | 12.261 (0.036) | 1 |
| pow_f64_n1048576 | — | 25.781 (0.026) | 1 |
| maximum_f64_n1048576 | — | 12.167 (0.057) | 1 |
| minimum_f64_n1048576 | — | 12.177 (0.046) | 1 |
| neg_f64_n1048576 | — | 8.747 (0.047) | 1 |
| abs_f64_n1048576 | — | 8.820 (0.048) | 1 |
| sign_f64_n1048576 | — | 8.954 (0.058) | 1 |
| conj_c64_n1048576 | — | 23.918 (0.087) | 1 |
| exp_f64_n1048576 | — | 9.429 (0.042) | 1 |
| expm1_f64_n1048576 | — | 10.347 (0.046) | 1 |
| log_f64_n1048576 | — | 12.148 (0.049) | 1 |
| log1p_f64_n1048576 † | — | 12.098 (0.041) | 1 |
| erf_f64_n1048576 | — | 14.234 (0.038) | 1 |
| sin_f64_n1048576 | — | 10.741 (0.032) | 1 |
| cos_f64_n1048576 | — | 10.870 (0.057) | 1 |
| tanh_f64_n1048576 | — | 9.456 (0.055) | 1 |
| sqrt_f64_n1048576 | — | 9.212 (0.039) | 1 |
| rsqrt_f64_n1048576 | — | 9.118 (0.059) | 1 |
| compare_f64_n1048576 † | — | 7.572 (0.036) | 1 |
| where_select_f64_n1048576 | — | 13.563 (0.072) | 1 |
| clamp_f64_n1048576 | — | 44.061 (0.056) | 4 |
| reduce_sum_f64_n1048576 † | — | 14.916 (0.022) (superseded) | — |
| reduce_sum_contiguous_axis_f64_n1048576 † | contiguous_axis | 13.050 (0.051) | 2 |
| reduce_sum_strided_axis_f64_n1048576 † | strided_axis | 14.209 (0.055) | 2 |
| reduce_prod_f64_n1048576 † | — | 14.833 (0.010) (superseded) | — |
| reduce_prod_contiguous_axis_f64_n1048576 † | contiguous_axis | 13.343 (0.024) | 2 |
| reduce_prod_strided_axis_f64_n1048576 † | strided_axis | 14.147 (0.054) | 2 |
| reduce_max_f64_n1048576 † | — | 15.780 (0.023) (superseded) | — |
| reduce_max_contiguous_axis_f64_n1048576 † | contiguous_axis | 13.646 (0.020) | 2 |
| reduce_max_strided_axis_f64_n1048576 † | strided_axis | 15.068 (0.014) | 2 |
| reduce_min_f64_n1048576 † | — | 15.809 (0.017) (superseded) | — |
| reduce_min_contiguous_axis_f64_n1048576 † | contiguous_axis | 13.652 (0.031) | 2 |
| reduce_min_strided_axis_f64_n1048576 † | strided_axis | 15.017 (0.008) | 2 |
| reduce_sum_squares_f64_n1048576 | — | 14.897 (0.014) (superseded) | — |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | contiguous_axis | 12.454 (0.053) | 2 |
| reduce_sum_squares_strided_axis_f64_n1048576 | strided_axis | 14.193 (0.068) | 2 |
| reduce_mean_f64_n1048576 † | — | 20.689 (0.017) (superseded) | — |
| reduce_mean_contiguous_axis_f64_n1048576 † | contiguous_axis | 22.854 (0.149) | 3 |
| reduce_mean_strided_axis_f64_n1048576 † | strided_axis | 25.685 (0.152) | 3 |
| scale_real_f64_n1048576 | — | 13.257 (0.033) | 1 |
| scale_complex_c64_n1048576 | — | 25.841 (0.221) | 1 |

## Sampling

| Case | Backend | Ops/sample | Samples | Median batch ms | Bytes/op | Copy ratio | Verification error/tolerance |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| abs_f64_n1048576 | jax-cuda | 32 | 15 | 2.299 | 16777216 | 0.169 | 0 |
| abs_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.254 | 16777216 | 1.530 | 0 |
| abs_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.280 | 16777216 | 1.389 | 0 |
| abs_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.282 | 16777216 | 1.378 | 0 |
| add_f64_n1048576 | jax-cuda | 32 | 15 | 2.511 | 25165824 | 0.232 | 0 |
| add_f64_n1048576 | pytorch-cuda | 4 | 15 | 0.057 | 25165824 | 1.271 | 0 |
| add_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.404 | 25165824 | 1.446 | 0 |
| add_f64_n1048576 | tenferro-cuda-eager | 4 | 15 | 0.060 | 25165824 | 1.206 | 0 |
| clamp_f64_n1048576 | jax-cuda | 32 | 15 | 2.202 | 16777232 | 0.177 | 0 |
| clamp_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.331 | 16777232 | 1.176 | 0 |
| clamp_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.964 | 16777232 | 0.404 | 0 |
| clamp_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 1.410 | 16777232 | 0.276 | 0 |
| compare_f64_n1048576 | jax-cuda | 32 | 15 | 2.355 | 17825792 | 0.175 | 0 |
| compare_f64_n1048576 | pytorch-cuda | 64 | 15 | 0.450 | 17825792 | 1.836 | 0 |
| compare_f64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.129 | 17825792 | 1.606 | 0 |
| compare_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 0.485 | 17825792 | 1.706 | 0 |
| conj_c64_n1048576 | jax-cuda | 16 | 15 | 1.294 | 33554432 | 0.301 | 0 |
| conj_c64_n1048576 | pytorch-cuda | 16 | 15 | 0.385 | 33554432 | 1.010 | 0 |
| conj_c64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.381 | 33554432 | 1.021 | 0 |
| conj_c64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.383 | 33554432 | 1.017 | 0 |
| cos_f64_n1048576 | jax-cuda | 32 | 15 | 2.174 | 16777216 | 0.179 | 5.905e-08 |
| cos_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.363 | 16777216 | 1.073 | 5.905e-08 |
| cos_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.346 | 16777216 | 1.124 | 5.905e-08 |
| cos_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.348 | 16777216 | 1.118 | 5.905e-08 |
| div_f64_n1048576 | jax-cuda | 32 | 15 | 2.605 | 25165824 | 0.224 | 0 |
| div_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.416 | 25165824 | 1.403 | 0 |
| div_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.403 | 25165824 | 1.447 | 0 |
| div_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.402 | 25165824 | 1.450 | 0 |
| erf_f64_n1048576 | jax-cuda | 32 | 15 | 3.232 | 16777216 | 0.120 | 8.536e-08 |
| erf_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.464 | 16777216 | 0.839 | 8.536e-08 |
| erf_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.450 | 16777216 | 0.865 | 8.536e-08 |
| erf_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.455 | 16777216 | 0.854 | 8.536e-08 |
| exp_f64_n1048576 | jax-cuda | 32 | 15 | 2.970 | 16777216 | 0.131 | 1.095e-07 |
| exp_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.267 | 16777216 | 1.459 | 1.095e-07 |
| exp_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.300 | 16777216 | 1.299 | 1.095e-07 |
| exp_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.302 | 16777216 | 1.289 | 1.095e-07 |
| expm1_f64_n1048576 | jax-cuda | 32 | 15 | 3.106 | 16777216 | 0.125 | 7.39e-08 |
| expm1_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.317 | 16777216 | 1.229 | 7.39e-08 |
| expm1_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.329 | 16777216 | 1.183 | 7.39e-08 |
| expm1_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.331 | 16777216 | 1.175 | 7.39e-08 |
| log1p_f64_n1048576 | jax-cuda | 32 | 15 | 2.600 | 16777216 | 0.150 | 1.11e-07 |
| log1p_f64_n1048576 | pytorch-cuda | 16 | 15 | 0.215 | 16777216 | 0.904 | 1.11e-07 |
| log1p_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.387 | 16777216 | 1.006 | 1.11e-07 |
| log1p_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.387 | 16777216 | 1.005 | 1.11e-07 |
| log_f64_n1048576 | jax-cuda | 32 | 15 | 2.971 | 16777216 | 0.131 | 4.308e-08 |
| log_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.405 | 16777216 | 0.961 | 4.308e-08 |
| log_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.387 | 16777216 | 1.005 | 4.308e-08 |
| log_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.389 | 16777216 | 1.001 | 4.308e-08 |
| maximum_f64_n1048576 | jax-cuda | 32 | 15 | 2.584 | 25165824 | 0.226 | 0 |
| maximum_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.389 | 25165824 | 1.500 | 0 |
| maximum_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.387 | 25165824 | 1.509 | 0 |
| maximum_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.389 | 25165824 | 1.499 | 0 |
| minimum_f64_n1048576 | jax-cuda | 32 | 15 | 2.515 | 25165824 | 0.232 | 0 |
| minimum_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.389 | 25165824 | 1.501 | 0 |
| minimum_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.388 | 25165824 | 1.505 | 0 |
| minimum_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.390 | 25165824 | 1.497 | 0 |
| mul_f64_n1048576 | jax-cuda | 32 | 15 | 2.498 | 25165824 | 0.234 | 0 |
| mul_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.393 | 25165824 | 1.483 | 0 |
| mul_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.404 | 25165824 | 1.444 | 0 |
| mul_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.405 | 25165824 | 1.440 | 0 |
| neg_f64_n1048576 | jax-cuda | 32 | 15 | 2.429 | 16777216 | 0.160 | 0 |
| neg_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.252 | 16777216 | 1.542 | 0 |
| neg_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.277 | 16777216 | 1.403 | 0 |
| neg_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.280 | 16777216 | 1.390 | 0 |
| pow_f64_n1048576 | jax-cuda | 32 | 15 | 2.504 | 25165824 | 0.233 | 1.48e-07 |
| pow_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.938 | 25165824 | 0.622 | 1.48e-07 |
| pow_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.823 | 25165824 | 0.709 | 1.48e-07 |
| pow_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.825 | 25165824 | 0.707 | 1.48e-07 |
| reduce_max_contiguous_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.456 | 8396800 | 0.079 | 0 |
| reduce_max_contiguous_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 2.098 | 8396800 | 0.743 | 0 |
| reduce_max_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.468 | 8396800 | 0.449 | 0 |
| reduce_max_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.493 | 8396800 | 0.446 | 0 |
| reduce_max_strided_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.161 | 8396800 | 0.090 | 0 |
| reduce_max_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.424 | 8396800 | 0.455 | 0 |
| reduce_max_strided_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.844 | 8396800 | 0.405 | 0 |
| reduce_max_strided_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.858 | 8396800 | 0.404 | 0 |
| reduce_mean_contiguous_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.430 | 8396800 | 0.080 | 6.5e-09 |
| reduce_mean_contiguous_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 2.078 | 8396800 | 0.750 | 3.9e-09 |
| reduce_mean_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 2.557 | 8396800 | 0.305 | 4.759e-09 |
| reduce_mean_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 2.925 | 8396800 | 0.266 | 4.759e-09 |
| reduce_mean_strided_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.480 | 8396800 | 0.079 | 5.847e-09 |
| reduce_mean_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.391 | 8396800 | 0.459 | 8.878e-09 |
| reduce_mean_strided_axis_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 2.870 | 8396800 | 0.271 | 7.425e-09 |
| reduce_mean_strided_axis_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 3.288 | 8396800 | 0.237 | 7.425e-09 |
| reduce_min_contiguous_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.268 | 8396800 | 0.086 | 0 |
| reduce_min_contiguous_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 2.049 | 8396800 | 0.760 | 0 |
| reduce_min_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.467 | 8396800 | 0.449 | 0 |
| reduce_min_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.495 | 8396800 | 0.446 | 0 |
| reduce_min_strided_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.065 | 8396800 | 0.094 | 0 |
| reduce_min_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.418 | 8396800 | 0.456 | 0 |
| reduce_min_strided_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.841 | 8396800 | 0.406 | 0 |
| reduce_min_strided_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.844 | 8396800 | 0.405 | 0 |
| reduce_prod_contiguous_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.678 | 8396800 | 0.073 | 4.436e-06 |
| reduce_prod_contiguous_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 2.093 | 8396800 | 0.744 | 4.216e-06 |
| reduce_prod_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.389 | 8396800 | 0.460 | 3.55e-06 |
| reduce_prod_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.416 | 8396800 | 0.456 | 3.55e-06 |
| reduce_prod_strided_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.355 | 8396800 | 0.083 | 3.611e-06 |
| reduce_prod_strided_axis_f64_n1048576 | pytorch-cuda | 128 | 15 | 1.855 | 8396800 | 0.420 | 4.721e-06 |
| reduce_prod_strided_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.611 | 8396800 | 0.431 | 4.326e-06 |
| reduce_prod_strided_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.622 | 8396800 | 0.430 | 4.326e-06 |
| reduce_sum_contiguous_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.272 | 8396800 | 0.086 | 4.449e-06 |
| reduce_sum_contiguous_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 2.128 | 8396800 | 0.732 | 2.961e-06 |
| reduce_sum_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.336 | 8396800 | 0.467 | 3.92e-06 |
| reduce_sum_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.341 | 8396800 | 0.466 | 3.92e-06 |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | jax-cuda | — | — | — | 8396800 | unavailable | No equivalent single axis-wise sum-of-squares API; multiplying then reducing is not used as a synthetic reference arm. |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | pytorch-cuda | — | — | — | 8396800 | unavailable | No equivalent single axis-wise sum-of-squares API; multiplying then reducing is not used as a synthetic reference arm. |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.165 | 8396800 | 0.492 | 3.293e-07 |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.188 | 8396800 | 0.489 | 3.293e-07 |
| reduce_sum_squares_strided_axis_f64_n1048576 | jax-cuda | — | — | — | 8396800 | unavailable | No equivalent single axis-wise sum-of-squares API; multiplying then reducing is not used as a synthetic reference arm. |
| reduce_sum_squares_strided_axis_f64_n1048576 | pytorch-cuda | — | — | — | 8396800 | unavailable | No equivalent single axis-wise sum-of-squares API; multiplying then reducing is not used as a synthetic reference arm. |
| reduce_sum_squares_strided_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.622 | 8396800 | 0.430 | 3.123e-06 |
| reduce_sum_squares_strided_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.633 | 8396800 | 0.429 | 3.123e-06 |
| reduce_sum_strided_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.236 | 8396800 | 0.087 | 4.807e-06 |
| reduce_sum_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.404 | 8396800 | 0.458 | 7.036e-06 |
| reduce_sum_strided_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.627 | 8396800 | 0.429 | 6.393e-06 |
| reduce_sum_strided_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.637 | 8396800 | 0.428 | 6.393e-06 |
| rem_f64_n1048576 | jax-cuda | 32 | 15 | 2.288 | 25165824 | 0.255 | 0 |
| rem_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.391 | 25165824 | 1.491 | 0 |
| rem_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.390 | 25165824 | 1.495 | 0 |
| rem_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.392 | 25165824 | 1.487 | 0 |
| rsqrt_f64_n1048576 | jax-cuda | 32 | 15 | 3.186 | 16777216 | 0.122 | 6.504e-08 |
| rsqrt_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.254 | 16777216 | 1.530 | 6.504e-08 |
| rsqrt_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.289 | 16777216 | 1.345 | 6.504e-08 |
| rsqrt_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.292 | 16777216 | 1.333 | 6.504e-08 |
| scale_complex_c64_n1048576 | jax-cuda | 16 | 15 | 1.753 | 33554448 | 0.222 | 4.129e-08 |
| scale_complex_c64_n1048576 | pytorch-cuda | 16 | 15 | 0.396 | 33554448 | 0.983 | 0 |
| scale_complex_c64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.414 | 33554448 | 0.940 | 4.129e-08 |
| scale_complex_c64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.413 | 33554448 | 0.941 | 4.129e-08 |
| scale_real_f64_n1048576 | jax-cuda | 32 | 15 | 3.012 | 16777224 | 0.129 | 0 |
| scale_real_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.306 | 16777224 | 1.270 | 0 |
| scale_real_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.422 | 16777224 | 0.922 | 0 |
| scale_real_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.424 | 16777224 | 0.917 | 0 |
| sign_f64_n1048576 | jax-cuda | 32 | 15 | 2.916 | 16777216 | 0.133 | 0 |
| sign_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.253 | 16777216 | 1.536 | 0 |
| sign_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.285 | 16777216 | 1.367 | 0 |
| sign_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.287 | 16777216 | 1.358 | 0 |
| sin_f64_n1048576 | jax-cuda | 32 | 15 | 2.398 | 16777216 | 0.162 | 4.153e-08 |
| sin_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.360 | 16777216 | 1.081 | 4.153e-08 |
| sin_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.342 | 16777216 | 1.137 | 4.153e-08 |
| sin_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.344 | 16777216 | 1.132 | 4.153e-08 |
| sqrt_f64_n1048576 | jax-cuda | 32 | 15 | 2.196 | 16777216 | 0.177 | 0 |
| sqrt_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.255 | 16777216 | 1.524 | 0 |
| sqrt_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.292 | 16777216 | 1.332 | 0 |
| sqrt_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.295 | 16777216 | 1.320 | 0 |
| sub_f64_n1048576 | jax-cuda | 32 | 15 | 2.746 | 25165824 | 0.213 | 0 |
| sub_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.386 | 25165824 | 1.513 | 0 |
| sub_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.405 | 25165824 | 1.442 | 0 |
| sub_f64_n1048576 | tenferro-cuda-eager | 8 | 15 | 0.112 | 25165824 | 1.307 | 0 |
| tanh_f64_n1048576 | jax-cuda | 32 | 15 | 2.181 | 16777216 | 0.178 | 4.437e-08 |
| tanh_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.265 | 16777216 | 1.468 | 4.437e-08 |
| tanh_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.300 | 16777216 | 1.297 | 4.437e-08 |
| tanh_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.303 | 16777216 | 1.286 | 4.437e-08 |
| where_select_f64_n1048576 | jax-cuda | 32 | 15 | 2.609 | 26214400 | 0.233 | 0 |
| where_select_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.447 | 26214400 | 1.361 | 0 |
| where_select_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.423 | 26214400 | 1.436 | 0 |
| where_select_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.434 | 26214400 | 1.401 | 0 |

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
suite_file: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/data/results/nvidia-gpu/gpu/routine_selection/20261227_081951/gpu_isolated_ops.yaml
timestamp: '2026-12-27T08:19:51+00:00'
tenferro_rs:
  path: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/extern/tenferro-rs
  commit: 4a9a7fdca885c1717fdf5a7c7c6246920e796dcd
  dirty: false
  features:
  - cuda
  resolved_path: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/extern/tenferro-rs
harness:
  path: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark
  commit: 633d2111e9ec56b536a1b09f32d20969065252fe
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
  cpu: AMD EPYC 7763 64-Core Processor
  logical_cpus: 252
  power:
    smt:
      active: '0'
      control: notsupported
  numa:
    nodes: 2
    cpulists:
      '0': 0-125
      '1': 126-251
  smt_siblings:
  - '0'
  - '1'
  - '2'
  - '3'
  - '4'
  - '5'
  - '6'
  - '7'
  - '8'
  - '9'
  - '10'
  - '11'
  - '12'
  - '13'
  - '14'
  - '15'
  - '16'
  - '17'
  - '18'
  - '19'
  - '20'
  - '21'
  - '22'
  - '23'
  - '24'
  - '25'
  - '26'
  - '27'
  - '28'
  - '29'
  - '30'
  - '31'
  - '32'
  - '33'
  - '34'
  - '35'
  - '36'
  - '37'
  - '38'
  - '39'
  - '40'
  - '41'
  - '42'
  - '43'
  - '44'
  - '45'
  - '46'
  - '47'
  - '48'
  - '49'
  - '50'
  - '51'
  - '52'
  - '53'
  - '54'
  - '55'
  - '56'
  - '57'
  - '58'
  - '59'
  - '60'
  - '61'
  - '62'
  - '63'
  - '64'
  - '65'
  - '66'
  - '67'
  - '68'
  - '69'
  - '70'
  - '71'
  - '72'
  - '73'
  - '74'
  - '75'
  - '76'
  - '77'
  - '78'
  - '79'
  - '80'
  - '81'
  - '82'
  - '83'
  - '84'
  - '85'
  - '86'
  - '87'
  - '88'
  - '89'
  - '90'
  - '91'
  - '92'
  - '93'
  - '94'
  - '95'
  - '96'
  - '97'
  - '98'
  - '99'
  - '100'
  - '101'
  - '102'
  - '103'
  - '104'
  - '105'
  - '106'
  - '107'
  - '108'
  - '109'
  - '110'
  - '111'
  - '112'
  - '113'
  - '114'
  - '115'
  - '116'
  - '117'
  - '118'
  - '119'
  - '120'
  - '121'
  - '122'
  - '123'
  - '124'
  - '125'
  - '126'
  - '127'
  - '128'
  - '129'
  - '130'
  - '131'
  - '132'
  - '133'
  - '134'
  - '135'
  - '136'
  - '137'
  - '138'
  - '139'
  - '140'
  - '141'
  - '142'
  - '143'
  - '144'
  - '145'
  - '146'
  - '147'
  - '148'
  - '149'
  - '150'
  - '151'
  - '152'
  - '153'
  - '154'
  - '155'
  - '156'
  - '157'
  - '158'
  - '159'
  - '160'
  - '161'
  - '162'
  - '163'
  - '164'
  - '165'
  - '166'
  - '167'
  - '168'
  - '169'
  - '170'
  - '171'
  - '172'
  - '173'
  - '174'
  - '175'
  - '176'
  - '177'
  - '178'
  - '179'
  - '180'
  - '181'
  - '182'
  - '183'
  - '184'
  - '185'
  - '186'
  - '187'
  - '188'
  - '189'
  - '190'
  - '191'
  - '192'
  - '193'
  - '194'
  - '195'
  - '196'
  - '197'
  - '198'
  - '199'
  - '200'
  - '201'
  - '202'
  - '203'
  - '204'
  - '205'
  - '206'
  - '207'
  - '208'
  - '209'
  - '210'
  - '211'
  - '212'
  - '213'
  - '214'
  - '215'
  - '216'
  - '217'
  - '218'
  - '219'
  - '220'
  - '221'
  - '222'
  - '223'
  - '224'
  - '225'
  - '226'
  - '227'
  - '228'
  - '229'
  - '230'
  - '231'
  - '232'
  - '233'
  - '234'
  - '235'
  - '236'
  - '237'
  - '238'
  - '239'
  - '240'
  - '241'
  - '242'
  - '243'
  - '244'
  - '245'
  - '246'
  - '247'
  - '248'
  - '249'
  - '250'
  - '251'
  l3_domains:
  - 0-125
  - 126-251
build:
  toolchain:
    rustc: null
    rustc_release: null
    rustflags: null
    target_cpu: null
environment:
  container: devcontainer
  hostname: e7850a7688ea
  os: Linux-6.8.0-149-generic-x86_64-with-glibc2.39
  arch: x86_64
  cpu: x86_64
  affinity:
    pinning: none
    requested_measured_cpus: null
    observer_cpus: null
    override_of: null
    thread_budget: '1'
    measured_cpus: 0-251
    l3_domains:
    - 0-125
    - 126-251
    cpu_boost: null
    scaling_governor: null
    scaling_driver: null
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
  device_uuid: GPU-bbed17d7-479d-57b4-9e4e-37d48d6cfcc5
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
  - 0.122772
  - 0.101653
  - 0.093337
  - 0.097254
  - 0.100369
  - 0.10072
  - 0.096402
  - 0.094069
  - 0.093348
  - 0.093186
  - 0.098837
  - 0.103085
  - 0.099808
  - 0.093377
  - 0.093308
  median_ms: 0.097254
  bytes_per_second: 1380074115203.4878
  torch_version: 2.11.0+cu128
  cuda_version: '12.8'
  timestamp: '2026-12-27T08:35:17.210429+00:00'
gpu_assignment:
  role: benchmark
  physical_device_index: 0
  device_uuid: GPU-bbed17d7-479d-57b4-9e4e-37d48d6cfcc5
  cuda_visible_devices: GPU-bbed17d7-479d-57b4-9e4e-37d48d6cfcc5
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
    data/results/nvidia-gpu/gpu/isolated_ops/20261227_081951/fixtures/manifest.json: eb59c5ecac3a5e0aa330c15d684ff9227f43c48c88f4626844be7f1f32d9f74f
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
        finished_at: '2026-12-27T08:35:53Z'
      pytorch-cuda:
        arm: pytorch-cuda
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-27T08:35:39Z'
      tenferro-cuda-direct:
        arm: tenferro-cuda-direct
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-27T08:35:24Z'
      tenferro-cuda-eager:
        arm: tenferro-cuda-eager
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-27T08:35:28Z'
  compile:
    case_wall_seconds: 26.664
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
| add_f64_n1048576 | tenferro-cuda-direct | add_f64_n1048576 untimed 185.5 ms is 3058% of the 6.1 ms timed region (budget 20%) |
| sub_f64_n1048576 | tenferro-cuda-direct | sub_f64_n1048576 untimed 98.6 ms is 1617% of the 6.1 ms timed region (budget 20%) |
| mul_f64_n1048576 | tenferro-cuda-direct | mul_f64_n1048576 untimed 111.9 ms is 1844% of the 6.1 ms timed region (budget 20%) |
| div_f64_n1048576 | tenferro-cuda-direct | div_f64_n1048576 untimed 109.9 ms is 1815% of the 6.1 ms timed region (budget 20%) |
| rem_f64_n1048576 | tenferro-cuda-direct | rem_f64_n1048576 untimed 128.4 ms is 2193% of the 5.9 ms timed region (budget 20%) |
| pow_f64_n1048576 | tenferro-cuda-direct | pow_f64_n1048576 untimed 111.1 ms is 899% of the 12.4 ms timed region (budget 20%) |
| maximum_f64_n1048576 | tenferro-cuda-direct | maximum_f64_n1048576 untimed 111.3 ms is 1911% of the 5.8 ms timed region (budget 20%) |
| minimum_f64_n1048576 | tenferro-cuda-direct | minimum_f64_n1048576 untimed 110.8 ms is 1907% of the 5.8 ms timed region (budget 20%) |
| neg_f64_n1048576 | tenferro-cuda-direct | neg_f64_n1048576 untimed 98.5 ms is 2363% of the 4.2 ms timed region (budget 20%) |
| abs_f64_n1048576 | tenferro-cuda-direct | abs_f64_n1048576 untimed 85.7 ms is 2040% of the 4.2 ms timed region (budget 20%) |
| sign_f64_n1048576 | tenferro-cuda-direct | sign_f64_n1048576 untimed 85.6 ms is 2004% of the 4.3 ms timed region (budget 20%) |
| conj_c64_n1048576 | tenferro-cuda-direct | conj_c64_n1048576 untimed 126.9 ms is 2221% of the 5.7 ms timed region (budget 20%) |
| exp_f64_n1048576 | tenferro-cuda-direct | exp_f64_n1048576 untimed 102.1 ms is 2273% of the 4.5 ms timed region (budget 20%) |
| expm1_f64_n1048576 | tenferro-cuda-direct | expm1_f64_n1048576 untimed 89.6 ms is 1813% of the 4.9 ms timed region (budget 20%) |
| log_f64_n1048576 | tenferro-cuda-direct | log_f64_n1048576 untimed 87.0 ms is 1491% of the 5.8 ms timed region (budget 20%) |
| log1p_f64_n1048576 | tenferro-cuda-direct | log1p_f64_n1048576 untimed 99.7 ms is 1719% of the 5.8 ms timed region (budget 20%) |
| erf_f64_n1048576 | tenferro-cuda-direct | erf_f64_n1048576 untimed 110.3 ms is 1632% of the 6.8 ms timed region (budget 20%) |
| sin_f64_n1048576 | tenferro-cuda-direct | sin_f64_n1048576 untimed 88.3 ms is 1721% of the 5.1 ms timed region (budget 20%) |
| cos_f64_n1048576 | tenferro-cuda-direct | cos_f64_n1048576 untimed 87.8 ms is 1691% of the 5.2 ms timed region (budget 20%) |
| tanh_f64_n1048576 | tenferro-cuda-direct | tanh_f64_n1048576 untimed 94.4 ms is 2095% of the 4.5 ms timed region (budget 20%) |
| sqrt_f64_n1048576 | tenferro-cuda-direct | sqrt_f64_n1048576 untimed 86.6 ms is 1972% of the 4.4 ms timed region (budget 20%) |
| rsqrt_f64_n1048576 | tenferro-cuda-direct | rsqrt_f64_n1048576 untimed 102.1 ms is 2347% of the 4.3 ms timed region (budget 20%) |
| compare_f64_n1048576 | tenferro-cuda-direct | compare_f64_n1048576 untimed 62.3 ms is 3225% of the 1.9 ms timed region (budget 20%) |
| where_select_f64_n1048576 | tenferro-cuda-direct | where_select_f64_n1048576 untimed 102.6 ms is 1608% of the 6.4 ms timed region (budget 20%) |
| clamp_f64_n1048576 | tenferro-cuda-direct | clamp_f64_n1048576 untimed 112.7 ms is 779% of the 14.5 ms timed region (budget 20%) |
| reduce_sum_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_sum_contiguous_axis_f64_n1048576 untimed 23.0 ms is 46% of the 50.1 ms timed region (budget 20%) |
| reduce_sum_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_sum_strided_axis_f64_n1048576 untimed 26.7 ms is 49% of the 54.4 ms timed region (budget 20%) |
| reduce_prod_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_prod_contiguous_axis_f64_n1048576 untimed 21.5 ms is 42% of the 50.8 ms timed region (budget 20%) |
| reduce_prod_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_prod_strided_axis_f64_n1048576 untimed 22.4 ms is 41% of the 54.2 ms timed region (budget 20%) |
| reduce_max_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_max_contiguous_axis_f64_n1048576 untimed 21.6 ms is 41% of the 52.0 ms timed region (budget 20%) |
| reduce_max_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_max_strided_axis_f64_n1048576 untimed 22.3 ms is 39% of the 57.7 ms timed region (budget 20%) |
| reduce_min_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_min_contiguous_axis_f64_n1048576 untimed 21.8 ms is 42% of the 52.0 ms timed region (budget 20%) |
| reduce_min_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_min_strided_axis_f64_n1048576 untimed 22.3 ms is 39% of the 57.6 ms timed region (budget 20%) |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_sum_squares_contiguous_axis_f64_n1048576 untimed 21.2 ms is 45% of the 47.5 ms timed region (budget 20%) |
| reduce_sum_squares_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_sum_squares_strided_axis_f64_n1048576 untimed 22.2 ms is 41% of the 54.4 ms timed region (budget 20%) |
| reduce_mean_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_mean_contiguous_axis_f64_n1048576 untimed 18.9 ms is 49% of the 38.5 ms timed region (budget 20%) |
| reduce_mean_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_mean_strided_axis_f64_n1048576 untimed 20.0 ms is 46% of the 43.9 ms timed region (budget 20%) |
| scale_real_f64_n1048576 | tenferro-cuda-direct | scale_real_f64_n1048576 untimed 105.0 ms is 1658% of the 6.3 ms timed region (budget 20%) |
| scale_complex_c64_n1048576 | tenferro-cuda-direct | scale_complex_c64_n1048576 untimed 141.0 ms is 2268% of the 6.2 ms timed region (budget 20%) |
| add_f64_n1048576 | tenferro-cuda-eager | add_f64_n1048576 untimed 193.5 ms is 21222% of the 0.9 ms timed region (budget 20%) |
| sub_f64_n1048576 | tenferro-cuda-eager | sub_f64_n1048576 untimed 98.7 ms is 5892% of the 1.7 ms timed region (budget 20%) |
| mul_f64_n1048576 | tenferro-cuda-eager | mul_f64_n1048576 untimed 89.7 ms is 1475% of the 6.1 ms timed region (budget 20%) |
| div_f64_n1048576 | tenferro-cuda-eager | div_f64_n1048576 untimed 86.9 ms is 1436% of the 6.1 ms timed region (budget 20%) |
| rem_f64_n1048576 | tenferro-cuda-eager | rem_f64_n1048576 untimed 98.2 ms is 1665% of the 5.9 ms timed region (budget 20%) |
| pow_f64_n1048576 | tenferro-cuda-eager | pow_f64_n1048576 untimed 97.5 ms is 788% of the 12.4 ms timed region (budget 20%) |
| maximum_f64_n1048576 | tenferro-cuda-eager | maximum_f64_n1048576 untimed 109.1 ms is 1863% of the 5.9 ms timed region (budget 20%) |
| minimum_f64_n1048576 | tenferro-cuda-eager | minimum_f64_n1048576 untimed 94.2 ms is 1607% of the 5.9 ms timed region (budget 20%) |
| neg_f64_n1048576 | tenferro-cuda-eager | neg_f64_n1048576 untimed 79.4 ms is 1887% of the 4.2 ms timed region (budget 20%) |
| abs_f64_n1048576 | tenferro-cuda-eager | abs_f64_n1048576 untimed 83.4 ms is 1970% of the 4.2 ms timed region (budget 20%) |
| sign_f64_n1048576 | tenferro-cuda-eager | sign_f64_n1048576 untimed 84.3 ms is 1954% of the 4.3 ms timed region (budget 20%) |
| conj_c64_n1048576 | tenferro-cuda-eager | conj_c64_n1048576 untimed 129.1 ms is 2248% of the 5.7 ms timed region (budget 20%) |
| exp_f64_n1048576 | tenferro-cuda-eager | exp_f64_n1048576 untimed 97.3 ms is 2148% of the 4.5 ms timed region (budget 20%) |
| expm1_f64_n1048576 | tenferro-cuda-eager | expm1_f64_n1048576 untimed 88.4 ms is 1780% of the 5.0 ms timed region (budget 20%) |
| log_f64_n1048576 | tenferro-cuda-eager | log_f64_n1048576 untimed 85.3 ms is 1462% of the 5.8 ms timed region (budget 20%) |
| log1p_f64_n1048576 | tenferro-cuda-eager | log1p_f64_n1048576 untimed 95.9 ms is 1649% of the 5.8 ms timed region (budget 20%) |
| erf_f64_n1048576 | tenferro-cuda-eager | erf_f64_n1048576 untimed 119.5 ms is 1749% of the 6.8 ms timed region (budget 20%) |
| sin_f64_n1048576 | tenferro-cuda-eager | sin_f64_n1048576 untimed 84.1 ms is 1630% of the 5.2 ms timed region (budget 20%) |
| cos_f64_n1048576 | tenferro-cuda-eager | cos_f64_n1048576 untimed 84.1 ms is 1608% of the 5.2 ms timed region (budget 20%) |
| tanh_f64_n1048576 | tenferro-cuda-eager | tanh_f64_n1048576 untimed 97.0 ms is 2132% of the 4.5 ms timed region (budget 20%) |
| sqrt_f64_n1048576 | tenferro-cuda-eager | sqrt_f64_n1048576 untimed 89.6 ms is 2026% of the 4.4 ms timed region (budget 20%) |
| rsqrt_f64_n1048576 | tenferro-cuda-eager | rsqrt_f64_n1048576 untimed 100.5 ms is 2293% of the 4.4 ms timed region (budget 20%) |
| compare_f64_n1048576 | tenferro-cuda-eager | compare_f64_n1048576 untimed 63.0 ms is 864% of the 7.3 ms timed region (budget 20%) |
| where_select_f64_n1048576 | tenferro-cuda-eager | where_select_f64_n1048576 untimed 93.6 ms is 1426% of the 6.6 ms timed region (budget 20%) |
| clamp_f64_n1048576 | tenferro-cuda-eager | clamp_f64_n1048576 untimed 82.6 ms is 390% of the 21.1 ms timed region (budget 20%) |
| reduce_sum_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_sum_contiguous_axis_f64_n1048576 untimed 23.3 ms is 46% of the 50.5 ms timed region (budget 20%) |
| reduce_sum_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_sum_strided_axis_f64_n1048576 untimed 20.6 ms is 38% of the 54.6 ms timed region (budget 20%) |
| reduce_prod_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_prod_contiguous_axis_f64_n1048576 untimed 19.5 ms is 38% of the 51.7 ms timed region (budget 20%) |
| reduce_prod_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_prod_strided_axis_f64_n1048576 untimed 23.3 ms is 43% of the 54.4 ms timed region (budget 20%) |
| reduce_max_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_max_contiguous_axis_f64_n1048576 untimed 22.2 ms is 42% of the 53.0 ms timed region (budget 20%) |
| reduce_max_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_max_strided_axis_f64_n1048576 untimed 20.4 ms is 35% of the 57.9 ms timed region (budget 20%) |
| reduce_min_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_min_contiguous_axis_f64_n1048576 untimed 22.3 ms is 43% of the 52.5 ms timed region (budget 20%) |
| reduce_min_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_min_strided_axis_f64_n1048576 untimed 20.2 ms is 35% of the 57.7 ms timed region (budget 20%) |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_sum_squares_contiguous_axis_f64_n1048576 untimed 19.2 ms is 40% of the 47.9 ms timed region (budget 20%) |
| reduce_sum_squares_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_sum_squares_strided_axis_f64_n1048576 untimed 20.4 ms is 37% of the 54.6 ms timed region (budget 20%) |
| reduce_mean_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_mean_contiguous_axis_f64_n1048576 untimed 17.6 ms is 40% of the 43.9 ms timed region (budget 20%) |
| reduce_mean_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_mean_strided_axis_f64_n1048576 untimed 18.3 ms is 37% of the 49.4 ms timed region (budget 20%) |
| scale_real_f64_n1048576 | tenferro-cuda-eager | scale_real_f64_n1048576 untimed 85.4 ms is 1338% of the 6.4 ms timed region (budget 20%) |
| scale_complex_c64_n1048576 | tenferro-cuda-eager | scale_complex_c64_n1048576 untimed 137.1 ms is 2196% of the 6.2 ms timed region (budget 20%) |
| add_f64_n1048576 | pytorch-cuda | add_f64_n1048576 untimed 470.4 ms is 53942% of the 0.9 ms timed region (budget 20%) |
| sub_f64_n1048576 | pytorch-cuda | sub_f64_n1048576 untimed 299.5 ms is 5203% of the 5.8 ms timed region (budget 20%) |
| mul_f64_n1048576 | pytorch-cuda | mul_f64_n1048576 untimed 287.5 ms is 4870% of the 5.9 ms timed region (budget 20%) |
| div_f64_n1048576 | pytorch-cuda | div_f64_n1048576 untimed 298.3 ms is 4783% of the 6.2 ms timed region (budget 20%) |
| rem_f64_n1048576 | pytorch-cuda | rem_f64_n1048576 untimed 306.1 ms is 5222% of the 5.9 ms timed region (budget 20%) |
| pow_f64_n1048576 | pytorch-cuda | pow_f64_n1048576 untimed 310.4 ms is 2204% of the 14.1 ms timed region (budget 20%) |
| maximum_f64_n1048576 | pytorch-cuda | maximum_f64_n1048576 untimed 268.3 ms is 4590% of the 5.8 ms timed region (budget 20%) |
| minimum_f64_n1048576 | pytorch-cuda | minimum_f64_n1048576 untimed 155.4 ms is 2664% of the 5.8 ms timed region (budget 20%) |
| neg_f64_n1048576 | pytorch-cuda | neg_f64_n1048576 untimed 251.4 ms is 6622% of the 3.8 ms timed region (budget 20%) |
| abs_f64_n1048576 | pytorch-cuda | abs_f64_n1048576 untimed 269.6 ms is 7008% of the 3.8 ms timed region (budget 20%) |
| sign_f64_n1048576 | pytorch-cuda | sign_f64_n1048576 untimed 270.1 ms is 7108% of the 3.8 ms timed region (budget 20%) |
| conj_c64_n1048576 | pytorch-cuda | conj_c64_n1048576 untimed 248.8 ms is 4296% of the 5.8 ms timed region (budget 20%) |
| exp_f64_n1048576 | pytorch-cuda | exp_f64_n1048576 untimed 291.7 ms is 7288% of the 4.0 ms timed region (budget 20%) |
| expm1_f64_n1048576 | pytorch-cuda | expm1_f64_n1048576 untimed 288.7 ms is 6067% of the 4.8 ms timed region (budget 20%) |
| log_f64_n1048576 | pytorch-cuda | log_f64_n1048576 untimed 286.6 ms is 4709% of the 6.1 ms timed region (budget 20%) |
| log1p_f64_n1048576 | pytorch-cuda | log1p_f64_n1048576 untimed 287.9 ms is 8819% of the 3.3 ms timed region (budget 20%) |
| erf_f64_n1048576 | pytorch-cuda | erf_f64_n1048576 untimed 302.6 ms is 4350% of the 7.0 ms timed region (budget 20%) |
| sin_f64_n1048576 | pytorch-cuda | sin_f64_n1048576 untimed 285.1 ms is 5271% of the 5.4 ms timed region (budget 20%) |
| cos_f64_n1048576 | pytorch-cuda | cos_f64_n1048576 untimed 285.7 ms is 5234% of the 5.5 ms timed region (budget 20%) |
| tanh_f64_n1048576 | pytorch-cuda | tanh_f64_n1048576 untimed 198.2 ms is 4845% of the 4.1 ms timed region (budget 20%) |
| sqrt_f64_n1048576 | pytorch-cuda | sqrt_f64_n1048576 untimed 91.1 ms is 2331% of the 3.9 ms timed region (budget 20%) |
| rsqrt_f64_n1048576 | pytorch-cuda | rsqrt_f64_n1048576 untimed 79.6 ms is 2034% of the 3.9 ms timed region (budget 20%) |
| compare_f64_n1048576 | pytorch-cuda | compare_f64_n1048576 untimed 91.4 ms is 1260% of the 7.3 ms timed region (budget 20%) |
| where_select_f64_n1048576 | pytorch-cuda | where_select_f64_n1048576 untimed 103.8 ms is 1544% of the 6.7 ms timed region (budget 20%) |
| clamp_f64_n1048576 | pytorch-cuda | clamp_f64_n1048576 untimed 74.4 ms is 1477% of the 5.0 ms timed region (budget 20%) |
| reduce_sum_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_sum_contiguous_axis_f64_n1048576 untimed 32.4 ms is 101% of the 32.1 ms timed region (budget 20%) |
| reduce_sum_strided_axis_f64_n1048576 | pytorch-cuda | reduce_sum_strided_axis_f64_n1048576 untimed 26.1 ms is 51% of the 51.0 ms timed region (budget 20%) |
| reduce_prod_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_prod_contiguous_axis_f64_n1048576 untimed 21.0 ms is 66% of the 31.8 ms timed region (budget 20%) |
| reduce_prod_strided_axis_f64_n1048576 | pytorch-cuda | reduce_prod_strided_axis_f64_n1048576 untimed 930.2 ms is 3334% of the 27.9 ms timed region (budget 20%) |
| reduce_max_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_max_contiguous_axis_f64_n1048576 untimed 22.5 ms is 72% of the 31.1 ms timed region (budget 20%) |
| reduce_max_strided_axis_f64_n1048576 | pytorch-cuda | reduce_max_strided_axis_f64_n1048576 untimed 18.3 ms is 35% of the 52.3 ms timed region (budget 20%) |
| reduce_min_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_min_contiguous_axis_f64_n1048576 untimed 21.7 ms is 70% of the 30.8 ms timed region (budget 20%) |
| reduce_min_strided_axis_f64_n1048576 | pytorch-cuda | reduce_min_strided_axis_f64_n1048576 untimed 22.4 ms is 42% of the 52.8 ms timed region (budget 20%) |
| reduce_mean_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_mean_contiguous_axis_f64_n1048576 untimed 21.3 ms is 68% of the 31.1 ms timed region (budget 20%) |
| reduce_mean_strided_axis_f64_n1048576 | pytorch-cuda | reduce_mean_strided_axis_f64_n1048576 untimed 23.8 ms is 44% of the 54.4 ms timed region (budget 20%) |
| scale_real_f64_n1048576 | pytorch-cuda | scale_real_f64_n1048576 untimed 83.3 ms is 1792% of the 4.6 ms timed region (budget 20%) |
| scale_complex_c64_n1048576 | pytorch-cuda | scale_complex_c64_n1048576 untimed 151.9 ms is 2557% of the 5.9 ms timed region (budget 20%) |
| add_f64_n1048576 | jax-cuda | add_f64_n1048576 untimed 720.8 ms is 1905% of the 37.8 ms timed region (budget 20%) |
| sub_f64_n1048576 | jax-cuda | sub_f64_n1048576 untimed 406.3 ms is 1001% of the 40.6 ms timed region (budget 20%) |
| mul_f64_n1048576 | jax-cuda | mul_f64_n1048576 untimed 191.9 ms is 512% of the 37.5 ms timed region (budget 20%) |
| div_f64_n1048576 | jax-cuda | div_f64_n1048576 untimed 370.9 ms is 901% of the 41.1 ms timed region (budget 20%) |
| rem_f64_n1048576 | jax-cuda | rem_f64_n1048576 untimed 417.1 ms is 1193% of the 35.0 ms timed region (budget 20%) |
| pow_f64_n1048576 | jax-cuda | pow_f64_n1048576 untimed 214.6 ms is 569% of the 37.7 ms timed region (budget 20%) |
| maximum_f64_n1048576 | jax-cuda | maximum_f64_n1048576 untimed 343.7 ms is 861% of the 39.9 ms timed region (budget 20%) |
| minimum_f64_n1048576 | jax-cuda | minimum_f64_n1048576 untimed 185.5 ms is 490% of the 37.9 ms timed region (budget 20%) |
| neg_f64_n1048576 | jax-cuda | neg_f64_n1048576 untimed 330.8 ms is 911% of the 36.3 ms timed region (budget 20%) |
| abs_f64_n1048576 | jax-cuda | abs_f64_n1048576 untimed 361.1 ms is 1009% of the 35.8 ms timed region (budget 20%) |
| sign_f64_n1048576 | jax-cuda | sign_f64_n1048576 untimed 367.6 ms is 839% of the 43.8 ms timed region (budget 20%) |
| conj_c64_n1048576 | jax-cuda | conj_c64_n1048576 untimed 400.7 ms is 2060% of the 19.5 ms timed region (budget 20%) |
| exp_f64_n1048576 | jax-cuda | exp_f64_n1048576 untimed 373.4 ms is 866% of the 43.1 ms timed region (budget 20%) |
| expm1_f64_n1048576 | jax-cuda | expm1_f64_n1048576 untimed 377.1 ms is 799% of the 47.2 ms timed region (budget 20%) |
| log_f64_n1048576 | jax-cuda | log_f64_n1048576 untimed 393.4 ms is 895% of the 44.0 ms timed region (budget 20%) |
| log1p_f64_n1048576 | jax-cuda | log1p_f64_n1048576 untimed 405.6 ms is 1026% of the 39.5 ms timed region (budget 20%) |
| erf_f64_n1048576 | jax-cuda | erf_f64_n1048576 untimed 384.1 ms is 789% of the 48.7 ms timed region (budget 20%) |
| sin_f64_n1048576 | jax-cuda | sin_f64_n1048576 untimed 334.5 ms is 842% of the 39.7 ms timed region (budget 20%) |
| cos_f64_n1048576 | jax-cuda | cos_f64_n1048576 untimed 265.9 ms is 813% of the 32.7 ms timed region (budget 20%) |
| tanh_f64_n1048576 | jax-cuda | tanh_f64_n1048576 untimed 145.5 ms is 444% of the 32.8 ms timed region (budget 20%) |
| sqrt_f64_n1048576 | jax-cuda | sqrt_f64_n1048576 untimed 131.4 ms is 397% of the 33.1 ms timed region (budget 20%) |
| rsqrt_f64_n1048576 | jax-cuda | rsqrt_f64_n1048576 untimed 137.1 ms is 286% of the 47.9 ms timed region (budget 20%) |
| compare_f64_n1048576 | jax-cuda | compare_f64_n1048576 untimed 103.5 ms is 280% of the 36.9 ms timed region (budget 20%) |
| where_select_f64_n1048576 | jax-cuda | where_select_f64_n1048576 untimed 141.7 ms is 360% of the 39.4 ms timed region (budget 20%) |
| clamp_f64_n1048576 | jax-cuda | clamp_f64_n1048576 untimed 135.8 ms is 411% of the 33.1 ms timed region (budget 20%) |
| reduce_sum_contiguous_axis_f64_n1048576 | jax-cuda | reduce_sum_contiguous_axis_f64_n1048576 untimed 201.5 ms is 584% of the 34.5 ms timed region (budget 20%) |
| reduce_sum_strided_axis_f64_n1048576 | jax-cuda | reduce_sum_strided_axis_f64_n1048576 untimed 154.1 ms is 457% of the 33.7 ms timed region (budget 20%) |
| reduce_prod_contiguous_axis_f64_n1048576 | jax-cuda | reduce_prod_contiguous_axis_f64_n1048576 untimed 260.3 ms is 649% of the 40.1 ms timed region (budget 20%) |
| reduce_prod_strided_axis_f64_n1048576 | jax-cuda | reduce_prod_strided_axis_f64_n1048576 untimed 150.3 ms is 423% of the 35.6 ms timed region (budget 20%) |
| reduce_max_contiguous_axis_f64_n1048576 | jax-cuda | reduce_max_contiguous_axis_f64_n1048576 untimed 319.5 ms is 821% of the 38.9 ms timed region (budget 20%) |
| reduce_max_strided_axis_f64_n1048576 | jax-cuda | reduce_max_strided_axis_f64_n1048576 untimed 218.6 ms is 668% of the 32.7 ms timed region (budget 20%) |
| reduce_min_contiguous_axis_f64_n1048576 | jax-cuda | reduce_min_contiguous_axis_f64_n1048576 untimed 93.0 ms is 280% of the 33.2 ms timed region (budget 20%) |
| reduce_min_strided_axis_f64_n1048576 | jax-cuda | reduce_min_strided_axis_f64_n1048576 untimed 121.5 ms is 390% of the 31.2 ms timed region (budget 20%) |
| reduce_mean_contiguous_axis_f64_n1048576 | jax-cuda | reduce_mean_contiguous_axis_f64_n1048576 untimed 82.0 ms is 223% of the 36.8 ms timed region (budget 20%) |
| reduce_mean_strided_axis_f64_n1048576 | jax-cuda | reduce_mean_strided_axis_f64_n1048576 untimed 115.9 ms is 311% of the 37.3 ms timed region (budget 20%) |
| scale_real_f64_n1048576 | jax-cuda | scale_real_f64_n1048576 untimed 136.8 ms is 301% of the 45.5 ms timed region (budget 20%) |
| scale_complex_c64_n1048576 | jax-cuda | scale_complex_c64_n1048576 untimed 209.6 ms is 824% of the 25.4 ms timed region (budget 20%) |
