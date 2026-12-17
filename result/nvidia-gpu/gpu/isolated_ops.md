# gpu/isolated_ops: CUDA public API benchmark

Measured cells: **152**. Unsupported cells: **4**, including **0** numerically verified but timing-excluded cells. Unsupported cells do not count as measured coverage.

Logical traffic: this run measured a plain device copy of 67108864 bytes at **1413.7 GB/s** on this device. Every record carries the logical bytes the case must move per operation and the ratio of the case's implied rate to that copy rate, in the sampling table below. Logical bytes are the declared array sizes, not device DRAM traffic: a case whose operands stay in cache moves less DRAM than its arrays suggest, so a ratio above 1 is recorded, not rejected.

Raw run: `data/results/nvidia-gpu/gpu/isolated_ops/20261217_134958/`.

Isolated public APIs and explicit unsupported timing contracts. Issue 155.

This run compiled **3 NVRTC modules** in 1 of its arms, because the CUDA artifact cache started cold. The untimed wall of the cases that compiled is **16.9 s** of its 31.6 s of recorded case wall clock, and that wall also holds their fixture read, transfers and verification, so it is not a compile time.

Values are median (IQR) **µs per operation**. Samples time batches of declared operations plus device synchronization; retained output memory is limited to 256 MiB. Batch counts and raw durations are preserved in JSONL.

Cases marked † (**11** of 39) were sampled with a different number of operations per sample on different arms (see Ops/sample in the sampling table). Each value is still per operation, but the arms amortise launch and synchronization over different batch sizes, so a ratio between their columns is approximate and is not presented as a like-for-like comparison.

Setup, input transfers, library/plan initialization, JIT compilation, validation downloads and output destruction are outside timing. Intrinsic output allocation is inside timing; output-reuse rows instead use preallocated destinations across samples. Accumulating destinations are restored from prepared GPU seeds and synchronized before every batch clock, including initialization and calibration. Direct and eager each use one entered session across samples; direct FFT uses cached `FftExecutor`. JAX eager and compiled JIT are separate arms.

All measured output elements are checked against independently generated NumPy/SciPy reference results before and after sampling. Unsupported rows include unavailable APIs and APIs whose internal setup cannot be excluded; these are not performance measurements. Short batches limited by output memory remain identifiable in the sampling table.

Axis-specific cases declare a `layout_class` (`contiguous_axis` or `strided_axis`) in both the case id and the Layout class column (`tenferro-benchmark#626`). Backends are paired by physical memory access pattern in their native layout (column-major `tenferro-*` vs row-major `pytorch-*`/`jax-*`), and both classes are reported as separate rows.

| Case | Layout class | tenferro-cuda-direct | tenferro-cuda-direct launches/op | pytorch-cuda | jax-cuda |
| --- | --- | ---: | ---: | ---: | ---: |
| add_f64_n1048576 | — | 13.094 (0.123) | 1 | 12.155 (0.404) | 39.900 (4.622) |
| sub_f64_n1048576 | — | 13.081 (0.190) | 1 | 12.056 (0.202) | 49.116 (0.542) |
| mul_f64_n1048576 | — | 13.125 (0.281) | 1 | 12.070 (0.191) | 48.697 (0.855) |
| div_f64_n1048576 | — | 13.101 (0.192) | 1 | 13.437 (0.092) | 34.545 (2.024) |
| rem_f64_n1048576 | — | 12.374 (0.027) | 1 | 11.999 (0.254) | 34.165 (0.371) |
| pow_f64_n1048576 | — | 25.671 (0.033) | 1 | 29.149 (0.032) | 43.096 (0.428) |
| maximum_f64_n1048576 | — | 12.281 (0.061) | 1 | 11.910 (0.118) | 39.535 (0.406) |
| minimum_f64_n1048576 | — | 12.270 (0.050) | 1 | 12.062 (0.245) | 39.398 (0.685) |
| neg_f64_n1048576 | — | 8.690 (0.041) | 1 | 7.748 (0.042) | 39.230 (0.263) |
| abs_f64_n1048576 | — | 8.730 (0.040) | 1 | 7.727 (0.057) | 32.314 (0.458) |
| sign_f64_n1048576 | — | 8.902 (0.046) | 1 | 7.742 (0.042) | 32.716 (0.394) |
| conj_c64_n1048576 | — | 25.182 (0.228) | 1 | 25.296 (0.282) | 34.550 (3.385) |
| exp_f64_n1048576 | — | 9.420 (0.042) | 1 | 8.208 (0.031) | 33.490 (0.285) |
| expm1_f64_n1048576 | — | 10.295 (0.036) | 1 | 9.616 (0.030) | 40.263 (0.349) |
| log_f64_n1048576 | — | 12.079 (0.028) | 1 | 12.490 (0.045) | 32.391 (0.396) |
| log1p_f64_n1048576 | — | 12.081 (0.027) | 1 | 12.791 (0.050) | 32.818 (1.897) |
| erf_f64_n1048576 | — | 14.033 (0.022) | 1 | 14.313 (0.073) | 55.010 (8.393) |
| sin_f64_n1048576 | — | 10.771 (0.027) | 1 | 10.893 (0.043) | 39.454 (0.390) |
| cos_f64_n1048576 | — | 10.885 (0.020) | 1 | 10.978 (0.054) | 40.085 (0.759) |
| tanh_f64_n1048576 | — | 9.421 (0.026) | 1 | 8.089 (0.050) | 39.850 (0.401) |
| sqrt_f64_n1048576 | — | 9.152 (0.032) | 1 | 7.785 (0.057) | 39.870 (0.202) |
| rsqrt_f64_n1048576 | — | 9.060 (0.024) | 1 | 7.749 (0.074) | 61.502 (5.558) |
| compare_f64_n1048576 † | — | 7.567 (0.016) | 1 | 6.782 (0.022) | 35.061 (0.462) |
| where_select_f64_n1048576 | — | 13.575 (0.030) | 1 | 13.535 (0.145) | 38.516 (0.349) |
| clamp_f64_n1048576 | — | 30.814 (0.119) | 3 | 10.237 (0.038) | 35.735 (0.418) |
| reduce_sum_f64_n1048576 † | — | 14.705 (0.010) (superseded) | — | 7.092 (0.003) (superseded) | 75.960 (1.141) (superseded) |
| reduce_sum_contiguous_axis_f64_n1048576 † | contiguous_axis | 13.189 (0.013) | 2 | 6.963 (0.007) | 37.701 (0.227) |
| reduce_sum_strided_axis_f64_n1048576 † | strided_axis | 14.244 (0.011) | 2 | 12.710 (0.007) | 44.577 (5.475) |
| reduce_prod_f64_n1048576 † | — | 14.675 (0.021) (superseded) | — | 7.173 (0.015) (superseded) | 43.792 (0.837) (superseded) |
| reduce_prod_contiguous_axis_f64_n1048576 † | contiguous_axis | 13.491 (0.019) | 2 | 6.979 (0.006) | 37.409 (0.144) |
| reduce_prod_strided_axis_f64_n1048576 † | strided_axis | 14.202 (0.012) | 2 | 12.813 (0.010) | 36.519 (0.298) |
| reduce_max_f64_n1048576 † | — | 15.630 (0.017) (superseded) | — | 7.301 (0.010) (superseded) | 72.734 (2.290) (superseded) |
| reduce_max_contiguous_axis_f64_n1048576 † | contiguous_axis | 13.652 (0.014) | 2 | 7.068 (0.007) | 37.696 (0.284) |
| reduce_max_strided_axis_f64_n1048576 † | strided_axis | 15.153 (0.014) | 2 | 12.863 (0.014) | 36.050 (0.238) |
| reduce_min_f64_n1048576 † | — | 15.681 (0.019) (superseded) | — | 7.218 (0.015) (superseded) | 76.168 (4.853) (superseded) |
| reduce_min_contiguous_axis_f64_n1048576 † | contiguous_axis | 13.690 (0.013) | 2 | 7.068 (0.006) | 37.251 (4.240) |
| reduce_min_strided_axis_f64_n1048576 † | strided_axis | 15.139 (0.013) | 2 | 12.841 (0.010) | 36.110 (0.307) |
| reduce_sum_squares_f64_n1048576 | — | 14.691 (0.006) (superseded) | — | unsupported | unsupported |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | contiguous_axis | 12.528 (0.010) | 2 | unsupported | unsupported |
| reduce_sum_squares_strided_axis_f64_n1048576 | strided_axis | 14.211 (0.006) | 2 | unsupported | unsupported |
| reduce_mean_f64_n1048576 † | — | 20.595 (0.011) (superseded) | — | 7.080 (0.019) (superseded) | 76.979 (14.570) (superseded) |
| reduce_mean_contiguous_axis_f64_n1048576 † | contiguous_axis | 20.000 (0.028) | 3 | 6.911 (0.006) | 39.302 (0.261) |
| reduce_mean_strided_axis_f64_n1048576 † | strided_axis | 19.491 (0.021) | 3 | 12.762 (0.006) | 39.869 (0.232) |
| scale_real_f64_n1048576 | — | 13.093 (0.029) | 1 | 9.432 (0.032) | 41.103 (0.228) |
| scale_complex_c64_n1048576 | — | 26.863 (0.245) | 1 | 25.632 (0.421) | 42.388 (1.313) |

## API-inclusive eager results

These values include eager dispatch through the `EagerTensor` API and any AD bookkeeping or output wrapping performed by the call.

| Case | Layout class | tenferro-cuda-eager | tenferro-cuda-eager launches/op |
| --- | --- | ---: | ---: |
| add_f64_n1048576 | — | 12.938 (0.168) | 1 |
| sub_f64_n1048576 | — | 13.144 (0.272) | 1 |
| mul_f64_n1048576 | — | 13.033 (0.264) | 1 |
| div_f64_n1048576 | — | 13.024 (0.203) | 1 |
| rem_f64_n1048576 | — | 12.249 (0.035) | 1 |
| pow_f64_n1048576 | — | 25.556 (0.019) | 1 |
| maximum_f64_n1048576 | — | 12.161 (0.062) | 1 |
| minimum_f64_n1048576 | — | 12.169 (0.032) | 1 |
| neg_f64_n1048576 | — | 8.621 (0.046) | 1 |
| abs_f64_n1048576 | — | 8.685 (0.027) | 1 |
| sign_f64_n1048576 | — | 8.860 (0.045) | 1 |
| conj_c64_n1048576 | — | 24.931 (0.138) | 1 |
| exp_f64_n1048576 | — | 9.310 (0.028) | 1 |
| expm1_f64_n1048576 | — | 10.179 (0.021) | 1 |
| log_f64_n1048576 | — | 11.972 (0.020) | 1 |
| log1p_f64_n1048576 | — | 11.967 (0.029) | 1 |
| erf_f64_n1048576 | — | 13.946 (0.018) | 1 |
| sin_f64_n1048576 | — | 10.634 (0.030) | 1 |
| cos_f64_n1048576 | — | 10.781 (0.022) | 1 |
| tanh_f64_n1048576 | — | 9.393 (0.037) | 1 |
| sqrt_f64_n1048576 | — | 9.117 (0.021) | 1 |
| rsqrt_f64_n1048576 | — | 9.022 (0.031) | 1 |
| compare_f64_n1048576 † | — | 7.433 (0.018) | 1 |
| where_select_f64_n1048576 | — | 13.555 (0.046) | 1 |
| clamp_f64_n1048576 | — | 44.622 (0.222) | 4 |
| reduce_sum_f64_n1048576 † | — | 14.916 (0.022) (superseded) | — |
| reduce_sum_contiguous_axis_f64_n1048576 † | contiguous_axis | 12.938 (0.019) | 2 |
| reduce_sum_strided_axis_f64_n1048576 † | strided_axis | 14.009 (0.026) | 2 |
| reduce_prod_f64_n1048576 † | — | 14.833 (0.010) (superseded) | — |
| reduce_prod_contiguous_axis_f64_n1048576 † | contiguous_axis | 13.309 (0.021) | 2 |
| reduce_prod_strided_axis_f64_n1048576 † | strided_axis | 13.949 (0.013) | 2 |
| reduce_max_f64_n1048576 † | — | 15.780 (0.023) (superseded) | — |
| reduce_max_contiguous_axis_f64_n1048576 † | contiguous_axis | 13.538 (0.015) | 2 |
| reduce_max_strided_axis_f64_n1048576 † | strided_axis | 14.851 (0.014) | 2 |
| reduce_min_f64_n1048576 † | — | 15.809 (0.017) (superseded) | — |
| reduce_min_contiguous_axis_f64_n1048576 † | contiguous_axis | 13.564 (0.015) | 2 |
| reduce_min_strided_axis_f64_n1048576 † | strided_axis | 14.853 (0.014) | 2 |
| reduce_sum_squares_f64_n1048576 | — | 14.897 (0.014) (superseded) | — |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | contiguous_axis | 12.415 (0.015) | 2 |
| reduce_sum_squares_strided_axis_f64_n1048576 | strided_axis | 13.981 (0.009) | 2 |
| reduce_mean_f64_n1048576 † | — | 20.689 (0.017) (superseded) | — |
| reduce_mean_contiguous_axis_f64_n1048576 † | contiguous_axis | 19.759 (0.029) | 3 |
| reduce_mean_strided_axis_f64_n1048576 † | strided_axis | 19.455 (0.053) | 3 |
| scale_real_f64_n1048576 | — | 12.988 (0.048) | 1 |
| scale_complex_c64_n1048576 | — | 26.803 (0.331) | 1 |

## Sampling

| Case | Backend | Ops/sample | Samples | Median batch ms | Bytes/op | Copy ratio | Verification error/tolerance |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| abs_f64_n1048576 | jax-cuda | 32 | 15 | 1.034 | 16777216 | 0.367 | 0 |
| abs_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.247 | 16777216 | 1.536 | 0 |
| abs_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.279 | 16777216 | 1.359 | 0 |
| abs_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.278 | 16777216 | 1.366 | 0 |
| add_f64_n1048576 | jax-cuda | 32 | 15 | 1.277 | 25165824 | 0.446 | 0 |
| add_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.389 | 25165824 | 1.465 | 0 |
| add_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.419 | 25165824 | 1.360 | 0 |
| add_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.414 | 25165824 | 1.376 | 0 |
| clamp_f64_n1048576 | jax-cuda | 32 | 15 | 1.144 | 16777232 | 0.332 | 0 |
| clamp_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.328 | 16777232 | 1.159 | 0 |
| clamp_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.986 | 16777232 | 0.385 | 0 |
| clamp_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 1.428 | 16777232 | 0.266 | 0 |
| compare_f64_n1048576 | jax-cuda | 64 | 15 | 2.244 | 17825792 | 0.360 | 0 |
| compare_f64_n1048576 | pytorch-cuda | 128 | 15 | 0.868 | 17825792 | 1.859 | 0 |
| compare_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 0.969 | 17825792 | 1.666 | 0 |
| compare_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 0.951 | 17825792 | 1.696 | 0 |
| conj_c64_n1048576 | jax-cuda | 16 | 15 | 0.553 | 33554432 | 0.687 | 0 |
| conj_c64_n1048576 | pytorch-cuda | 16 | 15 | 0.405 | 33554432 | 0.938 | 0 |
| conj_c64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.403 | 33554432 | 0.943 | 0 |
| conj_c64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.399 | 33554432 | 0.952 | 0 |
| cos_f64_n1048576 | jax-cuda | 32 | 15 | 1.283 | 16777216 | 0.296 | 5.905e-08 |
| cos_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.351 | 16777216 | 1.081 | 5.905e-08 |
| cos_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.348 | 16777216 | 1.090 | 5.905e-08 |
| cos_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.345 | 16777216 | 1.101 | 5.905e-08 |
| div_f64_n1048576 | jax-cuda | 32 | 15 | 1.105 | 25165824 | 0.515 | 0 |
| div_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.430 | 25165824 | 1.325 | 0 |
| div_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.419 | 25165824 | 1.359 | 0 |
| div_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.417 | 25165824 | 1.367 | 0 |
| erf_f64_n1048576 | jax-cuda | 32 | 15 | 1.760 | 16777216 | 0.216 | 8.536e-08 |
| erf_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.458 | 16777216 | 0.829 | 8.536e-08 |
| erf_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.449 | 16777216 | 0.846 | 8.536e-08 |
| erf_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.446 | 16777216 | 0.851 | 8.536e-08 |
| exp_f64_n1048576 | jax-cuda | 32 | 15 | 1.072 | 16777216 | 0.354 | 1.095e-07 |
| exp_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.263 | 16777216 | 1.446 | 1.095e-07 |
| exp_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.301 | 16777216 | 1.260 | 1.095e-07 |
| exp_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.298 | 16777216 | 1.275 | 1.095e-07 |
| expm1_f64_n1048576 | jax-cuda | 32 | 15 | 1.288 | 16777216 | 0.295 | 7.39e-08 |
| expm1_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.308 | 16777216 | 1.234 | 7.39e-08 |
| expm1_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.329 | 16777216 | 1.153 | 7.39e-08 |
| expm1_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.326 | 16777216 | 1.166 | 7.39e-08 |
| log1p_f64_n1048576 | jax-cuda | 32 | 15 | 1.050 | 16777216 | 0.362 | 1.11e-07 |
| log1p_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.409 | 16777216 | 0.928 | 1.11e-07 |
| log1p_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.387 | 16777216 | 0.982 | 1.11e-07 |
| log1p_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.383 | 16777216 | 0.992 | 1.11e-07 |
| log_f64_n1048576 | jax-cuda | 32 | 15 | 1.037 | 16777216 | 0.366 | 4.308e-08 |
| log_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.400 | 16777216 | 0.950 | 4.308e-08 |
| log_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.387 | 16777216 | 0.983 | 4.308e-08 |
| log_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.383 | 16777216 | 0.991 | 4.308e-08 |
| maximum_f64_n1048576 | jax-cuda | 32 | 15 | 1.265 | 25165824 | 0.450 | 0 |
| maximum_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.381 | 25165824 | 1.495 | 0 |
| maximum_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.393 | 25165824 | 1.450 | 0 |
| maximum_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.389 | 25165824 | 1.464 | 0 |
| minimum_f64_n1048576 | jax-cuda | 32 | 15 | 1.261 | 25165824 | 0.452 | 0 |
| minimum_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.386 | 25165824 | 1.476 | 0 |
| minimum_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.393 | 25165824 | 1.451 | 0 |
| minimum_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.389 | 25165824 | 1.463 | 0 |
| mul_f64_n1048576 | jax-cuda | 32 | 15 | 1.558 | 25165824 | 0.366 | 0 |
| mul_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.386 | 25165824 | 1.475 | 0 |
| mul_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.420 | 25165824 | 1.356 | 0 |
| mul_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.417 | 25165824 | 1.366 | 0 |
| neg_f64_n1048576 | jax-cuda | 32 | 15 | 1.255 | 16777216 | 0.303 | 0 |
| neg_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.248 | 16777216 | 1.532 | 0 |
| neg_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.278 | 16777216 | 1.366 | 0 |
| neg_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.276 | 16777216 | 1.377 | 0 |
| pow_f64_n1048576 | jax-cuda | 32 | 15 | 1.379 | 25165824 | 0.413 | 1.48e-07 |
| pow_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.933 | 25165824 | 0.611 | 1.48e-07 |
| pow_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.821 | 25165824 | 0.693 | 1.48e-07 |
| pow_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.818 | 25165824 | 0.697 | 1.48e-07 |
| reduce_max_f64_n1048576 † | — | 15.630 (0.017) (superseded) | — | 7.301 (0.010) (superseded) | 72.734 (2.290) (superseded) |
| reduce_max_contiguous_axis_f64_n1048576 | jax-cuda | 64 | 15 | 2.413 | 8396800 | 0.158 | 0 |
| reduce_max_f64_n1048576 † | — | 15.630 (0.017) (superseded) | — | 7.301 (0.010) (superseded) | 72.734 (2.290) (superseded) |
| reduce_max_contiguous_axis_f64_n1048576 | pytorch-cuda | 512 | 15 | 3.619 | 8396800 | 0.840 | 0 |
| reduce_max_f64_n1048576 † | — | 15.630 (0.017) (superseded) | — | 7.301 (0.010) (superseded) | 72.734 (2.290) (superseded) |
| reduce_max_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.495 | 8396800 | 0.435 | 0 |
| reduce_max_f64_n1048576 † | — | 15.630 (0.017) (superseded) | — | 7.301 (0.010) (superseded) | 72.734 (2.290) (superseded) |
| reduce_max_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.466 | 8396800 | 0.439 | 0 |
| reduce_max_strided_axis_f64_n1048576 | jax-cuda | 64 | 15 | 2.307 | 8396800 | 0.165 | 0 |
| reduce_max_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.293 | 8396800 | 0.462 | 0 |
| reduce_max_strided_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.879 | 8396800 | 0.392 | 0 |
| reduce_max_strided_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.802 | 8396800 | 0.400 | 0 |
| reduce_mean_f64_n1048576 † | — | 20.595 (0.011) (superseded) | — | 7.080 (0.019) (superseded) | 76.979 (14.570) (superseded) |
| reduce_mean_contiguous_axis_f64_n1048576 | jax-cuda | 64 | 15 | 2.515 | 8396800 | 0.151 | 6.5e-09 |
| reduce_mean_f64_n1048576 † | — | 20.595 (0.011) (superseded) | — | 7.080 (0.019) (superseded) | 76.979 (14.570) (superseded) |
| reduce_mean_contiguous_axis_f64_n1048576 | pytorch-cuda | 512 | 15 | 3.538 | 8396800 | 0.859 | 3.9e-09 |
| reduce_mean_f64_n1048576 † | — | 20.595 (0.011) (superseded) | — | 7.080 (0.019) (superseded) | 76.979 (14.570) (superseded) |
| reduce_mean_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 2.560 | 8396800 | 0.297 | 4.759e-09 |
| reduce_mean_f64_n1048576 † | — | 20.595 (0.011) (superseded) | — | 7.080 (0.019) (superseded) | 76.979 (14.570) (superseded) |
| reduce_mean_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 2.529 | 8396800 | 0.301 | 4.759e-09 |
| reduce_mean_strided_axis_f64_n1048576 | jax-cuda | 64 | 15 | 2.552 | 8396800 | 0.149 | 6.28e-09 |
| reduce_mean_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.267 | 8396800 | 0.465 | 8.878e-09 |
| reduce_mean_strided_axis_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 2.495 | 8396800 | 0.305 | 7.425e-09 |
| reduce_mean_strided_axis_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 2.490 | 8396800 | 0.305 | 7.425e-09 |
| reduce_min_f64_n1048576 † | — | 15.681 (0.019) (superseded) | — | 7.218 (0.015) (superseded) | 76.168 (4.853) (superseded) |
| reduce_min_contiguous_axis_f64_n1048576 | jax-cuda | 64 | 15 | 2.384 | 8396800 | 0.159 | 0 |
| reduce_min_f64_n1048576 † | — | 15.681 (0.019) (superseded) | — | 7.218 (0.015) (superseded) | 76.168 (4.853) (superseded) |
| reduce_min_contiguous_axis_f64_n1048576 | pytorch-cuda | 512 | 15 | 3.619 | 8396800 | 0.840 | 0 |
| reduce_min_f64_n1048576 † | — | 15.681 (0.019) (superseded) | — | 7.218 (0.015) (superseded) | 76.168 (4.853) (superseded) |
| reduce_min_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.505 | 8396800 | 0.434 | 0 |
| reduce_min_f64_n1048576 † | — | 15.681 (0.019) (superseded) | — | 7.218 (0.015) (superseded) | 76.168 (4.853) (superseded) |
| reduce_min_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.472 | 8396800 | 0.438 | 0 |
| reduce_min_strided_axis_f64_n1048576 | jax-cuda | 64 | 15 | 2.311 | 8396800 | 0.164 | 0 |
| reduce_min_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.287 | 8396800 | 0.463 | 0 |
| reduce_min_strided_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.876 | 8396800 | 0.392 | 0 |
| reduce_min_strided_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.802 | 8396800 | 0.400 | 0 |
| reduce_prod_f64_n1048576 † | — | 14.675 (0.021) (superseded) | — | 7.173 (0.015) (superseded) | 43.792 (0.837) (superseded) |
| reduce_prod_contiguous_axis_f64_n1048576 | jax-cuda | 64 | 15 | 2.394 | 8396800 | 0.159 | 4.436e-06 |
| reduce_prod_f64_n1048576 † | — | 14.675 (0.021) (superseded) | — | 7.173 (0.015) (superseded) | 43.792 (0.837) (superseded) |
| reduce_prod_contiguous_axis_f64_n1048576 | pytorch-cuda | 512 | 15 | 3.573 | 8396800 | 0.851 | 4.216e-06 |
| reduce_prod_f64_n1048576 † | — | 14.675 (0.021) (superseded) | — | 7.173 (0.015) (superseded) | 43.792 (0.837) (superseded) |
| reduce_prod_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.454 | 8396800 | 0.440 | 3.55e-06 |
| reduce_prod_f64_n1048576 † | — | 14.675 (0.021) (superseded) | — | 7.173 (0.015) (superseded) | 43.792 (0.837) (superseded) |
| reduce_prod_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.407 | 8396800 | 0.446 | 3.55e-06 |
| reduce_prod_strided_axis_f64_n1048576 | jax-cuda | 64 | 15 | 2.337 | 8396800 | 0.163 | 4.219e-06 |
| reduce_prod_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.280 | 8396800 | 0.464 | 4.721e-06 |
| reduce_prod_strided_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.636 | 8396800 | 0.418 | 4.326e-06 |
| reduce_prod_strided_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.571 | 8396800 | 0.426 | 4.326e-06 |
| reduce_sum_f64_n1048576 † | — | 14.705 (0.010) (superseded) | — | 7.092 (0.003) (superseded) | 75.960 (1.141) (superseded) |
| reduce_sum_contiguous_axis_f64_n1048576 | jax-cuda | 64 | 15 | 2.413 | 8396800 | 0.158 | 4.449e-06 |
| reduce_sum_f64_n1048576 † | — | 14.705 (0.010) (superseded) | — | 7.092 (0.003) (superseded) | 75.960 (1.141) (superseded) |
| reduce_sum_contiguous_axis_f64_n1048576 | pytorch-cuda | 512 | 15 | 3.565 | 8396800 | 0.853 | 2.961e-06 |
| reduce_sum_f64_n1048576 † | — | 14.705 (0.010) (superseded) | — | 7.092 (0.003) (superseded) | 75.960 (1.141) (superseded) |
| reduce_sum_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.376 | 8396800 | 0.450 | 3.92e-06 |
| reduce_sum_f64_n1048576 † | — | 14.705 (0.010) (superseded) | — | 7.092 (0.003) (superseded) | 75.960 (1.141) (superseded) |
| reduce_sum_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.312 | 8396800 | 0.459 | 3.92e-06 |
| reduce_sum_squares_f64_n1048576 | — | 14.691 (0.006) (superseded) | — | unsupported | unsupported |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | jax-cuda | — | — | — | 8396800 | unavailable | No equivalent single axis-wise sum-of-squares API; multiplying then reducing is not used as a synthetic reference arm. |
| reduce_sum_squares_f64_n1048576 | — | 14.691 (0.006) (superseded) | — | unsupported | unsupported |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | pytorch-cuda | — | — | — | 8396800 | unavailable | No equivalent single axis-wise sum-of-squares API; multiplying then reducing is not used as a synthetic reference arm. |
| reduce_sum_squares_f64_n1048576 | — | 14.691 (0.006) (superseded) | — | unsupported | unsupported |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.207 | 8396800 | 0.474 | 3.293e-07 |
| reduce_sum_squares_f64_n1048576 | — | 14.691 (0.006) (superseded) | — | unsupported | unsupported |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.178 | 8396800 | 0.478 | 3.293e-07 |
| reduce_sum_squares_strided_axis_f64_n1048576 | jax-cuda | — | — | — | 8396800 | unavailable | No equivalent single axis-wise sum-of-squares API; multiplying then reducing is not used as a synthetic reference arm. |
| reduce_sum_squares_strided_axis_f64_n1048576 | pytorch-cuda | — | — | — | 8396800 | unavailable | No equivalent single axis-wise sum-of-squares API; multiplying then reducing is not used as a synthetic reference arm. |
| reduce_sum_squares_strided_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.638 | 8396800 | 0.418 | 3.123e-06 |
| reduce_sum_squares_strided_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.579 | 8396800 | 0.425 | 3.123e-06 |
| reduce_sum_strided_axis_f64_n1048576 | jax-cuda | 64 | 15 | 2.853 | 8396800 | 0.133 | 5.188e-06 |
| reduce_sum_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.254 | 8396800 | 0.467 | 7.036e-06 |
| reduce_sum_strided_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.647 | 8396800 | 0.417 | 6.393e-06 |
| reduce_sum_strided_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.586 | 8396800 | 0.424 | 6.393e-06 |
| rem_f64_n1048576 | jax-cuda | 32 | 15 | 1.093 | 25165824 | 0.521 | 0 |
| rem_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.384 | 25165824 | 1.484 | 0 |
| rem_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.396 | 25165824 | 1.439 | 0 |
| rem_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.392 | 25165824 | 1.453 | 0 |
| rsqrt_f64_n1048576 | jax-cuda | 32 | 15 | 1.968 | 16777216 | 0.193 | 6.504e-08 |
| rsqrt_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.248 | 16777216 | 1.532 | 6.504e-08 |
| rsqrt_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.290 | 16777216 | 1.310 | 6.504e-08 |
| rsqrt_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.289 | 16777216 | 1.315 | 6.504e-08 |
| scale_complex_c64_n1048576 | jax-cuda | 16 | 15 | 0.678 | 33554448 | 0.560 | 4.129e-08 |
| scale_complex_c64_n1048576 | pytorch-cuda | 16 | 15 | 0.410 | 33554448 | 0.926 | 0 |
| scale_complex_c64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.430 | 33554448 | 0.884 | 4.129e-08 |
| scale_complex_c64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.429 | 33554448 | 0.886 | 4.129e-08 |
| scale_real_f64_n1048576 | jax-cuda | 32 | 15 | 1.315 | 16777224 | 0.289 | 0 |
| scale_real_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.302 | 16777224 | 1.258 | 0 |
| scale_real_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.419 | 16777224 | 0.906 | 0 |
| scale_real_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.416 | 16777224 | 0.914 | 0 |
| sign_f64_n1048576 | jax-cuda | 32 | 15 | 1.047 | 16777216 | 0.363 | 0 |
| sign_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.248 | 16777216 | 1.533 | 0 |
| sign_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.285 | 16777216 | 1.333 | 0 |
| sign_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.284 | 16777216 | 1.340 | 0 |
| sin_f64_n1048576 | jax-cuda | 32 | 15 | 1.263 | 16777216 | 0.301 | 4.153e-08 |
| sin_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.349 | 16777216 | 1.090 | 4.153e-08 |
| sin_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.345 | 16777216 | 1.102 | 4.153e-08 |
| sin_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.340 | 16777216 | 1.116 | 4.153e-08 |
| sqrt_f64_n1048576 | jax-cuda | 32 | 15 | 1.276 | 16777216 | 0.298 | 0 |
| sqrt_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.249 | 16777216 | 1.524 | 0 |
| sqrt_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.293 | 16777216 | 1.297 | 0 |
| sqrt_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.292 | 16777216 | 1.302 | 0 |
| sub_f64_n1048576 | jax-cuda | 32 | 15 | 1.572 | 25165824 | 0.362 | 0 |
| sub_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.386 | 25165824 | 1.477 | 0 |
| sub_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.419 | 25165824 | 1.361 | 0 |
| sub_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.421 | 25165824 | 1.354 | 0 |
| tanh_f64_n1048576 | jax-cuda | 32 | 15 | 1.275 | 16777216 | 0.298 | 4.437e-08 |
| tanh_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.259 | 16777216 | 1.467 | 4.437e-08 |
| tanh_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.301 | 16777216 | 1.260 | 4.437e-08 |
| tanh_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.301 | 16777216 | 1.264 | 4.437e-08 |
| where_select_f64_n1048576 | jax-cuda | 32 | 15 | 1.232 | 26214400 | 0.481 | 0 |
| where_select_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.433 | 26214400 | 1.370 | 0 |
| where_select_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.434 | 26214400 | 1.366 | 0 |
| where_select_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.434 | 26214400 | 1.368 | 0 |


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
suite_file: /home/shinaoka/work/p43.3-a100/tenferro-benchmark/data/results/nvidia-gpu/gpu/routine_selection/20261217_134958/gpu_isolated_ops.yaml
timestamp: '2026-12-17T13:49:58+00:00'
tenferro_rs:
  path: /home/shinaoka/work/p43.3-a100/tenferro-benchmark/extern/tenferro-rs
  commit: 6ce8cc43bf5d78624d900c767fea7bc15be56bca
  dirty: false
  features:
  - cuda
  resolved_path: /home/shinaoka/work/p43.3-a100/tenferro-benchmark/extern/tenferro-rs
harness:
  path: /home/shinaoka/work/p43.3-a100/tenferro-benchmark
  commit: d72c2a1277c328540c97682d4fd06459870ede26
  dirty: null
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
  cpu: AMD EPYC 7713P 64-Core Processor
  logical_cpus: 64
  power:
    cpufreq_boost: '1'
    governor: schedutil
    scaling_max_freq_khz: '2000000'
    smt:
      active: '0'
      control: notsupported
  numa:
    nodes: 1
    cpulists:
      '0': 0-63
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
  l3_domains:
  - 0-7
  - 8-15
  - 16-23
  - 24-31
  - 32-39
  - 40-47
  - 48-55
  - 56-63
build:
  toolchain:
    rustc: null
    rustc_release: null
    rustflags: null
    target_cpu: null
environment:
  container: devcontainer
  hostname: primerose
  os: Linux-6.8.0-147-generic-x86_64-with-glibc2.39
  arch: x86_64
  cpu: x86_64
  affinity:
    pinning: none
    requested_measured_cpus: null
    observer_cpus: null
    override_of: null
    thread_budget: '1'
    measured_cpus: 0-3
    l3_domains:
    - 0-7
    - 8-15
    - 16-23
    - 24-31
    - 32-39
    - 40-47
    - 48-55
    - 56-63
    cpu_boost: enabled
    scaling_governor: schedutil
    scaling_driver: acpi-cpufreq
  env:
    OMP_NUM_THREADS: '1'
    OMP_THREAD_LIMIT: '1'
    RAYON_NUM_THREADS: '1'
    BENCHMARK_TARGET_PROFILE: nvidia-gpu
    OPENBLAS_NUM_THREADS: '1'
    MATMUL_NUM_THREADS: '1'
    MKL_NUM_THREADS: '1'
    CUDA_HOME: /opt/tenferro-benchmark-ci/cuda
    CUDA_PATH: /opt/tenferro-benchmark-ci/cuda
    TENFERRO_CUTENSOR_PATH: /opt/tenferro-benchmark-ci/cutensor/lib/libcutensor.so.2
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
  device_uuid: GPU-530977e1-4968-9283-4129-9fbec3e66542
  device_memory_bytes: 85899345920
  driver_version: 580.178.04
  runtime_version: '12.8'
  cuda_version: '13.0'
  toolkit_version: null
  toolkit_root: /opt/tenferro-benchmark-ci/cuda
  cutensor_version: 2.2.0
  cusolver_version: 11.7.3
  cudnn_version: '91900'
  artifact_cache:
    path: /home/shinaoka/work/p43.3-a100/home/.cache/tenferro-benchmark/cuda-artifacts/12.8.93/sm_80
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
  - 0.093313
  - 0.092133
  - 0.096203
  - 0.094944
  - 0.093943
  - 0.096703
  - 0.095133
  - 0.094503
  - 0.095283
  - 0.095613
  - 0.095313
  - 0.096113
  - 0.094633
  - 0.094103
  - 0.094003
  median_ms: 0.094944
  bytes_per_second: 1413651499831.4795
  torch_version: 2.11.0+cu128
  cuda_version: '12.8'
  timestamp: '2026-12-17T13:53:32.617484+00:00'
gpu_assignment:
  role: benchmark
  physical_device_index: 0
  device_uuid: GPU-530977e1-4968-9283-4129-9fbec3e66542
  cuda_visible_devices: GPU-530977e1-4968-9283-4129-9fbec3e66542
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
    /home/shinaoka/work/p43.3-a100/tenferro-benchmark/scripts/benchmark_gpu_public_api.py: cc2ff6a800ce0a232d944dcbafedf2f9c4e42f1c8638657bbb8d4100ca67480d
    /home/shinaoka/work/p43.3-a100/tenferro-benchmark/scripts/gpu_public_api_ops.py: b6f23e5407b1305bbf6bc5ec651dadc0106c99d6bd7adb59399ab638b61ce36e
    scripts/run_gpu_public_api.sh: b6e863eb405813766614d960a06b65d7469886a3c047519654ba8a27f66b3662
    data/results/nvidia-gpu/gpu/isolated_ops/20261217_134958/fixtures/manifest.json: eb59c5ecac3a5e0aa330c15d684ff9227f43c48c88f4626844be7f1f32d9f74f
    target/release/benchmark_gpu_public_api: f637db69e7fc20454b7a51644c67a4d5cc1d41bb394e06d7e65f804a0eca521d
  reference_numpy_version: 2.4.2
  measurement_cpu:
    policy: 'disabled (GPU_BENCH_CPU_SELECT unset): arms run on the allocation unpinned'
    arms:
      jax-cuda:
        arm: jax-cuda
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-17T13:54:10Z'
      pytorch-cuda:
        arm: pytorch-cuda
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-17T13:54:03Z'
      tenferro-cuda-direct:
        arm: tenferro-cuda-direct
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-17T13:53:53Z'
      tenferro-cuda-eager:
        arm: tenferro-cuda-eager
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-17T13:53:57Z'
  compile:
    case_wall_seconds: 31.646
    compiling_processes: 1
    modules_compiled: 3
    compile_time_ms: null
    compile_time_scope: 'not measured: no compile interval was recorded; `compile_modules`
      counts the NVRTC modules and the untimed wall is the case wall'
    untimed_wall_seconds: 16.9
```

## Untimed work over the recorded budget

Each row records the wall clock it spent outside its timed region. These cases spent more than the recorded budget ratio (0.2) there. The threshold has no measured basis, so this is a recorded warning: it does not change a cell, its acceptance or the exit status of the run.

| Case | Backend | Warning |
| --- | --- | --- |
| add_f64_n1048576 | tenferro-cuda-direct | add_f64_n1048576 untimed 257.3 ms is 4101% of the 6.3 ms timed region (budget 20%) |
| sub_f64_n1048576 | tenferro-cuda-direct | sub_f64_n1048576 untimed 89.3 ms is 1418% of the 6.3 ms timed region (budget 20%) |
| mul_f64_n1048576 | tenferro-cuda-direct | mul_f64_n1048576 untimed 81.7 ms is 1294% of the 6.3 ms timed region (budget 20%) |
| div_f64_n1048576 | tenferro-cuda-direct | div_f64_n1048576 untimed 82.2 ms is 1309% of the 6.3 ms timed region (budget 20%) |
| rem_f64_n1048576 | tenferro-cuda-direct | rem_f64_n1048576 untimed 5776.3 ms is 97308% of the 5.9 ms timed region (budget 20%) |
| pow_f64_n1048576 | tenferro-cuda-direct | pow_f64_n1048576 untimed 33.6 ms is 273% of the 12.3 ms timed region (budget 20%) |
| maximum_f64_n1048576 | tenferro-cuda-direct | maximum_f64_n1048576 untimed 28.3 ms is 480% of the 5.9 ms timed region (budget 20%) |
| minimum_f64_n1048576 | tenferro-cuda-direct | minimum_f64_n1048576 untimed 28.1 ms is 477% of the 5.9 ms timed region (budget 20%) |
| neg_f64_n1048576 | tenferro-cuda-direct | neg_f64_n1048576 untimed 25.5 ms is 611% of the 4.2 ms timed region (budget 20%) |
| abs_f64_n1048576 | tenferro-cuda-direct | abs_f64_n1048576 untimed 25.4 ms is 607% of the 4.2 ms timed region (budget 20%) |
| sign_f64_n1048576 | tenferro-cuda-direct | sign_f64_n1048576 untimed 25.5 ms is 596% of the 4.3 ms timed region (budget 20%) |
| conj_c64_n1048576 | tenferro-cuda-direct | conj_c64_n1048576 untimed 79.1 ms is 1309% of the 6.0 ms timed region (budget 20%) |
| exp_f64_n1048576 | tenferro-cuda-direct | exp_f64_n1048576 untimed 28.3 ms is 625% of the 4.5 ms timed region (budget 20%) |
| expm1_f64_n1048576 | tenferro-cuda-direct | expm1_f64_n1048576 untimed 30.5 ms is 617% of the 4.9 ms timed region (budget 20%) |
| log_f64_n1048576 | tenferro-cuda-direct | log_f64_n1048576 untimed 26.5 ms is 456% of the 5.8 ms timed region (budget 20%) |
| log1p_f64_n1048576 | tenferro-cuda-direct | log1p_f64_n1048576 untimed 42.0 ms is 724% of the 5.8 ms timed region (budget 20%) |
| erf_f64_n1048576 | tenferro-cuda-direct | erf_f64_n1048576 untimed 51.1 ms is 759% of the 6.7 ms timed region (budget 20%) |
| sin_f64_n1048576 | tenferro-cuda-direct | sin_f64_n1048576 untimed 28.5 ms is 551% of the 5.2 ms timed region (budget 20%) |
| cos_f64_n1048576 | tenferro-cuda-direct | cos_f64_n1048576 untimed 26.4 ms is 506% of the 5.2 ms timed region (budget 20%) |
| tanh_f64_n1048576 | tenferro-cuda-direct | tanh_f64_n1048576 untimed 32.6 ms is 720% of the 4.5 ms timed region (budget 20%) |
| sqrt_f64_n1048576 | tenferro-cuda-direct | sqrt_f64_n1048576 untimed 26.1 ms is 595% of the 4.4 ms timed region (budget 20%) |
| rsqrt_f64_n1048576 | tenferro-cuda-direct | rsqrt_f64_n1048576 untimed 40.1 ms is 921% of the 4.3 ms timed region (budget 20%) |
| compare_f64_n1048576 | tenferro-cuda-direct | compare_f64_n1048576 untimed 19.6 ms is 134% of the 14.6 ms timed region (budget 20%) |
| where_select_f64_n1048576 | tenferro-cuda-direct | where_select_f64_n1048576 untimed 35.7 ms is 548% of the 6.5 ms timed region (budget 20%) |
| clamp_f64_n1048576 | tenferro-cuda-direct | clamp_f64_n1048576 untimed 28.8 ms is 194% of the 14.8 ms timed region (budget 20%) |
| reduce_sum_f64_n1048576 † | — | 14.705 (0.010) (superseded) | — | 7.092 (0.003) (superseded) | 75.960 (1.141) (superseded) |
| reduce_sum_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_sum_contiguous_axis_f64_n1048576 untimed 10866.6 ms is 21453% of the 50.7 ms timed region (budget 20%) |
| reduce_sum_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_sum_strided_axis_f64_n1048576 untimed 17.6 ms is 32% of the 54.7 ms timed region (budget 20%) |
| reduce_prod_f64_n1048576 † | — | 14.675 (0.021) (superseded) | — | 7.173 (0.015) (superseded) | 43.792 (0.837) (superseded) |
| reduce_prod_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_prod_contiguous_axis_f64_n1048576 untimed 16.3 ms is 31% of the 51.9 ms timed region (budget 20%) |
| reduce_prod_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_prod_strided_axis_f64_n1048576 untimed 16.9 ms is 31% of the 54.5 ms timed region (budget 20%) |
| reduce_max_f64_n1048576 † | — | 15.630 (0.017) (superseded) | — | 7.301 (0.010) (superseded) | 72.734 (2.290) (superseded) |
| reduce_max_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_max_contiguous_axis_f64_n1048576 untimed 16.6 ms is 32% of the 52.4 ms timed region (budget 20%) |
| reduce_max_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_max_strided_axis_f64_n1048576 untimed 17.4 ms is 30% of the 58.2 ms timed region (budget 20%) |
| reduce_min_f64_n1048576 † | — | 15.681 (0.019) (superseded) | — | 7.218 (0.015) (superseded) | 76.168 (4.853) (superseded) |
| reduce_min_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_min_contiguous_axis_f64_n1048576 untimed 16.7 ms is 32% of the 52.6 ms timed region (budget 20%) |
| reduce_min_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_min_strided_axis_f64_n1048576 untimed 17.4 ms is 30% of the 58.5 ms timed region (budget 20%) |
| reduce_sum_squares_f64_n1048576 | — | 14.691 (0.006) (superseded) | — | unsupported | unsupported |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_sum_squares_contiguous_axis_f64_n1048576 untimed 16.0 ms is 33% of the 48.1 ms timed region (budget 20%) |
| reduce_sum_squares_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_sum_squares_strided_axis_f64_n1048576 untimed 17.7 ms is 32% of the 54.6 ms timed region (budget 20%) |
| reduce_mean_f64_n1048576 † | — | 20.595 (0.011) (superseded) | — | 7.080 (0.019) (superseded) | 76.979 (14.570) (superseded) |
| reduce_mean_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_mean_contiguous_axis_f64_n1048576 untimed 13.5 ms is 35% of the 38.5 ms timed region (budget 20%) |
| reduce_mean_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_mean_strided_axis_f64_n1048576 untimed 13.7 ms is 37% of the 37.4 ms timed region (budget 20%) |
| scale_real_f64_n1048576 | tenferro-cuda-direct | scale_real_f64_n1048576 untimed 30.8 ms is 490% of the 6.3 ms timed region (budget 20%) |
| scale_complex_c64_n1048576 | tenferro-cuda-direct | scale_complex_c64_n1048576 untimed 95.1 ms is 1472% of the 6.5 ms timed region (budget 20%) |
| add_f64_n1048576 | tenferro-cuda-eager | add_f64_n1048576 untimed 142.3 ms is 2290% of the 6.2 ms timed region (budget 20%) |
| sub_f64_n1048576 | tenferro-cuda-eager | sub_f64_n1048576 untimed 79.1 ms is 1261% of the 6.3 ms timed region (budget 20%) |
| mul_f64_n1048576 | tenferro-cuda-eager | mul_f64_n1048576 untimed 71.5 ms is 1147% of the 6.2 ms timed region (budget 20%) |
| div_f64_n1048576 | tenferro-cuda-eager | div_f64_n1048576 untimed 73.0 ms is 1171% of the 6.2 ms timed region (budget 20%) |
| rem_f64_n1048576 | tenferro-cuda-eager | rem_f64_n1048576 untimed 80.8 ms is 1374% of the 5.9 ms timed region (budget 20%) |
| pow_f64_n1048576 | tenferro-cuda-eager | pow_f64_n1048576 untimed 81.4 ms is 664% of the 12.3 ms timed region (budget 20%) |
| maximum_f64_n1048576 | tenferro-cuda-eager | maximum_f64_n1048576 untimed 72.0 ms is 1233% of the 5.8 ms timed region (budget 20%) |
| minimum_f64_n1048576 | tenferro-cuda-eager | minimum_f64_n1048576 untimed 71.1 ms is 1216% of the 5.8 ms timed region (budget 20%) |
| neg_f64_n1048576 | tenferro-cuda-eager | neg_f64_n1048576 untimed 68.6 ms is 1660% of the 4.1 ms timed region (budget 20%) |
| abs_f64_n1048576 | tenferro-cuda-eager | abs_f64_n1048576 untimed 68.5 ms is 1642% of the 4.2 ms timed region (budget 20%) |
| sign_f64_n1048576 | tenferro-cuda-eager | sign_f64_n1048576 untimed 72.1 ms is 1695% of the 4.3 ms timed region (budget 20%) |
| conj_c64_n1048576 | tenferro-cuda-eager | conj_c64_n1048576 untimed 105.5 ms is 1759% of the 6.0 ms timed region (budget 20%) |
| exp_f64_n1048576 | tenferro-cuda-eager | exp_f64_n1048576 untimed 79.2 ms is 1773% of the 4.5 ms timed region (budget 20%) |
| expm1_f64_n1048576 | tenferro-cuda-eager | expm1_f64_n1048576 untimed 72.2 ms is 1476% of the 4.9 ms timed region (budget 20%) |
| log_f64_n1048576 | tenferro-cuda-eager | log_f64_n1048576 untimed 69.9 ms is 1216% of the 5.7 ms timed region (budget 20%) |
| log1p_f64_n1048576 | tenferro-cuda-eager | log1p_f64_n1048576 untimed 80.0 ms is 1394% of the 5.7 ms timed region (budget 20%) |
| erf_f64_n1048576 | tenferro-cuda-eager | erf_f64_n1048576 untimed 91.4 ms is 1365% of the 6.7 ms timed region (budget 20%) |
| sin_f64_n1048576 | tenferro-cuda-eager | sin_f64_n1048576 untimed 70.2 ms is 1376% of the 5.1 ms timed region (budget 20%) |
| cos_f64_n1048576 | tenferro-cuda-eager | cos_f64_n1048576 untimed 70.6 ms is 1366% of the 5.2 ms timed region (budget 20%) |
| tanh_f64_n1048576 | tenferro-cuda-eager | tanh_f64_n1048576 untimed 77.3 ms is 1716% of the 4.5 ms timed region (budget 20%) |
| sqrt_f64_n1048576 | tenferro-cuda-eager | sqrt_f64_n1048576 untimed 70.8 ms is 1619% of the 4.4 ms timed region (budget 20%) |
| rsqrt_f64_n1048576 | tenferro-cuda-eager | rsqrt_f64_n1048576 untimed 83.2 ms is 1922% of the 4.3 ms timed region (budget 20%) |
| compare_f64_n1048576 | tenferro-cuda-eager | compare_f64_n1048576 untimed 53.1 ms is 372% of the 14.3 ms timed region (budget 20%) |
| where_select_f64_n1048576 | tenferro-cuda-eager | where_select_f64_n1048576 untimed 82.6 ms is 1268% of the 6.5 ms timed region (budget 20%) |
| clamp_f64_n1048576 | tenferro-cuda-eager | clamp_f64_n1048576 untimed 73.9 ms is 345% of the 21.5 ms timed region (budget 20%) |
| reduce_sum_f64_n1048576 † | — | 14.705 (0.010) (superseded) | — | 7.092 (0.003) (superseded) | 75.960 (1.141) (superseded) |
| reduce_sum_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_sum_contiguous_axis_f64_n1048576 untimed 19.1 ms is 38% of the 49.7 ms timed region (budget 20%) |
| reduce_sum_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_sum_strided_axis_f64_n1048576 untimed 17.6 ms is 33% of the 53.9 ms timed region (budget 20%) |
| reduce_prod_f64_n1048576 † | — | 14.675 (0.021) (superseded) | — | 7.173 (0.015) (superseded) | 43.792 (0.837) (superseded) |
| reduce_prod_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_prod_contiguous_axis_f64_n1048576 untimed 17.7 ms is 35% of the 51.1 ms timed region (budget 20%) |
| reduce_prod_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_prod_strided_axis_f64_n1048576 untimed 18.3 ms is 34% of the 53.6 ms timed region (budget 20%) |
| reduce_max_f64_n1048576 † | — | 15.630 (0.017) (superseded) | — | 7.301 (0.010) (superseded) | 72.734 (2.290) (superseded) |
| reduce_max_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_max_contiguous_axis_f64_n1048576 untimed 18.2 ms is 35% of the 52.0 ms timed region (budget 20%) |
| reduce_max_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_max_strided_axis_f64_n1048576 untimed 18.5 ms is 32% of the 57.1 ms timed region (budget 20%) |
| reduce_min_f64_n1048576 † | — | 15.681 (0.019) (superseded) | — | 7.218 (0.015) (superseded) | 76.168 (4.853) (superseded) |
| reduce_min_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_min_contiguous_axis_f64_n1048576 untimed 18.0 ms is 35% of the 52.1 ms timed region (budget 20%) |
| reduce_min_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_min_strided_axis_f64_n1048576 untimed 18.4 ms is 32% of the 57.1 ms timed region (budget 20%) |
| reduce_sum_squares_f64_n1048576 | — | 14.691 (0.006) (superseded) | — | unsupported | unsupported |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_sum_squares_contiguous_axis_f64_n1048576 untimed 16.8 ms is 35% of the 47.7 ms timed region (budget 20%) |
| reduce_sum_squares_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_sum_squares_strided_axis_f64_n1048576 untimed 16.8 ms is 31% of the 53.7 ms timed region (budget 20%) |
| reduce_mean_f64_n1048576 † | — | 20.595 (0.011) (superseded) | — | 7.080 (0.019) (superseded) | 76.979 (14.570) (superseded) |
| reduce_mean_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_mean_contiguous_axis_f64_n1048576 untimed 13.9 ms is 37% of the 37.9 ms timed region (budget 20%) |
| reduce_mean_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_mean_strided_axis_f64_n1048576 untimed 13.8 ms is 37% of the 37.4 ms timed region (budget 20%) |
| scale_real_f64_n1048576 | tenferro-cuda-eager | scale_real_f64_n1048576 untimed 68.7 ms is 1101% of the 6.2 ms timed region (budget 20%) |
| scale_complex_c64_n1048576 | tenferro-cuda-eager | scale_complex_c64_n1048576 untimed 111.5 ms is 1737% of the 6.4 ms timed region (budget 20%) |
| add_f64_n1048576 | pytorch-cuda | add_f64_n1048576 untimed 335.1 ms is 5775% of the 5.8 ms timed region (budget 20%) |
| sub_f64_n1048576 | pytorch-cuda | sub_f64_n1048576 untimed 70.6 ms is 1221% of the 5.8 ms timed region (budget 20%) |
| mul_f64_n1048576 | pytorch-cuda | mul_f64_n1048576 untimed 66.6 ms is 1147% of the 5.8 ms timed region (budget 20%) |
| div_f64_n1048576 | pytorch-cuda | div_f64_n1048576 untimed 73.0 ms is 1134% of the 6.4 ms timed region (budget 20%) |
| rem_f64_n1048576 | pytorch-cuda | rem_f64_n1048576 untimed 78.3 ms is 1360% of the 5.8 ms timed region (budget 20%) |
| pow_f64_n1048576 | pytorch-cuda | pow_f64_n1048576 untimed 90.9 ms is 649% of the 14.0 ms timed region (budget 20%) |
| maximum_f64_n1048576 | pytorch-cuda | maximum_f64_n1048576 untimed 76.4 ms is 1340% of the 5.7 ms timed region (budget 20%) |
| minimum_f64_n1048576 | pytorch-cuda | minimum_f64_n1048576 untimed 57.5 ms is 993% of the 5.8 ms timed region (budget 20%) |
| neg_f64_n1048576 | pytorch-cuda | neg_f64_n1048576 untimed 69.8 ms is 1873% of the 3.7 ms timed region (budget 20%) |
| abs_f64_n1048576 | pytorch-cuda | abs_f64_n1048576 untimed 62.8 ms is 1691% of the 3.7 ms timed region (budget 20%) |
| sign_f64_n1048576 | pytorch-cuda | sign_f64_n1048576 untimed 58.6 ms is 1534% of the 3.8 ms timed region (budget 20%) |
| conj_c64_n1048576 | pytorch-cuda | conj_c64_n1048576 untimed 102.9 ms is 1692% of the 6.1 ms timed region (budget 20%) |
| exp_f64_n1048576 | pytorch-cuda | exp_f64_n1048576 untimed 68.2 ms is 1731% of the 3.9 ms timed region (budget 20%) |
| expm1_f64_n1048576 | pytorch-cuda | expm1_f64_n1048576 untimed 60.5 ms is 1312% of the 4.6 ms timed region (budget 20%) |
| log_f64_n1048576 | pytorch-cuda | log_f64_n1048576 untimed 71.4 ms is 1170% of the 6.1 ms timed region (budget 20%) |
| log1p_f64_n1048576 | pytorch-cuda | log1p_f64_n1048576 untimed 56.9 ms is 926% of the 6.1 ms timed region (budget 20%) |
| erf_f64_n1048576 | pytorch-cuda | erf_f64_n1048576 untimed 65.2 ms is 936% of the 7.0 ms timed region (budget 20%) |
| sin_f64_n1048576 | pytorch-cuda | sin_f64_n1048576 untimed 66.6 ms is 1272% of the 5.2 ms timed region (budget 20%) |
| cos_f64_n1048576 | pytorch-cuda | cos_f64_n1048576 untimed 70.8 ms is 1343% of the 5.3 ms timed region (budget 20%) |
| tanh_f64_n1048576 | pytorch-cuda | tanh_f64_n1048576 untimed 71.6 ms is 1845% of the 3.9 ms timed region (budget 20%) |
| sqrt_f64_n1048576 | pytorch-cuda | sqrt_f64_n1048576 untimed 59.4 ms is 1589% of the 3.7 ms timed region (budget 20%) |
| rsqrt_f64_n1048576 | pytorch-cuda | rsqrt_f64_n1048576 untimed 58.0 ms is 1556% of the 3.7 ms timed region (budget 20%) |
| compare_f64_n1048576 | pytorch-cuda | compare_f64_n1048576 untimed 62.7 ms is 481% of the 13.0 ms timed region (budget 20%) |
| where_select_f64_n1048576 | pytorch-cuda | where_select_f64_n1048576 untimed 81.4 ms is 1252% of the 6.5 ms timed region (budget 20%) |
| clamp_f64_n1048576 | pytorch-cuda | clamp_f64_n1048576 untimed 53.0 ms is 1079% of the 4.9 ms timed region (budget 20%) |
| reduce_sum_f64_n1048576 † | — | 14.705 (0.010) (superseded) | — | 7.092 (0.003) (superseded) | 75.960 (1.141) (superseded) |
| reduce_sum_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_sum_contiguous_axis_f64_n1048576 untimed 31.6 ms is 59% of the 53.5 ms timed region (budget 20%) |
| reduce_sum_strided_axis_f64_n1048576 | pytorch-cuda | reduce_sum_strided_axis_f64_n1048576 untimed 15.7 ms is 32% of the 48.8 ms timed region (budget 20%) |
| reduce_prod_f64_n1048576 † | — | 14.675 (0.021) (superseded) | — | 7.173 (0.015) (superseded) | 43.792 (0.837) (superseded) |
| reduce_prod_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_prod_contiguous_axis_f64_n1048576 untimed 564.8 ms is 1054% of the 53.6 ms timed region (budget 20%) |
| reduce_prod_strided_axis_f64_n1048576 | pytorch-cuda | reduce_prod_strided_axis_f64_n1048576 untimed 682.8 ms is 1388% of the 49.2 ms timed region (budget 20%) |
| reduce_max_f64_n1048576 † | — | 15.630 (0.017) (superseded) | — | 7.301 (0.010) (superseded) | 72.734 (2.290) (superseded) |
| reduce_max_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_max_contiguous_axis_f64_n1048576 untimed 24.1 ms is 44% of the 54.3 ms timed region (budget 20%) |
| reduce_max_strided_axis_f64_n1048576 | pytorch-cuda | reduce_max_strided_axis_f64_n1048576 untimed 15.1 ms is 30% of the 49.8 ms timed region (budget 20%) |
| reduce_min_f64_n1048576 † | — | 15.681 (0.019) (superseded) | — | 7.218 (0.015) (superseded) | 76.168 (4.853) (superseded) |
| reduce_min_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_min_contiguous_axis_f64_n1048576 untimed 24.0 ms is 44% of the 54.3 ms timed region (budget 20%) |
| reduce_min_strided_axis_f64_n1048576 | pytorch-cuda | reduce_min_strided_axis_f64_n1048576 untimed 18.7 ms is 38% of the 49.3 ms timed region (budget 20%) |
| reduce_mean_f64_n1048576 † | — | 20.595 (0.011) (superseded) | — | 7.080 (0.019) (superseded) | 76.979 (14.570) (superseded) |
| reduce_mean_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_mean_contiguous_axis_f64_n1048576 untimed 23.1 ms is 43% of the 53.8 ms timed region (budget 20%) |
| reduce_mean_strided_axis_f64_n1048576 | pytorch-cuda | reduce_mean_strided_axis_f64_n1048576 untimed 18.0 ms is 37% of the 49.0 ms timed region (budget 20%) |
| scale_real_f64_n1048576 | pytorch-cuda | scale_real_f64_n1048576 untimed 61.7 ms is 1360% of the 4.5 ms timed region (budget 20%) |
| scale_complex_c64_n1048576 | pytorch-cuda | scale_complex_c64_n1048576 untimed 91.5 ms is 1486% of the 6.2 ms timed region (budget 20%) |
| add_f64_n1048576 | jax-cuda | add_f64_n1048576 untimed 525.0 ms is 2580% of the 20.3 ms timed region (budget 20%) |
| sub_f64_n1048576 | jax-cuda | sub_f64_n1048576 untimed 100.8 ms is 429% of the 23.5 ms timed region (budget 20%) |
| mul_f64_n1048576 | jax-cuda | mul_f64_n1048576 untimed 80.6 ms is 350% of the 23.0 ms timed region (budget 20%) |
| div_f64_n1048576 | jax-cuda | div_f64_n1048576 untimed 101.4 ms is 596% of the 17.0 ms timed region (budget 20%) |
| rem_f64_n1048576 | jax-cuda | rem_f64_n1048576 untimed 108.8 ms is 663% of the 16.4 ms timed region (budget 20%) |
| pow_f64_n1048576 | jax-cuda | pow_f64_n1048576 untimed 141.4 ms is 681% of the 20.7 ms timed region (budget 20%) |
| maximum_f64_n1048576 | jax-cuda | maximum_f64_n1048576 untimed 76.9 ms is 406% of the 18.9 ms timed region (budget 20%) |
| minimum_f64_n1048576 | jax-cuda | minimum_f64_n1048576 untimed 95.6 ms is 505% of the 18.9 ms timed region (budget 20%) |
| neg_f64_n1048576 | jax-cuda | neg_f64_n1048576 untimed 82.7 ms is 432% of the 19.1 ms timed region (budget 20%) |
| abs_f64_n1048576 | jax-cuda | abs_f64_n1048576 untimed 97.0 ms is 627% of the 15.5 ms timed region (budget 20%) |
| sign_f64_n1048576 | jax-cuda | sign_f64_n1048576 untimed 98.2 ms is 611% of the 16.1 ms timed region (budget 20%) |
| conj_c64_n1048576 | jax-cuda | conj_c64_n1048576 untimed 122.6 ms is 1434% of the 8.5 ms timed region (budget 20%) |
| exp_f64_n1048576 | jax-cuda | exp_f64_n1048576 untimed 97.1 ms is 606% of the 16.0 ms timed region (budget 20%) |
| expm1_f64_n1048576 | jax-cuda | expm1_f64_n1048576 untimed 98.7 ms is 511% of the 19.3 ms timed region (budget 20%) |
| log_f64_n1048576 | jax-cuda | log_f64_n1048576 untimed 112.4 ms is 707% of the 15.9 ms timed region (budget 20%) |
| log1p_f64_n1048576 | jax-cuda | log1p_f64_n1048576 untimed 128.8 ms is 789% of the 16.3 ms timed region (budget 20%) |
| erf_f64_n1048576 | jax-cuda | erf_f64_n1048576 untimed 106.4 ms is 396% of the 26.9 ms timed region (budget 20%) |
| sin_f64_n1048576 | jax-cuda | sin_f64_n1048576 untimed 145.6 ms is 767% of the 19.0 ms timed region (budget 20%) |
| cos_f64_n1048576 | jax-cuda | cos_f64_n1048576 untimed 142.8 ms is 738% of the 19.3 ms timed region (budget 20%) |
| tanh_f64_n1048576 | jax-cuda | tanh_f64_n1048576 untimed 119.7 ms is 624% of the 19.2 ms timed region (budget 20%) |
| sqrt_f64_n1048576 | jax-cuda | sqrt_f64_n1048576 untimed 109.0 ms is 570% of the 19.1 ms timed region (budget 20%) |
| rsqrt_f64_n1048576 | jax-cuda | rsqrt_f64_n1048576 untimed 107.8 ms is 378% of the 28.5 ms timed region (budget 20%) |
| compare_f64_n1048576 | jax-cuda | compare_f64_n1048576 untimed 74.5 ms is 218% of the 34.3 ms timed region (budget 20%) |
| where_select_f64_n1048576 | jax-cuda | where_select_f64_n1048576 untimed 88.3 ms is 478% of the 18.5 ms timed region (budget 20%) |
| clamp_f64_n1048576 | jax-cuda | clamp_f64_n1048576 untimed 92.1 ms is 527% of the 17.5 ms timed region (budget 20%) |
| reduce_sum_f64_n1048576 † | — | 14.705 (0.010) (superseded) | — | 7.092 (0.003) (superseded) | 75.960 (1.141) (superseded) |
| reduce_sum_contiguous_axis_f64_n1048576 | jax-cuda | reduce_sum_contiguous_axis_f64_n1048576 untimed 170.0 ms is 465% of the 36.6 ms timed region (budget 20%) |
| reduce_sum_strided_axis_f64_n1048576 | jax-cuda | reduce_sum_strided_axis_f64_n1048576 untimed 102.1 ms is 252% of the 40.5 ms timed region (budget 20%) |
| reduce_prod_f64_n1048576 † | — | 14.675 (0.021) (superseded) | — | 7.173 (0.015) (superseded) | 43.792 (0.837) (superseded) |
| reduce_prod_contiguous_axis_f64_n1048576 | jax-cuda | reduce_prod_contiguous_axis_f64_n1048576 untimed 141.9 ms is 395% of the 35.9 ms timed region (budget 20%) |
| reduce_prod_strided_axis_f64_n1048576 | jax-cuda | reduce_prod_strided_axis_f64_n1048576 untimed 116.5 ms is 331% of the 35.2 ms timed region (budget 20%) |
| reduce_max_f64_n1048576 † | — | 15.630 (0.017) (superseded) | — | 7.301 (0.010) (superseded) | 72.734 (2.290) (superseded) |
| reduce_max_contiguous_axis_f64_n1048576 | jax-cuda | reduce_max_contiguous_axis_f64_n1048576 untimed 235.9 ms is 652% of the 36.2 ms timed region (budget 20%) |
| reduce_max_strided_axis_f64_n1048576 | jax-cuda | reduce_max_strided_axis_f64_n1048576 untimed 163.7 ms is 469% of the 34.9 ms timed region (budget 20%) |
| reduce_min_f64_n1048576 † | — | 15.681 (0.019) (superseded) | — | 7.218 (0.015) (superseded) | 76.168 (4.853) (superseded) |
| reduce_min_contiguous_axis_f64_n1048576 | jax-cuda | reduce_min_contiguous_axis_f64_n1048576 untimed 72.2 ms is 193% of the 37.4 ms timed region (budget 20%) |
| reduce_min_strided_axis_f64_n1048576 | jax-cuda | reduce_min_strided_axis_f64_n1048576 untimed 88.8 ms is 252% of the 35.2 ms timed region (budget 20%) |
| reduce_mean_f64_n1048576 † | — | 20.595 (0.011) (superseded) | — | 7.080 (0.019) (superseded) | 76.979 (14.570) (superseded) |
| reduce_mean_contiguous_axis_f64_n1048576 | jax-cuda | reduce_mean_contiguous_axis_f64_n1048576 untimed 61.9 ms is 163% of the 38.1 ms timed region (budget 20%) |
| reduce_mean_strided_axis_f64_n1048576 | jax-cuda | reduce_mean_strided_axis_f64_n1048576 untimed 56.8 ms is 147% of the 38.5 ms timed region (budget 20%) |
| scale_real_f64_n1048576 | jax-cuda | scale_real_f64_n1048576 untimed 94.6 ms is 480% of the 19.7 ms timed region (budget 20%) |
| scale_complex_c64_n1048576 | jax-cuda | scale_complex_c64_n1048576 untimed 131.5 ms is 1302% of the 10.1 ms timed region (budget 20%) |
