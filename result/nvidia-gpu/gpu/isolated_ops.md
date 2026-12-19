# gpu/isolated_ops: CUDA public API benchmark

Measured cells: **152**. Unsupported cells: **4**, including **0** numerically verified but timing-excluded cells. Historical cells: **24** (status `superseded`, excluded from the current counts above and listed under Superseded rows). Unsupported and historical cells do not count as measured coverage.

Logical traffic: this run measured a plain device copy of 67108864 bytes at **1447.2 GB/s** on this device. Every record carries the logical bytes the case must move per operation and the ratio of the case's implied rate to that copy rate, in the sampling table below. Logical bytes are the declared array sizes, not device DRAM traffic: a case whose operands stay in cache moves less DRAM than its arrays suggest, so a ratio above 1 is recorded, not rejected.

Raw run: `data/results/nvidia-gpu/gpu/isolated_ops/20261219_082511/`.

Isolated public APIs and explicit unsupported timing contracts. Issue 155.

This run did not compile: no NVRTC module was built in any of its arms. That describes this run only, and does not show that the CUDA artifact cache was warm.

Values are median (IQR) **µs per operation**. Samples time batches of declared operations plus device synchronization; retained output memory is limited to 256 MiB. Batch counts and raw durations are preserved in JSONL.

Cases marked † (**12** of 39) were sampled with a different number of operations per sample on different arms (see Ops/sample in the sampling table). Each value is still per operation, but the arms amortise launch and synchronization over different batch sizes, so a ratio between their columns is approximate and is not presented as a like-for-like comparison.

Setup, input transfers, library/plan initialization, JIT compilation, validation downloads and output destruction are outside timing. Intrinsic output allocation is inside timing; output-reuse rows instead use preallocated destinations across samples. Accumulating destinations are restored from prepared GPU seeds and synchronized before every batch clock, including initialization and calibration. Direct and eager each use one entered session across samples; direct FFT uses cached `FftExecutor`. JAX eager and compiled JIT are separate arms.

All measured output elements are checked against independently generated NumPy/SciPy reference results before and after sampling. Unsupported rows include unavailable APIs and APIs whose internal setup cannot be excluded; these are not performance measurements. Short batches limited by output memory remain identifiable in the sampling table.

Axis-specific cases declare a `layout_class` (`contiguous_axis` or `strided_axis`) in both the case id and the Layout class column (`tenferro-benchmark#626`). Backends are paired by physical memory access pattern in their native layout (column-major `tenferro-*` vs row-major `pytorch-*`/`jax-*`), and both classes are reported as separate rows.

| Case | Layout class | tenferro-cuda-direct | tenferro-cuda-direct launches/op | pytorch-cuda | jax-cuda |
| --- | --- | ---: | ---: | ---: | ---: |
| add_f64_n1048576 † | — | 13.396 (0.701) | 1 | 12.107 (0.130) | 68.968 (4.939) |
| sub_f64_n1048576 | — | 12.908 (0.543) | 1 | 12.366 (0.119) | 60.245 (1.095) |
| mul_f64_n1048576 | — | 13.183 (0.666) | 1 | 12.277 (0.159) | 59.606 (2.042) |
| div_f64_n1048576 | — | 12.797 (0.162) | 1 | 13.274 (0.090) | 51.338 (3.508) |
| rem_f64_n1048576 | — | 12.341 (0.065) | 1 | 12.285 (0.146) | 49.006 (1.913) |
| pow_f64_n1048576 | — | 25.569 (0.035) | 1 | 29.133 (0.033) | 61.052 (1.795) |
| maximum_f64_n1048576 | — | 12.311 (0.107) | 1 | 12.304 (0.174) | 59.441 (1.888) |
| minimum_f64_n1048576 | — | 12.304 (0.053) | 1 | 12.358 (0.155) | 59.000 (1.543) |
| neg_f64_n1048576 | — | 8.615 (0.084) | 1 | 7.745 (0.044) | 57.537 (1.599) |
| abs_f64_n1048576 | — | 8.627 (0.025) | 1 | 7.843 (0.032) | 47.108 (3.174) |
| sign_f64_n1048576 | — | 8.784 (0.034) | 1 | 7.664 (0.036) | 46.350 (2.179) |
| conj_c64_n1048576 | — | 23.755 (0.101) | 1 | 24.008 (0.132) | 48.638 (2.417) |
| exp_f64_n1048576 | — | 9.257 (0.021) | 1 | 8.146 (0.045) | 50.484 (0.801) |
| expm1_f64_n1048576 | — | 10.135 (0.031) | 1 | 9.747 (0.061) | 46.778 (1.422) |
| log_f64_n1048576 | — | 11.958 (0.023) | 1 | 12.468 (0.056) | 50.273 (2.508) |
| log1p_f64_n1048576 | — | 11.941 (0.023) | 1 | 13.036 (0.048) | 48.639 (1.514) |
| erf_f64_n1048576 | — | 13.923 (0.014) | 1 | 14.270 (0.048) | 68.573 (0.586) |
| sin_f64_n1048576 | — | 10.608 (0.025) | 1 | 11.024 (0.036) | 48.219 (1.895) |
| cos_f64_n1048576 | — | 10.749 (0.015) | 1 | 11.058 (0.078) | 50.874 (0.616) |
| tanh_f64_n1048576 | — | 9.270 (0.017) | 1 | 8.205 (0.063) | 50.015 (1.223) |
| sqrt_f64_n1048576 | — | 9.018 (0.020) | 1 | 7.765 (0.063) | 49.971 (0.917) |
| rsqrt_f64_n1048576 | — | 8.947 (0.040) | 1 | 7.820 (0.023) | 67.314 (0.717) |
| compare_f64_n1048576 † | — | 7.489 (0.024) | 1 | 6.989 (0.022) | 49.090 (0.537) |
| where_select_f64_n1048576 | — | 13.455 (0.047) | 1 | 13.930 (0.090) | 53.600 (0.755) |
| clamp_f64_n1048576 | — | 30.037 (0.065) | 3 | 10.260 (0.034) | 50.470 (1.524) |
| reduce_sum_f64_n1048576 † | — | 14.705 (0.010) (superseded) | — | 7.092 (0.003) (superseded) | 75.960 (1.141) (superseded) |
| reduce_sum_contiguous_axis_f64_n1048576 † | contiguous_axis | 12.851 (0.008) | 2 | 6.994 (0.010) | 107.482 (22.478) |
| reduce_sum_strided_axis_f64_n1048576 † | strided_axis | 14.066 (0.007) | 2 | 12.939 (0.015) | 78.500 (30.503) |
| reduce_prod_f64_n1048576 † | — | 14.675 (0.021) (superseded) | — | 7.173 (0.015) (superseded) | 43.792 (0.837) (superseded) |
| reduce_prod_contiguous_axis_f64_n1048576 † | contiguous_axis | 13.207 (0.017) | 2 | 7.096 (0.012) | 51.278 (8.924) |
| reduce_prod_strided_axis_f64_n1048576 † | strided_axis | 13.996 (0.009) | 2 | 12.967 (0.011) | 50.013 (0.586) |
| reduce_max_f64_n1048576 † | — | 15.630 (0.017) (superseded) | — | 7.301 (0.010) (superseded) | 72.734 (2.290) (superseded) |
| reduce_max_contiguous_axis_f64_n1048576 † | contiguous_axis | 13.544 (0.009) | 2 | 7.159 (0.005) | 109.381 (29.028) |
| reduce_max_strided_axis_f64_n1048576 † | strided_axis | 15.008 (0.012) | 2 | 13.109 (0.012) | 77.337 (5.223) |
| reduce_min_f64_n1048576 † | — | 15.681 (0.019) (superseded) | — | 7.218 (0.015) (superseded) | 76.168 (4.853) (superseded) |
| reduce_min_contiguous_axis_f64_n1048576 † | contiguous_axis | 13.511 (0.012) | 2 | 7.162 (0.006) | 80.404 (18.529) |
| reduce_min_strided_axis_f64_n1048576 † | strided_axis | 14.981 (0.011) | 2 | 13.112 (0.011) | 51.928 (4.529) |
| reduce_sum_squares_f64_n1048576 | — | 14.691 (0.006) (superseded) | — | unsupported (superseded) | unsupported (superseded) |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | contiguous_axis | 12.326 (0.012) | 2 | unsupported | unsupported |
| reduce_sum_squares_strided_axis_f64_n1048576 | strided_axis | 14.121 (0.008) | 2 | unsupported | unsupported |
| reduce_mean_f64_n1048576 † | — | 20.595 (0.011) (superseded) | — | 7.080 (0.019) (superseded) | 76.979 (14.570) (superseded) |
| reduce_mean_contiguous_axis_f64_n1048576 † | contiguous_axis | 19.379 (0.025) | 3 | 6.928 (0.011) | 54.454 (0.711) |
| reduce_mean_strided_axis_f64_n1048576 † | strided_axis | 19.167 (0.013) | 3 | 12.964 (0.036) | 53.866 (0.562) |
| scale_real_f64_n1048576 | — | 12.989 (0.035) | 1 | 9.390 (0.067) | 56.201 (0.807) |
| scale_complex_c64_n1048576 | — | 25.598 (0.109) | 1 | 24.542 (0.217) | 56.191 (1.849) |

## API-inclusive eager results

These values include eager dispatch through the `EagerTensor` API and any AD bookkeeping or output wrapping performed by the call.

| Case | Layout class | tenferro-cuda-eager | tenferro-cuda-eager launches/op |
| --- | --- | ---: | ---: |
| add_f64_n1048576 † | — | 12.930 (0.117) | 1 |
| sub_f64_n1048576 | — | 13.299 (0.591) | 1 |
| mul_f64_n1048576 | — | 12.931 (0.545) | 1 |
| div_f64_n1048576 | — | 12.963 (0.290) | 1 |
| rem_f64_n1048576 | — | 12.384 (0.053) | 1 |
| pow_f64_n1048576 | — | 25.611 (0.028) | 1 |
| maximum_f64_n1048576 | — | 12.354 (0.062) | 1 |
| minimum_f64_n1048576 | — | 12.335 (0.072) | 1 |
| neg_f64_n1048576 | — | 8.703 (0.042) | 1 |
| abs_f64_n1048576 | — | 8.699 (0.025) | 1 |
| sign_f64_n1048576 | — | 8.837 (0.038) | 1 |
| conj_c64_n1048576 | — | 23.755 (0.185) | 1 |
| exp_f64_n1048576 | — | 9.306 (0.027) | 1 |
| expm1_f64_n1048576 | — | 10.240 (0.017) | 1 |
| log_f64_n1048576 | — | 11.991 (0.026) | 1 |
| log1p_f64_n1048576 | — | 12.042 (0.025) | 1 |
| erf_f64_n1048576 | — | 14.022 (0.123) | 1 |
| sin_f64_n1048576 | — | 10.635 (0.035) | 1 |
| cos_f64_n1048576 | — | 10.783 (0.045) | 1 |
| tanh_f64_n1048576 | — | 9.388 (0.020) | 1 |
| sqrt_f64_n1048576 | — | 9.100 (0.033) | 1 |
| rsqrt_f64_n1048576 | — | 9.008 (0.023) | 1 |
| compare_f64_n1048576 † | — | 7.513 (0.017) | 1 |
| where_select_f64_n1048576 | — | 13.641 (0.031) | 1 |
| clamp_f64_n1048576 | — | 44.098 (0.071) | 4 |
| reduce_sum_f64_n1048576 † | — | 14.916 (0.022) (superseded) | — |
| reduce_sum_contiguous_axis_f64_n1048576 † | contiguous_axis | 12.867 (0.016) | 2 |
| reduce_sum_strided_axis_f64_n1048576 † | strided_axis | 14.086 (0.022) | 2 |
| reduce_prod_f64_n1048576 † | — | 14.833 (0.010) (superseded) | — |
| reduce_prod_contiguous_axis_f64_n1048576 † | contiguous_axis | 13.226 (0.012) | 2 |
| reduce_prod_strided_axis_f64_n1048576 † | strided_axis | 14.005 (0.034) | 2 |
| reduce_max_f64_n1048576 † | — | 15.780 (0.023) (superseded) | — |
| reduce_max_contiguous_axis_f64_n1048576 † | contiguous_axis | 13.540 (0.015) | 2 |
| reduce_max_strided_axis_f64_n1048576 † | strided_axis | 14.966 (0.019) | 2 |
| reduce_min_f64_n1048576 † | — | 15.809 (0.017) (superseded) | — |
| reduce_min_contiguous_axis_f64_n1048576 † | contiguous_axis | 13.546 (0.009) | 2 |
| reduce_min_strided_axis_f64_n1048576 † | strided_axis | 14.939 (0.018) | 2 |
| reduce_sum_squares_f64_n1048576 | — | 14.897 (0.014) (superseded) | — |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | contiguous_axis | 12.340 (0.014) | 2 |
| reduce_sum_squares_strided_axis_f64_n1048576 | strided_axis | 14.113 (0.506) | 2 |
| reduce_mean_f64_n1048576 † | — | 20.689 (0.017) (superseded) | — |
| reduce_mean_contiguous_axis_f64_n1048576 † | contiguous_axis | 19.259 (0.131) | 3 |
| reduce_mean_strided_axis_f64_n1048576 † | strided_axis | 23.434 (2.979) | 3 |
| scale_real_f64_n1048576 | — | 13.070 (0.046) | 1 |
| scale_complex_c64_n1048576 | — | 25.679 (0.280) | 1 |

## Sampling

| Case | Backend | Ops/sample | Samples | Median batch ms | Bytes/op | Copy ratio | Verification error/tolerance |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| abs_f64_n1048576 | jax-cuda | 32 | 15 | 1.507 | 16777216 | 0.246 | 0 |
| abs_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.251 | 16777216 | 1.478 | 0 |
| abs_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.276 | 16777216 | 1.344 | 0 |
| abs_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.278 | 16777216 | 1.333 | 0 |
| add_f64_n1048576 | jax-cuda | 4 | 15 | 0.276 | 25165824 | 0.252 | 0 |
| add_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.387 | 25165824 | 1.436 | 0 |
| add_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.429 | 25165824 | 1.298 | 0 |
| add_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.414 | 25165824 | 1.345 | 0 |
| clamp_f64_n1048576 | jax-cuda | 32 | 15 | 1.615 | 16777232 | 0.230 | 0 |
| clamp_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.328 | 16777232 | 1.130 | 0 |
| clamp_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.961 | 16777232 | 0.386 | 0 |
| clamp_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 1.411 | 16777232 | 0.263 | 0 |
| compare_f64_n1048576 | jax-cuda | 32 | 15 | 1.571 | 17825792 | 0.251 | 0 |
| compare_f64_n1048576 | pytorch-cuda | 64 | 15 | 0.447 | 17825792 | 1.762 | 0 |
| compare_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 0.479 | 17825792 | 1.645 | 0 |
| compare_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 0.481 | 17825792 | 1.639 | 0 |
| conj_c64_n1048576 | jax-cuda | 16 | 15 | 0.778 | 33554432 | 0.477 | 0 |
| conj_c64_n1048576 | pytorch-cuda | 16 | 15 | 0.384 | 33554432 | 0.966 | 0 |
| conj_c64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.380 | 33554432 | 0.976 | 0 |
| conj_c64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.380 | 33554432 | 0.976 | 0 |
| cos_f64_n1048576 | jax-cuda | 32 | 15 | 1.628 | 16777216 | 0.228 | 5.905e-08 |
| cos_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.354 | 16777216 | 1.048 | 5.905e-08 |
| cos_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.344 | 16777216 | 1.078 | 5.905e-08 |
| cos_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.345 | 16777216 | 1.075 | 5.905e-08 |
| div_f64_n1048576 | jax-cuda | 32 | 15 | 1.643 | 25165824 | 0.339 | 0 |
| div_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.425 | 25165824 | 1.310 | 0 |
| div_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.409 | 25165824 | 1.359 | 0 |
| div_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.415 | 25165824 | 1.341 | 0 |
| erf_f64_n1048576 | jax-cuda | 32 | 15 | 2.194 | 16777216 | 0.169 | 8.536e-08 |
| erf_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.457 | 16777216 | 0.812 | 8.536e-08 |
| erf_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.446 | 16777216 | 0.833 | 8.536e-08 |
| erf_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.449 | 16777216 | 0.827 | 8.536e-08 |
| exp_f64_n1048576 | jax-cuda | 32 | 15 | 1.615 | 16777216 | 0.230 | 1.095e-07 |
| exp_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.261 | 16777216 | 1.423 | 1.095e-07 |
| exp_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.296 | 16777216 | 1.252 | 1.095e-07 |
| exp_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.298 | 16777216 | 1.246 | 1.095e-07 |
| expm1_f64_n1048576 | jax-cuda | 32 | 15 | 1.497 | 16777216 | 0.248 | 7.39e-08 |
| expm1_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.312 | 16777216 | 1.189 | 7.39e-08 |
| expm1_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.324 | 16777216 | 1.144 | 7.39e-08 |
| expm1_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.328 | 16777216 | 1.132 | 7.39e-08 |
| log1p_f64_n1048576 | jax-cuda | 32 | 15 | 1.556 | 16777216 | 0.238 | 1.11e-07 |
| log1p_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.417 | 16777216 | 0.889 | 1.11e-07 |
| log1p_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.382 | 16777216 | 0.971 | 1.11e-07 |
| log1p_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.385 | 16777216 | 0.963 | 1.11e-07 |
| log_f64_n1048576 | jax-cuda | 32 | 15 | 1.609 | 16777216 | 0.231 | 4.308e-08 |
| log_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.399 | 16777216 | 0.930 | 4.308e-08 |
| log_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.383 | 16777216 | 0.969 | 4.308e-08 |
| log_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.384 | 16777216 | 0.967 | 4.308e-08 |
| maximum_f64_n1048576 | jax-cuda | 32 | 15 | 1.902 | 25165824 | 0.293 | 0 |
| maximum_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.394 | 25165824 | 1.413 | 0 |
| maximum_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.394 | 25165824 | 1.412 | 0 |
| maximum_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.395 | 25165824 | 1.408 | 0 |
| minimum_f64_n1048576 | jax-cuda | 32 | 15 | 1.888 | 25165824 | 0.295 | 0 |
| minimum_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.395 | 25165824 | 1.407 | 0 |
| minimum_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.394 | 25165824 | 1.413 | 0 |
| minimum_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.395 | 25165824 | 1.410 | 0 |
| mul_f64_n1048576 | jax-cuda | 32 | 15 | 1.907 | 25165824 | 0.292 | 0 |
| mul_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.393 | 25165824 | 1.416 | 0 |
| mul_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.422 | 25165824 | 1.319 | 0 |
| mul_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.414 | 25165824 | 1.345 | 0 |
| neg_f64_n1048576 | jax-cuda | 32 | 15 | 1.841 | 16777216 | 0.201 | 0 |
| neg_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.248 | 16777216 | 1.497 | 0 |
| neg_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.276 | 16777216 | 1.346 | 0 |
| neg_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.278 | 16777216 | 1.332 | 0 |
| pow_f64_n1048576 | jax-cuda | 32 | 15 | 1.954 | 25165824 | 0.285 | 1.48e-07 |
| pow_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.932 | 25165824 | 0.597 | 1.48e-07 |
| pow_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.818 | 25165824 | 0.680 | 1.48e-07 |
| pow_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.820 | 25165824 | 0.679 | 1.48e-07 |
| reduce_max_contiguous_axis_f64_n1048576 | jax-cuda | 32 | 15 | 3.500 | 8396800 | 0.053 | 0 |
| reduce_max_contiguous_axis_f64_n1048576 | pytorch-cuda | 512 | 15 | 3.665 | 8396800 | 0.810 | 0 |
| reduce_max_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.467 | 8396800 | 0.428 | 0 |
| reduce_max_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.466 | 8396800 | 0.429 | 0 |
| reduce_max_strided_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.475 | 8396800 | 0.075 | 0 |
| reduce_max_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.356 | 8396800 | 0.443 | 0 |
| reduce_max_strided_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.842 | 8396800 | 0.387 | 0 |
| reduce_max_strided_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.831 | 8396800 | 0.388 | 0 |
| reduce_mean_contiguous_axis_f64_n1048576 | jax-cuda | 64 | 15 | 3.485 | 8396800 | 0.107 | 6.5e-09 |
| reduce_mean_contiguous_axis_f64_n1048576 | pytorch-cuda | 512 | 15 | 3.547 | 8396800 | 0.837 | 3.9e-09 |
| reduce_mean_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 2.481 | 8396800 | 0.299 | 4.759e-09 |
| reduce_mean_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 2.465 | 8396800 | 0.301 | 4.759e-09 |
| reduce_mean_strided_axis_f64_n1048576 | jax-cuda | 64 | 15 | 3.447 | 8396800 | 0.108 | 5.847e-09 |
| reduce_mean_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.319 | 8396800 | 0.448 | 8.878e-09 |
| reduce_mean_strided_axis_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 2.453 | 8396800 | 0.303 | 7.425e-09 |
| reduce_mean_strided_axis_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 3.000 | 8396800 | 0.248 | 7.425e-09 |
| reduce_min_contiguous_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.573 | 8396800 | 0.072 | 0 |
| reduce_min_contiguous_axis_f64_n1048576 | pytorch-cuda | 512 | 15 | 3.667 | 8396800 | 0.810 | 0 |
| reduce_min_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.459 | 8396800 | 0.429 | 0 |
| reduce_min_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.468 | 8396800 | 0.428 | 0 |
| reduce_min_strided_axis_f64_n1048576 | jax-cuda | 64 | 15 | 3.323 | 8396800 | 0.112 | 0 |
| reduce_min_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.357 | 8396800 | 0.442 | 0 |
| reduce_min_strided_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.835 | 8396800 | 0.387 | 0 |
| reduce_min_strided_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.824 | 8396800 | 0.388 | 0 |
| reduce_prod_contiguous_axis_f64_n1048576 | jax-cuda | 64 | 15 | 3.282 | 8396800 | 0.113 | 4.436e-06 |
| reduce_prod_contiguous_axis_f64_n1048576 | pytorch-cuda | 512 | 15 | 3.633 | 8396800 | 0.818 | 4.216e-06 |
| reduce_prod_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.381 | 8396800 | 0.439 | 3.55e-06 |
| reduce_prod_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.386 | 8396800 | 0.439 | 3.55e-06 |
| reduce_prod_strided_axis_f64_n1048576 | jax-cuda | 64 | 15 | 3.201 | 8396800 | 0.116 | 4.219e-06 |
| reduce_prod_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.320 | 8396800 | 0.447 | 4.721e-06 |
| reduce_prod_strided_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.583 | 8396800 | 0.415 | 4.326e-06 |
| reduce_prod_strided_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.585 | 8396800 | 0.414 | 4.326e-06 |
| reduce_sum_contiguous_axis_f64_n1048576 | jax-cuda | 32 | 15 | 3.439 | 8396800 | 0.054 | 4.449e-06 |
| reduce_sum_contiguous_axis_f64_n1048576 | pytorch-cuda | 512 | 15 | 3.581 | 8396800 | 0.830 | 2.961e-06 |
| reduce_sum_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.290 | 8396800 | 0.451 | 3.92e-06 |
| reduce_sum_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.294 | 8396800 | 0.451 | 3.92e-06 |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | jax-cuda | — | — | — | 8396800 | unavailable | No equivalent single axis-wise sum-of-squares API; multiplying then reducing is not used as a synthetic reference arm. |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | pytorch-cuda | — | — | — | 8396800 | unavailable | No equivalent single axis-wise sum-of-squares API; multiplying then reducing is not used as a synthetic reference arm. |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.156 | 8396800 | 0.471 | 3.293e-07 |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.159 | 8396800 | 0.470 | 3.293e-07 |
| reduce_sum_squares_strided_axis_f64_n1048576 | jax-cuda | — | — | — | 8396800 | unavailable | No equivalent single axis-wise sum-of-squares API; multiplying then reducing is not used as a synthetic reference arm. |
| reduce_sum_squares_strided_axis_f64_n1048576 | pytorch-cuda | — | — | — | 8396800 | unavailable | No equivalent single axis-wise sum-of-squares API; multiplying then reducing is not used as a synthetic reference arm. |
| reduce_sum_squares_strided_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.615 | 8396800 | 0.411 | 3.123e-06 |
| reduce_sum_squares_strided_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.613 | 8396800 | 0.411 | 3.123e-06 |
| reduce_sum_strided_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.512 | 8396800 | 0.074 | 4.807e-06 |
| reduce_sum_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.312 | 8396800 | 0.448 | 7.036e-06 |
| reduce_sum_strided_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.601 | 8396800 | 0.412 | 6.393e-06 |
| reduce_sum_strided_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.606 | 8396800 | 0.412 | 6.393e-06 |
| rem_f64_n1048576 | jax-cuda | 32 | 15 | 1.568 | 25165824 | 0.355 | 0 |
| rem_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.393 | 25165824 | 1.415 | 0 |
| rem_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.395 | 25165824 | 1.409 | 0 |
| rem_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.396 | 25165824 | 1.404 | 0 |
| rsqrt_f64_n1048576 | jax-cuda | 32 | 15 | 2.154 | 16777216 | 0.172 | 6.504e-08 |
| rsqrt_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.250 | 16777216 | 1.482 | 6.504e-08 |
| rsqrt_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.286 | 16777216 | 1.296 | 6.504e-08 |
| rsqrt_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.288 | 16777216 | 1.287 | 6.504e-08 |
| scale_complex_c64_n1048576 | jax-cuda | 16 | 15 | 0.899 | 33554448 | 0.413 | 4.129e-08 |
| scale_complex_c64_n1048576 | pytorch-cuda | 16 | 15 | 0.393 | 33554448 | 0.945 | 0 |
| scale_complex_c64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.410 | 33554448 | 0.906 | 4.129e-08 |
| scale_complex_c64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.411 | 33554448 | 0.903 | 4.129e-08 |
| scale_real_f64_n1048576 | jax-cuda | 32 | 15 | 1.798 | 16777224 | 0.206 | 0 |
| scale_real_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.300 | 16777224 | 1.235 | 0 |
| scale_real_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.416 | 16777224 | 0.893 | 0 |
| scale_real_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.418 | 16777224 | 0.887 | 0 |
| sign_f64_n1048576 | jax-cuda | 32 | 15 | 1.483 | 16777216 | 0.250 | 0 |
| sign_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.245 | 16777216 | 1.513 | 0 |
| sign_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.281 | 16777216 | 1.320 | 0 |
| sign_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.283 | 16777216 | 1.312 | 0 |
| sin_f64_n1048576 | jax-cuda | 32 | 15 | 1.543 | 16777216 | 0.240 | 4.153e-08 |
| sin_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.353 | 16777216 | 1.052 | 4.153e-08 |
| sin_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.339 | 16777216 | 1.093 | 4.153e-08 |
| sin_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.340 | 16777216 | 1.090 | 4.153e-08 |
| sqrt_f64_n1048576 | jax-cuda | 32 | 15 | 1.599 | 16777216 | 0.232 | 0 |
| sqrt_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.248 | 16777216 | 1.493 | 0 |
| sqrt_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.289 | 16777216 | 1.286 | 0 |
| sqrt_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.291 | 16777216 | 1.274 | 0 |
| sub_f64_n1048576 | jax-cuda | 32 | 15 | 1.928 | 25165824 | 0.289 | 0 |
| sub_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.396 | 25165824 | 1.406 | 0 |
| sub_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.413 | 25165824 | 1.347 | 0 |
| sub_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.426 | 25165824 | 1.308 | 0 |
| tanh_f64_n1048576 | jax-cuda | 32 | 15 | 1.600 | 16777216 | 0.232 | 4.437e-08 |
| tanh_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.263 | 16777216 | 1.413 | 4.437e-08 |
| tanh_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.297 | 16777216 | 1.250 | 4.437e-08 |
| tanh_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.300 | 16777216 | 1.235 | 4.437e-08 |
| where_select_f64_n1048576 | jax-cuda | 32 | 15 | 1.715 | 26214400 | 0.338 | 0 |
| where_select_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.446 | 26214400 | 1.300 | 0 |
| where_select_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.431 | 26214400 | 1.346 | 0 |
| where_select_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.437 | 26214400 | 1.328 | 0 |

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
suite_file: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/data/results/nvidia-gpu/gpu/routine_selection/20261219_082511/gpu_isolated_ops.yaml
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
  - 0.0926
  - 0.09274
  - 0.09264
  - 0.09293
  - 0.09295
  - 0.09411
  - 0.09313
  - 0.09258
  - 0.09256
  - 0.09231
  - 0.092601
  - 0.09427
  - 0.0928
  - 0.09436
  - 0.09224
  median_ms: 0.09274
  bytes_per_second: 1447247444468.4062
  torch_version: 2.11.0+cu128
  cuda_version: '12.8'
  timestamp: '2026-12-19T08:38:20.755283+00:00'
gpu_assignment:
  role: benchmark
  physical_device_index: 0
  device_uuid: GPU-643dbc5c-49fa-dc70-e47b-0592120716c4
  cuda_visible_devices: GPU-643dbc5c-49fa-dc70-e47b-0592120716c4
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
    data/results/nvidia-gpu/gpu/isolated_ops/20261219_082511/fixtures/manifest.json: eb59c5ecac3a5e0aa330c15d684ff9227f43c48c88f4626844be7f1f32d9f74f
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
        finished_at: '2026-12-19T08:38:45Z'
      pytorch-cuda:
        arm: pytorch-cuda
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-19T08:38:37Z'
      tenferro-cuda-direct:
        arm: tenferro-cuda-direct
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-19T08:38:26Z'
      tenferro-cuda-eager:
        arm: tenferro-cuda-eager
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-19T08:38:31Z'
  compile:
    case_wall_seconds: 17.154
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
| add_f64_n1048576 | tenferro-cuda-direct | add_f64_n1048576 untimed 153.2 ms is 2397% of the 6.4 ms timed region (budget 20%) |
| sub_f64_n1048576 | tenferro-cuda-direct | sub_f64_n1048576 untimed 81.8 ms is 1304% of the 6.3 ms timed region (budget 20%) |
| mul_f64_n1048576 | tenferro-cuda-direct | mul_f64_n1048576 untimed 95.3 ms is 1499% of the 6.4 ms timed region (budget 20%) |
| div_f64_n1048576 | tenferro-cuda-direct | div_f64_n1048576 untimed 96.1 ms is 1566% of the 6.1 ms timed region (budget 20%) |
| rem_f64_n1048576 | tenferro-cuda-direct | rem_f64_n1048576 untimed 103.7 ms is 1751% of the 5.9 ms timed region (budget 20%) |
| pow_f64_n1048576 | tenferro-cuda-direct | pow_f64_n1048576 untimed 87.9 ms is 716% of the 12.3 ms timed region (budget 20%) |
| maximum_f64_n1048576 | tenferro-cuda-direct | maximum_f64_n1048576 untimed 108.5 ms is 1836% of the 5.9 ms timed region (budget 20%) |
| minimum_f64_n1048576 | tenferro-cuda-direct | minimum_f64_n1048576 untimed 96.6 ms is 1637% of the 5.9 ms timed region (budget 20%) |
| neg_f64_n1048576 | tenferro-cuda-direct | neg_f64_n1048576 untimed 87.6 ms is 2115% of the 4.1 ms timed region (budget 20%) |
| abs_f64_n1048576 | tenferro-cuda-direct | abs_f64_n1048576 untimed 75.8 ms is 1830% of the 4.1 ms timed region (budget 20%) |
| sign_f64_n1048576 | tenferro-cuda-direct | sign_f64_n1048576 untimed 75.5 ms is 1790% of the 4.2 ms timed region (budget 20%) |
| conj_c64_n1048576 | tenferro-cuda-direct | conj_c64_n1048576 untimed 112.5 ms is 1974% of the 5.7 ms timed region (budget 20%) |
| exp_f64_n1048576 | tenferro-cuda-direct | exp_f64_n1048576 untimed 89.0 ms is 2001% of the 4.4 ms timed region (budget 20%) |
| expm1_f64_n1048576 | tenferro-cuda-direct | expm1_f64_n1048576 untimed 78.9 ms is 1621% of the 4.9 ms timed region (budget 20%) |
| log_f64_n1048576 | tenferro-cuda-direct | log_f64_n1048576 untimed 75.2 ms is 1304% of the 5.8 ms timed region (budget 20%) |
| log1p_f64_n1048576 | tenferro-cuda-direct | log1p_f64_n1048576 untimed 86.8 ms is 1515% of the 5.7 ms timed region (budget 20%) |
| erf_f64_n1048576 | tenferro-cuda-direct | erf_f64_n1048576 untimed 94.3 ms is 1411% of the 6.7 ms timed region (budget 20%) |
| sin_f64_n1048576 | tenferro-cuda-direct | sin_f64_n1048576 untimed 76.1 ms is 1495% of the 5.1 ms timed region (budget 20%) |
| cos_f64_n1048576 | tenferro-cuda-direct | cos_f64_n1048576 untimed 75.5 ms is 1462% of the 5.2 ms timed region (budget 20%) |
| tanh_f64_n1048576 | tenferro-cuda-direct | tanh_f64_n1048576 untimed 80.9 ms is 1818% of the 4.4 ms timed region (budget 20%) |
| sqrt_f64_n1048576 | tenferro-cuda-direct | sqrt_f64_n1048576 untimed 71.8 ms is 1659% of the 4.3 ms timed region (budget 20%) |
| rsqrt_f64_n1048576 | tenferro-cuda-direct | rsqrt_f64_n1048576 untimed 85.2 ms is 1986% of the 4.3 ms timed region (budget 20%) |
| compare_f64_n1048576 | tenferro-cuda-direct | compare_f64_n1048576 untimed 54.4 ms is 754% of the 7.2 ms timed region (budget 20%) |
| where_select_f64_n1048576 | tenferro-cuda-direct | where_select_f64_n1048576 untimed 86.0 ms is 1331% of the 6.5 ms timed region (budget 20%) |
| clamp_f64_n1048576 | tenferro-cuda-direct | clamp_f64_n1048576 untimed 97.5 ms is 676% of the 14.4 ms timed region (budget 20%) |
| reduce_sum_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_sum_contiguous_axis_f64_n1048576 untimed 18.5 ms is 37% of the 49.5 ms timed region (budget 20%) |
| reduce_sum_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_sum_strided_axis_f64_n1048576 untimed 20.8 ms is 38% of the 54.0 ms timed region (budget 20%) |
| reduce_prod_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_prod_contiguous_axis_f64_n1048576 untimed 16.3 ms is 32% of the 50.7 ms timed region (budget 20%) |
| reduce_prod_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_prod_strided_axis_f64_n1048576 untimed 16.8 ms is 31% of the 54.2 ms timed region (budget 20%) |
| reduce_max_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_max_contiguous_axis_f64_n1048576 untimed 16.6 ms is 32% of the 52.1 ms timed region (budget 20%) |
| reduce_max_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_max_strided_axis_f64_n1048576 untimed 17.2 ms is 30% of the 57.6 ms timed region (budget 20%) |
| reduce_min_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_min_contiguous_axis_f64_n1048576 untimed 16.4 ms is 32% of the 51.9 ms timed region (budget 20%) |
| reduce_min_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_min_strided_axis_f64_n1048576 untimed 17.2 ms is 30% of the 57.5 ms timed region (budget 20%) |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_sum_squares_contiguous_axis_f64_n1048576 untimed 15.8 ms is 33% of the 47.3 ms timed region (budget 20%) |
| reduce_sum_squares_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_sum_squares_strided_axis_f64_n1048576 untimed 17.0 ms is 31% of the 54.3 ms timed region (budget 20%) |
| reduce_mean_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_mean_contiguous_axis_f64_n1048576 untimed 13.3 ms is 36% of the 37.3 ms timed region (budget 20%) |
| reduce_mean_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_mean_strided_axis_f64_n1048576 untimed 13.5 ms is 37% of the 36.8 ms timed region (budget 20%) |
| scale_real_f64_n1048576 | tenferro-cuda-direct | scale_real_f64_n1048576 untimed 76.3 ms is 1224% of the 6.2 ms timed region (budget 20%) |
| scale_complex_c64_n1048576 | tenferro-cuda-direct | scale_complex_c64_n1048576 untimed 122.1 ms is 1987% of the 6.1 ms timed region (budget 20%) |
| add_f64_n1048576 | tenferro-cuda-eager | add_f64_n1048576 untimed 180.1 ms is 2906% of the 6.2 ms timed region (budget 20%) |
| sub_f64_n1048576 | tenferro-cuda-eager | sub_f64_n1048576 untimed 86.9 ms is 1370% of the 6.3 ms timed region (budget 20%) |
| mul_f64_n1048576 | tenferro-cuda-eager | mul_f64_n1048576 untimed 78.2 ms is 1247% of the 6.3 ms timed region (budget 20%) |
| div_f64_n1048576 | tenferro-cuda-eager | div_f64_n1048576 untimed 86.6 ms is 1391% of the 6.2 ms timed region (budget 20%) |
| rem_f64_n1048576 | tenferro-cuda-eager | rem_f64_n1048576 untimed 100.5 ms is 1691% of the 5.9 ms timed region (budget 20%) |
| pow_f64_n1048576 | tenferro-cuda-eager | pow_f64_n1048576 untimed 94.7 ms is 770% of the 12.3 ms timed region (budget 20%) |
| maximum_f64_n1048576 | tenferro-cuda-eager | maximum_f64_n1048576 untimed 94.4 ms is 1594% of the 5.9 ms timed region (budget 20%) |
| minimum_f64_n1048576 | tenferro-cuda-eager | minimum_f64_n1048576 untimed 122.2 ms is 2065% of the 5.9 ms timed region (budget 20%) |
| neg_f64_n1048576 | tenferro-cuda-eager | neg_f64_n1048576 untimed 77.8 ms is 1863% of the 4.2 ms timed region (budget 20%) |
| abs_f64_n1048576 | tenferro-cuda-eager | abs_f64_n1048576 untimed 76.6 ms is 1835% of the 4.2 ms timed region (budget 20%) |
| sign_f64_n1048576 | tenferro-cuda-eager | sign_f64_n1048576 untimed 80.1 ms is 1887% of the 4.2 ms timed region (budget 20%) |
| conj_c64_n1048576 | tenferro-cuda-eager | conj_c64_n1048576 untimed 116.4 ms is 2040% of the 5.7 ms timed region (budget 20%) |
| exp_f64_n1048576 | tenferro-cuda-eager | exp_f64_n1048576 untimed 91.1 ms is 2042% of the 4.5 ms timed region (budget 20%) |
| expm1_f64_n1048576 | tenferro-cuda-eager | expm1_f64_n1048576 untimed 80.7 ms is 1642% of the 4.9 ms timed region (budget 20%) |
| log_f64_n1048576 | tenferro-cuda-eager | log_f64_n1048576 untimed 75.1 ms is 1305% of the 5.8 ms timed region (budget 20%) |
| log1p_f64_n1048576 | tenferro-cuda-eager | log1p_f64_n1048576 untimed 87.6 ms is 1516% of the 5.8 ms timed region (budget 20%) |
| erf_f64_n1048576 | tenferro-cuda-eager | erf_f64_n1048576 untimed 104.6 ms is 1514% of the 6.9 ms timed region (budget 20%) |
| sin_f64_n1048576 | tenferro-cuda-eager | sin_f64_n1048576 untimed 76.3 ms is 1495% of the 5.1 ms timed region (budget 20%) |
| cos_f64_n1048576 | tenferro-cuda-eager | cos_f64_n1048576 untimed 80.3 ms is 1548% of the 5.2 ms timed region (budget 20%) |
| tanh_f64_n1048576 | tenferro-cuda-eager | tanh_f64_n1048576 untimed 86.6 ms is 1922% of the 4.5 ms timed region (budget 20%) |
| sqrt_f64_n1048576 | tenferro-cuda-eager | sqrt_f64_n1048576 untimed 74.3 ms is 1701% of the 4.4 ms timed region (budget 20%) |
| rsqrt_f64_n1048576 | tenferro-cuda-eager | rsqrt_f64_n1048576 untimed 91.1 ms is 2106% of the 4.3 ms timed region (budget 20%) |
| compare_f64_n1048576 | tenferro-cuda-eager | compare_f64_n1048576 untimed 57.3 ms is 794% of the 7.2 ms timed region (budget 20%) |
| where_select_f64_n1048576 | tenferro-cuda-eager | where_select_f64_n1048576 untimed 86.7 ms is 1325% of the 6.5 ms timed region (budget 20%) |
| clamp_f64_n1048576 | tenferro-cuda-eager | clamp_f64_n1048576 untimed 80.3 ms is 377% of the 21.3 ms timed region (budget 20%) |
| reduce_sum_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_sum_contiguous_axis_f64_n1048576 untimed 26.2 ms is 53% of the 49.9 ms timed region (budget 20%) |
| reduce_sum_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_sum_strided_axis_f64_n1048576 untimed 17.8 ms is 33% of the 54.1 ms timed region (budget 20%) |
| reduce_prod_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_prod_contiguous_axis_f64_n1048576 untimed 20.0 ms is 39% of the 50.8 ms timed region (budget 20%) |
| reduce_prod_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_prod_strided_axis_f64_n1048576 untimed 17.7 ms is 33% of the 54.3 ms timed region (budget 20%) |
| reduce_max_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_max_contiguous_axis_f64_n1048576 untimed 21.5 ms is 41% of the 52.0 ms timed region (budget 20%) |
| reduce_max_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_max_strided_axis_f64_n1048576 untimed 17.1 ms is 30% of the 57.9 ms timed region (budget 20%) |
| reduce_min_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_min_contiguous_axis_f64_n1048576 untimed 20.5 ms is 39% of the 52.0 ms timed region (budget 20%) |
| reduce_min_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_min_strided_axis_f64_n1048576 untimed 17.9 ms is 31% of the 57.8 ms timed region (budget 20%) |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_sum_squares_contiguous_axis_f64_n1048576 untimed 19.7 ms is 42% of the 47.4 ms timed region (budget 20%) |
| reduce_sum_squares_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_sum_squares_strided_axis_f64_n1048576 untimed 16.7 ms is 30% of the 55.1 ms timed region (budget 20%) |
| reduce_mean_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_mean_contiguous_axis_f64_n1048576 untimed 14.3 ms is 38% of the 37.6 ms timed region (budget 20%) |
| reduce_mean_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_mean_strided_axis_f64_n1048576 untimed 14.7 ms is 34% of the 43.5 ms timed region (budget 20%) |
| scale_real_f64_n1048576 | tenferro-cuda-eager | scale_real_f64_n1048576 untimed 78.6 ms is 1251% of the 6.3 ms timed region (budget 20%) |
| scale_complex_c64_n1048576 | tenferro-cuda-eager | scale_complex_c64_n1048576 untimed 124.0 ms is 2009% of the 6.2 ms timed region (budget 20%) |
| add_f64_n1048576 | pytorch-cuda | add_f64_n1048576 untimed 209.2 ms is 3580% of the 5.8 ms timed region (budget 20%) |
| sub_f64_n1048576 | pytorch-cuda | sub_f64_n1048576 untimed 84.8 ms is 1430% of the 5.9 ms timed region (budget 20%) |
| mul_f64_n1048576 | pytorch-cuda | mul_f64_n1048576 untimed 70.4 ms is 1194% of the 5.9 ms timed region (budget 20%) |
| div_f64_n1048576 | pytorch-cuda | div_f64_n1048576 untimed 76.0 ms is 1191% of the 6.4 ms timed region (budget 20%) |
| rem_f64_n1048576 | pytorch-cuda | rem_f64_n1048576 untimed 89.4 ms is 1520% of the 5.9 ms timed region (budget 20%) |
| pow_f64_n1048576 | pytorch-cuda | pow_f64_n1048576 untimed 101.5 ms is 726% of the 14.0 ms timed region (budget 20%) |
| maximum_f64_n1048576 | pytorch-cuda | maximum_f64_n1048576 untimed 80.1 ms is 1354% of the 5.9 ms timed region (budget 20%) |
| minimum_f64_n1048576 | pytorch-cuda | minimum_f64_n1048576 untimed 55.0 ms is 930% of the 5.9 ms timed region (budget 20%) |
| neg_f64_n1048576 | pytorch-cuda | neg_f64_n1048576 untimed 64.7 ms is 1742% of the 3.7 ms timed region (budget 20%) |
| abs_f64_n1048576 | pytorch-cuda | abs_f64_n1048576 untimed 68.8 ms is 1823% of the 3.8 ms timed region (budget 20%) |
| sign_f64_n1048576 | pytorch-cuda | sign_f64_n1048576 untimed 65.0 ms is 1764% of the 3.7 ms timed region (budget 20%) |
| conj_c64_n1048576 | pytorch-cuda | conj_c64_n1048576 untimed 93.8 ms is 1626% of the 5.8 ms timed region (budget 20%) |
| exp_f64_n1048576 | pytorch-cuda | exp_f64_n1048576 untimed 71.2 ms is 1821% of the 3.9 ms timed region (budget 20%) |
| expm1_f64_n1048576 | pytorch-cuda | expm1_f64_n1048576 untimed 68.9 ms is 1470% of the 4.7 ms timed region (budget 20%) |
| log_f64_n1048576 | pytorch-cuda | log_f64_n1048576 untimed 84.8 ms is 1375% of the 6.2 ms timed region (budget 20%) |
| log1p_f64_n1048576 | pytorch-cuda | log1p_f64_n1048576 untimed 77.0 ms is 1227% of the 6.3 ms timed region (budget 20%) |
| erf_f64_n1048576 | pytorch-cuda | erf_f64_n1048576 untimed 75.9 ms is 1075% of the 7.1 ms timed region (budget 20%) |
| sin_f64_n1048576 | pytorch-cuda | sin_f64_n1048576 untimed 70.6 ms is 1335% of the 5.3 ms timed region (budget 20%) |
| cos_f64_n1048576 | pytorch-cuda | cos_f64_n1048576 untimed 74.4 ms is 1401% of the 5.3 ms timed region (budget 20%) |
| tanh_f64_n1048576 | pytorch-cuda | tanh_f64_n1048576 untimed 75.0 ms is 1907% of the 3.9 ms timed region (budget 20%) |
| sqrt_f64_n1048576 | pytorch-cuda | sqrt_f64_n1048576 untimed 65.3 ms is 1751% of the 3.7 ms timed region (budget 20%) |
| rsqrt_f64_n1048576 | pytorch-cuda | rsqrt_f64_n1048576 untimed 71.0 ms is 1891% of the 3.8 ms timed region (budget 20%) |
| compare_f64_n1048576 | pytorch-cuda | compare_f64_n1048576 untimed 71.1 ms is 1059% of the 6.7 ms timed region (budget 20%) |
| where_select_f64_n1048576 | pytorch-cuda | where_select_f64_n1048576 untimed 89.5 ms is 1339% of the 6.7 ms timed region (budget 20%) |
| clamp_f64_n1048576 | pytorch-cuda | clamp_f64_n1048576 untimed 61.4 ms is 1245% of the 4.9 ms timed region (budget 20%) |
| reduce_sum_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_sum_contiguous_axis_f64_n1048576 untimed 28.5 ms is 53% of the 53.9 ms timed region (budget 20%) |
| reduce_sum_strided_axis_f64_n1048576 | pytorch-cuda | reduce_sum_strided_axis_f64_n1048576 untimed 19.6 ms is 39% of the 49.7 ms timed region (budget 20%) |
| reduce_prod_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_prod_contiguous_axis_f64_n1048576 untimed 25.9 ms is 47% of the 54.8 ms timed region (budget 20%) |
| reduce_prod_strided_axis_f64_n1048576 | pytorch-cuda | reduce_prod_strided_axis_f64_n1048576 untimed 727.3 ms is 1460% of the 49.8 ms timed region (budget 20%) |
| reduce_max_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_max_contiguous_axis_f64_n1048576 untimed 27.0 ms is 49% of the 55.0 ms timed region (budget 20%) |
| reduce_max_strided_axis_f64_n1048576 | pytorch-cuda | reduce_max_strided_axis_f64_n1048576 untimed 19.4 ms is 38% of the 50.6 ms timed region (budget 20%) |
| reduce_min_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_min_contiguous_axis_f64_n1048576 untimed 23.6 ms is 43% of the 55.3 ms timed region (budget 20%) |
| reduce_min_strided_axis_f64_n1048576 | pytorch-cuda | reduce_min_strided_axis_f64_n1048576 untimed 22.1 ms is 44% of the 50.4 ms timed region (budget 20%) |
| reduce_mean_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_mean_contiguous_axis_f64_n1048576 untimed 23.5 ms is 44% of the 53.2 ms timed region (budget 20%) |
| reduce_mean_strided_axis_f64_n1048576 | pytorch-cuda | reduce_mean_strided_axis_f64_n1048576 untimed 23.1 ms is 46% of the 50.2 ms timed region (budget 20%) |
| scale_real_f64_n1048576 | pytorch-cuda | scale_real_f64_n1048576 untimed 69.7 ms is 1543% of the 4.5 ms timed region (budget 20%) |
| scale_complex_c64_n1048576 | pytorch-cuda | scale_complex_c64_n1048576 untimed 107.5 ms is 1826% of the 5.9 ms timed region (budget 20%) |
| add_f64_n1048576 | jax-cuda | add_f64_n1048576 untimed 332.8 ms is 8078% of the 4.1 ms timed region (budget 20%) |
| sub_f64_n1048576 | jax-cuda | sub_f64_n1048576 untimed 128.7 ms is 447% of the 28.8 ms timed region (budget 20%) |
| mul_f64_n1048576 | jax-cuda | mul_f64_n1048576 untimed 118.2 ms is 408% of the 29.0 ms timed region (budget 20%) |
| div_f64_n1048576 | jax-cuda | div_f64_n1048576 untimed 92.4 ms is 379% of the 24.4 ms timed region (budget 20%) |
| rem_f64_n1048576 | jax-cuda | rem_f64_n1048576 untimed 172.9 ms is 730% of the 23.7 ms timed region (budget 20%) |
| pow_f64_n1048576 | jax-cuda | pow_f64_n1048576 untimed 136.4 ms is 465% of the 29.3 ms timed region (budget 20%) |
| maximum_f64_n1048576 | jax-cuda | maximum_f64_n1048576 untimed 117.3 ms is 411% of the 28.5 ms timed region (budget 20%) |
| minimum_f64_n1048576 | jax-cuda | minimum_f64_n1048576 untimed 95.9 ms is 336% of the 28.5 ms timed region (budget 20%) |
| neg_f64_n1048576 | jax-cuda | neg_f64_n1048576 untimed 111.7 ms is 401% of the 27.8 ms timed region (budget 20%) |
| abs_f64_n1048576 | jax-cuda | abs_f64_n1048576 untimed 113.5 ms is 492% of the 23.1 ms timed region (budget 20%) |
| sign_f64_n1048576 | jax-cuda | sign_f64_n1048576 untimed 115.6 ms is 424% of the 27.2 ms timed region (budget 20%) |
| conj_c64_n1048576 | jax-cuda | conj_c64_n1048576 untimed 170.3 ms is 1457% of the 11.7 ms timed region (budget 20%) |
| exp_f64_n1048576 | jax-cuda | exp_f64_n1048576 untimed 112.3 ms is 463% of the 24.3 ms timed region (budget 20%) |
| expm1_f64_n1048576 | jax-cuda | expm1_f64_n1048576 untimed 130.3 ms is 574% of the 22.7 ms timed region (budget 20%) |
| log_f64_n1048576 | jax-cuda | log_f64_n1048576 untimed 142.5 ms is 583% of the 24.5 ms timed region (budget 20%) |
| log1p_f64_n1048576 | jax-cuda | log1p_f64_n1048576 untimed 156.6 ms is 665% of the 23.6 ms timed region (budget 20%) |
| erf_f64_n1048576 | jax-cuda | erf_f64_n1048576 untimed 138.5 ms is 420% of the 33.0 ms timed region (budget 20%) |
| sin_f64_n1048576 | jax-cuda | sin_f64_n1048576 untimed 167.2 ms is 730% of the 22.9 ms timed region (budget 20%) |
| cos_f64_n1048576 | jax-cuda | cos_f64_n1048576 untimed 151.0 ms is 616% of the 24.5 ms timed region (budget 20%) |
| tanh_f64_n1048576 | jax-cuda | tanh_f64_n1048576 untimed 127.4 ms is 528% of the 24.1 ms timed region (budget 20%) |
| sqrt_f64_n1048576 | jax-cuda | sqrt_f64_n1048576 untimed 114.2 ms is 477% of the 24.0 ms timed region (budget 20%) |
| rsqrt_f64_n1048576 | jax-cuda | rsqrt_f64_n1048576 untimed 115.9 ms is 357% of the 32.5 ms timed region (budget 20%) |
| compare_f64_n1048576 | jax-cuda | compare_f64_n1048576 untimed 105.7 ms is 440% of the 24.0 ms timed region (budget 20%) |
| where_select_f64_n1048576 | jax-cuda | where_select_f64_n1048576 untimed 111.1 ms is 432% of the 25.7 ms timed region (budget 20%) |
| clamp_f64_n1048576 | jax-cuda | clamp_f64_n1048576 untimed 106.2 ms is 438% of the 24.2 ms timed region (budget 20%) |
| reduce_sum_contiguous_axis_f64_n1048576 | jax-cuda | reduce_sum_contiguous_axis_f64_n1048576 untimed 208.9 ms is 435% of the 48.1 ms timed region (budget 20%) |
| reduce_sum_strided_axis_f64_n1048576 | jax-cuda | reduce_sum_strided_axis_f64_n1048576 untimed 179.8 ms is 532% of the 33.8 ms timed region (budget 20%) |
| reduce_prod_contiguous_axis_f64_n1048576 | jax-cuda | reduce_prod_contiguous_axis_f64_n1048576 untimed 204.1 ms is 383% of the 53.3 ms timed region (budget 20%) |
| reduce_prod_strided_axis_f64_n1048576 | jax-cuda | reduce_prod_strided_axis_f64_n1048576 untimed 156.2 ms is 326% of the 47.9 ms timed region (budget 20%) |
| reduce_max_contiguous_axis_f64_n1048576 | jax-cuda | reduce_max_contiguous_axis_f64_n1048576 untimed 303.6 ms is 665% of the 45.7 ms timed region (budget 20%) |
| reduce_max_strided_axis_f64_n1048576 | jax-cuda | reduce_max_strided_axis_f64_n1048576 untimed 238.2 ms is 689% of the 34.6 ms timed region (budget 20%) |
| reduce_min_contiguous_axis_f64_n1048576 | jax-cuda | reduce_min_contiguous_axis_f64_n1048576 untimed 103.4 ms is 298% of the 34.7 ms timed region (budget 20%) |
| reduce_min_strided_axis_f64_n1048576 | jax-cuda | reduce_min_strided_axis_f64_n1048576 untimed 108.8 ms is 217% of the 50.2 ms timed region (budget 20%) |
| reduce_mean_contiguous_axis_f64_n1048576 | jax-cuda | reduce_mean_contiguous_axis_f64_n1048576 untimed 89.4 ms is 171% of the 52.3 ms timed region (budget 20%) |
| reduce_mean_strided_axis_f64_n1048576 | jax-cuda | reduce_mean_strided_axis_f64_n1048576 untimed 114.4 ms is 221% of the 51.8 ms timed region (budget 20%) |
| scale_real_f64_n1048576 | jax-cuda | scale_real_f64_n1048576 untimed 115.1 ms is 426% of the 27.0 ms timed region (budget 20%) |
| scale_complex_c64_n1048576 | jax-cuda | scale_complex_c64_n1048576 untimed 162.3 ms is 1204% of the 13.5 ms timed region (budget 20%) |
