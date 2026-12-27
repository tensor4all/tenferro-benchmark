# gpu/isolated_ops: CUDA public API benchmark

Measured cells: **152**. Unsupported cells: **4**, including **0** numerically verified but timing-excluded cells. Historical cells: **24** (status `superseded`, excluded from the current counts above and listed under Superseded rows). Unsupported and historical cells do not count as measured coverage.

Logical traffic: this run measured a plain device copy of 67108864 bytes at **1415.6 GB/s** on this device. Every record carries the logical bytes the case must move per operation and the ratio of the case's implied rate to that copy rate, in the sampling table below. Logical bytes are the declared array sizes, not device DRAM traffic: a case whose operands stay in cache moves less DRAM than its arrays suggest, so a ratio above 1 is recorded, not rejected.

Raw run: `data/results/nvidia-gpu/gpu/isolated_ops/20261227_013009/`.

Isolated public APIs and explicit unsupported timing contracts. Issue 155.

This run did not compile: no NVRTC module was built in any of its arms. That describes this run only, and does not show that the CUDA artifact cache was warm.

Values are median (IQR) **µs per operation**. Samples time batches of declared operations plus device synchronization; retained output memory is limited to 256 MiB. Batch counts and raw durations are preserved in JSONL.

Cases marked † (**13** of 39) were sampled with a different number of operations per sample on different arms (see Ops/sample in the sampling table). Each value is still per operation, but the arms amortise launch and synchronization over different batch sizes, so a ratio between their columns is approximate and is not presented as a like-for-like comparison.

Setup, input transfers, library/plan initialization, JIT compilation, validation downloads and output destruction are outside timing. Intrinsic output allocation is inside timing; output-reuse rows instead use preallocated destinations across samples. Accumulating destinations are restored from prepared GPU seeds and synchronized before every batch clock, including initialization and calibration. Direct and eager each use one entered session across samples; direct FFT uses cached `FftExecutor`. JAX eager and compiled JIT are separate arms.

All measured output elements are checked against independently generated NumPy/SciPy reference results before and after sampling. Unsupported rows include unavailable APIs and APIs whose internal setup cannot be excluded; these are not performance measurements. Short batches limited by output memory remain identifiable in the sampling table.

Axis-specific cases declare a `layout_class` (`contiguous_axis` or `strided_axis`) in both the case id and the Layout class column (`tenferro-benchmark#626`). Backends are paired by physical memory access pattern in their native layout (column-major `tenferro-*` vs row-major `pytorch-*`/`jax-*`), and both classes are reported as separate rows.

| Case | Layout class | tenferro-cuda-direct | tenferro-cuda-direct launches/op | pytorch-cuda | jax-cuda |
| --- | --- | ---: | ---: | ---: | ---: |
| add_f64_n1048576 † | — | 13.665 (0.273) | 1 | 14.033 (0.610) | 67.381 (1.858) |
| sub_f64_n1048576 † | — | 13.323 (0.380) | 1 | 12.277 (0.135) | 65.637 (1.463) |
| mul_f64_n1048576 | — | 13.062 (0.257) | 1 | 12.611 (0.100) | 61.427 (0.684) |
| div_f64_n1048576 | — | 12.955 (0.307) | 1 | 13.396 (0.150) | 55.044 (1.690) |
| rem_f64_n1048576 | — | 12.329 (0.048) | 1 | 12.368 (0.261) | 54.450 (1.041) |
| pow_f64_n1048576 | — | 25.779 (0.079) | 1 | 29.373 (0.469) | 63.629 (2.873) |
| maximum_f64_n1048576 | — | 12.261 (0.060) | 1 | 12.418 (0.137) | 66.970 (20.076) |
| minimum_f64_n1048576 | — | 12.253 (0.085) | 1 | 12.578 (0.335) | 58.970 (3.326) |
| neg_f64_n1048576 | — | 8.760 (0.060) | 1 | 7.871 (0.063) | 64.630 (3.066) |
| abs_f64_n1048576 | — | 8.810 (0.045) | 1 | 7.917 (0.041) | 58.961 (5.887) |
| sign_f64_n1048576 | — | 8.939 (0.051) | 1 | 7.934 (0.328) | 56.549 (1.034) |
| conj_c64_n1048576 | — | 25.047 (0.312) | 1 | 25.075 (0.298) | 51.915 (2.730) |
| exp_f64_n1048576 | — | 9.420 (0.033) | 1 | 8.229 (0.303) | 55.099 (0.432) |
| expm1_f64_n1048576 | — | 10.305 (0.035) | 1 | 9.703 (0.028) | 56.291 (2.870) |
| log_f64_n1048576 | — | 12.147 (0.025) | 1 | 12.597 (0.058) | 56.252 (1.187) |
| log1p_f64_n1048576 | — | 12.100 (0.014) | 1 | 13.019 (0.068) | 50.081 (1.124) |
| erf_f64_n1048576 | — | 14.077 (0.034) | 1 | 14.331 (0.034) | 74.071 (2.709) |
| sin_f64_n1048576 | — | 10.771 (0.045) | 1 | 11.374 (0.140) | 53.160 (1.720) |
| cos_f64_n1048576 | — | 10.876 (0.024) | 1 | 11.396 (0.061) | 56.774 (2.193) |
| tanh_f64_n1048576 | — | 9.425 (0.034) | 1 | 8.111 (0.048) | 52.215 (2.133) |
| sqrt_f64_n1048576 | — | 9.225 (0.035) | 1 | 7.971 (0.071) | 51.279 (0.840) |
| rsqrt_f64_n1048576 | — | 9.085 (0.023) | 1 | 7.926 (0.053) | 74.485 (2.286) |
| compare_f64_n1048576 † | — | 7.610 (0.043) | 1 | 8.992 (0.069) | 54.599 (1.723) |
| where_select_f64_n1048576 | — | 13.379 (0.152) | 1 | 14.168 (0.142) | 63.404 (6.710) |
| clamp_f64_n1048576 | — | 30.781 (0.171) | 3 | 10.250 (0.075) | 56.268 (0.784) |
| reduce_sum_f64_n1048576 † | — | 14.705 (0.010) (superseded) | — | 7.092 (0.003) (superseded) | 75.960 (1.141) (superseded) |
| reduce_sum_contiguous_axis_f64_n1048576 † | contiguous_axis | 13.256 (0.067) | 2 | 7.118 (0.045) | 114.986 (4.846) |
| reduce_sum_strided_axis_f64_n1048576 † | strided_axis | 14.268 (0.010) | 2 | 13.063 (0.008) | 83.081 (19.378) |
| reduce_prod_f64_n1048576 † | — | 14.675 (0.021) (superseded) | — | 7.173 (0.015) (superseded) | 43.792 (0.837) (superseded) |
| reduce_prod_contiguous_axis_f64_n1048576 † | contiguous_axis | 13.367 (0.019) | 2 | 7.191 (0.006) | 112.231 (31.917) |
| reduce_prod_strided_axis_f64_n1048576 † | strided_axis | 14.212 (0.011) | 2 | 13.050 (0.209) | 83.563 (27.671) |
| reduce_max_f64_n1048576 † | — | 15.630 (0.017) (superseded) | — | 7.301 (0.010) (superseded) | 72.734 (2.290) (superseded) |
| reduce_max_contiguous_axis_f64_n1048576 † | contiguous_axis | 13.638 (0.017) | 2 | 7.245 (0.004) | 125.489 (4.297) |
| reduce_max_strided_axis_f64_n1048576 † | strided_axis | 15.069 (0.007) | 2 | 13.205 (0.013) | 63.674 (35.721) |
| reduce_min_f64_n1048576 † | — | 15.681 (0.019) (superseded) | — | 7.218 (0.015) (superseded) | 76.168 (4.853) (superseded) |
| reduce_min_contiguous_axis_f64_n1048576 † | contiguous_axis | 13.625 (0.009) | 2 | 7.251 (0.004) | 77.382 (42.759) |
| reduce_min_strided_axis_f64_n1048576 † | strided_axis | 15.073 (0.007) | 2 | 13.199 (0.015) | 50.497 (1.158) |
| reduce_sum_squares_f64_n1048576 | — | 14.691 (0.006) (superseded) | — | unsupported (superseded) | unsupported (superseded) |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | contiguous_axis | 12.518 (0.012) | 2 | unsupported | unsupported |
| reduce_sum_squares_strided_axis_f64_n1048576 | strided_axis | 14.243 (0.017) | 2 | unsupported | unsupported |
| reduce_mean_f64_n1048576 † | — | 20.595 (0.011) (superseded) | — | 7.080 (0.019) (superseded) | 76.979 (14.570) (superseded) |
| reduce_mean_contiguous_axis_f64_n1048576 † | contiguous_axis | 19.634 (0.089) | 3 | 7.067 (0.006) | 57.801 (0.730) |
| reduce_mean_strided_axis_f64_n1048576 † | strided_axis | 19.544 (0.079) | 3 | 12.988 (0.017) | 53.862 (1.228) |
| scale_real_f64_n1048576 | — | 13.292 (0.046) | 1 | 9.432 (0.050) | 55.891 (1.763) |
| scale_complex_c64_n1048576 | — | 26.897 (0.181) | 1 | 25.640 (0.300) | 56.809 (4.256) |

## API-inclusive eager results

These values include eager dispatch through the `EagerTensor` API and any AD bookkeeping or output wrapping performed by the call.

| Case | Layout class | tenferro-cuda-eager | tenferro-cuda-eager launches/op |
| --- | --- | ---: | ---: |
| add_f64_n1048576 † | — | 17.290 (0.537) | 1 |
| sub_f64_n1048576 † | — | 13.354 (0.429) | 1 |
| mul_f64_n1048576 | — | 13.045 (0.219) | 1 |
| div_f64_n1048576 | — | 13.008 (0.193) | 1 |
| rem_f64_n1048576 | — | 12.385 (0.056) | 1 |
| pow_f64_n1048576 | — | 25.759 (0.034) | 1 |
| maximum_f64_n1048576 | — | 12.324 (0.102) | 1 |
| minimum_f64_n1048576 | — | 12.305 (0.061) | 1 |
| neg_f64_n1048576 | — | 8.810 (0.057) | 1 |
| abs_f64_n1048576 | — | 8.919 (0.061) | 1 |
| sign_f64_n1048576 | — | 9.040 (0.034) | 1 |
| conj_c64_n1048576 | — | 25.136 (0.154) | 1 |
| exp_f64_n1048576 | — | 9.461 (0.035) | 1 |
| expm1_f64_n1048576 | — | 10.371 (0.061) | 1 |
| log_f64_n1048576 | — | 12.187 (0.023) | 1 |
| log1p_f64_n1048576 | — | 12.203 (0.083) | 1 |
| erf_f64_n1048576 | — | 14.115 (0.021) | 1 |
| sin_f64_n1048576 | — | 10.779 (0.031) | 1 |
| cos_f64_n1048576 | — | 10.921 (0.047) | 1 |
| tanh_f64_n1048576 | — | 9.507 (0.027) | 1 |
| sqrt_f64_n1048576 | — | 9.238 (0.026) | 1 |
| rsqrt_f64_n1048576 | — | 9.153 (0.041) | 1 |
| compare_f64_n1048576 † | — | 8.728 (0.060) | 1 |
| where_select_f64_n1048576 | — | 13.701 (0.078) | 1 |
| clamp_f64_n1048576 | — | 45.567 (0.319) | 4 |
| reduce_sum_f64_n1048576 † | — | 14.916 (0.022) (superseded) | — |
| reduce_sum_contiguous_axis_f64_n1048576 † | contiguous_axis | 13.258 (0.755) | 2 |
| reduce_sum_strided_axis_f64_n1048576 † | strided_axis | 14.339 (0.022) | 2 |
| reduce_prod_f64_n1048576 † | — | 14.833 (0.010) (superseded) | — |
| reduce_prod_contiguous_axis_f64_n1048576 † | contiguous_axis | 13.403 (0.013) | 2 |
| reduce_prod_strided_axis_f64_n1048576 † | strided_axis | 14.271 (0.279) | 2 |
| reduce_max_f64_n1048576 † | — | 15.780 (0.023) (superseded) | — |
| reduce_max_contiguous_axis_f64_n1048576 † | contiguous_axis | 13.682 (0.020) | 2 |
| reduce_max_strided_axis_f64_n1048576 † | strided_axis | 15.198 (0.023) | 2 |
| reduce_min_f64_n1048576 † | — | 15.809 (0.017) (superseded) | — |
| reduce_min_contiguous_axis_f64_n1048576 † | contiguous_axis | 13.659 (0.010) | 2 |
| reduce_min_strided_axis_f64_n1048576 † | strided_axis | 15.127 (0.010) | 2 |
| reduce_sum_squares_f64_n1048576 | — | 14.897 (0.014) (superseded) | — |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | contiguous_axis | 12.549 (0.143) | 2 |
| reduce_sum_squares_strided_axis_f64_n1048576 | strided_axis | 14.292 (0.012) | 2 |
| reduce_mean_f64_n1048576 † | — | 20.689 (0.017) (superseded) | — |
| reduce_mean_contiguous_axis_f64_n1048576 † | contiguous_axis | 19.737 (0.096) | 3 |
| reduce_mean_strided_axis_f64_n1048576 † | strided_axis | 22.130 (0.489) | 3 |
| scale_real_f64_n1048576 | — | 13.382 (0.058) | 1 |
| scale_complex_c64_n1048576 | — | 27.048 (0.236) | 1 |

## Sampling

| Case | Backend | Ops/sample | Samples | Median batch ms | Bytes/op | Copy ratio | Verification error/tolerance |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| abs_f64_n1048576 | jax-cuda | 32 | 15 | 1.887 | 16777216 | 0.201 | 0 |
| abs_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.253 | 16777216 | 1.497 | 0 |
| abs_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.282 | 16777216 | 1.345 | 0 |
| abs_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.285 | 16777216 | 1.329 | 0 |
| add_f64_n1048576 | jax-cuda | 16 | 15 | 1.078 | 25165824 | 0.264 | 0 |
| add_f64_n1048576 | pytorch-cuda | 4 | 15 | 0.056 | 25165824 | 1.267 | 0 |
| add_f64_n1048576 | tenferro-cuda-direct | 8 | 15 | 0.109 | 25165824 | 1.301 | 0 |
| add_f64_n1048576 | tenferro-cuda-eager | 2 | 15 | 0.035 | 25165824 | 1.028 | 0 |
| clamp_f64_n1048576 | jax-cuda | 32 | 15 | 1.801 | 16777232 | 0.211 | 0 |
| clamp_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.328 | 16777232 | 1.156 | 0 |
| clamp_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.985 | 16777232 | 0.385 | 0 |
| clamp_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 1.458 | 16777232 | 0.260 | 0 |
| compare_f64_n1048576 | jax-cuda | 32 | 15 | 1.747 | 17825792 | 0.231 | 0 |
| compare_f64_n1048576 | pytorch-cuda | 4 | 15 | 0.036 | 17825792 | 1.400 | 0 |
| compare_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 0.487 | 17825792 | 1.655 | 0 |
| compare_f64_n1048576 | tenferro-cuda-eager | 8 | 15 | 0.070 | 17825792 | 1.443 | 0 |
| conj_c64_n1048576 | jax-cuda | 16 | 15 | 0.831 | 33554432 | 0.457 | 0 |
| conj_c64_n1048576 | pytorch-cuda | 16 | 15 | 0.401 | 33554432 | 0.945 | 0 |
| conj_c64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.401 | 33554432 | 0.946 | 0 |
| conj_c64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.402 | 33554432 | 0.943 | 0 |
| cos_f64_n1048576 | jax-cuda | 32 | 15 | 1.817 | 16777216 | 0.209 | 5.905e-08 |
| cos_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.365 | 16777216 | 1.040 | 5.905e-08 |
| cos_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.348 | 16777216 | 1.090 | 5.905e-08 |
| cos_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.349 | 16777216 | 1.085 | 5.905e-08 |
| div_f64_n1048576 | jax-cuda | 32 | 15 | 1.761 | 25165824 | 0.323 | 0 |
| div_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.429 | 25165824 | 1.327 | 0 |
| div_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.415 | 25165824 | 1.372 | 0 |
| div_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.416 | 25165824 | 1.367 | 0 |
| erf_f64_n1048576 | jax-cuda | 32 | 15 | 2.370 | 16777216 | 0.160 | 8.536e-08 |
| erf_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.459 | 16777216 | 0.827 | 8.536e-08 |
| erf_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.450 | 16777216 | 0.842 | 8.536e-08 |
| erf_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.452 | 16777216 | 0.840 | 8.536e-08 |
| exp_f64_n1048576 | jax-cuda | 32 | 15 | 1.763 | 16777216 | 0.215 | 1.095e-07 |
| exp_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.263 | 16777216 | 1.440 | 1.095e-07 |
| exp_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.301 | 16777216 | 1.258 | 1.095e-07 |
| exp_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.303 | 16777216 | 1.253 | 1.095e-07 |
| expm1_f64_n1048576 | jax-cuda | 32 | 15 | 1.801 | 16777216 | 0.211 | 7.39e-08 |
| expm1_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.311 | 16777216 | 1.221 | 7.39e-08 |
| expm1_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.330 | 16777216 | 1.150 | 7.39e-08 |
| expm1_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.332 | 16777216 | 1.143 | 7.39e-08 |
| log1p_f64_n1048576 | jax-cuda | 32 | 15 | 1.603 | 16777216 | 0.237 | 1.11e-07 |
| log1p_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.417 | 16777216 | 0.910 | 1.11e-07 |
| log1p_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.387 | 16777216 | 0.979 | 1.11e-07 |
| log1p_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.390 | 16777216 | 0.971 | 1.11e-07 |
| log_f64_n1048576 | jax-cuda | 32 | 15 | 1.800 | 16777216 | 0.211 | 4.308e-08 |
| log_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.403 | 16777216 | 0.941 | 4.308e-08 |
| log_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.389 | 16777216 | 0.976 | 4.308e-08 |
| log_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.390 | 16777216 | 0.972 | 4.308e-08 |
| maximum_f64_n1048576 | jax-cuda | 32 | 15 | 2.143 | 25165824 | 0.265 | 0 |
| maximum_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.397 | 25165824 | 1.432 | 0 |
| maximum_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.392 | 25165824 | 1.450 | 0 |
| maximum_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.394 | 25165824 | 1.442 | 0 |
| minimum_f64_n1048576 | jax-cuda | 32 | 15 | 1.887 | 25165824 | 0.301 | 0 |
| minimum_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.403 | 25165824 | 1.413 | 0 |
| minimum_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.392 | 25165824 | 1.451 | 0 |
| minimum_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.394 | 25165824 | 1.445 | 0 |
| mul_f64_n1048576 | jax-cuda | 32 | 15 | 1.966 | 25165824 | 0.289 | 0 |
| mul_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.404 | 25165824 | 1.410 | 0 |
| mul_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.418 | 25165824 | 1.361 | 0 |
| mul_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.417 | 25165824 | 1.363 | 0 |
| neg_f64_n1048576 | jax-cuda | 32 | 15 | 2.068 | 16777216 | 0.183 | 0 |
| neg_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.252 | 16777216 | 1.506 | 0 |
| neg_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.280 | 16777216 | 1.353 | 0 |
| neg_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.282 | 16777216 | 1.345 | 0 |
| pow_f64_n1048576 | jax-cuda | 32 | 15 | 2.036 | 25165824 | 0.279 | 1.48e-07 |
| pow_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.940 | 25165824 | 0.605 | 1.48e-07 |
| pow_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.825 | 25165824 | 0.690 | 1.48e-07 |
| pow_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.824 | 25165824 | 0.690 | 1.48e-07 |
| reduce_max_contiguous_axis_f64_n1048576 | jax-cuda | 16 | 15 | 2.008 | 8396800 | 0.047 | 0 |
| reduce_max_contiguous_axis_f64_n1048576 | pytorch-cuda | 512 | 15 | 3.709 | 8396800 | 0.819 | 0 |
| reduce_max_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.491 | 8396800 | 0.435 | 0 |
| reduce_max_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.503 | 8396800 | 0.434 | 0 |
| reduce_max_strided_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.038 | 8396800 | 0.093 | 0 |
| reduce_max_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.381 | 8396800 | 0.449 | 0 |
| reduce_max_strided_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.858 | 8396800 | 0.394 | 0 |
| reduce_max_strided_axis_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 1.945 | 8396800 | 0.390 | 0 |
| reduce_mean_contiguous_axis_f64_n1048576 | jax-cuda | 32 | 15 | 1.850 | 8396800 | 0.103 | 6.5e-09 |
| reduce_mean_contiguous_axis_f64_n1048576 | pytorch-cuda | 512 | 15 | 3.618 | 8396800 | 0.839 | 3.9e-09 |
| reduce_mean_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 2.513 | 8396800 | 0.302 | 4.759e-09 |
| reduce_mean_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 2.526 | 8396800 | 0.301 | 4.759e-09 |
| reduce_mean_strided_axis_f64_n1048576 | jax-cuda | 64 | 15 | 3.447 | 8396800 | 0.110 | 5.847e-09 |
| reduce_mean_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.325 | 8396800 | 0.457 | 8.878e-09 |
| reduce_mean_strided_axis_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 2.502 | 8396800 | 0.303 | 7.425e-09 |
| reduce_mean_strided_axis_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 2.833 | 8396800 | 0.268 | 7.425e-09 |
| reduce_min_contiguous_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.476 | 8396800 | 0.077 | 0 |
| reduce_min_contiguous_axis_f64_n1048576 | pytorch-cuda | 512 | 15 | 3.712 | 8396800 | 0.818 | 0 |
| reduce_min_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.488 | 8396800 | 0.435 | 0 |
| reduce_min_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.497 | 8396800 | 0.434 | 0 |
| reduce_min_strided_axis_f64_n1048576 | jax-cuda | 64 | 15 | 3.232 | 8396800 | 0.117 | 0 |
| reduce_min_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.379 | 8396800 | 0.449 | 0 |
| reduce_min_strided_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.859 | 8396800 | 0.394 | 0 |
| reduce_min_strided_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.873 | 8396800 | 0.392 | 0 |
| reduce_prod_contiguous_axis_f64_n1048576 | jax-cuda | 32 | 15 | 3.591 | 8396800 | 0.053 | 4.436e-06 |
| reduce_prod_contiguous_axis_f64_n1048576 | pytorch-cuda | 512 | 15 | 3.682 | 8396800 | 0.825 | 4.216e-06 |
| reduce_prod_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.422 | 8396800 | 0.444 | 3.55e-06 |
| reduce_prod_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.431 | 8396800 | 0.443 | 3.55e-06 |
| reduce_prod_strided_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.674 | 8396800 | 0.071 | 4.219e-06 |
| reduce_prod_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.341 | 8396800 | 0.455 | 4.721e-06 |
| reduce_prod_strided_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.638 | 8396800 | 0.417 | 4.326e-06 |
| reduce_prod_strided_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.653 | 8396800 | 0.416 | 4.326e-06 |
| reduce_sum_contiguous_axis_f64_n1048576 | jax-cuda | 32 | 15 | 3.680 | 8396800 | 0.052 | 4.449e-06 |
| reduce_sum_contiguous_axis_f64_n1048576 | pytorch-cuda | 512 | 15 | 3.645 | 8396800 | 0.833 | 2.961e-06 |
| reduce_sum_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.394 | 8396800 | 0.447 | 3.92e-06 |
| reduce_sum_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.394 | 8396800 | 0.447 | 3.92e-06 |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | jax-cuda | — | — | — | 8396800 | unavailable | No equivalent single axis-wise sum-of-squares API; multiplying then reducing is not used as a synthetic reference arm. |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | pytorch-cuda | — | — | — | 8396800 | unavailable | No equivalent single axis-wise sum-of-squares API; multiplying then reducing is not used as a synthetic reference arm. |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.205 | 8396800 | 0.474 | 3.293e-07 |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.213 | 8396800 | 0.473 | 3.293e-07 |
| reduce_sum_squares_strided_axis_f64_n1048576 | jax-cuda | — | — | — | 8396800 | unavailable | No equivalent single axis-wise sum-of-squares API; multiplying then reducing is not used as a synthetic reference arm. |
| reduce_sum_squares_strided_axis_f64_n1048576 | pytorch-cuda | — | — | — | 8396800 | unavailable | No equivalent single axis-wise sum-of-squares API; multiplying then reducing is not used as a synthetic reference arm. |
| reduce_sum_squares_strided_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.646 | 8396800 | 0.416 | 3.123e-06 |
| reduce_sum_squares_strided_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.659 | 8396800 | 0.415 | 3.123e-06 |
| reduce_sum_strided_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.659 | 8396800 | 0.071 | 4.807e-06 |
| reduce_sum_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.344 | 8396800 | 0.454 | 7.036e-06 |
| reduce_sum_strided_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.653 | 8396800 | 0.416 | 6.393e-06 |
| reduce_sum_strided_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.671 | 8396800 | 0.414 | 6.393e-06 |
| rem_f64_n1048576 | jax-cuda | 32 | 15 | 1.742 | 25165824 | 0.326 | 0 |
| rem_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.396 | 25165824 | 1.437 | 0 |
| rem_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.395 | 25165824 | 1.442 | 0 |
| rem_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.396 | 25165824 | 1.435 | 0 |
| rsqrt_f64_n1048576 | jax-cuda | 32 | 15 | 2.384 | 16777216 | 0.159 | 6.504e-08 |
| rsqrt_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.254 | 16777216 | 1.495 | 6.504e-08 |
| rsqrt_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.291 | 16777216 | 1.304 | 6.504e-08 |
| rsqrt_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.293 | 16777216 | 1.295 | 6.504e-08 |
| scale_complex_c64_n1048576 | jax-cuda | 16 | 15 | 0.909 | 33554448 | 0.417 | 4.129e-08 |
| scale_complex_c64_n1048576 | pytorch-cuda | 16 | 15 | 0.410 | 33554448 | 0.924 | 0 |
| scale_complex_c64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.430 | 33554448 | 0.881 | 4.129e-08 |
| scale_complex_c64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.433 | 33554448 | 0.876 | 4.129e-08 |
| scale_real_f64_n1048576 | jax-cuda | 32 | 15 | 1.789 | 16777224 | 0.212 | 0 |
| scale_real_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.302 | 16777224 | 1.257 | 0 |
| scale_real_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.425 | 16777224 | 0.892 | 0 |
| scale_real_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.428 | 16777224 | 0.886 | 0 |
| sign_f64_n1048576 | jax-cuda | 32 | 15 | 1.810 | 16777216 | 0.210 | 0 |
| sign_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.254 | 16777216 | 1.494 | 0 |
| sign_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.286 | 16777216 | 1.326 | 0 |
| sign_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.289 | 16777216 | 1.311 | 0 |
| sin_f64_n1048576 | jax-cuda | 32 | 15 | 1.701 | 16777216 | 0.223 | 4.153e-08 |
| sin_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.364 | 16777216 | 1.042 | 4.153e-08 |
| sin_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.345 | 16777216 | 1.100 | 4.153e-08 |
| sin_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.345 | 16777216 | 1.099 | 4.153e-08 |
| sqrt_f64_n1048576 | jax-cuda | 32 | 15 | 1.641 | 16777216 | 0.231 | 0 |
| sqrt_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.255 | 16777216 | 1.487 | 0 |
| sqrt_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.295 | 16777216 | 1.285 | 0 |
| sqrt_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.296 | 16777216 | 1.283 | 0 |
| sub_f64_n1048576 | jax-cuda | 32 | 15 | 2.100 | 25165824 | 0.271 | 0 |
| sub_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.393 | 25165824 | 1.448 | 0 |
| sub_f64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.213 | 25165824 | 1.334 | 0 |
| sub_f64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.214 | 25165824 | 1.331 | 0 |
| tanh_f64_n1048576 | jax-cuda | 32 | 15 | 1.671 | 16777216 | 0.227 | 4.437e-08 |
| tanh_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.260 | 16777216 | 1.461 | 4.437e-08 |
| tanh_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.302 | 16777216 | 1.257 | 4.437e-08 |
| tanh_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.304 | 16777216 | 1.247 | 4.437e-08 |
| where_select_f64_n1048576 | jax-cuda | 32 | 15 | 2.029 | 26214400 | 0.292 | 0 |
| where_select_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.453 | 26214400 | 1.307 | 0 |
| where_select_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.428 | 26214400 | 1.384 | 0 |
| where_select_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.438 | 26214400 | 1.352 | 0 |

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
suite_file: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/data/results/nvidia-gpu/gpu/routine_selection/20261227_013009/gpu_isolated_ops.yaml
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
  - 0.094391
  - 0.090631
  - 0.096331
  - 0.093781
  - 0.093461
  - 0.09661
  - 0.094811
  - 0.093401
  - 0.095651
  - 0.095501
  - 0.094111
  - 0.094231
  - 0.09792
  - 0.10167
  - 0.097201
  median_ms: 0.094811
  bytes_per_second: 1415634557171.6362
  torch_version: 2.11.0+cu128
  cuda_version: '12.8'
  timestamp: '2026-12-27T01:43:08.345843+00:00'
gpu_assignment:
  role: benchmark
  physical_device_index: 0
  device_uuid: GPU-ffe68940-7635-62ad-804a-c6d9eb6979b9
  cuda_visible_devices: GPU-ffe68940-7635-62ad-804a-c6d9eb6979b9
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
    data/results/nvidia-gpu/gpu/isolated_ops/20261227_013009/fixtures/manifest.json: eb59c5ecac3a5e0aa330c15d684ff9227f43c48c88f4626844be7f1f32d9f74f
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
        finished_at: '2026-12-27T01:43:33Z'
      pytorch-cuda:
        arm: pytorch-cuda
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-27T01:43:24Z'
      tenferro-cuda-direct:
        arm: tenferro-cuda-direct
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-27T01:43:14Z'
      tenferro-cuda-eager:
        arm: tenferro-cuda-eager
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-27T01:43:18Z'
  compile:
    case_wall_seconds: 16.961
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
| add_f64_n1048576 | tenferro-cuda-direct | add_f64_n1048576 untimed 159.3 ms is 9710% of the 1.6 ms timed region (budget 20%) |
| sub_f64_n1048576 | tenferro-cuda-direct | sub_f64_n1048576 untimed 91.3 ms is 2878% of the 3.2 ms timed region (budget 20%) |
| mul_f64_n1048576 | tenferro-cuda-direct | mul_f64_n1048576 untimed 98.3 ms is 1569% of the 6.3 ms timed region (budget 20%) |
| div_f64_n1048576 | tenferro-cuda-direct | div_f64_n1048576 untimed 92.4 ms is 1409% of the 6.6 ms timed region (budget 20%) |
| rem_f64_n1048576 | tenferro-cuda-direct | rem_f64_n1048576 untimed 103.2 ms is 1742% of the 5.9 ms timed region (budget 20%) |
| pow_f64_n1048576 | tenferro-cuda-direct | pow_f64_n1048576 untimed 88.3 ms is 713% of the 12.4 ms timed region (budget 20%) |
| maximum_f64_n1048576 | tenferro-cuda-direct | maximum_f64_n1048576 untimed 108.6 ms is 1845% of the 5.9 ms timed region (budget 20%) |
| minimum_f64_n1048576 | tenferro-cuda-direct | minimum_f64_n1048576 untimed 95.3 ms is 1616% of the 5.9 ms timed region (budget 20%) |
| neg_f64_n1048576 | tenferro-cuda-direct | neg_f64_n1048576 untimed 86.4 ms is 1816% of the 4.8 ms timed region (budget 20%) |
| abs_f64_n1048576 | tenferro-cuda-direct | abs_f64_n1048576 untimed 75.2 ms is 1778% of the 4.2 ms timed region (budget 20%) |
| sign_f64_n1048576 | tenferro-cuda-direct | sign_f64_n1048576 untimed 76.1 ms is 1716% of the 4.4 ms timed region (budget 20%) |
| conj_c64_n1048576 | tenferro-cuda-direct | conj_c64_n1048576 untimed 113.1 ms is 1777% of the 6.4 ms timed region (budget 20%) |
| exp_f64_n1048576 | tenferro-cuda-direct | exp_f64_n1048576 untimed 89.0 ms is 1967% of the 4.5 ms timed region (budget 20%) |
| expm1_f64_n1048576 | tenferro-cuda-direct | expm1_f64_n1048576 untimed 78.3 ms is 1584% of the 4.9 ms timed region (budget 20%) |
| log_f64_n1048576 | tenferro-cuda-direct | log_f64_n1048576 untimed 77.2 ms is 1325% of the 5.8 ms timed region (budget 20%) |
| log1p_f64_n1048576 | tenferro-cuda-direct | log1p_f64_n1048576 untimed 86.6 ms is 1491% of the 5.8 ms timed region (budget 20%) |
| erf_f64_n1048576 | tenferro-cuda-direct | erf_f64_n1048576 untimed 95.3 ms is 1410% of the 6.8 ms timed region (budget 20%) |
| sin_f64_n1048576 | tenferro-cuda-direct | sin_f64_n1048576 untimed 78.0 ms is 1510% of the 5.2 ms timed region (budget 20%) |
| cos_f64_n1048576 | tenferro-cuda-direct | cos_f64_n1048576 untimed 72.6 ms is 1390% of the 5.2 ms timed region (budget 20%) |
| tanh_f64_n1048576 | tenferro-cuda-direct | tanh_f64_n1048576 untimed 81.2 ms is 1791% of the 4.5 ms timed region (budget 20%) |
| sqrt_f64_n1048576 | tenferro-cuda-direct | sqrt_f64_n1048576 untimed 88.2 ms is 1976% of the 4.5 ms timed region (budget 20%) |
| rsqrt_f64_n1048576 | tenferro-cuda-direct | rsqrt_f64_n1048576 untimed 90.6 ms is 2080% of the 4.4 ms timed region (budget 20%) |
| compare_f64_n1048576 | tenferro-cuda-direct | compare_f64_n1048576 untimed 56.1 ms is 763% of the 7.4 ms timed region (budget 20%) |
| where_select_f64_n1048576 | tenferro-cuda-direct | where_select_f64_n1048576 untimed 89.5 ms is 1242% of the 7.2 ms timed region (budget 20%) |
| clamp_f64_n1048576 | tenferro-cuda-direct | clamp_f64_n1048576 untimed 100.3 ms is 679% of the 14.8 ms timed region (budget 20%) |
| reduce_sum_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_sum_contiguous_axis_f64_n1048576 untimed 20.4 ms is 40% of the 51.1 ms timed region (budget 20%) |
| reduce_sum_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_sum_strided_axis_f64_n1048576 untimed 21.3 ms is 39% of the 55.0 ms timed region (budget 20%) |
| reduce_prod_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_prod_contiguous_axis_f64_n1048576 untimed 16.6 ms is 32% of the 51.7 ms timed region (budget 20%) |
| reduce_prod_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_prod_strided_axis_f64_n1048576 untimed 17.1 ms is 31% of the 54.6 ms timed region (budget 20%) |
| reduce_max_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_max_contiguous_axis_f64_n1048576 untimed 16.8 ms is 32% of the 52.6 ms timed region (budget 20%) |
| reduce_max_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_max_strided_axis_f64_n1048576 untimed 17.5 ms is 30% of the 57.9 ms timed region (budget 20%) |
| reduce_min_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_min_contiguous_axis_f64_n1048576 untimed 18.8 ms is 36% of the 52.7 ms timed region (budget 20%) |
| reduce_min_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_min_strided_axis_f64_n1048576 untimed 19.7 ms is 34% of the 57.9 ms timed region (budget 20%) |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_sum_squares_contiguous_axis_f64_n1048576 untimed 20.0 ms is 42% of the 48.1 ms timed region (budget 20%) |
| reduce_sum_squares_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_sum_squares_strided_axis_f64_n1048576 untimed 17.1 ms is 31% of the 55.1 ms timed region (budget 20%) |
| reduce_mean_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_mean_contiguous_axis_f64_n1048576 untimed 14.2 ms is 38% of the 37.8 ms timed region (budget 20%) |
| reduce_mean_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_mean_strided_axis_f64_n1048576 untimed 13.8 ms is 37% of the 37.6 ms timed region (budget 20%) |
| scale_real_f64_n1048576 | tenferro-cuda-direct | scale_real_f64_n1048576 untimed 79.7 ms is 1247% of the 6.4 ms timed region (budget 20%) |
| scale_complex_c64_n1048576 | tenferro-cuda-direct | scale_complex_c64_n1048576 untimed 123.0 ms is 1904% of the 6.5 ms timed region (budget 20%) |
| add_f64_n1048576 | tenferro-cuda-eager | add_f64_n1048576 untimed 153.0 ms is 29253% of the 0.5 ms timed region (budget 20%) |
| sub_f64_n1048576 | tenferro-cuda-eager | sub_f64_n1048576 untimed 85.5 ms is 2679% of the 3.2 ms timed region (budget 20%) |
| mul_f64_n1048576 | tenferro-cuda-eager | mul_f64_n1048576 untimed 75.9 ms is 1210% of the 6.3 ms timed region (budget 20%) |
| div_f64_n1048576 | tenferro-cuda-eager | div_f64_n1048576 untimed 74.9 ms is 1164% of the 6.4 ms timed region (budget 20%) |
| rem_f64_n1048576 | tenferro-cuda-eager | rem_f64_n1048576 untimed 83.6 ms is 1407% of the 5.9 ms timed region (budget 20%) |
| pow_f64_n1048576 | tenferro-cuda-eager | pow_f64_n1048576 untimed 83.2 ms is 672% of the 12.4 ms timed region (budget 20%) |
| maximum_f64_n1048576 | tenferro-cuda-eager | maximum_f64_n1048576 untimed 75.7 ms is 1277% of the 5.9 ms timed region (budget 20%) |
| minimum_f64_n1048576 | tenferro-cuda-eager | minimum_f64_n1048576 untimed 71.8 ms is 1214% of the 5.9 ms timed region (budget 20%) |
| neg_f64_n1048576 | tenferro-cuda-eager | neg_f64_n1048576 untimed 84.9 ms is 1993% of the 4.3 ms timed region (budget 20%) |
| abs_f64_n1048576 | tenferro-cuda-eager | abs_f64_n1048576 untimed 78.1 ms is 1820% of the 4.3 ms timed region (budget 20%) |
| sign_f64_n1048576 | tenferro-cuda-eager | sign_f64_n1048576 untimed 70.5 ms is 1622% of the 4.3 ms timed region (budget 20%) |
| conj_c64_n1048576 | tenferro-cuda-eager | conj_c64_n1048576 untimed 112.6 ms is 1867% of the 6.0 ms timed region (budget 20%) |
| exp_f64_n1048576 | tenferro-cuda-eager | exp_f64_n1048576 untimed 80.5 ms is 1772% of the 4.5 ms timed region (budget 20%) |
| expm1_f64_n1048576 | tenferro-cuda-eager | expm1_f64_n1048576 untimed 79.6 ms is 1596% of the 5.0 ms timed region (budget 20%) |
| log_f64_n1048576 | tenferro-cuda-eager | log_f64_n1048576 untimed 71.6 ms is 1224% of the 5.9 ms timed region (budget 20%) |
| log1p_f64_n1048576 | tenferro-cuda-eager | log1p_f64_n1048576 untimed 88.5 ms is 1498% of the 5.9 ms timed region (budget 20%) |
| erf_f64_n1048576 | tenferro-cuda-eager | erf_f64_n1048576 untimed 91.3 ms is 1346% of the 6.8 ms timed region (budget 20%) |
| sin_f64_n1048576 | tenferro-cuda-eager | sin_f64_n1048576 untimed 72.6 ms is 1402% of the 5.2 ms timed region (budget 20%) |
| cos_f64_n1048576 | tenferro-cuda-eager | cos_f64_n1048576 untimed 70.3 ms is 1339% of the 5.2 ms timed region (budget 20%) |
| tanh_f64_n1048576 | tenferro-cuda-eager | tanh_f64_n1048576 untimed 77.8 ms is 1704% of the 4.6 ms timed region (budget 20%) |
| sqrt_f64_n1048576 | tenferro-cuda-eager | sqrt_f64_n1048576 untimed 70.3 ms is 1585% of the 4.4 ms timed region (budget 20%) |
| rsqrt_f64_n1048576 | tenferro-cuda-eager | rsqrt_f64_n1048576 untimed 84.7 ms is 1923% of the 4.4 ms timed region (budget 20%) |
| compare_f64_n1048576 | tenferro-cuda-eager | compare_f64_n1048576 untimed 53.2 ms is 5029% of the 1.1 ms timed region (budget 20%) |
| where_select_f64_n1048576 | tenferro-cuda-eager | where_select_f64_n1048576 untimed 76.1 ms is 1124% of the 6.8 ms timed region (budget 20%) |
| clamp_f64_n1048576 | tenferro-cuda-eager | clamp_f64_n1048576 untimed 86.6 ms is 396% of the 21.9 ms timed region (budget 20%) |
| reduce_sum_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_sum_contiguous_axis_f64_n1048576 untimed 33.5 ms is 59% of the 56.8 ms timed region (budget 20%) |
| reduce_sum_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_sum_strided_axis_f64_n1048576 untimed 21.6 ms is 39% of the 55.1 ms timed region (budget 20%) |
| reduce_prod_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_prod_contiguous_axis_f64_n1048576 untimed 20.9 ms is 41% of the 51.5 ms timed region (budget 20%) |
| reduce_prod_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_prod_strided_axis_f64_n1048576 untimed 19.7 ms is 35% of the 55.7 ms timed region (budget 20%) |
| reduce_max_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_max_contiguous_axis_f64_n1048576 untimed 18.8 ms is 36% of the 52.5 ms timed region (budget 20%) |
| reduce_max_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_max_strided_axis_f64_n1048576 untimed 15.4 ms is 52% of the 29.4 ms timed region (budget 20%) |
| reduce_min_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_min_contiguous_axis_f64_n1048576 untimed 18.8 ms is 36% of the 52.4 ms timed region (budget 20%) |
| reduce_min_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_min_strided_axis_f64_n1048576 untimed 25.8 ms is 44% of the 58.1 ms timed region (budget 20%) |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_sum_squares_contiguous_axis_f64_n1048576 untimed 18.7 ms is 38% of the 48.7 ms timed region (budget 20%) |
| reduce_sum_squares_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_sum_squares_strided_axis_f64_n1048576 untimed 18.7 ms is 34% of the 54.9 ms timed region (budget 20%) |
| reduce_mean_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_mean_contiguous_axis_f64_n1048576 untimed 20.8 ms is 55% of the 37.9 ms timed region (budget 20%) |
| reduce_mean_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_mean_strided_axis_f64_n1048576 untimed 15.8 ms is 36% of the 43.4 ms timed region (budget 20%) |
| scale_real_f64_n1048576 | tenferro-cuda-eager | scale_real_f64_n1048576 untimed 84.7 ms is 1316% of the 6.4 ms timed region (budget 20%) |
| scale_complex_c64_n1048576 | tenferro-cuda-eager | scale_complex_c64_n1048576 untimed 134.1 ms is 2063% of the 6.5 ms timed region (budget 20%) |
| add_f64_n1048576 | pytorch-cuda | add_f64_n1048576 untimed 203.0 ms is 24132% of the 0.8 ms timed region (budget 20%) |
| sub_f64_n1048576 | pytorch-cuda | sub_f64_n1048576 untimed 71.8 ms is 1194% of the 6.0 ms timed region (budget 20%) |
| mul_f64_n1048576 | pytorch-cuda | mul_f64_n1048576 untimed 72.4 ms is 1196% of the 6.1 ms timed region (budget 20%) |
| div_f64_n1048576 | pytorch-cuda | div_f64_n1048576 untimed 81.1 ms is 1245% of the 6.5 ms timed region (budget 20%) |
| rem_f64_n1048576 | pytorch-cuda | rem_f64_n1048576 untimed 87.2 ms is 1468% of the 5.9 ms timed region (budget 20%) |
| pow_f64_n1048576 | pytorch-cuda | pow_f64_n1048576 untimed 93.4 ms is 656% of the 14.2 ms timed region (budget 20%) |
| maximum_f64_n1048576 | pytorch-cuda | maximum_f64_n1048576 untimed 78.3 ms is 1302% of the 6.0 ms timed region (budget 20%) |
| minimum_f64_n1048576 | pytorch-cuda | minimum_f64_n1048576 untimed 65.0 ms is 1054% of the 6.2 ms timed region (budget 20%) |
| neg_f64_n1048576 | pytorch-cuda | neg_f64_n1048576 untimed 67.0 ms is 1625% of the 4.1 ms timed region (budget 20%) |
| abs_f64_n1048576 | pytorch-cuda | abs_f64_n1048576 untimed 65.5 ms is 1699% of the 3.9 ms timed region (budget 20%) |
| sign_f64_n1048576 | pytorch-cuda | sign_f64_n1048576 untimed 69.6 ms is 1784% of the 3.9 ms timed region (budget 20%) |
| conj_c64_n1048576 | pytorch-cuda | conj_c64_n1048576 untimed 109.4 ms is 1814% of the 6.0 ms timed region (budget 20%) |
| exp_f64_n1048576 | pytorch-cuda | exp_f64_n1048576 untimed 73.0 ms is 1807% of the 4.0 ms timed region (budget 20%) |
| expm1_f64_n1048576 | pytorch-cuda | expm1_f64_n1048576 untimed 69.1 ms is 1480% of the 4.7 ms timed region (budget 20%) |
| log_f64_n1048576 | pytorch-cuda | log_f64_n1048576 untimed 72.6 ms is 1201% of the 6.0 ms timed region (budget 20%) |
| log1p_f64_n1048576 | pytorch-cuda | log1p_f64_n1048576 untimed 67.2 ms is 1074% of the 6.3 ms timed region (budget 20%) |
| erf_f64_n1048576 | pytorch-cuda | erf_f64_n1048576 untimed 71.7 ms is 1043% of the 6.9 ms timed region (budget 20%) |
| sin_f64_n1048576 | pytorch-cuda | sin_f64_n1048576 untimed 68.2 ms is 1216% of the 5.6 ms timed region (budget 20%) |
| cos_f64_n1048576 | pytorch-cuda | cos_f64_n1048576 untimed 72.5 ms is 1323% of the 5.5 ms timed region (budget 20%) |
| tanh_f64_n1048576 | pytorch-cuda | tanh_f64_n1048576 untimed 67.2 ms is 1722% of the 3.9 ms timed region (budget 20%) |
| sqrt_f64_n1048576 | pytorch-cuda | sqrt_f64_n1048576 untimed 59.5 ms is 1495% of the 4.0 ms timed region (budget 20%) |
| rsqrt_f64_n1048576 | pytorch-cuda | rsqrt_f64_n1048576 untimed 63.8 ms is 1675% of the 3.8 ms timed region (budget 20%) |
| compare_f64_n1048576 | pytorch-cuda | compare_f64_n1048576 untimed 55.2 ms is 10185% of the 0.5 ms timed region (budget 20%) |
| where_select_f64_n1048576 | pytorch-cuda | where_select_f64_n1048576 untimed 81.2 ms is 1192% of the 6.8 ms timed region (budget 20%) |
| clamp_f64_n1048576 | pytorch-cuda | clamp_f64_n1048576 untimed 54.1 ms is 1096% of the 4.9 ms timed region (budget 20%) |
| reduce_sum_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_sum_contiguous_axis_f64_n1048576 untimed 29.4 ms is 53% of the 55.3 ms timed region (budget 20%) |
| reduce_sum_strided_axis_f64_n1048576 | pytorch-cuda | reduce_sum_strided_axis_f64_n1048576 untimed 19.2 ms is 38% of the 50.2 ms timed region (budget 20%) |
| reduce_prod_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_prod_contiguous_axis_f64_n1048576 untimed 22.3 ms is 40% of the 55.6 ms timed region (budget 20%) |
| reduce_prod_strided_axis_f64_n1048576 | pytorch-cuda | reduce_prod_strided_axis_f64_n1048576 untimed 760.1 ms is 1504% of the 50.5 ms timed region (budget 20%) |
| reduce_max_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_max_contiguous_axis_f64_n1048576 untimed 21.1 ms is 38% of the 55.7 ms timed region (budget 20%) |
| reduce_max_strided_axis_f64_n1048576 | pytorch-cuda | reduce_max_strided_axis_f64_n1048576 untimed 17.0 ms is 34% of the 50.7 ms timed region (budget 20%) |
| reduce_min_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_min_contiguous_axis_f64_n1048576 untimed 21.0 ms is 38% of the 55.7 ms timed region (budget 20%) |
| reduce_min_strided_axis_f64_n1048576 | pytorch-cuda | reduce_min_strided_axis_f64_n1048576 untimed 19.0 ms is 37% of the 50.7 ms timed region (budget 20%) |
| reduce_mean_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_mean_contiguous_axis_f64_n1048576 untimed 19.7 ms is 36% of the 54.3 ms timed region (budget 20%) |
| reduce_mean_strided_axis_f64_n1048576 | pytorch-cuda | reduce_mean_strided_axis_f64_n1048576 untimed 18.0 ms is 36% of the 49.9 ms timed region (budget 20%) |
| scale_real_f64_n1048576 | pytorch-cuda | scale_real_f64_n1048576 untimed 61.2 ms is 1351% of the 4.5 ms timed region (budget 20%) |
| scale_complex_c64_n1048576 | pytorch-cuda | scale_complex_c64_n1048576 untimed 100.0 ms is 1628% of the 6.1 ms timed region (budget 20%) |
| add_f64_n1048576 | jax-cuda | add_f64_n1048576 untimed 360.4 ms is 2147% of the 16.8 ms timed region (budget 20%) |
| sub_f64_n1048576 | jax-cuda | sub_f64_n1048576 untimed 117.5 ms is 371% of the 31.7 ms timed region (budget 20%) |
| mul_f64_n1048576 | jax-cuda | mul_f64_n1048576 untimed 114.6 ms is 389% of the 29.5 ms timed region (budget 20%) |
| div_f64_n1048576 | jax-cuda | div_f64_n1048576 untimed 91.0 ms is 343% of the 26.5 ms timed region (budget 20%) |
| rem_f64_n1048576 | jax-cuda | rem_f64_n1048576 untimed 140.7 ms is 537% of the 26.2 ms timed region (budget 20%) |
| pow_f64_n1048576 | jax-cuda | pow_f64_n1048576 untimed 115.5 ms is 380% of the 30.4 ms timed region (budget 20%) |
| maximum_f64_n1048576 | jax-cuda | maximum_f64_n1048576 untimed 110.4 ms is 332% of the 33.3 ms timed region (budget 20%) |
| minimum_f64_n1048576 | jax-cuda | minimum_f64_n1048576 untimed 123.6 ms is 440% of the 28.1 ms timed region (budget 20%) |
| neg_f64_n1048576 | jax-cuda | neg_f64_n1048576 untimed 104.9 ms is 342% of the 30.6 ms timed region (budget 20%) |
| abs_f64_n1048576 | jax-cuda | abs_f64_n1048576 untimed 113.2 ms is 398% of the 28.4 ms timed region (budget 20%) |
| sign_f64_n1048576 | jax-cuda | sign_f64_n1048576 untimed 128.4 ms is 471% of the 27.3 ms timed region (budget 20%) |
| conj_c64_n1048576 | jax-cuda | conj_c64_n1048576 untimed 166.6 ms is 1295% of the 12.9 ms timed region (budget 20%) |
| exp_f64_n1048576 | jax-cuda | exp_f64_n1048576 untimed 122.1 ms is 463% of the 26.4 ms timed region (budget 20%) |
| expm1_f64_n1048576 | jax-cuda | expm1_f64_n1048576 untimed 133.5 ms is 492% of the 27.1 ms timed region (budget 20%) |
| log_f64_n1048576 | jax-cuda | log_f64_n1048576 untimed 148.4 ms is 554% of the 26.8 ms timed region (budget 20%) |
| log1p_f64_n1048576 | jax-cuda | log1p_f64_n1048576 untimed 147.7 ms is 616% of the 24.0 ms timed region (budget 20%) |
| erf_f64_n1048576 | jax-cuda | erf_f64_n1048576 untimed 120.4 ms is 323% of the 37.3 ms timed region (budget 20%) |
| sin_f64_n1048576 | jax-cuda | sin_f64_n1048576 untimed 166.2 ms is 637% of the 26.1 ms timed region (budget 20%) |
| cos_f64_n1048576 | jax-cuda | cos_f64_n1048576 untimed 167.7 ms is 618% of the 27.1 ms timed region (budget 20%) |
| tanh_f64_n1048576 | jax-cuda | tanh_f64_n1048576 untimed 121.1 ms is 481% of the 25.1 ms timed region (budget 20%) |
| sqrt_f64_n1048576 | jax-cuda | sqrt_f64_n1048576 untimed 121.6 ms is 491% of the 24.8 ms timed region (budget 20%) |
| rsqrt_f64_n1048576 | jax-cuda | rsqrt_f64_n1048576 untimed 119.2 ms is 330% of the 36.1 ms timed region (budget 20%) |
| compare_f64_n1048576 | jax-cuda | compare_f64_n1048576 untimed 87.8 ms is 325% of the 27.0 ms timed region (budget 20%) |
| where_select_f64_n1048576 | jax-cuda | where_select_f64_n1048576 untimed 124.7 ms is 407% of the 30.7 ms timed region (budget 20%) |
| clamp_f64_n1048576 | jax-cuda | clamp_f64_n1048576 untimed 126.3 ms is 463% of the 27.3 ms timed region (budget 20%) |
| reduce_sum_contiguous_axis_f64_n1048576 | jax-cuda | reduce_sum_contiguous_axis_f64_n1048576 untimed 218.7 ms is 414% of the 52.8 ms timed region (budget 20%) |
| reduce_sum_strided_axis_f64_n1048576 | jax-cuda | reduce_sum_strided_axis_f64_n1048576 untimed 171.5 ms is 473% of the 36.2 ms timed region (budget 20%) |
| reduce_prod_contiguous_axis_f64_n1048576 | jax-cuda | reduce_prod_contiguous_axis_f64_n1048576 untimed 209.2 ms is 411% of the 50.9 ms timed region (budget 20%) |
| reduce_prod_strided_axis_f64_n1048576 | jax-cuda | reduce_prod_strided_axis_f64_n1048576 untimed 171.5 ms is 478% of the 35.9 ms timed region (budget 20%) |
| reduce_max_contiguous_axis_f64_n1048576 | jax-cuda | reduce_max_contiguous_axis_f64_n1048576 untimed 274.8 ms is 908% of the 30.3 ms timed region (budget 20%) |
| reduce_max_strided_axis_f64_n1048576 | jax-cuda | reduce_max_strided_axis_f64_n1048576 untimed 247.7 ms is 677% of the 36.6 ms timed region (budget 20%) |
| reduce_min_contiguous_axis_f64_n1048576 | jax-cuda | reduce_min_contiguous_axis_f64_n1048576 untimed 111.2 ms is 298% of the 37.4 ms timed region (budget 20%) |
| reduce_min_strided_axis_f64_n1048576 | jax-cuda | reduce_min_strided_axis_f64_n1048576 untimed 106.2 ms is 219% of the 48.4 ms timed region (budget 20%) |
| reduce_mean_contiguous_axis_f64_n1048576 | jax-cuda | reduce_mean_contiguous_axis_f64_n1048576 untimed 94.4 ms is 341% of the 27.7 ms timed region (budget 20%) |
| reduce_mean_strided_axis_f64_n1048576 | jax-cuda | reduce_mean_strided_axis_f64_n1048576 untimed 107.9 ms is 207% of the 52.1 ms timed region (budget 20%) |
| scale_real_f64_n1048576 | jax-cuda | scale_real_f64_n1048576 untimed 112.9 ms is 418% of the 27.0 ms timed region (budget 20%) |
| scale_complex_c64_n1048576 | jax-cuda | scale_complex_c64_n1048576 untimed 149.5 ms is 1075% of the 13.9 ms timed region (budget 20%) |
