# gpu/isolated_ops: CUDA public API benchmark

Measured cells: **152**. Unsupported cells: **4**, including **0** numerically verified but timing-excluded cells. Historical cells: **24** (status `superseded`, excluded from the current counts above and listed under Superseded rows). Unsupported and historical cells do not count as measured coverage.

Logical traffic: this run measured a plain device copy of 67108864 bytes at **1419.2 GB/s** on this device. Every record carries the logical bytes the case must move per operation and the ratio of the case's implied rate to that copy rate, in the sampling table below. Logical bytes are the declared array sizes, not device DRAM traffic: a case whose operands stay in cache moves less DRAM than its arrays suggest, so a ratio above 1 is recorded, not rejected.

Raw run: `data/results/nvidia-gpu/gpu/isolated_ops/20261217_205658/`.

Isolated public APIs and explicit unsupported timing contracts. Issue 155.

This run did not compile: no NVRTC module was built in any of its arms. That describes this run only, and does not show that the CUDA artifact cache was warm.

Values are median (IQR) **µs per operation**. Samples time batches of declared operations plus device synchronization; retained output memory is limited to 256 MiB. Batch counts and raw durations are preserved in JSONL.

Cases marked † (**11** of 39) were sampled with a different number of operations per sample on different arms (see Ops/sample in the sampling table). Each value is still per operation, but the arms amortise launch and synchronization over different batch sizes, so a ratio between their columns is approximate and is not presented as a like-for-like comparison.

Setup, input transfers, library/plan initialization, JIT compilation, validation downloads and output destruction are outside timing. Intrinsic output allocation is inside timing; output-reuse rows instead use preallocated destinations across samples. Accumulating destinations are restored from prepared GPU seeds and synchronized before every batch clock, including initialization and calibration. Direct and eager each use one entered session across samples; direct FFT uses cached `FftExecutor`. JAX eager and compiled JIT are separate arms.

All measured output elements are checked against independently generated NumPy/SciPy reference results before and after sampling. Unsupported rows include unavailable APIs and APIs whose internal setup cannot be excluded; these are not performance measurements. Short batches limited by output memory remain identifiable in the sampling table.

Axis-specific cases declare a `layout_class` (`contiguous_axis` or `strided_axis`) in both the case id and the Layout class column (`tenferro-benchmark#626`). Backends are paired by physical memory access pattern in their native layout (column-major `tenferro-*` vs row-major `pytorch-*`/`jax-*`), and both classes are reported as separate rows.

| Case | Layout class | tenferro-cuda-direct | tenferro-cuda-direct launches/op | pytorch-cuda | jax-cuda |
| --- | --- | ---: | ---: | ---: | ---: |
| add_f64_n1048576 | — | 12.884 (0.202) | 1 | 12.132 (0.216) | 40.354 (0.762) |
| sub_f64_n1048576 | — | 13.099 (0.177) | 1 | 12.082 (0.232) | 40.064 (0.521) |
| mul_f64_n1048576 | — | 13.029 (0.293) | 1 | 11.951 (0.276) | 40.247 (1.715) |
| div_f64_n1048576 | — | 13.018 (0.165) | 1 | 13.381 (0.110) | 43.487 (0.383) |
| rem_f64_n1048576 | — | 12.261 (0.029) | 1 | 11.909 (0.226) | 42.672 (0.588) |
| pow_f64_n1048576 | — | 25.590 (0.036) | 1 | 29.127 (0.058) | 53.132 (1.363) |
| maximum_f64_n1048576 | — | 12.186 (0.046) | 1 | 11.994 (0.140) | 49.402 (0.414) |
| minimum_f64_n1048576 | — | 12.189 (0.058) | 1 | 12.117 (0.158) | 50.066 (0.368) |
| neg_f64_n1048576 | — | 8.580 (0.050) | 1 | 7.735 (0.033) | 41.347 (6.029) |
| abs_f64_n1048576 | — | 8.641 (0.039) | 1 | 7.679 (0.039) | 33.967 (0.504) |
| sign_f64_n1048576 | — | 8.824 (0.065) | 1 | 7.686 (0.071) | 33.525 (1.137) |
| conj_c64_n1048576 | — | 25.150 (0.253) | 1 | 25.263 (0.247) | 35.606 (1.287) |
| exp_f64_n1048576 | — | 9.308 (0.044) | 1 | 8.183 (0.043) | 34.502 (0.247) |
| expm1_f64_n1048576 | — | 10.166 (0.051) | 1 | 9.566 (0.052) | 34.682 (0.092) |
| log_f64_n1048576 | — | 11.975 (0.017) | 1 | 12.509 (0.060) | 33.675 (0.570) |
| log1p_f64_n1048576 | — | 11.962 (0.018) | 1 | 12.793 (0.048) | 40.953 (2.426) |
| erf_f64_n1048576 | — | 13.925 (0.021) | 1 | 14.301 (0.059) | 52.650 (0.833) |
| sin_f64_n1048576 | — | 10.647 (0.033) | 1 | 10.903 (0.028) | 34.350 (0.606) |
| cos_f64_n1048576 | — | 10.797 (0.009) | 1 | 10.967 (0.043) | 34.389 (0.215) |
| tanh_f64_n1048576 | — | 9.312 (0.029) | 1 | 8.071 (0.056) | 34.447 (0.275) |
| sqrt_f64_n1048576 | — | 9.072 (0.034) | 1 | 7.788 (0.038) | 33.204 (0.596) |
| rsqrt_f64_n1048576 | — | 8.947 (0.052) | 1 | 7.741 (0.047) | 52.749 (0.515) |
| compare_f64_n1048576 † | — | 7.461 (0.017) | 1 | 6.804 (0.017) | 35.434 (0.160) |
| where_select_f64_n1048576 | — | 13.488 (0.059) | 1 | 13.519 (0.180) | 39.508 (0.594) |
| clamp_f64_n1048576 | — | 30.465 (0.187) | 3 | 10.249 (0.039) | 37.487 (0.531) |
| reduce_sum_f64_n1048576 † | — | 14.705 (0.010) (superseded) | — | 7.092 (0.003) (superseded) | 75.960 (1.141) (superseded) |
| reduce_sum_contiguous_axis_f64_n1048576 † | contiguous_axis | 13.071 (0.013) | 2 | 6.944 (0.006) | 38.181 (0.210) |
| reduce_sum_strided_axis_f64_n1048576 † | strided_axis | 14.021 (0.015) | 2 | 12.691 (0.003) | 36.988 (0.204) |
| reduce_prod_f64_n1048576 † | — | 14.675 (0.021) (superseded) | — | 7.173 (0.015) (superseded) | 43.792 (0.837) (superseded) |
| reduce_prod_contiguous_axis_f64_n1048576 † | contiguous_axis | 13.221 (0.015) | 2 | 6.961 (0.006) | 45.588 (4.846) |
| reduce_prod_strided_axis_f64_n1048576 † | strided_axis | 13.904 (0.015) | 2 | 12.799 (0.012) | 45.546 (0.574) |
| reduce_max_f64_n1048576 † | — | 15.630 (0.017) (superseded) | — | 7.301 (0.010) (superseded) | 72.734 (2.290) (superseded) |
| reduce_max_contiguous_axis_f64_n1048576 † | contiguous_axis | 13.447 (0.009) | 2 | 7.042 (0.006) | 44.869 (0.510) |
| reduce_max_strided_axis_f64_n1048576 † | strided_axis | 14.900 (0.006) | 2 | 12.842 (0.012) | 37.035 (0.213) |
| reduce_min_f64_n1048576 † | — | 15.681 (0.019) (superseded) | — | 7.218 (0.015) (superseded) | 76.168 (4.853) (superseded) |
| reduce_min_contiguous_axis_f64_n1048576 † | contiguous_axis | 13.456 (0.016) | 2 | 7.044 (0.005) | 37.751 (0.291) |
| reduce_min_strided_axis_f64_n1048576 † | strided_axis | 14.903 (0.008) | 2 | 12.836 (0.010) | 36.736 (0.344) |
| reduce_sum_squares_f64_n1048576 | — | 14.691 (0.006) (superseded) | — | unsupported (superseded) | unsupported (superseded) |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | contiguous_axis | 12.302 (0.010) | 2 | unsupported | unsupported |
| reduce_sum_squares_strided_axis_f64_n1048576 | strided_axis | 13.970 (0.008) | 2 | unsupported | unsupported |
| reduce_mean_f64_n1048576 † | — | 20.595 (0.011) (superseded) | — | 7.080 (0.019) (superseded) | 76.979 (14.570) (superseded) |
| reduce_mean_contiguous_axis_f64_n1048576 † | contiguous_axis | 19.677 (0.020) | 3 | 6.886 (0.003) | 40.042 (0.158) |
| reduce_mean_strided_axis_f64_n1048576 † | strided_axis | 19.112 (0.020) | 3 | 12.751 (0.016) | 41.206 (0.400) |
| scale_real_f64_n1048576 | — | 13.029 (0.060) | 1 | 9.356 (0.037) | 42.331 (7.759) |
| scale_complex_c64_n1048576 | — | 26.925 (0.223) | 1 | 25.695 (0.244) | 43.206 (0.936) |

## API-inclusive eager results

These values include eager dispatch through the `EagerTensor` API and any AD bookkeeping or output wrapping performed by the call.

| Case | Layout class | tenferro-cuda-eager | tenferro-cuda-eager launches/op |
| --- | --- | ---: | ---: |
| add_f64_n1048576 | — | 13.034 (0.170) | 1 |
| sub_f64_n1048576 | — | 13.074 (0.073) | 1 |
| mul_f64_n1048576 | — | 13.119 (0.201) | 1 |
| div_f64_n1048576 | — | 13.037 (0.161) | 1 |
| rem_f64_n1048576 | — | 12.336 (0.042) | 1 |
| pow_f64_n1048576 | — | 25.643 (0.029) | 1 |
| maximum_f64_n1048576 | — | 12.213 (0.059) | 1 |
| minimum_f64_n1048576 | — | 12.244 (0.053) | 1 |
| neg_f64_n1048576 | — | 8.696 (0.048) | 1 |
| abs_f64_n1048576 | — | 8.764 (0.044) | 1 |
| sign_f64_n1048576 | — | 8.928 (0.042) | 1 |
| conj_c64_n1048576 | — | 25.211 (0.218) | 1 |
| exp_f64_n1048576 | — | 9.417 (0.047) | 1 |
| expm1_f64_n1048576 | — | 10.281 (0.040) | 1 |
| log_f64_n1048576 | — | 12.073 (0.030) | 1 |
| log1p_f64_n1048576 | — | 12.052 (0.024) | 1 |
| erf_f64_n1048576 | — | 14.050 (0.030) | 1 |
| sin_f64_n1048576 | — | 10.718 (0.045) | 1 |
| cos_f64_n1048576 | — | 10.854 (0.026) | 1 |
| tanh_f64_n1048576 | — | 9.466 (0.037) | 1 |
| sqrt_f64_n1048576 | — | 9.198 (0.027) | 1 |
| rsqrt_f64_n1048576 | — | 9.117 (0.043) | 1 |
| compare_f64_n1048576 † | — | 7.519 (0.014) | 1 |
| where_select_f64_n1048576 | — | 13.590 (0.051) | 1 |
| clamp_f64_n1048576 | — | 44.908 (0.236) | 4 |
| reduce_sum_f64_n1048576 † | — | 14.916 (0.022) (superseded) | — |
| reduce_sum_contiguous_axis_f64_n1048576 † | contiguous_axis | 13.132 (0.020) | 2 |
| reduce_sum_strided_axis_f64_n1048576 † | strided_axis | 14.116 (0.009) | 2 |
| reduce_prod_f64_n1048576 † | — | 14.833 (0.010) (superseded) | — |
| reduce_prod_contiguous_axis_f64_n1048576 † | contiguous_axis | 13.454 (0.011) | 2 |
| reduce_prod_strided_axis_f64_n1048576 † | strided_axis | 14.081 (0.010) | 2 |
| reduce_max_f64_n1048576 † | — | 15.780 (0.023) (superseded) | — |
| reduce_max_contiguous_axis_f64_n1048576 † | contiguous_axis | 13.680 (0.018) | 2 |
| reduce_max_strided_axis_f64_n1048576 † | strided_axis | 14.930 (0.006) | 2 |
| reduce_min_f64_n1048576 † | — | 15.809 (0.017) (superseded) | — |
| reduce_min_contiguous_axis_f64_n1048576 † | contiguous_axis | 13.677 (0.020) | 2 |
| reduce_min_strided_axis_f64_n1048576 † | strided_axis | 14.929 (0.008) | 2 |
| reduce_sum_squares_f64_n1048576 | — | 14.897 (0.014) (superseded) | — |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | contiguous_axis | 12.599 (0.013) | 2 |
| reduce_sum_squares_strided_axis_f64_n1048576 | strided_axis | 14.179 (0.015) | 2 |
| reduce_mean_f64_n1048576 † | — | 20.689 (0.017) (superseded) | — |
| reduce_mean_contiguous_axis_f64_n1048576 † | contiguous_axis | 20.030 (0.032) | 3 |
| reduce_mean_strided_axis_f64_n1048576 † | strided_axis | 19.988 (0.074) | 3 |
| scale_real_f64_n1048576 | — | 13.114 (0.041) | 1 |
| scale_complex_c64_n1048576 | — | 26.932 (0.264) | 1 |

## Sampling

| Case | Backend | Ops/sample | Samples | Median batch ms | Bytes/op | Copy ratio | Verification error/tolerance |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| abs_f64_n1048576 | jax-cuda | 32 | 15 | 1.087 | 16777216 | 0.348 | 0 |
| abs_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.246 | 16777216 | 1.540 | 0 |
| abs_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.277 | 16777216 | 1.368 | 0 |
| abs_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.280 | 16777216 | 1.349 | 0 |
| add_f64_n1048576 | jax-cuda | 32 | 15 | 1.291 | 25165824 | 0.439 | 0 |
| add_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.388 | 25165824 | 1.462 | 0 |
| add_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.412 | 25165824 | 1.376 | 0 |
| add_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.417 | 25165824 | 1.360 | 0 |
| clamp_f64_n1048576 | jax-cuda | 32 | 15 | 1.200 | 16777232 | 0.315 | 0 |
| clamp_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.328 | 16777232 | 1.153 | 0 |
| clamp_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.975 | 16777232 | 0.388 | 0 |
| clamp_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 1.437 | 16777232 | 0.263 | 0 |
| compare_f64_n1048576 | jax-cuda | 64 | 15 | 2.268 | 17825792 | 0.354 | 0 |
| compare_f64_n1048576 | pytorch-cuda | 128 | 15 | 0.871 | 17825792 | 1.846 | 0 |
| compare_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 0.955 | 17825792 | 1.684 | 0 |
| compare_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 0.962 | 17825792 | 1.671 | 0 |
| conj_c64_n1048576 | jax-cuda | 16 | 15 | 0.570 | 33554432 | 0.664 | 0 |
| conj_c64_n1048576 | pytorch-cuda | 16 | 15 | 0.404 | 33554432 | 0.936 | 0 |
| conj_c64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.402 | 33554432 | 0.940 | 0 |
| conj_c64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.403 | 33554432 | 0.938 | 0 |
| cos_f64_n1048576 | jax-cuda | 32 | 15 | 1.100 | 16777216 | 0.344 | 5.905e-08 |
| cos_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.351 | 16777216 | 1.078 | 5.905e-08 |
| cos_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.345 | 16777216 | 1.095 | 5.905e-08 |
| cos_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.347 | 16777216 | 1.089 | 5.905e-08 |
| div_f64_n1048576 | jax-cuda | 32 | 15 | 1.392 | 25165824 | 0.408 | 0 |
| div_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.428 | 25165824 | 1.325 | 0 |
| div_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.417 | 25165824 | 1.362 | 0 |
| div_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.417 | 25165824 | 1.360 | 0 |
| erf_f64_n1048576 | jax-cuda | 32 | 15 | 1.685 | 16777216 | 0.225 | 8.536e-08 |
| erf_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.458 | 16777216 | 0.827 | 8.536e-08 |
| erf_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.446 | 16777216 | 0.849 | 8.536e-08 |
| erf_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.450 | 16777216 | 0.841 | 8.536e-08 |
| exp_f64_n1048576 | jax-cuda | 32 | 15 | 1.104 | 16777216 | 0.343 | 1.095e-07 |
| exp_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.262 | 16777216 | 1.445 | 1.095e-07 |
| exp_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.298 | 16777216 | 1.270 | 1.095e-07 |
| exp_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.301 | 16777216 | 1.255 | 1.095e-07 |
| expm1_f64_n1048576 | jax-cuda | 32 | 15 | 1.110 | 16777216 | 0.341 | 7.39e-08 |
| expm1_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.306 | 16777216 | 1.236 | 7.39e-08 |
| expm1_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.325 | 16777216 | 1.163 | 7.39e-08 |
| expm1_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.329 | 16777216 | 1.150 | 7.39e-08 |
| log1p_f64_n1048576 | jax-cuda | 32 | 15 | 1.311 | 16777216 | 0.289 | 1.11e-07 |
| log1p_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.409 | 16777216 | 0.924 | 1.11e-07 |
| log1p_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.383 | 16777216 | 0.988 | 1.11e-07 |
| log1p_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.386 | 16777216 | 0.981 | 1.11e-07 |
| log_f64_n1048576 | jax-cuda | 32 | 15 | 1.078 | 16777216 | 0.351 | 4.308e-08 |
| log_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.400 | 16777216 | 0.945 | 4.308e-08 |
| log_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.383 | 16777216 | 0.987 | 4.308e-08 |
| log_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.386 | 16777216 | 0.979 | 4.308e-08 |
| maximum_f64_n1048576 | jax-cuda | 32 | 15 | 1.581 | 25165824 | 0.359 | 0 |
| maximum_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.384 | 25165824 | 1.478 | 0 |
| maximum_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.390 | 25165824 | 1.455 | 0 |
| maximum_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.391 | 25165824 | 1.452 | 0 |
| minimum_f64_n1048576 | jax-cuda | 32 | 15 | 1.602 | 25165824 | 0.354 | 0 |
| minimum_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.388 | 25165824 | 1.463 | 0 |
| minimum_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.390 | 25165824 | 1.455 | 0 |
| minimum_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.392 | 25165824 | 1.448 | 0 |
| mul_f64_n1048576 | jax-cuda | 32 | 15 | 1.288 | 25165824 | 0.441 | 0 |
| mul_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.382 | 25165824 | 1.484 | 0 |
| mul_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.417 | 25165824 | 1.361 | 0 |
| mul_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.420 | 25165824 | 1.352 | 0 |
| neg_f64_n1048576 | jax-cuda | 32 | 15 | 1.323 | 16777216 | 0.286 | 0 |
| neg_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.248 | 16777216 | 1.528 | 0 |
| neg_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.275 | 16777216 | 1.378 | 0 |
| neg_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.278 | 16777216 | 1.359 | 0 |
| pow_f64_n1048576 | jax-cuda | 32 | 15 | 1.700 | 25165824 | 0.334 | 1.48e-07 |
| pow_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.932 | 25165824 | 0.609 | 1.48e-07 |
| pow_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.819 | 25165824 | 0.693 | 1.48e-07 |
| pow_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.821 | 25165824 | 0.692 | 1.48e-07 |
| reduce_max_contiguous_axis_f64_n1048576 | jax-cuda | 64 | 15 | 2.872 | 8396800 | 0.132 | 0 |
| reduce_max_contiguous_axis_f64_n1048576 | pytorch-cuda | 512 | 15 | 3.606 | 8396800 | 0.840 | 0 |
| reduce_max_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.443 | 8396800 | 0.440 | 0 |
| reduce_max_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.502 | 8396800 | 0.433 | 0 |
| reduce_max_strided_axis_f64_n1048576 | jax-cuda | 64 | 15 | 2.370 | 8396800 | 0.160 | 0 |
| reduce_max_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.287 | 8396800 | 0.461 | 0 |
| reduce_max_strided_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.814 | 8396800 | 0.397 | 0 |
| reduce_max_strided_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.822 | 8396800 | 0.396 | 0 |
| reduce_mean_contiguous_axis_f64_n1048576 | jax-cuda | 64 | 15 | 2.563 | 8396800 | 0.148 | 6.5e-09 |
| reduce_mean_contiguous_axis_f64_n1048576 | pytorch-cuda | 512 | 15 | 3.526 | 8396800 | 0.859 | 3.9e-09 |
| reduce_mean_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 2.519 | 8396800 | 0.301 | 4.759e-09 |
| reduce_mean_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 2.564 | 8396800 | 0.295 | 4.759e-09 |
| reduce_mean_strided_axis_f64_n1048576 | jax-cuda | 64 | 15 | 2.637 | 8396800 | 0.144 | 5.847e-09 |
| reduce_mean_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.264 | 8396800 | 0.464 | 8.878e-09 |
| reduce_mean_strided_axis_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 2.446 | 8396800 | 0.310 | 7.425e-09 |
| reduce_mean_strided_axis_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 2.558 | 8396800 | 0.296 | 7.425e-09 |
| reduce_min_contiguous_axis_f64_n1048576 | jax-cuda | 64 | 15 | 2.416 | 8396800 | 0.157 | 0 |
| reduce_min_contiguous_axis_f64_n1048576 | pytorch-cuda | 512 | 15 | 3.607 | 8396800 | 0.840 | 0 |
| reduce_min_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.445 | 8396800 | 0.440 | 0 |
| reduce_min_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.501 | 8396800 | 0.433 | 0 |
| reduce_min_strided_axis_f64_n1048576 | jax-cuda | 64 | 15 | 2.351 | 8396800 | 0.161 | 0 |
| reduce_min_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.286 | 8396800 | 0.461 | 0 |
| reduce_min_strided_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.815 | 8396800 | 0.397 | 0 |
| reduce_min_strided_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.822 | 8396800 | 0.396 | 0 |
| reduce_prod_contiguous_axis_f64_n1048576 | jax-cuda | 64 | 15 | 2.918 | 8396800 | 0.130 | 4.436e-06 |
| reduce_prod_contiguous_axis_f64_n1048576 | pytorch-cuda | 512 | 15 | 3.564 | 8396800 | 0.850 | 4.216e-06 |
| reduce_prod_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.385 | 8396800 | 0.447 | 3.55e-06 |
| reduce_prod_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.444 | 8396800 | 0.440 | 3.55e-06 |
| reduce_prod_strided_axis_f64_n1048576 | jax-cuda | 64 | 15 | 2.915 | 8396800 | 0.130 | 3.611e-06 |
| reduce_prod_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.276 | 8396800 | 0.462 | 4.721e-06 |
| reduce_prod_strided_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.559 | 8396800 | 0.426 | 4.326e-06 |
| reduce_prod_strided_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.605 | 8396800 | 0.420 | 4.326e-06 |
| reduce_sum_contiguous_axis_f64_n1048576 | jax-cuda | 64 | 15 | 2.444 | 8396800 | 0.155 | 4.449e-06 |
| reduce_sum_contiguous_axis_f64_n1048576 | pytorch-cuda | 512 | 15 | 3.555 | 8396800 | 0.852 | 2.961e-06 |
| reduce_sum_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.346 | 8396800 | 0.453 | 3.92e-06 |
| reduce_sum_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.362 | 8396800 | 0.451 | 3.92e-06 |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | jax-cuda | — | — | — | 8396800 | unavailable | No equivalent single axis-wise sum-of-squares API; multiplying then reducing is not used as a synthetic reference arm. |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | pytorch-cuda | — | — | — | 8396800 | unavailable | No equivalent single axis-wise sum-of-squares API; multiplying then reducing is not used as a synthetic reference arm. |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.149 | 8396800 | 0.481 | 3.293e-07 |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.225 | 8396800 | 0.470 | 3.293e-07 |
| reduce_sum_squares_strided_axis_f64_n1048576 | jax-cuda | — | — | — | 8396800 | unavailable | No equivalent single axis-wise sum-of-squares API; multiplying then reducing is not used as a synthetic reference arm. |
| reduce_sum_squares_strided_axis_f64_n1048576 | pytorch-cuda | — | — | — | 8396800 | unavailable | No equivalent single axis-wise sum-of-squares API; multiplying then reducing is not used as a synthetic reference arm. |
| reduce_sum_squares_strided_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.576 | 8396800 | 0.424 | 3.123e-06 |
| reduce_sum_squares_strided_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.630 | 8396800 | 0.417 | 3.123e-06 |
| reduce_sum_strided_axis_f64_n1048576 | jax-cuda | 64 | 15 | 2.367 | 8396800 | 0.160 | 4.807e-06 |
| reduce_sum_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.249 | 8396800 | 0.466 | 7.036e-06 |
| reduce_sum_strided_axis_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.589 | 8396800 | 0.422 | 6.393e-06 |
| reduce_sum_strided_axis_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.614 | 8396800 | 0.419 | 6.393e-06 |
| rem_f64_n1048576 | jax-cuda | 32 | 15 | 1.366 | 25165824 | 0.416 | 0 |
| rem_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.381 | 25165824 | 1.489 | 0 |
| rem_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.392 | 25165824 | 1.446 | 0 |
| rem_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.395 | 25165824 | 1.437 | 0 |
| rsqrt_f64_n1048576 | jax-cuda | 32 | 15 | 1.688 | 16777216 | 0.224 | 6.504e-08 |
| rsqrt_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.248 | 16777216 | 1.527 | 6.504e-08 |
| rsqrt_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.286 | 16777216 | 1.321 | 6.504e-08 |
| rsqrt_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.292 | 16777216 | 1.297 | 6.504e-08 |
| scale_complex_c64_n1048576 | jax-cuda | 16 | 15 | 0.691 | 33554448 | 0.547 | 4.129e-08 |
| scale_complex_c64_n1048576 | pytorch-cuda | 16 | 15 | 0.411 | 33554448 | 0.920 | 0 |
| scale_complex_c64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.431 | 33554448 | 0.878 | 4.129e-08 |
| scale_complex_c64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.431 | 33554448 | 0.878 | 4.129e-08 |
| scale_real_f64_n1048576 | jax-cuda | 32 | 15 | 1.355 | 16777224 | 0.279 | 0 |
| scale_real_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.299 | 16777224 | 1.264 | 0 |
| scale_real_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.417 | 16777224 | 0.907 | 0 |
| scale_real_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.420 | 16777224 | 0.901 | 0 |
| sign_f64_n1048576 | jax-cuda | 32 | 15 | 1.073 | 16777216 | 0.353 | 0 |
| sign_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.246 | 16777216 | 1.538 | 0 |
| sign_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.282 | 16777216 | 1.340 | 0 |
| sign_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.286 | 16777216 | 1.324 | 0 |
| sin_f64_n1048576 | jax-cuda | 32 | 15 | 1.099 | 16777216 | 0.344 | 4.153e-08 |
| sin_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.349 | 16777216 | 1.084 | 4.153e-08 |
| sin_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.341 | 16777216 | 1.110 | 4.153e-08 |
| sin_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.343 | 16777216 | 1.103 | 4.153e-08 |
| sqrt_f64_n1048576 | jax-cuda | 32 | 15 | 1.063 | 16777216 | 0.356 | 0 |
| sqrt_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.249 | 16777216 | 1.518 | 0 |
| sqrt_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.290 | 16777216 | 1.303 | 0 |
| sqrt_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.294 | 16777216 | 1.285 | 0 |
| sub_f64_n1048576 | jax-cuda | 32 | 15 | 1.282 | 25165824 | 0.443 | 0 |
| sub_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.387 | 25165824 | 1.468 | 0 |
| sub_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.419 | 25165824 | 1.354 | 0 |
| sub_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.418 | 25165824 | 1.356 | 0 |
| tanh_f64_n1048576 | jax-cuda | 32 | 15 | 1.102 | 16777216 | 0.343 | 4.437e-08 |
| tanh_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.258 | 16777216 | 1.465 | 4.437e-08 |
| tanh_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.298 | 16777216 | 1.270 | 4.437e-08 |
| tanh_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.303 | 16777216 | 1.249 | 4.437e-08 |
| where_select_f64_n1048576 | jax-cuda | 32 | 15 | 1.264 | 26214400 | 0.468 | 0 |
| where_select_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.433 | 26214400 | 1.366 | 0 |
| where_select_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.432 | 26214400 | 1.369 | 0 |
| where_select_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.435 | 26214400 | 1.359 | 0 |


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
suite_file: /home/shinaoka/work/p43.3/tenferro-benchmark/data/results/nvidia-gpu/gpu/routine_selection/20261217_205658/gpu_isolated_ops.yaml
timestamp: '2026-12-17T20:56:58+00:00'
tenferro_rs:
  path: /home/shinaoka/work/p43.3/tenferro-benchmark/extern/tenferro-rs
  commit: 6ce8cc43bf5d78624d900c767fea7bc15be56bca
  dirty: false
  features:
  - cuda
  resolved_path: /home/shinaoka/work/p43.3/tenferro-benchmark/extern/tenferro-rs
harness:
  path: /home/shinaoka/work/p43.3/tenferro-benchmark
  commit: 922314dcabf68dfea4a20f25ae586b6bae2afd3a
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
    SLURM_JOB_ID: '13724'
    SLURM_JOB_PARTITION: gpu
    SLURM_CPUS_PER_TASK: '4'
    SLURM_JOB_CPUS_PER_NODE: '4'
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
    path: /home/shinaoka/work/p43.3/home/.cache/tenferro-benchmark/cuda-artifacts/12.8.93/sm_80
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
  - 0.093893
  - 0.092443
  - 0.095093
  - 0.094993
  - 0.093493
  - 0.096183
  - 0.094573
  - 0.097244
  - 0.096793
  - 0.095473
  - 0.093723
  - 0.094383
  - 0.096173
  - 0.094234
  - 0.094043
  median_ms: 0.094573
  bytes_per_second: 1419197106996.7114
  torch_version: 2.11.0+cu128
  cuda_version: '12.8'
  timestamp: '2026-12-17T21:01:36.021462+00:00'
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
    /home/shinaoka/work/p43.3/tenferro-benchmark/scripts/benchmark_gpu_public_api.py: cc2ff6a800ce0a232d944dcbafedf2f9c4e42f1c8638657bbb8d4100ca67480d
    /home/shinaoka/work/p43.3/tenferro-benchmark/scripts/gpu_public_api_ops.py: b6f23e5407b1305bbf6bc5ec651dadc0106c99d6bd7adb59399ab638b61ce36e
    scripts/run_gpu_public_api.sh: b6e863eb405813766614d960a06b65d7469886a3c047519654ba8a27f66b3662
    data/results/nvidia-gpu/gpu/isolated_ops/20261217_205658/fixtures/manifest.json: eb59c5ecac3a5e0aa330c15d684ff9227f43c48c88f4626844be7f1f32d9f74f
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
        finished_at: '2026-12-17T21:01:57Z'
      pytorch-cuda:
        arm: pytorch-cuda
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-17T21:01:50Z'
      tenferro-cuda-direct:
        arm: tenferro-cuda-direct
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-17T21:01:41Z'
      tenferro-cuda-eager:
        arm: tenferro-cuda-eager
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-17T21:01:45Z'
  compile:
    case_wall_seconds: 15.393
    compiling_processes: 0
    modules_compiled: 0
    compile_time_ms: null
    compile_time_scope: 'not measured: no compile interval was recorded; `compile_modules`
      counts the NVRTC modules and the untimed wall is the case wall'
    untimed_wall_seconds: 0.0
  qualification_note: CPU-side measurement qualification is not claimed — this is GPU-side timing; treat as in O-070.
```

## Untimed work over the recorded budget

Each row records the wall clock it spent outside its timed region. These cases spent more than the recorded budget ratio (0.2) there. The threshold has no measured basis, so this is a recorded warning: it does not change a cell, its acceptance or the exit status of the run.

| Case | Backend | Warning |
| --- | --- | --- |
| add_f64_n1048576 | tenferro-cuda-direct | add_f64_n1048576 untimed 142.2 ms is 2296% of the 6.2 ms timed region (budget 20%) |
| sub_f64_n1048576 | tenferro-cuda-direct | sub_f64_n1048576 untimed 81.8 ms is 1302% of the 6.3 ms timed region (budget 20%) |
| mul_f64_n1048576 | tenferro-cuda-direct | mul_f64_n1048576 untimed 94.0 ms is 1497% of the 6.3 ms timed region (budget 20%) |
| div_f64_n1048576 | tenferro-cuda-direct | div_f64_n1048576 untimed 87.1 ms is 1399% of the 6.2 ms timed region (budget 20%) |
| rem_f64_n1048576 | tenferro-cuda-direct | rem_f64_n1048576 untimed 95.0 ms is 1613% of the 5.9 ms timed region (budget 20%) |
| pow_f64_n1048576 | tenferro-cuda-direct | pow_f64_n1048576 untimed 82.5 ms is 672% of the 12.3 ms timed region (budget 20%) |
| maximum_f64_n1048576 | tenferro-cuda-direct | maximum_f64_n1048576 untimed 89.0 ms is 1522% of the 5.8 ms timed region (budget 20%) |
| minimum_f64_n1048576 | tenferro-cuda-direct | minimum_f64_n1048576 untimed 88.8 ms is 1516% of the 5.9 ms timed region (budget 20%) |
| neg_f64_n1048576 | tenferro-cuda-direct | neg_f64_n1048576 untimed 80.7 ms is 1958% of the 4.1 ms timed region (budget 20%) |
| abs_f64_n1048576 | tenferro-cuda-direct | abs_f64_n1048576 untimed 69.7 ms is 1682% of the 4.1 ms timed region (budget 20%) |
| sign_f64_n1048576 | tenferro-cuda-direct | sign_f64_n1048576 untimed 70.7 ms is 1669% of the 4.2 ms timed region (budget 20%) |
| conj_c64_n1048576 | tenferro-cuda-direct | conj_c64_n1048576 untimed 102.8 ms is 1705% of the 6.0 ms timed region (budget 20%) |
| exp_f64_n1048576 | tenferro-cuda-direct | exp_f64_n1048576 untimed 83.4 ms is 1865% of the 4.5 ms timed region (budget 20%) |
| expm1_f64_n1048576 | tenferro-cuda-direct | expm1_f64_n1048576 untimed 72.6 ms is 1486% of the 4.9 ms timed region (budget 20%) |
| log_f64_n1048576 | tenferro-cuda-direct | log_f64_n1048576 untimed 69.6 ms is 1211% of the 5.7 ms timed region (budget 20%) |
| log1p_f64_n1048576 | tenferro-cuda-direct | log1p_f64_n1048576 untimed 82.2 ms is 1432% of the 5.7 ms timed region (budget 20%) |
| erf_f64_n1048576 | tenferro-cuda-direct | erf_f64_n1048576 untimed 89.9 ms is 1344% of the 6.7 ms timed region (budget 20%) |
| sin_f64_n1048576 | tenferro-cuda-direct | sin_f64_n1048576 untimed 72.0 ms is 1409% of the 5.1 ms timed region (budget 20%) |
| cos_f64_n1048576 | tenferro-cuda-direct | cos_f64_n1048576 untimed 73.1 ms is 1411% of the 5.2 ms timed region (budget 20%) |
| tanh_f64_n1048576 | tenferro-cuda-direct | tanh_f64_n1048576 untimed 78.1 ms is 1747% of the 4.5 ms timed region (budget 20%) |
| sqrt_f64_n1048576 | tenferro-cuda-direct | sqrt_f64_n1048576 untimed 71.2 ms is 1635% of the 4.4 ms timed region (budget 20%) |
| rsqrt_f64_n1048576 | tenferro-cuda-direct | rsqrt_f64_n1048576 untimed 83.0 ms is 1932% of the 4.3 ms timed region (budget 20%) |
| compare_f64_n1048576 | tenferro-cuda-direct | compare_f64_n1048576 untimed 53.3 ms is 372% of the 14.3 ms timed region (budget 20%) |
| where_select_f64_n1048576 | tenferro-cuda-direct | where_select_f64_n1048576 untimed 82.5 ms is 1274% of the 6.5 ms timed region (budget 20%) |
| clamp_f64_n1048576 | tenferro-cuda-direct | clamp_f64_n1048576 untimed 93.7 ms is 641% of the 14.6 ms timed region (budget 20%) |
| reduce_sum_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_sum_contiguous_axis_f64_n1048576 untimed 18.0 ms is 36% of the 50.2 ms timed region (budget 20%) |
| reduce_sum_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_sum_strided_axis_f64_n1048576 untimed 20.5 ms is 38% of the 53.8 ms timed region (budget 20%) |
| reduce_prod_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_prod_contiguous_axis_f64_n1048576 untimed 16.9 ms is 33% of the 50.8 ms timed region (budget 20%) |
| reduce_prod_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_prod_strided_axis_f64_n1048576 untimed 16.4 ms is 31% of the 53.4 ms timed region (budget 20%) |
| reduce_max_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_max_contiguous_axis_f64_n1048576 untimed 17.4 ms is 34% of the 51.6 ms timed region (budget 20%) |
| reduce_max_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_max_strided_axis_f64_n1048576 untimed 17.0 ms is 30% of the 57.3 ms timed region (budget 20%) |
| reduce_min_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_min_contiguous_axis_f64_n1048576 untimed 16.4 ms is 32% of the 51.7 ms timed region (budget 20%) |
| reduce_min_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_min_strided_axis_f64_n1048576 untimed 17.1 ms is 30% of the 57.2 ms timed region (budget 20%) |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_sum_squares_contiguous_axis_f64_n1048576 untimed 15.9 ms is 34% of the 47.2 ms timed region (budget 20%) |
| reduce_sum_squares_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_sum_squares_strided_axis_f64_n1048576 untimed 16.7 ms is 31% of the 53.7 ms timed region (budget 20%) |
| reduce_mean_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_mean_contiguous_axis_f64_n1048576 untimed 13.7 ms is 36% of the 37.8 ms timed region (budget 20%) |
| reduce_mean_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_mean_strided_axis_f64_n1048576 untimed 13.1 ms is 36% of the 36.9 ms timed region (budget 20%) |
| scale_real_f64_n1048576 | tenferro-cuda-direct | scale_real_f64_n1048576 untimed 81.6 ms is 1293% of the 6.3 ms timed region (budget 20%) |
| scale_complex_c64_n1048576 | tenferro-cuda-direct | scale_complex_c64_n1048576 untimed 113.5 ms is 1756% of the 6.5 ms timed region (budget 20%) |
| add_f64_n1048576 | tenferro-cuda-eager | add_f64_n1048576 untimed 159.2 ms is 2539% of the 6.3 ms timed region (budget 20%) |
| sub_f64_n1048576 | tenferro-cuda-eager | sub_f64_n1048576 untimed 89.8 ms is 1430% of the 6.3 ms timed region (budget 20%) |
| mul_f64_n1048576 | tenferro-cuda-eager | mul_f64_n1048576 untimed 77.8 ms is 1234% of the 6.3 ms timed region (budget 20%) |
| div_f64_n1048576 | tenferro-cuda-eager | div_f64_n1048576 untimed 74.2 ms is 1185% of the 6.3 ms timed region (budget 20%) |
| rem_f64_n1048576 | tenferro-cuda-eager | rem_f64_n1048576 untimed 81.1 ms is 1371% of the 5.9 ms timed region (budget 20%) |
| pow_f64_n1048576 | tenferro-cuda-eager | pow_f64_n1048576 untimed 80.3 ms is 653% of the 12.3 ms timed region (budget 20%) |
| maximum_f64_n1048576 | tenferro-cuda-eager | maximum_f64_n1048576 untimed 71.3 ms is 1214% of the 5.9 ms timed region (budget 20%) |
| minimum_f64_n1048576 | tenferro-cuda-eager | minimum_f64_n1048576 untimed 72.1 ms is 1226% of the 5.9 ms timed region (budget 20%) |
| neg_f64_n1048576 | tenferro-cuda-eager | neg_f64_n1048576 untimed 65.7 ms is 1574% of the 4.2 ms timed region (budget 20%) |
| abs_f64_n1048576 | tenferro-cuda-eager | abs_f64_n1048576 untimed 69.4 ms is 1647% of the 4.2 ms timed region (budget 20%) |
| sign_f64_n1048576 | tenferro-cuda-eager | sign_f64_n1048576 untimed 70.5 ms is 1644% of the 4.3 ms timed region (budget 20%) |
| conj_c64_n1048576 | tenferro-cuda-eager | conj_c64_n1048576 untimed 105.4 ms is 1745% of the 6.0 ms timed region (budget 20%) |
| exp_f64_n1048576 | tenferro-cuda-eager | exp_f64_n1048576 untimed 79.4 ms is 1759% of the 4.5 ms timed region (budget 20%) |
| expm1_f64_n1048576 | tenferro-cuda-eager | expm1_f64_n1048576 untimed 71.3 ms is 1442% of the 4.9 ms timed region (budget 20%) |
| log_f64_n1048576 | tenferro-cuda-eager | log_f64_n1048576 untimed 70.7 ms is 1220% of the 5.8 ms timed region (budget 20%) |
| log1p_f64_n1048576 | tenferro-cuda-eager | log1p_f64_n1048576 untimed 81.4 ms is 1407% of the 5.8 ms timed region (budget 20%) |
| erf_f64_n1048576 | tenferro-cuda-eager | erf_f64_n1048576 untimed 90.6 ms is 1343% of the 6.7 ms timed region (budget 20%) |
| sin_f64_n1048576 | tenferro-cuda-eager | sin_f64_n1048576 untimed 68.7 ms is 1335% of the 5.1 ms timed region (budget 20%) |
| cos_f64_n1048576 | tenferro-cuda-eager | cos_f64_n1048576 untimed 70.5 ms is 1353% of the 5.2 ms timed region (budget 20%) |
| tanh_f64_n1048576 | tenferro-cuda-eager | tanh_f64_n1048576 untimed 76.4 ms is 1681% of the 4.5 ms timed region (budget 20%) |
| sqrt_f64_n1048576 | tenferro-cuda-eager | sqrt_f64_n1048576 untimed 68.8 ms is 1559% of the 4.4 ms timed region (budget 20%) |
| rsqrt_f64_n1048576 | tenferro-cuda-eager | rsqrt_f64_n1048576 untimed 83.2 ms is 1903% of the 4.4 ms timed region (budget 20%) |
| compare_f64_n1048576 | tenferro-cuda-eager | compare_f64_n1048576 untimed 52.7 ms is 365% of the 14.4 ms timed region (budget 20%) |
| where_select_f64_n1048576 | tenferro-cuda-eager | where_select_f64_n1048576 untimed 75.2 ms is 1153% of the 6.5 ms timed region (budget 20%) |
| clamp_f64_n1048576 | tenferro-cuda-eager | clamp_f64_n1048576 untimed 69.2 ms is 321% of the 21.5 ms timed region (budget 20%) |
| reduce_sum_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_sum_contiguous_axis_f64_n1048576 untimed 18.6 ms is 37% of the 50.5 ms timed region (budget 20%) |
| reduce_sum_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_sum_strided_axis_f64_n1048576 untimed 17.2 ms is 32% of the 54.2 ms timed region (budget 20%) |
| reduce_prod_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_prod_contiguous_axis_f64_n1048576 untimed 16.6 ms is 32% of the 51.7 ms timed region (budget 20%) |
| reduce_prod_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_prod_strided_axis_f64_n1048576 untimed 16.9 ms is 31% of the 54.1 ms timed region (budget 20%) |
| reduce_max_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_max_contiguous_axis_f64_n1048576 untimed 17.2 ms is 33% of the 52.6 ms timed region (budget 20%) |
| reduce_max_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_max_strided_axis_f64_n1048576 untimed 17.4 ms is 30% of the 57.3 ms timed region (budget 20%) |
| reduce_min_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_min_contiguous_axis_f64_n1048576 untimed 16.7 ms is 32% of the 52.5 ms timed region (budget 20%) |
| reduce_min_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_min_strided_axis_f64_n1048576 untimed 18.2 ms is 32% of the 57.3 ms timed region (budget 20%) |
| reduce_sum_squares_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_sum_squares_contiguous_axis_f64_n1048576 untimed 16.1 ms is 33% of the 48.4 ms timed region (budget 20%) |
| reduce_sum_squares_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_sum_squares_strided_axis_f64_n1048576 untimed 17.1 ms is 31% of the 54.4 ms timed region (budget 20%) |
| reduce_mean_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_mean_contiguous_axis_f64_n1048576 untimed 13.9 ms is 36% of the 38.5 ms timed region (budget 20%) |
| reduce_mean_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_mean_strided_axis_f64_n1048576 untimed 13.8 ms is 36% of the 38.4 ms timed region (budget 20%) |
| scale_real_f64_n1048576 | tenferro-cuda-eager | scale_real_f64_n1048576 untimed 70.3 ms is 1117% of the 6.3 ms timed region (budget 20%) |
| scale_complex_c64_n1048576 | tenferro-cuda-eager | scale_complex_c64_n1048576 untimed 114.0 ms is 1762% of the 6.5 ms timed region (budget 20%) |
| add_f64_n1048576 | pytorch-cuda | add_f64_n1048576 untimed 332.3 ms is 5710% of the 5.8 ms timed region (budget 20%) |
| sub_f64_n1048576 | pytorch-cuda | sub_f64_n1048576 untimed 63.7 ms is 1084% of the 5.9 ms timed region (budget 20%) |
| mul_f64_n1048576 | pytorch-cuda | mul_f64_n1048576 untimed 58.0 ms is 1015% of the 5.7 ms timed region (budget 20%) |
| div_f64_n1048576 | pytorch-cuda | div_f64_n1048576 untimed 65.5 ms is 1018% of the 6.4 ms timed region (budget 20%) |
| rem_f64_n1048576 | pytorch-cuda | rem_f64_n1048576 untimed 77.0 ms is 1347% of the 5.7 ms timed region (budget 20%) |
| pow_f64_n1048576 | pytorch-cuda | pow_f64_n1048576 untimed 88.5 ms is 633% of the 14.0 ms timed region (budget 20%) |
| maximum_f64_n1048576 | pytorch-cuda | maximum_f64_n1048576 untimed 71.7 ms is 1248% of the 5.7 ms timed region (budget 20%) |
| minimum_f64_n1048576 | pytorch-cuda | minimum_f64_n1048576 untimed 54.0 ms is 930% of the 5.8 ms timed region (budget 20%) |
| neg_f64_n1048576 | pytorch-cuda | neg_f64_n1048576 untimed 65.6 ms is 1767% of the 3.7 ms timed region (budget 20%) |
| abs_f64_n1048576 | pytorch-cuda | abs_f64_n1048576 untimed 59.7 ms is 1621% of the 3.7 ms timed region (budget 20%) |
| sign_f64_n1048576 | pytorch-cuda | sign_f64_n1048576 untimed 58.5 ms is 1585% of the 3.7 ms timed region (budget 20%) |
| conj_c64_n1048576 | pytorch-cuda | conj_c64_n1048576 untimed 89.9 ms is 1481% of the 6.1 ms timed region (budget 20%) |
| exp_f64_n1048576 | pytorch-cuda | exp_f64_n1048576 untimed 77.7 ms is 1980% of the 3.9 ms timed region (budget 20%) |
| expm1_f64_n1048576 | pytorch-cuda | expm1_f64_n1048576 untimed 58.9 ms is 1281% of the 4.6 ms timed region (budget 20%) |
| log_f64_n1048576 | pytorch-cuda | log_f64_n1048576 untimed 62.5 ms is 1023% of the 6.1 ms timed region (budget 20%) |
| log1p_f64_n1048576 | pytorch-cuda | log1p_f64_n1048576 untimed 59.4 ms is 968% of the 6.1 ms timed region (budget 20%) |
| erf_f64_n1048576 | pytorch-cuda | erf_f64_n1048576 untimed 64.9 ms is 946% of the 6.9 ms timed region (budget 20%) |
| sin_f64_n1048576 | pytorch-cuda | sin_f64_n1048576 untimed 60.5 ms is 1156% of the 5.2 ms timed region (budget 20%) |
| cos_f64_n1048576 | pytorch-cuda | cos_f64_n1048576 untimed 65.2 ms is 1238% of the 5.3 ms timed region (budget 20%) |
| tanh_f64_n1048576 | pytorch-cuda | tanh_f64_n1048576 untimed 67.5 ms is 1741% of the 3.9 ms timed region (budget 20%) |
| sqrt_f64_n1048576 | pytorch-cuda | sqrt_f64_n1048576 untimed 57.9 ms is 1548% of the 3.7 ms timed region (budget 20%) |
| rsqrt_f64_n1048576 | pytorch-cuda | rsqrt_f64_n1048576 untimed 51.9 ms is 1397% of the 3.7 ms timed region (budget 20%) |
| compare_f64_n1048576 | pytorch-cuda | compare_f64_n1048576 untimed 61.9 ms is 474% of the 13.1 ms timed region (budget 20%) |
| where_select_f64_n1048576 | pytorch-cuda | where_select_f64_n1048576 untimed 74.4 ms is 1147% of the 6.5 ms timed region (budget 20%) |
| clamp_f64_n1048576 | pytorch-cuda | clamp_f64_n1048576 untimed 52.7 ms is 1070% of the 4.9 ms timed region (budget 20%) |
| reduce_sum_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_sum_contiguous_axis_f64_n1048576 untimed 27.5 ms is 52% of the 53.3 ms timed region (budget 20%) |
| reduce_sum_strided_axis_f64_n1048576 | pytorch-cuda | reduce_sum_strided_axis_f64_n1048576 untimed 18.2 ms is 37% of the 48.7 ms timed region (budget 20%) |
| reduce_prod_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_prod_contiguous_axis_f64_n1048576 untimed 21.6 ms is 40% of the 53.5 ms timed region (budget 20%) |
| reduce_prod_strided_axis_f64_n1048576 | pytorch-cuda | reduce_prod_strided_axis_f64_n1048576 untimed 721.0 ms is 1467% of the 49.2 ms timed region (budget 20%) |
| reduce_max_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_max_contiguous_axis_f64_n1048576 untimed 21.5 ms is 40% of the 54.1 ms timed region (budget 20%) |
| reduce_max_strided_axis_f64_n1048576 | pytorch-cuda | reduce_max_strided_axis_f64_n1048576 untimed 15.3 ms is 31% of the 49.4 ms timed region (budget 20%) |
| reduce_min_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_min_contiguous_axis_f64_n1048576 untimed 21.5 ms is 40% of the 54.1 ms timed region (budget 20%) |
| reduce_min_strided_axis_f64_n1048576 | pytorch-cuda | reduce_min_strided_axis_f64_n1048576 untimed 17.2 ms is 35% of the 49.4 ms timed region (budget 20%) |
| reduce_mean_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_mean_contiguous_axis_f64_n1048576 untimed 20.9 ms is 39% of the 52.9 ms timed region (budget 20%) |
| reduce_mean_strided_axis_f64_n1048576 | pytorch-cuda | reduce_mean_strided_axis_f64_n1048576 untimed 18.1 ms is 37% of the 49.0 ms timed region (budget 20%) |
| scale_real_f64_n1048576 | pytorch-cuda | scale_real_f64_n1048576 untimed 58.7 ms is 1306% of the 4.5 ms timed region (budget 20%) |
| scale_complex_c64_n1048576 | pytorch-cuda | scale_complex_c64_n1048576 untimed 91.4 ms is 1482% of the 6.2 ms timed region (budget 20%) |
| add_f64_n1048576 | jax-cuda | add_f64_n1048576 untimed 521.7 ms is 2690% of the 19.4 ms timed region (budget 20%) |
| sub_f64_n1048576 | jax-cuda | sub_f64_n1048576 untimed 96.4 ms is 497% of the 19.4 ms timed region (budget 20%) |
| mul_f64_n1048576 | jax-cuda | mul_f64_n1048576 untimed 77.9 ms is 389% of the 20.0 ms timed region (budget 20%) |
| div_f64_n1048576 | jax-cuda | div_f64_n1048576 untimed 110.0 ms is 527% of the 20.8 ms timed region (budget 20%) |
| rem_f64_n1048576 | jax-cuda | rem_f64_n1048576 untimed 122.5 ms is 597% of the 20.5 ms timed region (budget 20%) |
| pow_f64_n1048576 | jax-cuda | pow_f64_n1048576 untimed 134.9 ms is 531% of the 25.4 ms timed region (budget 20%) |
| maximum_f64_n1048576 | jax-cuda | maximum_f64_n1048576 untimed 78.5 ms is 331% of the 23.7 ms timed region (budget 20%) |
| minimum_f64_n1048576 | jax-cuda | minimum_f64_n1048576 untimed 103.4 ms is 430% of the 24.0 ms timed region (budget 20%) |
| neg_f64_n1048576 | jax-cuda | neg_f64_n1048576 untimed 88.2 ms is 433% of the 20.4 ms timed region (budget 20%) |
| abs_f64_n1048576 | jax-cuda | abs_f64_n1048576 untimed 94.8 ms is 566% of the 16.8 ms timed region (budget 20%) |
| sign_f64_n1048576 | jax-cuda | sign_f64_n1048576 untimed 90.2 ms is 547% of the 16.5 ms timed region (budget 20%) |
| conj_c64_n1048576 | jax-cuda | conj_c64_n1048576 untimed 120.2 ms is 1409% of the 8.5 ms timed region (budget 20%) |
| exp_f64_n1048576 | jax-cuda | exp_f64_n1048576 untimed 104.6 ms is 632% of the 16.6 ms timed region (budget 20%) |
| expm1_f64_n1048576 | jax-cuda | expm1_f64_n1048576 untimed 99.1 ms is 583% of the 17.0 ms timed region (budget 20%) |
| log_f64_n1048576 | jax-cuda | log_f64_n1048576 untimed 110.7 ms is 686% of the 16.1 ms timed region (budget 20%) |
| log1p_f64_n1048576 | jax-cuda | log1p_f64_n1048576 untimed 122.7 ms is 652% of the 18.8 ms timed region (budget 20%) |
| erf_f64_n1048576 | jax-cuda | erf_f64_n1048576 untimed 103.6 ms is 401% of the 25.9 ms timed region (budget 20%) |
| sin_f64_n1048576 | jax-cuda | sin_f64_n1048576 untimed 126.1 ms is 755% of the 16.7 ms timed region (budget 20%) |
| cos_f64_n1048576 | jax-cuda | cos_f64_n1048576 untimed 126.4 ms is 765% of the 16.5 ms timed region (budget 20%) |
| tanh_f64_n1048576 | jax-cuda | tanh_f64_n1048576 untimed 103.1 ms is 625% of the 16.5 ms timed region (budget 20%) |
| sqrt_f64_n1048576 | jax-cuda | sqrt_f64_n1048576 untimed 96.9 ms is 605% of the 16.0 ms timed region (budget 20%) |
| rsqrt_f64_n1048576 | jax-cuda | rsqrt_f64_n1048576 untimed 97.4 ms is 377% of the 25.9 ms timed region (budget 20%) |
| compare_f64_n1048576 | jax-cuda | compare_f64_n1048576 untimed 69.0 ms is 203% of the 34.0 ms timed region (budget 20%) |
| where_select_f64_n1048576 | jax-cuda | where_select_f64_n1048576 untimed 95.1 ms is 501% of the 19.0 ms timed region (budget 20%) |
| clamp_f64_n1048576 | jax-cuda | clamp_f64_n1048576 untimed 92.4 ms is 513% of the 18.0 ms timed region (budget 20%) |
| reduce_sum_contiguous_axis_f64_n1048576 | jax-cuda | reduce_sum_contiguous_axis_f64_n1048576 untimed 158.7 ms is 433% of the 36.7 ms timed region (budget 20%) |
| reduce_sum_strided_axis_f64_n1048576 | jax-cuda | reduce_sum_strided_axis_f64_n1048576 untimed 115.2 ms is 324% of the 35.5 ms timed region (budget 20%) |
| reduce_prod_contiguous_axis_f64_n1048576 | jax-cuda | reduce_prod_contiguous_axis_f64_n1048576 untimed 150.6 ms is 360% of the 41.8 ms timed region (budget 20%) |
| reduce_prod_strided_axis_f64_n1048576 | jax-cuda | reduce_prod_strided_axis_f64_n1048576 untimed 105.1 ms is 248% of the 42.5 ms timed region (budget 20%) |
| reduce_max_contiguous_axis_f64_n1048576 | jax-cuda | reduce_max_contiguous_axis_f64_n1048576 untimed 227.3 ms is 528% of the 43.0 ms timed region (budget 20%) |
| reduce_max_strided_axis_f64_n1048576 | jax-cuda | reduce_max_strided_axis_f64_n1048576 untimed 171.2 ms is 482% of the 35.5 ms timed region (budget 20%) |
| reduce_min_contiguous_axis_f64_n1048576 | jax-cuda | reduce_min_contiguous_axis_f64_n1048576 untimed 80.1 ms is 218% of the 36.8 ms timed region (budget 20%) |
| reduce_min_strided_axis_f64_n1048576 | jax-cuda | reduce_min_strided_axis_f64_n1048576 untimed 88.4 ms is 251% of the 35.3 ms timed region (budget 20%) |
| reduce_mean_contiguous_axis_f64_n1048576 | jax-cuda | reduce_mean_contiguous_axis_f64_n1048576 untimed 63.7 ms is 165% of the 38.5 ms timed region (budget 20%) |
| reduce_mean_strided_axis_f64_n1048576 | jax-cuda | reduce_mean_strided_axis_f64_n1048576 untimed 83.6 ms is 209% of the 40.0 ms timed region (budget 20%) |
| scale_real_f64_n1048576 | jax-cuda | scale_real_f64_n1048576 untimed 93.8 ms is 430% of the 21.8 ms timed region (budget 20%) |
| scale_complex_c64_n1048576 | jax-cuda | scale_complex_c64_n1048576 untimed 129.5 ms is 1208% of the 10.7 ms timed region (budget 20%) |
