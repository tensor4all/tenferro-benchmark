# gpu/isolated_ops: CUDA public API benchmark

Measured cells: **130**. Unsupported cells: **2**, including **0** numerically verified but timing-excluded cells. Unsupported cells do not count as measured coverage.

Logical traffic: this run measured a plain device copy of 67108864 bytes at **1481.5 GB/s** on this device. Every record carries the logical bytes the case must move per operation and the ratio of the case's implied rate to that copy rate, in the sampling table below. Logical bytes are the declared array sizes, not device DRAM traffic: a case whose operands stay in cache moves less DRAM than its arrays suggest, so a ratio above 1 is recorded, not rejected.

Raw run: `data/results/nvidia-gpu/gpu/isolated_ops/20261205_082855/`.

Isolated public APIs and explicit unsupported timing contracts. Issue 155.

This run did not compile: no NVRTC module was built in any of its arms. That describes this run only, and does not show that the CUDA artifact cache was warm.

Values are median (IQR) **µs per operation**. Samples time batches of declared operations plus device synchronization; retained output memory is limited to 256 MiB. Batch counts and raw durations are preserved in JSONL.

Cases marked † (**6** of 33) were sampled with a different number of operations per sample on different arms (see Ops/sample in the sampling table). Each value is still per operation, but the arms amortise launch and synchronization over different batch sizes, so a ratio between their columns is approximate and is not presented as a like-for-like comparison.

Setup, input transfers, library/plan initialization, JIT compilation, validation downloads and output destruction are outside timing. Intrinsic output allocation is inside timing; output-reuse rows instead use preallocated destinations across samples. Accumulating destinations are restored from prepared GPU seeds and synchronized before every batch clock, including initialization and calibration. Direct and eager each use one entered session across samples; direct FFT uses cached `FftExecutor`. JAX eager and compiled JIT are separate arms.

All measured output elements are checked against independently generated NumPy/SciPy reference results before and after sampling. Unsupported rows include unavailable APIs and APIs whose internal setup cannot be excluded; these are not performance measurements. Short batches limited by output memory remain identifiable in the sampling table.

| Case | tenferro-cuda-direct | pytorch-cuda | jax-cuda |
| --- | ---: | ---: | ---: |
| add_f64_n1048576 | 13.042 (0.471) | 12.009 (0.209) | 31.278 (0.765) |
| sub_f64_n1048576 | 13.657 (0.796) | 12.251 (0.186) | 35.511 (1.267) |
| mul_f64_n1048576 | 13.336 (0.566) | 12.139 (0.100) | 40.229 (1.736) |
| div_f64_n1048576 | 13.053 (0.843) | 13.390 (0.093) | 38.328 (1.478) |
| rem_f64_n1048576 | 12.438 (0.048) | 12.265 (0.105) | 38.250 (1.224) |
| pow_f64_n1048576 | 25.697 (0.037) | 29.135 (0.036) | 36.565 (1.355) |
| maximum_f64_n1048576 | 12.390 (0.062) | 12.307 (0.122) | 36.245 (1.404) |
| minimum_f64_n1048576 | 12.411 (0.065) | 12.370 (0.089) | 38.663 (2.108) |
| neg_f64_n1048576 | 8.721 (0.032) | 7.727 (0.051) | 35.149 (0.563) |
| abs_f64_n1048576 | 8.761 (0.018) | 7.861 (0.077) | 31.819 (0.707) |
| sign_f64_n1048576 | 8.932 (0.033) | 7.726 (0.057) | 36.587 (1.067) |
| conj_c64_n1048576 | 23.896 (0.119) | 23.898 (0.121) | 33.383 (1.222) |
| exp_f64_n1048576 | 9.389 (0.016) | 8.139 (0.048) | 29.995 (1.445) |
| expm1_f64_n1048576 | 10.306 (0.019) | 9.833 (0.045) | 34.701 (1.217) |
| log_f64_n1048576 | 12.152 (0.017) | 12.520 (0.059) | 31.966 (0.761) |
| log1p_f64_n1048576 | 12.142 (0.032) | 13.038 (0.037) | 32.758 (1.288) |
| erf_f64_n1048576 | 14.074 (0.028) | 14.335 (0.046) | 44.615 (2.036) |
| sin_f64_n1048576 | 10.729 (0.029) | 11.087 (0.074) | 37.869 (1.473) |
| cos_f64_n1048576 | 10.876 (0.042) | 11.122 (0.032) | 36.583 (1.851) |
| tanh_f64_n1048576 | 9.403 (0.042) | 8.187 (0.065) | 37.052 (0.933) |
| sqrt_f64_n1048576 | 9.177 (0.024) | 7.782 (0.048) | 34.892 (0.898) |
| rsqrt_f64_n1048576 | 9.078 (0.043) | 7.898 (0.058) | 39.236 (1.425) |
| compare_f64_n1048576 † | 7.473 (0.011) | 7.025 (0.024) | 33.154 (0.763) |
| where_select_f64_n1048576 | 13.553 (0.038) | 13.901 (0.084) | 40.845 (2.602) |
| clamp_f64_n1048576 | 31.553 (0.099) | 10.235 (0.034) | 35.936 (1.698) |
| reduce_sum_f64_n1048576 † | 14.676 (0.013) | 7.147 (0.015) | 72.003 (1.004) |
| reduce_prod_f64_n1048576 † | 14.657 (0.008) | 7.195 (0.006) | 68.699 (1.948) |
| reduce_max_f64_n1048576 † | 15.459 (0.004) | 7.263 (0.005) | 67.667 (5.845) |
| reduce_min_f64_n1048576 † | 15.462 (0.015) | 7.221 (0.003) | 67.965 (1.686) |
| reduce_sum_squares_f64_n1048576 | 14.518 (0.021) | unsupported | unsupported |
| reduce_mean_f64_n1048576 † | 20.497 (0.021) | 7.122 (0.006) | 68.431 (1.449) |
| scale_real_f64_n1048576 | 12.669 (0.034) | 9.454 (0.037) | 40.282 (1.325) |
| scale_complex_c64_n1048576 | 25.365 (0.143) | 24.335 (0.130) | 38.782 (2.000) |

## API-inclusive eager results

These values include eager dispatch through the `EagerTensor` API and any AD bookkeeping or output wrapping performed by the call.

| Case | tenferro-cuda-eager |
| --- | ---: |
| add_f64_n1048576 | 13.648 (0.376) |
| sub_f64_n1048576 | 12.897 (0.253) |
| mul_f64_n1048576 | 13.148 (0.350) |
| div_f64_n1048576 | 12.930 (0.186) |
| rem_f64_n1048576 | 12.455 (0.032) |
| pow_f64_n1048576 | 25.657 (0.026) |
| maximum_f64_n1048576 | 12.355 (0.033) |
| minimum_f64_n1048576 | 12.360 (0.068) |
| neg_f64_n1048576 | 8.678 (0.027) |
| abs_f64_n1048576 | 8.720 (0.048) |
| sign_f64_n1048576 | 8.905 (0.046) |
| conj_c64_n1048576 | 23.939 (0.132) |
| exp_f64_n1048576 | 9.334 (0.029) |
| expm1_f64_n1048576 | 10.227 (0.044) |
| log_f64_n1048576 | 12.095 (0.019) |
| log1p_f64_n1048576 | 12.080 (0.021) |
| erf_f64_n1048576 | 14.051 (0.050) |
| sin_f64_n1048576 | 10.676 (0.033) |
| cos_f64_n1048576 | 10.833 (0.035) |
| tanh_f64_n1048576 | 9.394 (0.028) |
| sqrt_f64_n1048576 | 9.158 (0.044) |
| rsqrt_f64_n1048576 | 9.064 (0.022) |
| compare_f64_n1048576 † | 7.412 (0.015) |
| where_select_f64_n1048576 | 13.579 (0.058) |
| clamp_f64_n1048576 | 44.805 (0.151) |
| reduce_sum_f64_n1048576 † | 14.619 (0.010) |
| reduce_prod_f64_n1048576 † | 14.558 (0.015) |
| reduce_max_f64_n1048576 † | 15.317 (0.005) |
| reduce_min_f64_n1048576 † | 15.320 (0.011) |
| reduce_sum_squares_f64_n1048576 | 14.453 (0.004) |
| reduce_mean_f64_n1048576 † | 20.343 (0.021) |
| scale_real_f64_n1048576 | 12.678 (0.037) |
| scale_complex_c64_n1048576 | 25.200 (0.130) |

## Sampling

| Case | Backend | Ops/sample | Samples | Median batch ms | Bytes/op | Copy ratio | Verification error/tolerance |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| abs_f64_n1048576 | jax-cuda | 32 | 15 | 1.018 | 16777216 | 0.356 | 0 |
| abs_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.252 | 16777216 | 1.441 | 0 |
| abs_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.280 | 16777216 | 1.293 | 0 |
| abs_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.279 | 16777216 | 1.299 | 0 |
| add_f64_n1048576 | jax-cuda | 32 | 15 | 1.001 | 25165824 | 0.543 | 0 |
| add_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.384 | 25165824 | 1.415 | 0 |
| add_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.417 | 25165824 | 1.302 | 0 |
| add_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.437 | 25165824 | 1.245 | 0 |
| clamp_f64_n1048576 | jax-cuda | 32 | 15 | 1.150 | 16777232 | 0.315 | 0 |
| clamp_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.328 | 16777232 | 1.107 | 0 |
| clamp_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 1.010 | 16777232 | 0.359 | 0 |
| clamp_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 1.434 | 16777232 | 0.253 | 0 |
| compare_f64_n1048576 | jax-cuda | 64 | 15 | 2.122 | 17825792 | 0.363 | 0 |
| compare_f64_n1048576 | pytorch-cuda | 64 | 15 | 0.450 | 17825792 | 1.713 | 0 |
| compare_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 1.913 | 17825792 | 1.610 | 0 |
| compare_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 1.897 | 17825792 | 1.623 | 0 |
| conj_c64_n1048576 | jax-cuda | 16 | 15 | 0.534 | 33554432 | 0.678 | 0 |
| conj_c64_n1048576 | pytorch-cuda | 16 | 15 | 0.382 | 33554432 | 0.948 | 0 |
| conj_c64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.382 | 33554432 | 0.948 | 0 |
| conj_c64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.383 | 33554432 | 0.946 | 0 |
| cos_f64_n1048576 | jax-cuda | 32 | 15 | 1.171 | 16777216 | 0.310 | 5.905e-08 |
| cos_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.356 | 16777216 | 1.018 | 5.905e-08 |
| cos_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.348 | 16777216 | 1.041 | 5.905e-08 |
| cos_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.347 | 16777216 | 1.045 | 5.905e-08 |
| div_f64_n1048576 | jax-cuda | 32 | 15 | 1.227 | 25165824 | 0.443 | 0 |
| div_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.428 | 25165824 | 1.269 | 0 |
| div_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.418 | 25165824 | 1.301 | 0 |
| div_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.414 | 25165824 | 1.314 | 0 |
| erf_f64_n1048576 | jax-cuda | 32 | 15 | 1.428 | 16777216 | 0.254 | 8.536e-08 |
| erf_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.459 | 16777216 | 0.790 | 8.536e-08 |
| erf_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.450 | 16777216 | 0.805 | 8.536e-08 |
| erf_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.450 | 16777216 | 0.806 | 8.536e-08 |
| exp_f64_n1048576 | jax-cuda | 32 | 15 | 0.960 | 16777216 | 0.378 | 1.093e-07 |
| exp_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.260 | 16777216 | 1.391 | 1.093e-07 |
| exp_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.300 | 16777216 | 1.206 | 1.093e-07 |
| exp_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.299 | 16777216 | 1.213 | 1.093e-07 |
| expm1_f64_n1048576 | jax-cuda | 32 | 15 | 1.110 | 16777216 | 0.326 | 7.39e-08 |
| expm1_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.315 | 16777216 | 1.152 | 7.39e-08 |
| expm1_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.330 | 16777216 | 1.099 | 7.39e-08 |
| expm1_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.327 | 16777216 | 1.107 | 7.39e-08 |
| log1p_f64_n1048576 | jax-cuda | 32 | 15 | 1.048 | 16777216 | 0.346 | 1.106e-07 |
| log1p_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.417 | 16777216 | 0.869 | 1.106e-07 |
| log1p_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.389 | 16777216 | 0.933 | 1.106e-07 |
| log1p_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.387 | 16777216 | 0.937 | 1.106e-07 |
| log_f64_n1048576 | jax-cuda | 32 | 15 | 1.023 | 16777216 | 0.354 | 4.308e-08 |
| log_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.401 | 16777216 | 0.905 | 4.308e-08 |
| log_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.389 | 16777216 | 0.932 | 4.308e-08 |
| log_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.387 | 16777216 | 0.936 | 4.308e-08 |
| maximum_f64_n1048576 | jax-cuda | 32 | 15 | 1.160 | 25165824 | 0.469 | 0 |
| maximum_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.394 | 25165824 | 1.380 | 0 |
| maximum_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.396 | 25165824 | 1.371 | 0 |
| maximum_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.395 | 25165824 | 1.375 | 0 |
| minimum_f64_n1048576 | jax-cuda | 32 | 15 | 1.237 | 25165824 | 0.439 | 0 |
| minimum_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.396 | 25165824 | 1.373 | 0 |
| minimum_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.397 | 25165824 | 1.369 | 0 |
| minimum_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.396 | 25165824 | 1.374 | 0 |
| mul_f64_n1048576 | jax-cuda | 32 | 15 | 1.287 | 25165824 | 0.422 | 0 |
| mul_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.388 | 25165824 | 1.399 | 0 |
| mul_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.427 | 25165824 | 1.274 | 0 |
| mul_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.421 | 25165824 | 1.292 | 0 |
| neg_f64_n1048576 | jax-cuda | 32 | 15 | 1.125 | 16777216 | 0.322 | 0 |
| neg_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.247 | 16777216 | 1.466 | 0 |
| neg_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.279 | 16777216 | 1.299 | 0 |
| neg_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.278 | 16777216 | 1.305 | 0 |
| pow_f64_n1048576 | jax-cuda | 32 | 15 | 1.170 | 25165824 | 0.465 | 1.48e-07 |
| pow_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.932 | 25165824 | 0.583 | 1.48e-07 |
| pow_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.822 | 25165824 | 0.661 | 1.48e-07 |
| pow_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.821 | 25165824 | 0.662 | 1.48e-07 |
| reduce_max_f64_n1048576 | jax-cuda | 64 | 15 | 4.331 | 8396800 | 0.084 | 0 |
| reduce_max_f64_n1048576 | pytorch-cuda | 512 | 15 | 3.719 | 8396800 | 0.780 | 0 |
| reduce_max_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.958 | 8396800 | 0.367 | 0 |
| reduce_max_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.921 | 8396800 | 0.370 | 0 |
| reduce_mean_f64_n1048576 | jax-cuda | 32 | 15 | 2.190 | 8396800 | 0.083 | 6.5e-09 |
| reduce_mean_f64_n1048576 | pytorch-cuda | 512 | 15 | 3.646 | 8396800 | 0.796 | 3.9e-09 |
| reduce_mean_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 2.624 | 8396800 | 0.277 | 3.894e-09 |
| reduce_mean_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 2.604 | 8396800 | 0.279 | 3.894e-09 |
| reduce_min_f64_n1048576 | jax-cuda | 32 | 15 | 2.175 | 8396800 | 0.083 | 0 |
| reduce_min_f64_n1048576 | pytorch-cuda | 512 | 15 | 3.697 | 8396800 | 0.785 | 0 |
| reduce_min_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.958 | 8396800 | 0.367 | 0 |
| reduce_min_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.922 | 8396800 | 0.370 | 0 |
| reduce_prod_f64_n1048576 | jax-cuda | 32 | 15 | 2.198 | 8396800 | 0.083 | 4.436e-06 |
| reduce_prod_f64_n1048576 | pytorch-cuda | 512 | 15 | 3.684 | 8396800 | 0.788 | 4.216e-06 |
| reduce_prod_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.752 | 8396800 | 0.387 | 4.438e-06 |
| reduce_prod_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.727 | 8396800 | 0.389 | 4.438e-06 |
| reduce_sum_f64_n1048576 | jax-cuda | 32 | 15 | 2.304 | 8396800 | 0.079 | 4.449e-06 |
| reduce_sum_f64_n1048576 | pytorch-cuda | 512 | 15 | 3.659 | 8396800 | 0.793 | 2.961e-06 |
| reduce_sum_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.757 | 8396800 | 0.386 | 3.305e-06 |
| reduce_sum_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.743 | 8396800 | 0.388 | 3.305e-06 |
| reduce_sum_squares_f64_n1048576 | jax-cuda | — | — | — | 8396800 | unavailable | No equivalent single axis-wise sum-of-squares API; multiplying then reducing is not used as a synthetic reference arm. |
| reduce_sum_squares_f64_n1048576 | pytorch-cuda | — | — | — | 8396800 | unavailable | No equivalent single axis-wise sum-of-squares API; multiplying then reducing is not used as a synthetic reference arm. |
| reduce_sum_squares_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.717 | 8396800 | 0.390 | 4.939e-07 |
| reduce_sum_squares_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.700 | 8396800 | 0.392 | 4.939e-07 |
| rem_f64_n1048576 | jax-cuda | 32 | 15 | 1.224 | 25165824 | 0.444 | 0 |
| rem_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.392 | 25165824 | 1.385 | 0 |
| rem_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.398 | 25165824 | 1.366 | 0 |
| rem_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.399 | 25165824 | 1.364 | 0 |
| rsqrt_f64_n1048576 | jax-cuda | 32 | 15 | 1.256 | 16777216 | 0.289 | 6.504e-08 |
| rsqrt_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.253 | 16777216 | 1.434 | 6.504e-08 |
| rsqrt_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.291 | 16777216 | 1.247 | 6.504e-08 |
| rsqrt_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.290 | 16777216 | 1.249 | 6.504e-08 |
| scale_complex_c64_n1048576 | jax-cuda | 16 | 15 | 0.621 | 33554448 | 0.584 | 4.129e-08 |
| scale_complex_c64_n1048576 | pytorch-cuda | 16 | 15 | 0.389 | 33554448 | 0.931 | 0 |
| scale_complex_c64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.406 | 33554448 | 0.893 | 4.129e-08 |
| scale_complex_c64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.403 | 33554448 | 0.899 | 4.129e-08 |
| scale_real_f64_n1048576 | jax-cuda | 32 | 15 | 1.289 | 16777224 | 0.281 | 0 |
| scale_real_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.303 | 16777224 | 1.198 | 0 |
| scale_real_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.405 | 16777224 | 0.894 | 0 |
| scale_real_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.406 | 16777224 | 0.893 | 0 |
| sign_f64_n1048576 | jax-cuda | 32 | 15 | 1.171 | 16777216 | 0.310 | 0 |
| sign_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.247 | 16777216 | 1.466 | 0 |
| sign_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.286 | 16777216 | 1.268 | 0 |
| sign_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.285 | 16777216 | 1.272 | 0 |
| sin_f64_n1048576 | jax-cuda | 32 | 15 | 1.212 | 16777216 | 0.299 | 4.153e-08 |
| sin_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.355 | 16777216 | 1.021 | 4.153e-08 |
| sin_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.343 | 16777216 | 1.056 | 4.153e-08 |
| sin_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.342 | 16777216 | 1.061 | 4.153e-08 |
| sqrt_f64_n1048576 | jax-cuda | 32 | 15 | 1.117 | 16777216 | 0.325 | 0 |
| sqrt_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.249 | 16777216 | 1.455 | 0 |
| sqrt_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.294 | 16777216 | 1.234 | 0 |
| sqrt_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.293 | 16777216 | 1.237 | 0 |
| sub_f64_n1048576 | jax-cuda | 32 | 15 | 1.136 | 25165824 | 0.478 | 0 |
| sub_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.392 | 25165824 | 1.387 | 0 |
| sub_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.437 | 25165824 | 1.244 | 0 |
| sub_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.413 | 25165824 | 1.317 | 0 |
| tanh_f64_n1048576 | jax-cuda | 32 | 15 | 1.186 | 16777216 | 0.306 | 4.437e-08 |
| tanh_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.262 | 16777216 | 1.383 | 4.437e-08 |
| tanh_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.301 | 16777216 | 1.204 | 4.437e-08 |
| tanh_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.301 | 16777216 | 1.205 | 4.437e-08 |
| where_select_f64_n1048576 | jax-cuda | 32 | 15 | 1.307 | 26214400 | 0.433 | 0 |
| where_select_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.445 | 26214400 | 1.273 | 0 |
| where_select_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.434 | 26214400 | 1.306 | 0 |
| where_select_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.435 | 26214400 | 1.303 | 0 |

## Run metadata

```yaml
schema_version: 1
target_profile: nvidia-gpu
suite_id: gpu/isolated_ops
suite_file: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/data/results/nvidia-gpu/gpu/routine_selection/20261205_082855/gpu_isolated_ops.yaml
timestamp: '2026-12-05T08:28:55+00:00'
tenferro_rs:
  path: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/extern/tenferro-rs
  commit: d87a554ba64117525dd5c2415b373f8ebd09891c
  dirty: false
  features:
  - cuda
  resolved_path: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/extern/tenferro-rs
harness:
  path: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark
  commit: a06aae31dd2072902dd4f8fa6c110acbec87b6ae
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
  cpu: AMD EPYC 9374F 32-Core Processor
  logical_cpus: 128
  power:
    cpufreq_boost: '1'
    governor: schedutil
    scaling_max_freq_khz: '3850000'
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
  hostname: 6249bcc348aa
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
    GPU_RUNTIME_SHA256: b55777dcb9412c9001364a87494a1beeb7eb5ffba8244152a467d6fcdbfa729b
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
  device_uuid: GPU-16a255f1-c6ae-432a-2cc4-39eaba54dda4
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
  - 0.090617
  - 0.091799
  - 0.090266
  - 0.090927
  - 0.091959
  - 0.09253
  - 0.090277
  - 0.09222
  - 0.090597
  - 0.090546
  - 0.091689
  - 0.090006
  - 0.090036
  - 0.090017
  - 0.090487
  median_ms: 0.090597
  bytes_per_second: 1481480932039.6924
  torch_version: 2.11.0+cu128
  cuda_version: '12.8'
  timestamp: '2026-12-05T08:40:22.300753+00:00'
gpu_assignment:
  role: benchmark
  physical_device_index: 0
  device_uuid: GPU-16a255f1-c6ae-432a-2cc4-39eaba54dda4
  cuda_visible_devices: GPU-16a255f1-c6ae-432a-2cc4-39eaba54dda4
  process_device_ordinal: 0
  verification_only: false
collection:
  command: BENCHMARK_TARGET_PROFILE=nvidia-gpu GPU_BENCH_DEVICE=0 BENCH_RUNS=15 BENCH_WARMUPS=3
    ./scripts/run_gpu_public_api.sh isolated_ops
  devcontainer_config: .devcontainer/cuda/devcontainer.json
  expected_cases: 33
  selected_cases: 33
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
    data/results/nvidia-gpu/gpu/isolated_ops/20261205_082855/fixtures/manifest.json: 2fac9150044c06526d293df21bf67d626eeab8bffea134d443f55bee346f38dd
    target/release/benchmark_gpu_public_api: 4cf015533d68708ba7f0928eb49a6d8968875a5e9e2f7cea1e5ee3a50840fca2
  reference_numpy_version: 2.4.2
  measurement_cpu:
    policy: 'disabled (GPU_BENCH_CPU_SELECT unset): arms run on the allocation unpinned'
    arms:
      jax-cuda:
        arm: jax-cuda
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-05T08:40:51Z'
      pytorch-cuda:
        arm: pytorch-cuda
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-05T08:40:38Z'
      tenferro-cuda-direct:
        arm: tenferro-cuda-direct
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-05T08:40:28Z'
      tenferro-cuda-eager:
        arm: tenferro-cuda-eager
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-05T08:40:31Z'
  compile:
    case_wall_seconds: 21.115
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
| add_f64_n1048576 | tenferro-cuda-direct | add_f64_n1048576 untimed 132.1 ms is 2087% of the 6.3 ms timed region (budget 20%) |
| sub_f64_n1048576 | tenferro-cuda-direct | sub_f64_n1048576 untimed 68.2 ms is 1054% of the 6.5 ms timed region (budget 20%) |
| mul_f64_n1048576 | tenferro-cuda-direct | mul_f64_n1048576 untimed 76.2 ms is 1192% of the 6.4 ms timed region (budget 20%) |
| div_f64_n1048576 | tenferro-cuda-direct | div_f64_n1048576 untimed 76.7 ms is 1203% of the 6.4 ms timed region (budget 20%) |
| rem_f64_n1048576 | tenferro-cuda-direct | rem_f64_n1048576 untimed 78.3 ms is 1311% of the 6.0 ms timed region (budget 20%) |
| pow_f64_n1048576 | tenferro-cuda-direct | pow_f64_n1048576 untimed 64.6 ms is 524% of the 12.3 ms timed region (budget 20%) |
| maximum_f64_n1048576 | tenferro-cuda-direct | maximum_f64_n1048576 untimed 72.9 ms is 1227% of the 5.9 ms timed region (budget 20%) |
| minimum_f64_n1048576 | tenferro-cuda-direct | minimum_f64_n1048576 untimed 72.8 ms is 1223% of the 6.0 ms timed region (budget 20%) |
| neg_f64_n1048576 | tenferro-cuda-direct | neg_f64_n1048576 untimed 65.6 ms is 1565% of the 4.2 ms timed region (budget 20%) |
| abs_f64_n1048576 | tenferro-cuda-direct | abs_f64_n1048576 untimed 63.9 ms is 1517% of the 4.2 ms timed region (budget 20%) |
| sign_f64_n1048576 | tenferro-cuda-direct | sign_f64_n1048576 untimed 57.6 ms is 1342% of the 4.3 ms timed region (budget 20%) |
| conj_c64_n1048576 | tenferro-cuda-direct | conj_c64_n1048576 untimed 83.4 ms is 1455% of the 5.7 ms timed region (budget 20%) |
| exp_f64_n1048576 | tenferro-cuda-direct | exp_f64_n1048576 untimed 66.8 ms is 1481% of the 4.5 ms timed region (budget 20%) |
| expm1_f64_n1048576 | tenferro-cuda-direct | expm1_f64_n1048576 untimed 56.8 ms is 1149% of the 4.9 ms timed region (budget 20%) |
| log_f64_n1048576 | tenferro-cuda-direct | log_f64_n1048576 untimed 56.3 ms is 966% of the 5.8 ms timed region (budget 20%) |
| log1p_f64_n1048576 | tenferro-cuda-direct | log1p_f64_n1048576 untimed 59.8 ms is 1026% of the 5.8 ms timed region (budget 20%) |
| erf_f64_n1048576 | tenferro-cuda-direct | erf_f64_n1048576 untimed 65.3 ms is 966% of the 6.8 ms timed region (budget 20%) |
| sin_f64_n1048576 | tenferro-cuda-direct | sin_f64_n1048576 untimed 56.0 ms is 1088% of the 5.1 ms timed region (budget 20%) |
| cos_f64_n1048576 | tenferro-cuda-direct | cos_f64_n1048576 untimed 56.3 ms is 1078% of the 5.2 ms timed region (budget 20%) |
| tanh_f64_n1048576 | tenferro-cuda-direct | tanh_f64_n1048576 untimed 59.0 ms is 1308% of the 4.5 ms timed region (budget 20%) |
| sqrt_f64_n1048576 | tenferro-cuda-direct | sqrt_f64_n1048576 untimed 55.8 ms is 1267% of the 4.4 ms timed region (budget 20%) |
| rsqrt_f64_n1048576 | tenferro-cuda-direct | rsqrt_f64_n1048576 untimed 61.3 ms is 1407% of the 4.4 ms timed region (budget 20%) |
| compare_f64_n1048576 | tenferro-cuda-direct | compare_f64_n1048576 untimed 41.6 ms is 145% of the 28.7 ms timed region (budget 20%) |
| where_select_f64_n1048576 | tenferro-cuda-direct | where_select_f64_n1048576 untimed 67.1 ms is 1032% of the 6.5 ms timed region (budget 20%) |
| clamp_f64_n1048576 | tenferro-cuda-direct | clamp_f64_n1048576 untimed 74.0 ms is 489% of the 15.1 ms timed region (budget 20%) |
| reduce_sum_f64_n1048576 | tenferro-cuda-direct | reduce_sum_f64_n1048576 untimed 12.7 ms is 23% of the 56.4 ms timed region (budget 20%) |
| reduce_prod_f64_n1048576 | tenferro-cuda-direct | reduce_prod_f64_n1048576 untimed 12.4 ms is 22% of the 56.3 ms timed region (budget 20%) |
| reduce_max_f64_n1048576 | tenferro-cuda-direct | reduce_max_f64_n1048576 untimed 12.0 ms is 20% of the 59.4 ms timed region (budget 20%) |
| reduce_min_f64_n1048576 | tenferro-cuda-direct | reduce_min_f64_n1048576 untimed 12.1 ms is 20% of the 59.4 ms timed region (budget 20%) |
| reduce_sum_squares_f64_n1048576 | tenferro-cuda-direct | reduce_sum_squares_f64_n1048576 untimed 11.6 ms is 21% of the 55.7 ms timed region (budget 20%) |
| reduce_mean_f64_n1048576 | tenferro-cuda-direct | reduce_mean_f64_n1048576 untimed 8.4 ms is 21% of the 39.4 ms timed region (budget 20%) |
| scale_real_f64_n1048576 | tenferro-cuda-direct | scale_real_f64_n1048576 untimed 61.1 ms is 1005% of the 6.1 ms timed region (budget 20%) |
| scale_complex_c64_n1048576 | tenferro-cuda-direct | scale_complex_c64_n1048576 untimed 90.0 ms is 1479% of the 6.1 ms timed region (budget 20%) |
| add_f64_n1048576 | tenferro-cuda-eager | add_f64_n1048576 untimed 125.2 ms is 1917% of the 6.5 ms timed region (budget 20%) |
| sub_f64_n1048576 | tenferro-cuda-eager | sub_f64_n1048576 untimed 67.5 ms is 1081% of the 6.2 ms timed region (budget 20%) |
| mul_f64_n1048576 | tenferro-cuda-eager | mul_f64_n1048576 untimed 58.5 ms is 928% of the 6.3 ms timed region (budget 20%) |
| div_f64_n1048576 | tenferro-cuda-eager | div_f64_n1048576 untimed 61.2 ms is 980% of the 6.2 ms timed region (budget 20%) |
| rem_f64_n1048576 | tenferro-cuda-eager | rem_f64_n1048576 untimed 68.4 ms is 1144% of the 6.0 ms timed region (budget 20%) |
| pow_f64_n1048576 | tenferro-cuda-eager | pow_f64_n1048576 untimed 66.6 ms is 540% of the 12.3 ms timed region (budget 20%) |
| maximum_f64_n1048576 | tenferro-cuda-eager | maximum_f64_n1048576 untimed 58.7 ms is 990% of the 5.9 ms timed region (budget 20%) |
| minimum_f64_n1048576 | tenferro-cuda-eager | minimum_f64_n1048576 untimed 60.7 ms is 1021% of the 5.9 ms timed region (budget 20%) |
| neg_f64_n1048576 | tenferro-cuda-eager | neg_f64_n1048576 untimed 54.7 ms is 1312% of the 4.2 ms timed region (budget 20%) |
| abs_f64_n1048576 | tenferro-cuda-eager | abs_f64_n1048576 untimed 56.9 ms is 1357% of the 4.2 ms timed region (budget 20%) |
| sign_f64_n1048576 | tenferro-cuda-eager | sign_f64_n1048576 untimed 66.4 ms is 1553% of the 4.3 ms timed region (budget 20%) |
| conj_c64_n1048576 | tenferro-cuda-eager | conj_c64_n1048576 untimed 90.2 ms is 1570% of the 5.7 ms timed region (budget 20%) |
| exp_f64_n1048576 | tenferro-cuda-eager | exp_f64_n1048576 untimed 65.1 ms is 1454% of the 4.5 ms timed region (budget 20%) |
| expm1_f64_n1048576 | tenferro-cuda-eager | expm1_f64_n1048576 untimed 58.3 ms is 1188% of the 4.9 ms timed region (budget 20%) |
| log_f64_n1048576 | tenferro-cuda-eager | log_f64_n1048576 untimed 57.5 ms is 990% of the 5.8 ms timed region (budget 20%) |
| log1p_f64_n1048576 | tenferro-cuda-eager | log1p_f64_n1048576 untimed 60.3 ms is 1038% of the 5.8 ms timed region (budget 20%) |
| erf_f64_n1048576 | tenferro-cuda-eager | erf_f64_n1048576 untimed 66.2 ms is 982% of the 6.7 ms timed region (budget 20%) |
| sin_f64_n1048576 | tenferro-cuda-eager | sin_f64_n1048576 untimed 57.3 ms is 1118% of the 5.1 ms timed region (budget 20%) |
| cos_f64_n1048576 | tenferro-cuda-eager | cos_f64_n1048576 untimed 57.3 ms is 1100% of the 5.2 ms timed region (budget 20%) |
| tanh_f64_n1048576 | tenferro-cuda-eager | tanh_f64_n1048576 untimed 60.2 ms is 1335% of the 4.5 ms timed region (budget 20%) |
| sqrt_f64_n1048576 | tenferro-cuda-eager | sqrt_f64_n1048576 untimed 56.7 ms is 1291% of the 4.4 ms timed region (budget 20%) |
| rsqrt_f64_n1048576 | tenferro-cuda-eager | rsqrt_f64_n1048576 untimed 62.5 ms is 1437% of the 4.3 ms timed region (budget 20%) |
| compare_f64_n1048576 | tenferro-cuda-eager | compare_f64_n1048576 untimed 42.4 ms is 149% of the 28.4 ms timed region (budget 20%) |
| where_select_f64_n1048576 | tenferro-cuda-eager | where_select_f64_n1048576 untimed 68.5 ms is 1049% of the 6.5 ms timed region (budget 20%) |
| clamp_f64_n1048576 | tenferro-cuda-eager | clamp_f64_n1048576 untimed 57.5 ms is 267% of the 21.5 ms timed region (budget 20%) |
| reduce_sum_f64_n1048576 | tenferro-cuda-eager | reduce_sum_f64_n1048576 untimed 13.1 ms is 23% of the 56.1 ms timed region (budget 20%) |
| reduce_prod_f64_n1048576 | tenferro-cuda-eager | reduce_prod_f64_n1048576 untimed 12.7 ms is 23% of the 55.9 ms timed region (budget 20%) |
| reduce_max_f64_n1048576 | tenferro-cuda-eager | reduce_max_f64_n1048576 untimed 12.5 ms is 21% of the 58.8 ms timed region (budget 20%) |
| reduce_min_f64_n1048576 | tenferro-cuda-eager | reduce_min_f64_n1048576 untimed 12.4 ms is 21% of the 58.8 ms timed region (budget 20%) |
| reduce_sum_squares_f64_n1048576 | tenferro-cuda-eager | reduce_sum_squares_f64_n1048576 untimed 12.0 ms is 22% of the 55.5 ms timed region (budget 20%) |
| reduce_mean_f64_n1048576 | tenferro-cuda-eager | reduce_mean_f64_n1048576 untimed 8.7 ms is 22% of the 39.1 ms timed region (budget 20%) |
| scale_real_f64_n1048576 | tenferro-cuda-eager | scale_real_f64_n1048576 untimed 56.8 ms is 934% of the 6.1 ms timed region (budget 20%) |
| scale_complex_c64_n1048576 | tenferro-cuda-eager | scale_complex_c64_n1048576 untimed 90.0 ms is 1488% of the 6.0 ms timed region (budget 20%) |
| add_f64_n1048576 | pytorch-cuda | add_f64_n1048576 untimed 852.4 ms is 14784% of the 5.8 ms timed region (budget 20%) |
| sub_f64_n1048576 | pytorch-cuda | sub_f64_n1048576 untimed 707.2 ms is 12032% of the 5.9 ms timed region (budget 20%) |
| mul_f64_n1048576 | pytorch-cuda | mul_f64_n1048576 untimed 665.3 ms is 11406% of the 5.8 ms timed region (budget 20%) |
| div_f64_n1048576 | pytorch-cuda | div_f64_n1048576 untimed 668.3 ms is 10397% of the 6.4 ms timed region (budget 20%) |
| rem_f64_n1048576 | pytorch-cuda | rem_f64_n1048576 untimed 224.6 ms is 3802% of the 5.9 ms timed region (budget 20%) |
| pow_f64_n1048576 | pytorch-cuda | pow_f64_n1048576 untimed 73.9 ms is 529% of the 14.0 ms timed region (budget 20%) |
| maximum_f64_n1048576 | pytorch-cuda | maximum_f64_n1048576 untimed 57.3 ms is 970% of the 5.9 ms timed region (budget 20%) |
| minimum_f64_n1048576 | pytorch-cuda | minimum_f64_n1048576 untimed 39.1 ms is 659% of the 5.9 ms timed region (budget 20%) |
| neg_f64_n1048576 | pytorch-cuda | neg_f64_n1048576 untimed 45.9 ms is 1238% of the 3.7 ms timed region (budget 20%) |
| abs_f64_n1048576 | pytorch-cuda | abs_f64_n1048576 untimed 51.2 ms is 1355% of the 3.8 ms timed region (budget 20%) |
| sign_f64_n1048576 | pytorch-cuda | sign_f64_n1048576 untimed 48.4 ms is 1304% of the 3.7 ms timed region (budget 20%) |
| conj_c64_n1048576 | pytorch-cuda | conj_c64_n1048576 untimed 66.6 ms is 1161% of the 5.7 ms timed region (budget 20%) |
| exp_f64_n1048576 | pytorch-cuda | exp_f64_n1048576 untimed 47.3 ms is 1208% of the 3.9 ms timed region (budget 20%) |
| expm1_f64_n1048576 | pytorch-cuda | expm1_f64_n1048576 untimed 50.3 ms is 1066% of the 4.7 ms timed region (budget 20%) |
| log_f64_n1048576 | pytorch-cuda | log_f64_n1048576 untimed 51.8 ms is 861% of the 6.0 ms timed region (budget 20%) |
| log1p_f64_n1048576 | pytorch-cuda | log1p_f64_n1048576 untimed 49.1 ms is 784% of the 6.3 ms timed region (budget 20%) |
| erf_f64_n1048576 | pytorch-cuda | erf_f64_n1048576 untimed 54.2 ms is 788% of the 6.9 ms timed region (budget 20%) |
| sin_f64_n1048576 | pytorch-cuda | sin_f64_n1048576 untimed 50.8 ms is 954% of the 5.3 ms timed region (budget 20%) |
| cos_f64_n1048576 | pytorch-cuda | cos_f64_n1048576 untimed 51.4 ms is 963% of the 5.3 ms timed region (budget 20%) |
| tanh_f64_n1048576 | pytorch-cuda | tanh_f64_n1048576 untimed 43.4 ms is 1103% of the 3.9 ms timed region (budget 20%) |
| sqrt_f64_n1048576 | pytorch-cuda | sqrt_f64_n1048576 untimed 44.9 ms is 1202% of the 3.7 ms timed region (budget 20%) |
| rsqrt_f64_n1048576 | pytorch-cuda | rsqrt_f64_n1048576 untimed 48.2 ms is 1270% of the 3.8 ms timed region (budget 20%) |
| compare_f64_n1048576 | pytorch-cuda | compare_f64_n1048576 untimed 45.7 ms is 677% of the 6.7 ms timed region (budget 20%) |
| where_select_f64_n1048576 | pytorch-cuda | where_select_f64_n1048576 untimed 64.6 ms is 969% of the 6.7 ms timed region (budget 20%) |
| clamp_f64_n1048576 | pytorch-cuda | clamp_f64_n1048576 untimed 44.2 ms is 900% of the 4.9 ms timed region (budget 20%) |
| reduce_sum_f64_n1048576 | pytorch-cuda | reduce_sum_f64_n1048576 untimed 27.6 ms is 50% of the 54.9 ms timed region (budget 20%) |
| reduce_prod_f64_n1048576 | pytorch-cuda | reduce_prod_f64_n1048576 untimed 19.6 ms is 36% of the 55.2 ms timed region (budget 20%) |
| reduce_max_f64_n1048576 | pytorch-cuda | reduce_max_f64_n1048576 untimed 20.5 ms is 37% of the 55.8 ms timed region (budget 20%) |
| reduce_min_f64_n1048576 | pytorch-cuda | reduce_min_f64_n1048576 untimed 20.9 ms is 38% of the 55.5 ms timed region (budget 20%) |
| reduce_mean_f64_n1048576 | pytorch-cuda | reduce_mean_f64_n1048576 untimed 21.8 ms is 40% of the 54.7 ms timed region (budget 20%) |
| scale_real_f64_n1048576 | pytorch-cuda | scale_real_f64_n1048576 untimed 49.8 ms is 1098% of the 4.5 ms timed region (budget 20%) |
| scale_complex_c64_n1048576 | pytorch-cuda | scale_complex_c64_n1048576 untimed 85.2 ms is 1458% of the 5.8 ms timed region (budget 20%) |
| add_f64_n1048576 | jax-cuda | add_f64_n1048576 untimed 1109.2 ms is 7403% of the 15.0 ms timed region (budget 20%) |
| sub_f64_n1048576 | jax-cuda | sub_f64_n1048576 untimed 834.1 ms is 4834% of the 17.3 ms timed region (budget 20%) |
| mul_f64_n1048576 | jax-cuda | mul_f64_n1048576 untimed 231.1 ms is 1201% of the 19.2 ms timed region (budget 20%) |
| div_f64_n1048576 | jax-cuda | div_f64_n1048576 untimed 659.2 ms is 3579% of the 18.4 ms timed region (budget 20%) |
| rem_f64_n1048576 | jax-cuda | rem_f64_n1048576 untimed 781.1 ms is 4272% of the 18.3 ms timed region (budget 20%) |
| pow_f64_n1048576 | jax-cuda | pow_f64_n1048576 untimed 125.5 ms is 720% of the 17.4 ms timed region (budget 20%) |
| maximum_f64_n1048576 | jax-cuda | maximum_f64_n1048576 untimed 605.3 ms is 3485% of the 17.4 ms timed region (budget 20%) |
| minimum_f64_n1048576 | jax-cuda | minimum_f64_n1048576 untimed 219.2 ms is 1184% of the 18.5 ms timed region (budget 20%) |
| neg_f64_n1048576 | jax-cuda | neg_f64_n1048576 untimed 544.7 ms is 3229% of the 16.9 ms timed region (budget 20%) |
| abs_f64_n1048576 | jax-cuda | abs_f64_n1048576 untimed 634.0 ms is 4161% of the 15.2 ms timed region (budget 20%) |
| sign_f64_n1048576 | jax-cuda | sign_f64_n1048576 untimed 655.8 ms is 3724% of the 17.6 ms timed region (budget 20%) |
| conj_c64_n1048576 | jax-cuda | conj_c64_n1048576 untimed 562.9 ms is 7022% of the 8.0 ms timed region (budget 20%) |
| exp_f64_n1048576 | jax-cuda | exp_f64_n1048576 untimed 114.0 ms is 795% of the 14.3 ms timed region (budget 20%) |
| expm1_f64_n1048576 | jax-cuda | expm1_f64_n1048576 untimed 118.6 ms is 708% of the 16.8 ms timed region (budget 20%) |
| log_f64_n1048576 | jax-cuda | log_f64_n1048576 untimed 122.5 ms is 797% of the 15.4 ms timed region (budget 20%) |
| log1p_f64_n1048576 | jax-cuda | log1p_f64_n1048576 untimed 129.5 ms is 818% of the 15.8 ms timed region (budget 20%) |
| erf_f64_n1048576 | jax-cuda | erf_f64_n1048576 untimed 117.4 ms is 545% of the 21.6 ms timed region (budget 20%) |
| sin_f64_n1048576 | jax-cuda | sin_f64_n1048576 untimed 148.3 ms is 819% of the 18.1 ms timed region (budget 20%) |
| cos_f64_n1048576 | jax-cuda | cos_f64_n1048576 untimed 145.2 ms is 825% of the 17.6 ms timed region (budget 20%) |
| tanh_f64_n1048576 | jax-cuda | tanh_f64_n1048576 untimed 112.0 ms is 628% of the 17.8 ms timed region (budget 20%) |
| sqrt_f64_n1048576 | jax-cuda | sqrt_f64_n1048576 untimed 109.7 ms is 658% of the 16.7 ms timed region (budget 20%) |
| rsqrt_f64_n1048576 | jax-cuda | rsqrt_f64_n1048576 untimed 101.4 ms is 535% of the 19.0 ms timed region (budget 20%) |
| compare_f64_n1048576 | jax-cuda | compare_f64_n1048576 untimed 92.3 ms is 292% of the 31.6 ms timed region (budget 20%) |
| where_select_f64_n1048576 | jax-cuda | where_select_f64_n1048576 untimed 105.4 ms is 489% of the 21.6 ms timed region (budget 20%) |
| clamp_f64_n1048576 | jax-cuda | clamp_f64_n1048576 untimed 83.2 ms is 480% of the 17.3 ms timed region (budget 20%) |
| reduce_sum_f64_n1048576 | jax-cuda | reduce_sum_f64_n1048576 untimed 163.6 ms is 472% of the 34.7 ms timed region (budget 20%) |
| reduce_prod_f64_n1048576 | jax-cuda | reduce_prod_f64_n1048576 untimed 172.0 ms is 520% of the 33.1 ms timed region (budget 20%) |
| reduce_max_f64_n1048576 | jax-cuda | reduce_max_f64_n1048576 untimed 229.7 ms is 376% of the 61.2 ms timed region (budget 20%) |
| reduce_min_f64_n1048576 | jax-cuda | reduce_min_f64_n1048576 untimed 87.5 ms is 266% of the 32.9 ms timed region (budget 20%) |
| reduce_mean_f64_n1048576 | jax-cuda | reduce_mean_f64_n1048576 untimed 83.5 ms is 267% of the 31.3 ms timed region (budget 20%) |
| scale_real_f64_n1048576 | jax-cuda | scale_real_f64_n1048576 untimed 757.2 ms is 3928% of the 19.3 ms timed region (budget 20%) |
| scale_complex_c64_n1048576 | jax-cuda | scale_complex_c64_n1048576 untimed 911.8 ms is 9840% of the 9.3 ms timed region (budget 20%) |
