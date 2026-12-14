# gpu/isolated_ops: CUDA public API benchmark

Measured cells: **130**. Unsupported cells: **2**, including **0** numerically verified but timing-excluded cells. Unsupported cells do not count as measured coverage.

Logical traffic: this run measured a plain device copy of 67108864 bytes at **1449.9 GB/s** on this device. Every record carries the logical bytes the case must move per operation and the ratio of the case's implied rate to that copy rate, in the sampling table below. Logical bytes are the declared array sizes, not device DRAM traffic: a case whose operands stay in cache moves less DRAM than its arrays suggest, so a ratio above 1 is recorded, not rejected.

Raw run: `data/results/nvidia-gpu/gpu/isolated_ops/20261212_082447/`.

Isolated public APIs and explicit unsupported timing contracts. Issue 155.

This run did not compile: no NVRTC module was built in any of its arms. That describes this run only, and does not show that the CUDA artifact cache was warm.

Values are median (IQR) **µs per operation**. Samples time batches of declared operations plus device synchronization; retained output memory is limited to 256 MiB. Batch counts and raw durations are preserved in JSONL.

Cases marked † (**6** of 33) were sampled with a different number of operations per sample on different arms (see Ops/sample in the sampling table). Each value is still per operation, but the arms amortise launch and synchronization over different batch sizes, so a ratio between their columns is approximate and is not presented as a like-for-like comparison.

Setup, input transfers, library/plan initialization, JIT compilation, validation downloads and output destruction are outside timing. Intrinsic output allocation is inside timing; output-reuse rows instead use preallocated destinations across samples. Accumulating destinations are restored from prepared GPU seeds and synchronized before every batch clock, including initialization and calibration. Direct and eager each use one entered session across samples; direct FFT uses cached `FftExecutor`. JAX eager and compiled JIT are separate arms.

All measured output elements are checked against independently generated NumPy/SciPy reference results before and after sampling. Unsupported rows include unavailable APIs and APIs whose internal setup cannot be excluded; these are not performance measurements. Short batches limited by output memory remain identifiable in the sampling table.

| Case | tenferro-cuda-direct | pytorch-cuda | jax-cuda |
| --- | ---: | ---: | ---: |
| add_f64_n1048576 | 13.927 (1.053) | 12.040 (0.125) | 49.171 (1.652) |
| sub_f64_n1048576 | 14.249 (0.222) | 12.289 (0.291) | 48.792 (1.765) |
| mul_f64_n1048576 | 13.991 (0.505) | 12.382 (0.174) | 47.675 (1.195) |
| div_f64_n1048576 | 13.821 (0.707) | 13.206 (0.212) | 45.164 (1.705) |
| rem_f64_n1048576 | 12.684 (0.078) | 12.077 (0.164) | 44.799 (0.824) |
| pow_f64_n1048576 | 25.856 (0.050) | 29.289 (0.275) | 47.516 (1.939) |
| maximum_f64_n1048576 | 12.629 (0.061) | 12.255 (0.141) | 48.500 (1.750) |
| minimum_f64_n1048576 | 12.621 (0.092) | 12.144 (0.268) | 48.590 (1.833) |
| neg_f64_n1048576 | 8.809 (0.052) | 7.924 (0.087) | 46.543 (1.167) |
| abs_f64_n1048576 | 8.867 (0.028) | 7.990 (0.077) | 44.014 (1.317) |
| sign_f64_n1048576 | 9.013 (0.060) | 7.869 (0.095) | 43.529 (1.219) |
| conj_c64_n1048576 | 23.963 (0.148) | 24.077 (0.157) | 42.951 (2.390) |
| exp_f64_n1048576 | 9.475 (0.016) | 8.204 (0.129) | 44.093 (1.803) |
| expm1_f64_n1048576 | 10.346 (0.048) | 9.880 (0.149) | 44.556 (0.638) |
| log_f64_n1048576 | 12.193 (0.024) | 12.555 (0.138) | 42.993 (1.229) |
| log1p_f64_n1048576 | 12.191 (0.036) | 13.150 (0.158) | 39.864 (1.354) |
| erf_f64_n1048576 | 14.175 (0.014) | 14.438 (0.178) | 51.913 (2.210) |
| sin_f64_n1048576 | 10.821 (0.041) | 11.281 (0.144) | 40.628 (1.443) |
| cos_f64_n1048576 | 10.941 (0.038) | 11.290 (0.113) | 40.725 (1.793) |
| tanh_f64_n1048576 | 9.465 (0.039) | 8.232 (0.065) | 41.368 (1.029) |
| sqrt_f64_n1048576 | 9.227 (0.037) | 7.897 (0.023) | 43.730 (1.689) |
| rsqrt_f64_n1048576 | 9.127 (0.034) | 7.930 (0.048) | 54.674 (2.190) |
| compare_f64_n1048576 † | 7.467 (0.006) | 6.893 (0.019) | 42.463 (0.996) |
| where_select_f64_n1048576 | 13.804 (0.066) | 13.920 (0.115) | 46.559 (1.761) |
| clamp_f64_n1048576 | 31.919 (0.054) | 10.279 (0.019) | 42.761 (1.346) |
| reduce_sum_f64_n1048576 † | 14.705 (0.010) (superseded) | 7.092 (0.003) (superseded) | 75.960 (1.141) (superseded) |
| reduce_prod_f64_n1048576 † | 14.675 (0.021) (superseded) | 7.173 (0.015) (superseded) | 43.792 (0.837) (superseded) |
| reduce_max_f64_n1048576 † | 15.630 (0.017) (superseded) | 7.301 (0.010) (superseded) | 72.734 (2.290) (superseded) |
| reduce_min_f64_n1048576 † | 15.681 (0.019) (superseded) | 7.218 (0.015) (superseded) | 76.168 (4.853) (superseded) |
| reduce_sum_squares_f64_n1048576 | 14.691 (0.006) (superseded) | unsupported | unsupported |
| reduce_mean_f64_n1048576 † | 20.595 (0.011) (superseded) | 7.080 (0.019) (superseded) | 76.979 (14.570) (superseded) |
| scale_real_f64_n1048576 | 12.758 (0.029) | 9.577 (0.110) | 47.089 (1.687) |
| scale_complex_c64_n1048576 | 25.511 (0.109) | 24.433 (0.350) | 48.413 (1.791) |

## API-inclusive eager results

These values include eager dispatch through the `EagerTensor` API and any AD bookkeeping or output wrapping performed by the call.

| Case | tenferro-cuda-eager |
| --- | ---: |
| add_f64_n1048576 | 13.539 (0.498) |
| sub_f64_n1048576 | 13.408 (0.542) |
| mul_f64_n1048576 | 13.752 (0.823) |
| div_f64_n1048576 | 13.129 (0.277) |
| rem_f64_n1048576 | 12.728 (0.080) |
| pow_f64_n1048576 | 25.891 (0.035) |
| maximum_f64_n1048576 | 12.651 (0.063) |
| minimum_f64_n1048576 | 12.698 (0.048) |
| neg_f64_n1048576 | 8.849 (0.045) |
| abs_f64_n1048576 | 8.916 (0.062) |
| sign_f64_n1048576 | 9.050 (0.029) |
| conj_c64_n1048576 | 23.952 (0.148) |
| exp_f64_n1048576 | 9.465 (0.037) |
| expm1_f64_n1048576 | 10.352 (0.035) |
| log_f64_n1048576 | 12.195 (0.021) |
| log1p_f64_n1048576 | 12.178 (0.030) |
| erf_f64_n1048576 | 14.174 (0.035) |
| sin_f64_n1048576 | 10.827 (0.028) |
| cos_f64_n1048576 | 10.934 (0.040) |
| tanh_f64_n1048576 | 9.515 (0.034) |
| sqrt_f64_n1048576 | 9.267 (0.025) |
| rsqrt_f64_n1048576 | 9.213 (0.043) |
| compare_f64_n1048576 † | 7.481 (0.018) |
| where_select_f64_n1048576 | 13.856 (0.060) |
| clamp_f64_n1048576 | 45.490 (0.130) |
| reduce_sum_f64_n1048576 † | 14.916 (0.022) (superseded) |
| reduce_prod_f64_n1048576 † | 14.833 (0.010) (superseded) |
| reduce_max_f64_n1048576 † | 15.780 (0.023) (superseded) |
| reduce_min_f64_n1048576 † | 15.809 (0.017) (superseded) |
| reduce_sum_squares_f64_n1048576 | 14.897 (0.014) (superseded) |
| reduce_mean_f64_n1048576 † | 20.689 (0.017) (superseded) |
| scale_real_f64_n1048576 | 12.818 (0.028) |
| scale_complex_c64_n1048576 | 25.372 (0.168) |

## Sampling

| Case | Backend | Ops/sample | Samples | Median batch ms | Bytes/op | Copy ratio | Verification error/tolerance |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| abs_f64_n1048576 | jax-cuda | 32 | 15 | 1.408 | 16777216 | 0.263 | 0 |
| abs_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.256 | 16777216 | 1.448 | 0 |
| abs_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.284 | 16777216 | 1.305 | 0 |
| abs_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.285 | 16777216 | 1.298 | 0 |
| add_f64_n1048576 | jax-cuda | 32 | 15 | 1.573 | 25165824 | 0.353 | 0 |
| add_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.385 | 25165824 | 1.442 | 0 |
| add_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.446 | 25165824 | 1.246 | 0 |
| add_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.433 | 25165824 | 1.282 | 0 |
| clamp_f64_n1048576 | jax-cuda | 32 | 15 | 1.368 | 16777232 | 0.271 | 0 |
| clamp_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.329 | 16777232 | 1.126 | 0 |
| clamp_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 1.021 | 16777232 | 0.363 | 0 |
| clamp_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 1.456 | 16777232 | 0.254 | 0 |
| compare_f64_n1048576 | jax-cuda | 64 | 15 | 2.718 | 17825792 | 0.290 | 0 |
| compare_f64_n1048576 | pytorch-cuda | 64 | 15 | 0.441 | 17825792 | 1.784 | 0 |
| compare_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 1.911 | 17825792 | 1.647 | 0 |
| compare_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 1.915 | 17825792 | 1.643 | 0 |
| conj_c64_n1048576 | jax-cuda | 16 | 15 | 0.687 | 33554432 | 0.539 | 0 |
| conj_c64_n1048576 | pytorch-cuda | 16 | 15 | 0.385 | 33554432 | 0.961 | 0 |
| conj_c64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.383 | 33554432 | 0.966 | 0 |
| conj_c64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.383 | 33554432 | 0.966 | 0 |
| cos_f64_n1048576 | jax-cuda | 32 | 15 | 1.303 | 16777216 | 0.284 | 5.905e-08 |
| cos_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.361 | 16777216 | 1.025 | 5.905e-08 |
| cos_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.350 | 16777216 | 1.058 | 5.905e-08 |
| cos_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.350 | 16777216 | 1.058 | 5.905e-08 |
| div_f64_n1048576 | jax-cuda | 32 | 15 | 1.445 | 25165824 | 0.384 | 0 |
| div_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.423 | 25165824 | 1.314 | 0 |
| div_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.442 | 25165824 | 1.256 | 0 |
| div_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.420 | 25165824 | 1.322 | 0 |
| erf_f64_n1048576 | jax-cuda | 32 | 15 | 1.661 | 16777216 | 0.223 | 8.536e-08 |
| erf_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.462 | 16777216 | 0.801 | 8.536e-08 |
| erf_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.454 | 16777216 | 0.816 | 8.536e-08 |
| erf_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.454 | 16777216 | 0.816 | 8.536e-08 |
| exp_f64_n1048576 | jax-cuda | 32 | 15 | 1.411 | 16777216 | 0.262 | 1.093e-07 |
| exp_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.263 | 16777216 | 1.411 | 1.093e-07 |
| exp_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.303 | 16777216 | 1.221 | 1.093e-07 |
| exp_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.303 | 16777216 | 1.223 | 1.093e-07 |
| expm1_f64_n1048576 | jax-cuda | 32 | 15 | 1.426 | 16777216 | 0.260 | 7.39e-08 |
| expm1_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.316 | 16777216 | 1.171 | 7.39e-08 |
| expm1_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.331 | 16777216 | 1.118 | 7.39e-08 |
| expm1_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.331 | 16777216 | 1.118 | 7.39e-08 |
| log1p_f64_n1048576 | jax-cuda | 32 | 15 | 1.276 | 16777216 | 0.290 | 1.106e-07 |
| log1p_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.421 | 16777216 | 0.880 | 1.106e-07 |
| log1p_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.390 | 16777216 | 0.949 | 1.106e-07 |
| log1p_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.390 | 16777216 | 0.950 | 1.106e-07 |
| log_f64_n1048576 | jax-cuda | 32 | 15 | 1.376 | 16777216 | 0.269 | 4.308e-08 |
| log_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.402 | 16777216 | 0.922 | 4.308e-08 |
| log_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.390 | 16777216 | 0.949 | 4.308e-08 |
| log_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.390 | 16777216 | 0.949 | 4.308e-08 |
| maximum_f64_n1048576 | jax-cuda | 32 | 15 | 1.552 | 25165824 | 0.358 | 0 |
| maximum_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.392 | 25165824 | 1.416 | 0 |
| maximum_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.404 | 25165824 | 1.374 | 0 |
| maximum_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.405 | 25165824 | 1.372 | 0 |
| minimum_f64_n1048576 | jax-cuda | 32 | 15 | 1.555 | 25165824 | 0.357 | 0 |
| minimum_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.389 | 25165824 | 1.429 | 0 |
| minimum_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.404 | 25165824 | 1.375 | 0 |
| minimum_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.406 | 25165824 | 1.367 | 0 |
| mul_f64_n1048576 | jax-cuda | 32 | 15 | 1.526 | 25165824 | 0.364 | 0 |
| mul_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.396 | 25165824 | 1.402 | 0 |
| mul_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.448 | 25165824 | 1.241 | 0 |
| mul_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.440 | 25165824 | 1.262 | 0 |
| neg_f64_n1048576 | jax-cuda | 32 | 15 | 1.489 | 16777216 | 0.249 | 0 |
| neg_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.254 | 16777216 | 1.460 | 0 |
| neg_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.282 | 16777216 | 1.314 | 0 |
| neg_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.283 | 16777216 | 1.308 | 0 |
| pow_f64_n1048576 | jax-cuda | 32 | 15 | 1.521 | 25165824 | 0.365 | 1.48e-07 |
| pow_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.937 | 25165824 | 0.593 | 1.48e-07 |
| pow_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.827 | 25165824 | 0.671 | 1.48e-07 |
| pow_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.829 | 25165824 | 0.670 | 1.48e-07 |
| reduce_max_f64_n1048576 | jax-cuda | 32 | 15 | 2.327 | 8396800 | 0.080 | 0 |
| reduce_max_f64_n1048576 | pytorch-cuda | 512 | 15 | 3.738 | 8396800 | 0.793 | 0 |
| reduce_max_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 2.001 | 8396800 | 0.371 | 0 |
| reduce_max_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 2.020 | 8396800 | 0.367 | 0 |
| reduce_mean_f64_n1048576 | jax-cuda | 32 | 15 | 2.463 | 8396800 | 0.075 | 6.5e-09 |
| reduce_mean_f64_n1048576 | pytorch-cuda | 512 | 15 | 3.625 | 8396800 | 0.818 | 3.9e-09 |
| reduce_mean_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 2.636 | 8396800 | 0.281 | 3.894e-09 |
| reduce_mean_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 2.648 | 8396800 | 0.280 | 3.894e-09 |
| reduce_min_f64_n1048576 | jax-cuda | 32 | 15 | 2.437 | 8396800 | 0.076 | 0 |
| reduce_min_f64_n1048576 | pytorch-cuda | 512 | 15 | 3.695 | 8396800 | 0.802 | 0 |
| reduce_min_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 2.007 | 8396800 | 0.369 | 0 |
| reduce_min_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 2.024 | 8396800 | 0.366 | 0 |
| reduce_prod_f64_n1048576 | jax-cuda | 64 | 15 | 2.803 | 8396800 | 0.132 | 4.436e-06 |
| reduce_prod_f64_n1048576 | pytorch-cuda | 512 | 15 | 3.673 | 8396800 | 0.807 | 4.216e-06 |
| reduce_prod_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.757 | 8396800 | 0.395 | 4.438e-06 |
| reduce_prod_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.797 | 8396800 | 0.390 | 4.438e-06 |
| reduce_sum_f64_n1048576 | jax-cuda | 32 | 15 | 2.431 | 8396800 | 0.076 | 4.449e-06 |
| reduce_sum_f64_n1048576 | pytorch-cuda | 512 | 15 | 3.631 | 8396800 | 0.817 | 2.961e-06 |
| reduce_sum_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.764 | 8396800 | 0.394 | 3.305e-06 |
| reduce_sum_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.819 | 8396800 | 0.388 | 3.305e-06 |
| reduce_sum_squares_f64_n1048576 | jax-cuda | — | — | — | 8396800 | unavailable | No equivalent single axis-wise sum-of-squares API; multiplying then reducing is not used as a synthetic reference arm. |
| reduce_sum_squares_f64_n1048576 | pytorch-cuda | — | — | — | 8396800 | unavailable | No equivalent single axis-wise sum-of-squares API; multiplying then reducing is not used as a synthetic reference arm. |
| reduce_sum_squares_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 3.761 | 8396800 | 0.394 | 4.939e-07 |
| reduce_sum_squares_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 3.814 | 8396800 | 0.389 | 4.939e-07 |
| rem_f64_n1048576 | jax-cuda | 32 | 15 | 1.434 | 25165824 | 0.387 | 0 |
| rem_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.386 | 25165824 | 1.437 | 0 |
| rem_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.406 | 25165824 | 1.368 | 0 |
| rem_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.407 | 25165824 | 1.364 | 0 |
| rsqrt_f64_n1048576 | jax-cuda | 32 | 15 | 1.750 | 16777216 | 0.212 | 6.504e-08 |
| rsqrt_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.254 | 16777216 | 1.459 | 6.504e-08 |
| rsqrt_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.292 | 16777216 | 1.268 | 6.504e-08 |
| rsqrt_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.295 | 16777216 | 1.256 | 6.504e-08 |
| scale_complex_c64_n1048576 | jax-cuda | 16 | 15 | 0.775 | 33554448 | 0.478 | 4.129e-08 |
| scale_complex_c64_n1048576 | pytorch-cuda | 16 | 15 | 0.391 | 33554448 | 0.947 | 0 |
| scale_complex_c64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.408 | 33554448 | 0.907 | 4.129e-08 |
| scale_complex_c64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.406 | 33554448 | 0.912 | 4.129e-08 |
| scale_real_f64_n1048576 | jax-cuda | 32 | 15 | 1.507 | 16777224 | 0.246 | 0 |
| scale_real_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.306 | 16777224 | 1.208 | 0 |
| scale_real_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.408 | 16777224 | 0.907 | 0 |
| scale_real_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.410 | 16777224 | 0.903 | 0 |
| sign_f64_n1048576 | jax-cuda | 32 | 15 | 1.393 | 16777216 | 0.266 | 0 |
| sign_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.252 | 16777216 | 1.470 | 0 |
| sign_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.288 | 16777216 | 1.284 | 0 |
| sign_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.290 | 16777216 | 1.279 | 0 |
| sin_f64_n1048576 | jax-cuda | 32 | 15 | 1.300 | 16777216 | 0.285 | 4.153e-08 |
| sin_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.361 | 16777216 | 1.026 | 4.153e-08 |
| sin_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.346 | 16777216 | 1.069 | 4.153e-08 |
| sin_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.346 | 16777216 | 1.069 | 4.153e-08 |
| sqrt_f64_n1048576 | jax-cuda | 32 | 15 | 1.399 | 16777216 | 0.265 | 0 |
| sqrt_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.253 | 16777216 | 1.465 | 0 |
| sqrt_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.295 | 16777216 | 1.254 | 0 |
| sqrt_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.297 | 16777216 | 1.249 | 0 |
| sub_f64_n1048576 | jax-cuda | 32 | 15 | 1.561 | 25165824 | 0.356 | 0 |
| sub_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.393 | 25165824 | 1.412 | 0 |
| sub_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.456 | 25165824 | 1.218 | 0 |
| sub_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.429 | 25165824 | 1.295 | 0 |
| tanh_f64_n1048576 | jax-cuda | 32 | 15 | 1.324 | 16777216 | 0.280 | 4.437e-08 |
| tanh_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.263 | 16777216 | 1.406 | 4.437e-08 |
| tanh_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.303 | 16777216 | 1.223 | 4.437e-08 |
| tanh_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.304 | 16777216 | 1.216 | 4.437e-08 |
| where_select_f64_n1048576 | jax-cuda | 32 | 15 | 1.490 | 26214400 | 0.388 | 0 |
| where_select_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.445 | 26214400 | 1.299 | 0 |
| where_select_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.442 | 26214400 | 1.310 | 0 |
| where_select_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.443 | 26214400 | 1.305 | 0 |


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
suite_file: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/data/results/nvidia-gpu/gpu/routine_selection/20261212_082447/gpu_isolated_ops.yaml
timestamp: '2026-12-12T08:24:47+00:00'
tenferro_rs:
  path: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/extern/tenferro-rs
  commit: d87a554ba64117525dd5c2415b373f8ebd09891c
  dirty: false
  features:
  - cuda
  resolved_path: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/extern/tenferro-rs
harness:
  path: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark
  commit: 28607cc2770db1f0a48a5a739e9d03b74038b08e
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
  cpu: AMD EPYC 9454 48-Core Processor
  logical_cpus: 192
  power:
    cpufreq_boost: '1'
    governor: schedutil
    scaling_max_freq_khz: '2750000'
    smt:
      active: '1'
      control: 'on'
  numa:
    nodes: 2
    cpulists:
      '0': 0-47,96-143
      '1': 48-95,144-191
  smt_siblings:
  - 0,96
  - 1,97
  - 2,98
  - 3,99
  - 4,100
  - 5,101
  - 6,102
  - 7,103
  - 8,104
  - 9,105
  - 10,106
  - 11,107
  - 12,108
  - 13,109
  - 14,110
  - 15,111
  - 16,112
  - 17,113
  - 18,114
  - 19,115
  - 20,116
  - 21,117
  - 22,118
  - 23,119
  - 24,120
  - 25,121
  - 26,122
  - 27,123
  - 28,124
  - 29,125
  - 30,126
  - 31,127
  - 32,128
  - 33,129
  - 34,130
  - 35,131
  - 36,132
  - 37,133
  - 38,134
  - 39,135
  - 40,136
  - 41,137
  - 42,138
  - 43,139
  - 44,140
  - 45,141
  - 46,142
  - 47,143
  - 48,144
  - 49,145
  - 50,146
  - 51,147
  - 52,148
  - 53,149
  - 54,150
  - 55,151
  - 56,152
  - 57,153
  - 58,154
  - 59,155
  - 60,156
  - 61,157
  - 62,158
  - 63,159
  - 64,160
  - 65,161
  - 66,162
  - 67,163
  - 68,164
  - 69,165
  - 70,166
  - 71,167
  - 72,168
  - 73,169
  - 74,170
  - 75,171
  - 76,172
  - 77,173
  - 78,174
  - 79,175
  - 80,176
  - 81,177
  - 82,178
  - 83,179
  - 84,180
  - 85,181
  - 86,182
  - 87,183
  - 88,184
  - 89,185
  - 90,186
  - 91,187
  - 92,188
  - 93,189
  - 94,190
  - 95,191
  l3_domains:
  - 0-5,96-101
  - 6-11,102-107
  - 12-17,108-113
  - 18-23,114-119
  - 24-29,120-125
  - 30-35,126-131
  - 36-41,132-137
  - 42-47,138-143
  - 48-53,144-149
  - 54-59,150-155
  - 60-65,156-161
  - 66-71,162-167
  - 72-77,168-173
  - 78-83,174-179
  - 84-89,180-185
  - 90-95,186-191
build:
  toolchain:
    rustc: null
    rustc_release: null
    rustflags: null
    target_cpu: null
environment:
  container: devcontainer
  hostname: 0f5bbb0879dd
  os: Linux-6.8.0-149-generic-x86_64-with-glibc2.39
  arch: x86_64
  cpu: x86_64
  affinity:
    pinning: none
    requested_measured_cpus: null
    observer_cpus: null
    override_of: null
    thread_budget: '1'
    measured_cpus: 0-191
    l3_domains:
    - 0-5,96-101
    - 6-11,102-107
    - 12-17,108-113
    - 18-23,114-119
    - 24-29,120-125
    - 30-35,126-131
    - 36-41,132-137
    - 42-47,138-143
    - 48-53,144-149
    - 54-59,150-155
    - 60-65,156-161
    - 66-71,162-167
    - 72-77,168-173
    - 78-83,174-179
    - 84-89,180-185
    - 90-95,186-191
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
    GPU_RUNTIME_SHA256: a076d20e449693ab3f256ae66b33fd0ef6f7a2acf903b9e678dc696e5701707e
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
  device_uuid: GPU-6cfa2eb8-9f83-18aa-19dd-6183af19eaf7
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
  - 0.091702
  - 0.093341
  - 0.092622
  - 0.091991
  - 0.091982
  - 0.095091
  - 0.092942
  - 0.093111
  - 0.092172
  - 0.092571
  - 0.092401
  - 0.092962
  - 0.091401
  - 0.092702
  - 0.091461
  median_ms: 0.092571
  bytes_per_second: 1449889576649.2744
  torch_version: 2.11.0+cu128
  cuda_version: '12.8'
  timestamp: '2026-12-12T08:35:49.661599+00:00'
gpu_assignment:
  role: benchmark
  physical_device_index: 0
  device_uuid: GPU-6cfa2eb8-9f83-18aa-19dd-6183af19eaf7
  cuda_visible_devices: GPU-6cfa2eb8-9f83-18aa-19dd-6183af19eaf7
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
    data/results/nvidia-gpu/gpu/isolated_ops/20261212_082447/fixtures/manifest.json: 2fac9150044c06526d293df21bf67d626eeab8bffea134d443f55bee346f38dd
    target/release/benchmark_gpu_public_api: 93d2fb1f80fdbb50937da7db3dfb1697fb26fb61749b5c467b4bc964743d543a
  reference_numpy_version: 2.4.2
  measurement_cpu:
    policy: 'disabled (GPU_BENCH_CPU_SELECT unset): arms run on the allocation unpinned'
    arms:
      jax-cuda:
        arm: jax-cuda
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-12T08:36:07Z'
      pytorch-cuda:
        arm: pytorch-cuda
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-12T08:36:01Z'
      tenferro-cuda-direct:
        arm: tenferro-cuda-direct
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-12T08:35:54Z'
      tenferro-cuda-eager:
        arm: tenferro-cuda-eager
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-12T08:35:57Z'
  compile:
    case_wall_seconds: 11.393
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
| add_f64_n1048576 | tenferro-cuda-direct | add_f64_n1048576 untimed 120.3 ms is 1815% of the 6.6 ms timed region (budget 20%) |
| sub_f64_n1048576 | tenferro-cuda-direct | sub_f64_n1048576 untimed 66.0 ms is 966% of the 6.8 ms timed region (budget 20%) |
| mul_f64_n1048576 | tenferro-cuda-direct | mul_f64_n1048576 untimed 73.3 ms is 1100% of the 6.7 ms timed region (budget 20%) |
| div_f64_n1048576 | tenferro-cuda-direct | div_f64_n1048576 untimed 73.9 ms is 1127% of the 6.6 ms timed region (budget 20%) |
| rem_f64_n1048576 | tenferro-cuda-direct | rem_f64_n1048576 untimed 76.2 ms is 1250% of the 6.1 ms timed region (budget 20%) |
| pow_f64_n1048576 | tenferro-cuda-direct | pow_f64_n1048576 untimed 64.1 ms is 516% of the 12.4 ms timed region (budget 20%) |
| maximum_f64_n1048576 | tenferro-cuda-direct | maximum_f64_n1048576 untimed 71.3 ms is 1175% of the 6.1 ms timed region (budget 20%) |
| minimum_f64_n1048576 | tenferro-cuda-direct | minimum_f64_n1048576 untimed 71.4 ms is 1177% of the 6.1 ms timed region (budget 20%) |
| neg_f64_n1048576 | tenferro-cuda-direct | neg_f64_n1048576 untimed 75.7 ms is 1783% of the 4.2 ms timed region (budget 20%) |
| abs_f64_n1048576 | tenferro-cuda-direct | abs_f64_n1048576 untimed 56.6 ms is 1330% of the 4.3 ms timed region (budget 20%) |
| sign_f64_n1048576 | tenferro-cuda-direct | sign_f64_n1048576 untimed 56.8 ms is 1311% of the 4.3 ms timed region (budget 20%) |
| conj_c64_n1048576 | tenferro-cuda-direct | conj_c64_n1048576 untimed 85.0 ms is 1476% of the 5.8 ms timed region (budget 20%) |
| exp_f64_n1048576 | tenferro-cuda-direct | exp_f64_n1048576 untimed 68.1 ms is 1498% of the 4.5 ms timed region (budget 20%) |
| expm1_f64_n1048576 | tenferro-cuda-direct | expm1_f64_n1048576 untimed 58.6 ms is 1179% of the 5.0 ms timed region (budget 20%) |
| log_f64_n1048576 | tenferro-cuda-direct | log_f64_n1048576 untimed 57.8 ms is 987% of the 5.9 ms timed region (budget 20%) |
| log1p_f64_n1048576 | tenferro-cuda-direct | log1p_f64_n1048576 untimed 61.1 ms is 1045% of the 5.8 ms timed region (budget 20%) |
| erf_f64_n1048576 | tenferro-cuda-direct | erf_f64_n1048576 untimed 67.9 ms is 997% of the 6.8 ms timed region (budget 20%) |
| sin_f64_n1048576 | tenferro-cuda-direct | sin_f64_n1048576 untimed 57.4 ms is 1104% of the 5.2 ms timed region (budget 20%) |
| cos_f64_n1048576 | tenferro-cuda-direct | cos_f64_n1048576 untimed 58.2 ms is 1107% of the 5.3 ms timed region (budget 20%) |
| tanh_f64_n1048576 | tenferro-cuda-direct | tanh_f64_n1048576 untimed 60.9 ms is 1338% of the 4.6 ms timed region (budget 20%) |
| sqrt_f64_n1048576 | tenferro-cuda-direct | sqrt_f64_n1048576 untimed 57.5 ms is 1298% of the 4.4 ms timed region (budget 20%) |
| rsqrt_f64_n1048576 | tenferro-cuda-direct | rsqrt_f64_n1048576 untimed 63.1 ms is 1437% of the 4.4 ms timed region (budget 20%) |
| compare_f64_n1048576 | tenferro-cuda-direct | compare_f64_n1048576 untimed 42.6 ms is 149% of the 28.7 ms timed region (budget 20%) |
| where_select_f64_n1048576 | tenferro-cuda-direct | where_select_f64_n1048576 untimed 67.0 ms is 1012% of the 6.6 ms timed region (budget 20%) |
| clamp_f64_n1048576 | tenferro-cuda-direct | clamp_f64_n1048576 untimed 74.1 ms is 483% of the 15.3 ms timed region (budget 20%) |
| reduce_sum_f64_n1048576 | tenferro-cuda-direct | reduce_sum_f64_n1048576 untimed 13.1 ms is 23% of the 56.5 ms timed region (budget 20%) |
| reduce_prod_f64_n1048576 | tenferro-cuda-direct | reduce_prod_f64_n1048576 untimed 12.8 ms is 23% of the 56.4 ms timed region (budget 20%) |
| reduce_max_f64_n1048576 | tenferro-cuda-direct | reduce_max_f64_n1048576 untimed 7.4 ms is 25% of the 30.0 ms timed region (budget 20%) |
| reduce_min_f64_n1048576 | tenferro-cuda-direct | reduce_min_f64_n1048576 untimed 7.4 ms is 24% of the 30.1 ms timed region (budget 20%) |
| reduce_sum_squares_f64_n1048576 | tenferro-cuda-direct | reduce_sum_squares_f64_n1048576 untimed 12.0 ms is 21% of the 56.4 ms timed region (budget 20%) |
| reduce_mean_f64_n1048576 | tenferro-cuda-direct | reduce_mean_f64_n1048576 untimed 8.8 ms is 22% of the 39.6 ms timed region (budget 20%) |
| scale_real_f64_n1048576 | tenferro-cuda-direct | scale_real_f64_n1048576 untimed 73.3 ms is 1196% of the 6.1 ms timed region (budget 20%) |
| scale_complex_c64_n1048576 | tenferro-cuda-direct | scale_complex_c64_n1048576 untimed 99.2 ms is 1622% of the 6.1 ms timed region (budget 20%) |
| add_f64_n1048576 | tenferro-cuda-eager | add_f64_n1048576 untimed 120.6 ms is 1852% of the 6.5 ms timed region (budget 20%) |
| sub_f64_n1048576 | tenferro-cuda-eager | sub_f64_n1048576 untimed 61.9 ms is 950% of the 6.5 ms timed region (budget 20%) |
| mul_f64_n1048576 | tenferro-cuda-eager | mul_f64_n1048576 untimed 56.6 ms is 862% of the 6.6 ms timed region (budget 20%) |
| div_f64_n1048576 | tenferro-cuda-eager | div_f64_n1048576 untimed 56.6 ms is 890% of the 6.4 ms timed region (budget 20%) |
| rem_f64_n1048576 | tenferro-cuda-eager | rem_f64_n1048576 untimed 64.9 ms is 1062% of the 6.1 ms timed region (budget 20%) |
| pow_f64_n1048576 | tenferro-cuda-eager | pow_f64_n1048576 untimed 62.0 ms is 499% of the 12.4 ms timed region (budget 20%) |
| maximum_f64_n1048576 | tenferro-cuda-eager | maximum_f64_n1048576 untimed 56.6 ms is 931% of the 6.1 ms timed region (budget 20%) |
| minimum_f64_n1048576 | tenferro-cuda-eager | minimum_f64_n1048576 untimed 56.6 ms is 929% of the 6.1 ms timed region (budget 20%) |
| neg_f64_n1048576 | tenferro-cuda-eager | neg_f64_n1048576 untimed 51.7 ms is 1217% of the 4.2 ms timed region (budget 20%) |
| abs_f64_n1048576 | tenferro-cuda-eager | abs_f64_n1048576 untimed 61.0 ms is 1423% of the 4.3 ms timed region (budget 20%) |
| sign_f64_n1048576 | tenferro-cuda-eager | sign_f64_n1048576 untimed 64.6 ms is 1486% of the 4.3 ms timed region (budget 20%) |
| conj_c64_n1048576 | tenferro-cuda-eager | conj_c64_n1048576 untimed 86.3 ms is 1501% of the 5.7 ms timed region (budget 20%) |
| exp_f64_n1048576 | tenferro-cuda-eager | exp_f64_n1048576 untimed 61.4 ms is 1349% of the 4.5 ms timed region (budget 20%) |
| expm1_f64_n1048576 | tenferro-cuda-eager | expm1_f64_n1048576 untimed 55.9 ms is 1126% of the 5.0 ms timed region (budget 20%) |
| log_f64_n1048576 | tenferro-cuda-eager | log_f64_n1048576 untimed 55.1 ms is 940% of the 5.9 ms timed region (budget 20%) |
| log1p_f64_n1048576 | tenferro-cuda-eager | log1p_f64_n1048576 untimed 58.8 ms is 1004% of the 5.9 ms timed region (budget 20%) |
| erf_f64_n1048576 | tenferro-cuda-eager | erf_f64_n1048576 untimed 65.2 ms is 957% of the 6.8 ms timed region (budget 20%) |
| sin_f64_n1048576 | tenferro-cuda-eager | sin_f64_n1048576 untimed 62.4 ms is 1202% of the 5.2 ms timed region (budget 20%) |
| cos_f64_n1048576 | tenferro-cuda-eager | cos_f64_n1048576 untimed 58.1 ms is 1107% of the 5.2 ms timed region (budget 20%) |
| tanh_f64_n1048576 | tenferro-cuda-eager | tanh_f64_n1048576 untimed 60.0 ms is 1307% of the 4.6 ms timed region (budget 20%) |
| sqrt_f64_n1048576 | tenferro-cuda-eager | sqrt_f64_n1048576 untimed 56.2 ms is 1263% of the 4.4 ms timed region (budget 20%) |
| rsqrt_f64_n1048576 | tenferro-cuda-eager | rsqrt_f64_n1048576 untimed 62.5 ms is 1415% of the 4.4 ms timed region (budget 20%) |
| compare_f64_n1048576 | tenferro-cuda-eager | compare_f64_n1048576 untimed 43.5 ms is 151% of the 28.7 ms timed region (budget 20%) |
| where_select_f64_n1048576 | tenferro-cuda-eager | where_select_f64_n1048576 untimed 63.0 ms is 947% of the 6.7 ms timed region (budget 20%) |
| clamp_f64_n1048576 | tenferro-cuda-eager | clamp_f64_n1048576 untimed 56.8 ms is 260% of the 21.9 ms timed region (budget 20%) |
| reduce_sum_f64_n1048576 | tenferro-cuda-eager | reduce_sum_f64_n1048576 untimed 14.0 ms is 24% of the 57.3 ms timed region (budget 20%) |
| reduce_prod_f64_n1048576 | tenferro-cuda-eager | reduce_prod_f64_n1048576 untimed 13.4 ms is 24% of the 57.0 ms timed region (budget 20%) |
| reduce_max_f64_n1048576 | tenferro-cuda-eager | reduce_max_f64_n1048576 untimed 7.8 ms is 26% of the 30.3 ms timed region (budget 20%) |
| reduce_min_f64_n1048576 | tenferro-cuda-eager | reduce_min_f64_n1048576 untimed 7.6 ms is 25% of the 30.4 ms timed region (budget 20%) |
| reduce_sum_squares_f64_n1048576 | tenferro-cuda-eager | reduce_sum_squares_f64_n1048576 untimed 12.6 ms is 22% of the 57.2 ms timed region (budget 20%) |
| reduce_mean_f64_n1048576 | tenferro-cuda-eager | reduce_mean_f64_n1048576 untimed 9.3 ms is 23% of the 39.7 ms timed region (budget 20%) |
| scale_real_f64_n1048576 | tenferro-cuda-eager | scale_real_f64_n1048576 untimed 56.6 ms is 919% of the 6.2 ms timed region (budget 20%) |
| scale_complex_c64_n1048576 | tenferro-cuda-eager | scale_complex_c64_n1048576 untimed 92.6 ms is 1520% of the 6.1 ms timed region (budget 20%) |
| add_f64_n1048576 | pytorch-cuda | add_f64_n1048576 untimed 150.8 ms is 2616% of the 5.8 ms timed region (budget 20%) |
| sub_f64_n1048576 | pytorch-cuda | sub_f64_n1048576 untimed 55.5 ms is 938% of the 5.9 ms timed region (budget 20%) |
| mul_f64_n1048576 | pytorch-cuda | mul_f64_n1048576 untimed 51.7 ms is 869% of the 5.9 ms timed region (budget 20%) |
| div_f64_n1048576 | pytorch-cuda | div_f64_n1048576 untimed 56.0 ms is 882% of the 6.4 ms timed region (budget 20%) |
| rem_f64_n1048576 | pytorch-cuda | rem_f64_n1048576 untimed 66.9 ms is 1148% of the 5.8 ms timed region (budget 20%) |
| pow_f64_n1048576 | pytorch-cuda | pow_f64_n1048576 untimed 74.5 ms is 528% of the 14.1 ms timed region (budget 20%) |
| maximum_f64_n1048576 | pytorch-cuda | maximum_f64_n1048576 untimed 62.5 ms is 1062% of the 5.9 ms timed region (budget 20%) |
| minimum_f64_n1048576 | pytorch-cuda | minimum_f64_n1048576 untimed 50.3 ms is 861% of the 5.8 ms timed region (budget 20%) |
| neg_f64_n1048576 | pytorch-cuda | neg_f64_n1048576 untimed 56.6 ms is 1484% of the 3.8 ms timed region (budget 20%) |
| abs_f64_n1048576 | pytorch-cuda | abs_f64_n1048576 untimed 53.2 ms is 1384% of the 3.8 ms timed region (budget 20%) |
| sign_f64_n1048576 | pytorch-cuda | sign_f64_n1048576 untimed 50.7 ms is 1334% of the 3.8 ms timed region (budget 20%) |
| conj_c64_n1048576 | pytorch-cuda | conj_c64_n1048576 untimed 78.2 ms is 1350% of the 5.8 ms timed region (budget 20%) |
| exp_f64_n1048576 | pytorch-cuda | exp_f64_n1048576 untimed 51.0 ms is 1286% of the 4.0 ms timed region (budget 20%) |
| expm1_f64_n1048576 | pytorch-cuda | expm1_f64_n1048576 untimed 51.2 ms is 1074% of the 4.8 ms timed region (budget 20%) |
| log_f64_n1048576 | pytorch-cuda | log_f64_n1048576 untimed 55.7 ms is 922% of the 6.0 ms timed region (budget 20%) |
| log1p_f64_n1048576 | pytorch-cuda | log1p_f64_n1048576 untimed 49.3 ms is 780% of the 6.3 ms timed region (budget 20%) |
| erf_f64_n1048576 | pytorch-cuda | erf_f64_n1048576 untimed 54.5 ms is 782% of the 7.0 ms timed region (budget 20%) |
| sin_f64_n1048576 | pytorch-cuda | sin_f64_n1048576 untimed 54.1 ms is 995% of the 5.4 ms timed region (budget 20%) |
| cos_f64_n1048576 | pytorch-cuda | cos_f64_n1048576 untimed 55.4 ms is 1019% of the 5.4 ms timed region (budget 20%) |
| tanh_f64_n1048576 | pytorch-cuda | tanh_f64_n1048576 untimed 55.0 ms is 1393% of the 3.9 ms timed region (budget 20%) |
| sqrt_f64_n1048576 | pytorch-cuda | sqrt_f64_n1048576 untimed 49.1 ms is 1295% of the 3.8 ms timed region (budget 20%) |
| rsqrt_f64_n1048576 | pytorch-cuda | rsqrt_f64_n1048576 untimed 52.4 ms is 1372% of the 3.8 ms timed region (budget 20%) |
| compare_f64_n1048576 | pytorch-cuda | compare_f64_n1048576 untimed 48.0 ms is 725% of the 6.6 ms timed region (budget 20%) |
| where_select_f64_n1048576 | pytorch-cuda | where_select_f64_n1048576 untimed 64.4 ms is 966% of the 6.7 ms timed region (budget 20%) |
| clamp_f64_n1048576 | pytorch-cuda | clamp_f64_n1048576 untimed 44.1 ms is 894% of the 4.9 ms timed region (budget 20%) |
| reduce_sum_f64_n1048576 | pytorch-cuda | reduce_sum_f64_n1048576 untimed 28.3 ms is 52% of the 54.5 ms timed region (budget 20%) |
| reduce_prod_f64_n1048576 | pytorch-cuda | reduce_prod_f64_n1048576 untimed 21.5 ms is 37% of the 58.6 ms timed region (budget 20%) |
| reduce_max_f64_n1048576 | pytorch-cuda | reduce_max_f64_n1048576 untimed 23.0 ms is 41% of the 56.1 ms timed region (budget 20%) |
| reduce_min_f64_n1048576 | pytorch-cuda | reduce_min_f64_n1048576 untimed 23.5 ms is 42% of the 55.4 ms timed region (budget 20%) |
| reduce_mean_f64_n1048576 | pytorch-cuda | reduce_mean_f64_n1048576 untimed 24.1 ms is 44% of the 54.3 ms timed region (budget 20%) |
| scale_real_f64_n1048576 | pytorch-cuda | scale_real_f64_n1048576 untimed 54.2 ms is 1170% of the 4.6 ms timed region (budget 20%) |
| scale_complex_c64_n1048576 | pytorch-cuda | scale_complex_c64_n1048576 untimed 91.0 ms is 1544% of the 5.9 ms timed region (budget 20%) |
| add_f64_n1048576 | jax-cuda | add_f64_n1048576 untimed 264.4 ms is 1104% of the 24.0 ms timed region (budget 20%) |
| sub_f64_n1048576 | jax-cuda | sub_f64_n1048576 untimed 98.9 ms is 427% of the 23.2 ms timed region (budget 20%) |
| mul_f64_n1048576 | jax-cuda | mul_f64_n1048576 untimed 80.3 ms is 351% of the 22.9 ms timed region (budget 20%) |
| div_f64_n1048576 | jax-cuda | div_f64_n1048576 untimed 100.8 ms is 464% of the 21.7 ms timed region (budget 20%) |
| rem_f64_n1048576 | jax-cuda | rem_f64_n1048576 untimed 144.8 ms is 674% of the 21.5 ms timed region (budget 20%) |
| pow_f64_n1048576 | jax-cuda | pow_f64_n1048576 untimed 120.3 ms is 525% of the 22.9 ms timed region (budget 20%) |
| maximum_f64_n1048576 | jax-cuda | maximum_f64_n1048576 untimed 95.3 ms is 410% of the 23.2 ms timed region (budget 20%) |
| minimum_f64_n1048576 | jax-cuda | minimum_f64_n1048576 untimed 82.1 ms is 351% of the 23.4 ms timed region (budget 20%) |
| neg_f64_n1048576 | jax-cuda | neg_f64_n1048576 untimed 88.5 ms is 396% of the 22.4 ms timed region (budget 20%) |
| abs_f64_n1048576 | jax-cuda | abs_f64_n1048576 untimed 94.1 ms is 444% of the 21.2 ms timed region (budget 20%) |
| sign_f64_n1048576 | jax-cuda | sign_f64_n1048576 untimed 95.9 ms is 459% of the 20.9 ms timed region (budget 20%) |
| conj_c64_n1048576 | jax-cuda | conj_c64_n1048576 untimed 129.0 ms is 1249% of the 10.3 ms timed region (budget 20%) |
| exp_f64_n1048576 | jax-cuda | exp_f64_n1048576 untimed 106.9 ms is 502% of the 21.3 ms timed region (budget 20%) |
| expm1_f64_n1048576 | jax-cuda | expm1_f64_n1048576 untimed 108.6 ms is 508% of the 21.4 ms timed region (budget 20%) |
| log_f64_n1048576 | jax-cuda | log_f64_n1048576 untimed 115.8 ms is 479% of the 24.2 ms timed region (budget 20%) |
| log1p_f64_n1048576 | jax-cuda | log1p_f64_n1048576 untimed 105.1 ms is 548% of the 19.2 ms timed region (budget 20%) |
| erf_f64_n1048576 | jax-cuda | erf_f64_n1048576 untimed 109.5 ms is 443% of the 24.7 ms timed region (budget 20%) |
| sin_f64_n1048576 | jax-cuda | sin_f64_n1048576 untimed 137.2 ms is 698% of the 19.7 ms timed region (budget 20%) |
| cos_f64_n1048576 | jax-cuda | cos_f64_n1048576 untimed 135.8 ms is 697% of the 19.5 ms timed region (budget 20%) |
| tanh_f64_n1048576 | jax-cuda | tanh_f64_n1048576 untimed 103.0 ms is 520% of the 19.8 ms timed region (budget 20%) |
| sqrt_f64_n1048576 | jax-cuda | sqrt_f64_n1048576 untimed 102.3 ms is 487% of the 21.0 ms timed region (budget 20%) |
| rsqrt_f64_n1048576 | jax-cuda | rsqrt_f64_n1048576 untimed 96.1 ms is 369% of the 26.1 ms timed region (budget 20%) |
| compare_f64_n1048576 | jax-cuda | compare_f64_n1048576 untimed 90.3 ms is 220% of the 41.1 ms timed region (budget 20%) |
| where_select_f64_n1048576 | jax-cuda | where_select_f64_n1048576 untimed 97.1 ms is 432% of the 22.5 ms timed region (budget 20%) |
| clamp_f64_n1048576 | jax-cuda | clamp_f64_n1048576 untimed 87.1 ms is 424% of the 20.6 ms timed region (budget 20%) |
| reduce_sum_f64_n1048576 | jax-cuda | reduce_sum_f64_n1048576 untimed 191.0 ms is 522% of the 36.6 ms timed region (budget 20%) |
| reduce_prod_f64_n1048576 | jax-cuda | reduce_prod_f64_n1048576 untimed 181.4 ms is 431% of the 42.1 ms timed region (budget 20%) |
| reduce_max_f64_n1048576 | jax-cuda | reduce_max_f64_n1048576 untimed 252.3 ms is 715% of the 35.3 ms timed region (budget 20%) |
| reduce_min_f64_n1048576 | jax-cuda | reduce_min_f64_n1048576 untimed 74.1 ms is 213% of the 34.8 ms timed region (budget 20%) |
| reduce_mean_f64_n1048576 | jax-cuda | reduce_mean_f64_n1048576 untimed 87.9 ms is 253% of the 34.7 ms timed region (budget 20%) |
| scale_real_f64_n1048576 | jax-cuda | scale_real_f64_n1048576 untimed 107.4 ms is 476% of the 22.6 ms timed region (budget 20%) |
| scale_complex_c64_n1048576 | jax-cuda | scale_complex_c64_n1048576 untimed 126.7 ms is 1083% of the 11.7 ms timed region (budget 20%) |
