# gpu/reuse_contraction: CUDA public API benchmark

Measured cells: **189**. Unsupported cells: **35**, including **0** numerically verified but timing-excluded cells. Unsupported cells do not count as measured coverage.

Logical traffic: this run measured a plain device copy of 67108864 bytes at **1485.1 GB/s** on this device. Every record carries the logical bytes the case must move per operation and the ratio of the case's implied rate to that copy rate, in the sampling table below. Logical bytes are the declared array sizes, not device DRAM traffic: a case whose operands stay in cache moves less DRAM than its arrays suggest, so a ratio above 1 is recorded, not rejected.

Raw run: `data/results/nvidia-gpu/gpu/reuse_contraction/20261205_082855/`.

Isolated public APIs and explicit unsupported timing contracts. Issue 155.

This run did not compile: no NVRTC module was built in any of its arms. That describes this run only, and does not show that the CUDA artifact cache was warm.

Values are median (IQR) **µs per operation**. Samples time batches of declared operations plus device synchronization; retained output memory is limited to 256 MiB. Batch counts and raw durations are preserved in JSONL.

Cases marked † (**17** of 56) were sampled with a different number of operations per sample on different arms (see Ops/sample in the sampling table). Each value is still per operation, but the arms amortise launch and synchronization over different batch sizes, so a ratio between their columns is approximate and is not presented as a like-for-like comparison.

Setup, input transfers, library/plan initialization, JIT compilation, validation downloads and output destruction are outside timing. Intrinsic output allocation is inside timing; output-reuse rows instead use preallocated destinations across samples. Accumulating destinations are restored from prepared GPU seeds and synchronized before every batch clock, including initialization and calibration. Direct and eager each use one entered session across samples; direct FFT uses cached `FftExecutor`. JAX eager and compiled JIT are separate arms.

All measured output elements are checked against independently generated NumPy/SciPy reference results before and after sampling. Unsupported rows include unavailable APIs and APIs whose internal setup cannot be excluded; these are not performance measurements. Short batches limited by output memory remain identifiable in the sampling table.

Transposed-read cases use prepared native CUDA views in tenferro and PyTorch. JAX compares the same logical values in its native representation; its columns do not claim an equivalent public strided-view contract. View creation and input conversion are outside timing.

- `tenferro-cuda-direct` transposed reads: direct: Engine::*_read on borrowed TensorRead (read_layout::run); transposed borrowed TensorRead over prepared CUDA storage; view and read-handle construction outside timing.
- `tenferro-cuda-eager` transposed reads: eager: EagerSession op on transposed EagerTensor views (read_layout::run_eager); no TensorRead is built; EagerTensor values transposed once by EagerSession::transpose outside timing; that call copies each value into a fresh compact device buffer (one untimed D2D copy per input, which the direct arm does not make) and returns a permuted view of the copy; the timed region is only the eager operation on those permuted views.
- `pytorch-cuda` transposed reads: prepared transposed CUDA view; no input copy inside timing.
- `jax-cuda` transposed reads: same logical values prepared in native JAX representation; no public strided-view equivalence claimed.

Generalized batch dot preserves native output order: tenferro [m,n,b], PyTorch/JAX [b,m,n]. Input permutation views and dimension-number configurations are prepared before timing. Output axes are normalized only on downloaded CPU arrays for verification; no timed output transpose or copy is added.

Prepared einsum uses the public ConcreteEinsumPlan for ik,kj->ij, built once outside execution and sampling. Native matrix multiplication/reuse/accumulation references match the selected mathematical and output-ownership contracts; they do not assert an equivalent prepared-plan interface. Transposed input views/values, read/write handles and accumulation seed restoration are untimed.

| Case | tenferro-cuda-direct | pytorch-cuda | jax-cuda |
| --- | ---: | ---: | ---: |
| add_into_f64_n1048576 | 13.380 (0.436) | 12.103 (0.157) | unsupported |
| add_read_into_f64_n1048576 | 13.230 (0.560) | 11.805 (0.210) | unsupported |
| sub_into_f64_n1048576 | 13.328 (0.681) | 12.014 (0.192) | unsupported |
| sub_read_into_f64_n1048576 | 13.021 (0.334) | 12.190 (0.110) | unsupported |
| mul_into_f64_n1048576 | 13.349 (0.757) | 12.049 (0.154) | unsupported |
| mul_read_into_f64_n1048576 | 13.513 (0.178) | 12.362 (0.215) | unsupported |
| div_into_f64_n1048576 | 13.005 (0.336) | 13.059 (0.089) | unsupported |
| div_read_into_f64_n1048576 | 13.423 (0.424) | 13.135 (0.054) | unsupported |
| neg_into_f64_n1048576 | 8.650 (0.015) | 7.621 (0.071) | unsupported |
| neg_read_into_f64_n1048576 | 8.657 (0.024) | 7.736 (0.028) | unsupported |
| conj_into_c64_n1048576 | 23.753 (0.143) | 23.718 (0.236) | unsupported |
| conj_read_into_c64_n1048576 | 23.706 (0.126) | 23.886 (0.133) | unsupported |
| tensordot_f64_n262144 † | 28.279 (0.195) | 25.272 (0.304) | 76.296 (1.255) |
| vdot_read_f64_n262144 † | 11.278 (0.018) | 9.755 (0.115) | 29.237 (1.667) |
| norm_squared_read_f64_n262144 † | 10.737 (0.069) | 9.357 (0.009) | 31.683 (1.010) |
| axpby_read_into_accum_f64_n1048576 † | 109.745 (1.076) | 15.412 (0.079) | unsupported |
| dot_general_read_into_f64_s256 | 7.523 (0.005) | 7.582 (0.005) | unsupported |
| dot_general_read_into_accum_f64_s256 | 8.849 (0.013) | 8.896 (0.015) | unsupported |
| dot_general_read_into_accum_cached_f64_s256 | 8.844 (0.010) | 8.903 (0.007) | unsupported |
| add_strided_read_f64_n1048576 | 34.665 (0.066) | 12.402 (0.139) | 33.638 (5.414) |
| mul_strided_read_f64_n1048576 | 34.628 (0.048) | 12.112 (0.175) | 39.782 (6.727) |
| neg_strided_read_f64_n1048576 | 18.915 (0.026) | 7.680 (0.042) | 35.650 (3.315) |
| exp_strided_read_f64_n1048576 | 18.990 (0.043) | 8.133 (0.041) | 31.396 (9.365) |
| tanh_strided_read_f64_n1048576 | 19.004 (0.032) | 8.123 (0.060) | 30.351 (6.588) |
| reduce_sum_strided_read_f64_n1048576 † | 36.554 (0.029) | 13.488 (0.022) | 45.179 (13.287) |
| conj_strided_read_c64_n1048576 | 29.606 (0.188) | 23.901 (0.183) | 33.772 (1.407) |
| dot_general_batch_f64_s256 † | 11.787 (0.013) | 16.497 (0.011) | 44.004 (1.985) |
| dot_conj_l0r0_c64_n262144 † | 24.246 (0.044) | 12.597 (0.012) | 32.917 (1.556) |
| einsum_plan_owned_f64_s256 † | 8.782 (0.013) | 7.742 (0.005) | 32.186 (0.895) |
| einsum_plan_read_f64_s256 † | 8.780 (0.018) | 7.701 (0.004) | 31.676 (0.795) |
| einsum_plan_strided_read_f64_s256 † | 20.466 (0.018) | 7.583 (0.005) | 28.574 (0.724) |
| einsum_plan_into_f64_s256 | 6.053 (0.003) | 7.708 (0.006) | unsupported |
| einsum_plan_read_into_f64_s256 | 6.055 (0.006) | 7.695 (0.009) | unsupported |
| einsum_plan_read_into_accum_f64_s256 † | 7.352 (0.003) | 8.867 (0.016) | unsupported |
| einsum_plan_strided_read_into_f64_s256 † | 17.850 (0.011) | 7.602 (0.009) | unsupported |
| einsum_plan_strided_read_into_accum_f64_s256 † | 19.157 (0.020) | 8.715 (0.013) | unsupported |
| sub_strided_read_f64_n1048576 | 34.609 (0.093) | 12.304 (0.122) | 31.549 (0.679) |
| div_strided_read_f64_n1048576 | 34.654 (0.094) | 12.970 (0.113) | 31.490 (0.880) |
| rem_strided_read_f64_n1048576 | 34.646 (0.076) | 12.360 (0.130) | 32.593 (1.304) |
| pow_strided_read_f64_n1048576 | 36.179 (0.046) | 29.136 (0.063) | 35.646 (1.221) |
| maximum_strided_read_f64_n1048576 | 34.642 (0.127) | 12.321 (0.111) | 34.748 (0.985) |
| minimum_strided_read_f64_n1048576 | 34.665 (0.051) | 12.023 (0.122) | 32.621 (1.011) |
| abs_strided_read_f64_n1048576 | 18.920 (0.080) | 7.667 (0.046) | 27.873 (0.978) |
| sign_strided_read_f64_n1048576 | 18.947 (0.056) | 7.590 (0.037) | 28.930 (1.169) |
| expm1_strided_read_f64_n1048576 | 19.170 (0.031) | 9.718 (0.050) | 27.912 (0.753) |
| log_strided_read_f64_n1048576 | 19.431 (0.050) | 12.508 (0.041) | 26.485 (1.194) |
| log1p_strided_read_f64_n1048576 | 19.431 (0.029) | 12.991 (0.038) | 29.005 (1.585) |
| erf_strided_read_f64_n1048576 | 19.704 (0.036) | 14.334 (0.046) | 37.533 (1.595) |
| sin_strided_read_f64_n1048576 | 21.071 (0.037) | 10.912 (0.072) | 30.825 (1.435) |
| cos_strided_read_f64_n1048576 | 21.083 (0.047) | 10.960 (0.070) | 25.911 (0.401) |
| sqrt_strided_read_f64_n1048576 | 18.930 (0.051) | 7.717 (0.055) | 28.505 (0.863) |
| rsqrt_strided_read_f64_n1048576 | 18.922 (0.032) | 7.617 (0.036) | 38.034 (1.401) |
| reduce_prod_strided_read_f64_n1048576 † | 36.000 (0.032) | 13.444 (0.011) | 39.243 (1.039) |
| reduce_max_strided_read_f64_n1048576 † | 36.671 (0.058) | 13.556 (0.006) | 43.996 (15.118) |
| reduce_min_strided_read_f64_n1048576 † | 36.630 (0.037) | 13.567 (0.013) | 64.305 (1.738) |
| reduce_sum_squares_strided_read_f64_n1048576 † | 36.609 (0.068) | 21.212 (0.030) | 1407.633 (586.527) |

## API-inclusive eager results

These values include eager dispatch through the `EagerTensor` API and any AD bookkeeping or output wrapping performed by the call.

| Case | tenferro-cuda-eager |
| --- | ---: |
| add_into_f64_n1048576 | 12.946 (0.298) |
| add_read_into_f64_n1048576 | 13.177 (0.606) |
| sub_into_f64_n1048576 | 13.275 (0.424) |
| sub_read_into_f64_n1048576 | 12.981 (0.811) |
| mul_into_f64_n1048576 | 13.504 (0.327) |
| mul_read_into_f64_n1048576 | 13.041 (0.387) |
| div_into_f64_n1048576 | 12.972 (0.497) |
| div_read_into_f64_n1048576 | 12.985 (0.521) |
| neg_into_f64_n1048576 | 8.642 (0.041) |
| neg_read_into_f64_n1048576 | 8.656 (0.043) |
| conj_into_c64_n1048576 | 23.721 (0.137) |
| conj_read_into_c64_n1048576 | 23.770 (0.124) |
| tensordot_f64_n262144 † | 28.315 (0.359) |
| vdot_read_f64_n262144 † | unsupported |
| norm_squared_read_f64_n262144 † | unsupported |
| axpby_read_into_accum_f64_n1048576 † | unsupported |
| dot_general_read_into_f64_s256 | unsupported |
| dot_general_read_into_accum_f64_s256 | unsupported |
| dot_general_read_into_accum_cached_f64_s256 | unsupported |
| add_strided_read_f64_n1048576 | 34.540 (0.102) |
| mul_strided_read_f64_n1048576 | 34.133 (0.029) |
| neg_strided_read_f64_n1048576 | 18.973 (0.045) |
| exp_strided_read_f64_n1048576 | 19.034 (0.062) |
| tanh_strided_read_f64_n1048576 | 19.043 (0.038) |
| reduce_sum_strided_read_f64_n1048576 † | 35.881 (0.053) |
| conj_strided_read_c64_n1048576 | 29.306 (0.209) |
| dot_general_batch_f64_s256 † | 11.825 (0.011) |
| dot_conj_l0r0_c64_n262144 † | 24.298 (0.017) |
| einsum_plan_owned_f64_s256 † | unsupported |
| einsum_plan_read_f64_s256 † | unsupported |
| einsum_plan_strided_read_f64_s256 † | unsupported |
| einsum_plan_into_f64_s256 | unsupported |
| einsum_plan_read_into_f64_s256 | unsupported |
| einsum_plan_read_into_accum_f64_s256 † | unsupported |
| einsum_plan_strided_read_into_f64_s256 † | unsupported |
| einsum_plan_strided_read_into_accum_f64_s256 † | unsupported |
| sub_strided_read_f64_n1048576 | 34.369 (0.039) |
| div_strided_read_f64_n1048576 | 34.160 (0.028) |
| rem_strided_read_f64_n1048576 | 34.175 (0.067) |
| pow_strided_read_f64_n1048576 | 35.926 (0.055) |
| maximum_strided_read_f64_n1048576 | 34.200 (0.065) |
| minimum_strided_read_f64_n1048576 | 34.169 (0.104) |
| abs_strided_read_f64_n1048576 | 18.989 (0.044) |
| sign_strided_read_f64_n1048576 | 19.004 (0.040) |
| expm1_strided_read_f64_n1048576 | 19.233 (0.031) |
| log_strided_read_f64_n1048576 | 19.479 (0.061) |
| log1p_strided_read_f64_n1048576 | 19.479 (0.032) |
| erf_strided_read_f64_n1048576 | 19.777 (0.028) |
| sin_strided_read_f64_n1048576 | 21.349 (0.047) |
| cos_strided_read_f64_n1048576 | 21.308 (0.040) |
| sqrt_strided_read_f64_n1048576 | 18.986 (0.045) |
| rsqrt_strided_read_f64_n1048576 | 18.972 (0.042) |
| reduce_prod_strided_read_f64_n1048576 † | 35.651 (0.040) |
| reduce_max_strided_read_f64_n1048576 † | 36.548 (0.056) |
| reduce_min_strided_read_f64_n1048576 † | 35.965 (0.060) |
| reduce_sum_squares_strided_read_f64_n1048576 † | 35.989 (0.060) |

## Sampling

| Case | Backend | Ops/sample | Samples | Median batch ms | Bytes/op | Copy ratio | Verification error/tolerance |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| abs_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 0.892 | 16777216 | 0.405 | 0 |
| abs_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.245 | 16777216 | 1.473 | 0 |
| abs_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.605 | 16777216 | 0.597 | 0 |
| abs_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.608 | 16777216 | 0.595 | 0 |
| add_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| add_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.387 | 25165824 | 1.400 | 0 |
| add_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.428 | 25165824 | 1.266 | 0 |
| add_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.414 | 25165824 | 1.309 | 0 |
| add_read_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| add_read_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.378 | 25165824 | 1.435 | 0 |
| add_read_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.423 | 25165824 | 1.281 | 0 |
| add_read_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.422 | 25165824 | 1.286 | 0 |
| add_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.076 | 25165824 | 0.504 | 0 |
| add_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.397 | 25165824 | 1.366 | 0 |
| add_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 1.109 | 25165824 | 0.489 | 0 |
| add_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 1.105 | 25165824 | 0.491 | 0 |
| axpby_read_into_accum_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No verified single-call scaled Ref update for alpha=0.5/beta=1; public Ref.addupdate has no alpha parameter. |
| axpby_read_into_accum_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.493 | 25165824 | 1.100 | 0 |
| axpby_read_into_accum_f64_n1048576 | tenferro-cuda-direct | 16 | 15 | 1.756 | 25165824 | 0.154 | 0 |
| axpby_read_into_accum_f64_n1048576 | tenferro-cuda-eager | — | — | — | 25165824 | unavailable | No matching public caller-owned accumulating output API; donation is not output reuse. |
| conj_into_c64_n1048576 | jax-cuda | — | — | — | 33554432 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| conj_into_c64_n1048576 | pytorch-cuda | 16 | 15 | 0.379 | 33554432 | 0.953 | 0 |
| conj_into_c64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.380 | 33554432 | 0.951 | 0 |
| conj_into_c64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.380 | 33554432 | 0.952 | 0 |
| conj_read_into_c64_n1048576 | jax-cuda | — | — | — | 33554432 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| conj_read_into_c64_n1048576 | pytorch-cuda | 16 | 15 | 0.382 | 33554432 | 0.946 | 0 |
| conj_read_into_c64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.379 | 33554432 | 0.953 | 0 |
| conj_read_into_c64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.380 | 33554432 | 0.951 | 0 |
| conj_strided_read_c64_n1048576 | jax-cuda | 16 | 15 | 0.540 | 33554432 | 0.669 | 0 |
| conj_strided_read_c64_n1048576 | pytorch-cuda | 16 | 15 | 0.382 | 33554432 | 0.945 | 0 |
| conj_strided_read_c64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.474 | 33554432 | 0.763 | 0 |
| conj_strided_read_c64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.469 | 33554432 | 0.771 | 0 |
| cos_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 0.829 | 16777216 | 0.436 | 5.905e-08 |
| cos_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.351 | 16777216 | 1.031 | 5.905e-08 |
| cos_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.675 | 16777216 | 0.536 | 5.905e-08 |
| cos_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.682 | 16777216 | 0.530 | 5.905e-08 |
| div_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| div_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.418 | 25165824 | 1.298 | 0 |
| div_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.416 | 25165824 | 1.303 | 0 |
| div_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.415 | 25165824 | 1.306 | 0 |
| div_read_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| div_read_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.420 | 25165824 | 1.290 | 0 |
| div_read_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.430 | 25165824 | 1.262 | 0 |
| div_read_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.416 | 25165824 | 1.305 | 0 |
| div_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.008 | 25165824 | 0.538 | 0 |
| div_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.415 | 25165824 | 1.307 | 0 |
| div_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 1.109 | 25165824 | 0.489 | 0 |
| div_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 1.093 | 25165824 | 0.496 | 0 |
| dot_conj_l0r0_c64_n262144 | jax-cuda | 128 | 15 | 4.213 | 8388624 | 0.172 | 1.221e-05 |
| dot_conj_l0r0_c64_n262144 | pytorch-cuda | 256 | 15 | 3.225 | 8388624 | 0.448 | 1.366e-05 |
| dot_conj_l0r0_c64_n262144 | tenferro-cuda-direct | 128 | 15 | 3.103 | 8388624 | 0.233 | 1.212e-05 |
| dot_conj_l0r0_c64_n262144 | tenferro-cuda-eager | 128 | 15 | 3.110 | 8388624 | 0.232 | 1.212e-05 |
| dot_general_batch_f64_s256 | jax-cuda | 64 | 15 | 2.816 | 3210240 | 0.049 | 0 |
| dot_general_batch_f64_s256 | pytorch-cuda | 128 | 15 | 2.112 | 3210240 | 0.131 | 0 |
| dot_general_batch_f64_s256 | tenferro-cuda-direct | 166 | 15 | 1.957 | 3210240 | 0.183 | 0 |
| dot_general_batch_f64_s256 | tenferro-cuda-eager | 166 | 15 | 1.963 | 3210240 | 0.183 | 0 |
| dot_general_read_into_accum_cached_f64_s256 | jax-cuda | — | — | — | 2097152 | unavailable | No matching public caller-owned output API; allocation-returning dot and donation are different contracts. |
| dot_general_read_into_accum_cached_f64_s256 | pytorch-cuda | 256 | 15 | 2.279 | 2097152 | 0.159 | 0 |
| dot_general_read_into_accum_cached_f64_s256 | tenferro-cuda-direct | 256 | 15 | 2.264 | 2097152 | 0.160 | 0 |
| dot_general_read_into_accum_cached_f64_s256 | tenferro-cuda-eager | — | — | — | 2097152 | unavailable | No matching public caller-owned output API; allocation-returning dot and donation are different contracts. |
| dot_general_read_into_accum_f64_s256 | jax-cuda | — | — | — | 2097152 | unavailable | No matching public caller-owned output API; allocation-returning dot and donation are different contracts. |
| dot_general_read_into_accum_f64_s256 | pytorch-cuda | 256 | 15 | 2.277 | 2097152 | 0.159 | 0 |
| dot_general_read_into_accum_f64_s256 | tenferro-cuda-direct | 256 | 15 | 2.265 | 2097152 | 0.160 | 0 |
| dot_general_read_into_accum_f64_s256 | tenferro-cuda-eager | — | — | — | 2097152 | unavailable | No matching public caller-owned output API; allocation-returning dot and donation are different contracts. |
| dot_general_read_into_f64_s256 | jax-cuda | — | — | — | 2097152 | unavailable | No matching public caller-owned output API; allocation-returning dot and donation are different contracts. |
| dot_general_read_into_f64_s256 | pytorch-cuda | 512 | 15 | 3.882 | 2097152 | 0.186 | 0 |
| dot_general_read_into_f64_s256 | tenferro-cuda-direct | 512 | 15 | 3.852 | 2097152 | 0.188 | 0 |
| dot_general_read_into_f64_s256 | tenferro-cuda-eager | — | — | — | 2097152 | unavailable | No matching public caller-owned output API; allocation-returning dot and donation are different contracts. |
| einsum_plan_into_f64_s256 | jax-cuda | — | — | — | 1070080 | unavailable | No matching single public matrix multiplication with caller-owned output; Ref.set(matmul(...)) and donation change the operation. |
| einsum_plan_into_f64_s256 | pytorch-cuda | 498 | 15 | 3.838 | 1070080 | 0.093 | 1.093e-06 |
| einsum_plan_into_f64_s256 | tenferro-cuda-direct | 498 | 15 | 3.014 | 1070080 | 0.119 | 1.093e-06 |
| einsum_plan_into_f64_s256 | tenferro-cuda-eager | — | — | — | 1070080 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_owned_f64_s256 | jax-cuda | 64 | 15 | 2.060 | 1070080 | 0.022 | 1.093e-06 |
| einsum_plan_owned_f64_s256 | pytorch-cuda | 498 | 15 | 3.855 | 1070080 | 0.093 | 1.093e-06 |
| einsum_plan_owned_f64_s256 | tenferro-cuda-direct | 256 | 15 | 2.248 | 1070080 | 0.082 | 1.093e-06 |
| einsum_plan_owned_f64_s256 | tenferro-cuda-eager | — | — | — | 1070080 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_read_f64_s256 | jax-cuda | 64 | 15 | 2.027 | 1070080 | 0.023 | 1.093e-06 |
| einsum_plan_read_f64_s256 | pytorch-cuda | 498 | 15 | 3.835 | 1070080 | 0.094 | 1.093e-06 |
| einsum_plan_read_f64_s256 | tenferro-cuda-direct | 256 | 15 | 2.248 | 1070080 | 0.082 | 1.093e-06 |
| einsum_plan_read_f64_s256 | tenferro-cuda-eager | — | — | — | 1070080 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_read_into_accum_f64_s256 | jax-cuda | — | — | — | 1608704 | unavailable | No matching single public matrix multiplication with caller-owned output; Ref.set(matmul(...)) and donation change the operation. |
| einsum_plan_read_into_accum_f64_s256 | pytorch-cuda | 256 | 15 | 2.270 | 1608704 | 0.122 | 3.261e-07 |
| einsum_plan_read_into_accum_f64_s256 | tenferro-cuda-direct | 498 | 15 | 3.661 | 1608704 | 0.147 | 3.261e-07 |
| einsum_plan_read_into_accum_f64_s256 | tenferro-cuda-eager | — | — | — | 1608704 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_read_into_f64_s256 | jax-cuda | — | — | — | 1070080 | unavailable | No matching single public matrix multiplication with caller-owned output; Ref.set(matmul(...)) and donation change the operation. |
| einsum_plan_read_into_f64_s256 | pytorch-cuda | 498 | 15 | 3.832 | 1070080 | 0.094 | 1.093e-06 |
| einsum_plan_read_into_f64_s256 | tenferro-cuda-direct | 498 | 15 | 3.016 | 1070080 | 0.119 | 1.093e-06 |
| einsum_plan_read_into_f64_s256 | tenferro-cuda-eager | — | — | — | 1070080 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_strided_read_f64_s256 | jax-cuda | 128 | 15 | 3.657 | 1070080 | 0.025 | 1.093e-06 |
| einsum_plan_strided_read_f64_s256 | pytorch-cuda | 498 | 15 | 3.777 | 1070080 | 0.095 | 1.093e-06 |
| einsum_plan_strided_read_f64_s256 | tenferro-cuda-direct | 128 | 15 | 2.620 | 1070080 | 0.035 | 1.093e-06 |
| einsum_plan_strided_read_f64_s256 | tenferro-cuda-eager | — | — | — | 1070080 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_strided_read_into_accum_f64_s256 | jax-cuda | — | — | — | 1608704 | unavailable | No matching single public matrix multiplication with caller-owned output; Ref.set(matmul(...)) and donation change the operation. |
| einsum_plan_strided_read_into_accum_f64_s256 | pytorch-cuda | 256 | 15 | 2.231 | 1608704 | 0.124 | 3.261e-07 |
| einsum_plan_strided_read_into_accum_f64_s256 | tenferro-cuda-direct | 128 | 15 | 2.452 | 1608704 | 0.057 | 3.261e-07 |
| einsum_plan_strided_read_into_accum_f64_s256 | tenferro-cuda-eager | — | — | — | 1608704 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_strided_read_into_f64_s256 | jax-cuda | — | — | — | 1070080 | unavailable | No matching single public matrix multiplication with caller-owned output; Ref.set(matmul(...)) and donation change the operation. |
| einsum_plan_strided_read_into_f64_s256 | pytorch-cuda | 498 | 15 | 3.786 | 1070080 | 0.095 | 1.093e-06 |
| einsum_plan_strided_read_into_f64_s256 | tenferro-cuda-direct | 128 | 15 | 2.285 | 1070080 | 0.040 | 1.093e-06 |
| einsum_plan_strided_read_into_f64_s256 | tenferro-cuda-eager | — | — | — | 1070080 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| erf_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.201 | 16777216 | 0.301 | 8.536e-08 |
| erf_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.459 | 16777216 | 0.788 | 8.536e-08 |
| erf_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.631 | 16777216 | 0.573 | 8.536e-08 |
| erf_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.633 | 16777216 | 0.571 | 8.536e-08 |
| exp_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.005 | 16777216 | 0.360 | 1.093e-07 |
| exp_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.260 | 16777216 | 1.389 | 1.093e-07 |
| exp_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.608 | 16777216 | 0.595 | 1.093e-07 |
| exp_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.609 | 16777216 | 0.594 | 1.093e-07 |
| expm1_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 0.893 | 16777216 | 0.405 | 7.39e-08 |
| expm1_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.311 | 16777216 | 1.162 | 7.39e-08 |
| expm1_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.613 | 16777216 | 0.589 | 7.39e-08 |
| expm1_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.615 | 16777216 | 0.587 | 7.39e-08 |
| log1p_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 0.928 | 16777216 | 0.389 | 1.106e-07 |
| log1p_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.416 | 16777216 | 0.870 | 1.106e-07 |
| log1p_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.622 | 16777216 | 0.581 | 1.106e-07 |
| log1p_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.623 | 16777216 | 0.580 | 1.106e-07 |
| log_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 0.848 | 16777216 | 0.427 | 4.308e-08 |
| log_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.400 | 16777216 | 0.903 | 4.308e-08 |
| log_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.622 | 16777216 | 0.581 | 4.308e-08 |
| log_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.623 | 16777216 | 0.580 | 4.308e-08 |
| maximum_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.112 | 25165824 | 0.488 | 0 |
| maximum_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.394 | 25165824 | 1.375 | 0 |
| maximum_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 1.109 | 25165824 | 0.489 | 0 |
| maximum_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 1.094 | 25165824 | 0.495 | 0 |
| minimum_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.044 | 25165824 | 0.519 | 0 |
| minimum_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.385 | 25165824 | 1.409 | 0 |
| minimum_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 1.109 | 25165824 | 0.489 | 0 |
| minimum_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 1.093 | 25165824 | 0.496 | 0 |
| mul_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| mul_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.386 | 25165824 | 1.406 | 0 |
| mul_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.427 | 25165824 | 1.269 | 0 |
| mul_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.432 | 25165824 | 1.255 | 0 |
| mul_read_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| mul_read_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.396 | 25165824 | 1.371 | 0 |
| mul_read_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.432 | 25165824 | 1.254 | 0 |
| mul_read_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.417 | 25165824 | 1.299 | 0 |
| mul_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.273 | 25165824 | 0.426 | 0 |
| mul_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.388 | 25165824 | 1.399 | 0 |
| mul_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 1.108 | 25165824 | 0.489 | 0 |
| mul_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 1.092 | 25165824 | 0.496 | 0 |
| neg_into_f64_n1048576 | jax-cuda | — | — | — | 16777216 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| neg_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.244 | 16777216 | 1.482 | 0 |
| neg_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.277 | 16777216 | 1.306 | 0 |
| neg_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.277 | 16777216 | 1.307 | 0 |
| neg_read_into_f64_n1048576 | jax-cuda | — | — | — | 16777216 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| neg_read_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.248 | 16777216 | 1.460 | 0 |
| neg_read_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.277 | 16777216 | 1.305 | 0 |
| neg_read_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.277 | 16777216 | 1.305 | 0 |
| neg_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.141 | 16777216 | 0.317 | 0 |
| neg_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.246 | 16777216 | 1.471 | 0 |
| neg_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.605 | 16777216 | 0.597 | 0 |
| neg_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.607 | 16777216 | 0.595 | 0 |
| norm_squared_read_f64_n262144 | jax-cuda | 64 | 15 | 2.028 | 2097160 | 0.045 | 4.991e-07 |
| norm_squared_read_f64_n262144 | pytorch-cuda | 256 | 15 | 2.395 | 2097160 | 0.151 | 4.991e-07 |
| norm_squared_read_f64_n262144 | tenferro-cuda-direct | 256 | 15 | 2.749 | 2097160 | 0.132 | 4.991e-07 |
| norm_squared_read_f64_n262144 | tenferro-cuda-eager | — | — | — | 2097160 | unavailable | No matching immediate EagerSession reduction method; the direct BackendSession API is measured separately. |
| pow_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.141 | 25165824 | 0.475 | 1.48e-07 |
| pow_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.932 | 25165824 | 0.582 | 1.48e-07 |
| pow_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 1.158 | 25165824 | 0.468 | 1.48e-07 |
| pow_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 1.150 | 25165824 | 0.472 | 1.48e-07 |
| reduce_max_strided_read_f64_n1048576 | jax-cuda | 64 | 15 | 2.816 | 8392704 | 0.128 | 0 |
| reduce_max_strided_read_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.470 | 8392704 | 0.417 | 0 |
| reduce_max_strided_read_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 2.347 | 8392704 | 0.154 | 0 |
| reduce_max_strided_read_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 2.339 | 8392704 | 0.155 | 0 |
| reduce_min_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 2.058 | 8392704 | 0.088 | 0 |
| reduce_min_strided_read_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.473 | 8392704 | 0.417 | 0 |
| reduce_min_strided_read_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 2.344 | 8392704 | 0.154 | 0 |
| reduce_min_strided_read_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 2.302 | 8392704 | 0.157 | 0 |
| reduce_prod_strided_read_f64_n1048576 | jax-cuda | 64 | 15 | 2.512 | 8392704 | 0.144 | 4.995e-06 |
| reduce_prod_strided_read_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.442 | 8392704 | 0.420 | 4.106e-06 |
| reduce_prod_strided_read_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 2.304 | 8392704 | 0.157 | 4.661e-06 |
| reduce_prod_strided_read_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 2.282 | 8392704 | 0.159 | 4.661e-06 |
| reduce_sum_squares_strided_read_f64_n1048576 | jax-cuda | 2 | 15 | 2.815 | 8392704 | 0.004 | 3.311e-07 |
| reduce_sum_squares_strided_read_f64_n1048576 | pytorch-cuda | 128 | 15 | 2.715 | 8392704 | 0.266 | 3.309e-07 |
| reduce_sum_squares_strided_read_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 2.343 | 8392704 | 0.154 | 3.312e-07 |
| reduce_sum_squares_strided_read_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 2.303 | 8392704 | 0.157 | 3.312e-07 |
| reduce_sum_strided_read_f64_n1048576 | jax-cuda | 128 | 15 | 5.783 | 8392704 | 0.125 | 7.159e-06 |
| reduce_sum_strided_read_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.453 | 8392704 | 0.419 | 5.935e-06 |
| reduce_sum_strided_read_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 2.339 | 8392704 | 0.155 | 4.724e-06 |
| reduce_sum_strided_read_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 2.296 | 8392704 | 0.158 | 4.724e-06 |
| rem_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.043 | 25165824 | 0.520 | 0 |
| rem_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.396 | 25165824 | 1.371 | 0 |
| rem_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 1.109 | 25165824 | 0.489 | 0 |
| rem_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 1.094 | 25165824 | 0.496 | 0 |
| rsqrt_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.217 | 16777216 | 0.297 | 6.504e-08 |
| rsqrt_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.244 | 16777216 | 1.483 | 6.504e-08 |
| rsqrt_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.606 | 16777216 | 0.597 | 6.504e-08 |
| rsqrt_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.607 | 16777216 | 0.595 | 6.504e-08 |
| sign_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 0.926 | 16777216 | 0.390 | 0 |
| sign_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.243 | 16777216 | 1.488 | 0 |
| sign_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.606 | 16777216 | 0.596 | 0 |
| sign_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.608 | 16777216 | 0.594 | 0 |
| sin_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 0.986 | 16777216 | 0.366 | 4.153e-08 |
| sin_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.349 | 16777216 | 1.035 | 4.153e-08 |
| sin_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.674 | 16777216 | 0.536 | 4.153e-08 |
| sin_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.683 | 16777216 | 0.529 | 4.153e-08 |
| sqrt_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 0.912 | 16777216 | 0.396 | 0 |
| sqrt_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.247 | 16777216 | 1.464 | 0 |
| sqrt_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.606 | 16777216 | 0.597 | 0 |
| sqrt_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.608 | 16777216 | 0.595 | 0 |
| sub_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| sub_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.384 | 25165824 | 1.410 | 0 |
| sub_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.426 | 25165824 | 1.271 | 0 |
| sub_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.425 | 25165824 | 1.277 | 0 |
| sub_read_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| sub_read_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.390 | 25165824 | 1.390 | 0 |
| sub_read_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.417 | 25165824 | 1.301 | 0 |
| sub_read_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.415 | 25165824 | 1.305 | 0 |
| sub_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.010 | 25165824 | 0.537 | 0 |
| sub_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.394 | 25165824 | 1.377 | 0 |
| sub_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 1.107 | 25165824 | 0.490 | 0 |
| sub_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 1.100 | 25165824 | 0.493 | 0 |
| tanh_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 0.971 | 16777216 | 0.372 | 4.437e-08 |
| tanh_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.260 | 16777216 | 1.391 | 4.437e-08 |
| tanh_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.608 | 16777216 | 0.594 | 4.437e-08 |
| tanh_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.609 | 16777216 | 0.593 | 4.437e-08 |
| tensordot_f64_n262144 | jax-cuda | 32 | 15 | 2.441 | 6291456 | 0.056 | 6.714e-06 |
| tensordot_f64_n262144 | pytorch-cuda | 128 | 15 | 3.235 | 6291456 | 0.168 | 6.714e-06 |
| tensordot_f64_n262144 | tenferro-cuda-direct | 128 | 15 | 3.620 | 6291456 | 0.150 | 6.714e-06 |
| tensordot_f64_n262144 | tenferro-cuda-eager | 128 | 15 | 3.624 | 6291456 | 0.150 | 6.714e-06 |
| vdot_read_f64_n262144 | jax-cuda | 128 | 15 | 3.742 | 4194312 | 0.097 | 2.995e-06 |
| vdot_read_f64_n262144 | pytorch-cuda | 256 | 15 | 2.497 | 4194312 | 0.290 | 2.995e-06 |
| vdot_read_f64_n262144 | tenferro-cuda-direct | 256 | 15 | 2.887 | 4194312 | 0.250 | 2.995e-06 |
| vdot_read_f64_n262144 | tenferro-cuda-eager | — | — | — | 4194312 | unavailable | No matching immediate EagerSession reduction method; the direct BackendSession API is measured separately. |

## Run metadata

```yaml
schema_version: 1
target_profile: nvidia-gpu
suite_id: gpu/reuse_contraction
suite_file: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/data/results/nvidia-gpu/gpu/routine_selection/20261205_082855/gpu_reuse_contraction.yaml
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
  - 0.090267
  - 0.090837
  - 0.090587
  - 0.089385
  - 0.09256
  - 0.091138
  - 0.090106
  - 0.091429
  - 0.092129
  - 0.090377
  - 0.090116
  - 0.090968
  - 0.090317
  - 0.089856
  - 0.090286
  median_ms: 0.090377
  bytes_per_second: 1485087223519.258
  torch_version: 2.11.0+cu128
  cuda_version: '12.8'
  timestamp: '2026-12-05T08:40:59.609889+00:00'
gpu_assignment:
  role: benchmark
  physical_device_index: 0
  device_uuid: GPU-16a255f1-c6ae-432a-2cc4-39eaba54dda4
  cuda_visible_devices: GPU-16a255f1-c6ae-432a-2cc4-39eaba54dda4
  process_device_ordinal: 0
  verification_only: false
collection:
  command: BENCHMARK_TARGET_PROFILE=nvidia-gpu GPU_BENCH_DEVICE=0 BENCH_RUNS=15 BENCH_WARMUPS=3
    ./scripts/run_gpu_public_api.sh reuse_contraction
  devcontainer_config: .devcontainer/cuda/devcontainer.json
  expected_cases: 56
  selected_cases: 56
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
    data/results/nvidia-gpu/gpu/reuse_contraction/20261205_082855/fixtures/manifest.json: 95c52cff0ebd6b2eb1a4bb3baf78a0a8b1d43d81d2696a49fb694663b5c5586e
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
        finished_at: '2026-12-05T08:42:06Z'
      pytorch-cuda:
        arm: pytorch-cuda
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-05T08:41:47Z'
      tenferro-cuda-direct:
        arm: tenferro-cuda-direct
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-05T08:41:16Z'
      tenferro-cuda-eager:
        arm: tenferro-cuda-eager
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-05T08:41:23Z'
  compile:
    case_wall_seconds: 56.455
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
| add_into_f64_n1048576 | tenferro-cuda-direct | add_into_f64_n1048576 untimed 308.9 ms is 4838% of the 6.4 ms timed region (budget 20%) |
| add_read_into_f64_n1048576 | tenferro-cuda-direct | add_read_into_f64_n1048576 untimed 243.0 ms is 3821% of the 6.4 ms timed region (budget 20%) |
| sub_into_f64_n1048576 | tenferro-cuda-direct | sub_into_f64_n1048576 untimed 267.9 ms is 4196% of the 6.4 ms timed region (budget 20%) |
| sub_read_into_f64_n1048576 | tenferro-cuda-direct | sub_read_into_f64_n1048576 untimed 240.3 ms is 3812% of the 6.3 ms timed region (budget 20%) |
| mul_into_f64_n1048576 | tenferro-cuda-direct | mul_into_f64_n1048576 untimed 243.5 ms is 3807% of the 6.4 ms timed region (budget 20%) |
| mul_read_into_f64_n1048576 | tenferro-cuda-direct | mul_read_into_f64_n1048576 untimed 247.6 ms is 3812% of the 6.5 ms timed region (budget 20%) |
| div_into_f64_n1048576 | tenferro-cuda-direct | div_into_f64_n1048576 untimed 238.6 ms is 3793% of the 6.3 ms timed region (budget 20%) |
| div_read_into_f64_n1048576 | tenferro-cuda-direct | div_read_into_f64_n1048576 untimed 242.7 ms is 3793% of the 6.4 ms timed region (budget 20%) |
| neg_into_f64_n1048576 | tenferro-cuda-direct | neg_into_f64_n1048576 untimed 250.5 ms is 6036% of the 4.2 ms timed region (budget 20%) |
| neg_read_into_f64_n1048576 | tenferro-cuda-direct | neg_read_into_f64_n1048576 untimed 237.4 ms is 5712% of the 4.2 ms timed region (budget 20%) |
| conj_into_c64_n1048576 | tenferro-cuda-direct | conj_into_c64_n1048576 untimed 257.5 ms is 4518% of the 5.7 ms timed region (budget 20%) |
| conj_read_into_c64_n1048576 | tenferro-cuda-direct | conj_read_into_c64_n1048576 untimed 244.3 ms is 4293% of the 5.7 ms timed region (budget 20%) |
| tensordot_f64_n262144 | tenferro-cuda-direct | tensordot_f64_n262144 untimed 1580.8 ms is 2899% of the 54.5 ms timed region (budget 20%) |
| vdot_read_f64_n262144 | tenferro-cuda-direct | vdot_read_f64_n262144 untimed 16.3 ms is 38% of the 43.3 ms timed region (budget 20%) |
| norm_squared_read_f64_n262144 | tenferro-cuda-direct | norm_squared_read_f64_n262144 untimed 9.6 ms is 23% of the 41.3 ms timed region (budget 20%) |
| axpby_read_into_accum_f64_n1048576 | tenferro-cuda-direct | axpby_read_into_accum_f64_n1048576 untimed 257.8 ms is 979% of the 26.3 ms timed region (budget 20%) |
| dot_general_read_into_f64_s256 | tenferro-cuda-direct | dot_general_read_into_f64_s256 untimed 198.1 ms is 343% of the 57.8 ms timed region (budget 20%) |
| dot_general_read_into_accum_f64_s256 | tenferro-cuda-direct | dot_general_read_into_accum_f64_s256 untimed 222.7 ms is 655% of the 34.0 ms timed region (budget 20%) |
| dot_general_read_into_accum_cached_f64_s256 | tenferro-cuda-direct | dot_general_read_into_accum_cached_f64_s256 untimed 195.7 ms is 576% of the 34.0 ms timed region (budget 20%) |
| add_strided_read_f64_n1048576 | tenferro-cuda-direct | add_strided_read_f64_n1048576 untimed 76.6 ms is 460% of the 16.6 ms timed region (budget 20%) |
| mul_strided_read_f64_n1048576 | tenferro-cuda-direct | mul_strided_read_f64_n1048576 untimed 71.0 ms is 427% of the 16.6 ms timed region (budget 20%) |
| neg_strided_read_f64_n1048576 | tenferro-cuda-direct | neg_strided_read_f64_n1048576 untimed 59.5 ms is 656% of the 9.1 ms timed region (budget 20%) |
| exp_strided_read_f64_n1048576 | tenferro-cuda-direct | exp_strided_read_f64_n1048576 untimed 63.6 ms is 698% of the 9.1 ms timed region (budget 20%) |
| tanh_strided_read_f64_n1048576 | tenferro-cuda-direct | tanh_strided_read_f64_n1048576 untimed 67.0 ms is 734% of the 9.1 ms timed region (budget 20%) |
| reduce_sum_strided_read_f64_n1048576 | tenferro-cuda-direct | reduce_sum_strided_read_f64_n1048576 untimed 16.2 ms is 46% of the 35.1 ms timed region (budget 20%) |
| conj_strided_read_c64_n1048576 | tenferro-cuda-direct | conj_strided_read_c64_n1048576 untimed 93.5 ms is 1316% of the 7.1 ms timed region (budget 20%) |
| dot_general_batch_f64_s256 | tenferro-cuda-direct | dot_general_batch_f64_s256 untimed 19.2 ms is 65% of the 29.4 ms timed region (budget 20%) |
| dot_conj_l0r0_c64_n262144 | tenferro-cuda-direct | dot_conj_l0r0_c64_n262144 untimed 15.6 ms is 33% of the 46.6 ms timed region (budget 20%) |
| einsum_plan_owned_f64_s256 | tenferro-cuda-direct | einsum_plan_owned_f64_s256 untimed 11.3 ms is 34% of the 33.8 ms timed region (budget 20%) |
| einsum_plan_read_f64_s256 | tenferro-cuda-direct | einsum_plan_read_f64_s256 untimed 11.8 ms is 35% of the 33.7 ms timed region (budget 20%) |
| einsum_plan_strided_read_f64_s256 | tenferro-cuda-direct | einsum_plan_strided_read_f64_s256 untimed 14.7 ms is 37% of the 39.3 ms timed region (budget 20%) |
| einsum_plan_into_f64_s256 | tenferro-cuda-direct | einsum_plan_into_f64_s256 untimed 310.3 ms is 686% of the 45.2 ms timed region (budget 20%) |
| einsum_plan_read_into_f64_s256 | tenferro-cuda-direct | einsum_plan_read_into_f64_s256 untimed 324.8 ms is 718% of the 45.2 ms timed region (budget 20%) |
| einsum_plan_read_into_accum_f64_s256 | tenferro-cuda-direct | einsum_plan_read_into_accum_f64_s256 untimed 352.1 ms is 641% of the 54.9 ms timed region (budget 20%) |
| einsum_plan_strided_read_into_f64_s256 | tenferro-cuda-direct | einsum_plan_strided_read_into_f64_s256 untimed 316.2 ms is 921% of the 34.3 ms timed region (budget 20%) |
| einsum_plan_strided_read_into_accum_f64_s256 | tenferro-cuda-direct | einsum_plan_strided_read_into_accum_f64_s256 untimed 337.0 ms is 915% of the 36.8 ms timed region (budget 20%) |
| sub_strided_read_f64_n1048576 | tenferro-cuda-direct | sub_strided_read_f64_n1048576 untimed 73.0 ms is 439% of the 16.6 ms timed region (budget 20%) |
| div_strided_read_f64_n1048576 | tenferro-cuda-direct | div_strided_read_f64_n1048576 untimed 69.3 ms is 417% of the 16.6 ms timed region (budget 20%) |
| rem_strided_read_f64_n1048576 | tenferro-cuda-direct | rem_strided_read_f64_n1048576 untimed 69.1 ms is 415% of the 16.6 ms timed region (budget 20%) |
| pow_strided_read_f64_n1048576 | tenferro-cuda-direct | pow_strided_read_f64_n1048576 untimed 71.6 ms is 412% of the 17.4 ms timed region (budget 20%) |
| maximum_strided_read_f64_n1048576 | tenferro-cuda-direct | maximum_strided_read_f64_n1048576 untimed 72.6 ms is 437% of the 16.6 ms timed region (budget 20%) |
| minimum_strided_read_f64_n1048576 | tenferro-cuda-direct | minimum_strided_read_f64_n1048576 untimed 69.4 ms is 417% of the 16.6 ms timed region (budget 20%) |
| abs_strided_read_f64_n1048576 | tenferro-cuda-direct | abs_strided_read_f64_n1048576 untimed 58.2 ms is 640% of the 9.1 ms timed region (budget 20%) |
| sign_strided_read_f64_n1048576 | tenferro-cuda-direct | sign_strided_read_f64_n1048576 untimed 61.0 ms is 671% of the 9.1 ms timed region (budget 20%) |
| expm1_strided_read_f64_n1048576 | tenferro-cuda-direct | expm1_strided_read_f64_n1048576 untimed 62.2 ms is 675% of the 9.2 ms timed region (budget 20%) |
| log_strided_read_f64_n1048576 | tenferro-cuda-direct | log_strided_read_f64_n1048576 untimed 63.9 ms is 685% of the 9.3 ms timed region (budget 20%) |
| log1p_strided_read_f64_n1048576 | tenferro-cuda-direct | log1p_strided_read_f64_n1048576 untimed 64.9 ms is 696% of the 9.3 ms timed region (budget 20%) |
| erf_strided_read_f64_n1048576 | tenferro-cuda-direct | erf_strided_read_f64_n1048576 untimed 70.3 ms is 743% of the 9.5 ms timed region (budget 20%) |
| sin_strided_read_f64_n1048576 | tenferro-cuda-direct | sin_strided_read_f64_n1048576 untimed 62.5 ms is 618% of the 10.1 ms timed region (budget 20%) |
| cos_strided_read_f64_n1048576 | tenferro-cuda-direct | cos_strided_read_f64_n1048576 untimed 62.7 ms is 619% of the 10.1 ms timed region (budget 20%) |
| sqrt_strided_read_f64_n1048576 | tenferro-cuda-direct | sqrt_strided_read_f64_n1048576 untimed 65.7 ms is 723% of the 9.1 ms timed region (budget 20%) |
| rsqrt_strided_read_f64_n1048576 | tenferro-cuda-direct | rsqrt_strided_read_f64_n1048576 untimed 68.1 ms is 749% of the 9.1 ms timed region (budget 20%) |
| reduce_prod_strided_read_f64_n1048576 | tenferro-cuda-direct | reduce_prod_strided_read_f64_n1048576 untimed 13.6 ms is 39% of the 34.6 ms timed region (budget 20%) |
| reduce_max_strided_read_f64_n1048576 | tenferro-cuda-direct | reduce_max_strided_read_f64_n1048576 untimed 13.4 ms is 38% of the 35.2 ms timed region (budget 20%) |
| reduce_min_strided_read_f64_n1048576 | tenferro-cuda-direct | reduce_min_strided_read_f64_n1048576 untimed 13.3 ms is 38% of the 35.2 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_f64_n1048576 | tenferro-cuda-direct | reduce_sum_squares_strided_read_f64_n1048576 untimed 13.3 ms is 38% of the 35.1 ms timed region (budget 20%) |
| add_into_f64_n1048576 | tenferro-cuda-eager | add_into_f64_n1048576 untimed 319.0 ms is 5104% of the 6.3 ms timed region (budget 20%) |
| add_read_into_f64_n1048576 | tenferro-cuda-eager | add_read_into_f64_n1048576 untimed 238.7 ms is 3774% of the 6.3 ms timed region (budget 20%) |
| sub_into_f64_n1048576 | tenferro-cuda-eager | sub_into_f64_n1048576 untimed 289.6 ms is 3860% of the 7.5 ms timed region (budget 20%) |
| sub_read_into_f64_n1048576 | tenferro-cuda-eager | sub_read_into_f64_n1048576 untimed 237.8 ms is 3765% of the 6.3 ms timed region (budget 20%) |
| mul_into_f64_n1048576 | tenferro-cuda-eager | mul_into_f64_n1048576 untimed 233.9 ms is 3626% of the 6.5 ms timed region (budget 20%) |
| mul_read_into_f64_n1048576 | tenferro-cuda-eager | mul_read_into_f64_n1048576 untimed 241.3 ms is 3829% of the 6.3 ms timed region (budget 20%) |
| div_into_f64_n1048576 | tenferro-cuda-eager | div_into_f64_n1048576 untimed 234.8 ms is 3753% of the 6.3 ms timed region (budget 20%) |
| div_read_into_f64_n1048576 | tenferro-cuda-eager | div_read_into_f64_n1048576 untimed 240.1 ms is 3823% of the 6.3 ms timed region (budget 20%) |
| neg_into_f64_n1048576 | tenferro-cuda-eager | neg_into_f64_n1048576 untimed 244.8 ms is 5903% of the 4.1 ms timed region (budget 20%) |
| neg_read_into_f64_n1048576 | tenferro-cuda-eager | neg_read_into_f64_n1048576 untimed 235.9 ms is 5682% of the 4.2 ms timed region (budget 20%) |
| conj_into_c64_n1048576 | tenferro-cuda-eager | conj_into_c64_n1048576 untimed 248.3 ms is 4360% of the 5.7 ms timed region (budget 20%) |
| conj_read_into_c64_n1048576 | tenferro-cuda-eager | conj_read_into_c64_n1048576 untimed 249.3 ms is 4370% of the 5.7 ms timed region (budget 20%) |
| tensordot_f64_n262144 | tenferro-cuda-eager | tensordot_f64_n262144 untimed 1612.4 ms is 2949% of the 54.7 ms timed region (budget 20%) |
| add_strided_read_f64_n1048576 | tenferro-cuda-eager | add_strided_read_f64_n1048576 untimed 58.4 ms is 353% of the 16.6 ms timed region (budget 20%) |
| mul_strided_read_f64_n1048576 | tenferro-cuda-eager | mul_strided_read_f64_n1048576 untimed 56.4 ms is 344% of the 16.4 ms timed region (budget 20%) |
| neg_strided_read_f64_n1048576 | tenferro-cuda-eager | neg_strided_read_f64_n1048576 untimed 49.3 ms is 541% of the 9.1 ms timed region (budget 20%) |
| exp_strided_read_f64_n1048576 | tenferro-cuda-eager | exp_strided_read_f64_n1048576 untimed 42.9 ms is 469% of the 9.1 ms timed region (budget 20%) |
| tanh_strided_read_f64_n1048576 | tenferro-cuda-eager | tanh_strided_read_f64_n1048576 untimed 44.8 ms is 490% of the 9.1 ms timed region (budget 20%) |
| reduce_sum_strided_read_f64_n1048576 | tenferro-cuda-eager | reduce_sum_strided_read_f64_n1048576 untimed 10.4 ms is 30% of the 34.4 ms timed region (budget 20%) |
| conj_strided_read_c64_n1048576 | tenferro-cuda-eager | conj_strided_read_c64_n1048576 untimed 52.5 ms is 747% of the 7.0 ms timed region (budget 20%) |
| dot_general_batch_f64_s256 | tenferro-cuda-eager | dot_general_batch_f64_s256 untimed 15.3 ms is 52% of the 29.4 ms timed region (budget 20%) |
| dot_conj_l0r0_c64_n262144 | tenferro-cuda-eager | dot_conj_l0r0_c64_n262144 untimed 9.4 ms is 20% of the 46.7 ms timed region (budget 20%) |
| sub_strided_read_f64_n1048576 | tenferro-cuda-eager | sub_strided_read_f64_n1048576 untimed 55.4 ms is 336% of the 16.5 ms timed region (budget 20%) |
| div_strided_read_f64_n1048576 | tenferro-cuda-eager | div_strided_read_f64_n1048576 untimed 56.7 ms is 346% of the 16.4 ms timed region (budget 20%) |
| rem_strided_read_f64_n1048576 | tenferro-cuda-eager | rem_strided_read_f64_n1048576 untimed 56.7 ms is 346% of the 16.4 ms timed region (budget 20%) |
| pow_strided_read_f64_n1048576 | tenferro-cuda-eager | pow_strided_read_f64_n1048576 untimed 59.0 ms is 342% of the 17.2 ms timed region (budget 20%) |
| maximum_strided_read_f64_n1048576 | tenferro-cuda-eager | maximum_strided_read_f64_n1048576 untimed 56.8 ms is 346% of the 16.4 ms timed region (budget 20%) |
| minimum_strided_read_f64_n1048576 | tenferro-cuda-eager | minimum_strided_read_f64_n1048576 untimed 56.9 ms is 346% of the 16.4 ms timed region (budget 20%) |
| abs_strided_read_f64_n1048576 | tenferro-cuda-eager | abs_strided_read_f64_n1048576 untimed 50.4 ms is 553% of the 9.1 ms timed region (budget 20%) |
| sign_strided_read_f64_n1048576 | tenferro-cuda-eager | sign_strided_read_f64_n1048576 untimed 42.2 ms is 463% of the 9.1 ms timed region (budget 20%) |
| expm1_strided_read_f64_n1048576 | tenferro-cuda-eager | expm1_strided_read_f64_n1048576 untimed 43.4 ms is 470% of the 9.2 ms timed region (budget 20%) |
| log_strided_read_f64_n1048576 | tenferro-cuda-eager | log_strided_read_f64_n1048576 untimed 42.3 ms is 453% of the 9.4 ms timed region (budget 20%) |
| log1p_strided_read_f64_n1048576 | tenferro-cuda-eager | log1p_strided_read_f64_n1048576 untimed 46.3 ms is 495% of the 9.4 ms timed region (budget 20%) |
| erf_strided_read_f64_n1048576 | tenferro-cuda-eager | erf_strided_read_f64_n1048576 untimed 51.4 ms is 542% of the 9.5 ms timed region (budget 20%) |
| sin_strided_read_f64_n1048576 | tenferro-cuda-eager | sin_strided_read_f64_n1048576 untimed 43.2 ms is 422% of the 10.2 ms timed region (budget 20%) |
| cos_strided_read_f64_n1048576 | tenferro-cuda-eager | cos_strided_read_f64_n1048576 untimed 42.9 ms is 419% of the 10.2 ms timed region (budget 20%) |
| sqrt_strided_read_f64_n1048576 | tenferro-cuda-eager | sqrt_strided_read_f64_n1048576 untimed 42.4 ms is 466% of the 9.1 ms timed region (budget 20%) |
| rsqrt_strided_read_f64_n1048576 | tenferro-cuda-eager | rsqrt_strided_read_f64_n1048576 untimed 48.5 ms is 532% of the 9.1 ms timed region (budget 20%) |
| reduce_prod_strided_read_f64_n1048576 | tenferro-cuda-eager | reduce_prod_strided_read_f64_n1048576 untimed 7.4 ms is 22% of the 34.2 ms timed region (budget 20%) |
| reduce_max_strided_read_f64_n1048576 | tenferro-cuda-eager | reduce_max_strided_read_f64_n1048576 untimed 7.3 ms is 21% of the 35.1 ms timed region (budget 20%) |
| reduce_min_strided_read_f64_n1048576 | tenferro-cuda-eager | reduce_min_strided_read_f64_n1048576 untimed 7.2 ms is 21% of the 34.5 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_f64_n1048576 | tenferro-cuda-eager | reduce_sum_squares_strided_read_f64_n1048576 untimed 7.2 ms is 21% of the 34.5 ms timed region (budget 20%) |
| add_into_f64_n1048576 | pytorch-cuda | add_into_f64_n1048576 untimed 830.7 ms is 14379% of the 5.8 ms timed region (budget 20%) |
| add_read_into_f64_n1048576 | pytorch-cuda | add_read_into_f64_n1048576 untimed 674.4 ms is 11927% of the 5.7 ms timed region (budget 20%) |
| sub_into_f64_n1048576 | pytorch-cuda | sub_into_f64_n1048576 untimed 656.3 ms is 11384% of the 5.8 ms timed region (budget 20%) |
| sub_read_into_f64_n1048576 | pytorch-cuda | sub_read_into_f64_n1048576 untimed 633.4 ms is 10832% of the 5.8 ms timed region (budget 20%) |
| mul_into_f64_n1048576 | pytorch-cuda | mul_into_f64_n1048576 untimed 608.1 ms is 10533% of the 5.8 ms timed region (budget 20%) |
| mul_read_into_f64_n1048576 | pytorch-cuda | mul_read_into_f64_n1048576 untimed 572.8 ms is 9642% of the 5.9 ms timed region (budget 20%) |
| div_into_f64_n1048576 | pytorch-cuda | div_into_f64_n1048576 untimed 633.0 ms is 10095% of the 6.3 ms timed region (budget 20%) |
| div_read_into_f64_n1048576 | pytorch-cuda | div_read_into_f64_n1048576 untimed 353.3 ms is 5607% of the 6.3 ms timed region (budget 20%) |
| neg_into_f64_n1048576 | pytorch-cuda | neg_into_f64_n1048576 untimed 611.9 ms is 16713% of the 3.7 ms timed region (budget 20%) |
| neg_read_into_f64_n1048576 | pytorch-cuda | neg_read_into_f64_n1048576 untimed 634.2 ms is 17065% of the 3.7 ms timed region (budget 20%) |
| conj_into_c64_n1048576 | pytorch-cuda | conj_into_c64_n1048576 untimed 177.1 ms is 3110% of the 5.7 ms timed region (budget 20%) |
| conj_read_into_c64_n1048576 | pytorch-cuda | conj_read_into_c64_n1048576 untimed 257.4 ms is 4493% of the 5.7 ms timed region (budget 20%) |
| tensordot_f64_n262144 | pytorch-cuda | tensordot_f64_n262144 untimed 49.0 ms is 100% of the 48.7 ms timed region (budget 20%) |
| vdot_read_f64_n262144 | pytorch-cuda | vdot_read_f64_n262144 untimed 8.7 ms is 23% of the 37.6 ms timed region (budget 20%) |
| norm_squared_read_f64_n262144 | pytorch-cuda | norm_squared_read_f64_n262144 untimed 7.2 ms is 20% of the 35.9 ms timed region (budget 20%) |
| axpby_read_into_accum_f64_n1048576 | pytorch-cuda | axpby_read_into_accum_f64_n1048576 untimed 512.2 ms is 6917% of the 7.4 ms timed region (budget 20%) |
| dot_general_read_into_f64_s256 | pytorch-cuda | dot_general_read_into_f64_s256 untimed 30.6 ms is 52% of the 58.2 ms timed region (budget 20%) |
| dot_general_read_into_accum_f64_s256 | pytorch-cuda | dot_general_read_into_accum_f64_s256 untimed 41.2 ms is 120% of the 34.2 ms timed region (budget 20%) |
| dot_general_read_into_accum_cached_f64_s256 | pytorch-cuda | dot_general_read_into_accum_cached_f64_s256 untimed 25.8 ms is 75% of the 34.2 ms timed region (budget 20%) |
| add_strided_read_f64_n1048576 | pytorch-cuda | add_strided_read_f64_n1048576 untimed 753.1 ms is 12682% of the 5.9 ms timed region (budget 20%) |
| mul_strided_read_f64_n1048576 | pytorch-cuda | mul_strided_read_f64_n1048576 untimed 677.4 ms is 11708% of the 5.8 ms timed region (budget 20%) |
| neg_strided_read_f64_n1048576 | pytorch-cuda | neg_strided_read_f64_n1048576 untimed 606.0 ms is 16419% of the 3.7 ms timed region (budget 20%) |
| exp_strided_read_f64_n1048576 | pytorch-cuda | exp_strided_read_f64_n1048576 untimed 671.8 ms is 17136% of the 3.9 ms timed region (budget 20%) |
| tanh_strided_read_f64_n1048576 | pytorch-cuda | tanh_strided_read_f64_n1048576 untimed 640.4 ms is 16449% of the 3.9 ms timed region (budget 20%) |
| reduce_sum_strided_read_f64_n1048576 | pytorch-cuda | reduce_sum_strided_read_f64_n1048576 untimed 20.4 ms is 39% of the 51.8 ms timed region (budget 20%) |
| conj_strided_read_c64_n1048576 | pytorch-cuda | conj_strided_read_c64_n1048576 untimed 907.5 ms is 15832% of the 5.7 ms timed region (budget 20%) |
| dot_general_batch_f64_s256 | pytorch-cuda | dot_general_batch_f64_s256 untimed 25.5 ms is 80% of the 31.7 ms timed region (budget 20%) |
| dot_conj_l0r0_c64_n262144 | pytorch-cuda | dot_conj_l0r0_c64_n262144 untimed 10.0 ms is 21% of the 48.4 ms timed region (budget 20%) |
| einsum_plan_owned_f64_s256 | pytorch-cuda | einsum_plan_owned_f64_s256 untimed 14.6 ms is 25% of the 57.8 ms timed region (budget 20%) |
| einsum_plan_read_f64_s256 | pytorch-cuda | einsum_plan_read_f64_s256 untimed 14.4 ms is 25% of the 57.5 ms timed region (budget 20%) |
| einsum_plan_strided_read_f64_s256 | pytorch-cuda | einsum_plan_strided_read_f64_s256 untimed 14.4 ms is 25% of the 56.6 ms timed region (budget 20%) |
| einsum_plan_into_f64_s256 | pytorch-cuda | einsum_plan_into_f64_s256 untimed 12.6 ms is 22% of the 57.6 ms timed region (budget 20%) |
| einsum_plan_read_into_f64_s256 | pytorch-cuda | einsum_plan_read_into_f64_s256 untimed 21.8 ms is 38% of the 57.5 ms timed region (budget 20%) |
| einsum_plan_read_into_accum_f64_s256 | pytorch-cuda | einsum_plan_read_into_accum_f64_s256 untimed 26.3 ms is 77% of the 34.1 ms timed region (budget 20%) |
| einsum_plan_strided_read_into_f64_s256 | pytorch-cuda | einsum_plan_strided_read_into_f64_s256 untimed 12.7 ms is 22% of the 56.8 ms timed region (budget 20%) |
| einsum_plan_strided_read_into_accum_f64_s256 | pytorch-cuda | einsum_plan_strided_read_into_accum_f64_s256 untimed 26.1 ms is 78% of the 33.5 ms timed region (budget 20%) |
| sub_strided_read_f64_n1048576 | pytorch-cuda | sub_strided_read_f64_n1048576 untimed 693.1 ms is 11730% of the 5.9 ms timed region (budget 20%) |
| div_strided_read_f64_n1048576 | pytorch-cuda | div_strided_read_f64_n1048576 untimed 639.5 ms is 10258% of the 6.2 ms timed region (budget 20%) |
| rem_strided_read_f64_n1048576 | pytorch-cuda | rem_strided_read_f64_n1048576 untimed 657.6 ms is 11108% of the 5.9 ms timed region (budget 20%) |
| pow_strided_read_f64_n1048576 | pytorch-cuda | pow_strided_read_f64_n1048576 untimed 684.4 ms is 4896% of the 14.0 ms timed region (budget 20%) |
| maximum_strided_read_f64_n1048576 | pytorch-cuda | maximum_strided_read_f64_n1048576 untimed 602.9 ms is 10183% of the 5.9 ms timed region (budget 20%) |
| minimum_strided_read_f64_n1048576 | pytorch-cuda | minimum_strided_read_f64_n1048576 untimed 291.4 ms is 5053% of the 5.8 ms timed region (budget 20%) |
| abs_strided_read_f64_n1048576 | pytorch-cuda | abs_strided_read_f64_n1048576 untimed 252.2 ms is 6840% of the 3.7 ms timed region (budget 20%) |
| sign_strided_read_f64_n1048576 | pytorch-cuda | sign_strided_read_f64_n1048576 untimed 284.2 ms is 7807% of the 3.6 ms timed region (budget 20%) |
| expm1_strided_read_f64_n1048576 | pytorch-cuda | expm1_strided_read_f64_n1048576 untimed 287.5 ms is 6158% of the 4.7 ms timed region (budget 20%) |
| log_strided_read_f64_n1048576 | pytorch-cuda | log_strided_read_f64_n1048576 untimed 607.9 ms is 10129% of the 6.0 ms timed region (budget 20%) |
| log1p_strided_read_f64_n1048576 | pytorch-cuda | log1p_strided_read_f64_n1048576 untimed 646.8 ms is 10366% of the 6.2 ms timed region (budget 20%) |
| erf_strided_read_f64_n1048576 | pytorch-cuda | erf_strided_read_f64_n1048576 untimed 581.2 ms is 8447% of the 6.9 ms timed region (budget 20%) |
| sin_strided_read_f64_n1048576 | pytorch-cuda | sin_strided_read_f64_n1048576 untimed 581.0 ms is 11059% of the 5.3 ms timed region (budget 20%) |
| cos_strided_read_f64_n1048576 | pytorch-cuda | cos_strided_read_f64_n1048576 untimed 638.7 ms is 12129% of the 5.3 ms timed region (budget 20%) |
| sqrt_strided_read_f64_n1048576 | pytorch-cuda | sqrt_strided_read_f64_n1048576 untimed 655.9 ms is 17716% of the 3.7 ms timed region (budget 20%) |
| rsqrt_strided_read_f64_n1048576 | pytorch-cuda | rsqrt_strided_read_f64_n1048576 untimed 611.8 ms is 16727% of the 3.7 ms timed region (budget 20%) |
| reduce_prod_strided_read_f64_n1048576 | pytorch-cuda | reduce_prod_strided_read_f64_n1048576 untimed 530.4 ms is 1027% of the 51.6 ms timed region (budget 20%) |
| reduce_max_strided_read_f64_n1048576 | pytorch-cuda | reduce_max_strided_read_f64_n1048576 untimed 14.9 ms is 29% of the 52.1 ms timed region (budget 20%) |
| reduce_min_strided_read_f64_n1048576 | pytorch-cuda | reduce_min_strided_read_f64_n1048576 untimed 16.2 ms is 31% of the 52.1 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_f64_n1048576 | pytorch-cuda | reduce_sum_squares_strided_read_f64_n1048576 untimed 46.5 ms is 114% of the 40.7 ms timed region (budget 20%) |
| tensordot_f64_n262144 | jax-cuda | tensordot_f64_n262144 untimed 591.8 ms is 1613% of the 36.7 ms timed region (budget 20%) |
| vdot_read_f64_n262144 | jax-cuda | vdot_read_f64_n262144 untimed 128.6 ms is 231% of the 55.7 ms timed region (budget 20%) |
| norm_squared_read_f64_n262144 | jax-cuda | norm_squared_read_f64_n262144 untimed 8.6 ms is 28% of the 30.4 ms timed region (budget 20%) |
| add_strided_read_f64_n1048576 | jax-cuda | add_strided_read_f64_n1048576 untimed 1114.5 ms is 7014% of the 15.9 ms timed region (budget 20%) |
| mul_strided_read_f64_n1048576 | jax-cuda | mul_strided_read_f64_n1048576 untimed 862.5 ms is 4760% of the 18.1 ms timed region (budget 20%) |
| neg_strided_read_f64_n1048576 | jax-cuda | neg_strided_read_f64_n1048576 untimed 489.8 ms is 2969% of the 16.5 ms timed region (budget 20%) |
| exp_strided_read_f64_n1048576 | jax-cuda | exp_strided_read_f64_n1048576 untimed 718.6 ms is 4656% of the 15.4 ms timed region (budget 20%) |
| tanh_strided_read_f64_n1048576 | jax-cuda | tanh_strided_read_f64_n1048576 untimed 814.8 ms is 5430% of the 15.0 ms timed region (budget 20%) |
| reduce_sum_strided_read_f64_n1048576 | jax-cuda | reduce_sum_strided_read_f64_n1048576 untimed 177.2 ms is 223% of the 79.4 ms timed region (budget 20%) |
| conj_strided_read_c64_n1048576 | jax-cuda | conj_strided_read_c64_n1048576 untimed 946.5 ms is 11721% of the 8.1 ms timed region (budget 20%) |
| dot_general_batch_f64_s256 | jax-cuda | dot_general_batch_f64_s256 untimed 433.8 ms is 1025% of the 42.3 ms timed region (budget 20%) |
| dot_conj_l0r0_c64_n262144 | jax-cuda | dot_conj_l0r0_c64_n262144 untimed 61.4 ms is 98% of the 62.4 ms timed region (budget 20%) |
| einsum_plan_owned_f64_s256 | jax-cuda | einsum_plan_owned_f64_s256 untimed 349.8 ms is 1122% of the 31.2 ms timed region (budget 20%) |
| einsum_plan_read_f64_s256 | jax-cuda | einsum_plan_read_f64_s256 untimed 10.5 ms is 34% of the 30.5 ms timed region (budget 20%) |
| einsum_plan_strided_read_f64_s256 | jax-cuda | einsum_plan_strided_read_f64_s256 untimed 157.9 ms is 287% of the 55.0 ms timed region (budget 20%) |
| sub_strided_read_f64_n1048576 | jax-cuda | sub_strided_read_f64_n1048576 untimed 796.6 ms is 5231% of the 15.2 ms timed region (budget 20%) |
| div_strided_read_f64_n1048576 | jax-cuda | div_strided_read_f64_n1048576 untimed 858.6 ms is 5655% of the 15.2 ms timed region (budget 20%) |
| rem_strided_read_f64_n1048576 | jax-cuda | rem_strided_read_f64_n1048576 untimed 463.5 ms is 2959% of the 15.7 ms timed region (budget 20%) |
| pow_strided_read_f64_n1048576 | jax-cuda | pow_strided_read_f64_n1048576 untimed 906.4 ms is 5323% of the 17.0 ms timed region (budget 20%) |
| maximum_strided_read_f64_n1048576 | jax-cuda | maximum_strided_read_f64_n1048576 untimed 522.5 ms is 3132% of the 16.7 ms timed region (budget 20%) |
| minimum_strided_read_f64_n1048576 | jax-cuda | minimum_strided_read_f64_n1048576 untimed 834.2 ms is 5297% of the 15.8 ms timed region (budget 20%) |
| abs_strided_read_f64_n1048576 | jax-cuda | abs_strided_read_f64_n1048576 untimed 703.4 ms is 5289% of the 13.3 ms timed region (budget 20%) |
| sign_strided_read_f64_n1048576 | jax-cuda | sign_strided_read_f64_n1048576 untimed 777.3 ms is 5538% of the 14.0 ms timed region (budget 20%) |
| expm1_strided_read_f64_n1048576 | jax-cuda | expm1_strided_read_f64_n1048576 untimed 621.7 ms is 4656% of the 13.4 ms timed region (budget 20%) |
| log_strided_read_f64_n1048576 | jax-cuda | log_strided_read_f64_n1048576 untimed 594.6 ms is 4637% of the 12.8 ms timed region (budget 20%) |
| log1p_strided_read_f64_n1048576 | jax-cuda | log1p_strided_read_f64_n1048576 untimed 547.4 ms is 3966% of the 13.8 ms timed region (budget 20%) |
| erf_strided_read_f64_n1048576 | jax-cuda | erf_strided_read_f64_n1048576 untimed 551.8 ms is 3069% of the 18.0 ms timed region (budget 20%) |
| sin_strided_read_f64_n1048576 | jax-cuda | sin_strided_read_f64_n1048576 untimed 377.2 ms is 2513% of the 15.0 ms timed region (budget 20%) |
| cos_strided_read_f64_n1048576 | jax-cuda | cos_strided_read_f64_n1048576 untimed 306.3 ms is 2448% of the 12.5 ms timed region (budget 20%) |
| sqrt_strided_read_f64_n1048576 | jax-cuda | sqrt_strided_read_f64_n1048576 untimed 264.3 ms is 1928% of the 13.7 ms timed region (budget 20%) |
| rsqrt_strided_read_f64_n1048576 | jax-cuda | rsqrt_strided_read_f64_n1048576 untimed 259.6 ms is 1413% of the 18.4 ms timed region (budget 20%) |
| reduce_prod_strided_read_f64_n1048576 | jax-cuda | reduce_prod_strided_read_f64_n1048576 untimed 153.1 ms is 404% of the 37.9 ms timed region (budget 20%) |
| reduce_max_strided_read_f64_n1048576 | jax-cuda | reduce_max_strided_read_f64_n1048576 untimed 190.8 ms is 413% of the 46.2 ms timed region (budget 20%) |
| reduce_min_strided_read_f64_n1048576 | jax-cuda | reduce_min_strided_read_f64_n1048576 untimed 88.5 ms is 300% of the 29.5 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_f64_n1048576 | jax-cuda | reduce_sum_squares_strided_read_f64_n1048576 untimed 181.8 ms is 503% of the 36.1 ms timed region (budget 20%) |
