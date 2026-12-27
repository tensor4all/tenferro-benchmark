# gpu/reuse_contraction: CUDA public API benchmark

Measured cells: **213**. Unsupported cells: **35**, including **0** numerically verified but timing-excluded cells. Historical cells: **24** (status `superseded`, excluded from the current counts above and listed under Superseded rows). Unsupported and historical cells do not count as measured coverage.

Logical traffic: this run measured a plain device copy of 67108864 bytes at **1415.1 GB/s** on this device. Every record carries the logical bytes the case must move per operation and the ratio of the case's implied rate to that copy rate, in the sampling table below. Logical bytes are the declared array sizes, not device DRAM traffic: a case whose operands stay in cache moves less DRAM than its arrays suggest, so a ratio above 1 is recorded, not rejected.

Raw run: `data/results/nvidia-gpu/gpu/reuse_contraction/20261227_013009/`.

Isolated public APIs and explicit unsupported timing contracts. Issue 155.

This run did not compile: no NVRTC module was built in any of its arms. That describes this run only, and does not show that the CUDA artifact cache was warm.

Values are median (IQR) **µs per operation**. Samples time batches of declared operations plus device synchronization; retained output memory is limited to 256 MiB. Batch counts and raw durations are preserved in JSONL.

Cases marked † (**26** of 62) were sampled with a different number of operations per sample on different arms (see Ops/sample in the sampling table). Each value is still per operation, but the arms amortise launch and synchronization over different batch sizes, so a ratio between their columns is approximate and is not presented as a like-for-like comparison.

Setup, input transfers, library/plan initialization, JIT compilation, validation downloads and output destruction are outside timing. Intrinsic output allocation is inside timing; output-reuse rows instead use preallocated destinations across samples. Accumulating destinations are restored from prepared GPU seeds and synchronized before every batch clock, including initialization and calibration. Direct and eager each use one entered session across samples; direct FFT uses cached `FftExecutor`. JAX eager and compiled JIT are separate arms.

All measured output elements are checked against independently generated NumPy/SciPy reference results before and after sampling. Unsupported rows include unavailable APIs and APIs whose internal setup cannot be excluded; these are not performance measurements. Short batches limited by output memory remain identifiable in the sampling table.

Transposed-read cases use prepared native CUDA views in tenferro and PyTorch. JAX materializes `.T` as a contiguous row-major buffer before timing rather than reading a strided view; its columns do not claim an equivalent public strided-view contract and JAX ratios are excluded from charts and ratio tables for `*_strided_read` rows (`tenferro-benchmark#628`). View creation and input conversion are outside timing.

- `tenferro-cuda-direct` transposed reads: direct: Engine::*_read on borrowed TensorRead (read_layout::run); transposed borrowed TensorRead over prepared CUDA storage; view and read-handle construction outside timing.
- `tenferro-cuda-eager` transposed reads: eager: EagerSession op on transposed EagerTensor views (read_layout::run_eager); no TensorRead is built; EagerTensor values transposed once by EagerSession::transpose outside timing; that call copies each value into a fresh compact device buffer (one untimed D2D copy per input, which the direct arm does not make) and returns a permuted view of the copy; the timed region is only the eager operation on those permuted views.
- `pytorch-cuda` transposed reads: prepared transposed CUDA view; no input copy inside timing.
- `jax-cuda` transposed reads: same logical values prepared in native JAX representation; no public strided-view equivalence claimed.

Generalized batch dot preserves native output order: tenferro [m,n,b], PyTorch/JAX [b,m,n]. Input permutation views and dimension-number configurations are prepared before timing. Output axes are normalized only on downloaded CPU arrays for verification; no timed output transpose or copy is added.

Prepared einsum uses the public ConcreteEinsumPlan for ik,kj->ij, built once outside execution and sampling. Native matrix multiplication/reuse/accumulation references match the selected mathematical and output-ownership contracts; they do not assert an equivalent prepared-plan interface. Transposed input views/values, read/write handles and accumulation seed restoration are untimed.

Axis-specific cases declare a `layout_class` (`contiguous_axis` or `strided_axis`) in both the case id and the Layout class column (`tenferro-benchmark#626`). Backends are paired by physical memory access pattern in their native layout (column-major `tenferro-*` vs row-major `pytorch-*`/`jax-*`), and both classes are reported as separate rows.

| Case | Layout class | tenferro-cuda-direct | tenferro-cuda-direct launches/op | pytorch-cuda | jax-cuda |
| --- | --- | ---: | ---: | ---: | ---: |
| add_into_f64_n1048576 | — | 13.072 (0.167) | — | 12.039 (0.092) | unsupported |
| add_read_into_f64_n1048576 | — | 13.130 (0.141) | — | 12.084 (0.148) | unsupported |
| sub_into_f64_n1048576 | — | 13.069 (0.088) | — | 12.132 (0.076) | unsupported |
| sub_read_into_f64_n1048576 | — | 13.132 (0.110) | — | 11.839 (0.261) | unsupported |
| mul_into_f64_n1048576 | — | 13.074 (0.181) | — | 12.095 (0.180) | unsupported |
| mul_read_into_f64_n1048576 | — | 13.133 (0.139) | — | 12.043 (0.201) | unsupported |
| div_into_f64_n1048576 | — | 13.047 (0.249) | — | 12.765 (0.208) | unsupported |
| div_read_into_f64_n1048576 | — | 12.927 (0.092) | — | 13.134 (0.105) | unsupported |
| neg_into_f64_n1048576 | — | 8.793 (0.034) | — | 7.924 (0.150) | unsupported |
| neg_read_into_f64_n1048576 | — | 8.781 (0.050) | — | 7.934 (0.025) | unsupported |
| conj_into_c64_n1048576 | — | 24.958 (0.183) | — | 25.042 (0.130) | unsupported |
| conj_read_into_c64_n1048576 | — | 24.888 (0.175) | — | 25.033 (0.411) | unsupported |
| tensordot_f64_n262144 † | — | 28.718 (0.611) | 0 | 25.493 (1.112) | 128.532 (5.478) |
| vdot_read_f64_n262144 † | — | 18.784 (4.790) | 0 | 10.010 (0.014) | 59.838 (3.415) |
| norm_squared_read_f64_n262144 † | — | 10.281 (0.015) | 2 | 9.691 (0.014) | 58.438 (1.418) |
| axpby_read_into_accum_f64_n1048576 | — | 16.938 (0.172) | — | 16.736 (0.176) | unsupported |
| dot_general_read_into_f64_s256 † | — | 7.641 (0.005) | — | 8.753 (0.094) | unsupported |
| dot_general_read_into_accum_f64_s256 | — | 8.985 (0.076) | — | 9.943 (0.202) | unsupported |
| dot_general_read_into_accum_cached_f64_s256 | — | 8.990 (1.355) | — | 9.644 (0.116) | unsupported |
| add_strided_read_f64_n1048576 † | — | 25.746 (0.102) | — | 12.591 (0.119) | 64.591 (7.622) |
| mul_strided_read_f64_n1048576 | — | 25.961 (0.123) | — | 12.551 (0.111) | 60.707 (0.610) |
| neg_strided_read_f64_n1048576 | — | 15.692 (0.089) | — | 7.955 (0.068) | 57.698 (1.223) |
| exp_strided_read_f64_n1048576 | — | 17.281 (0.131) | — | 8.366 (0.027) | 52.168 (2.457) |
| tanh_strided_read_f64_n1048576 | — | 17.685 (0.114) | — | 8.322 (0.047) | 50.675 (1.122) |
| reduce_sum_strided_read_f64_n1048576 † | — | 35.930 (0.068) (superseded) | — | 13.548 (0.014) (superseded) | 33.544 (0.578) (superseded) |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 35.092 (0.034) | — | 8.867 (0.052) | 84.057 (1.298) |
| reduce_sum_strided_read_strided_axis_f64_n1048576 † | strided_axis | 25.051 (0.143) | — | 13.699 (0.037) | 53.386 (28.960) |
| conj_strided_read_c64_n1048576 | — | 27.344 (0.175) | — | 25.345 (0.283) | 47.700 (1.178) |
| dot_general_batch_f64_s256 † | — | 11.984 (0.018) (superseded) | — | 16.598 (0.025) (superseded) | 51.607 (2.008) (superseded) |
| dot_general_batch_contiguous_axis_f64_s256 † | contiguous_axis | 12.114 (0.180) | 0 | 12.149 (0.011) | 79.975 (0.758) |
| dot_general_batch_strided_axis_f64_s256 † | strided_axis | 30.033 (0.075) | 0 | 18.647 (0.186) | 80.360 (0.613) |
| dot_conj_l0r0_c64_n262144 † | — | 27.120 (0.121) | 0 | 12.624 (0.012) | 55.826 (0.557) |
| einsum_plan_owned_f64_s256 † | — | 12.254 (9.938) | — | 9.377 (0.078) | 49.698 (0.663) |
| einsum_plan_read_f64_s256 † | — | 11.457 (0.710) | — | 9.704 (0.286) | 50.509 (1.259) |
| einsum_plan_strided_read_f64_s256 † | — | 29.857 (3.494) | — | 9.457 (0.103) | 49.974 (0.611) |
| einsum_plan_into_f64_s256 † | — | 6.360 (0.282) | — | 8.135 (0.018) | unsupported |
| einsum_plan_read_into_f64_s256 † | — | 6.606 (0.167) | — | 8.172 (0.285) | unsupported |
| einsum_plan_read_into_accum_f64_s256 † | — | 7.541 (0.073) | — | 9.767 (0.200) | unsupported |
| einsum_plan_strided_read_into_f64_s256 † | — | 22.589 (0.726) | — | 8.034 (0.071) | unsupported |
| einsum_plan_strided_read_into_accum_f64_s256 † | — | 25.607 (0.881) | — | 9.677 (0.081) | unsupported |
| sub_strided_read_f64_n1048576 | — | 25.831 (0.138) | — | 12.428 (0.064) | 57.915 (2.069) |
| div_strided_read_f64_n1048576 | — | 27.250 (0.125) | — | 13.098 (0.248) | 52.946 (0.685) |
| rem_strided_read_f64_n1048576 | — | 27.087 (0.077) | — | 12.681 (0.168) | 52.252 (0.274) |
| pow_strided_read_f64_n1048576 | — | 40.818 (0.056) | — | 29.374 (0.407) | 64.714 (1.527) |
| maximum_strided_read_f64_n1048576 | — | 26.645 (0.071) | — | 12.710 (0.136) | 57.511 (1.071) |
| minimum_strided_read_f64_n1048576 | — | 26.551 (0.054) | — | 12.545 (0.212) | 59.073 (1.820) |
| abs_strided_read_f64_n1048576 | — | 15.494 (0.031) | — | 8.028 (0.048) | 46.436 (0.843) |
| sign_strided_read_f64_n1048576 | — | 16.334 (0.029) | — | 7.983 (0.042) | 46.681 (2.035) |
| expm1_strided_read_f64_n1048576 | — | 18.879 (0.023) | — | 9.880 (0.099) | 45.059 (0.700) |
| log_strided_read_f64_n1048576 | — | 20.431 (0.042) | — | 12.696 (0.024) | 47.145 (0.655) |
| log1p_strided_read_f64_n1048576 | — | 20.536 (0.027) | — | 13.164 (0.049) | 50.494 (1.110) |
| erf_strided_read_f64_n1048576 | — | 21.895 (0.017) | — | 14.447 (0.047) | 69.011 (0.952) |
| sin_strided_read_f64_n1048576 | — | 19.066 (0.064) | — | 11.344 (0.089) | 50.166 (0.553) |
| cos_strided_read_f64_n1048576 | — | 19.227 (0.097) | — | 11.412 (0.122) | 49.825 (0.553) |
| sqrt_strided_read_f64_n1048576 | — | 16.883 (0.041) | — | 8.070 (0.090) | 49.380 (1.163) |
| rsqrt_strided_read_f64_n1048576 | — | 16.684 (0.065) | — | 8.090 (0.054) | 68.769 (0.961) |
| reduce_prod_strided_read_f64_n1048576 † | — | 35.347 (0.062) (superseded) | — | 13.571 (0.023) (superseded) | 45.870 (1.041) (superseded) |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 34.709 (0.049) | — | 8.946 (0.006) | 83.456 (1.452) |
| reduce_prod_strided_read_strided_axis_f64_n1048576 † | strided_axis | 25.823 (0.022) | — | 13.653 (0.013) | 53.278 (28.799) |
| reduce_max_strided_read_f64_n1048576 † | — | 35.961 (0.085) (superseded) | — | 13.619 (0.011) (superseded) | 68.921 (1.266) (superseded) |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 35.226 (0.045) | — | 9.111 (0.012) | 82.522 (29.452) |
| reduce_max_strided_read_strided_axis_f64_n1048576 † | strided_axis | 25.771 (0.019) | — | 13.753 (0.238) | 85.140 (29.410) |
| reduce_min_strided_read_f64_n1048576 † | — | 35.874 (0.075) (superseded) | — | 13.644 (0.011) (superseded) | 65.378 (0.687) (superseded) |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 35.046 (0.038) | — | 9.109 (0.015) | 88.996 (4.702) |
| reduce_min_strided_read_strided_axis_f64_n1048576 † | strided_axis | 25.600 (0.036) | — | 13.653 (0.015) | 57.409 (2.195) |
| reduce_sum_squares_strided_read_f64_n1048576 † | — | 35.788 (0.073) (superseded) | — | 21.325 (0.029) (superseded) | 1391.263 (398.769) (superseded) |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 34.645 (0.070) | — | 18.336 (0.045) | 771.047 (10.337) |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 † | strided_axis | 24.532 (0.015) | — | 21.630 (0.036) | 760.504 (10.079) |

## API-inclusive eager results

These values include eager dispatch through the `EagerTensor` API and any AD bookkeeping or output wrapping performed by the call.

| Case | Layout class | tenferro-cuda-eager | tenferro-cuda-eager launches/op |
| --- | --- | ---: | ---: |
| add_into_f64_n1048576 | — | 13.176 (0.139) | — |
| add_read_into_f64_n1048576 | — | 13.294 (0.246) | — |
| sub_into_f64_n1048576 | — | 13.202 (0.175) | — |
| sub_read_into_f64_n1048576 | — | 13.044 (0.165) | — |
| mul_into_f64_n1048576 | — | 13.038 (0.182) | — |
| mul_read_into_f64_n1048576 | — | 13.062 (0.201) | — |
| div_into_f64_n1048576 | — | 13.067 (0.141) | — |
| div_read_into_f64_n1048576 | — | 13.123 (0.162) | — |
| neg_into_f64_n1048576 | — | 8.789 (0.057) | — |
| neg_read_into_f64_n1048576 | — | 8.803 (0.037) | — |
| conj_into_c64_n1048576 | — | 24.966 (0.227) | — |
| conj_read_into_c64_n1048576 | — | 24.943 (0.231) | — |
| tensordot_f64_n262144 † | — | 28.969 (0.449) | 0 |
| vdot_read_f64_n262144 † | — | unsupported | — |
| norm_squared_read_f64_n262144 † | — | unsupported | — |
| axpby_read_into_accum_f64_n1048576 | — | unsupported | — |
| dot_general_read_into_f64_s256 † | — | unsupported | — |
| dot_general_read_into_accum_f64_s256 | — | unsupported | — |
| dot_general_read_into_accum_cached_f64_s256 | — | unsupported | — |
| add_strided_read_f64_n1048576 † | — | 25.862 (0.057) | — |
| mul_strided_read_f64_n1048576 | — | 25.907 (0.072) | — |
| neg_strided_read_f64_n1048576 | — | 15.711 (0.056) | — |
| exp_strided_read_f64_n1048576 | — | 17.214 (0.030) | — |
| tanh_strided_read_f64_n1048576 | — | 17.641 (0.021) | — |
| reduce_sum_strided_read_f64_n1048576 † | — | 35.285 (0.041) (superseded) | — |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 34.676 (0.074) | — |
| reduce_sum_strided_read_strided_axis_f64_n1048576 † | strided_axis | 24.586 (0.061) | — |
| conj_strided_read_c64_n1048576 | — | 27.464 (0.330) | — |
| dot_general_batch_f64_s256 † | — | 12.035 (0.026) (superseded) | — |
| dot_general_batch_contiguous_axis_f64_s256 † | contiguous_axis | 12.893 (0.109) | 0 |
| dot_general_batch_strided_axis_f64_s256 † | strided_axis | 30.036 (0.239) | 0 |
| dot_conj_l0r0_c64_n262144 † | — | 26.883 (0.074) | 0 |
| einsum_plan_owned_f64_s256 † | — | unsupported | — |
| einsum_plan_read_f64_s256 † | — | unsupported | — |
| einsum_plan_strided_read_f64_s256 † | — | unsupported | — |
| einsum_plan_into_f64_s256 † | — | unsupported | — |
| einsum_plan_read_into_f64_s256 † | — | unsupported | — |
| einsum_plan_read_into_accum_f64_s256 † | — | unsupported | — |
| einsum_plan_strided_read_into_f64_s256 † | — | unsupported | — |
| einsum_plan_strided_read_into_accum_f64_s256 † | — | unsupported | — |
| sub_strided_read_f64_n1048576 | — | 25.904 (0.110) | — |
| div_strided_read_f64_n1048576 | — | 27.478 (0.124) | — |
| rem_strided_read_f64_n1048576 | — | 27.282 (0.136) | — |
| pow_strided_read_f64_n1048576 | — | 40.956 (0.058) | — |
| maximum_strided_read_f64_n1048576 | — | 26.661 (0.075) | — |
| minimum_strided_read_f64_n1048576 | — | 26.627 (0.067) | — |
| abs_strided_read_f64_n1048576 | — | 15.553 (0.032) | — |
| sign_strided_read_f64_n1048576 | — | 16.324 (0.024) | — |
| expm1_strided_read_f64_n1048576 | — | 19.008 (0.042) | — |
| log_strided_read_f64_n1048576 | — | 20.606 (0.076) | — |
| log1p_strided_read_f64_n1048576 | — | 20.674 (0.032) | — |
| erf_strided_read_f64_n1048576 | — | 21.942 (0.046) | — |
| sin_strided_read_f64_n1048576 | — | 19.178 (0.058) | — |
| cos_strided_read_f64_n1048576 | — | 19.392 (0.051) | — |
| sqrt_strided_read_f64_n1048576 | — | 17.055 (0.070) | — |
| rsqrt_strided_read_f64_n1048576 | — | 16.813 (0.030) | — |
| reduce_prod_strided_read_f64_n1048576 † | — | 34.941 (0.040) (superseded) | — |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 34.427 (0.075) | — |
| reduce_prod_strided_read_strided_axis_f64_n1048576 † | strided_axis | 25.578 (0.022) | — |
| reduce_max_strided_read_f64_n1048576 † | — | 35.778 (0.091) (superseded) | — |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 35.064 (0.074) | — |
| reduce_max_strided_read_strided_axis_f64_n1048576 † | strided_axis | 25.825 (0.017) | — |
| reduce_min_strided_read_f64_n1048576 † | — | 35.170 (0.043) (superseded) | — |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 34.914 (0.080) | — |
| reduce_min_strided_read_strided_axis_f64_n1048576 † | strided_axis | 25.539 (0.014) | — |
| reduce_sum_squares_strided_read_f64_n1048576 † | — | 35.107 (0.038) (superseded) | — |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 34.333 (0.073) | — |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 † | strided_axis | 24.473 (0.019) | — |

## Sampling

| Case | Backend | Ops/sample | Samples | Median batch ms | Bytes/op | Copy ratio | Verification error/tolerance |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| abs_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.486 | 16777216 | 0.255 | 0 |
| abs_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.257 | 16777216 | 1.477 | 0 |
| abs_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.496 | 16777216 | 0.765 | 0 |
| abs_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.498 | 16777216 | 0.762 | 0 |
| add_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| add_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.385 | 25165824 | 1.477 | 0 |
| add_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.418 | 25165824 | 1.360 | 0 |
| add_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.422 | 25165824 | 1.350 | 0 |
| add_read_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| add_read_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.387 | 25165824 | 1.472 | 0 |
| add_read_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.420 | 25165824 | 1.355 | 0 |
| add_read_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.425 | 25165824 | 1.338 | 0 |
| add_strided_read_f64_n1048576 | jax-cuda | 16 | 15 | 1.033 | 25165824 | 0.275 | 0 |
| add_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.403 | 25165824 | 1.412 | 0 |
| add_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.824 | 25165824 | 0.691 | 0 |
| add_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.828 | 25165824 | 0.688 | 0 |
| axpby_read_into_accum_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No verified single-call scaled Ref update for alpha=0.5/beta=1; public Ref.addupdate has no alpha parameter. |
| axpby_read_into_accum_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.536 | 25165824 | 1.063 | 0 |
| axpby_read_into_accum_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.542 | 25165824 | 1.050 | 0 |
| axpby_read_into_accum_f64_n1048576 | tenferro-cuda-eager | — | — | — | 25165824 | unavailable | No matching public caller-owned accumulating output API; donation is not output reuse. |
| conj_into_c64_n1048576 | jax-cuda | — | — | — | 33554432 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| conj_into_c64_n1048576 | pytorch-cuda | 16 | 15 | 0.401 | 33554432 | 0.947 | 0 |
| conj_into_c64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.399 | 33554432 | 0.950 | 0 |
| conj_into_c64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.399 | 33554432 | 0.950 | 0 |
| conj_read_into_c64_n1048576 | jax-cuda | — | — | — | 33554432 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| conj_read_into_c64_n1048576 | pytorch-cuda | 16 | 15 | 0.401 | 33554432 | 0.947 | 0 |
| conj_read_into_c64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.398 | 33554432 | 0.953 | 0 |
| conj_read_into_c64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.399 | 33554432 | 0.951 | 0 |
| conj_strided_read_c64_n1048576 | jax-cuda | 16 | 15 | 0.763 | 33554432 | 0.497 | 0 |
| conj_strided_read_c64_n1048576 | pytorch-cuda | 16 | 15 | 0.406 | 33554432 | 0.936 | 0 |
| conj_strided_read_c64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.438 | 33554432 | 0.867 | 0 |
| conj_strided_read_c64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.439 | 33554432 | 0.863 | 0 |
| cos_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.594 | 16777216 | 0.238 | 5.905e-08 |
| cos_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.365 | 16777216 | 1.039 | 5.905e-08 |
| cos_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.615 | 16777216 | 0.617 | 5.905e-08 |
| cos_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.621 | 16777216 | 0.611 | 5.905e-08 |
| div_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| div_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.408 | 25165824 | 1.393 | 0 |
| div_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.418 | 25165824 | 1.363 | 0 |
| div_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.418 | 25165824 | 1.361 | 0 |
| div_read_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| div_read_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.420 | 25165824 | 1.354 | 0 |
| div_read_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.414 | 25165824 | 1.376 | 0 |
| div_read_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.420 | 25165824 | 1.355 | 0 |
| div_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.694 | 25165824 | 0.336 | 0 |
| div_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.419 | 25165824 | 1.358 | 0 |
| div_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.872 | 25165824 | 0.653 | 0 |
| div_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.879 | 25165824 | 0.647 | 0 |
| dot_conj_l0r0_c64_n262144 | jax-cuda | 64 | 15 | 3.573 | 8388624 | 0.106 | 1.221e-05 |
| dot_conj_l0r0_c64_n262144 | pytorch-cuda | 256 | 15 | 3.232 | 8388624 | 0.470 | 1.366e-05 |
| dot_conj_l0r0_c64_n262144 | tenferro-cuda-direct | 128 | 15 | 3.471 | 8388624 | 0.219 | 1.212e-05 |
| dot_conj_l0r0_c64_n262144 | tenferro-cuda-eager | 128 | 15 | 3.441 | 8388624 | 0.221 | 1.212e-05 |
| dot_general_batch_contiguous_axis_f64_s256 | jax-cuda | 32 | 15 | 2.559 | 3210240 | 0.028 | 7.958e-07 |
| dot_general_batch_contiguous_axis_f64_s256 | pytorch-cuda | 166 | 15 | 2.017 | 3210240 | 0.187 | 7.958e-07 |
| dot_general_batch_contiguous_axis_f64_s256 | tenferro-cuda-direct | 128 | 15 | 1.551 | 3210240 | 0.187 | 7.958e-07 |
| dot_general_batch_contiguous_axis_f64_s256 | tenferro-cuda-eager | 166 | 15 | 2.140 | 3210240 | 0.176 | 7.958e-07 |
| dot_general_batch_strided_axis_f64_s256 | jax-cuda | 32 | 15 | 2.572 | 3210240 | 0.028 | 7.463e-07 |
| dot_general_batch_strided_axis_f64_s256 | pytorch-cuda | 128 | 15 | 2.387 | 3210240 | 0.122 | 7.463e-07 |
| dot_general_batch_strided_axis_f64_s256 | tenferro-cuda-direct | 128 | 15 | 3.844 | 3210240 | 0.076 | 7.463e-07 |
| dot_general_batch_strided_axis_f64_s256 | tenferro-cuda-eager | 128 | 15 | 3.845 | 3210240 | 0.076 | 7.463e-07 |
| dot_general_read_into_accum_cached_f64_s256 | jax-cuda | — | — | — | 2097152 | unavailable | No matching public caller-owned output API; allocation-returning dot and donation are different contracts. |
| dot_general_read_into_accum_cached_f64_s256 | pytorch-cuda | 256 | 15 | 2.469 | 2097152 | 0.154 | 0 |
| dot_general_read_into_accum_cached_f64_s256 | tenferro-cuda-direct | 256 | 15 | 2.302 | 2097152 | 0.165 | 0 |
| dot_general_read_into_accum_cached_f64_s256 | tenferro-cuda-eager | — | — | — | 2097152 | unavailable | No matching public caller-owned output API; allocation-returning dot and donation are different contracts. |
| dot_general_read_into_accum_f64_s256 | jax-cuda | — | — | — | 2097152 | unavailable | No matching public caller-owned output API; allocation-returning dot and donation are different contracts. |
| dot_general_read_into_accum_f64_s256 | pytorch-cuda | 256 | 15 | 2.545 | 2097152 | 0.149 | 0 |
| dot_general_read_into_accum_f64_s256 | tenferro-cuda-direct | 256 | 15 | 2.300 | 2097152 | 0.165 | 0 |
| dot_general_read_into_accum_f64_s256 | tenferro-cuda-eager | — | — | — | 2097152 | unavailable | No matching public caller-owned output API; allocation-returning dot and donation are different contracts. |
| dot_general_read_into_f64_s256 | jax-cuda | — | — | — | 2097152 | unavailable | No matching public caller-owned output API; allocation-returning dot and donation are different contracts. |
| dot_general_read_into_f64_s256 | pytorch-cuda | 256 | 15 | 2.241 | 2097152 | 0.169 | 0 |
| dot_general_read_into_f64_s256 | tenferro-cuda-direct | 512 | 15 | 3.912 | 2097152 | 0.194 | 0 |
| dot_general_read_into_f64_s256 | tenferro-cuda-eager | — | — | — | 2097152 | unavailable | No matching public caller-owned output API; allocation-returning dot and donation are different contracts. |
| einsum_plan_into_f64_s256 | jax-cuda | — | — | — | 1070080 | unavailable | No matching single public matrix multiplication with caller-owned output; Ref.set(matmul(...)) and donation change the operation. |
| einsum_plan_into_f64_s256 | pytorch-cuda | 256 | 15 | 2.083 | 1070080 | 0.093 | 0 |
| einsum_plan_into_f64_s256 | tenferro-cuda-direct | 498 | 15 | 3.167 | 1070080 | 0.119 | 0 |
| einsum_plan_into_f64_s256 | tenferro-cuda-eager | — | — | — | 1070080 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_owned_f64_s256 | jax-cuda | 64 | 15 | 3.181 | 1070080 | 0.015 | 0 |
| einsum_plan_owned_f64_s256 | pytorch-cuda | 256 | 15 | 2.401 | 1070080 | 0.081 | 0 |
| einsum_plan_owned_f64_s256 | tenferro-cuda-direct | 256 | 15 | 3.137 | 1070080 | 0.062 | 0 |
| einsum_plan_owned_f64_s256 | tenferro-cuda-eager | — | — | — | 1070080 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_read_f64_s256 | jax-cuda | 64 | 15 | 3.233 | 1070080 | 0.015 | 0 |
| einsum_plan_read_f64_s256 | pytorch-cuda | 64 | 15 | 0.621 | 1070080 | 0.078 | 0 |
| einsum_plan_read_f64_s256 | tenferro-cuda-direct | 256 | 15 | 2.933 | 1070080 | 0.066 | 0 |
| einsum_plan_read_f64_s256 | tenferro-cuda-eager | — | — | — | 1070080 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_read_into_accum_f64_s256 | jax-cuda | — | — | — | 1608704 | unavailable | No matching single public matrix multiplication with caller-owned output; Ref.set(matmul(...)) and donation change the operation. |
| einsum_plan_read_into_accum_f64_s256 | pytorch-cuda | 256 | 15 | 2.500 | 1608704 | 0.116 | 0 |
| einsum_plan_read_into_accum_f64_s256 | tenferro-cuda-direct | 498 | 15 | 3.755 | 1608704 | 0.151 | 0 |
| einsum_plan_read_into_accum_f64_s256 | tenferro-cuda-eager | — | — | — | 1608704 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_read_into_f64_s256 | jax-cuda | — | — | — | 1070080 | unavailable | No matching single public matrix multiplication with caller-owned output; Ref.set(matmul(...)) and donation change the operation. |
| einsum_plan_read_into_f64_s256 | pytorch-cuda | 256 | 15 | 2.092 | 1070080 | 0.093 | 0 |
| einsum_plan_read_into_f64_s256 | tenferro-cuda-direct | 498 | 15 | 3.290 | 1070080 | 0.114 | 0 |
| einsum_plan_read_into_f64_s256 | tenferro-cuda-eager | — | — | — | 1070080 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_strided_read_f64_s256 | jax-cuda | 64 | 15 | 3.198 | 1070080 | 0.015 | 0 |
| einsum_plan_strided_read_f64_s256 | pytorch-cuda | 256 | 15 | 2.421 | 1070080 | 0.080 | 0 |
| einsum_plan_strided_read_f64_s256 | tenferro-cuda-direct | 128 | 15 | 3.822 | 1070080 | 0.025 | 0 |
| einsum_plan_strided_read_f64_s256 | tenferro-cuda-eager | — | — | — | 1070080 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_strided_read_into_accum_f64_s256 | jax-cuda | — | — | — | 1608704 | unavailable | No matching single public matrix multiplication with caller-owned output; Ref.set(matmul(...)) and donation change the operation. |
| einsum_plan_strided_read_into_accum_f64_s256 | pytorch-cuda | 256 | 15 | 2.477 | 1608704 | 0.117 | 0 |
| einsum_plan_strided_read_into_accum_f64_s256 | tenferro-cuda-direct | 64 | 15 | 1.639 | 1608704 | 0.044 | 0 |
| einsum_plan_strided_read_into_accum_f64_s256 | tenferro-cuda-eager | — | — | — | 1608704 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_strided_read_into_f64_s256 | jax-cuda | — | — | — | 1070080 | unavailable | No matching single public matrix multiplication with caller-owned output; Ref.set(matmul(...)) and donation change the operation. |
| einsum_plan_strided_read_into_f64_s256 | pytorch-cuda | 256 | 15 | 2.057 | 1070080 | 0.094 | 0 |
| einsum_plan_strided_read_into_f64_s256 | tenferro-cuda-direct | 128 | 15 | 2.891 | 1070080 | 0.033 | 0 |
| einsum_plan_strided_read_into_f64_s256 | tenferro-cuda-eager | — | — | — | 1070080 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| erf_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 2.208 | 16777216 | 0.172 | 8.536e-08 |
| erf_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.462 | 16777216 | 0.821 | 8.536e-08 |
| erf_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.701 | 16777216 | 0.541 | 8.536e-08 |
| erf_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.702 | 16777216 | 0.540 | 8.536e-08 |
| exp_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.669 | 16777216 | 0.227 | 1.095e-07 |
| exp_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.268 | 16777216 | 1.417 | 1.095e-07 |
| exp_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.553 | 16777216 | 0.686 | 1.095e-07 |
| exp_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.551 | 16777216 | 0.689 | 1.095e-07 |
| expm1_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.442 | 16777216 | 0.263 | 7.39e-08 |
| expm1_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.316 | 16777216 | 1.200 | 7.39e-08 |
| expm1_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.604 | 16777216 | 0.628 | 7.39e-08 |
| expm1_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.608 | 16777216 | 0.624 | 7.39e-08 |
| log1p_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.616 | 16777216 | 0.235 | 1.11e-07 |
| log1p_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.421 | 16777216 | 0.901 | 1.11e-07 |
| log1p_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.657 | 16777216 | 0.577 | 1.11e-07 |
| log1p_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.662 | 16777216 | 0.573 | 1.11e-07 |
| log_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.509 | 16777216 | 0.251 | 4.308e-08 |
| log_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.406 | 16777216 | 0.934 | 4.308e-08 |
| log_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.654 | 16777216 | 0.580 | 4.308e-08 |
| log_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.659 | 16777216 | 0.575 | 4.308e-08 |
| maximum_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.840 | 25165824 | 0.309 | 0 |
| maximum_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.407 | 25165824 | 1.399 | 0 |
| maximum_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.853 | 25165824 | 0.667 | 0 |
| maximum_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.853 | 25165824 | 0.667 | 0 |
| minimum_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.890 | 25165824 | 0.301 | 0 |
| minimum_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.401 | 25165824 | 1.418 | 0 |
| minimum_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.850 | 25165824 | 0.670 | 0 |
| minimum_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.852 | 25165824 | 0.668 | 0 |
| mul_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| mul_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.387 | 25165824 | 1.470 | 0 |
| mul_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.418 | 25165824 | 1.360 | 0 |
| mul_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.417 | 25165824 | 1.364 | 0 |
| mul_read_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| mul_read_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.385 | 25165824 | 1.477 | 0 |
| mul_read_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.420 | 25165824 | 1.354 | 0 |
| mul_read_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.418 | 25165824 | 1.362 | 0 |
| mul_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.943 | 25165824 | 0.293 | 0 |
| mul_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.402 | 25165824 | 1.417 | 0 |
| mul_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.831 | 25165824 | 0.685 | 0 |
| mul_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.829 | 25165824 | 0.686 | 0 |
| neg_into_f64_n1048576 | jax-cuda | — | — | — | 16777216 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| neg_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.254 | 16777216 | 1.496 | 0 |
| neg_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.281 | 16777216 | 1.348 | 0 |
| neg_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.281 | 16777216 | 1.349 | 0 |
| neg_read_into_f64_n1048576 | jax-cuda | — | — | — | 16777216 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| neg_read_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.254 | 16777216 | 1.494 | 0 |
| neg_read_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.281 | 16777216 | 1.350 | 0 |
| neg_read_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.282 | 16777216 | 1.347 | 0 |
| neg_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.846 | 16777216 | 0.205 | 0 |
| neg_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.255 | 16777216 | 1.490 | 0 |
| neg_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.502 | 16777216 | 0.756 | 0 |
| neg_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.503 | 16777216 | 0.755 | 0 |
| norm_squared_read_f64_n262144 | jax-cuda | 64 | 15 | 3.740 | 2097160 | 0.025 | 1.664e-07 |
| norm_squared_read_f64_n262144 | pytorch-cuda | 256 | 15 | 2.481 | 2097160 | 0.153 | 1.664e-07 |
| norm_squared_read_f64_n262144 | tenferro-cuda-direct | 256 | 15 | 2.632 | 2097160 | 0.144 | 1.664e-07 |
| norm_squared_read_f64_n262144 | tenferro-cuda-eager | — | — | — | 2097160 | unavailable | No matching immediate EagerSession reduction method; the direct BackendSession API is measured separately. |
| pow_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 2.071 | 25165824 | 0.275 | 1.48e-07 |
| pow_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.940 | 25165824 | 0.605 | 1.48e-07 |
| pow_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 1.306 | 25165824 | 0.436 | 1.48e-07 |
| pow_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 1.311 | 25165824 | 0.434 | 1.48e-07 |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.641 | 8392704 | 0.072 | 0 |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 2.332 | 8392704 | 0.651 | 0 |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 2.254 | 8392704 | 0.168 | 0 |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 2.244 | 8392704 | 0.169 | 0 |
| reduce_max_strided_read_strided_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.724 | 8392704 | 0.070 | 0 |
| reduce_max_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.521 | 8392704 | 0.431 | 0 |
| reduce_max_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 3.299 | 8392704 | 0.230 | 0 |
| reduce_max_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 3.306 | 8392704 | 0.230 | 0 |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.848 | 8392704 | 0.067 | 0 |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 2.332 | 8392704 | 0.651 | 0 |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 2.243 | 8392704 | 0.169 | 0 |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 2.234 | 8392704 | 0.170 | 0 |
| reduce_min_strided_read_strided_axis_f64_n1048576 | jax-cuda | 64 | 15 | 3.674 | 8392704 | 0.103 | 0 |
| reduce_min_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.495 | 8392704 | 0.434 | 0 |
| reduce_min_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 3.277 | 8392704 | 0.232 | 0 |
| reduce_min_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 3.269 | 8392704 | 0.232 | 0 |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.671 | 8392704 | 0.071 | 4.995e-06 |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 2.290 | 8392704 | 0.663 | 4.995e-06 |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 2.221 | 8392704 | 0.171 | 4.661e-06 |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 2.203 | 8392704 | 0.172 | 4.661e-06 |
| reduce_prod_strided_read_strided_axis_f64_n1048576 | jax-cuda | 32 | 15 | 1.705 | 8392704 | 0.111 | 4.438e-06 |
| reduce_prod_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.495 | 8392704 | 0.434 | 4.106e-06 |
| reduce_prod_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 3.305 | 8392704 | 0.230 | 4.661e-06 |
| reduce_prod_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 3.274 | 8392704 | 0.232 | 4.661e-06 |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | 4 | 15 | 3.084 | 8392704 | 0.008 | 3.311e-07 |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | 128 | 15 | 2.347 | 8392704 | 0.323 | 3.309e-07 |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 2.217 | 8392704 | 0.171 | 3.312e-07 |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 2.197 | 8392704 | 0.173 | 3.312e-07 |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 | jax-cuda | 4 | 15 | 3.042 | 8392704 | 0.008 | 3.311e-07 |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | 128 | 15 | 2.769 | 8392704 | 0.274 | 3.309e-07 |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 3.140 | 8392704 | 0.242 | 3.312e-07 |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 3.133 | 8392704 | 0.242 | 3.312e-07 |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.690 | 8392704 | 0.071 | 7.159e-06 |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 2.270 | 8392704 | 0.669 | 3.253e-06 |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 2.246 | 8392704 | 0.169 | 4.724e-06 |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 2.219 | 8392704 | 0.171 | 4.724e-06 |
| reduce_sum_strided_read_strided_axis_f64_n1048576 | jax-cuda | 32 | 15 | 1.708 | 8392704 | 0.111 | 5.662e-06 |
| reduce_sum_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.507 | 8392704 | 0.433 | 5.935e-06 |
| reduce_sum_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 3.207 | 8392704 | 0.237 | 5.971e-06 |
| reduce_sum_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 3.147 | 8392704 | 0.241 | 5.971e-06 |
| rem_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.672 | 25165824 | 0.340 | 0 |
| rem_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.406 | 25165824 | 1.402 | 0 |
| rem_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.867 | 25165824 | 0.657 | 0 |
| rem_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.873 | 25165824 | 0.652 | 0 |
| rsqrt_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 2.201 | 16777216 | 0.172 | 6.504e-08 |
| rsqrt_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.259 | 16777216 | 1.466 | 6.504e-08 |
| rsqrt_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.534 | 16777216 | 0.711 | 6.504e-08 |
| rsqrt_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.538 | 16777216 | 0.705 | 6.504e-08 |
| sign_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.494 | 16777216 | 0.254 | 0 |
| sign_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.255 | 16777216 | 1.485 | 0 |
| sign_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.523 | 16777216 | 0.726 | 0 |
| sign_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.522 | 16777216 | 0.726 | 0 |
| sin_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.605 | 16777216 | 0.236 | 4.153e-08 |
| sin_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.363 | 16777216 | 1.045 | 4.153e-08 |
| sin_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.610 | 16777216 | 0.622 | 4.153e-08 |
| sin_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.614 | 16777216 | 0.618 | 4.153e-08 |
| sqrt_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.580 | 16777216 | 0.240 | 0 |
| sqrt_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.258 | 16777216 | 1.469 | 0 |
| sqrt_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.540 | 16777216 | 0.702 | 0 |
| sqrt_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.546 | 16777216 | 0.695 | 0 |
| sub_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| sub_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.388 | 25165824 | 1.466 | 0 |
| sub_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.418 | 25165824 | 1.361 | 0 |
| sub_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.422 | 25165824 | 1.347 | 0 |
| sub_read_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| sub_read_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.379 | 25165824 | 1.502 | 0 |
| sub_read_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.420 | 25165824 | 1.354 | 0 |
| sub_read_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.417 | 25165824 | 1.363 | 0 |
| sub_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.853 | 25165824 | 0.307 | 0 |
| sub_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.398 | 25165824 | 1.431 | 0 |
| sub_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.827 | 25165824 | 0.688 | 0 |
| sub_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.829 | 25165824 | 0.687 | 0 |
| tanh_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.622 | 16777216 | 0.234 | 4.437e-08 |
| tanh_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.266 | 16777216 | 1.425 | 4.437e-08 |
| tanh_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.566 | 16777216 | 0.670 | 4.437e-08 |
| tanh_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.565 | 16777216 | 0.672 | 4.437e-08 |
| tensordot_f64_n262144 | jax-cuda | 16 | 15 | 2.057 | 6291456 | 0.035 | 6.714e-06 |
| tensordot_f64_n262144 | pytorch-cuda | 128 | 15 | 3.263 | 6291456 | 0.174 | 6.714e-06 |
| tensordot_f64_n262144 | tenferro-cuda-direct | 128 | 15 | 3.676 | 6291456 | 0.155 | 6.714e-06 |
| tensordot_f64_n262144 | tenferro-cuda-eager | 128 | 15 | 3.708 | 6291456 | 0.153 | 6.714e-06 |
| vdot_read_f64_n262144 | jax-cuda | 64 | 15 | 3.830 | 4194312 | 0.050 | 2.995e-06 |
| vdot_read_f64_n262144 | pytorch-cuda | 256 | 15 | 2.563 | 4194312 | 0.296 | 2.995e-06 |
| vdot_read_f64_n262144 | tenferro-cuda-direct | 128 | 15 | 2.404 | 4194312 | 0.158 | 2.995e-06 |
| vdot_read_f64_n262144 | tenferro-cuda-eager | — | — | — | 4194312 | unavailable | No matching immediate EagerSession reduction method; the direct BackendSession API is measured separately. |

## Superseded rows

The following legacy axis-specific rows are preserved with their original recorded values for historical traceability, marked `superseded` (`benchmarks/superseded-rows.yaml`). Do not read ratios across backends from these rows; use the `contiguous_axis` and `strided_axis` replacement rows instead.

- `dot_general_batch_f64_s256` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `dot_general_batch_contiguous_axis_f64_s256`, `dot_general_batch_strided_axis_f64_s256`.
- `reduce_max_strided_read_f64_n1048576` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `reduce_max_strided_read_contiguous_axis_f64_n1048576`, `reduce_max_strided_read_strided_axis_f64_n1048576`.
- `reduce_min_strided_read_f64_n1048576` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `reduce_min_strided_read_contiguous_axis_f64_n1048576`, `reduce_min_strided_read_strided_axis_f64_n1048576`.
- `reduce_prod_strided_read_f64_n1048576` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `reduce_prod_strided_read_contiguous_axis_f64_n1048576`, `reduce_prod_strided_read_strided_axis_f64_n1048576`.
- `reduce_sum_squares_strided_read_f64_n1048576` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576`, `reduce_sum_squares_strided_read_strided_axis_f64_n1048576`.
- `reduce_sum_strided_read_f64_n1048576` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `reduce_sum_strided_read_contiguous_axis_f64_n1048576`, `reduce_sum_strided_read_strided_axis_f64_n1048576`.

## Run metadata

```yaml
schema_version: 1
target_profile: nvidia-gpu
suite_id: gpu/reuse_contraction
suite_file: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/data/results/nvidia-gpu/gpu/routine_selection/20261227_013009/gpu_reuse_contraction.yaml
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
    dot_general_batch_contiguous_axis_f64_s256: contiguous_axis
    dot_general_batch_strided_axis_f64_s256: strided_axis
    reduce_max_strided_read_contiguous_axis_f64_n1048576: contiguous_axis
    reduce_max_strided_read_strided_axis_f64_n1048576: strided_axis
    reduce_min_strided_read_contiguous_axis_f64_n1048576: contiguous_axis
    reduce_min_strided_read_strided_axis_f64_n1048576: strided_axis
    reduce_prod_strided_read_contiguous_axis_f64_n1048576: contiguous_axis
    reduce_prod_strided_read_strided_axis_f64_n1048576: strided_axis
    reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576: contiguous_axis
    reduce_sum_squares_strided_read_strided_axis_f64_n1048576: strided_axis
    reduce_sum_strided_read_contiguous_axis_f64_n1048576: contiguous_axis
    reduce_sum_strided_read_strided_axis_f64_n1048576: strided_axis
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
  - 0.09358
  - 0.091461
  - 0.097201
  - 0.096401
  - 0.094661
  - 0.096051
  - 0.095701
  - 0.093131
  - 0.09485
  - 0.095751
  - 0.094141
  - 0.093401
  - 0.095491
  - 0.095731
  - 0.094741
  median_ms: 0.09485
  bytes_per_second: 1415052482867.6858
  torch_version: 2.11.0+cu128
  cuda_version: '12.8'
  timestamp: '2026-12-27T01:43:43.379962+00:00'
gpu_assignment:
  role: benchmark
  physical_device_index: 0
  device_uuid: GPU-ffe68940-7635-62ad-804a-c6d9eb6979b9
  cuda_visible_devices: GPU-ffe68940-7635-62ad-804a-c6d9eb6979b9
  process_device_ordinal: 0
  verification_only: false
collection:
  command: BENCHMARK_TARGET_PROFILE=nvidia-gpu GPU_BENCH_DEVICE=0 BENCH_RUNS=15 BENCH_WARMUPS=3
    ./scripts/run_gpu_public_api.sh reuse_contraction
  devcontainer_config: .devcontainer/cuda/devcontainer.json
  expected_cases: 62
  selected_cases: 62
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
    data/results/nvidia-gpu/gpu/reuse_contraction/20261227_013009/fixtures/manifest.json: 3841a81a9dc8ce2120d898fb61ad0dc07fea9f4a4e1ee0c878bfc89ad05f4ef4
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
        finished_at: '2026-12-27T01:44:31Z'
      pytorch-cuda:
        arm: pytorch-cuda
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-27T01:44:19Z'
      tenferro-cuda-direct:
        arm: tenferro-cuda-direct
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-27T01:44:02Z'
      tenferro-cuda-eager:
        arm: tenferro-cuda-eager
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-27T01:44:12Z'
  compile:
    case_wall_seconds: 38.62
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
| add_into_f64_n1048576 | tenferro-cuda-direct | add_into_f64_n1048576 untimed 463.4 ms is 7392% of the 6.3 ms timed region (budget 20%) |
| add_read_into_f64_n1048576 | tenferro-cuda-direct | add_read_into_f64_n1048576 untimed 345.2 ms is 5476% of the 6.3 ms timed region (budget 20%) |
| sub_into_f64_n1048576 | tenferro-cuda-direct | sub_into_f64_n1048576 untimed 335.5 ms is 5340% of the 6.3 ms timed region (budget 20%) |
| sub_read_into_f64_n1048576 | tenferro-cuda-direct | sub_read_into_f64_n1048576 untimed 361.3 ms is 5728% of the 6.3 ms timed region (budget 20%) |
| mul_into_f64_n1048576 | tenferro-cuda-direct | mul_into_f64_n1048576 untimed 344.1 ms is 5478% of the 6.3 ms timed region (budget 20%) |
| mul_read_into_f64_n1048576 | tenferro-cuda-direct | mul_read_into_f64_n1048576 untimed 332.4 ms is 5156% of the 6.4 ms timed region (budget 20%) |
| div_into_f64_n1048576 | tenferro-cuda-direct | div_into_f64_n1048576 untimed 335.7 ms is 5345% of the 6.3 ms timed region (budget 20%) |
| div_read_into_f64_n1048576 | tenferro-cuda-direct | div_read_into_f64_n1048576 untimed 345.7 ms is 5559% of the 6.2 ms timed region (budget 20%) |
| neg_into_f64_n1048576 | tenferro-cuda-direct | neg_into_f64_n1048576 untimed 352.1 ms is 8337% of the 4.2 ms timed region (budget 20%) |
| neg_read_into_f64_n1048576 | tenferro-cuda-direct | neg_read_into_f64_n1048576 untimed 324.6 ms is 7697% of the 4.2 ms timed region (budget 20%) |
| conj_into_c64_n1048576 | tenferro-cuda-direct | conj_into_c64_n1048576 untimed 327.1 ms is 5464% of the 6.0 ms timed region (budget 20%) |
| conj_read_into_c64_n1048576 | tenferro-cuda-direct | conj_read_into_c64_n1048576 untimed 350.8 ms is 5547% of the 6.3 ms timed region (budget 20%) |
| tensordot_f64_n262144 | tenferro-cuda-direct | tensordot_f64_n262144 untimed 2465.3 ms is 4440% of the 55.5 ms timed region (budget 20%) |
| vdot_read_f64_n262144 | tenferro-cuda-direct | vdot_read_f64_n262144 untimed 319.6 ms is 972% of the 32.9 ms timed region (budget 20%) |
| norm_squared_read_f64_n262144 | tenferro-cuda-direct | norm_squared_read_f64_n262144 untimed 10.7 ms is 27% of the 39.5 ms timed region (budget 20%) |
| axpby_read_into_accum_f64_n1048576 | tenferro-cuda-direct | axpby_read_into_accum_f64_n1048576 untimed 367.0 ms is 4421% of the 8.3 ms timed region (budget 20%) |
| dot_general_read_into_f64_s256 | tenferro-cuda-direct | dot_general_read_into_f64_s256 untimed 258.5 ms is 440% of the 58.7 ms timed region (budget 20%) |
| dot_general_read_into_accum_f64_s256 | tenferro-cuda-direct | dot_general_read_into_accum_f64_s256 untimed 281.6 ms is 807% of the 34.9 ms timed region (budget 20%) |
| dot_general_read_into_accum_cached_f64_s256 | tenferro-cuda-direct | dot_general_read_into_accum_cached_f64_s256 untimed 317.3 ms is 853% of the 37.2 ms timed region (budget 20%) |
| add_strided_read_f64_n1048576 | tenferro-cuda-direct | add_strided_read_f64_n1048576 untimed 98.5 ms is 798% of the 12.3 ms timed region (budget 20%) |
| mul_strided_read_f64_n1048576 | tenferro-cuda-direct | mul_strided_read_f64_n1048576 untimed 97.2 ms is 780% of the 12.5 ms timed region (budget 20%) |
| neg_strided_read_f64_n1048576 | tenferro-cuda-direct | neg_strided_read_f64_n1048576 untimed 82.5 ms is 1094% of the 7.5 ms timed region (budget 20%) |
| exp_strided_read_f64_n1048576 | tenferro-cuda-direct | exp_strided_read_f64_n1048576 untimed 88.1 ms is 1062% of the 8.3 ms timed region (budget 20%) |
| tanh_strided_read_f64_n1048576 | tenferro-cuda-direct | tanh_strided_read_f64_n1048576 untimed 83.5 ms is 983% of the 8.5 ms timed region (budget 20%) |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_sum_strided_read_contiguous_axis_f64_n1048576 untimed 16.8 ms is 50% of the 33.7 ms timed region (budget 20%) |
| reduce_sum_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_sum_strided_read_strided_axis_f64_n1048576 untimed 26.1 ms is 54% of the 48.2 ms timed region (budget 20%) |
| conj_strided_read_c64_n1048576 | tenferro-cuda-direct | conj_strided_read_c64_n1048576 untimed 121.5 ms is 1851% of the 6.6 ms timed region (budget 20%) |
| dot_general_batch_contiguous_axis_f64_s256 | tenferro-cuda-direct | dot_general_batch_contiguous_axis_f64_s256 untimed 35.3 ms is 131% of the 27.0 ms timed region (budget 20%) |
| dot_general_batch_strided_axis_f64_s256 | tenferro-cuda-direct | dot_general_batch_strided_axis_f64_s256 untimed 30.1 ms is 52% of the 57.7 ms timed region (budget 20%) |
| dot_conj_l0r0_c64_n262144 | tenferro-cuda-direct | dot_conj_l0r0_c64_n262144 untimed 26.0 ms is 48% of the 53.9 ms timed region (budget 20%) |
| einsum_plan_owned_f64_s256 | tenferro-cuda-direct | einsum_plan_owned_f64_s256 untimed 15.1 ms is 24% of the 61.8 ms timed region (budget 20%) |
| einsum_plan_read_f64_s256 | tenferro-cuda-direct | einsum_plan_read_f64_s256 untimed 13.9 ms is 30% of the 46.0 ms timed region (budget 20%) |
| einsum_plan_strided_read_f64_s256 | tenferro-cuda-direct | einsum_plan_strided_read_f64_s256 untimed 15.3 ms is 26% of the 58.3 ms timed region (budget 20%) |
| einsum_plan_into_f64_s256 | tenferro-cuda-direct | einsum_plan_into_f64_s256 untimed 454.5 ms is 940% of the 48.3 ms timed region (budget 20%) |
| einsum_plan_read_into_f64_s256 | tenferro-cuda-direct | einsum_plan_read_into_f64_s256 untimed 449.7 ms is 902% of the 49.8 ms timed region (budget 20%) |
| einsum_plan_read_into_accum_f64_s256 | tenferro-cuda-direct | einsum_plan_read_into_accum_f64_s256 untimed 474.3 ms is 836% of the 56.8 ms timed region (budget 20%) |
| einsum_plan_strided_read_into_f64_s256 | tenferro-cuda-direct | einsum_plan_strided_read_into_f64_s256 untimed 479.6 ms is 1103% of the 43.5 ms timed region (budget 20%) |
| einsum_plan_strided_read_into_accum_f64_s256 | tenferro-cuda-direct | einsum_plan_strided_read_into_accum_f64_s256 untimed 496.3 ms is 2019% of the 24.6 ms timed region (budget 20%) |
| sub_strided_read_f64_n1048576 | tenferro-cuda-direct | sub_strided_read_f64_n1048576 untimed 90.4 ms is 729% of the 12.4 ms timed region (budget 20%) |
| div_strided_read_f64_n1048576 | tenferro-cuda-direct | div_strided_read_f64_n1048576 untimed 93.8 ms is 716% of the 13.1 ms timed region (budget 20%) |
| rem_strided_read_f64_n1048576 | tenferro-cuda-direct | rem_strided_read_f64_n1048576 untimed 94.8 ms is 727% of the 13.0 ms timed region (budget 20%) |
| pow_strided_read_f64_n1048576 | tenferro-cuda-direct | pow_strided_read_f64_n1048576 untimed 101.1 ms is 516% of the 19.6 ms timed region (budget 20%) |
| maximum_strided_read_f64_n1048576 | tenferro-cuda-direct | maximum_strided_read_f64_n1048576 untimed 90.1 ms is 704% of the 12.8 ms timed region (budget 20%) |
| minimum_strided_read_f64_n1048576 | tenferro-cuda-direct | minimum_strided_read_f64_n1048576 untimed 91.8 ms is 718% of the 12.8 ms timed region (budget 20%) |
| abs_strided_read_f64_n1048576 | tenferro-cuda-direct | abs_strided_read_f64_n1048576 untimed 79.6 ms is 1070% of the 7.4 ms timed region (budget 20%) |
| sign_strided_read_f64_n1048576 | tenferro-cuda-direct | sign_strided_read_f64_n1048576 untimed 87.7 ms is 1118% of the 7.8 ms timed region (budget 20%) |
| expm1_strided_read_f64_n1048576 | tenferro-cuda-direct | expm1_strided_read_f64_n1048576 untimed 87.4 ms is 964% of the 9.1 ms timed region (budget 20%) |
| log_strided_read_f64_n1048576 | tenferro-cuda-direct | log_strided_read_f64_n1048576 untimed 81.2 ms is 828% of the 9.8 ms timed region (budget 20%) |
| log1p_strided_read_f64_n1048576 | tenferro-cuda-direct | log1p_strided_read_f64_n1048576 untimed 89.6 ms is 909% of the 9.9 ms timed region (budget 20%) |
| erf_strided_read_f64_n1048576 | tenferro-cuda-direct | erf_strided_read_f64_n1048576 untimed 102.1 ms is 971% of the 10.5 ms timed region (budget 20%) |
| sin_strided_read_f64_n1048576 | tenferro-cuda-direct | sin_strided_read_f64_n1048576 untimed 85.4 ms is 933% of the 9.2 ms timed region (budget 20%) |
| cos_strided_read_f64_n1048576 | tenferro-cuda-direct | cos_strided_read_f64_n1048576 untimed 84.3 ms is 910% of the 9.3 ms timed region (budget 20%) |
| sqrt_strided_read_f64_n1048576 | tenferro-cuda-direct | sqrt_strided_read_f64_n1048576 untimed 84.5 ms is 1042% of the 8.1 ms timed region (budget 20%) |
| rsqrt_strided_read_f64_n1048576 | tenferro-cuda-direct | rsqrt_strided_read_f64_n1048576 untimed 97.1 ms is 1212% of the 8.0 ms timed region (budget 20%) |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_prod_strided_read_contiguous_axis_f64_n1048576 untimed 17.6 ms is 53% of the 33.3 ms timed region (budget 20%) |
| reduce_prod_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_prod_strided_read_strided_axis_f64_n1048576 untimed 24.9 ms is 50% of the 49.6 ms timed region (budget 20%) |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_max_strided_read_contiguous_axis_f64_n1048576 untimed 16.7 ms is 49% of the 33.8 ms timed region (budget 20%) |
| reduce_max_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_max_strided_read_strided_axis_f64_n1048576 untimed 23.5 ms is 47% of the 49.5 ms timed region (budget 20%) |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_min_strided_read_contiguous_axis_f64_n1048576 untimed 15.4 ms is 46% of the 33.7 ms timed region (budget 20%) |
| reduce_min_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_min_strided_read_strided_axis_f64_n1048576 untimed 24.4 ms is 50% of the 49.2 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 untimed 15.1 ms is 45% of the 33.3 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_sum_squares_strided_read_strided_axis_f64_n1048576 untimed 22.7 ms is 48% of the 47.1 ms timed region (budget 20%) |
| add_into_f64_n1048576 | tenferro-cuda-eager | add_into_f64_n1048576 untimed 443.7 ms is 7015% of the 6.3 ms timed region (budget 20%) |
| add_read_into_f64_n1048576 | tenferro-cuda-eager | add_read_into_f64_n1048576 untimed 349.2 ms is 5449% of the 6.4 ms timed region (budget 20%) |
| sub_into_f64_n1048576 | tenferro-cuda-eager | sub_into_f64_n1048576 untimed 322.2 ms is 5099% of the 6.3 ms timed region (budget 20%) |
| sub_read_into_f64_n1048576 | tenferro-cuda-eager | sub_read_into_f64_n1048576 untimed 308.6 ms is 4920% of the 6.3 ms timed region (budget 20%) |
| mul_into_f64_n1048576 | tenferro-cuda-eager | mul_into_f64_n1048576 untimed 347.9 ms is 5549% of the 6.3 ms timed region (budget 20%) |
| mul_read_into_f64_n1048576 | tenferro-cuda-eager | mul_read_into_f64_n1048576 untimed 341.9 ms is 5440% of the 6.3 ms timed region (budget 20%) |
| div_into_f64_n1048576 | tenferro-cuda-eager | div_into_f64_n1048576 untimed 308.6 ms is 4904% of the 6.3 ms timed region (budget 20%) |
| div_read_into_f64_n1048576 | tenferro-cuda-eager | div_read_into_f64_n1048576 untimed 309.7 ms is 4939% of the 6.3 ms timed region (budget 20%) |
| neg_into_f64_n1048576 | tenferro-cuda-eager | neg_into_f64_n1048576 untimed 320.3 ms is 7589% of the 4.2 ms timed region (budget 20%) |
| neg_read_into_f64_n1048576 | tenferro-cuda-eager | neg_read_into_f64_n1048576 untimed 328.9 ms is 7785% of the 4.2 ms timed region (budget 20%) |
| conj_into_c64_n1048576 | tenferro-cuda-eager | conj_into_c64_n1048576 untimed 316.8 ms is 5282% of the 6.0 ms timed region (budget 20%) |
| conj_read_into_c64_n1048576 | tenferro-cuda-eager | conj_read_into_c64_n1048576 untimed 325.6 ms is 5431% of the 6.0 ms timed region (budget 20%) |
| tensordot_f64_n262144 | tenferro-cuda-eager | tensordot_f64_n262144 untimed 2363.6 ms is 4231% of the 55.9 ms timed region (budget 20%) |
| add_strided_read_f64_n1048576 | tenferro-cuda-eager | add_strided_read_f64_n1048576 untimed 71.7 ms is 577% of the 12.4 ms timed region (budget 20%) |
| mul_strided_read_f64_n1048576 | tenferro-cuda-eager | mul_strided_read_f64_n1048576 untimed 73.0 ms is 587% of the 12.4 ms timed region (budget 20%) |
| neg_strided_read_f64_n1048576 | tenferro-cuda-eager | neg_strided_read_f64_n1048576 untimed 66.5 ms is 879% of the 7.6 ms timed region (budget 20%) |
| exp_strided_read_f64_n1048576 | tenferro-cuda-eager | exp_strided_read_f64_n1048576 untimed 57.5 ms is 695% of the 8.3 ms timed region (budget 20%) |
| tanh_strided_read_f64_n1048576 | tenferro-cuda-eager | tanh_strided_read_f64_n1048576 untimed 63.4 ms is 747% of the 8.5 ms timed region (budget 20%) |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_sum_strided_read_contiguous_axis_f64_n1048576 untimed 12.2 ms is 37% of the 33.3 ms timed region (budget 20%) |
| reduce_sum_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_sum_strided_read_strided_axis_f64_n1048576 untimed 15.6 ms is 33% of the 47.4 ms timed region (budget 20%) |
| conj_strided_read_c64_n1048576 | tenferro-cuda-eager | conj_strided_read_c64_n1048576 untimed 68.3 ms is 1035% of the 6.6 ms timed region (budget 20%) |
| dot_general_batch_contiguous_axis_f64_s256 | tenferro-cuda-eager | dot_general_batch_contiguous_axis_f64_s256 untimed 20.0 ms is 62% of the 32.2 ms timed region (budget 20%) |
| dot_general_batch_strided_axis_f64_s256 | tenferro-cuda-eager | dot_general_batch_strided_axis_f64_s256 untimed 15.5 ms is 27% of the 58.0 ms timed region (budget 20%) |
| dot_conj_l0r0_c64_n262144 | tenferro-cuda-eager | dot_conj_l0r0_c64_n262144 untimed 11.1 ms is 21% of the 51.6 ms timed region (budget 20%) |
| sub_strided_read_f64_n1048576 | tenferro-cuda-eager | sub_strided_read_f64_n1048576 untimed 86.4 ms is 695% of the 12.4 ms timed region (budget 20%) |
| div_strided_read_f64_n1048576 | tenferro-cuda-eager | div_strided_read_f64_n1048576 untimed 86.6 ms is 657% of the 13.2 ms timed region (budget 20%) |
| rem_strided_read_f64_n1048576 | tenferro-cuda-eager | rem_strided_read_f64_n1048576 untimed 84.2 ms is 643% of the 13.1 ms timed region (budget 20%) |
| pow_strided_read_f64_n1048576 | tenferro-cuda-eager | pow_strided_read_f64_n1048576 untimed 80.4 ms is 409% of the 19.7 ms timed region (budget 20%) |
| maximum_strided_read_f64_n1048576 | tenferro-cuda-eager | maximum_strided_read_f64_n1048576 untimed 74.6 ms is 583% of the 12.8 ms timed region (budget 20%) |
| minimum_strided_read_f64_n1048576 | tenferro-cuda-eager | minimum_strided_read_f64_n1048576 untimed 78.6 ms is 615% of the 12.8 ms timed region (budget 20%) |
| abs_strided_read_f64_n1048576 | tenferro-cuda-eager | abs_strided_read_f64_n1048576 untimed 66.4 ms is 888% of the 7.5 ms timed region (budget 20%) |
| sign_strided_read_f64_n1048576 | tenferro-cuda-eager | sign_strided_read_f64_n1048576 untimed 55.6 ms is 709% of the 7.8 ms timed region (budget 20%) |
| expm1_strided_read_f64_n1048576 | tenferro-cuda-eager | expm1_strided_read_f64_n1048576 untimed 62.4 ms is 681% of the 9.2 ms timed region (budget 20%) |
| log_strided_read_f64_n1048576 | tenferro-cuda-eager | log_strided_read_f64_n1048576 untimed 62.1 ms is 627% of the 9.9 ms timed region (budget 20%) |
| log1p_strided_read_f64_n1048576 | tenferro-cuda-eager | log1p_strided_read_f64_n1048576 untimed 69.6 ms is 701% of the 9.9 ms timed region (budget 20%) |
| erf_strided_read_f64_n1048576 | tenferro-cuda-eager | erf_strided_read_f64_n1048576 untimed 76.6 ms is 727% of the 10.5 ms timed region (budget 20%) |
| sin_strided_read_f64_n1048576 | tenferro-cuda-eager | sin_strided_read_f64_n1048576 untimed 55.9 ms is 607% of the 9.2 ms timed region (budget 20%) |
| cos_strided_read_f64_n1048576 | tenferro-cuda-eager | cos_strided_read_f64_n1048576 untimed 56.9 ms is 611% of the 9.3 ms timed region (budget 20%) |
| sqrt_strided_read_f64_n1048576 | tenferro-cuda-eager | sqrt_strided_read_f64_n1048576 untimed 57.2 ms is 699% of the 8.2 ms timed region (budget 20%) |
| rsqrt_strided_read_f64_n1048576 | tenferro-cuda-eager | rsqrt_strided_read_f64_n1048576 untimed 69.6 ms is 862% of the 8.1 ms timed region (budget 20%) |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_prod_strided_read_contiguous_axis_f64_n1048576 untimed 7.8 ms is 24% of the 33.3 ms timed region (budget 20%) |
| reduce_prod_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_prod_strided_read_strided_axis_f64_n1048576 untimed 16.5 ms is 34% of the 49.1 ms timed region (budget 20%) |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_max_strided_read_contiguous_axis_f64_n1048576 untimed 7.7 ms is 23% of the 33.7 ms timed region (budget 20%) |
| reduce_max_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_max_strided_read_strided_axis_f64_n1048576 untimed 15.8 ms is 32% of the 49.6 ms timed region (budget 20%) |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_min_strided_read_contiguous_axis_f64_n1048576 untimed 7.6 ms is 23% of the 33.5 ms timed region (budget 20%) |
| reduce_min_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_min_strided_read_strided_axis_f64_n1048576 untimed 15.5 ms is 32% of the 49.0 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 untimed 7.4 ms is 22% of the 33.1 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_sum_squares_strided_read_strided_axis_f64_n1048576 untimed 15.6 ms is 33% of the 47.0 ms timed region (budget 20%) |
| add_into_f64_n1048576 | pytorch-cuda | add_into_f64_n1048576 untimed 196.5 ms is 3402% of the 5.8 ms timed region (budget 20%) |
| add_read_into_f64_n1048576 | pytorch-cuda | add_read_into_f64_n1048576 untimed 101.6 ms is 1755% of the 5.8 ms timed region (budget 20%) |
| sub_into_f64_n1048576 | pytorch-cuda | sub_into_f64_n1048576 untimed 63.3 ms is 1089% of the 5.8 ms timed region (budget 20%) |
| sub_read_into_f64_n1048576 | pytorch-cuda | sub_read_into_f64_n1048576 untimed 59.9 ms is 1054% of the 5.7 ms timed region (budget 20%) |
| mul_into_f64_n1048576 | pytorch-cuda | mul_into_f64_n1048576 untimed 66.6 ms is 1150% of the 5.8 ms timed region (budget 20%) |
| mul_read_into_f64_n1048576 | pytorch-cuda | mul_read_into_f64_n1048576 untimed 60.1 ms is 1039% of the 5.8 ms timed region (budget 20%) |
| div_into_f64_n1048576 | pytorch-cuda | div_into_f64_n1048576 untimed 63.3 ms is 1032% of the 6.1 ms timed region (budget 20%) |
| div_read_into_f64_n1048576 | pytorch-cuda | div_read_into_f64_n1048576 untimed 60.2 ms is 956% of the 6.3 ms timed region (budget 20%) |
| neg_into_f64_n1048576 | pytorch-cuda | neg_into_f64_n1048576 untimed 73.3 ms is 1906% of the 3.8 ms timed region (budget 20%) |
| neg_read_into_f64_n1048576 | pytorch-cuda | neg_read_into_f64_n1048576 untimed 65.3 ms is 1716% of the 3.8 ms timed region (budget 20%) |
| conj_into_c64_n1048576 | pytorch-cuda | conj_into_c64_n1048576 untimed 88.9 ms is 1476% of the 6.0 ms timed region (budget 20%) |
| conj_read_into_c64_n1048576 | pytorch-cuda | conj_read_into_c64_n1048576 untimed 82.1 ms is 1366% of the 6.0 ms timed region (budget 20%) |
| tensordot_f64_n262144 | pytorch-cuda | tensordot_f64_n262144 untimed 69.9 ms is 141% of the 49.6 ms timed region (budget 20%) |
| vdot_read_f64_n262144 | pytorch-cuda | vdot_read_f64_n262144 untimed 10.2 ms is 27% of the 38.4 ms timed region (budget 20%) |
| norm_squared_read_f64_n262144 | pytorch-cuda | norm_squared_read_f64_n262144 untimed 7.7 ms is 21% of the 37.3 ms timed region (budget 20%) |
| axpby_read_into_accum_f64_n1048576 | pytorch-cuda | axpby_read_into_accum_f64_n1048576 untimed 73.4 ms is 913% of the 8.0 ms timed region (budget 20%) |
| dot_general_read_into_f64_s256 | pytorch-cuda | dot_general_read_into_f64_s256 untimed 43.0 ms is 107% of the 40.1 ms timed region (budget 20%) |
| dot_general_read_into_accum_f64_s256 | pytorch-cuda | dot_general_read_into_accum_f64_s256 untimed 58.1 ms is 149% of the 38.9 ms timed region (budget 20%) |
| dot_general_read_into_accum_cached_f64_s256 | pytorch-cuda | dot_general_read_into_accum_cached_f64_s256 untimed 35.0 ms is 92% of the 37.9 ms timed region (budget 20%) |
| add_strided_read_f64_n1048576 | pytorch-cuda | add_strided_read_f64_n1048576 untimed 87.7 ms is 1451% of the 6.0 ms timed region (budget 20%) |
| mul_strided_read_f64_n1048576 | pytorch-cuda | mul_strided_read_f64_n1048576 untimed 87.1 ms is 1447% of the 6.0 ms timed region (budget 20%) |
| neg_strided_read_f64_n1048576 | pytorch-cuda | neg_strided_read_f64_n1048576 untimed 68.7 ms is 1790% of the 3.8 ms timed region (budget 20%) |
| exp_strided_read_f64_n1048576 | pytorch-cuda | exp_strided_read_f64_n1048576 untimed 91.6 ms is 2283% of the 4.0 ms timed region (budget 20%) |
| tanh_strided_read_f64_n1048576 | pytorch-cuda | tanh_strided_read_f64_n1048576 untimed 71.7 ms is 1794% of the 4.0 ms timed region (budget 20%) |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_sum_strided_read_contiguous_axis_f64_n1048576 untimed 33.5 ms is 95% of the 35.3 ms timed region (budget 20%) |
| reduce_sum_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | reduce_sum_strided_read_strided_axis_f64_n1048576 untimed 26.0 ms is 49% of the 53.0 ms timed region (budget 20%) |
| conj_strided_read_c64_n1048576 | pytorch-cuda | conj_strided_read_c64_n1048576 untimed 152.1 ms is 2503% of the 6.1 ms timed region (budget 20%) |
| dot_general_batch_contiguous_axis_f64_s256 | pytorch-cuda | dot_general_batch_contiguous_axis_f64_s256 untimed 21.0 ms is 69% of the 30.3 ms timed region (budget 20%) |
| dot_general_batch_strided_axis_f64_s256 | pytorch-cuda | dot_general_batch_strided_axis_f64_s256 untimed 17.1 ms is 47% of the 36.4 ms timed region (budget 20%) |
| dot_conj_l0r0_c64_n262144 | pytorch-cuda | dot_conj_l0r0_c64_n262144 untimed 10.8 ms is 22% of the 48.5 ms timed region (budget 20%) |
| einsum_plan_owned_f64_s256 | pytorch-cuda | einsum_plan_owned_f64_s256 untimed 11.1 ms is 31% of the 36.3 ms timed region (budget 20%) |
| einsum_plan_read_f64_s256 | pytorch-cuda | einsum_plan_read_f64_s256 untimed 9.5 ms is 101% of the 9.3 ms timed region (budget 20%) |
| einsum_plan_strided_read_f64_s256 | pytorch-cuda | einsum_plan_strided_read_f64_s256 untimed 12.9 ms is 35% of the 36.7 ms timed region (budget 20%) |
| einsum_plan_into_f64_s256 | pytorch-cuda | einsum_plan_into_f64_s256 untimed 10.1 ms is 32% of the 31.3 ms timed region (budget 20%) |
| einsum_plan_read_into_f64_s256 | pytorch-cuda | einsum_plan_read_into_f64_s256 untimed 28.0 ms is 83% of the 33.9 ms timed region (budget 20%) |
| einsum_plan_read_into_accum_f64_s256 | pytorch-cuda | einsum_plan_read_into_accum_f64_s256 untimed 34.2 ms is 91% of the 37.7 ms timed region (budget 20%) |
| einsum_plan_strided_read_into_f64_s256 | pytorch-cuda | einsum_plan_strided_read_into_f64_s256 untimed 10.5 ms is 33% of the 31.3 ms timed region (budget 20%) |
| einsum_plan_strided_read_into_accum_f64_s256 | pytorch-cuda | einsum_plan_strided_read_into_accum_f64_s256 untimed 33.6 ms is 90% of the 37.2 ms timed region (budget 20%) |
| sub_strided_read_f64_n1048576 | pytorch-cuda | sub_strided_read_f64_n1048576 untimed 82.6 ms is 1384% of the 6.0 ms timed region (budget 20%) |
| div_strided_read_f64_n1048576 | pytorch-cuda | div_strided_read_f64_n1048576 untimed 86.7 ms is 1379% of the 6.3 ms timed region (budget 20%) |
| rem_strided_read_f64_n1048576 | pytorch-cuda | rem_strided_read_f64_n1048576 untimed 101.3 ms is 1669% of the 6.1 ms timed region (budget 20%) |
| pow_strided_read_f64_n1048576 | pytorch-cuda | pow_strided_read_f64_n1048576 untimed 102.3 ms is 722% of the 14.2 ms timed region (budget 20%) |
| maximum_strided_read_f64_n1048576 | pytorch-cuda | maximum_strided_read_f64_n1048576 untimed 87.8 ms is 1441% of the 6.1 ms timed region (budget 20%) |
| minimum_strided_read_f64_n1048576 | pytorch-cuda | minimum_strided_read_f64_n1048576 untimed 64.6 ms is 1069% of the 6.0 ms timed region (budget 20%) |
| abs_strided_read_f64_n1048576 | pytorch-cuda | abs_strided_read_f64_n1048576 untimed 53.2 ms is 1379% of the 3.9 ms timed region (budget 20%) |
| sign_strided_read_f64_n1048576 | pytorch-cuda | sign_strided_read_f64_n1048576 untimed 57.8 ms is 1503% of the 3.8 ms timed region (budget 20%) |
| expm1_strided_read_f64_n1048576 | pytorch-cuda | expm1_strided_read_f64_n1048576 untimed 70.9 ms is 1493% of the 4.7 ms timed region (budget 20%) |
| log_strided_read_f64_n1048576 | pytorch-cuda | log_strided_read_f64_n1048576 untimed 61.3 ms is 1007% of the 6.1 ms timed region (budget 20%) |
| log1p_strided_read_f64_n1048576 | pytorch-cuda | log1p_strided_read_f64_n1048576 untimed 69.8 ms is 1094% of the 6.4 ms timed region (budget 20%) |
| erf_strided_read_f64_n1048576 | pytorch-cuda | erf_strided_read_f64_n1048576 untimed 74.3 ms is 1072% of the 6.9 ms timed region (budget 20%) |
| sin_strided_read_f64_n1048576 | pytorch-cuda | sin_strided_read_f64_n1048576 untimed 69.6 ms is 1271% of the 5.5 ms timed region (budget 20%) |
| cos_strided_read_f64_n1048576 | pytorch-cuda | cos_strided_read_f64_n1048576 untimed 68.0 ms is 1237% of the 5.5 ms timed region (budget 20%) |
| sqrt_strided_read_f64_n1048576 | pytorch-cuda | sqrt_strided_read_f64_n1048576 untimed 68.5 ms is 1697% of the 4.0 ms timed region (budget 20%) |
| rsqrt_strided_read_f64_n1048576 | pytorch-cuda | rsqrt_strided_read_f64_n1048576 untimed 72.5 ms is 1784% of the 4.1 ms timed region (budget 20%) |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_prod_strided_read_contiguous_axis_f64_n1048576 untimed 17.4 ms is 51% of the 34.4 ms timed region (budget 20%) |
| reduce_prod_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | reduce_prod_strided_read_strided_axis_f64_n1048576 untimed 23.1 ms is 44% of the 52.5 ms timed region (budget 20%) |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_max_strided_read_contiguous_axis_f64_n1048576 untimed 16.2 ms is 46% of the 35.0 ms timed region (budget 20%) |
| reduce_max_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | reduce_max_strided_read_strided_axis_f64_n1048576 untimed 25.6 ms is 46% of the 55.2 ms timed region (budget 20%) |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_min_strided_read_contiguous_axis_f64_n1048576 untimed 17.5 ms is 50% of the 35.0 ms timed region (budget 20%) |
| reduce_min_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | reduce_min_strided_read_strided_axis_f64_n1048576 untimed 26.4 ms is 50% of the 52.4 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 untimed 22.9 ms is 64% of the 35.6 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | reduce_sum_squares_strided_read_strided_axis_f64_n1048576 untimed 23.0 ms is 55% of the 41.5 ms timed region (budget 20%) |
| tensordot_f64_n262144 | jax-cuda | tensordot_f64_n262144 untimed 699.4 ms is 1951% of the 35.9 ms timed region (budget 20%) |
| vdot_read_f64_n262144 | jax-cuda | vdot_read_f64_n262144 untimed 186.2 ms is 323% of the 57.7 ms timed region (budget 20%) |
| norm_squared_read_f64_n262144 | jax-cuda | norm_squared_read_f64_n262144 untimed 12.5 ms is 22% of the 56.1 ms timed region (budget 20%) |
| add_strided_read_f64_n1048576 | jax-cuda | add_strided_read_f64_n1048576 untimed 354.5 ms is 2249% of the 15.8 ms timed region (budget 20%) |
| mul_strided_read_f64_n1048576 | jax-cuda | mul_strided_read_f64_n1048576 untimed 194.4 ms is 666% of the 29.2 ms timed region (budget 20%) |
| neg_strided_read_f64_n1048576 | jax-cuda | neg_strided_read_f64_n1048576 untimed 181.8 ms is 656% of the 27.7 ms timed region (budget 20%) |
| exp_strided_read_f64_n1048576 | jax-cuda | exp_strided_read_f64_n1048576 untimed 191.9 ms is 759% of the 25.3 ms timed region (budget 20%) |
| tanh_strided_read_f64_n1048576 | jax-cuda | tanh_strided_read_f64_n1048576 untimed 190.9 ms is 789% of the 24.2 ms timed region (budget 20%) |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | reduce_sum_strided_read_contiguous_axis_f64_n1048576 untimed 184.0 ms is 455% of the 40.5 ms timed region (budget 20%) |
| reduce_sum_strided_read_strided_axis_f64_n1048576 | jax-cuda | reduce_sum_strided_read_strided_axis_f64_n1048576 untimed 184.5 ms is 614% of the 30.1 ms timed region (budget 20%) |
| conj_strided_read_c64_n1048576 | jax-cuda | conj_strided_read_c64_n1048576 untimed 359.0 ms is 3142% of the 11.4 ms timed region (budget 20%) |
| dot_general_batch_contiguous_axis_f64_s256 | jax-cuda | dot_general_batch_contiguous_axis_f64_s256 untimed 577.8 ms is 1502% of the 38.5 ms timed region (budget 20%) |
| dot_general_batch_strided_axis_f64_s256 | jax-cuda | dot_general_batch_strided_axis_f64_s256 untimed 569.0 ms is 1470% of the 38.7 ms timed region (budget 20%) |
| dot_conj_l0r0_c64_n262144 | jax-cuda | dot_conj_l0r0_c64_n262144 untimed 104.5 ms is 191% of the 54.7 ms timed region (budget 20%) |
| einsum_plan_owned_f64_s256 | jax-cuda | einsum_plan_owned_f64_s256 untimed 460.2 ms is 963% of the 47.8 ms timed region (budget 20%) |
| einsum_plan_read_f64_s256 | jax-cuda | einsum_plan_read_f64_s256 untimed 13.7 ms is 28% of the 49.7 ms timed region (budget 20%) |
| einsum_plan_strided_read_f64_s256 | jax-cuda | einsum_plan_strided_read_f64_s256 untimed 211.3 ms is 441% of the 48.0 ms timed region (budget 20%) |
| sub_strided_read_f64_n1048576 | jax-cuda | sub_strided_read_f64_n1048576 untimed 190.5 ms is 684% of the 27.8 ms timed region (budget 20%) |
| div_strided_read_f64_n1048576 | jax-cuda | div_strided_read_f64_n1048576 untimed 179.0 ms is 703% of the 25.5 ms timed region (budget 20%) |
| rem_strided_read_f64_n1048576 | jax-cuda | rem_strided_read_f64_n1048576 untimed 213.1 ms is 850% of the 25.1 ms timed region (budget 20%) |
| pow_strided_read_f64_n1048576 | jax-cuda | pow_strided_read_f64_n1048576 untimed 187.9 ms is 611% of the 30.8 ms timed region (budget 20%) |
| maximum_strided_read_f64_n1048576 | jax-cuda | maximum_strided_read_f64_n1048576 untimed 167.1 ms is 602% of the 27.8 ms timed region (budget 20%) |
| minimum_strided_read_f64_n1048576 | jax-cuda | minimum_strided_read_f64_n1048576 untimed 170.7 ms is 597% of the 28.6 ms timed region (budget 20%) |
| abs_strided_read_f64_n1048576 | jax-cuda | abs_strided_read_f64_n1048576 untimed 178.8 ms is 800% of the 22.3 ms timed region (budget 20%) |
| sign_strided_read_f64_n1048576 | jax-cuda | sign_strided_read_f64_n1048576 untimed 182.1 ms is 822% of the 22.2 ms timed region (budget 20%) |
| expm1_strided_read_f64_n1048576 | jax-cuda | expm1_strided_read_f64_n1048576 untimed 188.7 ms is 870% of the 21.7 ms timed region (budget 20%) |
| log_strided_read_f64_n1048576 | jax-cuda | log_strided_read_f64_n1048576 untimed 199.1 ms is 881% of the 22.6 ms timed region (budget 20%) |
| log1p_strided_read_f64_n1048576 | jax-cuda | log1p_strided_read_f64_n1048576 untimed 221.2 ms is 909% of the 24.3 ms timed region (budget 20%) |
| erf_strided_read_f64_n1048576 | jax-cuda | erf_strided_read_f64_n1048576 untimed 191.8 ms is 578% of the 33.2 ms timed region (budget 20%) |
| sin_strided_read_f64_n1048576 | jax-cuda | sin_strided_read_f64_n1048576 untimed 227.3 ms is 940% of the 24.2 ms timed region (budget 20%) |
| cos_strided_read_f64_n1048576 | jax-cuda | cos_strided_read_f64_n1048576 untimed 222.9 ms is 929% of the 24.0 ms timed region (budget 20%) |
| sqrt_strided_read_f64_n1048576 | jax-cuda | sqrt_strided_read_f64_n1048576 untimed 175.3 ms is 733% of the 23.9 ms timed region (budget 20%) |
| rsqrt_strided_read_f64_n1048576 | jax-cuda | rsqrt_strided_read_f64_n1048576 untimed 180.5 ms is 545% of the 33.1 ms timed region (budget 20%) |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | reduce_prod_strided_read_contiguous_axis_f64_n1048576 untimed 182.5 ms is 463% of the 39.4 ms timed region (budget 20%) |
| reduce_prod_strided_read_strided_axis_f64_n1048576 | jax-cuda | reduce_prod_strided_read_strided_axis_f64_n1048576 untimed 185.5 ms is 606% of the 30.6 ms timed region (budget 20%) |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | reduce_max_strided_read_contiguous_axis_f64_n1048576 untimed 202.2 ms is 563% of the 35.9 ms timed region (budget 20%) |
| reduce_max_strided_read_strided_axis_f64_n1048576 | jax-cuda | reduce_max_strided_read_strided_axis_f64_n1048576 untimed 265.5 ms is 718% of the 37.0 ms timed region (budget 20%) |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | reduce_min_strided_read_contiguous_axis_f64_n1048576 untimed 101.9 ms is 251% of the 40.5 ms timed region (budget 20%) |
| reduce_min_strided_read_strided_axis_f64_n1048576 | jax-cuda | reduce_min_strided_read_strided_axis_f64_n1048576 untimed 156.1 ms is 285% of the 54.8 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 untimed 186.2 ms is 401% of the 46.4 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 | jax-cuda | reduce_sum_squares_strided_read_strided_axis_f64_n1048576 untimed 75.3 ms is 164% of the 45.8 ms timed region (budget 20%) |
