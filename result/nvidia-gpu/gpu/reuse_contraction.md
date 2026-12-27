# gpu/reuse_contraction: CUDA public API benchmark

Measured cells: **213**. Unsupported cells: **35**, including **0** numerically verified but timing-excluded cells. Historical cells: **24** (status `superseded`, excluded from the current counts above and listed under Superseded rows). Unsupported and historical cells do not count as measured coverage.

Logical traffic: this run measured a plain device copy of 67108864 bytes at **1471.3 GB/s** on this device. Every record carries the logical bytes the case must move per operation and the ratio of the case's implied rate to that copy rate, in the sampling table below. Logical bytes are the declared array sizes, not device DRAM traffic: a case whose operands stay in cache moves less DRAM than its arrays suggest, so a ratio above 1 is recorded, not rejected.

Raw run: `data/results/nvidia-gpu/gpu/reuse_contraction/20261227_081951/`.

Isolated public APIs and explicit unsupported timing contracts. Issue 155.

This run did not compile: no NVRTC module was built in any of its arms. That describes this run only, and does not show that the CUDA artifact cache was warm.

Values are median (IQR) **µs per operation**. Samples time batches of declared operations plus device synchronization; retained output memory is limited to 256 MiB. Batch counts and raw durations are preserved in JSONL.

Cases marked † (**25** of 62) were sampled with a different number of operations per sample on different arms (see Ops/sample in the sampling table). Each value is still per operation, but the arms amortise launch and synchronization over different batch sizes, so a ratio between their columns is approximate and is not presented as a like-for-like comparison.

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
| add_into_f64_n1048576 | — | 12.610 (0.101) | — | 11.881 (0.124) | unsupported |
| add_read_into_f64_n1048576 | — | 12.608 (0.135) | — | 11.949 (0.153) | unsupported |
| sub_into_f64_n1048576 | — | 12.657 (0.088) | — | 12.164 (0.200) | unsupported |
| sub_read_into_f64_n1048576 | — | 12.593 (0.097) | — | 12.401 (0.150) | unsupported |
| mul_into_f64_n1048576 | — | 12.598 (0.063) | — | 12.307 (0.320) | unsupported |
| mul_read_into_f64_n1048576 | — | 12.566 (0.136) | — | 12.669 (0.409) | unsupported |
| div_into_f64_n1048576 | — | 12.558 (0.070) | — | 13.105 (0.254) | unsupported |
| div_read_into_f64_n1048576 | — | 12.649 (0.165) | — | 13.208 (0.265) | unsupported |
| neg_into_f64_n1048576 | — | 8.748 (0.075) | — | 8.006 (0.235) | unsupported |
| neg_read_into_f64_n1048576 | — | 8.699 (0.044) | — | 8.082 (0.212) | unsupported |
| conj_into_c64_n1048576 | — | 23.878 (0.204) | — | 24.310 (0.264) | unsupported |
| conj_read_into_c64_n1048576 | — | 23.809 (0.105) | — | 24.493 (0.879) | unsupported |
| tensordot_f64_n262144 † | — | 28.805 (0.333) | 0 | 33.524 (2.849) | 193.261 (10.384) |
| vdot_read_f64_n262144 † | — | 11.347 (0.050) | 0 | 11.279 (0.862) | 87.742 (4.161) |
| norm_squared_read_f64_n262144 † | — | 10.176 (0.083) | 2 | 11.931 (1.126) | 97.665 (6.443) |
| axpby_read_into_accum_f64_n1048576 | — | 15.767 (0.069) | — | 15.963 (0.181) | unsupported |
| dot_general_read_into_f64_s256 † | — | 7.561 (0.009) | — | 14.435 (2.385) | unsupported |
| dot_general_read_into_accum_f64_s256 | — | 8.885 (0.017) | — | 13.169 (0.940) | unsupported |
| dot_general_read_into_accum_cached_f64_s256 | — | 8.894 (0.014) | — | 12.340 (0.757) | unsupported |
| add_strided_read_f64_n1048576 † | — | 25.480 (0.083) | — | 12.523 (0.168) | 96.954 (15.761) |
| mul_strided_read_f64_n1048576 | — | 25.772 (0.080) | — | 12.514 (0.248) | 90.682 (2.880) |
| neg_strided_read_f64_n1048576 | — | 15.437 (0.046) | — | 8.115 (0.515) | 90.850 (3.400) |
| exp_strided_read_f64_n1048576 | — | 16.928 (0.050) | — | 9.430 (1.517) | 73.668 (3.139) |
| tanh_strided_read_f64_n1048576 | — | 17.198 (0.039) | — | 8.373 (0.164) | 78.240 (2.954) |
| reduce_sum_strided_read_f64_n1048576 † | — | 35.930 (0.068) (superseded) | — | 13.548 (0.014) (superseded) | 33.544 (0.578) (superseded) |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 35.484 (0.042) | — | 9.195 (0.274) | 89.553 (5.208) |
| reduce_sum_strided_read_strided_axis_f64_n1048576 † | strided_axis | 24.726 (0.031) | — | 15.106 (1.516) | 82.550 (3.347) |
| conj_strided_read_c64_n1048576 | — | 26.125 (0.167) | — | 24.536 (0.493) | 74.028 (4.742) |
| dot_general_batch_f64_s256 † | — | 11.984 (0.018) (superseded) | — | 16.598 (0.025) (superseded) | 51.607 (2.008) (superseded) |
| dot_general_batch_contiguous_axis_f64_s256 † | contiguous_axis | 12.758 (0.269) | 0 | 13.383 (1.050) | 112.154 (4.206) |
| dot_general_batch_strided_axis_f64_s256 † | strided_axis | 29.455 (0.016) | 0 | 25.390 (2.091) | 110.225 (5.556) |
| dot_conj_l0r0_c64_n262144 † | — | 26.929 (0.030) | 0 | 12.707 (0.085) | 74.965 (5.572) |
| einsum_plan_owned_f64_s256 † | — | 12.846 (0.202) | — | 12.954 (0.993) | 106.595 (11.115) |
| einsum_plan_read_f64_s256 † | — | 13.057 (0.149) | — | 14.879 (2.488) | 101.413 (6.113) |
| einsum_plan_strided_read_f64_s256 † | — | 31.497 (0.999) | — | 13.110 (1.736) | 67.891 (5.180) |
| einsum_plan_into_f64_s256 † | — | 7.492 (0.114) | — | 10.627 (0.920) | unsupported |
| einsum_plan_read_into_f64_s256 † | — | 7.703 (0.140) | — | 10.397 (0.479) | unsupported |
| einsum_plan_read_into_accum_f64_s256 | — | 10.806 (1.409) | — | 12.282 (0.820) | unsupported |
| einsum_plan_strided_read_into_f64_s256 † | — | 28.631 (0.543) | — | 11.425 (0.741) | unsupported |
| einsum_plan_strided_read_into_accum_f64_s256 † | — | 27.811 (0.560) | — | 13.230 (0.914) | unsupported |
| sub_strided_read_f64_n1048576 | — | 25.607 (0.061) | — | 12.470 (0.334) | 84.177 (4.443) |
| div_strided_read_f64_n1048576 | — | 27.043 (0.064) | — | 13.069 (0.172) | 65.332 (3.182) |
| rem_strided_read_f64_n1048576 | — | 26.857 (0.103) | — | 12.586 (0.206) | 69.939 (4.348) |
| pow_strided_read_f64_n1048576 | — | 40.762 (0.072) | — | 29.678 (0.214) | 82.961 (4.642) |
| maximum_strided_read_f64_n1048576 | — | 26.423 (0.057) | — | 12.492 (0.125) | 79.293 (1.774) |
| minimum_strided_read_f64_n1048576 | — | 26.405 (0.079) | — | 12.144 (0.147) | 91.112 (2.379) |
| abs_strided_read_f64_n1048576 | — | 15.274 (0.056) | — | 8.791 (1.618) | 73.160 (1.243) |
| sign_strided_read_f64_n1048576 | — | 15.926 (0.098) | — | 8.059 (0.117) | 64.691 (1.910) |
| expm1_strided_read_f64_n1048576 | — | 18.750 (0.028) | — | 10.123 (0.180) | 66.007 (3.000) |
| log_strided_read_f64_n1048576 | — | 20.245 (0.027) | — | 12.899 (0.281) | 74.458 (2.157) |
| log1p_strided_read_f64_n1048576 | — | 20.373 (0.031) | — | 13.294 (0.150) | 64.730 (1.359) |
| erf_strided_read_f64_n1048576 | — | 21.771 (0.045) | — | 14.652 (0.206) | 91.449 (1.282) |
| sin_strided_read_f64_n1048576 | — | 18.756 (0.049) | — | 11.389 (0.154) | 65.789 (6.721) |
| cos_strided_read_f64_n1048576 | — | 18.964 (0.044) | — | 11.543 (0.225) | 67.891 (6.479) |
| sqrt_strided_read_f64_n1048576 | — | 16.712 (0.072) | — | 8.082 (0.192) | 66.052 (7.100) |
| rsqrt_strided_read_f64_n1048576 | — | 16.322 (0.058) | — | 8.103 (1.375) | 92.464 (1.742) |
| reduce_prod_strided_read_f64_n1048576 † | — | 35.347 (0.062) (superseded) | — | 13.571 (0.023) (superseded) | 45.870 (1.041) (superseded) |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 35.150 (0.082) | — | 9.019 (0.094) | 68.675 (1.139) |
| reduce_prod_strided_read_strided_axis_f64_n1048576 † | strided_axis | 25.494 (0.047) | — | 14.542 (1.058) | 64.995 (1.018) |
| reduce_max_strided_read_f64_n1048576 † | — | 35.961 (0.085) (superseded) | — | 13.619 (0.011) (superseded) | 68.921 (1.266) (superseded) |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 35.787 (0.079) | — | 9.217 (0.363) | 72.111 (2.907) |
| reduce_max_strided_read_strided_axis_f64_n1048576 † | strided_axis | 25.459 (0.037) | — | 13.933 (0.330) | 69.502 (2.090) |
| reduce_min_strided_read_f64_n1048576 † | — | 35.874 (0.075) (superseded) | — | 13.644 (0.011) (superseded) | 65.378 (0.687) (superseded) |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 35.702 (0.096) | — | 9.210 (0.090) | 69.913 (2.441) |
| reduce_min_strided_read_strided_axis_f64_n1048576 † | strided_axis | 25.315 (0.040) | — | 14.934 (1.144) | 62.782 (1.416) |
| reduce_sum_squares_strided_read_f64_n1048576 † | — | 35.788 (0.073) (superseded) | — | 21.325 (0.029) (superseded) | 1391.263 (398.769) (superseded) |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 35.348 (0.112) | — | 18.465 (0.486) | 920.021 (16.272) |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 † | strided_axis | 24.278 (0.037) | — | 23.035 (3.307) | 935.686 (14.449) |

## API-inclusive eager results

These values include eager dispatch through the `EagerTensor` API and any AD bookkeeping or output wrapping performed by the call.

| Case | Layout class | tenferro-cuda-eager | tenferro-cuda-eager launches/op |
| --- | --- | ---: | ---: |
| add_into_f64_n1048576 | — | 12.739 (0.141) | — |
| add_read_into_f64_n1048576 | — | 12.714 (0.176) | — |
| sub_into_f64_n1048576 | — | 12.684 (0.150) | — |
| sub_read_into_f64_n1048576 | — | 12.733 (0.083) | — |
| mul_into_f64_n1048576 | — | 12.715 (0.067) | — |
| mul_read_into_f64_n1048576 | — | 12.718 (0.120) | — |
| div_into_f64_n1048576 | — | 12.664 (0.080) | — |
| div_read_into_f64_n1048576 | — | 12.689 (0.143) | — |
| neg_into_f64_n1048576 | — | 8.774 (0.048) | — |
| neg_read_into_f64_n1048576 | — | 8.800 (0.047) | — |
| conj_into_c64_n1048576 | — | 23.924 (0.103) | — |
| conj_read_into_c64_n1048576 | — | 23.891 (0.124) | — |
| tensordot_f64_n262144 † | — | 28.794 (0.621) | 0 |
| vdot_read_f64_n262144 † | — | unsupported | — |
| norm_squared_read_f64_n262144 † | — | unsupported | — |
| axpby_read_into_accum_f64_n1048576 | — | unsupported | — |
| dot_general_read_into_f64_s256 † | — | unsupported | — |
| dot_general_read_into_accum_f64_s256 | — | unsupported | — |
| dot_general_read_into_accum_cached_f64_s256 | — | unsupported | — |
| add_strided_read_f64_n1048576 † | — | 25.880 (0.086) | — |
| mul_strided_read_f64_n1048576 | — | 25.932 (0.057) | — |
| neg_strided_read_f64_n1048576 | — | 15.677 (0.059) | — |
| exp_strided_read_f64_n1048576 | — | 17.176 (0.046) | — |
| tanh_strided_read_f64_n1048576 | — | 17.410 (0.064) | — |
| reduce_sum_strided_read_f64_n1048576 † | — | 35.285 (0.041) (superseded) | — |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 35.448 (0.040) | — |
| reduce_sum_strided_read_strided_axis_f64_n1048576 † | strided_axis | 24.558 (0.039) | — |
| conj_strided_read_c64_n1048576 | — | 26.320 (0.122) | — |
| dot_general_batch_f64_s256 † | — | 12.035 (0.026) (superseded) | — |
| dot_general_batch_contiguous_axis_f64_s256 † | contiguous_axis | 14.947 (0.279) | 0 |
| dot_general_batch_strided_axis_f64_s256 † | strided_axis | 29.722 (0.013) | 0 |
| dot_conj_l0r0_c64_n262144 † | — | 26.867 (0.051) | 0 |
| einsum_plan_owned_f64_s256 † | — | unsupported | — |
| einsum_plan_read_f64_s256 † | — | unsupported | — |
| einsum_plan_strided_read_f64_s256 † | — | unsupported | — |
| einsum_plan_into_f64_s256 † | — | unsupported | — |
| einsum_plan_read_into_f64_s256 † | — | unsupported | — |
| einsum_plan_read_into_accum_f64_s256 | — | unsupported | — |
| einsum_plan_strided_read_into_f64_s256 † | — | unsupported | — |
| einsum_plan_strided_read_into_accum_f64_s256 † | — | unsupported | — |
| sub_strided_read_f64_n1048576 | — | 25.810 (0.085) | — |
| div_strided_read_f64_n1048576 | — | 27.217 (0.072) | — |
| rem_strided_read_f64_n1048576 | — | 27.011 (0.124) | — |
| pow_strided_read_f64_n1048576 | — | 40.915 (0.070) | — |
| maximum_strided_read_f64_n1048576 | — | 26.621 (0.129) | — |
| minimum_strided_read_f64_n1048576 | — | 26.601 (0.128) | — |
| abs_strided_read_f64_n1048576 | — | 15.496 (0.046) | — |
| sign_strided_read_f64_n1048576 | — | 16.146 (0.074) | — |
| expm1_strided_read_f64_n1048576 | — | 19.213 (0.144) | — |
| log_strided_read_f64_n1048576 | — | 20.741 (0.134) | — |
| log1p_strided_read_f64_n1048576 | — | 20.762 (0.198) | — |
| erf_strided_read_f64_n1048576 | — | 22.186 (0.042) | — |
| sin_strided_read_f64_n1048576 | — | 19.099 (0.161) | — |
| cos_strided_read_f64_n1048576 | — | 19.210 (0.067) | — |
| sqrt_strided_read_f64_n1048576 | — | 17.095 (0.226) | — |
| rsqrt_strided_read_f64_n1048576 | — | 16.802 (0.110) | — |
| reduce_prod_strided_read_f64_n1048576 † | — | 34.941 (0.040) (superseded) | — |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 35.222 (0.077) | — |
| reduce_prod_strided_read_strided_axis_f64_n1048576 † | strided_axis | 25.503 (0.048) | — |
| reduce_max_strided_read_f64_n1048576 † | — | 35.778 (0.091) (superseded) | — |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 35.943 (0.051) | — |
| reduce_max_strided_read_strided_axis_f64_n1048576 † | strided_axis | 25.878 (0.134) | — |
| reduce_min_strided_read_f64_n1048576 † | — | 35.170 (0.043) (superseded) | — |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 35.830 (0.111) | — |
| reduce_min_strided_read_strided_axis_f64_n1048576 † | strided_axis | 25.641 (0.209) | — |
| reduce_sum_squares_strided_read_f64_n1048576 † | — | 35.107 (0.038) (superseded) | — |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 35.371 (0.217) | — |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 † | strided_axis | 24.398 (0.027) | — |

## Sampling

| Case | Backend | Ops/sample | Samples | Median batch ms | Bytes/op | Copy ratio | Verification error/tolerance |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| abs_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 2.341 | 16777216 | 0.156 | 0 |
| abs_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.281 | 16777216 | 1.297 | 0 |
| abs_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.489 | 16777216 | 0.747 | 0 |
| abs_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.496 | 16777216 | 0.736 | 0 |
| add_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| add_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.380 | 25165824 | 1.440 | 0 |
| add_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.404 | 25165824 | 1.356 | 0 |
| add_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.408 | 25165824 | 1.343 | 0 |
| add_read_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| add_read_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.382 | 25165824 | 1.431 | 0 |
| add_read_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.403 | 25165824 | 1.357 | 0 |
| add_read_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.407 | 25165824 | 1.345 | 0 |
| add_strided_read_f64_n1048576 | jax-cuda | 16 | 15 | 1.551 | 25165824 | 0.176 | 0 |
| add_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.401 | 25165824 | 1.366 | 0 |
| add_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.815 | 25165824 | 0.671 | 0 |
| add_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.828 | 25165824 | 0.661 | 0 |
| axpby_read_into_accum_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No verified single-call scaled Ref update for alpha=0.5/beta=1; public Ref.addupdate has no alpha parameter. |
| axpby_read_into_accum_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.511 | 25165824 | 1.071 | 0 |
| axpby_read_into_accum_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.505 | 25165824 | 1.085 | 0 |
| axpby_read_into_accum_f64_n1048576 | tenferro-cuda-eager | — | — | — | 25165824 | unavailable | No matching public caller-owned accumulating output API; donation is not output reuse. |
| conj_into_c64_n1048576 | jax-cuda | — | — | — | 33554432 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| conj_into_c64_n1048576 | pytorch-cuda | 16 | 15 | 0.389 | 33554432 | 0.938 | 0 |
| conj_into_c64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.382 | 33554432 | 0.955 | 0 |
| conj_into_c64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.383 | 33554432 | 0.953 | 0 |
| conj_read_into_c64_n1048576 | jax-cuda | — | — | — | 33554432 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| conj_read_into_c64_n1048576 | pytorch-cuda | 16 | 15 | 0.392 | 33554432 | 0.931 | 0 |
| conj_read_into_c64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.381 | 33554432 | 0.958 | 0 |
| conj_read_into_c64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.382 | 33554432 | 0.955 | 0 |
| conj_strided_read_c64_n1048576 | jax-cuda | 16 | 15 | 1.184 | 33554432 | 0.308 | 0 |
| conj_strided_read_c64_n1048576 | pytorch-cuda | 16 | 15 | 0.393 | 33554432 | 0.929 | 0 |
| conj_strided_read_c64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.418 | 33554432 | 0.873 | 0 |
| conj_strided_read_c64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.421 | 33554432 | 0.866 | 0 |
| cos_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 2.173 | 16777216 | 0.168 | 5.905e-08 |
| cos_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.369 | 16777216 | 0.988 | 5.905e-08 |
| cos_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.607 | 16777216 | 0.601 | 5.905e-08 |
| cos_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.615 | 16777216 | 0.594 | 5.905e-08 |
| div_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| div_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.419 | 25165824 | 1.305 | 0 |
| div_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.402 | 25165824 | 1.362 | 0 |
| div_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.405 | 25165824 | 1.351 | 0 |
| div_read_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| div_read_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.423 | 25165824 | 1.295 | 0 |
| div_read_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.405 | 25165824 | 1.352 | 0 |
| div_read_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.406 | 25165824 | 1.348 | 0 |
| div_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 2.091 | 25165824 | 0.262 | 0 |
| div_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.418 | 25165824 | 1.309 | 0 |
| div_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.865 | 25165824 | 0.632 | 0 |
| div_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.871 | 25165824 | 0.628 | 0 |
| dot_conj_l0r0_c64_n262144 | jax-cuda | 32 | 15 | 2.399 | 8388624 | 0.076 | 1.221e-05 |
| dot_conj_l0r0_c64_n262144 | pytorch-cuda | 256 | 15 | 3.253 | 8388624 | 0.449 | 1.366e-05 |
| dot_conj_l0r0_c64_n262144 | tenferro-cuda-direct | 128 | 15 | 3.447 | 8388624 | 0.212 | 1.212e-05 |
| dot_conj_l0r0_c64_n262144 | tenferro-cuda-eager | 128 | 15 | 3.439 | 8388624 | 0.212 | 1.212e-05 |
| dot_general_batch_contiguous_axis_f64_s256 | jax-cuda | 16 | 15 | 1.794 | 3210240 | 0.019 | 7.958e-07 |
| dot_general_batch_contiguous_axis_f64_s256 | pytorch-cuda | 128 | 15 | 1.713 | 3210240 | 0.163 | 7.958e-07 |
| dot_general_batch_contiguous_axis_f64_s256 | tenferro-cuda-direct | 166 | 15 | 2.118 | 3210240 | 0.171 | 7.958e-07 |
| dot_general_batch_contiguous_axis_f64_s256 | tenferro-cuda-eager | 166 | 15 | 2.481 | 3210240 | 0.146 | 7.958e-07 |
| dot_general_batch_strided_axis_f64_s256 | jax-cuda | 16 | 15 | 1.764 | 3210240 | 0.020 | 7.463e-07 |
| dot_general_batch_strided_axis_f64_s256 | pytorch-cuda | 128 | 15 | 3.250 | 3210240 | 0.086 | 7.463e-07 |
| dot_general_batch_strided_axis_f64_s256 | tenferro-cuda-direct | 128 | 15 | 3.770 | 3210240 | 0.074 | 7.463e-07 |
| dot_general_batch_strided_axis_f64_s256 | tenferro-cuda-eager | 128 | 15 | 3.804 | 3210240 | 0.073 | 7.463e-07 |
| dot_general_read_into_accum_cached_f64_s256 | jax-cuda | — | — | — | 2097152 | unavailable | No matching public caller-owned output API; allocation-returning dot and donation are different contracts. |
| dot_general_read_into_accum_cached_f64_s256 | pytorch-cuda | 256 | 15 | 3.159 | 2097152 | 0.116 | 0 |
| dot_general_read_into_accum_cached_f64_s256 | tenferro-cuda-direct | 256 | 15 | 2.277 | 2097152 | 0.160 | 0 |
| dot_general_read_into_accum_cached_f64_s256 | tenferro-cuda-eager | — | — | — | 2097152 | unavailable | No matching public caller-owned output API; allocation-returning dot and donation are different contracts. |
| dot_general_read_into_accum_f64_s256 | jax-cuda | — | — | — | 2097152 | unavailable | No matching public caller-owned output API; allocation-returning dot and donation are different contracts. |
| dot_general_read_into_accum_f64_s256 | pytorch-cuda | 256 | 15 | 3.371 | 2097152 | 0.108 | 0 |
| dot_general_read_into_accum_f64_s256 | tenferro-cuda-direct | 256 | 15 | 2.275 | 2097152 | 0.160 | 0 |
| dot_general_read_into_accum_f64_s256 | tenferro-cuda-eager | — | — | — | 2097152 | unavailable | No matching public caller-owned output API; allocation-returning dot and donation are different contracts. |
| dot_general_read_into_f64_s256 | jax-cuda | — | — | — | 2097152 | unavailable | No matching public caller-owned output API; allocation-returning dot and donation are different contracts. |
| dot_general_read_into_f64_s256 | pytorch-cuda | 256 | 15 | 3.695 | 2097152 | 0.099 | 0 |
| dot_general_read_into_f64_s256 | tenferro-cuda-direct | 512 | 15 | 3.871 | 2097152 | 0.189 | 0 |
| dot_general_read_into_f64_s256 | tenferro-cuda-eager | — | — | — | 2097152 | unavailable | No matching public caller-owned output API; allocation-returning dot and donation are different contracts. |
| einsum_plan_into_f64_s256 | jax-cuda | — | — | — | 1070080 | unavailable | No matching single public matrix multiplication with caller-owned output; Ref.set(matmul(...)) and donation change the operation. |
| einsum_plan_into_f64_s256 | pytorch-cuda | 256 | 15 | 2.720 | 1070080 | 0.068 | 0 |
| einsum_plan_into_f64_s256 | tenferro-cuda-direct | 498 | 15 | 3.731 | 1070080 | 0.097 | 0 |
| einsum_plan_into_f64_s256 | tenferro-cuda-eager | — | — | — | 1070080 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_owned_f64_s256 | jax-cuda | 32 | 15 | 3.411 | 1070080 | 0.007 | 0 |
| einsum_plan_owned_f64_s256 | pytorch-cuda | 256 | 15 | 3.316 | 1070080 | 0.056 | 0 |
| einsum_plan_owned_f64_s256 | tenferro-cuda-direct | 256 | 15 | 3.289 | 1070080 | 0.057 | 0 |
| einsum_plan_owned_f64_s256 | tenferro-cuda-eager | — | — | — | 1070080 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_read_f64_s256 | jax-cuda | 32 | 15 | 3.245 | 1070080 | 0.007 | 0 |
| einsum_plan_read_f64_s256 | pytorch-cuda | 256 | 15 | 3.809 | 1070080 | 0.049 | 0 |
| einsum_plan_read_f64_s256 | tenferro-cuda-direct | 256 | 15 | 3.343 | 1070080 | 0.056 | 0 |
| einsum_plan_read_f64_s256 | tenferro-cuda-eager | — | — | — | 1070080 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_read_into_accum_f64_s256 | jax-cuda | — | — | — | 1608704 | unavailable | No matching single public matrix multiplication with caller-owned output; Ref.set(matmul(...)) and donation change the operation. |
| einsum_plan_read_into_accum_f64_s256 | pytorch-cuda | 256 | 15 | 3.144 | 1608704 | 0.089 | 0 |
| einsum_plan_read_into_accum_f64_s256 | tenferro-cuda-direct | 256 | 15 | 2.766 | 1608704 | 0.101 | 0 |
| einsum_plan_read_into_accum_f64_s256 | tenferro-cuda-eager | — | — | — | 1608704 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_read_into_f64_s256 | jax-cuda | — | — | — | 1070080 | unavailable | No matching single public matrix multiplication with caller-owned output; Ref.set(matmul(...)) and donation change the operation. |
| einsum_plan_read_into_f64_s256 | pytorch-cuda | 256 | 15 | 2.662 | 1070080 | 0.070 | 0 |
| einsum_plan_read_into_f64_s256 | tenferro-cuda-direct | 498 | 15 | 3.836 | 1070080 | 0.094 | 0 |
| einsum_plan_read_into_f64_s256 | tenferro-cuda-eager | — | — | — | 1070080 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_strided_read_f64_s256 | jax-cuda | 32 | 15 | 2.173 | 1070080 | 0.011 | 0 |
| einsum_plan_strided_read_f64_s256 | pytorch-cuda | 128 | 15 | 1.678 | 1070080 | 0.055 | 0 |
| einsum_plan_strided_read_f64_s256 | tenferro-cuda-direct | 64 | 15 | 2.016 | 1070080 | 0.023 | 0 |
| einsum_plan_strided_read_f64_s256 | tenferro-cuda-eager | — | — | — | 1070080 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_strided_read_into_accum_f64_s256 | jax-cuda | — | — | — | 1608704 | unavailable | No matching single public matrix multiplication with caller-owned output; Ref.set(matmul(...)) and donation change the operation. |
| einsum_plan_strided_read_into_accum_f64_s256 | pytorch-cuda | 256 | 15 | 3.387 | 1608704 | 0.083 | 0 |
| einsum_plan_strided_read_into_accum_f64_s256 | tenferro-cuda-direct | 128 | 15 | 3.560 | 1608704 | 0.039 | 0 |
| einsum_plan_strided_read_into_accum_f64_s256 | tenferro-cuda-eager | — | — | — | 1608704 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_strided_read_into_f64_s256 | jax-cuda | — | — | — | 1070080 | unavailable | No matching single public matrix multiplication with caller-owned output; Ref.set(matmul(...)) and donation change the operation. |
| einsum_plan_strided_read_into_f64_s256 | pytorch-cuda | 256 | 15 | 2.925 | 1070080 | 0.064 | 0 |
| einsum_plan_strided_read_into_f64_s256 | tenferro-cuda-direct | 128 | 15 | 3.665 | 1070080 | 0.025 | 0 |
| einsum_plan_strided_read_into_f64_s256 | tenferro-cuda-eager | — | — | — | 1070080 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| erf_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 2.926 | 16777216 | 0.125 | 8.536e-08 |
| erf_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.469 | 16777216 | 0.778 | 8.536e-08 |
| erf_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.697 | 16777216 | 0.524 | 8.536e-08 |
| erf_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.710 | 16777216 | 0.514 | 8.536e-08 |
| exp_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 2.357 | 16777216 | 0.155 | 1.095e-07 |
| exp_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.302 | 16777216 | 1.209 | 1.095e-07 |
| exp_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.542 | 16777216 | 0.674 | 1.095e-07 |
| exp_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.550 | 16777216 | 0.664 | 1.095e-07 |
| expm1_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 2.112 | 16777216 | 0.173 | 7.39e-08 |
| expm1_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.324 | 16777216 | 1.126 | 7.39e-08 |
| expm1_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.600 | 16777216 | 0.608 | 7.39e-08 |
| expm1_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.615 | 16777216 | 0.593 | 7.39e-08 |
| log1p_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 2.071 | 16777216 | 0.176 | 1.11e-07 |
| log1p_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.425 | 16777216 | 0.858 | 1.11e-07 |
| log1p_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.652 | 16777216 | 0.560 | 1.11e-07 |
| log1p_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.664 | 16777216 | 0.549 | 1.11e-07 |
| log_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 2.383 | 16777216 | 0.153 | 4.308e-08 |
| log_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.413 | 16777216 | 0.884 | 4.308e-08 |
| log_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.648 | 16777216 | 0.563 | 4.308e-08 |
| log_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.664 | 16777216 | 0.550 | 4.308e-08 |
| maximum_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 2.537 | 25165824 | 0.216 | 0 |
| maximum_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.400 | 25165824 | 1.369 | 0 |
| maximum_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.846 | 25165824 | 0.647 | 0 |
| maximum_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.852 | 25165824 | 0.642 | 0 |
| minimum_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 2.916 | 25165824 | 0.188 | 0 |
| minimum_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.389 | 25165824 | 1.408 | 0 |
| minimum_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.845 | 25165824 | 0.648 | 0 |
| minimum_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.851 | 25165824 | 0.643 | 0 |
| mul_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| mul_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.394 | 25165824 | 1.390 | 0 |
| mul_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.403 | 25165824 | 1.358 | 0 |
| mul_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.407 | 25165824 | 1.345 | 0 |
| mul_read_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| mul_read_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.405 | 25165824 | 1.350 | 0 |
| mul_read_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.402 | 25165824 | 1.361 | 0 |
| mul_read_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.407 | 25165824 | 1.345 | 0 |
| mul_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 2.902 | 25165824 | 0.189 | 0 |
| mul_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.400 | 25165824 | 1.367 | 0 |
| mul_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.825 | 25165824 | 0.664 | 0 |
| mul_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.830 | 25165824 | 0.660 | 0 |
| neg_into_f64_n1048576 | jax-cuda | — | — | — | 16777216 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| neg_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.256 | 16777216 | 1.424 | 0 |
| neg_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.280 | 16777216 | 1.303 | 0 |
| neg_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.281 | 16777216 | 1.300 | 0 |
| neg_read_into_f64_n1048576 | jax-cuda | — | — | — | 16777216 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| neg_read_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.259 | 16777216 | 1.411 | 0 |
| neg_read_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.278 | 16777216 | 1.311 | 0 |
| neg_read_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.282 | 16777216 | 1.296 | 0 |
| neg_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 2.907 | 16777216 | 0.126 | 0 |
| neg_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.260 | 16777216 | 1.405 | 0 |
| neg_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.494 | 16777216 | 0.739 | 0 |
| neg_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.502 | 16777216 | 0.727 | 0 |
| norm_squared_read_f64_n262144 | jax-cuda | 32 | 15 | 3.125 | 2097160 | 0.015 | 1.664e-07 |
| norm_squared_read_f64_n262144 | pytorch-cuda | 256 | 15 | 3.054 | 2097160 | 0.119 | 1.664e-07 |
| norm_squared_read_f64_n262144 | tenferro-cuda-direct | 256 | 15 | 2.605 | 2097160 | 0.140 | 1.664e-07 |
| norm_squared_read_f64_n262144 | tenferro-cuda-eager | — | — | — | 2097160 | unavailable | No matching immediate EagerSession reduction method; the direct BackendSession API is measured separately. |
| pow_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 2.655 | 25165824 | 0.206 | 1.48e-07 |
| pow_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.950 | 25165824 | 0.576 | 1.48e-07 |
| pow_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 1.304 | 25165824 | 0.420 | 1.48e-07 |
| pow_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 1.309 | 25165824 | 0.418 | 1.48e-07 |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.308 | 8392704 | 0.079 | 0 |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 2.360 | 8392704 | 0.619 | 0 |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 2.290 | 8392704 | 0.159 | 0 |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 2.300 | 8392704 | 0.159 | 0 |
| reduce_max_strided_read_strided_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.224 | 8392704 | 0.082 | 0 |
| reduce_max_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.567 | 8392704 | 0.409 | 0 |
| reduce_max_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 3.259 | 8392704 | 0.224 | 0 |
| reduce_max_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 3.312 | 8392704 | 0.220 | 0 |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.237 | 8392704 | 0.082 | 0 |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 2.358 | 8392704 | 0.619 | 0 |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 2.285 | 8392704 | 0.160 | 0 |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 2.293 | 8392704 | 0.159 | 0 |
| reduce_min_strided_read_strided_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.009 | 8392704 | 0.091 | 0 |
| reduce_min_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | 128 | 15 | 1.912 | 8392704 | 0.382 | 0 |
| reduce_min_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 3.240 | 8392704 | 0.225 | 0 |
| reduce_min_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 3.282 | 8392704 | 0.222 | 0 |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.198 | 8392704 | 0.083 | 4.995e-06 |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 2.309 | 8392704 | 0.632 | 4.995e-06 |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 2.250 | 8392704 | 0.162 | 4.661e-06 |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 2.254 | 8392704 | 0.162 | 4.661e-06 |
| reduce_prod_strided_read_strided_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.080 | 8392704 | 0.088 | 4.438e-06 |
| reduce_prod_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.723 | 8392704 | 0.392 | 4.106e-06 |
| reduce_prod_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 3.263 | 8392704 | 0.224 | 4.661e-06 |
| reduce_prod_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 3.264 | 8392704 | 0.224 | 4.661e-06 |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | 4 | 15 | 3.680 | 8392704 | 0.006 | 3.311e-07 |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | 128 | 15 | 2.364 | 8392704 | 0.309 | 3.309e-07 |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 2.262 | 8392704 | 0.161 | 3.312e-07 |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 2.264 | 8392704 | 0.161 | 3.312e-07 |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 | jax-cuda | 4 | 15 | 3.743 | 8392704 | 0.006 | 3.311e-07 |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | 128 | 15 | 2.948 | 8392704 | 0.248 | 3.309e-07 |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 3.108 | 8392704 | 0.235 | 3.312e-07 |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 3.123 | 8392704 | 0.234 | 3.312e-07 |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.866 | 8392704 | 0.064 | 7.159e-06 |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 2.354 | 8392704 | 0.620 | 3.253e-06 |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 2.271 | 8392704 | 0.161 | 4.724e-06 |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 2.269 | 8392704 | 0.161 | 4.724e-06 |
| reduce_sum_strided_read_strided_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.642 | 8392704 | 0.069 | 5.662e-06 |
| reduce_sum_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | 128 | 15 | 1.934 | 8392704 | 0.378 | 5.935e-06 |
| reduce_sum_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 3.165 | 8392704 | 0.231 | 5.971e-06 |
| reduce_sum_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 3.143 | 8392704 | 0.232 | 5.971e-06 |
| rem_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 2.238 | 25165824 | 0.245 | 0 |
| rem_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.403 | 25165824 | 1.359 | 0 |
| rem_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.859 | 25165824 | 0.637 | 0 |
| rem_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.864 | 25165824 | 0.633 | 0 |
| rsqrt_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 2.959 | 16777216 | 0.123 | 6.504e-08 |
| rsqrt_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.259 | 16777216 | 1.407 | 6.504e-08 |
| rsqrt_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.522 | 16777216 | 0.699 | 6.504e-08 |
| rsqrt_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.538 | 16777216 | 0.679 | 6.504e-08 |
| sign_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 2.070 | 16777216 | 0.176 | 0 |
| sign_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.258 | 16777216 | 1.415 | 0 |
| sign_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.510 | 16777216 | 0.716 | 0 |
| sign_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.517 | 16777216 | 0.706 | 0 |
| sin_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 2.105 | 16777216 | 0.173 | 4.153e-08 |
| sin_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.364 | 16777216 | 1.001 | 4.153e-08 |
| sin_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.600 | 16777216 | 0.608 | 4.153e-08 |
| sin_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.611 | 16777216 | 0.597 | 4.153e-08 |
| sqrt_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 2.114 | 16777216 | 0.173 | 0 |
| sqrt_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.259 | 16777216 | 1.411 | 0 |
| sqrt_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.535 | 16777216 | 0.682 | 0 |
| sqrt_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.547 | 16777216 | 0.667 | 0 |
| sub_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| sub_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.389 | 25165824 | 1.406 | 0 |
| sub_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.405 | 25165824 | 1.351 | 0 |
| sub_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.406 | 25165824 | 1.348 | 0 |
| sub_read_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| sub_read_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.397 | 25165824 | 1.379 | 0 |
| sub_read_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.403 | 25165824 | 1.358 | 0 |
| sub_read_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.407 | 25165824 | 1.343 | 0 |
| sub_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 2.694 | 25165824 | 0.203 | 0 |
| sub_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.399 | 25165824 | 1.372 | 0 |
| sub_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.819 | 25165824 | 0.668 | 0 |
| sub_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.826 | 25165824 | 0.663 | 0 |
| tanh_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 2.504 | 16777216 | 0.146 | 4.437e-08 |
| tanh_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.268 | 16777216 | 1.362 | 4.437e-08 |
| tanh_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.550 | 16777216 | 0.663 | 4.437e-08 |
| tanh_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.557 | 16777216 | 0.655 | 4.437e-08 |
| tensordot_f64_n262144 | jax-cuda | 16 | 15 | 3.092 | 6291456 | 0.022 | 6.714e-06 |
| tensordot_f64_n262144 | pytorch-cuda | 128 | 15 | 4.291 | 6291456 | 0.128 | 6.714e-06 |
| tensordot_f64_n262144 | tenferro-cuda-direct | 128 | 15 | 3.687 | 6291456 | 0.148 | 6.714e-06 |
| tensordot_f64_n262144 | tenferro-cuda-eager | 128 | 15 | 3.686 | 6291456 | 0.149 | 6.714e-06 |
| vdot_read_f64_n262144 | jax-cuda | 32 | 15 | 2.808 | 4194312 | 0.032 | 2.995e-06 |
| vdot_read_f64_n262144 | pytorch-cuda | 256 | 15 | 2.887 | 4194312 | 0.253 | 2.995e-06 |
| vdot_read_f64_n262144 | tenferro-cuda-direct | 256 | 15 | 2.905 | 4194312 | 0.251 | 2.995e-06 |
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
suite_file: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/data/results/nvidia-gpu/gpu/routine_selection/20261227_081951/gpu_reuse_contraction.yaml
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
  - 0.091253
  - 0.091442
  - 0.091113
  - 0.103757
  - 0.099028
  - 0.092035
  - 0.09019
  - 0.090742
  - 0.091584
  - 0.091183
  - 0.090983
  - 0.08968
  - 0.091222
  - 0.090451
  - 0.093207
  median_ms: 0.091222
  bytes_per_second: 1471330687772.6863
  torch_version: 2.11.0+cu128
  cuda_version: '12.8'
  timestamp: '2026-12-27T08:36:06.096045+00:00'
gpu_assignment:
  role: benchmark
  physical_device_index: 0
  device_uuid: GPU-bbed17d7-479d-57b4-9e4e-37d48d6cfcc5
  cuda_visible_devices: GPU-bbed17d7-479d-57b4-9e4e-37d48d6cfcc5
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
    data/results/nvidia-gpu/gpu/reuse_contraction/20261227_081951/fixtures/manifest.json: 3841a81a9dc8ce2120d898fb61ad0dc07fea9f4a4e1ee0c878bfc89ad05f4ef4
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
        finished_at: '2026-12-27T08:37:06Z'
      pytorch-cuda:
        arm: pytorch-cuda
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-27T08:36:49Z'
      tenferro-cuda-direct:
        arm: tenferro-cuda-direct
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-27T08:36:26Z'
      tenferro-cuda-eager:
        arm: tenferro-cuda-eager
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-27T08:36:37Z'
  compile:
    case_wall_seconds: 48.513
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
| add_into_f64_n1048576 | tenferro-cuda-direct | add_into_f64_n1048576 untimed 474.2 ms is 7834% of the 6.1 ms timed region (budget 20%) |
| add_read_into_f64_n1048576 | tenferro-cuda-direct | add_read_into_f64_n1048576 untimed 393.4 ms is 6435% of the 6.1 ms timed region (budget 20%) |
| sub_into_f64_n1048576 | tenferro-cuda-direct | sub_into_f64_n1048576 untimed 404.3 ms is 6656% of the 6.1 ms timed region (budget 20%) |
| sub_read_into_f64_n1048576 | tenferro-cuda-direct | sub_read_into_f64_n1048576 untimed 373.2 ms is 6173% of the 6.0 ms timed region (budget 20%) |
| mul_into_f64_n1048576 | tenferro-cuda-direct | mul_into_f64_n1048576 untimed 389.2 ms is 6439% of the 6.0 ms timed region (budget 20%) |
| mul_read_into_f64_n1048576 | tenferro-cuda-direct | mul_read_into_f64_n1048576 untimed 359.3 ms is 5917% of the 6.1 ms timed region (budget 20%) |
| div_into_f64_n1048576 | tenferro-cuda-direct | div_into_f64_n1048576 untimed 352.1 ms is 5824% of the 6.0 ms timed region (budget 20%) |
| div_read_into_f64_n1048576 | tenferro-cuda-direct | div_read_into_f64_n1048576 untimed 378.8 ms is 5920% of the 6.4 ms timed region (budget 20%) |
| neg_into_f64_n1048576 | tenferro-cuda-direct | neg_into_f64_n1048576 untimed 383.5 ms is 9102% of the 4.2 ms timed region (budget 20%) |
| neg_read_into_f64_n1048576 | tenferro-cuda-direct | neg_read_into_f64_n1048576 untimed 383.3 ms is 9173% of the 4.2 ms timed region (budget 20%) |
| conj_into_c64_n1048576 | tenferro-cuda-direct | conj_into_c64_n1048576 untimed 414.8 ms is 7223% of the 5.7 ms timed region (budget 20%) |
| conj_read_into_c64_n1048576 | tenferro-cuda-direct | conj_read_into_c64_n1048576 untimed 390.0 ms is 6822% of the 5.7 ms timed region (budget 20%) |
| tensordot_f64_n262144 | tenferro-cuda-direct | tensordot_f64_n262144 untimed 2555.1 ms is 4169% of the 61.3 ms timed region (budget 20%) |
| vdot_read_f64_n262144 | tenferro-cuda-direct | vdot_read_f64_n262144 untimed 26.8 ms is 62% of the 43.6 ms timed region (budget 20%) |
| norm_squared_read_f64_n262144 | tenferro-cuda-direct | norm_squared_read_f64_n262144 untimed 11.5 ms is 29% of the 39.1 ms timed region (budget 20%) |
| axpby_read_into_accum_f64_n1048576 | tenferro-cuda-direct | axpby_read_into_accum_f64_n1048576 untimed 402.5 ms is 5322% of the 7.6 ms timed region (budget 20%) |
| dot_general_read_into_f64_s256 | tenferro-cuda-direct | dot_general_read_into_f64_s256 untimed 287.9 ms is 495% of the 58.1 ms timed region (budget 20%) |
| dot_general_read_into_accum_f64_s256 | tenferro-cuda-direct | dot_general_read_into_accum_f64_s256 untimed 299.8 ms is 877% of the 34.2 ms timed region (budget 20%) |
| dot_general_read_into_accum_cached_f64_s256 | tenferro-cuda-direct | dot_general_read_into_accum_cached_f64_s256 untimed 337.2 ms is 980% of the 34.4 ms timed region (budget 20%) |
| add_strided_read_f64_n1048576 | tenferro-cuda-direct | add_strided_read_f64_n1048576 untimed 116.4 ms is 952% of the 12.2 ms timed region (budget 20%) |
| mul_strided_read_f64_n1048576 | tenferro-cuda-direct | mul_strided_read_f64_n1048576 untimed 114.9 ms is 929% of the 12.4 ms timed region (budget 20%) |
| neg_strided_read_f64_n1048576 | tenferro-cuda-direct | neg_strided_read_f64_n1048576 untimed 90.6 ms is 1221% of the 7.4 ms timed region (budget 20%) |
| exp_strided_read_f64_n1048576 | tenferro-cuda-direct | exp_strided_read_f64_n1048576 untimed 89.8 ms is 1105% of the 8.1 ms timed region (budget 20%) |
| tanh_strided_read_f64_n1048576 | tenferro-cuda-direct | tanh_strided_read_f64_n1048576 untimed 96.7 ms is 1172% of the 8.3 ms timed region (budget 20%) |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_sum_strided_read_contiguous_axis_f64_n1048576 untimed 18.7 ms is 55% of the 34.1 ms timed region (budget 20%) |
| reduce_sum_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_sum_strided_read_strided_axis_f64_n1048576 untimed 27.1 ms is 57% of the 47.7 ms timed region (budget 20%) |
| conj_strided_read_c64_n1048576 | tenferro-cuda-direct | conj_strided_read_c64_n1048576 untimed 145.0 ms is 2315% of the 6.3 ms timed region (budget 20%) |
| dot_general_batch_contiguous_axis_f64_s256 | tenferro-cuda-direct | dot_general_batch_contiguous_axis_f64_s256 untimed 29.1 ms is 92% of the 31.8 ms timed region (budget 20%) |
| dot_general_batch_strided_axis_f64_s256 | tenferro-cuda-direct | dot_general_batch_strided_axis_f64_s256 untimed 29.0 ms is 51% of the 56.6 ms timed region (budget 20%) |
| dot_conj_l0r0_c64_n262144 | tenferro-cuda-direct | dot_conj_l0r0_c64_n262144 untimed 22.0 ms is 42% of the 51.8 ms timed region (budget 20%) |
| einsum_plan_owned_f64_s256 | tenferro-cuda-direct | einsum_plan_owned_f64_s256 untimed 17.2 ms is 35% of the 49.6 ms timed region (budget 20%) |
| einsum_plan_read_f64_s256 | tenferro-cuda-direct | einsum_plan_read_f64_s256 untimed 16.9 ms is 34% of the 50.0 ms timed region (budget 20%) |
| einsum_plan_strided_read_f64_s256 | tenferro-cuda-direct | einsum_plan_strided_read_f64_s256 untimed 10.9 ms is 35% of the 30.7 ms timed region (budget 20%) |
| einsum_plan_into_f64_s256 | tenferro-cuda-direct | einsum_plan_into_f64_s256 untimed 508.4 ms is 906% of the 56.1 ms timed region (budget 20%) |
| einsum_plan_read_into_f64_s256 | tenferro-cuda-direct | einsum_plan_read_into_f64_s256 untimed 524.7 ms is 906% of the 57.9 ms timed region (budget 20%) |
| einsum_plan_read_into_accum_f64_s256 | tenferro-cuda-direct | einsum_plan_read_into_accum_f64_s256 untimed 587.2 ms is 1418% of the 41.4 ms timed region (budget 20%) |
| einsum_plan_strided_read_into_f64_s256 | tenferro-cuda-direct | einsum_plan_strided_read_into_f64_s256 untimed 565.4 ms is 1027% of the 55.0 ms timed region (budget 20%) |
| einsum_plan_strided_read_into_accum_f64_s256 | tenferro-cuda-direct | einsum_plan_strided_read_into_accum_f64_s256 untimed 515.1 ms is 966% of the 53.3 ms timed region (budget 20%) |
| sub_strided_read_f64_n1048576 | tenferro-cuda-direct | sub_strided_read_f64_n1048576 untimed 109.2 ms is 888% of the 12.3 ms timed region (budget 20%) |
| div_strided_read_f64_n1048576 | tenferro-cuda-direct | div_strided_read_f64_n1048576 untimed 115.9 ms is 893% of the 13.0 ms timed region (budget 20%) |
| rem_strided_read_f64_n1048576 | tenferro-cuda-direct | rem_strided_read_f64_n1048576 untimed 121.5 ms is 939% of the 12.9 ms timed region (budget 20%) |
| pow_strided_read_f64_n1048576 | tenferro-cuda-direct | pow_strided_read_f64_n1048576 untimed 122.0 ms is 623% of the 19.6 ms timed region (budget 20%) |
| maximum_strided_read_f64_n1048576 | tenferro-cuda-direct | maximum_strided_read_f64_n1048576 untimed 113.4 ms is 894% of the 12.7 ms timed region (budget 20%) |
| minimum_strided_read_f64_n1048576 | tenferro-cuda-direct | minimum_strided_read_f64_n1048576 untimed 117.6 ms is 927% of the 12.7 ms timed region (budget 20%) |
| abs_strided_read_f64_n1048576 | tenferro-cuda-direct | abs_strided_read_f64_n1048576 untimed 93.5 ms is 1277% of the 7.3 ms timed region (budget 20%) |
| sign_strided_read_f64_n1048576 | tenferro-cuda-direct | sign_strided_read_f64_n1048576 untimed 98.3 ms is 1282% of the 7.7 ms timed region (budget 20%) |
| expm1_strided_read_f64_n1048576 | tenferro-cuda-direct | expm1_strided_read_f64_n1048576 untimed 103.5 ms is 1149% of the 9.0 ms timed region (budget 20%) |
| log_strided_read_f64_n1048576 | tenferro-cuda-direct | log_strided_read_f64_n1048576 untimed 102.9 ms is 1059% of the 9.7 ms timed region (budget 20%) |
| log1p_strided_read_f64_n1048576 | tenferro-cuda-direct | log1p_strided_read_f64_n1048576 untimed 113.0 ms is 1153% of the 9.8 ms timed region (budget 20%) |
| erf_strided_read_f64_n1048576 | tenferro-cuda-direct | erf_strided_read_f64_n1048576 untimed 131.3 ms is 1256% of the 10.5 ms timed region (budget 20%) |
| sin_strided_read_f64_n1048576 | tenferro-cuda-direct | sin_strided_read_f64_n1048576 untimed 100.9 ms is 1120% of the 9.0 ms timed region (budget 20%) |
| cos_strided_read_f64_n1048576 | tenferro-cuda-direct | cos_strided_read_f64_n1048576 untimed 112.2 ms is 1233% of the 9.1 ms timed region (budget 20%) |
| sqrt_strided_read_f64_n1048576 | tenferro-cuda-direct | sqrt_strided_read_f64_n1048576 untimed 102.7 ms is 1273% of the 8.1 ms timed region (budget 20%) |
| rsqrt_strided_read_f64_n1048576 | tenferro-cuda-direct | rsqrt_strided_read_f64_n1048576 untimed 113.7 ms is 1447% of the 7.9 ms timed region (budget 20%) |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_prod_strided_read_contiguous_axis_f64_n1048576 untimed 17.8 ms is 53% of the 33.8 ms timed region (budget 20%) |
| reduce_prod_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_prod_strided_read_strided_axis_f64_n1048576 untimed 28.5 ms is 58% of the 49.1 ms timed region (budget 20%) |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_max_strided_read_contiguous_axis_f64_n1048576 untimed 18.9 ms is 55% of the 34.4 ms timed region (budget 20%) |
| reduce_max_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_max_strided_read_strided_axis_f64_n1048576 untimed 27.7 ms is 56% of the 49.7 ms timed region (budget 20%) |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_min_strided_read_contiguous_axis_f64_n1048576 untimed 19.1 ms is 56% of the 34.3 ms timed region (budget 20%) |
| reduce_min_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_min_strided_read_strided_axis_f64_n1048576 untimed 27.1 ms is 56% of the 48.6 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 untimed 17.5 ms is 52% of the 33.9 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_sum_squares_strided_read_strided_axis_f64_n1048576 untimed 29.0 ms is 62% of the 46.6 ms timed region (budget 20%) |
| add_into_f64_n1048576 | tenferro-cuda-eager | add_into_f64_n1048576 untimed 454.0 ms is 7433% of the 6.1 ms timed region (budget 20%) |
| add_read_into_f64_n1048576 | tenferro-cuda-eager | add_read_into_f64_n1048576 untimed 376.4 ms is 6165% of the 6.1 ms timed region (budget 20%) |
| sub_into_f64_n1048576 | tenferro-cuda-eager | sub_into_f64_n1048576 untimed 394.3 ms is 6482% of the 6.1 ms timed region (budget 20%) |
| sub_read_into_f64_n1048576 | tenferro-cuda-eager | sub_read_into_f64_n1048576 untimed 369.1 ms is 6012% of the 6.1 ms timed region (budget 20%) |
| mul_into_f64_n1048576 | tenferro-cuda-eager | mul_into_f64_n1048576 untimed 379.0 ms is 6204% of the 6.1 ms timed region (budget 20%) |
| mul_read_into_f64_n1048576 | tenferro-cuda-eager | mul_read_into_f64_n1048576 untimed 348.9 ms is 5699% of the 6.1 ms timed region (budget 20%) |
| div_into_f64_n1048576 | tenferro-cuda-eager | div_into_f64_n1048576 untimed 353.8 ms is 5824% of the 6.1 ms timed region (budget 20%) |
| div_read_into_f64_n1048576 | tenferro-cuda-eager | div_read_into_f64_n1048576 untimed 366.8 ms is 6021% of the 6.1 ms timed region (budget 20%) |
| neg_into_f64_n1048576 | tenferro-cuda-eager | neg_into_f64_n1048576 untimed 390.8 ms is 9283% of the 4.2 ms timed region (budget 20%) |
| neg_read_into_f64_n1048576 | tenferro-cuda-eager | neg_read_into_f64_n1048576 untimed 384.9 ms is 9113% of the 4.2 ms timed region (budget 20%) |
| conj_into_c64_n1048576 | tenferro-cuda-eager | conj_into_c64_n1048576 untimed 383.1 ms is 6614% of the 5.8 ms timed region (budget 20%) |
| conj_read_into_c64_n1048576 | tenferro-cuda-eager | conj_read_into_c64_n1048576 untimed 373.1 ms is 6511% of the 5.7 ms timed region (budget 20%) |
| tensordot_f64_n262144 | tenferro-cuda-eager | tensordot_f64_n262144 untimed 2698.9 ms is 4840% of the 55.8 ms timed region (budget 20%) |
| add_strided_read_f64_n1048576 | tenferro-cuda-eager | add_strided_read_f64_n1048576 untimed 89.0 ms is 716% of the 12.4 ms timed region (budget 20%) |
| mul_strided_read_f64_n1048576 | tenferro-cuda-eager | mul_strided_read_f64_n1048576 untimed 100.1 ms is 804% of the 12.5 ms timed region (budget 20%) |
| neg_strided_read_f64_n1048576 | tenferro-cuda-eager | neg_strided_read_f64_n1048576 untimed 89.5 ms is 1190% of the 7.5 ms timed region (budget 20%) |
| exp_strided_read_f64_n1048576 | tenferro-cuda-eager | exp_strided_read_f64_n1048576 untimed 73.9 ms is 896% of the 8.3 ms timed region (budget 20%) |
| tanh_strided_read_f64_n1048576 | tenferro-cuda-eager | tanh_strided_read_f64_n1048576 untimed 82.0 ms is 981% of the 8.4 ms timed region (budget 20%) |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_sum_strided_read_contiguous_axis_f64_n1048576 untimed 13.9 ms is 41% of the 34.1 ms timed region (budget 20%) |
| reduce_sum_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_sum_strided_read_strided_axis_f64_n1048576 untimed 17.6 ms is 37% of the 47.2 ms timed region (budget 20%) |
| conj_strided_read_c64_n1048576 | tenferro-cuda-eager | conj_strided_read_c64_n1048576 untimed 87.3 ms is 1383% of the 6.3 ms timed region (budget 20%) |
| dot_general_batch_contiguous_axis_f64_s256 | tenferro-cuda-eager | dot_general_batch_contiguous_axis_f64_s256 untimed 25.7 ms is 69% of the 37.1 ms timed region (budget 20%) |
| dot_general_batch_strided_axis_f64_s256 | tenferro-cuda-eager | dot_general_batch_strided_axis_f64_s256 untimed 16.8 ms is 29% of the 57.1 ms timed region (budget 20%) |
| dot_conj_l0r0_c64_n262144 | tenferro-cuda-eager | dot_conj_l0r0_c64_n262144 untimed 12.5 ms is 24% of the 51.7 ms timed region (budget 20%) |
| sub_strided_read_f64_n1048576 | tenferro-cuda-eager | sub_strided_read_f64_n1048576 untimed 95.6 ms is 771% of the 12.4 ms timed region (budget 20%) |
| div_strided_read_f64_n1048576 | tenferro-cuda-eager | div_strided_read_f64_n1048576 untimed 96.3 ms is 737% of the 13.1 ms timed region (budget 20%) |
| rem_strided_read_f64_n1048576 | tenferro-cuda-eager | rem_strided_read_f64_n1048576 untimed 97.0 ms is 747% of the 13.0 ms timed region (budget 20%) |
| pow_strided_read_f64_n1048576 | tenferro-cuda-eager | pow_strided_read_f64_n1048576 untimed 101.9 ms is 519% of the 19.6 ms timed region (budget 20%) |
| maximum_strided_read_f64_n1048576 | tenferro-cuda-eager | maximum_strided_read_f64_n1048576 untimed 96.1 ms is 750% of the 12.8 ms timed region (budget 20%) |
| minimum_strided_read_f64_n1048576 | tenferro-cuda-eager | minimum_strided_read_f64_n1048576 untimed 96.7 ms is 758% of the 12.8 ms timed region (budget 20%) |
| abs_strided_read_f64_n1048576 | tenferro-cuda-eager | abs_strided_read_f64_n1048576 untimed 86.3 ms is 1157% of the 7.5 ms timed region (budget 20%) |
| sign_strided_read_f64_n1048576 | tenferro-cuda-eager | sign_strided_read_f64_n1048576 untimed 68.4 ms is 882% of the 7.8 ms timed region (budget 20%) |
| expm1_strided_read_f64_n1048576 | tenferro-cuda-eager | expm1_strided_read_f64_n1048576 untimed 75.9 ms is 821% of the 9.3 ms timed region (budget 20%) |
| log_strided_read_f64_n1048576 | tenferro-cuda-eager | log_strided_read_f64_n1048576 untimed 73.9 ms is 741% of the 10.0 ms timed region (budget 20%) |
| log1p_strided_read_f64_n1048576 | tenferro-cuda-eager | log1p_strided_read_f64_n1048576 untimed 87.2 ms is 875% of the 10.0 ms timed region (budget 20%) |
| erf_strided_read_f64_n1048576 | tenferro-cuda-eager | erf_strided_read_f64_n1048576 untimed 98.6 ms is 924% of the 10.7 ms timed region (budget 20%) |
| sin_strided_read_f64_n1048576 | tenferro-cuda-eager | sin_strided_read_f64_n1048576 untimed 72.5 ms is 790% of the 9.2 ms timed region (budget 20%) |
| cos_strided_read_f64_n1048576 | tenferro-cuda-eager | cos_strided_read_f64_n1048576 untimed 70.5 ms is 765% of the 9.2 ms timed region (budget 20%) |
| sqrt_strided_read_f64_n1048576 | tenferro-cuda-eager | sqrt_strided_read_f64_n1048576 untimed 72.4 ms is 885% of the 8.2 ms timed region (budget 20%) |
| rsqrt_strided_read_f64_n1048576 | tenferro-cuda-eager | rsqrt_strided_read_f64_n1048576 untimed 91.7 ms is 1134% of the 8.1 ms timed region (budget 20%) |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_prod_strided_read_contiguous_axis_f64_n1048576 untimed 8.8 ms is 26% of the 33.8 ms timed region (budget 20%) |
| reduce_prod_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_prod_strided_read_strided_axis_f64_n1048576 untimed 17.9 ms is 37% of the 49.0 ms timed region (budget 20%) |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_max_strided_read_contiguous_axis_f64_n1048576 untimed 8.0 ms is 23% of the 34.5 ms timed region (budget 20%) |
| reduce_max_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_max_strided_read_strided_axis_f64_n1048576 untimed 16.8 ms is 34% of the 49.8 ms timed region (budget 20%) |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_min_strided_read_contiguous_axis_f64_n1048576 untimed 8.2 ms is 24% of the 34.4 ms timed region (budget 20%) |
| reduce_min_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_min_strided_read_strided_axis_f64_n1048576 untimed 18.3 ms is 37% of the 49.4 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 untimed 8.2 ms is 24% of the 34.3 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_sum_squares_strided_read_strided_axis_f64_n1048576 untimed 17.6 ms is 37% of the 46.9 ms timed region (budget 20%) |
| add_into_f64_n1048576 | pytorch-cuda | add_into_f64_n1048576 untimed 511.4 ms is 8926% of the 5.7 ms timed region (budget 20%) |
| add_read_into_f64_n1048576 | pytorch-cuda | add_read_into_f64_n1048576 untimed 342.3 ms is 5964% of the 5.7 ms timed region (budget 20%) |
| sub_into_f64_n1048576 | pytorch-cuda | sub_into_f64_n1048576 untimed 306.5 ms is 5271% of the 5.8 ms timed region (budget 20%) |
| sub_read_into_f64_n1048576 | pytorch-cuda | sub_read_into_f64_n1048576 untimed 286.0 ms is 4817% of the 5.9 ms timed region (budget 20%) |
| mul_into_f64_n1048576 | pytorch-cuda | mul_into_f64_n1048576 untimed 299.7 ms is 5059% of the 5.9 ms timed region (budget 20%) |
| mul_read_into_f64_n1048576 | pytorch-cuda | mul_read_into_f64_n1048576 untimed 280.2 ms is 4618% of the 6.1 ms timed region (budget 20%) |
| div_into_f64_n1048576 | pytorch-cuda | div_into_f64_n1048576 untimed 285.2 ms is 4504% of the 6.3 ms timed region (budget 20%) |
| div_read_into_f64_n1048576 | pytorch-cuda | div_read_into_f64_n1048576 untimed 206.8 ms is 3252% of the 6.4 ms timed region (budget 20%) |
| neg_into_f64_n1048576 | pytorch-cuda | neg_into_f64_n1048576 untimed 310.1 ms is 7941% of the 3.9 ms timed region (budget 20%) |
| neg_read_into_f64_n1048576 | pytorch-cuda | neg_read_into_f64_n1048576 untimed 302.5 ms is 7783% of the 3.9 ms timed region (budget 20%) |
| conj_into_c64_n1048576 | pytorch-cuda | conj_into_c64_n1048576 untimed 255.3 ms is 4381% of the 5.8 ms timed region (budget 20%) |
| conj_read_into_c64_n1048576 | pytorch-cuda | conj_read_into_c64_n1048576 untimed 378.8 ms is 6201% of the 6.1 ms timed region (budget 20%) |
| tensordot_f64_n262144 | pytorch-cuda | tensordot_f64_n262144 untimed 85.8 ms is 133% of the 64.6 ms timed region (budget 20%) |
| vdot_read_f64_n262144 | pytorch-cuda | vdot_read_f64_n262144 untimed 15.9 ms is 37% of the 43.4 ms timed region (budget 20%) |
| norm_squared_read_f64_n262144 | pytorch-cuda | norm_squared_read_f64_n262144 untimed 10.6 ms is 24% of the 45.0 ms timed region (budget 20%) |
| axpby_read_into_accum_f64_n1048576 | pytorch-cuda | axpby_read_into_accum_f64_n1048576 untimed 335.2 ms is 4367% of the 7.7 ms timed region (budget 20%) |
| dot_general_read_into_f64_s256 | pytorch-cuda | dot_general_read_into_f64_s256 untimed 138.2 ms is 250% of the 55.3 ms timed region (budget 20%) |
| dot_general_read_into_accum_f64_s256 | pytorch-cuda | dot_general_read_into_accum_f64_s256 untimed 77.6 ms is 155% of the 50.1 ms timed region (budget 20%) |
| dot_general_read_into_accum_cached_f64_s256 | pytorch-cuda | dot_general_read_into_accum_cached_f64_s256 untimed 49.0 ms is 102% of the 48.0 ms timed region (budget 20%) |
| add_strided_read_f64_n1048576 | pytorch-cuda | add_strided_read_f64_n1048576 untimed 112.9 ms is 1876% of the 6.0 ms timed region (budget 20%) |
| mul_strided_read_f64_n1048576 | pytorch-cuda | mul_strided_read_f64_n1048576 untimed 109.7 ms is 1823% of the 6.0 ms timed region (budget 20%) |
| neg_strided_read_f64_n1048576 | pytorch-cuda | neg_strided_read_f64_n1048576 untimed 87.7 ms is 2146% of the 4.1 ms timed region (budget 20%) |
| exp_strided_read_f64_n1048576 | pytorch-cuda | exp_strided_read_f64_n1048576 untimed 111.6 ms is 2410% of the 4.6 ms timed region (budget 20%) |
| tanh_strided_read_f64_n1048576 | pytorch-cuda | tanh_strided_read_f64_n1048576 untimed 85.2 ms is 2085% of the 4.1 ms timed region (budget 20%) |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_sum_strided_read_contiguous_axis_f64_n1048576 untimed 42.5 ms is 120% of the 35.4 ms timed region (budget 20%) |
| reduce_sum_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | reduce_sum_strided_read_strided_axis_f64_n1048576 untimed 30.0 ms is 102% of the 29.6 ms timed region (budget 20%) |
| conj_strided_read_c64_n1048576 | pytorch-cuda | conj_strided_read_c64_n1048576 untimed 214.9 ms is 3634% of the 5.9 ms timed region (budget 20%) |
| dot_general_batch_contiguous_axis_f64_s256 | pytorch-cuda | dot_general_batch_contiguous_axis_f64_s256 untimed 27.0 ms is 104% of the 25.9 ms timed region (budget 20%) |
| dot_general_batch_strided_axis_f64_s256 | pytorch-cuda | dot_general_batch_strided_axis_f64_s256 untimed 24.4 ms is 50% of the 49.0 ms timed region (budget 20%) |
| dot_conj_l0r0_c64_n262144 | pytorch-cuda | dot_conj_l0r0_c64_n262144 untimed 16.1 ms is 33% of the 49.0 ms timed region (budget 20%) |
| einsum_plan_owned_f64_s256 | pytorch-cuda | einsum_plan_owned_f64_s256 untimed 15.2 ms is 30% of the 50.9 ms timed region (budget 20%) |
| einsum_plan_read_f64_s256 | pytorch-cuda | einsum_plan_read_f64_s256 untimed 16.5 ms is 28% of the 58.3 ms timed region (budget 20%) |
| einsum_plan_strided_read_f64_s256 | pytorch-cuda | einsum_plan_strided_read_f64_s256 untimed 12.3 ms is 48% of the 25.5 ms timed region (budget 20%) |
| einsum_plan_into_f64_s256 | pytorch-cuda | einsum_plan_into_f64_s256 untimed 13.2 ms is 33% of the 39.8 ms timed region (budget 20%) |
| einsum_plan_read_into_f64_s256 | pytorch-cuda | einsum_plan_read_into_f64_s256 untimed 42.3 ms is 106% of the 39.7 ms timed region (budget 20%) |
| einsum_plan_read_into_accum_f64_s256 | pytorch-cuda | einsum_plan_read_into_accum_f64_s256 untimed 47.0 ms is 98% of the 48.0 ms timed region (budget 20%) |
| einsum_plan_strided_read_into_f64_s256 | pytorch-cuda | einsum_plan_strided_read_into_f64_s256 untimed 14.9 ms is 35% of the 43.0 ms timed region (budget 20%) |
| einsum_plan_strided_read_into_accum_f64_s256 | pytorch-cuda | einsum_plan_strided_read_into_accum_f64_s256 untimed 51.0 ms is 98% of the 51.8 ms timed region (budget 20%) |
| sub_strided_read_f64_n1048576 | pytorch-cuda | sub_strided_read_f64_n1048576 untimed 108.2 ms is 1801% of the 6.0 ms timed region (budget 20%) |
| div_strided_read_f64_n1048576 | pytorch-cuda | div_strided_read_f64_n1048576 untimed 118.7 ms is 1885% of the 6.3 ms timed region (budget 20%) |
| rem_strided_read_f64_n1048576 | pytorch-cuda | rem_strided_read_f64_n1048576 untimed 127.6 ms is 2115% of the 6.0 ms timed region (budget 20%) |
| pow_strided_read_f64_n1048576 | pytorch-cuda | pow_strided_read_f64_n1048576 untimed 128.5 ms is 902% of the 14.2 ms timed region (budget 20%) |
| maximum_strided_read_f64_n1048576 | pytorch-cuda | maximum_strided_read_f64_n1048576 untimed 109.0 ms is 1817% of the 6.0 ms timed region (budget 20%) |
| minimum_strided_read_f64_n1048576 | pytorch-cuda | minimum_strided_read_f64_n1048576 untimed 78.8 ms is 1343% of the 5.9 ms timed region (budget 20%) |
| abs_strided_read_f64_n1048576 | pytorch-cuda | abs_strided_read_f64_n1048576 untimed 61.3 ms is 1383% of the 4.4 ms timed region (budget 20%) |
| sign_strided_read_f64_n1048576 | pytorch-cuda | sign_strided_read_f64_n1048576 untimed 61.5 ms is 1557% of the 4.0 ms timed region (budget 20%) |
| expm1_strided_read_f64_n1048576 | pytorch-cuda | expm1_strided_read_f64_n1048576 untimed 72.7 ms is 1498% of the 4.9 ms timed region (budget 20%) |
| log_strided_read_f64_n1048576 | pytorch-cuda | log_strided_read_f64_n1048576 untimed 76.3 ms is 1226% of the 6.2 ms timed region (budget 20%) |
| log1p_strided_read_f64_n1048576 | pytorch-cuda | log1p_strided_read_f64_n1048576 untimed 83.3 ms is 1300% of the 6.4 ms timed region (budget 20%) |
| erf_strided_read_f64_n1048576 | pytorch-cuda | erf_strided_read_f64_n1048576 untimed 86.2 ms is 1220% of the 7.1 ms timed region (budget 20%) |
| sin_strided_read_f64_n1048576 | pytorch-cuda | sin_strided_read_f64_n1048576 untimed 78.9 ms is 1435% of the 5.5 ms timed region (budget 20%) |
| cos_strided_read_f64_n1048576 | pytorch-cuda | cos_strided_read_f64_n1048576 untimed 80.5 ms is 1399% of the 5.8 ms timed region (budget 20%) |
| sqrt_strided_read_f64_n1048576 | pytorch-cuda | sqrt_strided_read_f64_n1048576 untimed 80.4 ms is 2008% of the 4.0 ms timed region (budget 20%) |
| rsqrt_strided_read_f64_n1048576 | pytorch-cuda | rsqrt_strided_read_f64_n1048576 untimed 86.5 ms is 2091% of the 4.1 ms timed region (budget 20%) |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_prod_strided_read_contiguous_axis_f64_n1048576 untimed 22.1 ms is 63% of the 34.9 ms timed region (budget 20%) |
| reduce_prod_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | reduce_prod_strided_read_strided_axis_f64_n1048576 untimed 30.1 ms is 53% of the 56.4 ms timed region (budget 20%) |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_max_strided_read_contiguous_axis_f64_n1048576 untimed 23.7 ms is 66% of the 35.9 ms timed region (budget 20%) |
| reduce_max_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | reduce_max_strided_read_strided_axis_f64_n1048576 untimed 28.8 ms is 54% of the 53.7 ms timed region (budget 20%) |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_min_strided_read_contiguous_axis_f64_n1048576 untimed 21.0 ms is 59% of the 35.7 ms timed region (budget 20%) |
| reduce_min_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | reduce_min_strided_read_strided_axis_f64_n1048576 untimed 24.5 ms is 85% of the 29.0 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 untimed 29.8 ms is 83% of the 35.8 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | reduce_sum_squares_strided_read_strided_axis_f64_n1048576 untimed 24.5 ms is 53% of the 46.6 ms timed region (budget 20%) |
| tensordot_f64_n262144 | jax-cuda | tensordot_f64_n262144 untimed 867.7 ms is 1920% of the 45.2 ms timed region (budget 20%) |
| vdot_read_f64_n262144 | jax-cuda | vdot_read_f64_n262144 untimed 221.7 ms is 513% of the 43.2 ms timed region (budget 20%) |
| norm_squared_read_f64_n262144 | jax-cuda | norm_squared_read_f64_n262144 untimed 10.9 ms is 23% of the 47.4 ms timed region (budget 20%) |
| add_strided_read_f64_n1048576 | jax-cuda | add_strided_read_f64_n1048576 untimed 692.9 ms is 2860% of the 24.2 ms timed region (budget 20%) |
| mul_strided_read_f64_n1048576 | jax-cuda | mul_strided_read_f64_n1048576 untimed 500.2 ms is 1147% of the 43.6 ms timed region (budget 20%) |
| neg_strided_read_f64_n1048576 | jax-cuda | neg_strided_read_f64_n1048576 untimed 458.0 ms is 1040% of the 44.0 ms timed region (budget 20%) |
| exp_strided_read_f64_n1048576 | jax-cuda | exp_strided_read_f64_n1048576 untimed 435.8 ms is 1209% of the 36.0 ms timed region (budget 20%) |
| tanh_strided_read_f64_n1048576 | jax-cuda | tanh_strided_read_f64_n1048576 untimed 424.9 ms is 1143% of the 37.2 ms timed region (budget 20%) |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | reduce_sum_strided_read_contiguous_axis_f64_n1048576 untimed 174.9 ms is 406% of the 43.0 ms timed region (budget 20%) |
| reduce_sum_strided_read_strided_axis_f64_n1048576 | jax-cuda | reduce_sum_strided_read_strided_axis_f64_n1048576 untimed 169.0 ms is 416% of the 40.6 ms timed region (budget 20%) |
| conj_strided_read_c64_n1048576 | jax-cuda | conj_strided_read_c64_n1048576 untimed 787.6 ms is 4385% of the 18.0 ms timed region (budget 20%) |
| dot_general_batch_contiguous_axis_f64_s256 | jax-cuda | dot_general_batch_contiguous_axis_f64_s256 untimed 887.2 ms is 3289% of the 27.0 ms timed region (budget 20%) |
| dot_general_batch_strided_axis_f64_s256 | jax-cuda | dot_general_batch_strided_axis_f64_s256 untimed 778.6 ms is 2821% of the 27.6 ms timed region (budget 20%) |
| dot_conj_l0r0_c64_n262144 | jax-cuda | dot_conj_l0r0_c64_n262144 untimed 112.4 ms is 313% of the 36.0 ms timed region (budget 20%) |
| einsum_plan_owned_f64_s256 | jax-cuda | einsum_plan_owned_f64_s256 untimed 726.8 ms is 1441% of the 50.4 ms timed region (budget 20%) |
| einsum_plan_read_f64_s256 | jax-cuda | einsum_plan_read_f64_s256 untimed 17.8 ms is 36% of the 48.8 ms timed region (budget 20%) |
| einsum_plan_strided_read_f64_s256 | jax-cuda | einsum_plan_strided_read_f64_s256 untimed 242.6 ms is 763% of the 31.8 ms timed region (budget 20%) |
| sub_strided_read_f64_n1048576 | jax-cuda | sub_strided_read_f64_n1048576 untimed 217.5 ms is 536% of the 40.6 ms timed region (budget 20%) |
| div_strided_read_f64_n1048576 | jax-cuda | div_strided_read_f64_n1048576 untimed 208.8 ms is 660% of the 31.7 ms timed region (budget 20%) |
| rem_strided_read_f64_n1048576 | jax-cuda | rem_strided_read_f64_n1048576 untimed 256.5 ms is 763% of the 33.6 ms timed region (budget 20%) |
| pow_strided_read_f64_n1048576 | jax-cuda | pow_strided_read_f64_n1048576 untimed 224.4 ms is 563% of the 39.8 ms timed region (budget 20%) |
| maximum_strided_read_f64_n1048576 | jax-cuda | maximum_strided_read_f64_n1048576 untimed 212.9 ms is 558% of the 38.1 ms timed region (budget 20%) |
| minimum_strided_read_f64_n1048576 | jax-cuda | minimum_strided_read_f64_n1048576 untimed 224.1 ms is 509% of the 44.0 ms timed region (budget 20%) |
| abs_strided_read_f64_n1048576 | jax-cuda | abs_strided_read_f64_n1048576 untimed 208.0 ms is 591% of the 35.2 ms timed region (budget 20%) |
| sign_strided_read_f64_n1048576 | jax-cuda | sign_strided_read_f64_n1048576 untimed 206.6 ms is 664% of the 31.1 ms timed region (budget 20%) |
| expm1_strided_read_f64_n1048576 | jax-cuda | expm1_strided_read_f64_n1048576 untimed 210.3 ms is 652% of the 32.2 ms timed region (budget 20%) |
| log_strided_read_f64_n1048576 | jax-cuda | log_strided_read_f64_n1048576 untimed 212.2 ms is 586% of the 36.2 ms timed region (budget 20%) |
| log1p_strided_read_f64_n1048576 | jax-cuda | log1p_strided_read_f64_n1048576 untimed 230.9 ms is 742% of the 31.1 ms timed region (budget 20%) |
| erf_strided_read_f64_n1048576 | jax-cuda | erf_strided_read_f64_n1048576 untimed 210.7 ms is 477% of the 44.2 ms timed region (budget 20%) |
| sin_strided_read_f64_n1048576 | jax-cuda | sin_strided_read_f64_n1048576 untimed 248.6 ms is 752% of the 33.1 ms timed region (budget 20%) |
| cos_strided_read_f64_n1048576 | jax-cuda | cos_strided_read_f64_n1048576 untimed 257.1 ms is 763% of the 33.7 ms timed region (budget 20%) |
| sqrt_strided_read_f64_n1048576 | jax-cuda | sqrt_strided_read_f64_n1048576 untimed 219.1 ms is 672% of the 32.6 ms timed region (budget 20%) |
| rsqrt_strided_read_f64_n1048576 | jax-cuda | rsqrt_strided_read_f64_n1048576 untimed 211.4 ms is 471% of the 44.9 ms timed region (budget 20%) |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | reduce_prod_strided_read_contiguous_axis_f64_n1048576 untimed 173.0 ms is 523% of the 33.1 ms timed region (budget 20%) |
| reduce_prod_strided_read_strided_axis_f64_n1048576 | jax-cuda | reduce_prod_strided_read_strided_axis_f64_n1048576 untimed 174.6 ms is 558% of the 31.3 ms timed region (budget 20%) |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | reduce_max_strided_read_contiguous_axis_f64_n1048576 untimed 231.4 ms is 664% of the 34.9 ms timed region (budget 20%) |
| reduce_max_strided_read_strided_axis_f64_n1048576 | jax-cuda | reduce_max_strided_read_strided_axis_f64_n1048576 untimed 313.5 ms is 936% of the 33.5 ms timed region (budget 20%) |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | reduce_min_strided_read_contiguous_axis_f64_n1048576 untimed 96.7 ms is 289% of the 33.5 ms timed region (budget 20%) |
| reduce_min_strided_read_strided_axis_f64_n1048576 | jax-cuda | reduce_min_strided_read_strided_axis_f64_n1048576 untimed 169.4 ms is 547% of the 31.0 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 untimed 201.3 ms is 364% of the 55.3 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 | jax-cuda | reduce_sum_squares_strided_read_strided_axis_f64_n1048576 untimed 73.6 ms is 127% of the 57.9 ms timed region (budget 20%) |
