# gpu/reuse_contraction: CUDA public API benchmark

Measured cells: **213**. Unsupported cells: **35**, including **0** numerically verified but timing-excluded cells. Unsupported cells do not count as measured coverage.

Logical traffic: this run measured a plain device copy of 67108864 bytes at **1409.8 GB/s** on this device. Every record carries the logical bytes the case must move per operation and the ratio of the case's implied rate to that copy rate, in the sampling table below. Logical bytes are the declared array sizes, not device DRAM traffic: a case whose operands stay in cache moves less DRAM than its arrays suggest, so a ratio above 1 is recorded, not rejected.

Raw run: `data/results/nvidia-gpu/gpu/reuse_contraction/20261217_134958/`.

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
| add_into_f64_n1048576 | — | 13.258 (0.402) | — | 12.135 (0.151) | unsupported |
| add_read_into_f64_n1048576 | — | 13.069 (0.135) | — | 11.847 (0.209) | unsupported |
| sub_into_f64_n1048576 | — | 13.122 (0.194) | — | 11.706 (0.141) | unsupported |
| sub_read_into_f64_n1048576 | — | 13.038 (0.272) | — | 11.781 (0.233) | unsupported |
| mul_into_f64_n1048576 | — | 13.059 (0.225) | — | 11.849 (0.195) | unsupported |
| mul_read_into_f64_n1048576 | — | 12.992 (0.200) | — | 12.133 (0.209) | unsupported |
| div_into_f64_n1048576 | — | 13.072 (0.272) | — | 13.235 (0.136) | unsupported |
| div_read_into_f64_n1048576 | — | 12.963 (0.162) | — | 13.223 (0.151) | unsupported |
| neg_into_f64_n1048576 | — | 8.645 (0.025) | — | 7.622 (0.066) | unsupported |
| neg_read_into_f64_n1048576 | — | 8.622 (0.049) | — | 7.667 (0.079) | unsupported |
| conj_into_c64_n1048576 | — | 25.075 (0.170) | — | 25.131 (0.251) | unsupported |
| conj_read_into_c64_n1048576 | — | 25.035 (0.223) | — | 25.258 (0.346) | unsupported |
| tensordot_f64_n262144 † | — | 28.072 (0.203) | 0 | 25.368 (0.892) | 125.445 (1.636) |
| vdot_read_f64_n262144 † | — | 11.343 (0.012) | 0 | 9.923 (0.105) | 47.277 (0.484) |
| norm_squared_read_f64_n262144 † | — | 10.798 (0.068) | 2 | 9.457 (0.010) | 46.996 (0.418) |
| axpby_read_into_accum_f64_n1048576 † | — | 127.452 (0.541) | — | 16.491 (0.180) | unsupported |
| dot_general_read_into_f64_s256 † | — | 7.482 (0.007) | — | 8.215 (0.919) | unsupported |
| dot_general_read_into_accum_f64_s256 | — | 8.787 (0.010) | — | 8.774 (0.024) | unsupported |
| dot_general_read_into_accum_cached_f64_s256 | — | 8.785 (0.014) | — | 8.778 (0.018) | unsupported |
| add_strided_read_f64_n1048576 | — | 25.820 (0.095) | — | 12.074 (0.125) | 50.460 (0.296) |
| mul_strided_read_f64_n1048576 | — | 26.068 (0.058) | — | 11.975 (0.238) | 40.079 (0.380) |
| neg_strided_read_f64_n1048576 | — | 15.037 (0.035) | — | 7.730 (0.033) | 40.118 (0.763) |
| exp_strided_read_f64_n1048576 | — | 16.730 (0.035) | — | 8.061 (0.061) | 34.363 (2.544) |
| tanh_strided_read_f64_n1048576 | — | 16.993 (0.070) | — | 8.075 (0.041) | 34.510 (2.331) |
| reduce_sum_strided_read_f64_n1048576 † | — | 35.930 (0.068) (superseded) | — | 13.548 (0.014) (superseded) | 33.544 (0.578) (superseded) |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 36.027 (0.036) | — | 8.877 (0.011) | 38.538 (0.298) |
| reduce_sum_strided_read_strided_axis_f64_n1048576 † | strided_axis | 24.540 (0.011) | — | 13.325 (0.015) | 36.874 (0.360) |
| conj_strided_read_c64_n1048576 | — | 27.354 (0.270) | — | 25.345 (0.349) | 35.361 (1.807) |
| dot_general_batch_f64_s256 † | — | 11.984 (0.018) (superseded) | — | 16.598 (0.025) (superseded) | 51.607 (2.008) (superseded) |
| dot_general_batch_contiguous_axis_f64_s256 † | contiguous_axis | 11.780 (0.019) | 0 | 11.904 (0.012) | 64.580 (0.202) |
| dot_general_batch_strided_axis_f64_s256 † | strided_axis | 29.081 (0.015) | 0 | 16.972 (0.101) | 65.269 (0.629) |
| dot_conj_l0r0_c64_n262144 † | — | 27.907 (0.010) | 0 | 12.995 (0.012) | 40.249 (0.291) |
| einsum_plan_owned_f64_s256 † | — | 10.349 (0.213) | — | 8.625 (0.051) | 34.373 (0.286) |
| einsum_plan_read_f64_s256 † | — | 10.610 (0.588) | — | 8.589 (0.081) | 35.065 (0.320) |
| einsum_plan_strided_read_f64_s256 † | — | 25.553 (0.515) | — | 8.753 (0.088) | 35.005 (0.485) |
| einsum_plan_into_f64_s256 † | — | 7.076 (0.982) | — | 7.945 (0.005) | unsupported |
| einsum_plan_read_into_f64_s256 † | — | 7.071 (0.331) | — | 7.940 (0.007) | unsupported |
| einsum_plan_read_into_accum_f64_s256 † | — | 7.285 (0.009) | — | 9.070 (0.011) | unsupported |
| einsum_plan_strided_read_into_f64_s256 † | — | 20.904 (0.230) | — | 7.779 (0.005) | unsupported |
| einsum_plan_strided_read_into_accum_f64_s256 † | — | 22.326 (0.265) | — | 8.953 (0.024) | unsupported |
| sub_strided_read_f64_n1048576 | — | 25.965 (0.074) | — | 12.113 (0.146) | 40.359 (0.670) |
| div_strided_read_f64_n1048576 | — | 27.419 (0.090) | — | 13.262 (0.171) | 34.697 (0.696) |
| rem_strided_read_f64_n1048576 | — | 27.204 (0.089) | — | 12.460 (0.192) | 34.353 (0.424) |
| pow_strided_read_f64_n1048576 | — | 41.059 (0.072) | — | 29.223 (0.069) | 43.242 (0.847) |
| maximum_strided_read_f64_n1048576 | — | 26.824 (0.064) | — | 12.013 (0.252) | 40.543 (0.432) |
| minimum_strided_read_f64_n1048576 | — | 26.753 (0.046) | — | 12.113 (0.184) | 40.369 (0.382) |
| abs_strided_read_f64_n1048576 | — | 14.902 (0.050) | — | 7.800 (0.088) | 33.715 (2.010) |
| sign_strided_read_f64_n1048576 | — | 15.740 (0.023) | — | 7.626 (0.030) | 34.281 (0.392) |
| expm1_strided_read_f64_n1048576 | — | 18.491 (0.031) | — | 9.716 (0.067) | 34.506 (0.333) |
| log_strided_read_f64_n1048576 | — | 19.947 (0.028) | — | 12.344 (0.041) | 33.902 (4.313) |
| log1p_strided_read_f64_n1048576 | — | 20.068 (0.018) | — | 12.895 (0.069) | 33.338 (0.453) |
| erf_strided_read_f64_n1048576 | — | 21.375 (0.044) | — | 14.269 (0.061) | 52.894 (0.352) |
| sin_strided_read_f64_n1048576 | — | 18.574 (0.026) | — | 10.933 (0.040) | 34.697 (4.964) |
| cos_strided_read_f64_n1048576 | — | 18.808 (0.036) | — | 10.992 (0.067) | 34.419 (0.743) |
| sqrt_strided_read_f64_n1048576 | — | 16.545 (0.035) | — | 7.802 (0.068) | 33.661 (0.561) |
| rsqrt_strided_read_f64_n1048576 | — | 16.202 (0.016) | — | 7.688 (0.076) | 51.937 (1.612) |
| reduce_prod_strided_read_f64_n1048576 † | — | 35.347 (0.062) (superseded) | — | 13.571 (0.023) (superseded) | 45.870 (1.041) (superseded) |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 35.577 (0.056) | — | 9.038 (0.007) | 38.179 (0.294) |
| reduce_prod_strided_read_strided_axis_f64_n1048576 † | strided_axis | 25.363 (0.030) | — | 13.227 (0.018) | 36.879 (0.374) |
| reduce_max_strided_read_f64_n1048576 † | — | 35.961 (0.085) (superseded) | — | 13.619 (0.011) (superseded) | 68.921 (1.266) (superseded) |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 36.213 (0.056) | — | 9.286 (0.008) | 38.535 (0.330) |
| reduce_max_strided_read_strided_axis_f64_n1048576 † | strided_axis | 25.292 (0.022) | — | 13.386 (0.019) | 37.002 (0.346) |
| reduce_min_strided_read_f64_n1048576 † | — | 35.874 (0.075) (superseded) | — | 13.644 (0.011) (superseded) | 65.378 (0.687) (superseded) |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 36.118 (0.053) | — | 9.278 (0.008) | 38.253 (0.358) |
| reduce_min_strided_read_strided_axis_f64_n1048576 † | strided_axis | 25.140 (0.017) | — | 13.391 (0.011) | 37.039 (0.144) |
| reduce_sum_squares_strided_read_f64_n1048576 † | — | 35.788 (0.073) (superseded) | — | 21.325 (0.029) (superseded) | 1391.263 (398.769) (superseded) |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 35.858 (0.042) | — | 17.769 (0.015) | 658.072 (3.814) |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 † | strided_axis | 24.072 (0.025) | — | 21.048 (0.031) | 664.557 (133.668) |

## API-inclusive eager results

These values include eager dispatch through the `EagerTensor` API and any AD bookkeeping or output wrapping performed by the call.

| Case | Layout class | tenferro-cuda-eager | tenferro-cuda-eager launches/op |
| --- | --- | ---: | ---: |
| add_into_f64_n1048576 | — | 13.126 (0.282) | — |
| add_read_into_f64_n1048576 | — | 13.159 (0.136) | — |
| sub_into_f64_n1048576 | — | 13.045 (0.255) | — |
| sub_read_into_f64_n1048576 | — | 13.003 (0.221) | — |
| mul_into_f64_n1048576 | — | 13.195 (0.223) | — |
| mul_read_into_f64_n1048576 | — | 13.095 (0.281) | — |
| div_into_f64_n1048576 | — | 13.102 (0.262) | — |
| div_read_into_f64_n1048576 | — | 13.173 (0.194) | — |
| neg_into_f64_n1048576 | — | 8.657 (0.038) | — |
| neg_read_into_f64_n1048576 | — | 8.711 (0.070) | — |
| conj_into_c64_n1048576 | — | 25.130 (0.223) | — |
| conj_read_into_c64_n1048576 | — | 25.075 (0.127) | — |
| tensordot_f64_n262144 † | — | 28.227 (0.192) | 0 |
| vdot_read_f64_n262144 † | — | unsupported | — |
| norm_squared_read_f64_n262144 † | — | unsupported | — |
| axpby_read_into_accum_f64_n1048576 † | — | unsupported | — |
| dot_general_read_into_f64_s256 † | — | unsupported | — |
| dot_general_read_into_accum_f64_s256 | — | unsupported | — |
| dot_general_read_into_accum_cached_f64_s256 | — | unsupported | — |
| add_strided_read_f64_n1048576 | — | 26.208 (0.124) | — |
| mul_strided_read_f64_n1048576 | — | 26.227 (0.096) | — |
| neg_strided_read_f64_n1048576 | — | 15.178 (0.031) | — |
| exp_strided_read_f64_n1048576 | — | 16.877 (0.020) | — |
| tanh_strided_read_f64_n1048576 | — | 17.137 (0.037) | — |
| reduce_sum_strided_read_f64_n1048576 † | — | 35.285 (0.041) (superseded) | — |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 35.700 (0.044) | — |
| reduce_sum_strided_read_strided_axis_f64_n1048576 † | strided_axis | 24.264 (0.029) | — |
| conj_strided_read_c64_n1048576 | — | 27.365 (0.152) | — |
| dot_general_batch_f64_s256 † | — | 12.035 (0.026) (superseded) | — |
| dot_general_batch_contiguous_axis_f64_s256 † | contiguous_axis | 12.254 (0.306) | 0 |
| dot_general_batch_strided_axis_f64_s256 † | strided_axis | 29.274 (0.030) | 0 |
| dot_conj_l0r0_c64_n262144 † | — | 28.218 (0.017) | 0 |
| einsum_plan_owned_f64_s256 † | — | unsupported | — |
| einsum_plan_read_f64_s256 † | — | unsupported | — |
| einsum_plan_strided_read_f64_s256 † | — | unsupported | — |
| einsum_plan_into_f64_s256 † | — | unsupported | — |
| einsum_plan_read_into_f64_s256 † | — | unsupported | — |
| einsum_plan_read_into_accum_f64_s256 † | — | unsupported | — |
| einsum_plan_strided_read_into_f64_s256 † | — | unsupported | — |
| einsum_plan_strided_read_into_accum_f64_s256 † | — | unsupported | — |
| sub_strided_read_f64_n1048576 | — | 26.099 (0.122) | — |
| div_strided_read_f64_n1048576 | — | 27.613 (0.056) | — |
| rem_strided_read_f64_n1048576 | — | 27.347 (0.100) | — |
| pow_strided_read_f64_n1048576 | — | 41.159 (0.058) | — |
| maximum_strided_read_f64_n1048576 | — | 26.881 (0.120) | — |
| minimum_strided_read_f64_n1048576 | — | 26.882 (0.077) | — |
| abs_strided_read_f64_n1048576 | — | 15.050 (0.027) | — |
| sign_strided_read_f64_n1048576 | — | 15.842 (0.037) | — |
| expm1_strided_read_f64_n1048576 | — | 18.704 (0.037) | — |
| log_strided_read_f64_n1048576 | — | 20.162 (0.043) | — |
| log1p_strided_read_f64_n1048576 | — | 20.272 (0.048) | — |
| erf_strided_read_f64_n1048576 | — | 21.539 (0.020) | — |
| sin_strided_read_f64_n1048576 | — | 18.717 (0.029) | — |
| cos_strided_read_f64_n1048576 | — | 18.960 (0.041) | — |
| sqrt_strided_read_f64_n1048576 | — | 16.719 (0.019) | — |
| rsqrt_strided_read_f64_n1048576 | — | 16.358 (0.033) | — |
| reduce_prod_strided_read_f64_n1048576 † | — | 34.941 (0.040) (superseded) | — |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 35.385 (0.064) | — |
| reduce_prod_strided_read_strided_axis_f64_n1048576 † | strided_axis | 25.246 (0.026) | — |
| reduce_max_strided_read_f64_n1048576 † | — | 35.778 (0.091) (superseded) | — |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 36.105 (0.034) | — |
| reduce_max_strided_read_strided_axis_f64_n1048576 † | strided_axis | 25.586 (0.027) | — |
| reduce_min_strided_read_f64_n1048576 † | — | 35.170 (0.043) (superseded) | — |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 35.916 (0.047) | — |
| reduce_min_strided_read_strided_axis_f64_n1048576 † | strided_axis | 25.390 (0.027) | — |
| reduce_sum_squares_strided_read_f64_n1048576 † | — | 35.107 (0.038) (superseded) | — |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 35.762 (0.046) | — |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 † | strided_axis | 24.208 (0.028) | — |

## Sampling

| Case | Backend | Ops/sample | Samples | Median batch ms | Bytes/op | Copy ratio | Verification error/tolerance |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| abs_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.079 | 16777216 | 0.353 | 0 |
| abs_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.250 | 16777216 | 1.526 | 0 |
| abs_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.477 | 16777216 | 0.799 | 0 |
| abs_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.482 | 16777216 | 0.791 | 0 |
| add_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| add_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.388 | 25165824 | 1.471 | 0 |
| add_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.424 | 25165824 | 1.346 | 0 |
| add_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.420 | 25165824 | 1.360 | 0 |
| add_read_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| add_read_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.379 | 25165824 | 1.507 | 0 |
| add_read_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.418 | 25165824 | 1.366 | 0 |
| add_read_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.421 | 25165824 | 1.357 | 0 |
| add_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.615 | 25165824 | 0.354 | 0 |
| add_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.386 | 25165824 | 1.478 | 0 |
| add_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.826 | 25165824 | 0.691 | 0 |
| add_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.839 | 25165824 | 0.681 | 0 |
| axpby_read_into_accum_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No verified single-call scaled Ref update for alpha=0.5/beta=1; public Ref.addupdate has no alpha parameter. |
| axpby_read_into_accum_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.528 | 25165824 | 1.082 | 0 |
| axpby_read_into_accum_f64_n1048576 | tenferro-cuda-direct | 16 | 15 | 2.039 | 25165824 | 0.140 | 0 |
| axpby_read_into_accum_f64_n1048576 | tenferro-cuda-eager | — | — | — | 25165824 | unavailable | No matching public caller-owned accumulating output API; donation is not output reuse. |
| conj_into_c64_n1048576 | jax-cuda | — | — | — | 33554432 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| conj_into_c64_n1048576 | pytorch-cuda | 16 | 15 | 0.402 | 33554432 | 0.947 | 0 |
| conj_into_c64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.401 | 33554432 | 0.949 | 0 |
| conj_into_c64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.402 | 33554432 | 0.947 | 0 |
| conj_read_into_c64_n1048576 | jax-cuda | — | — | — | 33554432 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| conj_read_into_c64_n1048576 | pytorch-cuda | 16 | 15 | 0.404 | 33554432 | 0.942 | 0 |
| conj_read_into_c64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.401 | 33554432 | 0.951 | 0 |
| conj_read_into_c64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.401 | 33554432 | 0.949 | 0 |
| conj_strided_read_c64_n1048576 | jax-cuda | 16 | 15 | 0.566 | 33554432 | 0.673 | 0 |
| conj_strided_read_c64_n1048576 | pytorch-cuda | 16 | 15 | 0.406 | 33554432 | 0.939 | 0 |
| conj_strided_read_c64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.438 | 33554432 | 0.870 | 0 |
| conj_strided_read_c64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.438 | 33554432 | 0.870 | 0 |
| cos_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.101 | 16777216 | 0.346 | 5.905e-08 |
| cos_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.352 | 16777216 | 1.083 | 5.905e-08 |
| cos_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.602 | 16777216 | 0.633 | 5.905e-08 |
| cos_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.607 | 16777216 | 0.628 | 5.905e-08 |
| div_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| div_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.424 | 25165824 | 1.349 | 0 |
| div_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.418 | 25165824 | 1.366 | 0 |
| div_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.419 | 25165824 | 1.362 | 0 |
| div_read_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| div_read_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.423 | 25165824 | 1.350 | 0 |
| div_read_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.415 | 25165824 | 1.377 | 0 |
| div_read_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.422 | 25165824 | 1.355 | 0 |
| div_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.110 | 25165824 | 0.514 | 0 |
| div_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.424 | 25165824 | 1.346 | 0 |
| div_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.877 | 25165824 | 0.651 | 0 |
| div_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.884 | 25165824 | 0.646 | 0 |
| dot_conj_l0r0_c64_n262144 | jax-cuda | 64 | 15 | 2.576 | 8388624 | 0.148 | 1.221e-05 |
| dot_conj_l0r0_c64_n262144 | pytorch-cuda | 256 | 15 | 3.327 | 8388624 | 0.458 | 1.366e-05 |
| dot_conj_l0r0_c64_n262144 | tenferro-cuda-direct | 128 | 15 | 3.572 | 8388624 | 0.213 | 1.212e-05 |
| dot_conj_l0r0_c64_n262144 | tenferro-cuda-eager | 128 | 15 | 3.612 | 8388624 | 0.211 | 1.212e-05 |
| dot_general_batch_f64_s256 † | — | 11.984 (0.018) (superseded) | — | 16.598 (0.025) (superseded) | 51.607 (2.008) (superseded) |
| dot_general_batch_contiguous_axis_f64_s256 | jax-cuda | 32 | 15 | 2.067 | 3210240 | 0.035 | 7.958e-07 |
| dot_general_batch_f64_s256 † | — | 11.984 (0.018) (superseded) | — | 16.598 (0.025) (superseded) | 51.607 (2.008) (superseded) |
| dot_general_batch_contiguous_axis_f64_s256 | pytorch-cuda | 166 | 15 | 1.976 | 3210240 | 0.191 | 7.958e-07 |
| dot_general_batch_f64_s256 † | — | 11.984 (0.018) (superseded) | — | 16.598 (0.025) (superseded) | 51.607 (2.008) (superseded) |
| dot_general_batch_contiguous_axis_f64_s256 | tenferro-cuda-direct | 166 | 15 | 1.955 | 3210240 | 0.193 | 7.958e-07 |
| dot_general_batch_f64_s256 † | — | 11.984 (0.018) (superseded) | — | 16.598 (0.025) (superseded) | 51.607 (2.008) (superseded) |
| dot_general_batch_contiguous_axis_f64_s256 | tenferro-cuda-eager | 166 | 15 | 2.034 | 3210240 | 0.186 | 7.958e-07 |
| dot_general_batch_strided_axis_f64_s256 | jax-cuda | 32 | 15 | 2.089 | 3210240 | 0.035 | 7.463e-07 |
| dot_general_batch_strided_axis_f64_s256 | pytorch-cuda | 128 | 15 | 2.172 | 3210240 | 0.134 | 7.463e-07 |
| dot_general_batch_strided_axis_f64_s256 | tenferro-cuda-direct | 128 | 15 | 3.722 | 3210240 | 0.078 | 7.463e-07 |
| dot_general_batch_strided_axis_f64_s256 | tenferro-cuda-eager | 128 | 15 | 3.747 | 3210240 | 0.078 | 7.463e-07 |
| dot_general_read_into_accum_cached_f64_s256 | jax-cuda | — | — | — | 2097152 | unavailable | No matching public caller-owned output API; allocation-returning dot and donation are different contracts. |
| dot_general_read_into_accum_cached_f64_s256 | pytorch-cuda | 256 | 15 | 2.247 | 2097152 | 0.169 | 0 |
| dot_general_read_into_accum_cached_f64_s256 | tenferro-cuda-direct | 256 | 15 | 2.249 | 2097152 | 0.169 | 0 |
| dot_general_read_into_accum_cached_f64_s256 | tenferro-cuda-eager | — | — | — | 2097152 | unavailable | No matching public caller-owned output API; allocation-returning dot and donation are different contracts. |
| dot_general_read_into_accum_f64_s256 | jax-cuda | — | — | — | 2097152 | unavailable | No matching public caller-owned output API; allocation-returning dot and donation are different contracts. |
| dot_general_read_into_accum_f64_s256 | pytorch-cuda | 256 | 15 | 2.246 | 2097152 | 0.170 | 0 |
| dot_general_read_into_accum_f64_s256 | tenferro-cuda-direct | 256 | 15 | 2.250 | 2097152 | 0.169 | 0 |
| dot_general_read_into_accum_f64_s256 | tenferro-cuda-eager | — | — | — | 2097152 | unavailable | No matching public caller-owned output API; allocation-returning dot and donation are different contracts. |
| dot_general_read_into_f64_s256 | jax-cuda | — | — | — | 2097152 | unavailable | No matching public caller-owned output API; allocation-returning dot and donation are different contracts. |
| dot_general_read_into_f64_s256 | pytorch-cuda | 256 | 15 | 2.103 | 2097152 | 0.181 | 0 |
| dot_general_read_into_f64_s256 | tenferro-cuda-direct | 512 | 15 | 3.831 | 2097152 | 0.199 | 0 |
| dot_general_read_into_f64_s256 | tenferro-cuda-eager | — | — | — | 2097152 | unavailable | No matching public caller-owned output API; allocation-returning dot and donation are different contracts. |
| einsum_plan_into_f64_s256 | jax-cuda | — | — | — | 1070080 | unavailable | No matching single public matrix multiplication with caller-owned output; Ref.set(matmul(...)) and donation change the operation. |
| einsum_plan_into_f64_s256 | pytorch-cuda | 256 | 15 | 2.034 | 1070080 | 0.096 | 0 |
| einsum_plan_into_f64_s256 | tenferro-cuda-direct | 498 | 15 | 3.524 | 1070080 | 0.107 | 0 |
| einsum_plan_into_f64_s256 | tenferro-cuda-eager | — | — | — | 1070080 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_owned_f64_s256 | jax-cuda | 64 | 15 | 2.200 | 1070080 | 0.022 | 0 |
| einsum_plan_owned_f64_s256 | pytorch-cuda | 256 | 15 | 2.208 | 1070080 | 0.088 | 0 |
| einsum_plan_owned_f64_s256 | tenferro-cuda-direct | 256 | 15 | 2.649 | 1070080 | 0.073 | 0 |
| einsum_plan_owned_f64_s256 | tenferro-cuda-eager | — | — | — | 1070080 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_read_f64_s256 | jax-cuda | 64 | 15 | 2.244 | 1070080 | 0.022 | 0 |
| einsum_plan_read_f64_s256 | pytorch-cuda | 256 | 15 | 2.199 | 1070080 | 0.088 | 0 |
| einsum_plan_read_f64_s256 | tenferro-cuda-direct | 256 | 15 | 2.716 | 1070080 | 0.072 | 0 |
| einsum_plan_read_f64_s256 | tenferro-cuda-eager | — | — | — | 1070080 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_read_into_accum_f64_s256 | jax-cuda | — | — | — | 1608704 | unavailable | No matching single public matrix multiplication with caller-owned output; Ref.set(matmul(...)) and donation change the operation. |
| einsum_plan_read_into_accum_f64_s256 | pytorch-cuda | 256 | 15 | 2.322 | 1608704 | 0.126 | 0 |
| einsum_plan_read_into_accum_f64_s256 | tenferro-cuda-direct | 498 | 15 | 3.628 | 1608704 | 0.157 | 0 |
| einsum_plan_read_into_accum_f64_s256 | tenferro-cuda-eager | — | — | — | 1608704 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_read_into_f64_s256 | jax-cuda | — | — | — | 1070080 | unavailable | No matching single public matrix multiplication with caller-owned output; Ref.set(matmul(...)) and donation change the operation. |
| einsum_plan_read_into_f64_s256 | pytorch-cuda | 256 | 15 | 2.033 | 1070080 | 0.096 | 0 |
| einsum_plan_read_into_f64_s256 | tenferro-cuda-direct | 498 | 15 | 3.521 | 1070080 | 0.107 | 0 |
| einsum_plan_read_into_f64_s256 | tenferro-cuda-eager | — | — | — | 1070080 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_strided_read_f64_s256 | jax-cuda | 64 | 15 | 2.240 | 1070080 | 0.022 | 0 |
| einsum_plan_strided_read_f64_s256 | pytorch-cuda | 256 | 15 | 2.241 | 1070080 | 0.087 | 0 |
| einsum_plan_strided_read_f64_s256 | tenferro-cuda-direct | 128 | 15 | 3.271 | 1070080 | 0.030 | 0 |
| einsum_plan_strided_read_f64_s256 | tenferro-cuda-eager | — | — | — | 1070080 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_strided_read_into_accum_f64_s256 | jax-cuda | — | — | — | 1608704 | unavailable | No matching single public matrix multiplication with caller-owned output; Ref.set(matmul(...)) and donation change the operation. |
| einsum_plan_strided_read_into_accum_f64_s256 | pytorch-cuda | 256 | 15 | 2.292 | 1608704 | 0.127 | 0 |
| einsum_plan_strided_read_into_accum_f64_s256 | tenferro-cuda-direct | 128 | 15 | 2.858 | 1608704 | 0.051 | 0 |
| einsum_plan_strided_read_into_accum_f64_s256 | tenferro-cuda-eager | — | — | — | 1608704 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_strided_read_into_f64_s256 | jax-cuda | — | — | — | 1070080 | unavailable | No matching single public matrix multiplication with caller-owned output; Ref.set(matmul(...)) and donation change the operation. |
| einsum_plan_strided_read_into_f64_s256 | pytorch-cuda | 498 | 15 | 3.874 | 1070080 | 0.098 | 0 |
| einsum_plan_strided_read_into_f64_s256 | tenferro-cuda-direct | 128 | 15 | 2.676 | 1070080 | 0.036 | 0 |
| einsum_plan_strided_read_into_f64_s256 | tenferro-cuda-eager | — | — | — | 1070080 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| erf_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.693 | 16777216 | 0.225 | 8.536e-08 |
| erf_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.457 | 16777216 | 0.834 | 8.536e-08 |
| erf_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.684 | 16777216 | 0.557 | 8.536e-08 |
| erf_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.689 | 16777216 | 0.553 | 8.536e-08 |
| exp_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.100 | 16777216 | 0.346 | 1.095e-07 |
| exp_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.258 | 16777216 | 1.476 | 1.095e-07 |
| exp_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.535 | 16777216 | 0.711 | 1.095e-07 |
| exp_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.540 | 16777216 | 0.705 | 1.095e-07 |
| expm1_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.104 | 16777216 | 0.345 | 7.39e-08 |
| expm1_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.311 | 16777216 | 1.225 | 7.39e-08 |
| expm1_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.592 | 16777216 | 0.644 | 7.39e-08 |
| expm1_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.599 | 16777216 | 0.636 | 7.39e-08 |
| log1p_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.067 | 16777216 | 0.357 | 1.11e-07 |
| log1p_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.413 | 16777216 | 0.923 | 1.11e-07 |
| log1p_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.642 | 16777216 | 0.593 | 1.11e-07 |
| log1p_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.649 | 16777216 | 0.587 | 1.11e-07 |
| log_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.085 | 16777216 | 0.351 | 4.308e-08 |
| log_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.395 | 16777216 | 0.964 | 4.308e-08 |
| log_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.638 | 16777216 | 0.597 | 4.308e-08 |
| log_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.645 | 16777216 | 0.590 | 4.308e-08 |
| maximum_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.297 | 25165824 | 0.440 | 0 |
| maximum_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.384 | 25165824 | 1.486 | 0 |
| maximum_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.858 | 25165824 | 0.665 | 0 |
| maximum_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.860 | 25165824 | 0.664 | 0 |
| minimum_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.292 | 25165824 | 0.442 | 0 |
| minimum_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.388 | 25165824 | 1.474 | 0 |
| minimum_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.856 | 25165824 | 0.667 | 0 |
| minimum_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.860 | 25165824 | 0.664 | 0 |
| mul_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| mul_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.379 | 25165824 | 1.506 | 0 |
| mul_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.418 | 25165824 | 1.367 | 0 |
| mul_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.422 | 25165824 | 1.353 | 0 |
| mul_read_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| mul_read_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.388 | 25165824 | 1.471 | 0 |
| mul_read_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.416 | 25165824 | 1.374 | 0 |
| mul_read_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.419 | 25165824 | 1.363 | 0 |
| mul_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.283 | 25165824 | 0.445 | 0 |
| mul_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.383 | 25165824 | 1.491 | 0 |
| mul_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.834 | 25165824 | 0.685 | 0 |
| mul_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.839 | 25165824 | 0.681 | 0 |
| neg_into_f64_n1048576 | jax-cuda | — | — | — | 16777216 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| neg_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.244 | 16777216 | 1.561 | 0 |
| neg_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.277 | 16777216 | 1.377 | 0 |
| neg_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.277 | 16777216 | 1.375 | 0 |
| neg_read_into_f64_n1048576 | jax-cuda | — | — | — | 16777216 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| neg_read_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.245 | 16777216 | 1.552 | 0 |
| neg_read_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.276 | 16777216 | 1.380 | 0 |
| neg_read_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.279 | 16777216 | 1.366 | 0 |
| neg_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.284 | 16777216 | 0.297 | 0 |
| neg_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.247 | 16777216 | 1.539 | 0 |
| neg_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.481 | 16777216 | 0.791 | 0 |
| neg_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.486 | 16777216 | 0.784 | 0 |
| norm_squared_read_f64_n262144 | jax-cuda | 64 | 15 | 3.008 | 2097160 | 0.032 | 1.664e-07 |
| norm_squared_read_f64_n262144 | pytorch-cuda | 256 | 15 | 2.421 | 2097160 | 0.157 | 1.664e-07 |
| norm_squared_read_f64_n262144 | tenferro-cuda-direct | 256 | 15 | 2.764 | 2097160 | 0.138 | 1.664e-07 |
| norm_squared_read_f64_n262144 | tenferro-cuda-eager | — | — | — | 2097160 | unavailable | No matching immediate EagerSession reduction method; the direct BackendSession API is measured separately. |
| pow_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.384 | 25165824 | 0.413 | 1.48e-07 |
| pow_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.935 | 25165824 | 0.611 | 1.48e-07 |
| pow_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 1.314 | 25165824 | 0.435 | 1.48e-07 |
| pow_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 1.317 | 25165824 | 0.434 | 1.48e-07 |
| reduce_max_strided_read_f64_n1048576 † | — | 35.961 (0.085) (superseded) | — | 13.619 (0.011) (superseded) | 68.921 (1.266) (superseded) |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | 64 | 15 | 2.466 | 8392704 | 0.154 | 0 |
| reduce_max_strided_read_f64_n1048576 † | — | 35.961 (0.085) (superseded) | — | 13.619 (0.011) (superseded) | 68.921 (1.266) (superseded) |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 2.377 | 8392704 | 0.641 | 0 |
| reduce_max_strided_read_f64_n1048576 † | — | 35.961 (0.085) (superseded) | — | 13.619 (0.011) (superseded) | 68.921 (1.266) (superseded) |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 2.318 | 8392704 | 0.164 | 0 |
| reduce_max_strided_read_f64_n1048576 † | — | 35.961 (0.085) (superseded) | — | 13.619 (0.011) (superseded) | 68.921 (1.266) (superseded) |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 2.311 | 8392704 | 0.165 | 0 |
| reduce_max_strided_read_strided_axis_f64_n1048576 | jax-cuda | 64 | 15 | 2.368 | 8392704 | 0.161 | 0 |
| reduce_max_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.427 | 8392704 | 0.445 | 0 |
| reduce_max_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 3.237 | 8392704 | 0.235 | 0 |
| reduce_max_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 3.275 | 8392704 | 0.233 | 0 |
| reduce_min_strided_read_f64_n1048576 † | — | 35.874 (0.075) (superseded) | — | 13.644 (0.011) (superseded) | 65.378 (0.687) (superseded) |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | 64 | 15 | 2.448 | 8392704 | 0.156 | 0 |
| reduce_min_strided_read_f64_n1048576 † | — | 35.874 (0.075) (superseded) | — | 13.644 (0.011) (superseded) | 65.378 (0.687) (superseded) |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 2.375 | 8392704 | 0.642 | 0 |
| reduce_min_strided_read_f64_n1048576 † | — | 35.874 (0.075) (superseded) | — | 13.644 (0.011) (superseded) | 65.378 (0.687) (superseded) |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 2.312 | 8392704 | 0.165 | 0 |
| reduce_min_strided_read_f64_n1048576 † | — | 35.874 (0.075) (superseded) | — | 13.644 (0.011) (superseded) | 65.378 (0.687) (superseded) |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 2.299 | 8392704 | 0.166 | 0 |
| reduce_min_strided_read_strided_axis_f64_n1048576 | jax-cuda | 64 | 15 | 2.370 | 8392704 | 0.161 | 0 |
| reduce_min_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.428 | 8392704 | 0.445 | 0 |
| reduce_min_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 3.218 | 8392704 | 0.237 | 0 |
| reduce_min_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 3.250 | 8392704 | 0.234 | 0 |
| reduce_prod_strided_read_f64_n1048576 † | — | 35.347 (0.062) (superseded) | — | 13.571 (0.023) (superseded) | 45.870 (1.041) (superseded) |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | 64 | 15 | 2.443 | 8392704 | 0.156 | 4.995e-06 |
| reduce_prod_strided_read_f64_n1048576 † | — | 35.347 (0.062) (superseded) | — | 13.571 (0.023) (superseded) | 45.870 (1.041) (superseded) |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 2.314 | 8392704 | 0.659 | 4.995e-06 |
| reduce_prod_strided_read_f64_n1048576 † | — | 35.347 (0.062) (superseded) | — | 13.571 (0.023) (superseded) | 45.870 (1.041) (superseded) |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 2.277 | 8392704 | 0.167 | 4.661e-06 |
| reduce_prod_strided_read_f64_n1048576 † | — | 35.347 (0.062) (superseded) | — | 13.571 (0.023) (superseded) | 45.870 (1.041) (superseded) |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 2.265 | 8392704 | 0.168 | 4.661e-06 |
| reduce_prod_strided_read_strided_axis_f64_n1048576 | jax-cuda | 64 | 15 | 2.360 | 8392704 | 0.161 | 4.438e-06 |
| reduce_prod_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.386 | 8392704 | 0.450 | 4.106e-06 |
| reduce_prod_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 3.246 | 8392704 | 0.235 | 4.661e-06 |
| reduce_prod_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 3.231 | 8392704 | 0.236 | 4.661e-06 |
| reduce_sum_squares_strided_read_f64_n1048576 † | — | 35.788 (0.073) (superseded) | — | 21.325 (0.029) (superseded) | 1391.263 (398.769) (superseded) |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | 4 | 15 | 2.632 | 8392704 | 0.009 | 3.311e-07 |
| reduce_sum_squares_strided_read_f64_n1048576 † | — | 35.788 (0.073) (superseded) | — | 21.325 (0.029) (superseded) | 1391.263 (398.769) (superseded) |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | 128 | 15 | 2.274 | 8392704 | 0.335 | 3.309e-07 |
| reduce_sum_squares_strided_read_f64_n1048576 † | — | 35.788 (0.073) (superseded) | — | 21.325 (0.029) (superseded) | 1391.263 (398.769) (superseded) |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 2.295 | 8392704 | 0.166 | 3.312e-07 |
| reduce_sum_squares_strided_read_f64_n1048576 † | — | 35.788 (0.073) (superseded) | — | 21.325 (0.029) (superseded) | 1391.263 (398.769) (superseded) |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 2.289 | 8392704 | 0.166 | 3.312e-07 |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 | jax-cuda | 4 | 15 | 2.658 | 8392704 | 0.009 | 3.311e-07 |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | 128 | 15 | 2.694 | 8392704 | 0.283 | 3.309e-07 |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 3.081 | 8392704 | 0.247 | 3.312e-07 |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 3.099 | 8392704 | 0.246 | 3.312e-07 |
| reduce_sum_strided_read_f64_n1048576 † | — | 35.930 (0.068) (superseded) | — | 13.548 (0.014) (superseded) | 33.544 (0.578) (superseded) |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | 64 | 15 | 2.466 | 8392704 | 0.154 | 7.159e-06 |
| reduce_sum_strided_read_f64_n1048576 † | — | 35.930 (0.068) (superseded) | — | 13.548 (0.014) (superseded) | 33.544 (0.578) (superseded) |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 2.273 | 8392704 | 0.671 | 3.253e-06 |
| reduce_sum_strided_read_f64_n1048576 † | — | 35.930 (0.068) (superseded) | — | 13.548 (0.014) (superseded) | 33.544 (0.578) (superseded) |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 2.306 | 8392704 | 0.165 | 4.724e-06 |
| reduce_sum_strided_read_f64_n1048576 † | — | 35.930 (0.068) (superseded) | — | 13.548 (0.014) (superseded) | 33.544 (0.578) (superseded) |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 2.285 | 8392704 | 0.167 | 4.724e-06 |
| reduce_sum_strided_read_strided_axis_f64_n1048576 | jax-cuda | 64 | 15 | 2.360 | 8392704 | 0.161 | 5.662e-06 |
| reduce_sum_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.411 | 8392704 | 0.447 | 5.935e-06 |
| reduce_sum_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 3.141 | 8392704 | 0.243 | 5.971e-06 |
| reduce_sum_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 3.106 | 8392704 | 0.245 | 5.971e-06 |
| rem_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.099 | 25165824 | 0.520 | 0 |
| rem_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.399 | 25165824 | 1.433 | 0 |
| rem_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.871 | 25165824 | 0.656 | 0 |
| rem_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.875 | 25165824 | 0.653 | 0 |
| rsqrt_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.662 | 16777216 | 0.229 | 6.504e-08 |
| rsqrt_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.246 | 16777216 | 1.548 | 6.504e-08 |
| rsqrt_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.518 | 16777216 | 0.735 | 6.504e-08 |
| rsqrt_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.523 | 16777216 | 0.727 | 6.504e-08 |
| sign_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.097 | 16777216 | 0.347 | 0 |
| sign_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.244 | 16777216 | 1.560 | 0 |
| sign_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.504 | 16777216 | 0.756 | 0 |
| sign_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.507 | 16777216 | 0.751 | 0 |
| sin_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.110 | 16777216 | 0.343 | 4.153e-08 |
| sin_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.350 | 16777216 | 1.089 | 4.153e-08 |
| sin_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.594 | 16777216 | 0.641 | 4.153e-08 |
| sin_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.599 | 16777216 | 0.636 | 4.153e-08 |
| sqrt_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.077 | 16777216 | 0.354 | 0 |
| sqrt_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.250 | 16777216 | 1.525 | 0 |
| sqrt_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.529 | 16777216 | 0.719 | 0 |
| sqrt_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.535 | 16777216 | 0.712 | 0 |
| sub_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| sub_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.375 | 25165824 | 1.525 | 0 |
| sub_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.420 | 25165824 | 1.360 | 0 |
| sub_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.417 | 25165824 | 1.368 | 0 |
| sub_read_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| sub_read_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.377 | 25165824 | 1.515 | 0 |
| sub_read_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.417 | 25165824 | 1.369 | 0 |
| sub_read_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.416 | 25165824 | 1.373 | 0 |
| sub_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.292 | 25165824 | 0.442 | 0 |
| sub_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.388 | 25165824 | 1.474 | 0 |
| sub_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.831 | 25165824 | 0.687 | 0 |
| sub_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.835 | 25165824 | 0.684 | 0 |
| tanh_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.104 | 16777216 | 0.345 | 4.437e-08 |
| tanh_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.258 | 16777216 | 1.474 | 4.437e-08 |
| tanh_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.544 | 16777216 | 0.700 | 4.437e-08 |
| tanh_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.548 | 16777216 | 0.694 | 4.437e-08 |
| tensordot_f64_n262144 | jax-cuda | 16 | 15 | 2.007 | 6291456 | 0.036 | 6.714e-06 |
| tensordot_f64_n262144 | pytorch-cuda | 128 | 15 | 3.247 | 6291456 | 0.176 | 6.714e-06 |
| tensordot_f64_n262144 | tenferro-cuda-direct | 128 | 15 | 3.593 | 6291456 | 0.159 | 6.714e-06 |
| tensordot_f64_n262144 | tenferro-cuda-eager | 128 | 15 | 3.613 | 6291456 | 0.158 | 6.714e-06 |
| vdot_read_f64_n262144 | jax-cuda | 64 | 15 | 3.026 | 4194312 | 0.063 | 2.995e-06 |
| vdot_read_f64_n262144 | pytorch-cuda | 256 | 15 | 2.540 | 4194312 | 0.300 | 2.995e-06 |
| vdot_read_f64_n262144 | tenferro-cuda-direct | 256 | 15 | 2.904 | 4194312 | 0.262 | 2.995e-06 |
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
suite_file: /home/shinaoka/work/p43.3-a100/tenferro-benchmark/data/results/nvidia-gpu/gpu/routine_selection/20261217_134958/gpu_reuse_contraction.yaml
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
  - 0.093233
  - 0.094023
  - 0.097224
  - 0.095883
  - 0.093293
  - 0.095833
  - 0.095284
  - 0.093143
  - 0.098393
  - 0.095203
  - 0.094083
  - 0.095624
  - 0.094973
  - 0.095613
  - 0.092473
  median_ms: 0.095203
  bytes_per_second: 1409805657384.7463
  torch_version: 2.11.0+cu128
  cuda_version: '12.8'
  timestamp: '2026-12-17T13:54:17.355031+00:00'
gpu_assignment:
  role: benchmark
  physical_device_index: 0
  device_uuid: GPU-530977e1-4968-9283-4129-9fbec3e66542
  cuda_visible_devices: GPU-530977e1-4968-9283-4129-9fbec3e66542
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
    /home/shinaoka/work/p43.3-a100/tenferro-benchmark/scripts/benchmark_gpu_public_api.py: cc2ff6a800ce0a232d944dcbafedf2f9c4e42f1c8638657bbb8d4100ca67480d
    /home/shinaoka/work/p43.3-a100/tenferro-benchmark/scripts/gpu_public_api_ops.py: b6f23e5407b1305bbf6bc5ec651dadc0106c99d6bd7adb59399ab638b61ce36e
    scripts/run_gpu_public_api.sh: b6e863eb405813766614d960a06b65d7469886a3c047519654ba8a27f66b3662
    data/results/nvidia-gpu/gpu/reuse_contraction/20261217_134958/fixtures/manifest.json: 3841a81a9dc8ce2120d898fb61ad0dc07fea9f4a4e1ee0c878bfc89ad05f4ef4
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
        finished_at: '2026-12-17T13:55:00Z'
      pytorch-cuda:
        arm: pytorch-cuda
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-17T13:54:48Z'
      tenferro-cuda-direct:
        arm: tenferro-cuda-direct
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-17T13:54:32Z'
      tenferro-cuda-eager:
        arm: tenferro-cuda-eager
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-17T13:54:41Z'
  compile:
    case_wall_seconds: 35.807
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
| add_into_f64_n1048576 | tenferro-cuda-direct | add_into_f64_n1048576 untimed 364.7 ms is 5702% of the 6.4 ms timed region (budget 20%) |
| add_read_into_f64_n1048576 | tenferro-cuda-direct | add_read_into_f64_n1048576 untimed 285.4 ms is 4548% of the 6.3 ms timed region (budget 20%) |
| sub_into_f64_n1048576 | tenferro-cuda-direct | sub_into_f64_n1048576 untimed 295.5 ms is 4689% of the 6.3 ms timed region (budget 20%) |
| sub_read_into_f64_n1048576 | tenferro-cuda-direct | sub_read_into_f64_n1048576 untimed 276.7 ms is 4411% of the 6.3 ms timed region (budget 20%) |
| mul_into_f64_n1048576 | tenferro-cuda-direct | mul_into_f64_n1048576 untimed 278.8 ms is 4444% of the 6.3 ms timed region (budget 20%) |
| mul_read_into_f64_n1048576 | tenferro-cuda-direct | mul_read_into_f64_n1048576 untimed 277.6 ms is 4440% of the 6.3 ms timed region (budget 20%) |
| div_into_f64_n1048576 | tenferro-cuda-direct | div_into_f64_n1048576 untimed 278.0 ms is 4369% of the 6.4 ms timed region (budget 20%) |
| div_read_into_f64_n1048576 | tenferro-cuda-direct | div_read_into_f64_n1048576 untimed 278.8 ms is 4477% of the 6.2 ms timed region (budget 20%) |
| neg_into_f64_n1048576 | tenferro-cuda-direct | neg_into_f64_n1048576 untimed 279.9 ms is 6741% of the 4.2 ms timed region (budget 20%) |
| neg_read_into_f64_n1048576 | tenferro-cuda-direct | neg_read_into_f64_n1048576 untimed 276.8 ms is 6676% of the 4.1 ms timed region (budget 20%) |
| conj_into_c64_n1048576 | tenferro-cuda-direct | conj_into_c64_n1048576 untimed 290.6 ms is 4834% of the 6.0 ms timed region (budget 20%) |
| conj_read_into_c64_n1048576 | tenferro-cuda-direct | conj_read_into_c64_n1048576 untimed 283.2 ms is 4711% of the 6.0 ms timed region (budget 20%) |
| tensordot_f64_n262144 | tenferro-cuda-direct | tensordot_f64_n262144 untimed 2028.6 ms is 3752% of the 54.1 ms timed region (budget 20%) |
| vdot_read_f64_n262144 | tenferro-cuda-direct | vdot_read_f64_n262144 untimed 35.2 ms is 81% of the 43.6 ms timed region (budget 20%) |
| norm_squared_read_f64_n262144 | tenferro-cuda-direct | norm_squared_read_f64_n262144 untimed 10.4 ms is 25% of the 41.4 ms timed region (budget 20%) |
| axpby_read_into_accum_f64_n1048576 | tenferro-cuda-direct | axpby_read_into_accum_f64_n1048576 untimed 298.7 ms is 973% of the 30.7 ms timed region (budget 20%) |
| dot_general_read_into_f64_s256 | tenferro-cuda-direct | dot_general_read_into_f64_s256 untimed 214.8 ms is 373% of the 57.6 ms timed region (budget 20%) |
| dot_general_read_into_accum_f64_s256 | tenferro-cuda-direct | dot_general_read_into_accum_f64_s256 untimed 211.3 ms is 624% of the 33.8 ms timed region (budget 20%) |
| dot_general_read_into_accum_cached_f64_s256 | tenferro-cuda-direct | dot_general_read_into_accum_cached_f64_s256 untimed 212.7 ms is 628% of the 33.8 ms timed region (budget 20%) |
| add_strided_read_f64_n1048576 | tenferro-cuda-direct | add_strided_read_f64_n1048576 untimed 89.2 ms is 719% of the 12.4 ms timed region (budget 20%) |
| mul_strided_read_f64_n1048576 | tenferro-cuda-direct | mul_strided_read_f64_n1048576 untimed 92.7 ms is 741% of the 12.5 ms timed region (budget 20%) |
| neg_strided_read_f64_n1048576 | tenferro-cuda-direct | neg_strided_read_f64_n1048576 untimed 74.1 ms is 1026% of the 7.2 ms timed region (budget 20%) |
| exp_strided_read_f64_n1048576 | tenferro-cuda-direct | exp_strided_read_f64_n1048576 untimed 72.2 ms is 899% of the 8.0 ms timed region (budget 20%) |
| tanh_strided_read_f64_n1048576 | tenferro-cuda-direct | tanh_strided_read_f64_n1048576 untimed 75.4 ms is 923% of the 8.2 ms timed region (budget 20%) |
| reduce_sum_strided_read_f64_n1048576 † | — | 35.930 (0.068) (superseded) | — | 13.548 (0.014) (superseded) | 33.544 (0.578) (superseded) |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_sum_strided_read_contiguous_axis_f64_n1048576 untimed 15.4 ms is 45% of the 34.6 ms timed region (budget 20%) |
| reduce_sum_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_sum_strided_read_strided_axis_f64_n1048576 untimed 22.1 ms is 47% of the 47.2 ms timed region (budget 20%) |
| conj_strided_read_c64_n1048576 | tenferro-cuda-direct | conj_strided_read_c64_n1048576 untimed 108.5 ms is 1651% of the 6.6 ms timed region (budget 20%) |
| dot_general_batch_f64_s256 † | — | 11.984 (0.018) (superseded) | — | 16.598 (0.025) (superseded) | 51.607 (2.008) (superseded) |
| dot_general_batch_contiguous_axis_f64_s256 | tenferro-cuda-direct | dot_general_batch_contiguous_axis_f64_s256 untimed 23.8 ms is 81% of the 29.3 ms timed region (budget 20%) |
| dot_general_batch_strided_axis_f64_s256 | tenferro-cuda-direct | dot_general_batch_strided_axis_f64_s256 untimed 26.6 ms is 48% of the 55.8 ms timed region (budget 20%) |
| dot_conj_l0r0_c64_n262144 | tenferro-cuda-direct | dot_conj_l0r0_c64_n262144 untimed 19.5 ms is 36% of the 53.6 ms timed region (budget 20%) |
| einsum_plan_owned_f64_s256 | tenferro-cuda-direct | einsum_plan_owned_f64_s256 untimed 12.7 ms is 32% of the 39.9 ms timed region (budget 20%) |
| einsum_plan_read_f64_s256 | tenferro-cuda-direct | einsum_plan_read_f64_s256 untimed 12.3 ms is 30% of the 41.5 ms timed region (budget 20%) |
| einsum_plan_strided_read_f64_s256 | tenferro-cuda-direct | einsum_plan_strided_read_f64_s256 untimed 12.4 ms is 25% of the 49.7 ms timed region (budget 20%) |
| einsum_plan_into_f64_s256 | tenferro-cuda-direct | einsum_plan_into_f64_s256 untimed 355.6 ms is 716% of the 49.7 ms timed region (budget 20%) |
| einsum_plan_read_into_f64_s256 | tenferro-cuda-direct | einsum_plan_read_into_f64_s256 untimed 384.4 ms is 752% of the 51.1 ms timed region (budget 20%) |
| einsum_plan_read_into_accum_f64_s256 | tenferro-cuda-direct | einsum_plan_read_into_accum_f64_s256 untimed 359.6 ms is 661% of the 54.4 ms timed region (budget 20%) |
| einsum_plan_strided_read_into_f64_s256 | tenferro-cuda-direct | einsum_plan_strided_read_into_f64_s256 untimed 331.6 ms is 821% of the 40.4 ms timed region (budget 20%) |
| einsum_plan_strided_read_into_accum_f64_s256 | tenferro-cuda-direct | einsum_plan_strided_read_into_accum_f64_s256 untimed 337.8 ms is 790% of the 42.8 ms timed region (budget 20%) |
| sub_strided_read_f64_n1048576 | tenferro-cuda-direct | sub_strided_read_f64_n1048576 untimed 84.4 ms is 677% of the 12.5 ms timed region (budget 20%) |
| div_strided_read_f64_n1048576 | tenferro-cuda-direct | div_strided_read_f64_n1048576 untimed 91.8 ms is 698% of the 13.2 ms timed region (budget 20%) |
| rem_strided_read_f64_n1048576 | tenferro-cuda-direct | rem_strided_read_f64_n1048576 untimed 87.8 ms is 672% of the 13.1 ms timed region (budget 20%) |
| pow_strided_read_f64_n1048576 | tenferro-cuda-direct | pow_strided_read_f64_n1048576 untimed 93.9 ms is 477% of the 19.7 ms timed region (budget 20%) |
| maximum_strided_read_f64_n1048576 | tenferro-cuda-direct | maximum_strided_read_f64_n1048576 untimed 90.6 ms is 704% of the 12.9 ms timed region (budget 20%) |
| minimum_strided_read_f64_n1048576 | tenferro-cuda-direct | minimum_strided_read_f64_n1048576 untimed 91.5 ms is 712% of the 12.8 ms timed region (budget 20%) |
| abs_strided_read_f64_n1048576 | tenferro-cuda-direct | abs_strided_read_f64_n1048576 untimed 73.6 ms is 1028% of the 7.2 ms timed region (budget 20%) |
| sign_strided_read_f64_n1048576 | tenferro-cuda-direct | sign_strided_read_f64_n1048576 untimed 79.6 ms is 1053% of the 7.6 ms timed region (budget 20%) |
| expm1_strided_read_f64_n1048576 | tenferro-cuda-direct | expm1_strided_read_f64_n1048576 untimed 81.1 ms is 903% of the 9.0 ms timed region (budget 20%) |
| log_strided_read_f64_n1048576 | tenferro-cuda-direct | log_strided_read_f64_n1048576 untimed 77.6 ms is 810% of the 9.6 ms timed region (budget 20%) |
| log1p_strided_read_f64_n1048576 | tenferro-cuda-direct | log1p_strided_read_f64_n1048576 untimed 91.2 ms is 947% of the 9.6 ms timed region (budget 20%) |
| erf_strided_read_f64_n1048576 | tenferro-cuda-direct | erf_strided_read_f64_n1048576 untimed 100.7 ms is 981% of the 10.3 ms timed region (budget 20%) |
| sin_strided_read_f64_n1048576 | tenferro-cuda-direct | sin_strided_read_f64_n1048576 untimed 80.7 ms is 905% of the 8.9 ms timed region (budget 20%) |
| cos_strided_read_f64_n1048576 | tenferro-cuda-direct | cos_strided_read_f64_n1048576 untimed 78.7 ms is 872% of the 9.0 ms timed region (budget 20%) |
| sqrt_strided_read_f64_n1048576 | tenferro-cuda-direct | sqrt_strided_read_f64_n1048576 untimed 75.9 ms is 956% of the 7.9 ms timed region (budget 20%) |
| rsqrt_strided_read_f64_n1048576 | tenferro-cuda-direct | rsqrt_strided_read_f64_n1048576 untimed 91.6 ms is 1178% of the 7.8 ms timed region (budget 20%) |
| reduce_prod_strided_read_f64_n1048576 † | — | 35.347 (0.062) (superseded) | — | 13.571 (0.023) (superseded) | 45.870 (1.041) (superseded) |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_prod_strided_read_contiguous_axis_f64_n1048576 untimed 15.9 ms is 47% of the 34.2 ms timed region (budget 20%) |
| reduce_prod_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_prod_strided_read_strided_axis_f64_n1048576 untimed 22.3 ms is 46% of the 48.7 ms timed region (budget 20%) |
| reduce_max_strided_read_f64_n1048576 † | — | 35.961 (0.085) (superseded) | — | 13.619 (0.011) (superseded) | 68.921 (1.266) (superseded) |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_max_strided_read_contiguous_axis_f64_n1048576 untimed 15.1 ms is 43% of the 34.8 ms timed region (budget 20%) |
| reduce_max_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_max_strided_read_strided_axis_f64_n1048576 untimed 22.2 ms is 46% of the 48.6 ms timed region (budget 20%) |
| reduce_min_strided_read_f64_n1048576 † | — | 35.874 (0.075) (superseded) | — | 13.644 (0.011) (superseded) | 65.378 (0.687) (superseded) |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_min_strided_read_contiguous_axis_f64_n1048576 untimed 14.9 ms is 43% of the 34.7 ms timed region (budget 20%) |
| reduce_min_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_min_strided_read_strided_axis_f64_n1048576 untimed 22.2 ms is 46% of the 48.3 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_f64_n1048576 † | — | 35.788 (0.073) (superseded) | — | 21.325 (0.029) (superseded) | 1391.263 (398.769) (superseded) |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 untimed 14.5 ms is 42% of the 34.4 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_sum_squares_strided_read_strided_axis_f64_n1048576 untimed 21.8 ms is 47% of the 46.2 ms timed region (budget 20%) |
| add_into_f64_n1048576 | tenferro-cuda-eager | add_into_f64_n1048576 untimed 356.8 ms is 5658% of the 6.3 ms timed region (budget 20%) |
| add_read_into_f64_n1048576 | tenferro-cuda-eager | add_read_into_f64_n1048576 untimed 287.0 ms is 4550% of the 6.3 ms timed region (budget 20%) |
| sub_into_f64_n1048576 | tenferro-cuda-eager | sub_into_f64_n1048576 untimed 277.3 ms is 4405% of the 6.3 ms timed region (budget 20%) |
| sub_read_into_f64_n1048576 | tenferro-cuda-eager | sub_read_into_f64_n1048576 untimed 280.4 ms is 4474% of the 6.3 ms timed region (budget 20%) |
| mul_into_f64_n1048576 | tenferro-cuda-eager | mul_into_f64_n1048576 untimed 277.5 ms is 4383% of the 6.3 ms timed region (budget 20%) |
| mul_read_into_f64_n1048576 | tenferro-cuda-eager | mul_read_into_f64_n1048576 untimed 283.7 ms is 4515% of the 6.3 ms timed region (budget 20%) |
| div_into_f64_n1048576 | tenferro-cuda-eager | div_into_f64_n1048576 untimed 305.4 ms is 4856% of the 6.3 ms timed region (budget 20%) |
| div_read_into_f64_n1048576 | tenferro-cuda-eager | div_read_into_f64_n1048576 untimed 279.0 ms is 4428% of the 6.3 ms timed region (budget 20%) |
| neg_into_f64_n1048576 | tenferro-cuda-eager | neg_into_f64_n1048576 untimed 273.2 ms is 6572% of the 4.2 ms timed region (budget 20%) |
| neg_read_into_f64_n1048576 | tenferro-cuda-eager | neg_read_into_f64_n1048576 untimed 289.9 ms is 6917% of the 4.2 ms timed region (budget 20%) |
| conj_into_c64_n1048576 | tenferro-cuda-eager | conj_into_c64_n1048576 untimed 300.7 ms is 4989% of the 6.0 ms timed region (budget 20%) |
| conj_read_into_c64_n1048576 | tenferro-cuda-eager | conj_read_into_c64_n1048576 untimed 283.1 ms is 4708% of the 6.0 ms timed region (budget 20%) |
| tensordot_f64_n262144 | tenferro-cuda-eager | tensordot_f64_n262144 untimed 2011.5 ms is 3699% of the 54.4 ms timed region (budget 20%) |
| add_strided_read_f64_n1048576 | tenferro-cuda-eager | add_strided_read_f64_n1048576 untimed 72.1 ms is 574% of the 12.6 ms timed region (budget 20%) |
| mul_strided_read_f64_n1048576 | tenferro-cuda-eager | mul_strided_read_f64_n1048576 untimed 76.6 ms is 608% of the 12.6 ms timed region (budget 20%) |
| neg_strided_read_f64_n1048576 | tenferro-cuda-eager | neg_strided_read_f64_n1048576 untimed 69.9 ms is 959% of the 7.3 ms timed region (budget 20%) |
| exp_strided_read_f64_n1048576 | tenferro-cuda-eager | exp_strided_read_f64_n1048576 untimed 58.2 ms is 719% of the 8.1 ms timed region (budget 20%) |
| tanh_strided_read_f64_n1048576 | tenferro-cuda-eager | tanh_strided_read_f64_n1048576 untimed 63.1 ms is 757% of the 8.3 ms timed region (budget 20%) |
| reduce_sum_strided_read_f64_n1048576 † | — | 35.930 (0.068) (superseded) | — | 13.548 (0.014) (superseded) | 33.544 (0.578) (superseded) |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_sum_strided_read_contiguous_axis_f64_n1048576 untimed 10.6 ms is 31% of the 34.3 ms timed region (budget 20%) |
| reduce_sum_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_sum_strided_read_strided_axis_f64_n1048576 untimed 15.0 ms is 32% of the 46.6 ms timed region (budget 20%) |
| conj_strided_read_c64_n1048576 | tenferro-cuda-eager | conj_strided_read_c64_n1048576 untimed 69.0 ms is 1052% of the 6.6 ms timed region (budget 20%) |
| dot_general_batch_f64_s256 † | — | 11.984 (0.018) (superseded) | — | 16.598 (0.025) (superseded) | 51.607 (2.008) (superseded) |
| dot_general_batch_contiguous_axis_f64_s256 | tenferro-cuda-eager | dot_general_batch_contiguous_axis_f64_s256 untimed 19.2 ms is 61% of the 31.3 ms timed region (budget 20%) |
| dot_general_batch_strided_axis_f64_s256 | tenferro-cuda-eager | dot_general_batch_strided_axis_f64_s256 untimed 15.3 ms is 27% of the 56.2 ms timed region (budget 20%) |
| dot_conj_l0r0_c64_n262144 | tenferro-cuda-eager | dot_conj_l0r0_c64_n262144 untimed 11.6 ms is 21% of the 54.2 ms timed region (budget 20%) |
| sub_strided_read_f64_n1048576 | tenferro-cuda-eager | sub_strided_read_f64_n1048576 untimed 85.5 ms is 682% of the 12.5 ms timed region (budget 20%) |
| div_strided_read_f64_n1048576 | tenferro-cuda-eager | div_strided_read_f64_n1048576 untimed 86.1 ms is 650% of the 13.3 ms timed region (budget 20%) |
| rem_strided_read_f64_n1048576 | tenferro-cuda-eager | rem_strided_read_f64_n1048576 untimed 92.1 ms is 702% of the 13.1 ms timed region (budget 20%) |
| pow_strided_read_f64_n1048576 | tenferro-cuda-eager | pow_strided_read_f64_n1048576 untimed 89.3 ms is 452% of the 19.8 ms timed region (budget 20%) |
| maximum_strided_read_f64_n1048576 | tenferro-cuda-eager | maximum_strided_read_f64_n1048576 untimed 64.6 ms is 497% of the 13.0 ms timed region (budget 20%) |
| minimum_strided_read_f64_n1048576 | tenferro-cuda-eager | minimum_strided_read_f64_n1048576 untimed 83.6 ms is 648% of the 12.9 ms timed region (budget 20%) |
| abs_strided_read_f64_n1048576 | tenferro-cuda-eager | abs_strided_read_f64_n1048576 untimed 67.9 ms is 939% of the 7.2 ms timed region (budget 20%) |
| sign_strided_read_f64_n1048576 | tenferro-cuda-eager | sign_strided_read_f64_n1048576 untimed 55.8 ms is 734% of the 7.6 ms timed region (budget 20%) |
| expm1_strided_read_f64_n1048576 | tenferro-cuda-eager | expm1_strided_read_f64_n1048576 untimed 59.1 ms is 658% of the 9.0 ms timed region (budget 20%) |
| log_strided_read_f64_n1048576 | tenferro-cuda-eager | log_strided_read_f64_n1048576 untimed 55.7 ms is 575% of the 9.7 ms timed region (budget 20%) |
| log1p_strided_read_f64_n1048576 | tenferro-cuda-eager | log1p_strided_read_f64_n1048576 untimed 67.4 ms is 685% of the 9.8 ms timed region (budget 20%) |
| erf_strided_read_f64_n1048576 | tenferro-cuda-eager | erf_strided_read_f64_n1048576 untimed 79.9 ms is 773% of the 10.3 ms timed region (budget 20%) |
| sin_strided_read_f64_n1048576 | tenferro-cuda-eager | sin_strided_read_f64_n1048576 untimed 56.7 ms is 631% of the 9.0 ms timed region (budget 20%) |
| cos_strided_read_f64_n1048576 | tenferro-cuda-eager | cos_strided_read_f64_n1048576 untimed 56.1 ms is 610% of the 9.2 ms timed region (budget 20%) |
| sqrt_strided_read_f64_n1048576 | tenferro-cuda-eager | sqrt_strided_read_f64_n1048576 untimed 60.8 ms is 758% of the 8.0 ms timed region (budget 20%) |
| rsqrt_strided_read_f64_n1048576 | tenferro-cuda-eager | rsqrt_strided_read_f64_n1048576 untimed 76.5 ms is 975% of the 7.8 ms timed region (budget 20%) |
| reduce_prod_strided_read_f64_n1048576 † | — | 35.347 (0.062) (superseded) | — | 13.571 (0.023) (superseded) | 45.870 (1.041) (superseded) |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_prod_strided_read_contiguous_axis_f64_n1048576 untimed 8.0 ms is 23% of the 34.0 ms timed region (budget 20%) |
| reduce_prod_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_prod_strided_read_strided_axis_f64_n1048576 untimed 16.1 ms is 33% of the 48.6 ms timed region (budget 20%) |
| reduce_max_strided_read_f64_n1048576 † | — | 35.961 (0.085) (superseded) | — | 13.619 (0.011) (superseded) | 68.921 (1.266) (superseded) |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_max_strided_read_contiguous_axis_f64_n1048576 untimed 7.7 ms is 22% of the 34.7 ms timed region (budget 20%) |
| reduce_max_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_max_strided_read_strided_axis_f64_n1048576 untimed 15.1 ms is 31% of the 49.1 ms timed region (budget 20%) |
| reduce_min_strided_read_f64_n1048576 † | — | 35.874 (0.075) (superseded) | — | 13.644 (0.011) (superseded) | 65.378 (0.687) (superseded) |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_min_strided_read_contiguous_axis_f64_n1048576 untimed 7.7 ms is 22% of the 34.5 ms timed region (budget 20%) |
| reduce_min_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_min_strided_read_strided_axis_f64_n1048576 untimed 15.3 ms is 31% of the 48.7 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_f64_n1048576 † | — | 35.788 (0.073) (superseded) | — | 21.325 (0.029) (superseded) | 1391.263 (398.769) (superseded) |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 untimed 7.8 ms is 23% of the 34.3 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_sum_squares_strided_read_strided_axis_f64_n1048576 untimed 14.4 ms is 31% of the 46.5 ms timed region (budget 20%) |
| add_into_f64_n1048576 | pytorch-cuda | add_into_f64_n1048576 untimed 331.3 ms is 5677% of the 5.8 ms timed region (budget 20%) |
| add_read_into_f64_n1048576 | pytorch-cuda | add_read_into_f64_n1048576 untimed 65.8 ms is 1158% of the 5.7 ms timed region (budget 20%) |
| sub_into_f64_n1048576 | pytorch-cuda | sub_into_f64_n1048576 untimed 57.1 ms is 1020% of the 5.6 ms timed region (budget 20%) |
| sub_read_into_f64_n1048576 | pytorch-cuda | sub_read_into_f64_n1048576 untimed 55.0 ms is 975% of the 5.6 ms timed region (budget 20%) |
| mul_into_f64_n1048576 | pytorch-cuda | mul_into_f64_n1048576 untimed 60.1 ms is 1058% of the 5.7 ms timed region (budget 20%) |
| mul_read_into_f64_n1048576 | pytorch-cuda | mul_read_into_f64_n1048576 untimed 56.6 ms is 957% of the 5.9 ms timed region (budget 20%) |
| div_into_f64_n1048576 | pytorch-cuda | div_into_f64_n1048576 untimed 58.7 ms is 924% of the 6.4 ms timed region (budget 20%) |
| div_read_into_f64_n1048576 | pytorch-cuda | div_read_into_f64_n1048576 untimed 54.0 ms is 850% of the 6.4 ms timed region (budget 20%) |
| neg_into_f64_n1048576 | pytorch-cuda | neg_into_f64_n1048576 untimed 66.1 ms is 1804% of the 3.7 ms timed region (budget 20%) |
| neg_read_into_f64_n1048576 | pytorch-cuda | neg_read_into_f64_n1048576 untimed 57.7 ms is 1568% of the 3.7 ms timed region (budget 20%) |
| conj_into_c64_n1048576 | pytorch-cuda | conj_into_c64_n1048576 untimed 82.8 ms is 1373% of the 6.0 ms timed region (budget 20%) |
| conj_read_into_c64_n1048576 | pytorch-cuda | conj_read_into_c64_n1048576 untimed 80.9 ms is 1339% of the 6.0 ms timed region (budget 20%) |
| tensordot_f64_n262144 | pytorch-cuda | tensordot_f64_n262144 untimed 87.1 ms is 179% of the 48.7 ms timed region (budget 20%) |
| vdot_read_f64_n262144 | pytorch-cuda | vdot_read_f64_n262144 untimed 10.2 ms is 27% of the 38.1 ms timed region (budget 20%) |
| norm_squared_read_f64_n262144 | pytorch-cuda | norm_squared_read_f64_n262144 untimed 7.5 ms is 21% of the 36.3 ms timed region (budget 20%) |
| axpby_read_into_accum_f64_n1048576 | pytorch-cuda | axpby_read_into_accum_f64_n1048576 untimed 70.1 ms is 884% of the 7.9 ms timed region (budget 20%) |
| dot_general_read_into_f64_s256 | pytorch-cuda | dot_general_read_into_f64_s256 untimed 25.1 ms is 78% of the 31.9 ms timed region (budget 20%) |
| dot_general_read_into_accum_f64_s256 | pytorch-cuda | dot_general_read_into_accum_f64_s256 untimed 42.5 ms is 126% of the 33.7 ms timed region (budget 20%) |
| dot_general_read_into_accum_cached_f64_s256 | pytorch-cuda | dot_general_read_into_accum_cached_f64_s256 untimed 30.9 ms is 92% of the 33.7 ms timed region (budget 20%) |
| add_strided_read_f64_n1048576 | pytorch-cuda | add_strided_read_f64_n1048576 untimed 83.8 ms is 1447% of the 5.8 ms timed region (budget 20%) |
| mul_strided_read_f64_n1048576 | pytorch-cuda | mul_strided_read_f64_n1048576 untimed 82.5 ms is 1445% of the 5.7 ms timed region (budget 20%) |
| neg_strided_read_f64_n1048576 | pytorch-cuda | neg_strided_read_f64_n1048576 untimed 64.8 ms is 1744% of the 3.7 ms timed region (budget 20%) |
| exp_strided_read_f64_n1048576 | pytorch-cuda | exp_strided_read_f64_n1048576 untimed 83.5 ms is 2156% of the 3.9 ms timed region (budget 20%) |
| tanh_strided_read_f64_n1048576 | pytorch-cuda | tanh_strided_read_f64_n1048576 untimed 65.0 ms is 1678% of the 3.9 ms timed region (budget 20%) |
| reduce_sum_strided_read_f64_n1048576 † | — | 35.930 (0.068) (superseded) | — | 13.548 (0.014) (superseded) | 33.544 (0.578) (superseded) |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_sum_strided_read_contiguous_axis_f64_n1048576 untimed 30.6 ms is 90% of the 34.1 ms timed region (budget 20%) |
| reduce_sum_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | reduce_sum_strided_read_strided_axis_f64_n1048576 untimed 24.1 ms is 47% of the 51.2 ms timed region (budget 20%) |
| conj_strided_read_c64_n1048576 | pytorch-cuda | conj_strided_read_c64_n1048576 untimed 151.2 ms is 2438% of the 6.2 ms timed region (budget 20%) |
| dot_general_batch_f64_s256 † | — | 11.984 (0.018) (superseded) | — | 16.598 (0.025) (superseded) | 51.607 (2.008) (superseded) |
| dot_general_batch_contiguous_axis_f64_s256 | pytorch-cuda | dot_general_batch_contiguous_axis_f64_s256 untimed 26.1 ms is 88% of the 29.7 ms timed region (budget 20%) |
| dot_general_batch_strided_axis_f64_s256 | pytorch-cuda | dot_general_batch_strided_axis_f64_s256 untimed 15.8 ms is 49% of the 32.6 ms timed region (budget 20%) |
| dot_conj_l0r0_c64_n262144 | pytorch-cuda | dot_conj_l0r0_c64_n262144 untimed 17.6 ms is 35% of the 49.9 ms timed region (budget 20%) |
| einsum_plan_owned_f64_s256 | pytorch-cuda | einsum_plan_owned_f64_s256 untimed 10.4 ms is 31% of the 33.1 ms timed region (budget 20%) |
| einsum_plan_read_f64_s256 | pytorch-cuda | einsum_plan_read_f64_s256 untimed 10.4 ms is 31% of the 33.3 ms timed region (budget 20%) |
| einsum_plan_strided_read_f64_s256 | pytorch-cuda | einsum_plan_strided_read_f64_s256 untimed 10.5 ms is 31% of the 33.7 ms timed region (budget 20%) |
| einsum_plan_into_f64_s256 | pytorch-cuda | einsum_plan_into_f64_s256 untimed 15.9 ms is 52% of the 30.5 ms timed region (budget 20%) |
| einsum_plan_read_into_f64_s256 | pytorch-cuda | einsum_plan_read_into_f64_s256 untimed 16.8 ms is 55% of the 30.5 ms timed region (budget 20%) |
| einsum_plan_read_into_accum_f64_s256 | pytorch-cuda | einsum_plan_read_into_accum_f64_s256 untimed 31.8 ms is 89% of the 35.7 ms timed region (budget 20%) |
| einsum_plan_strided_read_into_f64_s256 | pytorch-cuda | einsum_plan_strided_read_into_f64_s256 untimed 13.4 ms is 23% of the 58.1 ms timed region (budget 20%) |
| einsum_plan_strided_read_into_accum_f64_s256 | pytorch-cuda | einsum_plan_strided_read_into_accum_f64_s256 untimed 31.6 ms is 92% of the 34.4 ms timed region (budget 20%) |
| sub_strided_read_f64_n1048576 | pytorch-cuda | sub_strided_read_f64_n1048576 untimed 76.8 ms is 1325% of the 5.8 ms timed region (budget 20%) |
| div_strided_read_f64_n1048576 | pytorch-cuda | div_strided_read_f64_n1048576 untimed 81.4 ms is 1274% of the 6.4 ms timed region (budget 20%) |
| rem_strided_read_f64_n1048576 | pytorch-cuda | rem_strided_read_f64_n1048576 untimed 107.9 ms is 1792% of the 6.0 ms timed region (budget 20%) |
| pow_strided_read_f64_n1048576 | pytorch-cuda | pow_strided_read_f64_n1048576 untimed 111.1 ms is 791% of the 14.0 ms timed region (budget 20%) |
| maximum_strided_read_f64_n1048576 | pytorch-cuda | maximum_strided_read_f64_n1048576 untimed 87.7 ms is 1513% of the 5.8 ms timed region (budget 20%) |
| minimum_strided_read_f64_n1048576 | pytorch-cuda | minimum_strided_read_f64_n1048576 untimed 70.6 ms is 1214% of the 5.8 ms timed region (budget 20%) |
| abs_strided_read_f64_n1048576 | pytorch-cuda | abs_strided_read_f64_n1048576 untimed 63.5 ms is 1697% of the 3.7 ms timed region (budget 20%) |
| sign_strided_read_f64_n1048576 | pytorch-cuda | sign_strided_read_f64_n1048576 untimed 57.9 ms is 1584% of the 3.7 ms timed region (budget 20%) |
| expm1_strided_read_f64_n1048576 | pytorch-cuda | expm1_strided_read_f64_n1048576 untimed 63.0 ms is 1320% of the 4.8 ms timed region (budget 20%) |
| log_strided_read_f64_n1048576 | pytorch-cuda | log_strided_read_f64_n1048576 untimed 71.4 ms is 1205% of the 5.9 ms timed region (budget 20%) |
| log1p_strided_read_f64_n1048576 | pytorch-cuda | log1p_strided_read_f64_n1048576 untimed 63.2 ms is 1020% of the 6.2 ms timed region (budget 20%) |
| erf_strided_read_f64_n1048576 | pytorch-cuda | erf_strided_read_f64_n1048576 untimed 67.2 ms is 982% of the 6.8 ms timed region (budget 20%) |
| sin_strided_read_f64_n1048576 | pytorch-cuda | sin_strided_read_f64_n1048576 untimed 65.1 ms is 1240% of the 5.2 ms timed region (budget 20%) |
| cos_strided_read_f64_n1048576 | pytorch-cuda | cos_strided_read_f64_n1048576 untimed 68.6 ms is 1298% of the 5.3 ms timed region (budget 20%) |
| sqrt_strided_read_f64_n1048576 | pytorch-cuda | sqrt_strided_read_f64_n1048576 untimed 57.8 ms is 1547% of the 3.7 ms timed region (budget 20%) |
| rsqrt_strided_read_f64_n1048576 | pytorch-cuda | rsqrt_strided_read_f64_n1048576 untimed 59.5 ms is 1612% of the 3.7 ms timed region (budget 20%) |
| reduce_prod_strided_read_f64_n1048576 † | — | 35.347 (0.062) (superseded) | — | 13.571 (0.023) (superseded) | 45.870 (1.041) (superseded) |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_prod_strided_read_contiguous_axis_f64_n1048576 untimed 13.3 ms is 38% of the 34.7 ms timed region (budget 20%) |
| reduce_prod_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | reduce_prod_strided_read_strided_axis_f64_n1048576 untimed 15.0 ms is 29% of the 50.9 ms timed region (budget 20%) |
| reduce_max_strided_read_f64_n1048576 † | — | 35.961 (0.085) (superseded) | — | 13.619 (0.011) (superseded) | 68.921 (1.266) (superseded) |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_max_strided_read_contiguous_axis_f64_n1048576 untimed 22.0 ms is 62% of the 35.7 ms timed region (budget 20%) |
| reduce_max_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | reduce_max_strided_read_strided_axis_f64_n1048576 untimed 15.1 ms is 29% of the 51.5 ms timed region (budget 20%) |
| reduce_min_strided_read_f64_n1048576 † | — | 35.874 (0.075) (superseded) | — | 13.644 (0.011) (superseded) | 65.378 (0.687) (superseded) |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_min_strided_read_contiguous_axis_f64_n1048576 untimed 25.9 ms is 73% of the 35.6 ms timed region (budget 20%) |
| reduce_min_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | reduce_min_strided_read_strided_axis_f64_n1048576 untimed 24.9 ms is 48% of the 51.5 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_f64_n1048576 † | — | 35.788 (0.073) (superseded) | — | 21.325 (0.029) (superseded) | 1391.263 (398.769) (superseded) |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 untimed 21.3 ms is 62% of the 34.1 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | reduce_sum_squares_strided_read_strided_axis_f64_n1048576 untimed 19.0 ms is 47% of the 40.5 ms timed region (budget 20%) |
| tensordot_f64_n262144 | jax-cuda | tensordot_f64_n262144 untimed 1348.8 ms is 4436% of the 30.4 ms timed region (budget 20%) |
| vdot_read_f64_n262144 | jax-cuda | vdot_read_f64_n262144 untimed 126.8 ms is 282% of the 45.0 ms timed region (budget 20%) |
| norm_squared_read_f64_n262144 | jax-cuda | norm_squared_read_f64_n262144 untimed 9.2 ms is 20% of the 45.1 ms timed region (budget 20%) |
| add_strided_read_f64_n1048576 | jax-cuda | add_strided_read_f64_n1048576 untimed 292.9 ms is 1200% of the 24.4 ms timed region (budget 20%) |
| mul_strided_read_f64_n1048576 | jax-cuda | mul_strided_read_f64_n1048576 untimed 161.7 ms is 843% of the 19.2 ms timed region (budget 20%) |
| neg_strided_read_f64_n1048576 | jax-cuda | neg_strided_read_f64_n1048576 untimed 143.9 ms is 733% of the 19.6 ms timed region (budget 20%) |
| exp_strided_read_f64_n1048576 | jax-cuda | exp_strided_read_f64_n1048576 untimed 173.3 ms is 1017% of the 17.0 ms timed region (budget 20%) |
| tanh_strided_read_f64_n1048576 | jax-cuda | tanh_strided_read_f64_n1048576 untimed 170.3 ms is 989% of the 17.2 ms timed region (budget 20%) |
| reduce_sum_strided_read_f64_n1048576 † | — | 35.930 (0.068) (superseded) | — | 13.548 (0.014) (superseded) | 33.544 (0.578) (superseded) |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | reduce_sum_strided_read_contiguous_axis_f64_n1048576 untimed 130.4 ms is 349% of the 37.3 ms timed region (budget 20%) |
| reduce_sum_strided_read_strided_axis_f64_n1048576 | jax-cuda | reduce_sum_strided_read_strided_axis_f64_n1048576 untimed 123.0 ms is 345% of the 35.7 ms timed region (budget 20%) |
| conj_strided_read_c64_n1048576 | jax-cuda | conj_strided_read_c64_n1048576 untimed 288.8 ms is 3427% of the 8.4 ms timed region (budget 20%) |
| dot_general_batch_f64_s256 † | — | 11.984 (0.018) (superseded) | — | 16.598 (0.025) (superseded) | 51.607 (2.008) (superseded) |
| dot_general_batch_contiguous_axis_f64_s256 | jax-cuda | dot_general_batch_contiguous_axis_f64_s256 untimed 1059.8 ms is 3415% of the 31.0 ms timed region (budget 20%) |
| dot_general_batch_strided_axis_f64_s256 | jax-cuda | dot_general_batch_strided_axis_f64_s256 untimed 1034.9 ms is 3246% of the 31.9 ms timed region (budget 20%) |
| dot_conj_l0r0_c64_n262144 | jax-cuda | dot_conj_l0r0_c64_n262144 untimed 63.2 ms is 163% of the 38.8 ms timed region (budget 20%) |
| einsum_plan_owned_f64_s256 | jax-cuda | einsum_plan_owned_f64_s256 untimed 877.1 ms is 2610% of the 33.6 ms timed region (budget 20%) |
| einsum_plan_read_f64_s256 | jax-cuda | einsum_plan_read_f64_s256 untimed 9.9 ms is 29% of the 33.9 ms timed region (budget 20%) |
| einsum_plan_strided_read_f64_s256 | jax-cuda | einsum_plan_strided_read_f64_s256 untimed 155.6 ms is 461% of the 33.7 ms timed region (budget 20%) |
| sub_strided_read_f64_n1048576 | jax-cuda | sub_strided_read_f64_n1048576 untimed 158.1 ms is 799% of the 19.8 ms timed region (budget 20%) |
| div_strided_read_f64_n1048576 | jax-cuda | div_strided_read_f64_n1048576 untimed 164.7 ms is 986% of the 16.7 ms timed region (budget 20%) |
| rem_strided_read_f64_n1048576 | jax-cuda | rem_strided_read_f64_n1048576 untimed 189.8 ms is 1147% of the 16.5 ms timed region (budget 20%) |
| pow_strided_read_f64_n1048576 | jax-cuda | pow_strided_read_f64_n1048576 untimed 186.4 ms is 898% of the 20.8 ms timed region (budget 20%) |
| maximum_strided_read_f64_n1048576 | jax-cuda | maximum_strided_read_f64_n1048576 untimed 143.6 ms is 739% of the 19.4 ms timed region (budget 20%) |
| minimum_strided_read_f64_n1048576 | jax-cuda | minimum_strided_read_f64_n1048576 untimed 164.4 ms is 850% of the 19.3 ms timed region (budget 20%) |
| abs_strided_read_f64_n1048576 | jax-cuda | abs_strided_read_f64_n1048576 untimed 150.8 ms is 899% of the 16.8 ms timed region (budget 20%) |
| sign_strided_read_f64_n1048576 | jax-cuda | sign_strided_read_f64_n1048576 untimed 163.0 ms is 991% of the 16.4 ms timed region (budget 20%) |
| expm1_strided_read_f64_n1048576 | jax-cuda | expm1_strided_read_f64_n1048576 untimed 175.9 ms is 1060% of the 16.6 ms timed region (budget 20%) |
| log_strided_read_f64_n1048576 | jax-cuda | log_strided_read_f64_n1048576 untimed 185.2 ms is 1080% of the 17.2 ms timed region (budget 20%) |
| log1p_strided_read_f64_n1048576 | jax-cuda | log1p_strided_read_f64_n1048576 untimed 196.6 ms is 1225% of the 16.0 ms timed region (budget 20%) |
| erf_strided_read_f64_n1048576 | jax-cuda | erf_strided_read_f64_n1048576 untimed 166.1 ms is 654% of the 25.4 ms timed region (budget 20%) |
| sin_strided_read_f64_n1048576 | jax-cuda | sin_strided_read_f64_n1048576 untimed 205.9 ms is 1163% of the 17.7 ms timed region (budget 20%) |
| cos_strided_read_f64_n1048576 | jax-cuda | cos_strided_read_f64_n1048576 untimed 196.3 ms is 1190% of the 16.5 ms timed region (budget 20%) |
| sqrt_strided_read_f64_n1048576 | jax-cuda | sqrt_strided_read_f64_n1048576 untimed 159.2 ms is 966% of the 16.5 ms timed region (budget 20%) |
| rsqrt_strided_read_f64_n1048576 | jax-cuda | rsqrt_strided_read_f64_n1048576 untimed 164.2 ms is 641% of the 25.6 ms timed region (budget 20%) |
| reduce_prod_strided_read_f64_n1048576 † | — | 35.347 (0.062) (superseded) | — | 13.571 (0.023) (superseded) | 45.870 (1.041) (superseded) |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | reduce_prod_strided_read_contiguous_axis_f64_n1048576 untimed 125.9 ms is 338% of the 37.3 ms timed region (budget 20%) |
| reduce_prod_strided_read_strided_axis_f64_n1048576 | jax-cuda | reduce_prod_strided_read_strided_axis_f64_n1048576 untimed 123.6 ms is 346% of the 35.7 ms timed region (budget 20%) |
| reduce_max_strided_read_f64_n1048576 † | — | 35.961 (0.085) (superseded) | — | 13.619 (0.011) (superseded) | 68.921 (1.266) (superseded) |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | reduce_max_strided_read_contiguous_axis_f64_n1048576 untimed 162.8 ms is 436% of the 37.3 ms timed region (budget 20%) |
| reduce_max_strided_read_strided_axis_f64_n1048576 | jax-cuda | reduce_max_strided_read_strided_axis_f64_n1048576 untimed 228.2 ms is 637% of the 35.8 ms timed region (budget 20%) |
| reduce_min_strided_read_f64_n1048576 † | — | 35.874 (0.075) (superseded) | — | 13.644 (0.011) (superseded) | 65.378 (0.687) (superseded) |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | reduce_min_strided_read_contiguous_axis_f64_n1048576 untimed 74.7 ms is 203% of the 36.9 ms timed region (budget 20%) |
| reduce_min_strided_read_strided_axis_f64_n1048576 | jax-cuda | reduce_min_strided_read_strided_axis_f64_n1048576 untimed 123.4 ms is 345% of the 35.8 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_f64_n1048576 † | — | 35.788 (0.073) (superseded) | — | 21.325 (0.029) (superseded) | 1391.263 (398.769) (superseded) |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 untimed 166.5 ms is 418% of the 39.8 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 | jax-cuda | reduce_sum_squares_strided_read_strided_axis_f64_n1048576 untimed 50.7 ms is 118% of the 43.1 ms timed region (budget 20%) |
