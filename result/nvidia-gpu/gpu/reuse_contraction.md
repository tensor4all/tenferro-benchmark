# gpu/reuse_contraction: CUDA public API benchmark

Measured cells: **213**. Unsupported cells: **35**, including **0** numerically verified but timing-excluded cells. Unsupported cells do not count as measured coverage.

Logical traffic: this run measured a plain device copy of 67108864 bytes at **1419.8 GB/s** on this device. Every record carries the logical bytes the case must move per operation and the ratio of the case's implied rate to that copy rate, in the sampling table below. Logical bytes are the declared array sizes, not device DRAM traffic: a case whose operands stay in cache moves less DRAM than its arrays suggest, so a ratio above 1 is recorded, not rejected.

Raw run: `data/results/nvidia-gpu/gpu/reuse_contraction/20261217_205658/`.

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
| add_into_f64_n1048576 | — | 13.178 (0.173) | — | 12.142 (0.200) | unsupported |
| add_read_into_f64_n1048576 | — | 13.305 (0.311) | — | 11.839 (0.124) | unsupported |
| sub_into_f64_n1048576 | — | 13.289 (0.236) | — | 11.540 (0.217) | unsupported |
| sub_read_into_f64_n1048576 | — | 13.241 (0.416) | — | 11.668 (0.147) | unsupported |
| mul_into_f64_n1048576 | — | 13.190 (0.272) | — | 11.890 (0.184) | unsupported |
| mul_read_into_f64_n1048576 | — | 13.050 (0.230) | — | 12.085 (0.195) | unsupported |
| div_into_f64_n1048576 | — | 13.077 (0.394) | — | 13.334 (0.152) | unsupported |
| div_read_into_f64_n1048576 | — | 13.005 (0.256) | — | 13.213 (0.142) | unsupported |
| neg_into_f64_n1048576 | — | 8.712 (0.037) | — | 7.622 (0.050) | unsupported |
| neg_read_into_f64_n1048576 | — | 8.689 (0.025) | — | 7.671 (0.025) | unsupported |
| conj_into_c64_n1048576 | — | 25.129 (0.221) | — | 25.358 (0.387) | unsupported |
| conj_read_into_c64_n1048576 | — | 25.100 (0.231) | — | 25.244 (0.232) | unsupported |
| tensordot_f64_n262144 † | — | 28.173 (0.080) | 0 | 25.040 (0.614) | 102.719 (0.605) |
| vdot_read_f64_n262144 † | — | 11.440 (0.015) | 0 | 9.980 (0.111) | 46.226 (0.416) |
| norm_squared_read_f64_n262144 † | — | 10.903 (0.068) | 2 | 9.570 (0.007) | 45.500 (0.201) |
| axpby_read_into_accum_f64_n1048576 † | — | 149.314 (1.589) | — | 16.493 (0.085) | unsupported |
| dot_general_read_into_f64_s256 | — | 7.543 (0.004) | — | 7.842 (0.150) | unsupported |
| dot_general_read_into_accum_f64_s256 | — | 8.845 (0.016) | — | 8.802 (0.035) | unsupported |
| dot_general_read_into_accum_cached_f64_s256 | — | 8.848 (0.013) | — | 8.953 (0.073) | unsupported |
| add_strided_read_f64_n1048576 | — | 25.866 (0.068) | — | 12.143 (0.175) | 47.840 (2.085) |
| mul_strided_read_f64_n1048576 | — | 26.173 (0.048) | — | 12.066 (0.106) | 39.698 (0.933) |
| neg_strided_read_f64_n1048576 | — | 15.122 (0.036) | — | 7.690 (0.066) | 39.337 (1.098) |
| exp_strided_read_f64_n1048576 | — | 16.802 (0.023) | — | 8.061 (0.050) | 34.142 (1.161) |
| tanh_strided_read_f64_n1048576 | — | 17.043 (0.022) | — | 8.087 (0.031) | 36.381 (6.645) |
| reduce_sum_strided_read_f64_n1048576 † | — | 35.930 (0.068) (superseded) | — | 13.548 (0.014) (superseded) | 33.544 (0.578) (superseded) |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 36.145 (0.062) | — | 8.959 (0.010) | 39.589 (3.888) |
| reduce_sum_strided_read_strided_axis_f64_n1048576 † | strided_axis | 24.760 (0.032) | — | 13.317 (0.008) | 36.897 (1.188) |
| conj_strided_read_c64_n1048576 | — | 27.300 (0.212) | — | 25.377 (0.269) | 34.877 (1.051) |
| dot_general_batch_f64_s256 † | — | 11.984 (0.018) (superseded) | — | 16.598 (0.025) (superseded) | 51.607 (2.008) (superseded) |
| dot_general_batch_contiguous_axis_f64_s256 † | contiguous_axis | 11.931 (0.018) | 0 | 11.902 (0.010) | 63.882 (0.109) |
| dot_general_batch_strided_axis_f64_s256 † | strided_axis | 29.308 (0.015) | 0 | 17.230 (0.234) | 64.343 (0.402) |
| dot_conj_l0r0_c64_n262144 † | — | 28.214 (0.029) | 0 | 13.021 (0.009) | 39.941 (0.224) |
| einsum_plan_owned_f64_s256 † | — | 10.438 (0.036) | — | 9.175 (0.049) | 33.994 (0.134) |
| einsum_plan_read_f64_s256 † | — | 10.667 (0.053) | — | 9.191 (0.040) | 34.369 (0.154) |
| einsum_plan_strided_read_f64_s256 † | — | 24.455 (0.391) | — | 8.658 (0.043) | 34.621 (3.433) |
| einsum_plan_into_f64_s256 † | — | 6.085 (0.028) | — | 7.963 (0.011) | unsupported |
| einsum_plan_read_into_f64_s256 † | — | 7.308 (0.685) | — | 7.966 (0.009) | unsupported |
| einsum_plan_read_into_accum_f64_s256 † | — | 7.346 (0.026) | — | 9.099 (0.075) | unsupported |
| einsum_plan_strided_read_into_f64_s256 † | — | 20.647 (0.570) | — | 7.841 (0.010) | unsupported |
| einsum_plan_strided_read_into_accum_f64_s256 † | — | 22.682 (0.208) | — | 8.972 (0.040) | unsupported |
| sub_strided_read_f64_n1048576 | — | 26.061 (0.063) | — | 12.192 (0.146) | 43.034 (7.796) |
| div_strided_read_f64_n1048576 | — | 27.538 (0.058) | — | 13.251 (0.266) | 34.738 (0.977) |
| rem_strided_read_f64_n1048576 | — | 27.299 (0.060) | — | 12.191 (0.173) | 34.789 (0.199) |
| pow_strided_read_f64_n1048576 | — | 41.128 (0.038) | — | 29.211 (0.051) | 42.726 (0.331) |
| maximum_strided_read_f64_n1048576 | — | 26.878 (0.060) | — | 12.147 (0.180) | 39.836 (0.455) |
| minimum_strided_read_f64_n1048576 | — | 26.824 (0.082) | — | 12.058 (0.172) | 49.217 (0.254) |
| abs_strided_read_f64_n1048576 | — | 14.981 (0.039) | — | 7.771 (0.067) | 33.944 (0.310) |
| sign_strided_read_f64_n1048576 | — | 15.788 (0.041) | — | 7.640 (0.024) | 40.312 (7.024) |
| expm1_strided_read_f64_n1048576 | — | 18.545 (0.042) | — | 9.672 (0.043) | 34.258 (0.318) |
| log_strided_read_f64_n1048576 | — | 20.036 (0.036) | — | 12.358 (0.035) | 33.237 (0.282) |
| log1p_strided_read_f64_n1048576 | — | 20.134 (0.024) | — | 12.887 (0.038) | 32.987 (0.485) |
| erf_strided_read_f64_n1048576 | — | 21.437 (0.013) | — | 14.242 (0.051) | 51.827 (0.437) |
| sin_strided_read_f64_n1048576 | — | 18.643 (0.035) | — | 10.913 (0.073) | 34.254 (0.183) |
| cos_strided_read_f64_n1048576 | — | 18.872 (0.033) | — | 11.027 (0.053) | 34.181 (0.372) |
| sqrt_strided_read_f64_n1048576 | — | 16.629 (0.013) | — | 7.821 (0.094) | 34.455 (5.141) |
| rsqrt_strided_read_f64_n1048576 | — | 16.270 (0.023) | — | 7.686 (0.053) | 60.720 (8.206) |
| reduce_prod_strided_read_f64_n1048576 † | — | 35.347 (0.062) (superseded) | — | 13.571 (0.023) (superseded) | 45.870 (1.041) (superseded) |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 35.698 (0.031) | — | 9.050 (0.014) | 45.387 (0.667) |
| reduce_prod_strided_read_strided_axis_f64_n1048576 † | strided_axis | 25.529 (0.022) | — | 13.238 (0.012) | 37.152 (4.186) |
| reduce_max_strided_read_f64_n1048576 † | — | 35.961 (0.085) (superseded) | — | 13.619 (0.011) (superseded) | 68.921 (1.266) (superseded) |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 36.368 (0.040) | — | 9.294 (0.016) | 44.670 (0.454) |
| reduce_max_strided_read_strided_axis_f64_n1048576 † | strided_axis | 25.401 (0.022) | — | 13.390 (0.005) | 43.388 (0.193) |
| reduce_min_strided_read_f64_n1048576 † | — | 35.874 (0.075) (superseded) | — | 13.644 (0.011) (superseded) | 65.378 (0.687) (superseded) |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 36.218 (0.066) | — | 9.290 (0.013) | 45.083 (0.261) |
| reduce_min_strided_read_strided_axis_f64_n1048576 † | strided_axis | 25.394 (0.026) | — | 13.405 (0.012) | 43.976 (0.444) |
| reduce_sum_squares_strided_read_f64_n1048576 † | — | 35.788 (0.073) (superseded) | — | 21.325 (0.029) (superseded) | 1391.263 (398.769) (superseded) |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 35.999 (0.043) | — | 17.775 (0.015) | 653.989 (4.100) |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 † | strided_axis | 24.282 (0.034) | — | 21.040 (0.015) | 652.984 (3.136) |

## API-inclusive eager results

These values include eager dispatch through the `EagerTensor` API and any AD bookkeeping or output wrapping performed by the call.

| Case | Layout class | tenferro-cuda-eager | tenferro-cuda-eager launches/op |
| --- | --- | ---: | ---: |
| add_into_f64_n1048576 | — | 13.028 (0.150) | — |
| add_read_into_f64_n1048576 | — | 13.108 (0.195) | — |
| sub_into_f64_n1048576 | — | 13.047 (0.299) | — |
| sub_read_into_f64_n1048576 | — | 13.142 (0.227) | — |
| mul_into_f64_n1048576 | — | 13.190 (0.283) | — |
| mul_read_into_f64_n1048576 | — | 13.044 (0.222) | — |
| div_into_f64_n1048576 | — | 12.956 (0.243) | — |
| div_read_into_f64_n1048576 | — | 12.958 (0.109) | — |
| neg_into_f64_n1048576 | — | 8.591 (0.040) | — |
| neg_read_into_f64_n1048576 | — | 8.635 (0.041) | — |
| conj_into_c64_n1048576 | — | 25.040 (0.154) | — |
| conj_read_into_c64_n1048576 | — | 24.903 (0.177) | — |
| tensordot_f64_n262144 † | — | 28.021 (0.389) | 0 |
| vdot_read_f64_n262144 † | — | unsupported | — |
| norm_squared_read_f64_n262144 † | — | unsupported | — |
| axpby_read_into_accum_f64_n1048576 † | — | unsupported | — |
| dot_general_read_into_f64_s256 | — | unsupported | — |
| dot_general_read_into_accum_f64_s256 | — | unsupported | — |
| dot_general_read_into_accum_cached_f64_s256 | — | unsupported | — |
| add_strided_read_f64_n1048576 | — | 25.970 (0.062) | — |
| mul_strided_read_f64_n1048576 | — | 26.078 (0.106) | — |
| neg_strided_read_f64_n1048576 | — | 15.113 (0.027) | — |
| exp_strided_read_f64_n1048576 | — | 16.776 (0.041) | — |
| tanh_strided_read_f64_n1048576 | — | 17.024 (0.047) | — |
| reduce_sum_strided_read_f64_n1048576 † | — | 35.285 (0.041) (superseded) | — |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 35.440 (0.068) | — |
| reduce_sum_strided_read_strided_axis_f64_n1048576 † | strided_axis | 23.943 (0.024) | — |
| conj_strided_read_c64_n1048576 | — | 27.200 (0.194) | — |
| dot_general_batch_f64_s256 † | — | 12.035 (0.026) (superseded) | — |
| dot_general_batch_contiguous_axis_f64_s256 † | contiguous_axis | 12.538 (0.233) | 0 |
| dot_general_batch_strided_axis_f64_s256 † | strided_axis | 29.007 (0.024) | 0 |
| dot_conj_l0r0_c64_n262144 † | — | 27.920 (0.023) | 0 |
| einsum_plan_owned_f64_s256 † | — | unsupported | — |
| einsum_plan_read_f64_s256 † | — | unsupported | — |
| einsum_plan_strided_read_f64_s256 † | — | unsupported | — |
| einsum_plan_into_f64_s256 † | — | unsupported | — |
| einsum_plan_read_into_f64_s256 † | — | unsupported | — |
| einsum_plan_read_into_accum_f64_s256 † | — | unsupported | — |
| einsum_plan_strided_read_into_f64_s256 † | — | unsupported | — |
| einsum_plan_strided_read_into_accum_f64_s256 † | — | unsupported | — |
| sub_strided_read_f64_n1048576 | — | 25.989 (0.095) | — |
| div_strided_read_f64_n1048576 | — | 27.482 (0.077) | — |
| rem_strided_read_f64_n1048576 | — | 27.249 (0.041) | — |
| pow_strided_read_f64_n1048576 | — | 40.980 (0.067) | — |
| maximum_strided_read_f64_n1048576 | — | 26.779 (0.079) | — |
| minimum_strided_read_f64_n1048576 | — | 26.787 (0.053) | — |
| abs_strided_read_f64_n1048576 | — | 14.959 (0.030) | — |
| sign_strided_read_f64_n1048576 | — | 15.751 (0.027) | — |
| expm1_strided_read_f64_n1048576 | — | 18.583 (0.029) | — |
| log_strided_read_f64_n1048576 | — | 20.042 (0.036) | — |
| log1p_strided_read_f64_n1048576 | — | 20.157 (0.041) | — |
| erf_strided_read_f64_n1048576 | — | 21.412 (0.028) | — |
| sin_strided_read_f64_n1048576 | — | 18.602 (0.031) | — |
| cos_strided_read_f64_n1048576 | — | 18.873 (0.020) | — |
| sqrt_strided_read_f64_n1048576 | — | 16.590 (0.035) | — |
| rsqrt_strided_read_f64_n1048576 | — | 16.202 (0.039) | — |
| reduce_prod_strided_read_f64_n1048576 † | — | 34.941 (0.040) (superseded) | — |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 35.088 (0.059) | — |
| reduce_prod_strided_read_strided_axis_f64_n1048576 † | strided_axis | 24.920 (0.021) | — |
| reduce_max_strided_read_f64_n1048576 † | — | 35.778 (0.091) (superseded) | — |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 35.835 (0.043) | — |
| reduce_max_strided_read_strided_axis_f64_n1048576 † | strided_axis | 25.180 (0.019) | — |
| reduce_min_strided_read_f64_n1048576 † | — | 35.170 (0.043) (superseded) | — |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 35.670 (0.042) | — |
| reduce_min_strided_read_strided_axis_f64_n1048576 † | strided_axis | 25.073 (0.020) | — |
| reduce_sum_squares_strided_read_f64_n1048576 † | — | 35.107 (0.038) (superseded) | — |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 35.483 (0.045) | — |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 † | strided_axis | 23.860 (0.029) | — |

## Sampling

| Case | Backend | Ops/sample | Samples | Median batch ms | Bytes/op | Copy ratio | Verification error/tolerance |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| abs_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.086 | 16777216 | 0.348 | 0 |
| abs_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.249 | 16777216 | 1.521 | 0 |
| abs_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.479 | 16777216 | 0.789 | 0 |
| abs_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.479 | 16777216 | 0.790 | 0 |
| add_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| add_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.389 | 25165824 | 1.460 | 0 |
| add_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.422 | 25165824 | 1.345 | 0 |
| add_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.417 | 25165824 | 1.361 | 0 |
| add_read_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| add_read_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.379 | 25165824 | 1.497 | 0 |
| add_read_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.426 | 25165824 | 1.332 | 0 |
| add_read_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.419 | 25165824 | 1.352 | 0 |
| add_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.531 | 25165824 | 0.371 | 0 |
| add_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.389 | 25165824 | 1.460 | 0 |
| add_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.828 | 25165824 | 0.685 | 0 |
| add_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.831 | 25165824 | 0.683 | 0 |
| axpby_read_into_accum_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No verified single-call scaled Ref update for alpha=0.5/beta=1; public Ref.addupdate has no alpha parameter. |
| axpby_read_into_accum_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.528 | 25165824 | 1.075 | 0 |
| axpby_read_into_accum_f64_n1048576 | tenferro-cuda-direct | 16 | 15 | 2.389 | 25165824 | 0.119 | 0 |
| axpby_read_into_accum_f64_n1048576 | tenferro-cuda-eager | — | — | — | 25165824 | unavailable | No matching public caller-owned accumulating output API; donation is not output reuse. |
| conj_into_c64_n1048576 | jax-cuda | — | — | — | 33554432 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| conj_into_c64_n1048576 | pytorch-cuda | 16 | 15 | 0.406 | 33554432 | 0.932 | 0 |
| conj_into_c64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.402 | 33554432 | 0.940 | 0 |
| conj_into_c64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.401 | 33554432 | 0.944 | 0 |
| conj_read_into_c64_n1048576 | jax-cuda | — | — | — | 33554432 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| conj_read_into_c64_n1048576 | pytorch-cuda | 16 | 15 | 0.404 | 33554432 | 0.936 | 0 |
| conj_read_into_c64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.402 | 33554432 | 0.942 | 0 |
| conj_read_into_c64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.398 | 33554432 | 0.949 | 0 |
| conj_strided_read_c64_n1048576 | jax-cuda | 16 | 15 | 0.558 | 33554432 | 0.678 | 0 |
| conj_strided_read_c64_n1048576 | pytorch-cuda | 16 | 15 | 0.406 | 33554432 | 0.931 | 0 |
| conj_strided_read_c64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.437 | 33554432 | 0.866 | 0 |
| conj_strided_read_c64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.435 | 33554432 | 0.869 | 0 |
| cos_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.094 | 16777216 | 0.346 | 5.905e-08 |
| cos_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.353 | 16777216 | 1.072 | 5.905e-08 |
| cos_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.604 | 16777216 | 0.626 | 5.905e-08 |
| cos_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.604 | 16777216 | 0.626 | 5.905e-08 |
| div_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| div_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.427 | 25165824 | 1.329 | 0 |
| div_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.418 | 25165824 | 1.355 | 0 |
| div_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.415 | 25165824 | 1.368 | 0 |
| div_read_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| div_read_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.423 | 25165824 | 1.341 | 0 |
| div_read_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.416 | 25165824 | 1.363 | 0 |
| div_read_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.415 | 25165824 | 1.368 | 0 |
| div_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.112 | 25165824 | 0.510 | 0 |
| div_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.424 | 25165824 | 1.338 | 0 |
| div_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.881 | 25165824 | 0.644 | 0 |
| div_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.879 | 25165824 | 0.645 | 0 |
| dot_conj_l0r0_c64_n262144 | jax-cuda | 64 | 15 | 2.556 | 8388624 | 0.148 | 1.221e-05 |
| dot_conj_l0r0_c64_n262144 | pytorch-cuda | 256 | 15 | 3.333 | 8388624 | 0.454 | 1.366e-05 |
| dot_conj_l0r0_c64_n262144 | tenferro-cuda-direct | 128 | 15 | 3.611 | 8388624 | 0.209 | 1.212e-05 |
| dot_conj_l0r0_c64_n262144 | tenferro-cuda-eager | 128 | 15 | 3.574 | 8388624 | 0.212 | 1.212e-05 |
| dot_general_batch_contiguous_axis_f64_s256 | jax-cuda | 32 | 15 | 2.044 | 3210240 | 0.035 | 7.958e-07 |
| dot_general_batch_contiguous_axis_f64_s256 | pytorch-cuda | 166 | 15 | 1.976 | 3210240 | 0.190 | 7.958e-07 |
| dot_general_batch_contiguous_axis_f64_s256 | tenferro-cuda-direct | 166 | 15 | 1.981 | 3210240 | 0.190 | 7.958e-07 |
| dot_general_batch_contiguous_axis_f64_s256 | tenferro-cuda-eager | 166 | 15 | 2.081 | 3210240 | 0.180 | 7.958e-07 |
| dot_general_batch_strided_axis_f64_s256 | jax-cuda | 32 | 15 | 2.059 | 3210240 | 0.035 | 7.463e-07 |
| dot_general_batch_strided_axis_f64_s256 | pytorch-cuda | 128 | 15 | 2.205 | 3210240 | 0.131 | 7.463e-07 |
| dot_general_batch_strided_axis_f64_s256 | tenferro-cuda-direct | 128 | 15 | 3.751 | 3210240 | 0.077 | 7.463e-07 |
| dot_general_batch_strided_axis_f64_s256 | tenferro-cuda-eager | 128 | 15 | 3.713 | 3210240 | 0.078 | 7.463e-07 |
| dot_general_read_into_accum_cached_f64_s256 | jax-cuda | — | — | — | 2097152 | unavailable | No matching public caller-owned output API; allocation-returning dot and donation are different contracts. |
| dot_general_read_into_accum_cached_f64_s256 | pytorch-cuda | 256 | 15 | 2.292 | 2097152 | 0.165 | 0 |
| dot_general_read_into_accum_cached_f64_s256 | tenferro-cuda-direct | 256 | 15 | 2.265 | 2097152 | 0.167 | 0 |
| dot_general_read_into_accum_cached_f64_s256 | tenferro-cuda-eager | — | — | — | 2097152 | unavailable | No matching public caller-owned output API; allocation-returning dot and donation are different contracts. |
| dot_general_read_into_accum_f64_s256 | jax-cuda | — | — | — | 2097152 | unavailable | No matching public caller-owned output API; allocation-returning dot and donation are different contracts. |
| dot_general_read_into_accum_f64_s256 | pytorch-cuda | 256 | 15 | 2.253 | 2097152 | 0.168 | 0 |
| dot_general_read_into_accum_f64_s256 | tenferro-cuda-direct | 256 | 15 | 2.264 | 2097152 | 0.167 | 0 |
| dot_general_read_into_accum_f64_s256 | tenferro-cuda-eager | — | — | — | 2097152 | unavailable | No matching public caller-owned output API; allocation-returning dot and donation are different contracts. |
| dot_general_read_into_f64_s256 | jax-cuda | — | — | — | 2097152 | unavailable | No matching public caller-owned output API; allocation-returning dot and donation are different contracts. |
| dot_general_read_into_f64_s256 | pytorch-cuda | 512 | 15 | 4.015 | 2097152 | 0.188 | 0 |
| dot_general_read_into_f64_s256 | tenferro-cuda-direct | 512 | 15 | 3.862 | 2097152 | 0.196 | 0 |
| dot_general_read_into_f64_s256 | tenferro-cuda-eager | — | — | — | 2097152 | unavailable | No matching public caller-owned output API; allocation-returning dot and donation are different contracts. |
| einsum_plan_into_f64_s256 | jax-cuda | — | — | — | 1070080 | unavailable | No matching single public matrix multiplication with caller-owned output; Ref.set(matmul(...)) and donation change the operation. |
| einsum_plan_into_f64_s256 | pytorch-cuda | 256 | 15 | 2.038 | 1070080 | 0.095 | 0 |
| einsum_plan_into_f64_s256 | tenferro-cuda-direct | 498 | 15 | 3.030 | 1070080 | 0.124 | 0 |
| einsum_plan_into_f64_s256 | tenferro-cuda-eager | — | — | — | 1070080 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_owned_f64_s256 | jax-cuda | 64 | 15 | 2.176 | 1070080 | 0.022 | 0 |
| einsum_plan_owned_f64_s256 | pytorch-cuda | 256 | 15 | 2.349 | 1070080 | 0.082 | 0 |
| einsum_plan_owned_f64_s256 | tenferro-cuda-direct | 256 | 15 | 2.672 | 1070080 | 0.072 | 0 |
| einsum_plan_owned_f64_s256 | tenferro-cuda-eager | — | — | — | 1070080 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_read_f64_s256 | jax-cuda | 64 | 15 | 2.200 | 1070080 | 0.022 | 0 |
| einsum_plan_read_f64_s256 | pytorch-cuda | 256 | 15 | 2.353 | 1070080 | 0.082 | 0 |
| einsum_plan_read_f64_s256 | tenferro-cuda-direct | 256 | 15 | 2.731 | 1070080 | 0.071 | 0 |
| einsum_plan_read_f64_s256 | tenferro-cuda-eager | — | — | — | 1070080 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_read_into_accum_f64_s256 | jax-cuda | — | — | — | 1608704 | unavailable | No matching single public matrix multiplication with caller-owned output; Ref.set(matmul(...)) and donation change the operation. |
| einsum_plan_read_into_accum_f64_s256 | pytorch-cuda | 256 | 15 | 2.329 | 1608704 | 0.125 | 0 |
| einsum_plan_read_into_accum_f64_s256 | tenferro-cuda-direct | 498 | 15 | 3.658 | 1608704 | 0.154 | 0 |
| einsum_plan_read_into_accum_f64_s256 | tenferro-cuda-eager | — | — | — | 1608704 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_read_into_f64_s256 | jax-cuda | — | — | — | 1070080 | unavailable | No matching single public matrix multiplication with caller-owned output; Ref.set(matmul(...)) and donation change the operation. |
| einsum_plan_read_into_f64_s256 | pytorch-cuda | 256 | 15 | 2.039 | 1070080 | 0.095 | 0 |
| einsum_plan_read_into_f64_s256 | tenferro-cuda-direct | 498 | 15 | 3.639 | 1070080 | 0.103 | 0 |
| einsum_plan_read_into_f64_s256 | tenferro-cuda-eager | — | — | — | 1070080 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_strided_read_f64_s256 | jax-cuda | 64 | 15 | 2.216 | 1070080 | 0.022 | 0 |
| einsum_plan_strided_read_f64_s256 | pytorch-cuda | 256 | 15 | 2.216 | 1070080 | 0.087 | 0 |
| einsum_plan_strided_read_f64_s256 | tenferro-cuda-direct | 128 | 15 | 3.130 | 1070080 | 0.031 | 0 |
| einsum_plan_strided_read_f64_s256 | tenferro-cuda-eager | — | — | — | 1070080 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_strided_read_into_accum_f64_s256 | jax-cuda | — | — | — | 1608704 | unavailable | No matching single public matrix multiplication with caller-owned output; Ref.set(matmul(...)) and donation change the operation. |
| einsum_plan_strided_read_into_accum_f64_s256 | pytorch-cuda | 256 | 15 | 2.297 | 1608704 | 0.126 | 0 |
| einsum_plan_strided_read_into_accum_f64_s256 | tenferro-cuda-direct | 128 | 15 | 2.903 | 1608704 | 0.050 | 0 |
| einsum_plan_strided_read_into_accum_f64_s256 | tenferro-cuda-eager | — | — | — | 1608704 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_strided_read_into_f64_s256 | jax-cuda | — | — | — | 1070080 | unavailable | No matching single public matrix multiplication with caller-owned output; Ref.set(matmul(...)) and donation change the operation. |
| einsum_plan_strided_read_into_f64_s256 | pytorch-cuda | 256 | 15 | 2.007 | 1070080 | 0.096 | 0 |
| einsum_plan_strided_read_into_f64_s256 | tenferro-cuda-direct | 128 | 15 | 2.643 | 1070080 | 0.037 | 0 |
| einsum_plan_strided_read_into_f64_s256 | tenferro-cuda-eager | — | — | — | 1070080 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| erf_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.658 | 16777216 | 0.228 | 8.536e-08 |
| erf_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.456 | 16777216 | 0.830 | 8.536e-08 |
| erf_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.686 | 16777216 | 0.551 | 8.536e-08 |
| erf_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.685 | 16777216 | 0.552 | 8.536e-08 |
| exp_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.093 | 16777216 | 0.346 | 1.095e-07 |
| exp_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.258 | 16777216 | 1.466 | 1.095e-07 |
| exp_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.538 | 16777216 | 0.703 | 1.095e-07 |
| exp_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.537 | 16777216 | 0.704 | 1.095e-07 |
| expm1_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.096 | 16777216 | 0.345 | 7.39e-08 |
| expm1_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.309 | 16777216 | 1.222 | 7.39e-08 |
| expm1_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.593 | 16777216 | 0.637 | 7.39e-08 |
| expm1_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.595 | 16777216 | 0.636 | 7.39e-08 |
| log1p_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.056 | 16777216 | 0.358 | 1.11e-07 |
| log1p_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.412 | 16777216 | 0.917 | 1.11e-07 |
| log1p_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.644 | 16777216 | 0.587 | 1.11e-07 |
| log1p_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.645 | 16777216 | 0.586 | 1.11e-07 |
| log_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.064 | 16777216 | 0.356 | 4.308e-08 |
| log_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.395 | 16777216 | 0.956 | 4.308e-08 |
| log_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.641 | 16777216 | 0.590 | 4.308e-08 |
| log_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.641 | 16777216 | 0.590 | 4.308e-08 |
| maximum_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.275 | 25165824 | 0.445 | 0 |
| maximum_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.389 | 25165824 | 1.459 | 0 |
| maximum_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.860 | 25165824 | 0.659 | 0 |
| maximum_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.857 | 25165824 | 0.662 | 0 |
| minimum_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.575 | 25165824 | 0.360 | 0 |
| minimum_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.386 | 25165824 | 1.470 | 0 |
| minimum_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.858 | 25165824 | 0.661 | 0 |
| minimum_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.857 | 25165824 | 0.662 | 0 |
| mul_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| mul_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.380 | 25165824 | 1.491 | 0 |
| mul_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.422 | 25165824 | 1.344 | 0 |
| mul_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.422 | 25165824 | 1.344 | 0 |
| mul_read_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| mul_read_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.387 | 25165824 | 1.467 | 0 |
| mul_read_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.418 | 25165824 | 1.358 | 0 |
| mul_read_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.417 | 25165824 | 1.359 | 0 |
| mul_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.270 | 25165824 | 0.446 | 0 |
| mul_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.386 | 25165824 | 1.469 | 0 |
| mul_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.838 | 25165824 | 0.677 | 0 |
| mul_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.835 | 25165824 | 0.680 | 0 |
| neg_into_f64_n1048576 | jax-cuda | — | — | — | 16777216 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| neg_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.244 | 16777216 | 1.550 | 0 |
| neg_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.279 | 16777216 | 1.356 | 0 |
| neg_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.275 | 16777216 | 1.375 | 0 |
| neg_read_into_f64_n1048576 | jax-cuda | — | — | — | 16777216 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| neg_read_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.245 | 16777216 | 1.540 | 0 |
| neg_read_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.278 | 16777216 | 1.360 | 0 |
| neg_read_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.276 | 16777216 | 1.369 | 0 |
| neg_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.259 | 16777216 | 0.300 | 0 |
| neg_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.246 | 16777216 | 1.537 | 0 |
| neg_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.484 | 16777216 | 0.781 | 0 |
| neg_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.484 | 16777216 | 0.782 | 0 |
| norm_squared_read_f64_n262144 | jax-cuda | 64 | 15 | 2.912 | 2097160 | 0.032 | 1.664e-07 |
| norm_squared_read_f64_n262144 | pytorch-cuda | 256 | 15 | 2.450 | 2097160 | 0.154 | 1.664e-07 |
| norm_squared_read_f64_n262144 | tenferro-cuda-direct | 256 | 15 | 2.791 | 2097160 | 0.135 | 1.664e-07 |
| norm_squared_read_f64_n262144 | tenferro-cuda-eager | — | — | — | 2097160 | unavailable | No matching immediate EagerSession reduction method; the direct BackendSession API is measured separately. |
| pow_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.367 | 25165824 | 0.415 | 1.48e-07 |
| pow_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.935 | 25165824 | 0.607 | 1.48e-07 |
| pow_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 1.316 | 25165824 | 0.431 | 1.48e-07 |
| pow_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 1.311 | 25165824 | 0.433 | 1.48e-07 |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | 64 | 15 | 2.859 | 8392704 | 0.132 | 0 |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 2.379 | 8392704 | 0.636 | 0 |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 2.328 | 8392704 | 0.163 | 0 |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 2.293 | 8392704 | 0.165 | 0 |
| reduce_max_strided_read_strided_axis_f64_n1048576 | jax-cuda | 64 | 15 | 2.777 | 8392704 | 0.136 | 0 |
| reduce_max_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.428 | 8392704 | 0.441 | 0 |
| reduce_max_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 3.251 | 8392704 | 0.233 | 0 |
| reduce_max_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 3.223 | 8392704 | 0.235 | 0 |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | 64 | 15 | 2.885 | 8392704 | 0.131 | 0 |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 2.378 | 8392704 | 0.636 | 0 |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 2.318 | 8392704 | 0.163 | 0 |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 2.283 | 8392704 | 0.166 | 0 |
| reduce_min_strided_read_strided_axis_f64_n1048576 | jax-cuda | 64 | 15 | 2.814 | 8392704 | 0.134 | 0 |
| reduce_min_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.432 | 8392704 | 0.441 | 0 |
| reduce_min_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 3.250 | 8392704 | 0.233 | 0 |
| reduce_min_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 3.209 | 8392704 | 0.236 | 0 |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | 64 | 15 | 2.905 | 8392704 | 0.130 | 4.995e-06 |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 2.317 | 8392704 | 0.653 | 4.995e-06 |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 2.285 | 8392704 | 0.166 | 4.661e-06 |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 2.246 | 8392704 | 0.168 | 4.661e-06 |
| reduce_prod_strided_read_strided_axis_f64_n1048576 | jax-cuda | 64 | 15 | 2.378 | 8392704 | 0.159 | 4.438e-06 |
| reduce_prod_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.389 | 8392704 | 0.447 | 4.106e-06 |
| reduce_prod_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 3.268 | 8392704 | 0.232 | 4.661e-06 |
| reduce_prod_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 3.190 | 8392704 | 0.237 | 4.661e-06 |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | 4 | 15 | 2.616 | 8392704 | 0.009 | 3.311e-07 |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | 128 | 15 | 2.275 | 8392704 | 0.333 | 3.309e-07 |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 2.304 | 8392704 | 0.164 | 3.312e-07 |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 2.271 | 8392704 | 0.167 | 3.312e-07 |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 | jax-cuda | 4 | 15 | 2.612 | 8392704 | 0.009 | 3.311e-07 |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | 128 | 15 | 2.693 | 8392704 | 0.281 | 3.309e-07 |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 3.108 | 8392704 | 0.243 | 3.312e-07 |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 3.054 | 8392704 | 0.248 | 3.312e-07 |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | 64 | 15 | 2.534 | 8392704 | 0.149 | 7.159e-06 |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 2.294 | 8392704 | 0.660 | 3.253e-06 |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 2.313 | 8392704 | 0.164 | 4.724e-06 |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 2.268 | 8392704 | 0.167 | 4.724e-06 |
| reduce_sum_strided_read_strided_axis_f64_n1048576 | jax-cuda | 64 | 15 | 2.361 | 8392704 | 0.160 | 5.662e-06 |
| reduce_sum_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.409 | 8392704 | 0.444 | 5.935e-06 |
| reduce_sum_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 3.169 | 8392704 | 0.239 | 5.971e-06 |
| reduce_sum_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 3.065 | 8392704 | 0.247 | 5.971e-06 |
| rem_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.113 | 25165824 | 0.510 | 0 |
| rem_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.390 | 25165824 | 1.454 | 0 |
| rem_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.874 | 25165824 | 0.649 | 0 |
| rem_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.872 | 25165824 | 0.650 | 0 |
| rsqrt_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.943 | 16777216 | 0.195 | 6.504e-08 |
| rsqrt_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.246 | 16777216 | 1.537 | 6.504e-08 |
| rsqrt_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.521 | 16777216 | 0.726 | 6.504e-08 |
| rsqrt_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.518 | 16777216 | 0.729 | 6.504e-08 |
| sign_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.290 | 16777216 | 0.293 | 0 |
| sign_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.244 | 16777216 | 1.547 | 0 |
| sign_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.505 | 16777216 | 0.748 | 0 |
| sign_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.504 | 16777216 | 0.750 | 0 |
| sin_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.096 | 16777216 | 0.345 | 4.153e-08 |
| sin_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.349 | 16777216 | 1.083 | 4.153e-08 |
| sin_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.597 | 16777216 | 0.634 | 4.153e-08 |
| sin_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.595 | 16777216 | 0.635 | 4.153e-08 |
| sqrt_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.103 | 16777216 | 0.343 | 0 |
| sqrt_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.250 | 16777216 | 1.511 | 0 |
| sqrt_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.532 | 16777216 | 0.711 | 0 |
| sqrt_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.531 | 16777216 | 0.712 | 0 |
| sub_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| sub_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.369 | 25165824 | 1.536 | 0 |
| sub_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.425 | 25165824 | 1.334 | 0 |
| sub_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.418 | 25165824 | 1.359 | 0 |
| sub_read_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| sub_read_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.373 | 25165824 | 1.519 | 0 |
| sub_read_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.424 | 25165824 | 1.339 | 0 |
| sub_read_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.421 | 25165824 | 1.349 | 0 |
| sub_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.377 | 25165824 | 0.412 | 0 |
| sub_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.390 | 25165824 | 1.454 | 0 |
| sub_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.834 | 25165824 | 0.680 | 0 |
| sub_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.832 | 25165824 | 0.682 | 0 |
| tanh_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.164 | 16777216 | 0.325 | 4.437e-08 |
| tanh_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.259 | 16777216 | 1.461 | 4.437e-08 |
| tanh_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.545 | 16777216 | 0.693 | 4.437e-08 |
| tanh_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.545 | 16777216 | 0.694 | 4.437e-08 |
| tensordot_f64_n262144 | jax-cuda | 32 | 15 | 3.287 | 6291456 | 0.043 | 6.714e-06 |
| tensordot_f64_n262144 | pytorch-cuda | 128 | 15 | 3.205 | 6291456 | 0.177 | 6.714e-06 |
| tensordot_f64_n262144 | tenferro-cuda-direct | 128 | 15 | 3.606 | 6291456 | 0.157 | 6.714e-06 |
| tensordot_f64_n262144 | tenferro-cuda-eager | 128 | 15 | 3.587 | 6291456 | 0.158 | 6.714e-06 |
| vdot_read_f64_n262144 | jax-cuda | 64 | 15 | 2.958 | 4194312 | 0.064 | 2.995e-06 |
| vdot_read_f64_n262144 | pytorch-cuda | 256 | 15 | 2.555 | 4194312 | 0.296 | 2.995e-06 |
| vdot_read_f64_n262144 | tenferro-cuda-direct | 256 | 15 | 2.929 | 4194312 | 0.258 | 2.995e-06 |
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
suite_file: /home/shinaoka/work/p43.3/tenferro-benchmark/data/results/nvidia-gpu/gpu/routine_selection/20261217_205658/gpu_reuse_contraction.yaml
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
  - 0.094183
  - 0.090523
  - 0.095783
  - 0.096433
  - 0.092473
  - 0.096583
  - 0.096403
  - 0.092803
  - 0.095063
  - 0.095274
  - 0.094083
  - 0.094533
  - 0.094113
  - 0.095123
  - 0.094403
  median_ms: 0.094533
  bytes_per_second: 1419797615647.4458
  torch_version: 2.11.0+cu128
  cuda_version: '12.8'
  timestamp: '2026-12-17T21:02:04.851343+00:00'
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
    /home/shinaoka/work/p43.3/tenferro-benchmark/scripts/benchmark_gpu_public_api.py: cc2ff6a800ce0a232d944dcbafedf2f9c4e42f1c8638657bbb8d4100ca67480d
    /home/shinaoka/work/p43.3/tenferro-benchmark/scripts/gpu_public_api_ops.py: b6f23e5407b1305bbf6bc5ec651dadc0106c99d6bd7adb59399ab638b61ce36e
    scripts/run_gpu_public_api.sh: b6e863eb405813766614d960a06b65d7469886a3c047519654ba8a27f66b3662
    data/results/nvidia-gpu/gpu/reuse_contraction/20261217_205658/fixtures/manifest.json: 3841a81a9dc8ce2120d898fb61ad0dc07fea9f4a4e1ee0c878bfc89ad05f4ef4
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
        finished_at: '2026-12-17T21:02:47Z'
      pytorch-cuda:
        arm: pytorch-cuda
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-17T21:02:35Z'
      tenferro-cuda-direct:
        arm: tenferro-cuda-direct
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-17T21:02:20Z'
      tenferro-cuda-eager:
        arm: tenferro-cuda-eager
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-17T21:02:28Z'
  compile:
    case_wall_seconds: 35.579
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
| add_into_f64_n1048576 | tenferro-cuda-direct | add_into_f64_n1048576 untimed 360.0 ms is 5689% of the 6.3 ms timed region (budget 20%) |
| add_read_into_f64_n1048576 | tenferro-cuda-direct | add_read_into_f64_n1048576 untimed 290.0 ms is 4547% of the 6.4 ms timed region (budget 20%) |
| sub_into_f64_n1048576 | tenferro-cuda-direct | sub_into_f64_n1048576 untimed 291.3 ms is 4568% of the 6.4 ms timed region (budget 20%) |
| sub_read_into_f64_n1048576 | tenferro-cuda-direct | sub_read_into_f64_n1048576 untimed 279.9 ms is 4402% of the 6.4 ms timed region (budget 20%) |
| mul_into_f64_n1048576 | tenferro-cuda-direct | mul_into_f64_n1048576 untimed 277.7 ms is 4372% of the 6.4 ms timed region (budget 20%) |
| mul_read_into_f64_n1048576 | tenferro-cuda-direct | mul_read_into_f64_n1048576 untimed 278.3 ms is 4422% of the 6.3 ms timed region (budget 20%) |
| div_into_f64_n1048576 | tenferro-cuda-direct | div_into_f64_n1048576 untimed 278.3 ms is 4403% of the 6.3 ms timed region (budget 20%) |
| div_read_into_f64_n1048576 | tenferro-cuda-direct | div_read_into_f64_n1048576 untimed 295.2 ms is 4707% of the 6.3 ms timed region (budget 20%) |
| neg_into_f64_n1048576 | tenferro-cuda-direct | neg_into_f64_n1048576 untimed 282.1 ms is 6744% of the 4.2 ms timed region (budget 20%) |
| neg_read_into_f64_n1048576 | tenferro-cuda-direct | neg_read_into_f64_n1048576 untimed 278.7 ms is 6671% of the 4.2 ms timed region (budget 20%) |
| conj_into_c64_n1048576 | tenferro-cuda-direct | conj_into_c64_n1048576 untimed 289.9 ms is 4811% of the 6.0 ms timed region (budget 20%) |
| conj_read_into_c64_n1048576 | tenferro-cuda-direct | conj_read_into_c64_n1048576 untimed 283.1 ms is 4699% of the 6.0 ms timed region (budget 20%) |
| tensordot_f64_n262144 | tenferro-cuda-direct | tensordot_f64_n262144 untimed 2016.2 ms is 3709% of the 54.4 ms timed region (budget 20%) |
| vdot_read_f64_n262144 | tenferro-cuda-direct | vdot_read_f64_n262144 untimed 17.0 ms is 39% of the 43.9 ms timed region (budget 20%) |
| norm_squared_read_f64_n262144 | tenferro-cuda-direct | norm_squared_read_f64_n262144 untimed 10.9 ms is 26% of the 42.0 ms timed region (budget 20%) |
| axpby_read_into_accum_f64_n1048576 | tenferro-cuda-direct | axpby_read_into_accum_f64_n1048576 untimed 338.0 ms is 941% of the 35.9 ms timed region (budget 20%) |
| dot_general_read_into_f64_s256 | tenferro-cuda-direct | dot_general_read_into_f64_s256 untimed 228.4 ms is 394% of the 58.0 ms timed region (budget 20%) |
| dot_general_read_into_accum_f64_s256 | tenferro-cuda-direct | dot_general_read_into_accum_f64_s256 untimed 210.4 ms is 618% of the 34.0 ms timed region (budget 20%) |
| dot_general_read_into_accum_cached_f64_s256 | tenferro-cuda-direct | dot_general_read_into_accum_cached_f64_s256 untimed 209.7 ms is 617% of the 34.0 ms timed region (budget 20%) |
| add_strided_read_f64_n1048576 | tenferro-cuda-direct | add_strided_read_f64_n1048576 untimed 88.4 ms is 712% of the 12.4 ms timed region (budget 20%) |
| mul_strided_read_f64_n1048576 | tenferro-cuda-direct | mul_strided_read_f64_n1048576 untimed 91.9 ms is 732% of the 12.6 ms timed region (budget 20%) |
| neg_strided_read_f64_n1048576 | tenferro-cuda-direct | neg_strided_read_f64_n1048576 untimed 73.7 ms is 1014% of the 7.3 ms timed region (budget 20%) |
| exp_strided_read_f64_n1048576 | tenferro-cuda-direct | exp_strided_read_f64_n1048576 untimed 73.7 ms is 914% of the 8.1 ms timed region (budget 20%) |
| tanh_strided_read_f64_n1048576 | tenferro-cuda-direct | tanh_strided_read_f64_n1048576 untimed 75.6 ms is 924% of the 8.2 ms timed region (budget 20%) |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_sum_strided_read_contiguous_axis_f64_n1048576 untimed 16.2 ms is 47% of the 34.7 ms timed region (budget 20%) |
| reduce_sum_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_sum_strided_read_strided_axis_f64_n1048576 untimed 22.7 ms is 48% of the 47.6 ms timed region (budget 20%) |
| conj_strided_read_c64_n1048576 | tenferro-cuda-direct | conj_strided_read_c64_n1048576 untimed 109.0 ms is 1660% of the 6.6 ms timed region (budget 20%) |
| dot_general_batch_contiguous_axis_f64_s256 | tenferro-cuda-direct | dot_general_batch_contiguous_axis_f64_s256 untimed 23.5 ms is 79% of the 29.8 ms timed region (budget 20%) |
| dot_general_batch_strided_axis_f64_s256 | tenferro-cuda-direct | dot_general_batch_strided_axis_f64_s256 untimed 24.0 ms is 43% of the 56.3 ms timed region (budget 20%) |
| dot_conj_l0r0_c64_n262144 | tenferro-cuda-direct | dot_conj_l0r0_c64_n262144 untimed 18.7 ms is 35% of the 54.2 ms timed region (budget 20%) |
| einsum_plan_owned_f64_s256 | tenferro-cuda-direct | einsum_plan_owned_f64_s256 untimed 12.6 ms is 31% of the 40.1 ms timed region (budget 20%) |
| einsum_plan_read_f64_s256 | tenferro-cuda-direct | einsum_plan_read_f64_s256 untimed 12.2 ms is 30% of the 41.2 ms timed region (budget 20%) |
| einsum_plan_strided_read_f64_s256 | tenferro-cuda-direct | einsum_plan_strided_read_f64_s256 untimed 12.2 ms is 26% of the 46.8 ms timed region (budget 20%) |
| einsum_plan_into_f64_s256 | tenferro-cuda-direct | einsum_plan_into_f64_s256 untimed 336.4 ms is 740% of the 45.5 ms timed region (budget 20%) |
| einsum_plan_read_into_f64_s256 | tenferro-cuda-direct | einsum_plan_read_into_f64_s256 untimed 329.8 ms is 628% of the 52.6 ms timed region (budget 20%) |
| einsum_plan_read_into_accum_f64_s256 | tenferro-cuda-direct | einsum_plan_read_into_accum_f64_s256 untimed 365.5 ms is 661% of the 55.3 ms timed region (budget 20%) |
| einsum_plan_strided_read_into_f64_s256 | tenferro-cuda-direct | einsum_plan_strided_read_into_f64_s256 untimed 332.4 ms is 832% of the 40.0 ms timed region (budget 20%) |
| einsum_plan_strided_read_into_accum_f64_s256 | tenferro-cuda-direct | einsum_plan_strided_read_into_accum_f64_s256 untimed 341.9 ms is 788% of the 43.4 ms timed region (budget 20%) |
| sub_strided_read_f64_n1048576 | tenferro-cuda-direct | sub_strided_read_f64_n1048576 untimed 86.0 ms is 688% of the 12.5 ms timed region (budget 20%) |
| div_strided_read_f64_n1048576 | tenferro-cuda-direct | div_strided_read_f64_n1048576 untimed 88.0 ms is 666% of the 13.2 ms timed region (budget 20%) |
| rem_strided_read_f64_n1048576 | tenferro-cuda-direct | rem_strided_read_f64_n1048576 untimed 92.0 ms is 702% of the 13.1 ms timed region (budget 20%) |
| pow_strided_read_f64_n1048576 | tenferro-cuda-direct | pow_strided_read_f64_n1048576 untimed 93.9 ms is 474% of the 19.8 ms timed region (budget 20%) |
| maximum_strided_read_f64_n1048576 | tenferro-cuda-direct | maximum_strided_read_f64_n1048576 untimed 87.0 ms is 674% of the 12.9 ms timed region (budget 20%) |
| minimum_strided_read_f64_n1048576 | tenferro-cuda-direct | minimum_strided_read_f64_n1048576 untimed 87.5 ms is 679% of the 12.9 ms timed region (budget 20%) |
| abs_strided_read_f64_n1048576 | tenferro-cuda-direct | abs_strided_read_f64_n1048576 untimed 73.8 ms is 1027% of the 7.2 ms timed region (budget 20%) |
| sign_strided_read_f64_n1048576 | tenferro-cuda-direct | sign_strided_read_f64_n1048576 untimed 78.8 ms is 1041% of the 7.6 ms timed region (budget 20%) |
| expm1_strided_read_f64_n1048576 | tenferro-cuda-direct | expm1_strided_read_f64_n1048576 untimed 84.8 ms is 953% of the 8.9 ms timed region (budget 20%) |
| log_strided_read_f64_n1048576 | tenferro-cuda-direct | log_strided_read_f64_n1048576 untimed 78.7 ms is 818% of the 9.6 ms timed region (budget 20%) |
| log1p_strided_read_f64_n1048576 | tenferro-cuda-direct | log1p_strided_read_f64_n1048576 untimed 93.7 ms is 969% of the 9.7 ms timed region (budget 20%) |
| erf_strided_read_f64_n1048576 | tenferro-cuda-direct | erf_strided_read_f64_n1048576 untimed 98.7 ms is 959% of the 10.3 ms timed region (budget 20%) |
| sin_strided_read_f64_n1048576 | tenferro-cuda-direct | sin_strided_read_f64_n1048576 untimed 80.1 ms is 895% of the 9.0 ms timed region (budget 20%) |
| cos_strided_read_f64_n1048576 | tenferro-cuda-direct | cos_strided_read_f64_n1048576 untimed 78.9 ms is 871% of the 9.1 ms timed region (budget 20%) |
| sqrt_strided_read_f64_n1048576 | tenferro-cuda-direct | sqrt_strided_read_f64_n1048576 untimed 78.3 ms is 981% of the 8.0 ms timed region (budget 20%) |
| rsqrt_strided_read_f64_n1048576 | tenferro-cuda-direct | rsqrt_strided_read_f64_n1048576 untimed 94.6 ms is 1212% of the 7.8 ms timed region (budget 20%) |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_prod_strided_read_contiguous_axis_f64_n1048576 untimed 16.1 ms is 47% of the 34.3 ms timed region (budget 20%) |
| reduce_prod_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_prod_strided_read_strided_axis_f64_n1048576 untimed 21.7 ms is 44% of the 49.0 ms timed region (budget 20%) |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_max_strided_read_contiguous_axis_f64_n1048576 untimed 14.4 ms is 41% of the 34.9 ms timed region (budget 20%) |
| reduce_max_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_max_strided_read_strided_axis_f64_n1048576 untimed 22.0 ms is 45% of the 48.8 ms timed region (budget 20%) |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_min_strided_read_contiguous_axis_f64_n1048576 untimed 15.8 ms is 45% of the 34.8 ms timed region (budget 20%) |
| reduce_min_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_min_strided_read_strided_axis_f64_n1048576 untimed 21.3 ms is 44% of the 48.8 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 untimed 14.3 ms is 41% of the 34.6 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_sum_squares_strided_read_strided_axis_f64_n1048576 untimed 21.3 ms is 46% of the 46.7 ms timed region (budget 20%) |
| add_into_f64_n1048576 | tenferro-cuda-eager | add_into_f64_n1048576 untimed 354.0 ms is 5679% of the 6.2 ms timed region (budget 20%) |
| add_read_into_f64_n1048576 | tenferro-cuda-eager | add_read_into_f64_n1048576 untimed 289.3 ms is 4607% of the 6.3 ms timed region (budget 20%) |
| sub_into_f64_n1048576 | tenferro-cuda-eager | sub_into_f64_n1048576 untimed 278.3 ms is 4425% of the 6.3 ms timed region (budget 20%) |
| sub_read_into_f64_n1048576 | tenferro-cuda-eager | sub_read_into_f64_n1048576 untimed 280.9 ms is 4468% of the 6.3 ms timed region (budget 20%) |
| mul_into_f64_n1048576 | tenferro-cuda-eager | mul_into_f64_n1048576 untimed 281.2 ms is 4429% of the 6.3 ms timed region (budget 20%) |
| mul_read_into_f64_n1048576 | tenferro-cuda-eager | mul_read_into_f64_n1048576 untimed 282.4 ms is 4513% of the 6.3 ms timed region (budget 20%) |
| div_into_f64_n1048576 | tenferro-cuda-eager | div_into_f64_n1048576 untimed 279.5 ms is 4483% of the 6.2 ms timed region (budget 20%) |
| div_read_into_f64_n1048576 | tenferro-cuda-eager | div_read_into_f64_n1048576 untimed 288.4 ms is 4626% of the 6.2 ms timed region (budget 20%) |
| neg_into_f64_n1048576 | tenferro-cuda-eager | neg_into_f64_n1048576 untimed 278.2 ms is 6737% of the 4.1 ms timed region (budget 20%) |
| neg_read_into_f64_n1048576 | tenferro-cuda-eager | neg_read_into_f64_n1048576 untimed 275.7 ms is 6652% of the 4.1 ms timed region (budget 20%) |
| conj_into_c64_n1048576 | tenferro-cuda-eager | conj_into_c64_n1048576 untimed 291.1 ms is 4848% of the 6.0 ms timed region (budget 20%) |
| conj_read_into_c64_n1048576 | tenferro-cuda-eager | conj_read_into_c64_n1048576 untimed 280.7 ms is 4700% of the 6.0 ms timed region (budget 20%) |
| tensordot_f64_n262144 | tenferro-cuda-eager | tensordot_f64_n262144 untimed 2021.8 ms is 3734% of the 54.2 ms timed region (budget 20%) |
| add_strided_read_f64_n1048576 | tenferro-cuda-eager | add_strided_read_f64_n1048576 untimed 71.7 ms is 575% of the 12.5 ms timed region (budget 20%) |
| mul_strided_read_f64_n1048576 | tenferro-cuda-eager | mul_strided_read_f64_n1048576 untimed 75.0 ms is 599% of the 12.5 ms timed region (budget 20%) |
| neg_strided_read_f64_n1048576 | tenferro-cuda-eager | neg_strided_read_f64_n1048576 untimed 68.6 ms is 946% of the 7.3 ms timed region (budget 20%) |
| exp_strided_read_f64_n1048576 | tenferro-cuda-eager | exp_strided_read_f64_n1048576 untimed 59.8 ms is 742% of the 8.1 ms timed region (budget 20%) |
| tanh_strided_read_f64_n1048576 | tenferro-cuda-eager | tanh_strided_read_f64_n1048576 untimed 63.6 ms is 778% of the 8.2 ms timed region (budget 20%) |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_sum_strided_read_contiguous_axis_f64_n1048576 untimed 10.4 ms is 31% of the 34.0 ms timed region (budget 20%) |
| reduce_sum_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_sum_strided_read_strided_axis_f64_n1048576 untimed 15.4 ms is 33% of the 46.0 ms timed region (budget 20%) |
| conj_strided_read_c64_n1048576 | tenferro-cuda-eager | conj_strided_read_c64_n1048576 untimed 68.9 ms is 1055% of the 6.5 ms timed region (budget 20%) |
| dot_general_batch_contiguous_axis_f64_s256 | tenferro-cuda-eager | dot_general_batch_contiguous_axis_f64_s256 untimed 19.1 ms is 61% of the 31.5 ms timed region (budget 20%) |
| dot_general_batch_strided_axis_f64_s256 | tenferro-cuda-eager | dot_general_batch_strided_axis_f64_s256 untimed 14.7 ms is 26% of the 55.7 ms timed region (budget 20%) |
| dot_conj_l0r0_c64_n262144 | tenferro-cuda-eager | dot_conj_l0r0_c64_n262144 untimed 11.4 ms is 21% of the 53.9 ms timed region (budget 20%) |
| sub_strided_read_f64_n1048576 | tenferro-cuda-eager | sub_strided_read_f64_n1048576 untimed 76.3 ms is 612% of the 12.5 ms timed region (budget 20%) |
| div_strided_read_f64_n1048576 | tenferro-cuda-eager | div_strided_read_f64_n1048576 untimed 77.3 ms is 586% of the 13.2 ms timed region (budget 20%) |
| rem_strided_read_f64_n1048576 | tenferro-cuda-eager | rem_strided_read_f64_n1048576 untimed 78.9 ms is 603% of the 13.1 ms timed region (budget 20%) |
| pow_strided_read_f64_n1048576 | tenferro-cuda-eager | pow_strided_read_f64_n1048576 untimed 78.7 ms is 400% of the 19.7 ms timed region (budget 20%) |
| maximum_strided_read_f64_n1048576 | tenferro-cuda-eager | maximum_strided_read_f64_n1048576 untimed 82.3 ms is 640% of the 12.9 ms timed region (budget 20%) |
| minimum_strided_read_f64_n1048576 | tenferro-cuda-eager | minimum_strided_read_f64_n1048576 untimed 76.9 ms is 598% of the 12.9 ms timed region (budget 20%) |
| abs_strided_read_f64_n1048576 | tenferro-cuda-eager | abs_strided_read_f64_n1048576 untimed 67.8 ms is 944% of the 7.2 ms timed region (budget 20%) |
| sign_strided_read_f64_n1048576 | tenferro-cuda-eager | sign_strided_read_f64_n1048576 untimed 55.7 ms is 736% of the 7.6 ms timed region (budget 20%) |
| expm1_strided_read_f64_n1048576 | tenferro-cuda-eager | expm1_strided_read_f64_n1048576 untimed 59.2 ms is 657% of the 9.0 ms timed region (budget 20%) |
| log_strided_read_f64_n1048576 | tenferro-cuda-eager | log_strided_read_f64_n1048576 untimed 56.8 ms is 590% of the 9.6 ms timed region (budget 20%) |
| log1p_strided_read_f64_n1048576 | tenferro-cuda-eager | log1p_strided_read_f64_n1048576 untimed 67.8 ms is 694% of the 9.8 ms timed region (budget 20%) |
| erf_strided_read_f64_n1048576 | tenferro-cuda-eager | erf_strided_read_f64_n1048576 untimed 75.9 ms is 739% of the 10.3 ms timed region (budget 20%) |
| sin_strided_read_f64_n1048576 | tenferro-cuda-eager | sin_strided_read_f64_n1048576 untimed 57.2 ms is 641% of the 8.9 ms timed region (budget 20%) |
| cos_strided_read_f64_n1048576 | tenferro-cuda-eager | cos_strided_read_f64_n1048576 untimed 56.5 ms is 624% of the 9.1 ms timed region (budget 20%) |
| sqrt_strided_read_f64_n1048576 | tenferro-cuda-eager | sqrt_strided_read_f64_n1048576 untimed 56.2 ms is 697% of the 8.1 ms timed region (budget 20%) |
| rsqrt_strided_read_f64_n1048576 | tenferro-cuda-eager | rsqrt_strided_read_f64_n1048576 untimed 68.7 ms is 883% of the 7.8 ms timed region (budget 20%) |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_prod_strided_read_contiguous_axis_f64_n1048576 untimed 7.7 ms is 23% of the 33.7 ms timed region (budget 20%) |
| reduce_prod_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_prod_strided_read_strided_axis_f64_n1048576 untimed 15.1 ms is 32% of the 47.9 ms timed region (budget 20%) |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_max_strided_read_contiguous_axis_f64_n1048576 untimed 7.6 ms is 22% of the 34.4 ms timed region (budget 20%) |
| reduce_max_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_max_strided_read_strided_axis_f64_n1048576 untimed 14.9 ms is 31% of the 48.4 ms timed region (budget 20%) |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_min_strided_read_contiguous_axis_f64_n1048576 untimed 7.6 ms is 22% of the 34.2 ms timed region (budget 20%) |
| reduce_min_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_min_strided_read_strided_axis_f64_n1048576 untimed 14.9 ms is 31% of the 48.1 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 untimed 7.5 ms is 22% of the 34.1 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_sum_squares_strided_read_strided_axis_f64_n1048576 untimed 14.8 ms is 32% of the 45.8 ms timed region (budget 20%) |
| add_into_f64_n1048576 | pytorch-cuda | add_into_f64_n1048576 untimed 333.3 ms is 5697% of the 5.8 ms timed region (budget 20%) |
| add_read_into_f64_n1048576 | pytorch-cuda | add_read_into_f64_n1048576 untimed 65.2 ms is 1148% of the 5.7 ms timed region (budget 20%) |
| sub_into_f64_n1048576 | pytorch-cuda | sub_into_f64_n1048576 untimed 56.5 ms is 1019% of the 5.5 ms timed region (budget 20%) |
| sub_read_into_f64_n1048576 | pytorch-cuda | sub_read_into_f64_n1048576 untimed 55.1 ms is 984% of the 5.6 ms timed region (budget 20%) |
| mul_into_f64_n1048576 | pytorch-cuda | mul_into_f64_n1048576 untimed 59.5 ms is 1047% of the 5.7 ms timed region (budget 20%) |
| mul_read_into_f64_n1048576 | pytorch-cuda | mul_read_into_f64_n1048576 untimed 52.6 ms is 893% of the 5.9 ms timed region (budget 20%) |
| div_into_f64_n1048576 | pytorch-cuda | div_into_f64_n1048576 untimed 57.0 ms is 892% of the 6.4 ms timed region (budget 20%) |
| div_read_into_f64_n1048576 | pytorch-cuda | div_read_into_f64_n1048576 untimed 54.7 ms is 850% of the 6.4 ms timed region (budget 20%) |
| neg_into_f64_n1048576 | pytorch-cuda | neg_into_f64_n1048576 untimed 65.7 ms is 1799% of the 3.7 ms timed region (budget 20%) |
| neg_read_into_f64_n1048576 | pytorch-cuda | neg_read_into_f64_n1048576 untimed 59.7 ms is 1623% of the 3.7 ms timed region (budget 20%) |
| conj_into_c64_n1048576 | pytorch-cuda | conj_into_c64_n1048576 untimed 82.2 ms is 1354% of the 6.1 ms timed region (budget 20%) |
| conj_read_into_c64_n1048576 | pytorch-cuda | conj_read_into_c64_n1048576 untimed 72.2 ms is 1193% of the 6.0 ms timed region (budget 20%) |
| tensordot_f64_n262144 | pytorch-cuda | tensordot_f64_n262144 untimed 63.4 ms is 131% of the 48.4 ms timed region (budget 20%) |
| vdot_read_f64_n262144 | pytorch-cuda | vdot_read_f64_n262144 untimed 8.9 ms is 23% of the 38.2 ms timed region (budget 20%) |
| norm_squared_read_f64_n262144 | pytorch-cuda | norm_squared_read_f64_n262144 untimed 7.4 ms is 20% of the 36.8 ms timed region (budget 20%) |
| axpby_read_into_accum_f64_n1048576 | pytorch-cuda | axpby_read_into_accum_f64_n1048576 untimed 68.6 ms is 866% of the 7.9 ms timed region (budget 20%) |
| dot_general_read_into_f64_s256 | pytorch-cuda | dot_general_read_into_f64_s256 untimed 27.3 ms is 46% of the 60.0 ms timed region (budget 20%) |
| dot_general_read_into_accum_f64_s256 | pytorch-cuda | dot_general_read_into_accum_f64_s256 untimed 42.4 ms is 124% of the 34.2 ms timed region (budget 20%) |
| dot_general_read_into_accum_cached_f64_s256 | pytorch-cuda | dot_general_read_into_accum_cached_f64_s256 untimed 30.7 ms is 89% of the 34.4 ms timed region (budget 20%) |
| add_strided_read_f64_n1048576 | pytorch-cuda | add_strided_read_f64_n1048576 untimed 84.3 ms is 1450% of the 5.8 ms timed region (budget 20%) |
| mul_strided_read_f64_n1048576 | pytorch-cuda | mul_strided_read_f64_n1048576 untimed 80.0 ms is 1378% of the 5.8 ms timed region (budget 20%) |
| neg_strided_read_f64_n1048576 | pytorch-cuda | neg_strided_read_f64_n1048576 untimed 63.3 ms is 1712% of the 3.7 ms timed region (budget 20%) |
| exp_strided_read_f64_n1048576 | pytorch-cuda | exp_strided_read_f64_n1048576 untimed 85.4 ms is 2208% of the 3.9 ms timed region (budget 20%) |
| tanh_strided_read_f64_n1048576 | pytorch-cuda | tanh_strided_read_f64_n1048576 untimed 65.9 ms is 1699% of the 3.9 ms timed region (budget 20%) |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_sum_strided_read_contiguous_axis_f64_n1048576 untimed 30.4 ms is 88% of the 34.4 ms timed region (budget 20%) |
| reduce_sum_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | reduce_sum_strided_read_strided_axis_f64_n1048576 untimed 23.8 ms is 47% of the 51.1 ms timed region (budget 20%) |
| conj_strided_read_c64_n1048576 | pytorch-cuda | conj_strided_read_c64_n1048576 untimed 144.3 ms is 2371% of the 6.1 ms timed region (budget 20%) |
| dot_general_batch_contiguous_axis_f64_s256 | pytorch-cuda | dot_general_batch_contiguous_axis_f64_s256 untimed 19.4 ms is 66% of the 29.6 ms timed region (budget 20%) |
| dot_general_batch_strided_axis_f64_s256 | pytorch-cuda | dot_general_batch_strided_axis_f64_s256 untimed 15.7 ms is 47% of the 33.2 ms timed region (budget 20%) |
| dot_conj_l0r0_c64_n262144 | pytorch-cuda | dot_conj_l0r0_c64_n262144 untimed 10.7 ms is 21% of the 50.0 ms timed region (budget 20%) |
| einsum_plan_owned_f64_s256 | pytorch-cuda | einsum_plan_owned_f64_s256 untimed 12.2 ms is 35% of the 35.2 ms timed region (budget 20%) |
| einsum_plan_read_f64_s256 | pytorch-cuda | einsum_plan_read_f64_s256 untimed 10.7 ms is 30% of the 35.3 ms timed region (budget 20%) |
| einsum_plan_strided_read_f64_s256 | pytorch-cuda | einsum_plan_strided_read_f64_s256 untimed 10.7 ms is 32% of the 33.5 ms timed region (budget 20%) |
| einsum_plan_into_f64_s256 | pytorch-cuda | einsum_plan_into_f64_s256 untimed 9.5 ms is 31% of the 30.6 ms timed region (budget 20%) |
| einsum_plan_read_into_f64_s256 | pytorch-cuda | einsum_plan_read_into_f64_s256 untimed 17.5 ms is 57% of the 30.6 ms timed region (budget 20%) |
| einsum_plan_read_into_accum_f64_s256 | pytorch-cuda | einsum_plan_read_into_accum_f64_s256 untimed 31.5 ms is 90% of the 35.1 ms timed region (budget 20%) |
| einsum_plan_strided_read_into_f64_s256 | pytorch-cuda | einsum_plan_strided_read_into_f64_s256 untimed 9.6 ms is 32% of the 30.1 ms timed region (budget 20%) |
| einsum_plan_strided_read_into_accum_f64_s256 | pytorch-cuda | einsum_plan_strided_read_into_accum_f64_s256 untimed 31.5 ms is 91% of the 34.5 ms timed region (budget 20%) |
| sub_strided_read_f64_n1048576 | pytorch-cuda | sub_strided_read_f64_n1048576 untimed 73.0 ms is 1249% of the 5.8 ms timed region (budget 20%) |
| div_strided_read_f64_n1048576 | pytorch-cuda | div_strided_read_f64_n1048576 untimed 80.4 ms is 1261% of the 6.4 ms timed region (budget 20%) |
| rem_strided_read_f64_n1048576 | pytorch-cuda | rem_strided_read_f64_n1048576 untimed 92.8 ms is 1584% of the 5.9 ms timed region (budget 20%) |
| pow_strided_read_f64_n1048576 | pytorch-cuda | pow_strided_read_f64_n1048576 untimed 98.5 ms is 703% of the 14.0 ms timed region (budget 20%) |
| maximum_strided_read_f64_n1048576 | pytorch-cuda | maximum_strided_read_f64_n1048576 untimed 85.1 ms is 1462% of the 5.8 ms timed region (budget 20%) |
| minimum_strided_read_f64_n1048576 | pytorch-cuda | minimum_strided_read_f64_n1048576 untimed 71.9 ms is 1241% of the 5.8 ms timed region (budget 20%) |
| abs_strided_read_f64_n1048576 | pytorch-cuda | abs_strided_read_f64_n1048576 untimed 60.7 ms is 1624% of the 3.7 ms timed region (budget 20%) |
| sign_strided_read_f64_n1048576 | pytorch-cuda | sign_strided_read_f64_n1048576 untimed 58.1 ms is 1586% of the 3.7 ms timed region (budget 20%) |
| expm1_strided_read_f64_n1048576 | pytorch-cuda | expm1_strided_read_f64_n1048576 untimed 62.2 ms is 1338% of the 4.6 ms timed region (budget 20%) |
| log_strided_read_f64_n1048576 | pytorch-cuda | log_strided_read_f64_n1048576 untimed 72.1 ms is 1216% of the 5.9 ms timed region (budget 20%) |
| log1p_strided_read_f64_n1048576 | pytorch-cuda | log1p_strided_read_f64_n1048576 untimed 66.4 ms is 1073% of the 6.2 ms timed region (budget 20%) |
| erf_strided_read_f64_n1048576 | pytorch-cuda | erf_strided_read_f64_n1048576 untimed 70.6 ms is 1034% of the 6.8 ms timed region (budget 20%) |
| sin_strided_read_f64_n1048576 | pytorch-cuda | sin_strided_read_f64_n1048576 untimed 68.4 ms is 1305% of the 5.2 ms timed region (budget 20%) |
| cos_strided_read_f64_n1048576 | pytorch-cuda | cos_strided_read_f64_n1048576 untimed 70.5 ms is 1335% of the 5.3 ms timed region (budget 20%) |
| sqrt_strided_read_f64_n1048576 | pytorch-cuda | sqrt_strided_read_f64_n1048576 untimed 65.4 ms is 1742% of the 3.8 ms timed region (budget 20%) |
| rsqrt_strided_read_f64_n1048576 | pytorch-cuda | rsqrt_strided_read_f64_n1048576 untimed 59.3 ms is 1608% of the 3.7 ms timed region (budget 20%) |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_prod_strided_read_contiguous_axis_f64_n1048576 untimed 13.2 ms is 38% of the 34.8 ms timed region (budget 20%) |
| reduce_prod_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | reduce_prod_strided_read_strided_axis_f64_n1048576 untimed 14.5 ms is 28% of the 50.8 ms timed region (budget 20%) |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_max_strided_read_contiguous_axis_f64_n1048576 untimed 19.0 ms is 53% of the 35.7 ms timed region (budget 20%) |
| reduce_max_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | reduce_max_strided_read_strided_axis_f64_n1048576 untimed 13.9 ms is 27% of the 51.4 ms timed region (budget 20%) |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_min_strided_read_contiguous_axis_f64_n1048576 untimed 19.5 ms is 54% of the 35.7 ms timed region (budget 20%) |
| reduce_min_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | reduce_min_strided_read_strided_axis_f64_n1048576 untimed 23.9 ms is 46% of the 51.5 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 untimed 22.2 ms is 65% of the 34.1 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | reduce_sum_squares_strided_read_strided_axis_f64_n1048576 untimed 20.4 ms is 51% of the 40.4 ms timed region (budget 20%) |
| tensordot_f64_n262144 | jax-cuda | tensordot_f64_n262144 untimed 1278.6 ms is 2592% of the 49.3 ms timed region (budget 20%) |
| vdot_read_f64_n262144 | jax-cuda | vdot_read_f64_n262144 untimed 107.3 ms is 243% of the 44.1 ms timed region (budget 20%) |
| norm_squared_read_f64_n262144 | jax-cuda | norm_squared_read_f64_n262144 untimed 9.3 ms is 21% of the 43.7 ms timed region (budget 20%) |
| add_strided_read_f64_n1048576 | jax-cuda | add_strided_read_f64_n1048576 untimed 272.7 ms is 1183% of the 23.1 ms timed region (budget 20%) |
| mul_strided_read_f64_n1048576 | jax-cuda | mul_strided_read_f64_n1048576 untimed 161.6 ms is 836% of the 19.3 ms timed region (budget 20%) |
| neg_strided_read_f64_n1048576 | jax-cuda | neg_strided_read_f64_n1048576 untimed 144.1 ms is 740% of the 19.5 ms timed region (budget 20%) |
| exp_strided_read_f64_n1048576 | jax-cuda | exp_strided_read_f64_n1048576 untimed 171.8 ms is 1019% of the 16.9 ms timed region (budget 20%) |
| tanh_strided_read_f64_n1048576 | jax-cuda | tanh_strided_read_f64_n1048576 untimed 184.6 ms is 1032% of the 17.9 ms timed region (budget 20%) |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | reduce_sum_strided_read_contiguous_axis_f64_n1048576 untimed 132.5 ms is 342% of the 38.7 ms timed region (budget 20%) |
| reduce_sum_strided_read_strided_axis_f64_n1048576 | jax-cuda | reduce_sum_strided_read_strided_axis_f64_n1048576 untimed 134.2 ms is 368% of the 36.4 ms timed region (budget 20%) |
| conj_strided_read_c64_n1048576 | jax-cuda | conj_strided_read_c64_n1048576 untimed 286.0 ms is 3427% of the 8.3 ms timed region (budget 20%) |
| dot_general_batch_contiguous_axis_f64_s256 | jax-cuda | dot_general_batch_contiguous_axis_f64_s256 untimed 1062.0 ms is 3465% of the 30.7 ms timed region (budget 20%) |
| dot_general_batch_strided_axis_f64_s256 | jax-cuda | dot_general_batch_strided_axis_f64_s256 untimed 1038.8 ms is 3325% of the 31.2 ms timed region (budget 20%) |
| dot_conj_l0r0_c64_n262144 | jax-cuda | dot_conj_l0r0_c64_n262144 untimed 63.6 ms is 166% of the 38.4 ms timed region (budget 20%) |
| einsum_plan_owned_f64_s256 | jax-cuda | einsum_plan_owned_f64_s256 untimed 860.7 ms is 2632% of the 32.7 ms timed region (budget 20%) |
| einsum_plan_read_f64_s256 | jax-cuda | einsum_plan_read_f64_s256 untimed 10.5 ms is 32% of the 33.3 ms timed region (budget 20%) |
| einsum_plan_strided_read_f64_s256 | jax-cuda | einsum_plan_strided_read_f64_s256 untimed 155.2 ms is 450% of the 34.5 ms timed region (budget 20%) |
| sub_strided_read_f64_n1048576 | jax-cuda | sub_strided_read_f64_n1048576 untimed 163.7 ms is 778% of the 21.0 ms timed region (budget 20%) |
| div_strided_read_f64_n1048576 | jax-cuda | div_strided_read_f64_n1048576 untimed 162.1 ms is 949% of the 17.1 ms timed region (budget 20%) |
| rem_strided_read_f64_n1048576 | jax-cuda | rem_strided_read_f64_n1048576 untimed 180.7 ms is 1083% of the 16.7 ms timed region (budget 20%) |
| pow_strided_read_f64_n1048576 | jax-cuda | pow_strided_read_f64_n1048576 untimed 190.7 ms is 929% of the 20.5 ms timed region (budget 20%) |
| maximum_strided_read_f64_n1048576 | jax-cuda | maximum_strided_read_f64_n1048576 untimed 151.4 ms is 776% of the 19.5 ms timed region (budget 20%) |
| minimum_strided_read_f64_n1048576 | jax-cuda | minimum_strided_read_f64_n1048576 untimed 165.0 ms is 708% of the 23.3 ms timed region (budget 20%) |
| abs_strided_read_f64_n1048576 | jax-cuda | abs_strided_read_f64_n1048576 untimed 157.0 ms is 966% of the 16.3 ms timed region (budget 20%) |
| sign_strided_read_f64_n1048576 | jax-cuda | sign_strided_read_f64_n1048576 untimed 159.6 ms is 878% of the 18.2 ms timed region (budget 20%) |
| expm1_strided_read_f64_n1048576 | jax-cuda | expm1_strided_read_f64_n1048576 untimed 159.8 ms is 970% of the 16.5 ms timed region (budget 20%) |
| log_strided_read_f64_n1048576 | jax-cuda | log_strided_read_f64_n1048576 untimed 167.9 ms is 1048% of the 16.0 ms timed region (budget 20%) |
| log1p_strided_read_f64_n1048576 | jax-cuda | log1p_strided_read_f64_n1048576 untimed 178.1 ms is 1126% of the 15.8 ms timed region (budget 20%) |
| erf_strided_read_f64_n1048576 | jax-cuda | erf_strided_read_f64_n1048576 untimed 152.7 ms is 609% of the 25.1 ms timed region (budget 20%) |
| sin_strided_read_f64_n1048576 | jax-cuda | sin_strided_read_f64_n1048576 untimed 195.4 ms is 1186% of the 16.5 ms timed region (budget 20%) |
| cos_strided_read_f64_n1048576 | jax-cuda | cos_strided_read_f64_n1048576 untimed 190.6 ms is 1160% of the 16.4 ms timed region (budget 20%) |
| sqrt_strided_read_f64_n1048576 | jax-cuda | sqrt_strided_read_f64_n1048576 untimed 157.0 ms is 886% of the 17.7 ms timed region (budget 20%) |
| rsqrt_strided_read_f64_n1048576 | jax-cuda | rsqrt_strided_read_f64_n1048576 untimed 171.1 ms is 616% of the 27.8 ms timed region (budget 20%) |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | reduce_prod_strided_read_contiguous_axis_f64_n1048576 untimed 142.2 ms is 336% of the 42.4 ms timed region (budget 20%) |
| reduce_prod_strided_read_strided_axis_f64_n1048576 | jax-cuda | reduce_prod_strided_read_strided_axis_f64_n1048576 untimed 124.2 ms is 335% of the 37.1 ms timed region (budget 20%) |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | reduce_max_strided_read_contiguous_axis_f64_n1048576 untimed 171.1 ms is 399% of the 42.8 ms timed region (budget 20%) |
| reduce_max_strided_read_strided_axis_f64_n1048576 | jax-cuda | reduce_max_strided_read_strided_axis_f64_n1048576 untimed 261.9 ms is 629% of the 41.6 ms timed region (budget 20%) |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | reduce_min_strided_read_contiguous_axis_f64_n1048576 untimed 89.4 ms is 206% of the 43.4 ms timed region (budget 20%) |
| reduce_min_strided_read_strided_axis_f64_n1048576 | jax-cuda | reduce_min_strided_read_strided_axis_f64_n1048576 untimed 143.3 ms is 339% of the 42.2 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 untimed 145.5 ms is 365% of the 39.9 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 | jax-cuda | reduce_sum_squares_strided_read_strided_axis_f64_n1048576 untimed 50.0 ms is 126% of the 39.8 ms timed region (budget 20%) |
