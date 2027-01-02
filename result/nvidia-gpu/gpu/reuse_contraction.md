# gpu/reuse_contraction: CUDA public API benchmark

Measured cells: **213**. Unsupported cells: **35**, including **0** numerically verified but timing-excluded cells. Historical cells: **24** (status `superseded`, excluded from the current counts above and listed under Superseded rows). Unsupported and historical cells do not count as measured coverage.

Logical traffic: this run measured a plain device copy of 67108864 bytes at **1430.0 GB/s** on this device. Every record carries the logical bytes the case must move per operation and the ratio of the case's implied rate to that copy rate, in the sampling table below. Logical bytes are the declared array sizes, not device DRAM traffic: a case whose operands stay in cache moves less DRAM than its arrays suggest, so a ratio above 1 is recorded, not rejected.

Raw run: `data/results/nvidia-gpu/gpu/reuse_contraction/20270102_082518/`.

Isolated public APIs and explicit unsupported timing contracts. Issue 155.

This run did not compile: no NVRTC module was built in any of its arms. That describes this run only, and does not show that the CUDA artifact cache was warm.

Values are median (IQR) **µs per operation**. Samples time batches of declared operations plus device synchronization; retained output memory is limited to 256 MiB. Batch counts and raw durations are preserved in JSONL.

Cases marked † (**22** of 62) were sampled with a different number of operations per sample on different arms (see Ops/sample in the sampling table). Each value is still per operation, but the arms amortise launch and synchronization over different batch sizes, so a ratio between their columns is approximate and is not presented as a like-for-like comparison.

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
| add_into_f64_n1048576 | — | 13.557 (0.513) | — | 12.010 (0.105) | unsupported |
| add_read_into_f64_n1048576 | — | 13.615 (0.427) | — | 11.744 (0.120) | unsupported |
| sub_into_f64_n1048576 | — | 13.943 (0.456) | — | 12.113 (0.067) | unsupported |
| sub_read_into_f64_n1048576 | — | 13.665 (0.396) | — | 12.257 (0.109) | unsupported |
| mul_into_f64_n1048576 | — | 13.956 (0.389) | — | 12.272 (0.103) | unsupported |
| mul_read_into_f64_n1048576 | — | 13.829 (0.533) | — | 12.328 (0.170) | unsupported |
| div_into_f64_n1048576 | — | 13.343 (0.214) | — | 13.075 (0.146) | unsupported |
| div_read_into_f64_n1048576 | — | 13.696 (0.613) | — | 13.084 (0.131) | unsupported |
| neg_into_f64_n1048576 | — | 9.562 (0.126) | — | 7.692 (0.046) | unsupported |
| neg_read_into_f64_n1048576 | — | 9.098 (0.773) | — | 7.775 (0.043) | unsupported |
| conj_into_c64_n1048576 | — | 23.873 (0.091) | — | 23.971 (0.202) | unsupported |
| conj_read_into_c64_n1048576 | — | 23.860 (0.097) | — | 23.990 (0.252) | unsupported |
| tensordot_f64_n262144 † | — | 28.665 (0.287) | 0 | 25.727 (0.901) | 150.611 (2.390) |
| vdot_read_f64_n262144 † | — | 13.491 (0.553) | 0 | 10.826 (0.212) | 84.099 (5.468) |
| norm_squared_read_f64_n262144 † | — | 13.293 (0.757) | 2 | 10.845 (0.865) | 77.911 (12.297) |
| axpby_read_into_accum_f64_n1048576 | — | 15.844 (0.027) | — | 15.498 (0.107) | unsupported |
| dot_general_read_into_f64_s256 | — | 12.795 (0.580) | — | 12.102 (0.121) | unsupported |
| dot_general_read_into_accum_f64_s256 | — | 13.995 (0.688) | — | 13.094 (0.251) | unsupported |
| dot_general_read_into_accum_cached_f64_s256 | — | 14.018 (0.408) | — | 13.146 (0.084) | unsupported |
| add_strided_read_f64_n1048576 | — | 25.802 (0.073) | — | 12.325 (0.191) | 70.583 (1.079) |
| mul_strided_read_f64_n1048576 | — | 26.003 (0.084) | — | 12.195 (0.179) | 69.217 (1.598) |
| neg_strided_read_f64_n1048576 | — | 15.266 (0.038) | — | 7.819 (0.093) | 63.769 (1.644) |
| exp_strided_read_f64_n1048576 | — | 16.908 (0.037) | — | 8.251 (0.101) | 56.744 (1.416) |
| tanh_strided_read_f64_n1048576 | — | 17.200 (0.258) | — | 8.162 (0.055) | 55.743 (2.061) |
| reduce_sum_strided_read_f64_n1048576 † | — | 35.930 (0.068) (superseded) | — | 13.548 (0.014) (superseded) | 33.544 (0.578) (superseded) |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 36.247 (0.101) | — | 8.752 (0.184) | 104.468 (2.736) |
| reduce_sum_strided_read_strided_axis_f64_n1048576 † | strided_axis | 24.211 (1.151) | — | 13.730 (0.038) | 131.541 (6.432) |
| conj_strided_read_c64_n1048576 | — | 26.182 (0.150) | — | 24.217 (0.227) | 74.738 (1.968) |
| dot_general_batch_f64_s256 † | — | 11.984 (0.018) (superseded) | — | 16.598 (0.025) (superseded) | 51.607 (2.008) (superseded) |
| dot_general_batch_contiguous_axis_f64_s256 † | contiguous_axis | 16.789 (0.237) | 0 | 13.242 (1.148) | 89.465 (1.276) |
| dot_general_batch_strided_axis_f64_s256 † | strided_axis | 29.107 (0.030) | 0 | 21.447 (0.261) | 83.983 (1.129) |
| dot_conj_l0r0_c64_n262144 † | — | 27.055 (0.029) | 0 | 12.442 (0.220) | 78.044 (3.769) |
| einsum_plan_owned_f64_s256 † | — | 16.543 (0.111) | — | 13.015 (0.107) | 76.894 (11.921) |
| einsum_plan_read_f64_s256 † | — | 16.854 (2.218) | — | 13.445 (2.343) | 60.472 (4.038) |
| einsum_plan_strided_read_f64_s256 † | — | 36.669 (0.649) | — | 13.098 (2.237) | 127.733 (1.766) |
| einsum_plan_into_f64_s256 | — | 10.767 (0.132) | — | 11.160 (1.727) | unsupported |
| einsum_plan_read_into_f64_s256 | — | 10.782 (0.178) | — | 11.758 (0.902) | unsupported |
| einsum_plan_read_into_accum_f64_s256 † | — | 16.318 (0.762) | — | 13.176 (0.055) | unsupported |
| einsum_plan_strided_read_into_f64_s256 † | — | 32.337 (0.784) | — | 11.539 (1.879) | unsupported |
| einsum_plan_strided_read_into_accum_f64_s256 † | — | 31.632 (1.594) | — | 13.565 (0.662) | unsupported |
| sub_strided_read_f64_n1048576 | — | 25.773 (0.035) | — | 12.512 (0.209) | 71.106 (2.334) |
| div_strided_read_f64_n1048576 | — | 27.214 (0.075) | — | 13.077 (0.079) | 67.059 (0.641) |
| rem_strided_read_f64_n1048576 | — | 27.090 (0.081) | — | 12.466 (0.232) | 73.322 (0.727) |
| pow_strided_read_f64_n1048576 | — | 40.643 (0.025) | — | 29.326 (0.076) | 96.188 (3.896) |
| maximum_strided_read_f64_n1048576 | — | 26.604 (0.052) | — | 12.478 (0.156) | 83.831 (3.960) |
| minimum_strided_read_f64_n1048576 | — | 26.485 (0.100) | — | 12.153 (0.164) | 84.540 (1.342) |
| abs_strided_read_f64_n1048576 | — | 15.024 (0.038) | — | 9.389 (0.608) | 56.546 (1.265) |
| sign_strided_read_f64_n1048576 | — | 15.821 (0.026) | — | 7.704 (0.145) | 56.666 (1.054) |
| expm1_strided_read_f64_n1048576 | — | 18.538 (0.032) | — | 9.761 (0.046) | 56.140 (1.156) |
| log_strided_read_f64_n1048576 | — | 19.959 (0.035) | — | 12.545 (0.048) | 55.196 (0.753) |
| log1p_strided_read_f64_n1048576 | — | 20.076 (0.030) | — | 13.073 (0.033) | 56.157 (0.869) |
| erf_strided_read_f64_n1048576 | — | 21.461 (0.025) | — | 14.358 (0.110) | 70.178 (13.937) |
| sin_strided_read_f64_n1048576 | — | 18.651 (0.036) | — | 10.933 (0.073) | 56.189 (1.390) |
| cos_strided_read_f64_n1048576 | — | 18.889 (0.035) | — | 11.020 (0.037) | 56.066 (1.119) |
| sqrt_strided_read_f64_n1048576 | — | 16.633 (0.038) | — | 7.798 (0.046) | 57.105 (1.523) |
| rsqrt_strided_read_f64_n1048576 | — | 16.295 (0.020) | — | 7.726 (0.043) | 73.817 (4.873) |
| reduce_prod_strided_read_f64_n1048576 † | — | 35.347 (0.062) (superseded) | — | 13.571 (0.023) (superseded) | 45.870 (1.041) (superseded) |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 36.006 (0.075) | — | 8.704 (0.013) | 102.956 (6.830) |
| reduce_prod_strided_read_strided_axis_f64_n1048576 † | strided_axis | 25.470 (0.021) | — | 13.628 (0.022) | 72.554 (2.456) |
| reduce_max_strided_read_f64_n1048576 † | — | 35.961 (0.085) (superseded) | — | 13.619 (0.011) (superseded) | 68.921 (1.266) (superseded) |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 35.956 (0.063) | — | 8.861 (0.027) | 169.521 (57.407) |
| reduce_max_strided_read_strided_axis_f64_n1048576 † | strided_axis | 25.288 (0.016) | — | 13.718 (0.007) | 95.450 (4.327) |
| reduce_min_strided_read_f64_n1048576 † | — | 35.874 (0.075) (superseded) | — | 13.644 (0.011) (superseded) | 65.378 (0.687) (superseded) |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 36.402 (0.041) | — | 8.842 (0.016) | 131.992 (0.756) |
| reduce_min_strided_read_strided_axis_f64_n1048576 † | strided_axis | 26.046 (0.026) | — | 13.736 (0.030) | 131.831 (5.412) |
| reduce_sum_squares_strided_read_f64_n1048576 † | — | 35.788 (0.073) (superseded) | — | 21.325 (0.029) (superseded) | 1391.263 (398.769) (superseded) |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 36.086 (0.056) | — | 17.904 (0.016) | 2412.248 (320.613) |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 † | strided_axis | 24.134 (0.015) | — | 21.295 (0.035) | 2397.919 (778.805) |

## API-inclusive eager results

These values include eager dispatch through the `EagerTensor` API and any AD bookkeeping or output wrapping performed by the call.

| Case | Layout class | tenferro-cuda-eager | tenferro-cuda-eager launches/op |
| --- | --- | ---: | ---: |
| add_into_f64_n1048576 | — | 13.149 (0.509) | — |
| add_read_into_f64_n1048576 | — | 13.305 (0.861) | — |
| sub_into_f64_n1048576 | — | 13.144 (0.378) | — |
| sub_read_into_f64_n1048576 | — | 12.991 (0.276) | — |
| mul_into_f64_n1048576 | — | 13.516 (0.814) | — |
| mul_read_into_f64_n1048576 | — | 13.125 (0.620) | — |
| div_into_f64_n1048576 | — | 13.376 (0.345) | — |
| div_read_into_f64_n1048576 | — | 13.549 (0.651) | — |
| neg_into_f64_n1048576 | — | 8.755 (0.095) | — |
| neg_read_into_f64_n1048576 | — | 8.754 (0.083) | — |
| conj_into_c64_n1048576 | — | 23.896 (0.075) | — |
| conj_read_into_c64_n1048576 | — | 23.932 (0.130) | — |
| tensordot_f64_n262144 † | — | 28.406 (0.559) | 0 |
| vdot_read_f64_n262144 † | — | unsupported | — |
| norm_squared_read_f64_n262144 † | — | unsupported | — |
| axpby_read_into_accum_f64_n1048576 | — | unsupported | — |
| dot_general_read_into_f64_s256 | — | unsupported | — |
| dot_general_read_into_accum_f64_s256 | — | unsupported | — |
| dot_general_read_into_accum_cached_f64_s256 | — | unsupported | — |
| add_strided_read_f64_n1048576 | — | 25.978 (0.184) | — |
| mul_strided_read_f64_n1048576 | — | 25.998 (0.127) | — |
| neg_strided_read_f64_n1048576 | — | 15.311 (0.054) | — |
| exp_strided_read_f64_n1048576 | — | 16.919 (0.025) | — |
| tanh_strided_read_f64_n1048576 | — | 17.204 (0.027) | — |
| reduce_sum_strided_read_f64_n1048576 † | — | 35.285 (0.041) (superseded) | — |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 36.181 (0.063) | — |
| reduce_sum_strided_read_strided_axis_f64_n1048576 † | strided_axis | 24.376 (0.016) | — |
| conj_strided_read_c64_n1048576 | — | 26.216 (0.145) | — |
| dot_general_batch_f64_s256 † | — | 12.035 (0.026) (superseded) | — |
| dot_general_batch_contiguous_axis_f64_s256 † | contiguous_axis | 16.639 (0.353) | 0 |
| dot_general_batch_strided_axis_f64_s256 † | strided_axis | 29.112 (0.059) | 0 |
| dot_conj_l0r0_c64_n262144 † | — | 27.001 (0.020) | 0 |
| einsum_plan_owned_f64_s256 † | — | unsupported | — |
| einsum_plan_read_f64_s256 † | — | unsupported | — |
| einsum_plan_strided_read_f64_s256 † | — | unsupported | — |
| einsum_plan_into_f64_s256 | — | unsupported | — |
| einsum_plan_read_into_f64_s256 | — | unsupported | — |
| einsum_plan_read_into_accum_f64_s256 † | — | unsupported | — |
| einsum_plan_strided_read_into_f64_s256 † | — | unsupported | — |
| einsum_plan_strided_read_into_accum_f64_s256 † | — | unsupported | — |
| sub_strided_read_f64_n1048576 | — | 25.832 (0.069) | — |
| div_strided_read_f64_n1048576 | — | 27.279 (0.098) | — |
| rem_strided_read_f64_n1048576 | — | 27.238 (0.160) | — |
| pow_strided_read_f64_n1048576 | — | 40.821 (0.090) | — |
| maximum_strided_read_f64_n1048576 | — | 26.683 (0.092) | — |
| minimum_strided_read_f64_n1048576 | — | 26.586 (0.061) | — |
| abs_strided_read_f64_n1048576 | — | 15.157 (0.063) | — |
| sign_strided_read_f64_n1048576 | — | 15.892 (0.034) | — |
| expm1_strided_read_f64_n1048576 | — | 18.713 (0.024) | — |
| log_strided_read_f64_n1048576 | — | 20.149 (0.030) | — |
| log1p_strided_read_f64_n1048576 | — | 20.209 (0.031) | — |
| erf_strided_read_f64_n1048576 | — | 21.504 (0.041) | — |
| sin_strided_read_f64_n1048576 | — | 18.760 (0.077) | — |
| cos_strided_read_f64_n1048576 | — | 19.029 (0.047) | — |
| sqrt_strided_read_f64_n1048576 | — | 16.746 (0.058) | — |
| rsqrt_strided_read_f64_n1048576 | — | 16.375 (0.048) | — |
| reduce_prod_strided_read_f64_n1048576 † | — | 34.941 (0.040) (superseded) | — |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 35.667 (0.085) | — |
| reduce_prod_strided_read_strided_axis_f64_n1048576 † | strided_axis | 25.002 (0.018) | — |
| reduce_max_strided_read_f64_n1048576 † | — | 35.778 (0.091) (superseded) | — |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 36.240 (0.037) | — |
| reduce_max_strided_read_strided_axis_f64_n1048576 † | strided_axis | 25.059 (0.020) | — |
| reduce_min_strided_read_f64_n1048576 † | — | 35.170 (0.043) (superseded) | — |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 36.139 (0.054) | — |
| reduce_min_strided_read_strided_axis_f64_n1048576 † | strided_axis | 25.446 (0.036) | — |
| reduce_sum_squares_strided_read_f64_n1048576 † | — | 35.107 (0.038) (superseded) | — |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 † | contiguous_axis | 35.865 (0.074) | — |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 † | strided_axis | 24.089 (0.033) | — |

## Sampling

| Case | Backend | Ops/sample | Samples | Median batch ms | Bytes/op | Copy ratio | Verification error/tolerance |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| abs_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.809 | 16777216 | 0.207 | 0 |
| abs_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.300 | 16777216 | 1.250 | 0 |
| abs_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.481 | 16777216 | 0.781 | 0 |
| abs_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.485 | 16777216 | 0.774 | 0 |
| add_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| add_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.384 | 25165824 | 1.465 | 0 |
| add_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.434 | 25165824 | 1.298 | 0 |
| add_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.421 | 25165824 | 1.338 | 0 |
| add_read_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| add_read_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.376 | 25165824 | 1.498 | 0 |
| add_read_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.436 | 25165824 | 1.293 | 0 |
| add_read_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.426 | 25165824 | 1.323 | 0 |
| add_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 2.259 | 25165824 | 0.249 | 0 |
| add_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.394 | 25165824 | 1.428 | 0 |
| add_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.826 | 25165824 | 0.682 | 0 |
| add_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.831 | 25165824 | 0.677 | 0 |
| axpby_read_into_accum_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No verified single-call scaled Ref update for alpha=0.5/beta=1; public Ref.addupdate has no alpha parameter. |
| axpby_read_into_accum_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.496 | 25165824 | 1.136 | 0 |
| axpby_read_into_accum_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.507 | 25165824 | 1.111 | 0 |
| axpby_read_into_accum_f64_n1048576 | tenferro-cuda-eager | — | — | — | 25165824 | unavailable | No matching public caller-owned accumulating output API; donation is not output reuse. |
| conj_into_c64_n1048576 | jax-cuda | — | — | — | 33554432 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| conj_into_c64_n1048576 | pytorch-cuda | 16 | 15 | 0.384 | 33554432 | 0.979 | 0 |
| conj_into_c64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.382 | 33554432 | 0.983 | 0 |
| conj_into_c64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.382 | 33554432 | 0.982 | 0 |
| conj_read_into_c64_n1048576 | jax-cuda | — | — | — | 33554432 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| conj_read_into_c64_n1048576 | pytorch-cuda | 16 | 15 | 0.384 | 33554432 | 0.978 | 0 |
| conj_read_into_c64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.382 | 33554432 | 0.983 | 0 |
| conj_read_into_c64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.383 | 33554432 | 0.980 | 0 |
| conj_strided_read_c64_n1048576 | jax-cuda | 16 | 15 | 1.196 | 33554432 | 0.314 | 0 |
| conj_strided_read_c64_n1048576 | pytorch-cuda | 16 | 15 | 0.387 | 33554432 | 0.969 | 0 |
| conj_strided_read_c64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.419 | 33554432 | 0.896 | 0 |
| conj_strided_read_c64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.419 | 33554432 | 0.895 | 0 |
| cos_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.794 | 16777216 | 0.209 | 5.905e-08 |
| cos_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.353 | 16777216 | 1.065 | 5.905e-08 |
| cos_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.604 | 16777216 | 0.621 | 5.905e-08 |
| cos_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.609 | 16777216 | 0.617 | 5.905e-08 |
| div_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| div_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.418 | 25165824 | 1.346 | 0 |
| div_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.427 | 25165824 | 1.319 | 0 |
| div_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.428 | 25165824 | 1.316 | 0 |
| div_read_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| div_read_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.419 | 25165824 | 1.345 | 0 |
| div_read_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.438 | 25165824 | 1.285 | 0 |
| div_read_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.434 | 25165824 | 1.299 | 0 |
| div_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 2.146 | 25165824 | 0.262 | 0 |
| div_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.418 | 25165824 | 1.346 | 0 |
| div_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.871 | 25165824 | 0.647 | 0 |
| div_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.873 | 25165824 | 0.645 | 0 |
| dot_conj_l0r0_c64_n262144 | jax-cuda | 32 | 15 | 2.497 | 8388624 | 0.075 | 1.221e-05 |
| dot_conj_l0r0_c64_n262144 | pytorch-cuda | 256 | 15 | 3.185 | 8388624 | 0.471 | 1.366e-05 |
| dot_conj_l0r0_c64_n262144 | tenferro-cuda-direct | 128 | 15 | 3.463 | 8388624 | 0.217 | 1.212e-05 |
| dot_conj_l0r0_c64_n262144 | tenferro-cuda-eager | 128 | 15 | 3.456 | 8388624 | 0.217 | 1.212e-05 |
| dot_general_batch_contiguous_axis_f64_s256 | jax-cuda | 32 | 15 | 2.863 | 3210240 | 0.025 | 0 |
| dot_general_batch_contiguous_axis_f64_s256 | pytorch-cuda | 166 | 15 | 2.198 | 3210240 | 0.170 | 0 |
| dot_general_batch_contiguous_axis_f64_s256 | tenferro-cuda-direct | 128 | 15 | 2.149 | 3210240 | 0.134 | 0 |
| dot_general_batch_contiguous_axis_f64_s256 | tenferro-cuda-eager | 128 | 15 | 2.130 | 3210240 | 0.135 | 0 |
| dot_general_batch_strided_axis_f64_s256 | jax-cuda | 32 | 15 | 2.687 | 3210240 | 0.027 | 0 |
| dot_general_batch_strided_axis_f64_s256 | pytorch-cuda | 128 | 15 | 2.745 | 3210240 | 0.105 | 0 |
| dot_general_batch_strided_axis_f64_s256 | tenferro-cuda-direct | 128 | 15 | 3.726 | 3210240 | 0.077 | 0 |
| dot_general_batch_strided_axis_f64_s256 | tenferro-cuda-eager | 128 | 15 | 3.726 | 3210240 | 0.077 | 0 |
| dot_general_read_into_accum_cached_f64_s256 | jax-cuda | — | — | — | 2097152 | unavailable | No matching public caller-owned output API; allocation-returning dot and donation are different contracts. |
| dot_general_read_into_accum_cached_f64_s256 | pytorch-cuda | 256 | 15 | 3.365 | 2097152 | 0.112 | 0 |
| dot_general_read_into_accum_cached_f64_s256 | tenferro-cuda-direct | 256 | 15 | 3.589 | 2097152 | 0.105 | 0 |
| dot_general_read_into_accum_cached_f64_s256 | tenferro-cuda-eager | — | — | — | 2097152 | unavailable | No matching public caller-owned output API; allocation-returning dot and donation are different contracts. |
| dot_general_read_into_accum_f64_s256 | jax-cuda | — | — | — | 2097152 | unavailable | No matching public caller-owned output API; allocation-returning dot and donation are different contracts. |
| dot_general_read_into_accum_f64_s256 | pytorch-cuda | 256 | 15 | 3.352 | 2097152 | 0.112 | 0 |
| dot_general_read_into_accum_f64_s256 | tenferro-cuda-direct | 256 | 15 | 3.583 | 2097152 | 0.105 | 0 |
| dot_general_read_into_accum_f64_s256 | tenferro-cuda-eager | — | — | — | 2097152 | unavailable | No matching public caller-owned output API; allocation-returning dot and donation are different contracts. |
| dot_general_read_into_f64_s256 | jax-cuda | — | — | — | 2097152 | unavailable | No matching public caller-owned output API; allocation-returning dot and donation are different contracts. |
| dot_general_read_into_f64_s256 | pytorch-cuda | 256 | 15 | 3.098 | 2097152 | 0.121 | 0 |
| dot_general_read_into_f64_s256 | tenferro-cuda-direct | 256 | 15 | 3.275 | 2097152 | 0.115 | 0 |
| dot_general_read_into_f64_s256 | tenferro-cuda-eager | — | — | — | 2097152 | unavailable | No matching public caller-owned output API; allocation-returning dot and donation are different contracts. |
| einsum_plan_into_f64_s256 | jax-cuda | — | — | — | 1070080 | unavailable | No matching single public matrix multiplication with caller-owned output; Ref.set(matmul(...)) and donation change the operation. |
| einsum_plan_into_f64_s256 | pytorch-cuda | 256 | 15 | 2.857 | 1070080 | 0.067 | 1.093e-06 |
| einsum_plan_into_f64_s256 | tenferro-cuda-direct | 256 | 15 | 2.756 | 1070080 | 0.070 | 1.093e-06 |
| einsum_plan_into_f64_s256 | tenferro-cuda-eager | — | — | — | 1070080 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_owned_f64_s256 | jax-cuda | 32 | 15 | 2.461 | 1070080 | 0.010 | 1.093e-06 |
| einsum_plan_owned_f64_s256 | pytorch-cuda | 256 | 15 | 3.332 | 1070080 | 0.057 | 1.093e-06 |
| einsum_plan_owned_f64_s256 | tenferro-cuda-direct | 128 | 15 | 2.117 | 1070080 | 0.045 | 1.093e-06 |
| einsum_plan_owned_f64_s256 | tenferro-cuda-eager | — | — | — | 1070080 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_read_f64_s256 | jax-cuda | 32 | 15 | 1.935 | 1070080 | 0.012 | 1.093e-06 |
| einsum_plan_read_f64_s256 | pytorch-cuda | 256 | 15 | 3.442 | 1070080 | 0.056 | 1.093e-06 |
| einsum_plan_read_f64_s256 | tenferro-cuda-direct | 128 | 15 | 2.157 | 1070080 | 0.044 | 1.093e-06 |
| einsum_plan_read_f64_s256 | tenferro-cuda-eager | — | — | — | 1070080 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_read_into_accum_f64_s256 | jax-cuda | — | — | — | 1608704 | unavailable | No matching single public matrix multiplication with caller-owned output; Ref.set(matmul(...)) and donation change the operation. |
| einsum_plan_read_into_accum_f64_s256 | pytorch-cuda | 256 | 15 | 3.373 | 1608704 | 0.085 | 3.261e-07 |
| einsum_plan_read_into_accum_f64_s256 | tenferro-cuda-direct | 128 | 15 | 2.089 | 1608704 | 0.069 | 3.261e-07 |
| einsum_plan_read_into_accum_f64_s256 | tenferro-cuda-eager | — | — | — | 1608704 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_read_into_f64_s256 | jax-cuda | — | — | — | 1070080 | unavailable | No matching single public matrix multiplication with caller-owned output; Ref.set(matmul(...)) and donation change the operation. |
| einsum_plan_read_into_f64_s256 | pytorch-cuda | 256 | 15 | 3.010 | 1070080 | 0.064 | 1.093e-06 |
| einsum_plan_read_into_f64_s256 | tenferro-cuda-direct | 256 | 15 | 2.760 | 1070080 | 0.069 | 1.093e-06 |
| einsum_plan_read_into_f64_s256 | tenferro-cuda-eager | — | — | — | 1070080 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_strided_read_f64_s256 | jax-cuda | 16 | 15 | 2.044 | 1070080 | 0.006 | 1.093e-06 |
| einsum_plan_strided_read_f64_s256 | pytorch-cuda | 256 | 15 | 3.353 | 1070080 | 0.057 | 1.093e-06 |
| einsum_plan_strided_read_f64_s256 | tenferro-cuda-direct | 64 | 15 | 2.347 | 1070080 | 0.020 | 1.093e-06 |
| einsum_plan_strided_read_f64_s256 | tenferro-cuda-eager | — | — | — | 1070080 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_strided_read_into_accum_f64_s256 | jax-cuda | — | — | — | 1608704 | unavailable | No matching single public matrix multiplication with caller-owned output; Ref.set(matmul(...)) and donation change the operation. |
| einsum_plan_strided_read_into_accum_f64_s256 | pytorch-cuda | 256 | 15 | 3.473 | 1608704 | 0.083 | 3.261e-07 |
| einsum_plan_strided_read_into_accum_f64_s256 | tenferro-cuda-direct | 64 | 15 | 2.024 | 1608704 | 0.036 | 3.261e-07 |
| einsum_plan_strided_read_into_accum_f64_s256 | tenferro-cuda-eager | — | — | — | 1608704 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_strided_read_into_f64_s256 | jax-cuda | — | — | — | 1070080 | unavailable | No matching single public matrix multiplication with caller-owned output; Ref.set(matmul(...)) and donation change the operation. |
| einsum_plan_strided_read_into_f64_s256 | pytorch-cuda | 256 | 15 | 2.954 | 1070080 | 0.065 | 1.093e-06 |
| einsum_plan_strided_read_into_f64_s256 | tenferro-cuda-direct | 64 | 15 | 2.070 | 1070080 | 0.023 | 1.093e-06 |
| einsum_plan_strided_read_into_f64_s256 | tenferro-cuda-eager | — | — | — | 1070080 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| erf_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 2.246 | 16777216 | 0.167 | 8.536e-08 |
| erf_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.459 | 16777216 | 0.817 | 8.536e-08 |
| erf_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.687 | 16777216 | 0.547 | 8.536e-08 |
| erf_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.688 | 16777216 | 0.546 | 8.536e-08 |
| exp_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.816 | 16777216 | 0.207 | 1.093e-07 |
| exp_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.264 | 16777216 | 1.422 | 1.093e-07 |
| exp_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.541 | 16777216 | 0.694 | 1.093e-07 |
| exp_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.541 | 16777216 | 0.693 | 1.093e-07 |
| expm1_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.796 | 16777216 | 0.209 | 7.39e-08 |
| expm1_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.312 | 16777216 | 1.202 | 7.39e-08 |
| expm1_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.593 | 16777216 | 0.633 | 7.39e-08 |
| expm1_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.599 | 16777216 | 0.627 | 7.39e-08 |
| log1p_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.797 | 16777216 | 0.209 | 1.106e-07 |
| log1p_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.418 | 16777216 | 0.897 | 1.106e-07 |
| log1p_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.642 | 16777216 | 0.584 | 1.106e-07 |
| log1p_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.647 | 16777216 | 0.581 | 1.106e-07 |
| log_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.766 | 16777216 | 0.213 | 4.308e-08 |
| log_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.401 | 16777216 | 0.935 | 4.308e-08 |
| log_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.639 | 16777216 | 0.588 | 4.308e-08 |
| log_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.645 | 16777216 | 0.582 | 4.308e-08 |
| maximum_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 2.683 | 25165824 | 0.210 | 0 |
| maximum_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.399 | 25165824 | 1.410 | 0 |
| maximum_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.851 | 25165824 | 0.661 | 0 |
| maximum_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.854 | 25165824 | 0.660 | 0 |
| minimum_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 2.705 | 25165824 | 0.208 | 0 |
| minimum_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.389 | 25165824 | 1.448 | 0 |
| minimum_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.848 | 25165824 | 0.664 | 0 |
| minimum_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.851 | 25165824 | 0.662 | 0 |
| mul_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| mul_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.393 | 25165824 | 1.434 | 0 |
| mul_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.447 | 25165824 | 1.261 | 0 |
| mul_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.433 | 25165824 | 1.302 | 0 |
| mul_read_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| mul_read_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.395 | 25165824 | 1.428 | 0 |
| mul_read_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.443 | 25165824 | 1.273 | 0 |
| mul_read_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.420 | 25165824 | 1.341 | 0 |
| mul_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 2.215 | 25165824 | 0.254 | 0 |
| mul_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.390 | 25165824 | 1.443 | 0 |
| mul_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.832 | 25165824 | 0.677 | 0 |
| mul_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.832 | 25165824 | 0.677 | 0 |
| neg_into_f64_n1048576 | jax-cuda | — | — | — | 16777216 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| neg_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.246 | 16777216 | 1.525 | 0 |
| neg_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.306 | 16777216 | 1.227 | 0 |
| neg_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.280 | 16777216 | 1.340 | 0 |
| neg_read_into_f64_n1048576 | jax-cuda | — | — | — | 16777216 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| neg_read_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.249 | 16777216 | 1.509 | 0 |
| neg_read_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.291 | 16777216 | 1.290 | 0 |
| neg_read_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.280 | 16777216 | 1.340 | 0 |
| neg_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 2.041 | 16777216 | 0.184 | 0 |
| neg_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.250 | 16777216 | 1.501 | 0 |
| neg_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.489 | 16777216 | 0.769 | 0 |
| neg_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.490 | 16777216 | 0.766 | 0 |
| norm_squared_read_f64_n262144 | jax-cuda | 32 | 15 | 2.493 | 2097160 | 0.019 | 4.991e-07 |
| norm_squared_read_f64_n262144 | pytorch-cuda | 256 | 15 | 2.776 | 2097160 | 0.135 | 4.991e-07 |
| norm_squared_read_f64_n262144 | tenferro-cuda-direct | 256 | 15 | 3.403 | 2097160 | 0.110 | 4.991e-07 |
| norm_squared_read_f64_n262144 | tenferro-cuda-eager | — | — | — | 2097160 | unavailable | No matching immediate EagerSession reduction method; the direct BackendSession API is measured separately. |
| pow_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 3.078 | 25165824 | 0.183 | 1.48e-07 |
| pow_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.938 | 25165824 | 0.600 | 1.48e-07 |
| pow_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 1.301 | 25165824 | 0.433 | 1.48e-07 |
| pow_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 1.306 | 25165824 | 0.431 | 1.48e-07 |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | 16 | 15 | 2.712 | 8392704 | 0.035 | 0 |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 2.268 | 8392704 | 0.662 | 0 |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 2.301 | 8392704 | 0.163 | 0 |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 2.319 | 8392704 | 0.162 | 0 |
| reduce_max_strided_read_strided_axis_f64_n1048576 | jax-cuda | 32 | 15 | 3.054 | 8392704 | 0.061 | 0 |
| reduce_max_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.512 | 8392704 | 0.428 | 0 |
| reduce_max_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 3.237 | 8392704 | 0.232 | 0 |
| reduce_max_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 3.207 | 8392704 | 0.234 | 0 |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | 16 | 15 | 2.112 | 8392704 | 0.044 | 0 |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 2.264 | 8392704 | 0.664 | 0 |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 2.330 | 8392704 | 0.161 | 0 |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 2.313 | 8392704 | 0.162 | 0 |
| reduce_min_strided_read_strided_axis_f64_n1048576 | jax-cuda | 16 | 15 | 2.109 | 8392704 | 0.045 | 0 |
| reduce_min_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.516 | 8392704 | 0.427 | 0 |
| reduce_min_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 3.334 | 8392704 | 0.225 | 0 |
| reduce_min_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 3.257 | 8392704 | 0.231 | 0 |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | 32 | 15 | 3.295 | 8392704 | 0.057 | 4.995e-06 |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 2.228 | 8392704 | 0.674 | 4.995e-06 |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 2.304 | 8392704 | 0.163 | 4.661e-06 |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 2.283 | 8392704 | 0.165 | 4.661e-06 |
| reduce_prod_strided_read_strided_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.322 | 8392704 | 0.081 | 4.438e-06 |
| reduce_prod_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.489 | 8392704 | 0.431 | 4.106e-06 |
| reduce_prod_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 3.260 | 8392704 | 0.230 | 4.661e-06 |
| reduce_prod_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 3.200 | 8392704 | 0.235 | 4.661e-06 |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | 1 | 15 | 2.412 | 8392704 | 0.002 | 3.311e-07 |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | 128 | 15 | 2.292 | 8392704 | 0.328 | 3.309e-07 |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 2.309 | 8392704 | 0.163 | 3.312e-07 |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 2.295 | 8392704 | 0.164 | 3.312e-07 |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 | jax-cuda | 1 | 15 | 2.398 | 8392704 | 0.002 | 3.311e-07 |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | 128 | 15 | 2.726 | 8392704 | 0.276 | 3.309e-07 |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 3.089 | 8392704 | 0.243 | 3.312e-07 |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 3.083 | 8392704 | 0.244 | 3.312e-07 |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | 16 | 15 | 1.671 | 8392704 | 0.056 | 7.159e-06 |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 2.240 | 8392704 | 0.671 | 3.253e-06 |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 2.320 | 8392704 | 0.162 | 4.724e-06 |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 2.316 | 8392704 | 0.162 | 4.724e-06 |
| reduce_sum_strided_read_strided_axis_f64_n1048576 | jax-cuda | 16 | 15 | 2.105 | 8392704 | 0.045 | 5.662e-06 |
| reduce_sum_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.515 | 8392704 | 0.427 | 5.935e-06 |
| reduce_sum_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 3.099 | 8392704 | 0.242 | 5.971e-06 |
| reduce_sum_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 3.120 | 8392704 | 0.241 | 5.971e-06 |
| rem_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 2.346 | 25165824 | 0.240 | 0 |
| rem_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.399 | 25165824 | 1.412 | 0 |
| rem_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.867 | 25165824 | 0.650 | 0 |
| rem_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.872 | 25165824 | 0.646 | 0 |
| rsqrt_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 2.362 | 16777216 | 0.159 | 6.504e-08 |
| rsqrt_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.247 | 16777216 | 1.518 | 6.504e-08 |
| rsqrt_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.521 | 16777216 | 0.720 | 6.504e-08 |
| rsqrt_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.524 | 16777216 | 0.716 | 6.504e-08 |
| sign_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.813 | 16777216 | 0.207 | 0 |
| sign_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.247 | 16777216 | 1.523 | 0 |
| sign_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.506 | 16777216 | 0.742 | 0 |
| sign_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.509 | 16777216 | 0.738 | 0 |
| sin_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.798 | 16777216 | 0.209 | 4.153e-08 |
| sin_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.350 | 16777216 | 1.073 | 4.153e-08 |
| sin_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.597 | 16777216 | 0.629 | 4.153e-08 |
| sin_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.600 | 16777216 | 0.625 | 4.153e-08 |
| sqrt_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.827 | 16777216 | 0.205 | 0 |
| sqrt_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.250 | 16777216 | 1.505 | 0 |
| sqrt_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.532 | 16777216 | 0.705 | 0 |
| sqrt_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.536 | 16777216 | 0.701 | 0 |
| sub_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| sub_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.388 | 25165824 | 1.453 | 0 |
| sub_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.446 | 25165824 | 1.262 | 0 |
| sub_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.421 | 25165824 | 1.339 | 0 |
| sub_read_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| sub_read_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.392 | 25165824 | 1.436 | 0 |
| sub_read_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.437 | 25165824 | 1.288 | 0 |
| sub_read_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.416 | 25165824 | 1.355 | 0 |
| sub_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 2.275 | 25165824 | 0.247 | 0 |
| sub_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.400 | 25165824 | 1.407 | 0 |
| sub_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.825 | 25165824 | 0.683 | 0 |
| sub_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.827 | 25165824 | 0.681 | 0 |
| tanh_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.784 | 16777216 | 0.210 | 4.437e-08 |
| tanh_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.261 | 16777216 | 1.437 | 4.437e-08 |
| tanh_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.550 | 16777216 | 0.682 | 4.437e-08 |
| tanh_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.551 | 16777216 | 0.682 | 4.437e-08 |
| tensordot_f64_n262144 | jax-cuda | 16 | 15 | 2.410 | 6291456 | 0.029 | 6.714e-06 |
| tensordot_f64_n262144 | pytorch-cuda | 128 | 15 | 3.293 | 6291456 | 0.171 | 6.714e-06 |
| tensordot_f64_n262144 | tenferro-cuda-direct | 128 | 15 | 3.669 | 6291456 | 0.153 | 6.714e-06 |
| tensordot_f64_n262144 | tenferro-cuda-eager | 128 | 15 | 3.636 | 6291456 | 0.155 | 6.714e-06 |
| vdot_read_f64_n262144 | jax-cuda | 32 | 15 | 2.691 | 4194312 | 0.035 | 2.995e-06 |
| vdot_read_f64_n262144 | pytorch-cuda | 256 | 15 | 2.771 | 4194312 | 0.271 | 2.995e-06 |
| vdot_read_f64_n262144 | tenferro-cuda-direct | 256 | 15 | 3.454 | 4194312 | 0.217 | 2.995e-06 |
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
suite_file: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/data/results/nvidia-gpu/gpu/routine_selection/20270102_082518/gpu_reuse_contraction.yaml
timestamp: '2027-01-02T08:25:18+00:00'
tenferro_rs:
  path: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/extern/tenferro-rs
  commit: 99666418ed3522d8b4369101ccf3826fdb006a39
  dirty: false
  features:
  - cuda
  resolved_path: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/extern/tenferro-rs
harness:
  path: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark
  commit: fa67cfe09a6f39d8a4b49622fd8144759d4870e0
  dirty: false
resolved_deps:
  strided-perm:
  - 0.8.0
  - 0.19.3
  strided-view:
  - 0.7.1
  - 0.19.3
  threadteam:
  - 0.1.0
  - 0.7.5
host:
  cpu: Intel(R) Xeon(R) Gold 6240R CPU @ 2.40GHz
  logical_cpus: 96
  power:
    intel_no_turbo: '0'
    governor: schedutil
    scaling_max_freq_khz: '4000000'
    smt:
      active: '1'
      control: 'on'
  numa:
    nodes: 2
    cpulists:
      '0': 0-23,48-71
      '1': 24-47,72-95
  smt_siblings:
  - 0,48
  - 1,49
  - 2,50
  - 3,51
  - 4,52
  - 5,53
  - 6,54
  - 7,55
  - 8,56
  - 9,57
  - 10,58
  - 11,59
  - 12,60
  - 13,61
  - 14,62
  - 15,63
  - 16,64
  - 17,65
  - 18,66
  - 19,67
  - 20,68
  - 21,69
  - 22,70
  - 23,71
  - 24,72
  - 25,73
  - 26,74
  - 27,75
  - 28,76
  - 29,77
  - 30,78
  - 31,79
  - 32,80
  - 33,81
  - 34,82
  - 35,83
  - 36,84
  - 37,85
  - 38,86
  - 39,87
  - 40,88
  - 41,89
  - 42,90
  - 43,91
  - 44,92
  - 45,93
  - 46,94
  - 47,95
  l3_domains:
  - 0-23,48-71
  - 24-47,72-95
build:
  toolchain:
    rustc: null
    rustc_release: null
    rustflags: null
    target_cpu: null
environment:
  container: devcontainer
  hostname: e16b50fb5664
  os: Linux-6.8.0-149-generic-x86_64-with-glibc2.39
  arch: x86_64
  cpu: x86_64
  affinity:
    pinning: none
    requested_measured_cpus: null
    observer_cpus: null
    override_of: null
    thread_budget: '1'
    measured_cpus: 0-95
    l3_domains:
    - 0-23,48-71
    - 24-47,72-95
    cpu_boost: null
    scaling_governor: schedutil
    scaling_driver: intel_cpufreq
  env:
    OMP_NUM_THREADS: '1'
    RAYON_NUM_THREADS: '1'
    BENCHMARK_TARGET_PROFILE: nvidia-gpu
    OPENBLAS_NUM_THREADS: '1'
    MATMUL_NUM_THREADS: '1'
    CUDA_HOME: /opt/tenferro-benchmark-ci/cuda
    CUDA_PATH: /opt/tenferro-benchmark-ci/cuda
    TENFERRO_CUTENSOR_PATH: /opt/tenferro-benchmark-ci/cutensor/lib/libcutensor.so.2
    GPU_RUNTIME_SHA256: c8fe254d6f1f287d8410f63fc6a48c27fe354273720b630dc630a28ac5d26b11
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
  device_uuid: GPU-2f32ebac-c886-c5af-af82-3b822d285b0b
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
  - 0.094712
  - 0.093166
  - 0.093859
  - 0.095914
  - 0.095113
  - 0.093876
  - 0.093956
  - 0.094904
  - 0.09385
  - 0.093431
  - 0.093701
  - 0.09295
  - 0.093063
  - 0.09409
  - 0.093753
  median_ms: 0.093859
  bytes_per_second: 1429993159952.695
  torch_version: 2.11.0+cu128
  cuda_version: '12.8'
  timestamp: '2027-01-02T08:42:17.866674+00:00'
gpu_assignment:
  role: benchmark
  physical_device_index: 0
  device_uuid: GPU-2f32ebac-c886-c5af-af82-3b822d285b0b
  cuda_visible_devices: GPU-2f32ebac-c886-c5af-af82-3b822d285b0b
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
    data/results/nvidia-gpu/gpu/reuse_contraction/20270102_082518/fixtures/manifest.json: 3841a81a9dc8ce2120d898fb61ad0dc07fea9f4a4e1ee0c878bfc89ad05f4ef4
    target/release/benchmark_gpu_public_api: beb48bf45ca097b63c07aa41d22eb55693aca49b87942a97264d2eef2932377c
  reference_numpy_version: 2.4.2
  measurement_cpu:
    policy: 'disabled (GPU_BENCH_CPU_SELECT unset): arms run on the allocation unpinned'
    arms:
      jax-cuda:
        arm: jax-cuda
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2027-01-02T08:43:12Z'
      pytorch-cuda:
        arm: pytorch-cuda
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2027-01-02T08:42:55Z'
      tenferro-cuda-direct:
        arm: tenferro-cuda-direct
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2027-01-02T08:42:36Z'
      tenferro-cuda-eager:
        arm: tenferro-cuda-eager
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2027-01-02T08:42:45Z'
  compile:
    case_wall_seconds: 43.006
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
| add_into_f64_n1048576 | tenferro-cuda-direct | add_into_f64_n1048576 untimed 346.8 ms is 5334% of the 6.5 ms timed region (budget 20%) |
| add_read_into_f64_n1048576 | tenferro-cuda-direct | add_read_into_f64_n1048576 untimed 310.8 ms is 4750% of the 6.5 ms timed region (budget 20%) |
| sub_into_f64_n1048576 | tenferro-cuda-direct | sub_into_f64_n1048576 untimed 330.3 ms is 4957% of the 6.7 ms timed region (budget 20%) |
| sub_read_into_f64_n1048576 | tenferro-cuda-direct | sub_read_into_f64_n1048576 untimed 283.6 ms is 4304% of the 6.6 ms timed region (budget 20%) |
| mul_into_f64_n1048576 | tenferro-cuda-direct | mul_into_f64_n1048576 untimed 276.7 ms is 4141% of the 6.7 ms timed region (budget 20%) |
| mul_read_into_f64_n1048576 | tenferro-cuda-direct | mul_read_into_f64_n1048576 untimed 291.5 ms is 4414% of the 6.6 ms timed region (budget 20%) |
| div_into_f64_n1048576 | tenferro-cuda-direct | div_into_f64_n1048576 untimed 313.2 ms is 4856% of the 6.5 ms timed region (budget 20%) |
| div_read_into_f64_n1048576 | tenferro-cuda-direct | div_read_into_f64_n1048576 untimed 284.0 ms is 4319% of the 6.6 ms timed region (budget 20%) |
| neg_into_f64_n1048576 | tenferro-cuda-direct | neg_into_f64_n1048576 untimed 278.1 ms is 6052% of the 4.6 ms timed region (budget 20%) |
| neg_read_into_f64_n1048576 | tenferro-cuda-direct | neg_read_into_f64_n1048576 untimed 296.7 ms is 6779% of the 4.4 ms timed region (budget 20%) |
| conj_into_c64_n1048576 | tenferro-cuda-direct | conj_into_c64_n1048576 untimed 295.4 ms is 5138% of the 5.7 ms timed region (budget 20%) |
| conj_read_into_c64_n1048576 | tenferro-cuda-direct | conj_read_into_c64_n1048576 untimed 289.3 ms is 5056% of the 5.7 ms timed region (budget 20%) |
| tensordot_f64_n262144 | tenferro-cuda-direct | tensordot_f64_n262144 untimed 2200.3 ms is 3996% of the 55.1 ms timed region (budget 20%) |
| vdot_read_f64_n262144 | tenferro-cuda-direct | vdot_read_f64_n262144 untimed 29.1 ms is 54% of the 53.6 ms timed region (budget 20%) |
| norm_squared_read_f64_n262144 | tenferro-cuda-direct | norm_squared_read_f64_n262144 untimed 16.3 ms is 30% of the 54.1 ms timed region (budget 20%) |
| axpby_read_into_accum_f64_n1048576 | tenferro-cuda-direct | axpby_read_into_accum_f64_n1048576 untimed 347.8 ms is 4574% of the 7.6 ms timed region (budget 20%) |
| dot_general_read_into_f64_s256 | tenferro-cuda-direct | dot_general_read_into_f64_s256 untimed 274.0 ms is 542% of the 50.5 ms timed region (budget 20%) |
| dot_general_read_into_accum_f64_s256 | tenferro-cuda-direct | dot_general_read_into_accum_f64_s256 untimed 289.8 ms is 534% of the 54.3 ms timed region (budget 20%) |
| dot_general_read_into_accum_cached_f64_s256 | tenferro-cuda-direct | dot_general_read_into_accum_cached_f64_s256 untimed 255.6 ms is 475% of the 53.8 ms timed region (budget 20%) |
| add_strided_read_f64_n1048576 | tenferro-cuda-direct | add_strided_read_f64_n1048576 untimed 118.3 ms is 955% of the 12.4 ms timed region (budget 20%) |
| mul_strided_read_f64_n1048576 | tenferro-cuda-direct | mul_strided_read_f64_n1048576 untimed 113.2 ms is 906% of the 12.5 ms timed region (budget 20%) |
| neg_strided_read_f64_n1048576 | tenferro-cuda-direct | neg_strided_read_f64_n1048576 untimed 95.0 ms is 1294% of the 7.3 ms timed region (budget 20%) |
| exp_strided_read_f64_n1048576 | tenferro-cuda-direct | exp_strided_read_f64_n1048576 untimed 93.6 ms is 1153% of the 8.1 ms timed region (budget 20%) |
| tanh_strided_read_f64_n1048576 | tenferro-cuda-direct | tanh_strided_read_f64_n1048576 untimed 103.4 ms is 1246% of the 8.3 ms timed region (budget 20%) |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_sum_strided_read_contiguous_axis_f64_n1048576 untimed 21.1 ms is 59% of the 35.5 ms timed region (budget 20%) |
| reduce_sum_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_sum_strided_read_strided_axis_f64_n1048576 untimed 40.3 ms is 83% of the 48.7 ms timed region (budget 20%) |
| conj_strided_read_c64_n1048576 | tenferro-cuda-direct | conj_strided_read_c64_n1048576 untimed 129.0 ms is 2052% of the 6.3 ms timed region (budget 20%) |
| dot_general_batch_contiguous_axis_f64_s256 | tenferro-cuda-direct | dot_general_batch_contiguous_axis_f64_s256 untimed 28.3 ms is 87% of the 32.5 ms timed region (budget 20%) |
| dot_general_batch_strided_axis_f64_s256 | tenferro-cuda-direct | dot_general_batch_strided_axis_f64_s256 untimed 33.9 ms is 60% of the 56.4 ms timed region (budget 20%) |
| dot_conj_l0r0_c64_n262144 | tenferro-cuda-direct | dot_conj_l0r0_c64_n262144 untimed 21.5 ms is 41% of the 52.0 ms timed region (budget 20%) |
| einsum_plan_owned_f64_s256 | tenferro-cuda-direct | einsum_plan_owned_f64_s256 untimed 9.1 ms is 29% of the 31.9 ms timed region (budget 20%) |
| einsum_plan_read_f64_s256 | tenferro-cuda-direct | einsum_plan_read_f64_s256 untimed 9.0 ms is 25% of the 35.4 ms timed region (budget 20%) |
| einsum_plan_strided_read_f64_s256 | tenferro-cuda-direct | einsum_plan_strided_read_f64_s256 untimed 8.4 ms is 24% of the 35.3 ms timed region (budget 20%) |
| einsum_plan_into_f64_s256 | tenferro-cuda-direct | einsum_plan_into_f64_s256 untimed 322.5 ms is 776% of the 41.6 ms timed region (budget 20%) |
| einsum_plan_read_into_f64_s256 | tenferro-cuda-direct | einsum_plan_read_into_f64_s256 untimed 295.9 ms is 708% of the 41.8 ms timed region (budget 20%) |
| einsum_plan_read_into_accum_f64_s256 | tenferro-cuda-direct | einsum_plan_read_into_accum_f64_s256 untimed 354.1 ms is 1073% of the 33.0 ms timed region (budget 20%) |
| einsum_plan_strided_read_into_f64_s256 | tenferro-cuda-direct | einsum_plan_strided_read_into_f64_s256 untimed 370.5 ms is 1191% of the 31.1 ms timed region (budget 20%) |
| einsum_plan_strided_read_into_accum_f64_s256 | tenferro-cuda-direct | einsum_plan_strided_read_into_accum_f64_s256 untimed 302.5 ms is 1003% of the 30.2 ms timed region (budget 20%) |
| sub_strided_read_f64_n1048576 | tenferro-cuda-direct | sub_strided_read_f64_n1048576 untimed 88.5 ms is 715% of the 12.4 ms timed region (budget 20%) |
| div_strided_read_f64_n1048576 | tenferro-cuda-direct | div_strided_read_f64_n1048576 untimed 92.4 ms is 707% of the 13.1 ms timed region (budget 20%) |
| rem_strided_read_f64_n1048576 | tenferro-cuda-direct | rem_strided_read_f64_n1048576 untimed 94.4 ms is 725% of the 13.0 ms timed region (budget 20%) |
| pow_strided_read_f64_n1048576 | tenferro-cuda-direct | pow_strided_read_f64_n1048576 untimed 100.4 ms is 515% of the 19.5 ms timed region (budget 20%) |
| maximum_strided_read_f64_n1048576 | tenferro-cuda-direct | maximum_strided_read_f64_n1048576 untimed 100.8 ms is 789% of the 12.8 ms timed region (budget 20%) |
| minimum_strided_read_f64_n1048576 | tenferro-cuda-direct | minimum_strided_read_f64_n1048576 untimed 90.9 ms is 715% of the 12.7 ms timed region (budget 20%) |
| abs_strided_read_f64_n1048576 | tenferro-cuda-direct | abs_strided_read_f64_n1048576 untimed 70.9 ms is 981% of the 7.2 ms timed region (budget 20%) |
| sign_strided_read_f64_n1048576 | tenferro-cuda-direct | sign_strided_read_f64_n1048576 untimed 70.0 ms is 922% of the 7.6 ms timed region (budget 20%) |
| expm1_strided_read_f64_n1048576 | tenferro-cuda-direct | expm1_strided_read_f64_n1048576 untimed 75.4 ms is 846% of the 8.9 ms timed region (budget 20%) |
| log_strided_read_f64_n1048576 | tenferro-cuda-direct | log_strided_read_f64_n1048576 untimed 74.3 ms is 775% of the 9.6 ms timed region (budget 20%) |
| log1p_strided_read_f64_n1048576 | tenferro-cuda-direct | log1p_strided_read_f64_n1048576 untimed 78.0 ms is 809% of the 9.6 ms timed region (budget 20%) |
| erf_strided_read_f64_n1048576 | tenferro-cuda-direct | erf_strided_read_f64_n1048576 untimed 89.7 ms is 870% of the 10.3 ms timed region (budget 20%) |
| sin_strided_read_f64_n1048576 | tenferro-cuda-direct | sin_strided_read_f64_n1048576 untimed 72.1 ms is 805% of the 9.0 ms timed region (budget 20%) |
| cos_strided_read_f64_n1048576 | tenferro-cuda-direct | cos_strided_read_f64_n1048576 untimed 75.7 ms is 835% of the 9.1 ms timed region (budget 20%) |
| sqrt_strided_read_f64_n1048576 | tenferro-cuda-direct | sqrt_strided_read_f64_n1048576 untimed 72.2 ms is 904% of the 8.0 ms timed region (budget 20%) |
| rsqrt_strided_read_f64_n1048576 | tenferro-cuda-direct | rsqrt_strided_read_f64_n1048576 untimed 82.6 ms is 1056% of the 7.8 ms timed region (budget 20%) |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_prod_strided_read_contiguous_axis_f64_n1048576 untimed 16.4 ms is 47% of the 34.5 ms timed region (budget 20%) |
| reduce_prod_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_prod_strided_read_strided_axis_f64_n1048576 untimed 34.9 ms is 71% of the 48.9 ms timed region (budget 20%) |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_max_strided_read_contiguous_axis_f64_n1048576 untimed 18.1 ms is 52% of the 34.5 ms timed region (budget 20%) |
| reduce_max_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_max_strided_read_strided_axis_f64_n1048576 untimed 35.3 ms is 73% of the 48.6 ms timed region (budget 20%) |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_min_strided_read_contiguous_axis_f64_n1048576 untimed 16.1 ms is 46% of the 34.9 ms timed region (budget 20%) |
| reduce_min_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_min_strided_read_strided_axis_f64_n1048576 untimed 34.9 ms is 70% of the 50.0 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 untimed 16.3 ms is 47% of the 34.6 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-direct | reduce_sum_squares_strided_read_strided_axis_f64_n1048576 untimed 34.4 ms is 74% of the 46.3 ms timed region (budget 20%) |
| add_into_f64_n1048576 | tenferro-cuda-eager | add_into_f64_n1048576 untimed 344.0 ms is 5391% of the 6.4 ms timed region (budget 20%) |
| add_read_into_f64_n1048576 | tenferro-cuda-eager | add_read_into_f64_n1048576 untimed 283.8 ms is 4401% of the 6.4 ms timed region (budget 20%) |
| sub_into_f64_n1048576 | tenferro-cuda-eager | sub_into_f64_n1048576 untimed 303.5 ms is 4778% of the 6.4 ms timed region (budget 20%) |
| sub_read_into_f64_n1048576 | tenferro-cuda-eager | sub_read_into_f64_n1048576 untimed 273.1 ms is 4355% of the 6.3 ms timed region (budget 20%) |
| mul_into_f64_n1048576 | tenferro-cuda-eager | mul_into_f64_n1048576 untimed 255.5 ms is 3966% of the 6.4 ms timed region (budget 20%) |
| mul_read_into_f64_n1048576 | tenferro-cuda-eager | mul_read_into_f64_n1048576 untimed 284.6 ms is 4460% of the 6.4 ms timed region (budget 20%) |
| div_into_f64_n1048576 | tenferro-cuda-eager | div_into_f64_n1048576 untimed 260.3 ms is 4027% of the 6.5 ms timed region (budget 20%) |
| div_read_into_f64_n1048576 | tenferro-cuda-eager | div_read_into_f64_n1048576 untimed 257.4 ms is 3980% of the 6.5 ms timed region (budget 20%) |
| neg_into_f64_n1048576 | tenferro-cuda-eager | neg_into_f64_n1048576 untimed 266.5 ms is 6326% of the 4.2 ms timed region (budget 20%) |
| neg_read_into_f64_n1048576 | tenferro-cuda-eager | neg_read_into_f64_n1048576 untimed 258.2 ms is 6148% of the 4.2 ms timed region (budget 20%) |
| conj_into_c64_n1048576 | tenferro-cuda-eager | conj_into_c64_n1048576 untimed 274.2 ms is 4779% of the 5.7 ms timed region (budget 20%) |
| conj_read_into_c64_n1048576 | tenferro-cuda-eager | conj_read_into_c64_n1048576 untimed 298.4 ms is 5190% of the 5.8 ms timed region (budget 20%) |
| tensordot_f64_n262144 | tenferro-cuda-eager | tensordot_f64_n262144 untimed 2121.8 ms is 3863% of the 54.9 ms timed region (budget 20%) |
| add_strided_read_f64_n1048576 | tenferro-cuda-eager | add_strided_read_f64_n1048576 untimed 85.3 ms is 684% of the 12.5 ms timed region (budget 20%) |
| mul_strided_read_f64_n1048576 | tenferro-cuda-eager | mul_strided_read_f64_n1048576 untimed 69.9 ms is 561% of the 12.5 ms timed region (budget 20%) |
| neg_strided_read_f64_n1048576 | tenferro-cuda-eager | neg_strided_read_f64_n1048576 untimed 67.5 ms is 914% of the 7.4 ms timed region (budget 20%) |
| exp_strided_read_f64_n1048576 | tenferro-cuda-eager | exp_strided_read_f64_n1048576 untimed 60.3 ms is 743% of the 8.1 ms timed region (budget 20%) |
| tanh_strided_read_f64_n1048576 | tenferro-cuda-eager | tanh_strided_read_f64_n1048576 untimed 64.4 ms is 780% of the 8.3 ms timed region (budget 20%) |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_sum_strided_read_contiguous_axis_f64_n1048576 untimed 15.5 ms is 45% of the 34.8 ms timed region (budget 20%) |
| reduce_sum_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_sum_strided_read_strided_axis_f64_n1048576 untimed 28.8 ms is 60% of the 48.2 ms timed region (budget 20%) |
| conj_strided_read_c64_n1048576 | tenferro-cuda-eager | conj_strided_read_c64_n1048576 untimed 89.1 ms is 1416% of the 6.3 ms timed region (budget 20%) |
| dot_general_batch_contiguous_axis_f64_s256 | tenferro-cuda-eager | dot_general_batch_contiguous_axis_f64_s256 untimed 21.8 ms is 68% of the 32.2 ms timed region (budget 20%) |
| dot_general_batch_strided_axis_f64_s256 | tenferro-cuda-eager | dot_general_batch_strided_axis_f64_s256 untimed 22.4 ms is 40% of the 55.9 ms timed region (budget 20%) |
| dot_conj_l0r0_c64_n262144 | tenferro-cuda-eager | dot_conj_l0r0_c64_n262144 untimed 13.8 ms is 27% of the 51.9 ms timed region (budget 20%) |
| sub_strided_read_f64_n1048576 | tenferro-cuda-eager | sub_strided_read_f64_n1048576 untimed 77.4 ms is 624% of the 12.4 ms timed region (budget 20%) |
| div_strided_read_f64_n1048576 | tenferro-cuda-eager | div_strided_read_f64_n1048576 untimed 85.1 ms is 650% of the 13.1 ms timed region (budget 20%) |
| rem_strided_read_f64_n1048576 | tenferro-cuda-eager | rem_strided_read_f64_n1048576 untimed 85.5 ms is 653% of the 13.1 ms timed region (budget 20%) |
| pow_strided_read_f64_n1048576 | tenferro-cuda-eager | pow_strided_read_f64_n1048576 untimed 88.1 ms is 450% of the 19.6 ms timed region (budget 20%) |
| maximum_strided_read_f64_n1048576 | tenferro-cuda-eager | maximum_strided_read_f64_n1048576 untimed 83.6 ms is 654% of the 12.8 ms timed region (budget 20%) |
| minimum_strided_read_f64_n1048576 | tenferro-cuda-eager | minimum_strided_read_f64_n1048576 untimed 85.6 ms is 671% of the 12.8 ms timed region (budget 20%) |
| abs_strided_read_f64_n1048576 | tenferro-cuda-eager | abs_strided_read_f64_n1048576 untimed 68.3 ms is 937% of the 7.3 ms timed region (budget 20%) |
| sign_strided_read_f64_n1048576 | tenferro-cuda-eager | sign_strided_read_f64_n1048576 untimed 61.0 ms is 799% of the 7.6 ms timed region (budget 20%) |
| expm1_strided_read_f64_n1048576 | tenferro-cuda-eager | expm1_strided_read_f64_n1048576 untimed 68.3 ms is 760% of the 9.0 ms timed region (budget 20%) |
| log_strided_read_f64_n1048576 | tenferro-cuda-eager | log_strided_read_f64_n1048576 untimed 67.9 ms is 702% of the 9.7 ms timed region (budget 20%) |
| log1p_strided_read_f64_n1048576 | tenferro-cuda-eager | log1p_strided_read_f64_n1048576 untimed 78.1 ms is 805% of the 9.7 ms timed region (budget 20%) |
| erf_strided_read_f64_n1048576 | tenferro-cuda-eager | erf_strided_read_f64_n1048576 untimed 96.0 ms is 929% of the 10.3 ms timed region (budget 20%) |
| sin_strided_read_f64_n1048576 | tenferro-cuda-eager | sin_strided_read_f64_n1048576 untimed 60.6 ms is 672% of the 9.0 ms timed region (budget 20%) |
| cos_strided_read_f64_n1048576 | tenferro-cuda-eager | cos_strided_read_f64_n1048576 untimed 62.2 ms is 678% of the 9.2 ms timed region (budget 20%) |
| sqrt_strided_read_f64_n1048576 | tenferro-cuda-eager | sqrt_strided_read_f64_n1048576 untimed 62.0 ms is 770% of the 8.1 ms timed region (budget 20%) |
| rsqrt_strided_read_f64_n1048576 | tenferro-cuda-eager | rsqrt_strided_read_f64_n1048576 untimed 83.9 ms is 1067% of the 7.9 ms timed region (budget 20%) |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_prod_strided_read_contiguous_axis_f64_n1048576 untimed 12.0 ms is 35% of the 34.2 ms timed region (budget 20%) |
| reduce_prod_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_prod_strided_read_strided_axis_f64_n1048576 untimed 31.9 ms is 66% of the 48.0 ms timed region (budget 20%) |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_max_strided_read_contiguous_axis_f64_n1048576 untimed 11.5 ms is 33% of the 34.8 ms timed region (budget 20%) |
| reduce_max_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_max_strided_read_strided_axis_f64_n1048576 untimed 30.9 ms is 64% of the 48.1 ms timed region (budget 20%) |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_min_strided_read_contiguous_axis_f64_n1048576 untimed 11.7 ms is 34% of the 34.7 ms timed region (budget 20%) |
| reduce_min_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_min_strided_read_strided_axis_f64_n1048576 untimed 31.0 ms is 63% of the 48.9 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 untimed 11.9 ms is 35% of the 34.4 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 | tenferro-cuda-eager | reduce_sum_squares_strided_read_strided_axis_f64_n1048576 untimed 31.1 ms is 67% of the 46.3 ms timed region (budget 20%) |
| add_into_f64_n1048576 | pytorch-cuda | add_into_f64_n1048576 untimed 267.2 ms is 4600% of the 5.8 ms timed region (budget 20%) |
| add_read_into_f64_n1048576 | pytorch-cuda | add_read_into_f64_n1048576 untimed 126.3 ms is 2238% of the 5.6 ms timed region (budget 20%) |
| sub_into_f64_n1048576 | pytorch-cuda | sub_into_f64_n1048576 untimed 114.7 ms is 1970% of the 5.8 ms timed region (budget 20%) |
| sub_read_into_f64_n1048576 | pytorch-cuda | sub_read_into_f64_n1048576 untimed 117.9 ms is 1998% of the 5.9 ms timed region (budget 20%) |
| mul_into_f64_n1048576 | pytorch-cuda | mul_into_f64_n1048576 untimed 120.1 ms is 2029% of the 5.9 ms timed region (budget 20%) |
| mul_read_into_f64_n1048576 | pytorch-cuda | mul_read_into_f64_n1048576 untimed 114.8 ms is 1934% of the 5.9 ms timed region (budget 20%) |
| div_into_f64_n1048576 | pytorch-cuda | div_into_f64_n1048576 untimed 123.0 ms is 1961% of the 6.3 ms timed region (budget 20%) |
| div_read_into_f64_n1048576 | pytorch-cuda | div_read_into_f64_n1048576 untimed 114.7 ms is 1821% of the 6.3 ms timed region (budget 20%) |
| neg_into_f64_n1048576 | pytorch-cuda | neg_into_f64_n1048576 untimed 128.2 ms is 3464% of the 3.7 ms timed region (budget 20%) |
| neg_read_into_f64_n1048576 | pytorch-cuda | neg_read_into_f64_n1048576 untimed 130.7 ms is 3489% of the 3.7 ms timed region (budget 20%) |
| conj_into_c64_n1048576 | pytorch-cuda | conj_into_c64_n1048576 untimed 166.3 ms is 2891% of the 5.8 ms timed region (budget 20%) |
| conj_read_into_c64_n1048576 | pytorch-cuda | conj_read_into_c64_n1048576 untimed 164.3 ms is 2848% of the 5.8 ms timed region (budget 20%) |
| tensordot_f64_n262144 | pytorch-cuda | tensordot_f64_n262144 untimed 85.1 ms is 172% of the 49.4 ms timed region (budget 20%) |
| vdot_read_f64_n262144 | pytorch-cuda | vdot_read_f64_n262144 untimed 11.7 ms is 28% of the 41.6 ms timed region (budget 20%) |
| norm_squared_read_f64_n262144 | pytorch-cuda | norm_squared_read_f64_n262144 untimed 9.4 ms is 22% of the 42.8 ms timed region (budget 20%) |
| axpby_read_into_accum_f64_n1048576 | pytorch-cuda | axpby_read_into_accum_f64_n1048576 untimed 129.5 ms is 1735% of the 7.5 ms timed region (budget 20%) |
| dot_general_read_into_f64_s256 | pytorch-cuda | dot_general_read_into_f64_s256 untimed 50.3 ms is 108% of the 46.5 ms timed region (budget 20%) |
| dot_general_read_into_accum_f64_s256 | pytorch-cuda | dot_general_read_into_accum_f64_s256 untimed 58.2 ms is 116% of the 50.1 ms timed region (budget 20%) |
| dot_general_read_into_accum_cached_f64_s256 | pytorch-cuda | dot_general_read_into_accum_cached_f64_s256 untimed 44.4 ms is 88% of the 50.3 ms timed region (budget 20%) |
| add_strided_read_f64_n1048576 | pytorch-cuda | add_strided_read_f64_n1048576 untimed 148.8 ms is 2512% of the 5.9 ms timed region (budget 20%) |
| mul_strided_read_f64_n1048576 | pytorch-cuda | mul_strided_read_f64_n1048576 untimed 132.2 ms is 2255% of the 5.9 ms timed region (budget 20%) |
| neg_strided_read_f64_n1048576 | pytorch-cuda | neg_strided_read_f64_n1048576 untimed 124.3 ms is 3304% of the 3.8 ms timed region (budget 20%) |
| exp_strided_read_f64_n1048576 | pytorch-cuda | exp_strided_read_f64_n1048576 untimed 145.9 ms is 3666% of the 4.0 ms timed region (budget 20%) |
| tanh_strided_read_f64_n1048576 | pytorch-cuda | tanh_strided_read_f64_n1048576 untimed 138.4 ms is 3531% of the 3.9 ms timed region (budget 20%) |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_sum_strided_read_contiguous_axis_f64_n1048576 untimed 38.6 ms is 114% of the 33.8 ms timed region (budget 20%) |
| reduce_sum_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | reduce_sum_strided_read_strided_axis_f64_n1048576 untimed 21.8 ms is 41% of the 52.7 ms timed region (budget 20%) |
| conj_strided_read_c64_n1048576 | pytorch-cuda | conj_strided_read_c64_n1048576 untimed 207.0 ms is 3564% of the 5.8 ms timed region (budget 20%) |
| dot_general_batch_contiguous_axis_f64_s256 | pytorch-cuda | dot_general_batch_contiguous_axis_f64_s256 untimed 33.0 ms is 96% of the 34.4 ms timed region (budget 20%) |
| dot_general_batch_strided_axis_f64_s256 | pytorch-cuda | dot_general_batch_strided_axis_f64_s256 untimed 24.2 ms is 59% of the 41.2 ms timed region (budget 20%) |
| dot_conj_l0r0_c64_n262144 | pytorch-cuda | dot_conj_l0r0_c64_n262144 untimed 14.2 ms is 29% of the 48.8 ms timed region (budget 20%) |
| einsum_plan_owned_f64_s256 | pytorch-cuda | einsum_plan_owned_f64_s256 untimed 16.7 ms is 33% of the 50.3 ms timed region (budget 20%) |
| einsum_plan_read_f64_s256 | pytorch-cuda | einsum_plan_read_f64_s256 untimed 16.7 ms is 30% of the 54.9 ms timed region (budget 20%) |
| einsum_plan_strided_read_f64_s256 | pytorch-cuda | einsum_plan_strided_read_f64_s256 untimed 17.2 ms is 32% of the 53.6 ms timed region (budget 20%) |
| einsum_plan_into_f64_s256 | pytorch-cuda | einsum_plan_into_f64_s256 untimed 14.4 ms is 32% of the 45.1 ms timed region (budget 20%) |
| einsum_plan_read_into_f64_s256 | pytorch-cuda | einsum_plan_read_into_f64_s256 untimed 23.6 ms is 53% of the 44.7 ms timed region (budget 20%) |
| einsum_plan_read_into_accum_f64_s256 | pytorch-cuda | einsum_plan_read_into_accum_f64_s256 untimed 49.8 ms is 96% of the 52.0 ms timed region (budget 20%) |
| einsum_plan_strided_read_into_f64_s256 | pytorch-cuda | einsum_plan_strided_read_into_f64_s256 untimed 17.8 ms is 38% of the 47.5 ms timed region (budget 20%) |
| einsum_plan_strided_read_into_accum_f64_s256 | pytorch-cuda | einsum_plan_strided_read_into_accum_f64_s256 untimed 48.7 ms is 90% of the 53.8 ms timed region (budget 20%) |
| sub_strided_read_f64_n1048576 | pytorch-cuda | sub_strided_read_f64_n1048576 untimed 145.4 ms is 2362% of the 6.2 ms timed region (budget 20%) |
| div_strided_read_f64_n1048576 | pytorch-cuda | div_strided_read_f64_n1048576 untimed 136.5 ms is 2172% of the 6.3 ms timed region (budget 20%) |
| rem_strided_read_f64_n1048576 | pytorch-cuda | rem_strided_read_f64_n1048576 untimed 164.6 ms is 2741% of the 6.0 ms timed region (budget 20%) |
| pow_strided_read_f64_n1048576 | pytorch-cuda | pow_strided_read_f64_n1048576 untimed 163.8 ms is 1163% of the 14.1 ms timed region (budget 20%) |
| maximum_strided_read_f64_n1048576 | pytorch-cuda | maximum_strided_read_f64_n1048576 untimed 145.8 ms is 2430% of the 6.0 ms timed region (budget 20%) |
| minimum_strided_read_f64_n1048576 | pytorch-cuda | minimum_strided_read_f64_n1048576 untimed 116.9 ms is 2000% of the 5.8 ms timed region (budget 20%) |
| abs_strided_read_f64_n1048576 | pytorch-cuda | abs_strided_read_f64_n1048576 untimed 106.4 ms is 2308% of the 4.6 ms timed region (budget 20%) |
| sign_strided_read_f64_n1048576 | pytorch-cuda | sign_strided_read_f64_n1048576 untimed 104.9 ms is 2803% of the 3.7 ms timed region (budget 20%) |
| expm1_strided_read_f64_n1048576 | pytorch-cuda | expm1_strided_read_f64_n1048576 untimed 108.6 ms is 2318% of the 4.7 ms timed region (budget 20%) |
| log_strided_read_f64_n1048576 | pytorch-cuda | log_strided_read_f64_n1048576 untimed 119.0 ms is 1972% of the 6.0 ms timed region (budget 20%) |
| log1p_strided_read_f64_n1048576 | pytorch-cuda | log1p_strided_read_f64_n1048576 untimed 126.6 ms is 2011% of the 6.3 ms timed region (budget 20%) |
| erf_strided_read_f64_n1048576 | pytorch-cuda | erf_strided_read_f64_n1048576 untimed 121.1 ms is 1754% of the 6.9 ms timed region (budget 20%) |
| sin_strided_read_f64_n1048576 | pytorch-cuda | sin_strided_read_f64_n1048576 untimed 124.3 ms is 2351% of the 5.3 ms timed region (budget 20%) |
| cos_strided_read_f64_n1048576 | pytorch-cuda | cos_strided_read_f64_n1048576 untimed 129.6 ms is 2447% of the 5.3 ms timed region (budget 20%) |
| sqrt_strided_read_f64_n1048576 | pytorch-cuda | sqrt_strided_read_f64_n1048576 untimed 134.1 ms is 3583% of the 3.7 ms timed region (budget 20%) |
| rsqrt_strided_read_f64_n1048576 | pytorch-cuda | rsqrt_strided_read_f64_n1048576 untimed 128.4 ms is 3439% of the 3.7 ms timed region (budget 20%) |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_prod_strided_read_contiguous_axis_f64_n1048576 untimed 18.9 ms is 56% of the 33.4 ms timed region (budget 20%) |
| reduce_prod_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | reduce_prod_strided_read_strided_axis_f64_n1048576 untimed 18.0 ms is 34% of the 53.2 ms timed region (budget 20%) |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_max_strided_read_contiguous_axis_f64_n1048576 untimed 20.0 ms is 59% of the 34.1 ms timed region (budget 20%) |
| reduce_max_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | reduce_max_strided_read_strided_axis_f64_n1048576 untimed 19.8 ms is 38% of the 52.7 ms timed region (budget 20%) |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_min_strided_read_contiguous_axis_f64_n1048576 untimed 20.0 ms is 59% of the 34.0 ms timed region (budget 20%) |
| reduce_min_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | reduce_min_strided_read_strided_axis_f64_n1048576 untimed 20.2 ms is 38% of the 52.8 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 | pytorch-cuda | reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 untimed 16.9 ms is 49% of the 34.4 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 | pytorch-cuda | reduce_sum_squares_strided_read_strided_axis_f64_n1048576 untimed 14.6 ms is 36% of the 40.9 ms timed region (budget 20%) |
| tensordot_f64_n262144 | jax-cuda | tensordot_f64_n262144 untimed 1037.7 ms is 2869% of the 36.2 ms timed region (budget 20%) |
| vdot_read_f64_n262144 | jax-cuda | vdot_read_f64_n262144 untimed 227.5 ms is 579% of the 39.3 ms timed region (budget 20%) |
| norm_squared_read_f64_n262144 | jax-cuda | norm_squared_read_f64_n262144 untimed 11.8 ms is 32% of the 37.3 ms timed region (budget 20%) |
| add_strided_read_f64_n1048576 | jax-cuda | add_strided_read_f64_n1048576 untimed 466.1 ms is 1384% of the 33.7 ms timed region (budget 20%) |
| mul_strided_read_f64_n1048576 | jax-cuda | mul_strided_read_f64_n1048576 untimed 280.4 ms is 844% of the 33.2 ms timed region (budget 20%) |
| neg_strided_read_f64_n1048576 | jax-cuda | neg_strided_read_f64_n1048576 untimed 231.6 ms is 756% of the 30.6 ms timed region (budget 20%) |
| exp_strided_read_f64_n1048576 | jax-cuda | exp_strided_read_f64_n1048576 untimed 264.3 ms is 974% of the 27.1 ms timed region (budget 20%) |
| tanh_strided_read_f64_n1048576 | jax-cuda | tanh_strided_read_f64_n1048576 untimed 253.4 ms is 951% of the 26.6 ms timed region (budget 20%) |
| reduce_sum_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | reduce_sum_strided_read_contiguous_axis_f64_n1048576 untimed 245.7 ms is 974% of the 25.2 ms timed region (budget 20%) |
| reduce_sum_strided_read_strided_axis_f64_n1048576 | jax-cuda | reduce_sum_strided_read_strided_axis_f64_n1048576 untimed 286.3 ms is 936% of the 30.6 ms timed region (budget 20%) |
| conj_strided_read_c64_n1048576 | jax-cuda | conj_strided_read_c64_n1048576 untimed 488.4 ms is 2687% of the 18.2 ms timed region (budget 20%) |
| dot_general_batch_contiguous_axis_f64_s256 | jax-cuda | dot_general_batch_contiguous_axis_f64_s256 untimed 1051.2 ms is 2434% of the 43.2 ms timed region (budget 20%) |
| dot_general_batch_strided_axis_f64_s256 | jax-cuda | dot_general_batch_strided_axis_f64_s256 untimed 868.2 ms is 2141% of the 40.6 ms timed region (budget 20%) |
| dot_conj_l0r0_c64_n262144 | jax-cuda | dot_conj_l0r0_c64_n262144 untimed 106.4 ms is 277% of the 38.3 ms timed region (budget 20%) |
| einsum_plan_owned_f64_s256 | jax-cuda | einsum_plan_owned_f64_s256 untimed 704.3 ms is 1879% of the 37.5 ms timed region (budget 20%) |
| einsum_plan_read_f64_s256 | jax-cuda | einsum_plan_read_f64_s256 untimed 14.5 ms is 50% of the 29.3 ms timed region (budget 20%) |
| einsum_plan_strided_read_f64_s256 | jax-cuda | einsum_plan_strided_read_f64_s256 untimed 304.1 ms is 994% of the 30.6 ms timed region (budget 20%) |
| sub_strided_read_f64_n1048576 | jax-cuda | sub_strided_read_f64_n1048576 untimed 321.9 ms is 940% of the 34.2 ms timed region (budget 20%) |
| div_strided_read_f64_n1048576 | jax-cuda | div_strided_read_f64_n1048576 untimed 478.6 ms is 1484% of the 32.3 ms timed region (budget 20%) |
| rem_strided_read_f64_n1048576 | jax-cuda | rem_strided_read_f64_n1048576 untimed 375.4 ms is 1066% of the 35.2 ms timed region (budget 20%) |
| pow_strided_read_f64_n1048576 | jax-cuda | pow_strided_read_f64_n1048576 untimed 355.9 ms is 769% of the 46.3 ms timed region (budget 20%) |
| maximum_strided_read_f64_n1048576 | jax-cuda | maximum_strided_read_f64_n1048576 untimed 253.4 ms is 619% of the 41.0 ms timed region (budget 20%) |
| minimum_strided_read_f64_n1048576 | jax-cuda | minimum_strided_read_f64_n1048576 untimed 283.9 ms is 699% of the 40.6 ms timed region (budget 20%) |
| abs_strided_read_f64_n1048576 | jax-cuda | abs_strided_read_f64_n1048576 untimed 217.2 ms is 802% of the 27.1 ms timed region (budget 20%) |
| sign_strided_read_f64_n1048576 | jax-cuda | sign_strided_read_f64_n1048576 untimed 266.9 ms is 980% of the 27.2 ms timed region (budget 20%) |
| expm1_strided_read_f64_n1048576 | jax-cuda | expm1_strided_read_f64_n1048576 untimed 267.6 ms is 992% of the 27.0 ms timed region (budget 20%) |
| log_strided_read_f64_n1048576 | jax-cuda | log_strided_read_f64_n1048576 untimed 285.8 ms is 1080% of the 26.5 ms timed region (budget 20%) |
| log1p_strided_read_f64_n1048576 | jax-cuda | log1p_strided_read_f64_n1048576 untimed 294.1 ms is 1091% of the 27.0 ms timed region (budget 20%) |
| erf_strided_read_f64_n1048576 | jax-cuda | erf_strided_read_f64_n1048576 untimed 264.6 ms is 717% of the 36.9 ms timed region (budget 20%) |
| sin_strided_read_f64_n1048576 | jax-cuda | sin_strided_read_f64_n1048576 untimed 316.3 ms is 1168% of the 27.1 ms timed region (budget 20%) |
| cos_strided_read_f64_n1048576 | jax-cuda | cos_strided_read_f64_n1048576 untimed 290.1 ms is 1079% of the 26.9 ms timed region (budget 20%) |
| sqrt_strided_read_f64_n1048576 | jax-cuda | sqrt_strided_read_f64_n1048576 untimed 253.4 ms is 925% of the 27.4 ms timed region (budget 20%) |
| rsqrt_strided_read_f64_n1048576 | jax-cuda | rsqrt_strided_read_f64_n1048576 untimed 247.4 ms is 690% of the 35.9 ms timed region (budget 20%) |
| reduce_prod_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | reduce_prod_strided_read_contiguous_axis_f64_n1048576 untimed 253.1 ms is 523% of the 48.4 ms timed region (budget 20%) |
| reduce_prod_strided_read_strided_axis_f64_n1048576 | jax-cuda | reduce_prod_strided_read_strided_axis_f64_n1048576 untimed 297.0 ms is 714% of the 41.6 ms timed region (budget 20%) |
| reduce_max_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | reduce_max_strided_read_contiguous_axis_f64_n1048576 untimed 352.1 ms is 846% of the 41.6 ms timed region (budget 20%) |
| reduce_max_strided_read_strided_axis_f64_n1048576 | jax-cuda | reduce_max_strided_read_strided_axis_f64_n1048576 untimed 498.7 ms is 1117% of the 44.6 ms timed region (budget 20%) |
| reduce_min_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | reduce_min_strided_read_contiguous_axis_f64_n1048576 untimed 169.0 ms is 536% of the 31.5 ms timed region (budget 20%) |
| reduce_min_strided_read_strided_axis_f64_n1048576 | jax-cuda | reduce_min_strided_read_strided_axis_f64_n1048576 untimed 252.2 ms is 783% of the 32.2 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 | jax-cuda | reduce_sum_squares_strided_read_contiguous_axis_f64_n1048576 untimed 311.1 ms is 916% of the 34.0 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_strided_axis_f64_n1048576 | jax-cuda | reduce_sum_squares_strided_read_strided_axis_f64_n1048576 untimed 122.4 ms is 344% of the 35.6 ms timed region (budget 20%) |
