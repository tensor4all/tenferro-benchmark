# gpu/reuse_contraction: CUDA public API benchmark

Measured cells: **189**. Unsupported cells: **35**, including **0** numerically verified but timing-excluded cells. Unsupported cells do not count as measured coverage.

Logical traffic: this run measured a plain device copy of 67108864 bytes at **1456.5 GB/s** on this device. Every record carries the logical bytes the case must move per operation and the ratio of the case's implied rate to that copy rate, in the sampling table below. Logical bytes are the declared array sizes, not device DRAM traffic: a case whose operands stay in cache moves less DRAM than its arrays suggest, so a ratio above 1 is recorded, not rejected.

Raw run: `data/results/nvidia-gpu/gpu/reuse_contraction/20261212_082447/`.

Isolated public APIs and explicit unsupported timing contracts. Issue 155.

This run did not compile: no NVRTC module was built in any of its arms. That describes this run only, and does not show that the CUDA artifact cache was warm.

Values are median (IQR) **µs per operation**. Samples time batches of declared operations plus device synchronization; retained output memory is limited to 256 MiB. Batch counts and raw durations are preserved in JSONL.

Cases marked † (**19** of 56) were sampled with a different number of operations per sample on different arms (see Ops/sample in the sampling table). Each value is still per operation, but the arms amortise launch and synchronization over different batch sizes, so a ratio between their columns is approximate and is not presented as a like-for-like comparison.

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
| add_into_f64_n1048576 | 14.110 (0.228) | 11.959 (0.100) | unsupported |
| add_read_into_f64_n1048576 | 13.679 (0.644) | 11.861 (0.104) | unsupported |
| sub_into_f64_n1048576 | 14.130 (0.459) | 11.909 (0.214) | unsupported |
| sub_read_into_f64_n1048576 | 14.151 (0.143) | 12.145 (0.107) | unsupported |
| mul_into_f64_n1048576 | 14.091 (0.225) | 12.257 (0.085) | unsupported |
| mul_read_into_f64_n1048576 | 13.832 (0.608) | 12.225 (0.361) | unsupported |
| div_into_f64_n1048576 | 13.882 (0.238) | 13.162 (0.077) | unsupported |
| div_read_into_f64_n1048576 | 13.820 (0.718) | 13.152 (0.120) | unsupported |
| neg_into_f64_n1048576 | 8.821 (0.027) | 7.850 (0.068) | unsupported |
| neg_read_into_f64_n1048576 | 8.784 (0.030) | 7.843 (0.034) | unsupported |
| conj_into_c64_n1048576 | 23.890 (0.068) | 23.873 (0.234) | unsupported |
| conj_read_into_c64_n1048576 | 23.867 (0.061) | 23.930 (0.181) | unsupported |
| tensordot_f64_n262144 † | 28.470 (0.449) | 25.984 (1.092) | 142.051 (1.711) |
| vdot_read_f64_n262144 † | 11.464 (0.120) | 9.750 (0.104) | 36.094 (1.184) |
| norm_squared_read_f64_n262144 † | 11.080 (0.009) | 9.329 (0.008) | 36.272 (0.794) |
| axpby_read_into_accum_f64_n1048576 † | 186.073 (50.085) | 15.566 (0.123) | unsupported |
| dot_general_read_into_f64_s256 | 7.644 (0.007) | 7.593 (0.005) | unsupported |
| dot_general_read_into_accum_f64_s256 | 8.919 (0.017) | 8.899 (0.004) | unsupported |
| dot_general_read_into_accum_cached_f64_s256 | 8.914 (0.014) | 8.892 (0.009) | unsupported |
| add_strided_read_f64_n1048576 | 35.007 (0.070) | 12.501 (0.177) | 36.107 (1.595) |
| mul_strided_read_f64_n1048576 | 34.976 (0.066) | 12.101 (0.128) | 35.631 (1.288) |
| neg_strided_read_f64_n1048576 | 19.110 (0.042) | 7.786 (0.071) | 34.963 (1.048) |
| exp_strided_read_f64_n1048576 | 19.231 (0.046) | 8.209 (0.053) | 31.736 (0.798) |
| tanh_strided_read_f64_n1048576 | 19.230 (0.030) | 8.103 (0.036) | 30.995 (1.283) |
| reduce_sum_strided_read_f64_n1048576 † | 35.930 (0.068) (superseded) | 13.548 (0.014) (superseded) | 33.544 (0.578) (superseded) |
| conj_strided_read_c64_n1048576 | 29.816 (0.182) | 23.928 (0.138) | 33.881 (0.515) |
| dot_general_batch_f64_s256 † | 11.984 (0.018) (superseded) | 16.598 (0.025) (superseded) | 51.607 (2.008) (superseded) |
| dot_conj_l0r0_c64_n262144 † | 24.461 (0.013) | 12.605 (0.014) | 35.991 (0.870) |
| einsum_plan_owned_f64_s256 † | 9.025 (0.104) | 8.070 (0.014) | 31.823 (0.847) |
| einsum_plan_read_f64_s256 † | 9.248 (0.045) | 8.076 (0.011) | 32.794 (0.791) |
| einsum_plan_strided_read_f64_s256 † | 21.143 (0.016) | 7.903 (0.012) | 63.409 (1.507) |
| einsum_plan_into_f64_s256 † | 6.855 (0.040) | 8.060 (0.012) | unsupported |
| einsum_plan_read_into_f64_s256 † | 6.101 (0.005) | 8.068 (0.009) | unsupported |
| einsum_plan_read_into_accum_f64_s256 † | 7.386 (0.007) | 9.031 (0.015) | unsupported |
| einsum_plan_strided_read_into_f64_s256 † | 18.421 (0.036) | 7.890 (0.010) | unsupported |
| einsum_plan_strided_read_into_accum_f64_s256 † | 19.703 (0.044) | 8.961 (0.012) | unsupported |
| sub_strided_read_f64_n1048576 | 34.985 (0.085) | 12.631 (0.100) | 35.551 (0.802) |
| div_strided_read_f64_n1048576 | 35.062 (0.037) | 13.086 (0.126) | 33.711 (1.124) |
| rem_strided_read_f64_n1048576 | 35.019 (0.079) | 12.481 (0.152) | 31.322 (1.168) |
| pow_strided_read_f64_n1048576 | 36.700 (0.065) | 29.248 (0.054) | 36.357 (1.410) |
| maximum_strided_read_f64_n1048576 | 35.468 (0.069) | 12.450 (0.179) | 35.706 (0.631) |
| minimum_strided_read_f64_n1048576 | 34.906 (0.058) | 12.091 (0.123) | 32.509 (1.478) |
| abs_strided_read_f64_n1048576 | 19.043 (0.032) | 7.817 (0.056) | 26.915 (0.797) |
| sign_strided_read_f64_n1048576 | 19.133 (0.048) | 7.781 (0.064) | 30.777 (0.952) |
| expm1_strided_read_f64_n1048576 | 19.415 (0.040) | 9.759 (0.037) | 30.569 (1.388) |
| log_strided_read_f64_n1048576 | 19.714 (0.034) | 12.537 (0.046) | 27.630 (1.362) |
| log1p_strided_read_f64_n1048576 | 19.711 (0.017) | 12.989 (0.039) | 27.970 (1.087) |
| erf_strided_read_f64_n1048576 | 20.028 (0.052) | 14.396 (0.079) | 39.106 (2.720) |
| sin_strided_read_f64_n1048576 | 21.358 (0.046) | 11.011 (0.051) | 30.270 (1.186) |
| cos_strided_read_f64_n1048576 | 21.357 (0.051) | 11.150 (0.041) | 30.290 (1.311) |
| sqrt_strided_read_f64_n1048576 | 19.169 (0.055) | 7.784 (0.045) | 30.263 (0.946) |
| rsqrt_strided_read_f64_n1048576 | 19.125 (0.067) | 7.833 (0.071) | 38.970 (2.281) |
| reduce_prod_strided_read_f64_n1048576 † | 35.347 (0.062) (superseded) | 13.571 (0.023) (superseded) | 45.870 (1.041) (superseded) |
| reduce_max_strided_read_f64_n1048576 † | 35.961 (0.085) (superseded) | 13.619 (0.011) (superseded) | 68.921 (1.266) (superseded) |
| reduce_min_strided_read_f64_n1048576 † | 35.874 (0.075) (superseded) | 13.644 (0.011) (superseded) | 65.378 (0.687) (superseded) |
| reduce_sum_squares_strided_read_f64_n1048576 † | 35.788 (0.073) (superseded) | 21.325 (0.029) (superseded) | 1391.263 (398.769) (superseded) |

## API-inclusive eager results

These values include eager dispatch through the `EagerTensor` API and any AD bookkeeping or output wrapping performed by the call.

| Case | tenferro-cuda-eager |
| --- | ---: |
| add_into_f64_n1048576 | 13.705 (0.456) |
| add_read_into_f64_n1048576 | 14.046 (0.299) |
| sub_into_f64_n1048576 | 13.978 (0.305) |
| sub_read_into_f64_n1048576 | 13.279 (0.680) |
| mul_into_f64_n1048576 | 13.900 (0.964) |
| mul_read_into_f64_n1048576 | 13.501 (0.712) |
| div_into_f64_n1048576 | 13.240 (0.540) |
| div_read_into_f64_n1048576 | 13.920 (0.521) |
| neg_into_f64_n1048576 | 8.780 (0.050) |
| neg_read_into_f64_n1048576 | 8.792 (0.025) |
| conj_into_c64_n1048576 | 23.871 (0.094) |
| conj_read_into_c64_n1048576 | 23.851 (0.107) |
| tensordot_f64_n262144 † | 28.504 (0.482) |
| vdot_read_f64_n262144 † | unsupported |
| norm_squared_read_f64_n262144 † | unsupported |
| axpby_read_into_accum_f64_n1048576 † | unsupported |
| dot_general_read_into_f64_s256 | unsupported |
| dot_general_read_into_accum_f64_s256 | unsupported |
| dot_general_read_into_accum_cached_f64_s256 | unsupported |
| add_strided_read_f64_n1048576 | 35.045 (0.065) |
| mul_strided_read_f64_n1048576 | 34.647 (0.062) |
| neg_strided_read_f64_n1048576 | 19.151 (0.044) |
| exp_strided_read_f64_n1048576 | 19.293 (0.030) |
| tanh_strided_read_f64_n1048576 | 19.286 (0.039) |
| reduce_sum_strided_read_f64_n1048576 † | 35.285 (0.041) (superseded) |
| conj_strided_read_c64_n1048576 | 29.516 (0.227) |
| dot_general_batch_f64_s256 † | 12.035 (0.026) (superseded) |
| dot_conj_l0r0_c64_n262144 † | 24.472 (0.017) |
| einsum_plan_owned_f64_s256 † | unsupported |
| einsum_plan_read_f64_s256 † | unsupported |
| einsum_plan_strided_read_f64_s256 † | unsupported |
| einsum_plan_into_f64_s256 † | unsupported |
| einsum_plan_read_into_f64_s256 † | unsupported |
| einsum_plan_read_into_accum_f64_s256 † | unsupported |
| einsum_plan_strided_read_into_f64_s256 † | unsupported |
| einsum_plan_strided_read_into_accum_f64_s256 † | unsupported |
| sub_strided_read_f64_n1048576 | 34.683 (0.042) |
| div_strided_read_f64_n1048576 | 34.647 (0.035) |
| rem_strided_read_f64_n1048576 | 34.718 (0.060) |
| pow_strided_read_f64_n1048576 | 36.452 (0.036) |
| maximum_strided_read_f64_n1048576 | 34.670 (0.060) |
| minimum_strided_read_f64_n1048576 | 34.681 (0.064) |
| abs_strided_read_f64_n1048576 | 19.186 (0.041) |
| sign_strided_read_f64_n1048576 | 19.206 (0.058) |
| expm1_strided_read_f64_n1048576 | 19.476 (0.039) |
| log_strided_read_f64_n1048576 | 19.743 (0.024) |
| log1p_strided_read_f64_n1048576 | 19.749 (0.048) |
| erf_strided_read_f64_n1048576 | 20.091 (0.033) |
| sin_strided_read_f64_n1048576 | 21.620 (0.028) |
| cos_strided_read_f64_n1048576 | 21.619 (0.036) |
| sqrt_strided_read_f64_n1048576 | 19.221 (0.033) |
| rsqrt_strided_read_f64_n1048576 | 19.169 (0.024) |
| reduce_prod_strided_read_f64_n1048576 † | 34.941 (0.040) (superseded) |
| reduce_max_strided_read_f64_n1048576 † | 35.778 (0.091) (superseded) |
| reduce_min_strided_read_f64_n1048576 † | 35.170 (0.043) (superseded) |
| reduce_sum_squares_strided_read_f64_n1048576 † | 35.107 (0.038) (superseded) |

## Sampling

| Case | Backend | Ops/sample | Samples | Median batch ms | Bytes/op | Copy ratio | Verification error/tolerance |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| abs_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 0.861 | 16777216 | 0.428 | 0 |
| abs_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.250 | 16777216 | 1.474 | 0 |
| abs_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.609 | 16777216 | 0.605 | 0 |
| abs_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.614 | 16777216 | 0.600 | 0 |
| add_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| add_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.383 | 25165824 | 1.445 | 0 |
| add_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.452 | 25165824 | 1.225 | 0 |
| add_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.439 | 25165824 | 1.261 | 0 |
| add_read_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| add_read_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.380 | 25165824 | 1.457 | 0 |
| add_read_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.438 | 25165824 | 1.263 | 0 |
| add_read_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.449 | 25165824 | 1.230 | 0 |
| add_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.155 | 25165824 | 0.479 | 0 |
| add_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.400 | 25165824 | 1.382 | 0 |
| add_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 1.120 | 25165824 | 0.494 | 0 |
| add_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 1.121 | 25165824 | 0.493 | 0 |
| axpby_read_into_accum_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No verified single-call scaled Ref update for alpha=0.5/beta=1; public Ref.addupdate has no alpha parameter. |
| axpby_read_into_accum_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.498 | 25165824 | 1.110 | 0 |
| axpby_read_into_accum_f64_n1048576 | tenferro-cuda-direct | 16 | 15 | 2.977 | 25165824 | 0.093 | 0 |
| axpby_read_into_accum_f64_n1048576 | tenferro-cuda-eager | — | — | — | 25165824 | unavailable | No matching public caller-owned accumulating output API; donation is not output reuse. |
| conj_into_c64_n1048576 | jax-cuda | — | — | — | 33554432 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| conj_into_c64_n1048576 | pytorch-cuda | 16 | 15 | 0.382 | 33554432 | 0.965 | 0 |
| conj_into_c64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.382 | 33554432 | 0.964 | 0 |
| conj_into_c64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.382 | 33554432 | 0.965 | 0 |
| conj_read_into_c64_n1048576 | jax-cuda | — | — | — | 33554432 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| conj_read_into_c64_n1048576 | pytorch-cuda | 16 | 15 | 0.383 | 33554432 | 0.963 | 0 |
| conj_read_into_c64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.382 | 33554432 | 0.965 | 0 |
| conj_read_into_c64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.382 | 33554432 | 0.966 | 0 |
| conj_strided_read_c64_n1048576 | jax-cuda | 16 | 15 | 0.542 | 33554432 | 0.680 | 0 |
| conj_strided_read_c64_n1048576 | pytorch-cuda | 16 | 15 | 0.383 | 33554432 | 0.963 | 0 |
| conj_strided_read_c64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.477 | 33554432 | 0.773 | 0 |
| conj_strided_read_c64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.472 | 33554432 | 0.781 | 0 |
| cos_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 0.969 | 16777216 | 0.380 | 5.905e-08 |
| cos_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.357 | 16777216 | 1.033 | 5.905e-08 |
| cos_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.683 | 16777216 | 0.539 | 5.905e-08 |
| cos_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.692 | 16777216 | 0.533 | 5.905e-08 |
| div_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| div_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.421 | 25165824 | 1.313 | 0 |
| div_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.444 | 25165824 | 1.245 | 0 |
| div_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.424 | 25165824 | 1.305 | 0 |
| div_read_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| div_read_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.421 | 25165824 | 1.314 | 0 |
| div_read_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.442 | 25165824 | 1.250 | 0 |
| div_read_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.445 | 25165824 | 1.241 | 0 |
| div_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.079 | 25165824 | 0.513 | 0 |
| div_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.419 | 25165824 | 1.320 | 0 |
| div_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 1.122 | 25165824 | 0.493 | 0 |
| div_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 1.109 | 25165824 | 0.499 | 0 |
| dot_conj_l0r0_c64_n262144 | jax-cuda | 64 | 15 | 2.303 | 8388624 | 0.160 | 1.221e-05 |
| dot_conj_l0r0_c64_n262144 | pytorch-cuda | 256 | 15 | 3.227 | 8388624 | 0.457 | 1.366e-05 |
| dot_conj_l0r0_c64_n262144 | tenferro-cuda-direct | 128 | 15 | 3.131 | 8388624 | 0.235 | 1.212e-05 |
| dot_conj_l0r0_c64_n262144 | tenferro-cuda-eager | 128 | 15 | 3.132 | 8388624 | 0.235 | 1.212e-05 |
| dot_general_batch_f64_s256 | jax-cuda | 64 | 15 | 3.303 | 3210240 | 0.043 | 0 |
| dot_general_batch_f64_s256 | pytorch-cuda | 128 | 15 | 2.125 | 3210240 | 0.133 | 0 |
| dot_general_batch_f64_s256 | tenferro-cuda-direct | 166 | 15 | 1.989 | 3210240 | 0.184 | 0 |
| dot_general_batch_f64_s256 | tenferro-cuda-eager | 166 | 15 | 1.998 | 3210240 | 0.183 | 0 |
| dot_general_read_into_accum_cached_f64_s256 | jax-cuda | — | — | — | 2097152 | unavailable | No matching public caller-owned output API; allocation-returning dot and donation are different contracts. |
| dot_general_read_into_accum_cached_f64_s256 | pytorch-cuda | 256 | 15 | 2.276 | 2097152 | 0.162 | 0 |
| dot_general_read_into_accum_cached_f64_s256 | tenferro-cuda-direct | 256 | 15 | 2.282 | 2097152 | 0.162 | 0 |
| dot_general_read_into_accum_cached_f64_s256 | tenferro-cuda-eager | — | — | — | 2097152 | unavailable | No matching public caller-owned output API; allocation-returning dot and donation are different contracts. |
| dot_general_read_into_accum_f64_s256 | jax-cuda | — | — | — | 2097152 | unavailable | No matching public caller-owned output API; allocation-returning dot and donation are different contracts. |
| dot_general_read_into_accum_f64_s256 | pytorch-cuda | 256 | 15 | 2.278 | 2097152 | 0.162 | 0 |
| dot_general_read_into_accum_f64_s256 | tenferro-cuda-direct | 256 | 15 | 2.283 | 2097152 | 0.161 | 0 |
| dot_general_read_into_accum_f64_s256 | tenferro-cuda-eager | — | — | — | 2097152 | unavailable | No matching public caller-owned output API; allocation-returning dot and donation are different contracts. |
| dot_general_read_into_f64_s256 | jax-cuda | — | — | — | 2097152 | unavailable | No matching public caller-owned output API; allocation-returning dot and donation are different contracts. |
| dot_general_read_into_f64_s256 | pytorch-cuda | 512 | 15 | 3.888 | 2097152 | 0.190 | 0 |
| dot_general_read_into_f64_s256 | tenferro-cuda-direct | 512 | 15 | 3.914 | 2097152 | 0.188 | 0 |
| dot_general_read_into_f64_s256 | tenferro-cuda-eager | — | — | — | 2097152 | unavailable | No matching public caller-owned output API; allocation-returning dot and donation are different contracts. |
| einsum_plan_into_f64_s256 | jax-cuda | — | — | — | 1070080 | unavailable | No matching single public matrix multiplication with caller-owned output; Ref.set(matmul(...)) and donation change the operation. |
| einsum_plan_into_f64_s256 | pytorch-cuda | 256 | 15 | 2.063 | 1070080 | 0.091 | 1.093e-06 |
| einsum_plan_into_f64_s256 | tenferro-cuda-direct | 498 | 15 | 3.414 | 1070080 | 0.107 | 1.093e-06 |
| einsum_plan_into_f64_s256 | tenferro-cuda-eager | — | — | — | 1070080 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_owned_f64_s256 | jax-cuda | 64 | 15 | 2.037 | 1070080 | 0.023 | 1.093e-06 |
| einsum_plan_owned_f64_s256 | pytorch-cuda | 256 | 15 | 2.066 | 1070080 | 0.091 | 1.093e-06 |
| einsum_plan_owned_f64_s256 | tenferro-cuda-direct | 256 | 15 | 2.310 | 1070080 | 0.081 | 1.093e-06 |
| einsum_plan_owned_f64_s256 | tenferro-cuda-eager | — | — | — | 1070080 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_read_f64_s256 | jax-cuda | 64 | 15 | 2.099 | 1070080 | 0.022 | 1.093e-06 |
| einsum_plan_read_f64_s256 | pytorch-cuda | 256 | 15 | 2.068 | 1070080 | 0.091 | 1.093e-06 |
| einsum_plan_read_f64_s256 | tenferro-cuda-direct | 256 | 15 | 2.368 | 1070080 | 0.079 | 1.093e-06 |
| einsum_plan_read_f64_s256 | tenferro-cuda-eager | — | — | — | 1070080 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_read_into_accum_f64_s256 | jax-cuda | — | — | — | 1608704 | unavailable | No matching single public matrix multiplication with caller-owned output; Ref.set(matmul(...)) and donation change the operation. |
| einsum_plan_read_into_accum_f64_s256 | pytorch-cuda | 256 | 15 | 2.312 | 1608704 | 0.122 | 3.261e-07 |
| einsum_plan_read_into_accum_f64_s256 | tenferro-cuda-direct | 498 | 15 | 3.678 | 1608704 | 0.150 | 3.261e-07 |
| einsum_plan_read_into_accum_f64_s256 | tenferro-cuda-eager | — | — | — | 1608704 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_read_into_f64_s256 | jax-cuda | — | — | — | 1070080 | unavailable | No matching single public matrix multiplication with caller-owned output; Ref.set(matmul(...)) and donation change the operation. |
| einsum_plan_read_into_f64_s256 | pytorch-cuda | 256 | 15 | 2.065 | 1070080 | 0.091 | 1.093e-06 |
| einsum_plan_read_into_f64_s256 | tenferro-cuda-direct | 498 | 15 | 3.038 | 1070080 | 0.120 | 1.093e-06 |
| einsum_plan_read_into_f64_s256 | tenferro-cuda-eager | — | — | — | 1070080 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_strided_read_f64_s256 | jax-cuda | 32 | 15 | 2.029 | 1070080 | 0.012 | 1.093e-06 |
| einsum_plan_strided_read_f64_s256 | pytorch-cuda | 256 | 15 | 2.023 | 1070080 | 0.093 | 1.093e-06 |
| einsum_plan_strided_read_f64_s256 | tenferro-cuda-direct | 128 | 15 | 2.706 | 1070080 | 0.035 | 1.093e-06 |
| einsum_plan_strided_read_f64_s256 | tenferro-cuda-eager | — | — | — | 1070080 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_strided_read_into_accum_f64_s256 | jax-cuda | — | — | — | 1608704 | unavailable | No matching single public matrix multiplication with caller-owned output; Ref.set(matmul(...)) and donation change the operation. |
| einsum_plan_strided_read_into_accum_f64_s256 | pytorch-cuda | 256 | 15 | 2.294 | 1608704 | 0.123 | 3.261e-07 |
| einsum_plan_strided_read_into_accum_f64_s256 | tenferro-cuda-direct | 128 | 15 | 2.522 | 1608704 | 0.056 | 3.261e-07 |
| einsum_plan_strided_read_into_accum_f64_s256 | tenferro-cuda-eager | — | — | — | 1608704 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| einsum_plan_strided_read_into_f64_s256 | jax-cuda | — | — | — | 1070080 | unavailable | No matching single public matrix multiplication with caller-owned output; Ref.set(matmul(...)) and donation change the operation. |
| einsum_plan_strided_read_into_f64_s256 | pytorch-cuda | 256 | 15 | 2.020 | 1070080 | 0.093 | 1.093e-06 |
| einsum_plan_strided_read_into_f64_s256 | tenferro-cuda-direct | 128 | 15 | 2.358 | 1070080 | 0.040 | 1.093e-06 |
| einsum_plan_strided_read_into_f64_s256 | tenferro-cuda-eager | — | — | — | 1070080 | unavailable | ConcreteEinsumPlan accepts concrete Tensor/TensorRead; no equivalent public prepared EagerTensor plan execution API is established. |
| erf_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.251 | 16777216 | 0.295 | 8.536e-08 |
| erf_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.461 | 16777216 | 0.800 | 8.536e-08 |
| erf_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.641 | 16777216 | 0.575 | 8.536e-08 |
| erf_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.643 | 16777216 | 0.573 | 8.536e-08 |
| exp_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.016 | 16777216 | 0.363 | 1.093e-07 |
| exp_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.263 | 16777216 | 1.403 | 1.093e-07 |
| exp_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.615 | 16777216 | 0.599 | 1.093e-07 |
| exp_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.617 | 16777216 | 0.597 | 1.093e-07 |
| expm1_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 0.978 | 16777216 | 0.377 | 7.39e-08 |
| expm1_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.312 | 16777216 | 1.180 | 7.39e-08 |
| expm1_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.621 | 16777216 | 0.593 | 7.39e-08 |
| expm1_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.623 | 16777216 | 0.591 | 7.39e-08 |
| log1p_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 0.895 | 16777216 | 0.412 | 1.106e-07 |
| log1p_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.416 | 16777216 | 0.887 | 1.106e-07 |
| log1p_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.631 | 16777216 | 0.584 | 1.106e-07 |
| log1p_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.632 | 16777216 | 0.583 | 1.106e-07 |
| log_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 0.884 | 16777216 | 0.417 | 4.308e-08 |
| log_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.401 | 16777216 | 0.919 | 4.308e-08 |
| log_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.631 | 16777216 | 0.584 | 4.308e-08 |
| log_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.632 | 16777216 | 0.583 | 4.308e-08 |
| maximum_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.143 | 25165824 | 0.484 | 0 |
| maximum_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.398 | 25165824 | 1.388 | 0 |
| maximum_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 1.135 | 25165824 | 0.487 | 0 |
| maximum_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 1.109 | 25165824 | 0.498 | 0 |
| minimum_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.040 | 25165824 | 0.531 | 0 |
| minimum_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.387 | 25165824 | 1.429 | 0 |
| minimum_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 1.117 | 25165824 | 0.495 | 0 |
| minimum_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 1.110 | 25165824 | 0.498 | 0 |
| mul_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| mul_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.392 | 25165824 | 1.410 | 0 |
| mul_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.451 | 25165824 | 1.226 | 0 |
| mul_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.445 | 25165824 | 1.243 | 0 |
| mul_read_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| mul_read_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.391 | 25165824 | 1.413 | 0 |
| mul_read_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.443 | 25165824 | 1.249 | 0 |
| mul_read_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.432 | 25165824 | 1.280 | 0 |
| mul_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.140 | 25165824 | 0.485 | 0 |
| mul_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.387 | 25165824 | 1.428 | 0 |
| mul_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 1.119 | 25165824 | 0.494 | 0 |
| mul_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 1.109 | 25165824 | 0.499 | 0 |
| neg_into_f64_n1048576 | jax-cuda | — | — | — | 16777216 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| neg_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.251 | 16777216 | 1.467 | 0 |
| neg_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.282 | 16777216 | 1.306 | 0 |
| neg_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.281 | 16777216 | 1.312 | 0 |
| neg_read_into_f64_n1048576 | jax-cuda | — | — | — | 16777216 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| neg_read_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.251 | 16777216 | 1.469 | 0 |
| neg_read_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.281 | 16777216 | 1.311 | 0 |
| neg_read_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.281 | 16777216 | 1.310 | 0 |
| neg_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.119 | 16777216 | 0.329 | 0 |
| neg_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.249 | 16777216 | 1.479 | 0 |
| neg_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.612 | 16777216 | 0.603 | 0 |
| neg_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.613 | 16777216 | 0.601 | 0 |
| norm_squared_read_f64_n262144 | jax-cuda | 64 | 15 | 2.321 | 2097160 | 0.040 | 4.991e-07 |
| norm_squared_read_f64_n262144 | pytorch-cuda | 256 | 15 | 2.388 | 2097160 | 0.154 | 4.991e-07 |
| norm_squared_read_f64_n262144 | tenferro-cuda-direct | 256 | 15 | 2.836 | 2097160 | 0.130 | 4.991e-07 |
| norm_squared_read_f64_n262144 | tenferro-cuda-eager | — | — | — | 2097160 | unavailable | No matching immediate EagerSession reduction method; the direct BackendSession API is measured separately. |
| pow_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.163 | 25165824 | 0.475 | 1.48e-07 |
| pow_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.936 | 25165824 | 0.591 | 1.48e-07 |
| pow_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 1.174 | 25165824 | 0.471 | 1.48e-07 |
| pow_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 1.166 | 25165824 | 0.474 | 1.48e-07 |
| reduce_max_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 2.205 | 8392704 | 0.084 | 0 |
| reduce_max_strided_read_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.486 | 8392704 | 0.423 | 0 |
| reduce_max_strided_read_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 2.302 | 8392704 | 0.160 | 0 |
| reduce_max_strided_read_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 2.290 | 8392704 | 0.161 | 0 |
| reduce_min_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 2.092 | 8392704 | 0.088 | 0 |
| reduce_min_strided_read_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.493 | 8392704 | 0.422 | 0 |
| reduce_min_strided_read_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 2.296 | 8392704 | 0.161 | 0 |
| reduce_min_strided_read_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 2.251 | 8392704 | 0.164 | 0 |
| reduce_prod_strided_read_f64_n1048576 | jax-cuda | 64 | 15 | 2.936 | 8392704 | 0.126 | 4.995e-06 |
| reduce_prod_strided_read_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.474 | 8392704 | 0.425 | 4.106e-06 |
| reduce_prod_strided_read_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 2.262 | 8392704 | 0.163 | 4.661e-06 |
| reduce_prod_strided_read_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 2.236 | 8392704 | 0.165 | 4.661e-06 |
| reduce_sum_squares_strided_read_f64_n1048576 | jax-cuda | 2 | 15 | 2.783 | 8392704 | 0.004 | 3.311e-07 |
| reduce_sum_squares_strided_read_f64_n1048576 | pytorch-cuda | 128 | 15 | 2.730 | 8392704 | 0.270 | 3.309e-07 |
| reduce_sum_squares_strided_read_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 2.290 | 8392704 | 0.161 | 3.312e-07 |
| reduce_sum_squares_strided_read_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 2.247 | 8392704 | 0.164 | 3.312e-07 |
| reduce_sum_strided_read_f64_n1048576 | jax-cuda | 64 | 15 | 2.147 | 8392704 | 0.172 | 7.159e-06 |
| reduce_sum_strided_read_f64_n1048576 | pytorch-cuda | 256 | 15 | 3.468 | 8392704 | 0.425 | 5.935e-06 |
| reduce_sum_strided_read_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 2.300 | 8392704 | 0.160 | 4.724e-06 |
| reduce_sum_strided_read_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 2.258 | 8392704 | 0.163 | 4.724e-06 |
| rem_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.002 | 25165824 | 0.552 | 0 |
| rem_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.399 | 25165824 | 1.384 | 0 |
| rem_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 1.121 | 25165824 | 0.493 | 0 |
| rem_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 1.111 | 25165824 | 0.498 | 0 |
| rsqrt_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.247 | 16777216 | 0.296 | 6.504e-08 |
| rsqrt_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.251 | 16777216 | 1.471 | 6.504e-08 |
| rsqrt_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.612 | 16777216 | 0.602 | 6.504e-08 |
| rsqrt_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.613 | 16777216 | 0.601 | 6.504e-08 |
| sign_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 0.985 | 16777216 | 0.374 | 0 |
| sign_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.249 | 16777216 | 1.480 | 0 |
| sign_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.612 | 16777216 | 0.602 | 0 |
| sign_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.615 | 16777216 | 0.600 | 0 |
| sin_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 0.969 | 16777216 | 0.381 | 4.153e-08 |
| sin_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.352 | 16777216 | 1.046 | 4.153e-08 |
| sin_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.683 | 16777216 | 0.539 | 4.153e-08 |
| sin_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.692 | 16777216 | 0.533 | 4.153e-08 |
| sqrt_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 0.968 | 16777216 | 0.381 | 0 |
| sqrt_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.249 | 16777216 | 1.480 | 0 |
| sqrt_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.613 | 16777216 | 0.601 | 0 |
| sqrt_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.615 | 16777216 | 0.599 | 0 |
| sub_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| sub_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.381 | 25165824 | 1.451 | 0 |
| sub_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.452 | 25165824 | 1.223 | 0 |
| sub_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.447 | 25165824 | 1.236 | 0 |
| sub_read_into_f64_n1048576 | jax-cuda | — | — | — | 25165824 | unavailable | No equivalent public output-reuse API; allocation-returning operations and JAX donation are not substitutes. |
| sub_read_into_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.389 | 25165824 | 1.423 | 0 |
| sub_read_into_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.453 | 25165824 | 1.221 | 0 |
| sub_read_into_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.425 | 25165824 | 1.301 | 0 |
| sub_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 1.138 | 25165824 | 0.486 | 0 |
| sub_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.404 | 25165824 | 1.368 | 0 |
| sub_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 1.120 | 25165824 | 0.494 | 0 |
| sub_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 1.110 | 25165824 | 0.498 | 0 |
| tanh_strided_read_f64_n1048576 | jax-cuda | 32 | 15 | 0.992 | 16777216 | 0.372 | 4.437e-08 |
| tanh_strided_read_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.259 | 16777216 | 1.422 | 4.437e-08 |
| tanh_strided_read_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.615 | 16777216 | 0.599 | 4.437e-08 |
| tanh_strided_read_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.617 | 16777216 | 0.597 | 4.437e-08 |
| tensordot_f64_n262144 | jax-cuda | 16 | 15 | 2.273 | 6291456 | 0.030 | 6.714e-06 |
| tensordot_f64_n262144 | pytorch-cuda | 128 | 15 | 3.326 | 6291456 | 0.166 | 6.714e-06 |
| tensordot_f64_n262144 | tenferro-cuda-direct | 128 | 15 | 3.644 | 6291456 | 0.152 | 6.714e-06 |
| tensordot_f64_n262144 | tenferro-cuda-eager | 128 | 15 | 3.648 | 6291456 | 0.152 | 6.714e-06 |
| vdot_read_f64_n262144 | jax-cuda | 64 | 15 | 2.310 | 4194312 | 0.080 | 2.995e-06 |
| vdot_read_f64_n262144 | pytorch-cuda | 256 | 15 | 2.496 | 4194312 | 0.295 | 2.995e-06 |
| vdot_read_f64_n262144 | tenferro-cuda-direct | 256 | 15 | 2.935 | 4194312 | 0.251 | 2.995e-06 |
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
suite_file: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/data/results/nvidia-gpu/gpu/routine_selection/20261212_082447/gpu_reuse_contraction.yaml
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
  - 0.091452
  - 0.092541
  - 0.092732
  - 0.092801
  - 0.092232
  - 0.092011
  - 0.091672
  - 0.093181
  - 0.092582
  - 0.091991
  - 0.092102
  - 0.091781
  - 0.092402
  - 0.091951
  - 0.092152
  median_ms: 0.092152
  bytes_per_second: 1456481986283.5317
  torch_version: 2.11.0+cu128
  cuda_version: '12.8'
  timestamp: '2026-12-12T08:36:16.229752+00:00'
gpu_assignment:
  role: benchmark
  physical_device_index: 0
  device_uuid: GPU-6cfa2eb8-9f83-18aa-19dd-6183af19eaf7
  cuda_visible_devices: GPU-6cfa2eb8-9f83-18aa-19dd-6183af19eaf7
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
    data/results/nvidia-gpu/gpu/reuse_contraction/20261212_082447/fixtures/manifest.json: 95c52cff0ebd6b2eb1a4bb3baf78a0a8b1d43d81d2696a49fb694663b5c5586e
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
        finished_at: '2026-12-12T08:36:53Z'
      pytorch-cuda:
        arm: pytorch-cuda
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-12T08:36:44Z'
      tenferro-cuda-direct:
        arm: tenferro-cuda-direct
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-12T08:36:30Z'
      tenferro-cuda-eager:
        arm: tenferro-cuda-eager
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-12T08:36:38Z'
  compile:
    case_wall_seconds: 30.077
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
| add_into_f64_n1048576 | tenferro-cuda-direct | add_into_f64_n1048576 untimed 346.2 ms is 5123% of the 6.8 ms timed region (budget 20%) |
| add_read_into_f64_n1048576 | tenferro-cuda-direct | add_read_into_f64_n1048576 untimed 249.3 ms is 3804% of the 6.6 ms timed region (budget 20%) |
| sub_into_f64_n1048576 | tenferro-cuda-direct | sub_into_f64_n1048576 untimed 285.9 ms is 4282% of the 6.7 ms timed region (budget 20%) |
| sub_read_into_f64_n1048576 | tenferro-cuda-direct | sub_read_into_f64_n1048576 untimed 257.3 ms is 3794% of the 6.8 ms timed region (budget 20%) |
| mul_into_f64_n1048576 | tenferro-cuda-direct | mul_into_f64_n1048576 untimed 242.3 ms is 3579% of the 6.8 ms timed region (budget 20%) |
| mul_read_into_f64_n1048576 | tenferro-cuda-direct | mul_read_into_f64_n1048576 untimed 268.5 ms is 4076% of the 6.6 ms timed region (budget 20%) |
| div_into_f64_n1048576 | tenferro-cuda-direct | div_into_f64_n1048576 untimed 238.0 ms is 3590% of the 6.6 ms timed region (budget 20%) |
| div_read_into_f64_n1048576 | tenferro-cuda-direct | div_read_into_f64_n1048576 untimed 259.0 ms is 3938% of the 6.6 ms timed region (budget 20%) |
| neg_into_f64_n1048576 | tenferro-cuda-direct | neg_into_f64_n1048576 untimed 236.9 ms is 5597% of the 4.2 ms timed region (budget 20%) |
| neg_read_into_f64_n1048576 | tenferro-cuda-direct | neg_read_into_f64_n1048576 untimed 259.0 ms is 6142% of the 4.2 ms timed region (budget 20%) |
| conj_into_c64_n1048576 | tenferro-cuda-direct | conj_into_c64_n1048576 untimed 251.0 ms is 4375% of the 5.7 ms timed region (budget 20%) |
| conj_read_into_c64_n1048576 | tenferro-cuda-direct | conj_read_into_c64_n1048576 untimed 240.0 ms is 4189% of the 5.7 ms timed region (budget 20%) |
| tensordot_f64_n262144 | tenferro-cuda-direct | tensordot_f64_n262144 untimed 2266.6 ms is 4123% of the 55.0 ms timed region (budget 20%) |
| vdot_read_f64_n262144 | tenferro-cuda-direct | vdot_read_f64_n262144 untimed 17.1 ms is 39% of the 44.0 ms timed region (budget 20%) |
| norm_squared_read_f64_n262144 | tenferro-cuda-direct | norm_squared_read_f64_n262144 untimed 10.3 ms is 24% of the 42.5 ms timed region (budget 20%) |
| axpby_read_into_accum_f64_n1048576 | tenferro-cuda-direct | axpby_read_into_accum_f64_n1048576 untimed 306.0 ms is 618% of the 49.5 ms timed region (budget 20%) |
| dot_general_read_into_f64_s256 | tenferro-cuda-direct | dot_general_read_into_f64_s256 untimed 220.8 ms is 376% of the 58.7 ms timed region (budget 20%) |
| dot_general_read_into_accum_f64_s256 | tenferro-cuda-direct | dot_general_read_into_accum_f64_s256 untimed 208.1 ms is 607% of the 34.3 ms timed region (budget 20%) |
| dot_general_read_into_accum_cached_f64_s256 | tenferro-cuda-direct | dot_general_read_into_accum_cached_f64_s256 untimed 269.2 ms is 786% of the 34.2 ms timed region (budget 20%) |
| add_strided_read_f64_n1048576 | tenferro-cuda-direct | add_strided_read_f64_n1048576 untimed 75.0 ms is 447% of the 16.8 ms timed region (budget 20%) |
| mul_strided_read_f64_n1048576 | tenferro-cuda-direct | mul_strided_read_f64_n1048576 untimed 71.9 ms is 428% of the 16.8 ms timed region (budget 20%) |
| neg_strided_read_f64_n1048576 | tenferro-cuda-direct | neg_strided_read_f64_n1048576 untimed 61.3 ms is 668% of the 9.2 ms timed region (budget 20%) |
| exp_strided_read_f64_n1048576 | tenferro-cuda-direct | exp_strided_read_f64_n1048576 untimed 69.0 ms is 748% of the 9.2 ms timed region (budget 20%) |
| tanh_strided_read_f64_n1048576 | tenferro-cuda-direct | tanh_strided_read_f64_n1048576 untimed 70.2 ms is 761% of the 9.2 ms timed region (budget 20%) |
| reduce_sum_strided_read_f64_n1048576 | tenferro-cuda-direct | reduce_sum_strided_read_f64_n1048576 untimed 14.8 ms is 43% of the 34.5 ms timed region (budget 20%) |
| conj_strided_read_c64_n1048576 | tenferro-cuda-direct | conj_strided_read_c64_n1048576 untimed 94.9 ms is 1325% of the 7.2 ms timed region (budget 20%) |
| dot_general_batch_f64_s256 | tenferro-cuda-direct | dot_general_batch_f64_s256 untimed 20.5 ms is 69% of the 29.8 ms timed region (budget 20%) |
| dot_conj_l0r0_c64_n262144 | tenferro-cuda-direct | dot_conj_l0r0_c64_n262144 untimed 16.5 ms is 35% of the 47.0 ms timed region (budget 20%) |
| einsum_plan_owned_f64_s256 | tenferro-cuda-direct | einsum_plan_owned_f64_s256 untimed 13.6 ms is 39% of the 34.7 ms timed region (budget 20%) |
| einsum_plan_read_f64_s256 | tenferro-cuda-direct | einsum_plan_read_f64_s256 untimed 19.6 ms is 55% of the 35.5 ms timed region (budget 20%) |
| einsum_plan_strided_read_f64_s256 | tenferro-cuda-direct | einsum_plan_strided_read_f64_s256 untimed 13.3 ms is 33% of the 40.6 ms timed region (budget 20%) |
| einsum_plan_into_f64_s256 | tenferro-cuda-direct | einsum_plan_into_f64_s256 untimed 305.9 ms is 597% of the 51.3 ms timed region (budget 20%) |
| einsum_plan_read_into_f64_s256 | tenferro-cuda-direct | einsum_plan_read_into_f64_s256 untimed 339.3 ms is 744% of the 45.6 ms timed region (budget 20%) |
| einsum_plan_read_into_accum_f64_s256 | tenferro-cuda-direct | einsum_plan_read_into_accum_f64_s256 untimed 393.9 ms is 714% of the 55.2 ms timed region (budget 20%) |
| einsum_plan_strided_read_into_f64_s256 | tenferro-cuda-direct | einsum_plan_strided_read_into_f64_s256 untimed 362.6 ms is 1025% of the 35.4 ms timed region (budget 20%) |
| einsum_plan_strided_read_into_accum_f64_s256 | tenferro-cuda-direct | einsum_plan_strided_read_into_accum_f64_s256 untimed 365.7 ms is 966% of the 37.9 ms timed region (budget 20%) |
| sub_strided_read_f64_n1048576 | tenferro-cuda-direct | sub_strided_read_f64_n1048576 untimed 77.6 ms is 441% of the 17.6 ms timed region (budget 20%) |
| div_strided_read_f64_n1048576 | tenferro-cuda-direct | div_strided_read_f64_n1048576 untimed 79.2 ms is 471% of the 16.8 ms timed region (budget 20%) |
| rem_strided_read_f64_n1048576 | tenferro-cuda-direct | rem_strided_read_f64_n1048576 untimed 78.8 ms is 469% of the 16.8 ms timed region (budget 20%) |
| pow_strided_read_f64_n1048576 | tenferro-cuda-direct | pow_strided_read_f64_n1048576 untimed 77.1 ms is 437% of the 17.6 ms timed region (budget 20%) |
| maximum_strided_read_f64_n1048576 | tenferro-cuda-direct | maximum_strided_read_f64_n1048576 untimed 74.8 ms is 440% of the 17.0 ms timed region (budget 20%) |
| minimum_strided_read_f64_n1048576 | tenferro-cuda-direct | minimum_strided_read_f64_n1048576 untimed 75.5 ms is 450% of the 16.8 ms timed region (budget 20%) |
| abs_strided_read_f64_n1048576 | tenferro-cuda-direct | abs_strided_read_f64_n1048576 untimed 79.2 ms is 866% of the 9.1 ms timed region (budget 20%) |
| sign_strided_read_f64_n1048576 | tenferro-cuda-direct | sign_strided_read_f64_n1048576 untimed 69.6 ms is 758% of the 9.2 ms timed region (budget 20%) |
| expm1_strided_read_f64_n1048576 | tenferro-cuda-direct | expm1_strided_read_f64_n1048576 untimed 68.0 ms is 728% of the 9.3 ms timed region (budget 20%) |
| log_strided_read_f64_n1048576 | tenferro-cuda-direct | log_strided_read_f64_n1048576 untimed 66.9 ms is 706% of the 9.5 ms timed region (budget 20%) |
| log1p_strided_read_f64_n1048576 | tenferro-cuda-direct | log1p_strided_read_f64_n1048576 untimed 71.0 ms is 750% of the 9.5 ms timed region (budget 20%) |
| erf_strided_read_f64_n1048576 | tenferro-cuda-direct | erf_strided_read_f64_n1048576 untimed 78.3 ms is 814% of the 9.6 ms timed region (budget 20%) |
| sin_strided_read_f64_n1048576 | tenferro-cuda-direct | sin_strided_read_f64_n1048576 untimed 71.9 ms is 701% of the 10.2 ms timed region (budget 20%) |
| cos_strided_read_f64_n1048576 | tenferro-cuda-direct | cos_strided_read_f64_n1048576 untimed 67.5 ms is 658% of the 10.3 ms timed region (budget 20%) |
| sqrt_strided_read_f64_n1048576 | tenferro-cuda-direct | sqrt_strided_read_f64_n1048576 untimed 67.2 ms is 729% of the 9.2 ms timed region (budget 20%) |
| rsqrt_strided_read_f64_n1048576 | tenferro-cuda-direct | rsqrt_strided_read_f64_n1048576 untimed 74.2 ms is 808% of the 9.2 ms timed region (budget 20%) |
| reduce_prod_strided_read_f64_n1048576 | tenferro-cuda-direct | reduce_prod_strided_read_f64_n1048576 untimed 14.5 ms is 43% of the 33.9 ms timed region (budget 20%) |
| reduce_max_strided_read_f64_n1048576 | tenferro-cuda-direct | reduce_max_strided_read_f64_n1048576 untimed 14.3 ms is 41% of the 34.5 ms timed region (budget 20%) |
| reduce_min_strided_read_f64_n1048576 | tenferro-cuda-direct | reduce_min_strided_read_f64_n1048576 untimed 15.6 ms is 45% of the 34.4 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_f64_n1048576 | tenferro-cuda-direct | reduce_sum_squares_strided_read_f64_n1048576 untimed 15.9 ms is 46% of the 34.4 ms timed region (budget 20%) |
| add_into_f64_n1048576 | tenferro-cuda-eager | add_into_f64_n1048576 untimed 342.2 ms is 5228% of the 6.5 ms timed region (budget 20%) |
| add_read_into_f64_n1048576 | tenferro-cuda-eager | add_read_into_f64_n1048576 untimed 246.3 ms is 3689% of the 6.7 ms timed region (budget 20%) |
| sub_into_f64_n1048576 | tenferro-cuda-eager | sub_into_f64_n1048576 untimed 274.7 ms is 2859% of the 9.6 ms timed region (budget 20%) |
| sub_read_into_f64_n1048576 | tenferro-cuda-eager | sub_read_into_f64_n1048576 untimed 258.7 ms is 4010% of the 6.5 ms timed region (budget 20%) |
| mul_into_f64_n1048576 | tenferro-cuda-eager | mul_into_f64_n1048576 untimed 244.2 ms is 3691% of the 6.6 ms timed region (budget 20%) |
| mul_read_into_f64_n1048576 | tenferro-cuda-eager | mul_read_into_f64_n1048576 untimed 256.0 ms is 3962% of the 6.5 ms timed region (budget 20%) |
| div_into_f64_n1048576 | tenferro-cuda-eager | div_into_f64_n1048576 untimed 240.7 ms is 3750% of the 6.4 ms timed region (budget 20%) |
| div_read_into_f64_n1048576 | tenferro-cuda-eager | div_read_into_f64_n1048576 untimed 269.3 ms is 4072% of the 6.6 ms timed region (budget 20%) |
| neg_into_f64_n1048576 | tenferro-cuda-eager | neg_into_f64_n1048576 untimed 237.3 ms is 5633% of the 4.2 ms timed region (budget 20%) |
| neg_read_into_f64_n1048576 | tenferro-cuda-eager | neg_read_into_f64_n1048576 untimed 269.5 ms is 6382% of the 4.2 ms timed region (budget 20%) |
| conj_into_c64_n1048576 | tenferro-cuda-eager | conj_into_c64_n1048576 untimed 249.9 ms is 4361% of the 5.7 ms timed region (budget 20%) |
| conj_read_into_c64_n1048576 | tenferro-cuda-eager | conj_read_into_c64_n1048576 untimed 254.6 ms is 4444% of the 5.7 ms timed region (budget 20%) |
| tensordot_f64_n262144 | tenferro-cuda-eager | tensordot_f64_n262144 untimed 2096.6 ms is 3800% of the 55.2 ms timed region (budget 20%) |
| add_strided_read_f64_n1048576 | tenferro-cuda-eager | add_strided_read_f64_n1048576 untimed 60.5 ms is 359% of the 16.8 ms timed region (budget 20%) |
| mul_strided_read_f64_n1048576 | tenferro-cuda-eager | mul_strided_read_f64_n1048576 untimed 62.2 ms is 374% of the 16.6 ms timed region (budget 20%) |
| neg_strided_read_f64_n1048576 | tenferro-cuda-eager | neg_strided_read_f64_n1048576 untimed 52.4 ms is 569% of the 9.2 ms timed region (budget 20%) |
| exp_strided_read_f64_n1048576 | tenferro-cuda-eager | exp_strided_read_f64_n1048576 untimed 44.9 ms is 484% of the 9.3 ms timed region (budget 20%) |
| tanh_strided_read_f64_n1048576 | tenferro-cuda-eager | tanh_strided_read_f64_n1048576 untimed 47.5 ms is 513% of the 9.3 ms timed region (budget 20%) |
| reduce_sum_strided_read_f64_n1048576 | tenferro-cuda-eager | reduce_sum_strided_read_f64_n1048576 untimed 10.1 ms is 30% of the 33.9 ms timed region (budget 20%) |
| conj_strided_read_c64_n1048576 | tenferro-cuda-eager | conj_strided_read_c64_n1048576 untimed 55.4 ms is 783% of the 7.1 ms timed region (budget 20%) |
| dot_general_batch_f64_s256 | tenferro-cuda-eager | dot_general_batch_f64_s256 untimed 16.4 ms is 55% of the 30.0 ms timed region (budget 20%) |
| dot_conj_l0r0_c64_n262144 | tenferro-cuda-eager | dot_conj_l0r0_c64_n262144 untimed 9.9 ms is 21% of the 47.0 ms timed region (budget 20%) |
| sub_strided_read_f64_n1048576 | tenferro-cuda-eager | sub_strided_read_f64_n1048576 untimed 54.6 ms is 328% of the 16.7 ms timed region (budget 20%) |
| div_strided_read_f64_n1048576 | tenferro-cuda-eager | div_strided_read_f64_n1048576 untimed 58.9 ms is 354% of the 16.6 ms timed region (budget 20%) |
| rem_strided_read_f64_n1048576 | tenferro-cuda-eager | rem_strided_read_f64_n1048576 untimed 58.9 ms is 353% of the 16.7 ms timed region (budget 20%) |
| pow_strided_read_f64_n1048576 | tenferro-cuda-eager | pow_strided_read_f64_n1048576 untimed 61.4 ms is 351% of the 17.5 ms timed region (budget 20%) |
| maximum_strided_read_f64_n1048576 | tenferro-cuda-eager | maximum_strided_read_f64_n1048576 untimed 59.0 ms is 354% of the 16.6 ms timed region (budget 20%) |
| minimum_strided_read_f64_n1048576 | tenferro-cuda-eager | minimum_strided_read_f64_n1048576 untimed 58.8 ms is 353% of the 16.6 ms timed region (budget 20%) |
| abs_strided_read_f64_n1048576 | tenferro-cuda-eager | abs_strided_read_f64_n1048576 untimed 52.4 ms is 568% of the 9.2 ms timed region (budget 20%) |
| sign_strided_read_f64_n1048576 | tenferro-cuda-eager | sign_strided_read_f64_n1048576 untimed 44.3 ms is 480% of the 9.2 ms timed region (budget 20%) |
| expm1_strided_read_f64_n1048576 | tenferro-cuda-eager | expm1_strided_read_f64_n1048576 untimed 45.4 ms is 486% of the 9.4 ms timed region (budget 20%) |
| log_strided_read_f64_n1048576 | tenferro-cuda-eager | log_strided_read_f64_n1048576 untimed 44.2 ms is 466% of the 9.5 ms timed region (budget 20%) |
| log1p_strided_read_f64_n1048576 | tenferro-cuda-eager | log1p_strided_read_f64_n1048576 untimed 48.1 ms is 508% of the 9.5 ms timed region (budget 20%) |
| erf_strided_read_f64_n1048576 | tenferro-cuda-eager | erf_strided_read_f64_n1048576 untimed 54.7 ms is 567% of the 9.6 ms timed region (budget 20%) |
| sin_strided_read_f64_n1048576 | tenferro-cuda-eager | sin_strided_read_f64_n1048576 untimed 44.7 ms is 431% of the 10.4 ms timed region (budget 20%) |
| cos_strided_read_f64_n1048576 | tenferro-cuda-eager | cos_strided_read_f64_n1048576 untimed 44.7 ms is 431% of the 10.4 ms timed region (budget 20%) |
| sqrt_strided_read_f64_n1048576 | tenferro-cuda-eager | sqrt_strided_read_f64_n1048576 untimed 44.4 ms is 481% of the 9.2 ms timed region (budget 20%) |
| rsqrt_strided_read_f64_n1048576 | tenferro-cuda-eager | rsqrt_strided_read_f64_n1048576 untimed 51.1 ms is 554% of the 9.2 ms timed region (budget 20%) |
| reduce_prod_strided_read_f64_n1048576 | tenferro-cuda-eager | reduce_prod_strided_read_f64_n1048576 untimed 7.7 ms is 23% of the 33.6 ms timed region (budget 20%) |
| reduce_max_strided_read_f64_n1048576 | tenferro-cuda-eager | reduce_max_strided_read_f64_n1048576 untimed 7.6 ms is 22% of the 34.4 ms timed region (budget 20%) |
| reduce_min_strided_read_f64_n1048576 | tenferro-cuda-eager | reduce_min_strided_read_f64_n1048576 untimed 7.4 ms is 22% of the 33.8 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_f64_n1048576 | tenferro-cuda-eager | reduce_sum_squares_strided_read_f64_n1048576 untimed 7.4 ms is 22% of the 33.7 ms timed region (budget 20%) |
| add_into_f64_n1048576 | pytorch-cuda | add_into_f64_n1048576 untimed 180.9 ms is 3146% of the 5.8 ms timed region (budget 20%) |
| add_read_into_f64_n1048576 | pytorch-cuda | add_read_into_f64_n1048576 untimed 72.1 ms is 1266% of the 5.7 ms timed region (budget 20%) |
| sub_into_f64_n1048576 | pytorch-cuda | sub_into_f64_n1048576 untimed 49.3 ms is 862% of the 5.7 ms timed region (budget 20%) |
| sub_read_into_f64_n1048576 | pytorch-cuda | sub_read_into_f64_n1048576 untimed 46.9 ms is 806% of the 5.8 ms timed region (budget 20%) |
| mul_into_f64_n1048576 | pytorch-cuda | mul_into_f64_n1048576 untimed 51.5 ms is 875% of the 5.9 ms timed region (budget 20%) |
| mul_read_into_f64_n1048576 | pytorch-cuda | mul_read_into_f64_n1048576 untimed 45.0 ms is 769% of the 5.9 ms timed region (budget 20%) |
| div_into_f64_n1048576 | pytorch-cuda | div_into_f64_n1048576 untimed 50.3 ms is 798% of the 6.3 ms timed region (budget 20%) |
| div_read_into_f64_n1048576 | pytorch-cuda | div_read_into_f64_n1048576 untimed 46.5 ms is 736% of the 6.3 ms timed region (budget 20%) |
| neg_into_f64_n1048576 | pytorch-cuda | neg_into_f64_n1048576 untimed 56.5 ms is 1495% of the 3.8 ms timed region (budget 20%) |
| neg_read_into_f64_n1048576 | pytorch-cuda | neg_read_into_f64_n1048576 untimed 49.4 ms is 1310% of the 3.8 ms timed region (budget 20%) |
| conj_into_c64_n1048576 | pytorch-cuda | conj_into_c64_n1048576 untimed 68.2 ms is 1190% of the 5.7 ms timed region (budget 20%) |
| conj_read_into_c64_n1048576 | pytorch-cuda | conj_read_into_c64_n1048576 untimed 59.8 ms is 1043% of the 5.7 ms timed region (budget 20%) |
| tensordot_f64_n262144 | pytorch-cuda | tensordot_f64_n262144 untimed 57.8 ms is 117% of the 49.4 ms timed region (budget 20%) |
| vdot_read_f64_n262144 | pytorch-cuda | vdot_read_f64_n262144 untimed 9.1 ms is 24% of the 37.5 ms timed region (budget 20%) |
| norm_squared_read_f64_n262144 | pytorch-cuda | norm_squared_read_f64_n262144 untimed 7.4 ms is 21% of the 35.8 ms timed region (budget 20%) |
| axpby_read_into_accum_f64_n1048576 | pytorch-cuda | axpby_read_into_accum_f64_n1048576 untimed 58.7 ms is 786% of the 7.5 ms timed region (budget 20%) |
| dot_general_read_into_f64_s256 | pytorch-cuda | dot_general_read_into_f64_s256 untimed 30.5 ms is 52% of the 58.3 ms timed region (budget 20%) |
| dot_general_read_into_accum_f64_s256 | pytorch-cuda | dot_general_read_into_accum_f64_s256 untimed 45.1 ms is 132% of the 34.2 ms timed region (budget 20%) |
| dot_general_read_into_accum_cached_f64_s256 | pytorch-cuda | dot_general_read_into_accum_cached_f64_s256 untimed 29.4 ms is 86% of the 34.1 ms timed region (budget 20%) |
| add_strided_read_f64_n1048576 | pytorch-cuda | add_strided_read_f64_n1048576 untimed 65.4 ms is 1090% of the 6.0 ms timed region (budget 20%) |
| mul_strided_read_f64_n1048576 | pytorch-cuda | mul_strided_read_f64_n1048576 untimed 62.7 ms is 1078% of the 5.8 ms timed region (budget 20%) |
| neg_strided_read_f64_n1048576 | pytorch-cuda | neg_strided_read_f64_n1048576 untimed 51.3 ms is 1370% of the 3.7 ms timed region (budget 20%) |
| exp_strided_read_f64_n1048576 | pytorch-cuda | exp_strided_read_f64_n1048576 untimed 65.7 ms is 1667% of the 3.9 ms timed region (budget 20%) |
| tanh_strided_read_f64_n1048576 | pytorch-cuda | tanh_strided_read_f64_n1048576 untimed 55.8 ms is 1433% of the 3.9 ms timed region (budget 20%) |
| reduce_sum_strided_read_f64_n1048576 | pytorch-cuda | reduce_sum_strided_read_f64_n1048576 untimed 21.8 ms is 42% of the 52.0 ms timed region (budget 20%) |
| conj_strided_read_c64_n1048576 | pytorch-cuda | conj_strided_read_c64_n1048576 untimed 93.4 ms is 1626% of the 5.7 ms timed region (budget 20%) |
| dot_general_batch_f64_s256 | pytorch-cuda | dot_general_batch_f64_s256 untimed 27.8 ms is 87% of the 31.9 ms timed region (budget 20%) |
| dot_conj_l0r0_c64_n262144 | pytorch-cuda | dot_conj_l0r0_c64_n262144 untimed 10.5 ms is 22% of the 48.4 ms timed region (budget 20%) |
| einsum_plan_owned_f64_s256 | pytorch-cuda | einsum_plan_owned_f64_s256 untimed 10.1 ms is 33% of the 31.0 ms timed region (budget 20%) |
| einsum_plan_read_f64_s256 | pytorch-cuda | einsum_plan_read_f64_s256 untimed 9.9 ms is 32% of the 31.0 ms timed region (budget 20%) |
| einsum_plan_strided_read_f64_s256 | pytorch-cuda | einsum_plan_strided_read_f64_s256 untimed 9.9 ms is 32% of the 30.4 ms timed region (budget 20%) |
| einsum_plan_into_f64_s256 | pytorch-cuda | einsum_plan_into_f64_s256 untimed 9.6 ms is 31% of the 31.0 ms timed region (budget 20%) |
| einsum_plan_read_into_f64_s256 | pytorch-cuda | einsum_plan_read_into_f64_s256 untimed 19.1 ms is 62% of the 31.0 ms timed region (budget 20%) |
| einsum_plan_read_into_accum_f64_s256 | pytorch-cuda | einsum_plan_read_into_accum_f64_s256 untimed 29.8 ms is 86% of the 34.7 ms timed region (budget 20%) |
| einsum_plan_strided_read_into_f64_s256 | pytorch-cuda | einsum_plan_strided_read_into_f64_s256 untimed 9.8 ms is 32% of the 30.3 ms timed region (budget 20%) |
| einsum_plan_strided_read_into_accum_f64_s256 | pytorch-cuda | einsum_plan_strided_read_into_accum_f64_s256 untimed 29.7 ms is 86% of the 34.4 ms timed region (budget 20%) |
| sub_strided_read_f64_n1048576 | pytorch-cuda | sub_strided_read_f64_n1048576 untimed 58.8 ms is 968% of the 6.1 ms timed region (budget 20%) |
| div_strided_read_f64_n1048576 | pytorch-cuda | div_strided_read_f64_n1048576 untimed 62.3 ms is 992% of the 6.3 ms timed region (budget 20%) |
| rem_strided_read_f64_n1048576 | pytorch-cuda | rem_strided_read_f64_n1048576 untimed 73.0 ms is 1217% of the 6.0 ms timed region (budget 20%) |
| pow_strided_read_f64_n1048576 | pytorch-cuda | pow_strided_read_f64_n1048576 untimed 80.6 ms is 574% of the 14.0 ms timed region (budget 20%) |
| maximum_strided_read_f64_n1048576 | pytorch-cuda | maximum_strided_read_f64_n1048576 untimed 71.1 ms is 1186% of the 6.0 ms timed region (budget 20%) |
| minimum_strided_read_f64_n1048576 | pytorch-cuda | minimum_strided_read_f64_n1048576 untimed 59.1 ms is 1020% of the 5.8 ms timed region (budget 20%) |
| abs_strided_read_f64_n1048576 | pytorch-cuda | abs_strided_read_f64_n1048576 untimed 50.9 ms is 1355% of the 3.8 ms timed region (budget 20%) |
| sign_strided_read_f64_n1048576 | pytorch-cuda | sign_strided_read_f64_n1048576 untimed 58.1 ms is 1547% of the 3.8 ms timed region (budget 20%) |
| expm1_strided_read_f64_n1048576 | pytorch-cuda | expm1_strided_read_f64_n1048576 untimed 56.1 ms is 1196% of the 4.7 ms timed region (budget 20%) |
| log_strided_read_f64_n1048576 | pytorch-cuda | log_strided_read_f64_n1048576 untimed 57.5 ms is 955% of the 6.0 ms timed region (budget 20%) |
| log1p_strided_read_f64_n1048576 | pytorch-cuda | log1p_strided_read_f64_n1048576 untimed 54.1 ms is 868% of the 6.2 ms timed region (budget 20%) |
| erf_strided_read_f64_n1048576 | pytorch-cuda | erf_strided_read_f64_n1048576 untimed 56.8 ms is 820% of the 6.9 ms timed region (budget 20%) |
| sin_strided_read_f64_n1048576 | pytorch-cuda | sin_strided_read_f64_n1048576 untimed 55.1 ms is 1041% of the 5.3 ms timed region (budget 20%) |
| cos_strided_read_f64_n1048576 | pytorch-cuda | cos_strided_read_f64_n1048576 untimed 57.1 ms is 1067% of the 5.4 ms timed region (budget 20%) |
| sqrt_strided_read_f64_n1048576 | pytorch-cuda | sqrt_strided_read_f64_n1048576 untimed 50.2 ms is 1344% of the 3.7 ms timed region (budget 20%) |
| rsqrt_strided_read_f64_n1048576 | pytorch-cuda | rsqrt_strided_read_f64_n1048576 untimed 51.1 ms is 1360% of the 3.8 ms timed region (budget 20%) |
| reduce_prod_strided_read_f64_n1048576 | pytorch-cuda | reduce_prod_strided_read_f64_n1048576 untimed 606.5 ms is 1164% of the 52.1 ms timed region (budget 20%) |
| reduce_max_strided_read_f64_n1048576 | pytorch-cuda | reduce_max_strided_read_f64_n1048576 untimed 16.4 ms is 31% of the 52.3 ms timed region (budget 20%) |
| reduce_min_strided_read_f64_n1048576 | pytorch-cuda | reduce_min_strided_read_f64_n1048576 untimed 17.2 ms is 33% of the 52.4 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_f64_n1048576 | pytorch-cuda | reduce_sum_squares_strided_read_f64_n1048576 untimed 16.4 ms is 40% of the 40.9 ms timed region (budget 20%) |
| tensordot_f64_n262144 | jax-cuda | tensordot_f64_n262144 untimed 648.1 ms is 1956% of the 33.1 ms timed region (budget 20%) |
| vdot_read_f64_n262144 | jax-cuda | vdot_read_f64_n262144 untimed 167.4 ms is 483% of the 34.7 ms timed region (budget 20%) |
| norm_squared_read_f64_n262144 | jax-cuda | norm_squared_read_f64_n262144 untimed 9.3 ms is 26% of the 35.2 ms timed region (budget 20%) |
| add_strided_read_f64_n1048576 | jax-cuda | add_strided_read_f64_n1048576 untimed 298.7 ms is 1722% of the 17.3 ms timed region (budget 20%) |
| mul_strided_read_f64_n1048576 | jax-cuda | mul_strided_read_f64_n1048576 untimed 157.7 ms is 919% of the 17.2 ms timed region (budget 20%) |
| neg_strided_read_f64_n1048576 | jax-cuda | neg_strided_read_f64_n1048576 untimed 136.3 ms is 818% of the 16.7 ms timed region (budget 20%) |
| exp_strided_read_f64_n1048576 | jax-cuda | exp_strided_read_f64_n1048576 untimed 165.0 ms is 1078% of the 15.3 ms timed region (budget 20%) |
| tanh_strided_read_f64_n1048576 | jax-cuda | tanh_strided_read_f64_n1048576 untimed 166.3 ms is 1105% of the 15.0 ms timed region (budget 20%) |
| reduce_sum_strided_read_f64_n1048576 | jax-cuda | reduce_sum_strided_read_f64_n1048576 untimed 160.8 ms is 492% of the 32.7 ms timed region (budget 20%) |
| conj_strided_read_c64_n1048576 | jax-cuda | conj_strided_read_c64_n1048576 untimed 262.8 ms is 3215% of the 8.2 ms timed region (budget 20%) |
| dot_general_batch_f64_s256 | jax-cuda | dot_general_batch_f64_s256 untimed 514.5 ms is 1040% of the 49.5 ms timed region (budget 20%) |
| dot_conj_l0r0_c64_n262144 | jax-cuda | dot_conj_l0r0_c64_n262144 untimed 86.2 ms is 249% of the 34.7 ms timed region (budget 20%) |
| einsum_plan_owned_f64_s256 | jax-cuda | einsum_plan_owned_f64_s256 untimed 394.1 ms is 1288% of the 30.6 ms timed region (budget 20%) |
| einsum_plan_read_f64_s256 | jax-cuda | einsum_plan_read_f64_s256 untimed 11.3 ms is 36% of the 31.3 ms timed region (budget 20%) |
| einsum_plan_strided_read_f64_s256 | jax-cuda | einsum_plan_strided_read_f64_s256 untimed 223.2 ms is 728% of the 30.7 ms timed region (budget 20%) |
| sub_strided_read_f64_n1048576 | jax-cuda | sub_strided_read_f64_n1048576 untimed 173.3 ms is 1018% of the 17.0 ms timed region (budget 20%) |
| div_strided_read_f64_n1048576 | jax-cuda | div_strided_read_f64_n1048576 untimed 156.4 ms is 969% of the 16.1 ms timed region (budget 20%) |
| rem_strided_read_f64_n1048576 | jax-cuda | rem_strided_read_f64_n1048576 untimed 184.2 ms is 1230% of the 15.0 ms timed region (budget 20%) |
| pow_strided_read_f64_n1048576 | jax-cuda | pow_strided_read_f64_n1048576 untimed 196.5 ms is 1125% of the 17.5 ms timed region (budget 20%) |
| maximum_strided_read_f64_n1048576 | jax-cuda | maximum_strided_read_f64_n1048576 untimed 152.2 ms is 891% of the 17.1 ms timed region (budget 20%) |
| minimum_strided_read_f64_n1048576 | jax-cuda | minimum_strided_read_f64_n1048576 untimed 152.4 ms is 974% of the 15.6 ms timed region (budget 20%) |
| abs_strided_read_f64_n1048576 | jax-cuda | abs_strided_read_f64_n1048576 untimed 152.6 ms is 1177% of the 13.0 ms timed region (budget 20%) |
| sign_strided_read_f64_n1048576 | jax-cuda | sign_strided_read_f64_n1048576 untimed 155.1 ms is 1051% of the 14.8 ms timed region (budget 20%) |
| expm1_strided_read_f64_n1048576 | jax-cuda | expm1_strided_read_f64_n1048576 untimed 152.4 ms is 1034% of the 14.7 ms timed region (budget 20%) |
| log_strided_read_f64_n1048576 | jax-cuda | log_strided_read_f64_n1048576 untimed 170.9 ms is 1271% of the 13.4 ms timed region (budget 20%) |
| log1p_strided_read_f64_n1048576 | jax-cuda | log1p_strided_read_f64_n1048576 untimed 182.8 ms is 1375% of the 13.3 ms timed region (budget 20%) |
| erf_strided_read_f64_n1048576 | jax-cuda | erf_strided_read_f64_n1048576 untimed 164.5 ms is 891% of the 18.5 ms timed region (budget 20%) |
| sin_strided_read_f64_n1048576 | jax-cuda | sin_strided_read_f64_n1048576 untimed 183.3 ms is 1270% of the 14.4 ms timed region (budget 20%) |
| cos_strided_read_f64_n1048576 | jax-cuda | cos_strided_read_f64_n1048576 untimed 183.3 ms is 1267% of the 14.5 ms timed region (budget 20%) |
| sqrt_strided_read_f64_n1048576 | jax-cuda | sqrt_strided_read_f64_n1048576 untimed 149.9 ms is 1040% of the 14.4 ms timed region (budget 20%) |
| rsqrt_strided_read_f64_n1048576 | jax-cuda | rsqrt_strided_read_f64_n1048576 untimed 142.2 ms is 771% of the 18.4 ms timed region (budget 20%) |
| reduce_prod_strided_read_f64_n1048576 | jax-cuda | reduce_prod_strided_read_f64_n1048576 untimed 158.9 ms is 375% of the 42.4 ms timed region (budget 20%) |
| reduce_max_strided_read_f64_n1048576 | jax-cuda | reduce_max_strided_read_f64_n1048576 untimed 212.8 ms is 640% of the 33.3 ms timed region (budget 20%) |
| reduce_min_strided_read_f64_n1048576 | jax-cuda | reduce_min_strided_read_f64_n1048576 untimed 103.4 ms is 328% of the 31.5 ms timed region (budget 20%) |
| reduce_sum_squares_strided_read_f64_n1048576 | jax-cuda | reduce_sum_squares_strided_read_f64_n1048576 untimed 203.1 ms is 543% of the 37.4 ms timed region (budget 20%) |
