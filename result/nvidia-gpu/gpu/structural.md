# gpu/structural: CUDA public API benchmark

Measured cells: **76**. Unsupported cells: **4**, including **0** numerically verified but timing-excluded cells. Historical cells: **16** (status `superseded`, excluded from the current counts above and listed under Superseded rows). Unsupported and historical cells do not count as measured coverage.

Logical traffic: this run measured a plain device copy of 67108864 bytes at **1420.7 GB/s** on this device. Every record carries the logical bytes the case must move per operation and the ratio of the case's implied rate to that copy rate, in the sampling table below. Logical bytes are the declared array sizes, not device DRAM traffic: a case whose operands stay in cache moves less DRAM than its arrays suggest, so a ratio above 1 is recorded, not rejected.

Raw run: `data/results/nvidia-gpu/gpu/structural/20261227_013009/`.

Isolated public APIs and explicit unsupported timing contracts. Issue 155.

This run compiled **2 NVRTC modules** in 1 of its arms, because the CUDA artifact cache started cold. The untimed wall of the cases that compiled is **8.3 s** of its 20.1 s of recorded case wall clock, and that wall also holds their fixture read, transfers and verification, so it is not a compile time.

Values are median (IQR) **µs per operation**. Samples time batches of declared operations plus device synchronization; retained output memory is limited to 256 MiB. Batch counts and raw durations are preserved in JSONL.

Cases marked † (**8** of 20) were sampled with a different number of operations per sample on different arms (see Ops/sample in the sampling table). Each value is still per operation, but the arms amortise launch and synchronization over different batch sizes, so a ratio between their columns is approximate and is not presented as a like-for-like comparison.

Setup, input transfers, library/plan initialization, JIT compilation, validation downloads and output destruction are outside timing. Intrinsic output allocation is inside timing; output-reuse rows instead use preallocated destinations across samples. Accumulating destinations are restored from prepared GPU seeds and synchronized before every batch clock, including initialization and calibration. Direct and eager each use one entered session across samples; direct FFT uses cached `FftExecutor`. JAX eager and compiled JIT are separate arms.

All measured output elements are checked against independently generated NumPy/SciPy reference results before and after sampling. Unsupported rows include unavailable APIs and APIs whose internal setup cannot be excluded; these are not performance measurements. Short batches limited by output memory remain identifiable in the sampling table.

Reshape-copy cases add a leading singleton dimension and materialize the full output. Direct Tensor.reshape and EagerSession.reshape copy device data; PyTorch calls public view_copy. Direct/PyTorch initial/final allocation-pointer checks are untimed and reject input aliasing. Eager reshape copies its input before returning a descriptor view; original CUDA placement/shape/dtype are checked and a public inspection copy is made outside timing. JAX reshape has no established matching owned-output guarantee and remains unsupported; reshape-plus-copy composition is not substituted.

Stack selects actual public Tensor.stack/EagerSession.stack with two distinct inputs and axis 0 or 2. Their intrinsic intermediate allocations are part of this public stack operation. PyTorch/JAX use native stack; final outputs are fully verified. Direct Rust initial/final pointer checks reject aliasing either input outside timing; eager original descriptors are checked before any untimed inspection copy.

Axis-specific cases declare a `layout_class` (`contiguous_axis` or `strided_axis`) in both the case id and the Layout class column (`tenferro-benchmark#626`). Backends are paired by physical memory access pattern in their native layout (column-major `tenferro-*` vs row-major `pytorch-*`/`jax-*`), and both classes are reported as separate rows.

| Case | Layout class | tenferro-cuda-direct | tenferro-cuda-direct launches/op | pytorch-cuda | jax-cuda |
| --- | --- | ---: | ---: | ---: | ---: |
| pad_default_f64_n1048576 † | — | 34.359 (0.068) | 1 | 20.525 (0.430) | 118.046 (6.627) |
| slice_default_f64_n1048576 † | — | 15.207 (0.036) | 1 | 8.909 (0.187) | 101.898 (1.139) |
| reverse_default_f64_n1048576 † | — | 10.833 (0.035) | 1 | 10.576 (0.047) | 68.888 (0.982) |
| concatenate_default_f64_n1048576 | — | 36.772 (0.116) (superseded) | — | 24.374 (0.203) (superseded) | 57.874 (2.272) (superseded) |
| concatenate_contiguous_axis_f64_n1048576 | contiguous_axis | 36.367 (0.269) | 2 | 25.173 (0.350) | 124.134 (9.007) |
| concatenate_strided_axis_f64_n1048576 | strided_axis | 39.745 (0.082) | 2 | 25.815 (0.328) | 106.794 (3.186) |
| extract_diag_default_f64_n1048576 † | — | 8.051 (0.014) | 1 | 6.616 (0.027) | 66.441 (4.468) |
| embed_diag_default_f64_n1024 | — | 11.324 (0.062) | 1 | 11.356 (1.719) | 65.899 (2.154) |
| tril_default_f64_n1048576 | — | 15.739 (0.031) | 1 | 10.939 (0.287) | 62.085 (5.593) |
| triu_default_f64_n1048576 | — | 15.701 (0.043) | 1 | 11.299 (0.084) | 61.372 (3.795) |
| take_along_axis_broadcast_indices_f64_n1048576 | — | 36.004 (0.052) (superseded) | — | 15.641 (0.032) (superseded) | 28.708 (0.951) (superseded) |
| take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 | contiguous_axis | 14.564 (0.217) | 2 | 31.347 (8.228) | 59.251 (1.765) |
| take_along_axis_broadcast_indices_strided_axis_f64_n1048576 | strided_axis | 14.553 (0.139) | 2 | 15.726 (0.146) | 58.131 (1.764) |
| scatter_default_f64_n1048576 | — | 31.737 (0.063) | 2 | 22.746 (0.110) | 122.673 (9.737) |
| cast_default_f64_n1048576 † | — | 12.454 (0.031) | 1 | 9.138 (0.169) | 86.017 (1.511) |
| broadcast_in_dim_f64_n1048576 | — | 54.506 (0.077) | 1 | 7.714 (0.151) | 81.319 (3.405) |
| dynamic_slice_in_bounds_f64_n1048576 † | — | 11.652 (0.028) | 1 | unsupported | 98.624 (5.310) |
| gather_axis0_f64_n1048576 | — | 29.818 (0.019) (superseded) | — | 6.759 (0.126) (superseded) | 45.126 (1.238) (superseded) |
| gather_contiguous_axis_f64_n1048576 † | contiguous_axis | 7.314 (0.031) | 1 | 9.166 (0.279) | 83.673 (1.552) |
| gather_strided_axis_f64_n1048576 † | strided_axis | 9.072 (0.015) | 1 | 9.178 (0.239) | 89.527 (4.623) |
| reshape_copy_f64_n1048576 | — | 14.651 (0.048) | 1 | 8.768 (0.104) | unsupported |
| stack_axis0_f64_n1048576 | — | 75.019 (0.185) (superseded) | — | 24.025 (0.237) (superseded) | 59.461 (1.637) (superseded) |
| stack_contiguous_axis_f64_n1048576 | contiguous_axis | 71.462 (0.548) | 4 | 25.493 (0.333) | 107.807 (13.678) |
| stack_strided_axis_f64_n1048576 | strided_axis | 72.841 (0.188) | 4 | 45.619 (0.204) | 108.007 (5.449) |

## API-inclusive eager results

These values include eager dispatch through the `EagerTensor` API and any AD bookkeeping or output wrapping performed by the call.

| Case | Layout class | tenferro-cuda-eager | tenferro-cuda-eager launches/op |
| --- | --- | ---: | ---: |
| pad_default_f64_n1048576 † | — | 35.334 (0.241) | 1 |
| slice_default_f64_n1048576 † | — | unsupported | — |
| reverse_default_f64_n1048576 † | — | 11.315 (0.043) | 1 |
| concatenate_default_f64_n1048576 | — | 36.951 (0.156) (superseded) | — |
| concatenate_contiguous_axis_f64_n1048576 | contiguous_axis | 36.818 (0.267) | 2 |
| concatenate_strided_axis_f64_n1048576 | strided_axis | 40.202 (0.136) | 2 |
| extract_diag_default_f64_n1048576 † | — | 8.485 (0.060) | 1 |
| embed_diag_default_f64_n1024 | — | 11.530 (0.053) | 1 |
| tril_default_f64_n1048576 | — | 15.938 (0.052) | 1 |
| triu_default_f64_n1048576 | — | 15.915 (0.034) | 1 |
| take_along_axis_broadcast_indices_f64_n1048576 | — | 34.829 (0.078) (superseded) | — |
| take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 | contiguous_axis | 9.266 (0.042) | 1 |
| take_along_axis_broadcast_indices_strided_axis_f64_n1048576 | strided_axis | 8.860 (0.492) | 1 |
| scatter_default_f64_n1048576 | — | 32.172 (0.067) | 2 |
| cast_default_f64_n1048576 † | — | 21.378 (0.025) | 2 |
| broadcast_in_dim_f64_n1048576 | — | unsupported | — |
| dynamic_slice_in_bounds_f64_n1048576 † | — | 11.838 (0.023) | 1 |
| gather_axis0_f64_n1048576 | — | 29.888 (0.021) (superseded) | — |
| gather_contiguous_axis_f64_n1048576 † | contiguous_axis | 7.484 (0.064) | 1 |
| gather_strided_axis_f64_n1048576 † | strided_axis | 9.224 (0.030) | 1 |
| reshape_copy_f64_n1048576 | — | 0.844 (0.005) | 0 |
| stack_axis0_f64_n1048576 | — | 68.763 (0.382) (superseded) | — |
| stack_contiguous_axis_f64_n1048576 | contiguous_axis | 37.052 (0.204) | 2 |
| stack_strided_axis_f64_n1048576 | strided_axis | 40.081 (0.162) | 2 |

## Sampling

| Case | Backend | Ops/sample | Samples | Median batch ms | Bytes/op | Copy ratio | Verification error/tolerance |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| broadcast_in_dim_f64_n1048576 | jax-cuda | 32 | 15 | 2.602 | 8396800 | 0.073 | 0 |
| broadcast_in_dim_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.247 | 8396800 | 0.766 | 0 |
| broadcast_in_dim_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 1.744 | 8396800 | 0.108 | 0 |
| broadcast_in_dim_f64_n1048576 | tenferro-cuda-eager | — | — | — | 8396800 | unavailable | Eager broadcast returns a lazy broadcast view, not the materialized full output required by this case. |
| cast_default_f64_n1048576 | jax-cuda | 32 | 15 | 2.753 | 12582912 | 0.103 | 0 |
| cast_default_f64_n1048576 | pytorch-cuda | 64 | 15 | 0.585 | 12582912 | 0.969 | 0 |
| cast_default_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 0.797 | 12582912 | 0.711 | 0 |
| cast_default_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 1.368 | 12582912 | 0.414 | 0 |
| concatenate_contiguous_axis_f64_n1048576 | jax-cuda | 16 | 15 | 1.986 | 33554432 | 0.190 | 0 |
| concatenate_contiguous_axis_f64_n1048576 | pytorch-cuda | 16 | 15 | 0.403 | 33554432 | 0.938 | 0 |
| concatenate_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.582 | 33554432 | 0.649 | 0 |
| concatenate_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.589 | 33554432 | 0.641 | 0 |
| concatenate_strided_axis_f64_n1048576 | jax-cuda | 16 | 15 | 1.709 | 33554432 | 0.221 | 0 |
| concatenate_strided_axis_f64_n1048576 | pytorch-cuda | 16 | 15 | 0.413 | 33554432 | 0.915 | 0 |
| concatenate_strided_axis_f64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.636 | 33554432 | 0.594 | 0 |
| concatenate_strided_axis_f64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.643 | 33554432 | 0.587 | 0 |
| dynamic_slice_in_bounds_f64_n1048576 | jax-cuda | 32 | 15 | 3.156 | 10485776 | 0.075 | 0 |
| dynamic_slice_in_bounds_f64_n1048576 | pytorch-cuda | — | — | — | 10485776 | unavailable | No matched single materializing multidimensional slice API with CUDA-resident start indices and clamping; index construction/composed slicing is not substituted. |
| dynamic_slice_in_bounds_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 1.491 | 10485776 | 0.633 | 0 |
| dynamic_slice_in_bounds_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 1.515 | 10485776 | 0.623 | 0 |
| embed_diag_default_f64_n1024 | jax-cuda | 32 | 15 | 2.109 | 8396800 | 0.090 | 0 |
| embed_diag_default_f64_n1024 | pytorch-cuda | 32 | 15 | 0.363 | 8396800 | 0.520 | 0 |
| embed_diag_default_f64_n1024 | tenferro-cuda-direct | 32 | 15 | 0.362 | 8396800 | 0.522 | 0 |
| embed_diag_default_f64_n1024 | tenferro-cuda-eager | 32 | 15 | 0.369 | 8396800 | 0.513 | 0 |
| extract_diag_default_f64_n1048576 | jax-cuda | 32 | 15 | 2.126 | 8396800 | 0.089 | 0 |
| extract_diag_default_f64_n1048576 | pytorch-cuda | 512 | 15 | 3.387 | 8396800 | 0.893 | 0 |
| extract_diag_default_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 2.061 | 8396800 | 0.734 | 0 |
| extract_diag_default_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 2.172 | 8396800 | 0.697 | 0 |
| gather_contiguous_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.678 | 12587008 | 0.106 | 0 |
| gather_contiguous_axis_f64_n1048576 | pytorch-cuda | 64 | 15 | 0.587 | 12587008 | 0.967 | 0 |
| gather_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 0.468 | 12587008 | 1.211 | 0 |
| gather_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 0.479 | 12587008 | 1.184 | 0 |
| gather_strided_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.865 | 12587008 | 0.099 | 0 |
| gather_strided_axis_f64_n1048576 | pytorch-cuda | 64 | 15 | 0.587 | 12587008 | 0.965 | 0 |
| gather_strided_axis_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 0.581 | 12587008 | 0.977 | 0 |
| gather_strided_axis_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 0.590 | 12587008 | 0.960 | 0 |
| pad_default_f64_n1048576 | jax-cuda | 2 | 15 | 0.236 | 16908288 | 0.101 | 0 |
| pad_default_f64_n1048576 | pytorch-cuda | 2 | 15 | 0.041 | 16908288 | 0.580 | 0 |
| pad_default_f64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.550 | 16908288 | 0.346 | 0 |
| pad_default_f64_n1048576 | tenferro-cuda-eager | 8 | 15 | 0.283 | 16908288 | 0.337 | 0 |
| reshape_copy_f64_n1048576 | jax-cuda | — | — | — | 16777216 | unavailable | No established single-call JAX reshape API that guarantees owned output materialization; native reshape may alias input. Reshape plus copy is a different composed contract. |
| reshape_copy_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.281 | 16777216 | 1.347 | 0 |
| reshape_copy_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.469 | 16777216 | 0.806 | 0 |
| reshape_copy_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.027 | 16777216 | 13.991 | 0 |
| reverse_default_f64_n1048576 | jax-cuda | 32 | 15 | 2.204 | 16777216 | 0.171 | 0 |
| reverse_default_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.338 | 16777216 | 1.117 | 0 |
| reverse_default_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.347 | 16777216 | 1.090 | 0 |
| reverse_default_f64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.181 | 16777216 | 1.044 | 0 |
| scatter_default_f64_n1048576 | jax-cuda | 32 | 15 | 3.926 | 25165824 | 0.144 | 0 |
| scatter_default_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.728 | 25165824 | 0.779 | 0 |
| scatter_default_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 1.016 | 25165824 | 0.558 | 0 |
| scatter_default_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 1.030 | 25165824 | 0.551 | 0 |
| slice_default_f64_n1048576 | jax-cuda | 16 | 15 | 1.630 | 12582912 | 0.087 | 0 |
| slice_default_f64_n1048576 | pytorch-cuda | 64 | 15 | 0.570 | 12582912 | 0.994 | 0 |
| slice_default_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 0.973 | 12582912 | 0.582 | 0 |
| slice_default_f64_n1048576 | tenferro-cuda-eager | — | — | — | 12582912 | unavailable | EagerSession::slice returns a lazy metadata view; it is not equivalent to the materializing direct slice / torch.slice_copy / JAX slice contract. No copy is added inside its timer. |
| stack_contiguous_axis_f64_n1048576 | jax-cuda | 16 | 15 | 1.725 | 33554432 | 0.219 | 0 |
| stack_contiguous_axis_f64_n1048576 | pytorch-cuda | 16 | 15 | 0.408 | 33554432 | 0.926 | 0 |
| stack_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 16 | 15 | 1.143 | 33554432 | 0.330 | 0 |
| stack_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.593 | 33554432 | 0.637 | 0 |
| stack_strided_axis_f64_n1048576 | jax-cuda | 16 | 15 | 1.728 | 33554432 | 0.219 | 0 |
| stack_strided_axis_f64_n1048576 | pytorch-cuda | 16 | 15 | 0.730 | 33554432 | 0.518 | 0 |
| stack_strided_axis_f64_n1048576 | tenferro-cuda-direct | 16 | 15 | 1.165 | 33554432 | 0.324 | 0 |
| stack_strided_axis_f64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.641 | 33554432 | 0.589 | 0 |
| take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 | jax-cuda | 64 | 15 | 3.792 | 12587008 | 0.150 | 0 |
| take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 | pytorch-cuda | 64 | 15 | 2.006 | 12587008 | 0.283 | 0 |
| take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 0.932 | 12587008 | 0.608 | 0 |
| take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 0.593 | 12587008 | 0.956 | 0 |
| take_along_axis_broadcast_indices_strided_axis_f64_n1048576 | jax-cuda | 64 | 15 | 3.720 | 12587008 | 0.152 | 0 |
| take_along_axis_broadcast_indices_strided_axis_f64_n1048576 | pytorch-cuda | 64 | 15 | 1.006 | 12587008 | 0.563 | 0 |
| take_along_axis_broadcast_indices_strided_axis_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 0.931 | 12587008 | 0.609 | 0 |
| take_along_axis_broadcast_indices_strided_axis_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 0.567 | 12587008 | 1.000 | 0 |
| tril_default_f64_n1048576 | jax-cuda | 32 | 15 | 1.987 | 16777216 | 0.190 | 0 |
| tril_default_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.350 | 16777216 | 1.080 | 0 |
| tril_default_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.504 | 16777216 | 0.750 | 0 |
| tril_default_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.510 | 16777216 | 0.741 | 0 |
| triu_default_f64_n1048576 | jax-cuda | 32 | 15 | 1.964 | 16777216 | 0.192 | 0 |
| triu_default_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.362 | 16777216 | 1.045 | 0 |
| triu_default_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.502 | 16777216 | 0.752 | 0 |
| triu_default_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.509 | 16777216 | 0.742 | 0 |

## Superseded rows

The following legacy axis-specific rows are preserved with their original recorded values for historical traceability, marked `superseded` (`benchmarks/superseded-rows.yaml`). Do not read ratios across backends from these rows; use the `contiguous_axis` and `strided_axis` replacement rows instead.

- `concatenate_default_f64_n1048576` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `concatenate_contiguous_axis_f64_n1048576`, `concatenate_strided_axis_f64_n1048576`.
- `gather_axis0_f64_n1048576` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `gather_contiguous_axis_f64_n1048576`, `gather_strided_axis_f64_n1048576`.
- `stack_axis0_f64_n1048576` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `stack_contiguous_axis_f64_n1048576`, `stack_strided_axis_f64_n1048576`.
- `take_along_axis_broadcast_indices_f64_n1048576` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576`, `take_along_axis_broadcast_indices_strided_axis_f64_n1048576`.

## Run metadata

```yaml
schema_version: 1
target_profile: nvidia-gpu
suite_id: gpu/structural
suite_file: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/data/results/nvidia-gpu/gpu/routine_selection/20261227_013009/gpu_structural.yaml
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
    concatenate_contiguous_axis_f64_n1048576: contiguous_axis
    concatenate_strided_axis_f64_n1048576: strided_axis
    gather_contiguous_axis_f64_n1048576: contiguous_axis
    gather_strided_axis_f64_n1048576: strided_axis
    stack_contiguous_axis_f64_n1048576: contiguous_axis
    stack_strided_axis_f64_n1048576: strided_axis
    take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576: contiguous_axis
    take_along_axis_broadcast_indices_strided_axis_f64_n1048576: strided_axis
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
  - 0.092701
  - 0.092741
  - 0.097161
  - 0.093031
  - 0.093801
  - 0.09642
  - 0.094171
  - 0.093781
  - 0.094981
  - 0.095411
  - 0.092341
  - 0.094471
  - 0.09486
  - 0.095021
  - 0.099141
  median_ms: 0.094471
  bytes_per_second: 1420729409024.992
  torch_version: 2.11.0+cu128
  cuda_version: '12.8'
  timestamp: '2026-12-27T01:42:30.189905+00:00'
gpu_assignment:
  role: benchmark
  physical_device_index: 0
  device_uuid: GPU-ffe68940-7635-62ad-804a-c6d9eb6979b9
  cuda_visible_devices: GPU-ffe68940-7635-62ad-804a-c6d9eb6979b9
  process_device_ordinal: 0
  verification_only: false
collection:
  command: BENCHMARK_TARGET_PROFILE=nvidia-gpu GPU_BENCH_DEVICE=0 BENCH_RUNS=15 BENCH_WARMUPS=3
    ./scripts/run_gpu_public_api.sh structural
  devcontainer_config: .devcontainer/cuda/devcontainer.json
  expected_cases: 20
  selected_cases: 20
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
    data/results/nvidia-gpu/gpu/structural/20261227_013009/fixtures/manifest.json: 193d8e2d8cfd9c15363b4d34ef8fe7e318b656872e99084ec9484563227cae51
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
        finished_at: '2026-12-27T01:42:57Z'
      pytorch-cuda:
        arm: pytorch-cuda
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-27T01:42:51Z'
      tenferro-cuda-direct:
        arm: tenferro-cuda-direct
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-27T01:42:42Z'
      tenferro-cuda-eager:
        arm: tenferro-cuda-eager
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-27T01:42:45Z'
  compile:
    case_wall_seconds: 20.05
    compiling_processes: 1
    modules_compiled: 2
    compile_time_ms: null
    compile_time_scope: 'not measured: no compile interval was recorded; `compile_modules`
      counts the NVRTC modules and the untimed wall is the case wall'
    untimed_wall_seconds: 8.297
```

## Untimed work over the recorded budget

Each row records the wall clock it spent outside its timed region. These cases spent more than the recorded budget ratio (0.2) there. The threshold has no measured basis, so this is a recorded warning: it does not change a cell, its acceptance or the exit status of the run.

| Case | Backend | Warning |
| --- | --- | --- |
| pad_default_f64_n1048576 | tenferro-cuda-direct | pad_default_f64_n1048576 untimed 150.1 ms is 1817% of the 8.3 ms timed region (budget 20%) |
| slice_default_f64_n1048576 | tenferro-cuda-direct | slice_default_f64_n1048576 untimed 31.8 ms is 213% of the 15.0 ms timed region (budget 20%) |
| reverse_default_f64_n1048576 | tenferro-cuda-direct | reverse_default_f64_n1048576 untimed 74.6 ms is 1434% of the 5.2 ms timed region (budget 20%) |
| concatenate_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | concatenate_contiguous_axis_f64_n1048576 untimed 225.8 ms is 2581% of the 8.7 ms timed region (budget 20%) |
| concatenate_strided_axis_f64_n1048576 | tenferro-cuda-direct | concatenate_strided_axis_f64_n1048576 untimed 226.7 ms is 2377% of the 9.5 ms timed region (budget 20%) |
| extract_diag_default_f64_n1048576 | tenferro-cuda-direct | extract_diag_default_f64_n1048576 untimed 12.0 ms is 39% of the 30.9 ms timed region (budget 20%) |
| embed_diag_default_f64_n1024 | tenferro-cuda-direct | embed_diag_default_f64_n1024 untimed 66.7 ms is 1226% of the 5.4 ms timed region (budget 20%) |
| tril_default_f64_n1048576 | tenferro-cuda-direct | tril_default_f64_n1048576 untimed 73.7 ms is 976% of the 7.6 ms timed region (budget 20%) |
| triu_default_f64_n1048576 | tenferro-cuda-direct | triu_default_f64_n1048576 untimed 68.6 ms is 910% of the 7.5 ms timed region (budget 20%) |
| take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 untimed 574.9 ms is 4083% of the 14.1 ms timed region (budget 20%) |
| take_along_axis_broadcast_indices_strided_axis_f64_n1048576 | tenferro-cuda-direct | take_along_axis_broadcast_indices_strided_axis_f64_n1048576 untimed 34.7 ms is 248% of the 14.0 ms timed region (budget 20%) |
| scatter_default_f64_n1048576 | tenferro-cuda-direct | scatter_default_f64_n1048576 untimed 7722.3 ms is 50683% of the 15.2 ms timed region (budget 20%) |
| cast_default_f64_n1048576 | tenferro-cuda-direct | cast_default_f64_n1048576 untimed 29.7 ms is 248% of the 12.0 ms timed region (budget 20%) |
| broadcast_in_dim_f64_n1048576 | tenferro-cuda-direct | broadcast_in_dim_f64_n1048576 untimed 29.4 ms is 111% of the 26.4 ms timed region (budget 20%) |
| dynamic_slice_in_bounds_f64_n1048576 | tenferro-cuda-direct | dynamic_slice_in_bounds_f64_n1048576 untimed 16.7 ms is 74% of the 22.5 ms timed region (budget 20%) |
| gather_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | gather_contiguous_axis_f64_n1048576 untimed 30.9 ms is 439% of the 7.1 ms timed region (budget 20%) |
| gather_strided_axis_f64_n1048576 | tenferro-cuda-direct | gather_strided_axis_f64_n1048576 untimed 31.9 ms is 367% of the 8.7 ms timed region (budget 20%) |
| reshape_copy_f64_n1048576 | tenferro-cuda-direct | reshape_copy_f64_n1048576 untimed 28.0 ms is 398% of the 7.0 ms timed region (budget 20%) |
| stack_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | stack_contiguous_axis_f64_n1048576 untimed 200.6 ms is 1170% of the 17.2 ms timed region (budget 20%) |
| stack_strided_axis_f64_n1048576 | tenferro-cuda-direct | stack_strided_axis_f64_n1048576 untimed 240.2 ms is 1373% of the 17.5 ms timed region (budget 20%) |
| pad_default_f64_n1048576 | tenferro-cuda-eager | pad_default_f64_n1048576 untimed 154.8 ms is 3631% of the 4.3 ms timed region (budget 20%) |
| reverse_default_f64_n1048576 | tenferro-cuda-eager | reverse_default_f64_n1048576 untimed 83.1 ms is 3056% of the 2.7 ms timed region (budget 20%) |
| concatenate_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | concatenate_contiguous_axis_f64_n1048576 untimed 225.2 ms is 2543% of the 8.9 ms timed region (budget 20%) |
| concatenate_strided_axis_f64_n1048576 | tenferro-cuda-eager | concatenate_strided_axis_f64_n1048576 untimed 213.6 ms is 2214% of the 9.7 ms timed region (budget 20%) |
| extract_diag_default_f64_n1048576 | tenferro-cuda-eager | extract_diag_default_f64_n1048576 untimed 12.0 ms is 37% of the 32.7 ms timed region (budget 20%) |
| embed_diag_default_f64_n1024 | tenferro-cuda-eager | embed_diag_default_f64_n1024 untimed 69.0 ms is 1209% of the 5.7 ms timed region (budget 20%) |
| tril_default_f64_n1048576 | tenferro-cuda-eager | tril_default_f64_n1048576 untimed 74.4 ms is 972% of the 7.7 ms timed region (budget 20%) |
| triu_default_f64_n1048576 | tenferro-cuda-eager | triu_default_f64_n1048576 untimed 67.8 ms is 887% of the 7.6 ms timed region (budget 20%) |
| take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 untimed 41.0 ms is 460% of the 8.9 ms timed region (budget 20%) |
| take_along_axis_broadcast_indices_strided_axis_f64_n1048576 | tenferro-cuda-eager | take_along_axis_broadcast_indices_strided_axis_f64_n1048576 untimed 49.2 ms is 572% of the 8.6 ms timed region (budget 20%) |
| scatter_default_f64_n1048576 | tenferro-cuda-eager | scatter_default_f64_n1048576 untimed 98.8 ms is 639% of the 15.5 ms timed region (budget 20%) |
| cast_default_f64_n1048576 | tenferro-cuda-eager | cast_default_f64_n1048576 untimed 69.0 ms is 333% of the 20.7 ms timed region (budget 20%) |
| dynamic_slice_in_bounds_f64_n1048576 | tenferro-cuda-eager | dynamic_slice_in_bounds_f64_n1048576 untimed 22.4 ms is 98% of the 22.7 ms timed region (budget 20%) |
| gather_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | gather_contiguous_axis_f64_n1048576 untimed 43.0 ms is 596% of the 7.2 ms timed region (budget 20%) |
| gather_strided_axis_f64_n1048576 | tenferro-cuda-eager | gather_strided_axis_f64_n1048576 untimed 50.7 ms is 568% of the 8.9 ms timed region (budget 20%) |
| reshape_copy_f64_n1048576 | tenferro-cuda-eager | reshape_copy_f64_n1048576 untimed 79.9 ms is 19676% of the 0.4 ms timed region (budget 20%) |
| stack_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | stack_contiguous_axis_f64_n1048576 untimed 216.8 ms is 2399% of the 9.0 ms timed region (budget 20%) |
| stack_strided_axis_f64_n1048576 | tenferro-cuda-eager | stack_strided_axis_f64_n1048576 untimed 236.6 ms is 2456% of the 9.6 ms timed region (budget 20%) |
| pad_default_f64_n1048576 | pytorch-cuda | pad_default_f64_n1048576 untimed 269.6 ms is 42911% of the 0.6 ms timed region (budget 20%) |
| slice_default_f64_n1048576 | pytorch-cuda | slice_default_f64_n1048576 untimed 61.6 ms is 723% of the 8.5 ms timed region (budget 20%) |
| reverse_default_f64_n1048576 | pytorch-cuda | reverse_default_f64_n1048576 untimed 139.1 ms is 2718% of the 5.1 ms timed region (budget 20%) |
| concatenate_contiguous_axis_f64_n1048576 | pytorch-cuda | concatenate_contiguous_axis_f64_n1048576 untimed 471.7 ms is 7766% of the 6.1 ms timed region (budget 20%) |
| concatenate_strided_axis_f64_n1048576 | pytorch-cuda | concatenate_strided_axis_f64_n1048576 untimed 259.9 ms is 4198% of the 6.2 ms timed region (budget 20%) |
| extract_diag_default_f64_n1048576 | pytorch-cuda | extract_diag_default_f64_n1048576 untimed 20.9 ms is 41% of the 51.0 ms timed region (budget 20%) |
| embed_diag_default_f64_n1024 | pytorch-cuda | embed_diag_default_f64_n1024 untimed 110.3 ms is 1851% of the 6.0 ms timed region (budget 20%) |
| tril_default_f64_n1048576 | pytorch-cuda | tril_default_f64_n1048576 untimed 140.3 ms is 2563% of the 5.5 ms timed region (budget 20%) |
| triu_default_f64_n1048576 | pytorch-cuda | triu_default_f64_n1048576 untimed 140.6 ms is 2583% of the 5.4 ms timed region (budget 20%) |
| take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 | pytorch-cuda | take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 untimed 106.4 ms is 365% of the 29.2 ms timed region (budget 20%) |
| take_along_axis_broadcast_indices_strided_axis_f64_n1048576 | pytorch-cuda | take_along_axis_broadcast_indices_strided_axis_f64_n1048576 untimed 49.2 ms is 325% of the 15.1 ms timed region (budget 20%) |
| scatter_default_f64_n1048576 | pytorch-cuda | scatter_default_f64_n1048576 untimed 68.6 ms is 621% of the 11.1 ms timed region (budget 20%) |
| cast_default_f64_n1048576 | pytorch-cuda | cast_default_f64_n1048576 untimed 37.7 ms is 427% of the 8.8 ms timed region (budget 20%) |
| broadcast_in_dim_f64_n1048576 | pytorch-cuda | broadcast_in_dim_f64_n1048576 untimed 134.5 ms is 3593% of the 3.7 ms timed region (budget 20%) |
| gather_contiguous_axis_f64_n1048576 | pytorch-cuda | gather_contiguous_axis_f64_n1048576 untimed 56.2 ms is 637% of the 8.8 ms timed region (budget 20%) |
| gather_strided_axis_f64_n1048576 | pytorch-cuda | gather_strided_axis_f64_n1048576 untimed 50.6 ms is 577% of the 8.8 ms timed region (budget 20%) |
| reshape_copy_f64_n1048576 | pytorch-cuda | reshape_copy_f64_n1048576 untimed 133.0 ms is 3148% of the 4.2 ms timed region (budget 20%) |
| stack_contiguous_axis_f64_n1048576 | pytorch-cuda | stack_contiguous_axis_f64_n1048576 untimed 461.0 ms is 7557% of the 6.1 ms timed region (budget 20%) |
| stack_strided_axis_f64_n1048576 | pytorch-cuda | stack_strided_axis_f64_n1048576 untimed 253.2 ms is 2313% of the 10.9 ms timed region (budget 20%) |
| pad_default_f64_n1048576 | jax-cuda | pad_default_f64_n1048576 untimed 403.8 ms is 11282% of the 3.6 ms timed region (budget 20%) |
| slice_default_f64_n1048576 | jax-cuda | slice_default_f64_n1048576 untimed 112.7 ms is 436% of the 25.8 ms timed region (budget 20%) |
| reverse_default_f64_n1048576 | jax-cuda | reverse_default_f64_n1048576 untimed 182.9 ms is 553% of the 33.1 ms timed region (budget 20%) |
| concatenate_contiguous_axis_f64_n1048576 | jax-cuda | concatenate_contiguous_axis_f64_n1048576 untimed 518.7 ms is 1724% of the 30.1 ms timed region (budget 20%) |
| concatenate_strided_axis_f64_n1048576 | jax-cuda | concatenate_strided_axis_f64_n1048576 untimed 376.7 ms is 1464% of the 25.7 ms timed region (budget 20%) |
| extract_diag_default_f64_n1048576 | jax-cuda | extract_diag_default_f64_n1048576 untimed 73.9 ms is 229% of the 32.3 ms timed region (budget 20%) |
| embed_diag_default_f64_n1024 | jax-cuda | embed_diag_default_f64_n1024 untimed 199.5 ms is 620% of the 32.2 ms timed region (budget 20%) |
| tril_default_f64_n1048576 | jax-cuda | tril_default_f64_n1048576 untimed 176.2 ms is 583% of the 30.2 ms timed region (budget 20%) |
| triu_default_f64_n1048576 | jax-cuda | triu_default_f64_n1048576 untimed 197.9 ms is 672% of the 29.5 ms timed region (budget 20%) |
| take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 | jax-cuda | take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 untimed 128.1 ms is 226% of the 56.7 ms timed region (budget 20%) |
| take_along_axis_broadcast_indices_strided_axis_f64_n1048576 | jax-cuda | take_along_axis_broadcast_indices_strided_axis_f64_n1048576 untimed 128.6 ms is 229% of the 56.0 ms timed region (budget 20%) |
| scatter_default_f64_n1048576 | jax-cuda | scatter_default_f64_n1048576 untimed 128.1 ms is 215% of the 59.6 ms timed region (budget 20%) |
| cast_default_f64_n1048576 | jax-cuda | cast_default_f64_n1048576 untimed 87.7 ms is 213% of the 41.2 ms timed region (budget 20%) |
| broadcast_in_dim_f64_n1048576 | jax-cuda | broadcast_in_dim_f64_n1048576 untimed 189.7 ms is 491% of the 38.6 ms timed region (budget 20%) |
| dynamic_slice_in_bounds_f64_n1048576 | jax-cuda | dynamic_slice_in_bounds_f64_n1048576 untimed 119.5 ms is 248% of the 48.1 ms timed region (budget 20%) |
| gather_contiguous_axis_f64_n1048576 | jax-cuda | gather_contiguous_axis_f64_n1048576 untimed 109.2 ms is 270% of the 40.4 ms timed region (budget 20%) |
| gather_strided_axis_f64_n1048576 | jax-cuda | gather_strided_axis_f64_n1048576 untimed 112.6 ms is 264% of the 42.6 ms timed region (budget 20%) |
| stack_contiguous_axis_f64_n1048576 | jax-cuda | stack_contiguous_axis_f64_n1048576 untimed 545.4 ms is 2064% of the 26.4 ms timed region (budget 20%) |
| stack_strided_axis_f64_n1048576 | jax-cuda | stack_strided_axis_f64_n1048576 untimed 288.0 ms is 1097% of the 26.3 ms timed region (budget 20%) |
