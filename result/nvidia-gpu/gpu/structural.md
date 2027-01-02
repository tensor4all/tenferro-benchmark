# gpu/structural: CUDA public API benchmark

Measured cells: **76**. Unsupported cells: **4**, including **0** numerically verified but timing-excluded cells. Historical cells: **16** (status `superseded`, excluded from the current counts above and listed under Superseded rows). Unsupported and historical cells do not count as measured coverage.

Logical traffic: this run measured a plain device copy of 67108864 bytes at **1431.9 GB/s** on this device. Every record carries the logical bytes the case must move per operation and the ratio of the case's implied rate to that copy rate, in the sampling table below. Logical bytes are the declared array sizes, not device DRAM traffic: a case whose operands stay in cache moves less DRAM than its arrays suggest, so a ratio above 1 is recorded, not rejected.

Raw run: `data/results/nvidia-gpu/gpu/structural/20270102_082518/`.

Isolated public APIs and explicit unsupported timing contracts. Issue 155.

This run compiled **2 NVRTC modules** in 1 of its arms, because the CUDA artifact cache started cold. The untimed wall of the cases that compiled is **11.3 s** of its 27.8 s of recorded case wall clock, and that wall also holds their fixture read, transfers and verification, so it is not a compile time.

Values are median (IQR) **µs per operation**. Samples time batches of declared operations plus device synchronization; retained output memory is limited to 256 MiB. Batch counts and raw durations are preserved in JSONL.

Cases marked † (**9** of 20) were sampled with a different number of operations per sample on different arms (see Ops/sample in the sampling table). Each value is still per operation, but the arms amortise launch and synchronization over different batch sizes, so a ratio between their columns is approximate and is not presented as a like-for-like comparison.

Setup, input transfers, library/plan initialization, JIT compilation, validation downloads and output destruction are outside timing. Intrinsic output allocation is inside timing; output-reuse rows instead use preallocated destinations across samples. Accumulating destinations are restored from prepared GPU seeds and synchronized before every batch clock, including initialization and calibration. Direct and eager each use one entered session across samples; direct FFT uses cached `FftExecutor`. JAX eager and compiled JIT are separate arms.

All measured output elements are checked against independently generated NumPy/SciPy reference results before and after sampling. Unsupported rows include unavailable APIs and APIs whose internal setup cannot be excluded; these are not performance measurements. Short batches limited by output memory remain identifiable in the sampling table.

Reshape-copy cases add a leading singleton dimension and materialize the full output. Direct Tensor.reshape and EagerSession.reshape copy device data; PyTorch calls public view_copy. Direct/PyTorch initial/final allocation-pointer checks are untimed and reject input aliasing. Eager reshape copies its input before returning a descriptor view; original CUDA placement/shape/dtype are checked and a public inspection copy is made outside timing. JAX reshape has no established matching owned-output guarantee and remains unsupported; reshape-plus-copy composition is not substituted.

Stack selects actual public Tensor.stack/EagerSession.stack with two distinct inputs and axis 0 or 2. Their intrinsic intermediate allocations are part of this public stack operation. PyTorch/JAX use native stack; final outputs are fully verified. Direct Rust initial/final pointer checks reject aliasing either input outside timing; eager original descriptors are checked before any untimed inspection copy.

Axis-specific cases declare a `layout_class` (`contiguous_axis` or `strided_axis`) in both the case id and the Layout class column (`tenferro-benchmark#626`). Backends are paired by physical memory access pattern in their native layout (column-major `tenferro-*` vs row-major `pytorch-*`/`jax-*`), and both classes are reported as separate rows.

| Case | Layout class | tenferro-cuda-direct | tenferro-cuda-direct launches/op | pytorch-cuda | jax-cuda |
| --- | --- | ---: | ---: | ---: | ---: |
| pad_default_f64_n1048576 | — | 28.659 (0.098) | 1 | 16.832 (0.368) | 69.541 (2.924) |
| slice_default_f64_n1048576 † | — | 12.519 (0.088) | 1 | 11.805 (0.090) | 76.034 (27.917) |
| reverse_default_f64_n1048576 | — | 10.868 (0.024) | 1 | 10.645 (0.059) | 78.131 (1.243) |
| concatenate_default_f64_n1048576 | — | 36.772 (0.116) (superseded) | — | 24.374 (0.203) (superseded) | 57.874 (2.272) (superseded) |
| concatenate_contiguous_axis_f64_n1048576 | contiguous_axis | 36.689 (0.096) | 2 | 24.163 (0.215) | 131.894 (5.187) |
| concatenate_strided_axis_f64_n1048576 | strided_axis | 39.730 (0.134) | 2 | 24.674 (0.143) | 135.032 (2.792) |
| extract_diag_default_f64_n1048576 † | — | 8.905 (0.086) | 1 | 9.324 (0.084) | 97.346 (19.745) |
| embed_diag_default_f64_n1024 | — | 11.312 (0.031) | 1 | 15.665 (1.064) | 69.127 (0.878) |
| tril_default_f64_n1048576 | — | 15.598 (0.036) | 1 | 10.860 (0.036) | 61.035 (1.409) |
| triu_default_f64_n1048576 | — | 15.591 (0.038) | 1 | 11.010 (0.028) | 68.764 (0.974) |
| take_along_axis_broadcast_indices_f64_n1048576 | — | 36.004 (0.052) (superseded) | — | 15.641 (0.032) (superseded) | 28.708 (0.951) (superseded) |
| take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 † | contiguous_axis | 18.355 (0.129) | 2 | 19.953 (0.280) | 67.889 (2.831) |
| take_along_axis_broadcast_indices_strided_axis_f64_n1048576 † | strided_axis | 18.428 (0.314) | 2 | 19.956 (0.218) | 65.428 (1.951) |
| scatter_default_f64_n1048576 † | — | 31.572 (0.068) | 2 | 22.526 (0.123) | 129.281 (1.197) |
| cast_default_f64_n1048576 † | — | 12.576 (0.020) | 1 | 9.036 (0.031) | 86.700 (5.440) |
| broadcast_in_dim_f64_n1048576 | — | 19.342 (0.054) | 1 | 10.139 (0.103) | 69.665 (2.213) |
| dynamic_slice_in_bounds_f64_n1048576 † | — | 13.514 (0.074) | 1 | unsupported | 115.592 (6.545) |
| gather_axis0_f64_n1048576 | — | 29.818 (0.019) (superseded) | — | 6.759 (0.126) (superseded) | 45.126 (1.238) (superseded) |
| gather_contiguous_axis_f64_n1048576 † | contiguous_axis | 11.514 (0.142) | 1 | 12.504 (0.450) | 94.918 (5.507) |
| gather_strided_axis_f64_n1048576 † | strided_axis | 9.092 (0.078) | 1 | 12.678 (0.055) | 82.750 (7.550) |
| reshape_copy_f64_n1048576 | — | 14.638 (0.273) | 1 | 10.602 (0.276) | unsupported |
| stack_axis0_f64_n1048576 | — | 75.019 (0.185) (superseded) | — | 24.025 (0.237) (superseded) | 59.461 (1.637) (superseded) |
| stack_contiguous_axis_f64_n1048576 | contiguous_axis | 70.940 (0.290) | 4 | 24.355 (0.146) | 93.275 (0.988) |
| stack_strided_axis_f64_n1048576 | strided_axis | 73.262 (0.393) | 4 | 44.812 (0.178) | 104.836 (3.867) |

## API-inclusive eager results

These values include eager dispatch through the `EagerTensor` API and any AD bookkeeping or output wrapping performed by the call.

| Case | Layout class | tenferro-cuda-eager | tenferro-cuda-eager launches/op |
| --- | --- | ---: | ---: |
| pad_default_f64_n1048576 | — | 28.862 (0.073) | 1 |
| slice_default_f64_n1048576 † | — | unsupported | — |
| reverse_default_f64_n1048576 | — | 10.991 (0.029) | 1 |
| concatenate_default_f64_n1048576 | — | 36.951 (0.156) (superseded) | — |
| concatenate_contiguous_axis_f64_n1048576 | contiguous_axis | 37.069 (0.067) | 2 |
| concatenate_strided_axis_f64_n1048576 | strided_axis | 40.122 (0.109) | 2 |
| extract_diag_default_f64_n1048576 † | — | 9.767 (1.057) | 1 |
| embed_diag_default_f64_n1024 | — | 11.502 (0.084) | 1 |
| tril_default_f64_n1048576 | — | 15.829 (0.062) | 1 |
| triu_default_f64_n1048576 | — | 15.778 (0.063) | 1 |
| take_along_axis_broadcast_indices_f64_n1048576 | — | 34.829 (0.078) (superseded) | — |
| take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 † | contiguous_axis | 11.479 (0.253) | 1 |
| take_along_axis_broadcast_indices_strided_axis_f64_n1048576 † | strided_axis | 11.758 (0.092) | 1 |
| scatter_default_f64_n1048576 † | — | 31.848 (0.081) | 2 |
| cast_default_f64_n1048576 † | — | 21.259 (0.105) | 2 |
| broadcast_in_dim_f64_n1048576 | — | unsupported | — |
| dynamic_slice_in_bounds_f64_n1048576 † | — | 10.787 (0.101) | 1 |
| gather_axis0_f64_n1048576 | — | 29.888 (0.021) (superseded) | — |
| gather_contiguous_axis_f64_n1048576 † | contiguous_axis | 9.102 (0.083) | 1 |
| gather_strided_axis_f64_n1048576 † | strided_axis | 9.228 (0.109) | 1 |
| reshape_copy_f64_n1048576 | — | 0.891 (0.004) | 0 |
| stack_axis0_f64_n1048576 | — | 68.763 (0.382) (superseded) | — |
| stack_contiguous_axis_f64_n1048576 | contiguous_axis | 37.418 (0.147) | 2 |
| stack_strided_axis_f64_n1048576 | strided_axis | 40.656 (0.056) | 2 |

## Sampling

| Case | Backend | Ops/sample | Samples | Median batch ms | Bytes/op | Copy ratio | Verification error/tolerance |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| broadcast_in_dim_f64_n1048576 | jax-cuda | 32 | 15 | 2.229 | 8396800 | 0.084 | 0 |
| broadcast_in_dim_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.324 | 8396800 | 0.578 | 0 |
| broadcast_in_dim_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.619 | 8396800 | 0.303 | 0 |
| broadcast_in_dim_f64_n1048576 | tenferro-cuda-eager | — | — | — | 8396800 | unavailable | Eager broadcast returns a lazy broadcast view, not the materialized full output required by this case. |
| cast_default_f64_n1048576 | jax-cuda | 32 | 15 | 2.774 | 12582912 | 0.101 | 0 |
| cast_default_f64_n1048576 | pytorch-cuda | 64 | 15 | 0.578 | 12582912 | 0.973 | 0 |
| cast_default_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 0.805 | 12582912 | 0.699 | 0 |
| cast_default_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 1.361 | 12582912 | 0.413 | 0 |
| concatenate_contiguous_axis_f64_n1048576 | jax-cuda | 16 | 15 | 2.110 | 33554432 | 0.178 | 0 |
| concatenate_contiguous_axis_f64_n1048576 | pytorch-cuda | 16 | 15 | 0.387 | 33554432 | 0.970 | 0 |
| concatenate_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.587 | 33554432 | 0.639 | 0 |
| concatenate_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.593 | 33554432 | 0.632 | 0 |
| concatenate_strided_axis_f64_n1048576 | jax-cuda | 16 | 15 | 2.161 | 33554432 | 0.174 | 0 |
| concatenate_strided_axis_f64_n1048576 | pytorch-cuda | 16 | 15 | 0.395 | 33554432 | 0.950 | 0 |
| concatenate_strided_axis_f64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.636 | 33554432 | 0.590 | 0 |
| concatenate_strided_axis_f64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.642 | 33554432 | 0.584 | 0 |
| dynamic_slice_in_bounds_f64_n1048576 | jax-cuda | 16 | 15 | 1.849 | 10485776 | 0.063 | 0 |
| dynamic_slice_in_bounds_f64_n1048576 | pytorch-cuda | — | — | — | 10485776 | unavailable | No matched single materializing multidimensional slice API with CUDA-resident start indices and clamping; index construction/composed slicing is not substituted. |
| dynamic_slice_in_bounds_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 1.730 | 10485776 | 0.542 | 0 |
| dynamic_slice_in_bounds_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 1.381 | 10485776 | 0.679 | 0 |
| embed_diag_default_f64_n1024 | jax-cuda | 32 | 15 | 2.212 | 8396800 | 0.085 | 0 |
| embed_diag_default_f64_n1024 | pytorch-cuda | 32 | 15 | 0.501 | 8396800 | 0.374 | 0 |
| embed_diag_default_f64_n1024 | tenferro-cuda-direct | 32 | 15 | 0.362 | 8396800 | 0.518 | 0 |
| embed_diag_default_f64_n1024 | tenferro-cuda-eager | 32 | 15 | 0.368 | 8396800 | 0.510 | 0 |
| extract_diag_default_f64_n1048576 | jax-cuda | 32 | 15 | 3.115 | 8396800 | 0.060 | 0 |
| extract_diag_default_f64_n1048576 | pytorch-cuda | 256 | 15 | 2.387 | 8396800 | 0.629 | 0 |
| extract_diag_default_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 2.280 | 8396800 | 0.659 | 0 |
| extract_diag_default_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 2.500 | 8396800 | 0.600 | 0 |
| gather_contiguous_axis_f64_n1048576 | jax-cuda | 32 | 15 | 3.037 | 12587008 | 0.093 | 0 |
| gather_contiguous_axis_f64_n1048576 | pytorch-cuda | 64 | 15 | 0.800 | 12587008 | 0.703 | 0 |
| gather_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 0.737 | 12587008 | 0.763 | 0 |
| gather_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 0.583 | 12587008 | 0.966 | 0 |
| gather_strided_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.648 | 12587008 | 0.106 | 0 |
| gather_strided_axis_f64_n1048576 | pytorch-cuda | 64 | 15 | 0.811 | 12587008 | 0.693 | 0 |
| gather_strided_axis_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 0.582 | 12587008 | 0.967 | 0 |
| gather_strided_axis_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 0.591 | 12587008 | 0.953 | 0 |
| pad_default_f64_n1048576 | jax-cuda | 31 | 15 | 2.156 | 16908288 | 0.170 | 0 |
| pad_default_f64_n1048576 | pytorch-cuda | 31 | 15 | 0.522 | 16908288 | 0.702 | 0 |
| pad_default_f64_n1048576 | tenferro-cuda-direct | 31 | 15 | 0.888 | 16908288 | 0.412 | 0 |
| pad_default_f64_n1048576 | tenferro-cuda-eager | 31 | 15 | 0.895 | 16908288 | 0.409 | 0 |
| reshape_copy_f64_n1048576 | jax-cuda | — | — | — | 16777216 | unavailable | No established single-call JAX reshape API that guarantees owned output materialization; native reshape may alias input. Reshape plus copy is a different composed contract. |
| reshape_copy_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.339 | 16777216 | 1.105 | 0 |
| reshape_copy_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.468 | 16777216 | 0.800 | 0 |
| reshape_copy_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.029 | 16777216 | 13.144 | 0 |
| reverse_default_f64_n1048576 | jax-cuda | 32 | 15 | 2.500 | 16777216 | 0.150 | 0 |
| reverse_default_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.341 | 16777216 | 1.101 | 0 |
| reverse_default_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.348 | 16777216 | 1.078 | 0 |
| reverse_default_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.352 | 16777216 | 1.066 | 0 |
| scatter_default_f64_n1048576 | jax-cuda | 16 | 15 | 2.069 | 25165824 | 0.136 | 0 |
| scatter_default_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.721 | 25165824 | 0.780 | 0 |
| scatter_default_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 1.010 | 25165824 | 0.557 | 0 |
| scatter_default_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 1.019 | 25165824 | 0.552 | 0 |
| slice_default_f64_n1048576 | jax-cuda | 32 | 15 | 2.433 | 12582912 | 0.116 | 0 |
| slice_default_f64_n1048576 | pytorch-cuda | 64 | 15 | 0.756 | 12582912 | 0.744 | 0 |
| slice_default_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 0.801 | 12582912 | 0.702 | 0 |
| slice_default_f64_n1048576 | tenferro-cuda-eager | — | — | — | 12582912 | unavailable | EagerSession::slice returns a lazy metadata view; it is not equivalent to the materializing direct slice / torch.slice_copy / JAX slice contract. No copy is added inside its timer. |
| stack_contiguous_axis_f64_n1048576 | jax-cuda | 16 | 15 | 1.492 | 33554432 | 0.251 | 0 |
| stack_contiguous_axis_f64_n1048576 | pytorch-cuda | 16 | 15 | 0.390 | 33554432 | 0.962 | 0 |
| stack_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 16 | 15 | 1.135 | 33554432 | 0.330 | 0 |
| stack_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.599 | 33554432 | 0.626 | 0 |
| stack_strided_axis_f64_n1048576 | jax-cuda | 16 | 15 | 1.677 | 33554432 | 0.224 | 0 |
| stack_strided_axis_f64_n1048576 | pytorch-cuda | 16 | 15 | 0.717 | 33554432 | 0.523 | 0 |
| stack_strided_axis_f64_n1048576 | tenferro-cuda-direct | 16 | 15 | 1.172 | 33554432 | 0.320 | 0 |
| stack_strided_axis_f64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.650 | 33554432 | 0.576 | 0 |
| take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.172 | 12587008 | 0.129 | 0 |
| take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 | pytorch-cuda | 64 | 15 | 1.277 | 12587008 | 0.441 | 0 |
| take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 1.175 | 12587008 | 0.479 | 0 |
| take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 0.735 | 12587008 | 0.766 | 0 |
| take_along_axis_broadcast_indices_strided_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.094 | 12587008 | 0.134 | 0 |
| take_along_axis_broadcast_indices_strided_axis_f64_n1048576 | pytorch-cuda | 64 | 15 | 1.277 | 12587008 | 0.440 | 0 |
| take_along_axis_broadcast_indices_strided_axis_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 1.179 | 12587008 | 0.477 | 0 |
| take_along_axis_broadcast_indices_strided_axis_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 0.752 | 12587008 | 0.748 | 0 |
| tril_default_f64_n1048576 | jax-cuda | 32 | 15 | 1.953 | 16777216 | 0.192 | 0 |
| tril_default_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.348 | 16777216 | 1.079 | 0 |
| tril_default_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.499 | 16777216 | 0.751 | 0 |
| tril_default_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.507 | 16777216 | 0.740 | 0 |
| triu_default_f64_n1048576 | jax-cuda | 32 | 15 | 2.200 | 16777216 | 0.170 | 0 |
| triu_default_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.352 | 16777216 | 1.064 | 0 |
| triu_default_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.499 | 16777216 | 0.752 | 0 |
| triu_default_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.505 | 16777216 | 0.743 | 0 |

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
suite_file: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/data/results/nvidia-gpu/gpu/routine_selection/20270102_082518/gpu_structural.yaml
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
  - 0.093735
  - 0.093232
  - 0.094011
  - 0.094534
  - 0.093629
  - 0.093138
  - 0.092781
  - 0.094628
  - 0.101314
  - 0.09287
  - 0.094031
  - 0.09313
  - 0.094733
  - 0.094065
  - 0.09323
  median_ms: 0.093735
  bytes_per_second: 1431884866912.0393
  torch_version: 2.11.0+cu128
  cuda_version: '12.8'
  timestamp: '2027-01-02T08:40:42.504375+00:00'
gpu_assignment:
  role: benchmark
  physical_device_index: 0
  device_uuid: GPU-2f32ebac-c886-c5af-af82-3b822d285b0b
  cuda_visible_devices: GPU-2f32ebac-c886-c5af-af82-3b822d285b0b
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
    data/results/nvidia-gpu/gpu/structural/20270102_082518/fixtures/manifest.json: 193d8e2d8cfd9c15363b4d34ef8fe7e318b656872e99084ec9484563227cae51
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
        finished_at: '2027-01-02T08:41:19Z'
      pytorch-cuda:
        arm: pytorch-cuda
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2027-01-02T08:41:10Z'
      tenferro-cuda-direct:
        arm: tenferro-cuda-direct
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2027-01-02T08:41:00Z'
      tenferro-cuda-eager:
        arm: tenferro-cuda-eager
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2027-01-02T08:41:04Z'
  compile:
    case_wall_seconds: 27.765
    compiling_processes: 1
    modules_compiled: 2
    compile_time_ms: null
    compile_time_scope: 'not measured: no compile interval was recorded; `compile_modules`
      counts the NVRTC modules and the untimed wall is the case wall'
    untimed_wall_seconds: 11.308
```

## Untimed work over the recorded budget

Each row records the wall clock it spent outside its timed region. These cases spent more than the recorded budget ratio (0.2) there. The threshold has no measured basis, so this is a recorded warning: it does not change a cell, its acceptance or the exit status of the run.

| Case | Backend | Warning |
| --- | --- | --- |
| pad_default_f64_n1048576 | tenferro-cuda-direct | pad_default_f64_n1048576 untimed 141.5 ms is 1060% of the 13.3 ms timed region (budget 20%) |
| slice_default_f64_n1048576 | tenferro-cuda-direct | slice_default_f64_n1048576 untimed 38.7 ms is 321% of the 12.1 ms timed region (budget 20%) |
| reverse_default_f64_n1048576 | tenferro-cuda-direct | reverse_default_f64_n1048576 untimed 89.1 ms is 1704% of the 5.2 ms timed region (budget 20%) |
| concatenate_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | concatenate_contiguous_axis_f64_n1048576 untimed 379.3 ms is 4305% of the 8.8 ms timed region (budget 20%) |
| concatenate_strided_axis_f64_n1048576 | tenferro-cuda-direct | concatenate_strided_axis_f64_n1048576 untimed 393.5 ms is 4124% of the 9.5 ms timed region (budget 20%) |
| extract_diag_default_f64_n1048576 | tenferro-cuda-direct | extract_diag_default_f64_n1048576 untimed 15.6 ms is 46% of the 34.1 ms timed region (budget 20%) |
| embed_diag_default_f64_n1024 | tenferro-cuda-direct | embed_diag_default_f64_n1024 untimed 76.3 ms is 1407% of the 5.4 ms timed region (budget 20%) |
| tril_default_f64_n1048576 | tenferro-cuda-direct | tril_default_f64_n1048576 untimed 84.1 ms is 1123% of the 7.5 ms timed region (budget 20%) |
| triu_default_f64_n1048576 | tenferro-cuda-direct | triu_default_f64_n1048576 untimed 81.5 ms is 1089% of the 7.5 ms timed region (budget 20%) |
| take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 untimed 702.2 ms is 3989% of the 17.6 ms timed region (budget 20%) |
| take_along_axis_broadcast_indices_strided_axis_f64_n1048576 | tenferro-cuda-direct | take_along_axis_broadcast_indices_strided_axis_f64_n1048576 untimed 85.6 ms is 481% of the 17.8 ms timed region (budget 20%) |
| scatter_default_f64_n1048576 | tenferro-cuda-direct | scatter_default_f64_n1048576 untimed 10605.8 ms is 64881% of the 16.3 ms timed region (budget 20%) |
| cast_default_f64_n1048576 | tenferro-cuda-direct | cast_default_f64_n1048576 untimed 62.5 ms is 518% of the 12.1 ms timed region (budget 20%) |
| broadcast_in_dim_f64_n1048576 | tenferro-cuda-direct | broadcast_in_dim_f64_n1048576 untimed 60.0 ms is 646% of the 9.3 ms timed region (budget 20%) |
| dynamic_slice_in_bounds_f64_n1048576 | tenferro-cuda-direct | dynamic_slice_in_bounds_f64_n1048576 untimed 27.7 ms is 107% of the 26.0 ms timed region (budget 20%) |
| gather_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | gather_contiguous_axis_f64_n1048576 untimed 106.4 ms is 957% of the 11.1 ms timed region (budget 20%) |
| gather_strided_axis_f64_n1048576 | tenferro-cuda-direct | gather_strided_axis_f64_n1048576 untimed 90.3 ms is 1029% of the 8.8 ms timed region (budget 20%) |
| reshape_copy_f64_n1048576 | tenferro-cuda-direct | reshape_copy_f64_n1048576 untimed 50.5 ms is 714% of the 7.1 ms timed region (budget 20%) |
| stack_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | stack_contiguous_axis_f64_n1048576 untimed 375.4 ms is 2202% of the 17.0 ms timed region (budget 20%) |
| stack_strided_axis_f64_n1048576 | tenferro-cuda-direct | stack_strided_axis_f64_n1048576 untimed 436.9 ms is 2482% of the 17.6 ms timed region (budget 20%) |
| pad_default_f64_n1048576 | tenferro-cuda-eager | pad_default_f64_n1048576 untimed 144.1 ms is 1074% of the 13.4 ms timed region (budget 20%) |
| reverse_default_f64_n1048576 | tenferro-cuda-eager | reverse_default_f64_n1048576 untimed 102.9 ms is 1948% of the 5.3 ms timed region (budget 20%) |
| concatenate_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | concatenate_contiguous_axis_f64_n1048576 untimed 462.8 ms is 5200% of the 8.9 ms timed region (budget 20%) |
| concatenate_strided_axis_f64_n1048576 | tenferro-cuda-eager | concatenate_strided_axis_f64_n1048576 untimed 439.0 ms is 4560% of the 9.6 ms timed region (budget 20%) |
| extract_diag_default_f64_n1048576 | tenferro-cuda-eager | extract_diag_default_f64_n1048576 untimed 15.8 ms is 41% of the 38.8 ms timed region (budget 20%) |
| embed_diag_default_f64_n1024 | tenferro-cuda-eager | embed_diag_default_f64_n1024 untimed 87.9 ms is 1587% of the 5.5 ms timed region (budget 20%) |
| tril_default_f64_n1048576 | tenferro-cuda-eager | tril_default_f64_n1048576 untimed 88.3 ms is 1160% of the 7.6 ms timed region (budget 20%) |
| triu_default_f64_n1048576 | tenferro-cuda-eager | triu_default_f64_n1048576 untimed 78.4 ms is 1036% of the 7.6 ms timed region (budget 20%) |
| take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 untimed 91.9 ms is 824% of the 11.1 ms timed region (budget 20%) |
| take_along_axis_broadcast_indices_strided_axis_f64_n1048576 | tenferro-cuda-eager | take_along_axis_broadcast_indices_strided_axis_f64_n1048576 untimed 101.4 ms is 894% of the 11.3 ms timed region (budget 20%) |
| scatter_default_f64_n1048576 | tenferro-cuda-eager | scatter_default_f64_n1048576 untimed 112.2 ms is 734% of the 15.3 ms timed region (budget 20%) |
| cast_default_f64_n1048576 | tenferro-cuda-eager | cast_default_f64_n1048576 untimed 76.6 ms is 375% of the 20.4 ms timed region (budget 20%) |
| dynamic_slice_in_bounds_f64_n1048576 | tenferro-cuda-eager | dynamic_slice_in_bounds_f64_n1048576 untimed 24.1 ms is 116% of the 20.8 ms timed region (budget 20%) |
| gather_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | gather_contiguous_axis_f64_n1048576 untimed 92.6 ms is 1058% of the 8.7 ms timed region (budget 20%) |
| gather_strided_axis_f64_n1048576 | tenferro-cuda-eager | gather_strided_axis_f64_n1048576 untimed 111.7 ms is 1256% of the 8.9 ms timed region (budget 20%) |
| reshape_copy_f64_n1048576 | tenferro-cuda-eager | reshape_copy_f64_n1048576 untimed 95.2 ms is 21925% of the 0.4 ms timed region (budget 20%) |
| stack_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | stack_contiguous_axis_f64_n1048576 untimed 450.6 ms is 5017% of the 9.0 ms timed region (budget 20%) |
| stack_strided_axis_f64_n1048576 | tenferro-cuda-eager | stack_strided_axis_f64_n1048576 untimed 409.9 ms is 4203% of the 9.8 ms timed region (budget 20%) |
| pad_default_f64_n1048576 | pytorch-cuda | pad_default_f64_n1048576 untimed 307.9 ms is 3911% of the 7.9 ms timed region (budget 20%) |
| slice_default_f64_n1048576 | pytorch-cuda | slice_default_f64_n1048576 untimed 74.7 ms is 657% of the 11.4 ms timed region (budget 20%) |
| reverse_default_f64_n1048576 | pytorch-cuda | reverse_default_f64_n1048576 untimed 175.0 ms is 3402% of the 5.1 ms timed region (budget 20%) |
| concatenate_contiguous_axis_f64_n1048576 | pytorch-cuda | concatenate_contiguous_axis_f64_n1048576 untimed 418.0 ms is 7201% of the 5.8 ms timed region (budget 20%) |
| concatenate_strided_axis_f64_n1048576 | pytorch-cuda | concatenate_strided_axis_f64_n1048576 untimed 395.8 ms is 6695% of the 5.9 ms timed region (budget 20%) |
| extract_diag_default_f64_n1048576 | pytorch-cuda | extract_diag_default_f64_n1048576 untimed 20.5 ms is 57% of the 36.2 ms timed region (budget 20%) |
| embed_diag_default_f64_n1024 | pytorch-cuda | embed_diag_default_f64_n1024 untimed 162.9 ms is 2207% of the 7.4 ms timed region (budget 20%) |
| tril_default_f64_n1048576 | pytorch-cuda | tril_default_f64_n1048576 untimed 187.6 ms is 3601% of the 5.2 ms timed region (budget 20%) |
| triu_default_f64_n1048576 | pytorch-cuda | triu_default_f64_n1048576 untimed 167.3 ms is 3168% of the 5.3 ms timed region (budget 20%) |
| take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 | pytorch-cuda | take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 untimed 116.1 ms is 605% of the 19.2 ms timed region (budget 20%) |
| take_along_axis_broadcast_indices_strided_axis_f64_n1048576 | pytorch-cuda | take_along_axis_broadcast_indices_strided_axis_f64_n1048576 untimed 69.5 ms is 364% of the 19.1 ms timed region (budget 20%) |
| scatter_default_f64_n1048576 | pytorch-cuda | scatter_default_f64_n1048576 untimed 125.2 ms is 1158% of the 10.8 ms timed region (budget 20%) |
| cast_default_f64_n1048576 | pytorch-cuda | cast_default_f64_n1048576 untimed 94.6 ms is 1090% of the 8.7 ms timed region (budget 20%) |
| broadcast_in_dim_f64_n1048576 | pytorch-cuda | broadcast_in_dim_f64_n1048576 untimed 158.8 ms is 3251% of the 4.9 ms timed region (budget 20%) |
| gather_contiguous_axis_f64_n1048576 | pytorch-cuda | gather_contiguous_axis_f64_n1048576 untimed 71.5 ms is 586% of the 12.2 ms timed region (budget 20%) |
| gather_strided_axis_f64_n1048576 | pytorch-cuda | gather_strided_axis_f64_n1048576 untimed 70.0 ms is 575% of the 12.2 ms timed region (budget 20%) |
| reshape_copy_f64_n1048576 | pytorch-cuda | reshape_copy_f64_n1048576 untimed 159.5 ms is 3057% of the 5.2 ms timed region (budget 20%) |
| stack_contiguous_axis_f64_n1048576 | pytorch-cuda | stack_contiguous_axis_f64_n1048576 untimed 496.9 ms is 8505% of the 5.8 ms timed region (budget 20%) |
| stack_strided_axis_f64_n1048576 | pytorch-cuda | stack_strided_axis_f64_n1048576 untimed 515.3 ms is 4793% of the 10.8 ms timed region (budget 20%) |
| pad_default_f64_n1048576 | jax-cuda | pad_default_f64_n1048576 untimed 486.0 ms is 1489% of the 32.6 ms timed region (budget 20%) |
| slice_default_f64_n1048576 | jax-cuda | slice_default_f64_n1048576 untimed 150.3 ms is 367% of the 40.9 ms timed region (budget 20%) |
| reverse_default_f64_n1048576 | jax-cuda | reverse_default_f64_n1048576 untimed 293.8 ms is 776% of the 37.9 ms timed region (budget 20%) |
| concatenate_contiguous_axis_f64_n1048576 | jax-cuda | concatenate_contiguous_axis_f64_n1048576 untimed 579.8 ms is 1825% of the 31.8 ms timed region (budget 20%) |
| concatenate_strided_axis_f64_n1048576 | jax-cuda | concatenate_strided_axis_f64_n1048576 untimed 587.2 ms is 1863% of the 31.5 ms timed region (budget 20%) |
| extract_diag_default_f64_n1048576 | jax-cuda | extract_diag_default_f64_n1048576 untimed 103.6 ms is 232% of the 44.7 ms timed region (budget 20%) |
| embed_diag_default_f64_n1024 | jax-cuda | embed_diag_default_f64_n1024 untimed 297.8 ms is 894% of the 33.3 ms timed region (budget 20%) |
| tril_default_f64_n1048576 | jax-cuda | tril_default_f64_n1048576 untimed 297.3 ms is 1010% of the 29.4 ms timed region (budget 20%) |
| triu_default_f64_n1048576 | jax-cuda | triu_default_f64_n1048576 untimed 286.0 ms is 865% of the 33.1 ms timed region (budget 20%) |
| take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 | jax-cuda | take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 untimed 203.7 ms is 630% of the 32.4 ms timed region (budget 20%) |
| take_along_axis_broadcast_indices_strided_axis_f64_n1048576 | jax-cuda | take_along_axis_broadcast_indices_strided_axis_f64_n1048576 untimed 186.0 ms is 591% of the 31.5 ms timed region (budget 20%) |
| scatter_default_f64_n1048576 | jax-cuda | scatter_default_f64_n1048576 untimed 234.2 ms is 723% of the 32.4 ms timed region (budget 20%) |
| cast_default_f64_n1048576 | jax-cuda | cast_default_f64_n1048576 untimed 183.3 ms is 423% of the 43.3 ms timed region (budget 20%) |
| broadcast_in_dim_f64_n1048576 | jax-cuda | broadcast_in_dim_f64_n1048576 untimed 244.0 ms is 733% of the 33.3 ms timed region (budget 20%) |
| dynamic_slice_in_bounds_f64_n1048576 | jax-cuda | dynamic_slice_in_bounds_f64_n1048576 untimed 180.2 ms is 648% of the 27.8 ms timed region (budget 20%) |
| gather_contiguous_axis_f64_n1048576 | jax-cuda | gather_contiguous_axis_f64_n1048576 untimed 163.8 ms is 366% of the 44.7 ms timed region (budget 20%) |
| gather_strided_axis_f64_n1048576 | jax-cuda | gather_strided_axis_f64_n1048576 untimed 153.1 ms is 384% of the 39.9 ms timed region (budget 20%) |
| stack_contiguous_axis_f64_n1048576 | jax-cuda | stack_contiguous_axis_f64_n1048576 untimed 546.9 ms is 2447% of the 22.3 ms timed region (budget 20%) |
| stack_strided_axis_f64_n1048576 | jax-cuda | stack_strided_axis_f64_n1048576 untimed 588.6 ms is 2335% of the 25.2 ms timed region (budget 20%) |
