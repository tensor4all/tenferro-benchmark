# gpu/structural: CUDA public API benchmark

Measured cells: **76**. Unsupported cells: **4**, including **0** numerically verified but timing-excluded cells. Historical cells: **16** (status `superseded`, excluded from the current counts above and listed under Superseded rows). Unsupported and historical cells do not count as measured coverage.

Logical traffic: this run measured a plain device copy of 67108864 bytes at **1432.9 GB/s** on this device. Every record carries the logical bytes the case must move per operation and the ratio of the case's implied rate to that copy rate, in the sampling table below. Logical bytes are the declared array sizes, not device DRAM traffic: a case whose operands stay in cache moves less DRAM than its arrays suggest, so a ratio above 1 is recorded, not rejected.

Raw run: `data/results/nvidia-gpu/gpu/structural/20261227_081951/`.

Isolated public APIs and explicit unsupported timing contracts. Issue 155.

This run compiled **2 NVRTC modules** in 1 of its arms, because the CUDA artifact cache started cold. The untimed wall of the cases that compiled is **10.1 s** of its 26.3 s of recorded case wall clock, and that wall also holds their fixture read, transfers and verification, so it is not a compile time.

Values are median (IQR) **µs per operation**. Samples time batches of declared operations plus device synchronization; retained output memory is limited to 256 MiB. Batch counts and raw durations are preserved in JSONL.

Cases marked † (**10** of 20) were sampled with a different number of operations per sample on different arms (see Ops/sample in the sampling table). Each value is still per operation, but the arms amortise launch and synchronization over different batch sizes, so a ratio between their columns is approximate and is not presented as a like-for-like comparison.

Setup, input transfers, library/plan initialization, JIT compilation, validation downloads and output destruction are outside timing. Intrinsic output allocation is inside timing; output-reuse rows instead use preallocated destinations across samples. Accumulating destinations are restored from prepared GPU seeds and synchronized before every batch clock, including initialization and calibration. Direct and eager each use one entered session across samples; direct FFT uses cached `FftExecutor`. JAX eager and compiled JIT are separate arms.

All measured output elements are checked against independently generated NumPy/SciPy reference results before and after sampling. Unsupported rows include unavailable APIs and APIs whose internal setup cannot be excluded; these are not performance measurements. Short batches limited by output memory remain identifiable in the sampling table.

Reshape-copy cases add a leading singleton dimension and materialize the full output. Direct Tensor.reshape and EagerSession.reshape copy device data; PyTorch calls public view_copy. Direct/PyTorch initial/final allocation-pointer checks are untimed and reject input aliasing. Eager reshape copies its input before returning a descriptor view; original CUDA placement/shape/dtype are checked and a public inspection copy is made outside timing. JAX reshape has no established matching owned-output guarantee and remains unsupported; reshape-plus-copy composition is not substituted.

Stack selects actual public Tensor.stack/EagerSession.stack with two distinct inputs and axis 0 or 2. Their intrinsic intermediate allocations are part of this public stack operation. PyTorch/JAX use native stack; final outputs are fully verified. Direct Rust initial/final pointer checks reject aliasing either input outside timing; eager original descriptors are checked before any untimed inspection copy.

Axis-specific cases declare a `layout_class` (`contiguous_axis` or `strided_axis`) in both the case id and the Layout class column (`tenferro-benchmark#626`). Backends are paired by physical memory access pattern in their native layout (column-major `tenferro-*` vs row-major `pytorch-*`/`jax-*`), and both classes are reported as separate rows.

| Case | Layout class | tenferro-cuda-direct | tenferro-cuda-direct launches/op | pytorch-cuda | jax-cuda |
| --- | --- | ---: | ---: | ---: | ---: |
| pad_default_f64_n1048576 † | — | 34.379 (0.108) | 1 | 20.766 (4.001) | 92.802 (2.185) |
| slice_default_f64_n1048576 † | — | 15.203 (0.081) | 1 | 12.503 (1.067) | 90.090 (1.993) |
| reverse_default_f64_n1048576 | — | 10.845 (0.045) | 1 | 10.776 (0.186) | 70.681 (1.681) |
| concatenate_default_f64_n1048576 | — | 36.772 (0.116) (superseded) | — | 24.374 (0.203) (superseded) | 57.874 (2.272) (superseded) |
| concatenate_contiguous_axis_f64_n1048576 | contiguous_axis | 36.309 (0.133) | 2 | 24.364 (0.390) | 116.352 (1.376) |
| concatenate_strided_axis_f64_n1048576 | strided_axis | 39.841 (0.293) | 2 | 25.055 (0.512) | 134.100 (4.133) |
| extract_diag_default_f64_n1048576 † | — | 8.455 (0.278) | 1 | 8.542 (0.949) | 82.152 (10.909) |
| embed_diag_default_f64_n1024 | — | 11.826 (0.860) | 1 | 13.773 (0.627) | 72.650 (2.862) |
| tril_default_f64_n1048576 | — | 15.676 (0.054) | 1 | 11.156 (0.202) | 63.905 (1.373) |
| triu_default_f64_n1048576 | — | 15.852 (0.096) | 1 | 11.305 (0.296) | 61.970 (0.705) |
| take_along_axis_broadcast_indices_f64_n1048576 | — | 36.004 (0.052) (superseded) | — | 15.641 (0.032) (superseded) | 28.708 (0.951) (superseded) |
| take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 † | contiguous_axis | 18.911 (1.629) | 2 | 20.449 (3.470) | 66.773 (1.165) |
| take_along_axis_broadcast_indices_strided_axis_f64_n1048576 † | strided_axis | 18.871 (1.289) | 2 | 19.830 (2.511) | 65.890 (1.373) |
| scatter_default_f64_n1048576 † | — | 31.774 (0.107) | 2 | 23.127 (0.601) | 127.080 (1.722) |
| cast_default_f64_n1048576 † | — | 12.496 (0.057) | 1 | 9.370 (0.467) | 101.465 (1.467) |
| broadcast_in_dim_f64_n1048576 | — | 54.460 (0.061) | 1 | 9.307 (2.751) | 90.979 (2.068) |
| dynamic_slice_in_bounds_f64_n1048576 † | — | 11.554 (0.042) | 1 | unsupported | 107.462 (2.330) |
| gather_axis0_f64_n1048576 | — | 29.818 (0.019) (superseded) | — | 6.759 (0.126) (superseded) | 45.126 (1.238) (superseded) |
| gather_contiguous_axis_f64_n1048576 † | contiguous_axis | 7.319 (0.025) | 1 | 12.133 (2.420) | 97.411 (1.498) |
| gather_strided_axis_f64_n1048576 † | strided_axis | 9.088 (0.036) | 1 | 13.510 (1.477) | 98.032 (1.535) |
| reshape_copy_f64_n1048576 | — | 14.633 (0.028) | 1 | 11.546 (3.885) | unsupported |
| stack_axis0_f64_n1048576 | — | 75.019 (0.185) (superseded) | — | 24.025 (0.237) (superseded) | 59.461 (1.637) (superseded) |
| stack_contiguous_axis_f64_n1048576 | contiguous_axis | 70.781 (0.232) | 4 | 24.737 (0.402) | 114.451 (2.321) |
| stack_strided_axis_f64_n1048576 | strided_axis | 72.735 (0.212) | 4 | 45.368 (0.355) | 115.009 (1.674) |

## API-inclusive eager results

These values include eager dispatch through the `EagerTensor` API and any AD bookkeeping or output wrapping performed by the call.

| Case | Layout class | tenferro-cuda-eager | tenferro-cuda-eager launches/op |
| --- | --- | ---: | ---: |
| pad_default_f64_n1048576 † | — | 38.343 (1.888) | 1 |
| slice_default_f64_n1048576 † | — | unsupported | — |
| reverse_default_f64_n1048576 | — | 11.586 (0.521) | 1 |
| concatenate_default_f64_n1048576 | — | 36.951 (0.156) (superseded) | — |
| concatenate_contiguous_axis_f64_n1048576 | contiguous_axis | 36.919 (0.406) | 2 |
| concatenate_strided_axis_f64_n1048576 | strided_axis | 40.618 (0.293) | 2 |
| extract_diag_default_f64_n1048576 † | — | 10.777 (1.384) | 1 |
| embed_diag_default_f64_n1024 | — | 11.737 (0.972) | 1 |
| tril_default_f64_n1048576 | — | 15.889 (0.181) | 1 |
| triu_default_f64_n1048576 | — | 16.085 (1.288) | 1 |
| take_along_axis_broadcast_indices_f64_n1048576 | — | 34.829 (0.078) (superseded) | — |
| take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 † | contiguous_axis | 11.128 (0.457) | 1 |
| take_along_axis_broadcast_indices_strided_axis_f64_n1048576 † | strided_axis | 11.570 (1.086) | 1 |
| scatter_default_f64_n1048576 † | — | 32.195 (0.128) | 2 |
| cast_default_f64_n1048576 † | — | 21.235 (0.180) | 2 |
| broadcast_in_dim_f64_n1048576 | — | unsupported | — |
| dynamic_slice_in_bounds_f64_n1048576 † | — | 11.912 (0.617) | 1 |
| gather_axis0_f64_n1048576 | — | 29.888 (0.021) (superseded) | — |
| gather_contiguous_axis_f64_n1048576 † | contiguous_axis | 10.619 (2.590) | 1 |
| gather_strided_axis_f64_n1048576 † | strided_axis | 11.325 (2.235) | 1 |
| reshape_copy_f64_n1048576 | — | 0.996 (0.298) | 0 |
| stack_axis0_f64_n1048576 | — | 68.763 (0.382) (superseded) | — |
| stack_contiguous_axis_f64_n1048576 | contiguous_axis | 37.332 (0.435) | 2 |
| stack_strided_axis_f64_n1048576 | strided_axis | 40.150 (0.475) | 2 |

## Sampling

| Case | Backend | Ops/sample | Samples | Median batch ms | Bytes/op | Copy ratio | Verification error/tolerance |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| broadcast_in_dim_f64_n1048576 | jax-cuda | 32 | 15 | 2.911 | 8396800 | 0.064 | 0 |
| broadcast_in_dim_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.298 | 8396800 | 0.630 | 0 |
| broadcast_in_dim_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 1.743 | 8396800 | 0.108 | 0 |
| broadcast_in_dim_f64_n1048576 | tenferro-cuda-eager | — | — | — | 8396800 | unavailable | Eager broadcast returns a lazy broadcast view, not the materialized full output required by this case. |
| cast_default_f64_n1048576 | jax-cuda | 32 | 15 | 3.247 | 12582912 | 0.087 | 0 |
| cast_default_f64_n1048576 | pytorch-cuda | 64 | 15 | 0.600 | 12582912 | 0.937 | 0 |
| cast_default_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 0.800 | 12582912 | 0.703 | 0 |
| cast_default_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 1.359 | 12582912 | 0.414 | 0 |
| concatenate_contiguous_axis_f64_n1048576 | jax-cuda | 16 | 15 | 1.862 | 33554432 | 0.201 | 0 |
| concatenate_contiguous_axis_f64_n1048576 | pytorch-cuda | 16 | 15 | 0.390 | 33554432 | 0.961 | 0 |
| concatenate_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.581 | 33554432 | 0.645 | 0 |
| concatenate_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.591 | 33554432 | 0.634 | 0 |
| concatenate_strided_axis_f64_n1048576 | jax-cuda | 16 | 15 | 2.146 | 33554432 | 0.175 | 0 |
| concatenate_strided_axis_f64_n1048576 | pytorch-cuda | 16 | 15 | 0.401 | 33554432 | 0.935 | 0 |
| concatenate_strided_axis_f64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.637 | 33554432 | 0.588 | 0 |
| concatenate_strided_axis_f64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.650 | 33554432 | 0.577 | 0 |
| dynamic_slice_in_bounds_f64_n1048576 | jax-cuda | 32 | 15 | 3.439 | 10485776 | 0.068 | 0 |
| dynamic_slice_in_bounds_f64_n1048576 | pytorch-cuda | — | — | — | 10485776 | unavailable | No matched single materializing multidimensional slice API with CUDA-resident start indices and clamping; index construction/composed slicing is not substituted. |
| dynamic_slice_in_bounds_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 1.479 | 10485776 | 0.633 | 0 |
| dynamic_slice_in_bounds_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 1.525 | 10485776 | 0.614 | 0 |
| embed_diag_default_f64_n1024 | jax-cuda | 32 | 15 | 2.325 | 8396800 | 0.081 | 0 |
| embed_diag_default_f64_n1024 | pytorch-cuda | 32 | 15 | 0.441 | 8396800 | 0.425 | 0 |
| embed_diag_default_f64_n1024 | tenferro-cuda-direct | 32 | 15 | 0.378 | 8396800 | 0.495 | 0 |
| embed_diag_default_f64_n1024 | tenferro-cuda-eager | 32 | 15 | 0.376 | 8396800 | 0.499 | 0 |
| extract_diag_default_f64_n1048576 | jax-cuda | 32 | 15 | 2.629 | 8396800 | 0.071 | 0 |
| extract_diag_default_f64_n1048576 | pytorch-cuda | 256 | 15 | 2.187 | 8396800 | 0.686 | 0 |
| extract_diag_default_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 2.164 | 8396800 | 0.693 | 0 |
| extract_diag_default_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 2.759 | 8396800 | 0.544 | 0 |
| gather_contiguous_axis_f64_n1048576 | jax-cuda | 32 | 15 | 3.117 | 12587008 | 0.090 | 0 |
| gather_contiguous_axis_f64_n1048576 | pytorch-cuda | 64 | 15 | 0.777 | 12587008 | 0.724 | 0 |
| gather_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 0.468 | 12587008 | 1.200 | 0 |
| gather_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 0.680 | 12587008 | 0.827 | 0 |
| gather_strided_axis_f64_n1048576 | jax-cuda | 32 | 15 | 3.137 | 12587008 | 0.090 | 0 |
| gather_strided_axis_f64_n1048576 | pytorch-cuda | 64 | 15 | 0.865 | 12587008 | 0.650 | 0 |
| gather_strided_axis_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 0.582 | 12587008 | 0.967 | 0 |
| gather_strided_axis_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 0.725 | 12587008 | 0.776 | 0 |
| pad_default_f64_n1048576 | jax-cuda | 31 | 15 | 2.877 | 16908288 | 0.127 | 0 |
| pad_default_f64_n1048576 | pytorch-cuda | 31 | 15 | 0.644 | 16908288 | 0.568 | 0 |
| pad_default_f64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.550 | 16908288 | 0.343 | 0 |
| pad_default_f64_n1048576 | tenferro-cuda-eager | 4 | 15 | 0.153 | 16908288 | 0.308 | 0 |
| reshape_copy_f64_n1048576 | jax-cuda | — | — | — | 16777216 | unavailable | No established single-call JAX reshape API that guarantees owned output materialization; native reshape may alias input. Reshape plus copy is a different composed contract. |
| reshape_copy_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.369 | 16777216 | 1.014 | 0 |
| reshape_copy_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.468 | 16777216 | 0.800 | 0 |
| reshape_copy_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.032 | 16777216 | 11.760 | 0 |
| reverse_default_f64_n1048576 | jax-cuda | 32 | 15 | 2.262 | 16777216 | 0.166 | 0 |
| reverse_default_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.345 | 16777216 | 1.086 | 0 |
| reverse_default_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.347 | 16777216 | 1.080 | 0 |
| reverse_default_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.371 | 16777216 | 1.011 | 0 |
| scatter_default_f64_n1048576 | jax-cuda | 16 | 15 | 2.033 | 25165824 | 0.138 | 0 |
| scatter_default_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.740 | 25165824 | 0.759 | 0 |
| scatter_default_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 1.017 | 25165824 | 0.553 | 0 |
| scatter_default_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 1.030 | 25165824 | 0.546 | 0 |
| slice_default_f64_n1048576 | jax-cuda | 32 | 15 | 2.883 | 12582912 | 0.097 | 0 |
| slice_default_f64_n1048576 | pytorch-cuda | 64 | 15 | 0.800 | 12582912 | 0.702 | 0 |
| slice_default_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 0.973 | 12582912 | 0.578 | 0 |
| slice_default_f64_n1048576 | tenferro-cuda-eager | — | — | — | 12582912 | unavailable | EagerSession::slice returns a lazy metadata view; it is not equivalent to the materializing direct slice / torch.slice_copy / JAX slice contract. No copy is added inside its timer. |
| stack_contiguous_axis_f64_n1048576 | jax-cuda | 16 | 15 | 1.831 | 33554432 | 0.205 | 0 |
| stack_contiguous_axis_f64_n1048576 | pytorch-cuda | 16 | 15 | 0.396 | 33554432 | 0.947 | 0 |
| stack_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 16 | 15 | 1.132 | 33554432 | 0.331 | 0 |
| stack_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.597 | 33554432 | 0.627 | 0 |
| stack_strided_axis_f64_n1048576 | jax-cuda | 16 | 15 | 1.840 | 33554432 | 0.204 | 0 |
| stack_strided_axis_f64_n1048576 | pytorch-cuda | 16 | 15 | 0.726 | 33554432 | 0.516 | 0 |
| stack_strided_axis_f64_n1048576 | tenferro-cuda-direct | 16 | 15 | 1.164 | 33554432 | 0.322 | 0 |
| stack_strided_axis_f64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.642 | 33554432 | 0.583 | 0 |
| take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.137 | 12587008 | 0.132 | 0 |
| take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 | pytorch-cuda | 64 | 15 | 1.309 | 12587008 | 0.430 | 0 |
| take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 1.210 | 12587008 | 0.464 | 0 |
| take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 0.712 | 12587008 | 0.789 | 0 |
| take_along_axis_broadcast_indices_strided_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.108 | 12587008 | 0.133 | 0 |
| take_along_axis_broadcast_indices_strided_axis_f64_n1048576 | pytorch-cuda | 64 | 15 | 1.269 | 12587008 | 0.443 | 0 |
| take_along_axis_broadcast_indices_strided_axis_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 1.208 | 12587008 | 0.465 | 0 |
| take_along_axis_broadcast_indices_strided_axis_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 0.740 | 12587008 | 0.759 | 0 |
| tril_default_f64_n1048576 | jax-cuda | 32 | 15 | 2.045 | 16777216 | 0.183 | 0 |
| tril_default_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.357 | 16777216 | 1.050 | 0 |
| tril_default_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.502 | 16777216 | 0.747 | 0 |
| tril_default_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.508 | 16777216 | 0.737 | 0 |
| triu_default_f64_n1048576 | jax-cuda | 32 | 15 | 1.983 | 16777216 | 0.189 | 0 |
| triu_default_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.362 | 16777216 | 1.036 | 0 |
| triu_default_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.507 | 16777216 | 0.739 | 0 |
| triu_default_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.515 | 16777216 | 0.728 | 0 |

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
suite_file: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/data/results/nvidia-gpu/gpu/routine_selection/20261227_081951/gpu_structural.yaml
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
  - 0.094239
  - 0.091984
  - 0.093227
  - 0.093598
  - 0.090692
  - 0.094299
  - 0.093877
  - 0.11649
  - 0.10545
  - 0.093667
  - 0.091863
  - 0.092815
  - 0.093257
  - 0.09515
  - 0.103376
  median_ms: 0.093667
  bytes_per_second: 1432924381052.025
  torch_version: 2.11.0+cu128
  cuda_version: '12.8'
  timestamp: '2026-12-27T08:34:29.183840+00:00'
gpu_assignment:
  role: benchmark
  physical_device_index: 0
  device_uuid: GPU-bbed17d7-479d-57b4-9e4e-37d48d6cfcc5
  cuda_visible_devices: GPU-bbed17d7-479d-57b4-9e4e-37d48d6cfcc5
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
    data/results/nvidia-gpu/gpu/structural/20261227_081951/fixtures/manifest.json: 193d8e2d8cfd9c15363b4d34ef8fe7e318b656872e99084ec9484563227cae51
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
        finished_at: '2026-12-27T08:35:04Z'
      pytorch-cuda:
        arm: pytorch-cuda
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-27T08:34:57Z'
      tenferro-cuda-direct:
        arm: tenferro-cuda-direct
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-27T08:34:44Z'
      tenferro-cuda-eager:
        arm: tenferro-cuda-eager
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-27T08:34:47Z'
  compile:
    case_wall_seconds: 26.307
    compiling_processes: 1
    modules_compiled: 2
    compile_time_ms: null
    compile_time_scope: 'not measured: no compile interval was recorded; `compile_modules`
      counts the NVRTC modules and the untimed wall is the case wall'
    untimed_wall_seconds: 10.057
```

## Untimed work over the recorded budget

Each row records the wall clock it spent outside its timed region. These cases spent more than the recorded budget ratio (0.2) there. The threshold has no measured basis, so this is a recorded warning: it does not change a cell, its acceptance or the exit status of the run.

| Case | Backend | Warning |
| --- | --- | --- |
| pad_default_f64_n1048576 | tenferro-cuda-direct | pad_default_f64_n1048576 untimed 177.7 ms is 2155% of the 8.2 ms timed region (budget 20%) |
| slice_default_f64_n1048576 | tenferro-cuda-direct | slice_default_f64_n1048576 untimed 36.7 ms is 251% of the 14.6 ms timed region (budget 20%) |
| reverse_default_f64_n1048576 | tenferro-cuda-direct | reverse_default_f64_n1048576 untimed 87.7 ms is 1684% of the 5.2 ms timed region (budget 20%) |
| concatenate_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | concatenate_contiguous_axis_f64_n1048576 untimed 263.1 ms is 3019% of the 8.7 ms timed region (budget 20%) |
| concatenate_strided_axis_f64_n1048576 | tenferro-cuda-direct | concatenate_strided_axis_f64_n1048576 untimed 295.9 ms is 2221% of the 13.3 ms timed region (budget 20%) |
| extract_diag_default_f64_n1048576 | tenferro-cuda-direct | extract_diag_default_f64_n1048576 untimed 22.6 ms is 70% of the 32.6 ms timed region (budget 20%) |
| embed_diag_default_f64_n1024 | tenferro-cuda-direct | embed_diag_default_f64_n1024 untimed 81.0 ms is 1396% of the 5.8 ms timed region (budget 20%) |
| tril_default_f64_n1048576 | tenferro-cuda-direct | tril_default_f64_n1048576 untimed 82.4 ms is 1094% of the 7.5 ms timed region (budget 20%) |
| triu_default_f64_n1048576 | tenferro-cuda-direct | triu_default_f64_n1048576 untimed 81.2 ms is 1066% of the 7.6 ms timed region (budget 20%) |
| take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 untimed 715.9 ms is 3885% of the 18.4 ms timed region (budget 20%) |
| take_along_axis_broadcast_indices_strided_axis_f64_n1048576 | tenferro-cuda-direct | take_along_axis_broadcast_indices_strided_axis_f64_n1048576 untimed 38.2 ms is 213% of the 17.9 ms timed region (budget 20%) |
| scatter_default_f64_n1048576 | tenferro-cuda-direct | scatter_default_f64_n1048576 untimed 9340.7 ms is 61237% of the 15.3 ms timed region (budget 20%) |
| cast_default_f64_n1048576 | tenferro-cuda-direct | cast_default_f64_n1048576 untimed 34.7 ms is 289% of the 12.0 ms timed region (budget 20%) |
| broadcast_in_dim_f64_n1048576 | tenferro-cuda-direct | broadcast_in_dim_f64_n1048576 untimed 33.5 ms is 128% of the 26.2 ms timed region (budget 20%) |
| dynamic_slice_in_bounds_f64_n1048576 | tenferro-cuda-direct | dynamic_slice_in_bounds_f64_n1048576 untimed 16.7 ms is 75% of the 22.2 ms timed region (budget 20%) |
| gather_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | gather_contiguous_axis_f64_n1048576 untimed 36.5 ms is 518% of the 7.0 ms timed region (budget 20%) |
| gather_strided_axis_f64_n1048576 | tenferro-cuda-direct | gather_strided_axis_f64_n1048576 untimed 35.2 ms is 403% of the 8.7 ms timed region (budget 20%) |
| reshape_copy_f64_n1048576 | tenferro-cuda-direct | reshape_copy_f64_n1048576 untimed 34.0 ms is 484% of the 7.0 ms timed region (budget 20%) |
| stack_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | stack_contiguous_axis_f64_n1048576 untimed 230.2 ms is 1356% of the 17.0 ms timed region (budget 20%) |
| stack_strided_axis_f64_n1048576 | tenferro-cuda-direct | stack_strided_axis_f64_n1048576 untimed 277.0 ms is 1586% of the 17.5 ms timed region (budget 20%) |
| pad_default_f64_n1048576 | tenferro-cuda-eager | pad_default_f64_n1048576 untimed 201.5 ms is 8847% of the 2.3 ms timed region (budget 20%) |
| reverse_default_f64_n1048576 | tenferro-cuda-eager | reverse_default_f64_n1048576 untimed 115.2 ms is 2083% of the 5.5 ms timed region (budget 20%) |
| concatenate_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | concatenate_contiguous_axis_f64_n1048576 untimed 307.4 ms is 3466% of the 8.9 ms timed region (budget 20%) |
| concatenate_strided_axis_f64_n1048576 | tenferro-cuda-eager | concatenate_strided_axis_f64_n1048576 untimed 306.4 ms is 3130% of the 9.8 ms timed region (budget 20%) |
| extract_diag_default_f64_n1048576 | tenferro-cuda-eager | extract_diag_default_f64_n1048576 untimed 14.3 ms is 34% of the 41.8 ms timed region (budget 20%) |
| embed_diag_default_f64_n1024 | tenferro-cuda-eager | embed_diag_default_f64_n1024 untimed 90.4 ms is 1562% of the 5.8 ms timed region (budget 20%) |
| tril_default_f64_n1048576 | tenferro-cuda-eager | tril_default_f64_n1048576 untimed 99.9 ms is 1302% of the 7.7 ms timed region (budget 20%) |
| triu_default_f64_n1048576 | tenferro-cuda-eager | triu_default_f64_n1048576 untimed 114.5 ms is 1440% of the 7.9 ms timed region (budget 20%) |
| take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 untimed 61.5 ms is 570% of the 10.8 ms timed region (budget 20%) |
| take_along_axis_broadcast_indices_strided_axis_f64_n1048576 | tenferro-cuda-eager | take_along_axis_broadcast_indices_strided_axis_f64_n1048576 untimed 69.5 ms is 587% of the 11.8 ms timed region (budget 20%) |
| scatter_default_f64_n1048576 | tenferro-cuda-eager | scatter_default_f64_n1048576 untimed 127.9 ms is 826% of the 15.5 ms timed region (budget 20%) |
| cast_default_f64_n1048576 | tenferro-cuda-eager | cast_default_f64_n1048576 untimed 77.5 ms is 377% of the 20.6 ms timed region (budget 20%) |
| dynamic_slice_in_bounds_f64_n1048576 | tenferro-cuda-eager | dynamic_slice_in_bounds_f64_n1048576 untimed 20.1 ms is 85% of the 23.5 ms timed region (budget 20%) |
| gather_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | gather_contiguous_axis_f64_n1048576 untimed 53.5 ms is 522% of the 10.3 ms timed region (budget 20%) |
| gather_strided_axis_f64_n1048576 | tenferro-cuda-eager | gather_strided_axis_f64_n1048576 untimed 65.4 ms is 604% of the 10.8 ms timed region (budget 20%) |
| reshape_copy_f64_n1048576 | tenferro-cuda-eager | reshape_copy_f64_n1048576 untimed 113.9 ms is 20518% of the 0.6 ms timed region (budget 20%) |
| stack_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | stack_contiguous_axis_f64_n1048576 untimed 317.3 ms is 3520% of the 9.0 ms timed region (budget 20%) |
| stack_strided_axis_f64_n1048576 | tenferro-cuda-eager | stack_strided_axis_f64_n1048576 untimed 328.5 ms is 3398% of the 9.7 ms timed region (budget 20%) |
| pad_default_f64_n1048576 | pytorch-cuda | pad_default_f64_n1048576 untimed 619.5 ms is 6417% of the 9.7 ms timed region (budget 20%) |
| slice_default_f64_n1048576 | pytorch-cuda | slice_default_f64_n1048576 untimed 107.0 ms is 871% of the 12.3 ms timed region (budget 20%) |
| reverse_default_f64_n1048576 | pytorch-cuda | reverse_default_f64_n1048576 untimed 408.5 ms is 7810% of the 5.2 ms timed region (budget 20%) |
| concatenate_contiguous_axis_f64_n1048576 | pytorch-cuda | concatenate_contiguous_axis_f64_n1048576 untimed 1275.5 ms is 21783% of the 5.9 ms timed region (budget 20%) |
| concatenate_strided_axis_f64_n1048576 | pytorch-cuda | concatenate_strided_axis_f64_n1048576 untimed 962.8 ms is 16012% of the 6.0 ms timed region (budget 20%) |
| extract_diag_default_f64_n1048576 | pytorch-cuda | extract_diag_default_f64_n1048576 untimed 23.8 ms is 70% of the 34.0 ms timed region (budget 20%) |
| embed_diag_default_f64_n1024 | pytorch-cuda | embed_diag_default_f64_n1024 untimed 356.3 ms is 5357% of the 6.7 ms timed region (budget 20%) |
| tril_default_f64_n1048576 | pytorch-cuda | tril_default_f64_n1048576 untimed 421.5 ms is 7848% of the 5.4 ms timed region (budget 20%) |
| triu_default_f64_n1048576 | pytorch-cuda | triu_default_f64_n1048576 untimed 235.7 ms is 4326% of the 5.4 ms timed region (budget 20%) |
| take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 | pytorch-cuda | take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 untimed 122.0 ms is 588% of the 20.7 ms timed region (budget 20%) |
| take_along_axis_broadcast_indices_strided_axis_f64_n1048576 | pytorch-cuda | take_along_axis_broadcast_indices_strided_axis_f64_n1048576 untimed 61.7 ms is 312% of the 19.8 ms timed region (budget 20%) |
| scatter_default_f64_n1048576 | pytorch-cuda | scatter_default_f64_n1048576 untimed 85.5 ms is 764% of the 11.2 ms timed region (budget 20%) |
| cast_default_f64_n1048576 | pytorch-cuda | cast_default_f64_n1048576 untimed 48.9 ms is 516% of the 9.5 ms timed region (budget 20%) |
| broadcast_in_dim_f64_n1048576 | pytorch-cuda | broadcast_in_dim_f64_n1048576 untimed 160.9 ms is 3281% of the 4.9 ms timed region (budget 20%) |
| gather_contiguous_axis_f64_n1048576 | pytorch-cuda | gather_contiguous_axis_f64_n1048576 untimed 65.8 ms is 549% of the 12.0 ms timed region (budget 20%) |
| gather_strided_axis_f64_n1048576 | pytorch-cuda | gather_strided_axis_f64_n1048576 untimed 67.3 ms is 532% of the 12.7 ms timed region (budget 20%) |
| reshape_copy_f64_n1048576 | pytorch-cuda | reshape_copy_f64_n1048576 untimed 151.2 ms is 2642% of the 5.7 ms timed region (budget 20%) |
| stack_contiguous_axis_f64_n1048576 | pytorch-cuda | stack_contiguous_axis_f64_n1048576 untimed 530.7 ms is 8913% of the 6.0 ms timed region (budget 20%) |
| stack_strided_axis_f64_n1048576 | pytorch-cuda | stack_strided_axis_f64_n1048576 untimed 312.4 ms is 2868% of the 10.9 ms timed region (budget 20%) |
| pad_default_f64_n1048576 | jax-cuda | pad_default_f64_n1048576 untimed 470.1 ms is 1082% of the 43.5 ms timed region (budget 20%) |
| slice_default_f64_n1048576 | jax-cuda | slice_default_f64_n1048576 untimed 121.8 ms is 279% of the 43.7 ms timed region (budget 20%) |
| reverse_default_f64_n1048576 | jax-cuda | reverse_default_f64_n1048576 untimed 206.5 ms is 598% of the 34.5 ms timed region (budget 20%) |
| concatenate_contiguous_axis_f64_n1048576 | jax-cuda | concatenate_contiguous_axis_f64_n1048576 untimed 599.8 ms is 2139% of the 28.0 ms timed region (budget 20%) |
| concatenate_strided_axis_f64_n1048576 | jax-cuda | concatenate_strided_axis_f64_n1048576 untimed 420.3 ms is 1302% of the 32.3 ms timed region (budget 20%) |
| extract_diag_default_f64_n1048576 | jax-cuda | extract_diag_default_f64_n1048576 untimed 79.4 ms is 191% of the 41.5 ms timed region (budget 20%) |
| embed_diag_default_f64_n1024 | jax-cuda | embed_diag_default_f64_n1024 untimed 213.1 ms is 602% of the 35.4 ms timed region (budget 20%) |
| tril_default_f64_n1048576 | jax-cuda | tril_default_f64_n1048576 untimed 210.7 ms is 688% of the 30.6 ms timed region (budget 20%) |
| triu_default_f64_n1048576 | jax-cuda | triu_default_f64_n1048576 untimed 201.3 ms is 675% of the 29.8 ms timed region (budget 20%) |
| take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 | jax-cuda | take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 untimed 136.6 ms is 425% of the 32.1 ms timed region (budget 20%) |
| take_along_axis_broadcast_indices_strided_axis_f64_n1048576 | jax-cuda | take_along_axis_broadcast_indices_strided_axis_f64_n1048576 untimed 134.2 ms is 423% of the 31.7 ms timed region (budget 20%) |
| scatter_default_f64_n1048576 | jax-cuda | scatter_default_f64_n1048576 untimed 128.6 ms is 409% of the 31.5 ms timed region (budget 20%) |
| cast_default_f64_n1048576 | jax-cuda | cast_default_f64_n1048576 untimed 91.4 ms is 186% of the 49.1 ms timed region (budget 20%) |
| broadcast_in_dim_f64_n1048576 | jax-cuda | broadcast_in_dim_f64_n1048576 untimed 195.5 ms is 444% of the 44.0 ms timed region (budget 20%) |
| dynamic_slice_in_bounds_f64_n1048576 | jax-cuda | dynamic_slice_in_bounds_f64_n1048576 untimed 139.1 ms is 268% of the 51.9 ms timed region (budget 20%) |
| gather_contiguous_axis_f64_n1048576 | jax-cuda | gather_contiguous_axis_f64_n1048576 untimed 118.1 ms is 251% of the 47.0 ms timed region (budget 20%) |
| gather_strided_axis_f64_n1048576 | jax-cuda | gather_strided_axis_f64_n1048576 untimed 118.3 ms is 251% of the 47.1 ms timed region (budget 20%) |
| stack_contiguous_axis_f64_n1048576 | jax-cuda | stack_contiguous_axis_f64_n1048576 untimed 567.8 ms is 2054% of the 27.6 ms timed region (budget 20%) |
| stack_strided_axis_f64_n1048576 | jax-cuda | stack_strided_axis_f64_n1048576 untimed 333.2 ms is 1198% of the 27.8 ms timed region (budget 20%) |
