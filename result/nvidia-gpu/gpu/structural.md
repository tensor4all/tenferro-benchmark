# gpu/structural: CUDA public API benchmark

Measured cells: **76**. Unsupported cells: **4**, including **0** numerically verified but timing-excluded cells. Unsupported cells do not count as measured coverage.

Logical traffic: this run measured a plain device copy of 67108864 bytes at **1406.7 GB/s** on this device. Every record carries the logical bytes the case must move per operation and the ratio of the case's implied rate to that copy rate, in the sampling table below. Logical bytes are the declared array sizes, not device DRAM traffic: a case whose operands stay in cache moves less DRAM than its arrays suggest, so a ratio above 1 is recorded, not rejected.

Raw run: `data/results/nvidia-gpu/gpu/structural/20261217_134958/`.

Isolated public APIs and explicit unsupported timing contracts. Issue 155.

This run compiled **4 NVRTC modules** in 1 of its arms, because the CUDA artifact cache started cold. The untimed wall of the cases that compiled is **23.8 s** of its 34.9 s of recorded case wall clock, and that wall also holds their fixture read, transfers and verification, so it is not a compile time.

Values are median (IQR) **µs per operation**. Samples time batches of declared operations plus device synchronization; retained output memory is limited to 256 MiB. Batch counts and raw durations are preserved in JSONL.

Cases marked † (**5** of 20) were sampled with a different number of operations per sample on different arms (see Ops/sample in the sampling table). Each value is still per operation, but the arms amortise launch and synchronization over different batch sizes, so a ratio between their columns is approximate and is not presented as a like-for-like comparison.

Setup, input transfers, library/plan initialization, JIT compilation, validation downloads and output destruction are outside timing. Intrinsic output allocation is inside timing; output-reuse rows instead use preallocated destinations across samples. Accumulating destinations are restored from prepared GPU seeds and synchronized before every batch clock, including initialization and calibration. Direct and eager each use one entered session across samples; direct FFT uses cached `FftExecutor`. JAX eager and compiled JIT are separate arms.

All measured output elements are checked against independently generated NumPy/SciPy reference results before and after sampling. Unsupported rows include unavailable APIs and APIs whose internal setup cannot be excluded; these are not performance measurements. Short batches limited by output memory remain identifiable in the sampling table.

Reshape-copy cases add a leading singleton dimension and materialize the full output. Direct Tensor.reshape and EagerSession.reshape copy device data; PyTorch calls public view_copy. Direct/PyTorch initial/final allocation-pointer checks are untimed and reject input aliasing. Eager reshape copies its input before returning a descriptor view; original CUDA placement/shape/dtype are checked and a public inspection copy is made outside timing. JAX reshape has no established matching owned-output guarantee and remains unsupported; reshape-plus-copy composition is not substituted.

Stack selects actual public Tensor.stack/EagerSession.stack with two distinct inputs and axis 0 or 2. Their intrinsic intermediate allocations are part of this public stack operation. PyTorch/JAX use native stack; final outputs are fully verified. Direct Rust initial/final pointer checks reject aliasing either input outside timing; eager original descriptors are checked before any untimed inspection copy.

Axis-specific cases declare a `layout_class` (`contiguous_axis` or `strided_axis`) in both the case id and the Layout class column (`tenferro-benchmark#626`). Backends are paired by physical memory access pattern in their native layout (column-major `tenferro-*` vs row-major `pytorch-*`/`jax-*`), and both classes are reported as separate rows.

| Case | Layout class | tenferro-cuda-direct | tenferro-cuda-direct launches/op | pytorch-cuda | jax-cuda |
| --- | --- | ---: | ---: | ---: | ---: |
| pad_default_f64_n1048576 | — | 34.050 (0.080) | 1 | 15.225 (0.086) | 56.733 (5.645) |
| slice_default_f64_n1048576 | — | 15.187 (0.029) | 1 | 7.779 (0.127) | 56.973 (7.476) |
| reverse_default_f64_n1048576 | — | 10.895 (0.025) | 1 | 10.552 (0.065) | 41.888 (0.505) |
| concatenate_default_f64_n1048576 | — | 36.772 (0.116) (superseded) | — | 24.374 (0.203) (superseded) | 57.874 (2.272) (superseded) |
| concatenate_contiguous_axis_f64_n1048576 | contiguous_axis | 36.961 (0.309) | 2 | 25.402 (0.222) | 80.808 (0.832) |
| concatenate_strided_axis_f64_n1048576 | strided_axis | 39.716 (0.070) | 2 | 25.817 (0.272) | 80.543 (12.242) |
| extract_diag_default_f64_n1048576 † | — | 8.996 (0.005) | 1 | 5.924 (0.023) | 43.003 (5.890) |
| embed_diag_default_f64_n1024 | — | 11.442 (0.038) | 1 | 10.394 (0.059) | 41.007 (0.199) |
| tril_default_f64_n1048576 | — | 15.679 (0.058) | 1 | 10.779 (0.054) | 33.949 (0.631) |
| triu_default_f64_n1048576 | — | 15.664 (0.035) | 1 | 10.918 (0.037) | 34.367 (0.596) |
| take_along_axis_broadcast_indices_f64_n1048576 | — | 36.004 (0.052) (superseded) | — | 15.641 (0.032) (superseded) | 28.708 (0.951) (superseded) |
| take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 | contiguous_axis | 21.619 (0.040) | 2 | 15.633 (0.068) | 42.119 (6.704) |
| take_along_axis_broadcast_indices_strided_axis_f64_n1048576 | strided_axis | 21.517 (0.034) | 2 | 15.085 (0.039) | 37.147 (0.861) |
| scatter_default_f64_n1048576 | — | 31.891 (0.081) | 2 | 22.598 (0.122) | 85.582 (2.788) |
| cast_default_f64_n1048576 † | — | 12.659 (0.038) | 1 | 9.034 (0.027) | 66.608 (0.487) |
| broadcast_in_dim_f64_n1048576 | — | 54.533 (0.089) | 1 | 7.482 (0.029) | 66.279 (0.464) |
| dynamic_slice_in_bounds_f64_n1048576 † | — | 11.476 (0.017) | 1 | unsupported | 83.723 (0.455) |
| gather_axis0_f64_n1048576 | — | 29.818 (0.019) (superseded) | — | 6.759 (0.126) (superseded) | 45.126 (1.238) (superseded) |
| gather_contiguous_axis_f64_n1048576 † | contiguous_axis | 16.767 (0.038) | 1 | 8.245 (0.128) | 74.662 (2.818) |
| gather_strided_axis_f64_n1048576 † | strided_axis | 16.879 (0.033) | 1 | 8.210 (0.141) | 74.877 (0.410) |
| reshape_copy_f64_n1048576 | — | 14.773 (0.042) | 1 | 8.718 (0.054) | unsupported |
| stack_axis0_f64_n1048576 | — | 75.019 (0.185) (superseded) | — | 24.025 (0.237) (superseded) | 59.461 (1.637) (superseded) |
| stack_contiguous_axis_f64_n1048576 | contiguous_axis | 72.076 (0.288) | 4 | 25.375 (0.353) | 80.866 (4.195) |
| stack_strided_axis_f64_n1048576 | strided_axis | 73.765 (0.112) | 4 | 45.881 (0.246) | 86.691 (13.826) |

## API-inclusive eager results

These values include eager dispatch through the `EagerTensor` API and any AD bookkeeping or output wrapping performed by the call.

| Case | Layout class | tenferro-cuda-eager | tenferro-cuda-eager launches/op |
| --- | --- | ---: | ---: |
| pad_default_f64_n1048576 | — | 34.100 (0.066) | 1 |
| slice_default_f64_n1048576 | — | unsupported | — |
| reverse_default_f64_n1048576 | — | 10.934 (0.053) | 1 |
| concatenate_default_f64_n1048576 | — | 36.951 (0.156) (superseded) | — |
| concatenate_contiguous_axis_f64_n1048576 | contiguous_axis | 37.076 (0.223) | 2 |
| concatenate_strided_axis_f64_n1048576 | strided_axis | 39.877 (0.106) | 2 |
| extract_diag_default_f64_n1048576 † | — | 9.277 (0.021) | 1 |
| embed_diag_default_f64_n1024 | — | 11.446 (0.029) | 1 |
| tril_default_f64_n1048576 | — | 15.762 (0.059) | 1 |
| triu_default_f64_n1048576 | — | 15.746 (0.058) | 1 |
| take_along_axis_broadcast_indices_f64_n1048576 | — | 34.829 (0.078) (superseded) | — |
| take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 | contiguous_axis | 16.986 (0.042) | 1 |
| take_along_axis_broadcast_indices_strided_axis_f64_n1048576 | strided_axis | 16.900 (0.033) | 1 |
| scatter_default_f64_n1048576 | — | 31.992 (0.093) | 2 |
| cast_default_f64_n1048576 † | — | 21.317 (0.054) | 2 |
| broadcast_in_dim_f64_n1048576 | — | unsupported | — |
| dynamic_slice_in_bounds_f64_n1048576 † | — | 11.529 (0.012) | 1 |
| gather_axis0_f64_n1048576 | — | 29.888 (0.021) (superseded) | — |
| gather_contiguous_axis_f64_n1048576 † | contiguous_axis | 16.842 (0.028) | 1 |
| gather_strided_axis_f64_n1048576 † | strided_axis | 16.905 (0.014) | 1 |
| reshape_copy_f64_n1048576 | — | 0.766 (0.004) | 0 |
| stack_axis0_f64_n1048576 | — | 68.763 (0.382) (superseded) | — |
| stack_contiguous_axis_f64_n1048576 | contiguous_axis | 37.255 (0.210) | 2 |
| stack_strided_axis_f64_n1048576 | strided_axis | 40.139 (0.133) | 2 |

## Sampling

| Case | Backend | Ops/sample | Samples | Median batch ms | Bytes/op | Copy ratio | Verification error/tolerance |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| broadcast_in_dim_f64_n1048576 | jax-cuda | 32 | 15 | 2.121 | 8396800 | 0.090 | 0 |
| broadcast_in_dim_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.239 | 8396800 | 0.798 | 0 |
| broadcast_in_dim_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 1.745 | 8396800 | 0.109 | 0 |
| broadcast_in_dim_f64_n1048576 | tenferro-cuda-eager | — | — | — | 8396800 | unavailable | Eager broadcast returns a lazy broadcast view, not the materialized full output required by this case. |
| cast_default_f64_n1048576 | jax-cuda | 32 | 15 | 2.131 | 12582912 | 0.134 | 0 |
| cast_default_f64_n1048576 | pytorch-cuda | 64 | 15 | 0.578 | 12582912 | 0.990 | 0 |
| cast_default_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 0.810 | 12582912 | 0.707 | 0 |
| cast_default_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 1.364 | 12582912 | 0.420 | 0 |
| concatenate_default_f64_n1048576 | — | 36.772 (0.116) (superseded) | — | 24.374 (0.203) (superseded) | 57.874 (2.272) (superseded) |
| concatenate_contiguous_axis_f64_n1048576 | jax-cuda | 16 | 15 | 1.293 | 33554432 | 0.295 | 0 |
| concatenate_default_f64_n1048576 | — | 36.772 (0.116) (superseded) | — | 24.374 (0.203) (superseded) | 57.874 (2.272) (superseded) |
| concatenate_contiguous_axis_f64_n1048576 | pytorch-cuda | 16 | 15 | 0.406 | 33554432 | 0.939 | 0 |
| concatenate_default_f64_n1048576 | — | 36.772 (0.116) (superseded) | — | 24.374 (0.203) (superseded) | 57.874 (2.272) (superseded) |
| concatenate_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.591 | 33554432 | 0.645 | 0 |
| concatenate_default_f64_n1048576 | — | 36.772 (0.116) (superseded) | — | 24.374 (0.203) (superseded) | 57.874 (2.272) (superseded) |
| concatenate_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.593 | 33554432 | 0.643 | 0 |
| concatenate_strided_axis_f64_n1048576 | jax-cuda | 16 | 15 | 1.289 | 33554432 | 0.296 | 0 |
| concatenate_strided_axis_f64_n1048576 | pytorch-cuda | 16 | 15 | 0.413 | 33554432 | 0.924 | 0 |
| concatenate_strided_axis_f64_n1048576 | tenferro-cuda-direct | 16 | 15 | 0.635 | 33554432 | 0.601 | 0 |
| concatenate_strided_axis_f64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.638 | 33554432 | 0.598 | 0 |
| dynamic_slice_in_bounds_f64_n1048576 | jax-cuda | 32 | 15 | 2.679 | 10485776 | 0.089 | 0 |
| dynamic_slice_in_bounds_f64_n1048576 | pytorch-cuda | — | — | — | 10485776 | unavailable | No matched single materializing multidimensional slice API with CUDA-resident start indices and clamping; index construction/composed slicing is not substituted. |
| dynamic_slice_in_bounds_f64_n1048576 | tenferro-cuda-direct | 128 | 15 | 1.469 | 10485776 | 0.650 | 0 |
| dynamic_slice_in_bounds_f64_n1048576 | tenferro-cuda-eager | 128 | 15 | 1.476 | 10485776 | 0.647 | 0 |
| embed_diag_default_f64_n1024 | jax-cuda | 32 | 15 | 1.312 | 8396800 | 0.146 | 0 |
| embed_diag_default_f64_n1024 | pytorch-cuda | 32 | 15 | 0.333 | 8396800 | 0.574 | 0 |
| embed_diag_default_f64_n1024 | tenferro-cuda-direct | 32 | 15 | 0.366 | 8396800 | 0.522 | 0 |
| embed_diag_default_f64_n1024 | tenferro-cuda-eager | 32 | 15 | 0.366 | 8396800 | 0.521 | 0 |
| extract_diag_default_f64_n1048576 | jax-cuda | 64 | 15 | 2.752 | 8396800 | 0.139 | 0 |
| extract_diag_default_f64_n1048576 | pytorch-cuda | 512 | 15 | 3.033 | 8396800 | 1.008 | 0 |
| extract_diag_default_f64_n1048576 | tenferro-cuda-direct | 256 | 15 | 2.303 | 8396800 | 0.664 | 0 |
| extract_diag_default_f64_n1048576 | tenferro-cuda-eager | 256 | 15 | 2.375 | 8396800 | 0.643 | 0 |
| gather_axis0_f64_n1048576 | — | 29.818 (0.019) (superseded) | — | 6.759 (0.126) (superseded) | 45.126 (1.238) (superseded) |
| gather_contiguous_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.389 | 12587008 | 0.120 | 0 |
| gather_axis0_f64_n1048576 | — | 29.818 (0.019) (superseded) | — | 6.759 (0.126) (superseded) | 45.126 (1.238) (superseded) |
| gather_contiguous_axis_f64_n1048576 | pytorch-cuda | 64 | 15 | 0.528 | 12587008 | 1.085 | 0 |
| gather_axis0_f64_n1048576 | — | 29.818 (0.019) (superseded) | — | 6.759 (0.126) (superseded) | 45.126 (1.238) (superseded) |
| gather_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 1.073 | 12587008 | 0.534 | 0 |
| gather_axis0_f64_n1048576 | — | 29.818 (0.019) (superseded) | — | 6.759 (0.126) (superseded) | 45.126 (1.238) (superseded) |
| gather_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 1.078 | 12587008 | 0.531 | 0 |
| gather_strided_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.396 | 12587008 | 0.120 | 0 |
| gather_strided_axis_f64_n1048576 | pytorch-cuda | 64 | 15 | 0.525 | 12587008 | 1.090 | 0 |
| gather_strided_axis_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 1.080 | 12587008 | 0.530 | 0 |
| gather_strided_axis_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 1.082 | 12587008 | 0.529 | 0 |
| pad_default_f64_n1048576 | jax-cuda | 31 | 15 | 1.759 | 16908288 | 0.212 | 0 |
| pad_default_f64_n1048576 | pytorch-cuda | 31 | 15 | 0.472 | 16908288 | 0.789 | 0 |
| pad_default_f64_n1048576 | tenferro-cuda-direct | 31 | 15 | 1.056 | 16908288 | 0.353 | 0 |
| pad_default_f64_n1048576 | tenferro-cuda-eager | 31 | 15 | 1.057 | 16908288 | 0.352 | 0 |
| reshape_copy_f64_n1048576 | jax-cuda | — | — | — | 16777216 | unavailable | No established single-call JAX reshape API that guarantees owned output materialization; native reshape may alias input. Reshape plus copy is a different composed contract. |
| reshape_copy_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.279 | 16777216 | 1.368 | 0 |
| reshape_copy_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.473 | 16777216 | 0.807 | 0 |
| reshape_copy_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.025 | 16777216 | 15.571 | 0 |
| reverse_default_f64_n1048576 | jax-cuda | 32 | 15 | 1.340 | 16777216 | 0.285 | 0 |
| reverse_default_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.338 | 16777216 | 1.130 | 0 |
| reverse_default_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.349 | 16777216 | 1.095 | 0 |
| reverse_default_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.350 | 16777216 | 1.091 | 0 |
| scatter_default_f64_n1048576 | jax-cuda | 32 | 15 | 2.739 | 25165824 | 0.209 | 0 |
| scatter_default_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.723 | 25165824 | 0.792 | 0 |
| scatter_default_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 1.021 | 25165824 | 0.561 | 0 |
| scatter_default_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 1.024 | 25165824 | 0.559 | 0 |
| slice_default_f64_n1048576 | jax-cuda | 64 | 15 | 3.646 | 12582912 | 0.157 | 0 |
| slice_default_f64_n1048576 | pytorch-cuda | 64 | 15 | 0.498 | 12582912 | 1.150 | 0 |
| slice_default_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 0.972 | 12582912 | 0.589 | 0 |
| slice_default_f64_n1048576 | tenferro-cuda-eager | — | — | — | 12582912 | unavailable | EagerSession::slice returns a lazy metadata view; it is not equivalent to the materializing direct slice / torch.slice_copy / JAX slice contract. No copy is added inside its timer. |
| stack_axis0_f64_n1048576 | — | 75.019 (0.185) (superseded) | — | 24.025 (0.237) (superseded) | 59.461 (1.637) (superseded) |
| stack_contiguous_axis_f64_n1048576 | jax-cuda | 16 | 15 | 1.294 | 33554432 | 0.295 | 0 |
| stack_axis0_f64_n1048576 | — | 75.019 (0.185) (superseded) | — | 24.025 (0.237) (superseded) | 59.461 (1.637) (superseded) |
| stack_contiguous_axis_f64_n1048576 | pytorch-cuda | 16 | 15 | 0.406 | 33554432 | 0.940 | 0 |
| stack_axis0_f64_n1048576 | — | 75.019 (0.185) (superseded) | — | 24.025 (0.237) (superseded) | 59.461 (1.637) (superseded) |
| stack_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 16 | 15 | 1.153 | 33554432 | 0.331 | 0 |
| stack_axis0_f64_n1048576 | — | 75.019 (0.185) (superseded) | — | 24.025 (0.237) (superseded) | 59.461 (1.637) (superseded) |
| stack_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.596 | 33554432 | 0.640 | 0 |
| stack_strided_axis_f64_n1048576 | jax-cuda | 16 | 15 | 1.387 | 33554432 | 0.275 | 0 |
| stack_strided_axis_f64_n1048576 | pytorch-cuda | 16 | 15 | 0.734 | 33554432 | 0.520 | 0 |
| stack_strided_axis_f64_n1048576 | tenferro-cuda-direct | 16 | 15 | 1.180 | 33554432 | 0.323 | 0 |
| stack_strided_axis_f64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.642 | 33554432 | 0.594 | 0 |
| take_along_axis_broadcast_indices_f64_n1048576 | — | 36.004 (0.052) (superseded) | — | 15.641 (0.032) (superseded) | 28.708 (0.951) (superseded) |
| take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 | jax-cuda | 64 | 15 | 2.696 | 12587008 | 0.212 | 0 |
| take_along_axis_broadcast_indices_f64_n1048576 | — | 36.004 (0.052) (superseded) | — | 15.641 (0.032) (superseded) | 28.708 (0.951) (superseded) |
| take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 | pytorch-cuda | 64 | 15 | 1.000 | 12587008 | 0.572 | 0 |
| take_along_axis_broadcast_indices_f64_n1048576 | — | 36.004 (0.052) (superseded) | — | 15.641 (0.032) (superseded) | 28.708 (0.951) (superseded) |
| take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 1.384 | 12587008 | 0.414 | 0 |
| take_along_axis_broadcast_indices_f64_n1048576 | — | 36.004 (0.052) (superseded) | — | 15.641 (0.032) (superseded) | 28.708 (0.951) (superseded) |
| take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 1.087 | 12587008 | 0.527 | 0 |
| take_along_axis_broadcast_indices_strided_axis_f64_n1048576 | jax-cuda | 64 | 15 | 2.377 | 12587008 | 0.241 | 0 |
| take_along_axis_broadcast_indices_strided_axis_f64_n1048576 | pytorch-cuda | 64 | 15 | 0.965 | 12587008 | 0.593 | 0 |
| take_along_axis_broadcast_indices_strided_axis_f64_n1048576 | tenferro-cuda-direct | 64 | 15 | 1.377 | 12587008 | 0.416 | 0 |
| take_along_axis_broadcast_indices_strided_axis_f64_n1048576 | tenferro-cuda-eager | 64 | 15 | 1.082 | 12587008 | 0.529 | 0 |
| tril_default_f64_n1048576 | jax-cuda | 32 | 15 | 1.086 | 16777216 | 0.351 | 0 |
| tril_default_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.345 | 16777216 | 1.106 | 0 |
| tril_default_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.502 | 16777216 | 0.761 | 0 |
| tril_default_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.504 | 16777216 | 0.757 | 0 |
| triu_default_f64_n1048576 | jax-cuda | 32 | 15 | 1.100 | 16777216 | 0.347 | 0 |
| triu_default_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.349 | 16777216 | 1.092 | 0 |
| triu_default_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.501 | 16777216 | 0.761 | 0 |
| triu_default_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.504 | 16777216 | 0.757 | 0 |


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
suite_file: /home/shinaoka/work/p43.3-a100/tenferro-benchmark/data/results/nvidia-gpu/gpu/routine_selection/20261217_134958/gpu_structural.yaml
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
  - 0.094673
  - 0.093673
  - 0.096523
  - 0.094924
  - 0.093473
  - 0.096353
  - 0.096993
  - 0.095744
  - 0.097273
  - 0.095403
  - 0.095673
  - 0.094844
  - 0.095593
  - 0.095413
  - 0.093513
  median_ms: 0.095413
  bytes_per_second: 1406702734428.2224
  torch_version: 2.11.0+cu128
  cuda_version: '12.8'
  timestamp: '2026-12-17T13:52:45.023420+00:00'
gpu_assignment:
  role: benchmark
  physical_device_index: 0
  device_uuid: GPU-530977e1-4968-9283-4129-9fbec3e66542
  cuda_visible_devices: GPU-530977e1-4968-9283-4129-9fbec3e66542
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
    /home/shinaoka/work/p43.3-a100/tenferro-benchmark/scripts/benchmark_gpu_public_api.py: cc2ff6a800ce0a232d944dcbafedf2f9c4e42f1c8638657bbb8d4100ca67480d
    /home/shinaoka/work/p43.3-a100/tenferro-benchmark/scripts/gpu_public_api_ops.py: b6f23e5407b1305bbf6bc5ec651dadc0106c99d6bd7adb59399ab638b61ce36e
    scripts/run_gpu_public_api.sh: b6e863eb405813766614d960a06b65d7469886a3c047519654ba8a27f66b3662
    data/results/nvidia-gpu/gpu/structural/20261217_134958/fixtures/manifest.json: 193d8e2d8cfd9c15363b4d34ef8fe7e318b656872e99084ec9484563227cae51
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
        finished_at: '2026-12-17T13:53:25Z'
      pytorch-cuda:
        arm: pytorch-cuda
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-17T13:53:19Z'
      tenferro-cuda-direct:
        arm: tenferro-cuda-direct
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-17T13:53:12Z'
      tenferro-cuda-eager:
        arm: tenferro-cuda-eager
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-17T13:53:14Z'
  compile:
    case_wall_seconds: 34.912
    compiling_processes: 1
    modules_compiled: 4
    compile_time_ms: null
    compile_time_scope: 'not measured: no compile interval was recorded; `compile_modules`
      counts the NVRTC modules and the untimed wall is the case wall'
    untimed_wall_seconds: 23.826
```

## Untimed work over the recorded budget

Each row records the wall clock it spent outside its timed region. These cases spent more than the recorded budget ratio (0.2) there. The threshold has no measured basis, so this is a recorded warning: it does not change a cell, its acceptance or the exit status of the run.

| Case | Backend | Warning |
| --- | --- | --- |
| pad_default_f64_n1048576 | tenferro-cuda-direct | pad_default_f64_n1048576 untimed 11749.9 ms is 74150% of the 15.8 ms timed region (budget 20%) |
| slice_default_f64_n1048576 | tenferro-cuda-direct | slice_default_f64_n1048576 untimed 16.6 ms is 114% of the 14.6 ms timed region (budget 20%) |
| reverse_default_f64_n1048576 | tenferro-cuda-direct | reverse_default_f64_n1048576 untimed 27.2 ms is 520% of the 5.2 ms timed region (budget 20%) |
| concatenate_default_f64_n1048576 | — | 36.772 (0.116) (superseded) | — | 24.374 (0.203) (superseded) | 57.874 (2.272) (superseded) |
| concatenate_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | concatenate_contiguous_axis_f64_n1048576 untimed 214.7 ms is 2419% of the 8.9 ms timed region (budget 20%) |
| concatenate_strided_axis_f64_n1048576 | tenferro-cuda-direct | concatenate_strided_axis_f64_n1048576 untimed 179.0 ms is 1878% of the 9.5 ms timed region (budget 20%) |
| extract_diag_default_f64_n1048576 | tenferro-cuda-direct | extract_diag_default_f64_n1048576 untimed 5044.5 ms is 14603% of the 34.5 ms timed region (budget 20%) |
| embed_diag_default_f64_n1024 | tenferro-cuda-direct | embed_diag_default_f64_n1024 untimed 25.1 ms is 456% of the 5.5 ms timed region (budget 20%) |
| tril_default_f64_n1048576 | tenferro-cuda-direct | tril_default_f64_n1048576 untimed 26.4 ms is 351% of the 7.5 ms timed region (budget 20%) |
| triu_default_f64_n1048576 | tenferro-cuda-direct | triu_default_f64_n1048576 untimed 25.8 ms is 343% of the 7.5 ms timed region (budget 20%) |
| take_along_axis_broadcast_indices_f64_n1048576 | — | 36.004 (0.052) (superseded) | — | 15.641 (0.032) (superseded) | 28.708 (0.951) (superseded) |
| take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 untimed 6911.5 ms is 33296% of the 20.8 ms timed region (budget 20%) |
| take_along_axis_broadcast_indices_strided_axis_f64_n1048576 | tenferro-cuda-direct | take_along_axis_broadcast_indices_strided_axis_f64_n1048576 untimed 31.1 ms is 151% of the 20.7 ms timed region (budget 20%) |
| scatter_default_f64_n1048576 | tenferro-cuda-direct | scatter_default_f64_n1048576 untimed 30.9 ms is 202% of the 15.3 ms timed region (budget 20%) |
| cast_default_f64_n1048576 | tenferro-cuda-direct | cast_default_f64_n1048576 untimed 120.2 ms is 988% of the 12.2 ms timed region (budget 20%) |
| broadcast_in_dim_f64_n1048576 | tenferro-cuda-direct | broadcast_in_dim_f64_n1048576 untimed 27.7 ms is 106% of the 26.2 ms timed region (budget 20%) |
| dynamic_slice_in_bounds_f64_n1048576 | tenferro-cuda-direct | dynamic_slice_in_bounds_f64_n1048576 untimed 12.5 ms is 56% of the 22.1 ms timed region (budget 20%) |
| gather_axis0_f64_n1048576 | — | 29.818 (0.019) (superseded) | — | 6.759 (0.126) (superseded) | 45.126 (1.238) (superseded) |
| gather_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | gather_contiguous_axis_f64_n1048576 untimed 30.6 ms is 190% of the 16.1 ms timed region (budget 20%) |
| gather_strided_axis_f64_n1048576 | tenferro-cuda-direct | gather_strided_axis_f64_n1048576 untimed 29.9 ms is 185% of the 16.2 ms timed region (budget 20%) |
| reshape_copy_f64_n1048576 | tenferro-cuda-direct | reshape_copy_f64_n1048576 untimed 26.2 ms is 364% of the 7.2 ms timed region (budget 20%) |
| stack_axis0_f64_n1048576 | — | 75.019 (0.185) (superseded) | — | 24.025 (0.237) (superseded) | 59.461 (1.637) (superseded) |
| stack_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | stack_contiguous_axis_f64_n1048576 untimed 190.5 ms is 1100% of the 17.3 ms timed region (budget 20%) |
| stack_strided_axis_f64_n1048576 | tenferro-cuda-direct | stack_strided_axis_f64_n1048576 untimed 203.7 ms is 1144% of the 17.8 ms timed region (budget 20%) |
| pad_default_f64_n1048576 | tenferro-cuda-eager | pad_default_f64_n1048576 untimed 146.1 ms is 921% of the 15.9 ms timed region (budget 20%) |
| reverse_default_f64_n1048576 | tenferro-cuda-eager | reverse_default_f64_n1048576 untimed 82.2 ms is 1566% of the 5.3 ms timed region (budget 20%) |
| concatenate_default_f64_n1048576 | — | 36.772 (0.116) (superseded) | — | 24.374 (0.203) (superseded) | 57.874 (2.272) (superseded) |
| concatenate_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | concatenate_contiguous_axis_f64_n1048576 untimed 230.3 ms is 2591% of the 8.9 ms timed region (budget 20%) |
| concatenate_strided_axis_f64_n1048576 | tenferro-cuda-eager | concatenate_strided_axis_f64_n1048576 untimed 226.3 ms is 2338% of the 9.7 ms timed region (budget 20%) |
| extract_diag_default_f64_n1048576 | tenferro-cuda-eager | extract_diag_default_f64_n1048576 untimed 10.9 ms is 31% of the 35.6 ms timed region (budget 20%) |
| embed_diag_default_f64_n1024 | tenferro-cuda-eager | embed_diag_default_f64_n1024 untimed 78.2 ms is 1421% of the 5.5 ms timed region (budget 20%) |
| tril_default_f64_n1048576 | tenferro-cuda-eager | tril_default_f64_n1048576 untimed 81.4 ms is 1075% of the 7.6 ms timed region (budget 20%) |
| triu_default_f64_n1048576 | tenferro-cuda-eager | triu_default_f64_n1048576 untimed 79.8 ms is 1055% of the 7.6 ms timed region (budget 20%) |
| take_along_axis_broadcast_indices_f64_n1048576 | — | 36.004 (0.052) (superseded) | — | 15.641 (0.032) (superseded) | 28.708 (0.951) (superseded) |
| take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 untimed 44.4 ms is 272% of the 16.3 ms timed region (budget 20%) |
| take_along_axis_broadcast_indices_strided_axis_f64_n1048576 | tenferro-cuda-eager | take_along_axis_broadcast_indices_strided_axis_f64_n1048576 untimed 34.9 ms is 214% of the 16.3 ms timed region (budget 20%) |
| scatter_default_f64_n1048576 | tenferro-cuda-eager | scatter_default_f64_n1048576 untimed 87.1 ms is 567% of the 15.4 ms timed region (budget 20%) |
| cast_default_f64_n1048576 | tenferro-cuda-eager | cast_default_f64_n1048576 untimed 63.0 ms is 308% of the 20.5 ms timed region (budget 20%) |
| dynamic_slice_in_bounds_f64_n1048576 | tenferro-cuda-eager | dynamic_slice_in_bounds_f64_n1048576 untimed 18.1 ms is 82% of the 22.1 ms timed region (budget 20%) |
| gather_axis0_f64_n1048576 | — | 29.818 (0.019) (superseded) | — | 6.759 (0.126) (superseded) | 45.126 (1.238) (superseded) |
| gather_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | gather_contiguous_axis_f64_n1048576 untimed 41.8 ms is 258% of the 16.2 ms timed region (budget 20%) |
| gather_strided_axis_f64_n1048576 | tenferro-cuda-eager | gather_strided_axis_f64_n1048576 untimed 30.4 ms is 187% of the 16.2 ms timed region (budget 20%) |
| reshape_copy_f64_n1048576 | tenferro-cuda-eager | reshape_copy_f64_n1048576 untimed 63.8 ms is 17145% of the 0.4 ms timed region (budget 20%) |
| stack_axis0_f64_n1048576 | — | 75.019 (0.185) (superseded) | — | 24.025 (0.237) (superseded) | 59.461 (1.637) (superseded) |
| stack_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | stack_contiguous_axis_f64_n1048576 untimed 217.3 ms is 2433% of the 8.9 ms timed region (budget 20%) |
| stack_strided_axis_f64_n1048576 | tenferro-cuda-eager | stack_strided_axis_f64_n1048576 untimed 239.6 ms is 2486% of the 9.6 ms timed region (budget 20%) |
| pad_default_f64_n1048576 | pytorch-cuda | pad_default_f64_n1048576 untimed 394.0 ms is 5550% of the 7.1 ms timed region (budget 20%) |
| slice_default_f64_n1048576 | pytorch-cuda | slice_default_f64_n1048576 untimed 57.8 ms is 776% of the 7.4 ms timed region (budget 20%) |
| reverse_default_f64_n1048576 | pytorch-cuda | reverse_default_f64_n1048576 untimed 132.1 ms is 2608% of the 5.1 ms timed region (budget 20%) |
| concatenate_default_f64_n1048576 | — | 36.772 (0.116) (superseded) | — | 24.374 (0.203) (superseded) | 57.874 (2.272) (superseded) |
| concatenate_contiguous_axis_f64_n1048576 | pytorch-cuda | concatenate_contiguous_axis_f64_n1048576 untimed 452.8 ms is 7432% of the 6.1 ms timed region (budget 20%) |
| concatenate_strided_axis_f64_n1048576 | pytorch-cuda | concatenate_strided_axis_f64_n1048576 untimed 249.7 ms is 4028% of the 6.2 ms timed region (budget 20%) |
| extract_diag_default_f64_n1048576 | pytorch-cuda | extract_diag_default_f64_n1048576 untimed 23.4 ms is 51% of the 45.5 ms timed region (budget 20%) |
| embed_diag_default_f64_n1024 | pytorch-cuda | embed_diag_default_f64_n1024 untimed 117.0 ms is 2340% of the 5.0 ms timed region (budget 20%) |
| tril_default_f64_n1048576 | pytorch-cuda | tril_default_f64_n1048576 untimed 143.2 ms is 2766% of the 5.2 ms timed region (budget 20%) |
| triu_default_f64_n1048576 | pytorch-cuda | triu_default_f64_n1048576 untimed 119.9 ms is 2288% of the 5.2 ms timed region (budget 20%) |
| take_along_axis_broadcast_indices_f64_n1048576 | — | 36.004 (0.052) (superseded) | — | 15.641 (0.032) (superseded) | 28.708 (0.951) (superseded) |
| take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 | pytorch-cuda | take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 untimed 102.1 ms is 679% of the 15.0 ms timed region (budget 20%) |
| take_along_axis_broadcast_indices_strided_axis_f64_n1048576 | pytorch-cuda | take_along_axis_broadcast_indices_strided_axis_f64_n1048576 untimed 45.4 ms is 313% of the 14.5 ms timed region (budget 20%) |
| scatter_default_f64_n1048576 | pytorch-cuda | scatter_default_f64_n1048576 untimed 66.7 ms is 610% of the 10.9 ms timed region (budget 20%) |
| cast_default_f64_n1048576 | pytorch-cuda | cast_default_f64_n1048576 untimed 35.4 ms is 408% of the 8.7 ms timed region (budget 20%) |
| broadcast_in_dim_f64_n1048576 | pytorch-cuda | broadcast_in_dim_f64_n1048576 untimed 117.9 ms is 3282% of the 3.6 ms timed region (budget 20%) |
| gather_axis0_f64_n1048576 | — | 29.818 (0.019) (superseded) | — | 6.759 (0.126) (superseded) | 45.126 (1.238) (superseded) |
| gather_contiguous_axis_f64_n1048576 | pytorch-cuda | gather_contiguous_axis_f64_n1048576 untimed 50.1 ms is 633% of the 7.9 ms timed region (budget 20%) |
| gather_strided_axis_f64_n1048576 | pytorch-cuda | gather_strided_axis_f64_n1048576 untimed 49.7 ms is 631% of the 7.9 ms timed region (budget 20%) |
| reshape_copy_f64_n1048576 | pytorch-cuda | reshape_copy_f64_n1048576 untimed 124.7 ms is 2977% of the 4.2 ms timed region (budget 20%) |
| stack_axis0_f64_n1048576 | — | 75.019 (0.185) (superseded) | — | 24.025 (0.237) (superseded) | 59.461 (1.637) (superseded) |
| stack_contiguous_axis_f64_n1048576 | pytorch-cuda | stack_contiguous_axis_f64_n1048576 untimed 436.8 ms is 7168% of the 6.1 ms timed region (budget 20%) |
| stack_strided_axis_f64_n1048576 | pytorch-cuda | stack_strided_axis_f64_n1048576 untimed 237.0 ms is 2151% of the 11.0 ms timed region (budget 20%) |
| pad_default_f64_n1048576 | jax-cuda | pad_default_f64_n1048576 untimed 845.3 ms is 3054% of the 27.7 ms timed region (budget 20%) |
| slice_default_f64_n1048576 | jax-cuda | slice_default_f64_n1048576 untimed 94.5 ms is 164% of the 57.7 ms timed region (budget 20%) |
| reverse_default_f64_n1048576 | jax-cuda | reverse_default_f64_n1048576 untimed 157.2 ms is 754% of the 20.8 ms timed region (budget 20%) |
| concatenate_default_f64_n1048576 | — | 36.772 (0.116) (superseded) | — | 24.374 (0.203) (superseded) | 57.874 (2.272) (superseded) |
| concatenate_contiguous_axis_f64_n1048576 | jax-cuda | concatenate_contiguous_axis_f64_n1048576 untimed 469.5 ms is 2377% of the 19.8 ms timed region (budget 20%) |
| concatenate_strided_axis_f64_n1048576 | jax-cuda | concatenate_strided_axis_f64_n1048576 untimed 291.0 ms is 1424% of the 20.4 ms timed region (budget 20%) |
| extract_diag_default_f64_n1048576 | jax-cuda | extract_diag_default_f64_n1048576 untimed 55.9 ms is 136% of the 41.2 ms timed region (budget 20%) |
| embed_diag_default_f64_n1024 | jax-cuda | embed_diag_default_f64_n1024 untimed 167.5 ms is 837% of the 20.0 ms timed region (budget 20%) |
| tril_default_f64_n1048576 | jax-cuda | tril_default_f64_n1048576 untimed 148.2 ms is 896% of the 16.5 ms timed region (budget 20%) |
| triu_default_f64_n1048576 | jax-cuda | triu_default_f64_n1048576 untimed 168.4 ms is 981% of the 17.2 ms timed region (budget 20%) |
| take_along_axis_broadcast_indices_f64_n1048576 | — | 36.004 (0.052) (superseded) | — | 15.641 (0.032) (superseded) | 28.708 (0.951) (superseded) |
| take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 | jax-cuda | take_along_axis_broadcast_indices_contiguous_axis_f64_n1048576 untimed 101.4 ms is 260% of the 39.0 ms timed region (budget 20%) |
| take_along_axis_broadcast_indices_strided_axis_f64_n1048576 | jax-cuda | take_along_axis_broadcast_indices_strided_axis_f64_n1048576 untimed 99.6 ms is 272% of the 36.6 ms timed region (budget 20%) |
| scatter_default_f64_n1048576 | jax-cuda | scatter_default_f64_n1048576 untimed 99.2 ms is 234% of the 42.4 ms timed region (budget 20%) |
| cast_default_f64_n1048576 | jax-cuda | cast_default_f64_n1048576 untimed 64.7 ms is 202% of the 32.0 ms timed region (budget 20%) |
| broadcast_in_dim_f64_n1048576 | jax-cuda | broadcast_in_dim_f64_n1048576 untimed 154.9 ms is 487% of the 31.8 ms timed region (budget 20%) |
| dynamic_slice_in_bounds_f64_n1048576 | jax-cuda | dynamic_slice_in_bounds_f64_n1048576 untimed 108.5 ms is 269% of the 40.3 ms timed region (budget 20%) |
| gather_axis0_f64_n1048576 | — | 29.818 (0.019) (superseded) | — | 6.759 (0.126) (superseded) | 45.126 (1.238) (superseded) |
| gather_contiguous_axis_f64_n1048576 | jax-cuda | gather_contiguous_axis_f64_n1048576 untimed 96.6 ms is 276% of the 35.0 ms timed region (budget 20%) |
| gather_strided_axis_f64_n1048576 | jax-cuda | gather_strided_axis_f64_n1048576 untimed 93.7 ms is 260% of the 36.0 ms timed region (budget 20%) |
| stack_axis0_f64_n1048576 | — | 75.019 (0.185) (superseded) | — | 24.025 (0.237) (superseded) | 59.461 (1.637) (superseded) |
| stack_contiguous_axis_f64_n1048576 | jax-cuda | stack_contiguous_axis_f64_n1048576 untimed 486.4 ms is 2425% of the 20.1 ms timed region (budget 20%) |
| stack_strided_axis_f64_n1048576 | jax-cuda | stack_strided_axis_f64_n1048576 untimed 257.8 ms is 1233% of the 20.9 ms timed region (budget 20%) |
