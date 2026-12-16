# gpu/nn: CUDA public API benchmark

Measured cells: **79**. Unsupported cells: **6**, including **0** numerically verified but timing-excluded cells. Unsupported cells do not count as measured coverage.

Logical traffic: this run measured a plain device copy of 67108864 bytes at **1452.0 GB/s** on this device. Every record carries the logical bytes the case must move per operation and the ratio of the case's implied rate to that copy rate, in the sampling table below. Logical bytes are the declared array sizes, not device DRAM traffic: a case whose operands stay in cache moves less DRAM than its arrays suggest, so a ratio above 1 is recorded, not rejected.

Raw run: `data/results/nvidia-gpu/gpu/nn/20261215_220947/`.

Isolated public APIs and explicit unsupported timing contracts. Issue 155.

This run compiled **9 NVRTC modules** in 3 of its arms, because the CUDA artifact cache started cold. The untimed wall of the cases that compiled is **63.9 s** of its 468.7 s of recorded case wall clock, and that wall also holds their fixture read, transfers and verification, so it is not a compile time.

Values are median (IQR) **µs per operation**. Samples time batches of declared operations plus device synchronization; retained output memory is limited to 256 MiB. Batch counts and raw durations are preserved in JSONL.

Cases marked † (**16** of 17) were sampled with a different number of operations per sample on different arms (see Ops/sample in the sampling table). Each value is still per operation, but the arms amortise launch and synchronization over different batch sizes, so a ratio between their columns is approximate and is not presented as a like-for-like comparison.

Setup, input transfers, library/plan initialization, JIT compilation, validation downloads and output destruction are outside timing. Intrinsic output allocation is inside timing; output-reuse rows instead use preallocated destinations across samples. Accumulating destinations are restored from prepared GPU seeds and synchronized before every batch clock, including initialization and calibration. Direct and eager each use one entered session across samples; direct FFT uses cached `FftExecutor`. JAX eager and compiled JIT are separate arms.

All measured output elements are checked against independently generated NumPy/SciPy reference results before and after sampling. Unsupported rows include unavailable APIs and APIs whose internal setup cannot be excluded; these are not performance measurements. Short batches limited by output memory remain identifiable in the sampling table.

The `tenferro-cuda-trace` arm traces, compiles, and prepares each operation graph once outside timing and times repeated steady-state execution on the caller-held CUDA engine; per-op CUDA kernel launch counts (`launches/op`) are measured on an untimed steady-state pass.

Axis-specific cases declare a `layout_class` (`contiguous_axis` or `strided_axis`) in both the case id and the Layout class column (`tenferro-benchmark#626`). Backends are paired by physical memory access pattern in their native layout (column-major `tenferro-*` vs row-major `pytorch-*`/`jax-*`), and both classes are reported as separate rows.

| Case | Layout class | tenferro-cuda-direct | tenferro-cuda-direct launches/op | tenferro-cuda-trace | tenferro-cuda-trace launches/op | pytorch-cuda | jax-cuda |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sigmoid_f64_n1048576 † | — | 16.937 (0.072) | 1 | 140.698 (1.433) | 8 | 9.981 (0.090) | 50.396 (2.081) |
| silu_f64_n1048576 † | — | 17.147 (0.038) | 1 | 148.384 (0.662) | 9 | 11.377 (0.215) | 31.912 (2.619) |
| softplus_f64_n1048576 | — | 28.319 (0.184) | 1 | 86.449 (0.365) | 7 | 25.735 (0.038) | 31.048 (2.490) |
| gelu_f64_n1048576 † | — | 20.941 (0.035) | 1 | 223.917 (0.992) | 8 | 15.123 (0.051) | 485.932 (25.235) |
| gelu_tanh_f64_n1048576 † | — | 15.730 (0.037) | 1 | 308.455 (1.220) | 13 | 9.602 (0.055) | 692.002 (10.514) |
| softmax_f64_n1048576 † | — | 90.839 (0.071) (superseded) | — | — | — | 16.503 (0.034) (superseded) | 308.466 (8.197) (superseded) |
| softmax_contiguous_axis_f64_n1048576 † | contiguous_axis | 88.852 (0.293) | 9 | 269.022 (3.039) | 13 | 16.838 (0.050) | 296.570 (7.002) |
| softmax_strided_axis_f64_n1048576 † | strided_axis | 85.651 (0.108) | 9 | 255.267 (3.013) | 13 | 1438.620 (1.785) | 319.464 (14.874) |
| log_softmax_f64_n1048576 | — | 92.765 (0.097) (superseded) | — | — | — | 12.878 (0.025) (superseded) | 38.714 (1.147) (superseded) |
| log_softmax_contiguous_axis_f64_n1048576 † | contiguous_axis | 90.487 (0.237) | 10 | 271.691 (3.160) | 14 | 13.443 (0.083) | 32.423 (6.947) |
| log_softmax_strided_axis_f64_n1048576 † | strided_axis | 87.415 (0.206) | 10 | 261.296 (1.840) | 14 | 935.029 (11.210) | 39.821 (2.115) |
| masked_softmax_f64_n1048576 † | — | 116.282 (0.123) (superseded) | — | — | — | unsupported | 530.866 (11.516) (superseded) |
| masked_softmax_contiguous_axis_f64_n1048576 † | contiguous_axis | 116.070 (0.178) | 10 | 331.853 (2.884) | 15 | unsupported | 650.362 (16.810) |
| masked_softmax_strided_axis_f64_n1048576 † | strided_axis | 113.780 (0.187) | 10 | 317.673 (1.610) | 15 | unsupported | 651.233 (8.097) |
| masked_log_softmax_f64_n1048576 | — | 114.346 (0.149) (superseded) | — | — | — | unsupported | 39.287 (1.342) (superseded) |
| masked_log_softmax_contiguous_axis_f64_n1048576 † | contiguous_axis | 114.508 (0.084) | 11 | 330.832 (2.266) | 16 | unsupported | 43.930 (2.234) |
| masked_log_softmax_strided_axis_f64_n1048576 † | strided_axis | 111.796 (0.254) | 11 | 317.540 (2.394) | 16 | unsupported | 53.334 (1.112) |
| layer_norm_f64_n1048576 | — | 87.836 (0.101) (superseded) | — | — | — | 30.616 (0.047) (superseded) | 103.348 (4.837) (superseded) |
| layer_norm_contiguous_axis_f64_n1048576 † | contiguous_axis | 80.968 (0.086) | 10 | 271.109 (1.950) | 15 | 30.745 (0.079) | 122.579 (26.590) |
| layer_norm_strided_axis_f64_n1048576 † | strided_axis | 80.792 (0.177) | 10 | 260.847 (1.960) | 15 | 48.582 (0.138) | 111.025 (3.475) |
| rms_norm_f64_n1048576 | — | 48.772 (0.076) (superseded) | — | — | — | 30.500 (0.063) (superseded) | unsupported |
| rms_norm_contiguous_axis_f64_n1048576 † | contiguous_axis | 43.078 (0.070) | 6 | 148.031 (1.100) | 9 | 30.597 (0.065) | unsupported |
| rms_norm_strided_axis_f64_n1048576 † | strided_axis | 43.694 (0.069) | 6 | 145.262 (2.045) | 9 | 48.317 (0.261) | unsupported |

## API-inclusive eager results

These values include eager dispatch through the `EagerTensor` API and any AD bookkeeping or output wrapping performed by the call.

| Case | Layout class | tenferro-cuda-eager | tenferro-cuda-eager launches/op |
| --- | --- | ---: | ---: |
| sigmoid_f64_n1048576 † | — | 17.299 (0.136) | 1 |
| silu_f64_n1048576 † | — | 17.134 (0.030) | 1 |
| softplus_f64_n1048576 | — | 28.279 (0.037) | 1 |
| gelu_f64_n1048576 † | — | 20.976 (0.072) | 1 |
| gelu_tanh_f64_n1048576 † | — | 15.734 (0.091) | 1 |
| softmax_f64_n1048576 † | — | 90.999 (0.090) (superseded) | — |
| softmax_contiguous_axis_f64_n1048576 † | contiguous_axis | 88.377 (0.252) | 9 |
| softmax_strided_axis_f64_n1048576 † | strided_axis | 85.578 (0.180) | 9 |
| log_softmax_f64_n1048576 | — | 92.682 (0.106) (superseded) | — |
| log_softmax_contiguous_axis_f64_n1048576 † | contiguous_axis | 90.482 (0.169) | 10 |
| log_softmax_strided_axis_f64_n1048576 † | strided_axis | 87.636 (0.240) | 10 |
| masked_softmax_f64_n1048576 † | — | 116.732 (0.137) (superseded) | — |
| masked_softmax_contiguous_axis_f64_n1048576 † | contiguous_axis | 117.445 (0.167) | 10 |
| masked_softmax_strided_axis_f64_n1048576 † | strided_axis | 114.762 (0.095) | 10 |
| masked_log_softmax_f64_n1048576 | — | 114.632 (0.096) (superseded) | — |
| masked_log_softmax_contiguous_axis_f64_n1048576 † | contiguous_axis | 114.652 (0.171) | 11 |
| masked_log_softmax_strided_axis_f64_n1048576 † | strided_axis | 111.635 (0.251) | 11 |
| layer_norm_f64_n1048576 | — | 87.597 (0.173) (superseded) | — |
| layer_norm_contiguous_axis_f64_n1048576 † | contiguous_axis | 80.628 (0.169) | 10 |
| layer_norm_strided_axis_f64_n1048576 † | strided_axis | 81.018 (0.314) | 10 |
| rms_norm_f64_n1048576 | — | 48.623 (0.117) (superseded) | — |
| rms_norm_contiguous_axis_f64_n1048576 † | contiguous_axis | 43.202 (0.094) | 6 |
| rms_norm_strided_axis_f64_n1048576 † | strided_axis | 43.972 (0.214) | 6 |

## Trace launch counts

Per-operation CUDA kernel launches (`CudaRuntime::stats().retirement.launches`) and prepared trace plan counters recorded on a steady-state untimed pass.

| Case | Backend | Launches/op | Planned commands | Submissions/op | Planned regions (ops) | Fused/op | Fallback/op |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sigmoid_f64_n1048576 | tenferro-cuda-trace | 8 | 9 | 9 | 0 (0) | 0 | 0 |
| silu_f64_n1048576 | tenferro-cuda-trace | 9 | 10 | 10 | 0 (0) | 0 | 0 |
| softplus_f64_n1048576 | tenferro-cuda-trace | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| gelu_f64_n1048576 | tenferro-cuda-trace | 8 | 5 | 5 | 2 (8) | 0 | 2 |
| gelu_tanh_f64_n1048576 | tenferro-cuda-trace | 13 | 6 | 6 | 2 (13) | 0 | 2 |
| softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 13 | 13 | 13 | 0 (0) | 0 | 0 |
| softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | 13 | 13 | 13 | 0 (0) | 0 | 0 |
| log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 14 | 14 | 14 | 0 (0) | 0 | 0 |
| log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | 14 | 14 | 14 | 0 (0) | 0 | 0 |
| masked_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 15 | 16 | 16 | 0 (0) | 0 | 0 |
| masked_softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | 15 | 16 | 16 | 0 (0) | 0 | 0 |
| masked_log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 16 | 17 | 17 | 0 (0) | 0 | 0 |
| masked_log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | 16 | 17 | 17 | 0 (0) | 0 | 0 |
| layer_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 15 | 15 | 15 | 1 (2) | 0 | 1 |
| layer_norm_strided_axis_f64_n1048576 | tenferro-cuda-trace | 15 | 15 | 15 | 1 (2) | 0 | 1 |
| rms_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 9 | 9 | 9 | 1 (2) | 0 | 1 |
| rms_norm_strided_axis_f64_n1048576 | tenferro-cuda-trace | 9 | 9 | 9 | 1 (2) | 0 | 1 |

## Sampling

| Case | Backend | Ops/sample | Samples | Median batch ms | Bytes/op | Copy ratio | Verification error/tolerance |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| gelu_f64_n1048576 | jax-cuda | 8 | 15 | 3.887 | 16777216 | 0.024 | 4.81e-08 |
| gelu_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.484 | 16777216 | 0.764 | 4.899e-08 |
| gelu_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.670 | 16777216 | 0.552 | 4.899e-08 |
| gelu_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.671 | 16777216 | 0.551 | 4.899e-08 |
| gelu_f64_n1048576 | tenferro-cuda-trace | 16 | 15 | 3.583 | 16777216 | 0.052 | 4.899e-08 |
| gelu_tanh_f64_n1048576 | jax-cuda | 4 | 15 | 2.768 | 16777216 | 0.017 | 4.349e-08 |
| gelu_tanh_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.307 | 16777216 | 1.203 | 4.349e-08 |
| gelu_tanh_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.503 | 16777216 | 0.735 | 4.349e-08 |
| gelu_tanh_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.503 | 16777216 | 0.734 | 4.349e-08 |
| gelu_tanh_f64_n1048576 | tenferro-cuda-trace | 8 | 15 | 2.468 | 16777216 | 0.037 | 4.349e-08 |
| layer_norm_contiguous_axis_f64_n1048576 | jax-cuda | 32 | 15 | 3.923 | 16777216 | 0.094 | 3.398e-07 |
| layer_norm_contiguous_axis_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.984 | 16777216 | 0.376 | 3.138e-07 |
| layer_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 2.591 | 16777216 | 0.143 | 2.598e-07 |
| layer_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 2.580 | 16777216 | 0.143 | 2.598e-07 |
| layer_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 8 | 15 | 2.169 | 16777216 | 0.043 | 2.598e-07 |
| layer_norm_strided_axis_f64_n1048576 | jax-cuda | 32 | 15 | 3.553 | 16777216 | 0.104 | 9.901e-07 |
| layer_norm_strided_axis_f64_n1048576 | pytorch-cuda | 32 | 15 | 1.555 | 16777216 | 0.238 | 9.901e-07 |
| layer_norm_strided_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 2.585 | 16777216 | 0.143 | 9.901e-07 |
| layer_norm_strided_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 2.593 | 16777216 | 0.143 | 9.901e-07 |
| layer_norm_strided_axis_f64_n1048576 | tenferro-cuda-trace | 8 | 15 | 2.087 | 16777216 | 0.044 | 9.901e-07 |
| log_softmax_contiguous_axis_f64_n1048576 | jax-cuda | 32 | 15 | 1.038 | 16777216 | 0.356 | 2.377e-07 |
| log_softmax_contiguous_axis_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.430 | 16777216 | 0.860 | 2.377e-07 |
| log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 2.896 | 16777216 | 0.128 | 2.376e-07 |
| log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 2.895 | 16777216 | 0.128 | 2.376e-07 |
| log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 8 | 15 | 2.174 | 16777216 | 0.043 | 2.376e-07 |
| log_softmax_strided_axis_f64_n1048576 | jax-cuda | 32 | 15 | 1.274 | 16777216 | 0.290 | 2.377e-07 |
| log_softmax_strided_axis_f64_n1048576 | pytorch-cuda | 4 | 15 | 3.740 | 16777216 | 0.012 | 0 |
| log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 2.797 | 16777216 | 0.132 | 2.377e-07 |
| log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 2.804 | 16777216 | 0.132 | 2.377e-07 |
| log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | 8 | 15 | 2.090 | 16777216 | 0.044 | 2.377e-07 |
| masked_log_softmax_contiguous_axis_f64_n1048576 | jax-cuda | 32 | 15 | 1.406 | 17825792 | 0.279 | 2.489e-07 |
| masked_log_softmax_contiguous_axis_f64_n1048576 | pytorch-cuda | — | — | — | 17825792 | unavailable | No equivalent stable single PyTorch public masked-softmax operation; masked_fill plus softmax would change the operation contract. |
| masked_log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 3.664 | 17825792 | 0.107 | 2.489e-07 |
| masked_log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 3.669 | 17825792 | 0.107 | 2.489e-07 |
| masked_log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 8 | 15 | 2.647 | 17825792 | 0.037 | 2.489e-07 |
| masked_log_softmax_strided_axis_f64_n1048576 | jax-cuda | 32 | 15 | 1.707 | 17825792 | 0.230 | 2.49e-07 |
| masked_log_softmax_strided_axis_f64_n1048576 | pytorch-cuda | — | — | — | 17825792 | unavailable | No equivalent stable single PyTorch public masked-softmax operation; masked_fill plus softmax would change the operation contract. |
| masked_log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 3.577 | 17825792 | 0.110 | 4.959e-07 |
| masked_log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 3.572 | 17825792 | 0.110 | 4.959e-07 |
| masked_log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | 8 | 15 | 2.540 | 17825792 | 0.039 | 4.959e-07 |
| masked_softmax_contiguous_axis_f64_n1048576 | jax-cuda | 4 | 15 | 2.601 | 17825792 | 0.019 | 8.658e-10 |
| masked_softmax_contiguous_axis_f64_n1048576 | pytorch-cuda | — | — | — | 17825792 | unavailable | No equivalent stable single PyTorch public masked-softmax operation; masked_fill plus softmax would change the operation contract. |
| masked_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 3.714 | 17825792 | 0.106 | 8.659e-10 |
| masked_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 3.758 | 17825792 | 0.105 | 8.659e-10 |
| masked_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 8 | 15 | 2.655 | 17825792 | 0.037 | 8.659e-10 |
| masked_softmax_strided_axis_f64_n1048576 | jax-cuda | 4 | 15 | 2.605 | 17825792 | 0.019 | 3.895e-09 |
| masked_softmax_strided_axis_f64_n1048576 | pytorch-cuda | — | — | — | 17825792 | unavailable | No equivalent stable single PyTorch public masked-softmax operation; masked_fill plus softmax would change the operation contract. |
| masked_softmax_strided_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 3.641 | 17825792 | 0.108 | 4.328e-09 |
| masked_softmax_strided_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 3.672 | 17825792 | 0.107 | 4.328e-09 |
| masked_softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | 8 | 15 | 2.541 | 17825792 | 0.039 | 4.328e-09 |
| rms_norm_contiguous_axis_f64_n1048576 | jax-cuda | — | — | — | 16777216 | unavailable | No equivalent single public JAX RMS-normalization operation; a composition is not timed as the missing API. |
| rms_norm_contiguous_axis_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.979 | 16777216 | 0.378 | 2.654e-07 |
| rms_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 1.378 | 16777216 | 0.268 | 2.64e-07 |
| rms_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 1.382 | 16777216 | 0.267 | 2.64e-07 |
| rms_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 16 | 15 | 2.368 | 16777216 | 0.078 | 2.64e-07 |
| rms_norm_strided_axis_f64_n1048576 | jax-cuda | — | — | — | 16777216 | unavailable | No equivalent single public JAX RMS-normalization operation; a composition is not timed as the missing API. |
| rms_norm_strided_axis_f64_n1048576 | pytorch-cuda | 32 | 15 | 1.546 | 16777216 | 0.239 | 1.022e-06 |
| rms_norm_strided_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 1.398 | 16777216 | 0.264 | 1.097e-06 |
| rms_norm_strided_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 1.407 | 16777216 | 0.263 | 1.097e-06 |
| rms_norm_strided_axis_f64_n1048576 | tenferro-cuda-trace | 16 | 15 | 2.324 | 16777216 | 0.080 | 1.097e-06 |
| sigmoid_f64_n1048576 | jax-cuda | 32 | 15 | 1.613 | 16777216 | 0.229 | 7.964e-08 |
| sigmoid_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.319 | 16777216 | 1.158 | 7.964e-08 |
| sigmoid_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.542 | 16777216 | 0.682 | 8.044e-08 |
| sigmoid_f64_n1048576 | tenferro-cuda-eager | 16 | 15 | 0.277 | 16777216 | 0.668 | 8.044e-08 |
| sigmoid_f64_n1048576 | tenferro-cuda-trace | 8 | 15 | 1.126 | 16777216 | 0.082 | 8.044e-08 |
| silu_f64_n1048576 | jax-cuda | 32 | 15 | 1.021 | 16777216 | 0.362 | 4.848e-08 |
| silu_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.364 | 16777216 | 1.016 | 4.848e-08 |
| silu_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.549 | 16777216 | 0.674 | 4.912e-08 |
| silu_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.548 | 16777216 | 0.674 | 4.912e-08 |
| silu_f64_n1048576 | tenferro-cuda-trace | 16 | 15 | 2.374 | 16777216 | 0.078 | 4.912e-08 |
| softmax_contiguous_axis_f64_n1048576 | jax-cuda | 8 | 15 | 2.373 | 16777216 | 0.039 | 8.661e-10 |
| softmax_contiguous_axis_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.539 | 16777216 | 0.686 | 8.661e-10 |
| softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 2.843 | 16777216 | 0.130 | 8.661e-10 |
| softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 2.828 | 16777216 | 0.131 | 8.661e-10 |
| softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 8 | 15 | 2.152 | 16777216 | 0.043 | 8.661e-10 |
| softmax_strided_axis_f64_n1048576 | jax-cuda | 8 | 15 | 2.556 | 16777216 | 0.036 | 2.598e-09 |
| softmax_strided_axis_f64_n1048576 | pytorch-cuda | 2 | 15 | 2.877 | 16777216 | 0.008 | 6.499e-10 |
| softmax_strided_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 2.741 | 16777216 | 0.135 | 3.032e-09 |
| softmax_strided_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 2.738 | 16777216 | 0.135 | 3.032e-09 |
| softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | 8 | 15 | 2.042 | 16777216 | 0.045 | 3.032e-09 |
| softplus_f64_n1048576 | jax-cuda | 32 | 15 | 0.994 | 16777216 | 0.372 | 1.467e-07 |
| softplus_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.824 | 16777216 | 0.449 | 1.467e-07 |
| softplus_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.906 | 16777216 | 0.408 | 1.467e-07 |
| softplus_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.905 | 16777216 | 0.409 | 1.467e-07 |
| softplus_f64_n1048576 | tenferro-cuda-trace | 32 | 15 | 2.766 | 16777216 | 0.134 | 1.467e-07 |


## Superseded rows

The following legacy axis-specific rows are preserved with their original recorded values for historical traceability, marked `superseded` (`benchmarks/superseded-rows.yaml`). Do not read ratios across backends from these rows; use the `contiguous_axis` and `strided_axis` replacement rows instead.

- `layer_norm_f64_n1048576` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `layer_norm_contiguous_axis_f64_n1048576`, `layer_norm_strided_axis_f64_n1048576`.
- `log_softmax_f64_n1048576` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `log_softmax_contiguous_axis_f64_n1048576`, `log_softmax_strided_axis_f64_n1048576`.
- `masked_log_softmax_f64_n1048576` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `masked_log_softmax_contiguous_axis_f64_n1048576`, `masked_log_softmax_strided_axis_f64_n1048576`.
- `masked_softmax_f64_n1048576` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `masked_softmax_contiguous_axis_f64_n1048576`, `masked_softmax_strided_axis_f64_n1048576`.
- `rms_norm_f64_n1048576` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `rms_norm_contiguous_axis_f64_n1048576`, `rms_norm_strided_axis_f64_n1048576`.
- `softmax_f64_n1048576` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `softmax_contiguous_axis_f64_n1048576`, `softmax_strided_axis_f64_n1048576`.

## Run metadata

```yaml
schema_version: 1
target_profile: nvidia-gpu
suite_id: gpu/nn
suite_file: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/data/results/nvidia-gpu/gpu/routine_selection/20261215_220947/gpu_nn.yaml
timestamp: '2026-12-15T22:09:47+00:00'
tenferro_rs:
  path: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/extern/tenferro-rs
  commit: 6ce8cc43bf5d78624d900c767fea7bc15be56bca
  dirty: false
  features:
  - cuda
  resolved_path: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/extern/tenferro-rs
harness:
  path: /tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark
  commit: 1e8ad9484e7899be658f10438e27ca3775d0f338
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
  cpu: AMD EPYC 9554 64-Core Processor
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
  hostname: b0d1d14f6a95
  os: Linux-6.8.0-138-generic-x86_64-with-glibc2.39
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
    GPU_RUNTIME_SHA256: 8093b9f4939ec27a42a6c3f03b7b672a3e74d77b5875d887823515077e69f4dd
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
  device_uuid: GPU-c8bba2e3-476b-06ed-6570-dbdbb1689125
  device_memory_bytes: 85899345920
  driver_version: 595.112.07
  runtime_version: '12.8'
  cuda_version: '13.2'
  toolkit_version: null
  toolkit_root: /opt/tenferro-benchmark-ci/cuda
  cutensor_version: 2.2.0
  cusolver_version: 11.7.3
  cudnn_version: '91900'
  artifact_cache:
    path: /root/.cache/tenferro-benchmark/cuda-artifacts/12.8.93/sm_80
    regime: cold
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
    layer_norm_contiguous_axis_f64_n1048576: contiguous_axis
    layer_norm_strided_axis_f64_n1048576: strided_axis
    log_softmax_contiguous_axis_f64_n1048576: contiguous_axis
    log_softmax_strided_axis_f64_n1048576: strided_axis
    masked_log_softmax_contiguous_axis_f64_n1048576: contiguous_axis
    masked_log_softmax_strided_axis_f64_n1048576: strided_axis
    masked_softmax_contiguous_axis_f64_n1048576: contiguous_axis
    masked_softmax_strided_axis_f64_n1048576: strided_axis
    rms_norm_contiguous_axis_f64_n1048576: contiguous_axis
    rms_norm_strided_axis_f64_n1048576: strided_axis
    softmax_contiguous_axis_f64_n1048576: contiguous_axis
    softmax_strided_axis_f64_n1048576: strided_axis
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
  - 0.093311
  - 0.09201
  - 0.094042
  - 0.093841
  - 0.092439
  - 0.092008
  - 0.091639
  - 0.093091
  - 0.092429
  - 0.091128
  - 0.103385
  - 0.090597
  - 0.093191
  - 0.092229
  - 0.09275
  median_ms: 0.092439
  bytes_per_second: 1451959973604.2146
  torch_version: 2.11.0+cu128
  cuda_version: '12.8'
  timestamp: '2026-12-15T22:09:58.055339+00:00'
gpu_assignment:
  role: benchmark
  physical_device_index: 0
  device_uuid: GPU-c8bba2e3-476b-06ed-6570-dbdbb1689125
  cuda_visible_devices: GPU-c8bba2e3-476b-06ed-6570-dbdbb1689125
  process_device_ordinal: 0
  verification_only: false
collection:
  command: BENCHMARK_TARGET_PROFILE=nvidia-gpu GPU_BENCH_DEVICE=0 BENCH_RUNS=15 BENCH_WARMUPS=3
    ./scripts/run_gpu_public_api.sh nn
  devcontainer_config: .devcontainer/cuda/devcontainer.json
  expected_cases: 17
  selected_cases: 17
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
    data/results/nvidia-gpu/gpu/nn/20261215_220947/fixtures/manifest.json: 70696ce1f22a68ab2a1c3667be396f9dd0c5a934208926d77ed850a2927d321a
    target/release/benchmark_gpu_public_api: 435674616ff5bac26ccf3601b122f2db875485526374622807dfc4394d3dca43
  reference_numpy_version: 2.4.2
  measurement_cpu:
    policy: 'disabled (GPU_BENCH_CPU_SELECT unset): arms run on the allocation unpinned'
    arms:
      jax-cuda:
        arm: jax-cuda
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-15T22:18:25Z'
      pytorch-cuda:
        arm: pytorch-cuda
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-15T22:13:01Z'
      tenferro-cuda-direct:
        arm: tenferro-cuda-direct
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-15T22:10:49Z'
      tenferro-cuda-eager:
        arm: tenferro-cuda-eager
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-15T22:11:38Z'
      tenferro-cuda-trace:
        arm: tenferro-cuda-trace
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-15T22:11:41Z'
  compile:
    case_wall_seconds: 468.669
    compiling_processes: 3
    modules_compiled: 9
    compile_time_ms: null
    compile_time_scope: 'not measured: no compile interval was recorded; `compile_modules`
      counts the NVRTC modules and the untimed wall is the case wall'
    untimed_wall_seconds: 63.89
```

## Untimed work over the recorded budget

Each row records the wall clock it spent outside its timed region. These cases spent more than the recorded budget ratio (0.2) there. The threshold has no measured basis, so this is a recorded warning: it does not change a cell, its acceptance or the exit status of the run.

| Case | Backend | Warning |
| --- | --- | --- |
| sigmoid_f64_n1048576 | tenferro-cuda-direct | sigmoid_f64_n1048576 untimed 185.6 ms is 2281% of the 8.1 ms timed region (budget 20%) |
| silu_f64_n1048576 | tenferro-cuda-direct | silu_f64_n1048576 untimed 117.5 ms is 1426% of the 8.2 ms timed region (budget 20%) |
| softplus_f64_n1048576 | tenferro-cuda-direct | softplus_f64_n1048576 untimed 119.9 ms is 879% of the 13.6 ms timed region (budget 20%) |
| gelu_f64_n1048576 | tenferro-cuda-direct | gelu_f64_n1048576 untimed 103.5 ms is 1030% of the 10.1 ms timed region (budget 20%) |
| gelu_tanh_f64_n1048576 | tenferro-cuda-direct | gelu_tanh_f64_n1048576 untimed 107.0 ms is 1417% of the 7.5 ms timed region (budget 20%) |
| softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | softmax_contiguous_axis_f64_n1048576 untimed 16383.2 ms is 38396% of the 42.7 ms timed region (budget 20%) |
| softmax_strided_axis_f64_n1048576 | tenferro-cuda-direct | softmax_strided_axis_f64_n1048576 untimed 105.4 ms is 256% of the 41.1 ms timed region (budget 20%) |
| log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | log_softmax_contiguous_axis_f64_n1048576 untimed 87.9 ms is 202% of the 43.5 ms timed region (budget 20%) |
| log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-direct | log_softmax_strided_axis_f64_n1048576 untimed 96.6 ms is 230% of the 42.0 ms timed region (budget 20%) |
| masked_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | masked_softmax_contiguous_axis_f64_n1048576 untimed 100.8 ms is 181% of the 55.7 ms timed region (budget 20%) |
| masked_softmax_strided_axis_f64_n1048576 | tenferro-cuda-direct | masked_softmax_strided_axis_f64_n1048576 untimed 102.9 ms is 188% of the 54.6 ms timed region (budget 20%) |
| masked_log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | masked_log_softmax_contiguous_axis_f64_n1048576 untimed 72.1 ms is 131% of the 55.0 ms timed region (budget 20%) |
| masked_log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-direct | masked_log_softmax_strided_axis_f64_n1048576 untimed 81.9 ms is 153% of the 53.7 ms timed region (budget 20%) |
| layer_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | layer_norm_contiguous_axis_f64_n1048576 untimed 104.7 ms is 269% of the 38.9 ms timed region (budget 20%) |
| layer_norm_strided_axis_f64_n1048576 | tenferro-cuda-direct | layer_norm_strided_axis_f64_n1048576 untimed 105.0 ms is 270% of the 38.8 ms timed region (budget 20%) |
| rms_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | rms_norm_contiguous_axis_f64_n1048576 untimed 103.5 ms is 500% of the 20.7 ms timed region (budget 20%) |
| rms_norm_strided_axis_f64_n1048576 | tenferro-cuda-direct | rms_norm_strided_axis_f64_n1048576 untimed 106.1 ms is 505% of the 21.0 ms timed region (budget 20%) |
| sigmoid_f64_n1048576 | tenferro-cuda-eager | sigmoid_f64_n1048576 untimed 46623.5 ms is 1120079% of the 4.2 ms timed region (budget 20%) |
| silu_f64_n1048576 | tenferro-cuda-eager | silu_f64_n1048576 untimed 41.0 ms is 498% of the 8.2 ms timed region (budget 20%) |
| softplus_f64_n1048576 | tenferro-cuda-eager | softplus_f64_n1048576 untimed 31.4 ms is 231% of the 13.6 ms timed region (budget 20%) |
| gelu_f64_n1048576 | tenferro-cuda-eager | gelu_f64_n1048576 untimed 29.7 ms is 295% of the 10.1 ms timed region (budget 20%) |
| gelu_tanh_f64_n1048576 | tenferro-cuda-eager | gelu_tanh_f64_n1048576 untimed 25.1 ms is 332% of the 7.6 ms timed region (budget 20%) |
| softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | softmax_contiguous_axis_f64_n1048576 untimed 75.4 ms is 178% of the 42.5 ms timed region (budget 20%) |
| softmax_strided_axis_f64_n1048576 | tenferro-cuda-eager | softmax_strided_axis_f64_n1048576 untimed 68.0 ms is 166% of the 41.1 ms timed region (budget 20%) |
| log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | log_softmax_contiguous_axis_f64_n1048576 untimed 52.2 ms is 120% of the 43.5 ms timed region (budget 20%) |
| log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-eager | log_softmax_strided_axis_f64_n1048576 untimed 60.3 ms is 143% of the 42.1 ms timed region (budget 20%) |
| masked_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | masked_softmax_contiguous_axis_f64_n1048576 untimed 71.7 ms is 127% of the 56.4 ms timed region (budget 20%) |
| masked_softmax_strided_axis_f64_n1048576 | tenferro-cuda-eager | masked_softmax_strided_axis_f64_n1048576 untimed 68.5 ms is 124% of the 55.1 ms timed region (budget 20%) |
| masked_log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | masked_log_softmax_contiguous_axis_f64_n1048576 untimed 36.9 ms is 67% of the 55.0 ms timed region (budget 20%) |
| masked_log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-eager | masked_log_softmax_strided_axis_f64_n1048576 untimed 45.8 ms is 85% of the 53.7 ms timed region (budget 20%) |
| layer_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | layer_norm_contiguous_axis_f64_n1048576 untimed 69.0 ms is 178% of the 38.7 ms timed region (budget 20%) |
| layer_norm_strided_axis_f64_n1048576 | tenferro-cuda-eager | layer_norm_strided_axis_f64_n1048576 untimed 68.4 ms is 176% of the 38.9 ms timed region (budget 20%) |
| rms_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | rms_norm_contiguous_axis_f64_n1048576 untimed 65.8 ms is 317% of the 20.8 ms timed region (budget 20%) |
| rms_norm_strided_axis_f64_n1048576 | tenferro-cuda-eager | rms_norm_strided_axis_f64_n1048576 untimed 66.6 ms is 315% of the 21.1 ms timed region (budget 20%) |
| sigmoid_f64_n1048576 | tenferro-cuda-trace | sigmoid_f64_n1048576 untimed 249.6 ms is 1479% of the 16.9 ms timed region (budget 20%) |
| silu_f64_n1048576 | tenferro-cuda-trace | silu_f64_n1048576 untimed 89.1 ms is 250% of the 35.6 ms timed region (budget 20%) |
| softplus_f64_n1048576 | tenferro-cuda-trace | softplus_f64_n1048576 untimed 81.7 ms is 197% of the 41.5 ms timed region (budget 20%) |
| gelu_f64_n1048576 | tenferro-cuda-trace | gelu_f64_n1048576 untimed 81.2 ms is 151% of the 53.7 ms timed region (budget 20%) |
| gelu_tanh_f64_n1048576 | tenferro-cuda-trace | gelu_tanh_f64_n1048576 untimed 80.0 ms is 216% of the 37.1 ms timed region (budget 20%) |
| softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | softmax_contiguous_axis_f64_n1048576 untimed 135.3 ms is 419% of the 32.3 ms timed region (budget 20%) |
| softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | softmax_strided_axis_f64_n1048576 untimed 126.4 ms is 412% of the 30.7 ms timed region (budget 20%) |
| log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | log_softmax_contiguous_axis_f64_n1048576 untimed 99.2 ms is 304% of the 32.6 ms timed region (budget 20%) |
| log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | log_softmax_strided_axis_f64_n1048576 untimed 121.9 ms is 389% of the 31.4 ms timed region (budget 20%) |
| masked_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | masked_softmax_contiguous_axis_f64_n1048576 untimed 116.1 ms is 291% of the 39.9 ms timed region (budget 20%) |
| masked_softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | masked_softmax_strided_axis_f64_n1048576 untimed 115.8 ms is 304% of the 38.1 ms timed region (budget 20%) |
| masked_log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | masked_log_softmax_contiguous_axis_f64_n1048576 untimed 83.2 ms is 209% of the 39.8 ms timed region (budget 20%) |
| masked_log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | masked_log_softmax_strided_axis_f64_n1048576 untimed 91.1 ms is 239% of the 38.1 ms timed region (budget 20%) |
| layer_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | layer_norm_contiguous_axis_f64_n1048576 untimed 116.5 ms is 357% of the 32.6 ms timed region (budget 20%) |
| layer_norm_strided_axis_f64_n1048576 | tenferro-cuda-trace | layer_norm_strided_axis_f64_n1048576 untimed 115.3 ms is 368% of the 31.3 ms timed region (budget 20%) |
| rms_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | rms_norm_contiguous_axis_f64_n1048576 untimed 114.4 ms is 323% of the 35.4 ms timed region (budget 20%) |
| rms_norm_strided_axis_f64_n1048576 | tenferro-cuda-trace | rms_norm_strided_axis_f64_n1048576 untimed 116.5 ms is 334% of the 34.9 ms timed region (budget 20%) |
| sigmoid_f64_n1048576 | pytorch-cuda | sigmoid_f64_n1048576 untimed 37629.7 ms is 784105% of the 4.8 ms timed region (budget 20%) |
| silu_f64_n1048576 | pytorch-cuda | silu_f64_n1048576 untimed 176.3 ms is 3191% of the 5.5 ms timed region (budget 20%) |
| softplus_f64_n1048576 | pytorch-cuda | softplus_f64_n1048576 untimed 130.5 ms is 1056% of the 12.4 ms timed region (budget 20%) |
| gelu_f64_n1048576 | pytorch-cuda | gelu_f64_n1048576 untimed 152.4 ms is 2100% of the 7.3 ms timed region (budget 20%) |
| gelu_tanh_f64_n1048576 | pytorch-cuda | gelu_tanh_f64_n1048576 untimed 136.3 ms is 2954% of the 4.6 ms timed region (budget 20%) |
| softmax_contiguous_axis_f64_n1048576 | pytorch-cuda | softmax_contiguous_axis_f64_n1048576 untimed 149.2 ms is 1843% of the 8.1 ms timed region (budget 20%) |
| softmax_strided_axis_f64_n1048576 | pytorch-cuda | softmax_strided_axis_f64_n1048576 untimed 1078.2 ms is 2497% of the 43.2 ms timed region (budget 20%) |
| log_softmax_contiguous_axis_f64_n1048576 | pytorch-cuda | log_softmax_contiguous_axis_f64_n1048576 untimed 34947.4 ms is 540349% of the 6.5 ms timed region (budget 20%) |
| log_softmax_strided_axis_f64_n1048576 | pytorch-cuda | log_softmax_strided_axis_f64_n1048576 untimed 1671.2 ms is 2989% of the 55.9 ms timed region (budget 20%) |
| layer_norm_contiguous_axis_f64_n1048576 | pytorch-cuda | layer_norm_contiguous_axis_f64_n1048576 untimed 159.0 ms is 1077% of the 14.8 ms timed region (budget 20%) |
| layer_norm_strided_axis_f64_n1048576 | pytorch-cuda | layer_norm_strided_axis_f64_n1048576 untimed 107.0 ms is 459% of the 23.3 ms timed region (budget 20%) |
| rms_norm_contiguous_axis_f64_n1048576 | pytorch-cuda | rms_norm_contiguous_axis_f64_n1048576 untimed 145.4 ms is 990% of the 14.7 ms timed region (budget 20%) |
| rms_norm_strided_axis_f64_n1048576 | pytorch-cuda | rms_norm_strided_axis_f64_n1048576 untimed 101.1 ms is 435% of the 23.2 ms timed region (budget 20%) |
| sigmoid_f64_n1048576 | jax-cuda | sigmoid_f64_n1048576 untimed 574.1 ms is 2384% of the 24.1 ms timed region (budget 20%) |
| silu_f64_n1048576 | jax-cuda | silu_f64_n1048576 untimed 178.9 ms is 1164% of the 15.4 ms timed region (budget 20%) |
| softplus_f64_n1048576 | jax-cuda | softplus_f64_n1048576 untimed 192.6 ms is 1288% of the 15.0 ms timed region (budget 20%) |
| gelu_f64_n1048576 | jax-cuda | gelu_f64_n1048576 untimed 425.9 ms is 668% of the 63.7 ms timed region (budget 20%) |
| gelu_tanh_f64_n1048576 | jax-cuda | gelu_tanh_f64_n1048576 untimed 340.6 ms is 820% of the 41.6 ms timed region (budget 20%) |
| softmax_contiguous_axis_f64_n1048576 | jax-cuda | softmax_contiguous_axis_f64_n1048576 untimed 24321.8 ms is 68669% of the 35.4 ms timed region (budget 20%) |
| softmax_strided_axis_f64_n1048576 | jax-cuda | softmax_strided_axis_f64_n1048576 untimed 43896.5 ms is 113015% of the 38.8 ms timed region (budget 20%) |
| log_softmax_contiguous_axis_f64_n1048576 | jax-cuda | log_softmax_contiguous_axis_f64_n1048576 untimed 50987.8 ms is 327600% of the 15.6 ms timed region (budget 20%) |
| log_softmax_strided_axis_f64_n1048576 | jax-cuda | log_softmax_strided_axis_f64_n1048576 untimed 31116.2 ms is 163193% of the 19.1 ms timed region (budget 20%) |
| masked_softmax_contiguous_axis_f64_n1048576 | jax-cuda | masked_softmax_contiguous_axis_f64_n1048576 untimed 75850.6 ms is 194683% of the 39.0 ms timed region (budget 20%) |
| masked_softmax_strided_axis_f64_n1048576 | jax-cuda | masked_softmax_strided_axis_f64_n1048576 untimed 2225.9 ms is 5709% of the 39.0 ms timed region (budget 20%) |
| masked_log_softmax_contiguous_axis_f64_n1048576 | jax-cuda | masked_log_softmax_contiguous_axis_f64_n1048576 untimed 28983.8 ms is 137625% of the 21.1 ms timed region (budget 20%) |
| masked_log_softmax_strided_axis_f64_n1048576 | jax-cuda | masked_log_softmax_strided_axis_f64_n1048576 untimed 26459.2 ms is 102826% of the 25.7 ms timed region (budget 20%) |
| layer_norm_contiguous_axis_f64_n1048576 | jax-cuda | layer_norm_contiguous_axis_f64_n1048576 untimed 25066.3 ms is 46323% of the 54.1 ms timed region (budget 20%) |
| layer_norm_strided_axis_f64_n1048576 | jax-cuda | layer_norm_strided_axis_f64_n1048576 untimed 11513.4 ms is 21351% of the 53.9 ms timed region (budget 20%) |
