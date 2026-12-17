# gpu/nn: CUDA public API benchmark

Measured cells: **79**. Unsupported cells: **6**, including **0** numerically verified but timing-excluded cells. Historical cells: **24** (status `superseded`, excluded from the current counts above and listed under Superseded rows). Unsupported and historical cells do not count as measured coverage.

Logical traffic: this run measured a plain device copy of 67108864 bytes at **1422.1 GB/s** on this device. Every record carries the logical bytes the case must move per operation and the ratio of the case's implied rate to that copy rate, in the sampling table below. Logical bytes are the declared array sizes, not device DRAM traffic: a case whose operands stay in cache moves less DRAM than its arrays suggest, so a ratio above 1 is recorded, not rejected.

Raw run: `data/results/nvidia-gpu/gpu/nn/20261217_205658/`.

Isolated public APIs and explicit unsupported timing contracts. Issue 155.

This run compiled **5 NVRTC modules** in 1 of its arms, because the CUDA artifact cache started cold. The untimed wall of the cases that compiled is **0.7 s** of its 15.6 s of recorded case wall clock, and that wall also holds their fixture read, transfers and verification, so it is not a compile time.

Values are median (IQR) **µs per operation**. Samples time batches of declared operations plus device synchronization; retained output memory is limited to 256 MiB. Batch counts and raw durations are preserved in JSONL.

Cases marked † (**16** of 17) were sampled with a different number of operations per sample on different arms (see Ops/sample in the sampling table). Each value is still per operation, but the arms amortise launch and synchronization over different batch sizes, so a ratio between their columns is approximate and is not presented as a like-for-like comparison.

Setup, input transfers, library/plan initialization, JIT compilation, validation downloads and output destruction are outside timing. Intrinsic output allocation is inside timing; output-reuse rows instead use preallocated destinations across samples. Accumulating destinations are restored from prepared GPU seeds and synchronized before every batch clock, including initialization and calibration. Direct and eager each use one entered session across samples; direct FFT uses cached `FftExecutor`. JAX eager and compiled JIT are separate arms.

All measured output elements are checked against independently generated NumPy/SciPy reference results before and after sampling. Unsupported rows include unavailable APIs and APIs whose internal setup cannot be excluded; these are not performance measurements. Short batches limited by output memory remain identifiable in the sampling table.

The `tenferro-cuda-trace` arm traces, compiles, and prepares each operation graph once outside timing and times repeated steady-state execution on the caller-held CUDA engine; per-op CUDA kernel launch counts (`launches/op`) are measured on an untimed steady-state pass.

Axis-specific cases declare a `layout_class` (`contiguous_axis` or `strided_axis`) in both the case id and the Layout class column (`tenferro-benchmark#626`). Backends are paired by physical memory access pattern in their native layout (column-major `tenferro-*` vs row-major `pytorch-*`/`jax-*`), and both classes are reported as separate rows.

| Case | Layout class | tenferro-cuda-direct | tenferro-cuda-direct launches/op | tenferro-cuda-trace | tenferro-cuda-trace launches/op | pytorch-cuda | jax-cuda |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sigmoid_f64_n1048576 † | — | 16.916 (0.056) | 1 | 140.500 (0.376) | 8 | 10.071 (0.061) | 34.350 (0.239) |
| silu_f64_n1048576 † | — | 17.140 (0.036) | 1 | 150.141 (0.176) | 9 | 11.135 (0.063) | 34.304 (0.253) |
| softplus_f64_n1048576 | — | 28.278 (0.040) | 1 | 85.637 (0.164) | 7 | 25.601 (0.053) | 39.539 (0.897) |
| gelu_f64_n1048576 † | — | 20.931 (0.046) | 1 | 221.608 (1.325) | 8 | 15.066 (0.051) | 390.979 (8.403) |
| gelu_tanh_f64_n1048576 † | — | 15.701 (0.063) | 1 | 304.607 (0.429) | 13 | 9.495 (0.043) | 514.722 (5.254) |
| softmax_f64_n1048576 † | — | 90.839 (0.071) (superseded) | — | — | — | 16.503 (0.034) (superseded) | 308.466 (8.197) (superseded) |
| softmax_contiguous_axis_f64_n1048576 † | contiguous_axis | 89.971 (0.143) | 9 | 263.560 (0.483) | 13 | 16.450 (0.032) | 274.774 (34.338) |
| softmax_strided_axis_f64_n1048576 † | strided_axis | 86.611 (0.106) | 9 | 254.327 (0.428) | 13 | 1423.982 (1.000) | 309.466 (45.512) |
| log_softmax_f64_n1048576 | — | 92.765 (0.097) (superseded) | — | — | — | 12.878 (0.025) (superseded) | 38.714 (1.147) (superseded) |
| log_softmax_contiguous_axis_f64_n1048576 † | contiguous_axis | 91.750 (0.106) | 10 | 268.229 (1.006) | 14 | 13.019 (0.043) | 33.029 (0.242) |
| log_softmax_strided_axis_f64_n1048576 † | strided_axis | 88.862 (0.101) | 10 | 258.641 (0.486) | 14 | 908.587 (0.466) | 41.272 (0.294) |
| masked_softmax_f64_n1048576 † | — | 116.282 (0.123) (superseded) | — | — | — | unsupported (superseded) | 530.866 (11.516) (superseded) |
| masked_softmax_contiguous_axis_f64_n1048576 † | contiguous_axis | 117.907 (0.154) | 10 | 325.976 (0.972) | 15 | unsupported | 398.660 (4.900) |
| masked_softmax_strided_axis_f64_n1048576 † | strided_axis | 114.895 (0.142) | 10 | 313.389 (0.549) | 15 | unsupported | 492.222 (3.200) |
| masked_log_softmax_f64_n1048576 | — | 114.346 (0.149) (superseded) | — | — | — | unsupported (superseded) | 39.287 (1.342) (superseded) |
| masked_log_softmax_contiguous_axis_f64_n1048576 † | contiguous_axis | 115.995 (0.103) | 11 | 329.086 (1.204) | 16 | unsupported | 34.428 (6.003) |
| masked_log_softmax_strided_axis_f64_n1048576 † | strided_axis | 112.834 (0.082) | 11 | 316.593 (0.459) | 16 | unsupported | 51.901 (0.091) |
| layer_norm_f64_n1048576 | — | 87.836 (0.101) (superseded) | — | — | — | 30.616 (0.047) (superseded) | 103.348 (4.837) (superseded) |
| layer_norm_contiguous_axis_f64_n1048576 † | contiguous_axis | 81.684 (0.186) | 10 | 273.509 (0.791) | 15 | 30.770 (0.048) | 65.229 (5.437) |
| layer_norm_strided_axis_f64_n1048576 † | strided_axis | 81.066 (0.045) | 10 | 263.256 (0.596) | 15 | 47.979 (0.070) | 67.203 (0.243) |
| rms_norm_f64_n1048576 | — | 48.772 (0.076) (superseded) | — | — | — | 30.500 (0.063) (superseded) | unsupported (superseded) |
| rms_norm_contiguous_axis_f64_n1048576 † | contiguous_axis | 43.502 (0.045) | 6 | 153.226 (2.551) | 9 | 30.761 (0.056) | unsupported |
| rms_norm_strided_axis_f64_n1048576 † | strided_axis | 44.342 (0.069) | 6 | 152.739 (0.682) | 9 | 47.831 (0.065) | unsupported |

## API-inclusive eager results

These values include eager dispatch through the `EagerTensor` API and any AD bookkeeping or output wrapping performed by the call.

| Case | Layout class | tenferro-cuda-eager | tenferro-cuda-eager launches/op |
| --- | --- | ---: | ---: |
| sigmoid_f64_n1048576 † | — | 16.900 (0.064) | 1 |
| silu_f64_n1048576 † | — | 17.129 (0.052) | 1 |
| softplus_f64_n1048576 | — | 28.245 (0.063) | 1 |
| gelu_f64_n1048576 † | — | 20.921 (0.048) | 1 |
| gelu_tanh_f64_n1048576 † | — | 15.717 (0.051) | 1 |
| softmax_f64_n1048576 † | — | 90.999 (0.090) (superseded) | — |
| softmax_contiguous_axis_f64_n1048576 † | contiguous_axis | 89.632 (0.156) | 9 |
| softmax_strided_axis_f64_n1048576 † | strided_axis | 86.199 (0.132) | 9 |
| log_softmax_f64_n1048576 | — | 92.682 (0.106) (superseded) | — |
| log_softmax_contiguous_axis_f64_n1048576 † | contiguous_axis | 91.664 (0.148) | 10 |
| log_softmax_strided_axis_f64_n1048576 † | strided_axis | 88.712 (0.176) | 10 |
| masked_softmax_f64_n1048576 † | — | 116.732 (0.137) (superseded) | — |
| masked_softmax_contiguous_axis_f64_n1048576 † | contiguous_axis | 117.771 (0.096) | 10 |
| masked_softmax_strided_axis_f64_n1048576 † | strided_axis | 114.856 (0.072) | 10 |
| masked_log_softmax_f64_n1048576 | — | 114.632 (0.096) (superseded) | — |
| masked_log_softmax_contiguous_axis_f64_n1048576 † | contiguous_axis | 115.590 (0.178) | 11 |
| masked_log_softmax_strided_axis_f64_n1048576 † | strided_axis | 112.612 (0.096) | 11 |
| layer_norm_f64_n1048576 | — | 87.597 (0.173) (superseded) | — |
| layer_norm_contiguous_axis_f64_n1048576 † | contiguous_axis | 81.637 (0.168) | 10 |
| layer_norm_strided_axis_f64_n1048576 † | strided_axis | 81.378 (0.073) | 10 |
| rms_norm_f64_n1048576 | — | 48.623 (0.117) (superseded) | — |
| rms_norm_contiguous_axis_f64_n1048576 † | contiguous_axis | 43.712 (0.071) | 6 |
| rms_norm_strided_axis_f64_n1048576 † | strided_axis | 44.681 (0.087) | 6 |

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
| gelu_f64_n1048576 | jax-cuda | 8 | 15 | 3.128 | 16777216 | 0.030 | 4.81e-08 |
| gelu_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.482 | 16777216 | 0.783 | 4.899e-08 |
| gelu_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.670 | 16777216 | 0.564 | 4.899e-08 |
| gelu_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.669 | 16777216 | 0.564 | 4.899e-08 |
| gelu_f64_n1048576 | tenferro-cuda-trace | 16 | 15 | 3.546 | 16777216 | 0.053 | 4.899e-08 |
| gelu_tanh_f64_n1048576 | jax-cuda | 4 | 15 | 2.059 | 16777216 | 0.023 | 4.349e-08 |
| gelu_tanh_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.304 | 16777216 | 1.242 | 4.349e-08 |
| gelu_tanh_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.502 | 16777216 | 0.751 | 4.349e-08 |
| gelu_tanh_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.503 | 16777216 | 0.751 | 4.349e-08 |
| gelu_tanh_f64_n1048576 | tenferro-cuda-trace | 8 | 15 | 2.437 | 16777216 | 0.039 | 4.349e-08 |
| layer_norm_contiguous_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.087 | 16777216 | 0.181 | 3.398e-07 |
| layer_norm_contiguous_axis_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.985 | 16777216 | 0.383 | 3.138e-07 |
| layer_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 2.614 | 16777216 | 0.144 | 2.598e-07 |
| layer_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 2.612 | 16777216 | 0.145 | 2.598e-07 |
| layer_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 8 | 15 | 2.188 | 16777216 | 0.043 | 2.598e-07 |
| layer_norm_strided_axis_f64_n1048576 | jax-cuda | 32 | 15 | 2.151 | 16777216 | 0.176 | 9.901e-07 |
| layer_norm_strided_axis_f64_n1048576 | pytorch-cuda | 32 | 15 | 1.535 | 16777216 | 0.246 | 9.901e-07 |
| layer_norm_strided_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 2.594 | 16777216 | 0.146 | 9.901e-07 |
| layer_norm_strided_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 2.604 | 16777216 | 0.145 | 9.901e-07 |
| layer_norm_strided_axis_f64_n1048576 | tenferro-cuda-trace | 8 | 15 | 2.106 | 16777216 | 0.045 | 9.901e-07 |
| log_softmax_contiguous_axis_f64_n1048576 | jax-cuda | 32 | 15 | 1.057 | 16777216 | 0.357 | 2.377e-07 |
| log_softmax_contiguous_axis_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.417 | 16777216 | 0.906 | 2.377e-07 |
| log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 2.936 | 16777216 | 0.129 | 2.376e-07 |
| log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 2.933 | 16777216 | 0.129 | 2.376e-07 |
| log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 8 | 15 | 2.146 | 16777216 | 0.044 | 2.376e-07 |
| log_softmax_strided_axis_f64_n1048576 | jax-cuda | 32 | 15 | 1.321 | 16777216 | 0.286 | 2.377e-07 |
| log_softmax_strided_axis_f64_n1048576 | pytorch-cuda | 4 | 15 | 3.634 | 16777216 | 0.013 | 0 |
| log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 2.844 | 16777216 | 0.133 | 2.377e-07 |
| log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 2.839 | 16777216 | 0.133 | 2.377e-07 |
| log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | 8 | 15 | 2.069 | 16777216 | 0.046 | 2.377e-07 |
| masked_log_softmax_contiguous_axis_f64_n1048576 | jax-cuda | 32 | 15 | 1.102 | 17825792 | 0.364 | 2.489e-07 |
| masked_log_softmax_contiguous_axis_f64_n1048576 | pytorch-cuda | — | — | — | 17825792 | unavailable | No equivalent stable single PyTorch public masked-softmax operation; masked_fill plus softmax would change the operation contract. |
| masked_log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 3.712 | 17825792 | 0.108 | 2.489e-07 |
| masked_log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 3.699 | 17825792 | 0.108 | 2.489e-07 |
| masked_log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 8 | 15 | 2.633 | 17825792 | 0.038 | 2.489e-07 |
| masked_log_softmax_strided_axis_f64_n1048576 | jax-cuda | 32 | 15 | 1.661 | 17825792 | 0.242 | 2.49e-07 |
| masked_log_softmax_strided_axis_f64_n1048576 | pytorch-cuda | — | — | — | 17825792 | unavailable | No equivalent stable single PyTorch public masked-softmax operation; masked_fill plus softmax would change the operation contract. |
| masked_log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 3.611 | 17825792 | 0.111 | 4.959e-07 |
| masked_log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 3.604 | 17825792 | 0.111 | 4.959e-07 |
| masked_log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | 8 | 15 | 2.533 | 17825792 | 0.040 | 4.959e-07 |
| masked_softmax_contiguous_axis_f64_n1048576 | jax-cuda | 8 | 15 | 3.189 | 17825792 | 0.031 | 8.659e-10 |
| masked_softmax_contiguous_axis_f64_n1048576 | pytorch-cuda | — | — | — | 17825792 | unavailable | No equivalent stable single PyTorch public masked-softmax operation; masked_fill plus softmax would change the operation contract. |
| masked_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 3.773 | 17825792 | 0.106 | 8.659e-10 |
| masked_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 3.769 | 17825792 | 0.106 | 8.659e-10 |
| masked_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 8 | 15 | 2.608 | 17825792 | 0.038 | 8.659e-10 |
| masked_softmax_strided_axis_f64_n1048576 | jax-cuda | 8 | 15 | 3.938 | 17825792 | 0.025 | 3.895e-09 |
| masked_softmax_strided_axis_f64_n1048576 | pytorch-cuda | — | — | — | 17825792 | unavailable | No equivalent stable single PyTorch public masked-softmax operation; masked_fill plus softmax would change the operation contract. |
| masked_softmax_strided_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 3.677 | 17825792 | 0.109 | 4.328e-09 |
| masked_softmax_strided_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 3.675 | 17825792 | 0.109 | 4.328e-09 |
| masked_softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | 8 | 15 | 2.507 | 17825792 | 0.040 | 4.328e-09 |
| rms_norm_contiguous_axis_f64_n1048576 | jax-cuda | — | — | — | 16777216 | unavailable | No equivalent single public JAX RMS-normalization operation; a composition is not timed as the missing API. |
| rms_norm_contiguous_axis_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.984 | 16777216 | 0.384 | 2.654e-07 |
| rms_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 1.392 | 16777216 | 0.271 | 2.64e-07 |
| rms_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 1.399 | 16777216 | 0.270 | 2.64e-07 |
| rms_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 16 | 15 | 2.452 | 16777216 | 0.077 | 2.64e-07 |
| rms_norm_strided_axis_f64_n1048576 | jax-cuda | — | — | — | 16777216 | unavailable | No equivalent single public JAX RMS-normalization operation; a composition is not timed as the missing API. |
| rms_norm_strided_axis_f64_n1048576 | pytorch-cuda | 32 | 15 | 1.531 | 16777216 | 0.247 | 1.022e-06 |
| rms_norm_strided_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 1.419 | 16777216 | 0.266 | 1.097e-06 |
| rms_norm_strided_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 1.430 | 16777216 | 0.264 | 1.097e-06 |
| rms_norm_strided_axis_f64_n1048576 | tenferro-cuda-trace | 16 | 15 | 2.444 | 16777216 | 0.077 | 1.097e-06 |
| sigmoid_f64_n1048576 | jax-cuda | 32 | 15 | 1.099 | 16777216 | 0.343 | 7.964e-08 |
| sigmoid_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.322 | 16777216 | 1.171 | 7.964e-08 |
| sigmoid_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.541 | 16777216 | 0.697 | 8.044e-08 |
| sigmoid_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.541 | 16777216 | 0.698 | 8.044e-08 |
| sigmoid_f64_n1048576 | tenferro-cuda-trace | 16 | 15 | 2.248 | 16777216 | 0.084 | 8.044e-08 |
| silu_f64_n1048576 | jax-cuda | 32 | 15 | 1.098 | 16777216 | 0.344 | 4.848e-08 |
| silu_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.356 | 16777216 | 1.060 | 4.848e-08 |
| silu_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.548 | 16777216 | 0.688 | 4.912e-08 |
| silu_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.548 | 16777216 | 0.689 | 4.912e-08 |
| silu_f64_n1048576 | tenferro-cuda-trace | 16 | 15 | 2.402 | 16777216 | 0.079 | 4.912e-08 |
| softmax_contiguous_axis_f64_n1048576 | jax-cuda | 8 | 15 | 2.198 | 16777216 | 0.043 | 6.499e-10 |
| softmax_contiguous_axis_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.526 | 16777216 | 0.717 | 8.661e-10 |
| softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 2.879 | 16777216 | 0.131 | 8.661e-10 |
| softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 2.868 | 16777216 | 0.132 | 8.661e-10 |
| softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | 8 | 15 | 2.108 | 16777216 | 0.045 | 8.661e-10 |
| softmax_strided_axis_f64_n1048576 | jax-cuda | 8 | 15 | 2.476 | 16777216 | 0.038 | 2.598e-09 |
| softmax_strided_axis_f64_n1048576 | pytorch-cuda | 2 | 15 | 2.848 | 16777216 | 0.008 | 4.333e-10 |
| softmax_strided_axis_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 2.772 | 16777216 | 0.136 | 3.032e-09 |
| softmax_strided_axis_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 2.758 | 16777216 | 0.137 | 3.032e-09 |
| softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | 8 | 15 | 2.035 | 16777216 | 0.046 | 3.032e-09 |
| softplus_f64_n1048576 | jax-cuda | 32 | 15 | 1.265 | 16777216 | 0.298 | 1.467e-07 |
| softplus_f64_n1048576 | pytorch-cuda | 32 | 15 | 0.819 | 16777216 | 0.461 | 1.467e-07 |
| softplus_f64_n1048576 | tenferro-cuda-direct | 32 | 15 | 0.905 | 16777216 | 0.417 | 1.467e-07 |
| softplus_f64_n1048576 | tenferro-cuda-eager | 32 | 15 | 0.904 | 16777216 | 0.418 | 1.467e-07 |
| softplus_f64_n1048576 | tenferro-cuda-trace | 32 | 15 | 2.740 | 16777216 | 0.138 | 1.467e-07 |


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
suite_file: /home/shinaoka/work/p43.3/tenferro-benchmark/data/results/nvidia-gpu/gpu/routine_selection/20261217_205658/gpu_nn.yaml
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
  - 0.093373
  - 0.094193
  - 0.096323
  - 0.094783
  - 0.092753
  - 0.097434
  - 0.094153
  - 0.094383
  - 0.095423
  - 0.094833
  - 0.092783
  - 0.094794
  - 0.093843
  - 0.094383
  - 0.094553
  median_ms: 0.094383
  bytes_per_second: 1422054056344.8928
  torch_version: 2.11.0+cu128
  cuda_version: '12.8'
  timestamp: '2026-12-17T21:00:35.219495+00:00'
gpu_assignment:
  role: benchmark
  physical_device_index: 0
  device_uuid: GPU-530977e1-4968-9283-4129-9fbec3e66542
  cuda_visible_devices: GPU-530977e1-4968-9283-4129-9fbec3e66542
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
    /home/shinaoka/work/p43.3/tenferro-benchmark/scripts/benchmark_gpu_public_api.py: cc2ff6a800ce0a232d944dcbafedf2f9c4e42f1c8638657bbb8d4100ca67480d
    /home/shinaoka/work/p43.3/tenferro-benchmark/scripts/gpu_public_api_ops.py: b6f23e5407b1305bbf6bc5ec651dadc0106c99d6bd7adb59399ab638b61ce36e
    scripts/run_gpu_public_api.sh: b6e863eb405813766614d960a06b65d7469886a3c047519654ba8a27f66b3662
    data/results/nvidia-gpu/gpu/nn/20261217_205658/fixtures/manifest.json: 70696ce1f22a68ab2a1c3667be396f9dd0c5a934208926d77ed850a2927d321a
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
        finished_at: '2026-12-17T21:00:56Z'
      pytorch-cuda:
        arm: pytorch-cuda
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-17T21:00:49Z'
      tenferro-cuda-direct:
        arm: tenferro-cuda-direct
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-17T21:00:39Z'
      tenferro-cuda-eager:
        arm: tenferro-cuda-eager
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-17T21:00:42Z'
      tenferro-cuda-trace:
        arm: tenferro-cuda-trace
        status: disabled
        reason: 'GPU_BENCH_CPU_SELECT is not 1: the arm runs on the allocation unpinned'
        exit_code: 0
        finished_at: '2026-12-17T21:00:45Z'
  compile:
    case_wall_seconds: 15.553
    compiling_processes: 1
    modules_compiled: 5
    compile_time_ms: null
    compile_time_scope: 'not measured: no compile interval was recorded; `compile_modules`
      counts the NVRTC modules and the untimed wall is the case wall'
    untimed_wall_seconds: 0.671
  qualification_note: CPU-side measurement qualification is not claimed — this is GPU-side timing; treat as in O-070.
```

## Untimed work over the recorded budget

Each row records the wall clock it spent outside its timed region. These cases spent more than the recorded budget ratio (0.2) there. The threshold has no measured basis, so this is a recorded warning: it does not change a cell, its acceptance or the exit status of the run.

| Case | Backend | Warning |
| --- | --- | --- |
| sigmoid_f64_n1048576 | tenferro-cuda-direct | sigmoid_f64_n1048576 untimed 196.8 ms is 2422% of the 8.1 ms timed region (budget 20%) |
| silu_f64_n1048576 | tenferro-cuda-direct | silu_f64_n1048576 untimed 125.3 ms is 1523% of the 8.2 ms timed region (budget 20%) |
| softplus_f64_n1048576 | tenferro-cuda-direct | softplus_f64_n1048576 untimed 131.0 ms is 965% of the 13.6 ms timed region (budget 20%) |
| gelu_f64_n1048576 | tenferro-cuda-direct | gelu_f64_n1048576 untimed 112.1 ms is 1116% of the 10.0 ms timed region (budget 20%) |
| gelu_tanh_f64_n1048576 | tenferro-cuda-direct | gelu_tanh_f64_n1048576 untimed 105.6 ms is 1400% of the 7.5 ms timed region (budget 20%) |
| softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | softmax_contiguous_axis_f64_n1048576 untimed 129.3 ms is 299% of the 43.3 ms timed region (budget 20%) |
| softmax_strided_axis_f64_n1048576 | tenferro-cuda-direct | softmax_strided_axis_f64_n1048576 untimed 124.1 ms is 299% of the 41.6 ms timed region (budget 20%) |
| log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | log_softmax_contiguous_axis_f64_n1048576 untimed 102.5 ms is 233% of the 44.0 ms timed region (budget 20%) |
| log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-direct | log_softmax_strided_axis_f64_n1048576 untimed 111.6 ms is 262% of the 42.6 ms timed region (budget 20%) |
| masked_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | masked_softmax_contiguous_axis_f64_n1048576 untimed 114.3 ms is 202% of the 56.7 ms timed region (budget 20%) |
| masked_softmax_strided_axis_f64_n1048576 | tenferro-cuda-direct | masked_softmax_strided_axis_f64_n1048576 untimed 121.5 ms is 220% of the 55.2 ms timed region (budget 20%) |
| masked_log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | masked_log_softmax_contiguous_axis_f64_n1048576 untimed 84.3 ms is 151% of the 55.7 ms timed region (budget 20%) |
| masked_log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-direct | masked_log_softmax_strided_axis_f64_n1048576 untimed 96.1 ms is 177% of the 54.2 ms timed region (budget 20%) |
| layer_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | layer_norm_contiguous_axis_f64_n1048576 untimed 119.9 ms is 306% of the 39.2 ms timed region (budget 20%) |
| layer_norm_strided_axis_f64_n1048576 | tenferro-cuda-direct | layer_norm_strided_axis_f64_n1048576 untimed 121.5 ms is 312% of the 39.0 ms timed region (budget 20%) |
| rms_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-direct | rms_norm_contiguous_axis_f64_n1048576 untimed 115.3 ms is 552% of the 20.9 ms timed region (budget 20%) |
| rms_norm_strided_axis_f64_n1048576 | tenferro-cuda-direct | rms_norm_strided_axis_f64_n1048576 untimed 120.3 ms is 565% of the 21.3 ms timed region (budget 20%) |
| sigmoid_f64_n1048576 | tenferro-cuda-eager | sigmoid_f64_n1048576 untimed 143.7 ms is 1772% of the 8.1 ms timed region (budget 20%) |
| silu_f64_n1048576 | tenferro-cuda-eager | silu_f64_n1048576 untimed 87.1 ms is 1060% of the 8.2 ms timed region (budget 20%) |
| softplus_f64_n1048576 | tenferro-cuda-eager | softplus_f64_n1048576 untimed 81.6 ms is 601% of the 13.6 ms timed region (budget 20%) |
| gelu_f64_n1048576 | tenferro-cuda-eager | gelu_f64_n1048576 untimed 79.2 ms is 789% of the 10.0 ms timed region (budget 20%) |
| gelu_tanh_f64_n1048576 | tenferro-cuda-eager | gelu_tanh_f64_n1048576 untimed 72.1 ms is 942% of the 7.6 ms timed region (budget 20%) |
| softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | softmax_contiguous_axis_f64_n1048576 untimed 131.1 ms is 304% of the 43.1 ms timed region (budget 20%) |
| softmax_strided_axis_f64_n1048576 | tenferro-cuda-eager | softmax_strided_axis_f64_n1048576 untimed 125.5 ms is 303% of the 41.4 ms timed region (budget 20%) |
| log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | log_softmax_contiguous_axis_f64_n1048576 untimed 101.5 ms is 231% of the 44.0 ms timed region (budget 20%) |
| log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-eager | log_softmax_strided_axis_f64_n1048576 untimed 111.8 ms is 263% of the 42.6 ms timed region (budget 20%) |
| masked_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | masked_softmax_contiguous_axis_f64_n1048576 untimed 120.2 ms is 212% of the 56.6 ms timed region (budget 20%) |
| masked_softmax_strided_axis_f64_n1048576 | tenferro-cuda-eager | masked_softmax_strided_axis_f64_n1048576 untimed 121.1 ms is 219% of the 55.2 ms timed region (budget 20%) |
| masked_log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | masked_log_softmax_contiguous_axis_f64_n1048576 untimed 84.8 ms is 153% of the 55.5 ms timed region (budget 20%) |
| masked_log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-eager | masked_log_softmax_strided_axis_f64_n1048576 untimed 96.1 ms is 178% of the 54.1 ms timed region (budget 20%) |
| layer_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | layer_norm_contiguous_axis_f64_n1048576 untimed 119.6 ms is 305% of the 39.2 ms timed region (budget 20%) |
| layer_norm_strided_axis_f64_n1048576 | tenferro-cuda-eager | layer_norm_strided_axis_f64_n1048576 untimed 121.4 ms is 310% of the 39.2 ms timed region (budget 20%) |
| rms_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-eager | rms_norm_contiguous_axis_f64_n1048576 untimed 115.4 ms is 550% of the 21.0 ms timed region (budget 20%) |
| rms_norm_strided_axis_f64_n1048576 | tenferro-cuda-eager | rms_norm_strided_axis_f64_n1048576 untimed 119.7 ms is 558% of the 21.4 ms timed region (budget 20%) |
| sigmoid_f64_n1048576 | tenferro-cuda-trace | sigmoid_f64_n1048576 untimed 152.1 ms is 450% of the 33.8 ms timed region (budget 20%) |
| silu_f64_n1048576 | tenferro-cuda-trace | silu_f64_n1048576 untimed 89.8 ms is 249% of the 36.0 ms timed region (budget 20%) |
| softplus_f64_n1048576 | tenferro-cuda-trace | softplus_f64_n1048576 untimed 88.1 ms is 214% of the 41.1 ms timed region (budget 20%) |
| gelu_f64_n1048576 | tenferro-cuda-trace | gelu_f64_n1048576 untimed 86.3 ms is 162% of the 53.4 ms timed region (budget 20%) |
| gelu_tanh_f64_n1048576 | tenferro-cuda-trace | gelu_tanh_f64_n1048576 untimed 76.8 ms is 210% of the 36.6 ms timed region (budget 20%) |
| softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | softmax_contiguous_axis_f64_n1048576 untimed 121.4 ms is 384% of the 31.6 ms timed region (budget 20%) |
| softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | softmax_strided_axis_f64_n1048576 untimed 121.4 ms is 397% of the 30.5 ms timed region (budget 20%) |
| log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | log_softmax_contiguous_axis_f64_n1048576 untimed 99.3 ms is 308% of the 32.2 ms timed region (budget 20%) |
| log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | log_softmax_strided_axis_f64_n1048576 untimed 110.5 ms is 356% of the 31.0 ms timed region (budget 20%) |
| masked_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | masked_softmax_contiguous_axis_f64_n1048576 untimed 111.9 ms is 286% of the 39.1 ms timed region (budget 20%) |
| masked_softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | masked_softmax_strided_axis_f64_n1048576 untimed 118.9 ms is 316% of the 37.6 ms timed region (budget 20%) |
| masked_log_softmax_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | masked_log_softmax_contiguous_axis_f64_n1048576 untimed 82.2 ms is 208% of the 39.5 ms timed region (budget 20%) |
| masked_log_softmax_strided_axis_f64_n1048576 | tenferro-cuda-trace | masked_log_softmax_strided_axis_f64_n1048576 untimed 94.8 ms is 250% of the 38.0 ms timed region (budget 20%) |
| layer_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | layer_norm_contiguous_axis_f64_n1048576 untimed 136.5 ms is 415% of the 32.9 ms timed region (budget 20%) |
| layer_norm_strided_axis_f64_n1048576 | tenferro-cuda-trace | layer_norm_strided_axis_f64_n1048576 untimed 139.4 ms is 442% of the 31.6 ms timed region (budget 20%) |
| rms_norm_contiguous_axis_f64_n1048576 | tenferro-cuda-trace | rms_norm_contiguous_axis_f64_n1048576 untimed 121.6 ms is 330% of the 36.8 ms timed region (budget 20%) |
| rms_norm_strided_axis_f64_n1048576 | tenferro-cuda-trace | rms_norm_strided_axis_f64_n1048576 untimed 135.3 ms is 369% of the 36.6 ms timed region (budget 20%) |
| sigmoid_f64_n1048576 | pytorch-cuda | sigmoid_f64_n1048576 untimed 389.3 ms is 8043% of the 4.8 ms timed region (budget 20%) |
| silu_f64_n1048576 | pytorch-cuda | silu_f64_n1048576 untimed 155.1 ms is 2896% of the 5.4 ms timed region (budget 20%) |
| softplus_f64_n1048576 | pytorch-cuda | softplus_f64_n1048576 untimed 138.2 ms is 1116% of the 12.4 ms timed region (budget 20%) |
| gelu_f64_n1048576 | pytorch-cuda | gelu_f64_n1048576 untimed 150.9 ms is 2085% of the 7.2 ms timed region (budget 20%) |
| gelu_tanh_f64_n1048576 | pytorch-cuda | gelu_tanh_f64_n1048576 untimed 143.5 ms is 3143% of the 4.6 ms timed region (budget 20%) |
| softmax_contiguous_axis_f64_n1048576 | pytorch-cuda | softmax_contiguous_axis_f64_n1048576 untimed 139.5 ms is 1766% of the 7.9 ms timed region (budget 20%) |
| softmax_strided_axis_f64_n1048576 | pytorch-cuda | softmax_strided_axis_f64_n1048576 untimed 132.8 ms is 311% of the 42.7 ms timed region (budget 20%) |
| log_softmax_contiguous_axis_f64_n1048576 | pytorch-cuda | log_softmax_contiguous_axis_f64_n1048576 untimed 117.1 ms is 1875% of the 6.2 ms timed region (budget 20%) |
| log_softmax_strided_axis_f64_n1048576 | pytorch-cuda | log_softmax_strided_axis_f64_n1048576 untimed 133.7 ms is 245% of the 54.5 ms timed region (budget 20%) |
| layer_norm_contiguous_axis_f64_n1048576 | pytorch-cuda | layer_norm_contiguous_axis_f64_n1048576 untimed 137.4 ms is 930% of the 14.8 ms timed region (budget 20%) |
| layer_norm_strided_axis_f64_n1048576 | pytorch-cuda | layer_norm_strided_axis_f64_n1048576 untimed 77.8 ms is 338% of the 23.0 ms timed region (budget 20%) |
| rms_norm_contiguous_axis_f64_n1048576 | pytorch-cuda | rms_norm_contiguous_axis_f64_n1048576 untimed 131.3 ms is 890% of the 14.8 ms timed region (budget 20%) |
| rms_norm_strided_axis_f64_n1048576 | pytorch-cuda | rms_norm_strided_axis_f64_n1048576 untimed 67.7 ms is 295% of the 23.0 ms timed region (budget 20%) |
| sigmoid_f64_n1048576 | jax-cuda | sigmoid_f64_n1048576 untimed 598.9 ms is 3638% of the 16.5 ms timed region (budget 20%) |
| silu_f64_n1048576 | jax-cuda | silu_f64_n1048576 untimed 185.9 ms is 1133% of the 16.4 ms timed region (budget 20%) |
| softplus_f64_n1048576 | jax-cuda | softplus_f64_n1048576 untimed 217.1 ms is 1169% of the 18.6 ms timed region (budget 20%) |
| gelu_f64_n1048576 | jax-cuda | gelu_f64_n1048576 untimed 397.6 ms is 836% of the 47.5 ms timed region (budget 20%) |
| gelu_tanh_f64_n1048576 | jax-cuda | gelu_tanh_f64_n1048576 untimed 304.8 ms is 987% of the 30.9 ms timed region (budget 20%) |
| softmax_contiguous_axis_f64_n1048576 | jax-cuda | softmax_contiguous_axis_f64_n1048576 untimed 661.2 ms is 1956% of the 33.8 ms timed region (budget 20%) |
| softmax_strided_axis_f64_n1048576 | jax-cuda | softmax_strided_axis_f64_n1048576 untimed 508.0 ms is 1437% of the 35.3 ms timed region (budget 20%) |
| log_softmax_contiguous_axis_f64_n1048576 | jax-cuda | log_softmax_contiguous_axis_f64_n1048576 untimed 248.0 ms is 1549% of the 16.0 ms timed region (budget 20%) |
| log_softmax_strided_axis_f64_n1048576 | jax-cuda | log_softmax_strided_axis_f64_n1048576 untimed 473.9 ms is 2386% of the 19.9 ms timed region (budget 20%) |
| masked_softmax_contiguous_axis_f64_n1048576 | jax-cuda | masked_softmax_contiguous_axis_f64_n1048576 untimed 475.0 ms is 988% of the 48.1 ms timed region (budget 20%) |
| masked_softmax_strided_axis_f64_n1048576 | jax-cuda | masked_softmax_strided_axis_f64_n1048576 untimed 329.8 ms is 559% of the 59.0 ms timed region (budget 20%) |
| masked_log_softmax_contiguous_axis_f64_n1048576 | jax-cuda | masked_log_softmax_contiguous_axis_f64_n1048576 untimed 277.8 ms is 1586% of the 17.5 ms timed region (budget 20%) |
| masked_log_softmax_strided_axis_f64_n1048576 | jax-cuda | masked_log_softmax_strided_axis_f64_n1048576 untimed 291.0 ms is 1168% of the 24.9 ms timed region (budget 20%) |
| layer_norm_contiguous_axis_f64_n1048576 | jax-cuda | layer_norm_contiguous_axis_f64_n1048576 untimed 203.1 ms is 626% of the 32.5 ms timed region (budget 20%) |
| layer_norm_strided_axis_f64_n1048576 | jax-cuda | layer_norm_strided_axis_f64_n1048576 untimed 305.7 ms is 933% of the 32.8 ms timed region (budget 20%) |
