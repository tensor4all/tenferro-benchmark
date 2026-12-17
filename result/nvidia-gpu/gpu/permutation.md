# GPU Permutation Benchmark Results

- Target profile: `nvidia-gpu`
- Suite: `gpu/permutation`
- Suite file: `benchmarks/gpu/permutation.yaml`
- Timestamp: `2026-12-17T20:56:58+00:00`
- tenferro-rs commit: `6ce8cc43bf5d78624d900c767fea7bc15be56bca`

## GPU Information

- Device: `cuda:0`
- Name: `NVIDIA A100 80GB PCIe`
- UUID: `GPU-530977e1-4968-9283-4129-9fbec3e66542`
- Memory: `80 GiB`
- Driver version: `580.178.04`
- CUDA version: `13.0`
- CUDA runtime: `12.8`
- cuDNN version: `91900`
- Container: `devcontainer`
- CUDA toolkit: `unknown`
- CUDA toolkit root: `/opt/tenferro-benchmark-ci/cuda`
- cuTENSOR version: `2.2.0`
- cuSOLVER version: `11.7.3`

`tenferro-cuda-transpose` is the eager `TensorStructural::transpose` op on `CudaBackend` (compact col-major input only); `tenferro-cuda-to-contiguous` is `TypedTensor::backend_region_view` (source layout) + `TypedTensorView::transpose_view(perm)` + `TensorViewCanonicalization::to_contiguous` (accepts arbitrary source strides). Both allocate a fresh device tensor on every call and pair with `pytorch-cuda-allocating` (`src_permuted.permute(*reversed_axes).contiguous()`, fresh compact col-major allocation per call). `tenferro-cuda-destination-reuse` calls the public `CudaBackend::copy_read_into` override from a compact source into an inverse-permuted caller-owned destination view allocated once outside timing; it is the primary like-for-like column paired with `pytorch-cuda` (`dst_view.copy_(src_permuted)`) and `cutensor`, which also reuse a destination buffer allocated once per pattern. Allocation and reuse timings are always shown and charted separately; no ratio pairs an allocating arm with a destination-reusing arm. The production destination-reuse path uses the native CUDA copy kernel, so it is distinct from the raw cuTENSOR control. Its per-call destination-view metadata construction is included in the timed public API dispatch. `memcpy-d2d` only participates in the contiguous identity-permutation baseline pattern. Correctness is verified against a host-computed naive reference, downloaded outside any timed region, before any timing; a `FAILED` cell means that backend's output did not match the reference for that pattern. A `skipped` cell means the backend does not participate in that pattern's semantics (or, for `cutensor`, that the installed cuTENSOR library rejected the pattern's rank at runtime) -- both are reported as `skipped` rather than a failure.

The GPU-only pattern set is intentionally larger than the CPU permutation set: most rows contain 2^29 f64 elements (4 GiB per tensor) so A100-class measurements exercise steady-state device throughput at roughly the 10 ms scale instead of launch/synchronization overhead.

Device-copy baseline: `memcpy-d2d` median 5.137 ms, 1672.12 GB/s for `memcpy_24d_64x2`. It is a bandwidth reference, not a permutation participant, so it is not shown as a table column.

## Allocating output

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs CUDA transpose (ms) | tenferro-rs CUDA to_contiguous (ms) | PyTorch CUDA allocating (ms) |
|---|---|---:|---:|---:|
| `cyclic_18d_3` | 18D 3^18 cyclic [1,2,...,0] | 9.789 (9.789 / 9.789) | 9.789 (9.789 / 9.790) | **7.360 (7.357 / 7.361)** |
| `reverse_18d_3` | 18D 3^18 reverse | 10.248 (10.156 / 10.251) | **10.239 (10.234 / 10.243)** | 33.201 (33.196 / 33.204) |
| `reverse_23d_128x2` | 23D 128x2^22 reverse | 9.954 (9.952 / 9.958) | **9.937 (9.935 / 9.942)** | 45.678 (45.673 / 45.682) |
| `rotation_6d_64_32_32_32_16_16` | 6D 64x32^3x16^2 rotation [5,0,4,1,3,2] | 7.147 (7.011 / 7.192) | 7.184 (7.141 / 7.193) | **5.937 (5.934 / 5.942)** |
| `tn_light_415_24d_contiguous_same_perm_gpu` | 24D 2^29 contiguous source, TN light 415 permutation | 6.087 (6.047 / 6.138) | 6.132 (6.113 / 6.140) | **5.258 (5.257 / 5.259)** |
| `tn_light_415_24d_scattered_to_colmajor_gpu` | 24D 2^29 scattered -> col-major | - | 7.606 (7.606 / 7.608) | **5.400 (5.397 / 5.402)** |
| `transpose_2d_32768_16384` | 2D 32768x16384 transpose [1,0] | 5.573 (5.571 / 5.577) | **5.569 (5.565 / 5.571)** | 20.762 (20.761 / 20.764) |
| `transpose_3d_1024_1024_512_102` | 3D 1024x1024x512 transpose [1,0,2] | 5.272 (5.269 / 5.274) | **5.257 (5.253 / 5.260)** | 7.411 (7.402 / 7.416) |
| `transpose_3d_1024_1024_512_201` | 3D 1024x1024x512 transpose [2,0,1] | 5.199 (5.195 / 5.201) | **5.177 (5.176 / 5.180)** | 27.394 (27.392 / 27.397) |

## Reusing output

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs CUDA copy_read_into (ms) | cuTENSOR (ms) | PyTorch CUDA (ms) |
|---|---|---:|---:|---:|
| `cyclic_18d_3` | 18D 3^18 cyclic [1,2,...,0] | 9.791 (9.791 / 9.792) | **6.224 (6.097 / 6.229)** | 7.353 (7.352 / 7.357) |
| `reverse_18d_3` | 18D 3^18 reverse | 8.621 (8.519 / 8.679) | **8.610 (8.514 / 8.611)** | 33.194 (33.191 / 33.197) |
| `reverse_23d_128x2` | 23D 128x2^22 reverse | 7.568 (7.567 / 7.569) | **7.557 (7.557 / 7.558)** | 45.676 (45.676 / 45.681) |
| `rotation_6d_64_32_32_32_16_16` | 6D 64x32^3x16^2 rotation [5,0,4,1,3,2] | 7.190 (7.006 / 7.193) | **5.338 (5.336 / 5.343)** | 5.935 (5.931 / 5.944) |
| `tn_light_415_24d_contiguous_same_perm_gpu` | 24D 2^29 contiguous source, TN light 415 permutation | 6.051 (6.048 / 6.130) | 5.482 (5.397 / 5.519) | **5.255 (5.253 / 5.257)** |
| `tn_light_415_24d_scattered_to_colmajor_gpu` | 24D 2^29 scattered -> col-major | - | 5.517 (5.443 / 5.530) | **5.395 (5.392 / 5.400)** |
| `transpose_2d_32768_16384` | 2D 32768x16384 transpose [1,0] | 5.569 (5.564 / 5.573) | **5.515 (5.512 / 5.518)** | 20.758 (20.758 / 20.759) |
| `transpose_3d_1024_1024_512_102` | 3D 1024x1024x512 transpose [1,0,2] | 5.260 (5.255 / 5.262) | **5.233 (5.229 / 5.239)** | 7.405 (7.400 / 7.410) |
| `transpose_3d_1024_1024_512_201` | 3D 1024x1024x512 transpose [2,0,1] | **5.176 (5.172 / 5.179)** | 5.320 (5.315 / 5.323) | 27.394 (27.391 / 27.395) |

Correctness gate: exact **sampled** verification. `sampled` checks a fixed set of per-axis corners plus roughly 1M seeded output elements against the host source index mapping; `full` downloads the whole output and compares it elementwise against a full host transpose. Set `PERMUTATION_FULL_VERIFY=1` to request the full gate.
