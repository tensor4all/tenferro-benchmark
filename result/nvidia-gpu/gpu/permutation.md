# GPU Permutation Benchmark Results

- Target profile: `nvidia-gpu`
- Suite: `gpu/permutation`
- Suite file: `benchmarks/gpu/permutation.yaml`
- Timestamp: `2026-12-17T13:49:58+00:00`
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

Device-copy baseline: `memcpy-d2d` median 5.136 ms, 1672.45 GB/s for `memcpy_24d_64x2`. It is a bandwidth reference, not a permutation participant, so it is not shown as a table column.

## Allocating output

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs CUDA transpose (ms) | tenferro-rs CUDA to_contiguous (ms) | PyTorch CUDA allocating (ms) |
|---|---|---:|---:|---:|
| `cyclic_18d_3` | 18D 3^18 cyclic [1,2,...,0] | 9.789 (9.789 / 9.790) | 9.789 (9.789 / 9.790) | **7.358 (7.354 / 7.362)** |
| `reverse_18d_3` | 18D 3^18 reverse | **10.155 (10.142 / 10.243)** | 10.238 (10.234 / 10.242) | 33.199 (33.194 / 33.203) |
| `reverse_23d_128x2` | 23D 128x2^22 reverse | 9.959 (9.955 / 9.964) | **9.935 (9.933 / 9.937)** | 45.678 (45.675 / 45.682) |
| `rotation_6d_64_32_32_32_16_16` | 6D 64x32^3x16^2 rotation [5,0,4,1,3,2] | 7.186 (7.008 / 7.193) | 7.191 (7.187 / 7.194) | **5.935 (5.931 / 5.941)** |
| `tn_light_415_24d_contiguous_same_perm_gpu` | 24D 2^29 contiguous source, TN light 415 permutation | 6.070 (6.048 / 6.132) | 6.133 (6.116 / 6.152) | **5.258 (5.256 / 5.260)** |
| `tn_light_415_24d_scattered_to_colmajor_gpu` | 24D 2^29 scattered -> col-major | - | 7.606 (7.606 / 7.606) | **5.399 (5.397 / 5.401)** |
| `transpose_2d_32768_16384` | 2D 32768x16384 transpose [1,0] | 5.577 (5.571 / 5.578) | **5.570 (5.565 / 5.573)** | 20.763 (20.760 / 20.764) |
| `transpose_3d_1024_1024_512_102` | 3D 1024x1024x512 transpose [1,0,2] | 5.275 (5.270 / 5.281) | **5.257 (5.252 / 5.261)** | 7.406 (7.402 / 7.413) |
| `transpose_3d_1024_1024_512_201` | 3D 1024x1024x512 transpose [2,0,1] | 5.201 (5.197 / 5.204) | **5.172 (5.169 / 5.175)** | 27.405 (27.404 / 27.408) |

## Reusing output

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs CUDA copy_read_into (ms) | cuTENSOR (ms) | PyTorch CUDA (ms) |
|---|---|---:|---:|---:|
| `cyclic_18d_3` | 18D 3^18 cyclic [1,2,...,0] | 9.793 (9.792 / 9.793) | **6.160 (5.947 / 6.210)** | 7.353 (7.351 / 7.356) |
| `reverse_18d_3` | 18D 3^18 reverse | 8.619 (8.432 / 8.675) | **8.612 (8.518 / 8.613)** | 33.197 (33.194 / 33.199) |
| `reverse_23d_128x2` | 23D 128x2^22 reverse | 7.562 (7.561 / 7.562) | **7.554 (7.553 / 7.554)** | 45.673 (45.669 / 45.678) |
| `rotation_6d_64_32_32_32_16_16` | 6D 64x32^3x16^2 rotation [5,0,4,1,3,2] | 7.185 (7.031 / 7.189) | **5.336 (5.334 / 5.342)** | 5.929 (5.926 / 5.936) |
| `tn_light_415_24d_contiguous_same_perm_gpu` | 24D 2^29 contiguous source, TN light 415 permutation | 6.089 (6.047 / 6.136) | 5.511 (5.410 / 5.558) | **5.258 (5.255 / 5.258)** |
| `tn_light_415_24d_scattered_to_colmajor_gpu` | 24D 2^29 scattered -> col-major | - | 5.513 (5.418 / 5.517) | **5.398 (5.392 / 5.400)** |
| `transpose_2d_32768_16384` | 2D 32768x16384 transpose [1,0] | 5.568 (5.566 / 5.571) | **5.518 (5.511 / 5.527)** | 20.759 (20.757 / 20.760) |
| `transpose_3d_1024_1024_512_102` | 3D 1024x1024x512 transpose [1,0,2] | 5.262 (5.259 / 5.264) | **5.234 (5.231 / 5.235)** | 7.403 (7.398 / 7.411) |
| `transpose_3d_1024_1024_512_201` | 3D 1024x1024x512 transpose [2,0,1] | **5.174 (5.172 / 5.179)** | 5.321 (5.313 / 5.324) | 27.390 (27.388 / 27.392) |

Correctness gate: exact **sampled** verification. `sampled` checks a fixed set of per-axis corners plus roughly 1M seeded output elements against the host source index mapping; `full` downloads the whole output and compares it elementwise against a full host transpose. Set `PERMUTATION_FULL_VERIFY=1` to request the full gate.
