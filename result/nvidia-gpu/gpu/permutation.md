# GPU Permutation Benchmark Results

- Target profile: `nvidia-gpu`
- Suite: `gpu/permutation`
- Suite file: `benchmarks/gpu/permutation.yaml`
- Timestamp: `2026-12-12T08:24:47+00:00`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

## GPU Information

- Device: `cuda:0`
- Name: `NVIDIA A100 80GB PCIe`
- UUID: `GPU-6cfa2eb8-9f83-18aa-19dd-6183af19eaf7`
- Memory: `80 GiB`
- Driver version: `595.112.13`
- CUDA version: `13.2`
- CUDA runtime: `12.8`
- cuDNN version: `91900`
- Container: `devcontainer`
- CUDA toolkit: `unknown`
- CUDA toolkit root: `/opt/tenferro-benchmark-ci/cuda`
- cuTENSOR version: `2.2.0`
- cuSOLVER version: `11.7.3`

`tenferro-cuda-transpose` is the eager `TensorStructural::transpose` op on `CudaBackend` (compact col-major input only); `tenferro-cuda-to-contiguous` is `TypedTensor::backend_region_view` (source layout) + `TypedTensorView::transpose_view(perm)` + `TensorViewCanonicalization::to_contiguous` (accepts arbitrary source strides). For framework comparisons, `tenferro-cuda-to-contiguous` is the primary like-for-like column for PyTorch's view/permute-then-materialize semantics; allocation and reuse timings are shown separately. `tenferro-cuda-transpose` is the direct structural-permutation comparison for primitive/kernel-oriented backends such as cuTENSOR. Both public tenferro columns allocate a fresh device tensor on every call. `tenferro-cuda-destination-reuse` calls the public `CudaBackend::copy_read_into` override from a compact source into an inverse-permuted caller-owned destination view allocated once outside timing. The production path uses the native CUDA copy kernel, so it is distinct from the raw cuTENSOR control. Its per-call destination-view metadata construction is included in the timed public API dispatch. `cutensor`, `pytorch-cuda`, and `memcpy-d2d` also reuse a destination buffer allocated once per pattern. `memcpy-d2d` only participates in the contiguous identity-permutation baseline pattern. Correctness is verified against a host-computed naive reference, downloaded outside any timed region, before any timing; a `FAILED` cell means that backend's output did not match the reference for that pattern. A `skipped` cell means the backend does not participate in that pattern's semantics (or, for `cutensor`, that the installed cuTENSOR library rejected the pattern's rank at runtime) -- both are reported as `skipped` rather than a failure.

The GPU-only pattern set is intentionally larger than the CPU permutation set: most rows contain 2^29 f64 elements (4 GiB per tensor) so A100-class measurements exercise steady-state device throughput at roughly the 10 ms scale instead of launch/synchronization overhead.

Device-copy baseline: `memcpy-d2d` median 5.018 ms, 1711.80 GB/s for `memcpy_24d_64x2`. It is a bandwidth reference, not a permutation participant, so it is not shown as a table column.

## Allocating output

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs CUDA transpose (ms) | tenferro-rs CUDA to_contiguous (ms) |
|---|---|---:|---:|
| `cyclic_18d_3` | 18D 3^18 cyclic [1,2,...,0] | 10.009 (9.890 / 10.013) | **10.002 (9.998 / 10.010)** |
| `reverse_18d_3` | 18D 3^18 reverse | 10.478 (10.390 / 10.479) | **10.469 (10.467 / 10.477)** |
| `reverse_23d_128x2` | 23D 128x2^22 reverse | 9.866 (9.863 / 9.868) | **9.850 (9.847 / 9.856)** |
| `rotation_6d_64_32_32_32_16_16` | 6D 64x32^3x16^2 rotation [5,0,4,1,3,2] | 7.406 (6.946 / 7.409) | **7.405 (7.279 / 7.408)** |
| `tn_light_415_24d_contiguous_same_perm_gpu` | 24D 2^29 contiguous source, TN light 415 permutation | 6.199 (6.027 / 6.262) | **6.194 (6.137 / 6.196)** |
| `tn_light_415_24d_scattered_to_colmajor_gpu` | 24D 2^29 scattered -> col-major | - | **8.442 (8.323 / 8.448)** |
| `transpose_2d_32768_16384` | 2D 32768x16384 transpose [1,0] | 5.379 (5.377 / 5.381) | **5.376 (5.375 / 5.379)** |
| `transpose_3d_1024_1024_512_102` | 3D 1024x1024x512 transpose [1,0,2] | 5.044 (5.038 / 5.047) | **5.036 (5.035 / 5.041)** |
| `transpose_3d_1024_1024_512_201` | 3D 1024x1024x512 transpose [2,0,1] | 5.021 (5.020 / 5.022) | **5.017 (5.016 / 5.018)** |

## Reusing output

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs CUDA copy_read_into (ms) | cuTENSOR (ms) | PyTorch CUDA (ms) |
|---|---|---:|---:|---:|
| `cyclic_18d_3` | 18D 3^18 cyclic [1,2,...,0] | 10.009 (9.930 / 10.010) | **6.438 (6.155 / 6.505)** | 7.155 (7.153 / 7.157) |
| `reverse_18d_3` | 18D 3^18 reverse | 8.939 (8.748 / 8.941) | **8.929 (8.831 / 8.931)** | 29.433 (29.427 / 29.435) |
| `reverse_23d_128x2` | 23D 128x2^22 reverse | 7.571 (7.570 / 7.573) | **7.566 (7.565 / 7.567)** | 40.446 (40.439 / 40.453) |
| `rotation_6d_64_32_32_32_16_16` | 6D 64x32^3x16^2 rotation [5,0,4,1,3,2] | 7.358 (6.996 / 7.408) | **5.135 (5.134 / 5.136)** | 5.547 (5.543 / 5.550) |
| `tn_light_415_24d_contiguous_same_perm_gpu` | 24D 2^29 contiguous source, TN light 415 permutation | 6.098 (5.931 / 6.201) | 5.731 (5.368 / 5.759) | **5.095 (5.093 / 5.096)** |
| `tn_light_415_24d_scattered_to_colmajor_gpu` | 24D 2^29 scattered -> col-major | - | 5.690 (5.505 / 5.693) | **5.143 (5.140 / 5.148)** |
| `transpose_2d_32768_16384` | 2D 32768x16384 transpose [1,0] | 5.377 (5.375 / 5.379) | **5.320 (5.315 / 5.324)** | 20.785 (20.781 / 20.788) |
| `transpose_3d_1024_1024_512_102` | 3D 1024x1024x512 transpose [1,0,2] | **5.042 (5.038 / 5.044)** | 5.156 (5.155 / 5.164) | 7.612 (7.534 / 7.614) |
| `transpose_3d_1024_1024_512_201` | 3D 1024x1024x512 transpose [2,0,1] | **5.015 (5.015 / 5.017)** | 5.149 (5.147 / 5.154) | 27.429 (27.427 / 27.439) |
