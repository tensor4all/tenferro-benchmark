# GPU Permutation Benchmark Results

- Target profile: `nvidia-gpu`
- Suite: `gpu/permutation`
- Suite file: `benchmarks/gpu/permutation.yaml`
- Timestamp: `2026-12-05T08:28:55+00:00`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

## GPU Information

- Device: `cuda:0`
- Name: `NVIDIA A100 80GB PCIe`
- UUID: `GPU-16a255f1-c6ae-432a-2cc4-39eaba54dda4`
- Memory: `80 GiB`
- Driver version: `595.112.07`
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

Device-copy baseline: `memcpy-d2d` median 5.016 ms, 1712.67 GB/s for `memcpy_24d_64x2`. It is a bandwidth reference, not a permutation participant, so it is not shown as a table column.

## Allocating output

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs CUDA transpose (ms) | tenferro-rs CUDA to_contiguous (ms) |
|---|---|---:|---:|
| `cyclic_18d_3` | 18D 3^18 cyclic [1,2,...,0] | 9.917 (9.794 / 9.923) | **9.894 (9.892 / 9.895)** |
| `reverse_18d_3` | 18D 3^18 reverse | **10.280 (10.189 / 10.281)** | 10.356 (10.297 / 10.371) |
| `reverse_23d_128x2` | 23D 128x2^22 reverse | 9.863 (9.860 / 9.872) | **9.858 (9.855 / 9.870)** |
| `rotation_6d_64_32_32_32_16_16` | 6D 64x32^3x16^2 rotation [5,0,4,1,3,2] | **7.258 (7.080 / 7.262)** | 7.259 (7.234 / 7.265) |
| `tn_light_415_24d_contiguous_same_perm_gpu` | 24D 2^29 contiguous source, TN light 415 permutation | **6.114 (5.942 / 6.135)** | 6.132 (6.094 / 6.145) |
| `tn_light_415_24d_scattered_to_colmajor_gpu` | 24D 2^29 scattered -> col-major | - | **8.264 (8.261 / 8.265)** |
| `transpose_2d_32768_16384` | 2D 32768x16384 transpose [1,0] | 5.377 (5.375 / 5.380) | **5.373 (5.372 / 5.376)** |
| `transpose_3d_1024_1024_512_102` | 3D 1024x1024x512 transpose [1,0,2] | 5.042 (5.040 / 5.043) | **5.037 (5.035 / 5.038)** |
| `transpose_3d_1024_1024_512_201` | 3D 1024x1024x512 transpose [2,0,1] | 5.022 (5.020 / 5.023) | **5.014 (5.013 / 5.016)** |

## Reusing output

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs CUDA copy_read_into (ms) | cuTENSOR (ms) | PyTorch CUDA (ms) |
|---|---|---:|---:|---:|
| `cyclic_18d_3` | 18D 3^18 cyclic [1,2,...,0] | 9.894 (9.795 / 9.897) | **6.352 (6.062 / 6.353)** | 7.154 (7.151 / 7.155) |
| `reverse_18d_3` | 18D 3^18 reverse | 8.736 (8.639 / 8.741) | **8.729 (8.632 / 8.834)** | 29.435 (29.430 / 29.456) |
| `reverse_23d_128x2` | 23D 128x2^22 reverse | 7.572 (7.571 / 7.575) | **7.563 (7.561 / 7.564)** | 40.441 (40.439 / 40.447) |
| `rotation_6d_64_32_32_32_16_16` | 6D 64x32^3x16^2 rotation [5,0,4,1,3,2] | 7.266 (6.937 / 7.274) | **5.139 (5.138 / 5.141)** | 5.551 (5.549 / 5.553) |
| `tn_light_415_24d_contiguous_same_perm_gpu` | 24D 2^29 contiguous source, TN light 415 permutation | 6.020 (5.972 / 6.090) | 5.555 (5.390 / 5.629) | **5.093 (5.093 / 5.096)** |
| `tn_light_415_24d_scattered_to_colmajor_gpu` | 24D 2^29 scattered -> col-major | - | 5.537 (5.247 / 5.626) | **5.143 (5.141 / 5.145)** |
| `transpose_2d_32768_16384` | 2D 32768x16384 transpose [1,0] | 5.375 (5.373 / 5.376) | **5.324 (5.319 / 5.325)** | 20.787 (20.786 / 20.788) |
| `transpose_3d_1024_1024_512_102` | 3D 1024x1024x512 transpose [1,0,2] | **5.040 (5.038 / 5.042)** | 5.156 (5.150 / 5.159) | 7.484 (7.337 / 7.490) |
| `transpose_3d_1024_1024_512_201` | 3D 1024x1024x512 transpose [2,0,1] | **5.017 (5.015 / 5.019)** | 5.145 (5.141 / 5.149) | 27.433 (27.432 / 27.437) |
