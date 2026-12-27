# GPU Permutation Benchmark Results

- Target profile: `nvidia-gpu`
- Suite: `gpu/permutation`
- Suite file: `benchmarks/gpu/permutation.yaml`
- Timestamp: `2026-12-27T08:19:51+00:00`
- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

## GPU Information

- Device: `cuda:0`
- Name: `NVIDIA A100 80GB PCIe`
- UUID: `GPU-bbed17d7-479d-57b4-9e4e-37d48d6cfcc5`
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

`tenferro-cuda-transpose` is the eager `TensorStructural::transpose` op on `CudaBackend` (compact col-major input only); `tenferro-cuda-to-contiguous` is `TypedTensor::backend_region_view` (source layout) + `TypedTensorView::transpose_view(perm)` + `TensorViewCanonicalization::to_contiguous` (accepts arbitrary source strides). Both allocate a fresh device tensor on every call and pair with `pytorch-cuda-allocating` (`src_permuted.permute(*reversed_axes).contiguous()`, fresh compact col-major allocation per call). `tenferro-cuda-destination-reuse` calls the public `CudaBackend::copy_read_into` override from a compact source into an inverse-permuted caller-owned destination view allocated once outside timing; it is the primary like-for-like column paired with `pytorch-cuda` (`dst_view.copy_(src_permuted)`) and `cutensor`, which also reuse a destination buffer allocated once per pattern. Allocation and reuse timings are always shown and charted separately; no ratio pairs an allocating arm with a destination-reusing arm. The production destination-reuse path uses the native CUDA copy kernel, so it is distinct from the raw cuTENSOR control. Its per-call destination-view metadata construction is included in the timed public API dispatch. `memcpy-d2d` only participates in the contiguous identity-permutation baseline pattern. Correctness is verified against a host-computed naive reference, downloaded outside any timed region, before any timing; a `FAILED` cell means that backend's output did not match the reference for that pattern. A `skipped` cell means the backend does not participate in that pattern's semantics (or, for `cutensor`, that the installed cuTENSOR library rejected the pattern's rank at runtime) -- both are reported as `skipped` rather than a failure.

The GPU-only pattern set is intentionally larger than the CPU permutation set: most rows contain 2^29 f64 elements (4 GiB per tensor) so A100-class measurements exercise steady-state device throughput at roughly the 10 ms scale instead of launch/synchronization overhead.

Device-copy baseline: `memcpy-d2d` median 5.026 ms, 1708.95 GB/s for `memcpy_24d_64x2`. It is a bandwidth reference, not a permutation participant, so it is not shown as a table column.

## Allocating output

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs CUDA transpose (ms) | tenferro-rs CUDA to_contiguous (ms) | PyTorch CUDA allocating (ms) |
|---|---|---:|---:|---:|
| `cyclic_18d_3` | 18D 3^18 cyclic [1,2,...,0] | 10.034 (9.847 / 10.041) | 10.034 (10.028 / 10.116) | **7.193 (7.191 / 7.197)** |
| `reverse_18d_3` | 18D 3^18 reverse | **10.402 (10.322 / 10.437)** | 10.514 (10.501 / 10.527) | 29.502 (29.494 / 29.518) |
| `reverse_23d_128x2` | 23D 128x2^22 reverse | 9.903 (9.899 / 9.908) | **9.881 (9.877 / 9.884)** | 40.553 (40.537 / 40.558) |
| `rotation_6d_64_32_32_32_16_16` | 6D 64x32^3x16^2 rotation [5,0,4,1,3,2] | 7.359 (7.158 / 7.432) | 7.469 (7.285 / 7.488) | **5.588 (5.586 / 5.603)** |
| `tn_light_415_24d_contiguous_same_perm_gpu` | 24D 2^29 contiguous source, TN light 415 permutation | 6.241 (6.058 / 6.244) | 6.189 (6.188 / 6.245) | **5.103 (5.100 / 5.114)** |
| `tn_light_415_24d_scattered_to_colmajor_gpu` | 24D 2^29 scattered -> col-major | - | 7.792 (7.684 / 7.873) | **5.184 (5.181 / 5.190)** |
| `transpose_2d_32768_16384` | 2D 32768x16384 transpose [1,0] | 5.389 (5.387 / 5.392) | **5.386 (5.385 / 5.388)** | 20.820 (20.816 / 20.825) |
| `transpose_3d_1024_1024_512_102` | 3D 1024x1024x512 transpose [1,0,2] | 5.053 (5.050 / 5.054) | **5.045 (5.044 / 5.046)** | 7.582 (7.512 / 7.596) |
| `transpose_3d_1024_1024_512_201` | 3D 1024x1024x512 transpose [2,0,1] | 5.021 (5.020 / 5.023) | **5.014 (5.012 / 5.015)** | 27.493 (27.491 / 27.520) |

## Reusing output

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs CUDA copy_read_into (ms) | cuTENSOR (ms) | PyTorch CUDA (ms) |
|---|---|---:|---:|---:|
| `cyclic_18d_3` | 18D 3^18 cyclic [1,2,...,0] | 10.032 (9.929 / 10.070) | **6.438 (6.260 / 6.438)** | 7.153 (7.153 / 7.155) |
| `reverse_18d_3` | 18D 3^18 reverse | **8.959 (8.769 / 8.962)** | 9.010 (8.909 / 9.015) | 29.429 (29.419 / 29.437) |
| `reverse_23d_128x2` | 23D 128x2^22 reverse | 7.600 (7.597 / 7.603) | **7.587 (7.585 / 7.588)** | 40.431 (40.419 / 40.443) |
| `rotation_6d_64_32_32_32_16_16` | 6D 64x32^3x16^2 rotation [5,0,4,1,3,2] | 7.437 (7.065 / 7.449) | **5.136 (5.134 / 5.138)** | 5.551 (5.548 / 5.558) |
| `tn_light_415_24d_contiguous_same_perm_gpu` | 24D 2^29 contiguous source, TN light 415 permutation | 6.168 (5.984 / 6.248) | 5.764 (5.523 / 5.765) | **5.114 (5.111 / 5.117)** |
| `tn_light_415_24d_scattered_to_colmajor_gpu` | 24D 2^29 scattered -> col-major | - | 5.688 (5.457 / 5.689) | **5.160 (5.154 / 5.164)** |
| `transpose_2d_32768_16384` | 2D 32768x16384 transpose [1,0] | 5.374 (5.373 / 5.377) | **5.309 (5.303 / 5.313)** | 20.817 (20.812 / 20.821) |
| `transpose_3d_1024_1024_512_102` | 3D 1024x1024x512 transpose [1,0,2] | **5.041 (5.032 / 5.046)** | 5.156 (5.150 / 5.163) | 7.579 (7.379 / 7.585) |
| `transpose_3d_1024_1024_512_201` | 3D 1024x1024x512 transpose [2,0,1] | **5.019 (5.016 / 5.021)** | 5.144 (5.139 / 5.147) | 27.471 (27.460 / 27.479) |
