# GPU Permutation Benchmark Results

- Target profile: `nvidia-gpu`
- Suite: `gpu/permutation`
- Suite file: `benchmarks/gpu/permutation.yaml`
- Timestamp: `2026-12-27T01:30:09+00:00`
- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

## GPU Information

- Device: `cuda:0`
- Name: `NVIDIA A100 80GB PCIe`
- UUID: `GPU-ffe68940-7635-62ad-804a-c6d9eb6979b9`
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

Device-copy baseline: `memcpy-d2d` median 5.138 ms, 1671.69 GB/s for `memcpy_24d_64x2`. It is a bandwidth reference, not a permutation participant, so it is not shown as a table column.

## Allocating output

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs CUDA transpose (ms) | tenferro-rs CUDA to_contiguous (ms) | PyTorch CUDA allocating (ms) |
|---|---|---:|---:|---:|
| `cyclic_18d_3` | 18D 3^18 cyclic [1,2,...,0] | 9.826 (9.825 / 9.831) | 9.822 (9.821 / 9.822) | **7.357 (7.354 / 7.362)** |
| `reverse_18d_3` | 18D 3^18 reverse | 10.259 (10.234 / 10.268) | **10.253 (10.249 / 10.260)** | 33.209 (33.204 / 33.214) |
| `reverse_23d_128x2` | 23D 128x2^22 reverse | 9.980 (9.976 / 9.987) | **9.958 (9.952 / 9.964)** | 45.687 (45.684 / 45.693) |
| `rotation_6d_64_32_32_32_16_16` | 6D 64x32^3x16^2 rotation [5,0,4,1,3,2] | 7.202 (7.029 / 7.265) | 7.189 (7.145 / 7.281) | **5.945 (5.942 / 5.958)** |
| `tn_light_415_24d_contiguous_same_perm_gpu` | 24D 2^29 contiguous source, TN light 415 permutation | 6.096 (6.072 / 6.192) | 6.141 (6.140 / 6.142) | **5.265 (5.261 / 5.268)** |
| `tn_light_415_24d_scattered_to_colmajor_gpu` | 24D 2^29 scattered -> col-major | - | 7.636 (7.631 / 7.684) | **5.404 (5.400 / 5.405)** |
| `transpose_2d_32768_16384` | 2D 32768x16384 transpose [1,0] | 5.580 (5.578 / 5.582) | **5.575 (5.573 / 5.578)** | 20.830 (20.825 / 20.835) |
| `transpose_3d_1024_1024_512_102` | 3D 1024x1024x512 transpose [1,0,2] | 5.278 (5.275 / 5.282) | **5.267 (5.265 / 5.269)** | 7.512 (7.460 / 7.518) |
| `transpose_3d_1024_1024_512_201` | 3D 1024x1024x512 transpose [2,0,1] | 5.196 (5.193 / 5.198) | **5.170 (5.167 / 5.171)** | 27.482 (27.479 / 27.495) |

## Reusing output

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs CUDA copy_read_into (ms) | cuTENSOR (ms) | PyTorch CUDA (ms) |
|---|---|---:|---:|---:|
| `cyclic_18d_3` | 18D 3^18 cyclic [1,2,...,0] | 9.828 (9.827 / 9.833) | **6.228 (5.981 / 6.291)** | 7.360 (7.357 / 7.365) |
| `reverse_18d_3` | 18D 3^18 reverse | **8.633 (8.466 / 8.798)** | 8.678 (8.631 / 8.728) | 33.207 (33.202 / 33.211) |
| `reverse_23d_128x2` | 23D 128x2^22 reverse | 7.584 (7.582 / 7.587) | **7.582 (7.581 / 7.582)** | 45.682 (45.677 / 45.686) |
| `rotation_6d_64_32_32_32_16_16` | 6D 64x32^3x16^2 rotation [5,0,4,1,3,2] | 7.227 (7.042 / 7.269) | **5.337 (5.333 / 5.339)** | 5.936 (5.929 / 5.946) |
| `tn_light_415_24d_contiguous_same_perm_gpu` | 24D 2^29 contiguous source, TN light 415 permutation | 6.096 (6.064 / 6.193) | 5.489 (5.411 / 5.571) | **5.259 (5.257 / 5.263)** |
| `tn_light_415_24d_scattered_to_colmajor_gpu` | 24D 2^29 scattered -> col-major | - | 5.489 (5.409 / 5.533) | **5.397 (5.393 / 5.398)** |
| `transpose_2d_32768_16384` | 2D 32768x16384 transpose [1,0] | 5.574 (5.571 / 5.576) | **5.510 (5.502 / 5.518)** | 20.823 (20.821 / 20.827) |
| `transpose_3d_1024_1024_512_102` | 3D 1024x1024x512 transpose [1,0,2] | 5.273 (5.270 / 5.275) | **5.235 (5.234 / 5.236)** | 7.464 (7.455 / 7.516) |
| `transpose_3d_1024_1024_512_201` | 3D 1024x1024x512 transpose [2,0,1] | **5.169 (5.168 / 5.172)** | 5.313 (5.309 / 5.318) | 27.474 (27.471 / 27.481) |
