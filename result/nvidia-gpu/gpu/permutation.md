# GPU Permutation Benchmark Results

- Target profile: `nvidia-gpu`
- Suite: `gpu/permutation`
- Suite file: `benchmarks/gpu/permutation.yaml`
- Timestamp: `2027-01-02T08:25:18+00:00`
- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`

## GPU Information

- Device: `cuda:0`
- Name: `NVIDIA A100 80GB PCIe`
- UUID: `GPU-2f32ebac-c886-c5af-af82-3b822d285b0b`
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

Device-copy baseline: `memcpy-d2d` median 5.017 ms, 1712.10 GB/s for `memcpy_24d_64x2`. It is a bandwidth reference, not a permutation participant, so it is not shown as a table column.

## Allocating output

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs CUDA transpose (ms) | tenferro-rs CUDA to_contiguous (ms) | PyTorch CUDA allocating (ms) |
|---|---|---:|---:|---:|
| `cyclic_18d_3` | 18D 3^18 cyclic [1,2,...,0] | 9.844 (9.840 / 9.847) | 9.934 (9.843 / 9.939) | **7.160 (7.158 / 7.162)** |
| `reverse_18d_3` | 18D 3^18 reverse | 10.331 (10.241 / 10.350) | **10.281 (10.268 / 10.298)** | 29.423 (29.419 / 29.432) |
| `reverse_23d_128x2` | 23D 128x2^22 reverse | 9.898 (9.893 / 9.911) | **9.892 (9.888 / 9.906)** | 40.427 (40.421 / 40.437) |
| `rotation_6d_64_32_32_32_16_16` | 6D 64x32^3x16^2 rotation [5,0,4,1,3,2] | 7.359 (7.025 / 7.371) | 7.287 (7.273 / 7.288) | **5.556 (5.552 / 5.562)** |
| `tn_light_415_24d_contiguous_same_perm_gpu` | 24D 2^29 contiguous source, TN light 415 permutation | 6.081 (5.999 / 6.153) | 6.124 (6.090 / 6.166) | **5.105 (5.102 / 5.110)** |
| `tn_light_415_24d_scattered_to_colmajor_gpu` | 24D 2^29 scattered -> col-major | - | 7.689 (7.658 / 7.725) | **5.142 (5.141 / 5.143)** |
| `transpose_2d_32768_16384` | 2D 32768x16384 transpose [1,0] | 5.380 (5.378 / 5.390) | **5.376 (5.375 / 5.381)** | 20.837 (20.833 / 20.845) |
| `transpose_3d_1024_1024_512_102` | 3D 1024x1024x512 transpose [1,0,2] | 5.039 (5.035 / 5.041) | **5.035 (5.034 / 5.036)** | 7.432 (7.341 / 7.541) |
| `transpose_3d_1024_1024_512_201` | 3D 1024x1024x512 transpose [2,0,1] | 5.019 (5.018 / 5.020) | **5.015 (5.013 / 5.016)** | 27.506 (27.501 / 27.527) |

## Reusing output

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs CUDA copy_read_into (ms) | cuTENSOR (ms) | PyTorch CUDA (ms) |
|---|---|---:|---:|---:|
| `cyclic_18d_3` | 18D 3^18 cyclic [1,2,...,0] | 9.848 (9.845 / 9.852) | **6.296 (6.115 / 6.298)** | 7.160 (7.155 / 7.167) |
| `reverse_18d_3` | 18D 3^18 reverse | 8.791 (8.584 / 8.795) | **8.776 (8.664 / 8.780)** | 29.512 (29.483 / 29.532) |
| `reverse_23d_128x2` | 23D 128x2^22 reverse | 7.600 (7.597 / 7.603) | **7.587 (7.584 / 7.590)** | 40.412 (40.407 / 40.416) |
| `rotation_6d_64_32_32_32_16_16` | 6D 64x32^3x16^2 rotation [5,0,4,1,3,2] | 7.218 (7.095 / 7.287) | **5.138 (5.136 / 5.139)** | 5.547 (5.544 / 5.549) |
| `tn_light_415_24d_contiguous_same_perm_gpu` | 24D 2^29 contiguous source, TN light 415 permutation | 6.075 (5.991 / 6.188) | 5.576 (5.365 / 5.646) | **5.092 (5.091 / 5.093)** |
| `tn_light_415_24d_scattered_to_colmajor_gpu` | 24D 2^29 scattered -> col-major | - | 5.523 (5.275 / 5.644) | **5.139 (5.139 / 5.140)** |
| `transpose_2d_32768_16384` | 2D 32768x16384 transpose [1,0] | 5.376 (5.373 / 5.377) | **5.321 (5.318 / 5.324)** | 20.840 (20.837 / 20.844) |
| `transpose_3d_1024_1024_512_102` | 3D 1024x1024x512 transpose [1,0,2] | **5.039 (5.035 / 5.040)** | 5.156 (5.152 / 5.164) | 7.433 (7.333 / 7.481) |
| `transpose_3d_1024_1024_512_201` | 3D 1024x1024x512 transpose [2,0,1] | **5.015 (5.014 / 5.018)** | 5.148 (5.145 / 5.152) | 27.499 (27.495 / 27.503) |
