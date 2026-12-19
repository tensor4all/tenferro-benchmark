# GPU Permutation Benchmark Results

- Target profile: `nvidia-gpu`
- Suite: `gpu/permutation`
- Suite file: `benchmarks/gpu/permutation.yaml`
- Timestamp: `2026-12-19T08:25:11+00:00`
- tenferro-rs commit: `52861eea99e507c87c6e1d780b6b3b1df8e39ab2`

## GPU Information

- Device: `cuda:0`
- Name: `NVIDIA A100 80GB PCIe`
- UUID: `GPU-643dbc5c-49fa-dc70-e47b-0592120716c4`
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

`tenferro-cuda-transpose` is the eager `TensorStructural::transpose` op on `CudaBackend` (compact col-major input only); `tenferro-cuda-to-contiguous` is `TypedTensor::backend_region_view` (source layout) + `TypedTensorView::transpose_view(perm)` + `TensorViewCanonicalization::to_contiguous` (accepts arbitrary source strides). Both allocate a fresh device tensor on every call and pair with `pytorch-cuda-allocating` (`src_permuted.permute(*reversed_axes).contiguous()`, fresh compact col-major allocation per call). `tenferro-cuda-destination-reuse` calls the public `CudaBackend::copy_read_into` override from a compact source into an inverse-permuted caller-owned destination view allocated once outside timing; it is the primary like-for-like column paired with `pytorch-cuda` (`dst_view.copy_(src_permuted)`) and `cutensor`, which also reuse a destination buffer allocated once per pattern. Allocation and reuse timings are always shown and charted separately; no ratio pairs an allocating arm with a destination-reusing arm. The production destination-reuse path uses the native CUDA copy kernel, so it is distinct from the raw cuTENSOR control. Its per-call destination-view metadata construction is included in the timed public API dispatch. `memcpy-d2d` only participates in the contiguous identity-permutation baseline pattern. Correctness is verified against a host-computed naive reference, downloaded outside any timed region, before any timing; a `FAILED` cell means that backend's output did not match the reference for that pattern. A `skipped` cell means the backend does not participate in that pattern's semantics (or, for `cutensor`, that the installed cuTENSOR library rejected the pattern's rank at runtime) -- both are reported as `skipped` rather than a failure.

The GPU-only pattern set is intentionally larger than the CPU permutation set: most rows contain 2^29 f64 elements (4 GiB per tensor) so A100-class measurements exercise steady-state device throughput at roughly the 10 ms scale instead of launch/synchronization overhead.

Device-copy baseline: `memcpy-d2d` median 5.016 ms, 1712.63 GB/s for `memcpy_24d_64x2`. It is a bandwidth reference, not a permutation participant, so it is not shown as a table column.

## Allocating output

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs CUDA transpose (ms) | tenferro-rs CUDA to_contiguous (ms) | PyTorch CUDA allocating (ms) |
|---|---|---:|---:|---:|
| `cyclic_18d_3` | 18D 3^18 cyclic [1,2,...,0] | 9.784 (9.783 / 9.785) | 9.792 (9.786 / 9.801) | **7.156 (7.155 / 7.160)** |
| `reverse_18d_3` | 18D 3^18 reverse | **10.185 (10.094 / 10.192)** | 10.197 (10.190 / 10.207) | 29.425 (29.416 / 29.434) |
| `reverse_23d_128x2` | 23D 128x2^22 reverse | 9.869 (9.865 / 9.877) | **9.857 (9.855 / 9.860)** | 40.428 (40.421 / 40.432) |
| `rotation_6d_64_32_32_32_16_16` | 6D 64x32^3x16^2 rotation [5,0,4,1,3,2] | 7.185 (6.939 / 7.197) | 7.195 (7.061 / 7.195) | **5.559 (5.548 / 5.571)** |
| `tn_light_415_24d_contiguous_same_perm_gpu` | 24D 2^29 contiguous source, TN light 415 permutation | 6.030 (5.951 / 6.110) | 6.052 (6.021 / 6.053) | **5.095 (5.094 / 5.097)** |
| `tn_light_415_24d_scattered_to_colmajor_gpu` | 24D 2^29 scattered -> col-major | - | 7.603 (7.603 / 7.604) | **5.140 (5.139 / 5.142)** |
| `transpose_2d_32768_16384` | 2D 32768x16384 transpose [1,0] | 5.372 (5.370 / 5.373) | **5.370 (5.368 / 5.370)** | 20.778 (20.770 / 20.795) |
| `transpose_3d_1024_1024_512_102` | 3D 1024x1024x512 transpose [1,0,2] | 5.039 (5.037 / 5.042) | **5.036 (5.035 / 5.042)** | 7.334 (7.333 / 7.347) |
| `transpose_3d_1024_1024_512_201` | 3D 1024x1024x512 transpose [2,0,1] | 5.015 (5.015 / 5.017) | **5.009 (5.008 / 5.010)** | 27.418 (27.409 / 27.421) |

## Reusing output

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs CUDA copy_read_into (ms) | cuTENSOR (ms) | PyTorch CUDA (ms) |
|---|---|---:|---:|---:|
| `cyclic_18d_3` | 18D 3^18 cyclic [1,2,...,0] | 9.785 (9.785 / 9.786) | **6.210 (6.075 / 6.279)** | 7.145 (7.143 / 7.149) |
| `reverse_18d_3` | 18D 3^18 reverse | 8.622 (8.438 / 8.623) | **8.618 (8.524 / 8.620)** | 29.404 (29.400 / 29.414) |
| `reverse_23d_128x2` | 23D 128x2^22 reverse | 7.566 (7.563 / 7.569) | **7.557 (7.557 / 7.564)** | 40.411 (40.406 / 40.457) |
| `rotation_6d_64_32_32_32_16_16` | 6D 64x32^3x16^2 rotation [5,0,4,1,3,2] | 7.163 (6.943 / 7.196) | **5.135 (5.134 / 5.136)** | 5.550 (5.546 / 5.560) |
| `tn_light_415_24d_contiguous_same_perm_gpu` | 24D 2^29 contiguous source, TN light 415 permutation | 6.007 (5.955 / 6.055) | 5.449 (5.246 / 5.525) | **5.092 (5.091 / 5.094)** |
| `tn_light_415_24d_scattered_to_colmajor_gpu` | 24D 2^29 scattered -> col-major | - | 5.457 (5.241 / 5.502) | **5.137 (5.136 / 5.139)** |
| `transpose_2d_32768_16384` | 2D 32768x16384 transpose [1,0] | 5.371 (5.370 / 5.373) | **5.316 (5.314 / 5.324)** | 20.772 (20.766 / 20.790) |
| `transpose_3d_1024_1024_512_102` | 3D 1024x1024x512 transpose [1,0,2] | **5.036 (5.036 / 5.037)** | 5.151 (5.148 / 5.158) | 7.325 (7.323 / 7.328) |
| `transpose_3d_1024_1024_512_201` | 3D 1024x1024x512 transpose [2,0,1] | **5.011 (5.010 / 5.013)** | 5.144 (5.137 / 5.147) | 27.400 (27.396 / 27.403) |
