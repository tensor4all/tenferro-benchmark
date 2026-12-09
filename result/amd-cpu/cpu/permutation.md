# CPU Permutation Benchmark Results

- Target profile: `amd-cpu`
- Suite: `cpu/permutation`
- Suite file: `benchmarks/cpu/permutation.yaml`
- Timestamp: `2026-12-09T19:27:46.779725+00:00`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

## CPU Information

- Model: `AMD EPYC 9V74 80-Core Processor`
- Vendor: `AuthenticAMD`
- Logical CPUs: `4`
- Sockets: `1`
- Cores per socket: `2`
- Threads per core: `2`
- NUMA nodes: `1`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-7.0.0-1020-azure-x86_64-with-glibc2.39`
- L3 domains (shared CPUs): `0-3`
- Container: `devcontainer`

Thread counts are controlled via `RAYON_NUM_THREADS` / `OMP_NUM_THREADS` / `JULIA_NUM_THREADS`; no CPU-affinity pinning (`taskset` / `numactl`) was applied. The controlled thread environment is recorded per thread count in the run's `run_t<N>.yaml`.

`tenferro-rs` measures `TypedTensorView::transpose_view` followed by `BackendSession::to_contiguous_read`; one shared session is entered before timing, and input view descriptors and metadata-only `transpose_view` are built outside the timed region. Materialization accepts arbitrary source strides. Every backend allocates a fresh destination inside each timed call, so the table compares allocation-inclusive end-to-end materialization rather than destination-reuse copy kernels. `hptt` only participates in patterns with a contiguous source and destination. Correctness is verified against an internal, untimed odometer reference before any timing; a `FAILED` cell means that backend's output did not match the reference for that pattern.

## Threads: 1

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 55.574 (55.447 / 55.685) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **54.788 (54.577 / 54.955)** | 72.839 (70.253 / 93.615) | 63.592 (63.305 / 78.904) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | 57.984 (55.475 / 58.227) | - | - | **57.953 (55.417 / 58.261)** |
| `reverse_15d_3` | 15D 3^15 reverse | 101.470 (99.552 / 102.856) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **91.887 (89.837 / 93.266)** | 218.940 (217.226 / 228.176) | 109.039 (107.386 / 126.777) | - |
| `reverse_23d_2` | 23D 2^23 reverse | **26.571 (26.479 / 26.658)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 48.806 (48.626 / 48.949) | 253.496 (249.510 / 254.965) | 66.544 (65.907 / 82.761) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **1266.284 (1238.121 / 1285.981)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 1293.978 (1281.784 / 1309.082) | 1403.976 (1385.103 / 1420.691) | 1680.392 (1672.437 / 1682.620) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | **63.552 (62.369 / 63.750)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 64.396 (63.080 / 64.801) | 93.729 (91.451 / 93.982) | 80.657 (79.242 / 81.167) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | **64.884 (64.035 / 65.133)** | - | 65.726 (65.016 / 65.977) | 262.635 (255.677 / 264.864) | 81.564 (77.575 / 82.689) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **7.878 (7.842 / 8.054)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 18.005 (17.951 / 18.071) | 38.938 (38.843 / 39.007) | 29.259 (29.062 / 29.413) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 73.099 (71.035 / 73.539) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **72.581 (72.244 / 73.774)** | 89.193 (88.001 / 89.484) | 75.798 (74.958 / 76.132) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 78.719 (77.711 / 79.228) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **78.128 (76.440 / 78.381)** | 133.189 (131.566 / 133.632) | 114.844 (112.652 / 115.533) | - |

## Threads: 4

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 19.402 (19.212 / 19.524) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **18.431 (18.187 / 18.588)** | 71.878 (70.133 / 85.269) | 21.860 (21.233 / 44.517) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **57.288 (56.016 / 57.341)** | - | - | 59.186 (58.897 / 60.593) |
| `reverse_15d_3` | 15D 3^15 reverse | 54.712 (54.293 / 55.199) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 47.856 (47.238 / 48.602) | 221.793 (219.520 / 236.786) | **47.103 (42.319 / 72.282)** | - |
| `reverse_23d_2` | 23D 2^23 reverse | **19.798 (19.575 / 20.308)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 38.800 (36.044 / 39.249) | 268.615 (267.188 / 269.891) | 26.675 (26.236 / 27.562) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **478.261 (461.282 / 527.995)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 495.513 (481.620 / 528.252) | 1400.827 (1391.218 / 1403.063) | 703.972 (655.990 / 716.916) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | 21.122 (20.751 / 21.462) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **20.596 (20.322 / 20.978)** | 94.429 (92.875 / 94.616) | 38.477 (35.572 / 38.934) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 23.306 (23.143 / 23.557) | - | **22.563 (22.332 / 22.898)** | 264.985 (263.624 / 265.430) | 41.046 (40.019 / 41.420) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **3.100 (3.080 / 3.128)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 6.848 (6.742 / 7.040) | 39.320 (39.277 / 39.400) | 12.709 (12.467 / 12.940) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 27.013 (26.748 / 27.178) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **26.563 (26.402 / 26.719)** | 90.790 (86.773 / 90.905) | 36.914 (36.066 / 37.269) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 26.999 (26.753 / 27.216) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **26.503 (26.382 / 26.703)** | 134.225 (133.367 / 134.599) | 50.624 (49.885 / 51.320) | - |
