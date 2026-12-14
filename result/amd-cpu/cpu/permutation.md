# CPU Permutation Benchmark Results

- Target profile: `amd-cpu`
- Suite: `cpu/permutation`
- Suite file: `benchmarks/cpu/permutation.yaml`
- Timestamp: `2026-12-14T19:47:44.935756+00:00`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

## CPU Information

- Model: `AMD EPYC 7763 64-Core Processor`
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
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 66.282 (65.998 / 66.604) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 61.065 (60.775 / 61.478) | 86.235 (83.937 / 95.131) | **59.534 (57.672 / 75.888)** | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **69.664 (68.434 / 69.984)** | - | - | 69.990 (69.486 / 70.308) |
| `reverse_15d_3` | 15D 3^15 reverse | 105.791 (104.015 / 107.170) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **95.482 (94.348 / 96.345)** | 275.581 (270.020 / 297.722) | 112.381 (109.715 / 130.200) | - |
| `reverse_23d_2` | 23D 2^23 reverse | **30.821 (30.768 / 31.013)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 59.041 (58.885 / 59.381) | 265.567 (254.597 / 277.667) | 67.946 (66.655 / 68.650) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **1342.595 (1338.216 / 1361.884)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 1391.682 (1380.078 / 1404.361) | 2034.739 (2024.596 / 2045.082) | 1641.652 (1630.896 / 1680.924) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | **67.841 (67.275 / 69.097)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 68.384 (68.049 / 69.179) | 124.990 (122.331 / 126.694) | 82.193 (81.343 / 82.985) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | **71.007 (69.997 / 71.372)** | - | 73.277 (73.004 / 73.752) | 338.192 (337.285 / 344.588) | 84.553 (84.225 / 84.799) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **8.610 (8.413 / 8.831)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 21.256 (21.081 / 21.388) | 50.345 (50.116 / 50.833) | 33.305 (33.149 / 33.580) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 84.640 (84.137 / 85.299) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **82.086 (81.307 / 82.927)** | 108.986 (107.626 / 109.328) | 107.132 (104.156 / 107.824) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 90.274 (89.656 / 91.045) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **85.784 (85.122 / 86.448)** | 149.222 (148.024 / 150.313) | 139.088 (137.368 / 140.248) | - |

## Threads: 4

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 22.757 (22.479 / 22.954) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **20.498 (19.807 / 20.753)** | 88.975 (87.971 / 111.459) | 20.948 (20.038 / 40.314) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **68.575 (68.259 / 69.096)** | - | - | 69.000 (67.648 / 69.918) |
| `reverse_15d_3` | 15D 3^15 reverse | 60.364 (59.737 / 61.206) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 57.120 (56.949 / 58.600) | 331.478 (325.624 / 353.379) | **50.730 (46.498 / 76.615)** | - |
| `reverse_23d_2` | 23D 2^23 reverse | **27.094 (26.856 / 27.593)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 44.458 (44.348 / 44.665) | 295.363 (280.685 / 300.715) | 29.078 (28.318 / 34.408) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | 540.857 (508.502 / 581.298) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **525.627 (517.597 / 575.089)** | 2078.581 (2061.989 / 2083.314) | 732.645 (685.234 / 758.157) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | 25.075 (24.821 / 25.373) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **23.859 (23.616 / 24.482)** | 132.415 (131.076 / 132.760) | 39.051 (36.188 / 39.807) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 27.011 (26.844 / 27.193) | - | **26.221 (25.864 / 27.096)** | 346.743 (341.368 / 351.187) | 41.811 (38.799 / 42.760) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **3.435 (3.399 / 3.492)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 7.345 (7.261 / 7.464) | 51.035 (50.579 / 51.265) | 14.723 (14.513 / 15.165) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | **28.344 (28.149 / 28.568)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 28.490 (28.355 / 28.953) | 114.468 (112.662 / 115.482) | 44.283 (43.422 / 44.488) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 28.092 (27.869 / 28.215) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **27.060 (26.873 / 27.261)** | 153.288 (152.797 / 155.470) | 59.427 (58.015 / 60.146) | - |
