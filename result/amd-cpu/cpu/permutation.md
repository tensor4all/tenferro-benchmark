# CPU Permutation Benchmark Results

- Target profile: `amd-cpu`
- Suite: `cpu/permutation`
- Suite file: `benchmarks/cpu/permutation.yaml`
- Timestamp: `2027-01-01T19:11:55.039122+00:00`
- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`

## CPU Information

- Model: `AMD EPYC 9V45 96-Core Processor`
- Vendor: `AuthenticAMD`
- Logical CPUs: `4`
- Sockets: `1`
- Cores per socket: `2`
- Threads per core: `2`
- NUMA nodes: `1`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-7.0.0-1024-azure-x86_64-with-glibc2.39`
- L3 domains (shared CPUs): `0-3`
- Container: `devcontainer`

Thread counts are controlled via `RAYON_NUM_THREADS` / `OMP_NUM_THREADS` / `JULIA_NUM_THREADS`; no CPU-affinity pinning (`taskset` / `numactl`) was applied. The controlled thread environment is recorded per thread count in the run's `run_t<N>.yaml`.

`tenferro-rs` measures `TypedTensorView::transpose_view` followed by `BackendSession::to_contiguous_read`; one shared session is entered before timing, and input view descriptors and metadata-only `transpose_view` are built outside the timed region. Materialization accepts arbitrary source strides. Every backend allocates a fresh destination inside each timed call, so the table compares allocation-inclusive end-to-end materialization rather than destination-reuse copy kernels. `hptt` only participates in patterns with a contiguous source and destination. Correctness is verified against an internal, untimed odometer reference before any timing; a `FAILED` cell means that backend's output did not match the reference for that pattern.

## Threads: 1

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 45.136 (44.903 / 46.039) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **42.630 (42.316 / 43.086)** | 56.728 (55.392 / 74.524) | 54.081 (52.339 / 69.388) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **48.236 (48.197 / 48.420)** | - | - | 48.913 (48.838 / 49.077) |
| `reverse_15d_3` | 15D 3^15 reverse | 75.146 (74.124 / 76.195) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **63.779 (62.624 / 65.723)** | 239.332 (234.793 / 254.717) | 107.014 (102.284 / 126.177) | - |
| `reverse_23d_2` | 23D 2^23 reverse | **17.646 (17.601 / 17.672)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 34.344 (34.260 / 34.562) | 211.210 (207.928 / 214.757) | 58.785 (57.387 / 60.824) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **850.143 (842.992 / 904.196)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 862.274 (848.498 / 871.048) | 1115.277 (1095.976 / 1140.720) | 1121.312 (1039.258 / 1125.854) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | 44.558 (44.427 / 45.054) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **43.531 (43.442 / 44.492)** | 80.442 (79.660 / 80.691) | 75.256 (74.265 / 75.903) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 43.559 (42.917 / 44.427) | - | **42.790 (42.728 / 43.016)** | 189.629 (182.828 / 191.018) | 77.911 (76.755 / 78.272) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **5.414 (5.369 / 5.448)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 13.603 (13.582 / 13.644) | 32.807 (32.717 / 33.573) | 21.822 (21.612 / 22.056) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | **49.213 (49.059 / 49.310)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 49.272 (49.103 / 49.447) | 64.258 (63.402 / 65.223) | 63.346 (63.050 / 63.837) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 60.931 (60.658 / 61.584) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **59.984 (59.554 / 61.048)** | 115.536 (114.331 / 116.422) | 80.133 (77.800 / 80.836) | - |

## Threads: 4

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 16.242 (16.135 / 16.352) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **14.315 (14.046 / 14.390)** | 55.814 (52.618 / 71.473) | 18.978 (17.967 / 36.813) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **49.792 (49.587 / 49.907)** | - | - | 50.967 (50.693 / 51.163) |
| `reverse_15d_3` | 15D 3^15 reverse | 42.036 (41.311 / 42.394) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **40.030 (39.445 / 40.313)** | 236.197 (231.899 / 251.556) | 43.513 (41.452 / 62.384) | - |
| `reverse_23d_2` | 23D 2^23 reverse | **17.063 (16.839 / 17.182)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 28.573 (28.536 / 28.736) | 210.658 (209.765 / 212.196) | 22.274 (22.102 / 23.855) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **306.323 (304.834 / 353.704)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 324.773 (323.007 / 339.370) | 1124.859 (1104.383 / 1137.852) | 485.907 (470.657 / 533.674) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | **15.698 (15.519 / 15.762)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 16.195 (16.150 / 16.353) | 78.169 (77.562 / 78.914) | 35.215 (34.782 / 35.574) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | **22.283 (22.103 / 22.750)** | - | 22.753 (22.633 / 23.798) | 179.553 (177.977 / 182.100) | 37.365 (34.664 / 37.780) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **2.435 (2.418 / 2.456)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 5.637 (5.578 / 5.864) | 34.622 (34.379 / 34.720) | 10.357 (9.767 / 10.547) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 17.365 (17.095 / 17.802) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **16.752 (16.648 / 17.091)** | 66.841 (64.829 / 67.108) | 30.601 (29.677 / 31.010) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 20.970 (20.811 / 21.132) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **20.472 (20.414 / 20.756)** | 120.479 (119.758 / 120.620) | 43.475 (42.096 / 44.088) | - |
