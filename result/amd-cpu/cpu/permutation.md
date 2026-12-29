# CPU Permutation Benchmark Results

- Target profile: `amd-cpu`
- Suite: `cpu/permutation`
- Suite file: `benchmarks/cpu/permutation.yaml`
- Timestamp: `2026-12-28T19:36:32.092994+00:00`
- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`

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
- Python platform: `Linux-7.0.0-1024-azure-x86_64-with-glibc2.39`
- L3 domains (shared CPUs): `0-3`
- Container: `devcontainer`

Thread counts are controlled via `RAYON_NUM_THREADS` / `OMP_NUM_THREADS` / `JULIA_NUM_THREADS`; no CPU-affinity pinning (`taskset` / `numactl`) was applied. The controlled thread environment is recorded per thread count in the run's `run_t<N>.yaml`.

`tenferro-rs` measures `TypedTensorView::transpose_view` followed by `BackendSession::to_contiguous_read`; one shared session is entered before timing, and input view descriptors and metadata-only `transpose_view` are built outside the timed region. Materialization accepts arbitrary source strides. Every backend allocates a fresh destination inside each timed call, so the table compares allocation-inclusive end-to-end materialization rather than destination-reuse copy kernels. `hptt` only participates in patterns with a contiguous source and destination. Correctness is verified against an internal, untimed odometer reference before any timing; a `FAILED` cell means that backend's output did not match the reference for that pattern.

## Threads: 1

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 56.882 (56.703 / 57.161) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **55.961 (55.793 / 56.435)** | 75.024 (72.894 / 90.411) | 65.001 (64.235 / 88.735) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **57.589 (55.559 / 58.186)** | - | - | 57.745 (55.465 / 58.093) |
| `reverse_15d_3` | 15D 3^15 reverse | 105.099 (103.776 / 106.076) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **94.124 (93.465 / 96.343)** | 240.338 (232.099 / 247.914) | 115.516 (112.960 / 139.048) | - |
| `reverse_23d_2` | 23D 2^23 reverse | **27.449 (27.366 / 27.662)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 49.455 (49.393 / 49.528) | 271.391 (266.802 / 282.245) | 68.119 (66.659 / 73.048) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **1309.621 (1296.937 / 1322.163)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 1318.334 (1312.200 / 1323.763) | 1413.238 (1393.947 / 1423.989) | 1702.721 (1694.913 / 1712.168) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | **63.964 (63.482 / 64.154)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 65.853 (63.886 / 66.156) | 94.907 (93.295 / 96.755) | 83.569 (82.726 / 84.815) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | **66.001 (65.424 / 66.367)** | - | 66.952 (65.754 / 67.086) | 266.657 (265.461 / 267.140) | 84.593 (84.186 / 84.797) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **8.770 (8.532 / 9.057)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 17.839 (17.663 / 17.969) | 39.846 (39.117 / 40.051) | 29.199 (28.462 / 29.811) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 73.909 (72.035 / 74.452) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **73.565 (70.953 / 74.603)** | 89.899 (86.978 / 90.073) | 77.045 (74.131 / 77.717) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 79.494 (77.630 / 80.152) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **78.833 (77.573 / 79.531)** | 137.209 (136.447 / 137.752) | 117.189 (114.887 / 118.242) | - |

## Threads: 4

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 19.917 (19.757 / 20.344) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **18.832 (18.587 / 19.372)** | 74.650 (71.974 / 90.714) | 22.639 (21.275 / 40.370) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **57.677 (55.382 / 57.858)** | - | - | 58.091 (56.886 / 58.524) |
| `reverse_15d_3` | 15D 3^15 reverse | 55.069 (54.658 / 55.699) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 49.191 (47.998 / 52.731) | 241.342 (230.404 / 253.580) | **48.776 (44.275 / 75.875)** | - |
| `reverse_23d_2` | 23D 2^23 reverse | **23.510 (23.196 / 25.171)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 36.071 (35.964 / 39.353) | 282.224 (278.393 / 284.053) | 26.348 (26.087 / 27.460) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **504.735 (479.126 / 537.141)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 522.810 (501.810 / 549.263) | 1398.785 (1390.415 / 1408.903) | 737.249 (707.732 / 745.366) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | **20.841 (20.553 / 21.330)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 21.270 (20.820 / 21.533) | 93.003 (90.525 / 94.131) | 37.189 (35.011 / 37.694) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 23.940 (23.745 / 24.243) | - | **22.703 (22.602 / 23.223)** | 268.819 (259.574 / 277.072) | 41.159 (40.287 / 41.791) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **3.224 (3.202 / 3.264)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 6.993 (6.872 / 7.131) | 39.498 (38.499 / 39.689) | 12.602 (11.855 / 13.072) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 27.072 (26.898 / 27.502) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **26.828 (26.695 / 27.286)** | 91.859 (88.632 / 92.042) | 37.093 (34.693 / 37.876) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 27.855 (27.489 / 28.003) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **27.390 (27.264 / 27.948)** | 137.752 (136.674 / 138.527) | 51.635 (49.847 / 52.435) | - |
