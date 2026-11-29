# CPU Permutation Benchmark Results

- Target profile: `amd-cpu`
- Suite: `cpu/permutation`
- Suite file: `benchmarks/cpu/permutation.yaml`
- Timestamp: `2026-11-29T19:44:54.744552+00:00`
- tenferro-rs commit: `1ba9f33521691170c763dfce9b6c9bb56ca523c2`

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
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 62.660 (62.491 / 62.914) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 64.898 (64.710 / 65.349) | 83.333 (81.035 / 101.096) | **61.340 (60.519 / 86.612)** | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **71.151 (68.554 / 71.776)** | - | - | 71.510 (68.752 / 71.865) |
| `reverse_15d_3` | 15D 3^15 reverse | 109.244 (108.180 / 111.437) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **97.743 (96.817 / 99.090)** | 273.533 (270.932 / 288.480) | 116.233 (113.872 / 133.797) | - |
| `reverse_23d_2` | 23D 2^23 reverse | **31.250 (30.938 / 31.633)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 59.411 (59.086 / 60.251) | 295.631 (290.724 / 297.251) | 73.945 (69.886 / 79.349) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **1341.818 (1335.453 / 1356.648)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 1414.562 (1404.579 / 1435.419) | 2054.605 (2030.625 / 2058.267) | 1685.849 (1669.131 / 1705.224) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | 72.141 (69.797 / 72.416) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **71.828 (70.141 / 73.479)** | 126.254 (123.699 / 126.988) | 84.597 (83.255 / 85.814) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | **76.013 (73.492 / 76.357)** | - | 77.222 (74.581 / 77.719) | 335.301 (333.487 / 335.762) | 84.532 (83.854 / 85.086) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **7.700 (7.638 / 7.786)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 21.340 (21.031 / 21.780) | 50.563 (50.451 / 50.690) | 33.605 (33.433 / 33.715) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 85.814 (82.379 / 86.912) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **80.793 (80.435 / 82.482)** | 111.889 (107.822 / 112.542) | 107.397 (105.842 / 108.939) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 85.216 (83.305 / 85.842) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **83.596 (82.132 / 84.391)** | 149.187 (147.893 / 150.177) | 138.587 (137.716 / 139.193) | - |

## Threads: 4

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 21.814 (21.503 / 22.097) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 20.181 (19.989 / 20.362) | 81.536 (79.246 / 93.412) | **19.520 (18.935 / 48.687)** | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | 70.717 (68.868 / 71.674) | - | - | **70.552 (69.543 / 71.254)** |
| `reverse_15d_3` | 15D 3^15 reverse | 60.580 (59.855 / 61.154) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 56.435 (55.849 / 57.069) | 277.275 (272.070 / 295.975) | **49.446 (43.730 / 68.418)** | - |
| `reverse_23d_2` | 23D 2^23 reverse | **25.370 (24.457 / 26.180)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 44.782 (44.600 / 45.051) | 294.886 (288.008 / 304.353) | 27.907 (27.338 / 28.543) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **499.044 (490.868 / 562.122)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 549.948 (504.158 / 560.322) | 2054.623 (2022.449 / 2063.005) | 682.907 (666.749 / 732.460) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | 23.826 (23.657 / 24.135) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **23.479 (23.194 / 23.598)** | 126.845 (125.755 / 127.426) | 38.180 (35.408 / 39.025) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 26.457 (26.198 / 26.611) | - | **25.302 (25.131 / 25.549)** | 339.179 (336.349 / 355.507) | 38.789 (36.905 / 39.780) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **3.641 (3.532 / 3.807)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 7.520 (7.395 / 7.626) | 49.719 (49.514 / 49.857) | 14.422 (14.220 / 14.736) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 28.965 (28.614 / 29.622) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **28.759 (28.471 / 29.167)** | 110.967 (107.100 / 111.735) | 42.938 (42.181 / 43.270) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | **27.726 (27.641 / 28.052)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 28.016 (27.682 / 28.193) | 149.872 (148.648 / 150.020) | 56.753 (56.184 / 57.197) | - |
