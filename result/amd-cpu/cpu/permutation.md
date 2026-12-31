# CPU Permutation Benchmark Results

- Target profile: `amd-cpu`
- Suite: `cpu/permutation`
- Suite file: `benchmarks/cpu/permutation.yaml`
- Timestamp: `2026-12-31T19:58:06.656075+00:00`
- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`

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
- Python platform: `Linux-7.0.0-1024-azure-x86_64-with-glibc2.39`
- L3 domains (shared CPUs): `0-3`
- Container: `devcontainer`

Thread counts are controlled via `RAYON_NUM_THREADS` / `OMP_NUM_THREADS` / `JULIA_NUM_THREADS`; no CPU-affinity pinning (`taskset` / `numactl`) was applied. The controlled thread environment is recorded per thread count in the run's `run_t<N>.yaml`.

`tenferro-rs` measures `TypedTensorView::transpose_view` followed by `BackendSession::to_contiguous_read`; one shared session is entered before timing, and input view descriptors and metadata-only `transpose_view` are built outside the timed region. Materialization accepts arbitrary source strides. Every backend allocates a fresh destination inside each timed call, so the table compares allocation-inclusive end-to-end materialization rather than destination-reuse copy kernels. `hptt` only participates in patterns with a contiguous source and destination. Correctness is verified against an internal, untimed odometer reference before any timing; a `FAILED` cell means that backend's output did not match the reference for that pattern.

## Threads: 1

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 66.840 (66.610 / 67.133) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 61.895 (61.828 / 62.161) | 82.011 (78.940 / 106.456) | **58.056 (57.483 / 83.742)** | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **68.255 (67.986 / 68.359)** | - | - | 68.401 (67.751 / 68.829) |
| `reverse_15d_3` | 15D 3^15 reverse | 109.327 (107.789 / 110.914) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **97.356 (95.708 / 98.021)** | 295.139 (289.873 / 306.775) | 113.730 (112.360 / 134.571) | - |
| `reverse_23d_2` | 23D 2^23 reverse | **32.630 (32.461 / 32.737)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 59.937 (59.708 / 60.081) | 273.040 (254.467 / 275.790) | 70.239 (68.764 / 72.897) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **1408.064 (1394.084 / 1418.041)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 1417.688 (1399.648 / 1438.129) | 1981.606 (1966.717 / 2001.652) | 1639.905 (1629.418 / 1673.030) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | **67.554 (66.687 / 67.750)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 69.648 (68.895 / 69.939) | 123.048 (121.945 / 123.451) | 80.652 (80.391 / 81.152) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | **71.483 (70.654 / 71.687)** | - | 74.568 (73.844 / 74.846) | 329.410 (322.926 / 339.286) | 78.417 (77.473 / 78.839) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **8.577 (8.493 / 8.876)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 20.839 (20.739 / 21.039) | 49.111 (48.810 / 49.320) | 32.272 (32.037 / 32.451) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 84.044 (82.918 / 84.731) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **80.831 (79.783 / 81.427)** | 108.867 (104.956 / 109.853) | 103.158 (101.355 / 104.800) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 88.020 (87.339 / 88.640) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **83.797 (82.445 / 84.771)** | 145.894 (144.071 / 146.176) | 134.887 (133.124 / 135.387) | - |

## Threads: 4

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 23.089 (22.785 / 23.150) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 20.423 (20.019 / 21.122) | 83.147 (79.482 / 105.066) | **19.458 (19.347 / 46.503)** | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **68.426 (67.112 / 69.043)** | - | - | 68.778 (68.030 / 69.072) |
| `reverse_15d_3` | 15D 3^15 reverse | 62.137 (61.534 / 62.757) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 56.658 (56.365 / 57.395) | 295.763 (290.010 / 309.586) | **47.767 (44.782 / 66.726)** | - |
| `reverse_23d_2` | 23D 2^23 reverse | **28.385 (28.052 / 28.783)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 45.107 (44.969 / 45.352) | 288.750 (282.376 / 294.302) | 28.401 (27.939 / 28.739) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | 572.427 (528.603 / 609.938) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **564.785 (552.729 / 611.924)** | 2032.885 (2021.878 / 2045.405) | 724.119 (688.392 / 731.429) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | 24.275 (23.859 / 24.422) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **23.563 (23.168 / 23.871)** | 123.915 (122.863 / 124.409) | 39.170 (37.919 / 40.085) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 47.336 (27.140 / 52.549) | - | **26.434 (25.660 / 26.869)** | 332.599 (331.741 / 335.050) | 39.514 (38.176 / 40.727) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **3.773 (3.661 / 3.959)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 8.137 (8.049 / 8.315) | 50.641 (50.500 / 50.960) | 14.637 (14.451 / 14.839) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 29.291 (28.812 / 29.701) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **29.252 (28.988 / 29.573)** | 110.665 (108.402 / 110.760) | 42.823 (40.539 / 43.249) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 28.901 (28.549 / 29.359) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **28.453 (28.004 / 28.961)** | 150.250 (148.397 / 151.750) | 58.491 (58.129 / 58.822) | - |
