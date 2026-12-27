# CPU Permutation Benchmark Results

- Target profile: `amd-cpu`
- Suite: `cpu/permutation`
- Suite file: `benchmarks/cpu/permutation.yaml`
- Timestamp: `2026-12-27T19:49:21.236284+00:00`
- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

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
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 65.852 (65.586 / 66.097) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 60.934 (60.864 / 61.156) | 80.654 (79.199 / 103.319) | **58.282 (57.600 / 75.859)** | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **66.770 (66.408 / 67.961)** | - | - | 67.278 (66.626 / 67.632) |
| `reverse_15d_3` | 15D 3^15 reverse | 103.774 (103.179 / 104.994) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **94.544 (94.051 / 95.767)** | 272.685 (270.015 / 287.011) | 110.402 (108.350 / 136.128) | - |
| `reverse_23d_2` | 23D 2^23 reverse | **31.527 (31.441 / 31.649)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 59.433 (59.238 / 59.958) | 266.119 (261.406 / 267.838) | 67.004 (65.188 / 69.468) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **1315.953 (1304.076 / 1343.302)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 1335.946 (1332.618 / 1365.956) | 2010.729 (1991.577 / 2012.715) | 1621.158 (1609.836 / 1630.126) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | **66.155 (65.644 / 66.864)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 67.326 (66.912 / 68.209) | 121.948 (121.016 / 123.011) | 78.873 (76.990 / 79.257) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | **70.462 (69.858 / 70.877)** | - | 70.829 (69.927 / 71.723) | 328.742 (328.134 / 332.999) | 81.076 (79.880 / 82.162) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **7.934 (7.885 / 8.069)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 20.511 (20.338 / 20.641) | 49.623 (49.491 / 49.736) | 32.271 (32.110 / 32.376) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 80.019 (79.621 / 81.009) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **79.641 (78.591 / 80.152)** | 107.775 (105.607 / 108.101) | 102.721 (100.855 / 103.541) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 84.228 (83.991 / 84.453) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **82.059 (81.531 / 82.866)** | 146.462 (145.096 / 147.331) | 134.991 (133.575 / 135.593) | - |

## Threads: 4

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 21.461 (21.294 / 21.728) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **19.648 (19.489 / 19.921)** | 80.890 (79.579 / 107.269) | 20.810 (19.262 / 38.040) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **67.172 (66.034 / 67.619)** | - | - | 67.886 (66.944 / 68.300) |
| `reverse_15d_3` | 15D 3^15 reverse | 57.760 (57.508 / 58.561) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 53.627 (52.566 / 54.218) | 276.240 (270.953 / 283.458) | **44.618 (42.156 / 69.788)** | - |
| `reverse_23d_2` | 23D 2^23 reverse | **24.103 (23.544 / 24.672)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 43.823 (43.635 / 43.957) | 266.225 (258.957 / 267.955) | 26.882 (25.949 / 47.218) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | 546.951 (494.750 / 576.049) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **523.593 (487.360 / 563.703)** | 1997.112 (1987.127 / 2004.520) | 685.555 (670.589 / 733.367) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | 23.124 (22.770 / 23.598) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **22.694 (22.535 / 22.867)** | 122.070 (121.557 / 122.380) | 37.557 (37.048 / 37.807) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | **25.417 (25.283 / 26.409)** | - | 37.589 (36.823 / 40.264) | 330.633 (322.939 / 332.769) | 39.885 (39.350 / 40.201) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **3.684 (3.585 / 3.743)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 7.556 (7.484 / 7.710) | 49.902 (49.706 / 50.028) | 14.344 (13.898 / 14.574) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 28.284 (28.047 / 28.719) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **28.236 (28.025 / 28.546)** | 109.589 (107.759 / 110.045) | 42.907 (41.395 / 43.216) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 27.363 (27.256 / 27.646) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **27.071 (26.969 / 27.229)** | 147.362 (146.109 / 147.930) | 56.684 (56.026 / 57.008) | - |
