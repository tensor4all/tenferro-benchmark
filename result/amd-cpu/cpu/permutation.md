# CPU Permutation Benchmark Results

- Target profile: `amd-cpu`
- Suite: `cpu/permutation`
- Suite file: `benchmarks/cpu/permutation.yaml`
- Timestamp: `2026-12-13T19:33:37.224828+00:00`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

## CPU Information

- Model: `INTEL(R) XEON(R) PLATINUM 8573C`
- Vendor: `GenuineIntel`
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
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 60.871 (59.845 / 62.242) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **56.215 (55.447 / 57.005)** | 74.645 (71.594 / 79.927) | 61.980 (60.562 / 69.017) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **67.847 (67.261 / 68.345)** | - | - | 69.825 (68.670 / 70.481) |
| `reverse_15d_3` | 15D 3^15 reverse | 110.460 (109.169 / 111.181) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **99.945 (97.755 / 102.153)** | 139.032 (129.506 / 151.981) | 136.400 (134.398 / 150.710) | - |
| `reverse_23d_2` | 23D 2^23 reverse | **26.436 (26.260 / 26.774)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 33.179 (32.652 / 34.061) | 80.919 (79.615 / 83.464) | 100.202 (99.043 / 101.321) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **1194.836 (1191.975 / 1205.615)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 1238.957 (1231.412 / 1247.078) | 1707.319 (1689.447 / 1717.491) | 1278.542 (1268.539 / 1290.490) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | **54.790 (53.780 / 55.581)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 55.002 (53.620 / 57.716) | 94.969 (94.082 / 96.618) | 75.912 (73.759 / 76.488) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 60.792 (60.084 / 61.204) | - | **57.662 (56.781 / 58.376)** | 218.510 (216.036 / 222.646) | 74.556 (73.569 / 75.728) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **5.686 (5.657 / 5.732)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 16.019 (15.779 / 16.161) | 28.578 (28.076 / 29.161) | 17.295 (17.031 / 17.915) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 70.295 (68.676 / 70.912) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **67.782 (67.097 / 68.505)** | 83.311 (82.777 / 84.580) | 82.993 (80.440 / 84.151) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 128.606 (120.756 / 152.419) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 104.343 (97.229 / 107.671) | 90.953 (88.137 / 92.854) | **80.149 (77.596 / 82.003)** | - |

## Threads: 4

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 22.356 (21.741 / 22.550) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **20.156 (19.974 / 20.564)** | 73.986 (67.427 / 79.330) | 22.352 (20.336 / 32.554) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **67.310 (66.849 / 68.430)** | - | - | 69.406 (68.529 / 72.429) |
| `reverse_15d_3` | 15D 3^15 reverse | 61.344 (60.817 / 62.675) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **60.793 (60.173 / 61.255)** | 149.405 (139.478 / 158.099) | 62.939 (60.327 / 79.206) | - |
| `reverse_23d_2` | 23D 2^23 reverse | **29.517 (29.010 / 31.063)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 33.056 (32.519 / 33.881) | 80.039 (79.158 / 80.354) | 32.747 (31.842 / 34.838) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **468.921 (455.089 / 497.977)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 479.135 (475.675 / 514.870) | 1841.148 (1816.724 / 1849.452) | 588.500 (532.251 / 596.817) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | 21.587 (21.123 / 22.458) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **21.117 (20.913 / 21.318)** | 96.879 (95.436 / 98.459) | 35.120 (33.346 / 35.323) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 22.151 (21.953 / 23.034) | - | **21.809 (21.443 / 22.304)** | 218.308 (213.531 / 224.693) | 36.933 (35.298 / 37.463) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **2.333 (2.282 / 2.350)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 6.625 (6.508 / 6.818) | 26.779 (26.351 / 27.588) | 9.860 (9.274 / 10.303) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 30.955 (30.404 / 31.136) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **30.787 (30.447 / 31.337)** | 84.134 (83.439 / 85.281) | 36.523 (32.897 / 36.620) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 27.380 (26.845 / 28.010) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **26.985 (26.686 / 27.853)** | 90.336 (87.975 / 91.442) | 35.344 (34.210 / 36.559) | - |
