# CPU Permutation Benchmark Results

- Target profile: `amd-cpu`
- Suite: `cpu/permutation`
- Suite file: `benchmarks/cpu/permutation.yaml`
- Timestamp: `2026-12-02T19:19:43.557404+00:00`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

## CPU Information

- Model: `Intel(R) Xeon(R) 6973P-C`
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
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 55.510 (54.959 / 56.410) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 51.309 (50.770 / 51.954) | 76.128 (70.250 / 80.421) | **49.945 (49.256 / 59.208)** | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **53.777 (53.589 / 55.244)** | - | - | 54.311 (54.146 / 54.756) |
| `reverse_15d_3` | 15D 3^15 reverse | 85.059 (82.867 / 86.318) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **67.428 (67.077 / 68.094)** | 204.436 (195.997 / 212.580) | 103.130 (100.031 / 112.732) | - |
| `reverse_23d_2` | 23D 2^23 reverse | **29.713 (29.397 / 36.168)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 37.743 (36.874 / 40.082) | 70.705 (69.343 / 78.281) | 75.104 (72.646 / 77.841) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **952.689 (949.294 / 957.163)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 1030.231 (1028.743 / 1037.635) | 1521.341 (1489.528 / 1527.782) | 1076.616 (1043.482 / 1087.657) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | **46.258 (45.528 / 46.687)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 46.814 (46.208 / 47.294) | 102.575 (101.219 / 103.922) | 64.318 (63.332 / 64.645) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 49.720 (49.553 / 51.002) | - | **47.037 (46.933 / 48.178)** | 201.040 (195.691 / 202.526) | 63.688 (61.939 / 63.832) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **6.818 (6.765 / 6.890)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 13.851 (13.637 / 14.104) | 34.251 (33.998 / 34.485) | 15.757 (15.470 / 16.512) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 54.427 (54.137 / 54.662) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **54.110 (53.375 / 54.505)** | 65.189 (63.488 / 66.046) | 70.163 (66.520 / 72.198) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 79.390 (72.329 / 82.602) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 78.122 (68.160 / 82.732) | 66.934 (64.174 / 67.533) | **66.093 (65.015 / 66.230)** | - |

## Threads: 4

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 19.641 (19.239 / 19.831) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **17.968 (17.682 / 18.437)** | 81.472 (75.124 / 84.186) | 18.579 (18.019 / 31.014) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | 57.330 (56.089 / 59.141) | - | - | **55.563 (54.855 / 56.881)** |
| `reverse_15d_3` | 15D 3^15 reverse | 50.878 (50.543 / 52.469) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 47.812 (46.792 / 48.729) | 238.274 (228.961 / 244.179) | **46.760 (42.253 / 60.607)** | - |
| `reverse_23d_2` | 23D 2^23 reverse | 52.807 (50.958 / 53.548) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 35.524 (34.859 / 36.042) | 165.941 (151.726 / 177.734) | **27.347 (26.154 / 27.755)** | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **403.432 (395.664 / 426.418)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 415.856 (405.518 / 446.466) | 1425.000 (1411.974 / 1433.046) | 439.704 (421.277 / 463.738) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | 18.105 (17.888 / 18.369) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **17.806 (17.678 / 17.975)** | 96.215 (93.432 / 98.572) | 29.429 (27.992 / 30.049) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 19.994 (19.724 / 20.630) | - | **18.959 (18.861 / 19.225)** | 210.122 (203.869 / 212.650) | 32.366 (31.906 / 32.884) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **2.321 (2.258 / 2.433)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 5.904 (5.814 / 6.043) | 37.108 (36.775 / 37.846) | 8.614 (7.954 / 8.879) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | **24.988 (24.581 / 25.323)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 25.074 (24.772 / 25.443) | 71.159 (70.449 / 73.110) | 34.769 (33.481 / 35.016) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | **23.824 (23.480 / 24.216)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 23.893 (23.542 / 24.228) | 69.694 (66.023 / 70.328) | 33.906 (31.923 / 34.608) | - |
