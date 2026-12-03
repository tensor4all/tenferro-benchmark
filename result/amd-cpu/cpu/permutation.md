# CPU Permutation Benchmark Results

- Target profile: `amd-cpu`
- Suite: `cpu/permutation`
- Suite file: `benchmarks/cpu/permutation.yaml`
- Timestamp: `2026-12-03T19:52:33.926252+00:00`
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
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 66.669 (66.555 / 66.910) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 62.351 (62.086 / 63.012) | 81.446 (79.475 / 99.574) | **58.968 (58.114 / 76.261)** | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **69.736 (69.014 / 70.540)** | - | - | 70.192 (69.510 / 70.910) |
| `reverse_15d_3` | 15D 3^15 reverse | 109.946 (109.149 / 110.680) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **98.406 (97.652 / 99.358)** | 292.971 (280.750 / 301.869) | 117.598 (114.453 / 136.070) | - |
| `reverse_23d_2` | 23D 2^23 reverse | **31.994 (31.838 / 32.145)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 60.351 (60.230 / 60.619) | 270.433 (268.407 / 271.537) | 76.031 (73.965 / 77.875) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **1382.601 (1375.436 / 1412.224)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 1403.116 (1398.087 / 1410.609) | 2039.747 (2034.565 / 2060.232) | 1662.670 (1648.175 / 1685.597) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | **69.626 (69.125 / 70.586)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 70.647 (70.566 / 71.535) | 123.012 (122.311 / 123.114) | 82.275 (81.312 / 82.635) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | **72.450 (71.595 / 72.950)** | - | 74.477 (74.299 / 75.109) | 331.062 (326.983 / 333.680) | 83.173 (79.233 / 83.716) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **8.565 (8.491 / 8.696)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 21.473 (21.365 / 21.633) | 50.168 (50.018 / 50.360) | 32.799 (32.641 / 33.076) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 84.982 (84.285 / 86.026) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **82.973 (82.798 / 83.928)** | 111.520 (107.351 / 111.709) | 104.889 (102.784 / 106.376) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 88.799 (88.441 / 90.071) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **85.733 (85.265 / 86.599)** | 148.377 (146.640 / 149.255) | 136.603 (135.961 / 137.323) | - |

## Threads: 4

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 21.864 (21.712 / 22.293) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 20.387 (19.587 / 20.583) | 86.914 (80.407 / 107.288) | **20.068 (19.302 / 40.114)** | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **69.572 (68.997 / 70.400)** | - | - | 70.036 (69.402 / 70.765) |
| `reverse_15d_3` | 15D 3^15 reverse | 60.438 (59.487 / 61.043) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 57.663 (56.807 / 58.193) | 289.356 (284.448 / 305.575) | **48.560 (44.949 / 75.253)** | - |
| `reverse_23d_2` | 23D 2^23 reverse | **27.022 (26.468 / 27.844)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 44.965 (44.783 / 45.379) | 312.073 (308.371 / 315.427) | 28.165 (27.785 / 28.626) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | 557.441 (504.027 / 582.618) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **527.388 (503.128 / 564.226)** | 2043.297 (2040.797 / 2049.978) | 689.324 (676.319 / 730.539) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | 23.410 (23.339 / 23.898) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **23.239 (22.866 / 23.626)** | 124.650 (123.864 / 124.959) | 39.819 (38.267 / 40.320) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 26.302 (26.033 / 26.689) | - | **25.524 (25.206 / 27.794)** | 333.112 (331.613 / 333.421) | 42.795 (37.749 / 49.426) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **3.763 (3.699 / 3.835)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 7.639 (7.592 / 7.915) | 48.117 (47.901 / 48.567) | 14.410 (14.321 / 14.724) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 29.387 (29.142 / 29.581) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **28.965 (28.709 / 29.270)** | 111.144 (107.390 / 111.821) | 43.422 (43.008 / 44.572) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | **28.128 (27.857 / 28.674)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 28.131 (27.940 / 28.250) | 149.610 (148.161 / 150.185) | 57.118 (55.144 / 58.438) | - |
