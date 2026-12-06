# CPU Permutation Benchmark Results

- Target profile: `amd-cpu`
- Suite: `cpu/permutation`
- Suite file: `benchmarks/cpu/permutation.yaml`
- Timestamp: `2026-12-06T19:46:11.661018+00:00`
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
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 66.673 (66.432 / 66.914) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 60.191 (60.054 / 60.459) | 79.697 (78.159 / 94.492) | **57.777 (56.457 / 83.166)** | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | 68.038 (67.170 / 68.424) | - | - | **67.982 (67.313 / 68.260)** |
| `reverse_15d_3` | 15D 3^15 reverse | 109.655 (107.609 / 118.315) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **96.285 (95.183 / 97.185)** | 285.851 (277.334 / 300.132) | 111.946 (110.575 / 130.938) | - |
| `reverse_23d_2` | 23D 2^23 reverse | **32.187 (31.946 / 32.517)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 59.642 (59.597 / 59.899) | 275.140 (262.398 / 279.093) | 70.788 (69.532 / 72.349) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **1355.207 (1345.362 / 1370.016)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 1360.765 (1344.117 / 1371.722) | 2041.549 (2032.198 / 2064.389) | 1668.436 (1642.534 / 1695.055) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | **67.061 (66.571 / 67.302)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 69.204 (68.918 / 69.815) | 124.165 (121.329 / 124.413) | 78.585 (76.980 / 78.884) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | **70.624 (70.193 / 71.053)** | - | 72.770 (72.357 / 73.706) | 332.087 (330.154 / 333.063) | 82.026 (81.093 / 82.406) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **8.442 (8.359 / 8.818)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 20.718 (20.622 / 20.849) | 49.844 (49.783 / 49.928) | 32.746 (32.577 / 32.823) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 83.105 (82.838 / 84.029) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **81.316 (81.196 / 81.520)** | 108.160 (105.729 / 109.264) | 103.829 (101.816 / 105.043) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 85.140 (84.846 / 85.541) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **82.462 (81.931 / 83.188)** | 148.414 (146.237 / 149.833) | 139.322 (136.749 / 140.265) | - |

## Threads: 4

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 22.007 (21.930 / 22.239) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 19.933 (19.575 / 20.118) | 79.550 (77.744 / 99.717) | **19.187 (18.728 / 37.830)** | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **66.542 (65.702 / 67.043)** | - | - | 67.160 (66.023 / 67.654) |
| `reverse_15d_3` | 15D 3^15 reverse | 58.861 (58.619 / 59.760) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 55.261 (54.341 / 55.696) | 278.781 (275.248 / 293.975) | **48.633 (44.499 / 64.336)** | - |
| `reverse_23d_2` | 23D 2^23 reverse | **26.760 (26.438 / 27.647)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 43.480 (43.207 / 46.744) | 261.494 (258.196 / 267.548) | 27.206 (26.968 / 27.795) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | 561.530 (507.965 / 578.476) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **515.325 (507.219 / 567.702)** | 2021.522 (2014.259 / 2028.371) | 684.569 (666.912 / 730.756) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | 23.257 (23.030 / 23.391) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **22.853 (22.596 / 23.206)** | 123.044 (122.252 / 123.791) | 36.124 (35.183 / 38.259) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 25.657 (25.348 / 26.008) | - | **25.215 (24.946 / 25.437)** | 331.232 (329.833 / 332.607) | 40.751 (39.898 / 40.895) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **3.526 (3.494 / 3.578)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 7.676 (7.574 / 7.928) | 49.938 (49.745 / 50.019) | 14.395 (14.242 / 14.679) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 28.934 (28.352 / 29.490) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **28.465 (28.363 / 28.811)** | 109.231 (107.046 / 110.266) | 42.644 (41.321 / 43.026) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 27.734 (27.489 / 28.007) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **27.502 (27.348 / 27.786)** | 148.059 (147.414 / 148.559) | 55.532 (53.525 / 56.623) | - |
