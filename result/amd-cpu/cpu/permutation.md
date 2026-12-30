# CPU Permutation Benchmark Results

- Target profile: `amd-cpu`
- Suite: `cpu/permutation`
- Suite file: `benchmarks/cpu/permutation.yaml`
- Timestamp: `2026-12-30T19:21:26.356524+00:00`
- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`

## CPU Information

- Model: `Intel(R) Xeon(R) 6975P-C`
- Vendor: `GenuineIntel`
- Logical CPUs: `4`
- Sockets: `1`
- Cores per socket: `2`
- Threads per core: `2`
- NUMA nodes: `1`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-7.0.0-1021-aws-x86_64-with-glibc2.39`
- L3 domains (shared CPUs): `0-3`
- Container: `devcontainer`

Thread counts are controlled via `RAYON_NUM_THREADS` / `OMP_NUM_THREADS` / `JULIA_NUM_THREADS`; no CPU-affinity pinning (`taskset` / `numactl`) was applied. The controlled thread environment is recorded per thread count in the run's `run_t<N>.yaml`.

`tenferro-rs` measures `TypedTensorView::transpose_view` followed by `BackendSession::to_contiguous_read`; one shared session is entered before timing, and input view descriptors and metadata-only `transpose_view` are built outside the timed region. Materialization accepts arbitrary source strides. Every backend allocates a fresh destination inside each timed call, so the table compares allocation-inclusive end-to-end materialization rather than destination-reuse copy kernels. `hptt` only participates in patterns with a contiguous source and destination. Correctness is verified against an internal, untimed odometer reference before any timing; a `FAILED` cell means that backend's output did not match the reference for that pattern.

## Threads: 1

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 53.790 (53.684 / 54.050) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 48.961 (48.829 / 49.179) | 70.469 (63.156 / 77.773) | **47.188 (44.604 / 55.738)** | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **52.374 (52.235 / 52.654)** | - | - | 52.684 (52.439 / 52.789) |
| `reverse_15d_3` | 15D 3^15 reverse | 73.721 (71.582 / 74.252) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **67.012 (66.195 / 68.182)** | 202.623 (198.474 / 205.100) | 96.839 (95.842 / 108.403) | - |
| `reverse_23d_2` | 23D 2^23 reverse | 39.168 (38.405 / 39.921) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **38.875 (38.616 / 39.211)** | 169.170 (157.726 / 171.081) | 74.164 (72.865 / 74.755) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **859.505 (846.735 / 863.762)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 861.431 (854.805 / 875.522) | 1350.604 (1341.824 / 1363.347) | 971.341 (953.037 / 979.286) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | 43.380 (43.150 / 43.817) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **42.802 (42.721 / 42.854)** | 82.539 (79.879 / 84.217) | 58.352 (58.067 / 59.223) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | **44.395 (44.238 / 44.470)** | - | 46.000 (45.770 / 46.221) | 189.500 (188.442 / 189.750) | 59.950 (58.923 / 62.373) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **8.043 (7.754 / 8.320)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 15.210 (14.985 / 15.373) | 38.392 (37.755 / 39.920) | 17.436 (17.209 / 17.520) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 52.313 (52.135 / 52.552) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **51.087 (50.977 / 51.157)** | 65.218 (63.609 / 65.956) | 63.862 (63.250 / 67.027) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 80.601 (79.949 / 81.292) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 67.867 (66.782 / 71.644) | 76.379 (75.665 / 80.774) | **63.249 (60.988 / 63.730)** | - |

## Threads: 4

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 17.815 (17.625 / 18.095) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **16.074 (16.013 / 16.120)** | 77.905 (65.647 / 78.561) | 17.631 (16.999 / 27.733) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **51.455 (51.309 / 51.505)** | - | - | 51.592 (51.494 / 51.784) |
| `reverse_15d_3` | 15D 3^15 reverse | 45.566 (45.333 / 46.078) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 44.625 (44.246 / 45.350) | 204.152 (200.536 / 209.034) | **38.021 (37.271 / 50.078)** | - |
| `reverse_23d_2` | 23D 2^23 reverse | **19.569 (18.310 / 19.723)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 30.431 (29.988 / 31.030) | 134.121 (121.646 / 143.318) | 20.239 (18.905 / 20.353) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | 346.231 (339.098 / 366.523) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **343.923 (341.089 / 377.706)** | 1264.819 (1253.715 / 1277.074) | 407.393 (402.039 / 426.172) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | **16.705 (16.578 / 16.877)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 16.775 (16.590 / 16.890) | 82.920 (82.031 / 83.184) | 26.969 (26.732 / 27.253) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 19.786 (19.425 / 20.044) | - | **17.598 (17.328 / 17.644)** | 187.154 (186.401 / 187.440) | 30.016 (28.836 / 30.194) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **2.281 (2.272 / 2.302)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 5.556 (5.469 / 5.647) | 40.610 (39.851 / 41.449) | 7.848 (7.613 / 8.011) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 20.750 (20.645 / 20.932) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **20.694 (20.580 / 20.825)** | 64.083 (63.441 / 64.506) | 30.719 (30.397 / 30.980) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 23.509 (23.248 / 23.650) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **22.864 (22.632 / 23.075)** | 69.336 (67.802 / 71.249) | 32.641 (32.066 / 32.853) | - |
