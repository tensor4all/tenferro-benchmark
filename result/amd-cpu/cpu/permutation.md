# CPU Permutation Benchmark Results

- Target profile: `amd-cpu`
- Suite: `cpu/permutation`
- Suite file: `benchmarks/cpu/permutation.yaml`
- Timestamp: `2026-12-10T19:48:14.151752+00:00`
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
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 67.698 (67.522 / 67.830) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 62.274 (61.969 / 62.472) | 81.837 (79.280 / 100.017) | **59.495 (58.616 / 77.799)** | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **69.269 (68.816 / 69.801)** | - | - | 69.521 (68.587 / 69.966) |
| `reverse_15d_3` | 15D 3^15 reverse | 109.492 (108.605 / 111.437) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **100.709 (99.561 / 101.285)** | 291.350 (286.457 / 313.437) | 114.015 (112.016 / 138.712) | - |
| `reverse_23d_2` | 23D 2^23 reverse | **32.390 (32.288 / 32.436)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 61.910 (61.502 / 62.050) | 272.322 (269.935 / 273.429) | 69.968 (68.551 / 72.093) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | 1420.000 (1398.431 / 1440.806) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **1385.437 (1374.743 / 1410.396)** | 2045.315 (2035.123 / 2054.086) | 1649.859 (1626.001 / 1724.273) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | **68.617 (68.298 / 68.895)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 70.415 (69.769 / 71.453) | 122.236 (121.305 / 122.494) | 80.863 (80.131 / 81.022) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | **71.394 (70.693 / 72.322)** | - | 72.598 (72.343 / 72.789) | 331.362 (328.046 / 336.154) | 83.209 (79.275 / 83.755) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **8.469 (8.415 / 8.537)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 21.179 (21.105 / 21.346) | 51.325 (51.088 / 51.564) | 33.035 (32.872 / 33.209) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 84.400 (83.606 / 85.534) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **81.506 (80.594 / 82.183)** | 110.824 (108.061 / 111.540) | 106.315 (103.310 / 107.037) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 87.640 (86.737 / 88.699) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **84.364 (82.975 / 85.149)** | 148.890 (147.293 / 149.694) | 138.631 (137.497 / 139.371) | - |

## Threads: 4

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 22.390 (22.277 / 22.796) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **20.228 (20.045 / 20.499)** | 81.796 (79.836 / 108.527) | 32.225 (28.510 / 47.704) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **68.641 (67.809 / 69.028)** | - | - | 69.258 (68.593 / 69.554) |
| `reverse_15d_3` | 15D 3^15 reverse | 61.542 (61.016 / 62.076) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 57.263 (56.940 / 57.885) | 299.064 (296.008 / 307.677) | **47.771 (46.176 / 70.279)** | - |
| `reverse_23d_2` | 23D 2^23 reverse | **26.856 (26.127 / 27.112)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 45.145 (44.987 / 48.656) | 274.062 (270.401 / 279.257) | 28.875 (28.576 / 37.962) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | 559.159 (505.801 / 597.986) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **539.739 (526.761 / 576.796)** | 2043.001 (2026.803 / 2061.225) | 702.789 (681.011 / 738.111) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | 23.769 (23.569 / 24.379) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **23.466 (23.290 / 23.700)** | 126.004 (125.264 / 126.422) | 38.758 (35.268 / 40.054) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 26.645 (26.485 / 26.975) | - | **26.598 (25.980 / 38.075)** | 329.378 (322.528 / 334.171) | 40.319 (36.900 / 40.658) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **3.716 (3.687 / 3.758)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 7.594 (7.520 / 7.693) | 51.351 (51.098 / 51.578) | 14.567 (14.387 / 14.937) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 29.621 (29.384 / 29.970) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **29.016 (28.753 / 29.349)** | 112.325 (110.917 / 112.946) | 42.416 (40.299 / 43.306) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 28.694 (28.314 / 28.814) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **28.513 (28.266 / 28.829)** | 152.380 (151.632 / 152.908) | 58.578 (56.204 / 59.243) | - |
