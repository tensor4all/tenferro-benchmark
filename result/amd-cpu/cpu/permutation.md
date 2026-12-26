# CPU Permutation Benchmark Results

- Target profile: `amd-cpu`
- Suite: `cpu/permutation`
- Suite file: `benchmarks/cpu/permutation.yaml`
- Timestamp: `2026-12-26T19:32:45.029866+00:00`
- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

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
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 55.107 (55.014 / 55.312) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **53.715 (53.610 / 54.135)** | 74.840 (71.474 / 93.243) | 63.292 (62.862 / 85.233) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **57.131 (55.051 / 57.552)** | - | - | 57.270 (56.481 / 58.862) |
| `reverse_15d_3` | 15D 3^15 reverse | 100.936 (99.832 / 102.782) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **90.753 (89.611 / 92.194)** | 221.365 (218.835 / 239.623) | 108.008 (107.511 / 124.579) | - |
| `reverse_23d_2` | 23D 2^23 reverse | **26.816 (26.660 / 27.010)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 49.227 (49.101 / 49.459) | 257.402 (250.083 / 271.228) | 68.521 (67.080 / 71.920) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **1227.041 (1212.907 / 1260.035)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 1294.046 (1288.497 / 1300.691) | 1421.203 (1399.316 / 1426.029) | 1666.779 (1657.328 / 1678.682) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | **63.067 (62.107 / 63.383)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 63.291 (62.965 / 64.144) | 92.834 (89.535 / 93.162) | 80.137 (77.782 / 80.703) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 66.420 (64.956 / 67.726) | - | **65.019 (64.324 / 65.361)** | 269.181 (266.395 / 273.437) | 83.787 (83.151 / 83.963) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **7.879 (7.839 / 7.921)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 17.319 (17.273 / 17.444) | 39.205 (39.093 / 39.292) | 28.693 (28.258 / 28.994) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 73.575 (72.136 / 73.934) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **71.826 (70.588 / 72.117)** | 88.763 (86.301 / 89.175) | 75.992 (73.447 / 76.240) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 77.566 (76.618 / 77.769) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **77.286 (75.822 / 77.614)** | 134.801 (131.829 / 135.000) | 116.005 (114.213 / 116.653) | - |

## Threads: 4

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 20.186 (19.967 / 20.342) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **18.625 (18.194 / 18.984)** | 72.457 (69.636 / 88.685) | 22.500 (21.448 / 42.664) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **56.785 (55.841 / 56.952)** | - | - | 57.076 (55.589 / 57.317) |
| `reverse_15d_3` | 15D 3^15 reverse | 55.259 (54.324 / 56.023) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 48.342 (47.294 / 50.068) | 231.830 (225.530 / 246.349) | **47.258 (44.784 / 68.596)** | - |
| `reverse_23d_2` | 23D 2^23 reverse | **22.884 (22.425 / 23.566)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 35.492 (35.402 / 36.464) | 277.086 (264.831 / 279.429) | 27.000 (26.640 / 29.084) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | 500.284 (463.921 / 526.689) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **490.696 (469.660 / 532.423)** | 1380.299 (1375.472 / 1391.968) | 677.405 (656.996 / 710.515) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | 20.689 (20.561 / 21.382) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **20.616 (20.478 / 20.753)** | 94.266 (93.036 / 94.671) | 39.642 (37.452 / 40.011) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 23.990 (23.877 / 24.091) | - | **22.809 (22.665 / 22.976)** | 266.228 (256.093 / 274.895) | 41.054 (39.325 / 41.883) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **3.063 (3.046 / 3.103)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 6.985 (6.840 / 7.237) | 39.481 (39.415 / 39.602) | 12.530 (12.211 / 13.720) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | **26.105 (26.024 / 26.185)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 26.492 (26.300 / 26.971) | 90.643 (89.202 / 93.015) | 37.887 (36.741 / 38.668) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 26.811 (26.640 / 26.993) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **26.575 (26.402 / 26.800)** | 136.329 (135.604 / 137.126) | 52.176 (49.598 / 52.497) | - |
