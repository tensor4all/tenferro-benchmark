# CPU Permutation Benchmark Results

- Target profile: `amd-cpu`
- Suite: `cpu/permutation`
- Suite file: `benchmarks/cpu/permutation.yaml`
- Timestamp: `2026-12-29T19:56:51.430518+00:00`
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
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 68.659 (68.377 / 68.979) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 62.803 (62.695 / 63.263) | 83.743 (80.543 / 101.832) | **59.703 (58.448 / 84.310)** | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | 70.477 (69.480 / 71.181) | - | - | **69.176 (68.681 / 70.136)** |
| `reverse_15d_3` | 15D 3^15 reverse | 112.364 (110.196 / 116.559) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **99.519 (98.646 / 100.740)** | 291.649 (283.204 / 307.089) | 111.741 (109.213 / 129.944) | - |
| `reverse_23d_2` | 23D 2^23 reverse | **32.077 (31.860 / 32.300)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 60.302 (59.679 / 60.637) | 258.847 (253.644 / 271.880) | 67.275 (65.749 / 68.896) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **1362.579 (1340.830 / 1380.309)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 1392.677 (1384.762 / 1411.917) | 2014.723 (1998.470 / 2022.232) | 1632.296 (1624.631 / 1637.098) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | **67.466 (67.167 / 68.017)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 69.477 (68.798 / 70.078) | 123.932 (122.593 / 126.355) | 79.807 (79.088 / 80.220) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | **72.601 (71.999 / 72.777)** | - | 73.583 (72.524 / 74.401) | 333.814 (331.486 / 336.525) | 81.723 (80.990 / 82.485) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **8.577 (8.512 / 8.895)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 21.426 (21.280 / 21.721) | 50.982 (50.823 / 51.171) | 32.882 (32.741 / 33.092) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 87.489 (86.734 / 88.254) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **82.558 (82.304 / 83.768)** | 109.541 (106.902 / 110.081) | 104.906 (103.413 / 106.628) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 90.988 (90.147 / 92.022) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **86.219 (85.219 / 87.155)** | 149.222 (147.326 / 149.543) | 136.929 (135.429 / 137.210) | - |

## Threads: 4

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 28.287 (23.138 / 31.215) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 20.406 (20.193 / 20.672) | 85.020 (81.560 / 95.657) | **19.528 (19.224 / 39.539)** | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | 69.209 (68.507 / 69.619) | - | - | **68.618 (68.095 / 69.268)** |
| `reverse_15d_3` | 15D 3^15 reverse | 60.633 (60.231 / 61.798) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 55.962 (54.967 / 56.560) | 308.451 (294.470 / 316.501) | **49.373 (47.460 / 76.624)** | - |
| `reverse_23d_2` | 23D 2^23 reverse | **27.113 (26.540 / 27.765)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 44.451 (44.282 / 44.678) | 270.999 (265.087 / 275.279) | 27.674 (27.294 / 31.711) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | 547.888 (500.697 / 573.952) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **530.346 (521.723 / 594.255)** | 2028.872 (2019.421 / 2037.801) | 696.138 (682.652 / 741.902) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | 24.000 (23.637 / 24.161) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **23.858 (23.468 / 24.215)** | 125.156 (124.546 / 125.460) | 38.666 (37.811 / 39.058) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 26.831 (26.714 / 27.272) | - | **26.086 (25.918 / 26.509)** | 332.520 (324.268 / 334.233) | 40.585 (39.306 / 40.760) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **3.648 (3.620 / 3.706)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 7.510 (7.409 / 7.623) | 51.572 (51.275 / 52.381) | 14.083 (13.519 / 14.485) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | **29.869 (29.729 / 29.959)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 30.154 (29.166 / 44.747) | 109.720 (108.987 / 110.402) | 42.505 (39.958 / 43.114) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 29.520 (29.325 / 29.767) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **28.509 (28.000 / 28.831)** | 150.892 (149.163 / 151.917) | 56.966 (54.271 / 57.667) | - |
