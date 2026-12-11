# CPU Permutation Benchmark Results

- Target profile: `amd-cpu`
- Suite: `cpu/permutation`
- Suite file: `benchmarks/cpu/permutation.yaml`
- Timestamp: `2026-12-11T19:50:29.589276+00:00`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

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
- Python platform: `Linux-7.0.0-1020-azure-x86_64-with-glibc2.39`
- L3 domains (shared CPUs): `0-3`
- Container: `devcontainer`

Thread counts are controlled via `RAYON_NUM_THREADS` / `OMP_NUM_THREADS` / `JULIA_NUM_THREADS`; no CPU-affinity pinning (`taskset` / `numactl`) was applied. The controlled thread environment is recorded per thread count in the run's `run_t<N>.yaml`.

`tenferro-rs` measures `TypedTensorView::transpose_view` followed by `BackendSession::to_contiguous_read`; one shared session is entered before timing, and input view descriptors and metadata-only `transpose_view` are built outside the timed region. Materialization accepts arbitrary source strides. Every backend allocates a fresh destination inside each timed call, so the table compares allocation-inclusive end-to-end materialization rather than destination-reuse copy kernels. `hptt` only participates in patterns with a contiguous source and destination. Correctness is verified against an internal, untimed odometer reference before any timing; a `FAILED` cell means that backend's output did not match the reference for that pattern.

## Threads: 1

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 68.702 (68.550 / 68.880) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 67.085 (66.861 / 67.385) | 96.812 (92.948 / 108.089) | **61.588 (61.055 / 87.795)** | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **71.720 (69.398 / 72.067)** | - | - | 71.889 (69.497 / 72.542) |
| `reverse_15d_3` | 15D 3^15 reverse | 121.127 (119.763 / 122.392) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **107.984 (106.827 / 109.552)** | 340.909 (337.241 / 355.069) | 127.331 (125.466 / 153.793) | - |
| `reverse_23d_2` | 23D 2^23 reverse | **33.102 (32.858 / 33.346)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 61.199 (61.085 / 61.284) | 366.237 (351.022 / 376.705) | 80.470 (79.246 / 83.351) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **1562.835 (1541.216 / 1568.449)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 1584.197 (1577.061 / 1605.866) | 2040.113 (2013.045 / 2045.945) | 1707.990 (1690.483 / 1739.804) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | **79.789 (78.523 / 81.389)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 80.430 (79.323 / 80.837) | 125.900 (125.601 / 127.453) | 83.344 (83.043 / 83.872) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | **82.716 (81.618 / 83.150)** | - | 83.104 (82.173 / 83.891) | 341.095 (339.848 / 342.556) | 84.408 (84.008 / 84.570) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **10.396 (10.045 / 10.533)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 22.082 (22.010 / 22.244) | 48.605 (48.412 / 48.741) | 34.460 (34.310 / 34.621) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 89.080 (87.937 / 89.732) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **87.671 (87.428 / 88.136)** | 115.531 (113.804 / 116.050) | 110.948 (110.080 / 111.375) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 95.242 (94.103 / 95.967) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **94.988 (93.600 / 95.496)** | 155.641 (154.097 / 155.976) | 144.352 (143.538 / 145.161) | - |

## Threads: 4

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 24.525 (24.396 / 25.245) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 23.041 (22.684 / 23.079) | 94.277 (92.945 / 120.070) | **21.757 (20.574 / 49.761)** | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **71.577 (71.435 / 72.505)** | - | - | 73.129 (71.683 / 76.016) |
| `reverse_15d_3` | 15D 3^15 reverse | 65.876 (65.185 / 66.621) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 58.251 (58.043 / 58.856) | 315.522 (311.558 / 325.660) | **50.510 (48.561 / 76.097)** | - |
| `reverse_23d_2` | 23D 2^23 reverse | **27.237 (25.666 / 27.932)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 45.149 (44.867 / 47.672) | 321.019 (318.657 / 342.176) | 29.048 (28.306 / 52.723) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | 610.298 (555.504 / 670.656) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **583.173 (563.822 / 624.700)** | 2029.909 (2002.845 / 2079.512) | 772.441 (708.706 / 801.494) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | 26.717 (26.261 / 26.810) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **25.754 (25.526 / 25.974)** | 126.746 (125.344 / 127.119) | 39.758 (36.294 / 40.169) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 28.836 (28.026 / 29.495) | - | **28.680 (28.413 / 29.100)** | 339.199 (329.793 / 342.367) | 41.504 (37.784 / 41.699) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **3.652 (3.626 / 3.674)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 8.538 (8.337 / 8.782) | 49.938 (49.817 / 50.002) | 15.491 (15.301 / 16.107) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 32.624 (32.110 / 33.387) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **31.954 (31.819 / 32.229)** | 118.213 (114.752 / 118.995) | 44.684 (42.937 / 46.157) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 33.265 (32.912 / 33.944) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **32.813 (32.644 / 33.006)** | 156.172 (154.812 / 156.698) | 59.904 (57.778 / 61.211) | - |
