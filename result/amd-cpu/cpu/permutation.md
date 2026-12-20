# CPU Permutation Benchmark Results

- Target profile: `amd-cpu`
- Suite: `cpu/permutation`
- Suite file: `benchmarks/cpu/permutation.yaml`
- Timestamp: `2026-12-20T19:31:16.338630+00:00`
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
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 57.091 (56.909 / 57.296) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **54.451 (54.392 / 54.501)** | 73.084 (72.339 / 84.230) | 66.799 (63.897 / 86.517) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **56.255 (55.551 / 57.292)** | - | - | 57.234 (55.593 / 57.377) |
| `reverse_15d_3` | 15D 3^15 reverse | 101.800 (100.755 / 102.394) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **91.327 (90.648 / 92.098)** | 232.944 (230.543 / 245.248) | 113.352 (110.849 / 127.096) | - |
| `reverse_23d_2` | 23D 2^23 reverse | **26.862 (26.737 / 26.908)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 49.942 (49.754 / 50.127) | 282.067 (280.056 / 283.817) | 70.211 (69.689 / 71.266) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **1248.681 (1237.416 / 1268.252)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 1329.772 (1315.928 / 1425.401) | 1403.812 (1384.235 / 1423.404) | 1676.774 (1660.077 / 1687.320) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | **63.827 (62.742 / 64.026)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 64.001 (62.404 / 64.262) | 95.123 (94.007 / 97.524) | 83.643 (82.347 / 86.656) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | **64.909 (64.067 / 65.096)** | - | 66.001 (64.647 / 66.363) | 264.949 (261.189 / 268.999) | 84.555 (81.528 / 85.191) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **7.979 (7.851 / 8.371)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 17.805 (17.758 / 17.945) | 39.702 (39.551 / 39.822) | 29.991 (29.831 / 30.215) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 74.220 (73.758 / 75.584) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **72.763 (71.225 / 73.245)** | 89.593 (86.813 / 89.957) | 76.761 (73.596 / 77.728) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 78.968 (77.787 / 80.000) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **78.262 (78.089 / 78.713)** | 136.612 (134.102 / 137.365) | 118.539 (113.931 / 119.017) | - |

## Threads: 4

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 20.191 (20.001 / 20.426) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **18.953 (18.586 / 19.119)** | 74.900 (72.696 / 92.709) | 23.072 (21.625 / 44.202) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | 57.043 (55.997 / 57.178) | - | - | **56.906 (56.008 / 57.229)** |
| `reverse_15d_3` | 15D 3^15 reverse | 56.166 (55.112 / 56.930) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **47.875 (46.953 / 48.578)** | 231.035 (227.912 / 244.695) | 48.404 (46.300 / 73.036) | - |
| `reverse_23d_2` | 23D 2^23 reverse | **22.025 (21.755 / 22.600)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 36.175 (36.088 / 38.743) | 286.738 (281.262 / 289.253) | 27.071 (26.535 / 32.692) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **515.941 (467.492 / 547.750)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 526.233 (493.011 / 539.256) | 1412.710 (1382.369 / 1474.113) | 717.039 (666.008 / 740.554) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | 21.572 (21.439 / 21.794) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **21.024 (20.689 / 21.503)** | 94.852 (94.366 / 95.196) | 40.976 (40.107 / 45.577) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 23.848 (23.782 / 24.012) | - | **22.772 (22.593 / 23.355)** | 268.022 (266.951 / 268.677) | 43.317 (43.109 / 43.554) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **3.176 (3.135 / 3.241)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 6.963 (6.794 / 7.163) | 39.567 (39.312 / 39.817) | 12.319 (11.907 / 12.628) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 27.177 (27.011 / 27.362) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **26.979 (26.860 / 27.433)** | 90.736 (90.666 / 91.038) | 34.309 (33.815 / 35.745) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 27.729 (27.576 / 27.794) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **27.319 (26.853 / 27.736)** | 136.714 (134.493 / 137.525) | 54.300 (51.539 / 55.596) | - |
