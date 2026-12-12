# CPU Permutation Benchmark Results

- Target profile: `amd-cpu`
- Suite: `cpu/permutation`
- Suite file: `benchmarks/cpu/permutation.yaml`
- Timestamp: `2026-12-12T19:28:44.040672+00:00`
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
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 56.002 (55.900 / 56.206) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **55.327 (55.182 / 55.598)** | 72.769 (71.656 / 93.038) | 65.041 (64.251 / 86.520) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | 57.948 (56.618 / 58.211) | - | - | **57.866 (56.528 / 58.274)** |
| `reverse_15d_3` | 15D 3^15 reverse | 101.108 (99.981 / 103.297) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **91.896 (89.918 / 94.737)** | 225.909 (224.474 / 235.323) | 112.172 (111.063 / 135.182) | - |
| `reverse_23d_2` | 23D 2^23 reverse | **26.794 (26.630 / 27.066)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 49.915 (49.759 / 49.997) | 275.431 (273.326 / 276.184) | 70.304 (68.739 / 76.007) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **1299.571 (1292.824 / 1309.353)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 1342.932 (1335.658 / 1357.929) | 1443.742 (1425.144 / 1446.098) | 1689.711 (1679.349 / 1696.714) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | 64.519 (63.290 / 64.697) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **64.346 (63.016 / 64.741)** | 93.422 (92.962 / 93.747) | 82.567 (82.113 / 82.870) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | **65.792 (65.324 / 65.995)** | - | 66.255 (65.053 / 66.726) | 268.493 (261.328 / 270.369) | 83.194 (78.669 / 85.443) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **8.045 (7.944 / 8.234)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 18.489 (18.372 / 18.638) | 39.884 (39.564 / 39.967) | 29.683 (29.433 / 29.950) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 75.121 (74.237 / 75.525) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **72.743 (72.205 / 73.276)** | 89.902 (87.150 / 90.020) | 76.991 (74.682 / 77.147) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 79.247 (78.519 / 79.702) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **78.172 (77.761 / 78.965)** | 136.759 (134.735 / 137.110) | 117.477 (114.577 / 118.421) | - |

## Threads: 4

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 20.534 (20.343 / 20.622) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **19.363 (18.443 / 19.562)** | 74.761 (73.228 / 95.184) | 21.809 (21.226 / 44.047) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **59.351 (58.380 / 61.340)** | - | - | 59.494 (57.952 / 60.812) |
| `reverse_15d_3` | 15D 3^15 reverse | 55.593 (55.228 / 56.260) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 48.042 (47.473 / 49.042) | 227.676 (224.421 / 239.302) | **45.258 (43.327 / 70.702)** | - |
| `reverse_23d_2` | 23D 2^23 reverse | **22.647 (22.263 / 23.799)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 36.145 (35.813 / 36.610) | 276.042 (273.979 / 278.619) | 26.913 (26.312 / 28.181) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | 540.968 (478.804 / 551.594) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **470.749 (466.836 / 526.537)** | 1410.642 (1385.949 / 1418.441) | 711.849 (658.746 / 729.500) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | 21.228 (20.783 / 21.830) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **20.785 (20.509 / 21.394)** | 95.580 (95.032 / 96.152) | 36.657 (35.696 / 39.012) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 23.360 (22.978 / 23.664) | - | **22.966 (22.599 / 23.098)** | 268.531 (267.856 / 269.468) | 42.716 (41.757 / 42.891) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **3.224 (3.181 / 3.289)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 6.954 (6.860 / 7.244) | 39.562 (39.413 / 39.710) | 12.698 (12.452 / 13.235) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 27.450 (27.233 / 27.872) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **26.775 (26.658 / 26.989)** | 91.586 (88.825 / 91.735) | 35.105 (34.031 / 36.810) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | **27.958 (27.268 / 31.055)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 28.078 (27.404 / 29.117) | 135.303 (134.789 / 135.794) | 51.974 (51.359 / 52.285) | - |
