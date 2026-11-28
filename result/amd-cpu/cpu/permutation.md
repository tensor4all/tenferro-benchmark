# CPU Permutation Benchmark Results

- Target profile: `amd-cpu`
- Suite: `cpu/permutation`
- Suite file: `benchmarks/cpu/permutation.yaml`
- Timestamp: `2026-11-28T19:18:48.015524+00:00`
- tenferro-rs commit: `1ba9f33521691170c763dfce9b6c9bb56ca523c2`

## CPU Information

- Model: `AMD EPYC 9V45 96-Core Processor`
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
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | **46.767 (46.183 / 47.359)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 49.169 (48.929 / 49.638) | 59.935 (58.349 / 82.475) | 58.374 (57.396 / 81.811) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **52.639 (52.501 / 52.764)** | - | - | 53.141 (52.956 / 53.918) |
| `reverse_15d_3` | 15D 3^15 reverse | 77.242 (76.366 / 77.830) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **71.532 (69.696 / 73.121)** | 251.868 (249.996 / 276.726) | 118.438 (112.090 / 140.092) | - |
| `reverse_23d_2` | 23D 2^23 reverse | **16.896 (16.734 / 17.113)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 38.250 (38.091 / 38.382) | 222.880 (220.791 / 225.903) | 66.238 (63.094 / 67.414) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **879.614 (876.283 / 887.643)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 960.722 (925.464 / 969.921) | 1240.589 (1198.703 / 1284.503) | 1183.016 (1165.344 / 1197.962) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | **48.798 (47.987 / 49.296)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 50.711 (50.460 / 50.988) | 80.973 (79.496 / 81.765) | 78.509 (78.052 / 78.879) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 50.301 (49.578 / 50.526) | - | **48.154 (47.941 / 48.591)** | 196.354 (193.987 / 197.384) | 81.228 (79.251 / 81.490) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **6.636 (6.609 / 6.692)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 15.431 (15.316 / 15.541) | 36.621 (36.192 / 37.164) | 25.631 (25.419 / 25.821) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | **57.881 (57.290 / 58.092)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 58.139 (57.601 / 58.628) | 69.745 (67.460 / 70.096) | 68.460 (67.382 / 70.141) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | **67.122 (66.673 / 67.519)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 67.377 (67.019 / 67.951) | 124.928 (123.120 / 125.562) | 82.304 (80.225 / 83.251) | - |

## Threads: 4

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 17.285 (17.075 / 17.363) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **15.845 (15.568 / 15.953)** | 61.442 (57.699 / 83.406) | 19.300 (18.813 / 42.981) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | 52.339 (51.884 / 53.531) | - | - | **52.238 (51.961 / 52.475)** |
| `reverse_15d_3` | 15D 3^15 reverse | 44.217 (43.628 / 44.421) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **42.460 (41.679 / 43.147)** | 270.572 (253.988 / 277.857) | 55.096 (51.874 / 76.499) | - |
| `reverse_23d_2` | 23D 2^23 reverse | **16.066 (15.601 / 16.294)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 29.524 (29.217 / 29.815) | 227.251 (225.322 / 233.677) | 27.138 (26.855 / 27.382) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **318.463 (315.423 / 372.693)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 341.639 (337.730 / 447.501) | 1207.821 (1184.199 / 1226.391) | 531.697 (506.478 / 571.204) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | **17.270 (16.959 / 17.618)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 17.743 (17.547 / 17.954) | 84.473 (83.225 / 85.152) | 39.513 (36.114 / 40.464) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | **26.411 (26.085 / 27.067)** | - | 26.663 (26.368 / 26.857) | 194.732 (191.936 / 198.076) | 44.041 (42.251 / 44.875) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **2.567 (2.539 / 2.595)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 6.046 (5.939 / 6.220) | 36.467 (35.855 / 37.103) | 10.286 (9.782 / 10.714) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 17.851 (17.642 / 18.189) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **17.745 (17.583 / 18.006)** | 69.457 (68.079 / 70.240) | 31.870 (30.757 / 32.660) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 22.208 (21.917 / 22.527) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **21.620 (21.485 / 22.006)** | 126.483 (125.773 / 127.171) | 43.464 (42.164 / 45.191) | - |
