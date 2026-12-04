# CPU Permutation Benchmark Results

- Target profile: `amd-cpu`
- Suite: `cpu/permutation`
- Suite file: `benchmarks/cpu/permutation.yaml`
- Timestamp: `2026-12-04T19:25:55.676120+00:00`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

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
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 52.643 (52.143 / 53.608) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **51.578 (51.486 / 52.073)** | 58.753 (57.715 / 82.667) | 61.462 (59.034 / 88.687) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **56.711 (56.573 / 57.015)** | - | - | 56.825 (56.618 / 57.358) |
| `reverse_15d_3` | 15D 3^15 reverse | 80.195 (78.703 / 81.385) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **74.981 (73.035 / 76.440)** | 270.077 (257.553 / 281.283) | 123.693 (114.687 / 146.298) | - |
| `reverse_23d_2` | 23D 2^23 reverse | **18.017 (17.726 / 18.298)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 39.630 (39.043 / 40.000) | 231.713 (229.810 / 248.142) | 70.941 (68.972 / 71.712) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **997.211 (970.978 / 1015.146)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 1056.763 (1049.094 / 1068.048) | 1317.341 (1283.092 / 1334.004) | 1258.999 (1244.428 / 1268.340) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | 52.914 (52.480 / 53.389) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **51.659 (51.334 / 52.002)** | 90.933 (89.908 / 91.764) | 86.613 (85.527 / 86.958) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | **51.595 (51.259 / 52.426)** | - | 52.195 (51.287 / 52.891) | 208.324 (207.020 / 211.181) | 91.635 (90.125 / 92.627) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **6.657 (6.584 / 6.752)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 15.908 (15.740 / 16.071) | 43.713 (41.939 / 44.201) | 24.564 (24.251 / 24.824) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 57.858 (57.458 / 58.133) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **57.252 (56.823 / 57.605)** | 74.840 (72.616 / 75.575) | 72.606 (71.232 / 73.633) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | **66.777 (66.664 / 67.678)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 70.014 (69.571 / 70.410) | 133.211 (130.776 / 133.480) | 90.097 (88.948 / 91.126) | - |

## Threads: 4

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 19.010 (18.832 / 19.060) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **17.278 (17.156 / 17.418)** | 63.520 (62.087 / 80.221) | 22.045 (20.613 / 43.642) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | 55.647 (55.301 / 55.978) | - | - | **55.523 (55.050 / 55.983)** |
| `reverse_15d_3` | 15D 3^15 reverse | 47.822 (47.118 / 48.464) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **46.127 (45.793 / 46.872)** | 271.698 (267.944 / 289.563) | 59.066 (55.610 / 84.027) | - |
| `reverse_23d_2` | 23D 2^23 reverse | **18.524 (17.958 / 18.954)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 32.876 (32.619 / 33.024) | 239.786 (234.902 / 242.966) | 27.993 (27.061 / 28.710) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **374.406 (356.290 / 390.956)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 414.599 (372.050 / 441.003) | 1479.686 (1437.212 / 1494.755) | 608.236 (534.740 / 619.889) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | 18.737 (18.436 / 19.005) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **18.047 (17.712 / 18.510)** | 93.135 (92.293 / 93.546) | 41.362 (40.859 / 41.463) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 27.949 (27.699 / 28.195) | - | **27.656 (27.447 / 27.978)** | 217.824 (214.229 / 220.787) | 47.015 (46.085 / 47.226) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **2.936 (2.898 / 2.996)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 6.250 (6.209 / 6.388) | 43.611 (40.487 / 45.777) | 12.418 (11.950 / 12.658) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 19.476 (19.195 / 20.091) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **19.243 (19.026 / 19.598)** | 79.276 (78.983 / 79.723) | 35.512 (32.842 / 35.866) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 23.242 (23.141 / 23.482) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **22.820 (22.740 / 23.209)** | 139.895 (137.824 / 140.450) | 50.194 (46.869 / 53.456) | - |
