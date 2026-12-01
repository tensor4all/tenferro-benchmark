# CPU Permutation Benchmark Results

- Target profile: `amd-cpu`
- Suite: `cpu/permutation`
- Suite file: `benchmarks/cpu/permutation.yaml`
- Timestamp: `2026-12-01T19:39:41.008074+00:00`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

## CPU Information

- Model: `Intel(R) Xeon(R) Platinum 8370C CPU @ 2.80GHz`
- Vendor: `GenuineIntel`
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
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 58.606 (58.556 / 58.754) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **55.594 (55.413 / 55.852)** | 75.503 (73.829 / 85.907) | 71.694 (69.382 / 77.959) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | 68.268 (67.619 / 68.492) | - | - | **68.194 (67.146 / 68.850)** |
| `reverse_15d_3` | 15D 3^15 reverse | 101.496 (101.361 / 102.266) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **96.097 (95.755 / 96.491)** | 258.109 (255.072 / 270.483) | 138.595 (135.327 / 152.209) | - |
| `reverse_23d_2` | 23D 2^23 reverse | **26.755 (26.520 / 27.122)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 48.813 (48.530 / 49.230) | 170.516 (169.603 / 172.523) | 105.048 (102.846 / 109.435) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **1115.050 (1105.334 / 1120.187)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 1163.417 (1159.583 / 1172.506) | 1496.021 (1478.534 / 1500.156) | 1443.851 (1430.590 / 1452.675) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | **52.772 (52.489 / 53.058)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 53.487 (52.766 / 54.205) | 100.714 (99.153 / 101.231) | 93.149 (89.968 / 93.262) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | **54.310 (54.067 / 58.420)** | - | 54.530 (53.821 / 54.781) | 285.718 (282.823 / 286.872) | 92.829 (89.691 / 93.038) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **13.692 (13.572 / 13.788)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 34.424 (33.426 / 35.130) | 35.341 (35.051 / 35.969) | 24.374 (24.207 / 24.567) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | **67.498 (67.008 / 67.730)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 67.684 (67.000 / 68.611) | 94.555 (94.092 / 95.675) | 91.337 (90.284 / 92.168) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 174.726 (168.716 / 176.203) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 187.796 (184.933 / 190.888) | 107.905 (105.701 / 108.411) | **91.614 (90.541 / 92.108)** | - |

## Threads: 4

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 21.864 (21.808 / 22.065) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **19.123 (19.014 / 19.468)** | 78.479 (76.019 / 84.022) | 26.326 (25.735 / 40.157) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | 68.458 (67.783 / 69.310) | - | - | **68.457 (68.244 / 68.722)** |
| `reverse_15d_3` | 15D 3^15 reverse | 57.810 (57.597 / 58.090) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **55.501 (54.880 / 55.724)** | 262.209 (260.222 / 272.176) | 64.473 (61.585 / 79.271) | - |
| `reverse_23d_2` | 23D 2^23 reverse | **23.611 (23.344 / 23.743)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 36.149 (35.898 / 36.410) | 192.087 (190.692 / 202.206) | 41.419 (40.742 / 42.340) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **420.063 (416.450 / 467.597)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 427.779 (424.828 / 434.656) | 1515.609 (1505.205 / 1522.840) | 660.471 (632.313 / 678.982) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | 21.213 (21.108 / 21.470) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **20.955 (20.829 / 21.088)** | 101.392 (101.047 / 101.767) | 43.597 (41.248 / 43.929) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 21.668 (21.542 / 21.816) | - | **21.495 (21.242 / 21.699)** | 290.388 (289.697 / 290.797) | 46.124 (43.592 / 46.476) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **6.513 (6.450 / 6.618)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 7.941 (7.832 / 8.048) | 37.301 (36.902 / 37.690) | 12.264 (11.940 / 12.650) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | **27.617 (27.386 / 27.876)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 28.239 (28.096 / 28.639) | 97.787 (96.375 / 98.020) | 43.217 (42.454 / 43.377) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 28.451 (28.219 / 28.907) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **28.229 (28.083 / 28.313)** | 106.442 (104.998 / 106.838) | 45.579 (42.433 / 58.185) | - |
