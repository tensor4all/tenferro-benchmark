# CPU Permutation Benchmark Results

- Target profile: `amd-cpu`
- Suite: `cpu/permutation`
- Suite file: `benchmarks/cpu/permutation.yaml`
- Timestamp: `2027-01-02T19:55:03.282103+00:00`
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
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 65.647 (65.472 / 65.928) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 60.501 (60.347 / 60.704) | 82.542 (78.379 / 95.737) | **57.823 (57.564 / 75.113)** | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **66.874 (66.429 / 67.174)** | - | - | 67.042 (66.372 / 67.702) |
| `reverse_15d_3` | 15D 3^15 reverse | 103.015 (101.064 / 104.736) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **93.487 (92.984 / 94.305)** | 269.634 (263.881 / 279.495) | 111.774 (108.571 / 130.529) | - |
| `reverse_23d_2` | 23D 2^23 reverse | **30.738 (30.662 / 30.857)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 58.797 (58.746 / 59.070) | 252.798 (249.667 / 256.673) | 66.378 (65.171 / 68.349) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **1315.208 (1308.887 / 1330.827)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 1360.806 (1352.782 / 1379.812) | 2013.015 (1994.227 / 2027.316) | 1634.106 (1621.120 / 1642.491) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | **67.567 (67.010 / 67.919)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 68.821 (68.379 / 69.295) | 122.184 (121.702 / 123.106) | 78.001 (77.169 / 78.478) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | **70.353 (69.403 / 70.904)** | - | 72.318 (71.008 / 72.886) | 328.641 (316.857 / 329.873) | 81.307 (79.369 / 81.575) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **7.797 (7.769 / 7.851)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 20.083 (20.008 / 20.275) | 49.562 (49.400 / 49.716) | 32.174 (31.988 / 32.330) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 81.006 (79.930 / 81.572) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **77.906 (77.498 / 78.981)** | 107.294 (106.862 / 107.562) | 103.733 (102.716 / 103.939) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 83.311 (82.718 / 83.941) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **80.741 (80.314 / 81.094)** | 145.366 (144.326 / 145.610) | 135.664 (134.403 / 135.948) | - |

## Threads: 4

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 22.216 (22.104 / 22.325) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **19.522 (19.229 / 19.739)** | 80.703 (79.834 / 107.525) | 19.756 (18.820 / 41.432) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **67.351 (66.013 / 67.734)** | - | - | 67.812 (67.001 / 68.030) |
| `reverse_15d_3` | 15D 3^15 reverse | 58.674 (58.146 / 59.884) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 55.063 (54.647 / 55.457) | 278.593 (267.760 / 288.467) | **46.748 (42.147 / 64.807)** | - |
| `reverse_23d_2` | 23D 2^23 reverse | 26.828 (26.310 / 27.340) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 43.474 (43.214 / 44.232) | 249.796 (243.053 / 251.616) | **26.744 (26.267 / 27.598)** | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **526.874 (487.290 / 572.464)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 541.909 (492.841 / 553.844) | 2016.446 (2007.150 / 2022.202) | 687.513 (665.429 / 732.255) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | 23.284 (23.089 / 23.470) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **23.002 (22.762 / 23.345)** | 122.456 (122.243 / 122.979) | 37.015 (35.871 / 37.344) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 26.064 (25.921 / 26.162) | - | **25.437 (25.069 / 25.658)** | 333.172 (330.402 / 335.834) | 39.063 (38.548 / 39.642) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **3.497 (3.468 / 3.547)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 7.920 (7.844 / 7.986) | 49.883 (49.772 / 50.017) | 13.880 (13.430 / 14.245) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 28.664 (28.164 / 29.296) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **28.365 (28.055 / 28.955)** | 108.241 (106.891 / 108.822) | 42.721 (42.432 / 43.238) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 28.177 (27.792 / 28.688) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **27.921 (27.409 / 28.743)** | 146.490 (146.099 / 146.862) | 56.731 (53.963 / 56.941) | - |
