# CPU Permutation Benchmark Results

- Target profile: `amd-cpu`
- Suite: `cpu/permutation`
- Suite file: `benchmarks/cpu/permutation.yaml`
- Timestamp: `2026-12-22T19:31:11.895519+00:00`
- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

## CPU Information

- Model: `INTEL(R) XEON(R) PLATINUM 8573C`
- Vendor: `GenuineIntel`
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
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | **54.262 (53.967 / 54.554)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 56.563 (56.286 / 56.860) | 85.322 (83.463 / 95.383) | 59.218 (57.322 / 68.142) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **60.478 (60.107 / 60.695)** | - | - | 62.244 (61.546 / 62.768) |
| `reverse_15d_3` | 15D 3^15 reverse | 96.329 (96.168 / 96.521) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **90.634 (90.197 / 92.892)** | 209.353 (207.231 / 217.970) | 107.226 (105.578 / 118.208) | - |
| `reverse_23d_2` | 23D 2^23 reverse | **31.233 (30.794 / 31.437)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 46.180 (45.488 / 47.556) | 177.551 (173.304 / 183.553) | 76.426 (74.348 / 82.773) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **993.805 (987.338 / 996.750)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 1081.036 (1077.271 / 1085.572) | 1459.979 (1446.117 / 1475.427) | 1135.863 (1124.836 / 1144.285) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | 55.905 (55.520 / 56.351) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **53.835 (53.569 / 54.222)** | 98.469 (97.802 / 98.952) | 73.371 (72.430 / 73.601) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 55.925 (55.481 / 56.142) | - | **54.282 (53.875 / 54.487)** | 230.707 (226.186 / 232.113) | 71.063 (68.958 / 73.012) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **5.747 (5.613 / 5.882)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 15.169 (15.108 / 15.256) | 31.561 (31.237 / 32.219) | 20.524 (20.110 / 20.919) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | **63.321 (62.367 / 64.359)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 63.492 (62.725 / 64.244) | 82.179 (80.305 / 82.692) | 76.274 (75.022 / 78.021) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 148.153 (135.199 / 152.232) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 135.088 (120.833 / 141.849) | 83.837 (82.840 / 84.665) | **74.532 (73.517 / 75.650)** | - |

## Threads: 4

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 20.518 (20.341 / 20.666) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **18.071 (17.904 / 18.526)** | 84.056 (83.063 / 93.620) | 20.280 (20.126 / 30.605) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **66.013 (65.301 / 66.724)** | - | - | 67.200 (66.218 / 67.424) |
| `reverse_15d_3` | 15D 3^15 reverse | **50.234 (49.919 / 50.942)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 51.165 (50.503 / 51.675) | 193.298 (186.366 / 194.723) | 52.612 (48.842 / 61.265) | - |
| `reverse_23d_2` | 23D 2^23 reverse | **15.287 (15.068 / 15.490)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 32.678 (32.119 / 33.369) | 112.100 (93.096 / 129.332) | 27.671 (27.187 / 43.634) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | 405.235 (400.106 / 440.158) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **397.955 (387.762 / 428.789)** | 1393.162 (1383.793 / 1411.431) | 491.150 (482.507 / 511.817) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | 20.393 (19.969 / 20.706) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **19.332 (18.824 / 19.625)** | 98.853 (96.121 / 100.752) | 30.294 (29.587 / 30.582) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 19.827 (19.731 / 19.989) | - | **19.726 (19.548 / 19.950)** | 235.158 (227.068 / 236.065) | 32.642 (31.328 / 32.921) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **2.415 (2.366 / 2.775)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 6.539 (6.442 / 6.676) | 29.015 (28.710 / 29.306) | 9.124 (8.904 / 9.417) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | **26.698 (26.473 / 27.037)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 26.745 (26.622 / 26.935) | 80.289 (79.796 / 80.894) | 31.313 (30.545 / 31.679) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 26.450 (26.300 / 26.634) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **26.271 (26.055 / 26.399)** | 82.885 (80.563 / 83.236) | 34.029 (32.707 / 35.877) | - |
