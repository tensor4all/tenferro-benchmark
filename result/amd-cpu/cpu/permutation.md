# CPU Permutation Benchmark Results

- Target profile: `amd-cpu`
- Suite: `cpu/permutation`
- Suite file: `benchmarks/cpu/permutation.yaml`
- Timestamp: `2026-12-24T19:47:43.223286+00:00`
- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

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
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 64.831 (64.580 / 65.139) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 59.742 (59.654 / 60.086) | 79.130 (77.528 / 99.832) | **56.827 (56.424 / 81.615)** | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **67.041 (66.389 / 67.120)** | - | - | 67.117 (66.511 / 67.501) |
| `reverse_15d_3` | 15D 3^15 reverse | 103.339 (102.030 / 104.241) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **92.980 (92.149 / 93.710)** | 263.806 (261.351 / 281.822) | 107.972 (107.118 / 134.258) | - |
| `reverse_23d_2` | 23D 2^23 reverse | **31.181 (31.014 / 31.259)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 58.048 (57.977 / 58.412) | 241.405 (238.084 / 244.639) | 66.695 (66.198 / 67.277) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | 1337.585 (1309.802 / 1344.890) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **1334.979 (1330.288 / 1344.950)** | 2001.371 (1981.132 / 2012.714) | 1610.351 (1595.988 / 1616.164) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | **66.094 (65.260 / 66.321)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 67.564 (67.115 / 68.312) | 120.539 (120.160 / 120.926) | 77.582 (76.880 / 77.760) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | **69.783 (69.287 / 70.140)** | - | 70.480 (69.961 / 70.978) | 330.644 (327.431 / 331.191) | 80.820 (78.382 / 81.042) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **7.837 (7.791 / 7.943)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 20.148 (20.088 / 20.251) | 49.082 (48.871 / 49.374) | 31.662 (31.419 / 31.924) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 80.409 (79.064 / 80.749) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **79.822 (78.630 / 80.367)** | 105.921 (103.982 / 106.163) | 102.852 (100.560 / 104.256) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 82.305 (81.454 / 83.056) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **81.671 (81.247 / 81.999)** | 145.287 (144.072 / 145.947) | 135.307 (132.776 / 135.788) | - |

## Threads: 4

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 21.534 (21.439 / 21.700) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **19.423 (19.332 / 19.587)** | 79.764 (78.013 / 106.324) | 20.967 (18.743 / 40.645) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | 67.067 (66.837 / 67.336) | - | - | **66.900 (66.694 / 67.703)** |
| `reverse_15d_3` | 15D 3^15 reverse | 59.163 (57.560 / 66.787) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 52.958 (52.548 / 53.896) | 262.751 (259.213 / 276.049) | **48.377 (43.211 / 74.441)** | - |
| `reverse_23d_2` | 23D 2^23 reverse | **25.440 (25.043 / 25.720)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 43.089 (42.970 / 43.181) | 268.841 (258.600 / 278.417) | 27.248 (26.057 / 28.303) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **488.195 (483.097 / 557.059)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 493.750 (486.906 / 547.067) | 2006.999 (1988.577 / 2055.200) | 704.608 (673.428 / 728.303) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | 22.413 (22.322 / 22.584) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **22.332 (22.059 / 22.680)** | 120.784 (119.665 / 121.368) | 36.627 (34.975 / 37.255) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 25.020 (24.632 / 25.194) | - | **24.517 (24.334 / 24.897)** | 330.471 (322.497 / 336.118) | 39.175 (38.619 / 39.781) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **3.420 (3.385 / 3.483)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 7.859 (7.791 / 7.987) | 49.133 (49.033 / 49.240) | 14.012 (13.777 / 14.288) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 27.985 (27.827 / 28.299) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **27.668 (27.515 / 27.842)** | 107.451 (106.525 / 107.956) | 40.569 (38.471 / 41.094) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 27.302 (27.042 / 27.770) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **26.950 (26.754 / 27.174)** | 144.687 (142.530 / 145.674) | 56.385 (54.474 / 56.719) | - |
