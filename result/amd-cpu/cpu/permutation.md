# CPU Permutation Benchmark Results

- Target profile: `amd-cpu`
- Suite: `cpu/permutation`
- Suite file: `benchmarks/cpu/permutation.yaml`
- Timestamp: `2026-12-21T19:36:29.579941+00:00`
- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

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
- Python platform: `Linux-7.0.0-1024-azure-x86_64-with-glibc2.39`
- L3 domains (shared CPUs): `0-3`
- Container: `devcontainer`

Thread counts are controlled via `RAYON_NUM_THREADS` / `OMP_NUM_THREADS` / `JULIA_NUM_THREADS`; no CPU-affinity pinning (`taskset` / `numactl`) was applied. The controlled thread environment is recorded per thread count in the run's `run_t<N>.yaml`.

`tenferro-rs` measures `TypedTensorView::transpose_view` followed by `BackendSession::to_contiguous_read`; one shared session is entered before timing, and input view descriptors and metadata-only `transpose_view` are built outside the timed region. Materialization accepts arbitrary source strides. Every backend allocates a fresh destination inside each timed call, so the table compares allocation-inclusive end-to-end materialization rather than destination-reuse copy kernels. `hptt` only participates in patterns with a contiguous source and destination. Correctness is verified against an internal, untimed odometer reference before any timing; a `FAILED` cell means that backend's output did not match the reference for that pattern.

## Threads: 1

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 61.494 (61.032 / 61.918) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **60.002 (59.568 / 60.651)** | 72.971 (69.921 / 94.065) | 72.830 (71.767 / 102.245) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **60.626 (60.419 / 61.251)** | - | - | 61.866 (60.621 / 62.356) |
| `reverse_15d_3` | 15D 3^15 reverse | 104.729 (102.992 / 106.067) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **86.908 (86.381 / 87.783)** | 311.977 (304.961 / 331.086) | 136.143 (134.943 / 165.434) | - |
| `reverse_23d_2` | 23D 2^23 reverse | **21.897 (21.590 / 22.853)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 48.947 (48.644 / 49.698) | 268.164 (260.620 / 269.953) | 83.952 (81.019 / 85.365) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **1119.327 (1092.865 / 1152.173)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 1205.596 (1197.969 / 1235.611) | 1517.586 (1494.178 / 1524.014) | 1534.516 (1521.080 / 1545.854) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | 65.656 (64.327 / 66.945) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **62.422 (61.460 / 63.267)** | 108.619 (107.067 / 111.006) | 104.101 (98.932 / 104.831) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 64.608 (64.090 / 65.286) | - | **63.391 (62.533 / 63.820)** | 274.208 (267.484 / 277.339) | 102.619 (101.124 / 104.178) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **8.268 (7.993 / 8.748)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 18.967 (18.793 / 19.185) | 49.133 (48.645 / 49.462) | 32.760 (32.410 / 33.027) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 73.107 (72.438 / 73.675) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **71.397 (70.978 / 72.349)** | 93.895 (90.610 / 94.670) | 94.310 (92.178 / 96.171) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | **84.934 (83.931 / 86.166)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 87.626 (87.162 / 90.154) | 159.138 (157.575 / 159.935) | 116.451 (114.157 / 117.623) | - |

## Threads: 4

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 21.931 (21.697 / 22.308) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **20.445 (20.031 / 20.550)** | 73.447 (71.514 / 93.625) | 26.275 (24.167 / 59.052) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **68.685 (68.353 / 69.082)** | - | - | 69.555 (68.938 / 69.831) |
| `reverse_15d_3` | 15D 3^15 reverse | **52.815 (51.794 / 53.481)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 52.846 (52.051 / 53.016) | 292.298 (282.224 / 309.670) | 60.570 (55.487 / 90.421) | - |
| `reverse_23d_2` | 23D 2^23 reverse | **19.889 (19.139 / 21.480)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 36.205 (35.782 / 36.315) | 260.682 (250.800 / 285.592) | 28.854 (28.055 / 31.833) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **418.176 (404.303 / 503.210)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 465.662 (386.754 / 480.683) | 1486.085 (1447.379 / 1507.765) | 720.775 (660.681 / 757.508) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | 21.110 (21.063 / 21.523) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **20.706 (20.622 / 21.082)** | 108.082 (107.294 / 108.387) | 45.091 (42.201 / 46.642) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 31.622 (30.917 / 32.195) | - | **29.404 (29.348 / 29.695)** | 268.495 (265.074 / 270.850) | 50.541 (49.399 / 50.838) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **3.557 (3.420 / 3.810)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 7.588 (7.554 / 7.780) | 46.680 (46.434 / 46.880) | 13.439 (12.795 / 13.671) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 23.886 (23.499 / 24.458) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **22.888 (22.692 / 23.015)** | 91.967 (89.906 / 92.985) | 40.629 (37.578 / 40.938) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | **27.329 (27.026 / 27.545)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 28.753 (28.455 / 28.979) | 155.595 (154.386 / 156.529) | 57.121 (54.438 / 58.380) | - |
