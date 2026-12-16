# CPU Permutation Benchmark Results

- Target profile: `amd-cpu`
- Suite: `cpu/permutation`
- Suite file: `benchmarks/cpu/permutation.yaml`
- Timestamp: `2026-12-16T19:15:00.843351+00:00`
- tenferro-rs commit: `6ce8cc43bf5d78624d900c767fea7bc15be56bca`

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
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 47.713 (46.660 / 48.223) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **47.107 (47.024 / 47.511)** | 57.668 (56.568 / 78.229) | 56.570 (54.776 / 72.537) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | 51.598 (51.183 / 52.400) | - | - | **51.144 (50.752 / 51.531)** |
| `reverse_15d_3` | 15D 3^15 reverse | 81.711 (80.748 / 86.056) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **72.224 (70.726 / 73.873)** | 254.549 (251.468 / 276.676) | 111.127 (107.782 / 126.076) | - |
| `reverse_23d_2` | 23D 2^23 reverse | **17.257 (17.047 / 17.682)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 39.270 (39.090 / 39.554) | 225.836 (223.906 / 243.164) | 61.643 (61.027 / 63.315) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **854.386 (848.499 / 884.442)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 972.088 (944.101 / 980.693) | 1276.484 (1173.294 / 1301.293) | 1156.547 (1145.697 / 1164.882) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | **48.147 (47.648 / 48.516)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 50.141 (49.853 / 50.437) | 82.431 (81.808 / 82.753) | 79.800 (79.255 / 80.547) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 50.609 (49.975 / 50.818) | - | **49.498 (49.311 / 50.120)** | 193.537 (192.628 / 196.596) | 83.077 (81.503 / 83.854) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **6.339 (6.236 / 6.448)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 14.725 (14.625 / 14.847) | 38.082 (37.166 / 38.783) | 23.927 (23.690 / 24.234) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | **52.607 (52.165 / 53.116)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 52.755 (52.456 / 53.175) | 69.838 (67.857 / 70.410) | 69.239 (67.673 / 70.043) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | **63.313 (62.597 / 65.123)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 64.650 (64.224 / 65.095) | 124.164 (122.285 / 124.565) | 86.481 (84.843 / 87.367) | - |

## Threads: 4

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 16.638 (16.518 / 16.863) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **15.294 (15.012 / 15.406)** | 57.894 (57.327 / 77.717) | 19.228 (18.556 / 40.491) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **51.464 (51.138 / 51.973)** | - | - | 52.987 (52.626 / 53.296) |
| `reverse_15d_3` | 15D 3^15 reverse | 43.929 (43.436 / 45.375) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **41.468 (40.491 / 42.955)** | 257.709 (251.013 / 276.451) | 59.893 (50.516 / 82.785) | - |
| `reverse_23d_2` | 23D 2^23 reverse | **16.470 (15.757 / 17.112)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 29.444 (29.159 / 32.418) | 224.936 (224.035 / 225.855) | 25.812 (24.970 / 27.593) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **337.141 (313.312 / 352.290)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 348.485 (337.150 / 419.972) | 1225.275 (1186.506 / 1259.181) | 569.502 (491.706 / 597.342) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | **16.913 (16.631 / 17.110)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 17.266 (17.146 / 17.891) | 87.193 (84.502 / 88.707) | 37.170 (34.524 / 37.399) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | **25.767 (25.610 / 26.152)** | - | 26.329 (25.721 / 26.459) | 192.105 (190.939 / 193.913) | 41.867 (37.313 / 42.656) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **2.605 (2.532 / 2.689)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 5.922 (5.817 / 6.076) | 38.503 (37.424 / 39.457) | 11.464 (11.089 / 11.911) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 17.614 (17.428 / 17.899) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **17.464 (17.105 / 17.868)** | 72.126 (68.063 / 72.851) | 33.311 (29.654 / 33.778) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | **21.503 (21.194 / 21.847)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 21.662 (21.570 / 22.439) | 125.889 (124.215 / 126.409) | 46.521 (43.294 / 46.874) | - |
