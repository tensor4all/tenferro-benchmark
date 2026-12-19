# CPU Permutation Benchmark Results

- Target profile: `amd-cpu`
- Suite: `cpu/permutation`
- Suite file: `benchmarks/cpu/permutation.yaml`
- Timestamp: `2026-12-19T19:21:57.698462+00:00`
- tenferro-rs commit: `52861eea99e507c87c6e1d780b6b3b1df8e39ab2`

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
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | **49.402 (48.713 / 49.877)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 50.277 (49.965 / 51.524) | 67.447 (63.337 / 72.616) | 52.644 (51.687 / 59.302) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **58.351 (57.976 / 58.812)** | - | - | 59.628 (59.482 / 60.039) |
| `reverse_15d_3` | 15D 3^15 reverse | 88.703 (87.854 / 89.380) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **80.156 (78.792 / 81.150)** | 128.070 (121.402 / 133.800) | 99.124 (98.868 / 108.311) | - |
| `reverse_23d_2` | 23D 2^23 reverse | **25.785 (25.580 / 26.219)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 31.820 (30.697 / 32.633) | 72.771 (72.412 / 73.296) | 72.268 (69.713 / 73.299) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **940.274 (939.239 / 942.026)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 1024.929 (1018.718 / 1030.634) | 1283.484 (1275.664 / 1286.004) | 1046.120 (1036.206 / 1047.271) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | 49.946 (49.401 / 51.234) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **48.567 (48.131 / 49.056)** | 84.812 (83.925 / 87.096) | 63.554 (62.523 / 64.418) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | **50.854 (50.522 / 52.346)** | - | 50.937 (50.674 / 51.153) | 204.469 (202.921 / 210.189) | 65.736 (64.936 / 66.866) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **5.600 (5.590 / 5.621)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 15.142 (15.123 / 15.189) | 27.124 (26.863 / 27.604) | 17.346 (17.112 / 17.594) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 59.026 (58.015 / 59.722) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **58.289 (57.418 / 60.306)** | 74.603 (74.047 / 75.829) | 69.352 (68.559 / 71.763) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 138.331 (130.969 / 154.749) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 102.979 (98.078 / 125.583) | 77.132 (75.503 / 77.951) | **69.250 (68.338 / 70.581)** | - |

## Threads: 4

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 18.686 (18.551 / 18.798) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **17.711 (17.555 / 18.169)** | 64.191 (59.928 / 71.848) | 17.925 (17.679 / 27.821) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **58.642 (57.861 / 59.246)** | - | - | 61.014 (59.434 / 62.148) |
| `reverse_15d_3` | 15D 3^15 reverse | 51.680 (51.509 / 52.048) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **48.166 (47.547 / 49.224)** | 131.553 (124.684 / 134.270) | 48.858 (45.498 / 60.256) | - |
| `reverse_23d_2` | 23D 2^23 reverse | 30.289 (29.621 / 30.987) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 31.402 (30.842 / 32.057) | 72.664 (72.499 / 76.998) | **25.115 (24.640 / 27.326)** | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **362.181 (358.967 / 398.667)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 394.244 (383.101 / 414.494) | 1312.194 (1305.803 / 1317.906) | 456.594 (443.469 / 474.486) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | 18.565 (18.416 / 18.838) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **18.031 (17.986 / 18.257)** | 86.834 (85.545 / 87.424) | 29.918 (27.436 / 30.133) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 19.599 (19.511 / 19.659) | - | **18.500 (18.414 / 18.690)** | 203.472 (202.322 / 204.393) | 30.160 (29.532 / 30.656) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **2.173 (2.164 / 2.197)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 5.908 (5.785 / 6.030) | 26.725 (26.254 / 26.829) | 8.377 (8.315 / 8.518) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 24.983 (24.822 / 25.444) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **24.786 (24.596 / 25.024)** | 74.756 (73.838 / 75.469) | 31.149 (30.125 / 31.581) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 22.848 (22.774 / 22.988) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **22.108 (21.934 / 22.142)** | 75.822 (74.792 / 76.323) | 30.848 (29.019 / 31.234) | - |
