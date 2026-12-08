# CPU Permutation Benchmark Results

- Target profile: `amd-cpu`
- Suite: `cpu/permutation`
- Suite file: `benchmarks/cpu/permutation.yaml`
- Timestamp: `2026-12-08T19:13:43.068778+00:00`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

## CPU Information

- Model: `Intel(R) Xeon(R) 6975P-C`
- Vendor: `GenuineIntel`
- Logical CPUs: `4`
- Sockets: `1`
- Cores per socket: `2`
- Threads per core: `2`
- NUMA nodes: `1`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-7.0.0-1018-aws-x86_64-with-glibc2.39`
- L3 domains (shared CPUs): `0-3`
- Container: `devcontainer`

Thread counts are controlled via `RAYON_NUM_THREADS` / `OMP_NUM_THREADS` / `JULIA_NUM_THREADS`; no CPU-affinity pinning (`taskset` / `numactl`) was applied. The controlled thread environment is recorded per thread count in the run's `run_t<N>.yaml`.

`tenferro-rs` measures `TypedTensorView::transpose_view` followed by `BackendSession::to_contiguous_read`; one shared session is entered before timing, and input view descriptors and metadata-only `transpose_view` are built outside the timed region. Materialization accepts arbitrary source strides. Every backend allocates a fresh destination inside each timed call, so the table compares allocation-inclusive end-to-end materialization rather than destination-reuse copy kernels. `hptt` only participates in patterns with a contiguous source and destination. Correctness is verified against an internal, untimed odometer reference before any timing; a `FAILED` cell means that backend's output did not match the reference for that pattern.

## Threads: 1

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 54.315 (54.132 / 54.649) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 48.405 (48.278 / 48.494) | 65.285 (63.862 / 75.165) | **46.456 (44.270 / 51.719)** | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **52.206 (52.161 / 52.346)** | - | - | 52.666 (52.580 / 52.803) |
| `reverse_15d_3` | 15D 3^15 reverse | 73.204 (71.580 / 74.556) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **67.667 (67.460 / 67.962)** | 196.096 (192.262 / 203.328) | 95.843 (95.013 / 107.937) | - |
| `reverse_23d_2` | 23D 2^23 reverse | 42.608 (42.306 / 42.706) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **40.163 (40.050 / 40.492)** | 139.719 (135.835 / 144.348) | 63.679 (63.088 / 64.310) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **863.631 (860.324 / 867.592)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 924.600 (921.120 / 928.021) | 1344.426 (1330.938 / 1348.163) | 940.748 (934.452 / 947.297) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | 44.835 (44.415 / 45.412) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **43.083 (43.013 / 43.208)** | 87.998 (80.756 / 88.296) | 57.802 (56.494 / 58.974) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 44.860 (44.754 / 45.205) | - | **44.592 (44.334 / 44.825)** | 188.161 (185.795 / 188.649) | 61.570 (61.278 / 61.867) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **7.758 (7.627 / 8.062)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 15.795 (15.607 / 16.111) | 41.530 (40.801 / 42.101) | 17.833 (17.755 / 18.036) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 52.220 (52.128 / 52.333) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **51.220 (51.123 / 51.333)** | 64.661 (63.097 / 65.082) | 66.896 (66.232 / 67.418) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 78.010 (77.308 / 78.369) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 78.765 (78.042 / 79.263) | 75.866 (74.212 / 77.205) | **62.874 (62.519 / 63.817)** | - |

## Threads: 4

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 17.364 (17.275 / 17.429) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **16.300 (16.175 / 16.420)** | 74.959 (66.902 / 76.546) | 17.067 (16.693 / 24.938) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **52.568 (52.481 / 52.605)** | - | - | 52.750 (52.683 / 53.047) |
| `reverse_15d_3` | 15D 3^15 reverse | 44.875 (44.400 / 45.526) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 44.428 (44.305 / 44.939) | 200.580 (195.351 / 209.866) | **39.414 (37.645 / 49.326)** | - |
| `reverse_23d_2` | 23D 2^23 reverse | **20.409 (20.188 / 20.428)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 31.064 (30.691 / 33.419) | 142.109 (140.548 / 145.866) | 20.841 (19.969 / 21.667) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **325.354 (323.778 / 361.118)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 355.722 (353.118 / 378.005) | 1276.954 (1261.015 / 1278.849) | 406.833 (403.115 / 433.116) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | 16.906 (16.862 / 17.063) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **16.901 (16.793 / 17.057)** | 96.317 (92.613 / 103.412) | 26.305 (25.830 / 26.504) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 19.875 (19.757 / 20.087) | - | **18.539 (18.446 / 18.666)** | 184.679 (182.264 / 188.225) | 29.920 (29.105 / 30.251) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **2.461 (2.405 / 2.521)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 5.636 (5.573 / 5.701) | 36.655 (35.797 / 37.543) | 8.613 (8.422 / 8.755) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | **20.305 (20.077 / 20.557)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 20.610 (20.480 / 20.715) | 64.005 (61.924 / 64.525) | 31.010 (29.243 / 32.012) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 23.390 (23.107 / 23.642) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **22.925 (22.864 / 23.146)** | 68.824 (68.222 / 69.262) | 32.155 (31.498 / 32.357) | - |
