# CPU Permutation Benchmark Results

- Target profile: `amd-cpu`
- Suite: `cpu/permutation`
- Suite file: `benchmarks/cpu/permutation.yaml`
- Timestamp: `2026-12-23T19:16:47.090162+00:00`
- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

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
- Python platform: `Linux-7.0.0-1021-aws-x86_64-with-glibc2.39`
- L3 domains (shared CPUs): `0-3`
- Container: `devcontainer`

Thread counts are controlled via `RAYON_NUM_THREADS` / `OMP_NUM_THREADS` / `JULIA_NUM_THREADS`; no CPU-affinity pinning (`taskset` / `numactl`) was applied. The controlled thread environment is recorded per thread count in the run's `run_t<N>.yaml`.

`tenferro-rs` measures `TypedTensorView::transpose_view` followed by `BackendSession::to_contiguous_read`; one shared session is entered before timing, and input view descriptors and metadata-only `transpose_view` are built outside the timed region. Materialization accepts arbitrary source strides. Every backend allocates a fresh destination inside each timed call, so the table compares allocation-inclusive end-to-end materialization rather than destination-reuse copy kernels. `hptt` only participates in patterns with a contiguous source and destination. Correctness is verified against an internal, untimed odometer reference before any timing; a `FAILED` cell means that backend's output did not match the reference for that pattern.

## Threads: 1

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | **46.207 (46.054 / 46.344)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 48.277 (48.160 / 48.362) | 73.791 (68.508 / 75.195) | 47.288 (45.897 / 54.221) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **51.988 (51.848 / 52.210)** | - | - | 52.095 (51.946 / 52.304) |
| `reverse_15d_3` | 15D 3^15 reverse | 67.588 (66.154 / 68.257) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **65.084 (64.736 / 65.415)** | 200.134 (195.655 / 204.356) | 95.865 (95.551 / 105.096) | - |
| `reverse_23d_2` | 23D 2^23 reverse | 39.188 (38.824 / 40.525) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **35.309 (34.798 / 35.954)** | 137.407 (114.835 / 139.810) | 70.481 (69.134 / 71.638) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **795.743 (792.960 / 803.241)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 873.012 (869.753 / 877.751) | 1368.992 (1361.989 / 1372.158) | 928.849 (920.822 / 940.562) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | 42.668 (42.619 / 42.724) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **42.044 (41.918 / 42.169)** | 84.004 (80.236 / 85.782) | 61.070 (59.113 / 62.028) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 44.713 (44.552 / 44.795) | - | **43.591 (43.423 / 47.120)** | 187.846 (186.808 / 189.249) | 63.437 (60.721 / 63.854) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **7.032 (6.954 / 7.166)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 15.217 (15.073 / 15.489) | 37.324 (36.861 / 38.645) | 15.951 (15.800 / 16.158) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | **50.798 (50.395 / 50.985)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 52.150 (52.031 / 52.519) | 70.936 (69.892 / 72.360) | 64.079 (61.666 / 66.527) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 73.905 (73.079 / 74.421) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 73.729 (70.765 / 76.504) | 65.904 (64.321 / 67.622) | **60.378 (59.736 / 60.639)** | - |

## Threads: 4

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 16.789 (16.704 / 17.180) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **15.858 (15.716 / 16.053)** | 76.917 (66.582 / 78.375) | 17.749 (17.222 / 27.974) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **52.031 (51.917 / 52.212)** | - | - | 53.282 (53.127 / 53.426) |
| `reverse_15d_3` | 15D 3^15 reverse | 44.907 (44.635 / 45.507) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 43.076 (42.117 / 44.054) | 210.856 (210.009 / 217.112) | **39.069 (36.264 / 48.430)** | - |
| `reverse_23d_2` | 23D 2^23 reverse | **15.218 (14.758 / 19.316)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 29.879 (29.338 / 31.768) | 147.628 (121.876 / 152.594) | 20.488 (19.576 / 21.327) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **316.980 (313.186 / 317.389)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 362.832 (357.401 / 380.158) | 1272.004 (1257.646 / 1275.611) | 413.929 (404.705 / 422.008) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | 16.203 (16.078 / 16.284) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **16.186 (16.107 / 16.419)** | 97.934 (96.527 / 98.498) | 28.315 (26.138 / 29.129) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 19.059 (19.003 / 19.301) | - | **17.004 (16.960 / 17.201)** | 188.392 (186.052 / 188.717) | 31.488 (30.651 / 32.135) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **2.320 (2.294 / 2.400)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 5.586 (5.533 / 5.771) | 37.828 (37.446 / 38.098) | 7.930 (7.787 / 8.086) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | **20.463 (20.386 / 20.802)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 20.698 (20.664 / 20.934) | 66.279 (65.630 / 67.110) | 29.979 (29.531 / 30.180) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 23.230 (23.050 / 23.548) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **22.912 (22.634 / 23.115)** | 68.702 (67.696 / 69.270) | 31.100 (30.360 / 31.211) | - |
