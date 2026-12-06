# CPU Permutation Benchmark Results

- Target profile: `mac-cpu`
- Suite: `cpu/permutation`
- Suite file: `benchmarks/cpu/permutation.yaml`
- Timestamp: `2026-12-06T19:10:16.260541+00:00`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

## CPU Information

- Model: `Apple M1 (Virtual)`
- Vendor: `Apple`
- Logical CPUs: `3`
- Physical CPUs: `3`
- Sockets: `1`
- Cores per socket: `3`
- Threads per core: `1`
- NUMA nodes: `1`
- Performance levels: `Standard: 3 physical / 3 logical (L1i 192 KiB, L1d 128 KiB, L2 12 MiB, 3 CPUs/L2)`
- Python platform: `macOS-26.7.2-arm64-arm-64bit-Mach-O`
- Container: `none`

Thread counts are controlled via `RAYON_NUM_THREADS` / `OMP_NUM_THREADS` / `JULIA_NUM_THREADS`; no CPU-affinity pinning (`taskset` / `numactl`) was applied. The controlled thread environment is recorded per thread count in the run's `run_t<N>.yaml`.

`tenferro-rs` measures `TypedTensorView::transpose_view` followed by `BackendSession::to_contiguous_read`; one shared session is entered before timing, and input view descriptors and metadata-only `transpose_view` are built outside the timed region. Materialization accepts arbitrary source strides. Every backend allocates a fresh destination inside each timed call, so the table compares allocation-inclusive end-to-end materialization rather than destination-reuse copy kernels. `hptt` only participates in patterns with a contiguous source and destination. Correctness is verified against an internal, untimed odometer reference before any timing; a `FAILED` cell means that backend's output did not match the reference for that pattern.

## Threads: 1

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | **12.067 (11.802 / 14.832)** | skipped (rebuild with --features hptt) | 12.948 (12.552 / 13.693) | 15.464 (13.703 / 18.561) | 16.134 (13.897 / 17.650) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **8.410 (8.019 / 9.533)** | - | - | 8.994 (8.705 / 9.308) |
| `reverse_15d_3` | 15D 3^15 reverse | 56.419 (46.185 / 65.877) | skipped (rebuild with --features hptt) | 43.559 (41.260 / 51.221) | 136.573 (125.111 / 146.580) | **26.291 (24.255 / 27.241)** | - |
| `reverse_23d_2` | 23D 2^23 reverse | 45.759 (36.455 / 50.127) | skipped (rebuild with --features hptt) | 36.525 (32.693 / 41.694) | 89.533 (73.666 / 114.080) | **21.551 (21.089 / 21.861)** | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | 7756.157 (6218.478 / 8507.660) | skipped (rebuild with --features hptt) | **5441.557 (3911.163 / 6275.434)** | 9094.969 (6096.122 / 10975.277) | 7363.039 (5929.551 / 8867.584) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | 19.129 (16.416 / 21.707) | skipped (rebuild with --features hptt) | 18.832 (16.972 / 20.475) | 16.056 (15.665 / 16.485) | **11.296 (10.731 / 11.616)** | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 20.163 (18.434 / 22.562) | - | 18.213 (17.961 / 18.981) | 216.527 (212.193 / 226.916) | **16.476 (16.348 / 16.589)** | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **7.254 (7.073 / 7.642)** | skipped (rebuild with --features hptt) | 10.878 (10.723 / 11.397) | 22.533 (20.100 / 27.011) | 8.954 (8.528 / 9.577) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 27.010 (19.791 / 29.950) | skipped (rebuild with --features hptt) | **20.037 (19.885 / 20.490)** | 31.427 (24.698 / 32.623) | 38.431 (34.744 / 41.299) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | **29.080 (28.175 / 30.894)** | skipped (rebuild with --features hptt) | 32.965 (32.348 / 34.269) | 260.052 (250.462 / 268.989) | 78.026 (53.728 / 80.974) | - |

## Threads: 4

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | **8.112 (7.966 / 9.099)** | skipped (rebuild with --features hptt) | 10.817 (10.482 / 11.353) | 13.677 (12.587 / 15.289) | 9.449 (8.864 / 9.787) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **8.649 (8.106 / 8.971)** | - | - | 8.932 (8.796 / 9.473) |
| `reverse_15d_3` | 15D 3^15 reverse | 28.099 (25.449 / 35.992) | skipped (rebuild with --features hptt) | 27.959 (25.454 / 30.778) | 125.760 (121.667 / 131.072) | **18.634 (16.442 / 19.152)** | - |
| `reverse_23d_2` | 23D 2^23 reverse | **21.820 (17.616 / 29.470)** | skipped (rebuild with --features hptt) | 24.348 (22.126 / 34.840) | 82.196 (63.995 / 96.714) | 23.090 (19.003 / 26.657) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **6065.481 (4700.956 / 9308.705)** | skipped (rebuild with --features hptt) | 6200.080 (5019.086 / 8538.317) | 8712.602 (6305.199 / 10979.912) | 7063.353 (5064.835 / 7617.660) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | 12.985 (12.404 / 14.463) | skipped (rebuild with --features hptt) | 14.787 (13.754 / 16.970) | 20.895 (17.718 / 21.465) | **12.056 (10.134 / 12.299)** | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 18.575 (14.350 / 23.456) | - | 22.912 (20.268 / 25.646) | 238.336 (219.586 / 259.357) | **13.603 (12.094 / 14.337)** | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **4.426 (4.051 / 5.207)** | skipped (rebuild with --features hptt) | 6.437 (5.899 / 6.547) | 27.653 (22.534 / 33.713) | 6.122 (5.660 / 6.657) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | **14.283 (13.281 / 14.846)** | skipped (rebuild with --features hptt) | 16.903 (15.662 / 17.506) | 21.391 (19.302 / 23.300) | 14.862 (13.760 / 15.855) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 21.137 (20.928 / 23.260) | skipped (rebuild with --features hptt) | **19.297 (18.500 / 19.952)** | 246.137 (244.271 / 255.991) | 32.844 (25.314 / 37.894) | - |
