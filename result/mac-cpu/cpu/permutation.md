# CPU Permutation Benchmark Results

- Target profile: `mac-cpu`
- Suite: `cpu/permutation`
- Suite file: `benchmarks/cpu/permutation.yaml`
- Timestamp: `2026-11-28T19:06:11.366508+00:00`
- tenferro-rs commit: `1ba9f33521691170c763dfce9b6c9bb56ca523c2`

## CPU Information

- Model: `Apple M1 (Virtual)`
- Vendor: `Apple`
- Logical CPUs: `3`
- Physical CPUs: `3`
- Sockets: `1`
- Cores per socket: `3`
- Threads per core: `1`
- NUMA nodes: `1`
- Performance levels: `Standard: 3 physical / 3 logical (L1i 128 KiB, L1d 64 KiB, L2 4 MiB, 3 CPUs/L2)`
- Python platform: `macOS-26.7.2-arm64-arm-64bit-Mach-O`
- Container: `none`

Thread counts are controlled via `RAYON_NUM_THREADS` / `OMP_NUM_THREADS` / `JULIA_NUM_THREADS`; no CPU-affinity pinning (`taskset` / `numactl`) was applied. The controlled thread environment is recorded per thread count in the run's `run_t<N>.yaml`.

`tenferro-rs` measures `TypedTensorView::transpose_view` followed by `BackendSession::to_contiguous_read`; one shared session is entered before timing, and input view descriptors and metadata-only `transpose_view` are built outside the timed region. Materialization accepts arbitrary source strides. Every backend allocates a fresh destination inside each timed call, so the table compares allocation-inclusive end-to-end materialization rather than destination-reuse copy kernels. `hptt` only participates in patterns with a contiguous source and destination. Correctness is verified against an internal, untimed odometer reference before any timing; a `FAILED` cell means that backend's output did not match the reference for that pattern.

## Threads: 1

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | **10.299 (9.896 / 10.605)** | skipped (rebuild with --features hptt) | 10.998 (10.465 / 11.865) | 17.812 (15.208 / 21.240) | 18.175 (15.264 / 19.501) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **8.566 (8.207 / 8.953)** | - | - | 10.067 (9.231 / 10.810) |
| `reverse_15d_3` | 15D 3^15 reverse | 34.360 (33.547 / 35.101) | skipped (rebuild with --features hptt) | **31.458 (31.189 / 32.833)** | 141.334 (124.736 / 151.479) | 39.632 (33.430 / 45.379) | - |
| `reverse_23d_2` | 23D 2^23 reverse | **23.452 (22.906 / 24.672)** | skipped (rebuild with --features hptt) | 25.999 (25.780 / 26.664) | 120.825 (97.643 / 131.402) | 32.824 (25.032 / 36.286) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | 8654.682 (6442.168 / 10167.545) | skipped (rebuild with --features hptt) | 4557.631 (3749.843 / 8837.841) | **4020.154 (3201.706 / 5156.360)** | 9716.723 (6182.316 / 11594.306) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | **9.443 (8.530 / 10.192)** | skipped (rebuild with --features hptt) | 10.644 (10.209 / 12.044) | 24.165 (20.571 / 27.971) | 17.016 (13.366 / 19.935) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | **14.793 (14.678 / 15.645)** | - | 18.274 (16.773 / 19.772) | 246.318 (220.535 / 287.334) | 21.253 (19.442 / 22.166) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **6.690 (6.428 / 7.369)** | skipped (rebuild with --features hptt) | 10.960 (10.217 / 12.040) | 15.989 (15.104 / 16.549) | 8.098 (7.962 / 8.477) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 23.391 (19.854 / 27.171) | skipped (rebuild with --features hptt) | 22.952 (21.923 / 24.443) | **18.248 (18.066 / 18.554)** | 19.253 (18.827 / 20.053) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | **32.281 (29.854 / 44.994)** | skipped (rebuild with --features hptt) | 36.123 (32.366 / 47.221) | 281.018 (269.846 / 294.736) | 38.870 (37.684 / 40.887) | - |

## Threads: 4

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | **8.904 (8.691 / 9.160)** | skipped (rebuild with --features hptt) | 10.193 (10.072 / 10.354) | 18.674 (15.308 / 21.950) | 11.182 (10.155 / 11.887) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **13.400 (12.088 / 16.339)** | - | - | 15.777 (12.604 / 16.707) |
| `reverse_15d_3` | 15D 3^15 reverse | 27.132 (25.912 / 29.081) | skipped (rebuild with --features hptt) | 26.299 (25.007 / 30.198) | 197.411 (176.716 / 215.964) | **23.978 (18.481 / 26.362)** | - |
| `reverse_23d_2` | 23D 2^23 reverse | 41.184 (36.096 / 53.749) | skipped (rebuild with --features hptt) | **18.782 (18.063 / 22.778)** | 92.178 (81.906 / 114.689) | 24.289 (19.357 / 25.645) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | 12121.694 (6244.140 / 14150.712) | skipped (rebuild with --features hptt) | **6006.201 (5609.733 / 6755.165)** | 9564.638 (8007.440 / 11416.346) | 8117.141 (6456.694 / 10925.252) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | **9.012 (8.939 / 9.176)** | skipped (rebuild with --features hptt) | 11.717 (11.179 / 12.354) | 21.912 (18.544 / 25.408) | 13.295 (12.085 / 14.160) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | **10.804 (10.473 / 12.832)** | - | 13.836 (13.549 / 14.191) | 289.567 (242.008 / 309.054) | 14.633 (12.688 / 15.219) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | 10.200 (7.943 / 12.444) | skipped (rebuild with --features hptt) | **6.281 (5.860 / 7.312)** | 23.155 (20.881 / 27.732) | 7.974 (7.145 / 8.657) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | **14.356 (12.968 / 16.068)** | skipped (rebuild with --features hptt) | 17.542 (16.928 / 18.802) | 23.771 (21.485 / 25.123) | 15.293 (14.094 / 16.086) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | **17.553 (16.803 / 19.137)** | skipped (rebuild with --features hptt) | 21.034 (20.755 / 24.091) | 258.603 (252.741 / 264.943) | 33.110 (26.050 / 36.277) | - |
