# CPU Permutation Benchmark Results

- Target profile: `mac-cpu`
- Suite: `cpu/permutation`
- Suite file: `benchmarks/cpu/permutation.yaml`
- Timestamp: `2026-12-13T19:02:59.777592+00:00`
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
- Python platform: `macOS-26.7.3-arm64-arm-64bit-Mach-O`
- Container: `none`

Thread counts are controlled via `RAYON_NUM_THREADS` / `OMP_NUM_THREADS` / `JULIA_NUM_THREADS`; no CPU-affinity pinning (`taskset` / `numactl`) was applied. The controlled thread environment is recorded per thread count in the run's `run_t<N>.yaml`.

`tenferro-rs` measures `TypedTensorView::transpose_view` followed by `BackendSession::to_contiguous_read`; one shared session is entered before timing, and input view descriptors and metadata-only `transpose_view` are built outside the timed region. Materialization accepts arbitrary source strides. Every backend allocates a fresh destination inside each timed call, so the table compares allocation-inclusive end-to-end materialization rather than destination-reuse copy kernels. `hptt` only participates in patterns with a contiguous source and destination. Correctness is verified against an internal, untimed odometer reference before any timing; a `FAILED` cell means that backend's output did not match the reference for that pattern.

## Threads: 1

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | **10.713 (10.535 / 12.338)** | skipped (rebuild with --features hptt) | 10.771 (10.136 / 11.463) | 16.667 (15.076 / 20.071) | 13.369 (12.540 / 13.605) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **7.634 (7.461 / 8.055)** | - | - | 7.660 (7.502 / 8.032) |
| `reverse_15d_3` | 15D 3^15 reverse | 42.119 (37.601 / 44.660) | skipped (rebuild with --features hptt) | 33.775 (32.484 / 35.063) | 135.273 (115.469 / 148.731) | **27.393 (25.371 / 29.366)** | - |
| `reverse_23d_2` | 23D 2^23 reverse | 36.547 (33.369 / 39.815) | skipped (rebuild with --features hptt) | **28.013 (27.217 / 28.627)** | 95.456 (78.363 / 107.349) | 30.024 (25.040 / 32.194) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | 7710.658 (3030.622 / 10286.997) | skipped (rebuild with --features hptt) | 5719.305 (4897.777 / 11322.503) | **3464.499 (2870.021 / 3992.132)** | 9782.255 (5641.990 / 10726.553) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | **9.285 (8.928 / 9.632)** | skipped (rebuild with --features hptt) | 11.776 (11.533 / 12.108) | 16.862 (16.632 / 17.209) | 10.755 (10.367 / 10.881) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | **17.926 (17.630 / 18.252)** | - | 18.852 (18.647 / 19.366) | 199.415 (191.157 / 208.058) | 24.470 (19.141 / 26.524) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **6.446 (6.258 / 7.342)** | skipped (rebuild with --features hptt) | 9.575 (9.470 / 9.914) | 18.405 (15.964 / 20.540) | 8.351 (8.116 / 9.686) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 25.150 (22.735 / 27.011) | skipped (rebuild with --features hptt) | 22.672 (21.927 / 23.343) | **17.992 (17.840 / 18.197)** | 18.902 (18.690 / 19.062) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | **24.018 (22.398 / 26.331)** | skipped (rebuild with --features hptt) | 24.265 (23.236 / 25.440) | 354.373 (270.207 / 397.799) | 47.003 (43.026 / 47.918) | - |

## Threads: 4

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 9.110 (8.604 / 9.317) | skipped (rebuild with --features hptt) | 10.546 (10.215 / 11.330) | 13.586 (10.675 / 14.380) | **7.859 (7.535 / 8.224)** | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **8.353 (8.044 / 8.887)** | - | - | 8.839 (8.632 / 10.148) |
| `reverse_15d_3` | 15D 3^15 reverse | 27.079 (24.460 / 30.481) | skipped (rebuild with --features hptt) | 23.366 (21.005 / 29.436) | 122.886 (120.443 / 139.240) | **11.373 (10.885 / 12.529)** | - |
| `reverse_23d_2` | 23D 2^23 reverse | 27.895 (18.202 / 31.291) | skipped (rebuild with --features hptt) | 26.338 (19.755 / 33.172) | 82.198 (71.372 / 109.183) | **12.881 (10.222 / 13.680)** | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | 8755.458 (5971.985 / 11077.160) | skipped (rebuild with --features hptt) | **5577.467 (4569.107 / 8084.651)** | 9716.386 (7301.752 / 10044.873) | 7908.473 (5993.113 / 8545.429) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | **8.986 (8.658 / 9.350)** | skipped (rebuild with --features hptt) | 11.855 (11.624 / 12.080) | 15.789 (15.383 / 16.400) | 12.023 (11.063 / 12.774) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 13.002 (11.902 / 14.228) | - | 13.621 (13.492 / 14.310) | 191.904 (189.946 / 209.004) | **11.251 (10.623 / 12.028)** | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **5.045 (4.444 / 5.822)** | skipped (rebuild with --features hptt) | 6.097 (5.986 / 6.447) | 16.287 (14.963 / 17.903) | 5.444 (5.216 / 5.564) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 13.265 (12.579 / 13.875) | skipped (rebuild with --features hptt) | 14.761 (14.229 / 16.142) | 20.444 (18.921 / 23.446) | **12.148 (11.539 / 13.041)** | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | **15.432 (14.920 / 15.990)** | skipped (rebuild with --features hptt) | 17.924 (17.093 / 18.405) | 278.402 (267.993 / 283.489) | 21.748 (20.761 / 23.872) | - |
