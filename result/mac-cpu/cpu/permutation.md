# CPU Permutation Benchmark Results

- Target profile: `mac-cpu`
- Suite: `cpu/permutation`
- Suite file: `benchmarks/cpu/permutation.yaml`
- Timestamp: `2026-11-29T18:54:35.721668+00:00`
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
- Performance levels: `Standard: 3 physical / 3 logical (L1i 192 KiB, L1d 128 KiB, L2 12 MiB, 3 CPUs/L2)`
- Python platform: `macOS-26.7.2-arm64-arm-64bit-Mach-O`
- Container: `none`

Thread counts are controlled via `RAYON_NUM_THREADS` / `OMP_NUM_THREADS` / `JULIA_NUM_THREADS`; no CPU-affinity pinning (`taskset` / `numactl`) was applied. The controlled thread environment is recorded per thread count in the run's `run_t<N>.yaml`.

`tenferro-rs` measures `TypedTensorView::transpose_view` followed by `BackendSession::to_contiguous_read`; one shared session is entered before timing, and input view descriptors and metadata-only `transpose_view` are built outside the timed region. Materialization accepts arbitrary source strides. Every backend allocates a fresh destination inside each timed call, so the table compares allocation-inclusive end-to-end materialization rather than destination-reuse copy kernels. `hptt` only participates in patterns with a contiguous source and destination. Correctness is verified against an internal, untimed odometer reference before any timing; a `FAILED` cell means that backend's output did not match the reference for that pattern.

## Threads: 1

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | **11.632 (11.307 / 12.540)** | skipped (rebuild with --features hptt) | 12.832 (12.090 / 14.245) | 13.993 (12.307 / 16.919) | 12.881 (12.073 / 13.206) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | 8.247 (7.566 / 9.124) | - | - | **8.190 (8.101 / 9.355)** |
| `reverse_15d_3` | 15D 3^15 reverse | 55.111 (50.054 / 59.525) | skipped (rebuild with --features hptt) | 39.847 (37.771 / 42.312) | 116.972 (112.422 / 125.967) | **22.315 (21.512 / 22.976)** | - |
| `reverse_23d_2` | 23D 2^23 reverse | 45.085 (41.954 / 49.417) | skipped (rebuild with --features hptt) | 28.478 (27.775 / 28.822) | 67.687 (64.946 / 72.860) | **24.255 (23.276 / 26.473)** | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | 7311.524 (6705.184 / 9103.782) | skipped (rebuild with --features hptt) | 5427.640 (3126.368 / 6681.467) | **4668.302 (4123.207 / 7257.756)** | 8030.755 (6944.496 / 9724.382) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | 12.827 (11.357 / 16.210) | skipped (rebuild with --features hptt) | 13.443 (12.956 / 14.808) | 16.542 (16.243 / 16.670) | **10.613 (10.314 / 10.664)** | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | **16.714 (15.154 / 18.732)** | - | 22.001 (20.640 / 26.103) | 195.155 (192.321 / 197.451) | 17.013 (16.673 / 17.727) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **7.126 (6.985 / 7.384)** | skipped (rebuild with --features hptt) | 9.775 (9.524 / 10.064) | 19.997 (18.926 / 22.231) | 9.352 (8.904 / 10.373) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 18.409 (17.683 / 24.538) | skipped (rebuild with --features hptt) | 21.466 (20.517 / 21.951) | **17.716 (17.304 / 18.139)** | 18.249 (17.293 / 18.813) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | **23.197 (22.841 / 24.273)** | skipped (rebuild with --features hptt) | 27.188 (26.563 / 28.209) | 238.310 (230.263 / 247.072) | 41.159 (34.709 / 46.250) | - |

## Threads: 4

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | **7.590 (7.460 / 8.077)** | skipped (rebuild with --features hptt) | 9.669 (8.822 / 10.024) | 16.098 (14.208 / 17.736) | 12.552 (9.892 / 12.730) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **8.508 (7.843 / 9.033)** | - | - | 9.543 (9.097 / 10.498) |
| `reverse_15d_3` | 15D 3^15 reverse | 26.896 (23.303 / 33.099) | skipped (rebuild with --features hptt) | **14.983 (14.225 / 15.869)** | 121.654 (115.555 / 136.118) | 16.871 (15.888 / 17.816) | - |
| `reverse_23d_2` | 23D 2^23 reverse | 29.921 (22.063 / 36.415) | skipped (rebuild with --features hptt) | 19.804 (17.322 / 23.291) | 70.829 (59.565 / 88.541) | **12.828 (11.278 / 14.676)** | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | 10413.725 (4527.616 / 13450.034) | skipped (rebuild with --features hptt) | **3416.571 (3116.225 / 4208.200)** | 7955.645 (5900.210 / 8319.688) | 7111.288 (4529.716 / 8299.477) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | **8.443 (8.024 / 8.716)** | skipped (rebuild with --features hptt) | 10.131 (9.581 / 10.414) | 18.698 (17.427 / 19.736) | 11.204 (10.206 / 12.795) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 13.298 (12.158 / 14.699) | - | 12.292 (11.724 / 12.972) | 182.044 (179.935 / 198.287) | **10.504 (10.078 / 10.645)** | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **3.534 (3.409 / 4.029)** | skipped (rebuild with --features hptt) | 6.685 (6.123 / 8.496) | 14.346 (13.211 / 14.932) | 4.804 (4.496 / 5.003) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | **12.078 (11.373 / 12.953)** | skipped (rebuild with --features hptt) | 15.210 (14.141 / 16.044) | 18.993 (18.588 / 19.955) | 14.009 (12.840 / 15.487) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | **16.144 (15.846 / 16.823)** | skipped (rebuild with --features hptt) | 17.123 (16.494 / 18.228) | 298.356 (284.111 / 327.872) | 27.402 (23.785 / 28.833) | - |
