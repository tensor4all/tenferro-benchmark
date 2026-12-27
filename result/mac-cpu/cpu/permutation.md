# CPU Permutation Benchmark Results

- Target profile: `mac-cpu`
- Suite: `cpu/permutation`
- Suite file: `benchmarks/cpu/permutation.yaml`
- Timestamp: `2026-12-27T18:54:02.863508+00:00`
- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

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
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 12.341 (11.487 / 14.046) | skipped (rebuild with --features hptt) | 13.187 (12.030 / 16.164) | 13.097 (12.455 / 17.468) | **12.073 (11.902 / 12.274)** | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **8.782 (8.357 / 9.580)** | - | - | 10.582 (10.110 / 11.440) |
| `reverse_15d_3` | 15D 3^15 reverse | 39.637 (35.829 / 45.002) | skipped (rebuild with --features hptt) | 32.686 (31.149 / 34.418) | 144.222 (108.195 / 151.380) | **25.719 (23.512 / 28.794)** | - |
| `reverse_23d_2` | 23D 2^23 reverse | 37.604 (32.286 / 51.635) | skipped (rebuild with --features hptt) | 27.287 (26.208 / 30.052) | 88.827 (65.346 / 98.941) | **26.835 (23.582 / 30.503)** | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | 5851.284 (4175.556 / 8171.924) | skipped (rebuild with --features hptt) | 5180.608 (3952.663 / 7502.349) | **3558.607 (3009.994 / 4298.747)** | 7902.331 (5482.018 / 8300.468) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | **8.946 (8.332 / 10.959)** | skipped (rebuild with --features hptt) | 10.915 (10.122 / 12.427) | 17.210 (16.473 / 18.085) | 11.433 (11.213 / 11.711) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 21.696 (19.286 / 25.572) | - | **17.515 (16.271 / 20.282)** | 195.148 (188.159 / 198.974) | 18.898 (17.700 / 20.947) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **7.096 (6.845 / 7.531)** | skipped (rebuild with --features hptt) | 10.718 (10.541 / 11.320) | 15.360 (14.420 / 16.744) | 9.798 (8.672 / 11.407) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | **18.546 (18.111 / 19.796)** | skipped (rebuild with --features hptt) | 21.649 (20.842 / 22.457) | 24.067 (20.875 / 25.767) | 20.386 (19.745 / 21.037) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | **28.216 (24.222 / 33.047)** | skipped (rebuild with --features hptt) | 36.068 (33.882 / 42.490) | 277.260 (266.534 / 281.890) | 40.759 (35.737 / 44.098) | - |

## Threads: 4

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | **9.590 (9.189 / 11.799)** | skipped (rebuild with --features hptt) | 10.676 (10.028 / 10.821) | 13.244 (11.600 / 18.757) | 11.357 (9.571 / 12.486) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **7.773 (7.697 / 7.941)** | - | - | 7.797 (7.669 / 7.898) |
| `reverse_15d_3` | 15D 3^15 reverse | 27.806 (23.585 / 32.921) | skipped (rebuild with --features hptt) | 28.394 (25.814 / 31.802) | 137.801 (111.604 / 155.906) | **16.604 (15.413 / 17.643)** | - |
| `reverse_23d_2` | 23D 2^23 reverse | 22.296 (19.399 / 29.447) | skipped (rebuild with --features hptt) | 22.930 (21.946 / 24.524) | 107.318 (84.006 / 120.832) | **18.520 (15.655 / 25.556)** | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | 8792.425 (6992.520 / 9578.897) | skipped (rebuild with --features hptt) | **3371.494 (2845.230 / 6694.561)** | 4693.906 (3088.165 / 5434.951) | 7726.253 (5106.953 / 10989.515) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | **8.773 (8.556 / 8.861)** | skipped (rebuild with --features hptt) | 11.326 (11.064 / 11.794) | 20.308 (18.189 / 24.814) | 13.660 (11.257 / 14.997) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | **12.309 (11.557 / 13.854)** | - | 14.805 (13.948 / 15.973) | 218.637 (202.028 / 225.450) | 12.885 (12.407 / 13.226) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **4.864 (4.363 / 5.284)** | skipped (rebuild with --features hptt) | 6.241 (5.928 / 6.811) | 18.004 (17.140 / 19.437) | 7.097 (6.196 / 7.955) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | **13.511 (12.813 / 15.374)** | skipped (rebuild with --features hptt) | 16.816 (15.480 / 18.235) | 20.398 (18.850 / 20.821) | 17.533 (16.160 / 19.107) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | **15.726 (14.789 / 17.138)** | skipped (rebuild with --features hptt) | 18.021 (17.302 / 18.955) | 264.634 (251.314 / 277.299) | 31.561 (26.731 / 32.386) | - |
