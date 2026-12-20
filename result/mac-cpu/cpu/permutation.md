# CPU Permutation Benchmark Results

- Target profile: `mac-cpu`
- Suite: `cpu/permutation`
- Suite file: `benchmarks/cpu/permutation.yaml`
- Timestamp: `2026-12-20T18:53:51.213794+00:00`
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
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | **11.529 (10.675 / 13.738)** | skipped (rebuild with --features hptt) | 12.052 (11.518 / 12.252) | 16.741 (12.340 / 21.358) | 13.952 (13.058 / 14.572) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **8.115 (7.845 / 8.380)** | - | - | 8.512 (7.750 / 8.707) |
| `reverse_15d_3` | 15D 3^15 reverse | 43.928 (41.716 / 47.963) | skipped (rebuild with --features hptt) | 42.535 (37.816 / 44.803) | 127.548 (122.107 / 133.420) | **27.800 (23.174 / 36.953)** | - |
| `reverse_23d_2` | 23D 2^23 reverse | 48.914 (45.123 / 51.826) | skipped (rebuild with --features hptt) | 34.848 (32.999 / 38.969) | 85.345 (64.534 / 97.898) | **24.710 (22.303 / 26.433)** | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **2924.433 (2733.285 / 3272.845)** | skipped (rebuild with --features hptt) | 3907.626 (3251.323 / 9322.077) | 5283.559 (3383.377 / 5988.175) | 5922.093 (4960.253 / 7679.910) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | 14.563 (12.723 / 14.884) | skipped (rebuild with --features hptt) | 15.746 (13.842 / 16.492) | 17.435 (16.103 / 18.314) | **12.085 (10.638 / 12.660)** | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 20.154 (18.339 / 22.426) | - | 25.335 (22.623 / 28.968) | 220.881 (201.576 / 226.242) | **18.786 (16.799 / 19.574)** | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **7.034 (6.268 / 7.217)** | skipped (rebuild with --features hptt) | 10.060 (9.591 / 10.730) | 26.053 (22.818 / 30.023) | 10.095 (9.465 / 11.552) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | **22.254 (21.166 / 23.406)** | skipped (rebuild with --features hptt) | 22.995 (21.297 / 23.820) | 24.126 (20.428 / 26.631) | 24.780 (22.481 / 25.235) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | **26.320 (24.612 / 27.925)** | skipped (rebuild with --features hptt) | 28.349 (27.469 / 29.925) | 259.636 (257.512 / 261.568) | 43.236 (40.973 / 45.239) | - |

## Threads: 4

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | **7.293 (7.226 / 7.926)** | skipped (rebuild with --features hptt) | 9.234 (9.156 / 10.647) | 14.134 (12.896 / 14.981) | 8.829 (8.530 / 9.194) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **8.745 (8.203 / 9.111)** | - | - | 11.742 (10.149 / 13.055) |
| `reverse_15d_3` | 15D 3^15 reverse | 21.574 (19.197 / 22.898) | skipped (rebuild with --features hptt) | **17.895 (16.046 / 21.249)** | 125.600 (117.494 / 126.592) | 18.516 (16.659 / 19.495) | - |
| `reverse_23d_2` | 23D 2^23 reverse | 24.035 (22.045 / 26.895) | skipped (rebuild with --features hptt) | 22.742 (17.519 / 28.847) | 105.601 (83.748 / 123.029) | **14.723 (12.394 / 15.756)** | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | 5820.561 (4633.886 / 7831.617) | skipped (rebuild with --features hptt) | 3744.960 (3194.553 / 4123.548) | 8678.012 (4185.359 / 9110.981) | **3179.905 (3004.672 / 3484.806)** | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | **9.364 (9.183 / 9.506)** | skipped (rebuild with --features hptt) | 11.222 (10.794 / 11.399) | 18.735 (17.195 / 19.372) | 11.012 (10.613 / 11.123) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | **11.790 (11.503 / 12.923)** | - | 13.582 (13.099 / 14.114) | 204.394 (201.279 / 208.554) | 12.772 (11.981 / 13.037) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **5.129 (4.346 / 5.861)** | skipped (rebuild with --features hptt) | 5.848 (5.453 / 6.490) | 19.685 (16.512 / 21.522) | 5.346 (5.032 / 5.598) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 15.243 (14.904 / 16.754) | skipped (rebuild with --features hptt) | 15.539 (14.572 / 16.923) | 17.365 (17.286 / 18.082) | **13.759 (11.003 / 14.658)** | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | **15.040 (14.663 / 15.789)** | skipped (rebuild with --features hptt) | 19.794 (18.139 / 22.549) | 396.860 (271.282 / 421.292) | 19.218 (17.812 / 20.242) | - |
