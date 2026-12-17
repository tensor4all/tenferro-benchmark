# CPU Permutation Benchmark Results

- Target profile: `amd-cpu`
- Suite: `cpu/permutation`
- Suite file: `benchmarks/cpu/permutation.yaml`
- Timestamp: `2026-12-17T19:28:14.693517+00:00`
- tenferro-rs commit: `6ce8cc43bf5d78624d900c767fea7bc15be56bca`

## CPU Information

- Model: `Intel(R) Xeon(R) 6973P-C`
- Vendor: `GenuineIntel`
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
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | **49.316 (49.306 / 49.426)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 51.839 (51.635 / 51.978) | 82.263 (74.570 / 83.940) | 53.697 (52.964 / 64.815) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | 56.508 (56.439 / 56.613) | - | - | **56.323 (56.160 / 59.197)** |
| `reverse_15d_3` | 15D 3^15 reverse | 88.939 (88.611 / 89.203) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **74.968 (74.019 / 75.422)** | 238.817 (235.171 / 244.116) | 110.159 (109.322 / 120.560) | - |
| `reverse_23d_2` | 23D 2^23 reverse | **26.713 (26.578 / 27.098)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 47.429 (46.593 / 48.068) | 179.806 (170.049 / 187.926) | 80.032 (77.812 / 89.149) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **910.863 (909.403 / 916.471)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 1029.216 (1023.931 / 1035.519) | 1531.241 (1516.746 / 1546.862) | 1090.835 (1085.669 / 1101.254) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | 48.435 (47.813 / 50.904) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **48.278 (48.174 / 48.564)** | 96.556 (92.804 / 100.570) | 70.625 (66.110 / 71.788) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 50.044 (49.067 / 51.022) | - | **49.590 (49.367 / 49.833)** | 209.958 (207.498 / 213.680) | 67.891 (67.079 / 68.941) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **7.362 (7.235 / 7.815)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 14.699 (14.471 / 15.106) | 41.919 (41.216 / 42.499) | 19.308 (18.743 / 19.875) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | **57.050 (56.819 / 57.152)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 57.435 (57.265 / 57.532) | 71.421 (69.853 / 71.871) | 73.867 (72.893 / 75.715) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 101.007 (99.560 / 103.021) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 166.798 (160.117 / 170.530) | 80.605 (77.971 / 86.321) | **72.532 (71.838 / 73.186)** | - |

## Threads: 4

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 20.020 (19.704 / 20.354) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **18.938 (18.789 / 19.220)** | 83.173 (81.704 / 98.520) | 20.789 (19.939 / 34.002) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **58.127 (57.716 / 59.657)** | - | - | 59.533 (59.282 / 59.988) |
| `reverse_15d_3` | 15D 3^15 reverse | 54.915 (53.319 / 56.550) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 52.708 (51.775 / 56.248) | 244.965 (242.787 / 254.901) | **47.045 (42.242 / 58.137)** | - |
| `reverse_23d_2` | 23D 2^23 reverse | **24.161 (23.663 / 24.424)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 38.423 (37.424 / 38.951) | 200.999 (192.634 / 207.309) | 28.264 (26.301 / 28.950) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **390.765 (387.935 / 422.407)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 429.631 (415.938 / 456.042) | 1533.325 (1522.502 / 1540.798) | 493.677 (463.670 / 508.074) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | 19.632 (19.598 / 19.727) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **19.370 (19.204 / 19.484)** | 92.301 (88.431 / 93.846) | 32.082 (28.898 / 33.294) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 20.862 (20.717 / 21.142) | - | **20.531 (20.352 / 20.903)** | 237.235 (232.223 / 238.505) | 34.910 (33.826 / 35.321) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **2.550 (2.510 / 2.591)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 6.318 (6.264 / 6.648) | 43.546 (42.606 / 44.237) | 10.022 (9.838 / 10.129) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 26.429 (26.163 / 26.885) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **26.416 (26.316 / 26.619)** | 72.475 (71.757 / 73.040) | 37.063 (35.815 / 38.831) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | **26.271 (25.959 / 26.604)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 27.906 (27.875 / 28.346) | 94.297 (92.663 / 98.956) | 38.419 (37.230 / 38.517) | - |
