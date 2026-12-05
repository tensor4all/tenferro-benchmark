# CPU Permutation Benchmark Results

- Target profile: `amd-cpu`
- Suite: `cpu/permutation`
- Suite file: `benchmarks/cpu/permutation.yaml`
- Timestamp: `2026-12-05T19:09:11.606778+00:00`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

## CPU Information

- Model: `AMD EPYC 9V45 96-Core Processor`
- Vendor: `AuthenticAMD`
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
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 47.556 (47.056 / 52.951) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **45.432 (45.036 / 46.355)** | 54.588 (52.392 / 74.351) | 57.468 (55.665 / 82.525) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | 46.738 (46.685 / 46.820) | - | - | **46.733 (46.612 / 46.882)** |
| `reverse_15d_3` | 15D 3^15 reverse | 78.743 (77.904 / 79.066) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **65.959 (64.858 / 67.386)** | 249.424 (245.192 / 270.106) | 109.826 (106.163 / 132.380) | - |
| `reverse_23d_2` | 23D 2^23 reverse | **16.246 (16.129 / 16.323)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 35.720 (35.591 / 35.821) | 221.370 (217.270 / 235.742) | 64.853 (62.769 / 75.619) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **833.114 (820.579 / 848.110)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 886.788 (868.579 / 947.150) | 1132.179 (1110.196 / 1141.601) | 1130.804 (1104.775 / 1147.026) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | 46.183 (45.247 / 47.393) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **45.609 (44.882 / 46.170)** | 78.172 (76.897 / 78.476) | 76.531 (75.928 / 76.954) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | **44.885 (44.618 / 45.439)** | - | 47.776 (47.689 / 48.406) | 185.208 (181.578 / 188.569) | 73.076 (72.015 / 74.438) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **5.465 (5.412 / 5.566)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 13.216 (13.150 / 13.291) | 33.866 (33.772 / 33.991) | 22.925 (22.368 / 23.327) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 50.396 (50.097 / 50.689) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **49.272 (49.154 / 49.489)** | 67.517 (65.747 / 67.794) | 67.666 (66.298 / 68.656) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | **58.973 (58.918 / 59.344)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 59.697 (59.323 / 60.466) | 119.244 (118.214 / 119.628) | 80.609 (79.480 / 81.165) | - |

## Threads: 4

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 15.605 (15.472 / 15.835) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **14.441 (14.199 / 14.651)** | 58.681 (56.023 / 71.085) | 18.118 (17.328 / 33.964) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | 50.352 (49.298 / 50.911) | - | - | **49.231 (48.847 / 49.991)** |
| `reverse_15d_3` | 15D 3^15 reverse | 39.538 (38.899 / 40.152) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **37.792 (37.385 / 38.060)** | 243.585 (238.609 / 260.770) | 52.987 (46.133 / 73.680) | - |
| `reverse_23d_2` | 23D 2^23 reverse | **16.002 (15.737 / 16.434)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 26.758 (26.618 / 26.989) | 212.149 (207.203 / 216.417) | 21.778 (21.614 / 22.308) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | 324.866 (301.877 / 358.121) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **317.223 (312.343 / 346.315)** | 1138.835 (1106.712 / 1151.810) | 482.467 (465.653 / 533.992) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | 16.787 (15.989 / 19.799) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **15.610 (15.270 / 16.019)** | 76.953 (74.476 / 77.735) | 35.746 (31.552 / 36.235) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | **20.835 (20.379 / 21.236)** | - | 22.656 (22.303 / 23.348) | 187.592 (185.205 / 194.706) | 38.664 (37.327 / 39.196) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **2.441 (2.415 / 2.496)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 5.602 (5.495 / 5.753) | 33.166 (32.452 / 33.756) | 10.293 (10.098 / 10.412) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 17.021 (16.688 / 17.486) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **16.996 (16.742 / 17.382)** | 67.996 (65.609 / 69.012) | 32.196 (31.591 / 32.884) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 20.584 (20.492 / 20.706) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **20.206 (20.024 / 20.423)** | 117.173 (116.001 / 118.056) | 42.266 (40.797 / 43.143) | - |
