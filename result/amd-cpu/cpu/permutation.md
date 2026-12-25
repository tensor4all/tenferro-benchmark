# CPU Permutation Benchmark Results

- Target profile: `amd-cpu`
- Suite: `cpu/permutation`
- Suite file: `benchmarks/cpu/permutation.yaml`
- Timestamp: `2026-12-25T19:26:39.391288+00:00`
- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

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
- Python platform: `Linux-7.0.0-1024-azure-x86_64-with-glibc2.39`
- L3 domains (shared CPUs): `0-3`
- Container: `devcontainer`

Thread counts are controlled via `RAYON_NUM_THREADS` / `OMP_NUM_THREADS` / `JULIA_NUM_THREADS`; no CPU-affinity pinning (`taskset` / `numactl`) was applied. The controlled thread environment is recorded per thread count in the run's `run_t<N>.yaml`.

`tenferro-rs` measures `TypedTensorView::transpose_view` followed by `BackendSession::to_contiguous_read`; one shared session is entered before timing, and input view descriptors and metadata-only `transpose_view` are built outside the timed region. Materialization accepts arbitrary source strides. Every backend allocates a fresh destination inside each timed call, so the table compares allocation-inclusive end-to-end materialization rather than destination-reuse copy kernels. `hptt` only participates in patterns with a contiguous source and destination. Correctness is verified against an internal, untimed odometer reference before any timing; a `FAILED` cell means that backend's output did not match the reference for that pattern.

## Threads: 1

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 60.408 (59.952 / 60.851) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **58.407 (57.943 / 59.029)** | 74.920 (72.643 / 100.052) | 68.965 (66.184 / 96.122) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **59.934 (59.641 / 61.631)** | - | - | 61.095 (60.532 / 61.764) |
| `reverse_15d_3` | 15D 3^15 reverse | 98.273 (96.933 / 101.596) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **83.644 (82.380 / 86.141)** | 280.963 (277.074 / 300.250) | 122.197 (120.381 / 146.712) | - |
| `reverse_23d_2` | 23D 2^23 reverse | **21.100 (20.764 / 21.378)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 46.687 (46.262 / 46.907) | 236.325 (231.789 / 237.998) | 70.900 (70.005 / 71.478) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **1083.827 (1077.100 / 1093.149)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 1107.851 (1061.380 / 1130.098) | 1373.988 (1355.150 / 1393.597) | 1360.161 (1246.688 / 1405.931) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | 60.382 (59.761 / 60.691) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **58.755 (58.309 / 59.524)** | 96.151 (93.814 / 96.918) | 88.506 (88.006 / 89.267) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 61.733 (61.083 / 62.320) | - | **55.552 (55.239 / 56.302)** | 240.135 (236.481 / 242.877) | 92.438 (91.238 / 92.719) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **7.085 (7.023 / 7.300)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 17.637 (17.524 / 17.863) | 46.144 (45.460 / 46.516) | 30.939 (30.541 / 31.233) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 62.944 (62.443 / 64.865) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **58.957 (57.404 / 62.338)** | 83.803 (80.832 / 84.480) | 85.482 (83.673 / 85.695) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | 76.231 (74.681 / 78.024) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **74.970 (74.521 / 75.654)** | 148.250 (145.614 / 149.208) | 105.349 (101.459 / 106.166) | - |

## Threads: 4

Median (p25 / p75) in ms. Missing backends are shown as `-`; the fastest backend per pattern is **bolded**.

| pattern | label | tenferro-rs (ms) | HPTT (ms) | strided-rs (ms) | Julia Base (ms) | Strided.jl (ms) | memcpy (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `cyclic_15d_3` | 15D 3^15 cyclic [1,2,...,0] | 20.096 (19.927 / 20.427) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **18.559 (18.302 / 18.843)** | 72.310 (67.894 / 95.305) | 22.534 (22.124 / 42.792) | - |
| `memcpy_24d_contiguous` | memcpy baseline (24D 2^24) | - | - | **56.678 (56.349 / 57.388)** | - | - | 62.299 (61.882 / 62.752) |
| `reverse_15d_3` | 15D 3^15 reverse | 51.929 (51.276 / 53.109) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **49.027 (48.522 / 49.798)** | 284.056 (280.135 / 300.138) | 54.840 (53.152 / 76.765) | - |
| `reverse_23d_2` | 23D 2^23 reverse | **19.057 (18.549 / 19.909)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 34.422 (34.002 / 35.069) | 240.857 (237.539 / 257.313) | 28.456 (27.312 / 29.994) | - |
| `rotation_6d_32_32_32_32_16_16` | 6D 32^4x16x16 rotation [5,0,4,1,3,2] | **380.917 (371.592 / 386.734)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 398.470 (392.290 / 450.898) | 1391.291 (1362.092 / 1410.533) | 666.236 (588.421 / 685.731) | - |
| `tn_light_415_24d_contiguous_same_perm` | 24D contiguous source, TN light 415 late-step permutation | **19.958 (19.904 / 20.073)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 20.036 (19.783 / 20.219) | 91.662 (87.188 / 92.198) | 44.407 (42.328 / 44.801) | - |
| `tn_light_415_24d_scattered_to_colmajor` | 24D scattered -> col-major | 28.341 (28.001 / 28.805) | - | **27.947 (27.614 / 28.380)** | 233.794 (230.653 / 235.033) | 43.636 (39.805 / 43.951) | - |
| `transpose_2d_2048` | 2D 2048^2 transpose [1,0] | **2.725 (2.686 / 2.748)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 6.718 (6.641 / 6.950) | 44.677 (44.348 / 44.966) | 13.430 (13.242 / 13.532) | - |
| `transpose_3d_256_102` | 3D 256^3 transpose [1,0,2] | 21.277 (21.122 / 21.430) | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | **20.987 (20.813 / 21.154)** | 86.383 (85.596 / 86.477) | 40.637 (39.388 / 40.903) | - |
| `transpose_3d_256_201` | 3D 256^3 transpose [2,0,1] | **25.080 (24.596 / 25.386)** | skipped (hptt crate exposes only one-shot transpose with per-call plan construction; no prepared-plan API for operation-only timing) | 25.194 (24.719 / 25.409) | 146.640 (146.044 / 147.492) | 55.391 (51.889 / 56.160) | - |
