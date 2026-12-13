# CPU Einsum Benchmark Results

- Target profile: `evo2-zen5-16c`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`
- Benchmark commit: `dbd9363376bb7a02fe707553adf3a41af665ea6a`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/evo2-zen5-16c/cpu/einsum/20261212_121319/report.md`.


- Suite: `cpu/einsum`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261212_121319/run.yaml`
- Timestamp: `2026-12-12T03:13:19.578171+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one suite run under `data/results/evo2-zen5-16c/cpu/einsum/20261212_121319`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

### CPU Information

- Model: `AMD RYZEN AI MAX+ 395 w/ Radeon 8060S`
- Vendor: `AuthenticAMD`
- Logical CPUs: `16`
- Sockets: `1`
- Cores per socket: `16`
- Threads per core: `1`
- NUMA nodes: `1`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-7.0.0-44-generic-x86_64-with-glibc2.39`
- L3 domains (shared CPUs): `0-7; 8-15`
- CPU boost: `disabled`
- Container: `none`

### Thread Environment

- OMP_NUM_THREADS: `1`
- OMP_THREAD_LIMIT: `1`
- OMP_DYNAMIC: `FALSE`
- RAYON_NUM_THREADS: `1`
- OPENBLAS_NUM_THREADS: `1`
- GOTO_NUM_THREADS: `1`
- MKL_NUM_THREADS: `1`
- VECLIB_MAXIMUM_THREADS: `1`
- VECLIB_NUM_THREADS: `1`
- NUMEXPR_NUM_THREADS: `1`
- BLIS_NUM_THREADS: `1`
- XLA_FLAGS: `--xla_cpu_multi_thread_eigen=false --xla_cpu_experimental_ynn_fusion_type= intra_op_parallelism_threads=1`

### Tenferro CPU BLAS Backend

- tenferro-rs features: `native`

### Python Backend Providers

- PyTorch: BLAS provider `mkl`, version `2.12.0+cpu`, BLAS_INFO `mkl`, LAPACK_INFO `mkl`
  - linked BLAS/LAPACK libs: `/home/shinaoka/work/tenferro-evo2-0.12/tenferro-benchmark/.venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `none_detected`

### Julia / OMEinsum.jl Backend

- Julia: version `1.13.4`, OMEinsum.jl `0.9.4`, BLAS provider `LBTConfig([ILP64] libopenblas64_.so)`, probe threads `1`

- `omeinsum-jl` (mode `omeinsum_path` in the log/report) always
  executes the instance's precomputed `opt_flops`/`opt_size` path via
  `OMEinsum.DynamicEinCode` pairwise contractions; OMEinsum's own
  contraction-order optimizer is never invoked, so the comparison
  against tenferro/PyTorch/JAX (which also use the precomputed path)
  stays fair.
- `JULIA_NUM_THREADS` also pins `LinearAlgebra.BLAS.set_num_threads`,
  matching the BLAS thread pinning used by the other CPU backends.
- Julia is column-major like tenferro-rs, so the einsum runner uses
  `format_string_colmajor` / `shapes_colmajor` directly with no
  PyTorch/JAX-style layout reconstruction.
- OMEinsum dispatches its pairwise contractions to Julia's own BLAS
  (libblastrampoline, OpenBLAS by default; the provider that ran is
  reported above). When that differs from the provider tenferro-rs and
  PyTorch link against, matmul-shaped rows partly compare BLAS
  implementations rather than einsum-runtime overhead; read them
  together with the recorded providers. `docs/einsum-suite.md` records
  the measured OMEinsum-over-its-own-BLAS overhead.


Logs:

- `data/results/evo2-zen5-16c/cpu/einsum/20261212_121319/jax_cpu_t1_20261212_121319.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261212_121319/julia_omeinsum_t1_20261212_121319.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261212_121319/pytorch_cpu_t1_20261212_121319.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261212_121319/tenferro_eager_t1_20261212_121319.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261212_121319/tenferro_trace_t1_20261212_121319.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 2.172 ± 0.007 | **1.557 ± 0.008** | 3.796 ± 0.008 | 3.555 ± 0.007 | 5.900 ± 1.352 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.322 ± 0.003 | **0.207 ± 0.001** | 0.561 ± 0.003 | 0.682 ± 0.017 | 0.438 ± 0.787 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.673 ± 0.003 | 0.651 ± 0.003 | **0.121 ± 0.001** | 0.346 ± 0.116 | 1.099 ± 1.384 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 1.783 ± 0.003 | 0.654 ± 0.002 | **0.121 ± 0.001** | 0.414 ± 0.106 | 3.265 ± 3.769 |
| bin_elementwise_mul_2048x2048 | **1.333 ± 0.022** | 1.334 ± 0.005 | 7.552 ± 0.032 | 9.770 ± 0.322 | 8.591 ± 1.941 |
| bin_elementwise_mul_512x512 | **0.076 ± 0.001** | 0.090 ± 0.001 | 0.104 ± 0.001 | 0.211 ± 0.120 | 0.086 ± 0.347 |
| bin_matmul_1024 | 36.464 ± 0.021 | **23.532 ± 0.017** | 74.927 ± 0.439 | 52.275 ± 0.035 | 60.057 ± 3.874 |
| bin_matmul_256 | 0.464 ± 0.002 | **0.381 ± 0.003** | 1.220 ± 0.003 | 0.972 ± 0.009 | 0.773 ± 0.011 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.008 ± 0.000 | **0.005 ± 0.000** | 0.019 ± 0.001 | 0.112 ± 0.013 | 0.010 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.022 ± 0.000** | 0.023 ± 0.001 | 0.091 ± 0.002 | 0.154 ± 0.027 | 0.034 ± 0.003 |
| bin_omeinsum_matmul_10x10 | 0.013 ± 0.000 | **0.007 ± 0.000** | 0.019 ± 0.001 | 0.067 ± 0.003 | 0.018 ± 0.001 |
| bin_outer_product_4096 | 31.842 ± 0.457 | 31.671 ± 0.050 | **25.276 ± 0.688** | 27.003 ± 0.316 | 670.217 ± 196.278 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 26.219 ± 0.151 | **25.084 ± 0.020** | 61.153 ± 1.065 | 55.544 ± 0.798 | 51.905 ± 4.693 |
| gm_queen5_5_3.wcsp | 4942.346 ± 59.298 | 4188.205 ± 36.743 | 4950.835 ± 80.080 | **3444.636 ± 39.296** | 5718.743 ± 34.203 |
| lm_batch_likelihood_brackets_4_4d | 16.466 ± 0.039 | 23.063 ± 0.193 | 23.681 ± 0.062 | **12.110 ± 0.212** | 27.304 ± 22.009 |
| lm_batch_likelihood_sentence_3_12d | **34.876 ± 0.097** | 52.017 ± 14.434 | 58.140 ± 0.048 | 65.338 ± 0.147 | 50.474 ± 1.077 |
| lm_batch_likelihood_sentence_4_4d | 20.094 ± 0.050 | 25.061 ± 0.395 | 27.158 ± 0.045 | **13.463 ± 0.024** | 18.813 ± 0.775 |
| nary_matmul_chain_64 | 0.024 ± 0.000 | **0.019 ± 0.000** | 0.053 ± 0.001 | 0.092 ± 0.028 | 0.046 ± 0.023 |
| str_matrix_chain_multiplication_100 | **5.811 ± 0.017** | 5.979 ± 0.023 | 13.375 ± 0.026 | 11.821 ± 0.098 | 12.314 ± 0.389 |
| str_mps_varying_inner_product_200 | **8.941 ± 0.066** | 10.478 ± 0.030 | 19.322 ± 0.048 | 18.710 ± 0.079 | 19.146 ± 3.147 |
| str_nw_mera_closed_120 | **749.700 ± 2.642** | 762.509 ± 4.454 | 1544.711 ± 1.706 | 1701.526 ± 3.444 | 1148.906 ± 4.491 |
| str_nw_mera_open_26 | **567.766 ± 0.820** | 756.656 ± 1.060 | 989.631 ± 1.694 | 1364.548 ± 2.475 | 1086.547 ± 36.274 |
| tensornetwork_permutation_focus_step409_316 | **183.889 ± 1.631** | 286.723 ± 2.417 | 725.413 ± 2.351 | 3254.397 ± 65.429 | 390.765 ± 68.289 |
| tensornetwork_permutation_light_415 | **181.660 ± 1.096** | 210.181 ± 1.324 | 694.317 ± 2.059 | 3242.431 ± 85.636 | 399.411 ± 13.099 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 2.172 ± 0.007 | **1.557 ± 0.008** | 3.796 ± 0.008 | 3.555 ± 0.007 | 5.900 ± 1.352 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.322 ± 0.003 | **0.207 ± 0.001** | 0.561 ± 0.003 | 0.682 ± 0.017 | 0.438 ± 0.787 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.673 ± 0.003 | 0.651 ± 0.003 | **0.121 ± 0.001** | 0.346 ± 0.116 | 1.099 ± 1.384 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 1.783 ± 0.003 | 0.654 ± 0.002 | **0.121 ± 0.001** | 0.414 ± 0.106 | 3.265 ± 3.769 |
| bin_elementwise_mul_2048x2048 | **1.333 ± 0.022** | 1.334 ± 0.005 | 7.552 ± 0.032 | 9.770 ± 0.322 | 8.591 ± 1.941 |
| bin_elementwise_mul_512x512 | **0.076 ± 0.001** | 0.090 ± 0.001 | 0.104 ± 0.001 | 0.211 ± 0.120 | 0.086 ± 0.347 |
| bin_matmul_1024 | 36.464 ± 0.021 | **23.532 ± 0.017** | 74.927 ± 0.439 | 52.275 ± 0.035 | 60.057 ± 3.874 |
| bin_matmul_256 | 0.464 ± 0.002 | **0.381 ± 0.003** | 1.220 ± 0.003 | 0.972 ± 0.009 | 0.773 ± 0.011 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.008 ± 0.000 | **0.005 ± 0.000** | 0.019 ± 0.001 | 0.112 ± 0.013 | 0.010 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.022 ± 0.000** | 0.023 ± 0.001 | 0.091 ± 0.002 | 0.154 ± 0.027 | 0.034 ± 0.003 |
| bin_omeinsum_matmul_10x10 | 0.013 ± 0.000 | **0.007 ± 0.000** | 0.019 ± 0.001 | 0.067 ± 0.003 | 0.018 ± 0.001 |
| bin_outer_product_4096 | 31.842 ± 0.457 | 31.671 ± 0.050 | **25.276 ± 0.688** | 27.003 ± 0.316 | 670.217 ± 196.278 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 26.219 ± 0.151 | **25.084 ± 0.020** | 61.153 ± 1.065 | 55.544 ± 0.798 | 51.905 ± 4.693 |
| gm_queen5_5_3.wcsp | **1407.071 ± 7.594** | 1550.658 ± 8.285 | 2060.146 ± 7.480 | 1468.603 ± 13.590 | 2185.886 ± 6.638 |
| lm_batch_likelihood_brackets_4_4d | 18.014 ± 0.043 | 21.811 ± 0.148 | 26.266 ± 0.071 | **12.586 ± 0.022** | 21.799 ± 10.546 |
| lm_batch_likelihood_sentence_3_12d | **38.393 ± 0.358** | 66.837 ± 0.227 | 58.368 ± 0.162 | 84.683 ± 0.176 | 67.834 ± 50.208 |
| lm_batch_likelihood_sentence_4_4d | 16.843 ± 0.018 | 24.329 ± 0.177 | 28.017 ± 0.040 | **12.768 ± 0.086** | 21.203 ± 10.464 |
| nary_matmul_chain_64 | 0.024 ± 0.000 | **0.019 ± 0.000** | 0.053 ± 0.001 | 0.092 ± 0.028 | 0.046 ± 0.023 |
| str_matrix_chain_multiplication_100 | **5.622 ± 0.024** | 6.235 ± 0.049 | 13.324 ± 0.029 | 11.624 ± 0.054 | 12.404 ± 0.646 |
| str_mps_varying_inner_product_200 | **9.933 ± 0.078** | 12.356 ± 0.057 | 17.530 ± 0.255 | 17.569 ± 0.057 | 17.185 ± 1.358 |
| str_nw_mera_closed_120 | 697.559 ± 0.969 | **674.732 ± 6.968** | 1314.273 ± 1.188 | 1445.715 ± 1.201 | 1002.385 ± 16.395 |
| str_nw_mera_open_26 | **575.535 ± 1.377** | 758.722 ± 1.563 | 1006.379 ± 3.181 | 1402.841 ± 3.291 | 1061.336 ± 46.913 |
| tensornetwork_permutation_focus_step409_316 | **183.889 ± 1.631** | 286.723 ± 2.417 | 725.413 ± 2.351 | 3254.397 ± 65.429 | 390.765 ± 68.289 |
| tensornetwork_permutation_light_415 | **181.660 ± 1.096** | 210.181 ± 1.324 | 694.317 ± 2.059 | 3242.431 ± 85.636 | 399.411 ± 13.099 |

## Threads: 4

Source report: `data/results/evo2-zen5-16c/cpu/einsum/20261212_130501/report.md`.


- Suite: `cpu/einsum`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261212_130501/run.yaml`
- Timestamp: `2026-12-12T04:05:01.781102+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one suite run under `data/results/evo2-zen5-16c/cpu/einsum/20261212_130501`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

### CPU Information

- Model: `AMD RYZEN AI MAX+ 395 w/ Radeon 8060S`
- Vendor: `AuthenticAMD`
- Logical CPUs: `16`
- Sockets: `1`
- Cores per socket: `16`
- Threads per core: `1`
- NUMA nodes: `1`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-7.0.0-44-generic-x86_64-with-glibc2.39`
- L3 domains (shared CPUs): `0-7; 8-15`
- CPU boost: `disabled`
- Container: `none`

### Thread Environment

- OMP_NUM_THREADS: `4`
- OMP_THREAD_LIMIT: `4`
- OMP_DYNAMIC: `FALSE`
- RAYON_NUM_THREADS: `4`
- OPENBLAS_NUM_THREADS: `4`
- GOTO_NUM_THREADS: `4`
- MKL_NUM_THREADS: `4`
- VECLIB_MAXIMUM_THREADS: `4`
- VECLIB_NUM_THREADS: `4`
- NUMEXPR_NUM_THREADS: `4`
- BLIS_NUM_THREADS: `4`
- XLA_FLAGS: `--xla_cpu_multi_thread_eigen=true --xla_cpu_experimental_ynn_fusion_type= intra_op_parallelism_threads=4`

### Tenferro CPU BLAS Backend

- tenferro-rs features: `native`

### Python Backend Providers

- PyTorch: BLAS provider `mkl`, version `2.12.0+cpu`, BLAS_INFO `mkl`, LAPACK_INFO `mkl`
  - linked BLAS/LAPACK libs: `/home/shinaoka/work/tenferro-evo2-0.12/tenferro-benchmark/.venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `none_detected`

### Julia / OMEinsum.jl Backend

- Julia: version `1.13.4`, OMEinsum.jl `0.9.4`, BLAS provider `LBTConfig([ILP64] libopenblas64_.so)`, probe threads `4`

- `omeinsum-jl` (mode `omeinsum_path` in the log/report) always
  executes the instance's precomputed `opt_flops`/`opt_size` path via
  `OMEinsum.DynamicEinCode` pairwise contractions; OMEinsum's own
  contraction-order optimizer is never invoked, so the comparison
  against tenferro/PyTorch/JAX (which also use the precomputed path)
  stays fair.
- `JULIA_NUM_THREADS` also pins `LinearAlgebra.BLAS.set_num_threads`,
  matching the BLAS thread pinning used by the other CPU backends.
- Julia is column-major like tenferro-rs, so the einsum runner uses
  `format_string_colmajor` / `shapes_colmajor` directly with no
  PyTorch/JAX-style layout reconstruction.
- OMEinsum dispatches its pairwise contractions to Julia's own BLAS
  (libblastrampoline, OpenBLAS by default; the provider that ran is
  reported above). When that differs from the provider tenferro-rs and
  PyTorch link against, matmul-shaped rows partly compare BLAS
  implementations rather than einsum-runtime overhead; read them
  together with the recorded providers. `docs/einsum-suite.md` records
  the measured OMEinsum-over-its-own-BLAS overhead.


Logs:

- `data/results/evo2-zen5-16c/cpu/einsum/20261212_130501/jax_cpu_t4_20261212_130501.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261212_130501/julia_omeinsum_t4_20261212_130501.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261212_130501/pytorch_cpu_t4_20261212_130501.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261212_130501/tenferro_eager_t4_20261212_130501.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261212_130501/tenferro_trace_t4_20261212_130501.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 0.759 ± 0.006 | **0.616 ± 0.005** | 0.987 ± 0.007 | 1.415 ± 0.126 | 4.447 ± 1.733 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.229 ± 0.002 | 0.177 ± 0.003 | **0.158 ± 0.004** | 0.683 ± 0.012 | 0.655 ± 0.806 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.170 ± 0.002 | 0.170 ± 0.002 | **0.048 ± 0.001** | 0.251 ± 0.119 | 1.653 ± 0.433 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.137 ± 0.001 | 0.170 ± 0.001 | **0.048 ± 0.002** | 0.213 ± 0.112 | 3.739 ± 2.701 |
| bin_elementwise_mul_2048x2048 | 0.376 ± 0.009 | **0.373 ± 0.008** | 2.793 ± 0.316 | 3.906 ± 0.335 | 8.700 ± 0.260 |
| bin_elementwise_mul_512x512 | 0.032 ± 0.001 | **0.031 ± 0.002** | 0.036 ± 0.002 | 0.251 ± 0.087 | 0.086 ± 0.348 |
| bin_matmul_1024 | 8.441 ± 0.024 | **6.125 ± 0.010** | 41.742 ± 0.721 | 13.653 ± 0.056 | 39.105 ± 2.963 |
| bin_matmul_256 | 0.161 ± 0.002 | **0.118 ± 0.001** | 0.666 ± 0.004 | 0.356 ± 0.037 | 0.440 ± 0.319 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.008 ± 0.000 | **0.005 ± 0.000** | 0.020 ± 0.001 | 0.111 ± 0.006 | 0.010 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.021 ± 0.001** | 0.023 ± 0.000 | 0.095 ± 0.002 | 0.156 ± 0.037 | 0.034 ± 0.002 |
| bin_omeinsum_matmul_10x10 | 0.017 ± 0.000 | **0.010 ± 0.000** | 0.019 ± 0.001 | 0.067 ± 0.013 | 0.018 ± 0.001 |
| bin_outer_product_4096 | 8.671 ± 0.213 | 8.478 ± 0.585 | **8.092 ± 0.249** | 8.126 ± 0.275 | 374.183 ± 86.501 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 6.906 ± 0.022 | **6.610 ± 0.014** | 20.043 ± 0.224 | 15.067 ± 0.139 | 30.222 ± 1.584 |
| gm_queen5_5_3.wcsp | 1772.399 ± 17.303 | 1943.117 ± 10.275 | 1632.941 ± 11.244 | **1370.007 ± 13.520** | 5321.304 ± 39.364 |
| lm_batch_likelihood_brackets_4_4d | **6.522 ± 0.083** | 8.936 ± 0.108 | 6.892 ± 0.028 | 11.852 ± 0.248 | 16.290 ± 6.319 |
| lm_batch_likelihood_sentence_3_12d | **9.959 ± 0.067** | 16.499 ± 7.443 | 30.607 ± 0.891 | 25.563 ± 7.791 | 32.240 ± 3.984 |
| lm_batch_likelihood_sentence_4_4d | **7.266 ± 0.042** | 9.231 ± 0.145 | 7.409 ± 0.021 | 11.973 ± 0.533 | 16.363 ± 3.327 |
| nary_matmul_chain_64 | 0.025 ± 0.001 | **0.023 ± 0.001** | 0.040 ± 0.001 | 0.092 ± 0.027 | 0.065 ± 0.012 |
| str_matrix_chain_multiplication_100 | **2.695 ± 0.015** | 3.351 ± 0.034 | 4.903 ± 0.091 | 4.971 ± 0.047 | 7.987 ± 0.686 |
| str_mps_varying_inner_product_200 | **6.069 ± 0.069** | 7.543 ± 0.074 | 12.359 ± 0.100 | 15.078 ± 0.170 | 19.574 ± 1.680 |
| str_nw_mera_closed_120 | **251.709 ± 1.318** | 261.718 ± 0.620 | 488.430 ± 1.482 | 440.342 ± 6.563 | 534.056 ± 9.804 |
| str_nw_mera_open_26 | **230.581 ± 0.945** | 264.313 ± 1.063 | 308.399 ± 0.455 | 346.084 ± 5.111 | 672.995 ± 5.916 |
| tensornetwork_permutation_focus_step409_316 | **89.781 ± 1.031** | 112.315 ± 4.716 | 219.580 ± 0.494 | 739.220 ± 50.094 | 281.310 ± 19.597 |
| tensornetwork_permutation_light_415 | 90.215 ± 1.337 | **72.233 ± 0.726** | 212.715 ± 0.744 | 690.390 ± 64.822 | 277.800 ± 7.823 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 0.759 ± 0.006 | **0.616 ± 0.005** | 0.987 ± 0.007 | 1.415 ± 0.126 | 4.447 ± 1.733 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.229 ± 0.002 | 0.177 ± 0.003 | **0.158 ± 0.004** | 0.683 ± 0.012 | 0.655 ± 0.806 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.170 ± 0.002 | 0.170 ± 0.002 | **0.048 ± 0.001** | 0.251 ± 0.119 | 1.653 ± 0.433 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.137 ± 0.001 | 0.170 ± 0.001 | **0.048 ± 0.002** | 0.213 ± 0.112 | 3.739 ± 2.701 |
| bin_elementwise_mul_2048x2048 | 0.376 ± 0.009 | **0.373 ± 0.008** | 2.793 ± 0.316 | 3.906 ± 0.335 | 8.700 ± 0.260 |
| bin_elementwise_mul_512x512 | 0.032 ± 0.001 | **0.031 ± 0.002** | 0.036 ± 0.002 | 0.251 ± 0.087 | 0.086 ± 0.348 |
| bin_matmul_1024 | 8.441 ± 0.024 | **6.125 ± 0.010** | 41.742 ± 0.721 | 13.653 ± 0.056 | 39.105 ± 2.963 |
| bin_matmul_256 | 0.161 ± 0.002 | **0.118 ± 0.001** | 0.666 ± 0.004 | 0.356 ± 0.037 | 0.440 ± 0.319 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.008 ± 0.000 | **0.005 ± 0.000** | 0.020 ± 0.001 | 0.111 ± 0.006 | 0.010 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.021 ± 0.001** | 0.023 ± 0.000 | 0.095 ± 0.002 | 0.156 ± 0.037 | 0.034 ± 0.002 |
| bin_omeinsum_matmul_10x10 | 0.017 ± 0.000 | **0.010 ± 0.000** | 0.019 ± 0.001 | 0.067 ± 0.013 | 0.018 ± 0.001 |
| bin_outer_product_4096 | 8.671 ± 0.213 | 8.478 ± 0.585 | **8.092 ± 0.249** | 8.126 ± 0.275 | 374.183 ± 86.501 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 6.906 ± 0.022 | **6.610 ± 0.014** | 20.043 ± 0.224 | 15.067 ± 0.139 | 30.222 ± 1.584 |
| gm_queen5_5_3.wcsp | **444.266 ± 2.648** | 498.775 ± 2.472 | 725.411 ± 4.459 | 606.817 ± 7.632 | 1922.516 ± 21.768 |
| lm_batch_likelihood_brackets_4_4d | **6.907 ± 0.033** | 8.453 ± 0.084 | 7.462 ± 0.017 | 11.964 ± 0.708 | 19.202 ± 21.960 |
| lm_batch_likelihood_sentence_3_12d | **11.766 ± 0.046** | 24.084 ± 0.576 | 16.857 ± 0.110 | 27.600 ± 2.025 | 40.330 ± 22.130 |
| lm_batch_likelihood_sentence_4_4d | **6.581 ± 0.045** | 9.399 ± 0.111 | 7.961 ± 0.044 | 12.558 ± 0.508 | 18.221 ± 17.505 |
| nary_matmul_chain_64 | 0.025 ± 0.001 | **0.023 ± 0.001** | 0.040 ± 0.001 | 0.092 ± 0.027 | 0.065 ± 0.012 |
| str_matrix_chain_multiplication_100 | **3.256 ± 0.025** | 3.563 ± 0.054 | 4.961 ± 0.017 | 5.001 ± 0.074 | 8.007 ± 1.279 |
| str_mps_varying_inner_product_200 | **7.195 ± 0.043** | 8.414 ± 0.056 | 12.320 ± 0.050 | 14.103 ± 0.194 | 17.696 ± 3.731 |
| str_nw_mera_closed_120 | 253.057 ± 0.572 | **224.880 ± 1.770** | 409.899 ± 0.655 | 371.516 ± 8.282 | 449.290 ± 9.391 |
| str_nw_mera_open_26 | **234.739 ± 2.552** | 264.816 ± 2.501 | 312.537 ± 1.283 | 357.249 ± 5.082 | 617.519 ± 23.804 |
| tensornetwork_permutation_focus_step409_316 | **89.781 ± 1.031** | 112.315 ± 4.716 | 219.580 ± 0.494 | 739.220 ± 50.094 | 281.310 ± 19.597 |
| tensornetwork_permutation_light_415 | 90.215 ± 1.337 | **72.233 ± 0.726** | 212.715 ± 0.744 | 690.390 ± 64.822 | 277.800 ± 7.823 |

## Threads: 8

Source report: `data/results/evo2-zen5-16c/cpu/einsum/20261212_133536/report.md`.


- Suite: `cpu/einsum`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261212_133536/run.yaml`
- Timestamp: `2026-12-12T04:35:36.239209+00:00`

Latest run: `./scripts/run_all.sh 8`.

This file is generated from one suite run under `data/results/evo2-zen5-16c/cpu/einsum/20261212_133536`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

### CPU Information

- Model: `AMD RYZEN AI MAX+ 395 w/ Radeon 8060S`
- Vendor: `AuthenticAMD`
- Logical CPUs: `16`
- Sockets: `1`
- Cores per socket: `16`
- Threads per core: `1`
- NUMA nodes: `1`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-7.0.0-44-generic-x86_64-with-glibc2.39`
- L3 domains (shared CPUs): `0-7; 8-15`
- CPU boost: `disabled`
- Container: `none`

### Thread Environment

- OMP_NUM_THREADS: `8`
- OMP_THREAD_LIMIT: `8`
- OMP_DYNAMIC: `FALSE`
- RAYON_NUM_THREADS: `8`
- OPENBLAS_NUM_THREADS: `8`
- GOTO_NUM_THREADS: `8`
- MKL_NUM_THREADS: `8`
- VECLIB_MAXIMUM_THREADS: `8`
- VECLIB_NUM_THREADS: `8`
- NUMEXPR_NUM_THREADS: `8`
- BLIS_NUM_THREADS: `8`
- XLA_FLAGS: `--xla_cpu_multi_thread_eigen=true --xla_cpu_experimental_ynn_fusion_type= intra_op_parallelism_threads=8`

### Tenferro CPU BLAS Backend

- tenferro-rs features: `native`

### Python Backend Providers

- PyTorch: BLAS provider `mkl`, version `2.12.0+cpu`, BLAS_INFO `mkl`, LAPACK_INFO `mkl`
  - linked BLAS/LAPACK libs: `/home/shinaoka/work/tenferro-evo2-0.12/tenferro-benchmark/.venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `none_detected`

### Julia / OMEinsum.jl Backend

- Julia: version `1.13.4`, OMEinsum.jl `0.9.4`, BLAS provider `LBTConfig([ILP64] libopenblas64_.so)`, probe threads `8`

- `omeinsum-jl` (mode `omeinsum_path` in the log/report) always
  executes the instance's precomputed `opt_flops`/`opt_size` path via
  `OMEinsum.DynamicEinCode` pairwise contractions; OMEinsum's own
  contraction-order optimizer is never invoked, so the comparison
  against tenferro/PyTorch/JAX (which also use the precomputed path)
  stays fair.
- `JULIA_NUM_THREADS` also pins `LinearAlgebra.BLAS.set_num_threads`,
  matching the BLAS thread pinning used by the other CPU backends.
- Julia is column-major like tenferro-rs, so the einsum runner uses
  `format_string_colmajor` / `shapes_colmajor` directly with no
  PyTorch/JAX-style layout reconstruction.
- OMEinsum dispatches its pairwise contractions to Julia's own BLAS
  (libblastrampoline, OpenBLAS by default; the provider that ran is
  reported above). When that differs from the provider tenferro-rs and
  PyTorch link against, matmul-shaped rows partly compare BLAS
  implementations rather than einsum-runtime overhead; read them
  together with the recorded providers. `docs/einsum-suite.md` records
  the measured OMEinsum-over-its-own-BLAS overhead.


Logs:

- `data/results/evo2-zen5-16c/cpu/einsum/20261212_133536/jax_cpu_t8_20261212_133536.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261212_133536/julia_omeinsum_t8_20261212_133536.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261212_133536/pytorch_cpu_t8_20261212_133536.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261212_133536/tenferro_eager_t8_20261212_133536.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261212_133536/tenferro_trace_t8_20261212_133536.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=8, OMP_NUM_THREADS=8, RAYON_NUM_THREADS=8.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 0.607 ± 0.012 | **0.500 ± 0.007** | 0.510 ± 0.005 | 1.596 ± 0.099 | 3.830 ± 1.271 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.218 ± 0.001 | 0.158 ± 0.001 | **0.092 ± 0.001** | 0.689 ± 0.009 | 0.404 ± 0.625 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.112 ± 0.001 | 0.092 ± 0.002 | **0.035 ± 0.002** | 0.310 ± 0.081 | 1.540 ± 0.757 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.077 ± 0.001 | 0.089 ± 0.003 | **0.035 ± 0.001** | 0.299 ± 0.131 | 4.122 ± 2.453 |
| bin_elementwise_mul_2048x2048 | 0.194 ± 0.009 | **0.179 ± 0.002** | 1.626 ± 0.155 | 3.422 ± 0.298 | 9.333 ± 3.076 |
| bin_elementwise_mul_512x512 | 0.019 ± 0.002 | **0.018 ± 0.000** | 0.023 ± 0.001 | 0.185 ± 0.085 | 0.083 ± 0.354 |
| bin_matmul_1024 | 4.269 ± 0.038 | **3.145 ± 0.009** | 20.980 ± 0.182 | 7.587 ± 0.496 | 33.361 ± 4.569 |
| bin_matmul_256 | 0.108 ± 0.003 | **0.074 ± 0.002** | 0.318 ± 0.003 | 0.302 ± 0.105 | 0.395 ± 0.288 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.008 ± 0.000 | **0.006 ± 0.000** | 0.020 ± 0.001 | 0.114 ± 0.008 | 0.011 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.021 ± 0.001** | 0.023 ± 0.001 | 0.093 ± 0.001 | 0.154 ± 0.031 | 0.034 ± 0.002 |
| bin_omeinsum_matmul_10x10 | 0.017 ± 0.000 | **0.011 ± 0.000** | 0.022 ± 0.001 | 0.068 ± 0.006 | 0.019 ± 0.001 |
| bin_outer_product_4096 | **4.388 ± 0.385** | 4.850 ± 1.136 | 5.491 ± 0.296 | 8.110 ± 0.248 | 239.304 ± 35.004 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 3.800 ± 0.041 | **3.640 ± 0.015** | 12.016 ± 0.145 | 9.340 ± 0.647 | 25.919 ± 6.457 |
| gm_queen5_5_3.wcsp | 1215.524 ± 6.132 | 1225.857 ± 10.238 | **1063.318 ± 2.608** | 1333.799 ± 11.625 | 5270.258 ± 48.815 |
| lm_batch_likelihood_brackets_4_4d | **4.516 ± 0.029** | 6.739 ± 0.048 | 4.766 ± 0.019 | 11.847 ± 0.373 | 15.309 ± 4.723 |
| lm_batch_likelihood_sentence_3_12d | **5.715 ± 0.015** | 17.011 ± 0.204 | 22.255 ± 0.301 | 18.887 ± 4.487 | 29.266 ± 3.582 |
| lm_batch_likelihood_sentence_4_4d | **5.013 ± 0.013** | 6.943 ± 0.042 | 5.251 ± 0.035 | 11.895 ± 0.240 | 18.490 ± 4.684 |
| nary_matmul_chain_64 | 0.024 ± 0.001 | **0.022 ± 0.001** | 0.032 ± 0.000 | 0.093 ± 0.013 | 0.041 ± 0.008 |
| str_matrix_chain_multiplication_100 | **2.392 ± 0.015** | 2.997 ± 0.021 | 3.530 ± 0.136 | 5.286 ± 0.254 | 8.034 ± 0.400 |
| str_mps_varying_inner_product_200 | **5.230 ± 0.082** | 7.334 ± 0.057 | 10.178 ± 0.050 | 15.204 ± 0.300 | 19.294 ± 2.881 |
| str_nw_mera_closed_120 | **157.160 ± 0.459** | 194.396 ± 5.027 | 310.304 ± 0.871 | 290.731 ± 15.631 | 432.153 ± 11.517 |
| str_nw_mera_open_26 | **179.570 ± 2.460** | 199.979 ± 0.645 | 194.729 ± 1.116 | 244.289 ± 6.056 | 599.048 ± 19.922 |
| tensornetwork_permutation_focus_step409_316 | **58.244 ± 0.584** | 128.161 ± 7.371 | 126.463 ± 0.766 | 591.376 ± 99.253 | 277.000 ± 54.836 |
| tensornetwork_permutation_light_415 | **60.171 ± 0.630** | 90.825 ± 0.962 | 124.261 ± 0.495 | 540.416 ± 91.872 | 275.573 ± 4.391 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=8, OMP_NUM_THREADS=8, RAYON_NUM_THREADS=8.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 0.607 ± 0.012 | **0.500 ± 0.007** | 0.510 ± 0.005 | 1.596 ± 0.099 | 3.830 ± 1.271 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.218 ± 0.001 | 0.158 ± 0.001 | **0.092 ± 0.001** | 0.689 ± 0.009 | 0.404 ± 0.625 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.112 ± 0.001 | 0.092 ± 0.002 | **0.035 ± 0.002** | 0.310 ± 0.081 | 1.540 ± 0.757 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.077 ± 0.001 | 0.089 ± 0.003 | **0.035 ± 0.001** | 0.299 ± 0.131 | 4.122 ± 2.453 |
| bin_elementwise_mul_2048x2048 | 0.194 ± 0.009 | **0.179 ± 0.002** | 1.626 ± 0.155 | 3.422 ± 0.298 | 9.333 ± 3.076 |
| bin_elementwise_mul_512x512 | 0.019 ± 0.002 | **0.018 ± 0.000** | 0.023 ± 0.001 | 0.185 ± 0.085 | 0.083 ± 0.354 |
| bin_matmul_1024 | 4.269 ± 0.038 | **3.145 ± 0.009** | 20.980 ± 0.182 | 7.587 ± 0.496 | 33.361 ± 4.569 |
| bin_matmul_256 | 0.108 ± 0.003 | **0.074 ± 0.002** | 0.318 ± 0.003 | 0.302 ± 0.105 | 0.395 ± 0.288 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.008 ± 0.000 | **0.006 ± 0.000** | 0.020 ± 0.001 | 0.114 ± 0.008 | 0.011 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.021 ± 0.001** | 0.023 ± 0.001 | 0.093 ± 0.001 | 0.154 ± 0.031 | 0.034 ± 0.002 |
| bin_omeinsum_matmul_10x10 | 0.017 ± 0.000 | **0.011 ± 0.000** | 0.022 ± 0.001 | 0.068 ± 0.006 | 0.019 ± 0.001 |
| bin_outer_product_4096 | **4.388 ± 0.385** | 4.850 ± 1.136 | 5.491 ± 0.296 | 8.110 ± 0.248 | 239.304 ± 35.004 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 3.800 ± 0.041 | **3.640 ± 0.015** | 12.016 ± 0.145 | 9.340 ± 0.647 | 25.919 ± 6.457 |
| gm_queen5_5_3.wcsp | **308.444 ± 2.282** | 313.712 ± 3.041 | 471.480 ± 2.268 | 521.799 ± 9.969 | 1888.175 ± 37.702 |
| lm_batch_likelihood_brackets_4_4d | **4.868 ± 0.022** | 6.505 ± 0.059 | 5.026 ± 0.030 | 14.989 ± 0.521 | 21.479 ± 17.745 |
| lm_batch_likelihood_sentence_3_12d | **6.730 ± 0.075** | 17.311 ± 0.245 | 10.364 ± 0.079 | 20.345 ± 0.780 | 43.375 ± 21.035 |
| lm_batch_likelihood_sentence_4_4d | **4.781 ± 0.039** | 6.997 ± 0.062 | 5.132 ± 0.017 | 11.784 ± 0.347 | 18.050 ± 4.073 |
| nary_matmul_chain_64 | 0.024 ± 0.001 | **0.022 ± 0.001** | 0.032 ± 0.000 | 0.093 ± 0.013 | 0.041 ± 0.008 |
| str_matrix_chain_multiplication_100 | **2.840 ± 0.054** | 3.330 ± 0.025 | 3.595 ± 0.159 | 5.293 ± 0.527 | 7.321 ± 0.806 |
| str_mps_varying_inner_product_200 | **7.256 ± 0.056** | 8.199 ± 0.110 | 10.256 ± 0.038 | 17.715 ± 0.955 | 18.248 ± 2.216 |
| str_nw_mera_closed_120 | 216.948 ± 1.404 | **184.089 ± 7.119** | 242.374 ± 0.842 | 227.263 ± 13.909 | 355.025 ± 18.311 |
| str_nw_mera_open_26 | **183.524 ± 2.208** | 206.835 ± 0.942 | 196.045 ± 0.877 | 249.974 ± 6.117 | 566.421 ± 23.147 |
| tensornetwork_permutation_focus_step409_316 | **58.244 ± 0.584** | 128.161 ± 7.371 | 126.463 ± 0.766 | 591.376 ± 99.253 | 277.000 ± 54.836 |
| tensornetwork_permutation_light_415 | **60.171 ± 0.630** | 90.825 ± 0.962 | 124.261 ± 0.495 | 540.416 ± 91.872 | 275.573 ± 4.391 |
