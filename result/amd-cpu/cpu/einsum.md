# CPU Einsum Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`
- Benchmark commit: `bc8500c70360df9e8882f936eb3dd474c4ad315f`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261210_175321/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261210_175321/run.yaml`
- Timestamp: `2026-12-10T17:53:21.664502+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261210_175321`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

### CPU Information

- Model: `AMD EPYC 7763 64-Core Processor`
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
  - linked BLAS/LAPACK libs: `/workspaces/tenferro-benchmark/.venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `none_detected`

### Julia / OMEinsum.jl Backend

- Julia: version `1.13.5`, OMEinsum.jl `0.9.4`, BLAS provider `LBTConfig([ILP64] libopenblas64_.so)`, probe threads `1`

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

- `data/results/amd-cpu/cpu/einsum/20261210_175321/jax_cpu_t1_20261210_175321.log`
- `data/results/amd-cpu/cpu/einsum/20261210_175321/julia_omeinsum_t1_20261210_175321.log`
- `data/results/amd-cpu/cpu/einsum/20261210_175321/pytorch_cpu_t1_20261210_175321.log`
- `data/results/amd-cpu/cpu/einsum/20261210_175321/tenferro_eager_t1_20261210_175321.log`
- `data/results/amd-cpu/cpu/einsum/20261210_175321/tenferro_trace_t1_20261210_175321.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 4.027 ± 0.053 | **2.912 ± 0.024** | 4.144 ± 0.202 | 4.678 ± 0.119 | 9.362 ± 3.514 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.564 ± 0.012 | **0.406 ± 0.011** | 0.658 ± 0.026 | 0.848 ± 0.029 | 1.482 ± 1.185 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.735 ± 0.012 | 0.739 ± 0.004 | **0.253 ± 0.022** | 0.615 ± 0.028 | 3.931 ± 2.603 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.975 ± 0.025 | 0.748 ± 0.010 | **0.223 ± 0.025** | 0.602 ± 0.020 | 4.843 ± 5.501 |
| bin_elementwise_mul_2048x2048 | 2.138 ± 0.298 | **1.798 ± 0.051** | 16.902 ± 0.565 | 18.581 ± 0.592 | 18.547 ± 4.554 |
| bin_elementwise_mul_512x512 | 0.125 ± 0.002 | **0.123 ± 0.002** | 0.145 ± 0.004 | 0.351 ± 0.034 | 0.159 ± 0.787 |
| bin_matmul_1024 | 119.625 ± 1.206 | **48.278 ± 0.213** | 60.576 ± 0.397 | 62.831 ± 0.376 | 73.391 ± 10.540 |
| bin_matmul_256 | 1.191 ± 0.060 | **0.749 ± 0.010** | 1.366 ± 0.033 | 1.150 ± 0.031 | 1.264 ± 0.024 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.010 ± 0.000 | **0.006 ± 0.000** | 0.036 ± 0.007 | 0.206 ± 0.023 | 0.013 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.034 ± 0.001 | **0.033 ± 0.003** | 0.147 ± 0.011 | 0.233 ± 0.027 | 0.054 ± 0.042 |
| bin_omeinsum_matmul_10x10 | 0.017 ± 0.000 | **0.009 ± 0.000** | 0.035 ± 0.006 | 0.150 ± 0.017 | 0.024 ± 0.002 |
| bin_outer_product_4096 | 67.543 ± 1.385 | 65.328 ± 0.432 | **54.876 ± 0.812** | 57.649 ± 0.362 | 318.963 ± 43.111 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 50.801 ± 0.572 | **48.346 ± 0.264** | 60.911 ± 0.330 | 64.830 ± 2.781 | 69.000 ± 6.046 |
| gm_queen5_5_3.wcsp | 6112.495 ± 92.699 | **5701.100 ± 80.068** | 6354.087 ± 63.750 | 8209.156 ± 158.858 | 9360.238 ± 183.818 |
| lm_batch_likelihood_brackets_4_4d | 24.125 ± 0.171 | 33.267 ± 0.532 | 34.147 ± 0.602 | **14.687 ± 0.593** | 34.720 ± 17.468 |
| lm_batch_likelihood_sentence_3_12d | **53.696 ± 0.296** | 94.837 ± 2.239 | 107.568 ± 1.079 | 97.568 ± 2.807 | 81.346 ± 13.295 |
| lm_batch_likelihood_sentence_4_4d | 28.404 ± 0.185 | 35.312 ± 0.711 | 35.275 ± 0.138 | **17.115 ± 0.919** | 35.120 ± 0.888 |
| nary_matmul_chain_64 | 0.041 ± 0.000 | **0.035 ± 0.000** | 0.078 ± 0.005 | 0.197 ± 0.005 | 0.074 ± 0.007 |
| str_matrix_chain_multiplication_100 | **10.456 ± 0.922** | 13.048 ± 0.211 | 16.446 ± 0.202 | 15.701 ± 0.653 | 17.224 ± 0.260 |
| str_mps_varying_inner_product_200 | **14.279 ± 0.235** | 15.589 ± 0.370 | 27.110 ± 0.294 | 23.854 ± 0.483 | 26.847 ± 2.100 |
| str_nw_mera_closed_120 | **1337.945 ± 6.552** | 1397.485 ± 6.557 | 1988.691 ± 13.329 | 2515.771 ± 26.023 | 1912.867 ± 36.018 |
| str_nw_mera_open_26 | **1075.435 ± 6.952** | 1478.793 ± 16.600 | 1216.480 ± 8.410 | 2002.210 ± 18.639 | 1713.451 ± 19.165 |
| tensornetwork_permutation_focus_step409_316 | **298.265 ± 8.764** | 394.475 ± 2.455 | 881.227 ± 8.315 | 798.706 ± 130.917 | 573.056 ± 34.869 |
| tensornetwork_permutation_light_415 | **289.794 ± 4.283** | 336.232 ± 5.195 | 846.457 ± 4.768 | 774.578 ± 23.046 | 574.581 ± 12.553 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 4.027 ± 0.053 | **2.912 ± 0.024** | 4.144 ± 0.202 | 4.678 ± 0.119 | 9.362 ± 3.514 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.564 ± 0.012 | **0.406 ± 0.011** | 0.658 ± 0.026 | 0.848 ± 0.029 | 1.482 ± 1.185 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.735 ± 0.012 | 0.739 ± 0.004 | **0.253 ± 0.022** | 0.615 ± 0.028 | 3.931 ± 2.603 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.975 ± 0.025 | 0.748 ± 0.010 | **0.223 ± 0.025** | 0.602 ± 0.020 | 4.843 ± 5.501 |
| bin_elementwise_mul_2048x2048 | 2.138 ± 0.298 | **1.798 ± 0.051** | 16.902 ± 0.565 | 18.581 ± 0.592 | 18.547 ± 4.554 |
| bin_elementwise_mul_512x512 | 0.125 ± 0.002 | **0.123 ± 0.002** | 0.145 ± 0.004 | 0.351 ± 0.034 | 0.159 ± 0.787 |
| bin_matmul_1024 | 119.625 ± 1.206 | **48.278 ± 0.213** | 60.576 ± 0.397 | 62.831 ± 0.376 | 73.391 ± 10.540 |
| bin_matmul_256 | 1.191 ± 0.060 | **0.749 ± 0.010** | 1.366 ± 0.033 | 1.150 ± 0.031 | 1.264 ± 0.024 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.010 ± 0.000 | **0.006 ± 0.000** | 0.036 ± 0.007 | 0.206 ± 0.023 | 0.013 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.034 ± 0.001 | **0.033 ± 0.003** | 0.147 ± 0.011 | 0.233 ± 0.027 | 0.054 ± 0.042 |
| bin_omeinsum_matmul_10x10 | 0.017 ± 0.000 | **0.009 ± 0.000** | 0.035 ± 0.006 | 0.150 ± 0.017 | 0.024 ± 0.002 |
| bin_outer_product_4096 | 67.543 ± 1.385 | 65.328 ± 0.432 | **54.876 ± 0.812** | 57.649 ± 0.362 | 318.963 ± 43.111 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 50.801 ± 0.572 | **48.346 ± 0.264** | 60.911 ± 0.330 | 64.830 ± 2.781 | 69.000 ± 6.046 |
| gm_queen5_5_3.wcsp | **2223.042 ± 53.140** | 2257.408 ± 28.593 | 2457.434 ± 35.368 | 2803.117 ± 15.040 | 3426.190 ± 66.727 |
| lm_batch_likelihood_brackets_4_4d | 27.557 ± 0.294 | 31.128 ± 0.349 | 36.574 ± 0.887 | **15.762 ± 1.124** | 40.244 ± 37.965 |
| lm_batch_likelihood_sentence_3_12d | **57.859 ± 0.932** | 115.029 ± 1.701 | 116.614 ± 4.479 | 130.673 ± 4.221 | 115.798 ± 50.874 |
| lm_batch_likelihood_sentence_4_4d | 27.555 ± 1.693 | 36.056 ± 0.860 | 38.276 ± 0.943 | **15.747 ± 0.940** | 37.091 ± 47.631 |
| nary_matmul_chain_64 | 0.041 ± 0.000 | **0.035 ± 0.000** | 0.078 ± 0.005 | 0.197 ± 0.005 | 0.074 ± 0.007 |
| str_matrix_chain_multiplication_100 | **13.471 ± 0.211** | 14.142 ± 0.572 | 16.055 ± 0.282 | 14.850 ± 0.313 | 17.384 ± 0.846 |
| str_mps_varying_inner_product_200 | **15.036 ± 0.135** | 15.423 ± 0.285 | 25.604 ± 0.440 | 24.239 ± 0.792 | 26.442 ± 9.394 |
| str_nw_mera_closed_120 | 1332.203 ± 10.816 | **1281.846 ± 19.761** | 1557.587 ± 15.464 | 2111.393 ± 19.958 | 1569.642 ± 47.335 |
| str_nw_mera_open_26 | **1086.322 ± 8.927** | 1479.604 ± 13.265 | 1282.492 ± 9.629 | 2071.160 ± 29.358 | 1758.983 ± 33.219 |
| tensornetwork_permutation_focus_step409_316 | **298.265 ± 8.764** | 394.475 ± 2.455 | 881.227 ± 8.315 | 798.706 ± 130.917 | 573.056 ± 34.869 |
| tensornetwork_permutation_light_415 | **289.794 ± 4.283** | 336.232 ± 5.195 | 846.457 ± 4.768 | 774.578 ± 23.046 | 574.581 ± 12.553 |

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261210_183434/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261210_183434/run.yaml`
- Timestamp: `2026-12-10T18:34:34.251198+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261210_183434`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

### CPU Information

- Model: `AMD EPYC 7763 64-Core Processor`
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
  - linked BLAS/LAPACK libs: `/workspaces/tenferro-benchmark/.venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `none_detected`

### Julia / OMEinsum.jl Backend

- Julia: version `1.13.5`, OMEinsum.jl `0.9.4`, BLAS provider `LBTConfig([ILP64] libopenblas64_.so)`, probe threads `4`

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

- `data/results/amd-cpu/cpu/einsum/20261210_183434/jax_cpu_t4_20261210_183434.log`
- `data/results/amd-cpu/cpu/einsum/20261210_183434/julia_omeinsum_t4_20261210_183434.log`
- `data/results/amd-cpu/cpu/einsum/20261210_183434/pytorch_cpu_t4_20261210_183434.log`
- `data/results/amd-cpu/cpu/einsum/20261210_183434/tenferro_eager_t4_20261210_183434.log`
- `data/results/amd-cpu/cpu/einsum/20261210_183434/tenferro_trace_t4_20261210_183434.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 2.452 ± 0.028 | **1.738 ± 0.013** | 2.454 ± 0.111 | 3.169 ± 0.721 | 13.131 ± 6.575 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.600 ± 0.018 | 0.458 ± 0.017 | **0.395 ± 0.127** | 0.868 ± 0.025 | 0.851 ± 0.296 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.432 ± 0.020 | 0.428 ± 0.015 | **0.195 ± 0.076** | 0.477 ± 0.030 | 3.896 ± 1.537 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.323 ± 0.019 | 0.434 ± 0.017 | **0.171 ± 0.013** | 0.466 ± 0.027 | 4.860 ± 7.083 |
| bin_elementwise_mul_2048x2048 | **0.799 ± 0.034** | 0.916 ± 0.069 | 6.454 ± 0.480 | 9.971 ± 0.323 | 19.367 ± 0.315 |
| bin_elementwise_mul_512x512 | 0.152 ± 0.019 | **0.129 ± 0.020** | 0.134 ± 0.031 | 0.425 ± 0.029 | 0.149 ± 0.820 |
| bin_matmul_1024 | 44.083 ± 1.384 | **23.008 ± 0.082** | 36.675 ± 0.476 | 36.299 ± 0.651 | 52.735 ± 8.883 |
| bin_matmul_256 | 0.641 ± 0.024 | **0.458 ± 0.014** | 0.866 ± 0.017 | 0.832 ± 0.164 | 0.974 ± 0.897 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.016 ± 0.000 | **0.010 ± 0.000** | 0.051 ± 0.004 | 0.202 ± 0.017 | 0.012 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.050 ± 0.003 | **0.049 ± 0.003** | 0.230 ± 0.044 | 0.260 ± 0.029 | 0.078 ± 0.035 |
| bin_omeinsum_matmul_10x10 | 0.027 ± 0.003 | **0.014 ± 0.000** | 0.048 ± 0.004 | 0.154 ± 0.017 | 0.025 ± 0.002 |
| bin_outer_product_4096 | 22.527 ± 0.368 | 22.386 ± 0.203 | **19.543 ± 0.127** | 30.103 ± 0.466 | 306.388 ± 33.127 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 24.617 ± 0.116 | **23.706 ± 0.097** | 31.576 ± 0.356 | 38.926 ± 2.069 | 42.382 ± 14.567 |
| gm_queen5_5_3.wcsp | 3181.341 ± 50.915 | 3962.527 ± 67.893 | **2746.397 ± 45.902** | 5413.330 ± 93.107 | 8685.185 ± 87.064 |
| lm_batch_likelihood_brackets_4_4d | 18.064 ± 0.575 | 24.138 ± 0.469 | **17.931 ± 0.441** | 23.735 ± 2.140 | 49.421 ± 16.068 |
| lm_batch_likelihood_sentence_3_12d | **30.367 ± 0.332** | 54.436 ± 0.819 | 36.414 ± 0.847 | 55.371 ± 6.557 | 67.190 ± 12.826 |
| lm_batch_likelihood_sentence_4_4d | 19.410 ± 0.419 | 24.666 ± 0.371 | **18.305 ± 0.402** | 24.285 ± 1.330 | 48.678 ± 16.242 |
| nary_matmul_chain_64 | 0.066 ± 0.002 | **0.064 ± 0.000** | 0.105 ± 0.068 | 0.193 ± 0.014 | 0.140 ± 0.059 |
| str_matrix_chain_multiplication_100 | **7.216 ± 0.288** | 9.351 ± 0.106 | 11.262 ± 0.054 | 15.436 ± 0.873 | 14.470 ± 16.068 |
| str_mps_varying_inner_product_200 | 25.151 ± 0.407 | 29.732 ± 0.378 | 26.814 ± 0.228 | 31.115 ± 1.053 | **24.391 ± 1.424** |
| str_nw_mera_closed_120 | **688.771 ± 10.423** | 756.656 ± 12.217 | 975.550 ± 15.577 | 1177.957 ± 28.289 | 1223.694 ± 70.749 |
| str_nw_mera_open_26 | 632.937 ± 12.832 | 745.433 ± 16.994 | **600.524 ± 7.493** | 952.661 ± 16.759 | 1246.116 ± 60.256 |
| tensornetwork_permutation_focus_step409_316 | **184.589 ± 0.588** | 205.800 ± 3.556 | 347.913 ± 10.443 | 438.996 ± 31.262 | 536.475 ± 20.045 |
| tensornetwork_permutation_light_415 | 184.873 ± 2.969 | **159.635 ± 4.635** | 342.043 ± 2.146 | 451.122 ± 70.814 | 528.925 ± 33.277 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 2.452 ± 0.028 | **1.738 ± 0.013** | 2.454 ± 0.111 | 3.169 ± 0.721 | 13.131 ± 6.575 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.600 ± 0.018 | 0.458 ± 0.017 | **0.395 ± 0.127** | 0.868 ± 0.025 | 0.851 ± 0.296 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.432 ± 0.020 | 0.428 ± 0.015 | **0.195 ± 0.076** | 0.477 ± 0.030 | 3.896 ± 1.537 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.323 ± 0.019 | 0.434 ± 0.017 | **0.171 ± 0.013** | 0.466 ± 0.027 | 4.860 ± 7.083 |
| bin_elementwise_mul_2048x2048 | **0.799 ± 0.034** | 0.916 ± 0.069 | 6.454 ± 0.480 | 9.971 ± 0.323 | 19.367 ± 0.315 |
| bin_elementwise_mul_512x512 | 0.152 ± 0.019 | **0.129 ± 0.020** | 0.134 ± 0.031 | 0.425 ± 0.029 | 0.149 ± 0.820 |
| bin_matmul_1024 | 44.083 ± 1.384 | **23.008 ± 0.082** | 36.675 ± 0.476 | 36.299 ± 0.651 | 52.735 ± 8.883 |
| bin_matmul_256 | 0.641 ± 0.024 | **0.458 ± 0.014** | 0.866 ± 0.017 | 0.832 ± 0.164 | 0.974 ± 0.897 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.016 ± 0.000 | **0.010 ± 0.000** | 0.051 ± 0.004 | 0.202 ± 0.017 | 0.012 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.050 ± 0.003 | **0.049 ± 0.003** | 0.230 ± 0.044 | 0.260 ± 0.029 | 0.078 ± 0.035 |
| bin_omeinsum_matmul_10x10 | 0.027 ± 0.003 | **0.014 ± 0.000** | 0.048 ± 0.004 | 0.154 ± 0.017 | 0.025 ± 0.002 |
| bin_outer_product_4096 | 22.527 ± 0.368 | 22.386 ± 0.203 | **19.543 ± 0.127** | 30.103 ± 0.466 | 306.388 ± 33.127 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 24.617 ± 0.116 | **23.706 ± 0.097** | 31.576 ± 0.356 | 38.926 ± 2.069 | 42.382 ± 14.567 |
| gm_queen5_5_3.wcsp | **1041.813 ± 18.808** | 1123.873 ± 27.717 | 1159.395 ± 23.589 | 1908.998 ± 22.809 | 3137.418 ± 51.673 |
| lm_batch_likelihood_brackets_4_4d | **18.384 ± 0.510** | 22.845 ± 0.115 | 18.409 ± 0.406 | 23.256 ± 0.693 | 46.428 ± 28.498 |
| lm_batch_likelihood_sentence_3_12d | **30.601 ± 0.243** | 61.610 ± 1.059 | 35.369 ± 1.071 | 56.504 ± 10.572 | 73.507 ± 37.174 |
| lm_batch_likelihood_sentence_4_4d | **17.932 ± 1.178** | 79.922 ± 60.717 | 18.818 ± 0.242 | 24.694 ± 4.649 | 48.491 ± 38.487 |
| nary_matmul_chain_64 | 0.066 ± 0.002 | **0.064 ± 0.000** | 0.105 ± 0.068 | 0.193 ± 0.014 | 0.140 ± 0.059 |
| str_matrix_chain_multiplication_100 | **8.623 ± 0.259** | 33.928 ± 2.005 | 11.000 ± 0.164 | 15.104 ± 0.939 | 14.553 ± 0.693 |
| str_mps_varying_inner_product_200 | **27.743 ± 0.298** | 31.606 ± 0.593 | 29.245 ± 0.439 | 31.356 ± 0.666 | 29.669 ± 2.816 |
| str_nw_mera_closed_120 | 720.476 ± 11.230 | **683.120 ± 11.574** | 774.155 ± 13.681 | 982.879 ± 22.304 | 930.038 ± 28.435 |
| str_nw_mera_open_26 | 639.645 ± 10.954 | 754.273 ± 15.625 | **613.622 ± 36.352** | 972.552 ± 18.734 | 1173.727 ± 95.348 |
| tensornetwork_permutation_focus_step409_316 | **184.589 ± 0.588** | 205.800 ± 3.556 | 347.913 ± 10.443 | 438.996 ± 31.262 | 536.475 ± 20.045 |
| tensornetwork_permutation_light_415 | 184.873 ± 2.969 | **159.635 ± 4.635** | 342.043 ± 2.146 | 451.122 ± 70.814 | 528.925 ± 33.277 |
