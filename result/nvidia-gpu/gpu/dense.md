# GPU Benchmark Results

- Target profile: `nvidia-gpu`
- Suite: `gpu/dense`
- Suite file: `/tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/data/results/nvidia-gpu/gpu/routine_selection/20261219_082511/gpu_dense.yaml`
- Timestamp: `2026-12-19T08:25:11+00:00`
- tenferro-rs commit: `52861eea99e507c87c6e1d780b6b3b1df8e39ab2`
- Effort: `standard`; manifest version: `2`
- Selection and case accounting: `/tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/data/results/nvidia-gpu/gpu/routine_selection/20261219_082511/selection.json` (see adjacent `case_status.json` and `report.md`; unselected rows are not covered)

## GPU Information

- Device: `cuda:0`
- Name: `NVIDIA A100 80GB PCIe`
- UUID: `GPU-643dbc5c-49fa-dc70-e47b-0592120716c4`
- Memory: `80 GiB`
- Driver version: `595.112.07`
- CUDA version: `13.2`
- CUDA runtime: `12.8`
- cuDNN version: `91900`
- Container: `devcontainer`
- CUDA toolkit: `unknown`
- CUDA toolkit root: `/opt/tenferro-benchmark-ci/cuda`
- cuTENSOR version: `2.2.0`
- cuSOLVER version: `11.7.3`

## CPU Information

- Model: `AMD EPYC 7543 32-Core Processor`
- Vendor: `AuthenticAMD`
- Logical CPUs: `128`
- Sockets: `2`
- Cores per socket: `32`
- Threads per core: `2`
- NUMA nodes: `2`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-6.8.0-138-generic-x86_64-with-glibc2.39`
- L3 domains (shared CPUs): `0-3,64-67; 4-7,68-71; 8-11,72-75; 12-15,76-79; 16-19,80-83; 20-23,84-87; 24-27,88-91; 28-31,92-95; 32-35,96-99; 36-39,100-103; 40-43,104-107; 44-47,108-111; 48-51,112-115; 52-55,116-119; 56-59,120-123; 60-63,124-127`
- CPU boost: `enabled`
- Container: `devcontainer`

Median time is reported in milliseconds for `ok` records.
Inputs are prepared on the GPU before timed runs; initial host-to-device transfer is outside the timed region.
Timed runs include the host API call and backend-native device synchronization. tenferro-rs CUDA uses the explicit tenferro-rs synchronize API without downloading result tensors in the timed region.
Dense and einsum inputs use the same deterministic benchmark generator in the Rust and Python runners; host-to-device layout conversion remains outside the timed region.
tenferro-rs uses native column-major GPU tensors; PyTorch and vendor-wrapper columns use their native row-major framework tensors unless noted.
The cuSOLVER column is torch.linalg with preferred_linalg_library=cusolver; for SVD it pins driver=gesvd as a QR-based cuSOLVER comparison. tenferro-rs CUDA SVD uses its backend default driver policy, currently gesvdj for matrices with both dimensions at most 1024 and gesvd otherwise.
Non-`ok` cells show the structured backend status.

## gpu/dense / batched_matmul / allocating output / latency

| Problem | tenferro-rs CUDA trace | PyTorch CUDA | JAX CUDA JIT |
|---|---:|---:|---:|
| dense_batched_matmul_f64_b16_32 | 0.022 | 0.010 | 0.134 |

## gpu/dense / batched_matmul / allocating output / throughput

| Problem | tenferro-rs CUDA trace | PyTorch CUDA | JAX CUDA JIT |
|---|---:|---:|---:|
| dense_batched_matmul_f64_b1024_256 | 2.357 | 2.076 | 2.291 |

## gpu/dense / eigh / allocating output / throughput

| Problem | tenferro-rs CUDA trace | PyTorch CUDA | JAX CUDA JIT |
|---|---:|---:|---:|
| dense_eigh_f64_1024 | 13.997 | 14.289 | 14.226 |

## gpu/dense / matmul / allocating output / throughput

| Problem | tenferro-rs CUDA trace | PyTorch CUDA | JAX CUDA JIT |
|---|---:|---:|---:|
| dense_matmul_f64_3072 | 3.170 | 3.127 | 3.359 |

## gpu/dense / qr / allocating output / throughput

| Problem | tenferro-rs CUDA trace | PyTorch CUDA | JAX CUDA JIT |
|---|---:|---:|---:|
| dense_qr_f64_1536 | 11.854 | 11.795 | 12.106 |

## gpu/dense / solve / allocating output / throughput

| Problem | tenferro-rs CUDA trace | PyTorch CUDA | JAX CUDA JIT |
|---|---:|---:|---:|
| dense_solve_f64_2048_rhs16 | 10.313 | 10.220 | 10.800 |

## gpu/dense / svd / allocating output / throughput

> **SVD note:** SVD rows use synchronized timed regions and matched Rust/Python input generators. tenferro-rs CUDA uses its backend default driver policy, currently gesvdj for matrices with both dimensions at most 1024 and gesvd otherwise. The cuSOLVER column pins torch.linalg.svd driver=gesvd as a QR-based cuSOLVER comparison; PyTorch's default row may use a different SVD driver and row-major framework layout.

| Problem | tenferro-rs CUDA trace | PyTorch CUDA | JAX CUDA JIT |
|---|---:|---:|---:|
| dense_svd_f64_256 | 11.898 | 12.168 | 12.039 |

## API-inclusive eager results

These values include eager dispatch through the `EagerTensor` API and any AD bookkeeping or output wrapping performed by the call.

### gpu/dense / batched_matmul / allocating output / latency

| Problem | tenferro-rs CUDA eager |
|---|---:|
| dense_batched_matmul_f64_b16_32 | 0.013 |

### gpu/dense / batched_matmul / allocating output / throughput

| Problem | tenferro-rs CUDA eager |
|---|---:|
| dense_batched_matmul_f64_b1024_256 | 2.350 |

### gpu/dense / eigh / allocating output / throughput

| Problem | tenferro-rs CUDA eager |
|---|---:|
| dense_eigh_f64_1024 | 14.275 |

### gpu/dense / matmul / allocating output / throughput

| Problem | tenferro-rs CUDA eager |
|---|---:|
| dense_matmul_f64_3072 | 3.154 |

### gpu/dense / qr / allocating output / throughput

| Problem | tenferro-rs CUDA eager |
|---|---:|
| dense_qr_f64_1536 | 11.796 |

### gpu/dense / solve / allocating output / throughput

| Problem | tenferro-rs CUDA eager |
|---|---:|
| dense_solve_f64_2048_rhs16 | 10.283 |

### gpu/dense / svd / allocating output / throughput

| Problem | tenferro-rs CUDA eager |
|---|---:|
| dense_svd_f64_256 | 11.859 |

## Sampling

JAX uses compiled JIT execution; compilation, planning and numerical checks are outside timing. PyTorch uses eager execution. Samples retain every output until native synchronization and clock stop. Values are normalized per declared operation.

| Problem | Backend | Ops/sample | Raw batch ms | Setup and precision |
| --- | --- | ---: | --- | --- |
| dense_matmul_f64_3072 | tenferro-cuda-trace | 1 | 3.16854, 3.17036, 3.17237, 3.16992, 3.1667, 3.16956, 3.16516 | one caller-held CUDA engine for every sample; each Runtime::run call pays its own device-completion barrier inside the batch interval; inputs, plans and compilation outside clocks; native declared dtype; no AD recording |
| dense_batched_matmul_f64_b1024_256 | tenferro-cuda-trace | 1 | 2.3565, 2.35626, 2.35982, 2.35405, 2.35636, 2.35858, 2.36733 | one caller-held CUDA engine for every sample; each Runtime::run call pays its own device-completion barrier inside the batch interval; inputs, plans and compilation outside clocks; native declared dtype; no AD recording |
| dense_qr_f64_1536 | tenferro-cuda-trace | 1 | 11.8193, 11.8545, 11.9534, 11.9018, 11.8299 | one caller-held CUDA engine for every sample; each Runtime::run call pays its own device-completion barrier inside the batch interval; inputs, plans and compilation outside clocks; native declared dtype; no AD recording |
| dense_solve_f64_2048_rhs16 | tenferro-cuda-trace | 1 | 10.314, 10.3134, 10.313, 10.3462, 10.3039 | one caller-held CUDA engine for every sample; each Runtime::run call pays its own device-completion barrier inside the batch interval; inputs, plans and compilation outside clocks; native declared dtype; no AD recording |
| dense_svd_f64_256 | tenferro-cuda-trace | 1 | 11.8907, 11.8989, 11.892, 11.9037, 11.8979 | one caller-held CUDA engine for every sample; each Runtime::run call pays its own device-completion barrier inside the batch interval; inputs, plans and compilation outside clocks; native declared dtype; no AD recording |
| dense_eigh_f64_1024 | tenferro-cuda-trace | 1 | 13.9763, 14.0021, 13.9969, 13.9701, 13.9972 | one caller-held CUDA engine for every sample; each Runtime::run call pays its own device-completion barrier inside the batch interval; inputs, plans and compilation outside clocks; native declared dtype; no AD recording |
| dense_batched_matmul_f64_b16_32 | tenferro-cuda-trace | 32 | 0.725711, 0.718581, 0.717561, 0.705762, 0.720791, 0.717031, 0.716881 | one caller-held CUDA engine for every sample; each Runtime::run call pays its own device-completion barrier inside the batch interval; inputs, plans and compilation outside clocks; native declared dtype; no AD recording |
| dense_matmul_f64_3072 | tenferro-cuda-eager | 1 | 3.15394, 3.15446, 3.15444, 3.15433, 3.15775, 3.15389, 3.15382 | one entered eager session; input wrapping, transfers, argument handles, initialization and validation outside clocks; native declared dtype; no AD recording |
| dense_batched_matmul_f64_b1024_256 | tenferro-cuda-eager | 1 | 2.35181, 2.35032, 2.35696, 2.34968, 2.34754, 2.34817, 2.34861 | one entered eager session; input wrapping, transfers, argument handles, initialization and validation outside clocks; native declared dtype; no AD recording |
| dense_qr_f64_1536 | tenferro-cuda-eager | 1 | 11.7931, 11.8179, 11.7991, 11.7965, 11.788 | one entered eager session; input wrapping, transfers, argument handles, initialization and validation outside clocks; native declared dtype; no AD recording |
| dense_solve_f64_2048_rhs16 | tenferro-cuda-eager | 1 | 10.2909, 10.2831, 10.2781, 10.3159, 10.2709 | one entered eager session; input wrapping, transfers, argument handles, initialization and validation outside clocks; native declared dtype; no AD recording |
| dense_svd_f64_256 | tenferro-cuda-eager | 1 | 11.8703, 11.8823, 11.8588, 11.841, 11.8536 | one entered eager session; input wrapping, transfers, argument handles, initialization and validation outside clocks; native declared dtype; no AD recording |
| dense_eigh_f64_1024 | tenferro-cuda-eager | 1 | 14.2885, 14.4362, 14.2751, 14.2746, 14.2732 | one entered eager session; input wrapping, transfers, argument handles, initialization and validation outside clocks; native declared dtype; no AD recording |
| dense_batched_matmul_f64_b16_32 | tenferro-cuda-eager | 16 | 0.29868, 0.246801, 0.1989, 0.19722, 0.202931, 0.23656, 0.200761 | one entered eager session; input wrapping, transfers, argument handles, initialization and validation outside clocks; native declared dtype; no AD recording |
| dense_matmul_f64_3072 | pytorch-cuda | 1 | 3.13207, 3.12724, 3.12743, 3.12554, 3.13078, 3.12603, 3.12555 | inputs/transfers, plans, compilation, lazy initialization and validation outside clocks; JAX x64/highest; PyTorch TF32 disabled |
| dense_batched_matmul_f64_b1024_256 | pytorch-cuda | 1 | 2.07675, 2.07607, 2.07721, 2.07427, 2.07453, 2.07472, 2.07679 | inputs/transfers, plans, compilation, lazy initialization and validation outside clocks; JAX x64/highest; PyTorch TF32 disabled |
| dense_qr_f64_1536 | pytorch-cuda | 1 | 11.7863, 11.7954, 11.7851, 12.1046, 11.9508 | inputs/transfers, plans, compilation, lazy initialization and validation outside clocks; JAX x64/highest; PyTorch TF32 disabled |
| dense_solve_f64_2048_rhs16 | pytorch-cuda | 1 | 10.2055, 10.2233, 10.2103, 10.2295, 10.2204 | inputs/transfers, plans, compilation, lazy initialization and validation outside clocks; JAX x64/highest; PyTorch TF32 disabled |
| dense_svd_f64_256 | pytorch-cuda | 1 | 12.1654, 12.1698, 12.1677, 12.1784, 12.163 | inputs/transfers, plans, compilation, lazy initialization and validation outside clocks; JAX x64/highest; PyTorch TF32 disabled |
| dense_eigh_f64_1024 | pytorch-cuda | 1 | 14.289, 14.2744, 14.2922, 14.2741, 14.3147 | inputs/transfers, plans, compilation, lazy initialization and validation outside clocks; JAX x64/highest; PyTorch TF32 disabled |
| dense_batched_matmul_f64_b16_32 | pytorch-cuda | 256 | 2.22626, 2.23819, 3.14249, 2.88945, 2.51104, 2.4945, 2.49838 | inputs/transfers, plans, compilation, lazy initialization and validation outside clocks; JAX x64/highest; PyTorch TF32 disabled |
| dense_matmul_f64_3072 | jax-cuda | 1 | 3.35921, 3.35921, 3.41542, 3.37283, 3.35499, 3.35484, 3.35277 | inputs/transfers, plans, compilation, lazy initialization and validation outside clocks; JAX x64/highest; PyTorch TF32 disabled |
| dense_batched_matmul_f64_b1024_256 | jax-cuda | 1 | 2.28069, 2.27311, 2.27827, 2.29688, 2.29568, 2.29105, 2.32337 | inputs/transfers, plans, compilation, lazy initialization and validation outside clocks; JAX x64/highest; PyTorch TF32 disabled |
| dense_qr_f64_1536 | jax-cuda | 1 | 12.0882, 12.105, 12.1211, 12.1055, 12.2882 | inputs/transfers, plans, compilation, lazy initialization and validation outside clocks; JAX x64/highest; PyTorch TF32 disabled |
| dense_solve_f64_2048_rhs16 | jax-cuda | 1 | 10.8052, 10.7527, 10.7998, 10.8202, 10.7567 | inputs/transfers, plans, compilation, lazy initialization and validation outside clocks; JAX x64/highest; PyTorch TF32 disabled |
| dense_svd_f64_256 | jax-cuda | 1 | 12.1056, 11.9635, 12.0376, 12.0386, 12.0552 | inputs/transfers, plans, compilation, lazy initialization and validation outside clocks; JAX x64/highest; PyTorch TF32 disabled |
| dense_eigh_f64_1024 | jax-cuda | 1 | 14.2399, 14.227, 14.2255, 14.2039, 14.1999 | inputs/transfers, plans, compilation, lazy initialization and validation outside clocks; JAX x64/highest; PyTorch TF32 disabled |
| dense_batched_matmul_f64_b16_32 | jax-cuda | 16 | 2.04249, 2.03986, 2.04551, 2.16213, 2.17172, 2.16146, 2.14542 | inputs/transfers, plans, compilation, lazy initialization and validation outside clocks; JAX x64/highest; PyTorch TF32 disabled |

## Output retention bounds

These intrinsic single outputs exceed the configured batch budget. Samples contain one operation; the effective bound is raised explicitly to that one output, without shrinking the workload.

| Problem | Backend | Bytes/output | Configured budget | Effective bound | Ops/sample |
|---|---|---:|---:|---:|---:|
| dense_batched_matmul_f64_b1024_256 | tenferro-cuda-trace | 536870912 | 268435456 | 536870912 | 1 |
| dense_batched_matmul_f64_b1024_256 | tenferro-cuda-eager | 536870912 | 268435456 | 536870912 | 1 |
| dense_batched_matmul_f64_b1024_256 | pytorch-cuda | 536870912 | 268435456 | 536870912 | 1 |
| dense_batched_matmul_f64_b1024_256 | jax-cuda | 536870912 | 268435456 | 536870912 | 1 |
