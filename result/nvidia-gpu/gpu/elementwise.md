# GPU Benchmark Results

- Target profile: `nvidia-gpu`
- Suite: `gpu/elementwise`
- Suite file: `/tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/data/results/nvidia-gpu/gpu/routine_selection/20261212_082447/gpu_elementwise.yaml`
- Timestamp: `2026-12-12T08:24:47+00:00`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`
- Effort: `standard`; manifest version: `2`
- Selection and case accounting: `/tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/data/results/nvidia-gpu/gpu/routine_selection/20261212_082447/selection.json` (see adjacent `case_status.json` and `report.md`; unselected rows are not covered)

## GPU Information

- Device: `cuda:0`
- Name: `NVIDIA A100 80GB PCIe`
- UUID: `GPU-6cfa2eb8-9f83-18aa-19dd-6183af19eaf7`
- Memory: `80 GiB`
- Driver version: `595.112.13`
- CUDA version: `13.2`
- CUDA runtime: `12.8`
- cuDNN version: `91900`
- Container: `devcontainer`
- CUDA toolkit: `unknown`
- CUDA toolkit root: `/opt/tenferro-benchmark-ci/cuda`
- cuTENSOR version: `2.2.0`
- cuSOLVER version: `11.7.3`

## CPU Information

- Model: `AMD EPYC 9454 48-Core Processor`
- Vendor: `AuthenticAMD`
- Logical CPUs: `192`
- Sockets: `2`
- Cores per socket: `48`
- Threads per core: `2`
- NUMA nodes: `2`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-6.8.0-149-generic-x86_64-with-glibc2.39`
- L3 domains (shared CPUs): `0-5,96-101; 6-11,102-107; 12-17,108-113; 18-23,114-119; 24-29,120-125; 30-35,126-131; 36-41,132-137; 42-47,138-143; 48-53,144-149; 54-59,150-155; 60-65,156-161; 66-71,162-167; 72-77,168-173; 78-83,174-179; 84-89,180-185; 90-95,186-191`
- CPU boost: `enabled`
- Container: `devcontainer`

Median time is reported in milliseconds for `ok` records.
Inputs are prepared on the GPU before timed runs; initial host-to-device transfer is outside the timed region.
Timed runs include the host API call and backend-native device synchronization. tenferro-rs CUDA uses the explicit tenferro-rs synchronize API without downloading result tensors in the timed region.
Dense and einsum inputs use the same deterministic benchmark generator in the Rust and Python runners; host-to-device layout conversion remains outside the timed region.
tenferro-rs uses native column-major GPU tensors; PyTorch and vendor-wrapper columns use their native row-major framework tensors unless noted.
The cuSOLVER column is torch.linalg with preferred_linalg_library=cusolver; for SVD it pins driver=gesvd as a QR-based cuSOLVER comparison. tenferro-rs CUDA SVD uses its backend default driver policy, currently gesvdj for matrices with both dimensions at most 1024 and gesvd otherwise.
Non-`ok` cells show the structured backend status.

## gpu/elementwise / elementwise_chain / allocating output / latency

| Problem | tenferro-rs CUDA trace | PyTorch CUDA | JAX CUDA JIT |
|---|---:|---:|---:|
| elementwise_chain_f64_1k | 0.129 | 0.102 | 0.072 |

## gpu/elementwise / elementwise_chain / allocating output / throughput

| Problem | tenferro-rs CUDA trace | PyTorch CUDA | JAX CUDA JIT |
|---|---:|---:|---:|
| elementwise_chain_f64_1m | 0.350 | 0.308 | 0.086 |

## API-inclusive eager results

These values include eager dispatch through the `EagerTensor` API and any AD bookkeeping or output wrapping performed by the call.

### gpu/elementwise / elementwise_chain / allocating output / latency

| Problem | tenferro-rs CUDA eager |
|---|---:|
| elementwise_chain_f64_1k | 0.112 |

### gpu/elementwise / elementwise_chain / allocating output / throughput

| Problem | tenferro-rs CUDA eager |
|---|---:|
| elementwise_chain_f64_1m | 0.333 |

## Sampling

JAX uses compiled JIT execution; compilation, planning and numerical checks are outside timing. PyTorch uses eager execution. Samples retain every output until native synchronization and clock stop. Values are normalized per declared operation.

| Problem | Backend | Ops/sample | Raw batch ms | Setup and precision |
| --- | --- | ---: | --- | --- |
| elementwise_chain_f64_1k | tenferro-cuda-trace | 16 | 2.08342, 2.07108, 2.0703, 2.06466, 2.0599, 2.06266, 2.1682 | one caller-held CUDA engine for every sample; each Runtime::run call pays its own device-completion barrier inside the batch interval; inputs, plans and compilation outside clocks; native declared dtype; no AD recording |
| elementwise_chain_f64_1m | tenferro-cuda-trace | 4 | 1.41481, 1.40055, 1.39875, 1.40115, 1.40078, 1.40069, 1.40176 | one caller-held CUDA engine for every sample; each Runtime::run call pays its own device-completion barrier inside the batch interval; inputs, plans and compilation outside clocks; native declared dtype; no AD recording |
| elementwise_chain_f64_1k | tenferro-cuda-eager | 32 | 3.57976, 3.57605, 3.58211, 3.59352, 3.56783, 3.55962, 3.59088 | one entered eager session; input wrapping, transfers, argument handles, initialization and validation outside clocks; native declared dtype; no AD recording |
| elementwise_chain_f64_1m | tenferro-cuda-eager | 8 | 2.65984, 2.67057, 2.66654, 2.66251, 2.65712, 2.67075, 2.66536 | one entered eager session; input wrapping, transfers, argument handles, initialization and validation outside clocks; native declared dtype; no AD recording |
| elementwise_chain_f64_1k | pytorch-cuda | 32 | 3.27135, 3.27886, 3.28552, 3.28147, 3.26775, 3.28795, 3.27077 | inputs/transfers, plans, compilation, lazy initialization and validation outside clocks; JAX x64/highest; PyTorch TF32 disabled |
| elementwise_chain_f64_1m | pytorch-cuda | 8 | 2.45817, 2.46606, 2.45969, 2.46047, 2.46197, 2.46039, 2.46657 | inputs/transfers, plans, compilation, lazy initialization and validation outside clocks; JAX x64/highest; PyTorch TF32 disabled |
| elementwise_chain_f64_1k | jax-cuda | 32 | 2.30842, 2.32563, 2.25325, 2.31913, 2.27516, 2.29635, 2.39403 | inputs/transfers, plans, compilation, lazy initialization and validation outside clocks; JAX x64/highest; PyTorch TF32 disabled |
| elementwise_chain_f64_1m | jax-cuda | 16 | 1.39646, 1.37893, 1.37478, 1.37607, 1.38193, 1.37989, 1.37758 | inputs/transfers, plans, compilation, lazy initialization and validation outside clocks; JAX x64/highest; PyTorch TF32 disabled |
