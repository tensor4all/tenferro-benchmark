# CPU FFT Benchmark Results

- Suite: `cpu/fft`
- Target profile: `ryzen-9955hx-cpu`
- Suite file: `benchmarks/cpu/fft.yaml`
- Run metadata: `data/results/ryzen-9955hx-cpu/cpu/fft/20261210_090527/run.yaml`
- Timestamp: `2026-12-10T09:05:29.249845+00:00`

Latest run: `./scripts/run_cpu_fft.sh 1 4 8`.

This file is generated from sequential CPU FFT runs under `data/results/ryzen-9955hx-cpu/cpu/fft/20261210_090527`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

## CPU Information

- Model: `AMD Ryzen 9 9955HX 16-Core Processor`
- Vendor: `AuthenticAMD`
- Logical CPUs: `32`
- Sockets: `1`
- Cores per socket: `16`
- Threads per core: `2`
- NUMA nodes: `1`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-6.8.0-155-generic-x86_64-with-glibc2.39`
- L3 domains (shared CPUs): `0-7,16-23; 8-15,24-31`
- Container: `devcontainer`

## Thread Environments

### Threads: 1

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

### Threads: 4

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

### Threads: 8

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

## Timing Discipline

- Inputs, FFT planning, and caller-owned CPU engine setup are outside timing.
- The direct path reuses the warmed `FftExecutor` and its plan cache.
- The trace path compiles and prepares the graph before timing. `Runtime::run` executes it on the same caller-owned engine.
- Timed calls allocate their outputs, which are retained until the timer stops.
- The suite measures one-dimensional transforms.

## Threads: 1 4 8

- CSV: `data/results/ryzen-9955hx-cpu/cpu/fft/20261210_090527/cpu_fft_t1_20261210_090527.csv`
- CSV: `data/results/ryzen-9955hx-cpu/cpu/fft/20261210_090527/cpu_fft_t4_20261210_090527.csv`
- CSV: `data/results/ryzen-9955hx-cpu/cpu/fft/20261210_090527/cpu_fft_t8_20261210_090527.csv`

## CPU FFT Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

### Timing audit

The raw CSV files retain these setup-inclusive measurements as noncompliant diagnostics.

- `pytorch-cpu`. PyTorch 2.12 with MKL creates and commits a DFTI descriptor per call. [PyTorch MKL FFT implementation](https://github.com/pytorch/pytorch/blob/7661cd9c6b841b62b7f411aa52ec51f05457263b/aten/src/ATen/native/mkl/SpectralOps.cpp#L490).
- `tenferro-fft-eager`. The eager call creates an FFT extension module before checking whether the session has it installed. [tenferro-rs eager extension dispatch](https://github.com/tensor4all/tenferro-rs/blob/d87a554ba64117525dd5c2415b373f8ebd09891c/crates/tenferro-ad/src/extension.rs#L309-L325).

### Operation execution

| suite | benchmark | dtype | threads | shape | tenferro-rs one-shot diagnostic (ms) | tenferro-rs TensorRead API (ms) | tenferro-rs cached primary (ms) | tenferro-rs trace mode (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|
| cpu/fft | `fft` | c32 | 1 | `1d_n1048576` | skipped | skipped | 3.162 ± 0.034 | 3.056 ± 0.045 |
| cpu/fft | `fft` | c32 | 4 | `1d_n1048576` | skipped | skipped | 3.165 ± 0.055 | 3.059 ± 0.035 |
| cpu/fft | `fft` | c32 | 8 | `1d_n1048576` | skipped | skipped | 3.212 ± 0.079 | 3.047 ± 0.044 |
| cpu/fft | `fft` | c64 | 1 | `1d_n1048576` | skipped | skipped | 5.678 ± 0.511 | 5.584 ± 0.115 |
| cpu/fft | `fft` | c64 | 4 | `1d_n1048576` | skipped | skipped | 5.626 ± 0.109 | 5.687 ± 0.132 |
| cpu/fft | `fft` | c64 | 8 | `1d_n1048576` | skipped | skipped | 6.042 ± 0.282 | 5.729 ± 0.277 |
| cpu/fft | `ifft` | c32 | 1 | `1d_n1048576` | skipped | skipped | 3.015 ± 0.120 | 3.055 ± 0.061 |
| cpu/fft | `ifft` | c32 | 4 | `1d_n1048576` | skipped | skipped | 3.129 ± 0.058 | 3.046 ± 0.032 |
| cpu/fft | `ifft` | c32 | 8 | `1d_n1048576` | skipped | skipped | 2.953 ± 0.040 | 2.935 ± 0.058 |
| cpu/fft | `ifft` | c64 | 1 | `1d_n1048576` | skipped | skipped | 5.643 ± 0.125 | 5.668 ± 0.086 |
| cpu/fft | `ifft` | c64 | 4 | `1d_n1048576` | skipped | skipped | 5.656 ± 0.154 | 5.620 ± 0.148 |
| cpu/fft | `ifft` | c64 | 8 | `1d_n1048576` | skipped | skipped | 5.718 ± 0.171 | 5.722 ± 0.344 |
| cpu/fft | `irfft` | c32 | 1 | `1d_n1048576` | skipped | skipped | 1.770 ± 0.043 | 1.770 ± 0.058 |
| cpu/fft | `irfft` | c32 | 4 | `1d_n1048576` | skipped | skipped | 1.722 ± 0.014 | 1.766 ± 0.044 |
| cpu/fft | `irfft` | c32 | 8 | `1d_n1048576` | skipped | skipped | 1.736 ± 0.046 | 1.749 ± 0.040 |
| cpu/fft | `irfft` | c64 | 1 | `1d_n1048576` | skipped | skipped | 3.059 ± 0.122 | 3.342 ± 0.095 |
| cpu/fft | `irfft` | c64 | 4 | `1d_n1048576` | skipped | skipped | 3.023 ± 0.056 | 3.040 ± 0.098 |
| cpu/fft | `irfft` | c64 | 8 | `1d_n1048576` | skipped | skipped | 3.125 ± 0.120 | 3.116 ± 0.060 |
| cpu/fft | `rfft` | f32 | 1 | `1d_n1048576` | skipped | skipped | 1.787 ± 0.039 | 1.764 ± 0.051 |
| cpu/fft | `rfft` | f32 | 4 | `1d_n1048576` | skipped | skipped | 1.770 ± 0.054 | 1.798 ± 0.059 |
| cpu/fft | `rfft` | f32 | 8 | `1d_n1048576` | skipped | skipped | 1.811 ± 0.011 | 1.829 ± 0.026 |
| cpu/fft | `rfft` | f64 | 1 | `1d_n1048576` | skipped | skipped | 2.956 ± 0.051 | 2.975 ± 0.117 |
| cpu/fft | `rfft` | f64 | 4 | `1d_n1048576` | skipped | skipped | 2.945 ± 0.118 | 2.984 ± 0.077 |
| cpu/fft | `rfft` | f64 | 8 | `1d_n1048576` | skipped | skipped | 3.192 ± 0.138 | 2.980 ± 0.054 |

Notes:

- tenferro-fft-executor-cached: FftExecutor reused across warmups and measured runs; operations_per_sample=1; median_batch_ms=1.722348
- tenferro-fft-executor-cached: FftExecutor reused across warmups and measured runs; operations_per_sample=1; median_batch_ms=1.735723
- tenferro-fft-executor-cached: FftExecutor reused across warmups and measured runs; operations_per_sample=1; median_batch_ms=1.769807
- tenferro-fft-executor-cached: FftExecutor reused across warmups and measured runs; operations_per_sample=1; median_batch_ms=1.769816
- tenferro-fft-executor-cached: FftExecutor reused across warmups and measured runs; operations_per_sample=1; median_batch_ms=1.786639
- tenferro-fft-executor-cached: FftExecutor reused across warmups and measured runs; operations_per_sample=1; median_batch_ms=1.811455
- tenferro-fft-executor-cached: FftExecutor reused across warmups and measured runs; operations_per_sample=1; median_batch_ms=2.944599
- tenferro-fft-executor-cached: FftExecutor reused across warmups and measured runs; operations_per_sample=1; median_batch_ms=2.952664
- tenferro-fft-executor-cached: FftExecutor reused across warmups and measured runs; operations_per_sample=1; median_batch_ms=2.955599
- tenferro-fft-executor-cached: FftExecutor reused across warmups and measured runs; operations_per_sample=1; median_batch_ms=3.014831
- tenferro-fft-executor-cached: FftExecutor reused across warmups and measured runs; operations_per_sample=1; median_batch_ms=3.022916
- tenferro-fft-executor-cached: FftExecutor reused across warmups and measured runs; operations_per_sample=1; median_batch_ms=3.058692
- tenferro-fft-executor-cached: FftExecutor reused across warmups and measured runs; operations_per_sample=1; median_batch_ms=3.124576
- tenferro-fft-executor-cached: FftExecutor reused across warmups and measured runs; operations_per_sample=1; median_batch_ms=3.129094
- tenferro-fft-executor-cached: FftExecutor reused across warmups and measured runs; operations_per_sample=1; median_batch_ms=3.161675
- tenferro-fft-executor-cached: FftExecutor reused across warmups and measured runs; operations_per_sample=1; median_batch_ms=3.164541
- tenferro-fft-executor-cached: FftExecutor reused across warmups and measured runs; operations_per_sample=1; median_batch_ms=3.192012
- tenferro-fft-executor-cached: FftExecutor reused across warmups and measured runs; operations_per_sample=1; median_batch_ms=3.211970
- tenferro-fft-executor-cached: FftExecutor reused across warmups and measured runs; operations_per_sample=1; median_batch_ms=5.626084
- tenferro-fft-executor-cached: FftExecutor reused across warmups and measured runs; operations_per_sample=1; median_batch_ms=5.643086
- tenferro-fft-executor-cached: FftExecutor reused across warmups and measured runs; operations_per_sample=1; median_batch_ms=5.656070
- tenferro-fft-executor-cached: FftExecutor reused across warmups and measured runs; operations_per_sample=1; median_batch_ms=5.678382
- tenferro-fft-executor-cached: FftExecutor reused across warmups and measured runs; operations_per_sample=1; median_batch_ms=5.717826
- tenferro-fft-executor-cached: FftExecutor reused across warmups and measured runs; operations_per_sample=1; median_batch_ms=6.042214
- tenferro-fft-immediate: API includes per-call planning or session entry; use shared cached executor for short operation timing
- tenferro-fft-read: API includes per-call planning or session entry; use shared cached executor for short operation timing
- tenferro-fft-trace: TracedTensorFftExt graph compiled once; compiled program reused across runs; operations_per_sample=1; median_batch_ms=1.748627
- tenferro-fft-trace: TracedTensorFftExt graph compiled once; compiled program reused across runs; operations_per_sample=1; median_batch_ms=1.763545
- tenferro-fft-trace: TracedTensorFftExt graph compiled once; compiled program reused across runs; operations_per_sample=1; median_batch_ms=1.765679
- tenferro-fft-trace: TracedTensorFftExt graph compiled once; compiled program reused across runs; operations_per_sample=1; median_batch_ms=1.769596
- tenferro-fft-trace: TracedTensorFftExt graph compiled once; compiled program reused across runs; operations_per_sample=1; median_batch_ms=1.797829
- tenferro-fft-trace: TracedTensorFftExt graph compiled once; compiled program reused across runs; operations_per_sample=1; median_batch_ms=1.828647
- tenferro-fft-trace: TracedTensorFftExt graph compiled once; compiled program reused across runs; operations_per_sample=1; median_batch_ms=2.935361
- tenferro-fft-trace: TracedTensorFftExt graph compiled once; compiled program reused across runs; operations_per_sample=1; median_batch_ms=2.974565
- tenferro-fft-trace: TracedTensorFftExt graph compiled once; compiled program reused across runs; operations_per_sample=1; median_batch_ms=2.980105
- tenferro-fft-trace: TracedTensorFftExt graph compiled once; compiled program reused across runs; operations_per_sample=1; median_batch_ms=2.983501
- tenferro-fft-trace: TracedTensorFftExt graph compiled once; compiled program reused across runs; operations_per_sample=1; median_batch_ms=3.040047
- tenferro-fft-trace: TracedTensorFftExt graph compiled once; compiled program reused across runs; operations_per_sample=1; median_batch_ms=3.045718
- tenferro-fft-trace: TracedTensorFftExt graph compiled once; compiled program reused across runs; operations_per_sample=1; median_batch_ms=3.047392
- tenferro-fft-trace: TracedTensorFftExt graph compiled once; compiled program reused across runs; operations_per_sample=1; median_batch_ms=3.054896
- tenferro-fft-trace: TracedTensorFftExt graph compiled once; compiled program reused across runs; operations_per_sample=1; median_batch_ms=3.056017
- tenferro-fft-trace: TracedTensorFftExt graph compiled once; compiled program reused across runs; operations_per_sample=1; median_batch_ms=3.058713
- tenferro-fft-trace: TracedTensorFftExt graph compiled once; compiled program reused across runs; operations_per_sample=1; median_batch_ms=3.115649
- tenferro-fft-trace: TracedTensorFftExt graph compiled once; compiled program reused across runs; operations_per_sample=1; median_batch_ms=3.341653
- tenferro-fft-trace: TracedTensorFftExt graph compiled once; compiled program reused across runs; operations_per_sample=1; median_batch_ms=5.584466
- tenferro-fft-trace: TracedTensorFftExt graph compiled once; compiled program reused across runs; operations_per_sample=1; median_batch_ms=5.620483
- tenferro-fft-trace: TracedTensorFftExt graph compiled once; compiled program reused across runs; operations_per_sample=1; median_batch_ms=5.668254
- tenferro-fft-trace: TracedTensorFftExt graph compiled once; compiled program reused across runs; operations_per_sample=1; median_batch_ms=5.686798
- tenferro-fft-trace: TracedTensorFftExt graph compiled once; compiled program reused across runs; operations_per_sample=1; median_batch_ms=5.722264
- tenferro-fft-trace: TracedTensorFftExt graph compiled once; compiled program reused across runs; operations_per_sample=1; median_batch_ms=5.729257
