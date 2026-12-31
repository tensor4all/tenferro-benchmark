# CPU latency: eager per-op overhead, f32 [2,2] exp vs LibTorch C++

- Suite: `cpu/latency`
- Host: `EVO-X2` — AMD RYZEN AI MAX+ 395 w/ Radeon 8060S (`nproc=16`)
- Threads: [1, 8] (`at::set_num_threads`, tenferro thread budget recorded per run)
- Governor: `performance`; boost: **disabled** (recorded, not changed)
- tenferro-rs: `a377cca1a6698cd8767038dd5b1476dd5ee4afe1`
- Harness (`tenferro-benchmark`): `f4baf7a9e53c614801e5d242bf509bc393c048d3`
- LibTorch: `2.7.0+cpu` (build: `cpu`, archive: `libtorch-cxx11-abi-shared-with-deps-2.7.0+cpu.zip`, sha256: `76c93177bb7715024cc3f563778e3aa627b159f685d0cad1d54e334be8c188b4`)
- Raw run: `~/work/tenferro-latency/data/results/evo2-zen5-16c/cpu/latency/3775`

Fixed case from `tenferro-rs#2775/#2874/#3082`. Each sample is a chain of N forward `exp` calls on f32 `[2,2]`. `forward_direct_vs_inference` and `forward_eager_untracked` are forward-only (no backward pass exists); `forward_eager_tracked` measures tracked forward only, `forward_backward_eager_tracked` times the tracked chain, scalar sum and backward in one interval, and `backward` is the separate backward-only breakdown (10 ratio rows across threads 1 and 8). Per-op µs is the slope between N = 10 and N = 100. Inputs, engines, thread pools and eager runtimes stay outside the timer, as does graph construction for the backward-only diagnostic. Backends alternate inside the job for 3 rounds. Ratios are same-host only. N-exp f32 values overflow; validation checks one exp (and the one-op grad) on the fixed input.

The LibTorch inference-mode op call includes ATen dispatch and allocation; its ratio is end-to-end.

| tenferro-rs rev | arm | threads | tenferro µs/op | LibTorch C++ µs/op | tenferro / LibTorch | rounds |
|---|---|---:|---:|---:|---:|---:|
| `a377cca1a6698cd8767038dd5b1476dd5ee4afe1` | `forward_direct_vs_inference` | 1 | 0.602 | 0.613 | 0.982× | 3 |
| `a377cca1a6698cd8767038dd5b1476dd5ee4afe1` | `forward_direct_vs_inference` | 8 | 0.638 | 0.612 | 1.042× | 3 |
| `a377cca1a6698cd8767038dd5b1476dd5ee4afe1` | `forward_eager_untracked` | 1 | 0.805 | 0.702 | 1.146× | 3 |
| `a377cca1a6698cd8767038dd5b1476dd5ee4afe1` | `forward_eager_untracked` | 8 | 0.837 | 0.701 | 1.194× | 3 |
| `a377cca1a6698cd8767038dd5b1476dd5ee4afe1` | `forward_eager_tracked` | 1 | 2.736 | 1.306 | 2.094× | 3 |
| `a377cca1a6698cd8767038dd5b1476dd5ee4afe1` | `forward_eager_tracked` | 8 | 2.777 | 1.315 | 2.112× | 3 |
| `a377cca1a6698cd8767038dd5b1476dd5ee4afe1` | `forward_backward_eager_tracked` | 1 | 4.877 | 4.354 | 1.120× | 3 |
| `a377cca1a6698cd8767038dd5b1476dd5ee4afe1` | `forward_backward_eager_tracked` | 8 | 4.974 | 4.364 | 1.140× | 3 |

`a377cca1a6698cd8767038dd5b1476dd5ee4afe1` — Backward breakdown (not an arm), 1T: tenferro 2.399 µs/op, LibTorch C++ 2.852 µs/op, tenferro / LibTorch 0.841×. This backward-only slope is diagnostic and is not added to any arm.

`a377cca1a6698cd8767038dd5b1476dd5ee4afe1` — Backward breakdown (not an arm), 8T: tenferro 2.468 µs/op, LibTorch C++ 2.850 µs/op, tenferro / LibTorch 0.866×. This backward-only slope is diagnostic and is not added to any arm.

Verified subprocess `Cpus_allowed_list` (from `/proc/<pid>/status` before timing): 1T=`0`, 8T=`0-7`.

## Report-only ratio gates

The `tenferro-rs#2775` goal is `tenferro / LibTorch <= 1.0`. These rows are report-only and never fail the run.

| tenferro-rs rev | case | max ratio | measured ratio | status |
|---|---|---:|---:|---|
| `a377cca1a6698cd8767038dd5b1476dd5ee4afe1` | `forward_backward_eager_tracked_t1` | 1.00× | 1.12× | `above_target` |
| `a377cca1a6698cd8767038dd5b1476dd5ee4afe1` | `forward_backward_eager_tracked_t8` | 1.00× | 1.14× | `above_target` |
| `a377cca1a6698cd8767038dd5b1476dd5ee4afe1` | `forward_direct_vs_inference_t1` | 1.00× | 0.98× | `met` |
| `a377cca1a6698cd8767038dd5b1476dd5ee4afe1` | `forward_direct_vs_inference_t8` | 1.00× | 1.04× | `above_target` |
| `a377cca1a6698cd8767038dd5b1476dd5ee4afe1` | `forward_eager_tracked_t1` | 1.00× | 2.09× | `above_target` |
| `a377cca1a6698cd8767038dd5b1476dd5ee4afe1` | `forward_eager_tracked_t8` | 1.00× | 2.11× | `above_target` |
| `a377cca1a6698cd8767038dd5b1476dd5ee4afe1` | `forward_eager_untracked_t1` | 1.00× | 1.15× | `above_target` |
| `a377cca1a6698cd8767038dd5b1476dd5ee4afe1` | `forward_eager_untracked_t8` | 1.00× | 1.19× | `above_target` |

## Observed CPU MHz after subprocess

`/proc/cpuinfo` `cpu MHz` read after each subprocess for all allocated CPUs (recorded, not during timing).

| threads | records | measured CPUs | measured min / median / max MHz | observer min / median / max MHz |
|---:|---:|---|---|---|
| 1 | 60 | `[0]` | 2974.6 / 2982.7 / 2987.2 | 2000.0 / 2000.0 / 2992.6 |
| 8 | 60 | `[0, 1, 2, 3, 4, 5, 6, 7]` | 2000.0 / 2000.0 / 2987.1 | 2000.0 / 2000.0 / 2993.4 |

## Per-N medians (ns per chain)

| tenferro-rs rev | arm | threads | backend | N=10 | N=100 |
|---|---|---:|---|---:|---:|
| `a377cca1a6698cd8767038dd5b1476dd5ee4afe1` | `forward_direct_vs_inference` | 1 | `tenferro-rs` | 10871.9 | 65081.0 |
| `a377cca1a6698cd8767038dd5b1476dd5ee4afe1` | `forward_direct_vs_inference` | 1 | `libtorch-cpp` | 6436.5 | 61619.0 |
| `a377cca1a6698cd8767038dd5b1476dd5ee4afe1` | `forward_direct_vs_inference` | 8 | `tenferro-rs` | 11096.7 | 68669.5 |
| `a377cca1a6698cd8767038dd5b1476dd5ee4afe1` | `forward_direct_vs_inference` | 8 | `libtorch-cpp` | 6354.1 | 61441.7 |
| `a377cca1a6698cd8767038dd5b1476dd5ee4afe1` | `forward_eager_untracked` | 1 | `tenferro-rs` | 12802.3 | 85119.5 |
| `a377cca1a6698cd8767038dd5b1476dd5ee4afe1` | `forward_eager_untracked` | 1 | `libtorch-cpp` | 7362.1 | 70557.6 |
| `a377cca1a6698cd8767038dd5b1476dd5ee4afe1` | `forward_eager_untracked` | 8 | `tenferro-rs` | 13130.6 | 88437.3 |
| `a377cca1a6698cd8767038dd5b1476dd5ee4afe1` | `forward_eager_untracked` | 8 | `libtorch-cpp` | 7373.2 | 70433.0 |
| `a377cca1a6698cd8767038dd5b1476dd5ee4afe1` | `forward_eager_tracked` | 1 | `tenferro-rs` | 23587.6 | 269816.4 |
| `a377cca1a6698cd8767038dd5b1476dd5ee4afe1` | `forward_eager_tracked` | 1 | `libtorch-cpp` | 13160.1 | 130742.2 |
| `a377cca1a6698cd8767038dd5b1476dd5ee4afe1` | `forward_eager_tracked` | 8 | `tenferro-rs` | 24168.9 | 274064.4 |
| `a377cca1a6698cd8767038dd5b1476dd5ee4afe1` | `forward_eager_tracked` | 8 | `libtorch-cpp` | 13251.5 | 131547.1 |
| `a377cca1a6698cd8767038dd5b1476dd5ee4afe1` | `forward_backward_eager_tracked` | 1 | `tenferro-rs` | 58261.1 | 497170.3 |
| `a377cca1a6698cd8767038dd5b1476dd5ee4afe1` | `forward_backward_eager_tracked` | 1 | `libtorch-cpp` | 52959.9 | 444781.7 |
| `a377cca1a6698cd8767038dd5b1476dd5ee4afe1` | `forward_backward_eager_tracked` | 8 | `tenferro-rs` | 59305.5 | 506910.2 |
| `a377cca1a6698cd8767038dd5b1476dd5ee4afe1` | `forward_backward_eager_tracked` | 8 | `libtorch-cpp` | 53666.9 | 445615.5 |

## Host state

```yaml
hostname: EVO-X2
platform: Linux-7.0.0-44-generic-x86_64-with-glibc2.39
cpu_model: AMD RYZEN AI MAX+ 395 w/ Radeon 8060S
logical_cpus: 16
affinity:
- 0
- 1
- 2
- 3
- 4
- 5
- 6
- 7
- 8
- 9
- 10
- 11
- 12
- 13
- 14
- 15
boot_id: 6664c5f0-1b7b-4499-b340-62e702004da3
scaling_governors:
- performance
scaling_drivers:
- amd-pstate-epp
boost: disabled
boost_source: /sys/devices/system/cpu/cpufreq/boost
cpuinfo_min_khz: '625000'
cpuinfo_max_khz: '3000000'
loadavg: 5.01 2.51 2.15 1/458 2241651
```
