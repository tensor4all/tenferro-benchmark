# CPU latency: eager per-op overhead, f32 [2,2] exp vs LibTorch C++

- Suite: `cpu/latency`
- Host: `EVO-X2` — AMD RYZEN AI MAX+ 395 w/ Radeon 8060S (`nproc=16`)
- Threads: [1, 8] (`at::set_num_threads`, tenferro thread budget recorded per run)
- Governor: `performance`; boost: **disabled** (recorded, not changed)
- tenferro-rs: `99666418ed3522d8b4369101ccf3826fdb006a39`
- Harness (`tenferro-benchmark`): `47ca37719f06c673a46a8f43f6b7cfe4cd7f9f11`
- LibTorch: `2.7.0+cpu` (build: `cpu`, archive: `libtorch-cxx11-abi-shared-with-deps-2.7.0+cpu.zip`, sha256: `76c93177bb7715024cc3f563778e3aa627b159f685d0cad1d54e334be8c188b4`)
- Raw run: `data/results/evo2-zen5-16c/cpu/latency/8685`

Fixed case from `tenferro-rs#2775/#2874/#3082`. Each sample is a chain of N forward `exp` calls on f32 `[2,2]`. `forward_direct_vs_inference` and `forward_eager_untracked` are forward-only (no backward pass exists); `forward_eager_tracked` measures tracked forward only, `forward_backward_eager_tracked` times the tracked chain, scalar sum and backward in one interval, and `backward` is the separate backward-only breakdown (10 ratio rows across threads 1 and 8). Per-op µs is the slope between N = 10 and N = 100. Inputs, engines, thread pools and eager runtimes stay outside the timer, as does graph construction for the backward-only diagnostic. Backends alternate inside the job for 3 rounds. Ratios are same-host only. N-exp f32 values overflow; validation checks one exp (and the one-op grad) on the fixed input.

The LibTorch inference-mode op call includes ATen dispatch and allocation; its ratio is end-to-end.

| tenferro-rs rev | arm | threads | tenferro µs/op | LibTorch C++ µs/op | tenferro / LibTorch | rounds |
|---|---|---:|---:|---:|---:|---:|
| `99666418ed3522d8b4369101ccf3826fdb006a39` | `forward_direct_vs_inference` | 1 | 0.586 | 0.604 | 0.970× | 3 |
| `99666418ed3522d8b4369101ccf3826fdb006a39` | `forward_direct_vs_inference` | 8 | 0.628 | 0.603 | 1.042× | 3 |
| `99666418ed3522d8b4369101ccf3826fdb006a39` | `forward_eager_untracked` | 1 | 0.761 | 0.712 | 1.069× | 3 |
| `99666418ed3522d8b4369101ccf3826fdb006a39` | `forward_eager_untracked` | 8 | 0.800 | 0.710 | 1.127× | 3 |
| `99666418ed3522d8b4369101ccf3826fdb006a39` | `forward_eager_tracked` | 1 | 2.717 | 1.319 | 2.060× | 3 |
| `99666418ed3522d8b4369101ccf3826fdb006a39` | `forward_eager_tracked` | 8 | 2.771 | 1.329 | 2.085× | 3 |
| `99666418ed3522d8b4369101ccf3826fdb006a39` | `forward_backward_eager_tracked` | 1 | 4.843 | 4.449 | 1.089× | 3 |
| `99666418ed3522d8b4369101ccf3826fdb006a39` | `forward_backward_eager_tracked` | 8 | 4.994 | 4.471 | 1.117× | 3 |

`99666418ed3522d8b4369101ccf3826fdb006a39` — Backward breakdown (not an arm), 1T: tenferro 2.407 µs/op, LibTorch C++ 2.935 µs/op, tenferro / LibTorch 0.820×. This backward-only slope is diagnostic and is not added to any arm.

`99666418ed3522d8b4369101ccf3826fdb006a39` — Backward breakdown (not an arm), 8T: tenferro 2.461 µs/op, LibTorch C++ 2.957 µs/op, tenferro / LibTorch 0.832×. This backward-only slope is diagnostic and is not added to any arm.

Verified subprocess `Cpus_allowed_list` (from `/proc/<pid>/status` before timing): 1T=`0`, 8T=`0-7`.

## Report-only ratio gates

The `tenferro-rs#2775` goal is `tenferro / LibTorch <= 1.0`. These rows are report-only and never fail the run.

| tenferro-rs rev | case | max ratio | measured ratio | status |
|---|---|---:|---:|---|
| `99666418ed3522d8b4369101ccf3826fdb006a39` | `forward_backward_eager_tracked_t1` | 1.00× | 1.09× | `above_target` |
| `99666418ed3522d8b4369101ccf3826fdb006a39` | `forward_backward_eager_tracked_t8` | 1.00× | 1.12× | `above_target` |
| `99666418ed3522d8b4369101ccf3826fdb006a39` | `forward_direct_vs_inference_t1` | 1.00× | 0.97× | `met` |
| `99666418ed3522d8b4369101ccf3826fdb006a39` | `forward_direct_vs_inference_t8` | 1.00× | 1.04× | `above_target` |
| `99666418ed3522d8b4369101ccf3826fdb006a39` | `forward_eager_tracked_t1` | 1.00× | 2.06× | `above_target` |
| `99666418ed3522d8b4369101ccf3826fdb006a39` | `forward_eager_tracked_t8` | 1.00× | 2.09× | `above_target` |
| `99666418ed3522d8b4369101ccf3826fdb006a39` | `forward_eager_untracked_t1` | 1.00× | 1.07× | `above_target` |
| `99666418ed3522d8b4369101ccf3826fdb006a39` | `forward_eager_untracked_t8` | 1.00× | 1.13× | `above_target` |

## Observed CPU MHz after subprocess

`/proc/cpuinfo` `cpu MHz` read after each subprocess for all allocated CPUs (recorded, not during timing).

| threads | records | measured CPUs | measured min / median / max MHz | observer min / median / max MHz |
|---:|---:|---|---|---|
| 1 | 60 | `[0]` | 2978.7 / 2982.0 / 2984.8 | 2000.0 / 2000.0 / 2991.8 |
| 8 | 60 | `[0, 1, 2, 3, 4, 5, 6, 7]` | 2000.0 / 2000.0 / 2986.7 | 2000.0 / 2000.0 / 2990.7 |

Offline active-only check: threshold **2,850,000 kHz**. Exact 2,000,000 kHz (`scaling_min_freq`) readings in the raw thread and backend rows are treated as idle inspection samples, not failures. The count can vary per subprocess. This is a post-exit inference, not an in-timer clock measurement.

| threads | active readings | excluded idle readings | active min / median / max MHz | status |
|---:|---:|---:|---|---|
| 1 | 60 | 0 | 2978.7 / 2982.0 / 2984.8 | pass |
| 8 | 191 | 289 | 2937.1 / 2966.0 / 2986.7 | pass |

## Per-N medians (ns per chain)

| tenferro-rs rev | arm | threads | backend | N=10 | N=100 |
|---|---|---:|---|---:|---:|
| `99666418ed3522d8b4369101ccf3826fdb006a39` | `forward_direct_vs_inference` | 1 | `tenferro-rs` | 10568.4 | 63147.8 |
| `99666418ed3522d8b4369101ccf3826fdb006a39` | `forward_direct_vs_inference` | 1 | `libtorch-cpp` | 6323.4 | 60679.4 |
| `99666418ed3522d8b4369101ccf3826fdb006a39` | `forward_direct_vs_inference` | 8 | `tenferro-rs` | 10993.7 | 67335.2 |
| `99666418ed3522d8b4369101ccf3826fdb006a39` | `forward_direct_vs_inference` | 8 | `libtorch-cpp` | 6237.5 | 60494.8 |
| `99666418ed3522d8b4369101ccf3826fdb006a39` | `forward_eager_untracked` | 1 | `tenferro-rs` | 12389.2 | 80834.1 |
| `99666418ed3522d8b4369101ccf3826fdb006a39` | `forward_eager_untracked` | 1 | `libtorch-cpp` | 7433.9 | 71496.1 |
| `99666418ed3522d8b4369101ccf3826fdb006a39` | `forward_eager_untracked` | 8 | `tenferro-rs` | 12802.1 | 84773.9 |
| `99666418ed3522d8b4369101ccf3826fdb006a39` | `forward_eager_untracked` | 8 | `libtorch-cpp` | 7450.5 | 71293.2 |
| `99666418ed3522d8b4369101ccf3826fdb006a39` | `forward_eager_tracked` | 1 | `tenferro-rs` | 23563.4 | 267932.6 |
| `99666418ed3522d8b4369101ccf3826fdb006a39` | `forward_eager_tracked` | 1 | `libtorch-cpp` | 13361.2 | 132051.2 |
| `99666418ed3522d8b4369101ccf3826fdb006a39` | `forward_eager_tracked` | 8 | `tenferro-rs` | 23911.8 | 273316.0 |
| `99666418ed3522d8b4369101ccf3826fdb006a39` | `forward_eager_tracked` | 8 | `libtorch-cpp` | 13328.8 | 132907.0 |
| `99666418ed3522d8b4369101ccf3826fdb006a39` | `forward_backward_eager_tracked` | 1 | `tenferro-rs` | 58291.0 | 494046.2 |
| `99666418ed3522d8b4369101ccf3826fdb006a39` | `forward_backward_eager_tracked` | 1 | `libtorch-cpp` | 54693.8 | 455098.4 |
| `99666418ed3522d8b4369101ccf3826fdb006a39` | `forward_backward_eager_tracked` | 8 | `tenferro-rs` | 59149.1 | 508374.6 |
| `99666418ed3522d8b4369101ccf3826fdb006a39` | `forward_backward_eager_tracked` | 8 | `libtorch-cpp` | 54675.4 | 456665.6 |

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
loadavg: 1.09 1.50 1.96 1/457 1681741
```
