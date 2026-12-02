# CPU sampled-einsum suite (`cpu/sampled_einsum`)

The 30-qubit, 14-cycle Sycamore circuit from
[`Fanerst/sampled-einsum`](https://github.com/Fanerst/sampled-einsum) (`data/n30m14`),
evaluated as one sampled einsum

```text
Y[s] = T[σ_s],   T = einsum(network),   s = 0, …, n − 1
```

without forming the full contraction `T`. This is the workload of
tenferro-rs#2675 and the case that tracks tenferro-rs#2850.

## Fixture

`data/instances/sampled_einsum/n30m14/` vendors the exporter's own export
(commit `c482b79`, Apache-2.0): `network.json` (224 inputs, 388 labels, the
223-pair path, 1000 bitstrings and the dense reference amplitudes),
`tensors.bin` and `export.log`. The README there records the SHA-256 of each
file. Nothing is generated at run time, so a row is comparable with the
upstream measurements of the same export.

## Runner

`scripts/run_sampled_einsum.sh [threads…]` (default `1 16`) builds
`benchmark_cpu_sampled_einsum` and runs, sequentially, one fresh process per
thread count:

- `n30m14_b10_c64` at every requested thread count, 1 warmup + 3 runs;
- `n30m14_b100_c64` at 16 threads only, 1 warmup + 1 run (~7 min on the
  reference host).

Each process loads the fixture, builds the operands (complex64 from the
export's complex128 blocks), prepares the plan outside the clock and times
`SampledEinsumPlan::execute`. Amplitudes are checked against the exporter's
dense reference before any sample is timed.

The spec is `EinsumSubscripts` (integer labels): the circuit has 388 labels,
more than text notation can name. The exporter's path is SSA (step `k` produces
node `n_inputs + k`), so the runner maps it onto the positions
`EinsumOptimize::Path` takes.

## Columns

| column | meaning |
|---|---|
| seconds | median of the timed executions |
| s/sample | seconds divided by the bitstring count |
| planned peak | the plan's live-temporary high-water mark (`report().peak_elements`) |
| RSS | the process high-water mark (`VmHWM`) |
| fidelity | `|⟨ref|Y⟩|² / (‖ref‖²‖Y‖²)` against the export's reference |

Peak memory is the point of this workload: the plan holds about 16 GiB of live
temporaries even at 10 bitstrings.

## Why 1000 bitstrings is missing

The upstream measurement point is 1000 bitstrings; the prototype ran it in 88 s
at 16 threads (tenferro-rs worklog `2026-11-28-cpu-plan-cache-bound-2742`). The
ported v0 executor measured about 4.2 s per sample at 16 threads on the
reference host — roughly 48x slower — so 1000 bitstrings would be hours per
run. tenferro-rs#2850 tracks that gap; the suite adds the row when it moves.

## Not in the nightly

Like `cpu/permutation` and `cpu/elementwise`, this is a standalone entry point:
one 10-bitstring run is ~40 s at 16 threads, so it is not wired into
`scripts/run_all.sh`. Run it explicitly.
