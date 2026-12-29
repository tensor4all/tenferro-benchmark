# Sampled-einsum suites (`cpu/sampled_einsum`, `gpu/sampled_einsum`)

The 30-qubit, 14-cycle Sycamore circuit from
[`Fanerst/sampled-einsum`](https://github.com/Fanerst/sampled-einsum) (`data/n30m14`),
evaluated as one sampled einsum

```text
Y[s] = T[σ_s],   T = einsum(network),   s = 0, …, n − 1
```

without forming the full contraction `T`. This is the workload of
tenferro-rs#2675 and the case that tracks tenferro-rs#2850.

Two suites, because the host and the device are different problems:

| suite | file | rows recorded | rows declared only |
|---|---|---|---|
| `cpu/sampled_einsum` | `benchmarks/cpu/sampled_einsum.yaml` | `n30m14_b10_c64` (1, 16 threads), `n30m14_b100_c64` (16 threads) | `n30m14_b1000_c64`, `n30m14_b100_gather_free_c64`, `n30m14_b1000_gather_free_c64` |
| `gpu/sampled_einsum` | `benchmarks/gpu/sampled_einsum.yaml` | none yet | all four (`b100`/`b1000` × `gather`/`gather_free`) |

A **declared** row is part of the declaration and carries its `not_run_reason`;
the runner skips it (`status: declared`, `not_run_reason` in the
`sampled_einsum` block). It is a documented gap, not a measurement, and it never
appears on a page with a number.

## Fixture

`data/instances/sampled_einsum/n30m14/` vendors the exporter's own export
(commit `c482b79`, Apache-2.0): `network.json` (224 inputs, 388 labels, the
223-pair path, 1000 bitstrings and the dense reference amplitudes),
`tensors.bin` and `export.log`. The README there records the SHA-256 of each
file. Nothing is generated at run time, so a row is comparable with the
upstream measurements of the same export.

## What a row carries

The declaration states, per row: the circuit (`qubits: 30`, `cycles: 14`), the
bitstring count (`samples`), the step geometry (`steps`, `pair_steps`, and the
step with the most multiply-adds) and the executor path (`execution: gather` for
the v0 composition, `gather_free` for the v1 path). The recorded JSON repeats
the geometry from the run itself: `steps`, `pair_steps`, and the dominant step
the plan built (index, kind, row counts, output elements, flops), plus
`gathered_rows` and `chunks`.

The geometry is measured, not quoted: `benchmark_cpu_sampled_einsum --plan-only`
prepares the plan and prints its report without executing anything (planning
takes milliseconds, whereas execution is hours at 1000 bitstrings), and `tests/test_sampled_einsum_suite.py`
checks every declared row of both suites against it. That check needs the binary,
so the test builds the planner when it is missing (`cargo build --bin
benchmark_cpu_sampled_einsum`; the dev profile is enough because it is the plan
that is checked, not the speed, and `--plan-only` itself takes milliseconds),
and CI builds the same binary before the unittest step: about a minute and a
half cold, and the dev dependencies it builds are the ones that job's `cargo
test` steps then reuse. Only a machine without a Rust toolchain skips the check,
which is why "the declaration cannot drift" holds where it is asserted rather
than only after a local `cargo build --release`:

- 223 steps at every bitstring count (the path is fixed);
- **11** of them are pair steps at 10 bitstrings, **6** from 100 up;
- the dominant step by multiply-adds is the same dense step **123** (2^30 output
  elements, 1.37e11 multiply-adds) at every count, because its cost does not
  depend on the sample axis. A dominant step that is a pair step is written as
  `kind: pairs` with its chunk count beside it in `chunks`, which is what
  `schemas/benchmark-suite.schema.json` enumerates, so a recorded pair-dominant
  plan can be matched against its declaration;
- the memory the plan holds is `peak_gib_planned`: 16.0 GiB at 10 bitstrings and
  **24.0 GiB** at 100 and 1000 — the 21.89 GiB plan cache next to the 24 GiB
  bound the issue reports. The check compares that value too, and the GPU rows'
  `size_elements` against the plan's `peak_elements` (3.2e9 elements at 100 and
  1000, so the 2^31 of the 10-bitstring plan cannot be passed off as their
  working set).

The **gathered** side is tenferro-rs#2756's histogram at the 1000-bitstring
point, quoted as such: pair step **172** gathers **3.4e7 elements per pair over
423 pairs** (`m`=2^20, `k`=32, `n`=2). That is a different "dominant step" from
the one the plan ranks by multiply-adds, and the two are named separately on
purpose.

## The two paths

- `gather` — v0, the composition of existing operations: each pair step gathers
  its rows with `index_select` and contracts them as a batch, in chunks. At the
  1000-bitstring point that is **3.4e7 gathered elements per pair** on pair step
  172, over 423 pairs.
- `gather_free` — v1 of tenferro-rs#2675: the configuration axis is last, a row
  is one contiguous block, and each pair is one GEMM job that reads its rows in
  place. It is **not in tenferro-rs's public API at the pin** (`d87a554b`;
  tenferro-rs#2756 landed the plan and the counters, not a selectable path), so
  its rows are declared with that as their `not_run_reason`. The binary refuses
  `--params '{"execution":"gather_free"}'` rather than measuring a gather row
  under a gather-free label.

  The counter that decides whether a future row is really v1 is
  `execute_with_stats().gathered_rows`: it is zero when nothing was gathered,
  and a v1 row is only a v1 row when it reports zero on a workload v0 gathers.

## Runner

`scripts/run_sampled_einsum.sh [threads…]` (default `1 16`) builds
`benchmark_cpu_sampled_einsum` and runs, sequentially, one fresh process per
thread count. **The suite file decides what runs**: the script reads the
`recorded` rows out of `benchmarks/cpu/sampled_einsum.yaml` that declare the
requested thread count (`sampled_einsum.threads`), and prints every skipped
declared row with its reason, so a declaration that is not collected is visible
in the run log instead of silently absent. `BENCHMARK_SAMPLED_EINSUM_CASE=<case_id>`
restricts the selection to that recorded row, so one Slurm cell can collect one
row. On `evo2` the target profile is `evo2-zen5-16c` inside a Slurm allocation.

- `n30m14_b10_c64` at 1 and 16 threads, 1 warmup + 3 runs (~40 s at 16 threads
  on the reference host);
- `n30m14_b100_c64` at 16 threads, 1 warmup + 1 run (~7 min).

Each process loads the fixture, builds the operands (complex64 from the
export's complex128 blocks), prepares the plan outside the clock and times
`SampledEinsumPlan::execute_with_stats`. Amplitudes are checked against the
exporter's dense reference before any sample is timed.

The spec is `EinsumSubscripts` (integer labels): the circuit has 388 labels,
more than text notation can name. The exporter's path is SSA (step `k` produces
node `n_inputs + k`), so the runner maps it onto the positions
`EinsumOptimize::Path` takes.

### Thread counts the suite does not declare

Because the suite file is the only source of truth, a thread count it does not
declare records nothing, and that is deliberate:

- `./scripts/run_sampled_einsum.sh 8` still builds the release binary and writes
  `run.yaml` and `run_t8.yaml`, then executes no benchmark cases. Because the
  run produced no record, it exits 1 with `ERROR: cpu/sampled_einsum declares no
  recorded row at 8 threads` — the same failure as any other run that collected
  nothing. Before #602 the same command ran `n30m14_b10_c64` at 8 threads, which
  was a measurement the declaration did not name.
- `./scripts/run_sampled_einsum.sh 1 8` records the t1 rows, writes
  `run_t8.yaml`, prints `No recorded row is declared at 8 threads; nothing to
  run.` as a warning (after `suite_cases`'s `declared:` line on stderr names the
  thread counts the recorded rows do declare), and finishes: one requested width
  without a row is a skip, and only a run with no row at all is an error.

The documented usage is `1 16`, the two widths the suite declares.

## Columns

| column | meaning |
|---|---|
| path | `execution`: `gather` (v0) or `gather_free` (v1) |
| circuit | qubits × cycles |
| seconds | median of the timed executions |
| s/sample | seconds divided by the bitstring count |
| steps | planned step count, its pair steps, and the dominant step (most multiply-adds) with its row counts, its chunk count when it is a `pairs` step, its output elements and its multiply-adds |
| planned/executed peak | the plan's live-temporary high-water mark (`report().peak_elements`) next to what the executor held (`execute_with_stats().peak_elements`) |
| gathered rows / chunks | `execute_with_stats().gathered_rows` next to `execute_with_stats().chunks`: zero gathered rows is what makes a `gather_free` row really v1, and a v1 page that never showed the counter could not show that |
| RSS | the process high-water mark (`VmHWM`) |
| fidelity | `|⟨ref|Y⟩|² / (‖ref‖²‖Y‖²)` against the export's reference |

Peak memory is the point of this workload: the plan holds 16.0 GiB of live
temporaries at 10 bitstrings and 24.0 GiB at 100, which is why it is a column
rather than a sentence in a note.

## The GPU declaration

`benchmarks/gpu/sampled_einsum.yaml` declares the same circuit on a device: 100
and 1000 bitstrings on both paths, `steady_state_host_api_plus_device_sync`,
one warmup and three runs, the plan prepared outside the clock exactly as on the
host. Each row declares the plan's working set as its `size_elements`: 3.2e9
elements (24 GiB in c64) at 100 and 1000 bitstrings, the figure the host plan
holds there, which `tests/test_sampled_einsum_suite.py` re-checks against
`--plan-only` to within 1 %. The rows declare no `threads`: `sampled_einsum.threads`
is the host thread count a runner selects, and no runner reads it for a device
row, so a `[1]` there would read as a measurement setting that does nothing (the
schema says so on the key itself). **No row has been run on a device yet** —
tenferro-rs#2675's worklog lists CUDA as open (the executor is engine-generic and
uploads gather indices, but no GPU run happened) — so every row is `declared`
with `not run on a device yet` as its reason, and the suite declares
`verify: {mode: measure_only, reason: …}` instead of inventing a tolerance. The
first device run turns them into a correctness-and-speed pair: the fidelity
against the export's `artensor` amplitudes next to the time, which is what the
issue asks for.

The declaration is validated like every other GPU suite
(`scripts/validate_benchmark_suite.py`, and CI's suite-validation step), so it
cannot rot into an unparseable file; it simply has no numbers until a device
runs it.

## Why the records are thin

The upstream measurement point is 1000 bitstrings; the prototype ran it in 88 s
at 16 threads (tenferro-rs worklog `2026-11-28-cpu-plan-cache-bound-2742`). The
ported v0 executor measured about 4.2 s per sample at 16 threads on the
reference host — roughly 48x slower — so 1000 bitstrings would be ~2.4 hours per
(warmup, run). tenferro-rs#2850 tracks that gap; the row is declared now and is
collected when it moves.

## Not in the nightly

Like `cpu/permutation` and `cpu/elementwise`, `cpu/sampled_einsum` is a
standalone entry point: one 10-bitstring run is ~40 s at 16 threads, so it is
not wired into `scripts/run_all.sh`. Run it explicitly.
