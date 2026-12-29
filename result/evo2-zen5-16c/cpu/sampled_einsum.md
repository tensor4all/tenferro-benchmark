# CPU Sampled Einsum (n30m14)

- Suite: `cpu/sampled_einsum`
- Collected at: `2026-12-29T04:29:18.723932+00:00`
- tenferro-rs: `99666418ed3522d8b4369101ccf3826fdb006a39`

## CPU Information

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

The workload is the 30-qubit, 14-cycle Sycamore circuit exported by `Fanerst/sampled-einsum` (`data/n30m14`), evaluated as one sampled einsum: `Y[s] = T[sigma_s]` without forming `T`. The fixture is the exporter's own export, vendored with its SHA-256 in `data/instances/sampled_einsum/n30m14/`. The plan is prepared outside the clock and `SampledEinsumPlan::execute` is timed; amplitudes are checked against the export's dense reference.

| threads | case | path | circuit | bitstrings | steps | seconds | s/sample | planned/executed peak (GiB) | gathered rows / chunks | RSS (GiB) | fidelity |
|---:|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `n30m14_b10_c64` | gather | 30q × 14c | 10 | 223 (11 pair); #123 dense 1.07G out 1.37e+11 madds rows 1 | 42.12 | 4.212 | 16.00 / 16.00 | 108 / 23 | 17.40 | 0.9999999996 |
| 16 | `n30m14_b10_c64` | gather | 30q × 14c | 10 | 223 (11 pair); #123 dense 1.07G out 1.37e+11 madds rows 1 | 4.70 | 0.470 | 16.00 / 16.00 | 108 / 23 | 17.45 | 0.9999999996 |
| 16 | `n30m14_b100_c64` | gather | 30q × 14c | 100 | 223 (6 pair); #123 dense 1.07G out 1.37e+11 madds rows 1 | 71.54 | 0.715 | 24.00 / 24.00 | 314 / 52 | 21.94 | 0.9999999997 |

`planned/executed peak` is the plan's live-temporary high-water mark (`report().peak_elements`) next to what the executor actually held (`execute_with_stats().peak_elements`); `RSS` is the process high-water mark (Linux `VmHWM`). `steps` is the planned step count with its pair steps, then the dominant step (the most multiply-adds): its index, kind, output elements, multiply-adds and row count, and its chunk count when it is a `pairs` step. `gathered rows / chunks` is `execute_with_stats().gathered_rows` next to `execute_with_stats().chunks`: the gathered-rows counter is what tells a `gather_free` (v1) row from a `gather` one — a v1 row is only v1 when it reports zero gathered rows on a workload v0 gathers. The 1000-bitstring rows and the `gather_free` (v1) rows are declared in `benchmarks/cpu/sampled_einsum.yaml` with a reason and are not collected: 1000 bitstrings is hours per run at the ported v0 executor's rate (tenferro-rs#2850), and the gather-free path has no public selector at the tenferro-rs pin.
