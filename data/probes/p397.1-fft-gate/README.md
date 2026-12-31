# p397.1 — evo2 FFT cpu_overhead_gate for tenferro-rs#3495

Quiet-host evo2 measurement of the FFT CPU-overhead gate for
`tensor4all/tenferro-rs#3495` (stage-2 one-route redesign).

- **BEFORE (40-hex):** `0c0b27b9d1d02e70d0c32d064dc39daacdfd3366` — PR base
  (`redesign/one-route`), revision role `pr_base`.
- **AFTER (40-hex):** `b79176437c355ea4b7371c24aed476cee292b88e` — PR #3495 head
  (`one-route/stage2-t2-cpu-execution`), revision role `pr_head_approved`.
- **Suite:** `crates/tenferro-one-route-fft/examples/cpu_overhead_gate.rs` in
  `tensor4all/tenferro-rs`; SHA-256 at both pins
  `a041dc30ead97b079a30eeddd02f15d7e67f9aaae7203caeaa2dccb5b1232813`
  (the example source is byte-identical at the two pins).
- **Host:** `EVO-X2` (Ryzen AI MAX+ 395), `nproc` 16, governor `performance`,
  boost `0`, Slurm partition `perf`, `--exclusive`, 16 CPUs, 29000M.
- **Slurm job ids:** builds 10285, 10286; cells 10287, 10288, 10289, 10290
  (all COMPLETED, exit 0). Chain: 10285 (build AFTER) -> 10287 (after-r1),
  10289 (after-r2); 10286 (build BEFORE) -> 10288 (before-r1), 10290 (before-r2).
- **Data folder on evo2:** `/home/shinaoka/work/p397.1-fft-gate/`.

## Swapped job/log names

The job names were submitted with BEFORE/AFTER exchanged and corrected while
the jobs were still pending, but the stdout log names stayed swapped relative
to the corrected names: 10285 logs to `logs/build-before.10285.log` (actually
build AFTER), 10286 to `logs/build-after.10286.log` (actually build BEFORE);
likewise 10287/10289 logs carry `before-*` names for AFTER runs and
10288/10290 carry `after-*` names for BEFORE runs. The side is determined only
by `revision_role` in each cell's `meta.txt` (`pr_base` -> BEFORE,
`pr_head_approved` -> AFTER), never by job name or log name; `harvest.py` maps
rows by `revision_role`. The legacy cell directory names `before-r*`/`after-r*`
are kept as directory names only.

## Gate criterion and result

The example measures the C64 C2C FFT CPU overhead against bare `rustfft`:
per-call overhead = median of 30 paired block differences (`ours - bare`), at
lengths `n = 4, 64, 1024` (`reps = 2000, 300, 20`), one process, one thread,
release build, baseline target features, pinned to one allocated CPU. A/A
control requires median absolute paired difference <= `max(5 ns, 10% of bare
median)` or the result is `INVALID`.

- Gate (at `n = 4`): median(`ours - bare`) <= 60 ns.
- Result: **PASS, no change**. BEFORE `n = 4` overhead 55.90 ns (r1) and
  55.93 ns (r2); AFTER 56.21 ns (r1) and 55.62 ns (r2); ratio AFTER/BEFORE
  = 1.0055 (r1) and 0.9945 (r2). Both sides and all rounds valid; `n = 64`
  and `n = 1024` are report-only.

Per-size harvested results (overhead = `ours - bare`, median ns):

| side | revision_role | round | job | n | ours ns | bare ns | diff ns | A/A abs (limit) | valid | gate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | --- |
| BEFORE | pr_base | r1 | 10288 | 4 | 77.50 | 21.48 | 55.90 | 0.34 (5.00) | true | PASS |
| BEFORE | pr_base | r1 | 10288 | 64 | 142.30 | 97.83 | 44.40 | 0.20 (9.78) | true | REPORT |
| BEFORE | pr_base | r1 | 10288 | 1024 | 2029.95 | 2037.95 | -12.00 | 4.00 (203.80) | true | REPORT |
| BEFORE | pr_base | r2 | 10290 | 4 | 77.46 | 21.52 | 55.93 | 0.34 (5.00) | true | PASS |
| BEFORE | pr_base | r2 | 10290 | 64 | 143.76 | 97.50 | 46.83 | 0.20 (9.75) | true | REPORT |
| BEFORE | pr_base | r2 | 10290 | 1024 | 2029.45 | 2046.90 | -11.05 | 8.55 (204.69) | true | REPORT |
| AFTER | pr_head_approved | r1 | 10287 | 4 | 77.89 | 21.55 | 56.21 | 0.34 (5.00) | true | PASS |
| AFTER | pr_head_approved | r1 | 10287 | 64 | 140.83 | 98.20 | 42.60 | 0.17 (9.82) | true | REPORT |
| AFTER | pr_head_approved | r1 | 10287 | 1024 | 2049.45 | 2052.95 | -1.05 | 2.00 (205.29) | true | REPORT |
| AFTER | pr_head_approved | r2 | 10289 | 4 | 77.15 | 21.53 | 55.62 | 0.33 (5.00) | true | PASS |
| AFTER | pr_head_approved | r2 | 10289 | 64 | 145.00 | 98.23 | 46.90 | 0.20 (9.82) | true | REPORT |
| AFTER | pr_head_approved | r2 | 10289 | 1024 | 2094.95 | 2049.45 | 47.55 | 3.05 (204.94) | true | REPORT |

`rows.tsv` has one row per side x round x size with columns
`side, revision_role, commit, round, size, ns, gate`, where `ns` is the
harvested `diff_median_ns` (`ours - bare`, the gate metric) and `gate` is
`PASS` at `n = 4` and `REPORT` at `n = 64, 1024`. Per-call allocations were
0.00 (ours) vs 1.00 (bare) in every row; median measured CPU MHz was
2963-2982 across cells. Raw per-cell records remain under
`/home/shinaoka/work/p397.1-fft-gate/results/` on evo2.
