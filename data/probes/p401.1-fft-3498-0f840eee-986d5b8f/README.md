# p401.1 — evo2 FFT `cpu_overhead_gate` for tenferro-rs#3498

Quiet-host evo2 paired measurement of the FFT `cpu_overhead_gate` example
(`crates/tenferro-one-route-fft/examples/cpu_overhead_gate.rs`) for
`tensor4all/tenferro-rs#3498`, BEFORE = PR base (`pr_base`) vs AFTER = PR head
(`pr_head`), 2 independent rounds per side.

## Revisions (full 40-hex)

- **BEFORE (`pr_base`):** `0f840eee3eee9ed93be43c306695b778ff4817eb`
- **AFTER (`pr_head`):** `986d5b8fb3afb53e5e767a32a2b1d9c305fe14cb`

### Head drift note

`tensor4all/tenferro-rs#3498` merged at `2026-12-31T08:08:12Z`. The measured
AFTER revision `986d5b8fb3afb53e5e767a32a2b1d9c305fe14cb` is **2 commits behind
the final PR head** `01e3f280` (merge commit
`cbe1f5d5c79abb7ed079a1601263c63abc265222`). These rows measure the head that
was submitted to the gate, not the final merge commit.

## Host and measurement conditions

- **Host:** `EVO-X2` (AMD Ryzen AI MAX+ 395), `nproc=16`, `nproc_all=16`.
- **Slurm:** partition `perf`, `--exclusive`.
- **Power / frequency:** `boost=0`, `governor=performance`,
  `scaling_max_freq=3000000` recorded on every row; per-row `mhz_median`
  range `2967.3–2974.2 MHz`, `mhz_min` range `2956.8–2966.2 MHz` (6–19
  samples per row).
- **Toolchain:** `rustc 1.100.1 (20ddd0171 2026-11-25)`,
  `cargo 1.100.1 (3acc79c0c 2026-11-05)`, release build, baseline target
  features, no `target-cpu` override, pinned to one allocated CPU (`taskset`).
- **Example source SHA-256 (both pins):**
  `a041dc30ead97b079a30eeddd02f15d7e67f9aaae7203caeaa2dccb5b1232813`.
- **Protocol:** one process, one thread; lengths `n = 4, 64, 1024` with
  `reps = 2000, 300, 20`; 30 balanced blocks per length (AB/BA alternating);
  diff = median of 30 paired per-call differences (`ours - bare`); A/A control
  limit `max(5 ns, 10% of bare median)`; gate at `n = 4` is diff <= 60 ns;
  `n = 64, 1024` are report-only. One cell runs the example once for all three
  lengths; 2 rounds per side (`r1`, `r2`).

## Jobs

| kind | cell | job_id | dependency | time_limit | state | exit |
| --- | --- | ---: | --- | --- | --- | --- |
| build | before | 10372 | afterany:10371 | 00:30:00 | COMPLETED | 0:0 |
| build | after | 10373 | afterany:10371 | 00:30:00 | COMPLETED | 0:0 |
| cell | before-r1 | 10374 | afterok:10372 | 00:10:00 | COMPLETED | 0:0 |
| cell | after-r1 | 10375 | afterok:10373,afterany:10374 | 00:10:00 | COMPLETED | 0:0 |
| cell | before-r2 | 10376 | afterok:10372,afterany:10375 | 00:10:00 | COMPLETED | 0:0 |
| cell | after-r2 | 10377 | afterok:10373,afterany:10376 | 00:10:00 | COMPLETED | 0:0 |

All six jobs exited `0:0` (`events.log`, `jobs.tsv`).

## Row counts

- **12 data rows** in `rows.tsv` and `rows.csv`: 2 sides × 2 rounds × 3 lengths.
- All 12 rows are A/A-valid (`valid=true`).

## Gate result

The `n = 4` gate (`limit 60 ns`) **FAILS on both sides and both rounds**:
BEFORE diff 218.27 ns (r1) / 223.12 ns (r2); AFTER diff 195.36 ns (r1) /
217.95 ns (r2). The `n = 64` and `n = 1024` rows are `REPORT` only.

## Results

Ratio = AFTER / BEFORE on `diff_median_ns` (`ours - bare`); `< 1` means AFTER
has lower overhead (gain).

| round | n | BEFORE diff ns | AFTER diff ns | ratio after/before | gate |
| --- | ---: | ---: | ---: | ---: | --- |
| r1 | 4 | 218.27 | 195.36 | 0.8950 | FAIL |
| r1 | 64 | 245.49 | 194.16 | 0.7909 | REPORT |
| r1 | 1024 | 272.55 | 272.95 | 1.0015 | REPORT |
| r2 | 4 | 223.12 | 217.95 | 0.9768 | FAIL |
| r2 | 64 | 245.23 | 212.69 | 0.8673 | REPORT |
| r2 | 1024 | 288.95 | 251.50 | 0.8704 | REPORT |

## Files

- `rows.tsv` — 12 harvested data rows.
- `rows.csv` — same 12 rows in CSV.
- `table.md` — full harvested table with revisions, per-row `ours`/`bare`/`diff`
  ns, A/A control, allocation counts, MHz, and gate.
- `jobs.tsv` — the six Slurm job ids with dependencies, time limits, states and
  exits.
- `events.log` — job exit events log.
