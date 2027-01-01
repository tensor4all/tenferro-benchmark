# p420.1 — evo2 tenferro-ops CPU overhead gate (ops + contraction) for tenferro-rs at 0edec2ca

Quiet-host evo2 measurement of the two tenferro-ops CPU-overhead closing gates
(`ops_cpu_overhead_gate` and `contraction_cpu_overhead_gate`) for
`tensor4all/tenferro-rs` at T12 closing head `0edec2ca`, compared with
`1b426e72`. Ten separate process launches per arm, alternating BEFORE and
AFTER, for each suite.

- **BEFORE (40-hex):** `1b426e72cb051c60ce54fc140260c2ec1cdd2e23` — revision
  role `previous_head`; ops binary `ops_cpu_overhead_gate-before` SHA-256
  `302e97f3492d2d0b52af5b5d1fb9e719b6560b9cc54fa195f3ba0140c27f69a1`,
  contraction binary `contraction_cpu_overhead_gate-before` SHA-256
  `1016f9ba0ad2cf9894ce1b112350592917e59b1055c2f02179679e0830bd980c`.
- **AFTER (40-hex):** `0edec2cab3abc6dd0b389f2231221c32a8b64c69` — revision
  role `pr_head`; ops binary `ops_cpu_overhead_gate-after` SHA-256
  `0f4824a8c643534e7efbfad0d6a9791b4b176b46bc5a4fae2c508d3cb48ac898`,
  contraction binary `contraction_cpu_overhead_gate-after` SHA-256
  `9fc4f80119371c94d606a0ec66a969c52721b0970c55c1dd844dbd09aa84f71f`.
  All four binaries were built in Slurm job 10715 (see
  `build-provenance.tsv` and `logs/build.10715.log`).
- **Suite sources:** `crates/tenferro-ops/examples/ops_cpu_overhead_gate.rs`
  SHA-256 `1ea3d9a5bfee57e0ab278d77d44a7d7c3db6ca966d8ebba0308951a72a61e7e3`
  and `crates/tenferro-ops/examples/contraction_cpu_overhead_gate.rs` SHA-256
  `866c8c6c66a41751681dca4eadaefc206bbc73a966149734931d0f05a25ef843` at both
  revisions.
- **Toolchain:** `rustc 1.100.1 (20ddd0171 2026-11-25)`, `cargo 1.100.1
  (3acc79c0c 2026-11-05)`.
- **Host:** `EVO-X2` (AMD RYZEN AI MAX+ 395 w/ Radeon 8060S), `nproc` 16,
  `nproc_all` 16, allocated CPUs 0-15, measured CPU 0, observer CPU 8,
  governor `performance`, boost `0`, `scaling_max_freq` 3000000 (3.0 GHz
  cap), Slurm partition `perf`, `--exclusive`, 16 CPUs, 29000M. Across the
  80 launch rows CPU MHz medians are 2960.8–2984.6; per-row minima are
  2000.0–2984.0 (four `neg n=1024` rows sampled a single 2.0 GHz dip; all row
  medians are near 2.98 GHz).
- **Slurm jobs:** all COMPLETED, exit 0:0, confirmed in `jobcomp.log` and
  `events.log`. Build 10715 (`A-p420.1-ops-build`, Nice 13000, TimeLimit
  00:30:00, 11:39:04–11:43:41 JST, runtime 00:04:37); ops launches 10716
  (`A-p420.1-ops-launches`, Nice 11000, TimeLimit 00:10:00, 11:43:41–11:44:45
  JST, runtime 00:01:04, `afterok:10715`); contraction launches 10717
  (`A-p420.1-contraction-launches`, Nice 11000, TimeLimit 00:10:00,
  11:44:46–11:45:50 JST, runtime 00:01:04, `afterok:10715,afterany:10716`).
  Wall-clock times in this README are JST; `meta.txt` timestamps are UTC.
- **Data folder on evo2:** `~/work/p420.1-ops-overhead-gate/`.

## Gate criterion and results

Per-call overhead = median of 30 paired block differences (`ours - bare`)
against the bare arm in the same binary, one process, one thread, release
build, baseline target features, pinned to one allocated CPU. A/A control
requires median absolute paired difference <= `max(5 ns, 10% of bare median)`
or the result is `INVALID`; `INVALID` is never `PASS`.

- ops unary `neg n=4`: absolute gate limit 60 ns.
- contraction `matmul n=2`: absolute gate limit 60 ns.
- ops `neg n=64` and `neg n=1024`: report-only.

All 80 launch rows are valid (A/A control within limit). The gate rows are
`FAIL` in 10/10 launches for both arms in both suites.

| suite | row | arm | launches | ours med ns | bare med ns | diff med ns | diff min ns | diff max ns | PASS | FAIL | INVALID | MHz med/min |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ops | neg n=4 | BEFORE | 10 | 242.7 | 63.9 | 179.8 | 169.3 | 197.4 | 0 | 10 | 0 | 2982.0/2966.6 |
| ops | neg n=64 | BEFORE | 10 | 270.4 | 73.8 | 196.6 | 189.1 | 215.2 | 0 | 0 | 0 | 2981.6/2964.2 |
| ops | neg n=1024 | BEFORE | 10 | 716.7 | 155.8 | 559.8 | 532.0 | 580.0 | 0 | 0 | 0 | 2981.8/2960.8 |
| contraction | matmul n=2 | BEFORE | 10 | 534.8 | 126.2 | 408.3 | 403.7 | 412.5 | 0 | 10 | 0 | 2981.5/2974.8 |
| ops | neg n=4 | AFTER | 10 | 244.4 | 63.8 | 178.3 | 168.1 | 189.4 | 0 | 10 | 0 | 2982.2/2964.6 |
| ops | neg n=64 | AFTER | 10 | 270.6 | 72.7 | 193.8 | 187.5 | 208.2 | 0 | 0 | 0 | 2981.9/2966.2 |
| ops | neg n=1024 | AFTER | 10 | 710.5 | 155.0 | 548.8 | 528.5 | 574.0 | 0 | 0 | 0 | 2982.4/2961.4 |
| contraction | matmul n=2 | AFTER | 10 | 483.8 | 128.4 | 355.4 | 342.1 | 357.1 | 0 | 10 | 0 | 2981.5/2975.3 |

Median diff per gate case: ops `neg n=4` is 179.8 ns BEFORE and 178.3 ns AFTER
(limit 60 ns, FAIL both); contraction `matmul n=2` is 408.3 ns BEFORE and
355.4 ns AFTER (limit 60 ns, FAIL both). AFTER lowers the contraction diff by
52.9 ns (~13.0%) and the ops `neg n=4` diff by 1.5 ns (~0.8%), but both gate
rows remain far above 60 ns in every launch. Report-only rows also move
slightly lower AFTER (`neg n=64`: 196.6 → 193.8 ns; `neg n=1024`: 559.8 →
548.8 ns). The table above is also in `table.md`.

## Files

`rows.tsv` has all 80 launch rows (2 suites × 2 arms × 10 launches; ops
contributes `neg n=4`, `neg n=64`, `neg n=1024` and contraction contributes
`matmul n=2`) with the full recorder columns; `rows.csv` is the same data in
CSV and `table.md` is the harvest table. Raw per-launch records are in
`results/{ops,contraction}-launches-{10716,10717}/{before,after}/launch-1` …
`launch-10` (each with `meta.txt`, `freq.txt`, `raw.log`, `rows.tsv`,
`rows.csv`) plus `summary.tsv`, `launches-diff.tsv` and `summary-arms.tsv`.
Job stdout logs are in `logs/` with the local work-directory path prefix
replaced by `~/work/...`; the Slurm job table is `jobs.tsv`, build provenance
is `build-provenance.tsv`, and job status lines are in `events.log`. Scripts
are in `scripts/` (`build.sbatch`, `launch_ops.sbatch`,
`launch_contraction.sbatch`, `run_cell.py`, `summarize.py`,
`summarize_arms.py`, `harvest.py`, and the harness helpers under
`scripts/harness/`). `meta.txt` files keep every recorder field except
`binary_path`, which is omitted; `binary_sha256` is retained. No binaries are
included.
