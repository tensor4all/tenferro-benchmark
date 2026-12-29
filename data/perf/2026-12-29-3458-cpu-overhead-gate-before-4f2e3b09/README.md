4f2e3b095ca06c7408da52cfaca85aa80f549a4e

# Before rows for `tensor4all/tenferro-rs#3458` (`one-route/stage-1`) CPU overhead gate on evo2

- **Measured `before` revision (40-hex):** `4f2e3b095ca06c7408da52cfaca85aa80f549a4e`
  (head of `tensor4all/tenferro-rs` PR #3458 `one-route/stage-1` at the
  harness checkpoint; the PR head has since moved to `2d364c18148b8109ffc473ab1a11b7b6dfc10afa`).
- **Branch / main:** the branch at `4f2e3b09` does not contain `main`
  (`main` = `ed618c19c46289567f666af17cdf688dce73d639`; merge base
  `23b468cf9d7e10c94cc2a89dd681f758f70254e9`, branch ahead 14 / behind 4).
- **Scope:** before rows only; the after-run follows on the same harness after
  the author's five changes. No after rows are measured or recorded here.
- **Harness:** `crates/tenferro-one-route-fft/examples/cpu_overhead_gate.rs`
  at `4f2e3b09`, crate `tenferro-one-route-fft`, release build, baseline target
  features (no `target-cpu` override), one process, one thread (`taskset -c 0`),
  `bench_sha256=b84bc466c704447baca7d54b27df6188d38ffe0c49ba99b915d8679a67faad0f`.
  `Cargo.lock` hash `af3b1531c95b3eafdb4208eb155fec222f1fb84e02eec99203e8bf18f6d40c12`.
- **Benchmark record:** `tenferro-benchmark` main
  `59716b19e4136677fd0456aeff6b5b9ea7e97a9b`; scripts and the harness copy are
  in this directory.
- **Host / environment:** `EVO-X2` (`evo2`, AMD Ryzen AI MAX+ 395, Zen 5 /
  AVX-512), `nproc=16`, `nproc --all=16`, Slurm `partition=perf`
  (`--exclusive`, `afterok` build gate, `afterany` cell chain, each cell
  `<= 30 min`), `boost=0` (per-cpu, 16 CPUs; `whole_host=0`),
  `scaling_max_freq=3000000`, `governor=performance`, `rustc 1.100.1
  (20ddd0171 2026-11-25)` (`commit-hash=20ddd01716a87c0fcf06ae4752d85a4abc15bcdf`,
  LLVM 23.1.5), `cargo 1.100.1 (3acc79c0c 2026-11-05)`. Both cells passed the
  idle gate on their first attempt; active MHz of the measured CPU was
  `2973.9`–`2977.0` MHz across all six rows (`mhz_min` `2973.9`, no row below
  `2850 MHz`).
- **Cells:** two independent cells (`r1`, `r2`), each running the harness once
  for all three lengths (`n = 4, 64, 1024`), 30 balanced blocks per length
  (AB/BA alternating inside blocks), paired overhead = median of the 30 paired
  per-call differences, and allocation counts per call over 100 calls.
- **Slurm jobs:** build `9096` (`COMPLETED`, runtime `00:00:01`, reused the
  target from the first build job `9092` whose compilation took `2m14s`), cells
  `9097` (`before-r1`, runtime `00:00:03`, harness wall `0.054 s`) and `9098`
  (`before-r2`, runtime `00:00:04`, harness wall `0.054 s`), all on
  `partition=perf`, exit 0.
- **Discarded attempt:** jobs `9092` (build), `9093`/`9094` (cells) produced
  valid timings but the 0.2 s sampler did not land inside the ~50 ms harness
  run, leaving `mhz_* = 0.0` on every row. Raw results and logs are retained at
  `~/work/p350.1-3458-overhead/discarded-attempt1/` on `evo2`; the rows are not
  committed. The final cells use a high-rate sampler (`sampler.py`, pinned to
  core 15, sampling measured `cpu0` every ~0.5 ms).
- **Raw runs on evo2:** `~/work/p350.1-3458-overhead/results/before-r1-9097/`
  and `.../before-r2-9098/` retain `raw.log`, `freq.txt`, `meta.txt`, and the
  per-cell `rows.{tsv,csv}`; only the committed summaries, metadata, and
  scripts are copied here.

## Rows

Every row carries the full 40-hex revision, host, nproc, governor, boost, active
MHz (median/min over the measured `cpu0` during that length's window), and
Slurm job id.

| round | n | ours med ns | bare med ns | paired diff ns | A/A med abs ns | allocs ours/bare | MHz med/min | gate | job |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| r1 | 4 | 551.30 | 19.50 | 531.63 | 0.45 | 8.00/1.00 | 2976.9/2974.9 | FAIL | 9097 |
| r2 | 4 | 546.19 | 19.11 | 526.83 | 0.55 | 8.00/1.00 | 2977.0/2976.2 | FAIL | 9098 |
| r1 | 64 | 620.05 | 95.33 | 523.95 | 0.23 | 8.00/1.00 | 2974.8/2973.9 | REPORT | 9097 |
| r2 | 64 | 613.68 | 96.06 | 517.75 | 0.27 | 8.00/1.00 | 2976.5/2975.3 | REPORT | 9098 |
| r1 | 1024 | 2596.40 | 1956.95 | 640.45 | 2.45 | 8.00/1.00 | 2975.2/2974.6 | REPORT | 9097 |
| r2 | 1024 | 2581.90 | 1971.95 | 610.45 | 4.50 | 8.00/1.00 | 2976.3/2975.4 | REPORT | 9098 |

- **Gate at `n = 4` (limit 60 ns): FAIL.** Paired overhead is `531.63 ns`
  (`r1`) and `526.83 ns` (`r2`), with `ours_alloc_per_call=8.00` vs
  `bare_alloc_per_call=1.00` at every length.
- **All A/A controls valid:** `valid=true` on all six rows (max A/A median
  absolute difference `4.50 ns` vs limit `197.20 ns`).
- **Other lengths (report-only):** `n = 64` paired overhead `517.75`–`523.95 ns`;
  `n = 1024` `610.45`–`640.45 ns`.

## Data and files

- `results/before-r1-9097/`, `results/before-r2-9098/`: per-cell `meta.txt`,
  `rows.tsv`, `rows.csv` (3 rows each, 6 rows total).
- `rows.tsv`, `rows.csv`: all 6 per-cell rows.
- `cpu_overhead_gate.rs`: exact harness copied from tenferro-rs `4f2e3b09`.
- `setup.sh`, `job.sbatch`, `submit.sh`, `summarize.py`, `analyze.py`,
  `sampler.py`, `jobs.tsv`: checkout/prepare, one-cell-per-job Slurm script,
  submission chain, summary/aggregation scripts, and job table.
