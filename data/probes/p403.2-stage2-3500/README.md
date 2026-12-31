# p403.2 — evo2 stage-2 linalg overhead gate for tenferro-rs#3500

Quiet-host evo2 measurement of the stage-2 linalg CPU-overhead gate for
`tensor4all/tenferro-rs#3500` (one-route stage-2 `s2-t9-linalg`).

- **BEFORE (40-hex):** `0f840eee3eee9ed93be43c306695b778ff4817eb` — PR base
  (`redesign/one-route`), revision role `pr_base`. That revision has no linalg
  crate or example, so this is an AFTER-only absolute overhead gate against the
  bare tlinalg arm in the same binary and no BEFORE rows exist.
- **AFTER (40-hex):** `2cc5adaa30a130d509297a7e79b57d9582dca1cd` — PR #3500 head
  (`one-route/s2-t9-linalg`), revision role `pr_head`.
- **Suite:** `crates/tenferro-one-route-linalg/examples/cpu_overhead_gate.rs` in
  `tensor4all/tenferro-rs`; SHA-256
  `0f1293696296f431e4f09cb3997db7b3236dccbd4e44450c6eefad6764550de2`.
- **Host:** `EVO-X2` (Ryzen AI MAX+ 395), `nproc` 16, governor `performance`,
  boost `0`, Slurm partition `perf`, `--exclusive`, 16 CPUs, 29000M.
- **Slurm job ids:** build 10378; cells after-r1 10379, after-r2 10380
  (all COMPLETED, exit 0). Chain: 10378 (build AFTER) -> 10379 (after-r1),
  10380 (after-r2).
- **Data folder on evo2:** `~/work/p403.2-stage2-3500/`.

## Gate criterion and result

Per-call overhead = median of 30 paired block differences (`ours - bare`)
against the bare tlinalg arm in the same binary, one process, one thread,
release build, baseline target features, pinned to one allocated CPU. A/A
control requires median absolute paired difference <= `max(5 ns, 10% of bare
median)` or the result is `INVALID`; `INVALID` is never `PASS`.

- `svd` at `n = 2`: diff <= 200 ns.
- `cholesky` at `n = 2`: diff <= 60 ns.
- `n = 8` and `n = 32`: report-only.

Result: **FAIL** on both gate criteria in both rounds; every row is valid
(A/A control within limit).

- `svd-2`: r1 388.1 ns (limit 200 ns) FAIL; r2 393.8 ns (limit 200 ns) FAIL.
- `cholesky-2`: r1 129.0 ns (limit 60 ns) FAIL; r2 124.7 ns (limit 60 ns) FAIL.

Per-cell harvested results (overhead = `ours - bare`, median ns):

| side | revision_role | round | cell | op | n | job | ours ns | bare ns | diff ns | control ns | valid | allocs ours/bare | limit ns | gate | MHz med/min |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | --- | ---: |
| AFTER | pr_head | r1 | svd-2 | svd | 2 | 10379 | 1695.2 | 1306.6 | 388.1 | 4.4 | true | 1/3 | 200.0 | FAIL | 2981.8/2980.0 |
| AFTER | pr_head | r1 | svd-8 | svd | 8 | 10379 | 6370.4 | 5879.1 | 519.3 | 9.1 | true | 1/3 |  | REPORT | 2982.1/2979.9 |
| AFTER | pr_head | r1 | svd-32 | svd | 32 | 10379 | 53003.1 | 50295.1 | 2634.7 | 1377.5 | true | 1/3 |  | REPORT | 2982.0/2979.9 |
| AFTER | pr_head | r1 | cholesky-2 | cholesky | 2 | 10379 | 362.3 | 233.0 | 129.0 | 0.6 | true | 0/1 | 60.0 | FAIL | 2981.3/2965.5 |
| AFTER | pr_head | r1 | cholesky-8 | cholesky | 8 | 10379 | 558.0 | 406.3 | 151.8 | 0.8 | true | 0/1 |  | REPORT | 2981.5/2967.2 |
| AFTER | pr_head | r1 | cholesky-32 | cholesky | 32 | 10379 | 2174.2 | 2075.5 | 96.5 | 4.7 | true | 0/1 |  | REPORT | 2979.5/2963.8 |
| AFTER | pr_head | r2 | svd-2 | svd | 2 | 10380 | 1671.8 | 1277.7 | 393.8 | 3.6 | true | 1/3 | 200.0 | FAIL | 2983.0/2980.5 |
| AFTER | pr_head | r2 | svd-8 | svd | 8 | 10380 | 6344.0 | 5853.0 | 494.2 | 11.4 | true | 1/3 |  | REPORT | 2981.3/2979.4 |
| AFTER | pr_head | r2 | svd-32 | svd | 32 | 10380 | 53322.3 | 50871.9 | 2289.7 | 1173.5 | true | 1/3 |  | REPORT | 2981.2/2979.1 |
| AFTER | pr_head | r2 | cholesky-2 | cholesky | 2 | 10380 | 368.9 | 244.5 | 124.7 | 0.9 | true | 0/1 | 60.0 | FAIL | 2981.3/2979.4 |
| AFTER | pr_head | r2 | cholesky-8 | cholesky | 8 | 10380 | 548.7 | 421.1 | 128.6 | 3.1 | true | 0/1 |  | REPORT | 2981.7/2979.7 |
| AFTER | pr_head | r2 | cholesky-32 | cholesky | 32 | 10380 | 2168.2 | 2098.9 | 67.3 | 7.3 | true | 0/1 |  | REPORT | 2979.6/2975.7 |

`rows.tsv` has one row per round x cell (12 rows, AFTER only) with the full
recorder columns; `rows.csv` is the same data in CSV and `table.md` is the
harvest table. Raw per-cell records are in `results/` (`after-r1-10379`,
`after-r2-10380`) and the Slurm job table is `jobs.tsv`.
