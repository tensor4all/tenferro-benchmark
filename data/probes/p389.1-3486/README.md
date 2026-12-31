# p389.1 — evo2 SoftmaxRow VJP before/after probe for tenferro-rs#3486

Quiet-host evo2 measurement of the SoftmaxRow VJP change for
`tensor4all/tenferro-rs#3486`.

- **BEFORE (40-hex):** `3ad34cdb6f4fb9ea16d710a921764c43fc4bea87` — merge base
  of PR #3486, revision role `pr_base`.
- **AFTER (40-hex):** `ce5ea26abbb0d127b87583c53e5b64799a55a2e3` — PR #3486 head,
  revision role `pr_head`.
- **Suite:** `crates/tenferro-ad/benches/softmax_row.rs` in
  `tensor4all/tenferro-rs`; SHA-256
  `3b289690c962ca7d778ee1827c96b6e8311a4e62583d9d323cc3d76b78c48a2e` at both
  revisions. Harness revision
  `eb27617abadfd079fd9dc9b9e28558089ca6ec78`.
- **Host:** `EVO-X2` (Ryzen AI MAX+ 395), `nproc` 16, governor `performance`,
  boost `0`, Slurm partition `perf`, `--exclusive`, 16 CPUs, 29000M.
  Measured CPU frequency from `rows.tsv` (`freq.txt` samples): `mhz_median`
  2961.8-2982.9 MHz, `mhz_min` 2944.9-2980.3 MHz; `scaling_max_freq` 3000 MHz
  (`max_freq=3000000` in `meta.txt`); 0 rows below 2850 MHz.
- **Slurm job ids:** build 10360; t1 softmax full 4-round job 10361 (20 cases,
  kept); cut build 10427; cut cells 10428-10434 (1T log/masked/masked-log, 8T
  softmax/log/masked/masked-log, 16 cases each); repeat job 10517 (4 alternating
  rounds ABBA over the six cut-slower cells, reusing the cut build binaries; no
  rebuild). All jobs used in `rows.tsv` COMPLETED, exit 0. `scontrol show job
  10517`: JobState COMPLETED, ExitCode 0:0, RunTime 00:11:20, NodeList EVO-X2,
  NumCPUs 16. Jobs 10362-10368 were cancelled/superseded and are unused in
  `results/` and `rows.tsv`; `events.log` records job 10362 (rc=0), while
  10363-10368 have no `events.log` entry (they appear only in `jobs.tsv`).
- **Data folder on evo2:** `~/work/p389.1-tenferro3486/`.

## Method

The cut chain (jobs 10427-10434) measured the touched cases in one paired
before/after round per cell job, 16 cases per form at 1T and 8T (the unchanged
`262144x4 axis0` long-row control is dropped from the cut forms). The earlier
t1 softmax job 10361 kept its full 20 cases over 4 rounds. The cut summary for
the 116 cells in 10427-10433 (kept t1 softmax 10361, 20 cases; cut cell jobs
10428-10433, 96 cases) was: **62 cells >3% faster** (after/before < 0.97),
**6 cells 3.3-5.9% slower** (after/before > 1.03), **48 unchanged**. The final
cut cell job 10434 (8T masked_log_softmax, 16 cells) adds 11 faster, 0 slower,
5 unchanged; over all 132 cut-only cases the counts are 73 faster, 6 slower,
53 unchanged.

Repeat rule applied: the six cut cells that were slower in the single round
were re-measured in job 10517 in 4 alternating rounds ABBA (`before,after`,
`after,before`, `before,after`, `after,before`). For each cell the before and
after values are the medians of the 4 round medians; the 4-round ratio is
`after_median_ns / before_median_ns`. The `rep-*` result directories supersede
the cut rows for these six cells in `rows.tsv` and `summary.tsv`; all other
cut cells keep their single-round rows. A/A control is the same-side half-ratio
`median(r3, r4) / median(r1, r2)` per side (all within 1.2% of 1.0).

## Six-cell repeat table

Per-round values are Criterion median ns. `ratio rN = after rN / before rN`.
`A/A before` and `A/A after` are the same-side half-ratios.

| threads | case | before r1 ns | before r2 ns | before r3 ns | before r4 ns | after r1 ns | after r2 ns | after r3 ns | after r4 ns | ratio r1 | ratio r2 | ratio r3 | ratio r4 | before med ns | after med ns | 4-round ratio | A/A before | A/A after |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `log_softmax/f64/1024x1024/axis0/eager_backward` | 1147448.2 | 1149820.7 | 1154584.0 | 1169529.4 | 1235023.2 | 1224081.0 | 1178252.2 | 1260473.8 | 1.0763 | 1.0646 | 1.0205 | 1.0778 | 1152202.4 | 1229552.1 | 1.0671 | 1.0117 | 0.9917 |
| 1 | `log_softmax/f64/1024x1024/axis0/traced_forward_backward` | 3971965.9 | 3962768.8 | 3985560.4 | 3982268.3 | 4266041.2 | 4268551.3 | 4279898.3 | 4278731.8 | 1.0740 | 1.0772 | 1.0739 | 1.0744 | 3977117.1 | 4273641.5 | 1.0746 | 1.0042 | 1.0028 |
| 1 | `log_softmax/f64/1024x1024/axis1/traced_forward_backward` | 4871435.5 | 4947108.2 | 4832429.0 | 4902583.5 | 4992371.5 | 5066171.2 | 5028166.2 | 5141537.8 | 1.0248 | 1.0241 | 1.0405 | 1.0487 | 4887009.5 | 5047168.7 | 1.0328 | 0.9915 | 1.0111 |
| 8 | `log_softmax/f64/1024x1024/axis0/traced_forward_backward` | 596006.5 | 598966.4 | 592072.7 | 590073.0 | 616218.4 | 614944.6 | 610613.2 | 611107.2 | 1.0339 | 1.0267 | 1.0313 | 1.0356 | 594039.6 | 613025.9 | 1.0320 | 0.9893 | 0.9923 |
| 8 | `softmax/f64/1024x1024/axis1/eager_backward` | 269640.7 | 267166.6 | 267123.4 | 272973.2 | 262504.2 | 265084.1 | 267502.4 | 266054.2 | 0.9735 | 0.9922 | 1.0014 | 0.9747 | 268403.7 | 265569.2 | 0.9894 | 1.0061 | 1.0113 |
| 8 | `softmax/f64/1024x1024/axis1/traced_forward_backward` | 1127250.6 | 1114255.1 | 1134132.5 | 1126778.2 | 1038432.2 | 1032681.7 | 1035252.3 | 1037243.1 | 0.9212 | 0.9268 | 0.9128 | 0.9205 | 1127014.4 | 1036247.7 | 0.9195 | 1.0087 | 1.0007 |

After the 4-round repeat, two of the six cells remain above 1.05:
`t1 log_softmax/f64/1024x1024/axis0/eager_backward` 1.0671 and
`t1 log_softmax/f64/1024x1024/axis0/traced_forward_backward` 1.0746. The other
four are below 1.05 (1.0328, 1.0320, 0.9894, 0.9195).

## Combined summary

`rows.tsv` has 420 rows over 132 cases (repeat rows supersede the cut rows for
the six repeat cells). `summary.md`:

- threads=1: n=68 geomean=0.8519 median=0.9628 min=0.2904 max=1.0746 over_1.05=2
- threads=8: n=64 geomean=0.8838 median=0.9665 min=0.3977 max=1.0320 over_1.05=0
- ALL: n=132 geomean=0.8672 median=0.9649 min=0.2904 max=1.0746 over_1.05=2

Cases above 1.05:

| threads | case | before ns | after ns | ratio |
| ---: | --- | ---: | ---: | ---: |
| 1 | `log_softmax/f64/1024x1024/axis0/eager_backward` | 1152202.4 | 1229552.1 | 1.0671 |
| 1 | `log_softmax/f64/1024x1024/axis0/traced_forward_backward` | 3977117.1 | 4273641.5 | 1.0746 |

Files: `rows.tsv`, `rows.csv`, `summary.tsv`, `summary.csv`, `summary.md`,
`table.md` (repeat table), `jobs.tsv`, `events.log`, `results/` (raw per-cell
records verbatim: `freq.txt`, `meta.txt`, `rows.tsv`, `rows.csv`; Slurm job
logs and `bench.log` files are not committed).
