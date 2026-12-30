# `83a7384251d3dccba3f863c2c63f8d038e4fce92`: strided-rs#638 acceptance on evo2 (`832165aff6ba051faa392dbbbfae7af0f77d3de4` vs `6fed7949cf7d6cb5ecdf5ac0b67f596b2bbd062c`)

Record for the lead-tensor4all-core measurement request for
`tensor4all/strided-rs#638` (perf PR, fixes `#636`), measured on the quiet evo2
host with before/after alternating. **Acceptance is not met**: PR #638 slightly
improves the `16x16` axis-0 `log_softmax` cases and keeps the axis-1 tiled and
`262144x4` control gains relative to the `0.19.3` baseline, but it regresses the
`1024x1024` axis-0 forward paths badly (up to **1.9745×** slower than the
`0.19.5` before side) and still leaves the `#636` cases above the `0.19.3`
baseline.

- **Measured `after` revision (40-hex):** `83a7384251d3dccba3f863c2c63f8d038e4fce92`
  (`tensor4all/tenferro-rs` PR #3342 head) with `[patch.crates-io]` on
  strided-rs PR #638 head
  `832165aff6ba051faa392dbbbfae7af0f77d3de4` patched in.
- **Measured `before` revision (40-hex):** `83a7384251d3dccba3f863c2c63f8d038e4fce92`
  (same tenferro-rs head) with strided-rs main
  `6fed7949cf7d6cb5ecdf5ac0b67f596b2bbd062c` (0.19.5; the `after` side of the
  `#636` record) patched in.
- **Branch / main:** the tenferro-rs revision `83a73842` is the PR #3342 head
  and does not contain `main`; its merge base is
  `1419c5f5d4814ffb932091fefecb38587fd69167`, `main` is 17 commits ahead, and
  the branch carries 2 commits. strided-rs PR #638 head `832165a` contains
  strided-rs main `6fed794` (ancestor verified).
- **Harness revision (40-hex):** `84ef61f5f15c88daa7fa264a5e826edc0afcc83e`
  (this branch, staging `setup.sh`, `job.sbatch`, `submit.sh`, `softmax_row.rs`,
  `summarize.py`, `analyze.py`; the measurement ran from the evo2 harness
  checkout at the same commit).
- **Host / environment:** `EVO-X2` (`evo2`, AMD Ryzen AI MAX+ 395, Zen 5 /
  AVX-512), `nproc=16`, `nproc --all=16` (16 logical CPUs, SMT off), Slurm
  `partition=perf` (`--exclusive`, `afterok` build gate, `afterany` cell chain,
  each cell `<= 30 min`), `boost=0` (per-cpu, 16 CPUs; `whole_host=0`),
  `scaling_max_freq=3000000`, `governor=performance`, `rustc 1.100.1
  (20ddd0171 2026-11-25)` (`commit-hash=20ddd01716a87c0fcf06ae4752d85a4abc15bcdf`,
  LLVM 23.1.5), `cargo 1.100.1 (3acc79c0c 2026-11-05)`. All 12 cells passed the
  idle gate on their first attempt; `mhz_min` across all 240 rows is `2959.5`
  and `mhz_median` is about `2977` MHz (`0` rows below `2850 MHz`).
- **Benchmark:** `crates/tenferro-ad/benches/softmax_row.rs`
  (`bench_sha256=3b289690c962ca7d778ee1827c96b6e8311a4e62583d9d323cc3d76b78c48a2e`),
  byte-for-byte identical to the `#636` record. `Cargo.lock` sha256 on both
  sides is `bffd5a1eff1ecf808fcd8afb1130090d728bacc98d32a00ff70e2ad2544e137c`
  (both sides patch strided-* 0.19.5 path crates; `before` resolves to
  strided-rs main `6fed794`, `after` to PR #638 head `832165a`).
- **Cells:** three forms (`log_softmax`, `masked_softmax`, `masked_log_softmax`),
  `f64`, 1 thread (`cpus=0`), shapes `1024x1024` on both axes, `16x16` on both
  axes, and the long-row control `262144x4` axis 0. Two alternating rounds
  (`r1`, `r2`, order ABBA: before, after, after, before) per form, one cell per
  `sbatch --exclusive` job: 12 cell jobs (build `9802`, cells `9803`–`9814`),
  20 Criterion rows each (5 shape/axis cases x 4 paths: `eager_forward`,
  `traced_forward`, `eager_backward`, `traced_forward_backward`), 240 per-cell
  rows, 60 paired cases. That is 6 process starts per side (2 per form). The
  brief's form list said `softmax`; the `#636` record and the reused harness use
  `masked_softmax` as the third form, so the `#636` case list was reused as
  instructed.
- **Raw Criterion output:** retained under `~/work/p369.1-strided638/` on
  `evo2`; only the per-cell summaries, metadata, and aggregated tables below
  are committed.

## Acceptance

1. **The 11/60 cases with ratio > 1.05 in `#636` restored toward 1.0: not met.**
   Against the `0.19.5` `before` side, only the three
   `log_softmax/16x16/axis0` forward cases improved by more than 2%
   (`0.9613`–`0.9748`); the three `masked_log_softmax/16x16/axis0` cases are
   `1.0002`–`1.0186` (not restored), and the five `1024x1024/axis0` cases are
   `1.1709`–`1.7498` slower than `before`. Relative to the `#636` `0.19.3`
   baseline, all 11 remain slower (`1.1791`–`1.9961`).
2. **No other case > 3% slower than `before`: not met.** 13/60 cases are
   `> 1.03` slower, and 10/60 exceed `1.05` (nine are `1024x1024/axis0`
   forward/traced-forward/traced-forward-backward across all three forms, plus
   `masked_softmax/1024x1024/axis1/traced_forward` at `1.0771`).
3. **Axis-1 tiled cases and the `262144x4` axis0 control keep their gain: met
   relative to the `#636` `0.19.3` baseline, with one axis-1 caveat.** All 24
   axis-1 tiled cases remain faster than the `#636` `0.19.3` baseline
   (`0.8041`–`0.9980`, geomean `0.9116`), and all 12 `262144x4` axis0 control
   cases are `0.9374`–`1.0004` of that baseline (geomean `0.9762`). Against the
   `0.19.5` `before` side, axis-1 cases are `0.9618`–`1.0181` except
   `masked_softmax/1024x1024/axis1/traced_forward` at `1.0771`, and the control
   is `0.9588`–`1.0174`.

## Summary

`revision_after` = `83a7384251d3dccba3f863c2c63f8d038e4fce92`,
`revision_before` = `83a7384251d3dccba3f863c2c63f8d038e4fce92`,
`strided_rs` = `832165aff6ba051faa392dbbbfae7af0f77d3de4`,
`strided_rs_before` = `6fed7949cf7d6cb5ecdf5ac0b67f596b2bbd062c`, threads = 1,
host = EVO-X2, nproc = 16, governor = `performance`, boost = `0`.

| group | cases | geomean | median | min | max | `> 1.05` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `log_softmax` | 20 | 1.0316 | 1.0004 | 0.9613 | 1.3284 | 3 |
| `masked_softmax` | 20 | 1.1050 | 1.0074 | 0.9844 | 1.9745 | 4 |
| `masked_log_softmax` | 20 | 1.0748 | 1.0011 | 0.9588 | 1.9120 | 3 |
| **all** | **60** | **1.0700** | **1.0027** | **0.9588** | **1.9745** | **10** |

| shape | cases | geomean | median | min | max | `> 1.05` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1024x1024` | 24 | 1.1866 | 1.0145 | 0.9618 | 1.9745 | 10 |
| `16x16` | 24 | 0.9997 | 0.9997 | 0.9613 | 1.0335 | 0 |
| `262144x4` | 12 | 0.9969 | 1.0012 | 0.9588 | 1.0174 | 0 |

| path | cases | geomean | median | min | max | `> 1.05` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `eager_forward` | 15 | 1.1033 | 1.0037 | 0.9748 | 1.9437 | 3 |
| `traced_forward` | 15 | 1.1206 | 1.0071 | 0.9613 | 1.9745 | 4 |
| `eager_backward` | 15 | 0.9956 | 0.9994 | 0.9588 | 1.0376 | 0 |
| `traced_forward_backward` | 15 | 1.0649 | 1.0059 | 0.9747 | 1.5698 | 3 |

| form | shape | cases | geomean | min | max | `> 1.05` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `log_softmax` | `1024x1024` | 8 | 1.0930 | 0.9918 | 1.3284 | 3 |
| `log_softmax` | `16x16` | 8 | 0.9867 | 0.9613 | 1.0062 | 0 |
| `log_softmax` | `262144x4` | 4 | 1.0045 | 0.9999 | 1.0131 | 0 |
| `masked_softmax` | `1024x1024` | 8 | 1.2744 | 1.0059 | 1.9745 | 4 |
| `masked_softmax` | `16x16` | 8 | 1.0061 | 0.9844 | 1.0335 | 0 |
| `masked_softmax` | `262144x4` | 4 | 1.0021 | 0.9886 | 1.0163 | 0 |
| `masked_log_softmax` | `1024x1024` | 8 | 1.1994 | 0.9618 | 1.9120 | 3 |
| `masked_log_softmax` | `16x16` | 8 | 1.0064 | 0.9935 | 1.0247 | 0 |
| `masked_log_softmax` | `262144x4` | 4 | 0.9843 | 0.9588 | 1.0174 | 0 |

Round agreement: geomean `1.0727` (`r1`) and `1.0673` (`r2`); 1/60 cases
disagree across rounds at the `> 1.05` threshold
(`masked_softmax/1024x1024/axis0/eager_backward`: `r1` `1.0860`, `r2` `0.9893`,
median ratio `1.0376`).

### Cases `> 1.05` (10 of 60, ordered by ratio)

| `case` | before med ns | after med ns | ratio r1 | ratio r2 | after / before | jobs (after/before) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `masked_softmax/f64/1024x1024/axis0/traced_forward` | 1,354,018.6 | 2,673,521.0 | 1.9820 | 1.9671 | **1.9745** | 9808,9809 / 9807,9810 |
| `masked_softmax/f64/1024x1024/axis0/eager_forward` | 1,377,033.3 | 2,676,549.7 | 1.9391 | 1.9483 | **1.9437** | 9808,9809 / 9807,9810 |
| `masked_log_softmax/f64/1024x1024/axis0/traced_forward` | 1,423,892.7 | 2,722,514.1 | 1.9142 | 1.9099 | **1.9120** | 9812,9813 / 9811,9814 |
| `masked_log_softmax/f64/1024x1024/axis0/eager_forward` | 1,553,605.4 | 2,718,434.4 | 1.8633 | 1.6492 | **1.7498** | 9812,9813 / 9811,9814 |
| `masked_softmax/f64/1024x1024/axis0/traced_forward_backward` | 4,125,195.6 | 6,475,781.8 | 1.5625 | 1.5772 | **1.5698** | 9808,9809 / 9807,9810 |
| `masked_log_softmax/f64/1024x1024/axis0/traced_forward_backward` | 5,260,019.0 | 7,325,505.8 | 1.4033 | 1.3822 | **1.3927** | 9812,9813 / 9811,9814 |
| `log_softmax/f64/1024x1024/axis0/traced_forward` | 1,252,177.4 | 1,663,358.4 | 1.3302 | 1.3265 | **1.3284** | 9804,9805 / 9803,9806 |
| `log_softmax/f64/1024x1024/axis0/eager_forward` | 1,274,426.6 | 1,657,875.9 | 1.2944 | 1.3074 | **1.3009** | 9804,9805 / 9803,9806 |
| `log_softmax/f64/1024x1024/axis0/traced_forward_backward` | 4,194,359.2 | 4,911,254.1 | 1.1840 | 1.1581 | **1.1709** | 9804,9805 / 9803,9806 |
| `masked_softmax/f64/1024x1024/axis1/traced_forward` | 1,215,092.8 | 1,308,769.8 | 1.0745 | 1.0797 | **1.0771** | 9808,9809 / 9807,9810 |

The other three cases `> 1.03` are
`masked_softmax/1024x1024/axis0/eager_backward` (`1.0376`),
`masked_softmax/16x16/axis0/traced_forward_backward` (`1.0335`), and
`masked_softmax/16x16/axis0/traced_forward` (`1.0323`).

### The 11 `#636` regressed cases (ordered by `#636` ratio)

`#636 before` is the `0.19.3` baseline from
`data/perf/2026-12-29-3342-softmax-row-strided634-83a73842/`; `before`/`after`
are this run (`0.19.5` / PR #638). `after/before` is the acceptance ratio;
`after/#636-before` shows whether the case is restored relative to the original
`0.19.3` baseline.

| `case` | #636 before (0.19.3) | #636 after (0.19.5) | before (0.19.5) | after (#638) | after/before | after/#636-before | jobs (after/before) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `log_softmax/f64/16x16/axis0/eager_forward` | 2,015.9 | 2,753.4 | 2,725.2 | 2,656.4 | **0.9748** | 1.3177 | 9804,9805 / 9803,9806 |
| `log_softmax/f64/16x16/axis0/traced_forward` | 2,519.6 | 3,385.9 | 3,329.4 | 3,200.4 | **0.9613** | 1.2702 | 9804,9805 / 9803,9806 |
| `masked_log_softmax/f64/16x16/axis0/eager_forward` | 2,423.6 | 3,065.3 | 3,173.3 | 3,173.9 | **1.0002** | 1.3096 | 9812,9813 / 9811,9814 |
| `log_softmax/f64/16x16/axis0/traced_forward_backward` | 6,574.2 | 8,109.5 | 8,108.5 | 7,903.5 | **0.9747** | 1.2022 | 9804,9805 / 9803,9806 |
| `masked_log_softmax/f64/16x16/axis0/traced_forward` | 3,390.7 | 4,135.5 | 4,059.1 | 4,134.5 | **1.0186** | 1.2194 | 9812,9813 / 9811,9814 |
| `masked_log_softmax/f64/16x16/axis0/traced_forward_backward` | 8,248.4 | 9,656.5 | 9,603.0 | 9,725.9 | **1.0128** | 1.1791 | 9812,9813 / 9811,9814 |
| `masked_log_softmax/f64/1024x1024/axis0/traced_forward_backward` | 4,911,113.6 | 5,314,902.7 | 5,260,019.0 | 7,325,505.8 | **1.3927** | 1.4916 | 9812,9813 / 9811,9814 |
| `log_softmax/f64/1024x1024/axis0/eager_forward` | 1,189,101.0 | 1,286,377.6 | 1,274,426.6 | 1,657,875.9 | **1.3009** | 1.3942 | 9804,9805 / 9803,9806 |
| `masked_log_softmax/f64/1024x1024/axis0/eager_forward` | 1,361,852.0 | 1,473,292.0 | 1,553,605.4 | 2,718,434.4 | **1.7498** | 1.9961 | 9812,9813 / 9811,9814 |
| `log_softmax/f64/1024x1024/axis0/traced_forward_backward` | 3,976,791.5 | 4,223,627.1 | 4,194,359.2 | 4,911,254.1 | **1.1709** | 1.2350 | 9804,9805 / 9803,9806 |
| `log_softmax/f64/1024x1024/axis0/traced_forward` | 1,213,709.7 | 1,282,573.6 | 1,252,177.4 | 1,663,358.4 | **1.3284** | 1.3705 | 9804,9805 / 9803,9806 |

## Data and jobs

- `results/<side>-<tag>-<round>-<job>/`: per-cell `meta.txt`, `rows.tsv`,
  `rows.csv` (240 rows total; each row carries full 40-hex revision, side, tag,
  round, thread count, case id, median/IQR ns, active MHz median/min, host,
  nproc, nproc_all, governor, boost, `strided_rs` (the patched strided-rs
  revision: main `6fed794` on `before` rows, PR #638 head `832165a` on `after`
  rows), and Slurm job id).
- `rows.{tsv,csv}`: all 240 per-cell rows. `comparison.{tsv,csv}`: all 60
  paired cases (medians across `r1`/`r2`, per-round ratios, host/nproc/governor/
  boost, strided revisions, job ids).
- Slurm jobs on `EVO-X2` (`--exclusive`, `partition=perf`): build `9802`;
  `9803` before-log-r1, `9804` after-log-r1, `9805` after-log-r2, `9806`
  before-log-r2, `9807` before-masked-r1, `9808` after-masked-r1, `9809`
  after-masked-r2, `9810` before-masked-r2, `9811` before-masked-log-r1, `9812`
  after-masked-log-r1, `9813` after-masked-log-r2, `9814` before-masked-log-r2;
  all completed with exit 0.
