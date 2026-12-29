# `83a7384251d3dccba3f863c2c63f8d038e4fce92`: strided-rs#632 acceptance on evo2 (`6fed7949cf7d6cb5ecdf5ac0b67f596b2bbd062c`)

Record for `tensor4all/tenferro-benchmark#717` item 1 (strided-rs#632
acceptance on the quiet Zen 5 host, before/after alternating). **Acceptance is
not met for the `log_softmax` and `masked_log_softmax` forms**; the
`masked_softmax` form passes.

- **Measured `after` revision (40-hex):** `83a7384251d3dccba3f863c2c63f8d038e4fce92`
  (head of the open draft `tensor4all/tenferro-rs#3342`), built with
  `[patch.crates-io]` on strided-rs main
  `6fed7949cf7d6cb5ecdf5ac0b67f596b2bbd062c` (0.19.5; contains strided-rs#634
  merge `8f3ab44ff411ef8fe6523af409f9a3e0c943c105`, PR #634 head
  `bcdd07b562b120f622d75edd816c0bf16f5fcf20`).
- **Measured `before` revision (40-hex):** `ed618c19c46289567f666af17cdf688dce73d639`
  (`tensor4all/tenferro-rs` `main` at measurement).
- **Branch / main:** the `after` branch does not contain `main`; its merge base
  is `1419c5f5d4814ffb932091fefecb38587fd69167`, `main` is 14 commits ahead,
  and the branch carries 2 commits (`02228b05`, `83a73842`). None of the 14
  `main` commits touch a softmax file or `crates/tenferro-cpu` (they include
  `tenferro-ad` eager/AD changes).
- **Wait on the core lead:** item 2 (the `evo2` re-measure of `tenferro-rs#3342`
  at its head against `main`, the 60 cases of `#714` including the f32 masked
  cases) was not measured. `tenferro-rs#3342` head `83a73842` still resolves
  strided-nn 0.19.3 from crates.io and does not itself carry strided-rs#634;
  item 2 waits on the core lead to update the PR head onto strided-rs#634.
- **Harness revision (40-hex):** `c2f909c301152a5a48348dbe55f58df03a6b3b4b`
  (first two cells record `8c85fb0f08708edaf05752258fcdf150e2fed509`; only
  `summarize.py` changed after that (round/nproc parsing, and leaving
  `strided_rs` empty on `before` rows), and all cell summaries were regenerated
  from the retained raw output with the final script; `job.sbatch` is identical).
- **Host / environment:** `EVO-X2` (`evo2`, AMD Ryzen AI MAX+ 395, Zen 5 /
  AVX-512), `nproc=16`, `nproc --all=16` (16 logical CPUs, SMT off), Slurm
  `partition=perf` (`--exclusive`, `afterok` build gate, `afterany` cell chain,
  each cell `<= 30 min`), `boost=0` (per-cpu, 16 CPUs; `whole_host=0`),
  `scaling_max_freq=3000000`, `governor=performance`, `rustc 1.100.1
  (20ddd0171 2026-11-25)` (`commit-hash=20ddd01716a87c0fcf06ae4752d85a4abc15bcdf`,
  LLVM 23.1.5), `cargo 1.100.1 (3acc79c0c 2026-11-05)`. All 12 cells passed the
  idle gate on their first attempt; `mhz_min` across all 240 rows is `2960.0`
  and `mhz_median` is about `2975` MHz (`0` rows below `2850 MHz`).
- **Benchmark:** `crates/tenferro-ad/benches/softmax_row.rs`
  (`bench_sha256=3b289690c962ca7d778ee1827c96b6e8311a4e62583d9d323cc3d76b78c48a2e`),
  verified byte-for-byte identical (`cmp`) between `before` and `after`
  checkouts. `Cargo.lock` hashes: `before`
  `614956d86c4fd4d107c779b8c3b2f0a8e47415e189ea71fbef4f802090aa8536`; `after`
  `bffd5a1eff1ecf808fcd8afb1130090d728bacc98d32a00ff70e2ad2544e137c`
  (`before` resolves strided-* 0.19.3 from crates.io; the `after` lockfile
  resolves the patched strided-* crates to 0.19.5 from strided-rs main
  `6fed7949cf7d6cb5ecdf5ac0b67f596b2bbd062c`).
- **Cells:** three forms (`log_softmax`, `masked_softmax`,
  `masked_log_softmax`), `f64`, 1 thread (`cpus=0`), shapes `1024x1024` on both
  axes, `16x16` on both axes, and the long-row control `262144x4` axis 0. Two
  alternating rounds (`r1`, `r2`, order ABBA: before, after, after, before) per
  form, one cell per `sbatch --exclusive` job: 12 cell jobs (build `9068`, cells
  `9069`–`9080`), 20 Criterion rows each (5 shape/axis cases x 4 paths:
  `eager_forward`, `traced_forward`, `eager_backward`,
  `traced_forward_backward`), 240 per-cell rows, 60 paired cases. That is 6
  process starts per side (2 per form).
- **Raw Criterion output:** retained under `~/work/p347.1-632-softmax/` on
  `evo2`; only the per-cell summaries, metadata, and aggregated tables below
  are committed.

## Verdict

- **`masked_softmax`: pass.** 20/20 cases at or below `1.0396`, geomean
  `after / before` **0.9729**, no case `> 1.05`.
- **`log_softmax`: fail.** 6/20 cases `> 1.05` (all `axis0`; the worst is
  `16x16/axis0/eager_forward` at **1.3658×** and `1024x1024/axis0/eager_forward`
  at **1.0818×**), geomean `1.0139`. The `axis1` cases improved (`0.8517`–
  `0.9983`), and the `262144x4` control is unchanged (`0.9701`–`1.0016`).
- **`masked_log_softmax`: fail.** 5/20 cases `> 1.05` (all `axis0`; the worst
  is `16x16/axis0/eager_forward` at **1.2648×** and `1024x1024/axis0/eager_forward`
  at **1.0818×**), geomean `1.0054`. The `axis1` cases improved (`0.8583`–
  `0.9821`), and the `262144x4` control is unchanged (`0.9721`–`1.0172`).
- **All 60 paired cases:** geomean `after / before` **0.9972**, median
  **0.9859**, min `0.8517`, max `1.3658`; **11/60 cases exceed `1.05`**.
  The remaining regressions are the `axis0` short-row `log`/`masked-log`
  forward paths; `eager_backward` has no case `> 1.05` (geomean `0.9807`).

### By form, shape and path

`revision_after` = `83a7384251d3dccba3f863c2c63f8d038e4fce92`,
`revision_before` = `ed618c19c46289567f666af17cdf688dce73d639`,
`strided_rs` = `6fed7949cf7d6cb5ecdf5ac0b67f596b2bbd062c`, threads = 1,
host = EVO-X2, nproc = 16.

| group | cases | geomean | median | min | max | `> 1.05` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `log_softmax` | 20 | 1.0139 | 0.9937 | 0.8517 | 1.3658 | 6 |
| `masked_softmax` | 20 | 0.9729 | 0.9834 | 0.8787 | 1.0396 | 0 |
| `masked_log_softmax` | 20 | 1.0054 | 1.0011 | 0.8583 | 1.2648 | 5 |
| **all** | **60** | **0.9972** | **0.9859** | **0.8517** | **1.3658** | **11** |

| shape | cases | geomean | median | min | max | `> 1.05` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1024x1024` | 24 | 0.9733 | 0.9845 | 0.8583 | 1.0822 | 5 |
| `16x16` | 24 | 1.0223 | 0.9631 | 0.8517 | 1.3658 | 6 |
| `262144x4` | 12 | 0.9962 | 0.9970 | 0.9701 | 1.0232 | 0 |

| path | cases | geomean | median | min | max | `> 1.05` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `eager_forward` | 15 | 0.9987 | 0.9868 | 0.8517 | 1.3658 | 4 |
| `traced_forward` | 15 | 0.9982 | 0.9968 | 0.8732 | 1.3438 | 3 |
| `eager_backward` | 15 | 0.9807 | 0.9822 | 0.9419 | 1.0299 | 0 |
| `traced_forward_backward` | 15 | 1.0116 | 0.9897 | 0.9178 | 1.2335 | 4 |

| form | shape | cases | geomean | min | max | `> 1.05` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `log_softmax` | `1024x1024` | 8 | 0.9937 | 0.8946 | 1.0818 | 3 |
| `log_softmax` | `16x16` | 8 | 1.0458 | 0.8517 | 1.3658 | 3 |
| `log_softmax` | `262144x4` | 4 | 0.9922 | 0.9701 | 1.0016 | 0 |
| `masked_softmax` | `1024x1024` | 8 | 0.9443 | 0.8787 | 1.0025 | 0 |
| `masked_softmax` | `16x16` | 8 | 0.9892 | 0.9430 | 1.0396 | 0 |
| `masked_softmax` | `262144x4` | 4 | 0.9987 | 0.9850 | 1.0232 | 0 |
| `masked_log_softmax` | `1024x1024` | 8 | 0.9826 | 0.8583 | 1.0822 | 2 |
| `masked_log_softmax` | `16x16` | 8 | 1.0327 | 0.8831 | 1.2648 | 3 |
| `masked_log_softmax` | `262144x4` | 4 | 0.9978 | 0.9721 | 1.0172 | 0 |

### Cases `> 1.05` (11 of 60, ordered by ratio)

`revision_after` = `83a7384251d3dccba3f863c2c63f8d038e4fce92`,
`revision_before` = `ed618c19c46289567f666af17cdf688dce73d639`, threads = 1,
host = EVO-X2, nproc = 16, governor = `performance`, boost = `0`.

| `case` | before med ns | after med ns | MHz (before/after) | after / before | jobs (after/before) |
| --- | ---: | ---: | ---: | ---: | --- |
| `log_softmax/f64/16x16/axis0/eager_forward` | 2,015.9 | 2,753.4 | 2979.4 / 2978.2 | **1.3658** | 9070,9071 / 9069,9072 |
| `log_softmax/f64/16x16/axis0/traced_forward` | 2,519.6 | 3,385.9 | 2975.2 / 2976.8 | **1.3438** | 9070,9071 / 9069,9072 |
| `masked_log_softmax/f64/16x16/axis0/eager_forward` | 2,423.6 | 3,065.3 | 2973.2 / 2975.2 | **1.2648** | 9078,9079 / 9077,9080 |
| `log_softmax/f64/16x16/axis0/traced_forward_backward` | 6,574.2 | 8,109.5 | 2975.4 / 2976.5 | **1.2335** | 9070,9071 / 9069,9072 |
| `masked_log_softmax/f64/16x16/axis0/traced_forward` | 3,390.7 | 4,135.5 | 2973.4 / 2975.5 | **1.2197** | 9078,9079 / 9077,9080 |
| `masked_log_softmax/f64/16x16/axis0/traced_forward_backward` | 8,248.4 | 9,656.5 | 2973.1 / 2974.6 | **1.1707** | 9078,9079 / 9077,9080 |
| `masked_log_softmax/f64/1024x1024/axis0/traced_forward_backward` | 4,911,113.6 | 5,314,902.7 | 2977.4 / 2975.3 | **1.0822** | 9078,9079 / 9077,9080 |
| `log_softmax/f64/1024x1024/axis0/eager_forward` | 1,189,101.0 | 1,286,377.6 | 2971.7 / 2977.8 | **1.0818** | 9070,9071 / 9069,9072 |
| `masked_log_softmax/f64/1024x1024/axis0/eager_forward` | 1,361,852.0 | 1,473,292.0 | 2973.1 / 2973.7 | **1.0818** | 9078,9079 / 9077,9080 |
| `log_softmax/f64/1024x1024/axis0/traced_forward_backward` | 3,976,791.5 | 4,223,627.1 | 2977.6 / 2978.9 | **1.0621** | 9070,9071 / 9069,9072 |
| `log_softmax/f64/1024x1024/axis0/traced_forward` | 1,213,709.7 | 1,282,573.6 | 2976.2 / 2978.3 | **1.0567** | 9070,9071 / 9069,9072 |

## Data and jobs

- `results/<side>-<tag>-<round>-<job>/`: per-cell `meta.txt`, `rows.tsv`,
  `rows.csv` (240 rows total; each row carries full 40-hex revision, side, tag,
  round, thread count, case id, median/IQR ns, active MHz median/min, host,
  nproc, nproc_all, governor, boost, `strided_rs` (the strided-rs main patch
  revision `6fed7949cf7d6cb5ecdf5ac0b67f596b2bbd062c` on `after` rows, empty on
  `before` rows, which resolve 0.19.3 from crates.io), and Slurm job id).
- `rows.{tsv,csv}`: all 240 per-cell rows. `comparison.{tsv,csv}`: all 60
  paired cases (medians across `r1`/`r2`, per-round ratios, host/nproc/governor/
  boost, job ids).
- Slurm jobs on `EVO-X2` (`--exclusive`, `partition=perf`): build `9068`;
  `9069` before-log-r1, `9070` after-log-r1, `9071` after-log-r2,
  `9072` before-log-r2, `9073` before-masked-r1, `9074` after-masked-r1,
  `9075` after-masked-r2, `9076` before-masked-r2, `9077`
  before-masked-log-r1, `9078` after-masked-log-r1, `9079`
  after-masked-log-r2, `9080` before-masked-log-r2; all completed with exit 0.
