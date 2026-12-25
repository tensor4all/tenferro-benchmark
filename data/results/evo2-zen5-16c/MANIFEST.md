# evo2-zen5-16c CPU baseline: Slurm job ↔ cell ↔ run directory

- tenferro-rs pin: `d87a554ba64117525dd5c2415b373f8ebd09891c` (`pins/tenferro-rs.rev`; `tenferro_rs.commit` in every `run*.yaml` below)
- harness revision: `dbd9363376bb7a02fe707553adf3a41af665ea6a` (`harness.commit` in every `run*.yaml` below)

| Slurm job | Cell | Run directory (under `data/results/evo2-zen5-16c/cpu/`) | Job id read from |
| --- | --- | --- | --- |
| 15 | `einsum-t1` | `einsum/20261212_121319` | `run.yaml` `environment.env.SLURM_JOB_ID` |
| 16 | `einsum-t4` | `einsum/20261212_130501` | `run.yaml` `environment.env.SLURM_JOB_ID` |
| 17 | `einsum-t8` | `einsum/20261212_133536` | `run.yaml` `environment.env.SLURM_JOB_ID` |
| 18 | `fft` | `fft/20261212_125854` | `run.yaml`, `run_t1.yaml`, `run_t4.yaml` |
| 19 | `small_work` | `small_work/20261212_035941` | `run.yaml`, `run_t1.yaml`, `run_t4.yaml`, `run_t8.yaml` |
| 20 | `session_matrix` | `session_matrix/20261212_040303` | `run.yaml`, `run_t1.yaml`, `run_t4.yaml`, `run_t8.yaml` |
| 21 | `overhead_smoke` | `overhead_smoke/20261212_040449` | `run.yaml`, `run_t1.yaml` |
| 22 | `public_api` | `public_api/20261212_140410` | `run.yaml`, `run_t4.yaml`, `run_t8.yaml` |
| 23 | `perf_issues` | `perf_issues/20261212_052431` | `run.yaml`, `run_t1.yaml`, `run_t4.yaml`, `run_t8.yaml` |

The `latency` cell was added to the weekly set after this baseline; its recorded
runs are `latency/365` and `latency/593` (job ids in `run.yaml`).

## 2026-12-21 weekly refresh

- tenferro-rs pin: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd` (`pins/tenferro-rs.rev`; `tenferro_rs.commit` in every `run*.yaml` below)
- harness revision: `095725c5f9f4898ca9eab0a08d28fd04093d2093` (`harness.commit` in every `run*.yaml` below)

| Slurm job | Cell | Run directory (under `data/results/evo2-zen5-16c/cpu/`) | Job id read from |
| --- | --- | --- | --- |
| 830 | `einsum-t1` | `einsum/20261221_093411` | `run.yaml` `environment.env.SLURM_JOB_ID` |
| 831 | `einsum-t4` | `einsum/20261221_101900` | `run.yaml` `environment.env.SLURM_JOB_ID` |
| 832 | `einsum-t8` | `einsum/20261221_105046` | `run.yaml` `environment.env.SLURM_JOB_ID` |
| 833 | `fft` | `fft/20261221_092728` | `run.yaml`, `run_t1.yaml`, `run_t4.yaml` |
| 834 | `small_work` | `small_work/20261221_002815` | `run.yaml`, `run_t1.yaml`, `run_t4.yaml`, `run_t8.yaml` |
| 835 | `session_matrix` | `session_matrix/20261221_003158` | `run.yaml`, `run_t1.yaml`, `run_t4.yaml`, `run_t8.yaml` |
| 836 | `overhead_smoke` | `overhead_smoke/20261221_003343` | `run.yaml`, `run_t1.yaml` |
| 837 | `public_api` | `public_api/20261221_111854` | `run.yaml`, `run_t4.yaml`, `run_t8.yaml` |
| 838 | `perf_issues` | `perf_issues/20261221_024018` | `run.yaml`, `run_t1.yaml`, `run_t4.yaml`, `run_t8.yaml` |
| 825 | `latency` | `latency/825` | `run.yaml`, `run_t1.yaml`, `run_t8.yaml` |

## 2026-12-21 weekly refused cells (re-run, p178.2)

The 2026-12-21 weekly attempts jobs 802-809 and 816-824 were refused by the
evo2 staging guard (tenferro-benchmark#674) before collecting any row; job 810
(`perf_issues`) failed separately on `mwe/cpu_followup/Cargo.lock` under
`--locked` and is not a staging refusal. The refused cells were re-run once each
at the same pin (`4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`) on 2026-12-26.

| Refused job | Cell |
| ---: | --- |
| 802, 816 | `einsum-t1` |
| 803, 817 | `einsum-t4` |
| 804, 818 | `einsum-t8` |
| 805, 819 | `fft` |
| 806, 820 | `small_work` |
| 807, 821 | `session_matrix` |
| 808, 822 | `overhead_smoke` |
| 809, 823 | `public_api` |
| 824 | `perf_issues` |
