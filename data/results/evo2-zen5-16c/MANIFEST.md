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

## 2026-12-21 p2.55 CPU-suite collection (#495, #527)

Numbers' source host moved from `zen5-cpu` to `evo2-zen5-16c`; the old
`zen5-cpu` pages stay unchanged as history. Rows below name the tenferro-rs
revision first, then host, nproc and the in-cell active MHz range.

| tenferro-rs rev | host | nproc | MHz (in-cell active) | Slurm job | Cell | Run directory (under `data/results/evo2-zen5-16c/cpu/`) | Rows |
| --- | --- | ---: | --- | ---: | --- | --- | ---: |
| `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd` | `evo2-zen5-16c` | 16 | pending | 1046 | `einsum-t1` | pending | pending |
| `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd` | `evo2-zen5-16c` | 16 | pending | 1047 | `einsum-t4` | pending | pending |
| `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd` | `evo2-zen5-16c` | 16 | pending | 1048 | `einsum-t8` | pending | pending |
| `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd` | `evo2-zen5-16c` | 16 | pending | 1049 | `fft` | pending | pending |
| `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd` | `evo2-zen5-16c` | 16 | pending | 1050 | `small_work` | pending | pending |
| `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd` | `evo2-zen5-16c` | 16 | pending | 1051 | `session_matrix` | pending | pending |
| `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd` | `evo2-zen5-16c` | 16 | pending | 1052 | `overhead_smoke` | pending | pending |
| `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd` | `evo2-zen5-16c` | 16 | pending | 1053 | `public_api` | pending | pending |
| `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd` | `evo2-zen5-16c` | 16 | pending | 1054 | `perf_issues` | pending | pending |
| `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd` | `evo2-zen5-16c` | 16 | pending | 1055 | `latency` | pending | pending |
