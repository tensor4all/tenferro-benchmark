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
