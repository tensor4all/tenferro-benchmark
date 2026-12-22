# `cpu/public_api` 8T `lstsq` (`768x384,rhs=16`): record for #527

This records the two anomalies in the 8T row of the historical
`result/zen5-cpu/cpu/public_api.md` page (run `20261112_201305`): a `failed`
PyTorch cell and a 2494.997 ms `tenferro-trace` cell.

## Profiles

`zen5-cpu` is the retired Ryzen AI 9 HX 470 profile. The maintained CPU profile
is `evo2-zen5-16c` (Ryzen AI MAX+ 395, Slurm); see
[the runner doc](zen5-cpu-runner.md). The `zen5-cpu` page was not re-collected
and keeps its recorded cells. The numbers below from `evo2-zen5-16c` come from a
different machine and do not replace them.

## Run at the current pin

- Page: `result/evo2-zen5-16c/cpu/public_api.md`
- Run: `data/results/evo2-zen5-16c/cpu/public_api/20261221_111854`, Slurm job
  837 (`run_cpu_public_api.sh 4 8`, exclusive node, `COMPLETED`, exit `0:0`)
- tenferro-rs: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`
- Host `EVO-X2`, 16 logical CPUs, SMT off, boost off, governor `performance`,
  `scaling_max_freq` 3000000 kHz. This suite records the frequency cap, not a
  measured MHz per cell.

`lstsq` at 8T, median ms: `tenferro-eager` 2.979, `tenferro-trace` 3.028,
`pytorch-cpu` 2.031, `jax-cpu` 31.153 (IQR 7.919), `julia-base` 3.081. All are
`ok`, and the 8T CSV has no `failed` row.

Two earlier `evo2-zen5-16c` runs at other pins also measured the PyTorch and
trace cells at 8T: `20261212_140410` (PyTorch 2.031, trace 3.113) and
`20261219_014505` (PyTorch 2.003, trace 3.048).

## PyTorch failure on `zen5-cpu`

The failure is in the PyTorch reference arm:
`torch.linalg.lstsq(..., driver="gels")` reports error code 345 (not full rank).

| run | 1T | 4T | 8T |
| --- | --- | --- | --- |
| `20261031_112656` | ok | ok | failed |
| `20261101_044737` | ok | ok | failed |
| `20261112_201305` | not collected | ok | failed |

- The fixture is full column rank (condition number about 107; offline audit in
  the #527 comments), so error 345 does not describe the input.
- The same PyTorch version (2.12.0+cpu, MKL 2024.2) succeeds at 8T on
  `evo2-zen5-16c`.

So the cell stays missing on the `zen5-cpu` page: threaded `gels` in that
PyTorch/MKL build failed in all three 8T collections on the HX 470. Why it fails
there (MKL, its threading, or the CPU placement) has not been isolated.

## The 2494.997 ms `tenferro-trace` cell

It did not recur at the current pin: the `evo2-zen5-16c` cell is 3.028 ms. Its
cause has not been isolated.

It is not explained by the harness predating tenferro-rs 0.12 alone. The earlier
run `20261101_044737`, on the same host with the same CPU placement and also
before that migration, had normal values:

| 8T cell, median ms | `20261101_044737` | `20261112_201305` |
| --- | ---: | ---: |
| `lstsq` trace | 5.863 | 2494.997 |
| `svd_full` trace | 19.698 | 19318.999 |
| `householder_qr` 256x128 eager | 0.250 | 410.561 |

The slowdown also reached eager cells, so it is not specific to the trace arm.
Between the two runs the tenferro-rs commit changed (`a9f494cc` to `9a850b06`),
as did resolved dependencies (for example `threadteam` 0.2.0 to 0.5.1) and the
harness (`5220eed2` to `918046a6`). Which of these, if any, caused it is unknown.
No ratio from the `20261112_201305` eager or trace cells should be read as an
operation cost.
