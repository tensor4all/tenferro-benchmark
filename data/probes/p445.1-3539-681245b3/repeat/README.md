# p445.1 repeat — 15 ABBA rounds for the Reshape `reshape` n=262144 cell

Repeat of the single 1–3 % cell from p445.1 (`Reshape` `reshape` n=262144) with
more rounds, per the owner's rule that a cell over 1 % is repeated before the
table is final. Same probe binaries and trees as p445.1 (work folder
`~/work/p445.1-3539-681245b3` on evo2).

## Revisions and binaries

- **BEFORE (pr_base):** `555aa459d1314bff57befeae1ac8eb0e66e7bb52` with the five
  expanded gate example sources overlaid from
  `681245b31c50cc5761f05fabbcbd94d9e6035ff0` (same as p445.1 BEFORE).
- **AFTER (pr_head):** `681245b31c50cc5761f05fabbcbd94d9e6035ff0`.
- **Binaries:** unchanged from p445.1, jobs 10877/10878 (sha256 verified before
  every launch):

| suite | BEFORE binary sha256 | AFTER binary sha256 |
| --- | --- | --- |
| reduce | `62c09b0e31182bb6e1721ea009891be8ba3d3cd233409e09e8f0d6aa260527da` | `18e26be0cd8a60d97a744e55f59cb6a0bdacaf0c682e6b976976f0e986b4572d` |
| indexing | `36b0aeef597cdaf9126359fd8d3f562b5ffdd8d6aac039770fb04e7bdb63ab8e` | `d47261c9daf31f3a85e6ba8ff34b365f48bc5cd73c40c468e068202f22f2f1ef` |
| structural | `c6b652fc4bc2552f2e98f344a9a6365fe133798f2747568eea65f7f3fefee017` | `9ee1c0740e03056f3549d98163cb872c02b57694c0e673292b32ab329d0eb5d3` |
| softmax | `4156bdbb99f06ea4e63550fde394ff92516f4871efef98ef83072313a9569393` | `ae2e985990267bcb6392472a61a442f04d0a3a6b3762a0c47a88cd28c4756732` |
| norm | `f8d09e28ee34e7b257b4583c71f91b0e3b0d62df6176f811ddfbaf4051570f1e` | `2ea7e5d36bbc7a34f2d89a095a0dfe49964893ad2fa0fcaa72196e4fa1f97642` |

Example SHA-256 (identical both arms): reduce `df1b365ef8ac491a4b4b5ed1518b9c2aa3468ff93dfc0172cac2621ba6d7d2a7`,
indexing `d413967562cda9d0365bdd79105201ae31f2e86e70ff7c80bb424bb3daf8e57e`,
structural `75714def477a7e7eeb8d48cd80bc1a9767a8589935f508fe1a492e04fe131459`,
softmax `e73c6048236fd012547c141a91104858edea5102e4d4fc4c5e7bc569c2a77c4a`,
norm `d9b8ffa10ba40ab8b4f769ec7567c75f15d81b76358934a086517d6f0b9c8e03`.

## Protocol

- **Rounds:** 15 ABBA rounds per thread count = 60 launches per thread count,
  30 launches per arm (all five suites in every launch, 33 cells).
- **Pins:** 1T `taskset -c 0` (job `10894`), 4T `taskset -c 0-3` (job `10896`,
  `afterany:10894`).
- **Host / profile:** `EVO-X2`, partition `perf`, `--exclusive`, fixed profile
  (governor `performance`, boost `0`, `scaling_max_freq=3000000`), verified
  before/after every launch; 1 ms `scaling_cur_freq` sampler on observer CPU 8.
- **Plain environment:** the six thread-limit variables (`OMP_NUM_THREADS`,
  `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `BLIS_NUM_THREADS`,
  `RAYON_NUM_THREADS`, `NUMEXPR_NUM_THREADS`) unset.
- **Idle gate:** 3 s (`BENCHMARK_IDLE_WINDOW_SECONDS=3`,
  `BENCHMARK_IDLE_MAX_BUSY=0.05`) before every launch.
- **Slurm:** `A-p445.1-repeat-1t` job `10894` (15 CPUs, 20 min, nice 15000),
  `A-p445.1-repeat-4t` job `10896` (afterany `10894`, 20 min, nice 15000).
  Submitted from the work folder on evo2; scripts under `repeat/scripts/`.
- **Results:** `~/work/p445.1-3539-681245b3/results/repeat-t<1|4>-<job>/`.

## Harvest

From the probe root (`~/work/p445.1-3539-681245b3` on evo2, or this probe
directory once the results are copied into `results/`):

```sh
python3 repeat/scripts/harvest_repeat.py .
```

Reads `results/repeat-t<1|4>-*/{before,after}/launch-*-<suite>/rows.tsv` and
writes `repeat/rows.tsv`, `repeat/rows.csv`, `repeat/summary-arms.tsv`,
`repeat/table.tsv`, `repeat/table.csv`, `repeat/table.md`.

## Status

Jobs submitted; results not yet harvested (the worker ends the turn after
submission and one queue check).
