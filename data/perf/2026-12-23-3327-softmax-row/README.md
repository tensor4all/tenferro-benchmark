# tenferro-rs#3327: softmax_row, fix vs main (evo2)

Status 2026-12-23 12:20 JST: jobs submitted, **no rows yet**.

- fix: `7e5851f6c9765feb0757efc3105e57c2723f4d8a`
- main: `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` (contained in tenferro-rs `origin/main`)
- bench: `crates/tenferro-ad/benches/softmax_row.rs` of the fix. main has no such bench, so `setup.sh`
  copies the file there and adds its `[[bench]]` entry to `Cargo.toml`.
- revisions are checked out directly; the harness pin file `pins/tenferro-rs.rev` is not used.
- harness on evo2: `c55c2056b25d43978f6ffd4baa3ae4d8587d76ce`
- work directory on evo2: `~/work/tenferro-3327-p209.1/`

| job | cell | depends on |
| --- | --- | --- |
| 1551 | build | |
| 1552 | fix, 1T | afterok:1551 |
| 1553 | main, 1T | afterok:1551 |
| 1554 | fix, 8T | afterok:1551 |
| 1555 | main, 8T | afterok:1551 |

`job.sbatch --dry-run` passed for the build and all four cells.

## Collecting

Copy `~/work/tenferro-3327-p209.1/results/*/{rows.tsv,meta.txt}` into `results/` here, then run
`python3 -I compare.py <this directory>`. Logs are in `~/work/tenferro-3327-p209.1/logs/`.
