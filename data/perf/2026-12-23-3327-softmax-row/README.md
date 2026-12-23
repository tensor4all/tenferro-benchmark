# tenferro-rs#3327: softmax_row, fix vs main (evo2)

This directory archives the intermediate-head and baseline run scripts.

- intermediate fix: `7e5851f6c9765feb0757efc3105e57c2723f4d8a` (reported on tenferro-rs#3327; not committed here)
- main: `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` (contained in tenferro-rs `origin/main`)
- bench: `crates/tenferro-ad/benches/softmax_row.rs` of the fix. main has no such bench, so `setup.sh`
  copies the file there and adds its `[[bench]]` entry to `Cargo.toml`.
- revisions are checked out directly; the harness pin file `pins/tenferro-rs.rev` is not used.
- harness on evo2: `c55c2056b25d43978f6ffd4baa3ae4d8587d76ce`

| job | cell | depends on |
| --- | --- | --- |
| 1551 | build | |
| 1552 | fix, 1T | afterok:1551 |
| 1553 | main, 1T | afterok:1551 |
| 1554 | fix, 8T | afterok:1551 |
| 1555 | main, 8T | afterok:1551 |

`job.sbatch --dry-run` passed for the build and all four cells.

## Collecting

Baseline jobs 1553 (1T) and 1555 (8T) both reached `COMPLETED`. Their rows were collected under [`../2026-12-23-3327-softmax-row-f35823018/results/`](../2026-12-23-3327-softmax-row-f35823018/results/) and reused in the final comparison. Fix jobs 1552 and 1554 were superseded.
