Harness revision: `3eadb38ceecffc19a8885ab0bb9c71ca5312ea49`

(this branch does not contain main `4bda54003513c03d98c4ec9645188d3ee32dfcab`)

Measured tenferro-rs: `8d22b3ddcbfd4384f4e1c2d84814debf56629024` (the #3082 / #3148 evo2 pin)

The outputs of the first jobs 1072–1079 were lost with the removal of `~/work/p147-3148`; these tables are a re-measurement.

## Measurements

| cell | job | state | start → end (JST) | host / nproc | MHz min/median/max | µs/op median [min–max] | perf samples |
|---|---:|---|---|---|---|---:|---:|
| `compute_t1` | 1367 | COMPLETED | 06:12:41 → 06:18:15 | EVO-X2 / 16 | 2956/2979/2989 | 0.580 [0.554–0.585] | 13235 |
| `compute_t8` | 1368 | COMPLETED | 06:18:15 → 06:19:07 | EVO-X2 / 16 | 2924/2980/2988 | 0.821 [0.815–0.832] | 18946 |
| `untracked_t1` | 1369 | COMPLETED | 06:19:07 → 06:19:45 | EVO-X2 / 16 | 2969/2980/2983 | 1.074 [1.047–1.099] | 11749 |
| `untracked_t8` | 1370 | COMPLETED | 06:19:45 → 06:20:29 | EVO-X2 / 16 | 2932/2976/2986 | 1.297 [1.278–1.355] | 14855 |
| `tracked_fwd_t1` | 1371 | COMPLETED | 06:20:29 → 06:21:31 | EVO-X2 / 16 | 2955/2981/2987 | 1.497 [1.487–1.508] | 23207 |
| `tracked_fwd_t8` | 1372 | COMPLETED | 06:21:31 → 06:22:38 | EVO-X2 / 16 | 2918/2981/2989 | 1.823 [1.820–1.827] | 25776 |
| `tracked_bwd_t1` | 1373 | COMPLETED | 06:22:38 → 06:23:33 | EVO-X2 / 16 | 2962/2979/2985 | 4.128 [4.090–4.171] | 20268 |
| `tracked_bwd_t8` | 1374 | COMPLETED | 06:23:33 → 06:24:32 | EVO-X2 / 16 | 2922/2976/2987 | 4.806 [4.775–4.820] | 22628 |

## Gaps

| gap | µs | functions listed to reach 80% | their sum / gap | largest five positive (delta µs) |
|---|---:|---:|---:|---|
| untracked_t1 − compute_t1 | 0.495 | 18 | 80.5% | `_int_free` +0.0656; `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` +0.0366; `__memmove_avx512_unaligned_erms` +0.0302; `cfree@GLIBC_2.2.5` +0.0251; `<tenferro_tensor::types::TypedTensor>::physical_layout` +0.0251 |
| untracked_t8 − compute_t8 | 0.476 | 15 | 80.4% | `__memmove_avx512_unaligned_erms` +0.0615; `_int_free` +0.0565; `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` +0.0331; `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` +0.0313; `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_in_session` +0.0251 |
| compute_t8 − compute_t1 | 0.241 | 13 | 80.9% | `[k] 0xffffffff9b200080` +0.0429; `<threadteam::reserve::Team>::try_exec` +0.0327; `<tenferro_cpu::engine::CpuEngine as tenferro_tensor::backend::TensorAnalytic>::exp_read` +0.0259; `strided_basic::map_view::map_into_uninit_with_kernel` +0.0171; `<threadteam::reserve::LeaderGuard as core::ops::drop::Drop>::drop` +0.0117 |
| untracked_t8 − untracked_t1 | 0.223 | 15 | 81.3% | `[k] 0xffffffff9b200080` +0.0413; `__memmove_avx512_unaligned_erms` +0.0300; `<threadteam::reserve::Team>::try_exec` +0.0164; `<tenferro_cpu::engine::CpuEngine as tenferro_tensor::backend::TensorAnalytic>::exp_read` +0.0146; `<tenferro_cpu::contraction::ExecutionResources>::exec` +0.0119 |
| tracked_fwd_t1 − untracked_t1 | 0.422 | 3 | 87.4% | `malloc_consolidate` +0.1749; `_int_malloc` +0.1077; `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler>::recycle` +0.0865 |
| tracked_fwd_t8 − untracked_t8 | 0.526 | 3 | 83.2% | `malloc_consolidate` +0.1982; `_int_malloc` +0.1457; `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler>::recycle` +0.0935 |
| tracked_bwd_t1 − untracked_t1 | 3.053 | 47 | 80.0% | `malloc_consolidate` +0.2884; `_int_malloc` +0.2655; `__memmove_avx512_unaligned_erms` +0.2417; `unlink_chunk.isra.0` +0.1684; `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler>::recycle` +0.1246 |
| tracked_bwd_t8 − untracked_t8 | 3.509 | 54 | 80.0% | `malloc_consolidate` +0.3084; `_int_malloc` +0.2985; `__memmove_avx512_unaligned_erms` +0.2321; `unlink_chunk.isra.0` +0.1703; `_int_free` +0.1406 |

How to read the gap table: delta = share_A × µs_A − share_B × µs_B over perf self-sample shares. A share is a symbol's (or line's) sample count in `perf_symbol_srcline.txt` divided by the cell's full sample count, the sum of all rows of `perf_pid.txt`; that is the "perf samples" column. Rows under the report's 0.01% limit are in the denominator and in no function, so listed shares do not add up to 100%. The 80% figure accumulates positive contributors only; negative offsets exist and are listed per gap in `attribution-tables.md`, so it is not a partition of the gap. Named functions include libc allocator and memmove symbols, whose file:line is inside glibc, not at the tenferro call site. Kernel addresses are unresolved (`kptr_restrict=1`, no kallsyms used).

## Collection

One `sbatch --exclusive` job per cell on the evo2 `perf` partition, after `--test` dry run:

```bash
TENFERRO_REF=8d22b3ddcbfd4384f4e1c2d84814debf56629024 EVO2_SSH= EVO2_PERF_ROOT=$HOME/work/p147-3148-r2/results \
  scripts/evo2/submit_perf_cells.sh
scripts/evo2/analyze_perf_attribution.py <results root>
```

Threads: each cell sets OMP/OPENBLAS/MKL/RAYON/TORCH thread variables to 1 or 8 and pins with `taskset -c 0` or `0-7`. `perf.data` is not committed. Home paths are replaced by `<home>`.
