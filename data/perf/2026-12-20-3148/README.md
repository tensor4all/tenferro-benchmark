# evo2 perf attribution of tenferro-rs 8d22b3ddcbfd4384f4e1c2d84814debf56629024 (#3148)

## Provenance and method

- **tenferro-rs:** `8d22b3ddcbfd4384f4e1c2d84814debf56629024` (the evo2 pin in #3082/#3148; 202 commits behind `main` at measurement time, so it does not contain `main`). Chosen because #3082/#3148 quote the evo2 table at this pin, and this run reproduces that table at the same revision.
- **Harness:** `tenferro-benchmark` `f3abfa168c47e0edc53be0a55bf14de92ec7c1f5`, binary `perf_issue_case` (the `latency_exp_chain` case, `src/bin/perf_issue_case/latency_exp_chain.rs`). `pins/tenferro-rs.rev` was set to `8d22b3dd` and `Cargo.lock` was re-resolved for that pin (`cpueinsum 0.19.0`, `threadteam 0.6.1`, `strided-* 0.18.0`, `tcontract 0.21.0`). `src/bin/perf_issue_case*` is identical between `f3abfa16` and current `main`.
- **Build:** `cargo build --release --no-default-features --features native --bin perf_issue_case`, `CARGO_BUILD_JOBS=4`, `RUSTFLAGS=-C force-frame-pointers=yes`, `CARGO_PROFILE_RELEASE_DEBUG=2`, `CARGO_PROFILE_RELEASE_STRIP=false`. The binary carries the global `CountingAllocator` (wraps `System`; counting off during timing) as in the #3082 audit.
- **Job:** one Slurm job, **job 612**, partition **perf**, `--exclusive`, 16 CPUs, 29000M, 30 min limit, wall time **00:11:14** (build 4m47s; all 8 cells ran sequentially in the same allocation). `sbatch --test-only` passed before submission.
- **Host:** evo2 (`EVO-X2`), AMD Ryzen AI MAX+ 395, 16 logical CPUs (SMT off), governor `performance`, boost `0`, `scaling_max_freq=3000000`, Rust 1.100.0, perf 7.0.14. Host `perf_event_paranoid=1`; partition `perf`: `AllowAccounts=ALL`, `AllowGroups=ALL`, `MaxTime=00:30:00`.
- **Case:** f32 `[2,2]` `exp` chain, slope `(median(N=100) − median(N=10))/90` over 3 alternating rounds (5 warmups, 9 samples, 10 ms target). `compute-only` = `forward_direct_vs_inference`; `untracked` = `forward_eager_untracked`; `tracked-forward` = `forward_eager_tracked` (matches #3082's forward-only tracked arm); `tracked-fwd+bwd` = `forward_backward_eager_tracked` (current `cpu/latency` arm, included for completeness).
- **Perf:** `perf record -F 499 -g --call-graph dwarf` over the timed N=100 loop, `taskset -c 0` (1T) or `0-7` (8T); `perf report --stdio -g none --no-children --sort symbol|srcline|symbol,srcline --percent-limit 0.01`. Shares are self-sample shares as printed by perf. Raw `perf.data` and full reports stay on evo2 in `~/work/p161-3148/cells/<cell>/`.
- **Kernel symbols:** perf could not resolve kernel IPs because `kptr_restrict=1` (`0xffffffff...` in the raw reports). The matching Ubuntu kernel image (`linux-image-unsigned-7.0.0-44-generic_7.0.0-44.44~24.04.1_amd64.deb`, build-id `648896d33fd5f483940e127f812657f61bf372bd`) was extracted and its kallsyms recovered; the KASLR slide is `0x1a200000` (`_text` runtime `0xffffffff9b200000`), verified by mapping the sampled IPs onto `entry_SYSCALL_64`, `do_syscall_64`, `futex_wake`, etc. Kernel rows below use those names; no kernel DWARF line info is available (root-only `/boot/System.map-*`), so kernel entries are named symbols without file:line.

## Measurement rows

| cell | arm | threads | µs/op median [min–max] | N=10 ns/chain | N=100 ns/chain | perf samples | cell wall |
|---|---|---:|---:|---:|---:|---:|---:|
| `compute_t1` | compute-only 1T | 1 | 0.563 [0.543–0.566] | 5597.5 | 56327.2 | 13323 | 37 s |
| `compute_t8` | compute-only 8T | 8 | 0.824 [0.809–0.838] | 8419.7 | 82442.5 | 18646 | 47 s |
| `untracked_t1` | untracked 1T | 1 | 1.025 [1.022–1.039] | 10323.3 | 102585.7 | 11702 | 34 s |
| `untracked_t8` | untracked 8T | 8 | 1.305 [1.305–1.323] | 12765.2 | 130319.6 | 14634 | 40 s |
| `tracked_fwd_t1` | tracked-forward 1T | 1 | 1.498 [1.478–1.504] | 15260.5 | 150138.8 | 23003 | 57 s |
| `tracked_fwd_t8` | tracked-forward 8T | 8 | 1.841 [1.797–1.881] | 18316.0 | 184000.8 | 25430 | 62 s |
| `tracked_bwd_t1` | tracked-fwd+bwd 1T | 1 | 4.105 [4.082–4.130] | 53852.9 | 423645.8 | 20173 | 52 s |
| `tracked_bwd_t8` | tracked-fwd+bwd 8T | 8 | 4.749 [4.739–4.768] | 60984.5 | 488389.8 | 22634 | 56 s |

Derived gaps on `8d22b3dd`:

- **untracked − compute-only, 1T:** 1.025 − 0.563 = **0.462 µs** (issue table: 0.47 µs).
- **compute-only 8T − 1T:** 0.824 − 0.563 = **0.261 µs** (issue table: 0.28 µs).
- **untracked − compute-only, 8T:** 1.305 − 0.824 = **0.481 µs**.
- **untracked 8T − 1T:** 1.305 − 1.025 = **0.280 µs**.
- **tracked-forward − untracked, 1T:** 1.498 − 1.025 = **0.473 µs** (issue table: 0.59 µs).
- **tracked-forward 8T − 1T:** 1.841 − 1.498 = **0.343 µs**.

The two headline gaps reproduce at `8d22b3dd` (0.462 vs 0.47 µs; 0.261 vs 0.28 µs). The earlier report `docs/perf-3148-evo2-attribution.md` ran at `52861eea` (5 days newer, including the eager overhead/allocation changes merged after `8d22b3dd`) and saw only 0.211 µs and 0.018 µs there.

## Top symbols (self-sample shares)

Shares in the top-symbol tables below and in the gap-attribution share columns are from
`perf_symbol_srcline.txt` (`perf report --sort symbol,srcline`, aggregated by symbol), not the
`--sort symbol` excerpts in `perf-report-excerpts.txt`; the two reports differ for a few inlined
symbols.

### `compute_t1` (compute-only 1T, 13323 samples)

| share | samples | symbol |
|---:|---:|---|
| 14.14% | 1883 | `__memmove_avx512_unaligned_erms` |
| 7.72% | 1025 | `tenferro_cpu::analytic::typed_unary_view_tensor_with_pool::<...>` |
| 6.94% | 924 | `tenferro_tensor::capability::capability_entry` |
| 6.88% | 916 | `strided_view::injectivity::interleaved_block` |
| 4.05% | 539 | `strided_basic::map_view::map_into_uninit_with_kernel::<...>` |
| 3.69% | 492 | `tenferro_tensor::types::typed::construct::try_typed_tensor_from_vec_col_major::<...>` |
| 3.58% | 477 | `<tinyvec::tinyvec::TinyVec<[usize; 8]> as FromIterator<usize>>::from_iter::<...>` |
| 3.57% | 476 | `<tenferro_cpu::engine::CpuEngine as tenferro_tensor::backend::TensorAnalytic>::exp_read` |
| 3.39% | 452 | `<strided_view::view::StridedViewMut<core::mem::maybe_uninit::MaybeUninit<f32>>>::from_meta` |
| 2.93% | 391 | `<tenferro_cpu_basic::pooled_uninit_output::PooledUninitOutput<f32>>::new::<&[usize]>` |
| 2.43% | 324 | `tenferro_tensor_core::col_major_strides` |
| 2.38% | 317 | `tenferro_cpu::analytic::exp_read_with_pool` |

### `compute_t8` (compute-only 8T, 18646 samples)
| share | samples | symbol |
|---:|---:|---|
| 10.25% | 1902 | `__memmove_avx512_unaligned_erms` |
| 5.75% | 1063 | `[k] entry_SYSCALL_64` |
| 5.46% | 1014 | `<tenferro_cpu::engine::CpuEngine as tenferro_tensor::backend::TensorAnalytic>::exp_read` |
| 4.72% | 876 | `tenferro_tensor::capability::capability_entry` |
| 4.57% | 849 | `strided_basic::map_view::map_into_uninit_with_kernel::<...>` |
| 4.12% | 765 | `strided_view::injectivity::interleaved_block` |
| 3.79% | 704 | `<threadteam::reserve::Team>::try_exec` |
| 3.67% | 682 | `tenferro_cpu::analytic::typed_unary_view_tensor_with_pool::<...>` |
| 2.79% | 518 | `<tenferro_cpu_basic::pooled_uninit_output::PooledUninitOutput<f32>>::new::<&[usize]>` |
| 2.26% | 420 | `tenferro_tensor::types::typed::construct::try_typed_tensor_from_vec_col_major::<...>` |

### `untracked_t1` (untracked 1T, 11702 samples)
| share | samples | symbol |
|---:|---:|---|
| 9.92% | 1161 | `__memmove_avx512_unaligned_erms` |
| 4.86% | 569 | `_int_free` |
| 4.29% | 503 | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| 3.55% | 416 | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| 3.44% | 404 | `<tenferro_tensor::types::TypedTensor<num_complex::Complex<f64>>>::physical_layout` |
| 3.43% | 400 | `tenferro_tensor::capability::capability_entry` |
| 3.26% | 381 | `strided_view::injectivity::interleaved_block` |
| 3.02% | 354 | `tenferro_cpu::analytic::typed_unary_view_tensor_with_pool::<...>` |
| 2.96% | 347 | `strided_basic::map_view::map_into_uninit_with_kernel::<...>` |
| 2.47% | 289 | `<tenferro_runtime::checkpoint::RetainedValue>::is_owner_layout` |

### `untracked_t8` (untracked 8T, 14634 samples)
| share | samples | symbol |
|---:|---:|---|
| 10.42% | 1515 | `__memmove_avx512_unaligned_erms` |
| 4.16% | 606 | `_int_free` |
| 3.43% | 499 | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| 3.23% | 470 | `[k] entry_SYSCALL_64` |
| 3.15% | 457 | `strided_basic::map_view::map_into_uninit_with_kernel::<...>` |
| 2.93% | 427 | `<tenferro_tensor::types::TypedTensor<num_complex::Complex<f64>>>::physical_layout` |
| 2.67% | 389 | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| 2.62% | 381 | `strided_view::injectivity::interleaved_block` |
| 2.59% | 377 | `tenferro_cpu::analytic::typed_unary_view_tensor_with_pool::<...>` |
| 2.41% | 351 | `tenferro_tensor::capability::capability_entry` |

### `tracked_fwd_t1` (tracked-forward 1T, 23003 samples)
| share | samples | symbol |
|---:|---:|---|
| 11.45% | 2734 | `malloc_consolidate` |
| 7.60% | 1751 | `_int_malloc` |
| 6.50% | 1480 | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle` |
| 5.61% | 1279 | `_int_free` |
| 5.11% | 1196 | `unlink_chunk.isra.0` |
| 5.11% | 1167 | `__memmove_avx512_unaligned_erms` |
| 3.75% | 856 | `core::ptr::drop_glue::<tenferro_ad::eager::residuals::ResidualNode>` |
| 2.95% | 672 | `cfree@GLIBC_2.2.5` |
| 2.81% | 642 | `tenferro_tensor_core::col_major_strides` |
| 2.52% | 575 | `malloc` |

### `tracked_fwd_t8` (tracked-forward 8T, 25430 samples)
| share | samples | symbol |
|---:|---:|---|
| 10.27% | 2706 | `malloc_consolidate` |
| 8.16% | 2074 | `_int_malloc` |
| 6.10% | 1538 | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle` |
| 5.07% | 1312 | `unlink_chunk.isra.0` |
| 4.77% | 1203 | `__memmove_avx512_unaligned_erms` |
| 4.61% | 1161 | `_int_free` |
| 3.60% | 906 | `[k] entry_SYSCALL_64` |
| 3.55% | 895 | `cfree@GLIBC_2.2.5` |
| 3.31% | 836 | `core::ptr::drop_glue::<tenferro_ad::eager::residuals::ResidualNode>` |
| 2.54% | 638 | `malloc` |

### `tracked_bwd_t1` (tracked-fwd+bwd 1T, 20173 samples)
| share | samples | symbol |
|---:|---:|---|
| 8.38% | 1687 | `__memmove_avx512_unaligned_erms` |
| 7.06% | 1451 | `malloc_consolidate` |
| 6.72% | 1366 | `_int_malloc` |
| 4.34% | 874 | `_int_free` |
| 3.94% | 810 | `unlink_chunk.isra.0` |
| 3.64% | 731 | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle` |
| 2.40% | 482 | `tenferro_ad::eager::variants::backward_by_variants` |
| 2.06% | 415 | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| 1.84% | 371 | `cfree@GLIBC_2.2.5` |
| 1.74% | 351 | `core::ptr::drop_glue::<tenferro_ad::eager::residuals::ResidualNode>` |

### `tracked_bwd_t8` (tracked-fwd+bwd 8T, 22634 samples)
| share | samples | symbol |
|---:|---:|---|
| 8.80% | 1978 | `__memmove_avx512_unaligned_erms` |
| 6.48% | 1474 | `_int_malloc` |
| 6.36% | 1464 | `malloc_consolidate` |
| 3.75% | 844 | `_int_free` |
| 3.46% | 800 | `unlink_chunk.isra.0` |
| 3.01% | 673 | `tenferro_ad::eager::variants::backward_by_variants` |
| 2.94% | 659 | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle` |
| 2.69% | 596 | `[k] entry_SYSCALL_64` |
| 2.01% | 452 | `cfree@GLIBC_2.2.5` |
| 1.99% | 447 | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |


## Gap attribution

Group summary (deltas from the same self-sample shares multiplied by each arm's µs/op):

| gap | dominant groups |
|---|---|
| untracked − compute-only, 1T (0.462 µs) | eager/checkpoint/AD +0.221 µs (47.9%), glibc malloc/free/cfree +0.098 µs (21.3%), tenferro cpu/tensor layout+compute +0.073 µs (15.7%), `__memmove` +0.022 µs (4.8%) |
| compute-only 8T − 1T (0.261 µs) | kernel +0.117 µs (44.7%: syscall entry/exit +0.077 µs = 29.3%, futex +0.038 µs = 14.4%), `threadteam::*` +0.066 µs (25.3%), libc `syscall` +0.013 µs (4.9%), tenferro cpu/tensor compute +0.059 µs (22.6%) |
| untracked − compute-only, 8T (0.481 µs) | eager/checkpoint/AD +0.223 µs (46.4%), glibc malloc/free/cfree +0.105 µs (21.7%), tenferro cpu/tensor +0.066 µs (13.7%), `__memmove` +0.052 µs (10.7%) |
| untracked 8T − 1T (0.280 µs) | kernel +0.102 µs (36.3%), `threadteam::*` +0.057 µs (20.4%), libc `syscall` +0.010 µs (3.7%), `__memmove` +0.034 µs (12.3%), tenferro cpu/tensor +0.052 µs (18.7%) |

### untracked − compute-only, 1T: `untracked_t1` 1.025 − `compute_t1` 0.563 = 0.462 µs

Parsed decomposition: positive 0.532 µs, negative -0.072 µs, net 0.460 µs.

**By named function** (positive contributors until cumulative ≥80% of the gap):

| delta µs | share A | share B | cum / gap | function | dominant file:line |
|---:|---:|---:|---:|---|---|
| +0.0498 | 4.86% | 0.00% | 10.8% | `_int_free` | `./malloc/malloc.c:4658` |
| +0.0364 | 3.55% | 0.00% | 18.7% | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` | `tenferro-rs/crates/tenferro-ad/src/eager.rs:212` |
| +0.0334 | 4.29% | 1.88% | 25.9% | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` | `cargo/tinyvec-1.13.3/src/tinyvec.rs:1584` |
| +0.0269 | 3.44% | 1.49% | 31.7% | `<tenferro_tensor::types::TypedTensor<num_complex::Complex<f64>>>::physical_layout` | `cargo/tinyvec-1.13.3/src/tinyvec.rs:132` |
| +0.0253 | 2.47% | 0.00% | 37.2% | `<tenferro_runtime::checkpoint::RetainedValue>::is_owner_layout` | `rustc/library/core/src/slice/cmp.rs:154` |
| +0.0242 | 2.36% | 0.00% | 42.5% | `malloc` | `./malloc/malloc.c:3354` |
| +0.0226 | 2.20% | 0.00% | 47.3% | `cfree@GLIBC_2.2.5` | `./malloc/malloc.c:3398` |
| +0.0220 | 9.92% | 14.14% | 52.1% | `__memmove_avx512_unaligned_erms` | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:380` |
| +0.0218 | 2.13% | 0.00% | 56.8% | `<tenferro_runtime::checkpoint::RetainedValue>::from_owned_tensor` | `tenferro-rs/crates/tenferro-runtime/src/checkpoint.rs:148` |
| +0.0192 | 1.87% | 0.00% | 61.0% | `<tenferro_runtime::checkpoint::RetainedValue>::tensor_read` | `rustc/library/core/src/result.rs:1490` |
| +0.0165 | 1.61% | 0.00% | 64.6% | `tenferro_ad::eager::ops::single_session_output` | `tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:423` |
| +0.0163 | 1.59% | 0.00% | 68.1% | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_in_session` | `tenferro-rs/crates/tenferro-ad/src/eager_exec.rs:0` |
| +0.0147 | 1.43% | 0.00% | 71.3% | `<tenferro_ad::eager::EagerTensor>::new_untracked_value_record` | `rustc/library/alloc/src/sync.rs:447` |
| +0.0144 | 1.40% | 0.00% | 74.4% | `<alloc::sync::Arc<tenferro_runtime::checkpoint::RetainedValue>>::drop_slow` | `rustc/library/alloc/src/alloc.rs:205` |
| +0.0117 | 1.98% | 1.52% | 76.9% | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle` | `rustc/library/alloc/src/collections/btree/search.rs:235` |
| +0.0106 | 1.27% | 0.43% | 79.2% | `<tinyvec::tinyvec::TinyVec<[isize; 8]>>::reserve` | `cargo/tinyvec-1.13.3/src/tinyvec.rs:565` |
| +0.0092 | 1.60% | 1.27% | 81.2% | `tenferro_cpu_basic::typed_view_from_view::<...>` | `rustc/library/core/src/ptr/non_null.rs:1663` |

Top negative function offsets:

| delta µs | share A | share B | function | dominant file:line |
|---:|---:|---:|---|---|
| -0.0125 | 3.02% | 7.72% | `tenferro_cpu::analytic::typed_unary_view_tensor_with_pool::<...>` | `rustc/library/core/src/result.rs:2177` |
| -0.0106 | 0.83% | 3.39% | `<strided_view::view::StridedViewMut<core::mem::maybe_uninit::MaybeUninit<f32>>>::from_meta` | `cargo/strided-view-0.18.0/src/view.rs:914` |
| -0.0085 | 1.14% | 3.58% | `<tinyvec::tinyvec::TinyVec<[usize; 8]> as FromIterator<usize>>::from_iter::<...>` | `cargo/tinyvec-1.13.3/src/tinyvec.rs:1584` |
| -0.0074 | 0.48% | 2.18% | `<tenferro_tensor::types::HostData<f32> as core::ops::drop::Drop>::drop` | `tenferro-rs/crates/tenferro-tensor/src/types/typed/group_owner.rs:58` |
| -0.0064 | 0.71% | 2.43% | `tenferro_tensor_core::col_major_strides` | `tenferro-rs/crates/tenferro-tensor-core/src/lib.rs:367` |
| -0.0053 | 3.26% | 6.88% | `strided_view::injectivity::interleaved_block` | `rustc/library/core/src/num/uint_macros.rs:3242` |
| -0.0039 | 3.43% | 6.94% | `tenferro_tensor::capability::capability_entry` | `tenferro-rs/crates/tenferro-tensor/src/capability.rs:30` |
| -0.0035 | 0.00% | 0.63% | `perf_issue_case::latency_exp_chain::run::{closure#0}` | `src/bin/perf_issue_case/latency_exp_chain.rs:72` |

Top file:line rows (first 20 of the full table in `attribution-tables.md`, which reaches 80% at 86 rows):

Positive 0.569 µs, negative -0.119 µs.
| delta µs | share A | share B | cum / gap | file:line | dominant function |
|---:|---:|---:|---:|---|---|
| +0.0199 | 3.52% | 2.88% | 4.3% | `rustc/library/core/src/ptr/mod.rs:848` | `core::ptr::drop_glue::<tenferro_tensor::types::Tensor>` |
| +0.0168 | 2.40% | 1.39% | 7.9% | `rustc/library/core/src/result.rs:0` | `tenferro_cpu::analytic::typed_unary_view_tensor_with_pool::<...>` |
| +0.0136 | 1.33% | 0.00% | 10.9% | `rustc/library/alloc/src/alloc.rs:205` | `<alloc::sync::Arc<tenferro_runtime::checkpoint::RetainedValue>>::drop_slow` |
| +0.0135 | 1.55% | 0.42% | 13.8% | `rustc/library/core/src/result.rs:1490` | `<tenferro_runtime::checkpoint::RetainedValue>::tensor_read` |
| +0.0113 | 1.10% | 0.00% | 16.3% | `./malloc/malloc.c:4658` | `_int_free` |
| +0.0096 | 1.23% | 0.53% | 18.3% | `cargo/tinyvec-1.13.3/src/tinyvec.rs:565` | `<tinyvec::tinyvec::TinyVec<[isize; 8]>>::reserve` |
| +0.0091 | 0.89% | 0.00% | 20.3% | `rustc/library/alloc/src/sync.rs:447` | `<tenferro_ad::eager::EagerTensor>::new_untracked_value_record` |
| +0.0090 | 0.88% | 0.00% | 22.3% | `./malloc/malloc.c:4547` | `_int_free` |
| +0.0090 | 0.98% | 0.19% | 24.2% | `cargo/tinyvec-1.13.3/src/tinyvec.rs:132` | `<tenferro_tensor::types::TypedTensor<num_complex::Complex<f64>>>::physical_layout` |
| +0.0083 | 0.81% | 0.00% | 26.0% | `./malloc/malloc.c:3354` | `malloc` |
| +0.0075 | 0.73% | 0.00% | 27.6% | `tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:423` | `tenferro_ad::eager::ops::single_session_output` |
| +0.0074 | 0.72% | 0.00% | 29.2% | `tenferro-rs/crates/tenferro-runtime/src/checkpoint.rs:313` | `<tenferro_runtime::checkpoint::RetainedValue>::is_owner_layout` |
| +0.0070 | 0.68% | 0.00% | 30.7% | `./malloc/malloc.c:3398` | `cfree@GLIBC_2.2.5` |
| +0.0068 | 0.66% | 0.00% | 32.2% | `rustc/library/alloc/src/alloc.rs:158` | `<tenferro_ad::eager::EagerTensor>::new_untracked_value_record` |
| +0.0067 | 0.87% | 0.40% | 33.7% | `rustc/library/core/src/slice/cmp.rs:154` | `<tenferro_runtime::checkpoint::RetainedValue>::is_owner_layout` |
| +0.0063 | 0.71% | 0.18% | 35.0% | `rustc/library/alloc/src/collections/btree/search.rs:235` | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle` |
| +0.0063 | 0.61% | 0.00% | 36.4% | `tenferro-rs/crates/tenferro-runtime/src/checkpoint.rs:148` | `<tenferro_runtime::checkpoint::RetainedValue>::from_owned_tensor` |
| +0.0057 | 0.56% | 0.00% | 37.6% | `./malloc/malloc.c:4495` | `_int_free` |
| +0.0056 | 0.55% | 0.00% | 38.8% | `rustc/library/alloc/src/alloc.rs:156` | `alloc::boxed::box_new_uninit` |
| +0.0054 | 0.53% | 0.00% | 40.0% | `rustc/library/alloc/src/boxed.rs:305` | `<tenferro_runtime::checkpoint::RetainedValue>::from_owned_tensor` |

### compute-only 8T − 1T: `compute_t8` 0.824 − `compute_t1` 0.563 = 0.261 µs

Parsed decomposition: positive 0.316 µs, negative -0.062 µs, net 0.255 µs.

**By named function** (positive contributors until cumulative ≥80% of the gap):

| delta µs | share A | share B | cum / gap | function | dominant file:line |
|---:|---:|---:|---:|---|---|
| +0.0474 | 5.75% | 0.00% | 18.2% | `[k] entry_SYSCALL_64` | `(kernel symbol; no DWARF line)` |
| +0.0312 | 3.79% | 0.00% | 30.2% | `<threadteam::reserve::Team>::try_exec` | `cargo/threadteam-0.6.1/src/reserve.rs:358` |
| +0.0249 | 5.46% | 3.57% | 39.7% | `<tenferro_cpu::engine::CpuEngine as tenferro_tensor::backend::TensorAnalytic>::exp_read` | `tenferro-rs/crates/tenferro-cpu/src/exec_session.rs:225` |
| +0.0148 | 4.57% | 4.05% | 45.4% | `strided_basic::map_view::map_into_uninit_with_kernel::<...>` | `cargo/strided-basic-0.18.0/src/kernel.rs:834` |
| +0.0128 | 1.55% | 0.00% | 50.3% | `syscall` | `../sysdeps/unix/sysv/linux/x86_64/syscall.S:37` |
| +0.0122 | 1.48% | 0.00% | 55.0% | `<threadteam::reserve::LeaderGuard as core::ops::drop::Drop>::drop` | `cargo/threadteam-0.6.1/src/reserve.rs:42` |
| +0.0108 | 1.31% | 0.00% | 59.1% | `[k] do_syscall_64` | `(kernel symbol; no DWARF line)` |
| +0.0091 | 1.10% | 0.00% | 62.6% | `<std::thread::local::LocalKey<core::cell::Cell<usize>>>::with::<threadteam::pin::available::{closure#0}, usize>` | `rustc/library/std/src/thread/local.rs:462` |
| +0.0088 | 1.07% | 0.00% | 66.0% | `[k] entry_SYSRETQ_unsafe_stack` | `(kernel symbol; no DWARF line)` |
| +0.0088 | 1.79% | 1.06% | 69.3% | `<tenferro_cpu::contraction::ExecutionResources>::exec` | `cargo/tcontract-exec-0.16.0/src/exec.rs:105` |
| +0.0074 | 0.90% | 0.00% | 72.2% | `[k] __futex_hash` | `(kernel symbol; no DWARF line)` |
| +0.0065 | 2.79% | 2.93% | 74.7% | `<tenferro_cpu_basic::pooled_uninit_output::PooledUninitOutput<f32>>::new::<&[usize]>` | `tenferro-rs/crates/tenferro-cpu-basic/src/pooled_uninit_output.rs:97` |
| +0.0064 | 0.78% | 0.00% | 77.1% | `<threadteam::exec::Exec>::pays` | `cargo/threadteam-0.6.1/src/exec.rs:320` |
| +0.0063 | 0.76% | 0.00% | 79.5% | `[k] get_futex_key` | `(kernel symbol; no DWARF line)` |
| +0.0062 | 1.76% | 1.47% | 81.9% | `<tenferro_cpu_basic::pooled_uninit_output::PooledUninitOutput<f32>>::as_uninit_view_mut` | `tenferro-rs/crates/tenferro-cpu-basic/src/pooled_uninit_output.rs:210` |

Top negative function offsets:

| delta µs | share A | share B | function | dominant file:line |
|---:|---:|---:|---|---|
| -0.0144 | 0.70% | 3.58% | `<tinyvec::tinyvec::TinyVec<[usize; 8]> as FromIterator<usize>>::from_iter::<...>` | `cargo/tinyvec-1.13.3/src/tinyvec.rs:1581` |
| -0.0133 | 3.67% | 7.72% | `tenferro_cpu::analytic::typed_unary_view_tensor_with_pool::<...>` | `rustc/library/core/src/result.rs:2177` |
| -0.0086 | 0.62% | 2.43% | `tenferro_tensor_core::col_major_strides` | `tenferro-rs/crates/tenferro-tensor-core/src/lib.rs:367` |
| -0.0072 | 1.45% | 3.39% | `<strided_view::view::StridedViewMut<core::mem::maybe_uninit::MaybeUninit<f32>>>::from_meta` | `cargo/strided-view-0.18.0/src/view.rs:914` |
| -0.0048 | 4.12% | 6.88% | `strided_view::injectivity::interleaved_block` | `rustc/library/core/src/num/uint_macros.rs:3242` |
| -0.0031 | 0.00% | 0.55% | `<tcontract_exec::exec::Exec>::serial_with_workspace` | `cargo/tcontract-exec-0.16.0/src/host.rs:61` |
| -0.0022 | 2.26% | 3.69% | `tenferro_tensor::types::typed::construct::try_typed_tensor_from_vec_col_major::<...>` | `rustc/library/core/src/result.rs:966` |
| -0.0016 | 1.43% | 2.38% | `tenferro_cpu::analytic::exp_read_with_pool` | `rustc/library/core/src/result.rs:1490` |

Top file:line rows (the full table in `attribution-tables.md` reaches 80% at 31 rows):

Positive 0.379 µs, negative -0.126 µs.
| delta µs | share A | share B | cum / gap | file:line | dominant function |
|---:|---:|---:|---:|---|---|
| +0.0474 | 5.75% | 0.00% | 18.2% | `[k] entry_SYSCALL_64` | `[k] entry_SYSCALL_64` |
| +0.0119 | 2.94% | 2.18% | 22.8% | `tenferro-rs/crates/tenferro-cpu/src/exec_session.rs:225` | `<tenferro_cpu::engine::CpuEngine as tenferro_tensor::backend::TensorAnalytic>::exp_read` |
| +0.0108 | 1.31% | 0.00% | 26.9% | `[k] do_syscall_64` | `[k] do_syscall_64` |
| +0.0088 | 1.07% | 0.00% | 30.3% | `[k] entry_SYSRETQ_unsafe_stack` | `[k] entry_SYSRETQ_unsafe_stack` |
| +0.0085 | 1.05% | 0.02% | 33.6% | `rustc/library/std/src/thread/local.rs:462` | `<std::thread::local::LocalKey<core::cell::Cell<usize>>>::with::<threadteam::pin::available::{closure#0}, usize>` |
| +0.0081 | 1.08% | 0.14% | 36.7% | `rustc/library/core/src/mem/manually_drop.rs:181` | `<tenferro_cpu::engine::CpuEngine as tenferro_tensor::backend::TensorAnalytic>::exp_read` |
| +0.0074 | 0.90% | 0.00% | 39.5% | `[k] __futex_hash` | `[k] __futex_hash` |
| +0.0073 | 0.88% | 0.00% | 42.3% | `cargo/threadteam-0.6.1/src/reserve.rs:42` | `<threadteam::reserve::LeaderGuard as core::ops::drop::Drop>::drop` |
| +0.0063 | 1.28% | 0.76% | 44.7% | `rustc/library/core/src/iter/adapters/zip.rs:300` | `strided_view::injectivity::validate_injective_layout_inputs` |
| +0.0063 | 0.76% | 0.00% | 47.1% | `[k] get_futex_key` | `[k] get_futex_key` |
| +0.0058 | 0.70% | 0.00% | 49.3% | `[k] futex_hash` | `[k] futex_hash` |
| +0.0054 | 0.66% | 0.00% | 51.4% | `[k] futex_wake` | `[k] futex_wake` |
| +0.0051 | 0.82% | 0.29% | 53.4% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:489` | `__memmove_avx512_unaligned_erms` |
| +0.0050 | 0.61% | 0.00% | 55.3% | `../sysdeps/unix/sysv/linux/x86_64/syscall.S:37` | `syscall` |
| +0.0049 | 0.59% | 0.00% | 57.2% | `cargo/threadteam-0.6.1/src/reserve.rs:358` | `<threadteam::reserve::Team>::try_exec` |
| +0.0047 | 0.57% | 0.00% | 59.0% | `cargo/threadteam-0.6.1/src/reserve.rs:393` | `<threadteam::reserve::Team>::try_exec` |
| +0.0044 | 0.77% | 0.34% | 60.7% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:497` | `__memmove_avx512_unaligned_erms` |
| +0.0044 | 0.53% | 0.00% | 62.3% | `[k] entry_SYSCALL_64_after_hwframe` | `[k] entry_SYSCALL_64_after_hwframe` |
| +0.0043 | 0.52% | 0.00% | 64.0% | `[k] do_futex` | `[k] do_futex` |
| +0.0040 | 0.58% | 0.14% | 65.5% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:501` | `__memmove_avx512_unaligned_erms` |
| +0.0039 | 0.52% | 0.07% | 67.0% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:499` | `__memmove_avx512_unaligned_erms` |
| +0.0039 | 0.70% | 0.34% | 68.5% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:498` | `__memmove_avx512_unaligned_erms` |
| +0.0038 | 0.64% | 0.26% | 69.9% | `rustc/library/core/src/sync/atomic.rs:4408` | `<f32 as tenferro_cpu_basic::buffer_pool::private::Sealed>::pool_acquire_uninit_tracked` |
| +0.0038 | 0.63% | 0.25% | 71.4% | `cargo/strided-basic-0.18.0/src/map_view.rs:0` | `strided_basic::map_view::map_into_uninit_with_kernel::<...>` |
| +0.0036 | 0.44% | 0.00% | 72.8% | `[k] __x64_sys_futex` | `[k] __x64_sys_futex` |

### untracked 8T − 1T: `untracked_t8` 1.305 − `untracked_t1` 1.025 = 0.280 µs

Parsed decomposition: positive 0.325 µs, negative -0.068 µs, net 0.257 µs.

**By named function** (positive contributors until cumulative ≥80% of the gap):

| delta µs | share A | share B | cum / gap | function | dominant file:line |
|---:|---:|---:|---:|---|---|
| +0.0422 | 3.23% | 0.00% | 15.1% | `[k] entry_SYSCALL_64` | `(kernel symbol; no DWARF line)` |
| +0.0343 | 10.42% | 9.92% | 27.3% | `__memmove_avx512_unaligned_erms` | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:489` |
| +0.0261 | 2.00% | 0.00% | 36.6% | `<threadteam::reserve::Team>::try_exec` | `cargo/threadteam-0.6.1/src/reserve.rs:357` |
| +0.0141 | 1.33% | 0.32% | 41.7% | `<tenferro_cpu::contraction::ExecutionResources>::exec` | `cargo/tcontract-exec-0.16.0/src/batch.rs:249` |
| +0.0132 | 1.01% | 0.00% | 46.4% | `<threadteam::reserve::LeaderGuard as core::ops::drop::Drop>::drop` | `cargo/threadteam-0.6.1/src/reserve.rs:42` |
| +0.0108 | 3.15% | 2.96% | 50.2% | `strided_basic::map_view::map_into_uninit_with_kernel::<...>` | `cargo/strided-basic-0.18.0/src/map_view.rs:0` |
| +0.0104 | 0.80% | 0.00% | 53.9% | `syscall` | `../sysdeps/unix/sysv/linux/x86_64/syscall.S:37` |
| +0.0087 | 0.67% | 0.00% | 57.1% | `[k] futex_wake` | `(kernel symbol; no DWARF line)` |
| +0.0083 | 1.29% | 0.83% | 60.0% | `<strided_view::view::StridedViewMut<core::mem::maybe_uninit::MaybeUninit<f32>>>::from_meta` | `cargo/strided-view-0.18.0/src/view.rs:914` |
| +0.0080 | 0.61% | 0.00% | 62.9% | `[k] entry_SYSRETQ_unsafe_stack` | `(kernel symbol; no DWARF line)` |
| +0.0077 | 0.59% | 0.00% | 65.6% | `[k] do_syscall_64` | `(kernel symbol; no DWARF line)` |
| +0.0065 | 0.50% | 0.00% | 68.0% | `[k] futex_hash` | `(kernel symbol; no DWARF line)` |
| +0.0057 | 0.44% | 0.00% | 70.0% | `[k] futex_private_hash_put` | `(kernel symbol; no DWARF line)` |
| +0.0057 | 0.44% | 0.00% | 72.1% | `<threadteam::exec::Exec>::pays` | `rustc/library/core/src/time.rs:720` |
| +0.0051 | 0.39% | 0.00% | 73.9% | `[k] get_futex_key` | `(kernel symbol; no DWARF line)` |
| +0.0050 | 0.38% | 0.00% | 75.7% | `<threadteam::exec::Exec>::dispatch_cost_on` | `rustc/library/core/src/time.rs:384` |
| +0.0048 | 0.37% | 0.00% | 77.4% | `[k] __futex_hash` | `(kernel symbol; no DWARF line)` |
| +0.0045 | 4.16% | 4.86% | 79.0% | `_int_free` | `./malloc/malloc.c:4658` |
| +0.0044 | 1.19% | 1.09% | 80.5% | `strided_view::view::from_meta::<f32, strided_traits::element_op::Identity>` | `cargo/strided-view-0.18.0/src/view.rs:472` |

Top negative function offsets:

| delta µs | share A | share B | function | dominant file:line |
|---:|---:|---:|---|---|
| -0.0092 | 0.85% | 1.98% | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle` | `tenferro-rs/crates/tenferro-cpu-basic/src/buffer_pool.rs:391` |
| -0.0043 | 1.51% | 2.34% | `tenferro_tensor::types::typed::construct::try_typed_tensor_from_vec_col_major::<...>` | `tenferro-rs/crates/tenferro-tensor/src/types/typed/construct.rs:44` |
| -0.0040 | 0.00% | 0.39% | `<tcontract_exec::exec::Exec>::serial_with_workspace` | `cargo/tcontract-exec-0.16.0/src/exec.rs:58` |
| -0.0040 | 0.96% | 1.61% | `tenferro_ad::eager::ops::single_session_output` | `rustc/library/core/src/result.rs:966` |
| -0.0039 | 0.53% | 1.06% | `<f32 as tenferro_cpu_basic::buffer_pool::private::Sealed>::pool_acquire_uninit_tracked` | `tenferro-rs/crates/tenferro-cpu-basic/src/buffer_pool.rs:320` |
| -0.0038 | 1.38% | 2.13% | `<tenferro_runtime::checkpoint::RetainedValue>::from_owned_tensor` | `tenferro-rs/crates/tenferro-runtime/src/checkpoint.rs:148` |
| -0.0037 | 2.41% | 3.43% | `tenferro_tensor::capability::capability_entry` | `tenferro-rs/crates/tenferro-tensor/src/capability.rs:30` |
| -0.0036 | 0.28% | 0.71% | `tenferro_tensor_core::col_major_strides` | `tenferro-rs/crates/tenferro-tensor-core/src/lib.rs:367` |

### untracked − compute-only, 8T: `untracked_t8` 1.305 − `compute_t8` 0.824 = 0.481 µs

Parsed decomposition: positive 0.552 µs, negative -0.091 µs, net 0.462 µs.

**By named function** (positive contributors until cumulative ≥80% of the gap):

| delta µs | share A | share B | cum / gap | function | dominant file:line |
|---:|---:|---:|---:|---|---|
| +0.0543 | 4.16% | 0.00% | 11.3% | `_int_free` | `./malloc/malloc.c:4658` |
| +0.0515 | 10.42% | 10.25% | 22.0% | `__memmove_avx512_unaligned_erms` | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:489` |
| +0.0348 | 2.67% | 0.00% | 29.2% | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` | `tenferro-rs/crates/tenferro-ad/src/eager.rs:211` |
| +0.0335 | 3.43% | 1.37% | 36.2% | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` | `cargo/tinyvec-1.13.3/src/tinyvec.rs:154` |
| +0.0283 | 2.93% | 1.20% | 42.1% | `<tenferro_tensor::types::TypedTensor<num_complex::Complex<f64>>>::physical_layout` | `rustc/library/core/src/result.rs:0` |
| +0.0258 | 1.98% | 0.00% | 47.5% | `<tenferro_runtime::checkpoint::RetainedValue>::is_owner_layout` | `rustc/library/core/src/slice/cmp.rs:154` |
| +0.0251 | 1.92% | 0.00% | 52.7% | `cfree@GLIBC_2.2.5` | `./malloc/malloc.c:3398` |
| +0.0227 | 1.74% | 0.00% | 57.4% | `malloc` | `./malloc/malloc.c:3354` |
| +0.0206 | 1.58% | 0.00% | 61.7% | `<tenferro_runtime::checkpoint::RetainedValue>::tensor_read` | `rustc/library/core/src/result.rs:1490` |
| +0.0180 | 1.38% | 0.00% | 65.4% | `<tenferro_runtime::checkpoint::RetainedValue>::from_owned_tensor` | `tenferro-rs/crates/tenferro-runtime/src/checkpoint.rs:148` |
| +0.0177 | 1.36% | 0.00% | 69.1% | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_in_session` | `tenferro-rs/crates/tenferro-ad/src/eager_exec.rs:371` |
| +0.0168 | 1.29% | 0.00% | 72.6% | `<tenferro_ad::eager::EagerTensor>::new_untracked_value_record` | `tenferro-rs/crates/tenferro-ad/src/eager.rs:5966` |
| +0.0151 | 1.16% | 0.00% | 75.8% | `<alloc::sync::Arc<tenferro_runtime::checkpoint::RetainedValue>>::drop_slow` | `rustc/library/core/src/ptr/mod.rs:848` |
| +0.0125 | 0.96% | 0.00% | 78.4% | `tenferro_ad::eager::ops::single_session_output` | `rustc/library/core/src/result.rs:966` |
| +0.0106 | 0.81% | 0.00% | 80.6% | `<alloc::vec::Vec<tenferro_tensor::types::TensorRead> as alloc::vec::spec_from_iter_nested::SpecFromIterNested<tenferro_tensor::types::TensorRead, core::iter::adapters::map::Map<core::slice::iter::Iter<&tenferro_ad::eager::EagerTensor>, <tenferro_ad::eager::EagerTensor>::nary_op_in_session::{closure#2}::{closure#0}>>>::from_iter` | `rustc/library/alloc/src/raw_vec/mod.rs:0` |

Top negative function offsets:

| delta µs | share A | share B | function | dominant file:line |
|---:|---:|---:|---|---|
| -0.0198 | 1.93% | 5.46% | `<tenferro_cpu::engine::CpuEngine as tenferro_tensor::backend::TensorAnalytic>::exp_read` | `tenferro-rs/crates/tenferro-cpu/src/exec_session.rs:225` |
| -0.0075 | 2.41% | 4.72% | `tenferro_tensor::capability::capability_entry` | `tenferro-rs/crates/tenferro-tensor/src/capability.rs:30` |
| -0.0054 | 0.28% | 1.10% | `<std::thread::local::LocalKey<core::cell::Cell<usize>>>::with::<threadteam::pin::available::{closure#0}, usize>` | `rustc/library/std/src/thread/local.rs:462` |
| -0.0052 | 3.23% | 5.75% | `[k] entry_SYSCALL_64` | `(kernel symbol; no DWARF line)` |
| -0.0051 | 2.00% | 3.79% | `<threadteam::reserve::Team>::try_exec` | `cargo/threadteam-0.6.1/src/reserve.rs:357` |
| -0.0042 | 0.00% | 0.51% | `perf_issue_case::latency_exp_chain::run::{closure#0}` | `src/bin/perf_issue_case/latency_exp_chain.rs:72` |
| -0.0031 | 0.59% | 1.31% | `[k] do_syscall_64` | `(kernel symbol; no DWARF line)` |
| -0.0030 | 0.10% | 0.52% | `[k] do_futex` | `(kernel symbol; no DWARF line)` |

### tracked-forward − untracked, 1T: `tracked_fwd_t1` 1.498 − `untracked_t1` 1.025 = 0.473 µs

Parsed decomposition: positive 0.943 µs, negative -0.484 µs, net 0.459 µs.

**By named function** (positive contributors until cumulative ≥80% of the gap):

| delta µs | share A | share B | cum / gap | function | dominant file:line |
|---:|---:|---:|---:|---|---|
| +0.1714 | 11.45% | 0.02% | 36.2% | `malloc_consolidate` | `./malloc/malloc.c:4855` |
| +0.1132 | 7.60% | 0.07% | 60.1% | `_int_malloc` | `./malloc/malloc.c:4221` |
| +0.0771 | 6.50% | 1.98% | 76.4% | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle` | `rustc/library/alloc/src/collections/btree/map.rs:1516` |
| +0.0764 | 5.11% | 0.02% | 92.5% | `unlink_chunk.isra.0` | `./malloc/malloc.c:1610` |

Top negative function offsets:

| delta µs | share A | share B | function | dominant file:line |
|---:|---:|---:|---|---|
| -0.0252 | 1.25% | 4.29% | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` | `rustc/library/core/src/slice/iter/macros.rs:180` |
| -0.0251 | 5.11% | 9.92% | `__memmove_avx512_unaligned_erms` | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:490` |
| -0.0214 | 0.26% | 2.47% | `<tenferro_runtime::checkpoint::RetainedValue>::is_owner_layout` | `tenferro-rs/crates/tenferro-runtime/src/checkpoint.rs:313` |
| -0.0201 | 0.89% | 3.26% | `strided_view::injectivity::interleaved_block` | `rustc/library/core/src/num/uint_macros.rs:3242` |
| -0.0187 | 1.10% | 3.43% | `tenferro_tensor::capability::capability_entry` | `tenferro-rs/crates/tenferro-tensor/src/capability.rs:30` |
| -0.0181 | 0.82% | 2.96% | `strided_basic::map_view::map_into_uninit_with_kernel::<...>` | `cargo/strided-basic-0.18.0/src/map_view.rs:65` |
| -0.0180 | 1.15% | 3.44% | `<tenferro_tensor::types::TypedTensor<num_complex::Complex<f64>>>::physical_layout` | `cargo/tinyvec-1.13.3/src/arrayvec.rs:118` |
| -0.0157 | 0.23% | 1.87% | `<tenferro_runtime::checkpoint::RetainedValue>::tensor_read` | `rustc/library/core/src/result.rs:1490` |

## Explanation

- **untracked − compute-only at 1T** is the eager envelope around the same `exp` kernel: `EagerTensor::nary_op_in_session`, `single_session_output`, `exec_standard_op_on_tensor_reads_in_session`, `new_untracked_value_record`, `RetainedValue::{from_owned_tensor,is_owner_layout,tensor_read}`, `Arc<RetainedValue>::drop_slow`, plus libc `malloc`/`_int_free`/`cfree`/`malloc_consolidate` and extra `__memmove` copies. The compute kernel itself (`typed_unary_view_tensor_with_pool`, `exp_read_with_pool`, `strided_view`/`tinyvec` setup) is a smaller share of the untracked arm than of compute-only. The profile therefore attributes the ~0.46 µs gap to eager bookkeeping + allocation/free + copy, not to the exp kernel.
- **compute-only 8T − 1T** is the threadteam dispatch path, not arithmetic: the 8T arm spends 14.19% of its samples in kernel entry/exit and futex code (`entry_SYSCALL_64` 5.75%, `do_syscall_64` 1.31%, `entry_SYSRETQ_unsafe_stack` 1.07%, `__futex_hash` 0.90%, `get_futex_key` 0.76%, `futex_hash` 0.70%, `futex_wake` 0.66%, `do_futex` 0.52%, `__x64_sys_futex` 0.44%, ...), plus libc `syscall` (1.55%) and `threadteam::reserve::Team::try_exec` (3.79%), `LeaderGuard::drop` (1.48%), `threadteam::pin::available` via `LocalKey::with` (1.10%), `Exec::pays` (0.78%), `Exec::dispatch_cost_on` (0.47%). Kernel + threadteam + libc `syscall` alone account for ~75% of the 0.261 µs gap, and the named-function table reaches 81.9%. This futex/syscall worker-dispatch cost is what the M5 Max measurement (0.02 µs 8T − 1T) does not have.
- **untracked 8T − 1T** (0.280 µs) shows the same synchronization signature (kernel 36.3%, threadteam 20.4%, libc `syscall` 3.7%) plus `__memmove` (12.3%) and the compute/layout path (18.7%).
- **tracked-forward − untracked at 1T** is dominated by tracked graph/result allocation (`malloc_consolidate` 11.45%, `_int_malloc` 7.60%, `SharedPool::recycle` 6.50%, `unlink_chunk` 5.11%, `_int_free` 5.61%, `ResidualNode` drop glue 3.75%, `EagerTensor::from_parts`, `record_eager_outputs_inner`). The current `tracked-fwd+bwd` arm (4.105 / 4.749 µs) additionally includes `backward_by_variants` and backward residual work.

## Files and raw evidence

- `attribution-tables.md`: full generated tables (top symbols per cell, function and file:line decompositions for all gaps).
- `perf-report-excerpts.txt`: raw `perf report --stdio` excerpts per cell plus resolved kernel-symbol table.
- `manifest.tsv`: cell/job/pin manifest.
- Raw evidence on evo2: `~/work/p161-3148/` (`cells/<cell>/{perf.data,perf_symbols.txt,perf_srcline.txt,perf_symbol_srcline.txt,measure_*.json,meta.txt,power_*.txt}`, `run/logs/tenferro-p161.612.log`, `kernel/`).
