# evo2 perf attribution tables (tenferro-rs 8d22b3ddcbfd4384f4e1c2d84814debf56629024)

Provenance: Slurm job 612 on host evo2, run directory `~/work/p161-3148/`, tenferro-rs pin
`8d22b3ddcbfd4384f4e1c2d84814debf56629024`, harness revision
`f3abfa168c47e0edc53be0a55bf14de92ec7c1f5`. See `README.md` for the job 612 record, method and
measurement rows.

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

## Top symbols per cell

Shares in the top-symbol tables and in the gap-attribution share columns are from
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
| 1.79% | 333 | `<tenferro_cpu::contraction::ExecutionResources>::exec` |
| 1.76% | 324 | `<tenferro_cpu_basic::pooled_uninit_output::PooledUninitOutput<f32>>::as_uninit_view_mut` |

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
| 2.36% | 276 | `malloc` |
| 2.34% | 274 | `tenferro_tensor::types::typed::construct::try_typed_tensor_from_vec_col_major::<...>` |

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
| 2.00% | 291 | `<threadteam::reserve::Team>::try_exec` |
| 1.98% | 288 | `<tenferro_runtime::checkpoint::RetainedValue>::is_owner_layout` |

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
| 2.29% | 524 | `<tenferro_ad::eager::EagerTensor>::from_parts` |
| 2.00% | 457 | `tenferro_ad::eager::record_eager_outputs_inner` |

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
| 2.00% | 502 | `<tenferro_ad::eager::EagerTensor>::new_result_with_semantic` |
| 1.99% | 503 | `tenferro_ad::eager::record_eager_outputs_inner` |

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
| 1.72% | 346 | `tenferro_tensor_core::col_major_strides` |
| 1.66% | 334 | `malloc` |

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
| 1.84% | 410 | `malloc` |
| 1.77% | 398 | `core::ptr::drop_glue::<tenferro_ad::eager::residuals::ResidualNode>` |

## Gap attribution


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

### untracked − compute-only, 1T — by file:line (gap 0.462 µs)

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
| +0.0051 | 0.67% | 0.32% | 41.1% | `cargo/tinyvec-1.13.3/src/tinyvec.rs:154` | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| +0.0049 | 1.10% | 1.13% | 42.2% | `rustc/library/core/src/slice/iter/macros.rs:0` | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| +0.0048 | 0.47% | 0.00% | 43.2% | `rustc/library/alloc/src/sync.rs:3030` | `<alloc::sync::Arc<tenferro_ad::eager::EagerTensorRecord>>::drop_slow` |
| +0.0047 | 0.46% | 0.00% | 44.2% | `tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:363` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0047 | 0.46% | 0.00% | 45.3% | `tenferro-rs/crates/tenferro-ad/src/eager.rs:212` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0047 | 0.46% | 0.00% | 46.3% | `./malloc/malloc.c:3402` | `cfree@GLIBC_2.2.5` |
| +0.0045 | 0.54% | 0.19% | 47.2% | `rustc/library/core/src/slice/iter/macros.rs:180` | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| +0.0045 | 1.54% | 2.01% | 48.2% | `rustc/library/core/src/result.rs:966` | `tenferro_tensor::types::typed::construct::try_typed_tensor_from_vec_col_major::<...>` |
| +0.0044 | 0.46% | 0.06% | 49.2% | `cargo/tinyvec-1.13.3/src/arrayvec.rs:118` | `<tenferro_tensor::types::TypedTensor<num_complex::Complex<f64>>>::physical_layout` |
| +0.0043 | 0.42% | 0.00% | 50.1% | `./malloc/malloc.c:4518` | `_int_free` |
| +0.0041 | 0.40% | 0.00% | 51.0% | `tenferro-rs/crates/tenferro-ad/src/eager_exec.rs:0` | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_in_session` |
| +0.0041 | 0.40% | 0.00% | 51.9% | `tenferro-rs/crates/tenferro-ad/src/eager.rs:211` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0038 | 0.37% | 0.00% | 52.7% | `src/bin/perf_issue_case/latency_exp_chain.rs:111` | `perf_issue_case::latency_exp_chain::run::{closure#1}::{closure#0}` |
| +0.0036 | 0.54% | 0.34% | 53.5% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:498` | `__memmove_avx512_unaligned_erms` |
| +0.0036 | 0.77% | 0.76% | 54.3% | `rustc/library/core/src/iter/adapters/zip.rs:300` | `strided_view::injectivity::validate_injective_layout_inputs` |
| +0.0036 | 0.56% | 0.38% | 55.0% | `rustc/library/core/src/iter/adapters/take.rs:37` | `<&[usize] as tenferro_tensor_core::IntoShapeVec>::into_shape_vec` |
| +0.0036 | 0.35% | 0.00% | 55.8% | `./malloc/malloc.c:3294` | `malloc` |
| +0.0033 | 0.70% | 0.68% | 56.5% | `cargo/tinyvec-1.13.3/src/arrayvec.rs:159` | `tenferro_cpu_basic::typed_view_from_view::<...>` |
| +0.0032 | 0.31% | 0.00% | 57.2% | `tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:369` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0031 | 0.30% | 0.00% | 57.9% | `./malloc/malloc.c:4527` | `_int_free` |
| +0.0031 | 0.30% | 0.00% | 58.6% | `./malloc/malloc.c:3359` | `cfree@GLIBC_2.2.5` |
| +0.0029 | 0.28% | 0.00% | 59.2% | `tenferro-rs/crates/tenferro-tensor-core/src/layout.rs:188` | `<tenferro_runtime::checkpoint::RetainedValue>::is_owner_layout` |
| +0.0029 | 0.28% | 0.00% | 59.8% | `./malloc/malloc.c:4510` | `_int_free` |
| +0.0028 | 0.37% | 0.18% | 60.4% | `cargo/strided-basic-0.18.0/src/kernel.rs:836` | `strided_basic::map_view::map_into_uninit_with_kernel::<...>` |
| +0.0028 | 0.38% | 0.20% | 61.0% | `cargo/strided-basic-0.18.0/src/map_view.rs:1617` | `strided_basic::map_view::map_into_uninit_with_kernel::<...>` |
| +0.0028 | 0.27% | 0.00% | 61.6% | `tenferro-rs/crates/tenferro-runtime/src/checkpoint.rs:160` | `<tenferro_runtime::checkpoint::RetainedValue>::from_owned_tensor` |
| +0.0028 | 0.27% | 0.00% | 62.2% | `./malloc/malloc.c:3186` | `malloc` |
| +0.0028 | 0.27% | 0.00% | 62.8% | `./malloc/arena.c:153` | `cfree@GLIBC_2.2.5` |
| +0.0027 | 0.29% | 0.05% | 63.4% | `rustc/library/core/src/sync/atomic.rs:4374` | `core::ptr::drop_glue::<tenferro_ad::eager::EagerTensor>` |
| +0.0027 | 0.26% | 0.00% | 64.0% | `tenferro-rs/crates/tenferro-ad/src/eager_exec.rs:371` | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_in_session` |
| +0.0027 | 0.26% | 0.00% | 64.5% | `tenferro-rs/crates/tenferro-ad/src/eager.rs:5278` | `<tenferro_ad::eager::EagerTensor>::new_untracked_value_record` |
| +0.0025 | 0.29% | 0.08% | 65.1% | `rustc/library/core/src/ptr/mod.rs:1758` | `tenferro_ad::eager::ops::single_session_output` |
| +0.0025 | 1.68% | 2.61% | 65.6% | `rustc/library/core/src/ptr/non_null.rs:1663` | `tenferro_tensor::capability::capability_entry` |
| +0.0025 | 0.31% | 0.12% | 66.2% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:496` | `__memmove_avx512_unaligned_erms` |
| +0.0025 | 0.36% | 0.22% | 66.7% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:411` | `__memmove_avx512_unaligned_erms` |
| +0.0024 | 0.42% | 0.34% | 67.2% | `rustc/library/core/src/result.rs:2176` | `tenferro_cpu::analytic::typed_unary_view_tensor_with_pool::<...>` |
| +0.0024 | 0.31% | 0.14% | 67.7% | `tenferro-rs/crates/tenferro-tensor-core/src/layout.rs:244` | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| +0.0024 | 0.26% | 0.05% | 68.3% | `rustc/library/alloc/src/sync.rs:3667` | `<alloc::sync::Arc<tenferro_runtime::checkpoint::RetentionContainer>>::drop_slow` |
| +0.0023 | 0.22% | 0.00% | 68.7% | `rustc/library/std/src/sys/sync/once/futex.rs:87` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0022 | 0.33% | 0.21% | 69.2% | `tenferro-rs/crates/tenferro-tensor-core/src/layout.rs:249` | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| +0.0022 | 0.21% | 0.00% | 69.7% | `tenferro-rs/crates/tenferro-ad/src/eager_exec.rs:342` | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_with_session` |
| +0.0022 | 0.21% | 0.00% | 70.2% | `./malloc/malloc.c:4505` | `_int_free` |
| +0.0021 | 0.20% | 0.00% | 70.6% | `tenferro-rs/crates/tenferro-ad/src/eager_exec.rs:405` | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_in_session` |
| +0.0021 | 0.20% | 0.00% | 71.0% | `rustc/library/alloc/src/sync.rs:2986` | `core::ptr::drop_glue::<tenferro_ad::eager::EagerTensor>` |
| +0.0021 | 0.20% | 0.00% | 71.5% | `./malloc/malloc.c:3401` | `cfree@GLIBC_2.2.5` |
| +0.0021 | 0.20% | 0.00% | 71.9% | `rustc/library/alloc/src/sync.rs:2240` | `<alloc::sync::Arc<tenferro_runtime::checkpoint::RetainedValue>>::drop_slow` |
| +0.0020 | 0.60% | 0.73% | 72.4% | `tenferro-rs/crates/tenferro-tensor/src/types/typed/construct.rs:1228` | `<tenferro_tensor::types::TypedTensor<f32>>::from_vec_col_major_with_recycler::<tinyvec::tinyvec::TinyVec<[usize; 8]>>` |
| +0.0020 | 0.26% | 0.12% | 72.8% | `rustc/library/core/src/cmp.rs:2230` | `strided_view::injectivity::interleaved_block` |
| +0.0020 | 0.32% | 0.23% | 73.2% | `tenferro-rs/crates/tenferro-cpu-basic/src/pooled_uninit_output.rs:210` | `<tenferro_cpu_basic::pooled_uninit_output::PooledUninitOutput<f32>>::as_uninit_view_mut` |
| +0.0020 | 0.44% | 0.45% | 73.7% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:377` | `__memmove_avx512_unaligned_erms` |
| +0.0020 | 0.28% | 0.16% | 74.1% | `cargo/strided-view-0.18.0/src/view.rs:914` | `<strided_view::view::StridedViewMut<core::mem::maybe_uninit::MaybeUninit<f32>>>::from_meta` |
| +0.0019 | 0.19% | 0.00% | 74.5% | `rustc/library/alloc/src/raw_vec/mod.rs:489` | `<alloc::vec::Vec<tenferro_tensor::types::TensorRead> as alloc::vec::spec_from_iter_nested::SpecFromIterNested<tenferro_tensor::types::TensorRead, core::iter::adapters::map::Map<core::slice::iter::Iter<&tenferro_ad::eager::EagerTensor>, <tenferro_ad::eager::EagerTensor>::nary_op_in_session::{closure#2}::{closure#0}>>>::from_iter` |
| +0.0019 | 0.20% | 0.02% | 74.9% | `rustc/library/core/src/ptr/mod.rs:1966` | `<core::iter::adapters::map::Map<core::slice::iter::Iter<&tenferro_ad::eager::EagerTensor>, <tenferro_ad::eager::EagerTensor>::nary_op_in_session::{closure#2}::{closure#0}> as core::iter::traits::iterator::Iterator>::fold::<(), core::iter::traits::iterator::Iterator::for_each::call<tenferro_tensor::types::TensorRead, <alloc::vec::Vec<tenferro_tensor::types::TensorRead>>::extend_trusted<core::iter::adapters::map::Map<core::slice::iter::Iter<&tenferro_ad::eager::EagerTensor>, <tenferro_ad::eager::EagerTensor>::nary_op_in_session::{closure#2}::{closure#0}>>::{closure#0}>::{closure#0}>` |
| +0.0019 | 0.20% | 0.02% | 75.3% | `rustc/library/core/src/sync/atomic.rs:4320` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0019 | 0.28% | 0.17% | 75.8% | `rustc/library/alloc/src/raw_vec/mod.rs:0` | `<f32 as tenferro_cpu_basic::buffer_pool::private::Sealed>::pool_acquire_uninit_tracked` |
| +0.0019 | 0.29% | 0.19% | 76.2% | `tenferro-rs/crates/tenferro-cpu-basic/src/buffer_pool.rs:320` | `<f32 as tenferro_cpu_basic::buffer_pool::private::Sealed>::pool_acquire_uninit_tracked` |
| +0.0019 | 0.21% | 0.05% | 76.6% | `rustc/library/core/src/ops/function.rs:250` | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_with_session` |
| +0.0018 | 0.18% | 0.00% | 77.0% | `rustc/library/core/src/sync/atomic.rs:4354` | `<tenferro_ad::eager::EagerTensor>::new_untracked_value_record` |
| +0.0018 | 0.18% | 0.00% | 77.4% | `./malloc/malloc.c:3165` | `_int_free` |
| +0.0018 | 0.25% | 0.13% | 77.8% | `rustc/library/core/src/sync/atomic.rs:4319` | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle` |
| +0.0018 | 0.31% | 0.24% | 78.2% | `rustc/library/core/src/ptr/mut_ptr.rs:971` | `strided_basic::kernel::contiguous_layout` |
| +0.0018 | 0.27% | 0.17% | 78.6% | `rustc/library/core/src/mem/maybe_uninit.rs:575` | `<fearless_simd::generated::avx512::Avx512 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_avx512::<elem_simd_math::dispatch::f32::exp::{closure#3}, ()>` |
| +0.0017 | 0.17% | 0.00% | 78.9% | `./malloc/malloc.c:3190` | `malloc` |
| +0.0017 | 0.17% | 0.00% | 79.3% | `./malloc/malloc.c:3167` | `_int_free` |
| +0.0017 | 0.35% | 0.34% | 79.7% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:497` | `__memmove_avx512_unaligned_erms` |
| +0.0016 | 0.16% | 0.00% | 80.0% | `./malloc/malloc.c:4521` | `_int_free` |

Top negative file:line offsets:

| delta µs | share A | share B | file:line | dominant function |
|---:|---:|---:|---|---|
| -0.0108 | 0.27% | 2.40% | `cargo/strided-view-0.18.0/src/view.rs:132` | `<strided_view::view::StridedViewMut<core::mem::maybe_uninit::MaybeUninit<f32>>>::from_meta` |
| -0.0060 | 0.59% | 2.14% | `rustc/library/core/src/iter/adapters/zip.rs:0` | `strided_view::injectivity::interleaved_block` |
| -0.0055 | 0.28% | 1.48% | `tenferro-rs/crates/tenferro-cpu/src/analytic.rs:350` | `tenferro_cpu::analytic::typed_unary_view_tensor_with_pool::<...>` |
| -0.0041 | 0.85% | 2.27% | `cargo/tinyvec-1.13.3/src/tinyvec.rs:1584` | `<tinyvec::tinyvec::TinyVec<[usize; 8]> as FromIterator<usize>>::from_iter::<...>` |
| -0.0041 | 0.28% | 1.23% | `cargo/strided-view-0.18.0/src/injectivity.rs:0` | `strided_view::injectivity::interleaved_block` |
| -0.0036 | 0.19% | 0.99% | `tenferro-rs/crates/tenferro-tensor-core/src/lib.rs:368` | `tenferro_tensor_core::col_major_strides` |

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

### compute-only 8T − 1T — by file:line (gap 0.261 µs)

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
| +0.0036 | 0.65% | 0.31% | 74.2% | `cargo/strided-basic-0.18.0/src/kernel.rs:834` | `strided_basic::map_view::map_into_uninit_with_kernel::<...>` |
| +0.0035 | 0.43% | 0.00% | 75.5% | `[k] arch_exit_to_user_mode_prepare.isra.0` | `[k] arch_exit_to_user_mode_prepare.isra.0` |
| +0.0034 | 0.50% | 0.12% | 76.8% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:496` | `__memmove_avx512_unaligned_erms` |
| +0.0029 | 0.38% | 0.04% | 78.0% | `tenferro-rs/crates/tenferro-cpu/src/exec_session.rs:224` | `<tenferro_cpu::engine::CpuEngine as tenferro_tensor::backend::TensorAnalytic>::exp_read` |
| +0.0029 | 0.46% | 0.16% | 79.1% | `cargo/strided-view-0.18.0/src/view.rs:914` | `<strided_view::view::StridedViewMut<core::mem::maybe_uninit::MaybeUninit<f32>>>::from_meta` |
| +0.0029 | 0.35% | 0.00% | 80.2% | `[k] futex_private_hash_put` | `[k] futex_private_hash_put` |

Top negative file:line offsets:

| delta µs | share A | share B | file:line | dominant function |
|---:|---:|---:|---|---|
| -0.0100 | 0.43% | 2.40% | `cargo/strided-view-0.18.0/src/view.rs:132` | `<strided_view::view::StridedViewMut<core::mem::maybe_uninit::MaybeUninit<f32>>>::from_meta` |
| -0.0088 | 0.48% | 2.27% | `cargo/tinyvec-1.13.3/src/tinyvec.rs:1584` | `<tinyvec::tinyvec::TinyVec<[usize; 8]> as FromIterator<usize>>::from_iter::<...>` |
| -0.0055 | 0.80% | 2.14% | `rustc/library/core/src/iter/adapters/zip.rs:0` | `strided_view::injectivity::interleaved_block` |
| -0.0046 | 0.12% | 0.99% | `tenferro-rs/crates/tenferro-tensor-core/src/lib.rs:368` | `tenferro_tensor_core::col_major_strides` |
| -0.0043 | 0.49% | 1.48% | `tenferro-rs/crates/tenferro-cpu/src/analytic.rs:350` | `tenferro_cpu::analytic::typed_unary_view_tensor_with_pool::<...>` |
| -0.0043 | 0.31% | 1.21% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:378` | `__memmove_avx512_unaligned_erms` |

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

### untracked − compute-only, 8T — by file:line (gap 0.481 µs)

Positive 0.596 µs, negative -0.158 µs.

| delta µs | share A | share B | cum / gap | file:line | dominant function |
|---:|---:|---:|---:|---|---|
| +0.0188 | 2.47% | 1.63% | 3.9% | `rustc/library/core/src/ptr/mod.rs:848` | `core::ptr::drop_glue::<tenferro_tensor::types::Tensor>` |
| +0.0177 | 2.01% | 1.03% | 7.6% | `rustc/library/core/src/result.rs:0` | `<tenferro_tensor::types::TypedTensor<num_complex::Complex<f64>>>::physical_layout` |
| +0.0147 | 1.36% | 0.37% | 10.7% | `rustc/library/core/src/result.rs:1490` | `<tenferro_runtime::checkpoint::RetainedValue>::tensor_read` |
| +0.0114 | 0.87% | 0.00% | 13.0% | `rustc/library/alloc/src/alloc.rs:205` | `<alloc::sync::Arc<tenferro_runtime::checkpoint::RetainedValue>>::drop_slow` |
| +0.0108 | 0.83% | 0.00% | 15.3% | `./malloc/malloc.c:4658` | `_int_free` |
| +0.0101 | 0.84% | 0.11% | 17.4% | `cargo/tinyvec-1.13.3/src/tinyvec.rs:132` | `<tenferro_tensor::types::TypedTensor<num_complex::Complex<f64>>>::physical_layout` |
| +0.0085 | 0.91% | 0.41% | 19.1% | `cargo/tinyvec-1.13.3/src/tinyvec.rs:565` | `<tinyvec::tinyvec::TinyVec<[isize; 8]>>::reserve` |
| +0.0085 | 0.65% | 0.00% | 20.9% | `rustc/library/alloc/src/alloc.rs:158` | `<tenferro_ad::eager::EagerTensor>::new_untracked_value_record` |
| +0.0085 | 0.65% | 0.00% | 22.7% | `./malloc/malloc.c:4547` | `_int_free` |
| +0.0077 | 1.45% | 1.36% | 24.3% | `rustc/library/core/src/result.rs:2177` | `tenferro_cpu::analytic::typed_unary_view_tensor_with_pool::<...>` |
| +0.0076 | 0.73% | 0.23% | 25.8% | `rustc/library/core/src/slice/cmp.rs:154` | `<tenferro_runtime::checkpoint::RetainedValue>::is_owner_layout` |
| +0.0076 | 0.58% | 0.00% | 27.4% | `tenferro-rs/crates/tenferro-runtime/src/checkpoint.rs:313` | `<tenferro_runtime::checkpoint::RetainedValue>::is_owner_layout` |
| +0.0072 | 0.55% | 0.00% | 28.9% | `./malloc/malloc.c:3398` | `cfree@GLIBC_2.2.5` |
| +0.0072 | 0.55% | 0.00% | 30.4% | `rustc/library/alloc/src/sync.rs:447` | `<tenferro_ad::eager::EagerTensor>::new_untracked_value_record` |
| +0.0070 | 0.54% | 0.00% | 31.9% | `./malloc/malloc.c:3402` | `cfree@GLIBC_2.2.5` |
| +0.0070 | 0.54% | 0.00% | 33.3% | `./malloc/malloc.c:3354` | `malloc` |
| +0.0068 | 0.52% | 0.00% | 34.8% | `rustc/library/alloc/src/alloc.rs:156` | `alloc::boxed::box_new_uninit` |
| +0.0067 | 0.51% | 0.00% | 36.1% | `tenferro-rs/crates/tenferro-ad/src/eager_exec.rs:371` | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_in_session` |
| +0.0065 | 0.50% | 0.00% | 37.5% | `./malloc/malloc.c:4495` | `_int_free` |
| +0.0061 | 0.47% | 0.00% | 38.8% | `tenferro-rs/crates/tenferro-runtime/src/checkpoint.rs:148` | `<tenferro_runtime::checkpoint::RetainedValue>::from_owned_tensor` |
| +0.0053 | 0.57% | 0.26% | 39.9% | `cargo/tinyvec-1.13.3/src/tinyvec.rs:154` | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| +0.0050 | 0.38% | 0.00% | 40.9% | `rustc/library/alloc/src/boxed.rs:305` | `<tenferro_runtime::checkpoint::RetainedValue>::from_owned_tensor` |
| +0.0050 | 0.38% | 0.00% | 41.9% | `./malloc/malloc.c:4527` | `_int_free` |
| +0.0048 | 0.37% | 0.00% | 42.9% | `rustc/library/alloc/src/sync.rs:3030` | `<alloc::sync::Arc<tenferro_ad::eager::EagerTensorRecord>>::drop_slow` |
| +0.0048 | 0.37% | 0.00% | 43.9% | `tenferro-rs/crates/tenferro-tensor-core/src/layout.rs:188` | `<tenferro_runtime::checkpoint::RetainedValue>::is_owner_layout` |
| +0.0043 | 0.37% | 0.06% | 44.8% | `rustc/library/alloc/src/raw_vec/mod.rs:0` | `<alloc::vec::Vec<tenferro_tensor::types::TensorRead> as alloc::vec::spec_from_iter_nested::SpecFromIterNested<tenferro_tensor::types::TensorRead, core::iter::adapters::map::Map<core::slice::iter::Iter<&tenferro_ad::eager::EagerTensor>, <tenferro_ad::eager::EagerTensor>::nary_op_in_session::{closure#2}::{closure#0}>>>::from_iter` |
| +0.0043 | 0.82% | 0.78% | 45.7% | `rustc/library/core/src/slice/iter/macros.rs:0` | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| +0.0042 | 0.32% | 0.00% | 46.6% | `./malloc/malloc.c:4510` | `_int_free` |
| +0.0039 | 0.30% | 0.00% | 47.4% | `tenferro-rs/crates/tenferro-ad/src/eager.rs:211` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0038 | 0.29% | 0.00% | 48.2% | `tenferro-rs/crates/tenferro-ad/src/eager.rs:212` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0038 | 0.29% | 0.00% | 49.0% | `./malloc/malloc.c:3294` | `malloc` |
| +0.0036 | 0.58% | 0.48% | 49.7% | `cargo/tinyvec-1.13.3/src/tinyvec.rs:1584` | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| +0.0036 | 0.33% | 0.09% | 50.5% | `tenferro-rs/crates/tenferro-tensor-core/src/layout.rs:244` | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| +0.0035 | 0.27% | 0.00% | 51.2% | `tenferro-rs/crates/tenferro-ad/src/eager.rs:5966` | `<tenferro_ad::eager::EagerTensor>::new_untracked_value_record` |
| +0.0035 | 0.27% | 0.00% | 51.9% | `src/bin/perf_issue_case/latency_exp_chain.rs:111` | `perf_issue_case::latency_exp_chain::run::{closure#1}::{closure#0}` |
| +0.0035 | 0.27% | 0.00% | 52.7% | `./malloc/malloc.c:4518` | `_int_free` |
| +0.0034 | 0.45% | 0.30% | 53.4% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:379` | `__memmove_avx512_unaligned_erms` |
| +0.0034 | 0.26% | 0.00% | 54.1% | `./malloc/malloc.c:4521` | `_int_free` |
| +0.0033 | 0.45% | 0.31% | 54.8% | `tenferro-rs/crates/tenferro-cpu/src/analytic.rs:550` | `tenferro_cpu::analytic::exp_read_with_pool` |
| +0.0033 | 0.67% | 0.66% | 55.5% | `[k] futex_wake` | `[k] futex_wake` |
| +0.0033 | 0.27% | 0.03% | 56.2% | `rustc/library/core/src/ptr/mod.rs:1966` | `<core::iter::adapters::map::Map<core::slice::iter::Iter<&tenferro_ad::eager::EagerTensor>, <tenferro_ad::eager::EagerTensor>::nary_op_in_session::{closure#2}::{closure#0}> as core::iter::traits::iterator::Iterator>::fold::<(), core::iter::traits::iterator::Iterator::for_each::call<tenferro_tensor::types::TensorRead, <alloc::vec::Vec<tenferro_tensor::types::TensorRead>>::extend_trusted<core::iter::adapters::map::Map<core::slice::iter::Iter<&tenferro_ad::eager::EagerTensor>, <tenferro_ad::eager::EagerTensor>::nary_op_in_session::{closure#2}::{closure#0}>>::{closure#0}>::{closure#0}>` |
| +0.0033 | 0.25% | 0.00% | 56.8% | `./malloc/malloc.c:3359` | `cfree@GLIBC_2.2.5` |
| +0.0031 | 0.24% | 0.00% | 57.5% | `tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:423` | `tenferro_ad::eager::ops::single_session_output` |
| +0.0031 | 0.29% | 0.08% | 58.1% | `rustc/library/core/src/ptr/non_null.rs:454` | `<threadteam::reserve::Team>::try_exec` |
| +0.0029 | 0.29% | 0.11% | 58.7% | `cargo/threadteam-0.6.1/src/reserve.rs:357` | `<threadteam::reserve::Team>::try_exec` |
| +0.0029 | 0.22% | 0.00% | 59.3% | `rustc/library/alloc/src/sync.rs:2240` | `<alloc::sync::Arc<tenferro_runtime::checkpoint::RetainedValue>>::drop_slow` |
| +0.0029 | 0.22% | 0.00% | 59.9% | `tenferro-rs/crates/tenferro-ad/src/eager_exec.rs:405` | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_in_session` |
| +0.0029 | 0.22% | 0.00% | 60.5% | `tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:334` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0029 | 0.44% | 0.35% | 61.1% | `[k] futex_private_hash_put` | `[k] futex_private_hash_put` |
| +0.0028 | 0.44% | 0.36% | 61.7% | `rustc/library/core/src/slice/iter/macros.rs:180` | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| +0.0027 | 0.30% | 0.15% | 62.2% | `rustc/library/core/src/sync/atomic.rs:4319` | `<threadteam::reserve::Team>::try_exec` |
| +0.0026 | 0.20% | 0.00% | 62.8% | `tenferro-rs/crates/tenferro-runtime/src/checkpoint.rs:0` | `<tenferro_runtime::checkpoint::RetainedValue>::is_owner_layout` |
| +0.0026 | 0.20% | 0.00% | 63.3% | `./malloc/malloc.c:4505` | `_int_free` |
| +0.0026 | 0.47% | 0.43% | 63.9% | `cargo/strided-view-0.18.0/src/view.rs:132` | `<strided_view::view::StridedViewMut<core::mem::maybe_uninit::MaybeUninit<f32>>>::from_meta` |
| +0.0026 | 0.24% | 0.07% | 64.4% | `cargo/tinyvec-1.13.3/src/arrayvec.rs:118` | `<tenferro_tensor::types::TypedTensor<num_complex::Complex<f64>>>::physical_layout` |
| +0.0026 | 0.24% | 0.07% | 64.9% | `rustc/library/core/src/sync/atomic.rs:4374` | `core::ptr::drop_glue::<tenferro_ad::eager::EagerTensor>` |
| +0.0025 | 1.30% | 1.75% | 65.5% | `rustc/library/core/src/ptr/non_null.rs:1663` | `tenferro_tensor::capability::capability_entry` |
| +0.0025 | 0.19% | 0.00% | 66.0% | `tenferro-rs/crates/tenferro-ad/src/eager_exec.rs:342` | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_with_session` |
| +0.0025 | 0.19% | 0.00% | 66.5% | `tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:369` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0025 | 0.19% | 0.00% | 67.0% | `./malloc/malloc.c:3165` | `_int_free` |
| +0.0025 | 0.24% | 0.08% | 67.5% | `rustc/library/core/src/ptr/mod.rs:1758` | `tenferro_ad::eager::ops::single_session_output` |
| +0.0025 | 0.24% | 0.08% | 68.0% | `cargo/threadteam-0.6.1/src/reserve.rs:346` | `<threadteam::reserve::Team>::try_exec` |
| +0.0024 | 0.38% | 0.31% | 68.5% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:378` | `__memmove_avx512_unaligned_erms` |
| +0.0023 | 0.18% | 0.00% | 69.0% | `rustc/library/alloc/src/sync.rs:3667` | `<alloc::sync::Arc<tenferro_runtime::checkpoint::RetainedValue>>::drop_slow` |
| +0.0023 | 0.27% | 0.15% | 69.5% | `rustc/library/core/src/sync/atomic.rs:4354` | `<threadteam::reserve::Team>::try_exec` |
| +0.0023 | 0.20% | 0.04% | 70.0% | `tenferro-rs/crates/tenferro-tensor/src/types/typed/group_owner.rs:60` | `<tenferro_tensor::types::HostData<f32> as core::ops::drop::Drop>::drop` |
| +0.0022 | 0.21% | 0.06% | 70.4% | `cargo/tcontract-exec-0.16.0/src/batch.rs:249` | `<tenferro_cpu::contraction::ExecutionResources>::exec` |
| +0.0022 | 0.17% | 0.00% | 70.9% | `rustc/library/alloc/src/raw_vec/mod.rs:489` | `<alloc::vec::Vec<tenferro_tensor::types::TensorRead> as alloc::vec::spec_from_iter_nested::SpecFromIterNested<tenferro_tensor::types::TensorRead, core::iter::adapters::map::Map<core::slice::iter::Iter<&tenferro_ad::eager::EagerTensor>, <tenferro_ad::eager::EagerTensor>::nary_op_in_session::{closure#2}::{closure#0}>>>::from_iter` |
| +0.0022 | 0.17% | 0.00% | 71.4% | `./malloc/malloc.c:3190` | `malloc` |
| +0.0022 | 0.17% | 0.00% | 71.8% | `./malloc/malloc.c:1345` | `malloc` |
| +0.0022 | 0.21% | 0.07% | 72.3% | `cargo/strided-view-0.18.0/src/injectivity.rs:58` | `strided_view::injectivity::is_injective_layout_without_alloc` |
| +0.0021 | 0.19% | 0.04% | 72.7% | `tenferro-rs/crates/tenferro-tensor/src/types/typed/residency.rs:512` | `<tenferro_tensor::types::TypedTensor<num_complex::Complex<f64>>>::physical_layout` |
| +0.0021 | 0.49% | 0.52% | 73.2% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:380` | `__memmove_avx512_unaligned_erms` |
| +0.0021 | 0.16% | 0.00% | 73.6% | `tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:363` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0021 | 0.16% | 0.00% | 74.0% | `./malloc/malloc.c:3186` | `malloc` |
| +0.0020 | 0.67% | 0.82% | 74.4% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:489` | `__memmove_avx512_unaligned_erms` |
| +0.0020 | 0.19% | 0.06% | 74.9% | `tenferro-rs/crates/tenferro-cpu-basic/src/pooled_uninit_output.rs:46` | `tenferro_cpu_basic::pooled_uninit_output::checked_compact_strides` |
| +0.0020 | 0.19% | 0.06% | 75.3% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:483` | `__memmove_avx512_unaligned_erms` |
| +0.0019 | 0.54% | 0.62% | 75.7% | `cargo/tinyvec-1.13.3/src/arrayvec.rs:159` | `strided_basic::map_view::map_into_uninit_with_kernel::<...>` |
| +0.0019 | 0.28% | 0.21% | 76.1% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:377` | `__memmove_avx512_unaligned_erms` |
| +0.0019 | 0.24% | 0.15% | 76.5% | `rustc/library/core/src/ops/function.rs:250` | `<threadteam::pin::PLACED::{K#0}::{closure#1} as core::ops::function::FnOnce<(core::option::Option<&mut core::option::Option<core::cell::Cell<core::option::Option<threadteam::pin::Placed>>>>,)>>::call_once` |
| +0.0019 | 0.34% | 0.31% | 76.9% | `rustc/library/core/src/iter/adapters/take.rs:37` | `<&[usize] as tenferro_tensor_core::IntoShapeVec>::into_shape_vec` |
| +0.0018 | 0.14% | 0.00% | 77.2% | `tenferro-rs/crates/tenferro-ad/src/eager_exec.rs:0` | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_in_session` |
| +0.0018 | 0.23% | 0.15% | 77.6% | `tenferro-rs/crates/tenferro-tensor-core/src/layout.rs:249` | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| +0.0018 | 0.16% | 0.04% | 78.0% | `rustc/library/alloc/src/sync.rs:2986` | `core::ptr::drop_glue::<tenferro_ad::eager::EagerTensor>` |
| +0.0017 | 0.19% | 0.09% | 78.3% | `cargo/tinyvec-1.13.3/src/arrayvec.rs:627` | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| +0.0017 | 0.13% | 0.00% | 78.7% | `./malloc/malloc.c:3401` | `cfree@GLIBC_2.2.5` |
| +0.0017 | 0.19% | 0.10% | 79.0% | `tenferro-rs/crates/tenferro-tensor/src/types/typed/construct.rs:46` | `tenferro_tensor::types::typed::construct::try_typed_tensor_from_vec_col_major::<...>` |
| +0.0017 | 0.19% | 0.10% | 79.4% | `tenferro-rs/crates/tenferro-cpu/src/contraction.rs:358` | `<tenferro_cpu::contraction::ExecutionResources>::exec` |
| +0.0016 | 0.13% | 0.01% | 79.7% | `rustc/library/std/src/sys/sync/once/futex.rs:87` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0016 | 0.38% | 0.41% | 80.0% | `rustc/library/core/src/result.rs:2176` | `tenferro_cpu::analytic::typed_unary_view_tensor_with_pool::<...>` |

Top negative file:line offsets:

| delta µs | share A | share B | file:line | dominant function |
|---:|---:|---:|---|---|
| -0.0137 | 0.81% | 2.94% | `tenferro-rs/crates/tenferro-cpu/src/exec_session.rs:225` | `<tenferro_cpu::engine::CpuEngine as tenferro_tensor::backend::TensorAnalytic>::exp_read` |
| -0.0062 | 0.19% | 1.05% | `rustc/library/std/src/thread/local.rs:462` | `<std::thread::local::LocalKey<core::cell::Cell<usize>>>::with::<threadteam::pin::available::{closure#0}, usize>` |
| -0.0052 | 3.23% | 5.75% | `[k] entry_SYSCALL_64` | `[k] entry_SYSCALL_64` |
| -0.0043 | 0.03% | 0.57% | `cargo/threadteam-0.6.1/src/reserve.rs:393` | `<threadteam::reserve::Team>::try_exec` |
| -0.0043 | 1.00% | 2.10% | `tenferro-rs/crates/tenferro-tensor/src/capability.rs:30` | `tenferro_tensor::capability::capability_entry` |
| -0.0038 | 0.08% | 0.59% | `cargo/threadteam-0.6.1/src/reserve.rs:358` | `<threadteam::reserve::Team>::try_exec` |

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

### untracked 8T − 1T — by file:line (gap 0.280 µs)

Positive 0.397 µs, negative -0.156 µs.

| delta µs | share A | share B | cum / gap | file:line | dominant function |
|---:|---:|---:|---:|---|---|
| +0.0422 | 3.23% | 0.00% | 15.1% | `[k] entry_SYSCALL_64` | `[k] entry_SYSCALL_64` |
| +0.0087 | 0.67% | 0.00% | 18.2% | `[k] futex_wake` | `[k] futex_wake` |
| +0.0082 | 0.63% | 0.00% | 21.1% | `cargo/threadteam-0.6.1/src/reserve.rs:42` | `<threadteam::reserve::LeaderGuard as core::ops::drop::Drop>::drop` |
| +0.0080 | 0.61% | 0.00% | 24.0% | `[k] entry_SYSRETQ_unsafe_stack` | `[k] entry_SYSRETQ_unsafe_stack` |
| +0.0077 | 0.59% | 0.00% | 26.7% | `[k] do_syscall_64` | `[k] do_syscall_64` |
| +0.0065 | 0.50% | 0.00% | 29.0% | `[k] futex_hash` | `[k] futex_hash` |
| +0.0062 | 0.67% | 0.25% | 31.3% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:489` | `__memmove_avx512_unaligned_erms` |
| +0.0061 | 0.56% | 0.12% | 33.4% | `rustc/library/core/src/mem/manually_drop.rs:181` | `<tenferro_cpu::engine::CpuEngine as tenferro_tensor::backend::TensorAnalytic>::exp_read` |
| +0.0057 | 0.44% | 0.00% | 35.5% | `[k] futex_private_hash_put` | `[k] futex_private_hash_put` |
| +0.0051 | 0.39% | 0.00% | 37.3% | `[k] get_futex_key` | `[k] get_futex_key` |
| +0.0048 | 0.37% | 0.00% | 39.0% | `[k] __futex_hash` | `[k] __futex_hash` |
| +0.0044 | 0.34% | 0.00% | 40.6% | `../sysdeps/unix/sysv/linux/x86_64/syscall.S:37` | `syscall` |
| +0.0040 | 0.51% | 0.26% | 42.0% | `tenferro-rs/crates/tenferro-ad/src/eager_exec.rs:371` | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_in_session` |
| +0.0040 | 0.39% | 0.11% | 43.4% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:499` | `__memmove_avx512_unaligned_erms` |
| +0.0039 | 0.39% | 0.12% | 44.8% | `cargo/strided-basic-0.18.0/src/map_view.rs:0` | `strided_basic::map_view::map_into_uninit_with_kernel::<...>` |
| +0.0038 | 0.29% | 0.00% | 46.2% | `cargo/threadteam-0.6.1/src/reserve.rs:357` | `<threadteam::reserve::Team>::try_exec` |
| +0.0036 | 0.43% | 0.20% | 47.4% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:501` | `__memmove_avx512_unaligned_erms` |
| +0.0035 | 0.27% | 0.00% | 48.7% | `tenferro-rs/crates/tenferro-ad/src/eager.rs:5966` | `<tenferro_ad::eager::EagerTensor>::new_untracked_value_record` |
| +0.0034 | 0.47% | 0.27% | 49.9% | `cargo/strided-view-0.18.0/src/view.rs:132` | `strided_view::view::from_meta::<f32, strided_traits::element_op::Identity>` |
| +0.0033 | 1.45% | 1.52% | 51.1% | `rustc/library/core/src/result.rs:2177` | `tenferro_cpu::analytic::typed_unary_view_tensor_with_pool::<...>` |
| +0.0031 | 0.24% | 0.00% | 52.2% | `cargo/threadteam-0.6.1/src/reserve.rs:346` | `<threadteam::reserve::Team>::try_exec` |
| +0.0031 | 0.24% | 0.00% | 53.3% | `[k] arch_exit_to_user_mode_prepare.isra.0` | `[k] arch_exit_to_user_mode_prepare.isra.0` |
| +0.0031 | 0.84% | 0.77% | 54.4% | `rustc/library/core/src/iter/adapters/zip.rs:300` | `strided_view::injectivity::validate_injective_layout_inputs` |
| +0.0030 | 0.23% | 0.00% | 55.5% | `cargo/threadteam-0.6.1/src/awake.rs:303` | `<threadteam::reserve::Team>::try_exec` |
| +0.0028 | 0.39% | 0.22% | 56.5% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:488` | `__memmove_avx512_unaligned_erms` |
| +0.0025 | 0.35% | 0.20% | 57.4% | `rustc/library/core/src/sync/atomic.rs:4408` | `<f32 as tenferro_cpu_basic::buffer_pool::private::Sealed>::pool_acquire_uninit_tracked` |
| +0.0025 | 0.41% | 0.28% | 58.3% | `cargo/strided-view-0.18.0/src/injectivity.rs:0` | `strided_view::injectivity::interleaved_block` |
| +0.0025 | 0.19% | 0.00% | 59.2% | `tenferro-rs/crates/tenferro-cpu/src/contraction.rs:358` | `<tenferro_cpu::contraction::ExecutionResources>::exec` |
| +0.0025 | 0.19% | 0.00% | 60.1% | `rustc/library/std/src/thread/local.rs:462` | `<std::thread::local::LocalKey<core::cell::Cell<usize>>>::with::<threadteam::pin::available::{closure#0}, usize>` |
| +0.0025 | 0.19% | 0.00% | 61.0% | `../sysdeps/unix/sysv/linux/x86_64/syscall.S:39` | `syscall` |
| +0.0024 | 0.25% | 0.08% | 61.8% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:485` | `__memmove_avx512_unaligned_erms` |
| +0.0024 | 0.21% | 0.03% | 62.7% | `cargo/tcontract-exec-0.16.0/src/batch.rs:249` | `<tenferro_cpu::contraction::ExecutionResources>::exec` |
| +0.0024 | 0.45% | 0.34% | 63.6% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:379` | `__memmove_avx512_unaligned_erms` |
| +0.0023 | 0.54% | 0.46% | 64.4% | `./malloc/malloc.c:3402` | `cfree@GLIBC_2.2.5` |
| +0.0023 | 0.20% | 0.03% | 65.2% | `tenferro-rs/crates/tenferro-tensor/src/types/typed/group_owner.rs:60` | `<tenferro_tensor::types::HostData<f32> as core::ops::drop::Drop>::drop` |
| +0.0022 | 0.29% | 0.15% | 66.0% | `rustc/library/core/src/ptr/non_null.rs:454` | `core::ptr::drop_glue::<tenferro_ad::eager::EagerTensor>` |
| +0.0022 | 0.21% | 0.05% | 66.8% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:505` | `__memmove_avx512_unaligned_erms` |
| +0.0022 | 0.17% | 0.00% | 67.6% | `../sysdeps/unix/sysv/linux/x86_64/syscall.S:38` | `syscall` |
| +0.0021 | 0.24% | 0.10% | 68.4% | `cargo/strided-basic-0.18.0/src/kernel.rs:834` | `strided_basic::map_view::map_into_uninit_with_kernel::<...>` |
| +0.0021 | 0.38% | 0.28% | 69.1% | `cargo/strided-view-0.18.0/src/view.rs:914` | `<strided_view::view::StridedViewMut<core::mem::maybe_uninit::MaybeUninit<f32>>>::from_meta` |
| +0.0020 | 0.21% | 0.07% | 69.8% | `cargo/strided-view-0.18.0/src/injectivity.rs:58` | `strided_view::injectivity::is_injective_layout_without_alloc` |
| +0.0020 | 0.19% | 0.05% | 70.5% | `tenferro-rs/crates/tenferro-cpu-basic/src/pooled_uninit_output.rs:46` | `tenferro_cpu_basic::pooled_uninit_output::checked_compact_strides` |
| +0.0020 | 0.37% | 0.28% | 71.2% | `tenferro-rs/crates/tenferro-tensor-core/src/layout.rs:188` | `<tenferro_runtime::checkpoint::RetainedValue>::is_owner_layout` |
| +0.0020 | 0.37% | 0.28% | 71.9% | `rustc/library/alloc/src/raw_vec/mod.rs:0` | `<alloc::vec::Vec<tenferro_tensor::types::TensorRead> as alloc::vec::spec_from_iter_nested::SpecFromIterNested<tenferro_tensor::types::TensorRead, core::iter::adapters::map::Map<core::slice::iter::Iter<&tenferro_ad::eager::EagerTensor>, <tenferro_ad::eager::EagerTensor>::nary_op_in_session::{closure#2}::{closure#0}>>>::from_iter` |
| +0.0019 | 0.17% | 0.03% | 72.6% | `tenferro-rs/crates/tenferro-cpu/src/analytic.rs:351` | `tenferro_cpu::analytic::typed_unary_view_tensor_with_pool::<...>` |
| +0.0019 | 0.38% | 0.30% | 73.3% | `./malloc/malloc.c:4527` | `_int_free` |
| +0.0019 | 1.36% | 1.55% | 73.9% | `rustc/library/core/src/result.rs:1490` | `<tenferro_runtime::checkpoint::RetainedValue>::tensor_read` |
| +0.0018 | 0.25% | 0.14% | 74.6% | `cargo/strided-basic-0.18.0/src/map_view.rs:1559` | `strided_basic::map_view::map_into_uninit_with_kernel::<...>` |
| +0.0018 | 0.14% | 0.00% | 75.3% | `[k] entry_SYSCALL_64_after_hwframe` | `[k] entry_SYSCALL_64_after_hwframe` |
| +0.0018 | 0.26% | 0.16% | 75.9% | `./malloc/malloc.c:4521` | `_int_free` |
| +0.0017 | 0.65% | 0.66% | 76.5% | `rustc/library/alloc/src/alloc.rs:158` | `<tenferro_ad::eager::EagerTensor>::new_untracked_value_record` |
| +0.0017 | 0.13% | 0.00% | 77.1% | `tenferro-rs/crates/tenferro-cpu/src/contraction.rs:383` | `<tenferro_cpu::contraction::ExecutionResources>::exec` |
| +0.0017 | 0.13% | 0.00% | 77.7% | `cargo/threadteam-0.6.1/src/awake.rs:307` | `<threadteam::reserve::Team>::try_exec` |
| +0.0017 | 0.13% | 0.00% | 78.3% | `[k] futex_ref_get` | `[k] futex_ref_get` |
| +0.0017 | 0.27% | 0.18% | 78.9% | `rustc/library/core/src/sync/atomic.rs:4354` | `<tenferro_ad::eager::EagerTensor>::new_untracked_value_record` |
| +0.0016 | 0.22% | 0.12% | 79.5% | `tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:334` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0016 | 0.18% | 0.07% | 80.1% | `rustc/library/core/src/sync/atomic.rs:4338` | `<f32 as tenferro_cpu_basic::buffer_pool::private::Sealed>::pool_acquire_uninit_tracked` |

Top negative file:line offsets:

| delta µs | share A | share B | file:line | dominant function |
|---:|---:|---:|---|---|
| -0.0055 | 0.79% | 1.54% | `rustc/library/core/src/result.rs:966` | `tenferro_tensor::types::typed::construct::try_typed_tensor_from_vec_col_major::<...>` |
| -0.0055 | 0.14% | 0.71% | `rustc/library/alloc/src/collections/btree/search.rs:235` | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle` |
| -0.0044 | 0.24% | 0.73% | `tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:423` | `tenferro_ad::eager::ops::single_session_output` |
| -0.0038 | 2.47% | 3.52% | `rustc/library/core/src/ptr/mod.rs:848` | `core::ptr::drop_glue::<tenferro_tensor::types::Tensor>` |
| -0.0028 | 0.26% | 0.60% | `tenferro-rs/crates/tenferro-tensor/src/types/typed/construct.rs:1228` | `<tenferro_tensor::types::TypedTensor<f32>>::from_vec_col_major_with_recycler::<tinyvec::tinyvec::TinyVec<[usize; 8]>>` |
| -0.0026 | 0.16% | 0.46% | `tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:363` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |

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

### tracked-forward 8T − 1T: `tracked_fwd_t8` 1.841 − `tracked_fwd_t1` 1.498 = 0.343 µs

Parsed decomposition: positive 0.414 µs, negative -0.093 µs, net 0.322 µs.

**By named function** (positive contributors until cumulative ≥80% of the gap):

| delta µs | share A | share B | cum / gap | function | dominant file:line |
|---:|---:|---:|---:|---|---|
| +0.0663 | 3.60% | 0.00% | 19.4% | `[k] entry_SYSCALL_64` | `(kernel symbol; no DWARF line)` |
| +0.0363 | 8.16% | 7.60% | 30.0% | `_int_malloc` | `./malloc/malloc.c:4221` |
| +0.0237 | 1.29% | 0.00% | 36.9% | `<threadteam::reserve::Team>::try_exec` | `cargo/threadteam-0.6.1/src/awake.rs:303` |
| +0.0211 | 3.55% | 2.95% | 43.1% | `cfree@GLIBC_2.2.5` | `./malloc/malloc.c:3359` |
| +0.0187 | 1.43% | 0.51% | 48.5% | `<hashbrown::map::HashMap<computegraph::types::ValueKey<tenferro_ops::std_tensor_op::StdTensorOp>, tenferro_ad::eager::ValueRegistryEntry, core::hash::BuildHasherDefault<tenferro_ad::eager::FingerprintHasher>>>::retain::<tenferro_ad::eager::prune_dead_entries::{closure#1}>` | `rustc/library/core/src/ptr/mod.rs:0` |
| +0.0175 | 10.27% | 11.45% | 53.6% | `malloc_consolidate` | `./malloc/malloc.c:4855` |
| +0.0168 | 5.07% | 5.11% | 58.5% | `unlink_chunk.isra.0` | `./malloc/malloc.c:1610` |
| +0.0149 | 6.10% | 6.50% | 62.9% | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle` | `rustc/library/alloc/src/collections/btree/map.rs:1516` |
| +0.0121 | 0.72% | 0.08% | 66.4% | `<tenferro_cpu::contraction::ExecutionResources>::exec` | `tenferro-rs/crates/tenferro-cpu/src/contraction.rs:383` |
| +0.0117 | 1.04% | 0.50% | 69.8% | `<tenferro_cpu::engine::CpuEngine as tenferro_tensor::backend::TensorAnalytic>::exp_read` | `tenferro-rs/crates/tenferro-cpu/src/exec_session.rs:225` |
| +0.0112 | 4.77% | 5.11% | 73.1% | `__memmove_avx512_unaligned_erms` | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:489` |
| +0.0091 | 2.00% | 1.85% | 75.7% | `<tenferro_ad::eager::EagerTensor>::new_result_with_semantic` | `rustc/library/alloc/src/boxed.rs:305` |
| +0.0090 | 2.54% | 2.52% | 78.4% | `malloc` | `./malloc/malloc.c:3294` |
| +0.0070 | 0.38% | 0.00% | 80.4% | `<threadteam::reserve::LeaderGuard as core::ops::drop::Drop>::drop` | `cargo/threadteam-0.6.1/src/reserve.rs:42` |

Top negative function offsets:

| delta µs | share A | share B | function | dominant file:line |
|---:|---:|---:|---|---|
| -0.0408 | 0.07% | 2.81% | `tenferro_tensor_core::col_major_strides` | `tenferro-rs/crates/tenferro-tensor-core/src/lib.rs:367` |
| -0.0074 | 0.12% | 0.64% | `tenferro_ad::eager::residuals::residual_mask` | `tenferro-rs/crates/tenferro-ad/src/semantic_transform.rs:681` |
| -0.0060 | 1.54% | 2.29% | `<tenferro_ad::eager::EagerTensor>::from_parts` | `rustc/library/alloc/src/alloc.rs:158` |
| -0.0042 | 0.12% | 0.43% | `<alloc::sync::Arc<tenferro_runtime::checkpoint::RetentionContainer>>::drop_slow` | `rustc/library/alloc/src/alloc.rs:205` |
| -0.0041 | 0.26% | 0.59% | `__rustc::__rust_dealloc` | `src/bin/perf_issue_case.rs:112` |
| -0.0037 | 0.01% | 0.26% | `<tenferro_ops::std_tensor_op::StdTensorOp>::primitive_kind` | `tenferro-rs/crates/tenferro-core-ops/src/catalog.rs:443` |
| -0.0022 | 0.18% | 0.37% | `core::ptr::drop_glue::<(computegraph::types::ValueKey<tenferro_ops::std_tensor_op::StdTensorOp>, tenferro_ad::eager::ValueRegistryEntry)>` | `rustc/library/alloc/src/alloc.rs:205` |
| -0.0022 | 1.10% | 1.50% | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` | `tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:404` |
