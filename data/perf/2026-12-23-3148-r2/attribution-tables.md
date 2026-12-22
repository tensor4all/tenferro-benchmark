Harness `3eadb38ceecffc19a8885ab0bb9c71ca5312ea49`, tenferro-rs `8d22b3ddcbfd4384f4e1c2d84814debf56629024`, not containing main `4bda54003513c03d98c4ec9645188d3ee32dfcab`.

# evo2 perf attribution tables (tenferro-rs#3148)

## Measurements

| cell | arm | threads | job | µs/op median [min–max] | N=10 ns/chain | N=100 ns/chain | perf samples | MHz active min/median/max | MHz status |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `compute_t1` | `forward_direct_vs_inference` | 1 | 1367 | 0.580 [0.554–0.585] | 5585.5 | 57806.4 | 13235 | 2955611/2979091/2988777 | pass |
| `compute_t8` | `forward_direct_vs_inference` | 8 | 1368 | 0.821 [0.815–0.832] | 8153.7 | 82056.3 | 18554 | 2924297/2980075.0/2987837 | pass |
| `untracked_t1` | `forward_eager_untracked` | 1 | 1369 | 1.074 [1.047–1.099] | 10937.5 | 107120.4 | 11749 | 2969304/2979833.5/2982988 | pass |
| `untracked_t8` | `forward_eager_untracked` | 8 | 1370 | 1.297 [1.278–1.355] | 12809.4 | 129473.3 | 14328 | 2931623/2976086.0/2985652 | pass |
| `tracked_fwd_t1` | `forward_eager_tracked` | 1 | 1371 | 1.497 [1.487–1.508] | 15511.1 | 150119.0 | 23207 | 2955333/2980692.5/2987450 | pass |
| `tracked_fwd_t8` | `forward_eager_tracked` | 8 | 1372 | 1.823 [1.820–1.827] | 18529.7 | 182799.0 | 25706 | 2918237/2980744.0/2989257 | pass |
| `tracked_bwd_t1` | `forward_backward_eager_tracked` | 1 | 1373 | 4.128 [4.090–4.171] | 53992.9 | 425287.5 | 20268 | 2962416/2978793.5/2984707 | pass |
| `tracked_bwd_t8` | `forward_backward_eager_tracked` | 8 | 1374 | 4.806 [4.775–4.820] | 60852.7 | 493068.3 | 20070 | 2921824/2975695.5/2987262 | pass |

## Top symbols per cell

### `compute_t1` (forward_direct_vs_inference, 1T, job 1367, 13235 samples)

| share | samples | symbol |
|---:|---:|---|
| 14.67% | 1942 | `__memmove_avx512_unaligned_erms` |
| 8.07% | 1068 | `tenferro_cpu::analytic::typed_unary_view_tensor_with_pool::<f32, tenferro_tensor_core::rank::DynRank, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>` |
| 6.17% | 817 | `tenferro_tensor::capability::capability_entry` |
| 6.05% | 801 | `strided_view::injectivity::interleaved_block` |
| 4.20% | 556 | `strided_basic::map_view::map_into_uninit_with_kernel::<f32, tenferro_cpu::analytic::map_unary<f32, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>::{closure#0}, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>` |
| 3.52% | 466 | `tenferro_tensor::types::typed::construct::try_typed_tensor_from_vec_col_major::<f32, tenferro_tensor_core::rank::DynRank, tinyvec::tinyvec::TinyVec<[usize; 8]>>` |
| 3.44% | 455 | `<tenferro_cpu::engine::CpuEngine as tenferro_tensor::backend::TensorAnalytic>::exp_read` |
| 3.26% | 432 | `<tinyvec::tinyvec::TinyVec<[usize; 8]> as core::iter::traits::collect::FromIterator<usize>>::from_iter::<core::iter::adapters::copied::Copied<core::slice::iter::Iter<usize>>>` |
| 2.98% | 394 | `<strided_view::view::StridedViewMut<core::mem::maybe_uninit::MaybeUninit<f32>>>::from_meta` |
| 2.46% | 325 | `<tenferro_cpu_basic::pooled_uninit_output::PooledUninitOutput<f32>>::new::<&[usize]>` |
| 2.20% | 291 | `tenferro_cpu_basic::pooled_uninit_output::checked_compact_strides` |
| 2.19% | 290 | `tenferro_cpu::analytic::exp_read_with_pool` |

### `compute_t8` (forward_direct_vs_inference, 8T, job 1368, 18554 samples)

| share | samples | symbol |
|---:|---:|---|
| 10.42% | 1933 | `__memmove_avx512_unaligned_erms` |
| 5.70% | 1058 | `<tenferro_cpu::engine::CpuEngine as tenferro_tensor::backend::TensorAnalytic>::exp_read` |
| 5.34% | 990 | `[k] 0xffffffff9b200080` |
| 5.16% | 957 | `strided_basic::map_view::map_into_uninit_with_kernel::<f32, tenferro_cpu::analytic::map_unary<f32, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>::{closure#0}, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>` |
| 4.07% | 755 | `<threadteam::reserve::Team>::try_exec` |
| 4.03% | 747 | `strided_view::injectivity::interleaved_block` |
| 3.75% | 696 | `tenferro_tensor::capability::capability_entry` |
| 3.72% | 690 | `tenferro_cpu::analytic::typed_unary_view_tensor_with_pool::<f32, tenferro_tensor_core::rank::DynRank, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>` |
| 2.77% | 514 | `<tenferro_cpu_basic::pooled_uninit_output::PooledUninitOutput<f32>>::new::<&[usize]>` |
| 2.02% | 374 | `tenferro_tensor::types::typed::construct::try_typed_tensor_from_vec_col_major::<f32, tenferro_tensor_core::rank::DynRank, tinyvec::tinyvec::TinyVec<[usize; 8]>>` |
| 1.82% | 338 | `<tenferro_cpu_basic::pooled_uninit_output::PooledUninitOutput<f32>>::as_uninit_view_mut` |
| 1.68% | 311 | `<tenferro_cpu::contraction::ExecutionResources>::exec` |

### `untracked_t1` (forward_eager_untracked, 1T, job 1369, 11749 samples)

| share | samples | symbol |
|---:|---:|---|
| 10.73% | 1261 | `__memmove_avx512_unaligned_erms` |
| 6.10% | 717 | `_int_free` |
| 3.40% | 400 | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| 3.38% | 397 | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| 3.30% | 388 | `strided_basic::map_view::map_into_uninit_with_kernel::<f32, tenferro_cpu::analytic::map_unary<f32, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>::{closure#0}, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>` |
| 3.29% | 386 | `tenferro_cpu::analytic::typed_unary_view_tensor_with_pool::<f32, tenferro_tensor_core::rank::DynRank, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>` |
| 3.25% | 382 | `strided_view::injectivity::interleaved_block` |
| 3.15% | 370 | `tenferro_tensor::capability::capability_entry` |
| 3.12% | 366 | `<tenferro_tensor::types::TypedTensor<num_complex::Complex<f64>>>::physical_layout` |
| 2.55% | 300 | `tenferro_tensor::types::typed::construct::try_typed_tensor_from_vec_col_major::<f32, tenferro_tensor_core::rank::DynRank, tinyvec::tinyvec::TinyVec<[usize; 8]>>` |
| 2.34% | 275 | `cfree@GLIBC_2.2.5` |
| 2.33% | 274 | `malloc` |

### `untracked_t8` (forward_eager_untracked, 8T, job 1370, 14328 samples)

| share | samples | symbol |
|---:|---:|---|
| 11.61% | 1664 | `__memmove_avx512_unaligned_erms` |
| 4.52% | 647 | `_int_free` |
| 3.45% | 494 | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| 3.30% | 473 | `[k] 0xffffffff9b200080` |
| 2.95% | 422 | `strided_basic::map_view::map_into_uninit_with_kernel::<f32, tenferro_cpu::analytic::map_unary<f32, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>::{closure#0}, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>` |
| 2.76% | 396 | `<tenferro_cpu::engine::CpuEngine as tenferro_tensor::backend::TensorAnalytic>::exp_read` |
| 2.73% | 391 | `tenferro_tensor::capability::capability_entry` |
| 2.67% | 382 | `<tenferro_tensor::types::TypedTensor<num_complex::Complex<f64>>>::physical_layout` |
| 2.65% | 379 | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| 2.62% | 375 | `strided_view::injectivity::interleaved_block` |
| 2.46% | 352 | `tenferro_cpu::analytic::typed_unary_view_tensor_with_pool::<f32, tenferro_tensor_core::rank::DynRank, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>` |
| 2.01% | 288 | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_in_session` |

### `tracked_fwd_t1` (forward_eager_tracked, 1T, job 1371, 23207 samples)

| share | samples | symbol |
|---:|---:|---|
| 11.68% | 2711 | `malloc_consolidate` |
| 7.23% | 1679 | `_int_malloc` |
| 6.66% | 1546 | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle` |
| 5.46% | 1268 | `_int_free` |
| 5.19% | 1204 | `unlink_chunk.isra.0` |
| 4.61% | 1071 | `__memmove_avx512_unaligned_erms` |
| 3.52% | 818 | `core::ptr::drop_glue::<tenferro_ad::eager::residuals::ResidualNode>` |
| 2.77% | 642 | `tenferro_tensor_core::col_major_strides` |
| 2.75% | 638 | `cfree@GLIBC_2.2.5` |
| 2.67% | 619 | `malloc` |
| 2.21% | 514 | `<tenferro_ad::eager::EagerTensor>::from_parts` |
| 1.95% | 452 | `tenferro_ad::eager::record_eager_outputs_inner` |

### `tracked_fwd_t8` (forward_eager_tracked, 8T, job 1372, 25706 samples)

| share | samples | symbol |
|---:|---:|---|
| 10.90% | 2803 | `malloc_consolidate` |
| 8.04% | 2068 | `_int_malloc` |
| 5.72% | 1471 | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle` |
| 4.89% | 1257 | `_int_free` |
| 4.75% | 1221 | `unlink_chunk.isra.0` |
| 4.49% | 1155 | `__memmove_avx512_unaligned_erms` |
| 3.66% | 941 | `[k] 0xffffffff9b200080` |
| 3.50% | 899 | `core::ptr::drop_glue::<tenferro_ad::eager::residuals::ResidualNode>` |
| 2.93% | 754 | `cfree@GLIBC_2.2.5` |
| 2.54% | 654 | `malloc` |
| 1.88% | 483 | `<tenferro_ad::eager::EagerTensor>::new_result_with_semantic` |
| 1.77% | 454 | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |

### `tracked_bwd_t1` (forward_backward_eager_tracked, 1T, job 1373, 20268 samples)

| share | samples | symbol |
|---:|---:|---|
| 8.65% | 1753 | `__memmove_avx512_unaligned_erms` |
| 6.99% | 1416 | `malloc_consolidate` |
| 6.45% | 1307 | `_int_malloc` |
| 4.21% | 854 | `_int_free` |
| 4.08% | 827 | `unlink_chunk.isra.0` |
| 3.34% | 677 | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle` |
| 2.06% | 417 | `tenferro_ad::eager::variants::backward_by_variants` |
| 1.88% | 381 | `core::ptr::drop_glue::<tenferro_ad::eager::residuals::ResidualNode>` |
| 1.80% | 364 | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| 1.76% | 356 | `tenferro_tensor_core::col_major_strides` |
| 1.68% | 341 | `cfree@GLIBC_2.2.5` |
| 1.51% | 307 | `malloc` |

### `tracked_bwd_t8` (forward_backward_eager_tracked, 8T, job 1374, 20070 samples)

| share | samples | symbol |
|---:|---:|---|
| 8.85% | 1777 | `__memmove_avx512_unaligned_erms` |
| 7.23% | 1452 | `malloc_consolidate` |
| 7.02% | 1408 | `_int_malloc` |
| 4.62% | 928 | `_int_free` |
| 4.00% | 802 | `unlink_chunk.isra.0` |
| 3.25% | 652 | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle` |
| 3.12% | 626 | `[k] 0xffffffff9b200080` |
| 2.86% | 575 | `tenferro_ad::eager::variants::backward_by_variants` |
| 2.23% | 448 | `cfree@GLIBC_2.2.5` |
| 2.06% | 414 | `malloc` |
| 2.05% | 412 | `core::ptr::drop_glue::<tenferro_ad::eager::residuals::ResidualNode>` |
| 2.04% | 409 | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |

## Gap attribution (function + file:line)

delta = share_A × µs_A − share_B × µs_B using self-sample shares from `perf_symbol_srcline.txt`; cumulative rows stop at ≥80% of the measured gap.

### untracked_t1 − compute_t1: 1.074 − 0.580 = **0.495 µs**

**By named function** (positive contributors until cumulative ≥80% of the gap; dominant file:line shown):

| delta µs | share A | share B | cum / gap | function | dominant file:line |
|---:|---:|---:|---:|---|---|
| +0.0656 | 6.10% | 0.00% | 13.3% | `_int_free` | `./malloc/malloc.c:4547` |
| +0.0366 | 3.40% | 0.00% | 20.7% | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` | `extern/tenferro-rs/crates/tenferro-ad/src/eager.rs:211` |
| +0.0302 | 10.73% | 14.67% | 26.8% | `__memmove_avx512_unaligned_erms` | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:379` |
| +0.0251 | 2.34% | 0.00% | 31.9% | `cfree@GLIBC_2.2.5` | `./malloc/malloc.c:3398` |
| +0.0251 | 3.12% | 1.44% | 36.9% | `<tenferro_tensor::types::TypedTensor<num_complex::Complex<f64>>>::physical_layout` | `cargo/tinyvec-1.13.3/src/tinyvec.rs:132` |
| +0.0251 | 2.33% | 0.00% | 42.0% | `malloc` | `./malloc/malloc.c:3354` |
| +0.0250 | 3.38% | 1.94% | 47.1% | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` | `extern/tenferro-rs/crates/tenferro-tensor-core/src/layout.rs:255` |
| +0.0249 | 2.32% | 0.00% | 52.1% | `<tenferro_runtime::checkpoint::RetainedValue>::from_owned_tensor` | `extern/tenferro-rs/crates/tenferro-runtime/src/checkpoint.rs:148` |
| +0.0230 | 2.14% | 0.00% | 56.7% | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_in_session` | `extern/tenferro-rs/crates/tenferro-ad/src/eager_exec.rs:371` |
| +0.0201 | 1.87% | 0.00% | 60.8% | `<tenferro_runtime::checkpoint::RetainedValue>::tensor_read` | `rustc/library/core/src/result.rs:1490` |
| +0.0159 | 1.48% | 0.00% | 64.0% | `<alloc::sync::Arc<tenferro_runtime::checkpoint::RetainedValue>>::drop_slow` | `rustc/library/alloc/src/alloc.rs:205` |
| +0.0156 | 1.46% | 0.00% | 67.2% | `<tenferro_ad::eager::EagerTensor>::new_untracked_value_record` | `extern/tenferro-rs/crates/tenferro-ad/src/eager.rs:5278` |
| +0.0146 | 1.36% | 0.00% | 70.1% | `tenferro_ad::eager::ops::single_session_output` | `extern/tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:423` |
| +0.0114 | 1.06% | 0.00% | 72.5% | `<tenferro_runtime::checkpoint::RetainedValue>::is_owner_layout` | `extern/tenferro-rs/crates/tenferro-runtime/src/checkpoint.rs:313` |
| +0.0112 | 1.23% | 0.33% | 74.7% | `<tinyvec::tinyvec::TinyVec<[isize; 8]>>::reserve` | `cargo/tinyvec-1.13.3/src/tinyvec.rs:565` |
| +0.0111 | 3.30% | 4.20% | 77.0% | `strided_basic::map_view::map_into_uninit_with_kernel::<f32, tenferro_cpu::analytic::map_unary<f32, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>::{closure#0}, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>` | `cargo/strided-basic-0.18.0/src/map_view.rs:1465` |
| +0.0095 | 1.15% | 0.48% | 78.9% | `core::ptr::drop_glue::<tenferro_tensor::types::Tensor>` | `rustc/library/core/src/ptr/mod.rs:848` |
| +0.0079 | 0.73% | 0.00% | 80.5% | `<alloc::vec::Vec<tenferro_tensor::types::TensorRead> as alloc::vec::spec_from_iter_nested::SpecFromIterNested<tenferro_tensor::types::TensorRead, core::iter::adapters::map::Map<core::slice::iter::Iter<&tenferro_ad::eager::EagerTensor>, <tenferro_ad::eager::EagerTensor>::nary_op_in_session::{closure#2}::{closure#0}>>>::from_iter` | `rustc/library/alloc/src/raw_vec/mod.rs:0` |

Top negative function offsets:

| delta µs | share A | share B | function | dominant file:line |
|---:|---:|---:|---|---|
| -0.0115 | 3.29% | 8.07% | `tenferro_cpu::analytic::typed_unary_view_tensor_with_pool::<f32, tenferro_tensor_core::rank::DynRank, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>` | `rustc/library/core/src/result.rs:2177` |
| -0.0090 | 0.35% | 2.20% | `tenferro_cpu_basic::pooled_uninit_output::checked_compact_strides` | `extern/tenferro-rs/crates/tenferro-cpu-basic/src/pooled_uninit_output.rs:45` |
| -0.0089 | 0.77% | 2.98% | `<strided_view::view::StridedViewMut<core::mem::maybe_uninit::MaybeUninit<f32>>>::from_meta` | `cargo/strided-view-0.18.0/src/view.rs:132` |
| -0.0079 | 0.37% | 2.05% | `<tenferro_tensor::types::HostData<f32> as core::ops::drop::Drop>::drop` | `rustc/library/core/src/mem/mod.rs:978` |
| -0.0076 | 0.18% | 1.64% | `<tenferro_cpu_basic::buffer_pool::PoolState>::enforce_retention_limit` | `extern/tenferro-rs/crates/tenferro-cpu-basic/src/buffer_pool.rs:759` |
| -0.0059 | 1.21% | 3.26% | `<tinyvec::tinyvec::TinyVec<[usize; 8]> as core::iter::traits::collect::FromIterator<usize>>::from_iter::<core::iter::adapters::copied::Copied<core::slice::iter::Iter<usize>>>` | `cargo/tinyvec-1.13.3/src/tinyvec.rs:1584` |
| -0.0043 | 0.29% | 1.28% | `<tenferro_cpu::contraction::ExecutionResources>::exec` | `extern/tenferro-rs/crates/tenferro-cpu/src/contraction.rs:353` |
| -0.0037 | 0.82% | 2.15% | `tenferro_tensor_core::col_major_strides` | `extern/tenferro-rs/crates/tenferro-tensor-core/src/lib.rs:368` |

**By file:line** (positive contributors until cumulative ≥80% of the gap):

| delta µs | share A | share B | cum / gap | file:line | dominant function |
|---:|---:|---:|---:|---|---|
| +0.0227 | 3.57% | 2.69% | 4.6% | `rustc/library/core/src/ptr/mod.rs:848` | `core::ptr::drop_glue::<tenferro_tensor::types::Tensor>` |
| +0.0163 | 1.75% | 0.45% | 7.9% | `rustc/library/core/src/result.rs:1490` | `<tenferro_runtime::checkpoint::RetainedValue>::tensor_read` |
| +0.0147 | 1.37% | 0.00% | 10.9% | `./malloc/malloc.c:4547` | `_int_free` |
| +0.0141 | 1.31% | 0.00% | 13.7% | `rustc/library/alloc/src/alloc.rs:205` | `<alloc::sync::Arc<tenferro_runtime::checkpoint::RetainedValue>>::drop_slow` |
| +0.0139 | 1.87% | 1.07% | 16.5% | `rustc/library/core/src/result.rs:0` | `<tenferro_tensor::types::TypedTensor<num_complex::Complex<f64>>>::physical_layout` |
| +0.0136 | 1.27% | 0.00% | 19.3% | `./malloc/malloc.c:4658` | `_int_free` |
| +0.0119 | 1.11% | 0.00% | 21.7% | `extern/tenferro-rs/crates/tenferro-ad/src/eager_exec.rs:371` | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_in_session` |
| +0.0106 | 1.08% | 0.17% | 23.8% | `cargo/tinyvec-1.13.3/src/tinyvec.rs:132` | `<tenferro_tensor::types::TypedTensor<num_complex::Complex<f64>>>::physical_layout` |
| +0.0089 | 0.83% | 0.00% | 25.6% | `./malloc/malloc.c:3354` | `malloc` |
| +0.0082 | 0.77% | 0.00% | 27.3% | `rustc/library/alloc/src/alloc.rs:158` | `<tenferro_runtime::checkpoint::RetainedValue>::from_owned_tensor` |
| +0.0078 | 0.72% | 0.00% | 28.9% | `rustc/library/alloc/src/sync.rs:447` | `<tenferro_ad::eager::EagerTensor>::new_untracked_value_record` |
| +0.0076 | 0.71% | 0.00% | 30.4% | `extern/tenferro-rs/crates/tenferro-runtime/src/checkpoint.rs:148` | `<tenferro_runtime::checkpoint::RetainedValue>::from_owned_tensor` |
| +0.0073 | 0.68% | 0.00% | 31.9% | `./malloc/malloc.c:4495` | `_int_free` |
| +0.0072 | 0.67% | 0.00% | 33.3% | `./malloc/malloc.c:3398` | `cfree@GLIBC_2.2.5` |
| +0.0070 | 0.65% | 0.00% | 34.7% | `./malloc/malloc.c:3402` | `cfree@GLIBC_2.2.5` |
| +0.0065 | 1.08% | 0.88% | 36.1% | `cargo/tinyvec-1.13.3/src/tinyvec.rs:565` | `<tinyvec::tinyvec::TinyVec<[isize; 8]>>::reserve` |
| +0.0059 | 0.55% | 0.00% | 37.3% | `./malloc/malloc.c:4527` | `_int_free` |
| +0.0059 | 0.54% | 0.00% | 38.4% | `extern/tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:423` | `tenferro_ad::eager::ops::single_session_output` |
| +0.0059 | 0.54% | 0.00% | 39.6% | `./malloc/malloc.c:4518` | `_int_free` |
| +0.0051 | 0.48% | 0.00% | 40.7% | `extern/tenferro-rs/crates/tenferro-runtime/src/checkpoint.rs:313` | `<tenferro_runtime::checkpoint::RetainedValue>::is_owner_layout` |
| +0.0047 | 0.55% | 0.22% | 41.6% | `rustc/library/core/src/iter/adapters/take.rs:37` | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| +0.0045 | 0.42% | 0.00% | 42.5% | `extern/tenferro-rs/crates/tenferro-runtime/src/checkpoint.rs:160` | `<tenferro_runtime::checkpoint::RetainedValue>::from_owned_tensor` |
| +0.0044 | 0.41% | 0.00% | 43.4% | `extern/tenferro-rs/crates/tenferro-ad/src/eager.rs:5278` | `<tenferro_ad::eager::EagerTensor>::new_untracked_value_record` |
| +0.0044 | 1.50% | 2.02% | 44.3% | `rustc/library/core/src/result.rs:966` | `tenferro_tensor::types::typed::construct::try_typed_tensor_from_vec_col_major::<f32, tenferro_tensor_core::rank::DynRank, tinyvec::tinyvec::TinyVec<[usize; 8]>>` |
| +0.0043 | 0.40% | 0.00% | 45.2% | `rustc/library/alloc/src/boxed.rs:305` | `<tenferro_runtime::checkpoint::RetainedValue>::from_owned_tensor` |
| +0.0042 | 0.39% | 0.00% | 46.0% | `extern/tenferro-rs/crates/tenferro-ad/src/eager.rs:211` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0041 | 0.40% | 0.04% | 46.8% | `rustc/library/core/src/sync/atomic.rs:4374` | `core::ptr::drop_glue::<tenferro_ad::eager::EagerTensor>` |
| +0.0039 | 0.37% | 0.00% | 47.6% | `rustc/library/alloc/src/alloc.rs:156` | `<tenferro_runtime::checkpoint::RetainedValue>::from_owned_tensor` |
| +0.0039 | 0.37% | 0.00% | 48.4% | `./malloc/malloc.c:4521` | `_int_free` |
| +0.0038 | 0.36% | 0.00% | 49.2% | `extern/tenferro-rs/crates/tenferro-ad/src/eager.rs:212` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0036 | 0.33% | 0.00% | 49.9% | `./malloc/malloc.c:3186` | `malloc` |
| +0.0036 | 0.33% | 0.00% | 50.6% | `src/bin/perf_issue_case/latency_exp_chain.rs:111` | `perf_issue_case::latency_exp_chain::run::{closure#1}::{closure#0}` |
| +0.0035 | 0.32% | 0.00% | 51.3% | `extern/tenferro-rs/crates/tenferro-ad/src/eager_exec.rs:405` | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_in_session` |
| +0.0034 | 0.31% | 0.00% | 52.0% | `extern/tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:369` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0034 | 0.31% | 0.00% | 52.7% | `./malloc/malloc.c:3359` | `cfree@GLIBC_2.2.5` |
| +0.0034 | 0.31% | 0.00% | 53.4% | `extern/tenferro-rs/crates/tenferro-tensor/src/types/erased/read_write.rs:431` | `<tenferro_tensor::types::TensorRead>::shape` |
| +0.0033 | 0.31% | 0.00% | 54.1% | `rustc/library/alloc/src/sync.rs:3030` | `<alloc::sync::Arc<tenferro_ad::eager::EagerTensorRecord>>::drop_slow` |
| +0.0033 | 0.43% | 0.24% | 54.7% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:489` | `__memmove_avx512_unaligned_erms` |
| +0.0032 | 0.30% | 0.00% | 55.4% | `./malloc/malloc.c:3294` | `malloc` |
| +0.0032 | 0.49% | 0.35% | 56.0% | `cargo/tinyvec-1.13.3/src/tinyvec.rs:154` | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| +0.0031 | 0.45% | 0.30% | 56.6% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:498` | `__memmove_avx512_unaligned_erms` |
| +0.0030 | 0.34% | 0.11% | 57.3% | `cargo/tinyvec-1.13.3/src/arrayvec.rs:118` | `<tenferro_tensor::types::TypedTensor<num_complex::Complex<f64>>>::physical_layout` |
| +0.0030 | 0.28% | 0.00% | 57.9% | `extern/tenferro-rs/crates/tenferro-tensor/src/types/erased/tensor.rs:264` | `tenferro_tensor::types::erased::tensor::tensor_layout` |
| +0.0030 | 0.54% | 0.49% | 58.5% | `extern/tenferro-rs/crates/tenferro-tensor/src/types/typed/construct.rs:44` | `tenferro_tensor::types::typed::construct::try_typed_tensor_from_vec_col_major::<f32, tenferro_tensor_core::rank::DynRank, tinyvec::tinyvec::TinyVec<[usize; 8]>>` |
| +0.0030 | 1.40% | 2.07% | 59.1% | `rustc/library/core/src/ptr/non_null.rs:1663` | `tenferro_tensor::capability::capability_entry` |
| +0.0029 | 0.82% | 1.01% | 59.7% | `rustc/library/core/src/iter/adapters/zip.rs:300` | `strided_view::injectivity::validate_injective_layout_inputs` |
| +0.0029 | 0.42% | 0.27% | 60.2% | `cargo/strided-basic-0.18.0/src/kernel.rs:836` | `strided_basic::map_view::map_into_uninit_with_kernel::<f32, tenferro_cpu::analytic::map_unary<f32, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>::{closure#0}, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>` |
| +0.0029 | 0.38% | 0.21% | 60.8% | `extern/tenferro-rs/crates/tenferro-cpu-basic/src/pooled_uninit_output.rs:106` | `<tenferro_cpu_basic::pooled_uninit_output::PooledUninitOutput<f32>>::new::<&[usize]>` |
| +0.0028 | 0.57% | 0.57% | 61.4% | `cargo/tinyvec-1.13.3/src/arrayvec.rs:159` | `tenferro_tensor::types::typed::construct::try_typed_tensor_from_vec_col_major::<f32, tenferro_tensor_core::rank::DynRank, tinyvec::tinyvec::TinyVec<[usize; 8]>>` |
| +0.0028 | 0.26% | 0.00% | 62.0% | `./malloc/malloc.c:4505` | `_int_free` |
| +0.0028 | 0.26% | 0.00% | 62.6% | `./malloc/malloc.c:4510` | `_int_free` |
| +0.0028 | 0.36% | 0.17% | 63.1% | `rustc/library/core/src/mem/maybe_uninit.rs:575` | `<fearless_simd::generated::avx512::Avx512 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_avx512::<elem_simd_math::dispatch::f32::exp::{closure#3}, ()>` |
| +0.0028 | 0.32% | 0.12% | 63.7% | `rustc/library/core/src/ptr/mod.rs:1758` | `tenferro_ad::eager::ops::single_session_output` |
| +0.0027 | 0.36% | 0.19% | 64.2% | `cargo/strided-view-0.18.0/src/view.rs:914` | `<strided_view::view::StridedViewMut<core::mem::maybe_uninit::MaybeUninit<f32>>>::from_meta` |
| +0.0027 | 0.25% | 0.00% | 64.8% | `extern/tenferro-rs/crates/tenferro-ad/src/eager_exec.rs:0` | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_in_session` |
| +0.0026 | 0.37% | 0.23% | 65.3% | `extern/tenferro-rs/crates/tenferro-tensor-core/src/layout.rs:255` | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| +0.0026 | 0.34% | 0.19% | 65.8% | `extern/tenferro-rs/crates/tenferro-tensor-core/src/layout.rs:244` | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| +0.0026 | 0.24% | 0.00% | 66.3% | `extern/tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:363` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0025 | 0.41% | 0.32% | 66.9% | `extern/tenferro-rs/crates/tenferro-cpu/src/analytic.rs:550` | `tenferro_cpu::analytic::exp_read_with_pool` |
| +0.0025 | 0.36% | 0.23% | 67.4% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:266` | `__memmove_avx512_unaligned_erms` |
| +0.0025 | 0.40% | 0.31% | 67.9% | `extern/tenferro-rs/crates/tenferro-cpu-basic/src/pooled_uninit_output.rs:109` | `<tenferro_cpu_basic::pooled_uninit_output::PooledUninitOutput<f32>>::new::<&[usize]>` |
| +0.0025 | 0.37% | 0.25% | 68.4% | `cargo/tinyvec-1.13.3/src/arrayvec.rs:0` | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| +0.0025 | 0.30% | 0.13% | 68.9% | `rustc/library/alloc/src/raw_vec/mod.rs:0` | `<alloc::vec::Vec<tenferro_tensor::types::TensorRead> as alloc::vec::spec_from_iter_nested::SpecFromIterNested<tenferro_tensor::types::TensorRead, core::iter::adapters::map::Map<core::slice::iter::Iter<&tenferro_ad::eager::EagerTensor>, <tenferro_ad::eager::EagerTensor>::nary_op_in_session::{closure#2}::{closure#0}>>>::from_iter` |
| +0.0025 | 0.38% | 0.29% | 69.4% | `cargo/strided-basic-0.18.0/src/map_view.rs:1617` | `strided_basic::map_view::map_into_uninit_with_kernel::<f32, tenferro_cpu::analytic::map_unary<f32, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>::{closure#0}, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>` |
| +0.0024 | 0.54% | 0.59% | 69.9% | `extern/tenferro-rs/crates/tenferro-cpu-basic/src/pooled_uninit_output.rs:97` | `<tenferro_cpu_basic::pooled_uninit_output::PooledUninitOutput<f32>>::new::<&[usize]>` |
| +0.0024 | 0.28% | 0.11% | 70.4% | `src/exec.rs:58` | `<tcontract_exec::exec::Exec>::serial_with_workspace` |
| +0.0024 | 0.22% | 0.00% | 70.8% | `./malloc/arena.c:153` | `cfree@GLIBC_2.2.5` |
| +0.0024 | 0.39% | 0.32% | 71.3% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:497` | `__memmove_avx512_unaligned_erms` |
| +0.0023 | 0.28% | 0.12% | 71.8% | `rustc/library/core/src/slice/iter/macros.rs:180` | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| +0.0023 | 0.37% | 0.30% | 72.2% | `extern/tenferro-rs/crates/tenferro-cpu-basic/src/buffer_pool.rs:391` | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle` |
| +0.0023 | 1.01% | 1.49% | 72.7% | `rustc/library/core/src/num/uint_macros.rs:3242` | `strided_view::injectivity::interleaved_block` |
| +0.0022 | 0.27% | 0.12% | 73.1% | `rustc/library/core/src/num/int_macros.rs:0` | `strided_basic::kernel::contiguous_layout` |
| +0.0022 | 0.42% | 0.40% | 73.6% | `rustc/library/core/src/slice/cmp.rs:154` | `<tenferro_runtime::checkpoint::RetainedValue>::is_owner_layout` |
| +0.0021 | 0.20% | 0.02% | 74.0% | `rustc/library/alloc/src/sync.rs:3667` | `<alloc::sync::Arc<tenferro_runtime::checkpoint::RetainedValue>>::drop_slow` |
| +0.0021 | 0.20% | 0.00% | 74.4% | `extern/tenferro-rs/crates/tenferro-runtime/src/checkpoint.rs:143` | `<tenferro_runtime::checkpoint::RetainedValue>::from_tensor` |
| +0.0021 | 0.20% | 0.00% | 74.9% | `extern/tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:366` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0021 | 0.32% | 0.24% | 75.3% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:256` | `__memmove_avx512_unaligned_erms` |
| +0.0020 | 0.38% | 0.36% | 75.7% | `cargo/tinyvec-1.13.3/src/tinyvec.rs:578` | `<tinyvec::tinyvec::TinyVec<[usize; 8]>>::reserve` |
| +0.0020 | 0.19% | 0.00% | 76.1% | `rustc/library/alloc/src/raw_vec/mod.rs:489` | `<alloc::vec::Vec<tenferro_tensor::types::TensorRead> as alloc::vec::spec_from_iter_nested::SpecFromIterNested<tenferro_tensor::types::TensorRead, core::iter::adapters::map::Map<core::slice::iter::Iter<&tenferro_ad::eager::EagerTensor>, <tenferro_ad::eager::EagerTensor>::nary_op_in_session::{closure#2}::{closure#0}>>>::from_iter` |
| +0.0020 | 0.20% | 0.04% | 76.5% | `src/injectivity.rs:58` | `strided_view::injectivity::is_injective_layout_without_alloc` |
| +0.0020 | 0.28% | 0.18% | 76.9% | `extern/tenferro-rs/crates/tenferro-cpu-basic/src/pooled_uninit_output.rs:349` | `<tenferro_cpu_basic::pooled_uninit_output::PooledUninitOutput<f32>>::finish::<tenferro_tensor_core::rank::DynRank>` |
| +0.0019 | 0.18% | 0.00% | 77.3% | `./malloc/malloc.c:3401` | `cfree@GLIBC_2.2.5` |
| +0.0019 | 0.18% | 0.00% | 77.7% | `rustc/library/alloc/src/sync.rs:2240` | `<alloc::sync::Arc<tenferro_ad::eager::EagerTensorRecord>>::drop_slow` |
| +0.0019 | 0.22% | 0.09% | 78.0% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:499` | `__memmove_avx512_unaligned_erms` |
| +0.0018 | 0.20% | 0.06% | 78.4% | `rustc/library/core/src/ops/function.rs:250` | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_with_session` |
| +0.0018 | 0.17% | 0.00% | 78.8% | `rustc/library/alloc/src/rc.rs:3378` | `<alloc::sync::Arc<tenferro_runtime::checkpoint::RetainedValue>>::drop_slow` |
| +0.0018 | 0.17% | 0.00% | 79.1% | `extern/tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:376` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0018 | 0.17% | 0.00% | 79.5% | `./malloc/malloc.c:3190` | `malloc` |
| +0.0018 | 0.23% | 0.11% | 79.9% | `extern/tenferro-rs/crates/tenferro-cpu-basic/src/buffer_pool.rs:320` | `<f32 as tenferro_cpu_basic::buffer_pool::private::Sealed>::pool_acquire_uninit_tracked` |
| +0.0018 | 0.23% | 0.12% | 80.2% | `extern/tenferro-rs/crates/tenferro-cpu/src/exec_session.rs:346` | `<tenferro_cpu::engine::CpuEngine as tenferro_tensor::backend::TensorAnalytic>::exp_read` |

File:line rows shown: 90; positive 0.6030 µs, negative -0.1240 µs.

Top negative file:line offsets:

| delta µs | share A | share B | file:line | dominant function |
|---:|---:|---:|---|---|
| -0.0109 | 0.26% | 2.35% | `cargo/strided-view-0.18.0/src/view.rs:132` | `<strided_view::view::StridedViewMut<core::mem::maybe_uninit::MaybeUninit<f32>>>::from_meta` |
| -0.0086 | 0.21% | 1.88% | `extern/tenferro-rs/crates/tenferro-cpu/src/analytic.rs:347` | `tenferro_cpu::analytic::typed_unary_view_tensor_with_pool::<f32, tenferro_tensor_core::rank::DynRank, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>` |
| -0.0077 | 0.12% | 1.56% | `extern/tenferro-rs/crates/tenferro-cpu-basic/src/buffer_pool.rs:759` | `<tenferro_cpu_basic::buffer_pool::PoolState>::enforce_retention_limit` |
| -0.0058 | 0.75% | 2.39% | `cargo/tinyvec-1.13.3/src/tinyvec.rs:1584` | `<tinyvec::tinyvec::TinyVec<[usize; 8]> as core::iter::traits::collect::FromIterator<usize>>::from_iter::<core::iter::adapters::copied::Copied<core::slice::iter::Iter<usize>>>` |
| -0.0044 | 0.07% | 0.88% | `extern/tenferro-rs/crates/tenferro-cpu/src/contraction.rs:353` | `<tenferro_cpu::contraction::ExecutionResources>::exec` |
| -0.0041 | 0.14% | 0.97% | `extern/tenferro-rs/crates/tenferro-tensor-core/src/lib.rs:368` | `tenferro_tensor_core::col_major_strides` |

### untracked_t8 − compute_t8: 1.297 − 0.821 = **0.476 µs**

**By named function** (positive contributors until cumulative ≥80% of the gap; dominant file:line shown):

| delta µs | share A | share B | cum / gap | function | dominant file:line |
|---:|---:|---:|---:|---|---|
| +0.0651 | 11.61% | 10.42% | 13.7% | `__memmove_avx512_unaligned_erms` | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:489` |
| +0.0586 | 4.52% | 0.00% | 26.0% | `_int_free` | `./malloc/malloc.c:4658` |
| +0.0343 | 2.65% | 0.00% | 33.2% | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` | `extern/tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:363` |
| +0.0327 | 3.45% | 1.47% | 40.1% | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` | `cargo/tinyvec-1.13.3/src/tinyvec.rs:154` |
| +0.0261 | 2.01% | 0.00% | 45.5% | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_in_session` | `extern/tenferro-rs/crates/tenferro-ad/src/eager_exec.rs:371` |
| +0.0256 | 2.67% | 1.09% | 50.9% | `<tenferro_tensor::types::TypedTensor<num_complex::Complex<f64>>>::physical_layout` | `cargo/tinyvec-1.13.3/src/tinyvec.rs:132` |
| +0.0240 | 1.85% | 0.00% | 56.0% | `cfree@GLIBC_2.2.5` | `./malloc/malloc.c:3398` |
| +0.0236 | 1.82% | 0.00% | 60.9% | `<tenferro_runtime::checkpoint::RetainedValue>::tensor_read` | `rustc/library/core/src/result.rs:1490` |
| +0.0197 | 1.52% | 0.00% | 65.1% | `<tenferro_ad::eager::EagerTensor>::new_untracked_value_record` | `rustc/library/alloc/src/sync.rs:447` |
| +0.0195 | 1.50% | 0.00% | 69.2% | `malloc` | `./malloc/malloc.c:3354` |
| +0.0180 | 1.39% | 0.00% | 72.9% | `<tenferro_runtime::checkpoint::RetainedValue>::from_owned_tensor` | `extern/tenferro-rs/crates/tenferro-runtime/src/checkpoint.rs:148` |
| +0.0149 | 1.15% | 0.00% | 76.1% | `tenferro_ad::eager::ops::single_session_output` | `rustc/library/core/src/ptr/mod.rs:1758` |
| +0.0138 | 1.06% | 0.00% | 79.0% | `<alloc::sync::Arc<tenferro_runtime::checkpoint::RetainedValue>>::drop_slow` | `rustc/library/alloc/src/alloc.rs:205` |
| +0.0112 | 0.87% | 0.00% | 81.3% | `<alloc::vec::Vec<tenferro_tensor::types::TensorRead> as alloc::vec::spec_from_iter_nested::SpecFromIterNested<tenferro_tensor::types::TensorRead, core::iter::adapters::map::Map<core::slice::iter::Iter<&tenferro_ad::eager::EagerTensor>, <tenferro_ad::eager::EagerTensor>::nary_op_in_session::{closure#2}::{closure#0}>>>::from_iter` | `rustc/library/alloc/src/raw_vec/mod.rs:0` |

Top negative function offsets:

| delta µs | share A | share B | function | dominant file:line |
|---:|---:|---:|---|---|
| -0.0164 | 1.31% | 4.07% | `<threadteam::reserve::Team>::try_exec` | `src/reserve.rs:358` |
| -0.0129 | 0.00% | 1.57% | `perf_issue_case::latency_exp_chain::run::{closure#0}` | `src/bin/perf_issue_case/latency_exp_chain.rs:72` |
| -0.0110 | 2.76% | 5.70% | `<tenferro_cpu::engine::CpuEngine as tenferro_tensor::backend::TensorAnalytic>::exp_read` | `extern/tenferro-rs/crates/tenferro-cpu/src/exec_session.rs:225` |
| -0.0092 | 0.17% | 1.40% | `core::ptr::drop_glue::<tenferro_tensor::types::DynamicStorage<f32, tenferro_tensor_core::rank::DynRank>>` | `rustc/library/core/src/ptr/mod.rs:848` |
| -0.0071 | 0.14% | 1.08% | `<std::thread::local::LocalKey<core::cell::Cell<usize>>>::with::<threadteam::pin::available::{closure#0}, usize>` | `rustc/library/std/src/thread/local.rs:462` |
| -0.0052 | 0.46% | 1.36% | `<tenferro_tensor::types::HostData<f32> as core::ops::drop::Drop>::drop` | `rustc/library/core/src/mem/mod.rs:978` |
| -0.0042 | 2.95% | 5.16% | `strided_basic::map_view::map_into_uninit_with_kernel::<f32, tenferro_cpu::analytic::map_unary<f32, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>::{closure#0}, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>` | `cargo/strided-basic-0.18.0/src/kernel.rs:836` |
| -0.0031 | 0.14% | 0.60% | `<tenferro_cpu_basic::buffer_pool::PoolState>::enforce_retention_limit` | `extern/tenferro-rs/crates/tenferro-cpu-basic/src/buffer_pool.rs:759` |

**By file:line** (positive contributors until cumulative ≥80% of the gap):

| delta µs | share A | share B | cum / gap | file:line | dominant function |
|---:|---:|---:|---:|---|---|
| +0.0181 | 1.58% | 0.29% | 3.8% | `rustc/library/core/src/result.rs:1490` | `<tenferro_runtime::checkpoint::RetainedValue>::tensor_read` |
| +0.0150 | 1.16% | 0.00% | 7.0% | `rustc/library/alloc/src/alloc.rs:205` | `<alloc::sync::Arc<tenferro_runtime::checkpoint::RetainedValue>>::drop_slow` |
| +0.0142 | 1.10% | 0.00% | 9.9% | `extern/tenferro-rs/crates/tenferro-ad/src/eager_exec.rs:371` | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_in_session` |
| +0.0133 | 1.03% | 0.00% | 12.7% | `./malloc/malloc.c:4658` | `_int_free` |
| +0.0126 | 1.77% | 1.25% | 15.4% | `rustc/library/core/src/result.rs:0` | `<tenferro_tensor::types::TypedTensor<num_complex::Complex<f64>>>::physical_layout` |
| +0.0109 | 0.84% | 0.00% | 17.7% | `./malloc/malloc.c:4547` | `_int_free` |
| +0.0102 | 0.85% | 0.10% | 19.8% | `cargo/tinyvec-1.13.3/src/tinyvec.rs:132` | `<tenferro_tensor::types::TypedTensor<num_complex::Complex<f64>>>::physical_layout` |
| +0.0095 | 2.22% | 2.35% | 21.8% | `rustc/library/core/src/ptr/mod.rs:848` | `core::ptr::drop_glue::<tenferro_tensor::types::DynamicStorage<f32, tenferro_tensor_core::rank::DynRank>>` |
| +0.0090 | 0.69% | 0.00% | 23.7% | `rustc/library/alloc/src/boxed.rs:305` | `<tenferro_ad::eager::EagerTensor>::new_untracked_value_record` |
| +0.0085 | 0.66% | 0.00% | 25.5% | `rustc/library/alloc/src/sync.rs:447` | `<tenferro_ad::eager::EagerTensor>::new_untracked_value_record` |
| +0.0072 | 0.56% | 0.00% | 27.0% | `rustc/library/alloc/src/alloc.rs:158` | `<tenferro_ad::eager::EagerTensor>::new_untracked_value_record` |
| +0.0069 | 0.89% | 0.56% | 28.5% | `cargo/tinyvec-1.13.3/src/tinyvec.rs:565` | `<tinyvec::tinyvec::TinyVec<[isize; 8]>>::reserve` |
| +0.0068 | 1.49% | 1.52% | 29.9% | `rustc/library/core/src/ptr/non_null.rs:1663` | `tenferro_tensor::capability::capability_entry` |
| +0.0066 | 0.51% | 0.00% | 31.3% | `./malloc/malloc.c:3354` | `malloc` |
| +0.0064 | 0.50% | 0.00% | 32.6% | `extern/tenferro-rs/crates/tenferro-runtime/src/checkpoint.rs:148` | `<tenferro_runtime::checkpoint::RetainedValue>::from_owned_tensor` |
| +0.0063 | 1.31% | 1.29% | 34.0% | `rustc/library/core/src/result.rs:2177` | `<tenferro_tensor::types::TypedTensor<f32>>::from_vec_col_major_with_recycler::<tinyvec::tinyvec::TinyVec<[usize; 8]>>` |
| +0.0062 | 0.47% | 0.00% | 35.3% | `./malloc/malloc.c:3398` | `cfree@GLIBC_2.2.5` |
| +0.0061 | 0.47% | 0.00% | 36.5% | `./malloc/malloc.c:4527` | `_int_free` |
| +0.0058 | 0.45% | 0.00% | 37.7% | `rustc/library/alloc/src/sync.rs:3030` | `<alloc::sync::Arc<tenferro_ad::eager::EagerTensorRecord>>::drop_slow` |
| +0.0057 | 0.47% | 0.04% | 38.9% | `rustc/library/core/src/ptr/mod.rs:1758` | `tenferro_ad::eager::ops::single_session_output` |
| +0.0054 | 0.42% | 0.00% | 40.1% | `./malloc/malloc.c:3402` | `cfree@GLIBC_2.2.5` |
| +0.0053 | 0.41% | 0.00% | 41.2% | `extern/tenferro-rs/crates/tenferro-runtime/src/checkpoint.rs:313` | `<tenferro_runtime::checkpoint::RetainedValue>::is_owner_layout` |
| +0.0052 | 0.40% | 0.00% | 42.3% | `./malloc/malloc.c:4495` | `_int_free` |
| +0.0051 | 0.39% | 0.00% | 43.4% | `./malloc/malloc.c:4518` | `_int_free` |
| +0.0049 | 0.41% | 0.05% | 44.4% | `rustc/library/alloc/src/raw_vec/mod.rs:0` | `<alloc::vec::Vec<tenferro_tensor::types::TensorRead> as alloc::vec::spec_from_iter_nested::SpecFromIterNested<tenferro_tensor::types::TensorRead, core::iter::adapters::map::Map<core::slice::iter::Iter<&tenferro_ad::eager::EagerTensor>, <tenferro_ad::eager::EagerTensor>::nary_op_in_session::{closure#2}::{closure#0}>>>::from_iter` |
| +0.0047 | 0.52% | 0.26% | 45.4% | `cargo/tinyvec-1.13.3/src/tinyvec.rs:154` | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| +0.0045 | 0.46% | 0.18% | 46.3% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:255` | `__memmove_avx512_unaligned_erms` |
| +0.0042 | 0.38% | 0.08% | 47.2% | `src/reserve.rs:346` | `<threadteam::reserve::Team>::try_exec` |
| +0.0040 | 0.36% | 0.08% | 48.0% | `cargo/tinyvec-1.13.3/src/arrayvec.rs:118` | `<tenferro_tensor::types::TypedTensor<num_complex::Complex<f64>>>::physical_layout` |
| +0.0039 | 0.30% | 0.00% | 48.9% | `./malloc/malloc.c:4510` | `_int_free` |
| +0.0037 | 0.55% | 0.43% | 49.6% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:496` | `__memmove_avx512_unaligned_erms` |
| +0.0036 | 0.28% | 0.00% | 50.4% | `./malloc/malloc.c:3294` | `malloc` |
| +0.0035 | 0.27% | 0.00% | 51.1% | `src/bin/perf_issue_case/latency_exp_chain.rs:111` | `perf_issue_case::latency_exp_chain::run::{closure#1}::{closure#0}` |
| +0.0034 | 0.27% | 0.00% | 51.9% | `rustc/library/alloc/src/alloc.rs:156` | `<tenferro_ad::eager::EagerTensor>::new_untracked_value_record` |
| +0.0034 | 0.43% | 0.26% | 52.6% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:380` | `__memmove_avx512_unaligned_erms` |
| +0.0033 | 0.26% | 0.00% | 53.3% | `./malloc/malloc.c:3359` | `cfree@GLIBC_2.2.5` |
| +0.0033 | 0.38% | 0.19% | 54.0% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:491` | `__memmove_avx512_unaligned_erms` |
| +0.0032 | 0.27% | 0.04% | 54.6% | `rustc/library/core/src/sync/atomic.rs:4374` | `core::ptr::drop_glue::<tenferro_ad::eager::EagerTensor>` |
| +0.0032 | 0.24% | 0.00% | 55.3% | `extern/tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:363` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0031 | 0.32% | 0.12% | 56.0% | `rustc/library/core/src/slice/cmp.rs:154` | `<tenferro_runtime::checkpoint::RetainedValue>::is_owner_layout` |
| +0.0031 | 0.31% | 0.11% | 56.6% | `extern/tenferro-rs/crates/tenferro-tensor-core/src/layout.rs:244` | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| +0.0031 | 0.27% | 0.05% | 57.3% | `cargo/tcontract-exec-0.16.0/src/batch.rs:249` | `<tenferro_cpu::contraction::ExecutionResources>::exec` |
| +0.0031 | 0.24% | 0.00% | 57.9% | `./malloc/malloc.c:3401` | `cfree@GLIBC_2.2.5` |
| +0.0030 | 0.23% | 0.00% | 58.6% | `extern/tenferro-rs/crates/tenferro-tensor/src/types/erased/tensor.rs:264` | `tenferro_tensor::types::erased::tensor::tensor_layout` |
| +0.0030 | 0.23% | 0.00% | 59.2% | `extern/tenferro-rs/crates/tenferro-ad/src/eager.rs:212` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0029 | 0.22% | 0.00% | 59.8% | `./malloc/malloc.c:4505` | `_int_free` |
| +0.0027 | 0.38% | 0.26% | 60.4% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:256` | `__memmove_avx512_unaligned_erms` |
| +0.0027 | 0.21% | 0.00% | 60.9% | `extern/tenferro-rs/crates/tenferro-ad/src/eager.rs:211` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0026 | 0.26% | 0.09% | 61.5% | `extern/tenferro-rs/crates/tenferro-tensor-core/src/layout.rs:251` | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| +0.0026 | 0.20% | 0.00% | 62.0% | `rustc/library/core/src/result.rs:1183` | `<core::iter::adapters::map::Map<core::slice::iter::Iter<&tenferro_ad::eager::EagerTensor>, <tenferro_ad::eager::EagerTensor>::nary_op_in_session::{closure#2}::{closure#0}> as core::iter::traits::iterator::Iterator>::fold::<(), core::iter::traits::iterator::Iterator::for_each::call<tenferro_tensor::types::TensorRead, <alloc::vec::Vec<tenferro_tensor::types::TensorRead>>::extend_trusted<core::iter::adapters::map::Map<core::slice::iter::Iter<&tenferro_ad::eager::EagerTensor>, <tenferro_ad::eager::EagerTensor>::nary_op_in_session::{closure#2}::{closure#0}>>::{closure#0}>::{closure#0}>` |
| +0.0026 | 0.20% | 0.00% | 62.6% | `./malloc/malloc.c:4521` | `_int_free` |
| +0.0026 | 0.44% | 0.38% | 63.1% | `cargo/tinyvec-1.13.3/src/arrayvec.rs:0` | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| +0.0026 | 0.66% | 0.73% | 63.7% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:498` | `__memmove_avx512_unaligned_erms` |
| +0.0025 | 0.61% | 0.66% | 64.2% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:497` | `__memmove_avx512_unaligned_erms` |
| +0.0025 | 0.30% | 0.17% | 64.7% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:262` | `__memmove_avx512_unaligned_erms` |
| +0.0025 | 0.40% | 0.33% | 65.3% | `rustc/library/core/src/iter/adapters/take.rs:37` | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| +0.0024 | 0.19% | 0.00% | 65.8% | `extern/tenferro-rs/crates/tenferro-ad/src/eager.rs:5966` | `<tenferro_ad::eager::EagerTensor>::new_untracked_value_record` |
| +0.0024 | 0.19% | 0.00% | 66.3% | `extern/tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:366` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0023 | 0.89% | 1.12% | 66.8% | `rustc/library/core/src/result.rs:966` | `tenferro_tensor::types::typed::construct::try_typed_tensor_from_vec_col_major::<f32, tenferro_tensor_core::rank::DynRank, tinyvec::tinyvec::TinyVec<[usize; 8]>>` |
| +0.0022 | 0.17% | 0.00% | 67.2% | `extern/tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:334` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0022 | 0.17% | 0.00% | 67.7% | `./malloc/arena.c:153` | `cfree@GLIBC_2.2.5` |
| +0.0022 | 0.25% | 0.13% | 68.1% | `rustc/library/core/src/ops/function.rs:250` | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_with_session` |
| +0.0021 | 0.88% | 1.13% | 68.6% | `rustc/library/core/src/num/uint_macros.rs:3242` | `strided_view::injectivity::interleaved_block` |
| +0.0021 | 0.27% | 0.16% | 69.0% | `extern/tenferro-rs/crates/tenferro-tensor-core/src/layout.rs:255` | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| +0.0021 | 0.54% | 0.60% | 69.5% | `rustc/library/core/src/iter/adapters/zip.rs:0` | `strided_view::injectivity::interleaved_block` |
| +0.0021 | 0.16% | 0.00% | 69.9% | `extern/tenferro-rs/crates/tenferro-ad/src/eager_exec.rs:405` | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_in_session` |
| +0.0021 | 0.16% | 0.00% | 70.3% | `extern/tenferro-rs/crates/tenferro-tensor/src/types/erased/read_write.rs:431` | `<tenferro_tensor::types::TensorRead>::shape` |
| +0.0021 | 0.27% | 0.18% | 70.8% | `extern/tenferro-rs/crates/tenferro-tensor/src/types/typed/construct.rs:46` | `tenferro_tensor::types::typed::construct::try_typed_tensor_from_vec_col_major::<f32, tenferro_tensor_core::rank::DynRank, tinyvec::tinyvec::TinyVec<[usize; 8]>>` |
| +0.0021 | 0.73% | 0.89% | 71.2% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:489` | `__memmove_avx512_unaligned_erms` |
| +0.0020 | 0.15% | 0.00% | 71.6% | `extern/tenferro-rs/crates/tenferro-ad/src/eager_exec.rs:354` | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_with_session` |
| +0.0020 | 0.15% | 0.00% | 72.0% | `./malloc/malloc.c:3186` | `malloc` |
| +0.0020 | 0.15% | 0.00% | 72.5% | `extern/tenferro-rs/crates/tenferro-ad/src/eager_exec.rs:0` | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_in_session` |
| +0.0020 | 0.26% | 0.17% | 72.9% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:265` | `__memmove_avx512_unaligned_erms` |
| +0.0020 | 0.24% | 0.15% | 73.3% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:266` | `__memmove_avx512_unaligned_erms` |
| +0.0019 | 0.45% | 0.49% | 73.7% | `cargo/strided-view-0.18.0/src/view.rs:914` | `<strided_view::view::StridedViewMut<core::mem::maybe_uninit::MaybeUninit<f32>>>::from_meta` |
| +0.0019 | 0.15% | 0.00% | 74.1% | `extern/tenferro-rs/crates/tenferro-ad/src/eager.rs:3234` | `<tenferro_ad::eager::EagerSession>::exp` |
| +0.0019 | 0.15% | 0.00% | 74.5% | `extern/tenferro-rs/crates/tenferro-ad/src/eager_exec.rs:650` | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_in_session` |
| +0.0019 | 0.20% | 0.08% | 74.9% | `rustc/library/core/src/num/int_macros.rs:2557` | `tenferro_cpu_basic::typed_view_from_view::<f32, tenferro_tensor_core::rank::DynRank>` |
| +0.0018 | 0.22% | 0.13% | 75.3% | `extern/tenferro-rs/crates/tenferro-tensor-core/src/layout.rs:249` | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| +0.0018 | 0.21% | 0.11% | 75.6% | `cargo/tinyvec-1.13.3/src/arrayvec.rs:627` | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| +0.0018 | 0.20% | 0.10% | 76.0% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:381` | `__memmove_avx512_unaligned_erms` |
| +0.0018 | 0.14% | 0.00% | 76.4% | `rustc/library/alloc/src/raw_vec/mod.rs:489` | `<alloc::vec::Vec<tenferro_tensor::types::TensorRead> as alloc::vec::spec_from_iter_nested::SpecFromIterNested<tenferro_tensor::types::TensorRead, core::iter::adapters::map::Map<core::slice::iter::Iter<&tenferro_ad::eager::EagerTensor>, <tenferro_ad::eager::EagerTensor>::nary_op_in_session::{closure#2}::{closure#0}>>>::from_iter` |
| +0.0018 | 0.14% | 0.00% | 76.8% | `extern/tenferro-rs/crates/tenferro-ad/src/eager.rs:568` | `<tenferro_ad::eager::EagerTensor>::new_untracked_result` |
| +0.0018 | 0.38% | 0.39% | 77.2% | `cargo/elem-simd-math-0.1.3/src/dispatch.rs:308` | `<fearless_simd::generated::avx512::Avx512 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_avx512::<elem_simd_math::dispatch::f32::exp::{closure#3}, ()>` |
| +0.0018 | 0.33% | 0.30% | 77.5% | `[k] 0xffffffff9c897b56` | `[k] 0xffffffff9c897b56` |
| +0.0018 | 0.24% | 0.16% | 77.9% | `cargo/tinyvec-1.13.3/src/tinyvec.rs:571` | `<tinyvec::tinyvec::TinyVec<[isize; 8]>>::reserve` |
| +0.0017 | 0.43% | 0.46% | 78.3% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:488` | `__memmove_avx512_unaligned_erms` |
| +0.0017 | 0.24% | 0.18% | 78.6% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:376` | `__memmove_avx512_unaligned_erms` |
| +0.0016 | 0.62% | 0.78% | 79.0% | `rustc/library/core/src/slice/iter/macros.rs:0` | `strided_basic::kernel::total_len` |
| +0.0016 | 0.15% | 0.03% | 79.3% | `src/host.rs:61` | `<tcontract_exec::batch::WorkModel as core::default::Default>::default` |
| +0.0016 | 0.14% | 0.02% | 79.7% | `rustc/library/core/src/ptr/mod.rs:1966` | `<core::iter::adapters::map::Map<core::slice::iter::Iter<&tenferro_ad::eager::EagerTensor>, <tenferro_ad::eager::EagerTensor>::nary_op_in_session::{closure#2}::{closure#0}> as core::iter::traits::iterator::Iterator>::fold::<(), core::iter::traits::iterator::Iterator::for_each::call<tenferro_tensor::types::TensorRead, <alloc::vec::Vec<tenferro_tensor::types::TensorRead>>::extend_trusted<core::iter::adapters::map::Map<core::slice::iter::Iter<&tenferro_ad::eager::EagerTensor>, <tenferro_ad::eager::EagerTensor>::nary_op_in_session::{closure#2}::{closure#0}>>::{closure#0}>::{closure#0}>` |
| +0.0016 | 0.13% | 0.00% | 80.0% | `rustc/library/alloc/src/vec/spec_from_iter_nested.rs:61` | `<alloc::vec::Vec<tenferro_tensor::types::TensorRead> as alloc::vec::spec_from_iter_nested::SpecFromIterNested<tenferro_tensor::types::TensorRead, core::iter::adapters::map::Map<core::slice::iter::Iter<&tenferro_ad::eager::EagerTensor>, <tenferro_ad::eager::EagerTensor>::nary_op_in_session::{closure#2}::{closure#0}>>>::from_iter` |
| +0.0016 | 0.42% | 0.46% | 80.3% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:499` | `__memmove_avx512_unaligned_erms` |

File:line rows shown: 93; positive 0.6257 µs, negative -0.1498 µs.

Top negative file:line offsets:

| delta µs | share A | share B | file:line | dominant function |
|---:|---:|---:|---|---|
| -0.0116 | 0.00% | 1.41% | `src/bin/perf_issue_case/latency_exp_chain.rs:72` | `perf_issue_case::latency_exp_chain::run::{closure#0}` |
| -0.0075 | 0.12% | 1.10% | `rustc/library/std/src/thread/local.rs:462` | `<std::thread::local::LocalKey<core::cell::Cell<usize>>>::with::<threadteam::pin::available::{closure#0}, usize>` |
| -0.0063 | 1.33% | 2.88% | `extern/tenferro-rs/crates/tenferro-cpu/src/exec_session.rs:225` | `<tenferro_cpu::engine::CpuEngine as tenferro_tensor::backend::TensorAnalytic>::exp_read` |
| -0.0055 | 0.10% | 0.83% | `src/reserve.rs:358` | `<threadteam::reserve::Team>::try_exec` |
| -0.0044 | 0.07% | 0.64% | `src/reserve.rs:357` | `<threadteam::reserve::Team>::try_exec` |
| -0.0033 | 0.06% | 0.50% | `extern/tenferro-rs/crates/tenferro-cpu/src/exec_session.rs:224` | `<tenferro_cpu::engine::CpuEngine as tenferro_tensor::backend::TensorAnalytic>::exp_read` |

### compute_t8 − compute_t1: 0.821 − 0.580 = **0.241 µs**

**By named function** (positive contributors until cumulative ≥80% of the gap; dominant file:line shown):

| delta µs | share A | share B | cum / gap | function | dominant file:line |
|---:|---:|---:|---:|---|---|
| +0.0438 | 5.34% | 0.00% | 18.2% | `[k] 0xffffffff9b200080` | `[k] 0xffffffff9b200080` |
| +0.0334 | 4.07% | 0.00% | 32.0% | `<threadteam::reserve::Team>::try_exec` | `src/reserve.rs:358` |
| +0.0269 | 5.70% | 3.44% | 43.2% | `<tenferro_cpu::engine::CpuEngine as tenferro_tensor::backend::TensorAnalytic>::exp_read` | `extern/tenferro-rs/crates/tenferro-cpu/src/exec_session.rs:225` |
| +0.0180 | 5.16% | 4.20% | 50.6% | `strided_basic::map_view::map_into_uninit_with_kernel::<f32, tenferro_cpu::analytic::map_unary<f32, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>::{closure#0}, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>` | `cargo/strided-basic-0.18.0/src/kernel.rs:836` |
| +0.0120 | 1.46% | 0.00% | 55.6% | `<threadteam::reserve::LeaderGuard as core::ops::drop::Drop>::drop` | `src/reserve.rs:42` |
| +0.0118 | 1.44% | 0.00% | 60.5% | `syscall` | `../sysdeps/unix/sysv/linux/x86_64/syscall.S:37` |
| +0.0097 | 1.57% | 0.55% | 64.5% | `perf_issue_case::latency_exp_chain::run::{closure#0}` | `src/bin/perf_issue_case/latency_exp_chain.rs:72` |
| +0.0089 | 1.40% | 0.44% | 68.2% | `core::ptr::drop_glue::<tenferro_tensor::types::DynamicStorage<f32, tenferro_tensor_core::rank::DynRank>>` | `rustc/library/core/src/ptr/mod.rs:848` |
| +0.0089 | 1.08% | 0.00% | 71.9% | `<std::thread::local::LocalKey<core::cell::Cell<usize>>>::with::<threadteam::pin::available::{closure#0}, usize>` | `rustc/library/std/src/thread/local.rs:462` |
| +0.0085 | 2.77% | 2.46% | 75.4% | `<tenferro_cpu_basic::pooled_uninit_output::PooledUninitOutput<f32>>::new::<&[usize]>` | `extern/tenferro-rs/crates/tenferro-cpu-basic/src/pooled_uninit_output.rs:97` |
| +0.0070 | 1.82% | 1.37% | 78.3% | `<tenferro_cpu_basic::pooled_uninit_output::PooledUninitOutput<f32>>::as_uninit_view_mut` | `extern/tenferro-rs/crates/tenferro-cpu-basic/src/pooled_uninit_output.rs:210` |
| +0.0063 | 1.68% | 1.28% | 80.9% | `<tenferro_cpu::contraction::ExecutionResources>::exec` | `extern/tenferro-rs/crates/tenferro-cpu/src/contraction.rs:353` |

Top negative function offsets:

| delta µs | share A | share B | function | dominant file:line |
|---:|---:|---:|---|---|
| -0.0163 | 3.72% | 8.07% | `tenferro_cpu::analytic::typed_unary_view_tensor_with_pool::<f32, tenferro_tensor_core::rank::DynRank, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>` | `rustc/library/core/src/result.rs:2177` |
| -0.0123 | 0.81% | 3.26% | `<tinyvec::tinyvec::TinyVec<[usize; 8]> as core::iter::traits::collect::FromIterator<usize>>::from_iter::<core::iter::adapters::copied::Copied<core::slice::iter::Iter<usize>>>` | `cargo/tinyvec-1.13.3/src/tinyvec.rs:1584` |
| -0.0086 | 0.51% | 2.20% | `tenferro_cpu_basic::pooled_uninit_output::checked_compact_strides` | `extern/tenferro-rs/crates/tenferro-cpu-basic/src/pooled_uninit_output.rs:45` |
| -0.0076 | 0.59% | 2.15% | `tenferro_tensor_core::col_major_strides` | `extern/tenferro-rs/crates/tenferro-tensor-core/src/lib.rs:368` |
| -0.0050 | 3.75% | 6.17% | `tenferro_tensor::capability::capability_entry` | `extern/tenferro-rs/crates/tenferro-tensor/src/capability.rs:30` |
| -0.0046 | 0.60% | 1.64% | `<tenferro_cpu_basic::buffer_pool::PoolState>::enforce_retention_limit` | `extern/tenferro-rs/crates/tenferro-cpu-basic/src/buffer_pool.rs:759` |
| -0.0044 | 1.56% | 2.98% | `<strided_view::view::StridedViewMut<core::mem::maybe_uninit::MaybeUninit<f32>>>::from_meta` | `cargo/strided-view-0.18.0/src/view.rs:132` |
| -0.0039 | 2.02% | 3.52% | `tenferro_tensor::types::typed::construct::try_typed_tensor_from_vec_col_major::<f32, tenferro_tensor_core::rank::DynRank, tinyvec::tinyvec::TinyVec<[usize; 8]>>` | `rustc/library/core/src/result.rs:966` |

**By file:line** (positive contributors until cumulative ≥80% of the gap):

| delta µs | share A | share B | cum / gap | file:line | dominant function |
|---:|---:|---:|---:|---|---|
| +0.0438 | 5.34% | 0.00% | 18.2% | `[k] 0xffffffff9b200080` | `[k] 0xffffffff9b200080` |
| +0.0129 | 2.88% | 1.86% | 23.5% | `extern/tenferro-rs/crates/tenferro-cpu/src/exec_session.rs:225` | `<tenferro_cpu::engine::CpuEngine as tenferro_tensor::backend::TensorAnalytic>::exp_read` |
| +0.0092 | 1.41% | 0.40% | 27.3% | `src/bin/perf_issue_case/latency_exp_chain.rs:72` | `perf_issue_case::latency_exp_chain::run::{closure#0}` |
| +0.0090 | 1.16% | 0.09% | 31.1% | `rustc/library/core/src/mem/manually_drop.rs:181` | `<tenferro_cpu::engine::CpuEngine as tenferro_tensor::backend::TensorAnalytic>::exp_read` |
| +0.0090 | 1.10% | 0.02% | 34.8% | `rustc/library/std/src/thread/local.rs:462` | `<std::thread::local::LocalKey<core::cell::Cell<usize>>>::with::<threadteam::pin::available::{closure#0}, usize>` |
| +0.0075 | 0.91% | 0.00% | 37.9% | `src/reserve.rs:42` | `<threadteam::reserve::LeaderGuard as core::ops::drop::Drop>::drop` |
| +0.0068 | 0.83% | 0.00% | 40.7% | `src/reserve.rs:358` | `<threadteam::reserve::Team>::try_exec` |
| +0.0059 | 0.89% | 0.24% | 43.2% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:489` | `__memmove_avx512_unaligned_erms` |
| +0.0053 | 0.64% | 0.00% | 45.4% | `src/reserve.rs:357` | `<threadteam::reserve::Team>::try_exec` |
| +0.0049 | 0.59% | 0.00% | 47.4% | `[k] 0xffffffff9b2001c4` | `[k] 0xffffffff9b2001c4` |
| +0.0047 | 0.58% | 0.00% | 49.3% | `../sysdeps/unix/sysv/linux/x86_64/syscall.S:37` | `syscall` |
| +0.0043 | 0.73% | 0.30% | 51.1% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:498` | `__memmove_avx512_unaligned_erms` |
| +0.0041 | 1.25% | 1.07% | 52.8% | `rustc/library/core/src/result.rs:0` | `tenferro_cpu::analytic::typed_unary_view_tensor_with_pool::<f32, tenferro_tensor_core::rank::DynRank, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>` |
| +0.0038 | 0.53% | 0.10% | 54.4% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:501` | `__memmove_avx512_unaligned_erms` |
| +0.0037 | 2.35% | 2.69% | 55.9% | `rustc/library/core/src/ptr/mod.rs:848` | `core::ptr::drop_glue::<tenferro_tensor::types::TypedTensorView<num_complex::Complex<f64>>>` |
| +0.0036 | 0.65% | 0.29% | 57.4% | `rustc/library/core/src/sync/atomic.rs:4408` | `<threadteam::reserve::LeaderGuard as core::ops::drop::Drop>::drop` |
| +0.0036 | 0.66% | 0.32% | 58.9% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:497` | `__memmove_avx512_unaligned_erms` |
| +0.0035 | 0.50% | 0.10% | 60.4% | `extern/tenferro-rs/crates/tenferro-cpu/src/exec_session.rs:224` | `<tenferro_cpu::engine::CpuEngine as tenferro_tensor::backend::TensorAnalytic>::exp_read` |
| +0.0035 | 0.43% | 0.00% | 61.8% | `[k] 0xffffffff9b2001ba` | `[k] 0xffffffff9b2001ba` |
| +0.0033 | 0.50% | 0.14% | 63.2% | `rustc/library/core/src/sync/atomic.rs:4319` | `<f32 as tenferro_cpu_basic::buffer_pool::private::Sealed>::pool_acquire_uninit_tracked` |
| +0.0033 | 0.46% | 0.09% | 64.6% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:499` | `__memmove_avx512_unaligned_erms` |
| +0.0032 | 0.58% | 0.27% | 65.9% | `cargo/strided-basic-0.18.0/src/kernel.rs:836` | `strided_basic::map_view::map_into_uninit_with_kernel::<f32, tenferro_cpu::analytic::map_unary<f32, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>::{closure#0}, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>` |
| +0.0032 | 0.56% | 0.23% | 67.2% | `cargo/strided-basic-0.18.0/src/map_view.rs:0` | `strided_basic::map_view::map_into_uninit_with_kernel::<f32, tenferro_cpu::analytic::map_unary<f32, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>::{closure#0}, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>` |
| +0.0031 | 1.09% | 1.01% | 68.5% | `rustc/library/core/src/iter/adapters/zip.rs:300` | `strided_view::injectivity::validate_injective_layout_inputs` |
| +0.0030 | 0.50% | 0.18% | 69.8% | `cargo/strided-basic-0.18.0/src/map_view.rs:65` | `strided_basic::map_view::map_into_uninit_with_kernel::<f32, tenferro_cpu::analytic::map_unary<f32, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>::{closure#0}, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>` |
| +0.0029 | 0.49% | 0.19% | 71.0% | `cargo/strided-view-0.18.0/src/view.rs:914` | `<strided_view::view::StridedViewMut<core::mem::maybe_uninit::MaybeUninit<f32>>>::from_meta` |
| +0.0027 | 0.48% | 0.21% | 72.1% | `extern/tenferro-rs/crates/tenferro-cpu-basic/src/pooled_uninit_output.rs:106` | `<tenferro_cpu_basic::pooled_uninit_output::PooledUninitOutput<f32>>::new::<&[usize]>` |
| +0.0027 | 0.46% | 0.19% | 73.2% | `cargo/strided-basic-0.18.0/src/map_view.rs:1559` | `strided_basic::map_view::map_into_uninit_with_kernel::<f32, tenferro_cpu::analytic::map_unary<f32, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>::{closure#0}, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>` |
| +0.0027 | 0.45% | 0.18% | 74.3% | `extern/tenferro-rs/crates/tenferro-cpu-basic/src/pooled_uninit_output.rs:349` | `<tenferro_cpu_basic::pooled_uninit_output::PooledUninitOutput<f32>>::finish::<tenferro_tensor_core::rank::DynRank>` |
| +0.0026 | 0.40% | 0.11% | 75.4% | `extern/tenferro-rs/crates/tenferro-cpu-basic/src/buffer_pool.rs:320` | `<f32 as tenferro_cpu_basic::buffer_pool::private::Sealed>::pool_acquire_uninit_tracked` |
| +0.0026 | 0.32% | 0.00% | 76.5% | `../sysdeps/unix/sysv/linux/x86_64/syscall.S:39` | `syscall` |
| +0.0026 | 0.40% | 0.12% | 77.6% | `rustc/library/core/src/slice/iter.rs:1851` | `<tenferro_cpu_basic::pooled_uninit_output::PooledUninitOutput<f32>>::as_uninit_view_mut` |
| +0.0025 | 0.30% | 0.00% | 78.6% | `[k] 0xffffffff9c897b56` | `[k] 0xffffffff9c897b56` |
| +0.0025 | 0.70% | 0.57% | 79.6% | `cargo/tinyvec-1.13.3/src/arrayvec.rs:159` | `tenferro_cpu_basic::typed_view_from_view::<f32, tenferro_tensor_core::rank::DynRank>` |
| +0.0025 | 0.54% | 0.34% | 80.6% | `cargo/strided-basic-0.18.0/src/kernel.rs:834` | `strided_basic::map_view::map_into_uninit_with_kernel::<f32, tenferro_cpu::analytic::map_unary<f32, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>::{closure#0}, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>` |

File:line rows shown: 35; positive 0.3956 µs, negative -0.1482 µs.

Top negative file:line offsets:

| delta µs | share A | share B | file:line | dominant function |
|---:|---:|---:|---|---|
| -0.0096 | 0.49% | 2.35% | `cargo/strided-view-0.18.0/src/view.rs:132` | `<strided_view::view::StridedViewMut<core::mem::maybe_uninit::MaybeUninit<f32>>>::from_meta` |
| -0.0091 | 0.58% | 2.39% | `cargo/tinyvec-1.13.3/src/tinyvec.rs:1584` | `<tinyvec::tinyvec::TinyVec<[usize; 8]> as core::iter::traits::collect::FromIterator<usize>>::from_iter::<core::iter::adapters::copied::Copied<core::slice::iter::Iter<usize>>>` |
| -0.0081 | 0.34% | 1.88% | `extern/tenferro-rs/crates/tenferro-cpu/src/analytic.rs:347` | `tenferro_cpu::analytic::typed_unary_view_tensor_with_pool::<f32, tenferro_tensor_core::rank::DynRank, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>` |
| -0.0051 | 0.44% | 1.50% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:379` | `__memmove_avx512_unaligned_erms` |
| -0.0050 | 0.26% | 1.23% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:380` | `__memmove_avx512_unaligned_erms` |
| -0.0050 | 0.50% | 1.56% | `extern/tenferro-rs/crates/tenferro-cpu-basic/src/buffer_pool.rs:759` | `<tenferro_cpu_basic::buffer_pool::PoolState>::enforce_retention_limit` |

### untracked_t8 − untracked_t1: 1.297 − 1.074 = **0.223 µs**

**By named function** (positive contributors until cumulative ≥80% of the gap; dominant file:line shown):

| delta µs | share A | share B | cum / gap | function | dominant file:line |
|---:|---:|---:|---:|---|---|
| +0.0428 | 3.30% | 0.00% | 19.2% | `[k] 0xffffffff9b200080` | `[k] 0xffffffff9b200080` |
| +0.0353 | 11.61% | 10.73% | 35.1% | `__memmove_avx512_unaligned_erms` | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:489` |
| +0.0170 | 1.31% | 0.00% | 42.7% | `<threadteam::reserve::Team>::try_exec` | `src/reserve.rs:346` |
| +0.0159 | 2.76% | 1.86% | 49.9% | `<tenferro_cpu::engine::CpuEngine as tenferro_tensor::backend::TensorAnalytic>::exp_read` | `extern/tenferro-rs/crates/tenferro-cpu/src/exec_session.rs:225` |
| +0.0125 | 1.20% | 0.29% | 55.5% | `<tenferro_cpu::contraction::ExecutionResources>::exec` | `cargo/tcontract-exec-0.16.0/src/batch.rs:249` |
| +0.0123 | 0.95% | 0.00% | 61.0% | `syscall` | `../sysdeps/unix/sysv/linux/x86_64/syscall.S:37` |
| +0.0120 | 0.92% | 0.00% | 66.4% | `<threadteam::reserve::LeaderGuard as core::ops::drop::Drop>::drop` | `src/reserve.rs:42` |
| +0.0090 | 1.33% | 0.77% | 70.4% | `<strided_view::view::StridedViewMut<core::mem::maybe_uninit::MaybeUninit<f32>>>::from_meta` | `cargo/strided-view-0.18.0/src/view.rs:914` |
| +0.0084 | 3.45% | 3.38% | 74.2% | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` | `cargo/tinyvec-1.13.3/src/tinyvec.rs:154` |
| +0.0069 | 0.53% | 0.00% | 77.3% | `<threadteam::exec::Exec>::pays` | `rustc/library/core/src/time.rs:720` |
| +0.0050 | 0.38% | 0.00% | 79.5% | `[k] 0xffffffff9b2001c4` | `[k] 0xffffffff9b2001c4` |
| +0.0049 | 1.02% | 0.77% | 81.7% | `<tenferro_cpu_basic::pooled_uninit_output::PooledUninitOutput<f32>>::finish::<tenferro_tensor_core::rank::DynRank>` | `extern/tenferro-rs/crates/tenferro-cpu-basic/src/pooled_uninit_output.rs:349` |

Top negative function offsets:

| delta µs | share A | share B | function | dominant file:line |
|---:|---:|---:|---|---|
| -0.0078 | 1.51% | 2.55% | `tenferro_tensor::types::typed::construct::try_typed_tensor_from_vec_col_major::<f32, tenferro_tensor_core::rank::DynRank, tinyvec::tinyvec::TinyVec<[usize; 8]>>` | `rustc/library/core/src/result.rs:966` |
| -0.0070 | 4.52% | 6.10% | `_int_free` | `./malloc/malloc.c:4547` |
| -0.0069 | 1.39% | 2.32% | `<tenferro_runtime::checkpoint::RetainedValue>::from_owned_tensor` | `extern/tenferro-rs/crates/tenferro-runtime/src/checkpoint.rs:148` |
| -0.0056 | 1.50% | 2.33% | `malloc` | `./malloc/malloc.c:3354` |
| -0.0049 | 0.00% | 0.46% | `<tcontract_exec::exec::Exec>::serial_with_workspace` | `src/exec.rs:58` |
| -0.0046 | 0.08% | 0.53% | `core::ptr::drop_glue::<tenferro_tensor::types::TypedTensorView<num_complex::Complex<f64>>>` | `rustc/library/core/src/ptr/mod.rs:848` |
| -0.0035 | 0.40% | 0.82% | `tenferro_tensor_core::col_major_strides` | `extern/tenferro-rs/crates/tenferro-tensor-core/src/lib.rs:367` |
| -0.0034 | 2.46% | 3.29% | `tenferro_cpu::analytic::typed_unary_view_tensor_with_pool::<f32, tenferro_tensor_core::rank::DynRank, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>` | `rustc/library/core/src/result.rs:2177` |

**By file:line** (positive contributors until cumulative ≥80% of the gap):

| delta µs | share A | share B | cum / gap | file:line | dominant function |
|---:|---:|---:|---:|---|---|
| +0.0428 | 3.30% | 0.00% | 19.2% | `[k] 0xffffffff9b200080` | `[k] 0xffffffff9b200080` |
| +0.0090 | 0.74% | 0.06% | 23.3% | `rustc/library/core/src/mem/manually_drop.rs:181` | `<tenferro_cpu::engine::CpuEngine as tenferro_tensor::backend::TensorAnalytic>::exp_read` |
| +0.0063 | 1.33% | 1.02% | 26.1% | `extern/tenferro-rs/crates/tenferro-cpu/src/exec_session.rs:225` | `<tenferro_cpu::engine::CpuEngine as tenferro_tensor::backend::TensorAnalytic>::exp_read` |
| +0.0056 | 0.43% | 0.00% | 28.6% | `src/reserve.rs:42` | `<threadteam::reserve::LeaderGuard as core::ops::drop::Drop>::drop` |
| +0.0051 | 0.47% | 0.09% | 30.9% | `cargo/strided-basic-0.18.0/src/map_view.rs:0` | `strided_basic::map_view::map_into_uninit_with_kernel::<f32, tenferro_cpu::analytic::map_unary<f32, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>::{closure#0}, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>` |
| +0.0050 | 0.38% | 0.00% | 33.1% | `[k] 0xffffffff9b2001c4` | `[k] 0xffffffff9b2001c4` |
| +0.0049 | 0.38% | 0.00% | 35.3% | `src/reserve.rs:346` | `<threadteam::reserve::Team>::try_exec` |
| +0.0048 | 0.73% | 0.43% | 37.4% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:489` | `__memmove_avx512_unaligned_erms` |
| +0.0047 | 0.69% | 0.40% | 39.5% | `rustc/library/alloc/src/boxed.rs:305` | `<tenferro_ad::eager::EagerTensor>::new_untracked_value_record` |
| +0.0046 | 0.55% | 0.24% | 41.6% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:496` | `__memmove_avx512_unaligned_erms` |
| +0.0044 | 0.34% | 0.00% | 43.6% | `[k] 0xffffffff9b2001ba` | `[k] 0xffffffff9b2001ba` |
| +0.0043 | 0.34% | 0.00% | 45.5% | `../sysdeps/unix/sysv/linux/x86_64/syscall.S:37` | `syscall` |
| +0.0043 | 1.49% | 1.40% | 47.5% | `rustc/library/core/src/ptr/non_null.rs:1663` | `tenferro_tensor::capability::capability_entry` |
| +0.0043 | 0.33% | 0.00% | 49.4% | `[k] 0xffffffff9c897b56` | `[k] 0xffffffff9c897b56` |
| +0.0040 | 0.46% | 0.19% | 51.2% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:255` | `__memmove_avx512_unaligned_erms` |
| +0.0038 | 0.61% | 0.39% | 52.9% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:497` | `__memmove_avx512_unaligned_erms` |
| +0.0038 | 0.66% | 0.45% | 54.5% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:498` | `__memmove_avx512_unaligned_erms` |
| +0.0035 | 0.27% | 0.00% | 56.1% | `cargo/tcontract-exec-0.16.0/src/batch.rs:249` | `<tenferro_cpu::contraction::ExecutionResources>::exec` |
| +0.0032 | 0.40% | 0.18% | 57.6% | `rustc/library/core/src/sync/atomic.rs:4408` | `<threadteam::reserve::LeaderGuard as core::ops::drop::Drop>::drop` |
| +0.0031 | 0.42% | 0.22% | 59.0% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:499` | `__memmove_avx512_unaligned_erms` |
| +0.0029 | 0.33% | 0.13% | 60.2% | `cargo/strided-basic-0.18.0/src/kernel.rs:834` | `strided_basic::map_view::map_into_uninit_with_kernel::<f32, tenferro_cpu::analytic::map_unary<f32, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>::{closure#0}, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>` |
| +0.0028 | 1.77% | 1.87% | 61.5% | `rustc/library/core/src/result.rs:0` | `<tenferro_tensor::types::TypedTensor<num_complex::Complex<f64>>>::physical_layout` |
| +0.0028 | 0.43% | 0.26% | 62.7% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:488` | `__memmove_avx512_unaligned_erms` |
| +0.0027 | 0.34% | 0.16% | 64.0% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:501` | `__memmove_avx512_unaligned_erms` |
| +0.0026 | 0.20% | 0.00% | 65.1% | `../sysdeps/unix/sysv/linux/x86_64/syscall.S:38` | `syscall` |
| +0.0026 | 0.47% | 0.32% | 66.3% | `rustc/library/core/src/ptr/mod.rs:1758` | `tenferro_ad::eager::ops::single_session_output` |
| +0.0025 | 0.34% | 0.17% | 67.4% | `rustc/library/core/src/sync/atomic.rs:4474` | `<f32 as tenferro_cpu_basic::buffer_pool::private::Sealed>::pool_finish_recycled` |
| +0.0025 | 0.45% | 0.31% | 68.6% | `rustc/library/alloc/src/sync.rs:3030` | `<alloc::sync::Arc<tenferro_ad::eager::EagerTensorRecord>>::drop_slow` |
| +0.0024 | 0.19% | 0.00% | 69.7% | `../sysdeps/unix/sysv/linux/x86_64/syscall.S:40` | `syscall` |
| +0.0024 | 0.19% | 0.00% | 70.7% | `../sysdeps/unix/sysv/linux/x86_64/syscall.S:39` | `syscall` |
| +0.0024 | 0.24% | 0.06% | 71.8% | `cargo/strided-view-0.18.0/src/view.rs:44` | `strided_view::view::from_meta::<f32, strided_traits::element_op::Identity>` |
| +0.0024 | 0.27% | 0.10% | 72.9% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:486` | `__memmove_avx512_unaligned_erms` |
| +0.0024 | 0.40% | 0.26% | 74.0% | `cargo/strided-view-0.18.0/src/view.rs:132` | `strided_view::view::from_meta::<f32, strided_traits::element_op::Identity>` |
| +0.0023 | 1.10% | 1.11% | 75.1% | `extern/tenferro-rs/crates/tenferro-ad/src/eager_exec.rs:371` | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_in_session` |
| +0.0022 | 0.27% | 0.13% | 76.0% | `extern/tenferro-rs/crates/tenferro-tensor/src/types/typed/construct.rs:46` | `tenferro_tensor::types::typed::construct::try_typed_tensor_from_vec_col_major::<f32, tenferro_tensor_core::rank::DynRank, tinyvec::tinyvec::TinyVec<[usize; 8]>>` |
| +0.0022 | 0.33% | 0.20% | 77.0% | `cargo/strided-basic-0.18.0/src/map_view.rs:1559` | `strided_basic::map_view::map_into_uninit_with_kernel::<f32, tenferro_cpu::analytic::map_unary<f32, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>::{closure#0}, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>` |
| +0.0021 | 0.41% | 0.30% | 78.0% | `rustc/library/alloc/src/raw_vec/mod.rs:0` | `<alloc::vec::Vec<tenferro_tensor::types::TensorRead> as alloc::vec::spec_from_iter_nested::SpecFromIterNested<tenferro_tensor::types::TensorRead, core::iter::adapters::map::Map<core::slice::iter::Iter<&tenferro_ad::eager::EagerTensor>, <tenferro_ad::eager::EagerTensor>::nary_op_in_session::{closure#2}::{closure#0}>>>::from_iter` |
| +0.0021 | 0.16% | 0.00% | 78.9% | `[k] 0xffffffff9b48e40d` | `[k] 0xffffffff9b48e40d` |
| +0.0021 | 0.16% | 0.00% | 79.8% | `extern/tenferro-rs/crates/tenferro-cpu/src/contraction.rs:383` | `<tenferro_cpu::contraction::ExecutionResources>::exec` |
| +0.0020 | 0.45% | 0.36% | 80.8% | `cargo/strided-view-0.18.0/src/view.rs:914` | `<strided_view::view::StridedViewMut<core::mem::maybe_uninit::MaybeUninit<f32>>>::from_meta` |

File:line rows shown: 40; positive 0.4113 µs, negative -0.1670 µs.

Top negative file:line offsets:

| delta µs | share A | share B | file:line | dominant function |
|---:|---:|---:|---|---|
| -0.0095 | 2.22% | 3.57% | `rustc/library/core/src/ptr/mod.rs:848` | `core::ptr::drop_glue::<tenferro_tensor::types::Tensor>` |
| -0.0046 | 0.89% | 1.50% | `rustc/library/core/src/result.rs:966` | `tenferro_tensor::types::typed::construct::try_typed_tensor_from_vec_col_major::<f32, tenferro_tensor_core::rank::DynRank, tinyvec::tinyvec::TinyVec<[usize; 8]>>` |
| -0.0043 | 0.12% | 0.54% | `extern/tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:423` | `tenferro_ad::eager::ops::single_session_output` |
| -0.0039 | 0.84% | 1.37% | `./malloc/malloc.c:4547` | `_int_free` |
| -0.0036 | 0.07% | 0.42% | `extern/tenferro-rs/crates/tenferro-runtime/src/checkpoint.rs:160` | `<tenferro_runtime::checkpoint::RetainedValue>::from_owned_tensor` |
| -0.0032 | 0.09% | 0.41% | `extern/tenferro-rs/crates/tenferro-ad/src/eager.rs:5278` | `<tenferro_ad::eager::EagerTensor>::new_untracked_value_record` |

### tracked_fwd_t1 − untracked_t1: 1.497 − 1.074 = **0.422 µs**

**By named function** (positive contributors until cumulative ≥80% of the gap; dominant file:line shown):

| delta µs | share A | share B | cum / gap | function | dominant file:line |
|---:|---:|---:|---:|---|---|
| +0.1749 | 11.68% | 0.00% | 41.4% | `malloc_consolidate` | `./malloc/malloc.c:4855` |
| +0.1077 | 7.23% | 0.06% | 66.9% | `_int_malloc` | `./malloc/malloc.c:4221` |
| +0.0865 | 6.66% | 1.23% | 87.4% | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle` | `rustc/library/alloc/src/collections/btree/map.rs:1516` |

Top negative function offsets:

| delta µs | share A | share B | function | dominant file:line |
|---:|---:|---:|---|---|
| -0.0462 | 4.61% | 10.73% | `__memmove_avx512_unaligned_erms` | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:380` |
| -0.0221 | 0.76% | 3.12% | `<tenferro_tensor::types::TypedTensor<num_complex::Complex<f64>>>::physical_layout` | `cargo/tinyvec-1.13.3/src/tinyvec.rs:132` |
| -0.0219 | 0.91% | 3.30% | `strided_basic::map_view::map_into_uninit_with_kernel::<f32, tenferro_cpu::analytic::map_unary<f32, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>::{closure#0}, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>` | `cargo/strided-basic-0.18.0/src/kernel.rs:836` |
| -0.0215 | 0.90% | 3.25% | `strided_view::injectivity::interleaved_block` | `rustc/library/core/src/num/uint_macros.rs:3242` |
| -0.0187 | 0.58% | 2.55% | `tenferro_tensor::types::typed::construct::try_typed_tensor_from_vec_col_major::<f32, tenferro_tensor_core::rank::DynRank, tinyvec::tinyvec::TinyVec<[usize; 8]>>` | `rustc/library/core/src/result.rs:966` |
| -0.0175 | 0.49% | 2.32% | `<tenferro_runtime::checkpoint::RetainedValue>::from_owned_tensor` | `extern/tenferro-rs/crates/tenferro-runtime/src/checkpoint.rs:148` |
| -0.0164 | 1.33% | 3.38% | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` | `extern/tenferro-rs/crates/tenferro-tensor-core/src/layout.rs:255` |
| -0.0161 | 0.27% | 1.87% | `<tenferro_runtime::checkpoint::RetainedValue>::tensor_read` | `rustc/library/core/src/result.rs:1490` |

**By file:line** (positive contributors until cumulative ≥80% of the gap):

| delta µs | share A | share B | cum / gap | file:line | dominant function |
|---:|---:|---:|---:|---|---|
| +0.0367 | 2.49% | 0.06% | 8.7% | `extern/tenferro-rs/crates/tenferro-tensor-core/src/lib.rs:357` | `tenferro_tensor_core::col_major_strides` |
| +0.0225 | 1.59% | 0.11% | 14.0% | `rustc/library/alloc/src/sync.rs:2986` | `core::ptr::drop_glue::<tenferro_ad::eager::residuals::ResidualNode>` |
| +0.0208 | 1.39% | 0.00% | 19.0% | `./malloc/malloc.c:4855` | `malloc_consolidate` |
| +0.0197 | 1.43% | 0.16% | 23.6% | `rustc/library/alloc/src/collections/btree/map.rs:1516` | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle` |
| +0.0170 | 1.26% | 0.18% | 27.7% | `rustc/library/core/src/ptr/mod.rs:1966` | `<tenferro_ad::eager::EagerRuntime>::register_tracked_value` |
| +0.0157 | 1.15% | 0.14% | 31.4% | `rustc/library/alloc/src/collections/btree/map.rs:0` | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle` |
| +0.0153 | 1.02% | 0.00% | 35.0% | `./malloc/malloc.c:4850` | `malloc_consolidate` |
| +0.0144 | 0.96% | 0.00% | 38.4% | `./malloc/malloc.c:4876` | `malloc_consolidate` |
| +0.0143 | 0.96% | 0.00% | 41.8% | `./malloc/malloc.c:1610` | `unlink_chunk.isra.0` |
| +0.0137 | 0.91% | 0.00% | 45.0% | `./malloc/malloc.c:4868` | `malloc_consolidate` |
| +0.0134 | 0.90% | 0.00% | 48.2% | `./malloc/malloc.c:1608` | `unlink_chunk.isra.0` |
| +0.0129 | 0.99% | 0.18% | 51.3% | `rustc/library/alloc/src/sync.rs:2240` | `<alloc::sync::Arc<tenferro_ad::eager::residuals::ResidualNode>>::drop_slow` |
| +0.0120 | 0.80% | 0.00% | 54.1% | `./malloc/malloc.c:4889` | `malloc_consolidate` |
| +0.0115 | 3.33% | 3.57% | 56.8% | `rustc/library/core/src/ptr/mod.rs:848` | `core::ptr::drop_glue::<tenferro_tensor::types::Tensor>` |
| +0.0110 | 0.74% | 0.00% | 59.4% | `extern/tenferro-rs/crates/tenferro-ad/src/eager.rs:5200` | `<tenferro_ad::eager::EagerTensor>::from_parts` |
| +0.0110 | 0.74% | 0.00% | 62.0% | `./malloc/malloc.c:1613` | `unlink_chunk.isra.0` |
| +0.0103 | 0.69% | 0.00% | 64.5% | `./malloc/malloc.c:1645` | `unlink_chunk.isra.0` |
| +0.0101 | 0.68% | 0.00% | 66.9% | `./malloc/malloc.c:4221` | `_int_malloc` |
| +0.0101 | 0.90% | 0.31% | 69.3% | `rustc/library/alloc/src/sync.rs:3030` | `core::ptr::drop_glue::<tenferro_ad::eager::residuals::ResidualNode>` |
| +0.0098 | 0.65% | 0.00% | 71.6% | `./malloc/malloc.c:4881` | `malloc_consolidate` |
| +0.0092 | 0.62% | 0.00% | 73.8% | `extern/tenferro-rs/crates/tenferro-ad/src/eager.rs:5145` | `<tenferro_ad::eager::EagerTensor>::new_result_with_semantic` |
| +0.0090 | 0.60% | 0.00% | 75.9% | `./malloc/malloc.c:4600` | `_int_free` |
| +0.0087 | 0.58% | 0.00% | 78.0% | `./malloc/malloc.c:4860` | `malloc_consolidate` |
| +0.0081 | 0.54% | 0.00% | 79.9% | `./malloc/malloc.c:4892` | `malloc_consolidate` |
| +0.0077 | 1.46% | 1.31% | 81.7% | `rustc/library/alloc/src/alloc.rs:205` | `core::ptr::drop_glue::<(computegraph::types::ValueKey<tenferro_ops::std_tensor_op::StdTensorOp>, tenferro_ad::eager::ValueRegistryEntry)>` |

File:line rows shown: 25; positive 0.8942 µs, negative -0.5265 µs.

Top negative file:line offsets:

| delta µs | share A | share B | file:line | dominant function |
|---:|---:|---:|---|---|
| -0.0157 | 0.21% | 1.75% | `rustc/library/core/src/result.rs:1490` | `<tenferro_runtime::checkpoint::RetainedValue>::tensor_read` |
| -0.0104 | 0.29% | 1.37% | `./malloc/malloc.c:4547` | `_int_free` |
| -0.0104 | 0.38% | 1.50% | `rustc/library/core/src/result.rs:966` | `tenferro_tensor::types::typed::construct::try_typed_tensor_from_vec_col_major::<f32, tenferro_tensor_core::rank::DynRank, tinyvec::tinyvec::TinyVec<[usize; 8]>>` |
| -0.0101 | 0.10% | 1.08% | `cargo/tinyvec-1.13.3/src/tinyvec.rs:132` | `<tenferro_tensor::types::TypedTensor<num_complex::Complex<f64>>>::physical_layout` |
| -0.0084 | 0.23% | 1.11% | `extern/tenferro-rs/crates/tenferro-ad/src/eager_exec.rs:371` | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_in_session` |
| -0.0083 | 0.45% | 1.40% | `rustc/library/core/src/ptr/non_null.rs:1663` | `tenferro_tensor::capability::capability_entry` |

### tracked_fwd_t8 − untracked_t8: 1.823 − 1.297 = **0.526 µs**

**By named function** (positive contributors until cumulative ≥80% of the gap; dominant file:line shown):

| delta µs | share A | share B | cum / gap | function | dominant file:line |
|---:|---:|---:|---:|---|---|
| +0.1987 | 10.90% | 0.00% | 37.8% | `malloc_consolidate` | `./malloc/malloc.c:4855` |
| +0.1461 | 8.04% | 0.04% | 65.6% | `_int_malloc` | `./malloc/malloc.c:4221` |
| +0.0934 | 5.72% | 0.84% | 83.4% | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle` | `rustc/library/alloc/src/collections/btree/map.rs:1516` |

Top negative function offsets:

| delta µs | share A | share B | function | dominant file:line |
|---:|---:|---:|---|---|
| -0.0687 | 4.49% | 11.61% | `__memmove_avx512_unaligned_erms` | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:489` |
| -0.0255 | 1.05% | 3.45% | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` | `cargo/tinyvec-1.13.3/src/tinyvec.rs:154` |
| -0.0249 | 0.73% | 2.95% | `strided_basic::map_view::map_into_uninit_with_kernel::<f32, tenferro_cpu::analytic::map_unary<f32, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>::{closure#0}, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>` | `cargo/strided-basic-0.18.0/src/map_view.rs:0` |
| -0.0212 | 0.70% | 2.62% | `strided_view::injectivity::interleaved_block` | `rustc/library/core/src/num/uint_macros.rs:3242` |
| -0.0197 | 0.00% | 1.52% | `<tenferro_ad::eager::EagerTensor>::new_untracked_value_record` | `rustc/library/alloc/src/sync.rs:447` |
| -0.0196 | 0.82% | 2.67% | `<tenferro_tensor::types::TypedTensor<num_complex::Complex<f64>>>::physical_layout` | `cargo/tinyvec-1.13.3/src/tinyvec.rs:132` |
| -0.0182 | 0.30% | 1.82% | `<tenferro_runtime::checkpoint::RetainedValue>::tensor_read` | `rustc/library/core/src/result.rs:1490` |
| -0.0181 | 0.97% | 2.76% | `<tenferro_cpu::engine::CpuEngine as tenferro_tensor::backend::TensorAnalytic>::exp_read` | `extern/tenferro-rs/crates/tenferro-cpu/src/exec_session.rs:225` |

**By file:line** (positive contributors until cumulative ≥80% of the gap):

| delta µs | share A | share B | cum / gap | file:line | dominant function |
|---:|---:|---:|---:|---|---|
| +0.0307 | 3.26% | 2.22% | 5.8% | `rustc/library/core/src/ptr/mod.rs:848` | `core::ptr::drop_glue::<tenferro_ad::eager::residuals::ResidualNode>` |
| +0.0289 | 1.67% | 0.13% | 11.3% | `rustc/library/alloc/src/collections/btree/map.rs:1516` | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle` |
| +0.0248 | 1.44% | 0.12% | 16.0% | `rustc/library/alloc/src/sync.rs:2986` | `core::ptr::drop_glue::<tenferro_ad::eager::residuals::ResidualNode>` |
| +0.0239 | 3.66% | 3.30% | 20.6% | `[k] 0xffffffff9b200080` | `[k] 0xffffffff9b200080` |
| +0.0230 | 1.26% | 0.00% | 25.0% | `./malloc/malloc.c:4855` | `malloc_consolidate` |
| +0.0224 | 1.72% | 0.69% | 29.2% | `rustc/library/alloc/src/boxed.rs:305` | `<tenferro_ad::eager::EagerTensor>::new_result_with_semantic` |
| +0.0224 | 1.30% | 0.10% | 33.5% | `rustc/library/alloc/src/collections/btree/map.rs:0` | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle` |
| +0.0214 | 1.28% | 0.14% | 37.6% | `rustc/library/core/src/ptr/mod.rs:1966` | `<tenferro_ad::eager::EagerRuntime>::register_tracked_value` |
| +0.0179 | 0.98% | 0.00% | 41.0% | `./malloc/malloc.c:1608` | `unlink_chunk.isra.0` |
| +0.0169 | 0.93% | 0.00% | 44.2% | `./malloc/malloc.c:4850` | `malloc_consolidate` |
| +0.0169 | 0.93% | 0.00% | 47.4% | `./malloc/malloc.c:4876` | `malloc_consolidate` |
| +0.0165 | 0.90% | 0.00% | 50.6% | `./malloc/malloc.c:4868` | `malloc_consolidate` |
| +0.0162 | 0.89% | 0.00% | 53.6% | `./malloc/malloc.c:1610` | `unlink_chunk.isra.0` |
| +0.0141 | 0.86% | 0.12% | 56.3% | `rustc/library/alloc/src/sync.rs:2240` | `<alloc::sync::Arc<tenferro_ad::eager::residuals::ResidualNode>>::drop_slow` |
| +0.0140 | 0.77% | 0.00% | 59.0% | `./malloc/malloc.c:4889` | `malloc_consolidate` |
| +0.0134 | 0.74% | 0.00% | 61.6% | `extern/tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:399` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0118 | 0.65% | 0.00% | 63.8% | `./malloc/malloc.c:4221` | `_int_malloc` |
| +0.0116 | 0.64% | 0.00% | 66.0% | `./malloc/malloc.c:1613` | `unlink_chunk.isra.0` |
| +0.0106 | 0.58% | 0.00% | 68.0% | `./malloc/malloc.c:1645` | `unlink_chunk.isra.0` |
| +0.0105 | 0.76% | 0.26% | 70.0% | `./malloc/malloc.c:3359` | `cfree@GLIBC_2.2.5` |
| +0.0102 | 0.56% | 0.00% | 72.0% | `./malloc/malloc.c:4621` | `_int_free` |
| +0.0099 | 0.54% | 0.00% | 73.8% | `./malloc/malloc.c:4849` | `malloc_consolidate` |
| +0.0098 | 0.54% | 0.00% | 75.7% | `./malloc/malloc.c:4881` | `malloc_consolidate` |
| +0.0097 | 0.85% | 0.45% | 77.5% | `rustc/library/alloc/src/sync.rs:3030` | `core::ptr::drop_glue::<tenferro_ad::eager::residuals::ResidualNode>` |
| +0.0092 | 0.51% | 0.00% | 79.3% | `./malloc/malloc.c:4860` | `malloc_consolidate` |
| +0.0092 | 0.51% | 0.00% | 81.1% | `./malloc/malloc.c:3334` | `malloc` |

File:line rows shown: 26; positive 1.0669 µs, negative -0.6428 µs.

Top negative file:line offsets:

| delta µs | share A | share B | file:line | dominant function |
|---:|---:|---:|---|---|
| -0.0154 | 0.28% | 1.58% | `rustc/library/core/src/result.rs:1490` | `<tenferro_runtime::checkpoint::RetainedValue>::tensor_read` |
| -0.0106 | 0.48% | 1.49% | `rustc/library/core/src/ptr/non_null.rs:1663` | `tenferro_tensor::capability::capability_entry` |
| -0.0100 | 0.23% | 1.10% | `extern/tenferro-rs/crates/tenferro-ad/src/eager_exec.rs:371` | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_in_session` |
| -0.0096 | 0.42% | 1.33% | `extern/tenferro-rs/crates/tenferro-cpu/src/exec_session.rs:225` | `<tenferro_cpu::engine::CpuEngine as tenferro_tensor::backend::TensorAnalytic>::exp_read` |
| -0.0094 | 0.11% | 0.89% | `cargo/tinyvec-1.13.3/src/tinyvec.rs:565` | `<tinyvec::tinyvec::TinyVec<[isize; 8]>>::reserve` |
| -0.0089 | 0.44% | 1.31% | `rustc/library/core/src/result.rs:2177` | `<tenferro_tensor::types::TypedTensor<f32>>::from_vec_col_major_with_recycler::<tinyvec::tinyvec::TinyVec<[usize; 8]>>` |

### tracked_bwd_t1 − untracked_t1: 4.128 − 1.074 = **3.053 µs**

**By named function** (positive contributors until cumulative ≥80% of the gap; dominant file:line shown):

| delta µs | share A | share B | cum / gap | function | dominant file:line |
|---:|---:|---:|---:|---|---|
| +0.2884 | 6.99% | 0.00% | 9.4% | `malloc_consolidate` | `./malloc/malloc.c:4855` |
| +0.2655 | 6.45% | 0.06% | 18.1% | `_int_malloc` | `./malloc/malloc.c:4221` |
| +0.2417 | 8.65% | 10.73% | 26.1% | `__memmove_avx512_unaligned_erms` | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:380` |
| +0.1684 | 4.08% | 0.00% | 31.6% | `unlink_chunk.isra.0` | `./malloc/malloc.c:1610` |
| +0.1246 | 3.34% | 1.23% | 35.7% | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle` | `rustc/library/alloc/src/collections/btree/map.rs:1516` |
| +0.1084 | 4.21% | 6.10% | 39.2% | `_int_free` | `./malloc/malloc.c:4547` |
| +0.0849 | 2.06% | 0.00% | 42.0% | `tenferro_ad::eager::variants::backward_by_variants` | `rustc/library/alloc/src/sync.rs:0` |
| +0.0776 | 1.88% | 0.00% | 44.5% | `core::ptr::drop_glue::<tenferro_ad::eager::residuals::ResidualNode>` | `rustc/library/core/src/ptr/mod.rs:848` |
| +0.0637 | 1.76% | 0.82% | 46.6% | `tenferro_tensor_core::col_major_strides` | `extern/tenferro-rs/crates/tenferro-tensor-core/src/lib.rs:357` |
| +0.0552 | 1.34% | 0.00% | 48.4% | `<alloc::raw_vec::RawVecInner>::try_allocate_in` | `rustc/library/core/src/num/uint_macros.rs:0` |
| +0.0472 | 1.14% | 0.00% | 50.0% | `tenferro_runtime::runtime::machinery::execution::collect_outputs` | `extern/tenferro-rs/crates/tenferro-runtime/src/runtime/machinery/execution.rs:1210` |
| +0.0443 | 1.68% | 2.34% | 51.4% | `cfree@GLIBC_2.2.5` | `./malloc/malloc.c:3398` |
| +0.0413 | 1.00% | 0.00% | 52.8% | `<tenferro_runtime::runtime::contract::signature::InputSignature>::matches_reads` | `rustc/library/core/src/iter/adapters/zip.rs:300` |
| +0.0397 | 0.96% | 0.00% | 54.1% | `_int_free_merge_chunk` | `./malloc/malloc.c:4665` |
| +0.0395 | 0.96% | 0.00% | 55.4% | `tenferro_ad::eager::record_eager_outputs_inner` | `rustc/library/alloc/src/sync.rs:447` |
| +0.0383 | 0.93% | 0.00% | 56.6% | `<tenferro_tensor::types::TypedTensor<f32>>::backend_family` | `rustc/library/core/src/result.rs:1618` |
| +0.0378 | 1.80% | 3.38% | 57.9% | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` | `extern/tenferro-rs/crates/tenferro-tensor-core/src/layout.rs:255` |
| +0.0375 | 1.51% | 2.33% | 59.1% | `malloc` | `./malloc/malloc.c:3354` |
| +0.0354 | 0.86% | 0.00% | 60.2% | `<std::hash::random::RandomState as core::hash::BuildHasher>::hash_one::<&usize>` | `rustc/library/core/src/intrinsics/mod.rs:2142` |
| +0.0350 | 0.85% | 0.00% | 61.4% | `<tenferro_ad::eager::EagerTensor>::from_parts` | `extern/tenferro-rs/crates/tenferro-ad/src/eager.rs:5200` |
| +0.0348 | 0.84% | 0.00% | 62.5% | `core::ptr::drop_glue::<alloc::boxed::Box<[tenferro_ad::eager::semantic::SemanticValue]>>` | `rustc/library/alloc/src/sync.rs:2986` |
| +0.0346 | 0.84% | 0.00% | 63.7% | `<core::hash::sip::Hasher<core::hash::sip::Sip13Rounds> as core::hash::Hasher>::write` | `rustc/library/core/src/hash/sip.rs:0` |
| +0.0334 | 0.81% | 0.00% | 64.8% | `<alloc::sync::Arc<tenferro_ad::eager::residuals::ResidualNode>>::drop_slow` | `rustc/library/alloc/src/sync.rs:2240` |
| +0.0322 | 0.78% | 0.00% | 65.8% | `<tenferro_ad::eager::EagerTensor>::new_result_with_semantic` | `extern/tenferro-rs/crates/tenferro-ad/src/eager.rs:5145` |
| +0.0316 | 0.76% | 0.00% | 66.9% | `tenferro_cpu::light_kernel::exec_binary_zip::<f32, tenferro_cpu::light_kernel::MulF32>` | `extern/tenferro-rs/crates/tenferro-cpu/src/light_kernel.rs:1297` |
| +0.0305 | 0.74% | 0.00% | 67.9% | `tenferro_runtime::runtime::machinery::execution::execute_light_instruction` | `rustc/library/core/src/result.rs:2177` |
| +0.0263 | 0.64% | 0.00% | 68.7% | `tenferro_ad::eager::residuals::finish_residuals` | `extern/tenferro-rs/crates/tenferro-internal-ops/src/primitive_rules/mod.rs:0` |
| +0.0261 | 0.63% | 0.00% | 69.6% | `<alloc::vec::into_iter::IntoIter<core::option::Option<tenferro_tensor::types::TensorRead>> as core::iter::traits::iterator::Iterator>::try_fold::<alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>, <core::iter::adapters::enumerate::Enumerate<_> as core::iter::traits::iterator::Iterator>::try_fold::enumerate<core::option::Option<tenferro_tensor::types::TensorRead>, alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>, core::ops::control_flow::ControlFlow<core::result::Result<alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>, !>, alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>>, core::iter::adapters::map::map_try_fold<(usize, core::option::Option<tenferro_tensor::types::TensorRead>), core::result::Result<tenferro_tensor::types::TensorRead, tenferro_runtime::error::Error>, alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>, core::ops::control_flow::ControlFlow<core::result::Result<alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>, !>, alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>>, tenferro_ad::eager::variants::backward_by_variants::{closure#12}, <core::iter::adapters::GenericShunt<core::iter::adapters::map::Map<core::iter::adapters::enumerate::Enumerate<alloc::vec::into_iter::IntoIter<core::option::Option<tenferro_tensor::types::TensorRead>>>, tenferro_ad::eager::variants::backward_by_variants::{closure#12}>, core::result::Result<!, tenferro_runtime::error::Error>> as core::iter::traits::iterator::Iterator>::try_fold<alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>, alloc::vec::in_place_collect::write_in_place_with_drop<tenferro_tensor::types::TensorRead>::{closure#0}, core::result::Result<alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>, !>>::{closure#0}>::{closure#0}>::{closure#0}, core::ops::control_flow::ControlFlow<core::result::Result<alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>, !>, alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>>>` | `rustc/library/core/src/ptr/mod.rs:1966` |
| +0.0251 | 0.61% | 0.00% | 70.4% | `<std::hash::random::RandomState as core::hash::BuildHasher>::hash_one::<&(usize, u8)>` | `rustc/library/core/src/intrinsics/mod.rs:2142` |
| +0.0223 | 1.35% | 3.12% | 71.1% | `<tenferro_tensor::types::TypedTensor<num_complex::Complex<f64>>>::physical_layout` | `cargo/tinyvec-1.13.3/src/tinyvec.rs:132` |
| +0.0208 | 0.50% | 0.00% | 71.8% | `<tenferro_ad::eager::EagerRuntime>::register_tracked_value` | `rustc/library/core/src/ptr/mod.rs:1966` |
| +0.0196 | 0.47% | 0.00% | 72.4% | `<hashbrown::map::HashMap<computegraph::types::ValueKey<tenferro_ops::std_tensor_op::StdTensorOp>, tenferro_ad::eager::ValueRegistryEntry, core::hash::BuildHasherDefault<tenferro_ad::eager::FingerprintHasher>>>::retain::<tenferro_ad::eager::prune_dead_entries::{closure#1}>` | `rustc/library/core/src/option.rs:744` |
| +0.0184 | 0.54% | 0.36% | 73.0% | `<tenferro_tensor::memory::Placement as core::clone::Clone>::clone` | `extern/tenferro-rs/crates/tenferro-tensor/src/memory.rs:146` |
| +0.0179 | 0.43% | 0.00% | 73.6% | `_int_free_maybe_consolidate` | `./malloc/malloc.c:4770` |
| +0.0173 | 0.42% | 0.00% | 74.2% | `tenferro_cpu::runtime_adapter::runtime_engine_registration_with_id::{closure#2}` | `extern/tenferro-rs/crates/tenferro-cpu/src/runtime_adapter.rs:166` |
| +0.0173 | 0.42% | 0.00% | 74.8% | `alloc::vec::in_place_collect::from_iter_in_place::<core::iter::adapters::GenericShunt<core::iter::adapters::map::Map<alloc::vec::into_iter::IntoIter<tenferro_runtime::runtime::machinery::engine::Output>, tenferro_ad::eager_exec::run_prepared_proved_on::{closure#0}>, core::result::Result<!, tenferro_runtime::error::Error>>, tenferro_tensor::types::Tensor>` | `rustc/library/alloc/src/vec/in_place_collect.rs:249` |
| +0.0163 | 0.39% | 0.00% | 75.3% | `<tenferro_ad::eager::variants::VariantKey as core::hash::Hash>::hash::<hashbrown::hasher::DefaultHasher>` | `cargo/foldhash-0.2.0/src/fast.rs:44` |
| +0.0161 | 0.39% | 0.00% | 75.8% | `<tenferro_tensor::types::TensorRead>::backend_family` | `extern/tenferro-rs/crates/tenferro-tensor/src/types/erased/read_write.rs:508` |
| +0.0157 | 0.40% | 0.09% | 76.3% | `core::ptr::drop_glue::<tenferro_ops::std_tensor_op::StdTensorOp>` | `rustc/library/core/src/ptr/mod.rs:848` |
| +0.0151 | 0.37% | 0.00% | 76.8% | `<alloc::sync::Arc<tenferro_ad::eager::semantic::SemanticNode>>::drop_slow` | `rustc/library/core/src/ptr/mod.rs:848` |
| +0.0150 | 0.53% | 0.65% | 77.3% | `<tenferro_tensor::types::TypedTensor<f32>>::as_view` | `extern/tenferro-rs/crates/tenferro-tensor/src/types/typed/construct.rs:891` |
| +0.0141 | 0.44% | 0.37% | 77.8% | `<tenferro_tensor::types::HostData<f32> as core::ops::drop::Drop>::drop` | `rustc/library/core/src/mem/mod.rs:978` |
| +0.0141 | 0.34% | 0.00% | 78.2% | `<std::hash::random::RandomState as core::hash::BuildHasher>::hash_one::<&*const tenferro_ad::eager::residuals::ResidualNode>` | `rustc/library/core/src/intrinsics/mod.rs:2142` |
| +0.0138 | 0.34% | 0.00% | 78.7% | `<hashbrown::map::HashMap<computegraph::types::ValueKey<tenferro_ops::std_tensor_op::StdTensorOp>, tenferro_ad::eager::ValueRegistryEntry, core::hash::BuildHasherDefault<tenferro_ad::eager::FingerprintHasher>>>::rustc_entry` | `rustc/library/core/src/../../stdarch/crates/core_arch/src/x86/sse2.rs:1570` |
| +0.0136 | 0.33% | 0.00% | 79.1% | `<tinyvec::tinyvec::TinyVec<[isize; 8]> as core::iter::traits::collect::FromIterator<isize>>::from_iter::<core::iter::adapters::copied::Copied<core::slice::iter::Iter<isize>>>` | `cargo/tinyvec-1.13.3/src/tinyvec.rs:1584` |
| +0.0136 | 0.33% | 0.00% | 79.6% | `core::iter::adapters::try_process::<core::iter::adapters::map::Map<alloc::vec::into_iter::IntoIter<tenferro_runtime::runtime::machinery::engine::Output>, tenferro_ad::eager_exec::run_prepared_proved_on::{closure#0}>, tenferro_tensor::types::Tensor, core::result::Result<!, tenferro_runtime::error::Error>, <core::result::Result<alloc::vec::Vec<tenferro_tensor::types::Tensor>, tenferro_runtime::error::Error> as core::iter::traits::collect::FromIterator<core::result::Result<tenferro_tensor::types::Tensor, tenferro_runtime::error::Error>>>::from_iter<core::iter::adapters::map::Map<alloc::vec::into_iter::IntoIter<tenferro_runtime::runtime::machinery::engine::Output>, tenferro_ad::eager_exec::run_prepared_proved_on::{closure#0}>>::{closure#0}, alloc::vec::Vec<tenferro_tensor::types::Tensor>>` | `rustc/library/core/src/iter/traits/collect.rs:323` |
| +0.0134 | 0.33% | 0.00% | 80.0% | `<tenferro_runtime::runtime::machinery::execution::RunSlots>::initialize` | `extern/tenferro-rs/crates/tenferro-runtime/src/runtime/machinery/execution.rs:1323` |

Top negative function offsets:

| delta µs | share A | share B | function | dominant file:line |
|---:|---:|---:|---|---|
| -0.0186 | 0.39% | 3.25% | `strided_view::injectivity::interleaved_block` | `rustc/library/core/src/num/uint_macros.rs:3242` |
| -0.0159 | 0.47% | 3.30% | `strided_basic::map_view::map_into_uninit_with_kernel::<f32, tenferro_cpu::analytic::map_unary<f32, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>::{closure#0}, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>` | `cargo/strided-basic-0.18.0/src/kernel.rs:836` |
| -0.0156 | 0.00% | 1.46% | `<tenferro_ad::eager::EagerTensor>::new_untracked_value_record` | `extern/tenferro-rs/crates/tenferro-ad/src/eager.rs:5278` |
| -0.0151 | 0.02% | 1.48% | `<alloc::sync::Arc<tenferro_runtime::checkpoint::RetainedValue>>::drop_slow` | `rustc/library/alloc/src/alloc.rs:205` |
| -0.0132 | 0.16% | 1.86% | `<tenferro_cpu::engine::CpuEngine as tenferro_tensor::backend::TensorAnalytic>::exp_read` | `extern/tenferro-rs/crates/tenferro-cpu/src/exec_session.rs:225` |
| -0.0098 | 0.30% | 2.05% | `<tenferro_cpu_basic::pooled_uninit_output::PooledUninitOutput<f32>>::new::<&[usize]>` | `extern/tenferro-rs/crates/tenferro-cpu-basic/src/pooled_uninit_output.rs:97` |
| -0.0091 | 0.34% | 2.14% | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_in_session` | `extern/tenferro-rs/crates/tenferro-ad/src/eager_exec.rs:371` |
| -0.0091 | 0.23% | 1.72% | `tenferro_cpu::analytic::exp_read_with_pool` | `rustc/library/core/src/result.rs:1490` |

**By file:line** (positive contributors until cumulative ≥80% of the gap):

| delta µs | share A | share B | cum / gap | file:line | dominant function |
|---:|---:|---:|---:|---|---|
| +0.0841 | 2.97% | 3.57% | 2.8% | `rustc/library/core/src/ptr/mod.rs:848` | `core::ptr::drop_glue::<tenferro_tensor::types::Tensor>` |
| +0.0605 | 1.48% | 0.06% | 4.7% | `extern/tenferro-rs/crates/tenferro-tensor-core/src/lib.rs:357` | `tenferro_tensor_core::col_major_strides` |
| +0.0382 | 0.97% | 0.18% | 6.0% | `rustc/library/core/src/ptr/mod.rs:1966` | `<alloc::vec::into_iter::IntoIter<core::option::Option<tenferro_tensor::types::TensorRead>> as core::iter::traits::iterator::Iterator>::try_fold::<alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>, <core::iter::adapters::enumerate::Enumerate<_> as core::iter::traits::iterator::Iterator>::try_fold::enumerate<core::option::Option<tenferro_tensor::types::TensorRead>, alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>, core::ops::control_flow::ControlFlow<core::result::Result<alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>, !>, alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>>, core::iter::adapters::map::map_try_fold<(usize, core::option::Option<tenferro_tensor::types::TensorRead>), core::result::Result<tenferro_tensor::types::TensorRead, tenferro_runtime::error::Error>, alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>, core::ops::control_flow::ControlFlow<core::result::Result<alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>, !>, alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>>, tenferro_ad::eager::variants::backward_by_variants::{closure#12}, <core::iter::adapters::GenericShunt<core::iter::adapters::map::Map<core::iter::adapters::enumerate::Enumerate<alloc::vec::into_iter::IntoIter<core::option::Option<tenferro_tensor::types::TensorRead>>>, tenferro_ad::eager::variants::backward_by_variants::{closure#12}>, core::result::Result<!, tenferro_runtime::error::Error>> as core::iter::traits::iterator::Iterator>::try_fold<alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>, alloc::vec::in_place_collect::write_in_place_with_drop<tenferro_tensor::types::TensorRead>::{closure#0}, core::result::Result<alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>, !>>::{closure#0}>::{closure#0}>::{closure#0}, core::ops::control_flow::ControlFlow<core::result::Result<alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>, !>, alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>>>` |
| +0.0371 | 0.90% | 0.00% | 7.2% | `./malloc/malloc.c:1610` | `unlink_chunk.isra.0` |
| +0.0365 | 0.91% | 0.11% | 8.4% | `rustc/library/alloc/src/sync.rs:2986` | `core::ptr::drop_glue::<tenferro_ad::eager::residuals::ResidualNode>` |
| +0.0364 | 1.22% | 1.31% | 9.6% | `rustc/library/alloc/src/alloc.rs:205` | `<alloc::sync::Arc<tenferro_runtime::checkpoint::RetainedValue>>::drop_slow` |
| +0.0310 | 0.75% | 0.00% | 10.6% | `./malloc/malloc.c:1608` | `unlink_chunk.isra.0` |
| +0.0291 | 0.71% | 0.00% | 11.6% | `extern/tenferro-rs/crates/tenferro-runtime/src/runtime/machinery/execution.rs:1210` | `tenferro_runtime::runtime::machinery::execution::collect_outputs` |
| +0.0289 | 0.70% | 0.00% | 12.5% | `./malloc/malloc.c:4855` | `malloc_consolidate` |
| +0.0275 | 0.76% | 0.37% | 13.4% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:490` | `__memmove_avx512_unaligned_erms` |
| +0.0275 | 0.67% | 0.00% | 14.3% | `./malloc/malloc.c:4876` | `malloc_consolidate` |
| +0.0265 | 0.64% | 0.00% | 15.2% | `./malloc/malloc.c:4221` | `_int_malloc` |
| +0.0264 | 0.68% | 0.16% | 16.0% | `rustc/library/alloc/src/collections/btree/map.rs:1516` | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle` |
| +0.0263 | 0.64% | 0.00% | 16.9% | `./malloc/malloc.c:4868` | `malloc_consolidate` |
| +0.0259 | 0.63% | 0.00% | 17.7% | `rustc/library/core/src/intrinsics/mod.rs:2142` | `<std::hash::random::RandomState as core::hash::BuildHasher>::hash_one::<&usize>` |
| +0.0255 | 0.75% | 0.49% | 18.6% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:491` | `__memmove_avx512_unaligned_erms` |
| +0.0249 | 0.72% | 0.43% | 19.4% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:489` | `__memmove_avx512_unaligned_erms` |
| +0.0243 | 0.67% | 0.30% | 20.2% | `rustc/library/alloc/src/raw_vec/mod.rs:0` | `<alloc::raw_vec::RawVecInner>::try_allocate_in` |
| +0.0210 | 0.51% | 0.00% | 20.9% | `./malloc/malloc.c:1613` | `unlink_chunk.isra.0` |
| +0.0203 | 0.54% | 0.18% | 21.5% | `rustc/library/alloc/src/sync.rs:2240` | `<alloc::sync::Arc<tenferro_ad::eager::residuals::ResidualNode>>::drop_slow` |
| +0.0196 | 0.47% | 0.00% | 22.2% | `rustc/library/core/src/num/uint_macros.rs:0` | `<alloc::raw_vec::RawVecInner>::try_allocate_in` |
| +0.0191 | 0.50% | 0.14% | 22.8% | `rustc/library/alloc/src/collections/btree/map.rs:0` | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle` |
| +0.0189 | 0.50% | 0.17% | 23.4% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:493` | `__memmove_avx512_unaligned_erms` |
| +0.0188 | 0.64% | 0.70% | 24.0% | `rustc/library/core/src/slice/iter/macros.rs:0` | `tenferro_tensor::capability::capability_entry` |
| +0.0185 | 0.45% | 0.00% | 24.6% | `./malloc/malloc.c:4881` | `malloc_consolidate` |
| +0.0183 | 0.44% | 0.00% | 25.2% | `./malloc/malloc.c:4850` | `malloc_consolidate` |
| +0.0181 | 0.44% | 0.00% | 25.8% | `./malloc/malloc.c:1645` | `unlink_chunk.isra.0` |
| +0.0181 | 0.44% | 0.00% | 26.4% | `./malloc/malloc.c:4889` | `malloc_consolidate` |
| +0.0161 | 0.39% | 0.00% | 27.0% | `rustc/library/core/src/iter/traits/collect.rs:323` | `core::iter::adapters::try_process::<core::iter::adapters::map::Map<alloc::vec::into_iter::IntoIter<tenferro_runtime::runtime::machinery::engine::Output>, tenferro_ad::eager_exec::run_prepared_proved_on::{closure#0}>, tenferro_tensor::types::Tensor, core::result::Result<!, tenferro_runtime::error::Error>, <core::result::Result<alloc::vec::Vec<tenferro_tensor::types::Tensor>, tenferro_runtime::error::Error> as core::iter::traits::collect::FromIterator<core::result::Result<tenferro_tensor::types::Tensor, tenferro_runtime::error::Error>>>::from_iter<core::iter::adapters::map::Map<alloc::vec::into_iter::IntoIter<tenferro_runtime::runtime::machinery::engine::Output>, tenferro_ad::eager_exec::run_prepared_proved_on::{closure#0}>>::{closure#0}, alloc::vec::Vec<tenferro_tensor::types::Tensor>>` |
| +0.0157 | 0.44% | 0.22% | 27.5% | `extern/tenferro-rs/crates/tenferro-tensor/src/memory.rs:146` | `<tenferro_tensor::memory::Placement as core::clone::Clone>::clone` |
| +0.0154 | 0.57% | 0.77% | 28.0% | `rustc/library/alloc/src/alloc.rs:158` | `<tenferro_runtime::checkpoint::RetainedValue>::from_owned_tensor` |
| +0.0153 | 0.37% | 0.00% | 28.5% | `./malloc/malloc.c:1621` | `unlink_chunk.isra.0` |
| +0.0153 | 0.37% | 0.00% | 29.0% | `rustc/library/alloc/src/vec/in_place_collect.rs:249` | `alloc::vec::in_place_collect::from_iter_in_place::<core::iter::adapters::GenericShunt<core::iter::adapters::map::Map<alloc::vec::into_iter::IntoIter<tenferro_runtime::runtime::machinery::engine::Output>, tenferro_ad::eager_exec::run_prepared_proved_on::{closure#0}>, core::result::Result<!, tenferro_runtime::error::Error>>, tenferro_tensor::types::Tensor>` |
| +0.0149 | 0.36% | 0.00% | 29.5% | `./malloc/malloc.c:1614` | `unlink_chunk.isra.0` |
| +0.0145 | 0.41% | 0.22% | 29.9% | `extern/tenferro-rs/crates/tenferro-tensor-core/src/layout.rs:249` | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| +0.0145 | 0.35% | 0.00% | 30.4% | `./malloc/malloc.c:3846` | `_int_malloc` |
| +0.0141 | 0.34% | 0.00% | 30.9% | `./malloc/malloc.c:1616` | `unlink_chunk.isra.0` |
| +0.0138 | 0.34% | 0.00% | 31.3% | `./malloc/malloc.c:4892` | `malloc_consolidate` |
| +0.0137 | 0.82% | 1.87% | 31.8% | `rustc/library/core/src/result.rs:0` | `<tenferro_tensor::types::TypedTensor<num_complex::Complex<f64>>>::physical_layout` |
| +0.0135 | 0.72% | 1.49% | 32.2% | `rustc/library/core/src/result.rs:2177` | `tenferro_cpu::analytic::typed_unary_view_tensor_with_pool::<f32, tenferro_tensor_core::rank::DynRank, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>` |
| +0.0134 | 0.40% | 0.31% | 32.7% | `rustc/library/alloc/src/sync.rs:3030` | `core::ptr::drop_glue::<tenferro_ad::eager::residuals::ResidualNode>` |
| +0.0134 | 0.42% | 0.37% | 33.1% | `rustc/library/alloc/src/alloc.rs:156` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0131 | 0.40% | 0.31% | 33.5% | `./malloc/malloc.c:3359` | `cfree@GLIBC_2.2.5` |
| +0.0130 | 0.32% | 0.00% | 34.0% | `./malloc/malloc.c:4770` | `_int_free_maybe_consolidate` |
| +0.0126 | 0.31% | 0.00% | 34.4% | `./malloc/malloc.c:4665` | `_int_free_merge_chunk` |
| +0.0121 | 0.34% | 0.18% | 34.8% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:492` | `__memmove_avx512_unaligned_erms` |
| +0.0120 | 0.47% | 0.68% | 35.2% | `./malloc/malloc.c:4495` | `_int_free` |
| +0.0118 | 0.29% | 0.00% | 35.6% | `rustc/library/core/src/num/uint_macros.rs:2682` | `<std::hash::random::RandomState as core::hash::BuildHasher>::hash_one::<&usize>` |
| +0.0116 | 0.28% | 0.00% | 35.9% | `./malloc/malloc.c:4862` | `malloc_consolidate` |
| +0.0116 | 0.29% | 0.04% | 36.3% | `./malloc/malloc.c:4487` | `_int_malloc` |
| +0.0115 | 0.31% | 0.10% | 36.7% | `rustc/library/core/src/mem/mod.rs:977` | `<tenferro_tensor::types::HostData<f32> as core::ops::drop::Drop>::drop` |
| +0.0114 | 0.28% | 0.00% | 37.1% | `./malloc/malloc.c:4608` | `_int_free` |
| +0.0113 | 0.30% | 0.10% | 37.4% | `rustc/library/alloc/src/collections/btree/search.rs:235` | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle` |
| +0.0113 | 0.33% | 0.22% | 37.8% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:499` | `__memmove_avx512_unaligned_erms` |
| +0.0113 | 0.35% | 0.30% | 38.2% | `./malloc/malloc.c:3294` | `malloc` |
| +0.0112 | 0.27% | 0.00% | 38.5% | `./malloc/malloc.c:4860` | `malloc_consolidate` |
| +0.0112 | 0.27% | 0.00% | 38.9% | `./malloc/malloc.c:4901` | `malloc_consolidate` |
| +0.0110 | 0.27% | 0.00% | 39.3% | `./malloc/malloc.c:4849` | `malloc_consolidate` |
| +0.0110 | 0.27% | 0.00% | 39.6% | `extern/tenferro-rs/crates/tenferro-ad/src/eager.rs:5200` | `<tenferro_ad::eager::EagerTensor>::from_parts` |
| +0.0110 | 0.27% | 0.00% | 40.0% | `./malloc/malloc.c:4600` | `_int_free` |
| +0.0106 | 0.26% | 0.00% | 40.3% | `rustc/library/core/src/hash/mod.rs:703` | `<std::hash::random::RandomState as core::hash::BuildHasher>::hash_one::<&(usize, u8)>` |
| +0.0104 | 0.25% | 0.00% | 40.7% | `./malloc/malloc.c:4882` | `malloc_consolidate` |
| +0.0104 | 0.34% | 0.32% | 41.0% | `rustc/library/core/src/ptr/mod.rs:1758` | `<alloc::vec::into_iter::IntoIter<core::option::Option<tenferro_tensor::types::TensorRead>> as core::iter::traits::iterator::Iterator>::try_fold::<alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>, <core::iter::adapters::enumerate::Enumerate<_> as core::iter::traits::iterator::Iterator>::try_fold::enumerate<core::option::Option<tenferro_tensor::types::TensorRead>, alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>, core::ops::control_flow::ControlFlow<core::result::Result<alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>, !>, alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>>, core::iter::adapters::map::map_try_fold<(usize, core::option::Option<tenferro_tensor::types::TensorRead>), core::result::Result<tenferro_tensor::types::TensorRead, tenferro_runtime::error::Error>, alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>, core::ops::control_flow::ControlFlow<core::result::Result<alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>, !>, alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>>, tenferro_ad::eager::variants::backward_by_variants::{closure#12}, <core::iter::adapters::GenericShunt<core::iter::adapters::map::Map<core::iter::adapters::enumerate::Enumerate<alloc::vec::into_iter::IntoIter<core::option::Option<tenferro_tensor::types::TensorRead>>>, tenferro_ad::eager::variants::backward_by_variants::{closure#12}>, core::result::Result<!, tenferro_runtime::error::Error>> as core::iter::traits::iterator::Iterator>::try_fold<alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>, alloc::vec::in_place_collect::write_in_place_with_drop<tenferro_tensor::types::TensorRead>::{closure#0}, core::result::Result<alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>, !>>::{closure#0}>::{closure#0}>::{closure#0}, core::ops::control_flow::ControlFlow<core::result::Result<alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>, !>, alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>>>` |
| +0.0098 | 0.24% | 0.00% | 41.3% | `./malloc/malloc.c:4164` | `_int_malloc` |
| +0.0094 | 0.24% | 0.03% | 41.6% | `rustc/library/core/src/ptr/mod.rs:843` | `<alloc::sync::Arc<tenferro_ad::eager::residuals::ResidualNode>>::drop_slow` |
| +0.0094 | 0.30% | 0.26% | 41.9% | `extern/tenferro-rs/crates/tenferro-tensor-core/src/layout.rs:251` | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| +0.0094 | 0.23% | 0.00% | 42.3% | `./malloc/malloc.c:4858` | `malloc_consolidate` |
| +0.0094 | 0.23% | 0.00% | 42.6% | `rustc/library/core/src/hash/sip.rs:0` | `<core::hash::sip::Hasher<core::hash::sip::Sip13Rounds> as core::hash::Hasher>::write` |
| +0.0093 | 0.27% | 0.16% | 42.9% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:501` | `__memmove_avx512_unaligned_erms` |
| +0.0091 | 0.41% | 0.75% | 43.2% | `cargo/tinyvec-1.13.3/src/tinyvec.rs:1584` | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| +0.0089 | 0.25% | 0.12% | 43.5% | `extern/tenferro-rs/crates/tenferro-cpu-basic/src/buffer_pool.rs:759` | `<tenferro_cpu_basic::buffer_pool::PoolState>::enforce_retention_limit` |
| +0.0089 | 0.27% | 0.20% | 43.7% | `rustc/library/core/src/ptr/non_null.rs:454` | `core::ptr::drop_glue::<tenferro_ad::eager::residuals::ResidualNode>` |
| +0.0088 | 0.21% | 0.00% | 44.0% | `rustc/library/alloc/src/raw_vec/mod.rs:480` | `<alloc::raw_vec::RawVecInner>::try_allocate_in` |
| +0.0088 | 0.21% | 0.00% | 44.3% | `extern/tenferro-rs/crates/tenferro-ad/src/eager.rs:5145` | `<tenferro_ad::eager::EagerTensor>::new_result_with_semantic` |
| +0.0086 | 0.21% | 0.00% | 44.6% | `./malloc/malloc.c:1619` | `unlink_chunk.isra.0` |
| +0.0086 | 0.21% | 0.00% | 44.9% | `rustc/library/alloc/src/vec/mod.rs:1006` | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle` |
| +0.0086 | 0.21% | 0.00% | 45.2% | `./malloc/malloc.c:1620` | `unlink_chunk.isra.0` |
| +0.0085 | 0.31% | 0.40% | 45.4% | `rustc/library/core/src/sync/atomic.rs:4374` | `core::ptr::drop_glue::<tenferro_ad::eager::EagerTensor>` |
| +0.0085 | 0.27% | 0.26% | 45.7% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:488` | `__memmove_avx512_unaligned_erms` |
| +0.0084 | 0.31% | 0.39% | 46.0% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:497` | `__memmove_avx512_unaligned_erms` |
| +0.0084 | 0.20% | 0.00% | 46.3% | `./malloc/malloc.c:4866` | `malloc_consolidate` |
| +0.0084 | 0.20% | 0.00% | 46.5% | `rustc/library/core/src/hash/sip.rs:78` | `<std::hash::random::RandomState as core::hash::BuildHasher>::hash_one::<&usize>` |
| +0.0084 | 0.20% | 0.00% | 46.8% | `rustc/library/alloc/src/sync.rs:0` | `tenferro_ad::eager::variants::backward_by_variants` |
| +0.0081 | 0.20% | 0.00% | 47.1% | `./malloc/malloc.c:4602` | `_int_free` |
| +0.0080 | 0.52% | 1.27% | 47.3% | `./malloc/malloc.c:4658` | `_int_free` |
| +0.0079 | 0.19% | 0.00% | 47.6% | `rustc/library/core/src/option.rs:744` | `<hashbrown::map::HashMap<computegraph::types::ValueKey<tenferro_ops::std_tensor_op::StdTensorOp>, tenferro_ad::eager::ValueRegistryEntry, core::hash::BuildHasherDefault<tenferro_ad::eager::FingerprintHasher>>>::retain::<tenferro_ad::eager::prune_dead_entries::{closure#1}>` |
| +0.0078 | 0.23% | 0.14% | 47.9% | `rustc/library/core/src/intrinsics/mod.rs:535` | `<alloc::raw_vec::RawVecInner>::try_allocate_in` |
| +0.0075 | 0.18% | 0.00% | 48.1% | `./malloc/malloc.c:4859` | `malloc_consolidate` |
| +0.0075 | 0.29% | 0.40% | 48.3% | `rustc/library/alloc/src/boxed.rs:305` | `<tenferro_runtime::checkpoint::RetainedValue>::from_owned_tensor` |
| +0.0075 | 0.21% | 0.10% | 48.6% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:505` | `__memmove_avx512_unaligned_erms` |
| +0.0073 | 0.18% | 0.00% | 48.8% | `extern/tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:399` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0072 | 0.20% | 0.09% | 49.1% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:487` | `__memmove_avx512_unaligned_erms` |
| +0.0071 | 0.17% | 0.00% | 49.3% | `./malloc/malloc.c:4070` | `_int_malloc` |
| +0.0071 | 0.17% | 0.00% | 49.5% | `./malloc/malloc.c:4196` | `_int_malloc` |
| +0.0070 | 0.20% | 0.11% | 49.8% | `rustc/library/alloc/src/raw_vec/mod.rs:635` | `core::ptr::drop_glue::<tenferro_ad::eager::residuals::ResidualNode>` |
| +0.0067 | 0.16% | 0.00% | 50.0% | `./malloc/malloc.c:3328` | `malloc` |
| +0.0067 | 0.16% | 0.00% | 50.2% | `rustc/library/core/src/../../stdarch/crates/core_arch/src/x86/sse2.rs:1570` | `<hashbrown::map::HashMap<computegraph::types::ValueKey<tenferro_ops::std_tensor_op::StdTensorOp>, tenferro_ad::eager::ValueRegistryEntry, core::hash::BuildHasherDefault<tenferro_ad::eager::FingerprintHasher>>>::rustc_entry` |
| +0.0067 | 0.16% | 0.00% | 50.4% | `rustc/library/core/src/hash/sip.rs:79` | `<std::hash::random::RandomState as core::hash::BuildHasher>::hash_one::<&usize>` |
| +0.0067 | 0.17% | 0.04% | 50.6% | `rustc/library/core/src/ptr/mod.rs:0` | `<hashbrown::map::HashMap<computegraph::types::ValueKey<tenferro_ops::std_tensor_op::StdTensorOp>, tenferro_ad::eager::ValueRegistryEntry, core::hash::BuildHasherDefault<tenferro_ad::eager::FingerprintHasher>>>::retain::<tenferro_ad::eager::prune_dead_entries::{closure#1}>` |
| +0.0066 | 0.25% | 0.33% | 50.9% | `extern/tenferro-rs/crates/tenferro-tensor/src/types/typed/construct.rs:891` | `<tenferro_tensor::types::TypedTensor<f32>>::as_view` |
| +0.0065 | 0.16% | 0.00% | 51.1% | `./malloc/malloc.c:4572` | `_int_free` |
| +0.0065 | 0.16% | 0.00% | 51.3% | `./malloc/malloc.c:4223` | `_int_malloc` |
| +0.0065 | 0.18% | 0.08% | 51.5% | `./malloc/malloc.c:3392` | `cfree@GLIBC_2.2.5` |
| +0.0064 | 0.22% | 0.24% | 51.7% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:496` | `__memmove_avx512_unaligned_erms` |
| +0.0064 | 0.17% | 0.07% | 51.9% | `extern/tenferro-rs/crates/tenferro-cpu-basic/src/buffer_pool.rs:404` | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle` |
| +0.0063 | 0.18% | 0.11% | 52.1% | `rustc/library/core/src/option.rs:1583` | `tenferro_tensor::capability::capability_entry` |
| +0.0063 | 0.16% | 0.02% | 52.3% | `rustc/library/core/src/result.rs:1618` | `<tenferro_tensor::types::TypedTensor<f32>>::backend_family` |
| +0.0063 | 0.22% | 0.26% | 52.5% | `./malloc/malloc.c:4510` | `_int_free` |
| +0.0063 | 0.30% | 0.57% | 52.7% | `cargo/tinyvec-1.13.3/src/arrayvec.rs:159` | `tenferro_tensor::types::typed::construct::try_typed_tensor_from_vec_col_major::<f32, tenferro_tensor_core::rank::DynRank, tinyvec::tinyvec::TinyVec<[usize; 8]>>` |
| +0.0062 | 0.27% | 0.45% | 52.9% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:498` | `__memmove_avx512_unaligned_erms` |
| +0.0061 | 0.15% | 0.02% | 53.1% | `rustc/library/alloc/src/collections/btree/map.rs:1507` | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle` |
| +0.0061 | 0.15% | 0.00% | 53.3% | `./malloc/malloc.c:4874` | `malloc_consolidate` |
| +0.0061 | 0.15% | 0.00% | 53.5% | `./malloc/malloc.c:4267` | `_int_malloc` |
| +0.0061 | 0.15% | 0.00% | 53.7% | `./malloc/malloc.c:4353` | `_int_malloc` |
| +0.0059 | 0.23% | 0.34% | 53.9% | `extern/tenferro-rs/crates/tenferro-tensor-core/src/layout.rs:244` | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| +0.0059 | 0.14% | 0.00% | 54.1% | `./malloc/malloc.c:4878` | `malloc_consolidate` |
| +0.0059 | 0.16% | 0.06% | 54.3% | `rustc/library/core/src/cmp.rs:2339` | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle` |
| +0.0057 | 0.17% | 0.11% | 54.5% | `src/bin/perf_issue_case.rs:112` | `__rustc::__rust_dealloc` |
| +0.0057 | 0.14% | 0.00% | 54.7% | `./malloc/malloc.c:4240` | `_int_malloc` |
| +0.0056 | 0.16% | 0.10% | 54.9% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:486` | `__memmove_avx512_unaligned_erms` |
| +0.0056 | 0.16% | 0.09% | 55.1% | `extern/tenferro-rs/crates/tenferro-runtime/src/checkpoint.rs:316` | `<tenferro_runtime::checkpoint::RetainedValue>::is_owner_layout` |
| +0.0055 | 0.16% | 0.11% | 55.3% | `./malloc/malloc.c:3375` | `cfree@GLIBC_2.2.5` |
| +0.0055 | 0.13% | 0.00% | 55.4% | `./malloc/malloc.c:4891` | `malloc_consolidate` |
| +0.0055 | 0.13% | 0.00% | 55.6% | `./malloc/malloc.c:4871` | `malloc_consolidate` |
| +0.0055 | 0.13% | 0.00% | 55.8% | `extern/tenferro-rs/crates/tenferro-cpu/src/runtime_adapter.rs:166` | `tenferro_cpu::runtime_adapter::runtime_engine_registration_with_id::{closure#2}` |
| +0.0055 | 0.30% | 0.65% | 56.0% | `./malloc/malloc.c:3402` | `cfree@GLIBC_2.2.5` |
| +0.0053 | 0.20% | 0.28% | 56.1% | `cargo/tinyvec-1.13.3/src/tinyvec.rs:28` | `tenferro_tensor::types::typed::construct::try_typed_tensor_from_vec_col_major::<f32, tenferro_tensor_core::rank::DynRank, tinyvec::tinyvec::TinyVec<[usize; 8]>>` |
| +0.0053 | 0.16% | 0.11% | 56.3% | `rustc/library/core/src/option.rs:2444` | `<tenferro_runtime::runtime::contract::signature::InputSignature>::matches_reads` |
| +0.0053 | 0.15% | 0.09% | 56.5% | `./malloc/malloc.c:1345` | `malloc` |
| +0.0053 | 0.13% | 0.00% | 56.7% | `rustc/library/alloc/src/vec/mod.rs:4326` | `core::ptr::drop_glue::<tenferro_ad::eager::residuals::ResidualNode>` |
| +0.0053 | 0.13% | 0.00% | 56.8% | `./malloc/malloc.c:4230` | `_int_malloc` |
| +0.0052 | 0.14% | 0.05% | 57.0% | `rustc/library/core/src/option.rs:1366` | `tenferro_runtime::runtime::machinery::execution::execute_light_instruction` |
| +0.0051 | 0.18% | 0.20% | 57.2% | `extern/tenferro-rs/crates/tenferro-tensor/src/types/typed/residency.rs:507` | `<tenferro_tensor::types::TypedTensor<num_complex::Complex<f64>>>::physical_layout` |
| +0.0051 | 0.13% | 0.03% | 57.3% | `rustc/library/alloc/src/collections/btree/map.rs:1531` | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle` |
| +0.0051 | 0.12% | 0.00% | 57.5% | `rustc/library/core/src/hash/sip.rs:323` | `<std::hash::random::RandomState as core::hash::BuildHasher>::hash_one::<&(usize, u8)>` |
| +0.0050 | 0.31% | 0.71% | 57.7% | `extern/tenferro-rs/crates/tenferro-runtime/src/checkpoint.rs:148` | `<tenferro_runtime::checkpoint::RetainedValue>::from_owned_tensor` |
| +0.0049 | 0.15% | 0.11% | 57.8% | `rustc/library/core/src/mem/mod.rs:978` | `<tenferro_tensor::types::HostData<f32> as core::ops::drop::Drop>::drop` |
| +0.0049 | 0.12% | 0.00% | 58.0% | `./malloc/malloc.c:4082` | `_int_malloc` |
| +0.0049 | 0.12% | 0.00% | 58.2% | `./malloc/malloc.c:4670` | `_int_free_merge_chunk` |
| +0.0048 | 0.17% | 0.22% | 58.3% | `./malloc/arena.c:153` | `cfree@GLIBC_2.2.5` |
| +0.0047 | 0.26% | 0.54% | 58.5% | `./malloc/malloc.c:4518` | `_int_free` |
| +0.0047 | 0.12% | 0.02% | 58.6% | `rustc/library/alloc/src/collections/btree/node.rs:404` | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle` |
| +0.0047 | 0.12% | 0.02% | 58.8% | `extern/tenferro-rs/crates/tenferro-tensor/src/types/typed/construct.rs:888` | `<tenferro_tensor::types::TypedTensor<f32>>::as_view` |
| +0.0047 | 0.20% | 0.34% | 58.9% | `cargo/tinyvec-1.13.3/src/arrayvec.rs:118` | `<tenferro_tensor::types::TypedTensor<num_complex::Complex<f64>>>::physical_layout` |
| +0.0047 | 0.11% | 0.00% | 59.1% | `./malloc/malloc.c:4884` | `malloc_consolidate` |
| +0.0047 | 0.11% | 0.00% | 59.2% | `./malloc/malloc.c:4845` | `malloc_consolidate` |
| +0.0047 | 0.11% | 0.00% | 59.4% | `./malloc/malloc.c:4193` | `_int_malloc` |
| +0.0047 | 0.11% | 0.00% | 59.5% | `./malloc/malloc.c:4863` | `malloc_consolidate` |
| +0.0047 | 0.11% | 0.00% | 59.7% | `cargo/foldhash-0.2.0/src/fast.rs:44` | `<tenferro_ad::eager::variants::VariantKey as core::hash::Hash>::hash::<hashbrown::hasher::DefaultHasher>` |
| +0.0046 | 0.13% | 0.09% | 59.8% | `./malloc/malloc.c:4517` | `_int_free` |
| +0.0045 | 0.12% | 0.03% | 60.0% | `cargo/tinyvec-1.13.3/src/tinyvec.rs:1585` | `<tinyvec::tinyvec::TinyVec<[usize; 8]> as core::iter::traits::collect::FromIterator<usize>>::from_iter::<core::iter::adapters::copied::Copied<core::slice::iter::Iter<usize>>>` |
| +0.0045 | 0.11% | 0.02% | 60.1% | `rustc/library/alloc/src/vec/mod.rs:471` | `tenferro_ad::eager::variants::backward_by_variants` |
| +0.0045 | 0.11% | 0.00% | 60.3% | `./malloc/malloc.c:4195` | `_int_malloc` |
| +0.0045 | 0.11% | 0.00% | 60.4% | `./malloc/malloc.c:4169` | `_int_malloc` |
| +0.0045 | 0.11% | 0.00% | 60.6% | `./malloc/malloc.c:4864` | `malloc_consolidate` |
| +0.0045 | 0.22% | 0.42% | 60.7% | `rustc/library/core/src/slice/cmp.rs:154` | `<tenferro_runtime::checkpoint::RetainedValue>::is_owner_layout` |
| +0.0045 | 0.13% | 0.08% | 60.9% | `rustc/library/core/src/option.rs:2279` | `<tenferro_tensor::memory::Placement as core::clone::Clone>::clone` |
| +0.0045 | 0.13% | 0.08% | 61.0% | `extern/tenferro-rs/crates/tenferro-tensor/src/memory.rs:20` | `<tenferro_tensor::memory::Placement as core::clone::Clone>::clone` |
| +0.0043 | 0.13% | 0.09% | 61.2% | `extern/tenferro-rs/crates/tenferro-cpu/src/engine.rs:996` | `tenferro_cpu::light_kernel::exec_binary_zip::<f32, tenferro_cpu::light_kernel::MulF32>` |
| +0.0043 | 0.13% | 0.09% | 61.3% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:483` | `__memmove_avx512_unaligned_erms` |
| +0.0043 | 0.10% | 0.00% | 61.4% | `./malloc/malloc.c:4646` | `_int_free` |
| +0.0043 | 0.10% | 0.00% | 61.6% | `extern/tenferro-rs/crates/tenferro-ad/src/eager.rs:5147` | `<tenferro_ad::eager::EagerTensor>::new_result_with_semantic` |
| +0.0043 | 0.10% | 0.00% | 61.7% | `./malloc/malloc.c:1992` | `_int_free` |
| +0.0043 | 0.10% | 0.00% | 61.9% | `extern/tenferro-rs/crates/tenferro-runtime/src/runtime/machinery/execution.rs:1323` | `<tenferro_runtime::runtime::machinery::execution::RunSlots>::initialize` |
| +0.0043 | 0.10% | 0.00% | 62.0% | `./malloc/malloc.c:4798` | `_int_free_maybe_consolidate` |
| +0.0043 | 0.10% | 0.00% | 62.1% | `./malloc/malloc.c:4733` | `_int_free_merge_chunk` |
| +0.0043 | 0.10% | 0.00% | 62.3% | `extern/tenferro-rs/crates/tenferro-internal-ops/src/primitive_rules/mod.rs:0` | `tenferro_ad::eager::residuals::finish_residuals` |
| +0.0043 | 0.10% | 0.00% | 62.4% | `extern/tenferro-rs/crates/tenferro-runtime/src/runtime/contract/signature.rs:138` | `<tenferro_runtime::runtime::contract::signature::InputSignature>::matches_reads` |
| +0.0043 | 0.10% | 0.00% | 62.6% | `extern/tenferro-rs/crates/tenferro-runtime/src/runtime/machinery/execution.rs:0` | `tenferro_runtime::runtime::machinery::execution::execute_light_instruction` |
| +0.0042 | 0.37% | 1.01% | 62.7% | `rustc/library/core/src/num/uint_macros.rs:3242` | `strided_view::injectivity::interleaved_block` |
| +0.0042 | 0.12% | 0.07% | 62.8% | `./malloc/malloc.c:3371` | `cfree@GLIBC_2.2.5` |
| +0.0041 | 0.10% | 0.02% | 63.0% | `rustc/library/alloc/src/sync.rs:2549` | `tenferro_ad::eager::variants::backward_by_variants` |
| +0.0041 | 0.10% | 0.00% | 63.1% | `./malloc/malloc.c:3326` | `malloc` |
| +0.0041 | 0.10% | 0.00% | 63.2% | `./malloc/malloc.c:4880` | `malloc_consolidate` |
| +0.0041 | 0.10% | 0.00% | 63.4% | `extern/tenferro-rs/crates/tenferro-cpu/src/light_kernel.rs:1297` | `tenferro_cpu::light_kernel::exec_binary_zip::<f32, tenferro_cpu::light_kernel::MulF32>` |
| +0.0040 | 0.16% | 0.23% | 63.5% | `rustc/library/core/src/ptr/mut_ptr.rs:971` | `tenferro_cpu_basic::typed_view_from_view::<f32, tenferro_tensor_core::rank::DynRank>` |
| +0.0040 | 0.22% | 0.49% | 63.6% | `cargo/tinyvec-1.13.3/src/tinyvec.rs:154` | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| +0.0039 | 0.11% | 0.05% | 63.8% | `extern/tenferro-rs/crates/tenferro-tensor/src/types/erased/tensor.rs:896` | `<tenferro_tensor::types::Tensor>::shape` |
| +0.0039 | 0.11% | 0.05% | 63.9% | `[k] 0xffffffff9b201268` | `[k] 0xffffffff9b201268` |
| +0.0039 | 0.09% | 0.00% | 64.0% | `cargo/foldhash-0.2.0/src/fast.rs:65` | `<tenferro_ad::eager::variants::VariantKey as core::hash::Hash>::hash::<hashbrown::hasher::DefaultHasher>` |
| +0.0039 | 0.09% | 0.00% | 64.1% | `extern/tenferro-rs/crates/tenferro-internal-ops/src/input_key.rs:1` | `<tenferro_ops::input_key::TensorInputKey as core::hash::Hash>::hash::<tenferro_ad::eager::FingerprintHasher>` |
| +0.0039 | 0.09% | 0.00% | 64.3% | `extern/tenferro-rs/crates/tenferro-cpu/src/runtime_adapter.rs:167` | `tenferro_cpu::runtime_adapter::runtime_engine_registration_with_id::{closure#2}` |
| +0.0039 | 0.09% | 0.00% | 64.4% | `extern/tenferro-rs/crates/tenferro-runtime/src/runtime/machinery/execution.rs:1082` | `tenferro_runtime::runtime::machinery::execution::execute_light_instruction` |
| +0.0039 | 0.09% | 0.00% | 64.5% | `extern/tenferro-rs/crates/tenferro-runtime/src/runtime/contract/engine_registration.rs:133` | `tenferro_runtime::runtime::machinery::execution::validate_runtime_input_ingress` |
| +0.0039 | 0.37% | 1.08% | 64.7% | `cargo/tinyvec-1.13.3/src/tinyvec.rs:565` | `<tinyvec::tinyvec::TinyVec<[isize; 8]>>::reserve` |
| +0.0038 | 0.11% | 0.06% | 64.8% | `rustc/library/std/src/sys/alloc/unix.rs:65` | `__rustc::__rust_dealloc` |
| +0.0038 | 0.10% | 0.03% | 64.9% | `rustc/library/alloc/src/vec/mod.rs:0` | `tenferro_runtime::exec::initialize_exec_slots_in::<core::iter::adapters::map::Map<core::iter::adapters::cloned::Cloned<core::slice::iter::Iter<tenferro_tensor::types::TensorRead>>, tenferro_runtime::exec::ExecSlot::Read>>` |
| +0.0037 | 0.11% | 0.07% | 65.0% | `rustc/library/std/src/sys/alloc/unix.rs:31` | `__rustc::__rust_alloc` |
| +0.0037 | 0.10% | 0.03% | 65.1% | `rustc/library/alloc/src/collections/btree/map/entry.rs:363` | `<alloc::collections::btree::map::entry::Entry<usize, alloc::vec::Vec<alloc::vec::Vec<f32>>>>::or_default` |
| +0.0037 | 0.11% | 0.09% | 65.3% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:477` | `__memmove_avx512_unaligned_erms` |
| +0.0037 | 0.13% | 0.17% | 65.4% | `rustc/library/core/src/sync/atomic.rs:4474` | `<f32 as tenferro_cpu_basic::buffer_pool::private::Sealed>::pool_finish_recycled` |
| +0.0037 | 0.09% | 0.00% | 65.5% | `./malloc/malloc.c:4163` | `_int_malloc` |
| +0.0037 | 0.09% | 0.00% | 65.6% | `extern/tenferro-rs/crates/tenferro-ad/src/eager/residuals.rs:0` | `tenferro_ad::eager::residuals::finish_residuals` |
| +0.0037 | 0.09% | 0.00% | 65.7% | `./malloc/malloc.c:4595` | `_int_free` |
| +0.0037 | 0.09% | 0.00% | 65.9% | `extern/tenferro-rs/crates/tenferro-runtime/src/runtime/contract/signature.rs:137` | `<tenferro_runtime::runtime::contract::signature::InputSignature>::matches_reads` |
| +0.0037 | 0.09% | 0.00% | 66.0% | `rustc/library/alloc/src/vec/mod.rs:1000` | `tenferro_ad::eager::variants::backward_by_variants` |
| +0.0037 | 0.09% | 0.00% | 66.1% | `./malloc/malloc.c:4165` | `_int_malloc` |
| +0.0037 | 0.09% | 0.00% | 66.2% | `extern/tenferro-rs/crates/tenferro-runtime/src/runtime/contract/signature.rs:0` | `<tenferro_runtime::runtime::contract::signature::InputSignature>::matches_reads` |
| +0.0037 | 0.09% | 0.00% | 66.3% | `rustc/library/alloc/src/vec/into_iter.rs:425` | `<alloc::vec::into_iter::IntoIter<tenferro_runtime::runtime::machinery::engine::Output> as core::iter::traits::iterator::Iterator>::try_fold::<alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::Tensor>, core::iter::adapters::map::map_try_fold<tenferro_runtime::runtime::machinery::engine::Output, core::result::Result<tenferro_tensor::types::Tensor, tenferro_runtime::error::Error>, alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::Tensor>, core::ops::control_flow::ControlFlow<core::result::Result<alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::Tensor>, !>, alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::Tensor>>, tenferro_ad::eager_exec::run_prepared_proved_on::{closure#0}, <core::iter::adapters::GenericShunt<core::iter::adapters::map::Map<alloc::vec::into_iter::IntoIter<tenferro_runtime::runtime::machinery::engine::Output>, tenferro_ad::eager_exec::run_prepared_proved_on::{closure#0}>, core::result::Result<!, tenferro_runtime::error::Error>> as core::iter::traits::iterator::Iterator>::try_fold<alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::Tensor>, alloc::vec::in_place_collect::write_in_place_with_drop<tenferro_tensor::types::Tensor>::{closure#0}, core::result::Result<alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::Tensor>, !>>::{closure#0}>::{closure#0}, core::ops::control_flow::ControlFlow<core::result::Result<alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::Tensor>, !>, alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::Tensor>>>` |
| +0.0037 | 0.09% | 0.00% | 66.5% | `./malloc/malloc.c:4875` | `malloc_consolidate` |
| +0.0037 | 0.09% | 0.00% | 66.6% | `extern/tenferro-rs/crates/tenferro-ad/src/eager.rs:5150` | `<tenferro_ad::eager::EagerTensor>::new_result_with_semantic` |
| +0.0037 | 0.09% | 0.00% | 66.7% | `extern/tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:404` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0037 | 0.09% | 0.00% | 66.8% | `extern/tenferro-rs/crates/tenferro-runtime/src/runtime/machinery/execution.rs:2480` | `tenferro_runtime::runtime::machinery::execution::validate_runtime_input_ingress` |
| +0.0037 | 0.09% | 0.00% | 66.9% | `rustc/library/core/src/ptr/mod.rs:574` | `<core::iter::adapters::map::Map<core::slice::iter::Iter<&tenferro_tensor::types::Tensor>, tenferro_ad::eager::record_eager_outputs_in_session::{closure#0}> as core::iter::traits::iterator::Iterator>::fold::<(), core::iter::traits::iterator::Iterator::for_each::call<tenferro_ad::eager::semantic::NodeOutputMeta, <alloc::vec::Vec<tenferro_ad::eager::semantic::NodeOutputMeta>>::extend_trusted<core::iter::adapters::map::Map<core::slice::iter::Iter<&tenferro_tensor::types::Tensor>, tenferro_ad::eager::record_eager_outputs_in_session::{closure#0}>>::{closure#0}>::{closure#0}>` |
| +0.0037 | 0.09% | 0.00% | 67.1% | `rustc/library/core/src/iter/range.rs:1103` | `<alloc::vec::Vec<core::option::Option<tenferro_tensor::types::TensorRead>> as alloc::vec::spec_from_iter_nested::SpecFromIterNested<core::option::Option<tenferro_tensor::types::TensorRead>, core::iter::adapters::map::Map<core::ops::range::Range<usize>, tenferro_ad::eager::variants::backward_by_variants::{closure#10}>>>::from_iter` |
| +0.0036 | 0.10% | 0.06% | 67.2% | `extern/tenferro-rs/crates/tenferro-tensor/src/types/typed/construct.rs:918` | `<tenferro_tensor::types::TypedTensor<f32>>::as_view` |
| +0.0036 | 0.12% | 0.12% | 67.3% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:485` | `__memmove_avx512_unaligned_erms` |
| +0.0035 | 0.12% | 0.13% | 67.4% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:392` | `__memmove_avx512_unaligned_erms` |
| +0.0035 | 0.09% | 0.03% | 67.5% | `extern/tenferro-rs/crates/tenferro-tensor/src/types/typed/construct.rs:892` | `<tenferro_tensor::types::TypedTensor<f32>>::as_view` |
| +0.0035 | 0.08% | 0.00% | 67.6% | `extern/tenferro-rs/crates/tenferro-tensor/src/types/erased/read_write.rs:508` | `<tenferro_tensor::types::TensorRead>::backend_family` |
| +0.0035 | 0.08% | 0.00% | 67.8% | `extern/tenferro-rs/crates/tenferro-ad/src/eager/variants.rs:0` | `tenferro_ad::eager::variants::backward_by_variants` |
| +0.0035 | 0.08% | 0.00% | 67.9% | `extern/tenferro-rs/crates/tenferro-runtime/src/runtime/contract/signature.rs:139` | `<tenferro_runtime::runtime::contract::signature::InputSignature>::matches_reads` |
| +0.0035 | 0.08% | 0.00% | 68.0% | `rustc/library/core/src/ptr/mut_ptr.rs:1055` | `<tenferro_ad::eager::EagerRuntime>::register_tracked_value` |
| +0.0035 | 0.08% | 0.00% | 68.1% | `rustc/library/core/src/hash/sip.rs:256` | `<core::hash::sip::Hasher<core::hash::sip::Sip13Rounds> as core::hash::Hasher>::write` |
| +0.0035 | 0.08% | 0.00% | 68.2% | `extern/tenferro-rs/crates/tenferro-runtime/src/runtime/contract/signature.rs:145` | `<tenferro_runtime::runtime::contract::signature::InputSignature>::matches_reads` |
| +0.0035 | 0.08% | 0.00% | 68.3% | `./malloc/malloc.c:4702` | `_int_free_merge_chunk` |
| +0.0035 | 0.08% | 0.00% | 68.4% | `extern/tenferro-rs/crates/tenferro-cpu/src/light_kernel.rs:336` | `tenferro_cpu::light_kernel::read_host_slice_and_offset::<f32>` |
| +0.0034 | 0.12% | 0.15% | 68.6% | `rustc/library/core/src/option.rs:0` | `tenferro_cpu::analytic::exp_read_with_pool` |
| +0.0034 | 0.11% | 0.10% | 68.7% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:484` | `__memmove_avx512_unaligned_erms` |
| +0.0033 | 0.15% | 0.26% | 68.8% | `./malloc/malloc.c:4505` | `_int_free` |
| +0.0033 | 0.08% | 0.00% | 68.9% | `rustc/library/alloc/src/collections/btree/node.rs:659` | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle` |
| +0.0033 | 0.08% | 0.00% | 69.0% | `extern/tenferro-rs/crates/tenferro-tensor/src/types/erased/read_write.rs:489` | `<tenferro_tensor::types::TensorRead>::backend_family` |
| +0.0033 | 0.08% | 0.00% | 69.1% | `extern/tenferro-rs/crates/tenferro-cpu/src/light_kernel.rs:1498` | `tenferro_cpu::light_kernel::exec_binary_zip::<f32, tenferro_cpu::light_kernel::MulF32>` |
| +0.0033 | 0.08% | 0.00% | 69.2% | `extern/tenferro-rs/crates/tenferro-ad/src/eager/variants.rs:922` | `tenferro_ad::eager::variants::backward_by_variants` |
| +0.0033 | 0.08% | 0.00% | 69.3% | `./malloc/malloc.c:4087` | `_int_malloc` |
| +0.0033 | 0.08% | 0.00% | 69.4% | `rustc/library/core/src/option.rs:1337` | `tenferro_runtime::runtime::machinery::execution::collect_outputs` |
| +0.0033 | 0.08% | 0.00% | 69.5% | `rustc/library/alloc/src/alloc.rs:335` | `<alloc::raw_vec::RawVecInner>::finish_grow` |
| +0.0033 | 0.08% | 0.00% | 69.6% | `rustc/library/alloc/src/vec/mod.rs:4097` | `<alloc::vec::Vec<tenferro_ad::eager::semantic::NodeOutputMeta> as alloc::vec::spec_from_iter::SpecFromIter<tenferro_ad::eager::semantic::NodeOutputMeta, core::iter::adapters::map::Map<core::slice::iter::Iter<&tenferro_tensor::types::Tensor>, tenferro_ad::eager::record_eager_outputs_in_session::{closure#0}>>>::from_iter` |
| +0.0033 | 0.08% | 0.00% | 69.7% | `rustc/library/core/src/hash/sip.rs:262` | `<core::hash::sip::Hasher<core::hash::sip::Sip13Rounds> as core::hash::Hasher>::write` |
| +0.0032 | 0.09% | 0.06% | 69.8% | `./malloc/malloc.c:4499` | `_int_free` |
| +0.0032 | 0.08% | 0.03% | 69.9% | `rustc/library/alloc/src/vec/spec_from_iter_nested.rs:50` | `<alloc::vec::Vec<tenferro_tensor::types::TensorRead> as alloc::vec::spec_from_iter_nested::SpecFromIterNested<tenferro_tensor::types::TensorRead, core::iter::adapters::map::Map<core::slice::iter::Iter<&tenferro_ad::eager::EagerTensor>, <tenferro_ad::eager::EagerTensor>::nary_op_in_session::{closure#5}::{closure#0}>>>::from_iter` |
| +0.0031 | 0.09% | 0.07% | 70.0% | `rustc/library/alloc/src/vec/spec_from_iter_nested.rs:62` | `<alloc::vec::Vec<tenferro_tensor::types::TensorRead> as alloc::vec::spec_from_iter_nested::SpecFromIterNested<tenferro_tensor::types::TensorRead, core::iter::adapters::map::Map<core::slice::iter::Iter<&tenferro_ad::eager::EagerTensor>, <tenferro_ad::eager::EagerTensor>::nary_op_in_session::{closure#5}::{closure#0}>>>::from_iter` |
| +0.0031 | 0.15% | 0.28% | 70.1% | `rustc/library/core/src/slice/iter/macros.rs:180` | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| +0.0031 | 0.08% | 0.02% | 70.2% | `./malloc/malloc.c:4355` | `_int_malloc` |
| +0.0031 | 0.07% | 0.00% | 70.3% | `extern/tenferro-rs/crates/tenferro-core-ops/src/catalog.rs:242` | `<tenferro_ops::std_tensor_op::StdTensorOp as core::clone::Clone>::clone` |
| +0.0031 | 0.07% | 0.00% | 70.4% | `./malloc/malloc.c:4161` | `_int_malloc` |
| +0.0031 | 0.07% | 0.00% | 70.5% | `rustc/library/alloc/src/vec/into_iter.rs:399` | `<alloc::vec::into_iter::IntoIter<core::option::Option<tenferro_tensor::types::TensorRead>> as core::iter::traits::iterator::Iterator>::try_fold::<alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>, <core::iter::adapters::enumerate::Enumerate<_> as core::iter::traits::iterator::Iterator>::try_fold::enumerate<core::option::Option<tenferro_tensor::types::TensorRead>, alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>, core::ops::control_flow::ControlFlow<core::result::Result<alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>, !>, alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>>, core::iter::adapters::map::map_try_fold<(usize, core::option::Option<tenferro_tensor::types::TensorRead>), core::result::Result<tenferro_tensor::types::TensorRead, tenferro_runtime::error::Error>, alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>, core::ops::control_flow::ControlFlow<core::result::Result<alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>, !>, alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>>, tenferro_ad::eager::variants::backward_by_variants::{closure#12}, <core::iter::adapters::GenericShunt<core::iter::adapters::map::Map<core::iter::adapters::enumerate::Enumerate<alloc::vec::into_iter::IntoIter<core::option::Option<tenferro_tensor::types::TensorRead>>>, tenferro_ad::eager::variants::backward_by_variants::{closure#12}>, core::result::Result<!, tenferro_runtime::error::Error>> as core::iter::traits::iterator::Iterator>::try_fold<alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>, alloc::vec::in_place_collect::write_in_place_with_drop<tenferro_tensor::types::TensorRead>::{closure#0}, core::result::Result<alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>, !>>::{closure#0}>::{closure#0}>::{closure#0}, core::ops::control_flow::ControlFlow<core::result::Result<alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>, !>, alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>>>` |
| +0.0031 | 0.07% | 0.00% | 70.6% | `extern/tenferro-rs/crates/tenferro-tensor/src/types/typed/construct.rs:886` | `<tenferro_tensor::types::TypedTensor<f32>>::backend_family` |
| +0.0031 | 0.07% | 0.00% | 70.7% | `extern/tenferro-rs/crates/tenferro-cpu-basic/src/pooled_uninit_output.rs:161` | `<tenferro_cpu_basic::pooled_uninit_output::PooledUninitOutput<f32>>::new_prevalidated` |
| +0.0031 | 0.07% | 0.00% | 70.8% | `./malloc/malloc.c:4640` | `_int_free` |
| +0.0031 | 0.07% | 0.00% | 70.9% | `extern/tenferro-rs/crates/tenferro-tensor/src/types/typed/view_ref.rs:537` | `<tenferro_tensor::types::TensorRead>::backend_family` |
| +0.0031 | 0.07% | 0.00% | 71.0% | `/cargo/registry/25cdd57fae9f0462/hashbrown-0.17.1/src/raw.rs:0` | `<hashbrown::raw::RawTable<(usize, usize)>>::reserve_rehash::<hashbrown::map::make_hasher<usize, usize, std::hash::random::RandomState>::{closure#0}>` |
| +0.0031 | 0.07% | 0.00% | 71.1% | `cargo/computegraph-0.1.0/src/types.rs:28` | `<tenferro_ad::eager::EagerRuntime>::register_tracked_value` |
| +0.0031 | 0.07% | 0.00% | 71.2% | `./malloc/malloc.c:4080` | `_int_malloc` |
| +0.0031 | 0.07% | 0.00% | 71.3% | `rustc/library/alloc/src/vec/in_place_collect.rs:245` | `core::iter::adapters::try_process::<core::iter::adapters::map::Map<alloc::vec::into_iter::IntoIter<tenferro_runtime::runtime::machinery::engine::Output>, tenferro_ad::eager_exec::run_prepared_proved_on::{closure#0}>, tenferro_tensor::types::Tensor, core::result::Result<!, tenferro_runtime::error::Error>, <core::result::Result<alloc::vec::Vec<tenferro_tensor::types::Tensor>, tenferro_runtime::error::Error> as core::iter::traits::collect::FromIterator<core::result::Result<tenferro_tensor::types::Tensor, tenferro_runtime::error::Error>>>::from_iter<core::iter::adapters::map::Map<alloc::vec::into_iter::IntoIter<tenferro_runtime::runtime::machinery::engine::Output>, tenferro_ad::eager_exec::run_prepared_proved_on::{closure#0}>>::{closure#0}, alloc::vec::Vec<tenferro_tensor::types::Tensor>>` |
| +0.0030 | 0.08% | 0.04% | 71.4% | `rustc/library/alloc/src/sync.rs:2570` | `<tenferro_tensor::types::HostData<f32> as core::ops::drop::Drop>::drop` |
| +0.0030 | 0.08% | 0.03% | 71.5% | `./malloc/malloc.c:3373` | `cfree@GLIBC_2.2.5` |
| +0.0029 | 0.07% | 0.00% | 71.6% | `rustc/library/core/src/iter/adapters/mod.rs:152` | `core::iter::adapters::try_process::<core::iter::adapters::map::Map<core::iter::adapters::enumerate::Enumerate<alloc::vec::into_iter::IntoIter<core::option::Option<tenferro_tensor::types::TensorRead>>>, tenferro_ad::eager::variants::backward_by_variants::{closure#12}>, tenferro_tensor::types::TensorRead, core::result::Result<!, tenferro_runtime::error::Error>, <core::result::Result<alloc::vec::Vec<tenferro_tensor::types::TensorRead>, tenferro_runtime::error::Error> as core::iter::traits::collect::FromIterator<core::result::Result<tenferro_tensor::types::TensorRead, tenferro_runtime::error::Error>>>::from_iter<core::iter::adapters::map::Map<core::iter::adapters::enumerate::Enumerate<alloc::vec::into_iter::IntoIter<core::option::Option<tenferro_tensor::types::TensorRead>>>, tenferro_ad::eager::variants::backward_by_variants::{closure#12}>>::{closure#0}, alloc::vec::Vec<tenferro_tensor::types::TensorRead>>` |
| +0.0029 | 0.07% | 0.00% | 71.7% | `rustc/library/alloc/src/raw_vec/mod.rs:466` | `<alloc::raw_vec::RawVecInner>::try_allocate_in` |
| +0.0029 | 0.07% | 0.00% | 71.8% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:660` | `__memmove_avx512_unaligned_erms` |
| +0.0029 | 0.07% | 0.00% | 71.9% | `extern/tenferro-rs/crates/tenferro-cpu/src/light_kernel.rs:1455` | `tenferro_cpu::light_kernel::exec_binary_zip::<f32, tenferro_cpu::light_kernel::MulF32>` |
| +0.0029 | 0.07% | 0.00% | 72.0% | `extern/tenferro-rs/crates/tenferro-runtime/src/runtime/machinery/execution.rs:1319` | `<tenferro_runtime::runtime::machinery::execution::RunSlots>::initialize` |
| +0.0029 | 0.07% | 0.00% | 72.1% | `./malloc/malloc.c:4085` | `_int_malloc` |
| +0.0029 | 0.07% | 0.00% | 72.2% | `./malloc/malloc.c:1792` | `_int_free` |
| +0.0029 | 0.07% | 0.00% | 72.3% | `rustc/library/core/src/num/uint_macros.rs:2758` | `<tenferro_ad::eager::variants::VariantKey as core::hash::Hash>::hash::<hashbrown::hasher::DefaultHasher>` |
| +0.0029 | 0.07% | 0.00% | 72.4% | `./malloc/malloc.c:4179` | `_int_malloc` |
| +0.0029 | 0.07% | 0.00% | 72.5% | `./malloc/malloc.c:4059` | `_int_malloc` |
| +0.0028 | 0.09% | 0.08% | 72.6% | `extern/tenferro-rs/crates/tenferro-tensor/src/types/typed/construct.rs:881` | `<tenferro_tensor::types::TypedTensor<f32>>::as_view` |
| +0.0028 | 0.07% | 0.03% | 72.7% | `extern/tenferro-rs/crates/tenferro-cpu-basic/src/pooled_uninit_output.rs:216` | `<tenferro_cpu_basic::pooled_uninit_output::PooledUninitOutput<f32>>::as_uninit_view_mut` |
| +0.0028 | 0.07% | 0.03% | 72.8% | `extern/tenferro-rs/crates/tenferro-cpu-basic/src/buffer_pool.rs:760` | `<tenferro_cpu_basic::buffer_pool::PoolState>::enforce_retention_limit` |
| +0.0028 | 0.24% | 0.67% | 72.8% | `./malloc/malloc.c:3398` | `cfree@GLIBC_2.2.5` |
| +0.0027 | 0.15% | 0.33% | 72.9% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:377` | `__memmove_avx512_unaligned_erms` |
| +0.0027 | 0.09% | 0.11% | 73.0% | `./malloc/malloc.c:3318` | `malloc` |
| +0.0027 | 0.07% | 0.02% | 73.1% | `rustc/library/core/src/option.rs:767` | `tenferro_ad::eager::residuals::finish_residuals` |
| +0.0026 | 0.06% | 0.00% | 73.2% | `extern/tenferro-rs/crates/tenferro-runtime/src/exec.rs:472` | `tenferro_runtime::exec::initialize_exec_slots_in::<core::iter::adapters::map::Map<core::iter::adapters::cloned::Cloned<core::slice::iter::Iter<tenferro_tensor::types::TensorRead>>, tenferro_runtime::exec::ExecSlot::Read>>` |
| +0.0026 | 0.06% | 0.00% | 73.3% | `./malloc/malloc.c:4128` | `_int_malloc` |
| +0.0026 | 0.06% | 0.00% | 73.4% | `./malloc/malloc.c:4606` | `_int_free` |
| +0.0026 | 0.06% | 0.00% | 73.5% | `./malloc/malloc.c:4098` | `_int_malloc` |
| +0.0026 | 0.06% | 0.00% | 73.5% | `./malloc/malloc.c:4192` | `_int_malloc` |
| +0.0026 | 0.06% | 0.00% | 73.6% | `rustc/library/core/src/option.rs:1165` | `tenferro_runtime::exec::initialize_exec_slots_in::<core::iter::adapters::map::Map<core::iter::adapters::cloned::Cloned<core::slice::iter::Iter<tenferro_tensor::types::TensorRead>>, tenferro_runtime::exec::ExecSlot::Read>>` |
| +0.0026 | 0.06% | 0.00% | 73.7% | `./malloc/malloc.c:4224` | `_int_malloc` |
| +0.0026 | 0.06% | 0.00% | 73.8% | `extern/tenferro-rs/crates/tenferro-ad/src/eager/residuals.rs:84` | `tenferro_ad::eager::residuals::finish_residuals` |
| +0.0026 | 0.06% | 0.00% | 73.9% | `extern/tenferro-rs/crates/tenferro-cpu-basic/src/pooled_uninit_output.rs:170` | `<tenferro_cpu_basic::pooled_uninit_output::PooledUninitOutput<f32>>::new_prevalidated` |
| +0.0026 | 0.06% | 0.00% | 74.0% | `extern/tenferro-rs/crates/tenferro-ad/src/eager.rs:5948` | `<hashbrown::map::HashMap<computegraph::types::ValueKey<tenferro_ops::std_tensor_op::StdTensorOp>, tenferro_ad::eager::ValueRegistryEntry, core::hash::BuildHasherDefault<tenferro_ad::eager::FingerprintHasher>>>::retain::<tenferro_ad::eager::prune_dead_entries::{closure#1}>` |
| +0.0026 | 0.06% | 0.00% | 74.1% | `extern/tenferro-rs/crates/tenferro-runtime/src/runtime/contract/signature.rs:160` | `<tenferro_runtime::runtime::contract::signature::InputSignature>::matches_reads` |
| +0.0026 | 0.06% | 0.00% | 74.2% | `extern/tenferro-rs/crates/tenferro-tensor-core/src/rank.rs:233` | `<tenferro_tensor::types::TypedTensor<f32>>::backend_family` |
| +0.0026 | 0.06% | 0.00% | 74.2% | `/cargo/registry/25cdd57fae9f0462/hashbrown-0.17.1/src/control/bitmask.rs:40` | `<hashbrown::map::HashMap<computegraph::types::ValueKey<tenferro_ops::std_tensor_op::StdTensorOp>, tenferro_ad::eager::ValueRegistryEntry, core::hash::BuildHasherDefault<tenferro_ad::eager::FingerprintHasher>>>::retain::<tenferro_ad::eager::prune_dead_entries::{closure#1}>` |
| +0.0026 | 0.06% | 0.00% | 74.3% | `rustc/library/std/src/sync/once.rs:227` | `<std::sync::once_lock::OnceLock<alloc::vec::Vec<tenferro_ad::eager::residuals::SavedValue>>>::initialize::<<std::sync::once_lock::OnceLock<alloc::vec::Vec<tenferro_ad::eager::residuals::SavedValue>>>::get_or_init<<std::sync::once_lock::OnceLock<alloc::vec::Vec<tenferro_ad::eager::residuals::SavedValue>>>::try_insert::{closure#0}>::{closure#0}, !>` |
| +0.0026 | 0.06% | 0.00% | 74.4% | `rustc/library/alloc/src/vec/into_iter.rs:0` | `<alloc::vec::into_iter::IntoIter<tenferro_runtime::runtime::machinery::engine::Output> as core::iter::traits::iterator::Iterator>::try_fold::<alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::Tensor>, core::iter::adapters::map::map_try_fold<tenferro_runtime::runtime::machinery::engine::Output, core::result::Result<tenferro_tensor::types::Tensor, tenferro_runtime::error::Error>, alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::Tensor>, core::ops::control_flow::ControlFlow<core::result::Result<alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::Tensor>, !>, alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::Tensor>>, tenferro_ad::eager_exec::run_prepared_proved_on::{closure#0}, <core::iter::adapters::GenericShunt<core::iter::adapters::map::Map<alloc::vec::into_iter::IntoIter<tenferro_runtime::runtime::machinery::engine::Output>, tenferro_ad::eager_exec::run_prepared_proved_on::{closure#0}>, core::result::Result<!, tenferro_runtime::error::Error>> as core::iter::traits::iterator::Iterator>::try_fold<alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::Tensor>, alloc::vec::in_place_collect::write_in_place_with_drop<tenferro_tensor::types::Tensor>::{closure#0}, core::result::Result<alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::Tensor>, !>>::{closure#0}>::{closure#0}, core::ops::control_flow::ControlFlow<core::result::Result<alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::Tensor>, !>, alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::Tensor>>>` |
| +0.0026 | 0.08% | 0.08% | 74.5% | `cargo/tinyvec-1.13.3/src/tinyvec.rs:0` | `<tenferro_tensor::types::TypedTensor<num_complex::Complex<f64>>>::physical_layout` |
| +0.0026 | 0.09% | 0.12% | 74.6% | `rustc/library/core/src/sync/atomic.rs:4354` | `<tenferro_ad::eager::EagerTensor>::new_untracked_value_record` |
| +0.0025 | 0.07% | 0.05% | 74.7% | `extern/tenferro-rs/crates/tenferro-tensor/src/types/erased/tensor.rs:914` | `tenferro_runtime::runtime::contract::signature::read_alignment_log2` |
| +0.0025 | 0.06% | 0.02% | 74.7% | `./malloc/malloc.c:3329` | `malloc` |
| +0.0024 | 0.10% | 0.17% | 74.8% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:387` | `__memmove_avx512_unaligned_erms` |
| +0.0024 | 0.06% | 0.00% | 74.9% | `extern/tenferro-rs/crates/tenferro-ad/src/eager/variants.rs:1086` | `tenferro_ad::eager::variants::backward_by_variants` |
| +0.0024 | 0.06% | 0.00% | 75.0% | `extern/tenferro-rs/crates/tenferro-ad/src/eager.rs:5154` | `<tenferro_ad::eager::EagerTensor>::new_result_with_semantic` |
| +0.0024 | 0.06% | 0.00% | 75.1% | `./malloc/malloc.c:4058` | `_int_malloc` |
| +0.0024 | 0.06% | 0.00% | 75.1% | `extern/tenferro-rs/crates/tenferro-runtime/src/runtime/machinery/execution.rs:1349` | `<tenferro_runtime::runtime::machinery::execution::RunSlots>::publish_command` |
| +0.0024 | 0.06% | 0.00% | 75.2% | `extern/tenferro-rs/crates/tenferro-ad/src/eager.rs:5202` | `<tenferro_ad::eager::EagerTensor>::from_parts` |
| +0.0024 | 0.06% | 0.00% | 75.3% | `extern/tenferro-rs/crates/tenferro-ad/src/eager/variants.rs:1135` | `tenferro_ad::eager::variants::backward_by_variants` |
| +0.0024 | 0.06% | 0.00% | 75.4% | `cargo/foldhash-0.2.0/src/fast.rs:0` | `<tenferro_ad::eager::variants::VariantKey as core::hash::Hash>::hash::<hashbrown::hasher::DefaultHasher>` |
| +0.0024 | 0.06% | 0.00% | 75.5% | `./malloc/malloc.c:4074` | `_int_malloc` |
| +0.0024 | 0.06% | 0.00% | 75.5% | `./malloc/malloc.c:4561` | `_int_free` |
| +0.0024 | 0.06% | 0.00% | 75.6% | `./malloc/malloc.c:4084` | `_int_malloc` |
| +0.0024 | 0.06% | 0.00% | 75.7% | `extern/tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:408` | `tenferro_ad::eager::profile_eager_op_section::<core::result::Result<tenferro_ad::eager::EagerTensor, tenferro_runtime::error::Error>, <tenferro_ad::eager::EagerTensor>::nary_op_in_session::{closure#9}>` |
| +0.0024 | 0.06% | 0.00% | 75.8% | `rustc/library/alloc/src/vec/into_iter.rs:624` | `<alloc::vec::into_iter::IntoIter<tenferro_tensor::types::Tensor> as core::ops::drop::Drop>::drop` |
| +0.0024 | 0.06% | 0.00% | 75.9% | `./malloc/malloc.c:4456` | `_int_malloc` |
| +0.0024 | 0.06% | 0.00% | 75.9% | `./malloc/malloc.c:4334` | `_int_malloc` |
| +0.0024 | 0.06% | 0.00% | 76.0% | `./malloc/malloc.c:4339` | `_int_malloc` |
| +0.0024 | 0.06% | 0.00% | 76.1% | `extern/tenferro-rs/crates/tenferro-ad/src/eager/residuals.rs:86` | `tenferro_ad::eager::residuals::finish_residuals` |
| +0.0024 | 0.06% | 0.00% | 76.2% | `rustc/library/std/src/hash/random.rs:84` | `<std::hash::random::RandomState as core::hash::BuildHasher>::hash_one::<&usize>` |
| +0.0024 | 0.06% | 0.00% | 76.3% | `rustc/library/alloc/src/sync.rs:2246` | `<alloc::sync::Arc<tenferro_ad::eager::residuals::ResidualNode>>::drop_slow` |
| +0.0024 | 0.06% | 0.00% | 76.3% | `extern/tenferro-rs/crates/tenferro-runtime/src/runtime/machinery/execution.rs:711` | `<tenferro_runtime::runtime::machinery::execution::EngineSet>::index_of` |
| +0.0024 | 0.34% | 1.08% | 76.4% | `cargo/tinyvec-1.13.3/src/tinyvec.rs:132` | `<tenferro_tensor::types::TypedTensor<num_complex::Complex<f64>>>::physical_layout` |
| +0.0024 | 0.07% | 0.06% | 76.5% | `./malloc/malloc.c:3313` | `malloc` |
| +0.0024 | 0.09% | 0.12% | 76.6% | `cargo/tinyvec-1.13.3/src/tinyvec.rs:571` | `<tinyvec::tinyvec::TinyVec<[usize; 8]>>::reserve` |
| +0.0023 | 0.16% | 0.39% | 76.7% | `extern/tenferro-rs/crates/tenferro-tensor/src/types/typed/construct.rs:1228` | `<tenferro_tensor::types::TypedTensor<f32>>::from_vec_col_major_with_recycler::<tinyvec::tinyvec::TinyVec<[usize; 8]>>` |
| +0.0023 | 0.07% | 0.05% | 76.7% | `./malloc/malloc.c:3316` | `malloc` |
| +0.0023 | 0.06% | 0.03% | 76.8% | `rustc/library/alloc/src/sync.rs:2554` | `tenferro_ad::eager::variants::backward_by_variants` |
| +0.0023 | 0.08% | 0.09% | 76.9% | `./malloc/malloc.c:4506` | `_int_free` |
| +0.0022 | 0.05% | 0.00% | 77.0% | `./malloc/malloc.c:4865` | `malloc_consolidate` |
| +0.0022 | 0.05% | 0.00% | 77.0% | `extern/tenferro-rs/crates/tenferro-tensor/src/types/erased/read_write.rs:449` | `tenferro_cpu::runtime_adapter::runtime_engine_registration_with_id::{closure#2}` |
| +0.0022 | 0.05% | 0.00% | 77.1% | `./malloc/malloc.c:4077` | `_int_malloc` |
| +0.0022 | 0.05% | 0.00% | 77.2% | `extern/tenferro-rs/crates/tenferro-ad/src/eager/variants.rs:1123` | `tenferro_ad::eager::variants::backward_by_variants` |
| +0.0022 | 0.05% | 0.00% | 77.2% | `./malloc/malloc.c:4180` | `_int_malloc` |
| +0.0022 | 0.05% | 0.00% | 77.3% | `./malloc/malloc.c:4269` | `_int_malloc` |
| +0.0022 | 0.05% | 0.00% | 77.4% | `./malloc/malloc.c:4132` | `_int_malloc` |
| +0.0022 | 0.05% | 0.00% | 77.5% | `extern/tenferro-rs/crates/tenferro-cpu/src/light_kernel.rs:321` | `tenferro_cpu::light_kernel::read_host_slice_and_offset::<f32>` |
| +0.0022 | 0.05% | 0.00% | 77.5% | `/cargo/registry/25cdd57fae9f0462/hashbrown-0.17.1/src/control/tag.rs:47` | `tenferro_ad::eager::variants::post_order` |
| +0.0022 | 0.05% | 0.00% | 77.6% | `extern/tenferro-rs/crates/tenferro-ad/src/eager/variants.rs:1070` | `tenferro_ad::eager::variants::backward_by_variants` |
| +0.0022 | 0.05% | 0.00% | 77.7% | `extern/tenferro-rs/crates/tenferro-ad/src/eager/variants.rs:1169` | `tenferro_ad::eager::variants::backward_by_variants` |
| +0.0022 | 0.05% | 0.00% | 77.8% | `/cargo/registry/25cdd57fae9f0462/hashbrown-0.17.1/src/raw.rs:90` | `<hashbrown::map::HashMap<computegraph::types::ValueKey<tenferro_ops::std_tensor_op::StdTensorOp>, tenferro_ad::eager::ValueRegistryEntry, core::hash::BuildHasherDefault<tenferro_ad::eager::FingerprintHasher>>>::rustc_entry` |
| +0.0022 | 0.05% | 0.00% | 77.8% | `./malloc/malloc.c:4115` | `_int_malloc` |
| +0.0022 | 0.44% | 1.50% | 77.9% | `rustc/library/core/src/result.rs:966` | `tenferro_tensor::types::typed::construct::try_typed_tensor_from_vec_col_major::<f32, tenferro_tensor_core::rank::DynRank, tinyvec::tinyvec::TinyVec<[usize; 8]>>` |
| +0.0022 | 0.07% | 0.08% | 78.0% | `extern/tenferro-rs/crates/tenferro-tensor/src/types.rs:777` | `tenferro_tensor::types::erased::tensor::tensor_layout` |
| +0.0022 | 0.06% | 0.03% | 78.1% | `rustc/library/std/src/panicking.rs:0` | `std::panicking::catch_unwind::do_call::<core::panic::unwind_safe::AssertUnwindSafe<tenferro_runtime::runtime::machinery::execution::execute_light::{closure#1}>, core::result::Result<(), tenferro_runtime::error::Error>>` |
| +0.0022 | 0.08% | 0.10% | 78.1% | `extern/tenferro-rs/crates/tenferro-cpu-basic/src/pooled_uninit_output.rs:353` | `<tenferro_cpu_basic::pooled_uninit_output::PooledUninitOutput<f32>>::finish::<tenferro_tensor_core::rank::DynRank>` |
| +0.0021 | 0.06% | 0.05% | 78.2% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:464` | `__memmove_avx512_unaligned_erms` |
| +0.0021 | 0.06% | 0.03% | 78.3% | `extern/tenferro-rs/crates/tenferro-cpu-basic/src/buffer_pool.rs:405` | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle` |
| +0.0021 | 0.10% | 0.19% | 78.3% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:255` | `__memmove_avx512_unaligned_erms` |
| +0.0020 | 0.07% | 0.09% | 78.4% | `extern/tenferro-rs/crates/tenferro-ad/src/eager.rs:5540` | `<core::iter::adapters::map::Map<core::slice::iter::Iter<&tenferro_ad::eager::EagerTensor>, <tenferro_ad::eager::EagerTensor>::nary_op_in_session::{closure#2}::{closure#0}> as core::iter::traits::iterator::Iterator>::fold::<(), core::iter::traits::iterator::Iterator::for_each::call<tenferro_tensor::types::TensorRead, <alloc::vec::Vec<tenferro_tensor::types::TensorRead>>::extend_trusted<core::iter::adapters::map::Map<core::slice::iter::Iter<&tenferro_ad::eager::EagerTensor>, <tenferro_ad::eager::EagerTensor>::nary_op_in_session::{closure#2}::{closure#0}>>::{closure#0}>::{closure#0}>` |
| +0.0020 | 0.07% | 0.09% | 78.5% | `cargo/tinyvec-1.13.3/src/tinyvec.rs:1581` | `<tinyvec::tinyvec::TinyVec<[usize; 8]> as core::iter::traits::collect::FromIterator<usize>>::from_iter::<core::iter::adapters::copied::Copied<core::slice::iter::Iter<usize>>>` |
| +0.0020 | 0.09% | 0.17% | 78.5% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:265` | `__memmove_avx512_unaligned_erms` |
| +0.0020 | 0.09% | 0.17% | 78.6% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:386` | `__memmove_avx512_unaligned_erms` |
| +0.0020 | 0.05% | 0.00% | 78.7% | `./malloc/malloc.c:4225` | `_int_malloc` |
| +0.0020 | 0.05% | 0.00% | 78.7% | `./malloc/malloc.c:1985` | `_int_malloc` |
| +0.0020 | 0.05% | 0.00% | 78.8% | `extern/tenferro-rs/crates/tenferro-runtime/src/runtime/machinery/execution.rs:1092` | `tenferro_runtime::runtime::machinery::execution::execute_light_instruction` |
| +0.0020 | 0.05% | 0.00% | 78.9% | `extern/tenferro-rs/crates/tenferro-tensor/src/types/typed/view_ref.rs:0` | `<tenferro_tensor::types::TensorRead>::backend_family` |
| +0.0020 | 0.05% | 0.00% | 78.9% | `./malloc/malloc.c:4574` | `_int_free` |
| +0.0020 | 0.05% | 0.00% | 79.0% | `rustc/library/core/src/hash/sip.rs:233` | `<std::hash::random::RandomState as core::hash::BuildHasher>::hash_one::<&(usize, u8)>` |
| +0.0020 | 0.05% | 0.00% | 79.1% | `extern/tenferro-rs/crates/tenferro-runtime/src/runtime/machinery/engine.rs:361` | `<tenferro_runtime::runtime::machinery::engine::Output>::into_tensor` |
| +0.0020 | 0.05% | 0.00% | 79.1% | `./malloc/malloc.c:4213` | `_int_malloc` |
| +0.0020 | 0.05% | 0.00% | 79.2% | `extern/tenferro-rs/crates/tenferro-runtime/src/runtime/machinery/execution.rs:2457` | `tenferro_runtime::runtime::machinery::execution::validate_runtime_input_ingress` |
| +0.0020 | 0.05% | 0.00% | 79.3% | `rustc/library/core/src/hash/mod.rs:695` | `<std::hash::random::RandomState as core::hash::BuildHasher>::hash_one::<&usize>` |
| +0.0020 | 0.13% | 0.32% | 79.3% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:256` | `__memmove_avx512_unaligned_erms` |
| +0.0020 | 0.24% | 0.72% | 79.4% | `rustc/library/alloc/src/sync.rs:447` | `<tenferro_ad::eager::EagerTensor>::new_untracked_value_record` |
| +0.0020 | 0.14% | 0.37% | 79.5% | `cargo/tinyvec-1.13.3/src/arrayvec.rs:0` | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| +0.0020 | 0.07% | 0.10% | 79.5% | `cargo/tinyvec-1.13.3/src/arrayvec.rs:628` | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| +0.0019 | 0.09% | 0.18% | 79.6% | `rustc/library/core/src/sync/atomic.rs:4408` | `<f32 as tenferro_cpu_basic::buffer_pool::private::Sealed>::pool_acquire_uninit_tracked` |
| +0.0019 | 0.07% | 0.09% | 79.7% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:396` | `__memmove_avx512_unaligned_erms` |
| +0.0019 | 0.13% | 0.31% | 79.7% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:378` | `__memmove_avx512_unaligned_erms` |
| +0.0019 | 0.05% | 0.02% | 79.8% | `rustc/library/core/src/iter/traits/iterator.rs:0` | `tenferro_ad::eager::variants::backward_by_variants` |
| +0.0019 | 0.05% | 0.02% | 79.8% | `[k] 0xffffffff9b4f79b0` | `[k] 0xffffffff9b4f79b0` |
| +0.0019 | 0.05% | 0.02% | 79.9% | `rustc/library/core/src/result.rs:1617` | `<tenferro_tensor::types::TypedTensor<num_complex::Complex<f64>>>::physical_layout` |
| +0.0019 | 0.05% | 0.02% | 80.0% | `rustc/library/core/src/iter/adapters/enumerate.rs:82` | `tenferro_ad::eager::residuals::finish_residuals` |
| +0.0018 | 0.04% | 0.00% | 80.0% | `./malloc/malloc.c:4673` | `_int_free_merge_chunk` |

File:line rows shown: 356; positive 2.9322 µs, negative -0.2262 µs.

Top negative file:line offsets:

| delta µs | share A | share B | file:line | dominant function |
|---:|---:|---:|---|---|
| -0.0081 | 0.07% | 1.02% | `extern/tenferro-rs/crates/tenferro-cpu/src/exec_session.rs:225` | `<tenferro_cpu::engine::CpuEngine as tenferro_tensor::backend::TensorAnalytic>::exp_read` |
| -0.0064 | 0.30% | 1.75% | `rustc/library/core/src/result.rs:1490` | `<tenferro_runtime::checkpoint::RetainedValue>::tensor_read` |
| -0.0052 | 0.16% | 1.11% | `extern/tenferro-rs/crates/tenferro-ad/src/eager_exec.rs:371` | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_in_session` |
| -0.0044 | 0.00% | 0.41% | `extern/tenferro-rs/crates/tenferro-ad/src/eager.rs:5278` | `<tenferro_ad::eager::EagerTensor>::new_untracked_value_record` |
| -0.0042 | 0.04% | 0.54% | `extern/tenferro-rs/crates/tenferro-cpu-basic/src/pooled_uninit_output.rs:97` | `<tenferro_cpu_basic::pooled_uninit_output::PooledUninitOutput<f32>>::new::<&[usize]>` |
| -0.0038 | 0.00% | 0.36% | `extern/tenferro-rs/crates/tenferro-ad/src/eager.rs:212` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |

### tracked_bwd_t8 − untracked_t8: 4.806 − 1.297 = **3.509 µs**

**By named function** (positive contributors until cumulative ≥80% of the gap; dominant file:line shown):

| delta µs | share A | share B | cum / gap | function | dominant file:line |
|---:|---:|---:|---:|---|---|
| +0.3477 | 7.23% | 0.00% | 9.9% | `malloc_consolidate` | `./malloc/malloc.c:4855` |
| +0.3366 | 7.02% | 0.04% | 19.5% | `_int_malloc` | `./malloc/malloc.c:4221` |
| +0.2749 | 8.85% | 11.61% | 27.3% | `__memmove_avx512_unaligned_erms` | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:489` |
| +0.1920 | 4.00% | 0.00% | 32.8% | `unlink_chunk.isra.0` | `./malloc/malloc.c:1610` |
| +0.1636 | 4.62% | 4.52% | 37.5% | `_int_free` | `./malloc/malloc.c:4658` |
| +0.1453 | 3.25% | 0.84% | 41.6% | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle` | `rustc/library/alloc/src/collections/btree/map.rs:1516` |
| +0.1377 | 2.86% | 0.00% | 45.5% | `tenferro_ad::eager::variants::backward_by_variants` | `rustc/library/alloc/src/raw_vec/mod.rs:453` |
| +0.1071 | 3.12% | 3.30% | 48.6% | `[k] 0xffffffff9b200080` | `[k] 0xffffffff9b200080` |
| +0.0987 | 2.05% | 0.00% | 51.4% | `core::ptr::drop_glue::<tenferro_ad::eager::residuals::ResidualNode>` | `rustc/library/alloc/src/sync.rs:2986` |
| +0.0833 | 2.23% | 1.85% | 53.8% | `cfree@GLIBC_2.2.5` | `./malloc/malloc.c:3359` |
| +0.0797 | 2.06% | 1.50% | 56.0% | `malloc` | `./malloc/malloc.c:3334` |
| +0.0603 | 1.26% | 0.00% | 57.8% | `<hashbrown::map::HashMap<computegraph::types::ValueKey<tenferro_ops::std_tensor_op::StdTensorOp>, tenferro_ad::eager::ValueRegistryEntry, core::hash::BuildHasherDefault<tenferro_ad::eager::FingerprintHasher>>>::retain::<tenferro_ad::eager::prune_dead_entries::{closure#1}>` | `rustc/library/core/src/ptr/mod.rs:0` |
| +0.0532 | 2.04% | 3.45% | 59.3% | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` | `cargo/tinyvec-1.13.3/src/tinyvec.rs:154` |
| +0.0496 | 1.03% | 0.00% | 60.7% | `<tenferro_runtime::runtime::contract::signature::InputSignature>::matches_reads` | `extern/tenferro-rs/crates/tenferro-runtime/src/runtime/contract/signature.rs:160` |
| +0.0493 | 1.03% | 0.00% | 62.1% | `_int_free_merge_chunk` | `./malloc/malloc.c:4733` |
| +0.0481 | 1.00% | 0.00% | 63.5% | `tenferro_runtime::runtime::machinery::execution::collect_outputs` | `extern/tenferro-rs/crates/tenferro-runtime/src/runtime/machinery/execution.rs:1210` |
| +0.0481 | 1.00% | 0.00% | 64.8% | `tenferro_ad::eager::record_eager_outputs_inner` | `rustc/library/alloc/src/sync.rs:447` |
| +0.0467 | 0.97% | 0.00% | 66.2% | `<tenferro_ad::eager::EagerTensor>::from_parts` | `rustc/library/alloc/src/boxed.rs:305` |
| +0.0460 | 0.96% | 0.00% | 67.5% | `<core::hash::sip::Hasher<core::hash::sip::Sip13Rounds> as core::hash::Hasher>::write` | `rustc/library/core/src/hash/sip.rs:0` |
| +0.0453 | 0.94% | 0.00% | 68.8% | `tenferro_cpu::light_kernel::exec_binary_zip::<f32, tenferro_cpu::light_kernel::MulF32>` | `cargo/tinyvec-1.13.3/src/tinyvec.rs:132` |
| +0.0431 | 0.90% | 0.00% | 70.0% | `<std::hash::random::RandomState as core::hash::BuildHasher>::hash_one::<&usize>` | `rustc/library/core/src/intrinsics/mod.rs:2142` |
| +0.0421 | 0.88% | 0.00% | 71.2% | `<alloc::sync::Arc<tenferro_ad::eager::residuals::ResidualNode>>::drop_slow` | `rustc/library/alloc/src/sync.rs:2240` |
| +0.0412 | 0.86% | 0.00% | 72.4% | `<tenferro_tensor::types::TypedTensor<f32>>::backend_family` | `rustc/library/core/src/result.rs:1618` |
| +0.0362 | 0.75% | 0.00% | 73.4% | `<std::hash::random::RandomState as core::hash::BuildHasher>::hash_one::<&(usize, u8)>` | `rustc/library/core/src/intrinsics/mod.rs:2142` |
| +0.0357 | 0.83% | 0.31% | 74.4% | `<tenferro_tensor::memory::Placement as core::clone::Clone>::clone` | `extern/tenferro-rs/crates/tenferro-tensor/src/memory.rs:146` |
| +0.0347 | 0.72% | 0.00% | 75.4% | `core::iter::adapters::try_process::<core::iter::adapters::map::Map<alloc::vec::into_iter::IntoIter<tenferro_runtime::runtime::machinery::engine::Output>, tenferro_ad::eager_exec::run_prepared_proved_on::{closure#0}>, tenferro_tensor::types::Tensor, core::result::Result<!, tenferro_runtime::error::Error>, <core::result::Result<alloc::vec::Vec<tenferro_tensor::types::Tensor>, tenferro_runtime::error::Error> as core::iter::traits::collect::FromIterator<core::result::Result<tenferro_tensor::types::Tensor, tenferro_runtime::error::Error>>>::from_iter<core::iter::adapters::map::Map<alloc::vec::into_iter::IntoIter<tenferro_runtime::runtime::machinery::engine::Output>, tenferro_ad::eager_exec::run_prepared_proved_on::{closure#0}>>::{closure#0}, alloc::vec::Vec<tenferro_tensor::types::Tensor>>` | `rustc/library/core/src/iter/traits/collect.rs:323` |
| +0.0347 | 0.72% | 0.00% | 76.4% | `tenferro_runtime::runtime::machinery::execution::execute_light_instruction` | `rustc/library/core/src/result.rs:2177` |
| +0.0347 | 0.72% | 0.00% | 77.4% | `core::ptr::drop_glue::<alloc::boxed::Box<[tenferro_ad::eager::semantic::SemanticValue]>>` | `rustc/library/alloc/src/sync.rs:2986` |
| +0.0330 | 0.69% | 0.00% | 78.3% | `<tenferro_ad::eager::EagerTensor>::new_result_with_semantic` | `rustc/library/alloc/src/boxed.rs:305` |
| +0.0302 | 0.63% | 0.00% | 79.2% | `<tenferro_ad::eager::EagerRuntime>::register_tracked_value` | `rustc/library/core/src/ptr/mod.rs:1966` |
| +0.0295 | 0.61% | 0.00% | 80.0% | `tenferro_ad::eager::residuals::finish_residuals` | `extern/tenferro-rs/crates/tenferro-ad/src/eager/residuals.rs:0` |

Top negative function offsets:

| delta µs | share A | share B | function | dominant file:line |
|---:|---:|---:|---|---|
| -0.0197 | 0.00% | 1.52% | `<tenferro_ad::eager::EagerTensor>::new_untracked_value_record` | `rustc/library/alloc/src/sync.rs:447` |
| -0.0184 | 0.32% | 2.62% | `strided_view::injectivity::interleaved_block` | `rustc/library/core/src/num/uint_macros.rs:3242` |
| -0.0135 | 0.51% | 2.95% | `strided_basic::map_view::map_into_uninit_with_kernel::<f32, tenferro_cpu::analytic::map_unary<f32, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>::{closure#0}, <f32 as tenferro_cpu::analytic::UnaryAnalyticElem>::exp_elem>` | `cargo/strided-basic-0.18.0/src/map_view.rs:0` |
| -0.0112 | 0.00% | 0.87% | `<alloc::vec::Vec<tenferro_tensor::types::TensorRead> as alloc::vec::spec_from_iter_nested::SpecFromIterNested<tenferro_tensor::types::TensorRead, core::iter::adapters::map::Map<core::slice::iter::Iter<&tenferro_ad::eager::EagerTensor>, <tenferro_ad::eager::EagerTensor>::nary_op_in_session::{closure#2}::{closure#0}>>>::from_iter` | `rustc/library/alloc/src/raw_vec/mod.rs:0` |
| -0.0103 | 0.33% | 2.01% | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_in_session` | `extern/tenferro-rs/crates/tenferro-ad/src/eager_exec.rs:371` |
| -0.0098 | 0.09% | 1.10% | `tenferro_cpu_basic::typed_view_from_view::<f32, tenferro_tensor_core::rank::DynRank>` | `rustc/library/core/src/result.rs:966` |
| -0.0097 | 0.10% | 1.14% | `<fearless_simd::generated::avx512::Avx512 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_avx512::<elem_simd_math::dispatch::f32::exp::{closure#3}, ()>` | `cargo/elem-simd-math-0.1.3/src/dispatch.rs:308` |
| -0.0086 | 0.00% | 0.66% | `<tenferro_ad::eager::EagerTensor>::new_untracked_result` | `rustc/library/alloc/src/sync.rs:447` |

**By file:line** (positive contributors until cumulative ≥80% of the gap):

| delta µs | share A | share B | cum / gap | file:line | dominant function |
|---:|---:|---:|---:|---|---|
| +0.1137 | 2.96% | 2.22% | 3.2% | `rustc/library/core/src/ptr/mod.rs:848` | `core::ptr::drop_glue::<tenferro_ad::eager::residuals::ResidualNode>` |
| +0.1071 | 3.12% | 3.30% | 6.3% | `[k] 0xffffffff9b200080` | `[k] 0xffffffff9b200080` |
| +0.0452 | 0.97% | 0.12% | 7.6% | `rustc/library/alloc/src/sync.rs:2986` | `core::ptr::drop_glue::<tenferro_ad::eager::residuals::ResidualNode>` |
| +0.0446 | 0.97% | 0.14% | 8.9% | `rustc/library/core/src/ptr/mod.rs:1966` | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle` |
| +0.0405 | 0.88% | 0.13% | 10.0% | `rustc/library/alloc/src/collections/btree/map.rs:1516` | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle` |
| +0.0386 | 0.80% | 0.00% | 11.1% | `rustc/library/alloc/src/raw_vec/mod.rs:453` | `tenferro_ad::eager::variants::backward_by_variants` |
| +0.0383 | 0.80% | 0.00% | 12.2% | `./malloc/malloc.c:1610` | `unlink_chunk.isra.0` |
| +0.0366 | 0.76% | 0.00% | 13.2% | `./malloc/malloc.c:1608` | `unlink_chunk.isra.0` |
| +0.0356 | 0.89% | 0.56% | 14.3% | `rustc/library/alloc/src/alloc.rs:158` | `<tenferro_ad::eager::EagerTensor>::from_parts` |
| +0.0347 | 0.72% | 0.00% | 15.2% | `rustc/library/core/src/intrinsics/mod.rs:2142` | `<std::hash::random::RandomState as core::hash::BuildHasher>::hash_one::<&usize>` |
| +0.0340 | 0.71% | 0.00% | 16.2% | `./malloc/malloc.c:4855` | `malloc_consolidate` |
| +0.0314 | 0.65% | 0.00% | 17.1% | `./malloc/malloc.c:4868` | `malloc_consolidate` |
| +0.0309 | 0.64% | 0.00% | 18.0% | `./malloc/malloc.c:4876` | `malloc_consolidate` |
| +0.0302 | 0.70% | 0.26% | 18.8% | `./malloc/malloc.c:3359` | `cfree@GLIBC_2.2.5` |
| +0.0300 | 0.94% | 1.16% | 19.7% | `rustc/library/alloc/src/alloc.rs:205` | `<alloc::sync::Arc<tenferro_runtime::checkpoint::RetainedValue>>::drop_slow` |
| +0.0298 | 0.65% | 0.10% | 20.6% | `rustc/library/alloc/src/collections/btree/map.rs:0` | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle` |
| +0.0287 | 0.64% | 0.15% | 21.4% | `extern/tenferro-rs/crates/tenferro-tensor/src/memory.rs:146` | `<tenferro_tensor::memory::Placement as core::clone::Clone>::clone` |
| +0.0287 | 0.60% | 0.00% | 22.2% | `./malloc/malloc.c:4221` | `_int_malloc` |
| +0.0275 | 0.57% | 0.00% | 23.0% | `rustc/library/core/src/iter/traits/collect.rs:323` | `core::iter::adapters::try_process::<core::iter::adapters::map::Map<alloc::vec::into_iter::IntoIter<tenferro_runtime::runtime::machinery::engine::Output>, tenferro_ad::eager_exec::run_prepared_proved_on::{closure#0}>, tenferro_tensor::types::Tensor, core::result::Result<!, tenferro_runtime::error::Error>, <core::result::Result<alloc::vec::Vec<tenferro_tensor::types::Tensor>, tenferro_runtime::error::Error> as core::iter::traits::collect::FromIterator<core::result::Result<tenferro_tensor::types::Tensor, tenferro_runtime::error::Error>>>::from_iter<core::iter::adapters::map::Map<alloc::vec::into_iter::IntoIter<tenferro_runtime::runtime::machinery::engine::Output>, tenferro_ad::eager_exec::run_prepared_proved_on::{closure#0}>>::{closure#0}, alloc::vec::Vec<tenferro_tensor::types::Tensor>>` |
| +0.0268 | 0.68% | 0.45% | 23.7% | `rustc/library/alloc/src/sync.rs:3030` | `core::ptr::drop_glue::<tenferro_ad::eager::residuals::ResidualNode>` |
| +0.0266 | 0.55% | 0.00% | 24.5% | `./malloc/malloc.c:1613` | `unlink_chunk.isra.0` |
| +0.0266 | 0.55% | 0.00% | 25.3% | `extern/tenferro-rs/crates/tenferro-runtime/src/runtime/machinery/execution.rs:1210` | `tenferro_runtime::runtime::machinery::execution::collect_outputs` |
| +0.0249 | 0.52% | 0.00% | 26.0% | `./malloc/malloc.c:4850` | `malloc_consolidate` |
| +0.0241 | 0.61% | 0.41% | 26.7% | `rustc/library/alloc/src/raw_vec/mod.rs:0` | `<alloc::raw_vec::RawVecInner>::try_allocate_in` |
| +0.0240 | 0.85% | 1.31% | 27.3% | `rustc/library/core/src/result.rs:2177` | `<tenferro_tensor::types::TypedTensor<f32>>::from_vec_col_major_with_recycler::<tinyvec::tinyvec::TinyVec<[usize; 8]>>` |
| +0.0237 | 0.49% | 0.00% | 28.0% | `./malloc/malloc.c:3334` | `malloc` |
| +0.0234 | 0.67% | 0.69% | 28.7% | `rustc/library/alloc/src/boxed.rs:305` | `<tenferro_ad::eager::EagerTensor>::new_untracked_value_record` |
| +0.0232 | 0.48% | 0.00% | 29.3% | `./malloc/malloc.c:4889` | `malloc_consolidate` |
| +0.0227 | 0.47% | 0.00% | 30.0% | `./malloc/malloc.c:1645` | `unlink_chunk.isra.0` |
| +0.0227 | 0.67% | 0.73% | 30.6% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:489` | `__memmove_avx512_unaligned_erms` |
| +0.0216 | 0.45% | 0.00% | 31.2% | `./malloc/malloc.c:4881` | `malloc_consolidate` |
| +0.0214 | 0.48% | 0.12% | 31.9% | `rustc/library/alloc/src/sync.rs:2240` | `<alloc::sync::Arc<tenferro_ad::eager::residuals::ResidualNode>>::drop_slow` |
| +0.0211 | 0.44% | 0.00% | 32.5% | `./malloc/malloc.c:4621` | `_int_free` |
| +0.0205 | 0.53% | 0.38% | 33.0% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:491` | `__memmove_avx512_unaligned_erms` |
| +0.0201 | 0.42% | 0.00% | 33.6% | `./malloc/malloc.c:4849` | `malloc_consolidate` |
| +0.0195 | 0.88% | 1.77% | 34.2% | `rustc/library/core/src/result.rs:0` | `<tenferro_tensor::types::TypedTensor<num_complex::Complex<f64>>>::physical_layout` |
| +0.0187 | 0.39% | 0.00% | 34.7% | `./malloc/malloc.c:1621` | `unlink_chunk.isra.0` |
| +0.0185 | 0.46% | 0.27% | 35.2% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:490` | `__memmove_avx512_unaligned_erms` |
| +0.0184 | 0.40% | 0.06% | 35.8% | `rustc/library/core/src/ptr/mod.rs:0` | `<hashbrown::map::HashMap<computegraph::types::ValueKey<tenferro_ops::std_tensor_op::StdTensorOp>, tenferro_ad::eager::ValueRegistryEntry, core::hash::BuildHasherDefault<tenferro_ad::eager::FingerprintHasher>>>::retain::<tenferro_ad::eager::prune_dead_entries::{closure#1}>` |
| +0.0180 | 0.37% | 0.00% | 36.3% | `rustc/library/core/src/num/uint_macros.rs:2682` | `<std::hash::random::RandomState as core::hash::BuildHasher>::hash_one::<&usize>` |
| +0.0174 | 0.43% | 0.27% | 36.8% | `rustc/library/alloc/src/alloc.rs:156` | `<tenferro_ad::eager::EagerTensor>::from_parts` |
| +0.0172 | 0.36% | 0.00% | 37.3% | `./malloc/malloc.c:4860` | `malloc_consolidate` |
| +0.0172 | 0.36% | 0.00% | 37.7% | `./malloc/malloc.c:4644` | `_int_free` |
| +0.0168 | 0.46% | 0.42% | 38.2% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:499` | `__memmove_avx512_unaligned_erms` |
| +0.0168 | 0.42% | 0.26% | 38.7% | `extern/tenferro-rs/crates/tenferro-tensor-core/src/layout.rs:251` | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| +0.0163 | 0.34% | 0.00% | 39.2% | `./malloc/malloc.c:4164` | `_int_malloc` |
| +0.0156 | 0.32% | 0.00% | 39.6% | `./malloc/malloc.c:1616` | `unlink_chunk.isra.0` |
| +0.0152 | 0.35% | 0.14% | 40.0% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:493` | `__memmove_avx512_unaligned_erms` |
| +0.0152 | 0.48% | 0.62% | 40.5% | `rustc/library/core/src/slice/iter/macros.rs:0` | `strided_basic::kernel::total_len` |
| +0.0149 | 0.32% | 0.05% | 40.9% | `rustc/library/alloc/src/vec/mod.rs:1006` | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle` |
| +0.0148 | 0.31% | 0.00% | 41.3% | `./malloc/malloc.c:4487` | `_int_malloc` |
| +0.0146 | 0.30% | 0.00% | 41.7% | `extern/tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:399` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0146 | 0.30% | 0.00% | 42.2% | `rustc/library/core/src/option.rs:744` | `<hashbrown::map::HashMap<computegraph::types::ValueKey<tenferro_ops::std_tensor_op::StdTensorOp>, tenferro_ad::eager::ValueRegistryEntry, core::hash::BuildHasherDefault<tenferro_ad::eager::FingerprintHasher>>>::retain::<tenferro_ad::eager::prune_dead_entries::{closure#1}>` |
| +0.0145 | 0.39% | 0.34% | 42.6% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:501` | `__memmove_avx512_unaligned_erms` |
| +0.0144 | 0.30% | 0.00% | 43.0% | `./malloc/malloc.c:4892` | `malloc_consolidate` |
| +0.0141 | 0.29% | 0.00% | 43.4% | `./malloc/malloc.c:1614` | `unlink_chunk.isra.0` |
| +0.0141 | 0.33% | 0.13% | 43.8% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:492` | `__memmove_avx512_unaligned_erms` |
| +0.0136 | 0.28% | 0.00% | 44.2% | `./malloc/malloc.c:3846` | `_int_malloc` |
| +0.0136 | 0.36% | 0.28% | 44.6% | `./malloc/malloc.c:3294` | `malloc` |
| +0.0136 | 0.32% | 0.13% | 44.9% | `src/awake.rs:303` | `<threadteam::reserve::Team>::try_exec` |
| +0.0132 | 0.27% | 0.00% | 45.3% | `rustc/library/core/src/hash/mod.rs:703` | `<std::hash::random::RandomState as core::hash::BuildHasher>::hash_one::<&(usize, u8)>` |
| +0.0132 | 0.27% | 0.00% | 45.7% | `rustc/library/core/src/hash/sip.rs:0` | `<core::hash::sip::Hasher<core::hash::sip::Sip13Rounds> as core::hash::Hasher>::write` |
| +0.0129 | 0.27% | 0.00% | 46.1% | `rustc/library/core/src/iter/adapters/mod.rs:152` | `core::iter::adapters::try_process::<core::iter::adapters::map::Map<core::iter::adapters::enumerate::Enumerate<alloc::vec::into_iter::IntoIter<core::option::Option<tenferro_tensor::types::TensorRead>>>, tenferro_ad::eager::variants::backward_by_variants::{closure#12}>, tenferro_tensor::types::TensorRead, core::result::Result<!, tenferro_runtime::error::Error>, <core::result::Result<alloc::vec::Vec<tenferro_tensor::types::TensorRead>, tenferro_runtime::error::Error> as core::iter::traits::collect::FromIterator<core::result::Result<tenferro_tensor::types::TensorRead, tenferro_runtime::error::Error>>>::from_iter<core::iter::adapters::map::Map<core::iter::adapters::enumerate::Enumerate<alloc::vec::into_iter::IntoIter<core::option::Option<tenferro_tensor::types::TensorRead>>>, tenferro_ad::eager::variants::backward_by_variants::{closure#12}>>::{closure#0}, alloc::vec::Vec<tenferro_tensor::types::TensorRead>>` |
| +0.0129 | 0.27% | 0.00% | 46.4% | `./malloc/malloc.c:4901` | `malloc_consolidate` |
| +0.0127 | 0.44% | 0.66% | 46.8% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:498` | `__memmove_avx512_unaligned_erms` |
| +0.0127 | 0.26% | 0.00% | 47.2% | `./malloc/malloc.c:4798` | `_int_free_maybe_consolidate` |
| +0.0124 | 0.27% | 0.06% | 47.5% | `extern/tenferro-rs/crates/tenferro-cpu-basic/src/buffer_pool.rs:759` | `<tenferro_cpu_basic::buffer_pool::PoolState>::enforce_retention_limit` |
| +0.0121 | 0.42% | 0.61% | 47.9% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:497` | `__memmove_avx512_unaligned_erms` |
| +0.0120 | 0.25% | 0.00% | 48.2% | `./malloc/malloc.c:4858` | `malloc_consolidate` |
| +0.0118 | 0.38% | 0.51% | 48.5% | `./malloc/malloc.c:3354` | `malloc` |
| +0.0118 | 0.27% | 0.10% | 48.9% | `./malloc/malloc.c:3392` | `cfree@GLIBC_2.2.5` |
| +0.0115 | 0.24% | 0.00% | 49.2% | `./malloc/malloc.c:4882` | `malloc_consolidate` |
| +0.0112 | 0.29% | 0.22% | 49.5% | `extern/tenferro-rs/crates/tenferro-tensor-core/src/layout.rs:249` | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| +0.0110 | 0.28% | 0.20% | 49.8% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:505` | `__memmove_avx512_unaligned_erms` |
| +0.0109 | 0.35% | 0.47% | 50.1% | `cargo/tinyvec-1.13.3/src/tinyvec.rs:1584` | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| +0.0108 | 0.22% | 0.00% | 50.5% | `./malloc/malloc.c:4196` | `_int_malloc` |
| +0.0108 | 0.22% | 0.00% | 50.8% | `./malloc/malloc.c:4619` | `_int_free` |
| +0.0105 | 0.22% | 0.00% | 51.1% | `./malloc/malloc.c:4733` | `_int_free_merge_chunk` |
| +0.0103 | 0.22% | 0.03% | 51.4% | `rustc/library/alloc/src/collections/btree/map.rs:1531` | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle` |
| +0.0102 | 0.31% | 0.36% | 51.6% | `cargo/tinyvec-1.13.3/src/arrayvec.rs:118` | `<tenferro_tensor::types::TypedTensor<num_complex::Complex<f64>>>::physical_layout` |
| +0.0102 | 0.27% | 0.21% | 51.9% | `rustc/library/core/src/sync/atomic.rs:4319` | `<threadteam::reserve::Team>::try_exec` |
| +0.0101 | 0.32% | 0.42% | 52.2% | `./malloc/malloc.c:3402` | `cfree@GLIBC_2.2.5` |
| +0.0101 | 0.34% | 0.50% | 52.5% | `extern/tenferro-rs/crates/tenferro-runtime/src/checkpoint.rs:148` | `<tenferro_runtime::checkpoint::RetainedValue>::from_owned_tensor` |
| +0.0101 | 0.21% | 0.00% | 52.8% | `./malloc/malloc.c:4665` | `_int_free_merge_chunk` |
| +0.0099 | 0.26% | 0.20% | 53.1% | `rustc/library/core/src/mem/mod.rs:977` | `tenferro_ad::eager::variants::backward_by_variants` |
| +0.0098 | 0.20% | 0.00% | 53.4% | `./malloc/malloc.c:4169` | `_int_malloc` |
| +0.0093 | 0.19% | 0.00% | 53.6% | `./malloc/malloc.c:1619` | `unlink_chunk.isra.0` |
| +0.0093 | 0.19% | 0.00% | 53.9% | `./malloc/malloc.c:4866` | `malloc_consolidate` |
| +0.0093 | 0.19% | 0.00% | 54.2% | `./malloc/malloc.c:4597` | `_int_free` |
| +0.0093 | 0.19% | 0.00% | 54.4% | `./malloc/malloc.c:1620` | `unlink_chunk.isra.0` |
| +0.0093 | 0.24% | 0.17% | 54.7% | `./malloc/arena.c:153` | `cfree@GLIBC_2.2.5` |
| +0.0091 | 0.19% | 0.00% | 55.0% | `./malloc/malloc.c:4871` | `malloc_consolidate` |
| +0.0091 | 0.19% | 0.00% | 55.2% | `./malloc/malloc.c:4874` | `malloc_consolidate` |
| +0.0091 | 0.43% | 0.89% | 55.5% | `cargo/tinyvec-1.13.3/src/tinyvec.rs:565` | `<tinyvec::tinyvec::TinyVec<[isize; 8]>>::reserve` |
| +0.0090 | 0.46% | 1.03% | 55.7% | `./malloc/malloc.c:4658` | `_int_free` |
| +0.0087 | 0.20% | 0.08% | 56.0% | `rustc/library/core/src/ptr/non_null.rs:454` | `core::ptr::drop_glue::<tenferro_ad::eager::residuals::ResidualNode>` |
| +0.0087 | 0.29% | 0.40% | 56.2% | `rustc/library/core/src/sync/atomic.rs:4408` | `<threadteam::reserve::LeaderGuard as core::ops::drop::Drop>::drop` |
| +0.0086 | 0.18% | 0.02% | 56.5% | `rustc/library/core/src/ptr/mod.rs:843` | `<alloc::sync::Arc<tenferro_ad::eager::residuals::ResidualNode>>::drop_slow` |
| +0.0086 | 0.19% | 0.04% | 56.7% | `./malloc/malloc.c:3371` | `cfree@GLIBC_2.2.5` |
| +0.0085 | 0.18% | 0.03% | 57.0% | `rustc/library/core/src/result.rs:1618` | `<tenferro_tensor::types::TypedTensor<f32>>::backend_family` |
| +0.0084 | 0.26% | 0.31% | 57.2% | `extern/tenferro-rs/crates/tenferro-tensor-core/src/layout.rs:244` | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| +0.0083 | 0.19% | 0.06% | 57.4% | `rustc/library/alloc/src/sync.rs:2570` | `<tenferro_tensor::types::HostData<f32> as core::ops::drop::Drop>::drop` |
| +0.0081 | 0.17% | 0.00% | 57.7% | `rustc/library/core/src/hash/sip.rs:79` | `<std::hash::random::RandomState as core::hash::BuildHasher>::hash_one::<&usize>` |
| +0.0081 | 0.17% | 0.00% | 57.9% | `./malloc/malloc.c:4223` | `_int_malloc` |
| +0.0081 | 0.17% | 0.00% | 58.1% | `./malloc/malloc.c:4230` | `_int_malloc` |
| +0.0081 | 0.25% | 0.31% | 58.4% | `cargo/strided-view-0.18.0/src/view.rs:472` | `strided_view::view::from_meta::<f32, strided_traits::element_op::Identity>` |
| +0.0081 | 0.20% | 0.11% | 58.6% | `rustc/library/alloc/src/collections/btree/search.rs:235` | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle` |
| +0.0081 | 0.27% | 0.39% | 58.8% | `./malloc/malloc.c:4518` | `_int_free` |
| +0.0081 | 0.18% | 0.04% | 59.1% | `rustc/library/alloc/src/collections/btree/map/entry.rs:363` | `<alloc::collections::btree::map::entry::Entry<usize, alloc::vec::Vec<alloc::vec::Vec<f32>>>>::or_default` |
| +0.0080 | 0.57% | 1.49% | 59.3% | `rustc/library/core/src/ptr/non_null.rs:1663` | `tenferro_tensor::capability::capability_entry` |
| +0.0080 | 0.31% | 0.53% | 59.5% | `cargo/tinyvec-1.13.3/src/arrayvec.rs:159` | `<tenferro_tensor::types::TypedTensor<num_complex::Complex<f64>>>::physical_layout` |
| +0.0079 | 0.16% | 0.00% | 59.7% | `./malloc/malloc.c:4859` | `malloc_consolidate` |
| +0.0079 | 0.16% | 0.00% | 60.0% | `./malloc/malloc.c:4862` | `malloc_consolidate` |
| +0.0079 | 0.16% | 0.00% | 60.2% | `rustc/library/alloc/src/vec/in_place_collect.rs:249` | `alloc::vec::in_place_collect::from_iter_in_place::<core::iter::adapters::GenericShunt<core::iter::adapters::map::Map<alloc::vec::into_iter::IntoIter<tenferro_runtime::runtime::machinery::engine::Output>, tenferro_ad::eager_exec::run_prepared_proved_on::{closure#0}>, core::result::Result<!, tenferro_runtime::error::Error>>, tenferro_tensor::types::Tensor>` |
| +0.0079 | 0.16% | 0.00% | 60.4% | `extern/tenferro-rs/crates/tenferro-ad/src/eager/variants.rs:1169` | `tenferro_ad::eager::variants::backward_by_variants` |
| +0.0078 | 0.19% | 0.10% | 60.6% | `rustc/library/alloc/src/raw_vec/mod.rs:635` | `core::ptr::drop_glue::<tenferro_ad::eager::residuals::ResidualNode>` |
| +0.0078 | 0.27% | 0.40% | 60.9% | `./malloc/malloc.c:4495` | `_int_free` |
| +0.0077 | 0.23% | 0.27% | 61.1% | `rustc/library/core/src/sync/atomic.rs:4374` | `core::ptr::drop_glue::<tenferro_ad::eager::EagerTensor>` |
| +0.0077 | 0.18% | 0.09% | 61.3% | `./malloc/malloc.c:1345` | `_int_malloc` |
| +0.0077 | 0.16% | 0.00% | 61.5% | `rustc/library/core/src/../../stdarch/crates/core_arch/src/x86/sse2.rs:1570` | `<hashbrown::map::HashMap<computegraph::types::ValueKey<tenferro_ops::std_tensor_op::StdTensorOp>, tenferro_ad::eager::ValueRegistryEntry, core::hash::BuildHasherDefault<tenferro_ad::eager::FingerprintHasher>>>::rustc_entry` |
| +0.0076 | 0.19% | 0.13% | 61.7% | `extern/tenferro-rs/crates/tenferro-tensor/src/types/typed/residency.rs:507` | `<tenferro_tensor::types::TypedTensor<num_complex::Complex<f64>>>::physical_layout` |
| +0.0074 | 0.15% | 0.00% | 61.9% | `./malloc/malloc.c:4878` | `malloc_consolidate` |
| +0.0074 | 0.15% | 0.00% | 62.2% | `./malloc/malloc.c:4059` | `_int_malloc` |
| +0.0074 | 0.27% | 0.43% | 62.4% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:488` | `__memmove_avx512_unaligned_erms` |
| +0.0074 | 0.16% | 0.02% | 62.6% | `extern/tenferro-rs/crates/tenferro-cpu-basic/src/buffer_pool.rs:404` | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle` |
| +0.0074 | 0.16% | 0.04% | 62.8% | `./malloc/malloc.c:3375` | `cfree@GLIBC_2.2.5` |
| +0.0072 | 0.17% | 0.07% | 63.0% | `rustc/library/std/src/sys/alloc/unix.rs:65` | `__rustc::__rust_dealloc` |
| +0.0072 | 0.15% | 0.00% | 63.2% | `extern/tenferro-rs/crates/tenferro-tensor/src/types/erased/tensor.rs:896` | `<tenferro_tensor::types::Tensor>::shape` |
| +0.0072 | 0.15% | 0.00% | 63.4% | `./malloc/malloc.c:4193` | `_int_malloc` |
| +0.0072 | 0.15% | 0.00% | 63.6% | `extern/tenferro-rs/crates/tenferro-runtime/src/runtime/machinery/execution.rs:2457` | `tenferro_runtime::runtime::machinery::execution::validate_runtime_input_ingress` |
| +0.0072 | 0.15% | 0.00% | 63.8% | `./malloc/malloc.c:4602` | `_int_free` |
| +0.0072 | 0.15% | 0.00% | 64.0% | `extern/tenferro-rs/crates/tenferro-runtime/src/runtime/contract/signature.rs:160` | `<tenferro_runtime::runtime::contract::signature::InputSignature>::matches_reads` |
| +0.0070 | 0.29% | 0.55% | 64.2% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:496` | `__memmove_avx512_unaligned_erms` |
| +0.0069 | 0.14% | 0.00% | 64.4% | `./malloc/malloc.c:4267` | `_int_malloc` |
| +0.0069 | 0.14% | 0.00% | 64.6% | `rustc/library/core/src/hash/sip.rs:323` | `<std::hash::random::RandomState as core::hash::BuildHasher>::hash_one::<&usize>` |
| +0.0068 | 0.26% | 0.43% | 64.8% | `src/reserve.rs:42` | `<threadteam::reserve::LeaderGuard as core::ops::drop::Drop>::drop` |
| +0.0068 | 0.16% | 0.08% | 65.0% | `rustc/library/core/src/option.rs:2279` | `<tenferro_tensor::memory::Placement as core::clone::Clone>::clone` |
| +0.0067 | 0.14% | 0.00% | 65.2% | `./malloc/malloc.c:4572` | `_int_free` |
| +0.0067 | 0.14% | 0.00% | 65.4% | `rustc/library/alloc/src/vec/mod.rs:4326` | `core::ptr::drop_glue::<tenferro_ad::eager::residuals::ResidualNode>` |
| +0.0067 | 0.14% | 0.00% | 65.6% | `rustc/library/core/src/ptr/mod.rs:574` | `<core::iter::adapters::map::Map<core::slice::iter::Iter<&tenferro_tensor::types::Tensor>, tenferro_ad::eager::record_eager_outputs_in_session::{closure#0}> as core::iter::traits::iterator::Iterator>::fold::<(), core::iter::traits::iterator::Iterator::for_each::call<tenferro_ad::eager::semantic::NodeOutputMeta, <alloc::vec::Vec<tenferro_ad::eager::semantic::NodeOutputMeta>>::extend_trusted<core::iter::adapters::map::Map<core::slice::iter::Iter<&tenferro_tensor::types::Tensor>, tenferro_ad::eager::record_eager_outputs_in_session::{closure#0}>>::{closure#0}>::{closure#0}>` |
| +0.0067 | 0.14% | 0.00% | 65.8% | `./malloc/malloc.c:4353` | `_int_malloc` |
| +0.0067 | 0.18% | 0.17% | 66.0% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:392` | `__memmove_avx512_unaligned_erms` |
| +0.0066 | 0.15% | 0.04% | 66.1% | `extern/tenferro-rs/crates/tenferro-runtime/src/checkpoint.rs:316` | `<tenferro_runtime::checkpoint::RetainedValue>::is_owner_layout` |
| +0.0066 | 0.16% | 0.08% | 66.3% | `extern/tenferro-rs/crates/tenferro-tensor/src/memory.rs:20` | `<tenferro_tensor::memory::Placement as core::clone::Clone>::clone` |
| +0.0065 | 0.13% | 0.00% | 66.5% | `./malloc/malloc.c:4058` | `_int_malloc` |
| +0.0065 | 0.13% | 0.00% | 66.7% | `rustc/library/core/src/hash/sip.rs:78` | `<std::hash::random::RandomState as core::hash::BuildHasher>::hash_one::<&usize>` |
| +0.0065 | 0.13% | 0.00% | 66.9% | `extern/tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:404` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0065 | 0.13% | 0.00% | 67.1% | `extern/tenferro-rs/crates/tenferro-runtime/src/runtime/contract/signature.rs:138` | `<tenferro_runtime::runtime::contract::signature::InputSignature>::matches_reads` |
| +0.0065 | 0.15% | 0.06% | 67.2% | `rustc/library/core/src/option.rs:1366` | `tenferro_runtime::runtime::machinery::execution::execute_light_instruction` |
| +0.0065 | 0.16% | 0.11% | 67.4% | `src/bin/perf_issue_case.rs:112` | `__rustc::__rust_dealloc` |
| +0.0063 | 0.14% | 0.03% | 67.6% | `rustc/library/core/src/slice/iter/macros.rs:279` | `tenferro_ad::eager::variants::backward_by_variants` |
| +0.0063 | 0.13% | 0.01% | 67.8% | `./malloc/malloc.c:1992` | `_int_free` |
| +0.0063 | 0.19% | 0.24% | 68.0% | `cargo/tinyvec-1.13.3/src/tinyvec.rs:571` | `<tinyvec::tinyvec::TinyVec<[isize; 8]>>::reserve` |
| +0.0062 | 0.13% | 0.00% | 68.1% | `./malloc/malloc.c:4070` | `_int_malloc` |
| +0.0062 | 0.13% | 0.00% | 68.3% | `./malloc/malloc.c:4884` | `malloc_consolidate` |
| +0.0062 | 0.13% | 0.00% | 68.5% | `./malloc/malloc.c:4600` | `_int_free` |
| +0.0062 | 0.13% | 0.00% | 68.7% | `./malloc/malloc.c:4770` | `_int_free_maybe_consolidate` |
| +0.0061 | 0.30% | 0.66% | 68.9% | `rustc/library/alloc/src/sync.rs:447` | `<tenferro_ad::eager::EagerTensor>::new_untracked_value_record` |
| +0.0060 | 0.12% | 0.00% | 69.0% | `./malloc/malloc.c:4240` | `_int_malloc` |
| +0.0060 | 0.12% | 0.00% | 69.2% | `./malloc/malloc.c:4098` | `_int_malloc` |
| +0.0060 | 0.21% | 0.31% | 69.4% | `extern/tenferro-rs/crates/tenferro-tensor/src/types/typed/construct.rs:891` | `<tenferro_tensor::types::TypedTensor<f32>>::as_view` |
| +0.0059 | 0.13% | 0.04% | 69.5% | `extern/tenferro-rs/crates/tenferro-tensor/src/types/typed/construct.rs:892` | `<tenferro_tensor::types::TypedTensor<f32>>::as_view` |
| +0.0059 | 0.25% | 0.47% | 69.7% | `rustc/library/core/src/ptr/mod.rs:1758` | `tenferro_ad::eager::ops::single_session_output` |
| +0.0059 | 0.13% | 0.03% | 69.9% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:407` | `__memmove_avx512_unaligned_erms` |
| +0.0057 | 0.12% | 0.00% | 70.0% | `extern/tenferro-rs/crates/tenferro-cpu/src/light_kernel.rs:1446` | `tenferro_cpu::light_kernel::exec_binary_zip::<f32, tenferro_cpu::light_kernel::MulF32>` |
| +0.0057 | 0.12% | 0.00% | 70.2% | `extern/tenferro-rs/crates/tenferro-internal-ops/src/input_key.rs:1` | `<tenferro_ops::input_key::TensorInputKey as core::hash::Hash>::hash::<tenferro_ad::eager::FingerprintHasher>` |
| +0.0057 | 0.26% | 0.52% | 70.4% | `cargo/tinyvec-1.13.3/src/tinyvec.rs:154` | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| +0.0056 | 0.16% | 0.16% | 70.5% | `cargo/tinyvec-1.13.3/src/tinyvec.rs:1517` | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| +0.0056 | 0.12% | 0.01% | 70.7% | `./malloc/malloc.c:4060` | `_int_malloc` |
| +0.0055 | 0.11% | 0.00% | 70.8% | `./malloc/malloc.c:4163` | `_int_malloc` |
| +0.0055 | 0.11% | 0.00% | 71.0% | `rustc/library/alloc/src/vec/into_iter.rs:399` | `<alloc::vec::into_iter::IntoIter<core::option::Option<tenferro_tensor::types::TensorRead>> as core::iter::traits::iterator::Iterator>::try_fold::<alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>, <core::iter::adapters::enumerate::Enumerate<_> as core::iter::traits::iterator::Iterator>::try_fold::enumerate<core::option::Option<tenferro_tensor::types::TensorRead>, alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>, core::ops::control_flow::ControlFlow<core::result::Result<alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>, !>, alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>>, core::iter::adapters::map::map_try_fold<(usize, core::option::Option<tenferro_tensor::types::TensorRead>), core::result::Result<tenferro_tensor::types::TensorRead, tenferro_runtime::error::Error>, alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>, core::ops::control_flow::ControlFlow<core::result::Result<alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>, !>, alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>>, tenferro_ad::eager::variants::backward_by_variants::{closure#12}, <core::iter::adapters::GenericShunt<core::iter::adapters::map::Map<core::iter::adapters::enumerate::Enumerate<alloc::vec::into_iter::IntoIter<core::option::Option<tenferro_tensor::types::TensorRead>>>, tenferro_ad::eager::variants::backward_by_variants::{closure#12}>, core::result::Result<!, tenferro_runtime::error::Error>> as core::iter::traits::iterator::Iterator>::try_fold<alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>, alloc::vec::in_place_collect::write_in_place_with_drop<tenferro_tensor::types::TensorRead>::{closure#0}, core::result::Result<alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>, !>>::{closure#0}>::{closure#0}>::{closure#0}, core::ops::control_flow::ControlFlow<core::result::Result<alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>, !>, alloc::vec::in_place_drop::InPlaceDrop<tenferro_tensor::types::TensorRead>>>` |
| +0.0055 | 0.11% | 0.00% | 71.1% | `rustc/library/core/src/hash/sip.rs:262` | `<core::hash::sip::Hasher<core::hash::sip::Sip13Rounds> as core::hash::Hasher>::write` |
| +0.0054 | 0.13% | 0.06% | 71.3% | `rustc/library/core/src/cmp.rs:2339` | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle` |
| +0.0054 | 0.12% | 0.05% | 71.5% | `./malloc/malloc.c:4499` | `_int_free` |
| +0.0053 | 0.11% | 0.01% | 71.6% | `src/cost.rs:249` | `<threadteam::exec::Exec>::dispatch_cost_on` |
| +0.0053 | 0.11% | 0.00% | 71.8% | `./malloc/malloc.c:4891` | `malloc_consolidate` |
| +0.0053 | 0.11% | 0.00% | 71.9% | `rustc/library/alloc/src/vec/into_iter.rs:605` | `<alloc::vec::into_iter::IntoIter<tenferro_ad::eager::semantic::SemanticValue> as core::ops::drop::Drop>::drop` |
| +0.0053 | 0.11% | 0.00% | 72.1% | `extern/tenferro-rs/crates/tenferro-runtime/src/runtime/contract/engine_registration.rs:133` | `tenferro_runtime::runtime::machinery::execution::validate_runtime_input_ingress` |
| +0.0053 | 0.11% | 0.00% | 72.2% | `./malloc/malloc.c:3982` | `_int_malloc` |
| +0.0052 | 0.20% | 0.34% | 72.4% | `rustc/library/core/src/sync/atomic.rs:4474` | `<f32 as tenferro_cpu_basic::buffer_pool::private::Sealed>::pool_finish_recycled` |
| +0.0052 | 0.20% | 0.34% | 72.5% | `../sysdeps/unix/sysv/linux/x86_64/syscall.S:37` | `syscall` |
| +0.0052 | 0.19% | 0.30% | 72.7% | `./malloc/malloc.c:4510` | `_int_free` |
| +0.0052 | 0.19% | 0.32% | 72.8% | `rustc/library/core/src/slice/cmp.rs:154` | `<tenferro_runtime::checkpoint::RetainedValue>::is_owner_layout` |
| +0.0052 | 0.12% | 0.06% | 72.9% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:484` | `__memmove_avx512_unaligned_erms` |
| +0.0051 | 0.13% | 0.08% | 73.1% | `src/cost.rs:612` | `threadteam::cost::width_for_by::<<threadteam::exec::Exec>::width_for::{closure#0}>` |
| +0.0051 | 0.16% | 0.22% | 73.2% | `rustc/library/core/src/option.rs:1583` | `tenferro_tensor::capability::capability_entry` |
| +0.0050 | 0.16% | 0.20% | 73.4% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:487` | `__memmove_avx512_unaligned_erms` |
| +0.0050 | 0.10% | 0.00% | 73.5% | `./malloc/malloc.c:4643` | `_int_free` |
| +0.0050 | 0.10% | 0.00% | 73.7% | `./malloc/malloc.c:4161` | `_int_malloc` |
| +0.0050 | 0.10% | 0.00% | 73.8% | `src/cost.rs:0` | `<threadteam::cost::WidthCosts>::ns_at` |
| +0.0050 | 0.10% | 0.00% | 74.0% | `./malloc/malloc.c:4880` | `malloc_consolidate` |
| +0.0050 | 0.10% | 0.00% | 74.1% | `cargo/foldhash-0.2.0/src/fast.rs:44` | `<tenferro_ad::eager::variants::VariantKey as core::hash::Hash>::hash::<hashbrown::hasher::DefaultHasher>` |
| +0.0050 | 0.13% | 0.10% | 74.2% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:483` | `__memmove_avx512_unaligned_erms` |
| +0.0048 | 0.10% | 0.00% | 74.4% | `./malloc/malloc.c:4776` | `_int_free_maybe_consolidate` |
| +0.0048 | 0.10% | 0.00% | 74.5% | `extern/tenferro-rs/crates/tenferro-runtime/src/runtime/contract/signature.rs:145` | `<tenferro_runtime::runtime::contract::signature::InputSignature>::matches_reads` |
| +0.0045 | 0.09% | 0.00% | 74.6% | `./malloc/malloc.c:4865` | `malloc_consolidate` |
| +0.0045 | 0.09% | 0.00% | 74.8% | `./malloc/malloc.c:4195` | `_int_malloc` |
| +0.0045 | 0.09% | 0.00% | 74.9% | `extern/tenferro-rs/crates/tenferro-ad/src/eager/residuals.rs:0` | `tenferro_ad::eager::residuals::finish_residuals` |
| +0.0045 | 0.09% | 0.00% | 75.0% | `extern/tenferro-rs/crates/tenferro-runtime/src/runtime/contract/signature.rs:0` | `<tenferro_runtime::runtime::contract::signature::InputSignature>::matches_reads` |
| +0.0045 | 0.09% | 0.00% | 75.2% | `extern/tenferro-rs/crates/tenferro-runtime/src/runtime/machinery/execution.rs:1323` | `<tenferro_runtime::runtime::machinery::execution::RunSlots>::initialize` |
| +0.0045 | 0.09% | 0.00% | 75.3% | `extern/tenferro-rs/crates/tenferro-runtime/src/runtime/machinery/execution.rs:0` | `tenferro_runtime::runtime::machinery::execution::execute_light_instruction` |
| +0.0045 | 0.09% | 0.00% | 75.4% | `/cargo/registry/25cdd57fae9f0462/hashbrown-0.17.1/src/raw.rs:0` | `<hashbrown::map::HashMap<computegraph::types::ValueKey<tenferro_ops::std_tensor_op::StdTensorOp>, tenferro_ad::eager::ValueRegistryEntry, core::hash::BuildHasherDefault<tenferro_ad::eager::FingerprintHasher>>>::retain::<tenferro_ad::eager::prune_dead_entries::{closure#1}>` |
| +0.0045 | 0.15% | 0.22% | 75.6% | `./malloc/malloc.c:4505` | `_int_free` |
| +0.0045 | 0.11% | 0.08% | 75.7% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:387` | `__memmove_avx512_unaligned_erms` |
| +0.0044 | 0.10% | 0.03% | 75.8% | `extern/tenferro-rs/crates/tenferro-cpu-basic/src/buffer_pool.rs:760` | `<tenferro_cpu_basic::buffer_pool::PoolState>::enforce_retention_limit` |
| +0.0043 | 0.13% | 0.15% | 75.9% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:386` | `__memmove_avx512_unaligned_erms` |
| +0.0043 | 0.09% | 0.00% | 76.1% | `cargo/foldhash-0.2.0/src/fast.rs:0` | `<tenferro_ad::eager::variants::VariantKey as core::hash::Hash>::hash::<hashbrown::hasher::DefaultHasher>` |
| +0.0043 | 0.09% | 0.00% | 76.2% | `extern/tenferro-rs/crates/tenferro-cpu/src/light_kernel.rs:1498` | `tenferro_cpu::light_kernel::exec_binary_zip::<f32, tenferro_cpu::light_kernel::MulF32>` |
| +0.0043 | 0.09% | 0.00% | 76.3% | `extern/tenferro-rs/crates/tenferro-runtime/src/runtime/contract/signature.rs:172` | `<tenferro_runtime::runtime::contract::signature::InputSignature>::matches_reads` |
| +0.0043 | 0.09% | 0.00% | 76.4% | `extern/tenferro-rs/crates/tenferro-runtime/src/runtime/machinery/execution.rs:1319` | `<tenferro_runtime::runtime::machinery::execution::RunSlots>::initialize` |
| +0.0043 | 0.09% | 0.00% | 76.5% | `./malloc/malloc.c:4456` | `_int_malloc` |
| +0.0043 | 0.09% | 0.00% | 76.7% | `./malloc/malloc.c:4082` | `_int_malloc` |
| +0.0043 | 0.09% | 0.00% | 76.8% | `/cargo/registry/25cdd57fae9f0462/hashbrown-0.17.1/src/raw.rs:2452` | `<tenferro_ad::eager::variants::LocalPrepared>::get` |
| +0.0042 | 0.10% | 0.04% | 76.9% | `rustc/library/core/src/sync/atomic.rs:4338` | `<f32 as tenferro_cpu_basic::buffer_pool::private::Sealed>::pool_acquire_uninit_tracked` |
| +0.0042 | 0.19% | 0.40% | 77.0% | `rustc/library/core/src/iter/adapters/take.rs:37` | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| +0.0041 | 0.08% | 0.00% | 77.1% | `rustc/library/core/src/bool.rs:66` | `tenferro_ad::eager::variants::backward_by_variants` |
| +0.0041 | 0.08% | 0.00% | 77.3% | `extern/tenferro-rs/crates/tenferro-ad/src/eager.rs:5136` | `<tenferro_ad::eager::EagerTensor>::new_result_with_semantic` |
| +0.0041 | 0.08% | 0.00% | 77.4% | `./malloc/malloc.c:4845` | `malloc_consolidate` |
| +0.0041 | 0.08% | 0.00% | 77.5% | `rustc/library/core/src/ptr/mut_ptr.rs:1055` | `<hashbrown::map::HashMap<computegraph::types::ValueKey<tenferro_ops::std_tensor_op::StdTensorOp>, tenferro_ad::eager::ValueRegistryEntry, core::hash::BuildHasherDefault<tenferro_ad::eager::FingerprintHasher>>>::retain::<tenferro_ad::eager::prune_dead_entries::{closure#1}>` |
| +0.0041 | 0.08% | 0.00% | 77.6% | `extern/tenferro-rs/crates/tenferro-ad/src/eager.rs:5203` | `<tenferro_ad::eager::EagerTensor>::from_parts` |
| +0.0041 | 0.08% | 0.00% | 77.7% | `extern/tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:408` | `tenferro_ad::eager::profile_eager_op_section::<core::result::Result<tenferro_ad::eager::EagerTensor, tenferro_runtime::error::Error>, <tenferro_ad::eager::EagerTensor>::nary_op_in_session::{closure#9}>` |
| +0.0041 | 0.08% | 0.00% | 77.8% | `extern/tenferro-rs/crates/tenferro-tensor/src/types/typed/construct.rs:886` | `<tenferro_tensor::types::TypedTensor<f32>>::backend_family` |
| +0.0041 | 0.08% | 0.00% | 78.0% | `./malloc/malloc.c:4179` | `_int_malloc` |
| +0.0041 | 0.08% | 0.00% | 78.1% | `./malloc/malloc.c:4132` | `_int_malloc` |
| +0.0041 | 0.08% | 0.00% | 78.2% | `rustc/library/core/src/option.rs:1337` | `tenferro_runtime::runtime::machinery::execution::collect_outputs` |
| +0.0041 | 0.08% | 0.00% | 78.3% | `extern/tenferro-rs/crates/tenferro-internal-ops/src/primitive_rules/mod.rs:0` | `tenferro_ad::eager::residuals::finish_residuals` |
| +0.0041 | 0.08% | 0.00% | 78.4% | `rustc/library/core/src/iter/adapters/enumerate.rs:82` | `tenferro_ad::eager::residuals::finish_residuals` |
| +0.0041 | 0.08% | 0.00% | 78.5% | `./malloc/malloc.c:4640` | `_int_free` |
| +0.0041 | 0.08% | 0.00% | 78.7% | `./malloc/malloc.c:4108` | `_int_malloc` |
| +0.0040 | 0.16% | 0.30% | 78.8% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:262` | `__memmove_avx512_unaligned_erms` |
| +0.0040 | 0.11% | 0.12% | 78.9% | `cargo/tinyvec-1.13.3/src/tinyvec.rs:28` | `<tenferro_cpu_basic::pooled_uninit_output::PooledUninitOutput<f32>>::new::<&[usize]>` |
| +0.0039 | 0.09% | 0.03% | 79.0% | `./malloc/malloc.c:3363` | `cfree@GLIBC_2.2.5` |
| +0.0038 | 0.08% | 0.00% | 79.1% | `./malloc/malloc.c:4101` | `_int_malloc` |
| +0.0038 | 0.08% | 0.00% | 79.2% | `extern/tenferro-rs/crates/tenferro-tensor/src/types/erased/read_write.rs:489` | `<tenferro_tensor::types::TensorRead>::backend_family` |
| +0.0038 | 0.08% | 0.00% | 79.3% | `./malloc/malloc.c:4864` | `malloc_consolidate` |
| +0.0038 | 0.08% | 0.00% | 79.4% | `rustc/library/alloc/src/vec/mod.rs:1000` | `tenferro_ad::eager::variants::backward_by_variants` |
| +0.0038 | 0.08% | 0.00% | 79.5% | `rustc/library/alloc/src/vec/mod.rs:4329` | `<alloc::vec::Vec<tenferro_ad::eager::residuals::SavedValue> as core::ops::drop::Drop>::drop` |
| +0.0038 | 0.08% | 0.00% | 79.6% | `/cargo/registry/25cdd57fae9f0462/hashbrown-0.17.1/src/raw.rs:3278` | `<hashbrown::map::HashMap<computegraph::types::ValueKey<tenferro_ops::std_tensor_op::StdTensorOp>, tenferro_ad::eager::ValueRegistryEntry, core::hash::BuildHasherDefault<tenferro_ad::eager::FingerprintHasher>>>::retain::<tenferro_ad::eager::prune_dead_entries::{closure#1}>` |
| +0.0038 | 0.08% | 0.00% | 79.8% | `extern/tenferro-rs/crates/tenferro-ad/src/eager/residuals.rs:84` | `tenferro_ad::eager::residuals::finish_residuals` |
| +0.0038 | 0.08% | 0.00% | 79.9% | `/cargo/registry/25cdd57fae9f0462/hashbrown-0.17.1/src/control/tag.rs:47` | `tenferro_ad::eager::variants::post_order` |
| +0.0038 | 0.08% | 0.00% | 80.0% | `rustc/library/core/src/iter/adapters/map.rs:69` | `tenferro_ad::eager::variants::backward_by_variants` |
| +0.0038 | 0.08% | 0.00% | 80.1% | `./malloc/malloc.c:4222` | `_int_malloc` |

File:line rows shown: 242; positive 3.7987 µs, negative -0.2899 µs.

Top negative file:line offsets:

| delta µs | share A | share B | file:line | dominant function |
|---:|---:|---:|---|---|
| -0.0070 | 0.15% | 1.10% | `extern/tenferro-rs/crates/tenferro-ad/src/eager_exec.rs:371` | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_in_session` |
| -0.0059 | 0.16% | 1.07% | `extern/tenferro-rs/crates/tenferro-tensor/src/capability.rs:30` | `tenferro_tensor::capability::capability_entry` |
| -0.0054 | 0.12% | 0.88% | `rustc/library/core/src/num/uint_macros.rs:3242` | `strided_view::injectivity::interleaved_block` |
| -0.0044 | 0.33% | 1.58% | `rustc/library/core/src/result.rs:1490` | `<tenferro_runtime::checkpoint::RetainedValue>::tensor_read` |
| -0.0039 | 0.03% | 0.41% | `extern/tenferro-rs/crates/tenferro-runtime/src/checkpoint.rs:313` | `<tenferro_runtime::checkpoint::RetainedValue>::is_owner_layout` |
| -0.0037 | 0.02% | 0.38% | `src/reserve.rs:346` | `<threadteam::reserve::Team>::try_exec` |

