//! CPU public API benchmark runner for tenferro-rs APIs not covered by the
//! focused FFT/einsum/permutation suites.

use std::cell::RefCell;
use std::collections::HashMap;
use std::env;
use std::fs::OpenOptions;
use std::hint::black_box;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;
use tenferro_einsum_benchmark::tenferro_compat::{GraphCompilerCompat, LuFactorCompat};

use num_complex::Complex64;
use tenferro_ad::{EagerRuntime, EagerTensor};
use tenferro_cpu::CpuEngine;
use tenferro_einsum::{EinsumOps, TensorDotAxes, TensordotOps, TracedTensordotOps};
use tenferro_einsum_benchmark::thread_enforcement::{
    enforce_thread_request, verify_backend_threads,
};
use tenferro_linalg::provider::LinalgBackend;
use tenferro_linalg::{
    EagerLinalgOps, Eig, Eigh, KeepDims, LinalgOps, Lu, NormOptions, PinvOptions, Qr, Slogdet, Svd,
    SvdOptions, SvdShape, TracedLinalgOps,
};
use tenferro_runtime::{
    CoreOps, ExecutionEngine, GraphCompiler, Runtime, TraceContext, TracedTensor,
};
use tenferro_tensor::{
    CompareDir, DType, DotGeneralAccumulation, DotGeneralConfig, Engine, GatherConfig, PadConfig,
    ScatterConfig, SliceConfig, Tensor, TensorRead, TensorValue, TensorWrite,
};

type BenchResult<T> = Result<T, Box<dyn std::error::Error>>;

#[path = "benchmark_cpu_public_api/candidates.rs"]
mod candidates;
#[path = "benchmark_cpu_public_api/followups.rs"]
mod followups;

const EW_FAST_N: usize = 33_554_432;
const EW_N: usize = 8_388_608;
const EW_SLOW_N: usize = 4_194_304;

struct Args {
    output: PathBuf,
    attribution_output: Option<PathBuf>,
    num_threads: usize,
    runs: usize,
    warmups: usize,
    execution_filter: ExecutionFilter,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ExecutionFilter {
    Both,
    Direct,
    Trace,
}

impl ExecutionFilter {
    fn parse(value: Option<&str>) -> BenchResult<Self> {
        match value.unwrap_or("both") {
            "" | "both" => Ok(Self::Both),
            "direct" => Ok(Self::Direct),
            "trace" => Ok(Self::Trace),
            value => Err(format!(
                "unsupported PUBLIC_API_EXECUTION_FILTER={value}; expected both, direct, or trace"
            )
            .into()),
        }
    }

    const fn runs_direct(self) -> bool {
        matches!(self, Self::Both | Self::Direct)
    }

    const fn runs_trace(self) -> bool {
        matches!(self, Self::Both | Self::Trace)
    }
}

struct AttributionRow<'a> {
    suite: &'a str,
    benchmark: &'a str,
    path: &'a str,
    stage: &'a str,
    threads: usize,
    sample: usize,
    elapsed_ms: f64,
}

fn write_attribution_header(writer: &mut impl Write) -> std::io::Result<()> {
    writeln!(
        writer,
        "suite,benchmark,path,stage,threads,sample,elapsed_ms"
    )
}

fn write_attribution_row(writer: &mut impl Write, row: &AttributionRow<'_>) -> std::io::Result<()> {
    writeln!(
        writer,
        "{},{},{},{},{},{},{:.6}",
        row.suite, row.benchmark, row.path, row.stage, row.threads, row.sample, row.elapsed_ms,
    )
}

struct AttributionSink {
    writer: BufWriter<std::fs::File>,
    threads: usize,
}

impl AttributionSink {
    fn open(path: &Path, threads: usize) -> BenchResult<Self> {
        let file = OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(path)?;
        let mut writer = BufWriter::new(file);
        write_attribution_header(&mut writer)?;
        Ok(Self { writer, threads })
    }

    fn record(
        &mut self,
        case: &Case,
        path: &'static str,
        stage: &'static str,
        sample: usize,
        elapsed_ms: f64,
    ) -> BenchResult<()> {
        write_attribution_row(
            &mut self.writer,
            &AttributionRow {
                suite: case.suite,
                benchmark: case.benchmark,
                path,
                stage,
                threads: self.threads,
                sample,
                elapsed_ms,
            },
        )?;
        Ok(())
    }

    fn flush(&mut self) -> BenchResult<()> {
        self.writer.flush()?;
        Ok(())
    }
}

/// Borrow the caller-held CPU engine for one operation sequence.
///
/// tenferro-rs #2206 removed backend sessions: the engine the caller holds is
/// already the execution scope, so entering it is a plain borrow. The spelling
/// keeps the direct-tier boundaries in this runner explicit.
trait EngineScope {
    fn with_backend_session<R>(
        &mut self,
        f: impl FnOnce(&mut CpuEngine) -> R,
    ) -> tenferro_tensor::Result<R>;
}

impl EngineScope for CpuEngine {
    fn with_backend_session<R>(
        &mut self,
        f: impl FnOnce(&mut CpuEngine) -> R,
    ) -> tenferro_tensor::Result<R> {
        Ok(f(self))
    }
}

struct Case {
    suite: &'static str,
    benchmark: &'static str,
    dtype: &'static str,
    shape: &'static str,
    notes: &'static str,
    run: fn(&mut CpuEngine) -> tenferro_tensor::Result<()>,
}

fn main() -> BenchResult<()> {
    let args = parse_args()?;
    let append = args.output.exists();
    let file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&args.output)?;
    let mut writer = BufWriter::new(file);
    if !append {
        writeln!(
            writer,
            "suite,benchmark,dtype,threads,shape,backend,median_ms,iqr_ms,launches_per_op,status,notes"
        )?;
    }

    // Bind the process to the requested thread count before any backend or
    // provider initializes, then prove the direct backend honors it.
    enforce_thread_request(args.num_threads)?;
    let _ = REQUESTED_THREADS.set(args.num_threads);
    let mut backend = cpu_backend()?;
    // tenferro-rs #2206: the caller-held engine is the execution scope, so the
    // scope width is the engine's own pool width.
    let scope_threads = backend.num_threads();
    verify_backend_threads(
        "CpuBackend execution scope",
        scope_threads,
        args.num_threads,
    )?;
    eprintln!(
        "benchmark_cpu_public_api: requested_threads={} backend_threads={} scope_rayon_threads={} global_rayon_threads={}",
        args.num_threads,
        backend.num_threads(),
        scope_threads,
        rayon::current_num_threads(),
    );
    let mut attribution = args
        .attribution_output
        .as_ref()
        .map(|path| AttributionSink::open(path, args.num_threads))
        .transpose()?;
    let suite_filter = env::var("PUBLIC_API_SUITE_FILTER").ok();
    let benchmark_filter = env::var("PUBLIC_API_BENCHMARK_FILTER").ok();
    for case in cases().into_iter().filter(|case| {
        let suite_matches = suite_filter
            .as_deref()
            .map_or(true, |suite| suite == case.suite);
        let benchmark_matches = benchmark_filter.as_deref().map_or(true, |benchmarks| {
            benchmarks.is_empty()
                || benchmarks
                    .split(',')
                    .any(|benchmark| benchmark == case.benchmark)
        });
        suite_matches && benchmark_matches
    }) {
        emit_case(
            &mut writer,
            &args,
            &mut backend,
            &case,
            attribution.as_mut(),
        )?;
    }
    writer.flush()?;
    if let Some(attribution) = attribution.as_mut() {
        attribution.flush()?;
    }
    Ok(())
}

fn parse_args() -> BenchResult<Args> {
    let mut output = None;
    let mut num_threads = None;
    let mut iter = env::args().skip(1);
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--output" => output = iter.next().map(PathBuf::from),
            "--num-threads" => {
                num_threads = Some(
                    iter.next()
                        .ok_or("--num-threads requires a value")?
                        .parse::<usize>()?,
                );
            }
            "-h" | "--help" => {
                println!("Usage: benchmark_cpu_public_api --output <csv> [--num-threads N]");
                std::process::exit(0);
            }
            _ => return Err(format!("unknown argument: {arg}").into()),
        }
    }
    let profile = env::var("PUBLICATION_GATE_PROFILE")
        .unwrap_or_else(|_| "quick".to_string())
        .to_ascii_lowercase();
    Ok(Args {
        output: output.ok_or("--output is required")?,
        attribution_output: env::var("PUBLIC_API_ATTRIBUTION_OUTPUT")
            .ok()
            .filter(|value| !value.is_empty())
            .map(PathBuf::from),
        num_threads: num_threads
            .or_else(|| env::var("RAYON_NUM_THREADS").ok()?.parse::<usize>().ok())
            .unwrap_or(1),
        runs: env::var("BENCH_RUNS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(if profile == "full" { 15 } else { 7 }),
        warmups: env::var("BENCH_WARMUPS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(3),
        execution_filter: ExecutionFilter::parse(
            env::var("PUBLIC_API_EXECUTION_FILTER").ok().as_deref(),
        )?,
    })
}

fn cases() -> Vec<Case> {
    let mut cases = vec![
        // Elementwise and reductions (#73).
        elem("add", "f64", "33554432", "binary elementwise", add_f64),
        elem("sub", "f64", "33554432", "binary elementwise", sub_f64),
        elem("mul", "f64", "33554432", "binary elementwise", mul_f64),
        elem("div", "f64", "33554432", "binary elementwise", div_f64),
        elem("rem", "f64", "8388608", "binary elementwise", rem_f64),
        elem("neg", "f64", "33554432", "unary elementwise", neg_f64),
        elem("abs", "f64", "33554432", "unary elementwise", abs_f64),
        elem("sign", "f64", "33554432", "unary elementwise", sign_f64),
        elem(
            "maximum",
            "f64",
            "33554432",
            "binary elementwise",
            maximum_f64,
        ),
        elem(
            "minimum",
            "f64",
            "33554432",
            "binary elementwise",
            minimum_f64,
        ),
        elem(
            "compare_lt",
            "f64",
            "33554432",
            "ordered compare",
            compare_lt_f64,
        ),
        elem("select", "f64", "33554432", "ternary select", select_f64),
        elem(
            "where_select",
            "f64",
            "33554432",
            "uncovered public API; broadcasted boolean selection",
            where_select_f64,
        ),
        elem(
            "clamp",
            "f64",
            "8388608",
            "clamp with tensor bounds",
            clamp_f64,
        ),
        elem("exp", "f64", "8388608", "analytic unary", exp_f64),
        elem("log", "f64", "8388608", "analytic unary", log_f64),
        elem("sin", "f64", "8388608", "analytic unary", sin_f64),
        elem("cos", "f64", "8388608", "analytic unary", cos_f64),
        elem("tanh", "f64", "8388608", "analytic unary", tanh_f64),
        elem("sqrt", "f64", "33554432", "analytic unary", sqrt_f64),
        elem("rsqrt", "f64", "33554432", "analytic unary", rsqrt_f64),
        elem("pow", "f64", "4194304", "binary analytic", pow_f64),
        elem("expm1", "f64", "4194304", "analytic unary", expm1_f64),
        elem("log1p", "f64", "4194304", "analytic unary", log1p_f64),
        elem(
            "chain_log1p_exp_mul",
            "f64",
            "4194304",
            "short elementwise chain",
            chain_f64,
        ),
        elem(
            "reduce_sum_all",
            "f64",
            "8192x4096",
            "full reduction",
            reduce_sum_all_f64,
        ),
        elem(
            "reduce_prod_all",
            "f64",
            "8192x4096",
            "full reduction",
            reduce_prod_all_f64,
        ),
        elem(
            "reduce_max_all",
            "f64",
            "8192x4096",
            "full reduction",
            reduce_max_all_f64,
        ),
        elem(
            "reduce_min_all",
            "f64",
            "8192x4096",
            "full reduction",
            reduce_min_all_f64,
        ),
        elem(
            "reduce_max_contiguous_axis",
            "f64",
            "2048x2048",
            "axis reduction; layout_class=contiguous_axis; col_major_axis=0",
            reduce_max_contiguous_axis_f64,
        ),
        elem(
            "reduce_max_strided_axis",
            "f64",
            "2048x2048",
            "axis reduction; layout_class=strided_axis; col_major_axis=1",
            reduce_max_strided_axis_f64,
        ),
        elem(
            "reduce_min_contiguous_axis",
            "f64",
            "2048x2048",
            "axis reduction; layout_class=contiguous_axis; col_major_axis=0",
            reduce_min_contiguous_axis_f64,
        ),
        elem(
            "reduce_min_strided_axis",
            "f64",
            "2048x2048",
            "axis reduction; layout_class=strided_axis; col_major_axis=1",
            reduce_min_strided_axis_f64,
        ),
        elem(
            "reduce_sum_contiguous_axis",
            "f64",
            "2048x2048",
            "axis reduction; layout_class=contiguous_axis; col_major_axis=0",
            reduce_sum_contiguous_axis_f64,
        ),
        elem(
            "reduce_sum_strided_axis",
            "f64",
            "2048x2048",
            "axis reduction; layout_class=strided_axis; col_major_axis=1",
            reduce_sum_strided_axis_f64,
        ),
        elem(
            "reduce_prod_contiguous_axis",
            "f64",
            "2048x2048",
            "axis reduction; layout_class=contiguous_axis; col_major_axis=0",
            reduce_prod_contiguous_axis_f64,
        ),
        elem(
            "reduce_prod_strided_axis",
            "f64",
            "2048x2048",
            "axis reduction; layout_class=strided_axis; col_major_axis=1",
            reduce_prod_strided_axis_f64,
        ),
        elem(
            "reduce_sum_squares_contiguous_axis",
            "f64",
            "2048x2048",
            "uncovered public API; sum of squares reduction; layout_class=contiguous_axis; col_major_axis=0",
            reduce_sum_squares_contiguous_axis_f64,
        ),
        elem(
            "reduce_sum_squares_strided_axis",
            "f64",
            "2048x2048",
            "uncovered public API; sum of squares reduction; layout_class=strided_axis; col_major_axis=1",
            reduce_sum_squares_strided_axis_f64,
        ),
        elem(
            "masked_log_softmax_contiguous_axis",
            "f64",
            "1024x64",
            "uncovered public API; boolean-masked log-softmax; layout_class=contiguous_axis; col_major_axis=0",
            masked_log_softmax_contiguous_axis_f64,
        ),
        elem(
            "masked_log_softmax_strided_axis",
            "f64",
            "1024x64",
            "uncovered public API; boolean-masked log-softmax; layout_class=strided_axis; col_major_axis=1",
            masked_log_softmax_strided_axis_f64,
        ),
        // Indexing/layout (#72).
        idx(
            "gather",
            "f64",
            "262144",
            "1D StableHLO-style gather",
            gather_f64,
        ),
        idx(
            "scatter",
            "f64",
            "262144",
            "1D StableHLO-style scatter",
            scatter_f64,
        ),
        idx(
            "slice",
            "f64",
            "4194304 -> 2096128",
            "static slice",
            slice_f64,
        ),
        idx(
            "dynamic_slice",
            "f64",
            "4194304 -> 2097152",
            "runtime-start slice",
            dynamic_slice_f64,
        ),
        idx(
            "dynamic_update_slice",
            "f64",
            "2097152",
            "runtime-start update",
            dynamic_update_slice_f64,
        ),
        idx("pad", "f64", "2097152", "edge padding", pad_f64),
        idx(
            "concatenate",
            "f64",
            "1048576+1048576",
            "concatenate along axis 0",
            concatenate_f64,
        ),
        idx("reverse", "f64", "2097152", "reverse axis 0", reverse_f64),
        // Structural/shape APIs.
        shape_op(
            "transpose",
            "f64",
            "4096x4096",
            "materialized matrix transpose",
            transpose_f64,
        ),
        shape_op(
            "reshape",
            "f64",
            "33554432 -> 8192x4096",
            "materialized reshape output",
            reshape_f64,
        ),
        shape_op(
            "broadcast_in_dim",
            "f64",
            "8192x1 -> 8192x4096",
            "materialized broadcast",
            broadcast_f64,
        ),
        shape_op(
            "cast_f64_f32",
            "f64->f32",
            "33554432",
            "dtype cast",
            cast_f64_f32,
        ),
        shape_op(
            "extract_diagonal",
            "f64",
            "8388608x2x2 -> 8388608x2",
            "batched matrix diagonal extraction",
            extract_diagonal_f64,
        ),
        shape_op(
            "embed_diagonal",
            "f64",
            "8192 -> 8192x8192",
            "embed vector as matrix diagonal",
            embed_diagonal_f64,
        ),
        shape_op("tril", "f64", "4096x4096", "lower triangle", tril_f64),
        shape_op("triu", "f64", "4096x4096", "upper triangle", triu_f64),
        view_op(
            "reshape_view",
            "f64",
            "33554432 -> 8192x4096",
            "metadata-only view reshape; no output-sized copy",
            reshape_view_f64,
        ),
        view_op(
            "transpose_view",
            "f64",
            "4096x4096",
            "metadata-only transpose view; no output-sized copy",
            transpose_view_f64,
        ),
        view_op(
            "slice_view",
            "f64",
            "4194304 -> 2096128",
            "metadata-only strided slice view; no output-sized copy",
            slice_view_f64,
        ),
        view_op(
            "broadcast_in_dim_view",
            "f64",
            "8192x1 -> 8192x4096",
            "metadata-only zero-stride broadcast view; no output-sized copy",
            broadcast_view_f64,
        ),
        // Caller-owned output APIs. Read-view spellings share these exact
        // kernels and are mapped to these rows in the coverage manifest.
        reuse(
            "add_into",
            "f64",
            "33554432",
            "caller-owned output",
            add_into_f64,
        ),
        reuse(
            "sub_into",
            "f64",
            "33554432",
            "caller-owned output",
            sub_into_f64,
        ),
        reuse(
            "mul_into",
            "f64",
            "33554432",
            "caller-owned output",
            mul_into_f64,
        ),
        reuse(
            "div_into",
            "f64",
            "33554432",
            "caller-owned output",
            div_into_f64,
        ),
        reuse(
            "neg_into",
            "f64",
            "33554432",
            "caller-owned output",
            neg_into_f64,
        ),
        reuse(
            "conj_into",
            "c64",
            "16777216",
            "physical conjugate into caller-owned output",
            conj_into_c64,
        ),
        reuse(
            "copy_read_into",
            "f64",
            "33554432",
            "copy into caller-owned output",
            copy_read_into_f64,
        ),
        reuse(
            "dot_general_read_into",
            "f64",
            "1024x1024",
            "matrix multiply into caller-owned output",
            dot_into_f64,
        ),
        reuse(
            "dot_general_read_into_accum",
            "f64",
            "1024x1024",
            "out = lhs @ rhs + out",
            dot_into_accum_f64,
        ),
        concrete_einsum(
            "einsum_ij_jk_ik",
            "f64",
            "1024x1024",
            "TensorEinsumExt allocation-returning API",
            einsum_ij_jk_f64,
        ),
        // Batched prepared LU (tenferro-rs#1878). Batch 1024, one rhs column.
        bat(
            "batched_lu_factor",
            "f64",
            "1024x2x2,rhs=1",
            "packed LU factorization only (LinalgBackend::lu_factor)",
            batched_lu_factor_f64::<2>,
        ),
        bat(
            "batched_lu_factor",
            "f64",
            "1024x4x4,rhs=1",
            "packed LU factorization only (LinalgBackend::lu_factor)",
            batched_lu_factor_f64::<4>,
        ),
        bat(
            "batched_lu_factor",
            "f64",
            "1024x8x8,rhs=1",
            "packed LU factorization only (LinalgBackend::lu_factor)",
            batched_lu_factor_f64::<8>,
        ),
        bat(
            "batched_lu_factor",
            "f64",
            "1024x16x16,rhs=1",
            "packed LU factorization only (LinalgBackend::lu_factor)",
            batched_lu_factor_f64::<16>,
        ),
        bat(
            "batched_lu_solve",
            "f64",
            "1024x2x2,rhs=1",
            "solve with prepared LU factors (LinalgBackend::lu_solve_prepared)",
            batched_lu_solve_f64::<2>,
        ),
        bat(
            "batched_lu_solve",
            "f64",
            "1024x4x4,rhs=1",
            "solve with prepared LU factors (LinalgBackend::lu_solve_prepared)",
            batched_lu_solve_f64::<4>,
        ),
        bat(
            "batched_lu_solve",
            "f64",
            "1024x8x8,rhs=1",
            "solve with prepared LU factors (LinalgBackend::lu_solve_prepared)",
            batched_lu_solve_f64::<8>,
        ),
        bat(
            "batched_lu_solve",
            "f64",
            "1024x16x16,rhs=1",
            "solve with prepared LU factors (LinalgBackend::lu_solve_prepared)",
            batched_lu_solve_f64::<16>,
        ),
        bat(
            "batched_triangular_solve",
            "f64",
            "1024x2x2,rhs=1",
            "lower-triangular solve (TensorLinalgExt::triangular_solve)",
            batched_triangular_solve_f64::<2>,
        ),
        bat(
            "batched_triangular_solve",
            "f64",
            "1024x4x4,rhs=1",
            "lower-triangular solve (TensorLinalgExt::triangular_solve)",
            batched_triangular_solve_f64::<4>,
        ),
        bat(
            "batched_triangular_solve",
            "f64",
            "1024x8x8,rhs=1",
            "lower-triangular solve (TensorLinalgExt::triangular_solve)",
            batched_triangular_solve_f64::<8>,
        ),
        bat(
            "batched_triangular_solve",
            "f64",
            "1024x16x16,rhs=1",
            "lower-triangular solve (TensorLinalgExt::triangular_solve)",
            batched_triangular_solve_f64::<16>,
        ),
        // Uncovered linalg (#71).
        lin("cholesky", "f64", "1536x1536", "SPD input", cholesky_f64),
        lin("eig", "f64", "160x160", "general input", eig_f64),
        lin(
            "eigvals",
            "f64",
            "192x192",
            "general input values only",
            eigvals_f64,
        ),
        lin(
            "eigvalsh",
            "f64",
            "512x512",
            "SPD input values only",
            eigvalsh_f64,
        ),
        lin(
            "triangular_solve",
            "f64",
            "4096x4096,rhs=64",
            "lower-triangular solve",
            triangular_solve_f64,
        ),
        lin("det", "f64", "1024x1024", "well-conditioned input", det_f64),
        lin(
            "slogdet",
            "f64",
            "1024x1024",
            "well-conditioned input",
            slogdet_f64,
        ),
        lin("inv", "f64", "768x768", "well-conditioned input", inv_f64),
        lin("pinv", "f64", "512x256", "rectangular input", pinv_f64),
        lin(
            "pinv_with_rtol",
            "f64",
            "512x256",
            "rectangular input; rtol=1e-12",
            pinv_with_rtol_f64,
        ),
        lin("lu", "f64", "1024x1024", "partial-pivot LU", lu_f64),
        lin(
            "lstsq",
            "f64",
            "768x384,rhs=16",
            "tall full-column-rank QR least-squares solve",
            lstsq_f64,
        ),
        lin(
            "svd_full",
            "f64",
            "768x384",
            "full-matrices SVD; unsupported providers are reported explicitly",
            svd_full_f64,
        ),
        lin("norm_fro", "f64", "2048x2048", "Frobenius norm", norm_f64),
        // Complex coverage (#74).
        cplx("conj", "c64", "16777216", "complex elementwise", conj_c64),
        cplx("mul", "c64", "8388608", "complex elementwise", mul_c64),
        cplx("div", "c64", "8388608", "complex elementwise", div_c64),
        cplx("exp", "c64", "4194304", "complex analytic", exp_c64),
        cplx("log", "c64", "4194304", "complex analytic", log_c64),
        cplx(
            "dot_general",
            "c64",
            "640x640",
            "complex matrix multiply",
            dot_c64,
        ),
        cplx(
            "dot_general_with_conj",
            "c64",
            "640x640",
            "conjugated-lhs complex matrix multiply",
            dot_with_conj_c64,
        ),
        cplx(
            "tensordot",
            "c64",
            "640x640",
            "complex matrix contraction over one axis",
            tensordot_c64,
        ),
        cplx("svd", "c64", "160x160", "complex SVD", svd_c64),
        cplx("qr", "c64", "256x256", "complex QR", qr_c64),
        cplx("eig", "c64", "112x112", "complex eig", eig_c64),
        cplx("solve", "c64", "384x384,rhs=8", "complex solve", solve_c64),
        cplx(
            "cholesky",
            "c64",
            "448x448",
            "Hermitian positive definite",
            cholesky_c64,
        ),
        cplx(
            "norm_fro",
            "c64",
            "2048x1536",
            "complex Frobenius norm",
            norm_c64,
        ),
    ];
    cases.extend(batch_family_cases());
    cases.extend(candidates::cases());
    cases.extend(followups::cases());
    cases
}

fn elem(
    benchmark: &'static str,
    dtype: &'static str,
    shape: &'static str,
    notes: &'static str,
    run: fn(&mut CpuEngine) -> tenferro_tensor::Result<()>,
) -> Case {
    Case {
        suite: "cpu/elementwise_reduction",
        benchmark,
        dtype,
        shape,
        notes,
        run,
    }
}

fn idx(
    benchmark: &'static str,
    dtype: &'static str,
    shape: &'static str,
    notes: &'static str,
    run: fn(&mut CpuEngine) -> tenferro_tensor::Result<()>,
) -> Case {
    Case {
        suite: "cpu/indexing_layout",
        benchmark,
        dtype,
        shape,
        notes,
        run,
    }
}

fn lin(
    benchmark: &'static str,
    dtype: &'static str,
    shape: &'static str,
    notes: &'static str,
    run: fn(&mut CpuEngine) -> tenferro_tensor::Result<()>,
) -> Case {
    Case {
        suite: "cpu/linalg_uncovered",
        benchmark,
        dtype,
        shape,
        notes,
        run,
    }
}

fn bat(
    benchmark: &'static str,
    dtype: &'static str,
    shape: &'static str,
    notes: &'static str,
    run: fn(&mut CpuEngine) -> tenferro_tensor::Result<()>,
) -> Case {
    Case {
        suite: "cpu/linalg_batched",
        benchmark,
        dtype,
        shape,
        notes,
        run,
    }
}

fn shape_op(
    benchmark: &'static str,
    dtype: &'static str,
    shape: &'static str,
    notes: &'static str,
    run: fn(&mut CpuEngine) -> tenferro_tensor::Result<()>,
) -> Case {
    Case {
        suite: "cpu/structural_shape",
        benchmark,
        dtype,
        shape,
        notes,
        run,
    }
}

fn reuse(
    benchmark: &'static str,
    dtype: &'static str,
    shape: &'static str,
    notes: &'static str,
    run: fn(&mut CpuEngine) -> tenferro_tensor::Result<()>,
) -> Case {
    Case {
        suite: "cpu/output_reuse",
        benchmark,
        dtype,
        shape,
        notes,
        run,
    }
}

fn view_op(
    benchmark: &'static str,
    dtype: &'static str,
    shape: &'static str,
    notes: &'static str,
    run: fn(&mut CpuEngine) -> tenferro_tensor::Result<()>,
) -> Case {
    Case {
        suite: "cpu/view_metadata",
        benchmark,
        dtype,
        shape,
        notes,
        run,
    }
}

fn concrete_einsum(
    benchmark: &'static str,
    dtype: &'static str,
    shape: &'static str,
    notes: &'static str,
    run: fn(&mut CpuEngine) -> tenferro_tensor::Result<()>,
) -> Case {
    Case {
        suite: "cpu/einsum_concrete",
        benchmark,
        dtype,
        shape,
        notes,
        run,
    }
}

fn cplx(
    benchmark: &'static str,
    dtype: &'static str,
    shape: &'static str,
    notes: &'static str,
    run: fn(&mut CpuEngine) -> tenferro_tensor::Result<()>,
) -> Case {
    Case {
        suite: "cpu/complex",
        benchmark,
        dtype,
        shape,
        notes,
        run,
    }
}

fn emit_case(
    writer: &mut impl Write,
    args: &Args,
    backend: &mut CpuEngine,
    case: &Case,
    mut attribution: Option<&mut AttributionSink>,
) -> BenchResult<()> {
    if candidates::handles(case) {
        return candidates::emit(writer, args, backend, case);
    }
    if case.suite == followups::SUITE {
        return followups::emit(writer, args, backend, case);
    }
    if args.execution_filter.runs_direct() {
        match time_case(args, backend, case, attribution.as_deref_mut()) {
            Ok((median_ms, iqr_ms)) => {
                writeln!(
                    writer,
                    "{},{},{},{},\"{}\",{},{median_ms:.6},{iqr_ms:.6},,ok,\"{}\"",
                    case.suite,
                    case.benchmark,
                    case.dtype,
                    args.num_threads,
                    csv_escape(case.shape),
                    if matches!(case.benchmark, "lstsq" | "svd_full") {
                        "tenferro-eager"
                    } else {
                        "tenferro-direct"
                    },
                    csv_escape(&if case.suite == "cpu/view_metadata" {
                        format!("{}; operations_per_sample=16; median_batch_ms={:.6}; session=not_required", case.notes, median_ms * 16.0)
                    } else {
                        case.notes.to_string()
                    }),
                )?;
            }
            Err(err) => {
                let status = error_status(&err.to_string());
                writeln!(
                    writer,
                    "{},{},{},{},\"{}\",{},,,,{status},\"{}\"",
                    case.suite,
                    case.benchmark,
                    case.dtype,
                    args.num_threads,
                    csv_escape(case.shape),
                    if matches!(case.benchmark, "lstsq" | "svd_full") {
                        "tenferro-eager"
                    } else {
                        "tenferro-direct"
                    },
                    csv_escape(&err.to_string()),
                )?;
            }
        }
    }
    if args.execution_filter.runs_trace() {
        emit_trace_case(writer, args, case, attribution)?;
    }
    Ok(())
}

fn emit_trace_case(
    writer: &mut impl Write,
    args: &Args,
    case: &Case,
    attribution: Option<&mut AttributionSink>,
) -> BenchResult<()> {
    if case.suite == "cpu/view_metadata" {
        writeln!(
            writer,
            "{},{},{},{},\"{}\",tenferro-trace,,,,unsupported,\"{}\"",
            case.suite,
            case.benchmark,
            case.dtype,
            args.num_threads,
            csv_escape(case.shape),
            "TensorValue view metadata APIs are concrete-only; traced tensors use graph operations",
        )?;
        return Ok(());
    }
    if case.suite == "cpu/output_reuse" {
        writeln!(
            writer,
            "{},{},{},{},\"{}\",tenferro-trace,,,,unsupported,\"{}\"",
            case.suite,
            case.benchmark,
            case.dtype,
            args.num_threads,
            csv_escape(case.shape),
            "compiled traced execution owns its output tensors; no caller-output API",
        )?;
        return Ok(());
    }
    if case.suite == "cpu/einsum_concrete" {
        writeln!(
            writer,
            "{},{},{},{},\"{}\",tenferro-trace,,,,unsupported,\"{}\"",
            case.suite,
            case.benchmark,
            case.dtype,
            args.num_threads,
            csv_escape(case.shape),
            "TensorEinsumExt is a concrete Tensor API; traced einsum is measured by cpu/einsum",
        )?;
        return Ok(());
    }
    if case.suite == "cpu/complex" && case.benchmark == "dot_general_with_conj" {
        writeln!(
            writer,
            "{},{},{},{},\"{}\",tenferro-trace,,,,unsupported,\"{}\"",
            case.suite,
            case.benchmark,
            case.dtype,
            args.num_threads,
            csv_escape(case.shape),
            "no public TracedTensor dot_general_with_conj API; an explicit conj+dot graph is different work",
        )?;
        return Ok(());
    }
    if case.suite == "cpu/linalg_batched"
        && matches!(case.benchmark, "batched_lu_factor" | "batched_lu_solve")
    {
        writeln!(
            writer,
            "{},{},{},{},\"{}\",tenferro-trace,,,,unsupported,\"{}\"",
            case.suite,
            case.benchmark,
            case.dtype,
            args.num_threads,
            csv_escape(case.shape),
            "LinalgOp is not public, so a trace cannot hold a bare LuFactor or LuSolvePrepared; traced solve (LuFactor plus LuSolvePrepared) and its backward are measured by cpu/cpu_ops batched_solve and grad_sum_batched_solve_backward",
        )?;
        return Ok(());
    }
    if case.suite == BATCH_FAMILY_SUITE && case.benchmark == "batched_svdvals" {
        writeln!(
            writer,
            "{},{},{},{},\"{}\",tenferro-trace,,,,unsupported,\"{}\"",
            case.suite,
            case.benchmark,
            case.dtype,
            args.num_threads,
            csv_escape(case.shape),
            "tenferro-rs has no TracedTensor svdvals API; traced singular values come from svd",
        )?;
        return Ok(());
    }
    if case.suite == "cpu/indexing_layout" && case.benchmark == "dynamic_update_slice" {
        writeln!(
            writer,
            "{},{},{},{},\"{}\",tenferro-trace,,,,unsupported,\"{}\"",
            case.suite,
            case.benchmark,
            case.dtype,
            args.num_threads,
            csv_escape(case.shape),
            "tenferro-rs has no TracedTensor dynamic_update_slice API",
        )?;
        return Ok(());
    }

    match time_trace_case(args, case, attribution) {
        Ok((median_ms, iqr_ms)) => {
            writeln!(
                writer,
                "{},{},{},{},\"{}\",tenferro-trace,{median_ms:.6},{iqr_ms:.6},,ok,\"{}\"",
                case.suite,
                case.benchmark,
                case.dtype,
                args.num_threads,
                csv_escape(case.shape),
                csv_escape(&if case.suite == "cpu/view_metadata" {
                    format!(
                        "{}; operations_per_sample=16; median_batch_ms={:.6}; session=not_required",
                        case.notes,
                        median_ms * 16.0
                    )
                } else {
                    case.notes.to_string()
                }),
            )?;
        }
        Err(err) => {
            let status = error_status(&err.to_string());
            writeln!(
                writer,
                "{},{},{},{},\"{}\",tenferro-trace,,,,{status},\"{}\"",
                case.suite,
                case.benchmark,
                case.dtype,
                args.num_threads,
                csv_escape(case.shape),
                csv_escape(&err.to_string()),
            )?;
        }
    }
    Ok(())
}

type SessionOperation = fn(&mut CpuEngine) -> tenferro_tensor::Result<()>;
fn session_operation(case: &Case) -> Option<SessionOperation> {
    if case.suite == "cpu/linalg_batched" {
        return batched_session_operation(case);
    }
    match (case.benchmark, case.dtype) {
        ("norm_fro", "c64") => Some(norm_c64_in_session),
        ("cholesky", "c64") => Some(cholesky_c64_in_session),
        ("solve", "c64") => Some(solve_c64_in_session),
        ("eig", "c64") => Some(eig_c64_in_session),
        ("qr", "c64") => Some(qr_c64_in_session),
        ("svd", "c64") => Some(svd_c64_in_session),
        ("norm_fro", "f64") => Some(norm_f64_in_session),
        ("lu", "f64") => Some(lu_f64_in_session),
        ("pinv_with_rtol", "f64") => Some(pinv_with_rtol_f64_in_session),
        ("pinv", "f64") => Some(pinv_f64_in_session),
        ("inv", "f64") => Some(inv_f64_in_session),
        ("slogdet", "f64") => Some(slogdet_f64_in_session),
        ("det", "f64") => Some(det_f64_in_session),
        ("triangular_solve", "f64") => Some(triangular_solve_f64_in_session),
        ("eigvalsh", "f64") => Some(eigvalsh_f64_in_session),
        ("eigvals", "f64") => Some(eigvals_f64_in_session),
        ("eig", "f64") => Some(eig_f64_in_session),
        ("cholesky", "f64") => Some(cholesky_f64_in_session),
        _ => None,
    }
}

fn batched_session_operation(case: &Case) -> Option<SessionOperation> {
    let op: SessionOperation = match (case.benchmark, batched_matrix_size(case)?) {
        ("batched_lu_factor", 2) => batched_lu_factor_in_session::<2>,
        ("batched_lu_factor", 4) => batched_lu_factor_in_session::<4>,
        ("batched_lu_factor", 8) => batched_lu_factor_in_session::<8>,
        ("batched_lu_factor", 16) => batched_lu_factor_in_session::<16>,
        ("batched_lu_solve", 2) => batched_lu_solve_in_session::<2>,
        ("batched_lu_solve", 4) => batched_lu_solve_in_session::<4>,
        ("batched_lu_solve", 8) => batched_lu_solve_in_session::<8>,
        ("batched_lu_solve", 16) => batched_lu_solve_in_session::<16>,
        ("batched_triangular_solve", 2) => batched_triangular_solve_in_session::<2>,
        ("batched_triangular_solve", 4) => batched_triangular_solve_in_session::<4>,
        ("batched_triangular_solve", 8) => batched_triangular_solve_in_session::<8>,
        ("batched_triangular_solve", 16) => batched_triangular_solve_in_session::<16>,
        _ => return None,
    };
    Some(op)
}

/// Matrix size `n` from a `cpu/linalg_batched` shape label `BxNxN,rhs=R`.
fn batched_matrix_size(case: &Case) -> Option<usize> {
    let dims = case.shape.split(',').next()?;
    dims.split('x').nth(1)?.parse().ok()
}

fn time_case(
    args: &Args,
    backend: &mut CpuEngine,
    case: &Case,
    attribution: Option<&mut AttributionSink>,
) -> BenchResult<(f64, f64)> {
    if case.suite == "cpu/view_metadata" {
        return time_view_case(args, case, attribution);
    }
    if matches!(
        case.benchmark,
        "reduce_sum_squares_contiguous_axis"
            | "reduce_sum_squares_strided_axis"
            | "masked_log_softmax_contiguous_axis"
            | "masked_log_softmax_strided_axis"
            | "where_select"
    ) {
        return candidates::time_session_case(args, backend, case, attribution);
    }
    let times = if case.suite == BATCH_FAMILY_SUITE {
        let spec = BatchFamilySpec::parse(case)?;
        backend.with_backend_session(|session| {
            sample_case(args, || batch_family_in_session(&spec, session))
        })??
    } else if let Some(operation) = session_operation(case) {
        backend.with_backend_session(|session| sample_case(args, || operation(session)))??
    } else {
        sample_case(args, || (case.run)(backend))?
    };
    if let Some(attribution) = attribution {
        for (sample, &elapsed_ms) in times.iter().enumerate() {
            attribution.record(case, "direct", "steady_execute", sample, elapsed_ms)?;
        }
    }
    Ok(median_iqr(&times))
}

// Callback outputs are retained in preallocated per-thread slots until the
// timer stops. Session callbacks run on the session's thread as well.
thread_local! {
    static OUTPUTS: RefCell<Vec<Tensor>> = RefCell::new(Vec::with_capacity(16));
    static EAGER_OUTPUTS: RefCell<Vec<EagerTensor>> = RefCell::new(Vec::with_capacity(8));
}
fn clear_outputs() {
    OUTPUTS.with(|outputs| outputs.borrow_mut().clear());
    EAGER_OUTPUTS.with(|outputs| outputs.borrow_mut().clear());
}
fn sample_case(
    args: &Args,
    mut run: impl FnMut() -> tenferro_tensor::Result<()>,
) -> tenferro_tensor::Result<Vec<f64>> {
    for _ in 0..args.warmups.max(1) {
        let result = run();
        clear_outputs();
        result?;
    }
    let mut times = Vec::with_capacity(args.runs);
    for _ in 0..args.runs {
        let start = Instant::now();
        let result = run();
        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
        clear_outputs();
        result?;
        times.push(elapsed);
    }
    Ok(times)
}

// TensorValue views consume their owner. Prepare a fresh owner before the
// clock starts, and retain the output until after it stops (no allocation,
// data copy, or backing-storage destruction in metadata-only timings).
fn time_view_case(
    args: &Args,
    case: &Case,
    attribution: Option<&mut AttributionSink>,
) -> BenchResult<(f64, f64)> {
    let shape: &[usize] = match case.benchmark {
        "reshape_view" => &[33_554_432],
        "transpose_view" => &[4096, 4096],
        "slice_view" => &[4_194_304],
        "broadcast_in_dim_view" => &[8192, 1],
        _ => return Err("unknown metadata-only view benchmark".into()),
    };
    let slice = SliceConfig {
        starts: vec![1024],
        limits: vec![4_194_304 - 1024],
        strides: vec![2],
    };
    let warmups = args.warmups.max(1);
    let mut times = Vec::with_capacity(args.runs);
    // Metadata calls are short. Batch 16 owners (at most 4 GiB of input
    // storage for the largest case) instead of timing one view conversion.
    const COUNT: usize = 16;
    for sample in 0..warmups + args.runs {
        let mut inputs = (0..COUNT)
            .map(|_| tensor_value_f64(shape, 1).duplicate().map(Some))
            .collect::<tenferro_tensor::Result<Vec<_>>>()?;
        let mut outputs = Vec::with_capacity(COUNT);
        let start = Instant::now();
        for input in &mut inputs {
            let input = input.take().expect("prepared owner");
            outputs.push(match case.benchmark {
                "reshape_view" => input.reshape_view([8192, 4096])?,
                "transpose_view" => input.transpose_view([1, 0])?,
                "slice_view" => input.slice_view(&slice)?,
                "broadcast_in_dim_view" => input.broadcast_in_dim_view([8192, 4096], [0, 1])?,
                _ => unreachable!(),
            });
        }
        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
        black_box(&outputs);
        if sample >= warmups {
            times.push(elapsed / COUNT as f64);
        }
    }
    if let Some(attribution) = attribution {
        for (sample, &elapsed_ms) in times.iter().enumerate() {
            attribution.record(case, "direct", "steady_execute", sample, elapsed_ms)?;
        }
    }
    Ok(median_iqr(&times))
}

fn time_trace_case(
    args: &Args,
    case: &Case,
    attribution: Option<&mut AttributionSink>,
) -> BenchResult<(f64, f64)> {
    // Fixture creation, graph construction, and compilation are deliberately
    // outside the measured region. Timings cover execution of the reused
    // compiled graph, including creation of its owned output tensors.
    let start = Instant::now();
    let outputs = build_trace_case(case)?;
    let graph_build_ms = start.elapsed().as_secs_f64() * 1000.0;
    let output_refs: Vec<&TracedTensor> = outputs.iter().collect();
    let start = Instant::now();
    let program = GraphCompiler::new().compile_outputs(&output_refs)?;
    let compile_ms = start.elapsed().as_secs_f64() * 1000.0;
    let start = Instant::now();
    let (runtime, mut engine) = cpu_trace_runtime()?;
    let target = ExecutionEngine::target(&engine);
    let prepared = runtime.prepare(&program, &[], std::slice::from_ref(&target))?;
    let runtime_build_ms = start.elapsed().as_secs_f64() * 1000.0;

    // The caller-held engine is built once, outside every timer (tenferro-rs
    // #2206), and every sample borrows it.
    let mut first_execute_ms = None;
    for warmup in 0..args.warmups.max(1) {
        let start = Instant::now();
        let outputs = runtime.run(&mut [&mut engine], &prepared, &[])?;
        if warmup == 0 {
            first_execute_ms = Some(start.elapsed().as_secs_f64() * 1000.0);
        }
        black_box(outputs);
    }
    let mut times = Vec::with_capacity(args.runs);
    for _ in 0..args.runs {
        let start = Instant::now();
        let outputs = runtime.run(&mut [&mut engine], &prepared, &[])?;
        times.push(start.elapsed().as_secs_f64() * 1000.0);
        black_box(outputs);
    }
    if let Some(attribution) = attribution {
        attribution.record(case, "trace", "graph_build", 0, graph_build_ms)?;
        attribution.record(case, "trace", "compile", 0, compile_ms)?;
        attribution.record(case, "trace", "runtime_build", 0, runtime_build_ms)?;
        if let Some(elapsed_ms) = first_execute_ms {
            attribution.record(case, "trace", "first_execute", 0, elapsed_ms)?;
        }
        for (sample, &elapsed_ms) in times.iter().enumerate() {
            attribution.record(case, "trace", "steady_execute", sample, elapsed_ms)?;
        }
    }
    Ok(median_iqr(&times))
}

/// Build the trace runtime for the caller-held engine it will run on.
fn cpu_trace_runtime() -> BenchResult<(Runtime, CpuEngine)> {
    let backend = cpu_backend()?;
    let engine_id = tenferro_cpu::runtime_engine_id()?;
    let mut builder = Runtime::builder();
    builder.register_engine(tenferro_cpu::runtime_engine_registration(&backend)?)?;
    builder.install_extension_module(tenferro_linalg::extension_module::<CpuEngine>(engine_id)?)?;
    Ok((builder.build()?, backend))
}

fn median_iqr(times: &[f64]) -> (f64, f64) {
    let mut values = times.to_vec();
    values.sort_by(|a, b| a.total_cmp(b));
    let median = if values.len() % 2 == 0 {
        (values[values.len() / 2 - 1] + values[values.len() / 2]) / 2.0
    } else {
        values[values.len() / 2]
    };
    let iqr = values[(3 * values.len()) / 4] - values[values.len() / 4];
    (median, iqr)
}

// Thread count requested on the command line, recorded once in `main` after
// `enforce_thread_request` succeeds. Every backend (direct, trace runtime, and
// eager runtime) is built from it; `CpuBackend::new()` would instead size its
// pool from the environment and fall back to every available core.
static REQUESTED_THREADS: OnceLock<usize> = OnceLock::new();

fn requested_threads() -> usize {
    *REQUESTED_THREADS
        .get()
        .expect("main records the requested thread count before building backends")
}

fn cpu_backend() -> BenchResult<CpuEngine> {
    let threads = requested_threads();
    // tenferro-rs #2004 made the CPU backend a compile-time choice, so this
    // build's own backend is what gets measured. tenferro-rs #2206 made the
    // engine caller-held: it owns a private pool sized by the request.
    let backend = tenferro_einsum_benchmark::cpu_engine(Some(threads))?;
    verify_backend_threads("CpuBackend", backend.num_threads(), threads)?;
    Ok(backend)
}

fn csv_escape(value: &str) -> String {
    value.replace('"', "\"\"")
}

fn error_status(message: &str) -> &'static str {
    if message.to_ascii_lowercase().contains("unsupported") {
        "unsupported"
    } else {
        "failed"
    }
}

fn consume(tensor: Tensor) {
    black_box(&tensor);
    OUTPUTS.with(|outputs| outputs.borrow_mut().push(tensor));
}

fn consume_many(values: impl IntoIterator<Item = Tensor>) {
    for value in values {
        consume(value);
    }
}

fn data_f64(n: usize, seed: u64) -> Vec<f64> {
    (0..n).map(|i| pseudo_value(i, seed)).collect()
}

fn positive_data_f64(n: usize, seed: u64) -> Vec<f64> {
    (0..n).map(|i| 0.25 + pseudo_value(i, seed).abs()).collect()
}

fn data_i64(n: usize, modulus: usize) -> Vec<i64> {
    (0..n).map(|i| ((i * 37 + 11) % modulus) as i64).collect()
}

fn data_bool(n: usize) -> Vec<bool> {
    (0..n).map(|i| i % 3 == 0).collect()
}

fn data_c64(n: usize, seed: u64) -> Vec<Complex64> {
    (0..n)
        .map(|i| Complex64::new(pseudo_value(i, seed), pseudo_value(i, seed + 1)))
        .collect()
}

fn pseudo_value(i: usize, seed: u64) -> f64 {
    let x = (i as u64)
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(seed.wrapping_mul(1_442_695_040_888_963_407));
    ((x % 2048) as f64 - 1024.0) / 1024.0
}

type TensorCache = OnceLock<Mutex<HashMap<String, &'static Tensor>>>;

fn cached_tensor(
    cache: &'static TensorCache,
    key: String,
    build: impl FnOnce() -> Tensor,
) -> &'static Tensor {
    let mut entries = cache
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap();
    if let Some(tensor) = entries.get(&key) {
        return tensor;
    }
    // Benchmark fixtures live for the short lifetime of this runner process.
    // Leaking them gives timed operations direct immutable references while
    // keeping all fixture allocation in the warmup phase.
    let tensor: &'static Tensor = Box::leak(Box::new(build()));
    entries.insert(key, tensor);
    tensor
}

fn tensor_f64(shape: &[usize], seed: u64) -> &'static Tensor {
    static CACHE: TensorCache = OnceLock::new();
    let key = format!("{shape:?}:{seed}");
    cached_tensor(&CACHE, key, || {
        Tensor::from_vec_col_major(shape.to_vec(), data_f64(shape.iter().product(), seed)).unwrap()
    })
}

fn tensor_f64_positive(shape: &[usize], seed: u64) -> &'static Tensor {
    static CACHE: TensorCache = OnceLock::new();
    let key = format!("{shape:?}:{seed}");
    cached_tensor(&CACHE, key, || {
        Tensor::from_vec_col_major(
            shape.to_vec(),
            positive_data_f64(shape.iter().product(), seed),
        )
        .unwrap()
    })
}

fn tensor_f64_constant(shape: &[usize], value: f64) -> &'static Tensor {
    static CACHE: TensorCache = OnceLock::new();
    let key = format!("{shape:?}:{}", value.to_bits());
    cached_tensor(&CACHE, key, || {
        Tensor::from_vec_col_major(shape.to_vec(), vec![value; shape.iter().product()]).unwrap()
    })
}

fn tensor_i64_indices(shape: &[usize], modulus: usize) -> &'static Tensor {
    static CACHE: TensorCache = OnceLock::new();
    let key = format!("{shape:?}:{modulus}");
    cached_tensor(&CACHE, key, || {
        Tensor::from_vec_col_major(shape.to_vec(), data_i64(shape.iter().product(), modulus))
            .unwrap()
    })
}

fn tensor_i64_constant(shape: &[usize], value: i64) -> &'static Tensor {
    static CACHE: TensorCache = OnceLock::new();
    let key = format!("{shape:?}:{value}");
    cached_tensor(&CACHE, key, || {
        Tensor::from_vec_col_major(shape.to_vec(), vec![value; shape.iter().product()]).unwrap()
    })
}

fn tensor_bool(shape: &[usize]) -> &'static Tensor {
    static CACHE: TensorCache = OnceLock::new();
    let key = format!("{shape:?}");
    cached_tensor(&CACHE, key, || {
        Tensor::from_vec_col_major(shape.to_vec(), data_bool(shape.iter().product())).unwrap()
    })
}

fn tensor_c64(shape: &[usize], seed: u64) -> &'static Tensor {
    static CACHE: TensorCache = OnceLock::new();
    let key = format!("{shape:?}:{seed}");
    cached_tensor(&CACHE, key, || {
        Tensor::from_vec_col_major(shape.to_vec(), data_c64(shape.iter().product(), seed)).unwrap()
    })
}

fn tensor_c64_constant(shape: &[usize], value: Complex64) -> &'static Tensor {
    static CACHE: TensorCache = OnceLock::new();
    let key = format!("{shape:?}:{}:{}", value.re.to_bits(), value.im.to_bits());
    cached_tensor(&CACHE, key, || {
        Tensor::from_vec_col_major(shape.to_vec(), vec![value; shape.iter().product()]).unwrap()
    })
}

fn well_conditioned(n: usize, seed: u64) -> &'static Tensor {
    static CACHE: TensorCache = OnceLock::new();
    cached_tensor(&CACHE, format!("{n}:{seed}"), || {
        let mut values = data_f64(n * n, seed);
        for j in 0..n {
            values[j + j * n] += 2.0 + j as f64 / n as f64;
        }
        Tensor::from_vec_col_major(vec![n, n], values).unwrap()
    })
}

/// Rectangular twin of `well_conditioned` for the tall least-squares row: the
/// ramp fixture with the same diagonal boost on the first `min(m, n)` entries.
/// The ramp alone repeats its columns every `2048 / gcd(m * 1837 mod 2048, 2048)`
/// columns (8 for `m = 768`), so a (768, 384) ramp has rank 8 and the GELS
/// driver rejects it as rank deficient (#299).
fn well_conditioned_rect(m: usize, n: usize, seed: u64) -> &'static Tensor {
    static CACHE: TensorCache = OnceLock::new();
    cached_tensor(&CACHE, format!("{m}x{n}:{seed}"), || {
        let mut values = data_f64(m * n, seed);
        for j in 0..m.min(n) {
            values[j + j * m] += 2.0 + j as f64 / n as f64;
        }
        Tensor::from_vec_col_major(vec![m, n], values).unwrap()
    })
}

/// Batch count for `cpu/linalg_batched`; batch is the trailing axis.
const LU_BATCH: usize = 1024;

/// `[n, n, LU_BATCH]` col-major: `data_f64` over the whole buffer with
/// `2 + j/n` added to each matrix diagonal, matching `well_conditioned`.
fn batched_well_conditioned(n: usize, seed: u64) -> &'static Tensor {
    static CACHE: TensorCache = OnceLock::new();
    cached_tensor(&CACHE, format!("{n}:{seed}"), || {
        let mut values = data_f64(n * n * LU_BATCH, seed);
        for batch in 0..LU_BATCH {
            for j in 0..n {
                values[batch * n * n + j + j * n] += 2.0 + j as f64 / n as f64;
            }
        }
        Tensor::from_vec_col_major(vec![n, n, LU_BATCH], values).unwrap()
    })
}

/// `[n, n, LU_BATCH]` col-major lower-triangular batch: diagonal `2 + row/n`,
/// strict lower part `0.05 * data_f64` at the same linear index.
fn batched_lower_triangular(n: usize, seed: u64) -> &'static Tensor {
    static CACHE: TensorCache = OnceLock::new();
    cached_tensor(&CACHE, format!("{n}:{seed}"), || {
        let mut values = vec![0.0; n * n * LU_BATCH];
        for batch in 0..LU_BATCH {
            let offset = batch * n * n;
            for col in 0..n {
                for row in col..n {
                    let index = offset + row + col * n;
                    values[index] = if row == col {
                        2.0 + row as f64 / n as f64
                    } else {
                        0.05 * pseudo_value(index, seed)
                    };
                }
            }
        }
        Tensor::from_vec_col_major(vec![n, n, LU_BATCH], values).unwrap()
    })
}

fn lower_triangular(n: usize, seed: u64) -> &'static Tensor {
    static CACHE: TensorCache = OnceLock::new();
    cached_tensor(&CACHE, format!("{n}:{seed}"), || {
        let mut values = vec![0.0; n * n];
        for col in 0..n {
            for row in col..n {
                values[row + col * n] = if row == col {
                    2.0 + row as f64 / n as f64
                } else {
                    0.05 * pseudo_value(row + col * n, seed)
                };
            }
        }
        Tensor::from_vec_col_major(vec![n, n], values).unwrap()
    })
}

fn spd(n: usize, seed: u64) -> &'static Tensor {
    static CACHE: TensorCache = OnceLock::new();
    cached_tensor(&CACHE, format!("{n}:{seed}"), || {
        let source = data_f64(n * n, seed);
        let scale = 0.125 / n as f64;
        let mut values = vec![0.0; n * n];
        for col in 0..n {
            for row in 0..n {
                values[row + col * n] = scale * (source[row + col * n] + source[col + row * n]);
            }
            values[col + col * n] += 2.0 + col as f64 / n as f64;
        }
        Tensor::from_vec_col_major(vec![n, n], values).unwrap()
    })
}

fn hpd_c64(n: usize, seed: u64) -> &'static Tensor {
    static CACHE: TensorCache = OnceLock::new();
    cached_tensor(&CACHE, format!("{n}:{seed}"), || {
        let _ = seed;
        let mut values = vec![Complex64::new(0.0, 0.0); n * n];
        for col in 0..n {
            values[col + col * n] = Complex64::new(2.0 + col as f64 / n as f64, 0.0);
        }
        Tensor::from_vec_col_major(vec![n, n], values).unwrap()
    })
}

fn well_conditioned_c64(n: usize, seed: u64) -> &'static Tensor {
    static CACHE: TensorCache = OnceLock::new();
    cached_tensor(&CACHE, format!("{n}:{seed}"), || {
        let mut values = data_c64(n * n, seed);
        for j in 0..n {
            values[j + j * n] += Complex64::new(3.0 + j as f64 / n as f64, 0.0);
        }
        Tensor::from_vec_col_major(vec![n, n], values).unwrap()
    })
}

fn traced(trace: &TraceContext, tensor: &Tensor) -> BenchResult<TracedTensor> {
    Ok(trace.from_tensor_concrete_shape(tensor.duplicate()?)?)
}

fn build_trace_case(case: &Case) -> BenchResult<Vec<TracedTensor>> {
    let one = |value| Ok(vec![value]);
    // Every traced value of one case belongs to this case's context.
    let trace = &TraceContext::new();
    if case.suite == BATCH_FAMILY_SUITE {
        return build_batch_family_trace(trace, &BatchFamilySpec::parse(case)?);
    }
    match (case.suite, case.benchmark) {
        ("cpu/elementwise_reduction", "add") => one(traced(trace, tensor_f64(&[EW_FAST_N], 1))?
            .add(&traced(trace, tensor_f64(&[EW_FAST_N], 2))?)?),
        ("cpu/elementwise_reduction", "sub") => one(traced(trace, tensor_f64(&[EW_FAST_N], 1))?
            .sub(&traced(trace, tensor_f64(&[EW_FAST_N], 2))?)?),
        ("cpu/elementwise_reduction", "mul") => one(traced(trace, tensor_f64(&[EW_FAST_N], 1))?
            .mul(&traced(trace, tensor_f64(&[EW_FAST_N], 2))?)?),
        ("cpu/elementwise_reduction", "div") => one(traced(trace, tensor_f64(&[EW_FAST_N], 1))?
            .div(&traced(trace, tensor_f64_positive(&[EW_FAST_N], 2))?)?),
        ("cpu/elementwise_reduction", "rem") => one(traced(trace, tensor_f64(&[EW_N], 1))?
            .rem(&traced(trace, tensor_f64_positive(&[EW_N], 2))?)?),
        ("cpu/elementwise_reduction", "neg") => {
            one(traced(trace, tensor_f64(&[EW_FAST_N], 1))?.neg()?)
        }
        ("cpu/elementwise_reduction", "abs") => {
            one(traced(trace, tensor_f64(&[EW_FAST_N], 1))?.abs()?)
        }
        ("cpu/elementwise_reduction", "sign") => {
            one(traced(trace, tensor_f64(&[EW_FAST_N], 1))?.sign()?)
        }
        ("cpu/elementwise_reduction", "maximum") => {
            one(traced(trace, tensor_f64(&[EW_FAST_N], 1))?
                .maximum(&traced(trace, tensor_f64(&[EW_FAST_N], 2))?)?)
        }
        ("cpu/elementwise_reduction", "minimum") => {
            one(traced(trace, tensor_f64(&[EW_FAST_N], 1))?
                .minimum(&traced(trace, tensor_f64(&[EW_FAST_N], 2))?)?)
        }
        ("cpu/elementwise_reduction", "compare_lt") => {
            one(traced(trace, tensor_f64(&[EW_FAST_N], 1))?
                .compare(&traced(trace, tensor_f64(&[EW_FAST_N], 2))?, CompareDir::Lt)?)
        }
        ("cpu/elementwise_reduction", "select") => one(TracedTensor::select(
            &traced(trace, tensor_bool(&[EW_FAST_N]))?,
            &traced(trace, tensor_f64(&[EW_FAST_N], 1))?,
            &traced(trace, tensor_f64(&[EW_FAST_N], 2))?,
        )?),
        ("cpu/elementwise_reduction", "where_select") => one(TracedTensor::where_select(
            &traced(trace, tensor_bool(&[EW_FAST_N]))?,
            &traced(trace, tensor_f64(&[EW_FAST_N], 1))?,
            &traced(trace, tensor_f64(&[EW_FAST_N], 2))?,
        )?),
        ("cpu/elementwise_reduction", "clamp") => one(traced(trace, tensor_f64(&[EW_N], 1))?
            .clamp(
                &traced(trace, tensor_f64_constant(&[EW_N], -0.5))?,
                &traced(trace, tensor_f64_constant(&[EW_N], 0.5))?,
            )?),
        ("cpu/elementwise_reduction", "exp") => one(traced(trace, tensor_f64(&[EW_N], 1))?.exp()?),
        ("cpu/elementwise_reduction", "log") => {
            one(traced(trace, tensor_f64_positive(&[EW_N], 1))?.log()?)
        }
        ("cpu/elementwise_reduction", "sin") => one(traced(trace, tensor_f64(&[EW_N], 1))?.sin()?),
        ("cpu/elementwise_reduction", "cos") => one(traced(trace, tensor_f64(&[EW_N], 1))?.cos()?),
        ("cpu/elementwise_reduction", "tanh") => {
            one(traced(trace, tensor_f64(&[EW_N], 1))?.tanh()?)
        }
        ("cpu/elementwise_reduction", "sqrt") => {
            one(traced(trace, tensor_f64_positive(&[EW_FAST_N], 1))?.sqrt()?)
        }
        ("cpu/elementwise_reduction", "rsqrt") => {
            one(traced(trace, tensor_f64_positive(&[EW_FAST_N], 1))?.rsqrt()?)
        }
        ("cpu/elementwise_reduction", "pow") => {
            one(traced(trace, tensor_f64_positive(&[EW_SLOW_N], 1))?
                .pow(&traced(trace, tensor_f64_constant(&[EW_SLOW_N], 1.5))?)?)
        }
        ("cpu/elementwise_reduction", "expm1") => {
            one(traced(trace, tensor_f64(&[EW_SLOW_N], 1))?.expm1()?)
        }
        ("cpu/elementwise_reduction", "log1p") => {
            one(traced(trace, tensor_f64_positive(&[EW_SLOW_N], 1))?.log1p()?)
        }
        ("cpu/elementwise_reduction", "chain_log1p_exp_mul") => {
            let x = traced(trace, tensor_f64_positive(&[EW_SLOW_N], 1))?.log1p()?;
            let y = x.exp()?;
            one(y.mul(&traced(trace, tensor_f64(&[EW_SLOW_N], 2))?)?)
        }
        ("cpu/elementwise_reduction", "reduce_sum_all") => {
            one(traced(trace, tensor_f64(&[8192, 4096], 1))?.reduce_sum(Some(&[0, 1]))?)
        }
        ("cpu/elementwise_reduction", "reduce_prod_all") => {
            one(traced(trace, tensor_f64_constant(&[8192, 4096], 1.000001))?
                .reduce_prod(Some(&[0, 1]))?)
        }
        ("cpu/elementwise_reduction", "reduce_max_all") => {
            one(traced(trace, tensor_f64(&[8192, 4096], 1))?.reduce_max(Some(&[0, 1]))?)
        }
        ("cpu/elementwise_reduction", "reduce_min_all") => {
            one(traced(trace, tensor_f64(&[8192, 4096], 1))?.reduce_min(Some(&[0, 1]))?)
        }
        ("cpu/elementwise_reduction", "reduce_max_contiguous_axis") => {
            one(traced(trace, tensor_f64(&[2048, 2048], 1))?.reduce_max(Some(&[0]))?)
        }
        ("cpu/elementwise_reduction", "reduce_max_strided_axis") => {
            one(traced(trace, tensor_f64(&[2048, 2048], 1))?.reduce_max(Some(&[1]))?)
        }
        ("cpu/elementwise_reduction", "reduce_min_contiguous_axis") => {
            one(traced(trace, tensor_f64(&[2048, 2048], 1))?.reduce_min(Some(&[0]))?)
        }
        ("cpu/elementwise_reduction", "reduce_min_strided_axis") => {
            one(traced(trace, tensor_f64(&[2048, 2048], 1))?.reduce_min(Some(&[1]))?)
        }
        ("cpu/elementwise_reduction", "reduce_sum_contiguous_axis") => {
            one(traced(trace, tensor_f64(&[2048, 2048], 1))?.reduce_sum(Some(&[0]))?)
        }
        ("cpu/elementwise_reduction", "reduce_sum_strided_axis") => {
            one(traced(trace, tensor_f64(&[2048, 2048], 1))?.reduce_sum(Some(&[1]))?)
        }
        ("cpu/elementwise_reduction", "reduce_prod_contiguous_axis") => {
            one(traced(trace, tensor_f64_constant(&[2048, 2048], 1.000001))?
                .reduce_prod(Some(&[0]))?)
        }
        ("cpu/elementwise_reduction", "reduce_prod_strided_axis") => {
            one(traced(trace, tensor_f64_constant(&[2048, 2048], 1.000001))?
                .reduce_prod(Some(&[1]))?)
        }
        ("cpu/elementwise_reduction", "reduce_sum_squares_contiguous_axis") => {
            one(traced(trace, tensor_f64(&[2048, 2048], 1))?.reduce_sum_squares(Some(&[0]))?)
        }
        ("cpu/elementwise_reduction", "reduce_sum_squares_strided_axis") => {
            one(traced(trace, tensor_f64(&[2048, 2048], 1))?.reduce_sum_squares(Some(&[1]))?)
        }
        ("cpu/elementwise_reduction", "masked_log_softmax_contiguous_axis") => {
            one(traced(trace, tensor_f64(&[64, 1024], 1))?
                .masked_log_softmax(&traced(trace, tensor_bool(&[64, 1024]))?, 0)?)
        }
        ("cpu/elementwise_reduction", "masked_log_softmax_strided_axis") => {
            one(traced(trace, tensor_f64(&[1024, 64], 1))?
                .masked_log_softmax(&traced(trace, tensor_bool(&[1024, 64]))?, 1)?)
        }
        ("cpu/indexing_layout", "gather") => {
            const N: usize = 262_144;
            one(traced(trace, tensor_f64(&[N], 1))?.gather(
                &traced(trace, tensor_i64_indices(&[N], N))?,
                GatherConfig {
                    offset_dims: vec![],
                    collapsed_slice_dims: vec![0],
                    start_index_map: vec![0],
                    index_vector_dim: 1,
                    slice_sizes: vec![1],
                },
            )?)
        }
        ("cpu/indexing_layout", "scatter") => {
            const N: usize = 262_144;
            one(traced(trace, tensor_f64_constant(&[N], 0.0))?.scatter(
                &traced(trace, tensor_i64_indices(&[N, 1], N))?,
                &traced(trace, tensor_f64(&[N], 2))?,
                ScatterConfig {
                    update_window_dims: vec![],
                    inserted_window_dims: vec![0],
                    scatter_dims_to_operand_dims: vec![0],
                    index_vector_dim: 1,
                },
            )?)
        }
        ("cpu/indexing_layout", "slice") => {
            const N: usize = 4_194_304;
            one(traced(trace, tensor_f64(&[N], 1))?.slice(SliceConfig {
                starts: vec![1024],
                limits: vec![N - 1024],
                strides: vec![2],
            })?)
        }
        ("cpu/indexing_layout", "dynamic_slice") => {
            const N: usize = 4_194_304;
            one(traced(trace, tensor_f64(&[N], 1))?
                .dynamic_slice(&traced(trace, tensor_i64_constant(&[1], 1024))?, &[N / 2])?)
        }
        ("cpu/indexing_layout", "pad") => {
            const N: usize = 2_097_152;
            one(traced(trace, tensor_f64(&[N], 1))?.pad(PadConfig {
                edge_padding_low: vec![128],
                edge_padding_high: vec![128],
                interior_padding: vec![0],
            })?)
        }
        ("cpu/indexing_layout", "concatenate") => {
            let a = traced(trace, tensor_f64(&[1_048_576], 1))?;
            let b = traced(trace, tensor_f64(&[1_048_576], 2))?;
            one(TracedTensor::concatenate(&[&a, &b], 0)?)
        }
        ("cpu/indexing_layout", "reverse") => {
            one(traced(trace, tensor_f64(&[2_097_152], 1))?.reverse(&[0])?)
        }
        ("cpu/structural_shape", "transpose") => {
            one(traced(trace, tensor_f64(&[4096, 4096], 1))?.transpose(&[1, 0])?)
        }
        ("cpu/structural_shape", "reshape") => {
            one(traced(trace, tensor_f64(&[33_554_432], 1))?.reshape(&[8192, 4096])?)
        }
        ("cpu/structural_shape", "broadcast_in_dim") => {
            one(traced(trace, tensor_f64(&[8192, 1], 1))?
                .broadcast_in_dim(&[8192, 4096], &[0, 1])?)
        }
        ("cpu/structural_shape", "cast_f64_f32") => {
            one(traced(trace, tensor_f64(&[33_554_432], 1))?.cast(DType::F32)?)
        }
        ("cpu/structural_shape", "extract_diagonal") => {
            one(traced(trace, tensor_f64(&[8_388_608, 2, 2], 1))?.extract_diag(1, 2)?)
        }
        ("cpu/structural_shape", "embed_diagonal") => {
            one(traced(trace, tensor_f64(&[8192], 1))?.embed_diag(0, 1)?)
        }
        ("cpu/structural_shape", "tril") => {
            one(traced(trace, tensor_f64(&[4096, 4096], 1))?.tril(0)?)
        }
        ("cpu/structural_shape", "triu") => {
            one(traced(trace, tensor_f64(&[4096, 4096], 1))?.triu(0)?)
        }
        ("cpu/linalg_uncovered", "cholesky") => one(traced(trace, spd(1536, 1))?.cholesky()?),
        ("cpu/linalg_uncovered", "eig") => {
            let Eig {
                values: w,
                vectors: v,
            } = traced(trace, well_conditioned(160, 1))?.eig()?;
            Ok(vec![w, v])
        }
        ("cpu/linalg_uncovered", "eigvals") => {
            one(traced(trace, well_conditioned(192, 1))?.eigvals()?)
        }
        ("cpu/linalg_uncovered", "eigvalsh") => one(traced(trace, spd(512, 1))?.eigvalsh()?),
        ("cpu/linalg_batched", "batched_triangular_solve") => {
            let n = batched_matrix_size(case).ok_or("invalid batched shape label")?;
            one(traced(trace, batched_lower_triangular(n, 1))?
                .triangular_solve(&traced(trace, tensor_f64(&[n, 1, LU_BATCH], 2))?)?)
        }
        ("cpu/linalg_uncovered", "triangular_solve") => {
            one(traced(trace, lower_triangular(4096, 1))?
                .triangular_solve(&traced(trace, tensor_f64(&[4096, 64], 2))?)?)
        }
        ("cpu/linalg_uncovered", "det") => one(traced(trace, well_conditioned(1024, 1))?.det()?),
        ("cpu/linalg_uncovered", "slogdet") => {
            let Slogdet {
                sign,
                log_abs_det: logabsdet,
            } = traced(trace, well_conditioned(1024, 1))?.slogdet()?;
            Ok(vec![sign, logabsdet])
        }
        ("cpu/linalg_uncovered", "inv") => one(traced(trace, well_conditioned(768, 1))?.inv()?),
        ("cpu/linalg_uncovered", "pinv") => one(traced(trace, tensor_f64(&[512, 256], 1))?.pinv()?),
        ("cpu/linalg_uncovered", "pinv_with_rtol") => {
            one(traced(trace, tensor_f64(&[512, 256], 1))?
                .pinv_with(&PinvOptions::default().rtol(Some(1e-12)))?)
        }
        ("cpu/linalg_uncovered", "lu") => {
            let Lu {
                p,
                l,
                u,
                parity: pivots,
            } = traced(trace, well_conditioned(1024, 1))?.lu()?;
            Ok(vec![p, l, u, pivots])
        }
        ("cpu/linalg_uncovered", "lstsq") => {
            one(traced(trace, well_conditioned_rect(768, 384, 1))?
                .lstsq(&traced(trace, tensor_f64(&[768, 16], 2))?)?)
        }
        ("cpu/linalg_uncovered", "svd_full") => {
            let Svd { u, s, vh: vt } = traced(trace, tensor_f64(&[768, 384], 1))?
                .svd_with(&SvdOptions::default().shape(SvdShape::Full))?;
            Ok(vec![u, s, vt])
        }
        ("cpu/linalg_uncovered", "norm_fro") => one(traced(trace, tensor_f64(&[2048, 2048], 1))?
            .norm_with(
            &NormOptions::default()
                .axes(Some(tenferro_tensor::AxisVec::from(&[0isize, 1isize][..])))
                .keep_dims(KeepDims::No),
        )?),
        ("cpu/complex", "conj") => one(traced(trace, tensor_c64(&[16_777_216], 1))?.conj()?),
        ("cpu/complex", "mul") => one(traced(trace, tensor_c64(&[8_388_608], 1))?
            .mul(&traced(trace, tensor_c64(&[8_388_608], 2))?)?),
        ("cpu/complex", "div") => one(traced(trace, tensor_c64(&[8_388_608], 1))?.div(&traced(
            trace,
            tensor_c64_constant(&[8_388_608], Complex64::new(1.5, 0.25)),
        )?)?),
        ("cpu/complex", "exp") => one(traced(trace, tensor_c64(&[4_194_304], 1))?.exp()?),
        ("cpu/complex", "log") => one(traced(
            trace,
            tensor_c64_constant(&[4_194_304], Complex64::new(1.5, 0.25)),
        )?
        .log()?),
        ("cpu/complex", "dot_general") => one(traced(trace, tensor_c64(&[640, 640], 1))?
            .dot_general(
                &traced(trace, tensor_c64(&[640, 640], 2))?,
                DotGeneralConfig {
                    lhs_contracting_dims: [1].into_iter().collect(),
                    rhs_contracting_dims: [0].into_iter().collect(),
                    lhs_batch_dims: [].into_iter().collect(),
                    rhs_batch_dims: [].into_iter().collect(),
                },
            )?),
        ("cpu/complex", "tensordot") => one(traced(trace, tensor_c64(&[640, 640], 1))?.tensordot(
            &traced(trace, tensor_c64(&[640, 640], 2))?,
            TensorDotAxes::Count(1),
        )?),
        ("cpu/complex", "svd") => {
            let Svd { u, s, vh: vt } = traced(trace, tensor_c64(&[160, 160], 1))?.svd()?;
            Ok(vec![u, s, vt])
        }
        ("cpu/complex", "qr") => {
            let Qr { q, r } = traced(trace, tensor_c64(&[256, 256], 1))?.qr()?;
            Ok(vec![q, r])
        }
        ("cpu/complex", "eig") => {
            let Eig {
                values: w,
                vectors: v,
            } = traced(trace, tensor_c64(&[112, 112], 1))?.eig()?;
            Ok(vec![w, v])
        }
        ("cpu/complex", "solve") => one(traced(trace, well_conditioned_c64(384, 1))?
            .solve(&traced(trace, tensor_c64(&[384, 8], 2))?)?),
        ("cpu/complex", "cholesky") => one(traced(trace, hpd_c64(448, 1))?.cholesky()?),
        ("cpu/complex", "norm_fro") => one(traced(trace, tensor_c64(&[2048, 1536], 1))?
            .norm_with(
                &NormOptions::default()
                    .axes(Some(tenferro_tensor::AxisVec::from(&[0isize, 1isize][..])))
                    .keep_dims(KeepDims::No),
            )?),
        _ => Err(format!(
            "no trace benchmark implementation for {}/{}",
            case.suite, case.benchmark
        )
        .into()),
    }
}

/// Run one direct public operation in its own backend session.
///
/// Before tenferro-rs #1938 every `CpuBackend` operation method admitted and
/// entered the backend on each call. Entering one session per call keeps that
/// per-call entry inside the timed region, and returning the output lets
/// `consume` retain it on the calling thread (the session callback may run on
/// a managed worker thread).
fn direct<R: Send>(
    b: &mut CpuEngine,
    op: impl FnOnce(&mut dyn Engine) -> tenferro_tensor::Result<R> + Send,
) -> tenferro_tensor::Result<R> {
    b.with_backend_session(|engine| op(engine))?
}

fn read(tensor: &Tensor) -> TensorRead<'_> {
    TensorRead::from_tensor(tensor)
}

// Elementwise/reduction.
macro_rules! prepared_config {
    ($type:ty, $value:expr) => {{
        static CONFIG: OnceLock<$type> = OnceLock::new();
        CONFIG.get_or_init(|| $value)
    }};
}

fn add_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.add_read(
            read(tensor_f64(&[EW_FAST_N], 1)),
            read(tensor_f64(&[EW_FAST_N], 2)),
        )
    })?);
    Ok(())
}
fn sub_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.sub_read(
            read(tensor_f64(&[EW_FAST_N], 1)),
            read(tensor_f64(&[EW_FAST_N], 2)),
        )
    })?);
    Ok(())
}
fn mul_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.mul_read(
            read(tensor_f64(&[EW_FAST_N], 1)),
            read(tensor_f64(&[EW_FAST_N], 2)),
        )
    })?);
    Ok(())
}
fn div_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.div_read(
            read(tensor_f64(&[EW_FAST_N], 1)),
            read(tensor_f64_positive(&[EW_FAST_N], 2)),
        )
    })?);
    Ok(())
}
fn rem_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.rem_read(
            read(tensor_f64(&[EW_N], 1)),
            read(tensor_f64_positive(&[EW_N], 2)),
        )
    })?);
    Ok(())
}
fn neg_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.neg_read(read(tensor_f64(&[EW_FAST_N], 1)))
    })?);
    Ok(())
}
fn abs_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.abs_read(read(tensor_f64(&[EW_FAST_N], 1)))
    })?);
    Ok(())
}
fn sign_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.sign_read(read(tensor_f64(&[EW_FAST_N], 1)))
    })?);
    Ok(())
}
fn maximum_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.maximum_read(
            read(tensor_f64(&[EW_FAST_N], 1)),
            read(tensor_f64(&[EW_FAST_N], 2)),
        )
    })?);
    Ok(())
}
fn minimum_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.minimum_read(
            read(tensor_f64(&[EW_FAST_N], 1)),
            read(tensor_f64(&[EW_FAST_N], 2)),
        )
    })?);
    Ok(())
}
fn compare_lt_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.compare_read(
            read(tensor_f64(&[EW_FAST_N], 1)),
            read(tensor_f64(&[EW_FAST_N], 2)),
            &CompareDir::Lt,
        )
    })?);
    Ok(())
}
fn select_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.select_read(
            read(tensor_bool(&[EW_FAST_N])),
            read(tensor_f64(&[EW_FAST_N], 1)),
            read(tensor_f64(&[EW_FAST_N], 2)),
        )
    })?);
    Ok(())
}
fn where_select_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    let condition = tensor_bool(&[EW_FAST_N]);
    let on_true = tensor_f64(&[EW_FAST_N], 1);
    let on_false = tensor_f64(&[EW_FAST_N], 2);
    consume(direct(b, |session| {
        condition.where_select(on_true, on_false, session)
    })?);
    Ok(())
}
fn clamp_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.clamp_read(
            read(tensor_f64(&[EW_N], 1)),
            read(tensor_f64_constant(&[EW_N], -0.5)),
            read(tensor_f64_constant(&[EW_N], 0.5)),
        )
    })?);
    Ok(())
}
fn exp_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| s.exp_read(read(tensor_f64(&[EW_N], 1))))?);
    Ok(())
}
fn log_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.log_read(read(tensor_f64_positive(&[EW_N], 1)))
    })?);
    Ok(())
}
fn sin_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| s.sin_read(read(tensor_f64(&[EW_N], 1))))?);
    Ok(())
}
fn cos_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| s.cos_read(read(tensor_f64(&[EW_N], 1))))?);
    Ok(())
}
fn tanh_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| s.tanh_read(read(tensor_f64(&[EW_N], 1))))?);
    Ok(())
}
fn sqrt_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.sqrt_read(read(tensor_f64_positive(&[EW_FAST_N], 1)))
    })?);
    Ok(())
}
fn rsqrt_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.rsqrt_read(read(tensor_f64_positive(&[EW_FAST_N], 1)))
    })?);
    Ok(())
}
fn pow_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.pow_read(
            read(tensor_f64_positive(&[EW_SLOW_N], 1)),
            read(tensor_f64_constant(&[EW_SLOW_N], 1.5)),
        )
    })?);
    Ok(())
}
fn expm1_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.expm1_read(read(tensor_f64(&[EW_SLOW_N], 1)))
    })?);
    Ok(())
}
fn log1p_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.log1p_read(read(tensor_f64_positive(&[EW_SLOW_N], 1)))
    })?);
    Ok(())
}
fn chain_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    let x = direct(b, |s| {
        s.log1p_read(read(tensor_f64_positive(&[EW_SLOW_N], 1)))
    })?;
    let y = direct(b, |s| s.exp_read(read(&x)))?;
    consume(direct(b, |s| {
        s.mul_read(read(&y), read(tensor_f64(&[EW_SLOW_N], 2)))
    })?);
    Ok(())
}
fn reduce_sum_all_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.reduce_sum_read(read(tensor_f64(&[8192, 4096], 1)), &[0, 1])
    })?);
    Ok(())
}
fn reduce_prod_all_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.reduce_prod_read(read(tensor_f64_constant(&[8192, 4096], 1.000001)), &[0, 1])
    })?);
    Ok(())
}
fn reduce_max_all_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.reduce_max_read(read(tensor_f64(&[8192, 4096], 1)), &[0, 1])
    })?);
    Ok(())
}
fn reduce_min_all_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.reduce_min_read(read(tensor_f64(&[8192, 4096], 1)), &[0, 1])
    })?);
    Ok(())
}
fn reduce_max_contiguous_axis_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.reduce_max_read(read(tensor_f64(&[2048, 2048], 1)), &[0])
    })?);
    Ok(())
}
fn reduce_max_strided_axis_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.reduce_max_read(read(tensor_f64(&[2048, 2048], 1)), &[1])
    })?);
    Ok(())
}
fn reduce_min_contiguous_axis_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.reduce_min_read(read(tensor_f64(&[2048, 2048], 1)), &[0])
    })?);
    Ok(())
}
fn reduce_min_strided_axis_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.reduce_min_read(read(tensor_f64(&[2048, 2048], 1)), &[1])
    })?);
    Ok(())
}
fn reduce_sum_contiguous_axis_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.reduce_sum_read(read(tensor_f64(&[2048, 2048], 1)), &[0])
    })?);
    Ok(())
}
fn reduce_sum_strided_axis_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.reduce_sum_read(read(tensor_f64(&[2048, 2048], 1)), &[1])
    })?);
    Ok(())
}
fn reduce_prod_contiguous_axis_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.reduce_prod_read(read(tensor_f64_constant(&[2048, 2048], 1.000001)), &[0])
    })?);
    Ok(())
}
fn reduce_prod_strided_axis_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.reduce_prod_read(read(tensor_f64_constant(&[2048, 2048], 1.000001)), &[1])
    })?);
    Ok(())
}
fn reduce_sum_squares_contiguous_axis_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.reduce_sum_squares_read(read(tensor_f64(&[2048, 2048], 1)), &[0])
    })?);
    Ok(())
}
fn reduce_sum_squares_strided_axis_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.reduce_sum_squares_read(read(tensor_f64(&[2048, 2048], 1)), &[1])
    })?);
    Ok(())
}
fn masked_log_softmax_contiguous_axis_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    let input = tensor_f64(&[64, 1024], 1);
    let mask = tensor_bool(&[64, 1024]);
    consume(direct(b, |session| {
        input.masked_log_softmax(mask, 0, session)
    })?);
    Ok(())
}
fn masked_log_softmax_strided_axis_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    let input = tensor_f64(&[1024, 64], 1);
    let mask = tensor_bool(&[1024, 64]);
    consume(direct(b, |session| {
        input.masked_log_softmax(mask, 1, session)
    })?);
    Ok(())
}

// Indexing/layout.
fn gather_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    const N: usize = 262_144;
    consume(direct(b, |s| {
        s.gather_read(
            read(tensor_f64(&[N], 1)),
            read(tensor_i64_indices(&[N], N)),
            prepared_config!(
                GatherConfig,
                GatherConfig {
                    offset_dims: vec![],
                    collapsed_slice_dims: vec![0],
                    start_index_map: vec![0],
                    index_vector_dim: 1,
                    slice_sizes: vec![1],
                }
            ),
        )
    })?);
    Ok(())
}
fn scatter_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    const N: usize = 262_144;
    consume(direct(b, |s| {
        s.scatter_read(
            read(tensor_f64_constant(&[N], 0.0)),
            read(tensor_i64_indices(&[N, 1], N)),
            read(tensor_f64(&[N], 2)),
            prepared_config!(
                ScatterConfig,
                ScatterConfig {
                    update_window_dims: vec![],
                    inserted_window_dims: vec![0],
                    scatter_dims_to_operand_dims: vec![0],
                    index_vector_dim: 1,
                }
            ),
        )
    })?);
    Ok(())
}
fn slice_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    const N: usize = 4_194_304;
    consume(direct(b, |s| {
        s.slice_read(
            read(tensor_f64(&[N], 1)),
            prepared_config!(
                SliceConfig,
                SliceConfig {
                    starts: vec![1024],
                    limits: vec![N - 1024],
                    strides: vec![2],
                }
            ),
        )
    })?);
    Ok(())
}
fn dynamic_slice_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    const N: usize = 4_194_304;
    consume(direct(b, |s| {
        s.dynamic_slice_read(
            read(tensor_f64(&[N], 1)),
            read(tensor_i64_constant(&[1], 1024)),
            &[N / 2],
        )
    })?);
    Ok(())
}
fn dynamic_update_slice_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    const N: usize = 2_097_152;
    consume(direct(b, |s| {
        s.dynamic_update_slice_read(
            read(tensor_f64(&[N], 1)),
            read(tensor_f64(&[N / 2], 2)),
            read(tensor_i64_constant(&[1], 1024)),
        )
    })?);
    Ok(())
}
fn pad_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    const N: usize = 2_097_152;
    consume(direct(b, |s| {
        s.pad_read(
            read(tensor_f64(&[N], 1)),
            prepared_config!(
                PadConfig,
                PadConfig {
                    edge_padding_low: vec![128],
                    edge_padding_high: vec![128],
                    interior_padding: vec![0],
                }
            ),
        )
    })?);
    Ok(())
}
fn concatenate_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    let a = tensor_f64(&[1_048_576], 1);
    let c = tensor_f64(&[1_048_576], 2);
    consume(direct(b, |s| s.concatenate_read(&[read(a), read(c)], 0))?);
    Ok(())
}
fn reverse_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.reverse_read(read(tensor_f64(&[2_097_152], 1)), &[0])
    })?);
    Ok(())
}

// Structural/shape.
fn transpose_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.transpose_read(read(tensor_f64(&[4096, 4096], 1)), &[1, 0])
    })?);
    Ok(())
}
fn reshape_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.reshape_read(read(tensor_f64(&[33_554_432], 1)), &[8192, 4096])
    })?);
    Ok(())
}
fn broadcast_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.broadcast_in_dim_read(read(tensor_f64(&[8192, 1], 1)), &[8192, 4096], &[0, 1])
    })?);
    Ok(())
}
fn cast_f64_f32(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.cast_read(read(tensor_f64(&[33_554_432], 1)), DType::F32)
    })?);
    Ok(())
}
fn extract_diagonal_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.extract_diagonal_read(read(tensor_f64(&[8_388_608, 2, 2], 1)), 1, 2)
    })?);
    Ok(())
}
fn embed_diagonal_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.embed_diagonal_read(read(tensor_f64(&[8192], 1)), 0, 1)
    })?);
    Ok(())
}
fn tril_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.tril_read(read(tensor_f64(&[4096, 4096], 1)), 0)
    })?);
    Ok(())
}
fn triu_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.triu_read(read(tensor_f64(&[4096, 4096], 1)), 0)
    })?);
    Ok(())
}

type TensorValueCache = OnceLock<Mutex<HashMap<String, &'static TensorValue>>>;

fn tensor_value_f64(shape: &[usize], seed: u64) -> &'static TensorValue {
    static CACHE: TensorValueCache = OnceLock::new();
    let key = format!("{shape:?}:{seed}");
    let mut entries = CACHE
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap();
    if let Some(value) = entries.get(&key) {
        return value;
    }
    let tensor = Tensor::from_vec_col_major(shape.to_vec(), data_f64(shape.iter().product(), seed))
        .expect("view fixture should initialize");
    let value: &'static TensorValue = Box::leak(Box::new(TensorValue::from_tensor(tensor)));
    entries.insert(key, value);
    value
}

fn consume_value(value: TensorValue) {
    black_box(value.shape().len());
    black_box(value.dtype());
}

fn reshape_view_f64(_: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume_value(
        tensor_value_f64(&[33_554_432], 1)
            .duplicate()?
            .reshape_view([8192, 4096])?,
    );
    Ok(())
}

fn transpose_view_f64(_: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume_value(
        tensor_value_f64(&[4096, 4096], 1)
            .duplicate()?
            .transpose_view([1, 0])?,
    );
    Ok(())
}

fn slice_view_f64(_: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume_value(
        tensor_value_f64(&[4_194_304], 1)
            .duplicate()?
            .slice_view(prepared_config!(
                SliceConfig,
                SliceConfig {
                    starts: vec![1024],
                    limits: vec![4_194_304 - 1024],
                    strides: vec![2],
                }
            ))?,
    );
    Ok(())
}

fn broadcast_view_f64(_: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume_value(
        tensor_value_f64(&[8192, 1], 1)
            .duplicate()?
            .broadcast_in_dim_view([8192, 4096], [0, 1])?,
    );
    Ok(())
}

thread_local! {
    static REUSE_VECTOR_OUT: RefCell<Option<Tensor>> = const { RefCell::new(None) };
    static REUSE_COMPLEX_OUT: RefCell<Option<Tensor>> = const { RefCell::new(None) };
    static REUSE_MATRIX_OUT: RefCell<Option<Tensor>> = const { RefCell::new(None) };
}

fn with_complex_out(
    run: impl FnOnce(TensorWrite<'_>) -> tenferro_tensor::Result<()>,
) -> tenferro_tensor::Result<()> {
    REUSE_COMPLEX_OUT.with(|slot| {
        let mut output = slot.borrow_mut();
        if output.is_none() {
            *output = Some(Tensor::from_vec_col_major(
                vec![16_777_216],
                vec![Complex64::new(0.0, 0.0); 16_777_216],
            )?);
        }
        run(TensorWrite::from_tensor(
            output.as_mut().expect("complex output initialized"),
        ))
    })
}

fn with_vector_out(
    run: impl FnOnce(TensorWrite<'_>) -> tenferro_tensor::Result<()>,
) -> tenferro_tensor::Result<()> {
    REUSE_VECTOR_OUT.with(|slot| {
        let mut output = slot.borrow_mut();
        if output.is_none() {
            *output = Some(Tensor::from_vec_col_major(
                vec![EW_FAST_N],
                vec![0.0_f64; EW_FAST_N],
            )?);
        }
        run(TensorWrite::from_tensor(
            output.as_mut().expect("vector output initialized"),
        ))
    })
}

fn with_matrix_out(
    run: impl FnOnce(TensorWrite<'_>) -> tenferro_tensor::Result<()>,
) -> tenferro_tensor::Result<()> {
    REUSE_MATRIX_OUT.with(|slot| {
        let mut output = slot.borrow_mut();
        if output.is_none() {
            *output = Some(Tensor::from_vec_col_major(
                vec![1024, 1024],
                vec![0.0_f64; 1024 * 1024],
            )?);
        }
        run(TensorWrite::from_tensor(
            output.as_mut().expect("matrix output initialized"),
        ))
    })
}

fn add_into_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    with_vector_out(|out| {
        direct(b, |s| {
            s.add_read_into(
                read(tensor_f64(&[EW_FAST_N], 1)),
                read(tensor_f64(&[EW_FAST_N], 2)),
                out,
            )
        })
    })
}
fn sub_into_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    with_vector_out(|out| {
        direct(b, |s| {
            s.sub_read_into(
                read(tensor_f64(&[EW_FAST_N], 1)),
                read(tensor_f64(&[EW_FAST_N], 2)),
                out,
            )
        })
    })
}
fn mul_into_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    with_vector_out(|out| {
        direct(b, |s| {
            s.mul_read_into(
                read(tensor_f64(&[EW_FAST_N], 1)),
                read(tensor_f64(&[EW_FAST_N], 2)),
                out,
            )
        })
    })
}
fn div_into_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    with_vector_out(|out| {
        direct(b, |s| {
            s.div_read_into(
                read(tensor_f64(&[EW_FAST_N], 1)),
                read(tensor_f64_positive(&[EW_FAST_N], 2)),
                out,
            )
        })
    })
}
fn neg_into_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    with_vector_out(|out| {
        direct(b, |s| {
            s.neg_read_into(read(tensor_f64(&[EW_FAST_N], 1)), out)
        })
    })
}
fn conj_into_c64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    with_complex_out(|out| {
        direct(b, |s| {
            s.conj_read_into(read(tensor_c64(&[16_777_216], 1)), out)
        })
    })
}
fn copy_read_into_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    with_vector_out(|out| {
        direct(b, |s| {
            s.copy_read_into(TensorRead::from_tensor(tensor_f64(&[EW_FAST_N], 1)), out)
        })
    })
}

fn dot_config() -> DotGeneralConfig {
    DotGeneralConfig {
        lhs_contracting_dims: [1].into_iter().collect(),
        rhs_contracting_dims: [0].into_iter().collect(),
        lhs_batch_dims: [].into_iter().collect(),
        rhs_batch_dims: [].into_iter().collect(),
    }
}

fn dot_into_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    with_matrix_out(|out| {
        direct(b, |s| {
            s.dot_general_read_into(
                TensorRead::from_tensor(tensor_f64(&[1024, 1024], 1)),
                TensorRead::from_tensor(tensor_f64(&[1024, 1024], 2)),
                &dot_config(),
                out,
            )
        })
    })
}

fn dot_into_accum_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    with_matrix_out(|out| {
        direct(b, |s| {
            s.dot_general_read_into_accum(
                TensorRead::from_tensor(tensor_f64(&[1024, 1024], 1)),
                TensorRead::from_tensor(tensor_f64(&[1024, 1024], 2)),
                &dot_config(),
                DotGeneralAccumulation::add_to(DType::F64)?,
                out,
            )
        })
    })
}

fn einsum_ij_jk_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        [tensor_f64(&[1024, 1024], 1), tensor_f64(&[1024, 1024], 2)].einsum("ij,jk->ik", s)
    })?);
    Ok(())
}

// Linalg.
fn cholesky_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    with_cpu_linalg(b, cholesky_f64_in_session)
}

fn cholesky_f64_in_session(session: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(spd(1536, 1).cholesky(session)?);
    Ok(())
}

fn eig_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    with_cpu_linalg(b, eig_f64_in_session)
}

fn eig_f64_in_session(session: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    let Eig {
        values: w,
        vectors: v,
    } = well_conditioned(160, 1).eig(session)?;
    consume_many([w, v]);
    Ok(())
}

fn eigvals_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    with_cpu_linalg(b, eigvals_f64_in_session)
}

fn eigvals_f64_in_session(session: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(well_conditioned(192, 1).eigvals(session)?);
    Ok(())
}

fn eigvalsh_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    with_cpu_linalg(b, eigvalsh_f64_in_session)
}

fn eigvalsh_f64_in_session(session: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(spd(512, 1).eigvalsh(session)?);
    Ok(())
}

fn triangular_solve_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    with_cpu_linalg(b, triangular_solve_f64_in_session)
}

fn triangular_solve_f64_in_session(session: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(lower_triangular(4096, 1).triangular_solve(&tensor_f64(&[4096, 64], 2), session)?);
    Ok(())
}

fn batched_lu_factor_f64<const N: usize>(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    with_cpu_linalg(b, batched_lu_factor_in_session::<N>)
}
fn batched_lu_factor_in_session<const N: usize>(
    session: &mut CpuEngine,
) -> tenferro_tensor::Result<()> {
    consume_many(LinalgBackend::lu_factor(session, batched_well_conditioned(N, 1))?.into_tensors());
    Ok(())
}

/// Packed LU factors and pivots of `batched_well_conditioned(n, 1)`, built on
/// the first (untimed warmup) call and reused by every timed solve.
fn batched_lu_factors(
    session: &mut CpuEngine,
    n: usize,
) -> tenferro_tensor::Result<&'static (Tensor, Tensor)> {
    static CACHE: OnceLock<Mutex<HashMap<usize, &'static (Tensor, Tensor)>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(factors) = cache.lock().unwrap().get(&n) {
        return Ok(factors);
    }
    let mut outputs =
        LinalgBackend::lu_factor(session, batched_well_conditioned(n, 1))?.into_tensors();
    outputs.truncate(2);
    let pivots = outputs.pop().expect("lu_factor returns pivots");
    let packed = outputs.pop().expect("lu_factor returns packed LU");
    let factors: &'static (Tensor, Tensor) = Box::leak(Box::new((packed, pivots)));
    cache.lock().unwrap().insert(n, factors);
    Ok(factors)
}

fn batched_lu_solve_f64<const N: usize>(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    with_cpu_linalg(b, batched_lu_solve_in_session::<N>)
}
fn batched_lu_solve_in_session<const N: usize>(
    session: &mut CpuEngine,
) -> tenferro_tensor::Result<()> {
    let (packed, pivots) = batched_lu_factors(session, N)?;
    consume(LinalgBackend::lu_solve_prepared(
        session,
        batched_well_conditioned(N, 1),
        packed,
        pivots,
        tensor_f64(&[N, 1, LU_BATCH], 2),
        false,
        false,
    )?);
    Ok(())
}

fn batched_triangular_solve_f64<const N: usize>(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    with_cpu_linalg(b, batched_triangular_solve_in_session::<N>)
}
fn batched_triangular_solve_in_session<const N: usize>(
    session: &mut CpuEngine,
) -> tenferro_tensor::Result<()> {
    consume(
        batched_lower_triangular(N, 1)
            .triangular_solve(&tensor_f64(&[N, 1, LU_BATCH], 2), session)?,
    );
    Ok(())
}

fn det_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    with_cpu_linalg(b, det_f64_in_session)
}

fn det_f64_in_session(session: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(well_conditioned(1024, 1).det(session)?);
    Ok(())
}

fn slogdet_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    with_cpu_linalg(b, slogdet_f64_in_session)
}

fn slogdet_f64_in_session(session: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    let Slogdet {
        sign: s,
        log_abs_det: l,
    } = well_conditioned(1024, 1).slogdet(session)?;
    consume_many([s, l]);
    Ok(())
}

fn inv_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    with_cpu_linalg(b, inv_f64_in_session)
}

fn inv_f64_in_session(session: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(well_conditioned(768, 1).inv(session)?);
    Ok(())
}

fn pinv_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    with_cpu_linalg(b, pinv_f64_in_session)
}

fn pinv_f64_in_session(session: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(tensor_f64(&[512, 256], 1).pinv(session)?);
    Ok(())
}

fn pinv_with_rtol_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    with_cpu_linalg(b, pinv_with_rtol_f64_in_session)
}

fn pinv_with_rtol_f64_in_session(session: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(
        tensor_f64(&[512, 256], 1).pinv_with(&PinvOptions::default().rtol(Some(1e-12)), session)?,
    );
    Ok(())
}

fn lu_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    with_cpu_linalg(b, lu_f64_in_session)
}

fn lu_f64_in_session(session: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    let Lu {
        p,
        l,
        u,
        parity: pivots,
    } = well_conditioned(1024, 1).lu(session)?;
    consume_many([p, l, u, pivots]);
    Ok(())
}

thread_local! {
    static LSTSQ_FIXTURE: RefCell<Option<(EagerTensor, EagerTensor)>> = const { RefCell::new(None) };
    static SVD_FULL_FIXTURE: RefCell<Option<EagerTensor>> = const { RefCell::new(None) };
}

fn eager_cpu_context() -> Arc<EagerRuntime> {
    // The runtime stores no engine (tenferro-rs #2206); each eager call borrows
    // the caller-held engine.
    EagerRuntime::new().expect("configured eager CPU runtime should initialize")
}

fn eager_linalg_error(op: &'static str, error: tenferro_ad::Error) -> tenferro_tensor::Error {
    tenferro_tensor::Error::extension(
        op,
        tenferro_linalg::LINALG_EXTENSION_FAMILY_ID,
        error.kind(),
        error,
    )
}

fn lstsq_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    LSTSQ_FIXTURE.with(|slot| {
        let mut fixture = slot.borrow_mut();
        if fixture.is_none() {
            let ctx = eager_cpu_context();
            let a = Arc::clone(&ctx)
                .constant_from(
                    well_conditioned_rect(768, 384, 1)
                        .duplicate()
                        .expect("lstsq lhs tensor should duplicate"),
                )
                .expect("lstsq lhs fixture should initialize");
            let rhs = ctx
                .constant_from(
                    tensor_f64(&[768, 16], 2)
                        .duplicate()
                        .expect("lstsq rhs tensor should duplicate"),
                )
                .expect("lstsq rhs fixture should initialize");
            *fixture = Some((a, rhs));
        }
        let (a, rhs) = fixture.as_ref().expect("lstsq fixture initialized");
        // One eager session per call, as the pre-#1938 tensor-owned `lstsq` entered.
        let output = a
            .runtime()
            .with_eager_session(b, |session| session.lstsq(a, rhs))
            .map_err(|error| eager_linalg_error("lstsq", error))?;
        EAGER_OUTPUTS.with(|outputs| outputs.borrow_mut().push(output));
        Ok(())
    })
}

fn svd_full_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    SVD_FULL_FIXTURE.with(|slot| {
        let mut fixture = slot.borrow_mut();
        if fixture.is_none() {
            *fixture = Some(
                eager_cpu_context()
                    .constant_from(
                        tensor_f64(&[768, 384], 1)
                            .duplicate()
                            .expect("full SVD tensor should duplicate"),
                    )
                    .expect("full SVD fixture should initialize"),
            );
        }
        let input = fixture.as_ref().expect("full SVD fixture initialized");
        // One eager session per call, as the pre-#1938 tensor-owned `svd_full` entered.
        let Svd { u, s, vh: vt } = input
            .runtime()
            .with_eager_session(b, |session| {
                session.svd_with(input, &SvdOptions::default().shape(SvdShape::Full))
            })
            .map_err(|error| eager_linalg_error("svd_full", error))?;
        EAGER_OUTPUTS.with(|outputs| outputs.borrow_mut().extend([u, s, vt]));
        Ok(())
    })
}
fn norm_f64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    with_cpu_linalg(b, norm_f64_in_session)
}

fn norm_f64_in_session(session: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(
        tensor_f64(&[2048, 2048], 1).norm_with(
            &NormOptions::default()
                .axes(Some(tenferro_tensor::AxisVec::from(&[0isize, 1isize][..])))
                .keep_dims(KeepDims::No),
            session,
        )?,
    );
    Ok(())
}

// Complex.
fn conj_c64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.conj_read(read(tensor_c64(&[16_777_216], 1)))
    })?);
    Ok(())
}
fn mul_c64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.mul_read(
            read(tensor_c64(&[8_388_608], 1)),
            read(tensor_c64(&[8_388_608], 2)),
        )
    })?);
    Ok(())
}
fn div_c64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.div_read(
            read(tensor_c64(&[8_388_608], 1)),
            read(tensor_c64_constant(&[8_388_608], Complex64::new(1.5, 0.25))),
        )
    })?);
    Ok(())
}
fn exp_c64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.exp_read(read(tensor_c64(&[4_194_304], 1)))
    })?);
    Ok(())
}
fn log_c64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.log_read(read(tensor_c64_constant(
            &[4_194_304],
            Complex64::new(1.5, 0.25),
        )))
    })?);
    Ok(())
}
fn dot_c64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.dot_general_read(
            read(tensor_c64(&[640, 640], 1)),
            read(tensor_c64(&[640, 640], 2)),
            prepared_config!(
                DotGeneralConfig,
                DotGeneralConfig {
                    lhs_contracting_dims: [1].into_iter().collect(),
                    rhs_contracting_dims: [0].into_iter().collect(),
                    lhs_batch_dims: [].into_iter().collect(),
                    rhs_batch_dims: [].into_iter().collect(),
                }
            ),
        )
    })?);
    Ok(())
}
fn dot_with_conj_c64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        s.dot_general_with_conj_read(
            read(tensor_c64(&[640, 640], 1)),
            read(tensor_c64(&[640, 640], 2)),
            prepared_config!(
                DotGeneralConfig,
                DotGeneralConfig {
                    lhs_contracting_dims: [1].into_iter().collect(),
                    rhs_contracting_dims: [0].into_iter().collect(),
                    lhs_batch_dims: [].into_iter().collect(),
                    rhs_batch_dims: [].into_iter().collect(),
                }
            ),
            true,
            false,
        )
    })?);
    Ok(())
}
fn tensordot_c64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(direct(b, |s| {
        tensor_c64(&[640, 640], 1).tensordot(tensor_c64(&[640, 640], 2), TensorDotAxes::Count(1), s)
    })?);
    Ok(())
}
fn svd_c64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    with_cpu_linalg(b, svd_c64_in_session)
}

fn svd_c64_in_session(session: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    let Svd { u, s, vh: vt } = tensor_c64(&[160, 160], 1).svd(session)?;
    consume_many([u, s, vt]);
    Ok(())
}

fn qr_c64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    with_cpu_linalg(b, qr_c64_in_session)
}

fn qr_c64_in_session(session: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    let Qr { q, r } = tensor_c64(&[256, 256], 1).qr(session)?;
    consume_many([q, r]);
    Ok(())
}

fn eig_c64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    with_cpu_linalg(b, eig_c64_in_session)
}

fn eig_c64_in_session(session: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    let Eig {
        values: w,
        vectors: v,
    } = tensor_c64(&[112, 112], 1).eig(session)?;
    consume_many([w, v]);
    Ok(())
}

fn solve_c64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    with_cpu_linalg(b, solve_c64_in_session)
}

fn solve_c64_in_session(session: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(well_conditioned_c64(384, 1).solve(tensor_c64(&[384, 8], 2), session)?);
    Ok(())
}

fn cholesky_c64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    with_cpu_linalg(b, cholesky_c64_in_session)
}

fn cholesky_c64_in_session(session: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(hpd_c64(448, 1).cholesky(session)?);
    Ok(())
}

fn norm_c64(b: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    with_cpu_linalg(b, norm_c64_in_session)
}

fn norm_c64_in_session(session: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    consume(
        tensor_c64(&[2048, 1536], 1).norm_with(
            &NormOptions::default()
                .axes(Some(tenferro_tensor::AxisVec::from(&[0isize, 1isize][..])))
                .keep_dims(KeepDims::No),
            session,
        )?,
    );
    Ok(())
}

/// Route-level CPU linalg batch cases (tenferro-rs #1956, #2000).
///
/// Every family the tlinalg extraction made batched, measured through the public tensor routes on
/// tenferro's column-major `[rows, cols, batch]` layout (batch trailing). Shape labels are
/// `BxMxN` (`,rhs=1` for solve), the same convention as `cpu/linalg_batched`. Small matrices with
/// several items exercise the batch fan-out; `n = 32/128` and the tall `64x24` case exercise the
/// single-item and the `max(rows, cols) > 64` Auto paths.
const BATCH_FAMILY_SUITE: &str = "cpu/linalg_batch_families";

/// Square `(batch, n)` shapes for every family.
const BATCH_FAMILY_SQUARE: &[(usize, usize)] = &[
    (1, 2),
    (3, 2),
    (4, 2),
    (8, 2),
    (1024, 2),
    (1, 4),
    (3, 4),
    (4, 4),
    (8, 4),
    (1024, 4),
    (1, 8),
    (3, 8),
    (4, 8),
    (8, 8),
    (1024, 8),
    (1, 32),
    (8, 32),
    (1, 128),
    (8, 128),
];

/// Families that also take the tall `64x24` single matrix.
const BATCH_FAMILY_TALL: &[&str] = &["batched_svd", "batched_svdvals", "batched_qr", "batched_lu"];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum BatchFamily {
    Solve,
    Cholesky,
    Qr,
    Eigh,
    Eigvalsh,
    Svd,
    Svdvals,
    Lu,
}

impl BatchFamily {
    const ALL: [(&'static str, BatchFamily, &'static str); 8] = [
        (
            "batched_solve",
            Self::Solve,
            "general solve, one rhs column (TensorLinalgExt::solve)",
        ),
        (
            "batched_cholesky",
            Self::Cholesky,
            "SPD Cholesky (TensorLinalgExt::cholesky)",
        ),
        ("batched_qr", Self::Qr, "thin QR (TensorLinalgExt::qr)"),
        (
            "batched_eigh",
            Self::Eigh,
            "symmetric/Hermitian eigendecomposition (TensorLinalgExt::eigh)",
        ),
        (
            "batched_eigvalsh",
            Self::Eigvalsh,
            "symmetric eigenvalues only (TensorLinalgExt::eigvalsh)",
        ),
        ("batched_svd", Self::Svd, "thin SVD (TensorLinalgExt::svd)"),
        (
            "batched_svdvals",
            Self::Svdvals,
            "singular values only (TensorLinalgExt::svdvals)",
        ),
        (
            "batched_lu",
            Self::Lu,
            "partial-pivot LU, P L U and pivots (TensorLinalgExt::lu)",
        ),
    ];

    fn from_benchmark(benchmark: &str) -> Option<Self> {
        Self::ALL
            .iter()
            .find(|(name, _, _)| *name == benchmark)
            .map(|(_, family, _)| *family)
    }

    /// Whether the input is a Hermitian positive-definite batch.
    fn needs_hpd(self) -> bool {
        matches!(self, Self::Cholesky | Self::Eigh | Self::Eigvalsh)
    }
}

/// The case list: every family on f64, `svd` and `eigh` on c64 too.
fn batch_family_cases() -> Vec<Case> {
    let mut cases = Vec::new();
    for &(benchmark, family, notes) in &BatchFamily::ALL {
        let mut shapes: Vec<String> = BATCH_FAMILY_SQUARE
            .iter()
            .map(|&(batch, n)| format!("{batch}x{n}x{n}"))
            .collect();
        if BATCH_FAMILY_TALL.contains(&benchmark) {
            shapes.push("1x64x24".to_string());
        }
        let dtypes: &[&'static str] = if matches!(family, BatchFamily::Svd | BatchFamily::Eigh) {
            &["f64", "c64"]
        } else {
            &["f64"]
        };
        for &dtype in dtypes {
            for shape in &shapes {
                let shape = if family == BatchFamily::Solve {
                    format!("{shape},rhs=1")
                } else {
                    shape.clone()
                };
                cases.push(Case {
                    suite: BATCH_FAMILY_SUITE,
                    benchmark,
                    dtype,
                    // The runner's case labels are `'static`; this suite's are generated once per
                    // process, like the leaked fixtures.
                    shape: Box::leak(shape.into_boxed_str()),
                    notes,
                    run: batch_family_direct,
                });
            }
        }
    }
    cases
}

/// `Case::run` for this suite: never called, because `time_case` dispatches on the parsed shape.
fn batch_family_direct(_: &mut CpuEngine) -> tenferro_tensor::Result<()> {
    Err(tenferro_tensor::Error::invalid_argument(
        "cpu/linalg_batch_families",
        "case",
        "batch family cases are dispatched by time_case from their shape label",
    ))
}

#[derive(Clone, Copy, Debug)]
struct BatchFamilySpec {
    family: BatchFamily,
    complex: bool,
    batch: usize,
    rows: usize,
    cols: usize,
}

impl BatchFamilySpec {
    fn parse(case: &Case) -> BenchResult<Self> {
        let family = BatchFamily::from_benchmark(case.benchmark)
            .ok_or_else(|| format!("unknown batch family {}", case.benchmark))?;
        let dims = case.shape.split(',').next().unwrap_or_default();
        let parsed: Vec<usize> = dims
            .split('x')
            .map(str::parse)
            .collect::<Result<_, _>>()
            .map_err(|_| format!("invalid batch family shape {}", case.shape))?;
        let [batch, rows, cols] = parsed[..] else {
            return Err(format!("invalid batch family shape {}", case.shape).into());
        };
        Ok(Self {
            family,
            complex: case.dtype == "c64",
            batch,
            rows,
            cols,
        })
    }

    fn input(&self) -> &'static Tensor {
        batch_family_input(
            self.family.needs_hpd(),
            self.complex,
            self.batch,
            self.rows,
            self.cols,
        )
    }

    fn rhs(&self) -> &'static Tensor {
        tensor_f64(&[self.rows, 1, self.batch], 2)
    }
}

/// `[rows, cols, batch]` column-major input, items contiguous in batch order.
///
/// General inputs are `data_f64` / `data_c64` over the whole buffer with `2 + j/n` (`3 + j/n` for
/// complex) added to each square item's diagonal, matching `batched_well_conditioned`. Hermitian
/// positive-definite inputs follow `spd` per item: `(0.125 / n) (S + Sᴴ) + diag(2 + j/n)` with `S`
/// the item's slice of the same buffer.
fn batch_family_input(
    hpd: bool,
    complex: bool,
    batch: usize,
    rows: usize,
    cols: usize,
) -> &'static Tensor {
    static CACHE: TensorCache = OnceLock::new();
    let key = format!("{hpd}:{complex}:{batch}:{rows}:{cols}");
    cached_tensor(&CACHE, key, || {
        let item = rows * cols;
        let shape = vec![rows, cols, batch];
        let square = rows == cols;
        if complex {
            let source = data_c64(item * batch, 1);
            let mut values = source.clone();
            for b in 0..batch {
                let off = b * item;
                if hpd {
                    let n = rows;
                    let scale = 0.125 / n as f64;
                    for col in 0..n {
                        for row in 0..n {
                            values[off + row + col * n] = (source[off + row + col * n]
                                + source[off + col + row * n].conj())
                                * scale;
                        }
                        values[off + col + col * n] +=
                            Complex64::new(2.0 + col as f64 / n as f64, 0.0);
                    }
                } else if square {
                    for j in 0..rows {
                        values[off + j + j * rows] +=
                            Complex64::new(3.0 + j as f64 / rows as f64, 0.0);
                    }
                }
            }
            Tensor::from_vec_col_major(shape, values).unwrap()
        } else {
            let source = data_f64(item * batch, 1);
            let mut values = source.clone();
            for b in 0..batch {
                let off = b * item;
                if hpd {
                    let n = rows;
                    let scale = 0.125 / n as f64;
                    for col in 0..n {
                        for row in 0..n {
                            values[off + row + col * n] =
                                scale * (source[off + row + col * n] + source[off + col + row * n]);
                        }
                        values[off + col + col * n] += 2.0 + col as f64 / n as f64;
                    }
                } else if square {
                    for j in 0..rows {
                        values[off + j + j * rows] += 2.0 + j as f64 / rows as f64;
                    }
                }
            }
            Tensor::from_vec_col_major(shape, values).unwrap()
        }
    })
}

fn batch_family_in_session(
    spec: &BatchFamilySpec,
    session: &mut CpuEngine,
) -> tenferro_tensor::Result<()> {
    let input = spec.input();
    match spec.family {
        BatchFamily::Solve => consume(input.solve(spec.rhs(), session)?),
        BatchFamily::Cholesky => consume(input.cholesky(session)?),
        BatchFamily::Qr => {
            let Qr { q, r } = input.qr(session)?;
            consume_many([q, r]);
        }
        BatchFamily::Eigh => {
            let Eigh { values, vectors } = input.eigh(session)?;
            consume_many([values, vectors]);
        }
        BatchFamily::Eigvalsh => consume(input.eigvalsh(session)?),
        BatchFamily::Svd => {
            let Svd { u, s, vh: vt } = input.svd(session)?;
            consume_many([u, s, vt]);
        }
        BatchFamily::Svdvals => consume(input.svdvals(session)?),
        BatchFamily::Lu => {
            let Lu {
                p,
                l,
                u,
                parity: pivots,
            } = input.lu(session)?;
            consume_many([p, l, u, pivots]);
        }
    }
    Ok(())
}

fn build_batch_family_trace(
    trace: &TraceContext,
    spec: &BatchFamilySpec,
) -> BenchResult<Vec<TracedTensor>> {
    let input = traced(trace, spec.input())?;
    Ok(match spec.family {
        BatchFamily::Solve => vec![input.solve(&traced(trace, spec.rhs())?)?],
        BatchFamily::Cholesky => vec![input.cholesky()?],
        BatchFamily::Qr => {
            let Qr { q, r } = input.qr()?;
            vec![q, r]
        }
        BatchFamily::Eigh => {
            let Eigh { values, vectors } = input.eigh()?;
            vec![values, vectors]
        }
        BatchFamily::Eigvalsh => vec![input.eigvalsh()?],
        BatchFamily::Svd => {
            let Svd { u, s, vh: vt } = input.svd()?;
            vec![u, s, vt]
        }
        BatchFamily::Svdvals => {
            return Err("tenferro-rs has no TracedTensor svdvals API (unsupported)".into())
        }
        BatchFamily::Lu => {
            let Lu {
                p,
                l,
                u,
                parity: pivots,
            } = input.lu()?;
            vec![p, l, u, pivots]
        }
    })
}

fn with_cpu_linalg<R>(
    backend: &mut CpuEngine,
    f: impl FnOnce(&mut CpuEngine) -> tenferro_tensor::Result<R> + Send,
) -> tenferro_tensor::Result<R>
where
    R: Send,
{
    f(backend)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn batched_matvec_residual(a: &Tensor, x: &Tensor, b: &Tensor, n: usize) -> f64 {
        let (a, x, b) = (
            a.as_slice::<f64>().unwrap(),
            x.as_slice::<f64>().unwrap(),
            b.as_slice::<f64>().unwrap(),
        );
        let mut worst: f64 = 0.0;
        for batch in 0..LU_BATCH {
            for row in 0..n {
                let ax: f64 = (0..n)
                    .map(|col| a[batch * n * n + row + col * n] * x[batch * n + col])
                    .sum();
                worst = worst.max((ax - b[batch * n + row]).abs());
            }
        }
        worst
    }

    #[test]
    fn batched_prepared_lu_rows_solve_their_systems() {
        let mut backend = tenferro_einsum_benchmark::cpu_engine(Some(1)).unwrap();
        for n in [2, 4, 8, 16] {
            let a = batched_well_conditioned(n, 1);
            let lower = batched_lower_triangular(n, 1);
            let rhs = tensor_f64(&[n, 1, LU_BATCH], 2);
            let (lu_x, tri_x) = with_cpu_linalg(&mut backend, |session| {
                let (packed, pivots) = batched_lu_factors(session, n)?;
                assert_eq!(packed.shape(), &[n, n, LU_BATCH]);
                let lu_x = LinalgBackend::lu_solve_prepared(
                    session, a, packed, pivots, rhs, false, false,
                )?;
                let tri_x = lower.triangular_solve(rhs, session)?;
                Ok((lu_x, tri_x))
            })
            .unwrap();
            assert_eq!(lu_x.shape(), &[n, 1, LU_BATCH]);
            assert!(
                batched_matvec_residual(a, &lu_x, rhs, n) < 1e-12,
                "lu n={n}"
            );
            assert!(
                batched_matvec_residual(lower, &tri_x, rhs, n) < 1e-12,
                "tri n={n}"
            );
        }
    }

    #[test]
    fn batch_family_cases_cover_every_family_shape_and_dtype() {
        let cases = batch_family_cases();
        // 8 f64 families x 19 square shapes, + 4 tall rows, + c64 svd/eigh (19 each, + svd tall).
        assert_eq!(cases.len(), 8 * 19 + 4 + 19 * 2 + 1);
        let mut seen = std::collections::HashSet::new();
        for case in &cases {
            assert!(
                seen.insert((case.benchmark, case.dtype, case.shape)),
                "duplicate {case:?}",
                case = (case.benchmark, case.dtype, case.shape)
            );
            let spec = BatchFamilySpec::parse(case).unwrap();
            if spec.family.needs_hpd() || spec.family == BatchFamily::Solve {
                assert_eq!(spec.rows, spec.cols);
            }
            assert_eq!(
                case.shape.ends_with(",rhs=1"),
                spec.family == BatchFamily::Solve
            );
        }
    }

    #[test]
    fn batch_family_rows_execute_and_solve_their_systems() {
        let mut backend = tenferro_einsum_benchmark::cpu_engine(Some(2)).unwrap();
        for case in batch_family_cases()
            .iter()
            .filter(|case| matches!(case.shape.split(',').next(), Some("3x4x4" | "1x64x24")))
        {
            let spec = BatchFamilySpec::parse(case).unwrap();
            with_cpu_linalg(&mut backend, |session| {
                batch_family_in_session(&spec, session)
            })
            .unwrap_or_else(|error| {
                panic!("{} {} {}: {error}", case.benchmark, case.dtype, case.shape)
            });
            clear_outputs();
        }
        // Residual of the batched solve, item by item.
        let spec = BatchFamilySpec {
            family: BatchFamily::Solve,
            complex: false,
            batch: 3,
            rows: 4,
            cols: 4,
        };
        let x = with_cpu_linalg(&mut backend, |session| {
            spec.input().solve(spec.rhs(), session)
        })
        .unwrap();
        let (a, x, b) = (
            spec.input().as_slice::<f64>().unwrap(),
            x.as_slice::<f64>().unwrap(),
            spec.rhs().as_slice::<f64>().unwrap(),
        );
        for item in 0..3 {
            for row in 0..4 {
                let ax: f64 = (0..4)
                    .map(|col| a[item * 16 + row + col * 4] * x[item * 4 + col])
                    .sum();
                assert!((ax - b[item * 4 + row]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn batch_family_hpd_inputs_are_hermitian_per_item() {
        for complex in [false, true] {
            let tensor = batch_family_input(true, complex, 3, 4, 4);
            for item in 0..3 {
                for col in 0..4 {
                    for row in 0..4 {
                        let (i, j) = (item * 16 + row + col * 4, item * 16 + col + row * 4);
                        if complex {
                            let v = tensor.as_slice::<Complex64>().unwrap();
                            assert_eq!(v[i], v[j].conj());
                        } else {
                            let v = tensor.as_slice::<f64>().unwrap();
                            assert_eq!(v[i], v[j]);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn spd_fixture_is_dense_symmetric_and_strictly_diagonally_dominant() {
        let n = 3;
        let values = spd(n, 7).as_slice::<f64>().unwrap();
        let expected = [
            1.9408365885416667,
            -0.010172526041666666,
            0.038818359375,
            -0.010172526041666666,
            2.3721516927083335,
            0.004475911458333333,
            0.038818359375,
            0.004475911458333333,
            2.636800130208333,
        ];
        let mut nonzero_off_diagonal = 0;

        assert_eq!(values, expected);
        for col in 0..n {
            let mut off_diagonal_sum = 0.0;
            for row in 0..n {
                let value = values[row + col * n];
                assert_eq!(value, values[col + row * n]);
                if row != col {
                    off_diagonal_sum += value.abs();
                    nonzero_off_diagonal += usize::from(value != 0.0);
                }
            }
            assert!(values[col + col * n] > off_diagonal_sum);
        }

        assert!(nonzero_off_diagonal > 0);
    }

    #[test]
    fn execution_filter_defaults_to_both_and_accepts_explicit_paths() {
        let both = ExecutionFilter::parse(None).unwrap();
        assert!(both.runs_direct());
        assert!(both.runs_trace());

        let direct = ExecutionFilter::parse(Some("direct")).unwrap();
        assert!(direct.runs_direct());
        assert!(!direct.runs_trace());

        let trace = ExecutionFilter::parse(Some("trace")).unwrap();
        assert!(!trace.runs_direct());
        assert!(trace.runs_trace());
    }

    #[test]
    fn execution_filter_rejects_unknown_values() {
        let error = ExecutionFilter::parse(Some("eager")).unwrap_err();
        assert!(error.to_string().contains("PUBLIC_API_EXECUTION_FILTER"));
    }

    #[test]
    fn attribution_csv_has_stable_stage_identity() {
        let mut csv = Vec::new();
        write_attribution_header(&mut csv).unwrap();
        write_attribution_row(
            &mut csv,
            &AttributionRow {
                suite: "cpu/linalg_uncovered",
                benchmark: "eigvals",
                path: "trace",
                stage: "compile",
                threads: 4,
                sample: 0,
                elapsed_ms: 1.25,
            },
        )
        .unwrap();

        assert_eq!(
            String::from_utf8(csv).unwrap(),
            "suite,benchmark,path,stage,threads,sample,elapsed_ms\n\
             cpu/linalg_uncovered,eigvals,trace,compile,4,0,1.250000\n"
        );
    }
}
