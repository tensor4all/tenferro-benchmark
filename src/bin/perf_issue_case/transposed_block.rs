//! tenferro-rs #2752: elementwise arithmetic on a transposed small-block
//! `[n, n, batch]` operand.
//!
//! Two arms run under the one timing policy of `perf_issue_case`:
//!
//! * `view`: `a - transpose(b)` in one prepared traced program. The transpose
//!   is single-use and folds into the elementwise consumer, so the timed
//!   region reads `b` through swapped leading strides.
//! * `copy`: `transpose(b * 1)` as a program output. The output cannot be a
//!   view, so the timed region materialises the transposed block (a real copy).
//!
//! Both arms use column-major `[n, n, batch]` inputs and are checked against an
//! independent scalar index reference before timing. The workload is the
//! tenferro-facing twin of strided-rs#526; the issue's table is ns per block,
//! so the case also reports `blocks_per_op`.
use super::*;
use tenferro_einsum_benchmark::tenferro_compat::GraphCompilerCompat;

trait Elem: Copy + Default + PartialEq + std::fmt::Debug + tenferro_tensor::TensorScalar {
    const DTYPE: DType;
    fn data(n: usize, seed: u64) -> Vec<Self>;
    fn rel_err(actual: Self, expected: Self) -> f64;
    fn sub(actual: Self, expected: Self) -> Self;
    fn copy(actual: Self) -> Self;
}

impl Elem for f64 {
    const DTYPE: DType = DType::F64;
    fn data(n: usize, seed: u64) -> Vec<Self> {
        values(n, seed)
    }
    fn rel_err(actual: Self, expected: Self) -> f64 {
        rel_error(actual, expected)
    }
    fn sub(actual: Self, expected: Self) -> Self {
        actual - expected
    }
    fn copy(actual: Self) -> Self {
        actual
    }
}

impl Elem for Complex64 {
    const DTYPE: DType = DType::C64;
    fn data(n: usize, seed: u64) -> Vec<Self> {
        complex_values(n, seed)
    }
    fn rel_err(actual: Self, expected: Self) -> f64 {
        rel_error_c64(actual, expected)
    }
    fn sub(actual: Self, expected: Self) -> Self {
        actual - expected
    }
    fn copy(actual: Self) -> Self {
        actual
    }
}

/// Column-major index of `(i, j, batch)` in an `[n, n, batch]` tensor.
fn at(i: usize, j: usize, b: usize, n: usize) -> usize {
    i + n * j + n * n * b
}

/// Independent scalar reference for both arms. For the view arm this is
/// `a - transpose(b)`; for the copy arm it is `transpose(b)`.
fn reference<T: Elem>(a: &[T], b: &[T], n: usize, batch: usize, sub: bool) -> Vec<T> {
    let mut out = vec![T::default(); n * n * batch];
    for block in 0..batch {
        for j in 0..n {
            for i in 0..n {
                let dst = at(i, j, block, n);
                let src = at(j, i, block, n);
                out[dst] = if sub {
                    T::sub(a[dst], b[src])
                } else {
                    T::copy(b[src])
                };
            }
        }
    }
    out
}

fn worst_error<T: Elem>(got: &[T], want: &[T], what: &str) -> Result<f64> {
    if got.len() != want.len() {
        return Err(format!("{what}: length {} != {}", got.len(), want.len()).into());
    }
    let worst = got
        .iter()
        .zip(want)
        .map(|(g, w)| fail_closed(T::rel_err(*g, *w)))
        .fold(0.0f64, f64::max);
    check_tol(worst, 1e-12, what)
}

fn run_typed<T: Elem>(p: &Value, timing: &Timing, threads: usize) -> Result<CaseOutcome> {
    let n = param_usize(p, "n")?;
    let batch = param_usize(p, "batch")?;
    let arm = param_str(p, "arm")?;
    if n < 2 {
        return Err(format!("transposed block needs n >= 2, got {n}").into());
    }
    let len = n * n * batch;
    let a_data = T::data(len, 2752);
    let b_data = T::data(len, 2753);
    let shape = vec![n, n, batch];
    let a = Tensor::from_vec_col_major(shape.clone(), a_data.clone())?;
    let b = Tensor::from_vec_col_major(shape.clone(), b_data.clone())?;

    let (want, reads, program, bytes) = match arm {
        "view" => {
            let want = reference(&a_data, &b_data, n, batch, true);
            let trace = TraceContext::new();
            let ta = trace.input_concrete_shape(T::DTYPE, &shape)?;
            let tb = trace.input_concrete_shape(T::DTYPE, &shape)?;
            let transposed = tb.transpose(&[1isize, 0, 2])?;
            let out = ta.sub(&transposed)?;
            let program = GraphCompiler::new().compile_outputs(&[&out])?;
            (
                want,
                vec![TensorRead::from_tensor(&a), TensorRead::from_tensor(&b)],
                program,
                len * std::mem::size_of::<T>(),
            )
        }
        "copy" => {
            let want = reference(&a_data, &b_data, n, batch, false);
            let tb = TraceContext::new().input_concrete_shape(T::DTYPE, &shape)?;
            // `b * 1` is an engine result; the transposed program output then
            // cannot fold into a zero-copy view and must be copied.
            let scaled = tb.scale_real(1.0)?;
            let out = scaled.transpose(&[1isize, 0, 2])?;
            let program = GraphCompiler::new().compile_outputs(&[&out])?;
            (
                want,
                vec![TensorRead::from_tensor(&b)],
                program,
                len * std::mem::size_of::<T>(),
            )
        }
        other => return Err(format!("unknown transposed_block arm {other}").into()),
    };

    let mut backend = tenferro_einsum_benchmark::cpu_engine(Some(threads))?;
    let mut builder = Runtime::builder();
    builder.register_engine(runtime_engine_registration(&backend)?)?;
    let runtime = builder.build()?;
    let target = ExecutionEngine::target(&backend);
    let prepared = runtime.prepare(&program, &reads, std::slice::from_ref(&target))?;
    let output = runtime
        .run(&mut [&mut backend], &prepared, &reads)?
        .into_iter()
        .next()
        .ok_or("transposed block returned no output")?
        .into_tensor(&mut backend)?;
    let error = worst_error(output.as_slice::<T>()?, &want, "transposed block")?;

    let measurement = measure(timing, bytes, || {
        Ok(runtime.run(&mut [&mut backend], &prepared, &reads)?)
    })?;

    Ok(CaseOutcome {
        max_rel_error: error,
        measurement: Some(measurement),
        timer: match arm {
            "view" => vec![
                "Runtime::run of the prepared a - transpose(b) program",
                "transposed borrowed read",
                "output_allocation",
            ],
            _ => vec![
                "Runtime::run of the prepared transpose(b * 1) program",
                "transposed read and materialising copy",
                "output_allocation",
            ],
        },
        outside_timer: vec![
            "fixture construction",
            "engine, runtime, tracing, compilation and preparation",
            "correctness check",
        ],
        extra: json!({
            "n": n,
            "batch": batch,
            "blocks_per_op": batch,
            "bytes_per_op": bytes,
            "arm": arm,
        }),
    })
}

pub(super) fn run(p: &Value, timing: &Timing, threads: usize) -> Result<CaseOutcome> {
    match param_str(p, "dtype")? {
        "f64" => run_typed::<f64>(p, timing, threads),
        "c64" => run_typed::<Complex64>(p, timing, threads),
        other => Err(format!("unsupported dtype {other}").into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn at_maps_i_j_batch_column_major() {
        let n = 2;
        assert_eq!(at(0, 1, 0, n), 2);
        assert_eq!(at(1, 0, 0, n), 1);
        assert_eq!(at(1, 1, 1, n), 7);
    }

    #[test]
    fn reference_swaps_the_leading_axes_and_subtracts() {
        let n = 2;
        let batch = 1;
        let a: Vec<f64> = (0..4).map(|x| x as f64).collect();
        let b: Vec<f64> = (10..14).map(|x| x as f64).collect();
        let view = reference(&a, &b, n, batch, true);
        let copy = reference(&a, &b, n, batch, false);
        // Column-major indices: (i, j, b) = i + n*j + n*n*b.
        assert_eq!(view, vec![-10.0, -11.0, -9.0, -10.0]);
        assert_eq!(copy, vec![10.0, 12.0, 11.0, 13.0]);
    }
}
